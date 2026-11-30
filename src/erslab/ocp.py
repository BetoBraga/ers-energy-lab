"""Minimum-lap-time energy management as a nonlinear optimal control problem (CasADi + IPOPT).

The problem is written in the *distance* domain, which turns the free final time of a lap into
a fixed horizon. Per segment k of length ds (curvature kappa_k), with decision variables

    v_k                     speed at the node (m/s)
    F_ice, F_d, F_h, F_b    combustion, MGU-K deploy, MGU-K harvest and friction-brake forces (N)
    E_k                     usable energy in the store (MJ)

the model is a point mass with aerodynamic load, a friction circle and a lossy battery:

    v_{k+1}^2 = v_k^2 + (2 ds / m) [F_ice + F_d - F_h - F_b - q CdA vbar^2 - Crr m g]
    dt_k      = 2 ds / (v_k + v_{k+1})
    (F_x / mu F_z)^2 + (m vbar^2 kappa / mu F_z)^2 <= 1,   F_z = m g + q ClA vbar^2
    F_ice vbar <= P_ice,   F_d vbar <= P_K,   F_h vbar <= P_K
    P_e       = (F_d / eta - F_h eta) vbar                      electrical power at the store
    E_{k+1}   = E_k - [P_e + R (P_e / V)^2] dt_k                ohmic loss from the pack model
    sum F_h eta ds <= harvest limit,   sum F_d ds / eta <= deploy limit      (per lap)

and the objective is the lap time sum(dt_k). A small quadratic penalty on control changes
removes the chattering that singular arcs otherwise produce. For a full lap the speed is
periodic and the lap must be energy neutral (E_N >= E_0). The Lagrange multiplier of that
energy constraint is the marginal value of stored energy, dT/dE, in seconds per MJ, which is
exactly the terminal cost a receding-horizon controller needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import casadi as ca
import numpy as np
import pandas as pd

from erslab.track import Track
from erslab.vehicle import Car, G, Pack, Regulation

KN = 1e3  # forces are scaled to kN inside the NLP


@dataclass
class LapSolution:
    track: Track
    reg: Regulation
    lap_time_s: float
    v: np.ndarray  # node speeds (N+1)
    energy_mj: np.ndarray  # node energies (N+1)
    f_ice: np.ndarray
    f_deploy: np.ndarray
    f_harvest: np.ndarray
    f_brake: np.ndarray
    dt: np.ndarray
    energy_value_s_per_mj: float
    harvested_mj: float
    deployed_mj: float
    loss_mj: float
    costate_v2: np.ndarray = field(default_factory=lambda: np.zeros(0))  # d(lap time)/d(v^2) per node
    costate_e: np.ndarray = field(default_factory=lambda: np.zeros(0))  # d(lap time)/dE per node
    stats: dict[str, float] = field(default_factory=dict)

    def frame(self) -> pd.DataFrame:
        vbar = 0.5 * (self.v[1:] + self.v[:-1])
        return pd.DataFrame(
            {
                "s_m": self.track.s,
                "kappa": self.track.kappa,
                "v_kph": 3.6 * self.v[:-1],
                "energy_mj": self.energy_mj[:-1],
                "p_ice_kw": self.f_ice * vbar / 1e3,
                "p_mguk_kw": (self.f_deploy - self.f_harvest) * vbar / 1e3,
                "p_brake_kw": self.f_brake * vbar / 1e3,
                "t_s": np.concatenate([[0.0], np.cumsum(self.dt)[:-1]]),
            }
        )


def _segment_constraints(
    opti, car: Car, reg: Regulation, pack: Pack, ds, kappa, v, u, E, grip_slack=None, complementarity=True
):
    """Adds the dynamics and path constraints for every segment; returns dt per segment.

    ``grip_slack`` (optional, >= 0) relaxes the friction circle; the MPC uses it with an exact
    L1 penalty so a plant that arrives slightly too fast never makes the problem infeasible.
    """
    m = car.mass_kg
    f_ice, f_d, f_h, f_b = (u[j, :] * KN for j in range(4))
    v0, v1 = v[:, :-1], v[:, 1:]
    vbar = 0.5 * (v0 + v1)
    v2bar = 0.5 * (v0**2 + v1**2)
    drag = 0.5 * car.rho * car.cda_m2 * v2bar
    fz = m * G + 0.5 * car.rho * car.cla_m2 * v2bar
    fx = f_ice + f_d - f_h - f_b
    dyn_v = v1**2 - v0**2 - (2 * ds / m) * (fx - drag - car.crr * m * G) == 0
    opti.subject_to(dyn_v)
    dt = 2 * ds / (v0 + v1)
    lat = m * v2bar * kappa
    grip = (fx / (car.mu * fz)) ** 2 + (lat / (car.mu * fz)) ** 2
    opti.subject_to(grip <= 1 if grip_slack is None else grip <= 1 + grip_slack)
    opti.subject_to(f_ice * vbar <= reg.p_ice_w)
    # no throttle and brake pedal at the same time (relaxed complementarity, forces in kN);
    # without it the optimiser runs the engine flat out in braking zones to charge the battery
    if complementarity:
        opti.subject_to((u[0, :] * u[3, :]) <= 1e-2)
    opti.subject_to(f_d * vbar <= reg.p_mguk_w)
    opti.subject_to(f_h * vbar <= reg.p_mguk_w)
    eta = reg.eta_motor
    p_e = (f_d / eta - f_h * eta) * vbar
    loss = pack.r_effective * (p_e / pack.v_nominal) ** 2
    dyn_e = E[:, 1:] - E[:, :-1] + (p_e + loss) * dt / 1e6 == 0
    opti.subject_to(dyn_e)
    return dt, f_d, f_h, dyn_v, dyn_e


def _bounds(opti, car: Car, reg: Regulation, v, u, E, e_lo: float):
    opti.subject_to(opti.bounded(car.v_min, v, 110.0))
    opti.subject_to(ca.vec(u) >= 0)
    opti.subject_to(ca.vec(u) <= 60.0)
    opti.subject_to(opti.bounded(e_lo, E, e_lo + reg.soc_window_mj))


def _smooth(u) -> ca.MX:
    du = u[:, 1:] - u[:, :-1]
    return ca.sumsqr(du)


def solve_lap(
    track: Track,
    car: Car,
    reg: Regulation,
    pack: Pack,
    e0_mj: float | None = None,
    e_lo: float = 0.5,
    smooth: float = 1e-4,
    verbose: bool = False,
) -> LapSolution:
    """Minimum-time flying lap with periodic speed and an energy-neutral store.

    Solved in two stages: without the throttle/brake complementarity (a smooth, fast problem),
    then with it, warm-started from the first solution.
    """
    first = _solve_lap(track, car, reg, pack, e0_mj, e_lo, smooth, verbose, None, complementarity=False)
    return _solve_lap(track, car, reg, pack, e0_mj, e_lo, smooth, verbose, first, complementarity=True)


def _solve_lap(
    track: Track,
    car: Car,
    reg: Regulation,
    pack: Pack,
    e0_mj: float | None,
    e_lo: float,
    smooth: float,
    verbose: bool,
    warm: LapSolution | None,
    complementarity: bool,
) -> LapSolution:
    n, ds = track.n, track.ds
    kappa = track.kappa
    opti = ca.Opti()
    v = opti.variable(1, n + 1)
    u = opti.variable(4, n)
    E = opti.variable(1, n + 1)
    dt, f_d, f_h, dyn_v, dyn_e = _segment_constraints(
        opti, car, reg, pack, ds, kappa[None, :], v, u, E, complementarity=complementarity
    )
    _bounds(opti, car, reg, v, u, E, e_lo)
    opti.subject_to(v[0, 0] == v[0, n])
    energy_neutral = E[0, n] - E[0, 0] >= 0
    opti.subject_to(energy_neutral)
    if e0_mj is not None:
        opti.subject_to(E[0, 0] == e0_mj)
    eta = reg.eta_motor
    opti.subject_to(ca.sum2(f_h) * eta * ds / 1e6 <= reg.harvest_mj_per_lap)
    if np.isfinite(reg.deploy_mj_per_lap):
        opti.subject_to(ca.sum2(f_d) / eta * ds / 1e6 <= reg.deploy_mj_per_lap)
    lap_time = ca.sum2(dt)
    opti.minimize(lap_time + smooth * _smooth(u))

    if warm is None:
        v_guess = np.minimum(car.corner_speed(kappa), 85.0)
        v_guess = np.minimum(v_guess, np.roll(v_guess, 1))
        opti.set_initial(v, np.append(v_guess, v_guess[0]))
        opti.set_initial(u, np.vstack([np.full(n, 3.0), np.zeros((3, n))]))
        opti.set_initial(E, e_lo + 0.5 * reg.soc_window_mj)
    else:
        opti.set_initial(v, warm.v[None, :])
        uw = np.vstack([warm.f_ice, warm.f_deploy, warm.f_harvest, warm.f_brake]) / KN
        # remove the overlap the complementarity forbids: net it into the brake
        overlap = np.minimum(uw[0], uw[3])
        uw[0] -= overlap
        uw[3] -= overlap
        opti.set_initial(u, uw)
        opti.set_initial(E, warm.energy_mj[None, :])
    opti.solver(
        "ipopt",
        {"print_time": False},
        {"print_level": 5 if verbose else 0, "max_iter": 3000, "tol": 1e-7, "sb": "yes"},
    )
    sol = opti.solve()
    uu = np.asarray(sol.value(u)) * KN
    vv = np.asarray(sol.value(v)).ravel()
    ee = np.asarray(sol.value(E)).ravel()
    dtt = np.asarray(sol.value(dt)).ravel()
    vbar = 0.5 * (vv[1:] + vv[:-1])
    p_e = (uu[1] / eta - uu[2] * eta) * vbar
    loss = float(np.sum(pack.r_effective * (p_e / pack.v_nominal) ** 2 * dtt) / 1e6)
    lam = float(sol.value(opti.dual(energy_neutral)))
    mu_v = np.asarray(sol.value(opti.dual(dyn_v))).ravel()
    mu_e = np.asarray(sol.value(opti.dual(dyn_e))).ravel()
    st = opti.stats()
    return LapSolution(
        track=track,
        reg=reg,
        lap_time_s=float(np.sum(dtt)),
        v=vv,
        energy_mj=ee,
        f_ice=uu[0],
        f_deploy=uu[1],
        f_harvest=uu[2],
        f_brake=uu[3],
        dt=dtt,
        energy_value_s_per_mj=abs(lam),
        harvested_mj=float(np.sum(uu[2]) * eta * ds / 1e6),
        deployed_mj=float(np.sum(uu[1]) / eta * ds / 1e6),
        loss_mj=loss,
        costate_v2=mu_v,
        costate_e=mu_e,
        stats={
            "iterations": float(st["iter_count"]),
            "solve_time_s": float(st.get("t_wall_total", st.get("t_wall_solver", np.nan))),
        },
    )


def solve_no_ers(track: Track, car: Car, reg: Regulation, pack: Pack) -> LapSolution:
    """Same car and rules with the MGU-K switched off: the baseline the hybrid is worth against."""
    from dataclasses import replace

    off = replace(
        reg, p_mguk_w=1e-3, harvest_mj_per_lap=0.0, deploy_mj_per_lap=0.0, name=reg.name + " no ERS"
    )
    return solve_lap(track, car, off, pack)
