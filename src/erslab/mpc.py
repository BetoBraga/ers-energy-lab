"""Receding-horizon energy management (nonlinear MPC) in closed loop with a mismatched plant.

At every 10 m segment the controller solves the lap-time problem of ``erslab.ocp`` over the
next ``H`` segments only, starting from the *measured* speed and the *estimated* stored energy
(an EKF on pack voltage and current, exactly as a BMS would), and applies the first control.

What happens beyond the horizon is summarised by a first-order cost-to-go built from the
*costates* (Lagrange multipliers of the dynamics) of the offline full-lap optimum:

    J_H = mu_v(s_H) (v_ref^2 - v_H^2) + mu_E(s_H) (E_ref - E_H) + w (E_ref - E_H)^2

mu_v = -dT/d(v^2) and mu_E = -dT/dE (s/MJ) say how much lap time a little more speed or a
little more stored energy at s_H is worth to the rest of the lap. Without the speed term a
short horizon happily spends energy early and arrives at its end slow, a cost it cannot see.
The quadratic term keeps the store on the planned trajectory, so the car stays energy
neutral lap after lap even when the plant differs from the model. A hard cap
``v_H <= v_ref(s_H)`` keeps the car from arriving at a braking zone it cannot make.

The per-lap regulation budgets are tracked exactly: energy already harvested or deployed in the
current lap is subtracted from the budget, and so is the energy the reference plan still needs
*after* the horizon. Without that reservation a short-sighted controller harvests the whole
lap's allowance in the first braking zone it sees and arrives at the later ones with nothing
left. The part of the horizon that crosses the line gets the next lap's budget, minus the same
reservation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import casadi as ca
import numpy as np
import pandas as pd

from erslab.ecm import ECMParams
from erslab.estimation import FilterConfig, _Model
from erslab.ocp import KN, LapSolution, _bounds, _segment_constraints, _smooth
from erslab.vehicle import Car, G, Pack, Regulation


class HorizonMPC:
    """Parametric NLP built once; each call only updates parameters and warm starts."""

    def __init__(
        self,
        car: Car,
        reg: Regulation,
        pack: Pack,
        ds: float,
        horizon: int = 120,
        e_lo: float = 0.5,
        smooth: float = 1e-4,
        w_energy: float = 1.0,
    ) -> None:
        self.car, self.reg, self.pack, self.ds, self.H = car, reg, pack, ds, horizon
        H = horizon
        o = ca.Opti()
        self.v = o.variable(1, H + 1)
        self.u = o.variable(4, H)
        self.E = o.variable(1, H + 1)
        self.p_kappa = o.parameter(1, H)
        self.p_mask = o.parameter(1, H)  # 1 where the segment belongs to the current lap
        self.p_v0 = o.parameter()
        self.p_e0 = o.parameter()
        self.p_vmax_end = o.parameter()
        self.p_eref_end = o.parameter()
        self.p_lam = o.parameter()
        self.p_mu_v = o.parameter()
        self.p_harv_left = o.parameter()
        self.p_dep_left = o.parameter()
        self.p_harv_next = o.parameter()
        self.p_dep_next = o.parameter()
        self.slack = o.variable(1, H)
        o.subject_to(self.slack >= 0)
        dt, f_d, f_h, _, _ = _segment_constraints(
            o, car, reg, pack, ds, self.p_kappa, self.v, self.u, self.E, grip_slack=self.slack
        )
        _bounds(o, car, reg, self.v, self.u, self.E, e_lo)
        eta = reg.eta_motor
        o.subject_to(self.v[0, 0] == self.p_v0)
        o.subject_to(self.E[0, 0] == self.p_e0)
        o.subject_to(self.v[0, H] <= self.p_vmax_end)
        harv = f_h * eta * ds / 1e6
        o.subject_to(ca.sum2(self.p_mask * harv) <= self.p_harv_left)
        o.subject_to(ca.sum2((1 - self.p_mask) * harv) <= self.p_harv_next)
        if np.isfinite(reg.deploy_mj_per_lap):
            dep = f_d / eta * ds / 1e6
            o.subject_to(ca.sum2(self.p_mask * dep) <= self.p_dep_left)
            o.subject_to(ca.sum2((1 - self.p_mask) * dep) <= self.p_dep_next)
        de = self.p_eref_end - self.E[0, H]
        dv2 = self.p_vmax_end**2 - self.v[0, H] ** 2
        o.minimize(
            ca.sum2(dt)
            + self.p_lam * de
            + w_energy * de**2
            + self.p_mu_v * dv2
            + smooth * _smooth(self.u)
            + 100.0 * ca.sum2(self.slack)
        )
        o.solver(
            "ipopt",
            {"print_time": False},
            {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 500,
                "tol": 1e-6,
                "warm_start_init_point": "yes",
                "mu_init": 1e-4,
            },
        )
        self.opti = o
        self._last: ca.OptiSol | None = None

    def solve(
        self,
        kappa,
        mask,
        v0,
        e0,
        vmax_end,
        eref_end,
        lam,
        mu_v,
        harv_left,
        dep_left,
        harv_next,
        dep_next,
        guess: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        o = self.opti
        o.set_value(self.p_kappa, kappa[None, :])
        o.set_value(self.p_mask, mask[None, :])
        o.set_value(self.p_v0, v0)
        o.set_value(self.p_e0, e0)
        o.set_value(self.p_vmax_end, vmax_end)
        o.set_value(self.p_eref_end, eref_end)
        o.set_value(self.p_lam, lam)
        o.set_value(self.p_mu_v, mu_v)
        o.set_value(self.p_harv_left, max(harv_left, 0.0))
        o.set_value(self.p_dep_left, max(dep_left, 0.0) if np.isfinite(dep_left) else 1e3)
        o.set_value(self.p_harv_next, max(harv_next, 0.0))
        o.set_value(self.p_dep_next, max(dep_next, 0.0) if np.isfinite(dep_next) else 1e3)
        if guess is not None:
            o.set_initial(self.v, guess["v"][None, :])
            o.set_initial(self.u, guess["u"])
            o.set_initial(self.E, guess["E"][None, :])
            if "lam_g" in guess:
                o.set_initial(o.lam_g, guess["lam_g"])
        t0 = time.perf_counter()
        try:
            sol = o.solve()
        except RuntimeError:
            elapsed = time.perf_counter() - t0
            # keep driving on the previous (shifted) plan; it was feasible one step ago
            if guess is None:
                raise
            fallback = {k: guess[k] for k in ("v", "u", "E")}
            fallback.update(ok=False, solve_s=elapsed)
            return guess["u"][:, 0] * KN, fallback
        elapsed = time.perf_counter() - t0
        ok = True
        u = np.asarray(sol.value(self.u)) * KN
        plan = {
            "v": np.asarray(sol.value(self.v)).ravel(),
            "u": u / KN,
            "E": np.asarray(sol.value(self.E)).ravel(),
            "lam_g": np.asarray(sol.value(o.lam_g)).ravel(),
            "ok": ok,
            "solve_s": elapsed,
        }
        return u[:, 0], plan


@dataclass
class PlantMismatch:
    """How the real car differs from the controller's model."""

    cda_factor: float = 1.04  # more drag (e.g. a damaged winglet or a higher-drag set-up)
    mass_kg: float = 10.0  # extra mass
    eta_motor: float = 0.93  # true MGU-K + inverter efficiency (model assumes 0.95)
    r_factor: float = 1.3  # true pack resistance relative to the model (hotter, older)
    sigma_v: float = 0.5  # pack voltage sensor noise (V)
    sigma_i: float = 0.5  # pack current sensor noise (A)


@dataclass
class ClosedLoopResult:
    log: pd.DataFrame
    laps: pd.DataFrame
    meta: dict[str, float] = field(default_factory=dict)


def _pack_step(
    p: ECMParams, pack_ocv, tf: float, z: float, v1: float, v2: float, p_e: float, dt: float, q_ah: float
):
    """Advance the pack ECM over ``dt`` delivering electrical power ``p_e`` (W) at the terminals."""
    voc = float(pack_ocv(z)) - v1 - v2
    r0 = p.r0 * tf
    disc = max(voc * voc - 4 * r0 * p_e, 0.0)
    i = (voc - np.sqrt(disc)) / (2 * r0)  # root with the physical (small) current
    a1, a2 = np.exp(-dt / p.tau1), np.exp(-dt / p.tau2)
    v_term = voc - r0 * i
    z_new = z - i * dt / (3600 * q_ah)
    v1n = a1 * v1 + p.r1 * tf * (1 - a1) * i
    v2n = a2 * v2 + p.r2 * tf * (1 - a2) * i
    return z_new, v1n, v2n, i, v_term


def _plant_step(car: Car, v: float, fx: float, kappa: float, ds: float) -> tuple[float, float, bool]:
    """Exact solution of the trapezoidal energy equation for one segment, with the tyre limit.

    v1^2 (1 + c) = v0^2 (1 - c) + (2 ds / m)(F_x - Crr m g),  c = ds rho CdA / (2 m)

    If the requested F_x would break the friction circle at the segment's mean speed, F_x is
    reduced to the largest feasible magnitude; if cornering alone exceeds the grip (the car
    arrived too fast), the speed is capped at the steady-state corner speed and flagged.
    """
    m = car.mass_kg
    c = ds * car.rho * car.cda_m2 / (2 * m)

    def vnext(f: float) -> float:
        return float(
            np.sqrt(max((v * v * (1 - c) + 2 * ds / m * (f - car.crr * m * G)) / (1 + c), car.v_min**2))
        )

    v1 = vnext(fx)
    for _ in range(3):
        v2bar = 0.5 * (v * v + v1 * v1)
        fz = car.normal_load(v2bar)
        lat = m * v2bar * abs(kappa)
        room = (car.mu * fz) ** 2 - lat**2
        if room <= 0:
            vc = float(car.corner_speed(np.array([kappa]))[0])
            return min(v1, vc), fx, True
        fmax = float(np.sqrt(room))
        if abs(fx) <= fmax:
            return v1, fx, False
        fx = float(np.sign(fx) * fmax)
        v1 = vnext(fx)
    return v1, fx, False


def run_closed_loop(
    ref: LapSolution,
    car: Car,
    reg: Regulation,
    pack: Pack,
    laps: int = 3,
    horizon: int = 120,
    w_energy: float = 10.0,
    mismatch: PlantMismatch | None = None,
    controller: str = "mpc",
    soc_error0: float = 0.0,
    seed: int = 0,
) -> ClosedLoopResult:
    """Simulate ``laps`` laps. ``controller`` is ``"mpc"`` or ``"open_loop"`` (replay ``ref``)."""
    mm = mismatch or PlantMismatch()
    rng = np.random.default_rng(seed)
    trk = ref.track
    n, ds = trk.n, trk.ds
    plant_car = Car(
        **{**car.__dict__, "cda_m2": car.cda_m2 * mm.cda_factor, "mass_kg": car.mass_kg + mm.mass_kg}
    )
    plant_pack = pack.with_resistance(mm.r_factor)
    pp, pocv = plant_pack.params, plant_pack.ocv
    tf = float(pp.temp_factor(pack.temperature_c))
    # BMS: EKF on the pack with the *nominal* model
    cfg = FilterConfig(sigma_v=1.0, sigma_i=1.0, sigma_rc=0.02, sigma_z0=0.05)
    bms = _Model(pack.params, pack.ocv, pack.capacity_ah, cfg)
    e_lo = 0.5
    z_true = pack.soc_from_energy(float(ref.energy_mj[0]))
    x_hat, P = bms.x0(z_true + soc_error0)
    v1 = v2 = 0.0
    v = float(ref.v[0])
    mpc = HorizonMPC(car, reg, pack, ds, horizon, e_lo, w_energy=w_energy) if controller == "mpc" else None
    eta_m, eta_t = reg.eta_motor, mm.eta_motor
    eta_ref = reg.eta_motor
    cum_h = np.concatenate([[0.0], np.cumsum(ref.f_harvest * eta_ref * ds / 1e6)])
    cum_d = np.concatenate([[0.0], np.cumsum(ref.f_deploy / eta_ref * ds / 1e6)])

    def reserve(cum: np.ndarray, j: int) -> float:
        """Energy the reference plan uses from node j to the end of its lap."""
        return float(cum[-1] - cum[min(j, n)])

    guess = None
    rows = []
    harv_lap = dep_lap = 0.0
    lap_rows = []
    t_lap = 0.0
    e_start_lap = float(pack.energy_mj(z_true))
    for step in range(laps * n):
        k = step % n
        if k == 0 and step > 0:
            lap_rows.append(
                {
                    "lap": step // n,
                    "lap_time_s": t_lap,
                    "harvest_mj": harv_lap,
                    "deploy_mj": dep_lap,
                    "energy_start_mj": e_start_lap,
                    "energy_end_mj": float(pack.energy_mj(z_true)),
                }
            )
            harv_lap = dep_lap = t_lap = 0.0
            e_start_lap = float(pack.energy_mj(z_true))
        z_hat = float(x_hat[0])
        e_hat = float(pack.energy_mj(np.clip(z_hat, 0.0, 1.0)))
        if mpc is not None:
            idx = (k + np.arange(horizon)) % n
            mask = ((k + np.arange(horizon)) < n).astype(float)
            kend = (k + horizon) % n
            e_clamped = float(np.clip(e_hat, e_lo + 1e-3, e_lo + reg.soc_window_mj - 1e-3))
            if guess is not None:  # shift the previous plan by one segment
                guess = {
                    "v": np.append(guess["v"][1:], guess["v"][-1]),
                    "u": np.column_stack([guess["u"][:, 1:], guess["u"][:, -1:]]),
                    "E": np.append(guess["E"][1:], guess["E"][-1]),
                }
                guess["v"][0], guess["E"][0] = v, e_clamped
            else:
                guess = {
                    "v": ref.v[np.append(idx, kend)],
                    "u": np.vstack([ref.f_ice, ref.f_deploy, ref.f_harvest, ref.f_brake])[:, idx] / KN,
                    "E": ref.energy_mj[np.append(idx, kend)] - ref.energy_mj[k] + e_clamped,
                }
            if k + horizon <= n:  # horizon inside this lap
                h_left = reg.harvest_mj_per_lap - harv_lap - reserve(cum_h, k + horizon)
                d_left = reg.deploy_mj_per_lap - dep_lap - reserve(cum_d, k + horizon)
                h_next = d_next = 0.0
            else:  # horizon crosses the line
                h_left = reg.harvest_mj_per_lap - harv_lap
                d_left = reg.deploy_mj_per_lap - dep_lap
                h_next = reg.harvest_mj_per_lap - reserve(cum_h, k + horizon - n)
                d_next = reg.deploy_mj_per_lap - reserve(cum_d, k + horizon - n)
            u0, plan = mpc.solve(
                trk.kappa[idx],
                mask,
                v,
                e_clamped,
                float(ref.v[kend]),
                float(ref.energy_mj[kend]),
                float(ref.costate_e[kend - 1]),
                float(ref.costate_v2[kend - 1]),
                h_left,
                d_left,
                h_next,
                d_next,
                guess,
            )
            guess = plan
            ok, solve_s = plan["ok"], plan["solve_s"]
        else:
            # replay the offline force schedule against distance: on the nominal plant this
            # reproduces the optimum exactly; nothing reacts to the store or to model error
            u0 = np.array([ref.f_ice[k], ref.f_deploy[k], ref.f_harvest[k], ref.f_brake[k]])
            ok, solve_s = True, 0.0
        f_ice, f_d, f_h, f_b = (float(max(x, 0.0)) for x in u0)
        # BMS protection: no deploy from an empty window, no harvest into a full one
        if e_hat <= e_lo:
            f_d = 0.0
        if e_hat >= e_lo + reg.soc_window_mj:
            f_h = 0.0
        # --- plant: longitudinal dynamics with the true car, friction circle enforced
        fx_req = f_ice + f_d - f_h - f_b
        v_next, fx_applied, grip_violation = _plant_step(plant_car, v, fx_req, trk.kappa[k], ds)
        if fx_applied != fx_req:  # tyre saturated: every actuator delivers the same fraction
            scale = fx_applied / fx_req
            f_ice, f_d, f_h, f_b = f_ice * scale, f_d * scale, f_h * scale, f_b * scale
        vbar = 0.5 * (v + v_next)
        dt = ds / vbar
        # --- plant: energy store
        p_e = (f_d / eta_t - f_h * eta_t) * vbar
        z_new, v1, v2, i_true, v_term = _pack_step(
            pp, pocv, tf, z_true, v1, v2, p_e, dt, plant_pack.capacity_ah
        )
        # --- BMS: EKF on noisy pack voltage and current
        i_meas = i_true + mm.sigma_i * rng.standard_normal()
        y = v_term + mm.sigma_v * rng.standard_normal()
        Hk = bms.H(x_hat, i_meas, tf)
        S = float(Hk @ P @ Hk) + cfg.sigma_v**2
        K = P @ Hk / S
        x_hat = x_hat + K * (y - float(bms.h(x_hat, i_meas, tf)))
        P = (np.eye(bms.n) - np.outer(K, Hk)) @ P
        A = bms.A(dt, i_meas)
        x_hat = bms.f(x_hat, i_meas, dt, tf)
        P = A @ P @ A.T + bms.Qk(dt)
        harv_lap += f_h * eta_m * ds / 1e6  # regulation energy is metered at the MGU-K
        dep_lap += f_d / eta_m * ds / 1e6
        t_lap += dt
        rows.append(
            {
                "step": step,
                "lap": step // n + 1,
                "s_m": trk.s[k],
                "v_kph": 3.6 * v,
                "f_ice": f_ice,
                "f_deploy": f_d,
                "f_harvest": f_h,
                "f_brake": f_b,
                "p_mguk_kw": (f_d - f_h) * vbar / 1e3,
                "soc_true": z_true,
                "soc_hat": z_hat,
                "energy_true_mj": float(pack.energy_mj(z_true)),
                "energy_hat_mj": e_hat,
                "current_a": i_true,
                "v_term": v_term,
                "solve_ok": ok,
                "solve_s": solve_s,
                "grip_violation": grip_violation,
            }
        )
        z_true, v = z_new, v_next
    lap_rows.append(
        {
            "lap": laps,
            "lap_time_s": t_lap,
            "harvest_mj": harv_lap,
            "deploy_mj": dep_lap,
            "energy_start_mj": e_start_lap,
            "energy_end_mj": float(pack.energy_mj(z_true)),
        }
    )
    log = pd.DataFrame(rows)
    meta = {
        "solve_ms_median": 1e3 * float(log["solve_s"].median()),
        "solve_ms_p95": 1e3 * float(log["solve_s"].quantile(0.95)),
        "solve_fail_rate": float(1 - log["solve_ok"].mean()),
        "soc_rmse_pct": 100 * float(np.sqrt(np.mean((log.soc_hat - log.soc_true) ** 2))),
    }
    return ClosedLoopResult(log, pd.DataFrame(lap_rows), meta)
