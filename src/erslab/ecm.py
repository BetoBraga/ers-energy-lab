"""Second-order Thevenin equivalent circuit model (2RC ECM) and its parameter identification.

Continuous time, with current ``i > 0`` on discharge::

    dz/dt   = -i / (3600 Q)                   state of charge, Q in Ah
    dv_j/dt = -v_j / tau_j + i / C_j          j = 1, 2   (tau_j = R_j C_j)
    v       = OCV(z) - R0 i - v_1 - v_2       terminal voltage

With the current held constant over a sample (zero-order hold) the RC states have the exact
discrete solution ``v_j[k+1] = a_j v_j[k] + R_j (1 - a_j) i[k]`` with ``a_j = exp(-dt / tau_j)``.

Resistances follow an Arrhenius law in cell temperature T (kelvin)::

    R(T) = R_ref * exp(beta * (1/T - 1/T_ref)),   beta = E_a / R_gas

which matters here: the random-walk cycles self-heat the cell to ~30 degC, while the pulse test
runs at ~20 degC, and an isothermal model fitted on one fails on the other.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from erslab.ocv import OCVCurve

T_REF_K = 298.15
GAS_CONSTANT = 8.314


@dataclass(frozen=True)
class ECMParams:
    r0: float  # ohmic resistance at T_ref (ohm)
    r1: float  # fast RC branch (charge transfer / double layer), ohm
    tau1: float  # s
    r2: float  # slow RC branch (solid-state diffusion), ohm
    tau2: float  # s
    beta: float = 0.0  # Arrhenius coefficient E_a / R (K); 0 means isothermal

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    def temp_factor(self, temperature_c: np.ndarray | float) -> np.ndarray:
        t = np.asarray(temperature_c, dtype=float) + 273.15
        return np.exp(self.beta * (1.0 / t - 1.0 / T_REF_K))

    @property
    def activation_energy_kj_mol(self) -> float:
        return self.beta * GAS_CONSTANT / 1e3

    def scaled(self, series: int, parallel: int, r_factor: float = 1.0) -> ECMParams:
        """Parameters of a pack of ``series`` x ``parallel`` identical cells (time constants unchanged)."""
        k = r_factor * series / parallel
        return ECMParams(self.r0 * k, self.r1 * k, self.tau1, self.r2 * k, self.tau2, self.beta)


@dataclass(frozen=True)
class Profile:
    """A measured current/voltage/temperature record plus the capacity it should be modelled with."""

    time_s: np.ndarray
    current_a: np.ndarray
    voltage_v: np.ndarray
    temperature_c: np.ndarray
    capacity_ah: float
    z0: float = 1.0

    @classmethod
    def from_frame(cls, df: pd.DataFrame, capacity_ah: float, z0: float = 1.0) -> Profile:
        return cls(
            df["time_s"].to_numpy(float),
            df["current_a"].to_numpy(float),
            df["voltage_v"].to_numpy(float),
            df["temperature_c"].to_numpy(float),
            capacity_ah,
            z0,
        )

    @property
    def dt(self) -> np.ndarray:
        return np.diff(self.time_s, append=self.time_s[-1])

    def coulomb_soc(self) -> np.ndarray:
        return coulomb_soc(self.time_s, self.current_a, self.capacity_ah, self.z0)


def coulomb_soc(time_s: np.ndarray, current_a: np.ndarray, capacity_ah: float, z0: float = 1.0) -> np.ndarray:
    """SoC by coulomb counting with zero-order-hold current (the reference 'truth' on lab data)."""
    dt = np.diff(time_s, append=time_s[-1])
    charge = np.concatenate([[0.0], np.cumsum(current_a * dt)[:-1]])
    return z0 - charge / (3600.0 * capacity_ah)


def _rc(i: np.ndarray, dt: np.ndarray, r: np.ndarray, tau: float) -> np.ndarray:
    a = np.exp(-dt / tau)
    gain = r * (1.0 - a) * i
    out = np.empty_like(i)
    x = 0.0
    for k in range(len(i)):
        out[k] = x
        x = a[k] * x + gain[k]
    return out


def predict_voltage(p: ECMParams, ocv: OCVCurve, prof: Profile) -> np.ndarray:
    """Open-loop voltage prediction for a measured current profile (no feedback from voltage)."""
    f = p.temp_factor(prof.temperature_c)
    i, dt = prof.current_a, prof.dt
    v1 = _rc(i, dt, p.r1 * f, p.tau1)
    v2 = _rc(i, dt, p.r2 * f, p.tau2)
    return ocv(prof.coulomb_soc()) - p.r0 * f * i - v1 - v2


def identify(
    profiles: Sequence[Profile],
    ocv: OCVCurve,
    thermal: bool = True,
    x0: ECMParams | None = None,
) -> tuple[ECMParams, dict[str, float]]:
    """Fit (R0, R1, tau1, R2, tau2[, beta]) by nonlinear least squares on terminal voltage.

    * Several profiles are fitted jointly; each is weighted by 1/sqrt(n) so a long pulse test
      does not drown out a shorter dynamic cycle.
    * Resistances and time constants are optimised in log space (positive, well scaled across
      five orders of magnitude). tau2 = tau1 + exp(.) keeps the branches ordered.
    * Relative standard errors come from the Gauss-Newton covariance (J^T J)^-1 s^2.
    """
    x0 = x0 or ECMParams(0.08, 0.03, 30.0, 0.03, 300.0, 1500.0)
    th0 = list(np.log([x0.r0, x0.r1, x0.tau1, x0.r2, x0.tau2 - x0.tau1]))
    lo = list(np.log([1e-4, 1e-4, 1.0, 1e-4, 10.0]))
    hi = list(np.log([1.0, 1.0, 300.0, 1.0, 3600.0]))
    if thermal:
        th0.append(x0.beta / 1e3)
        lo.append(0.0)
        hi.append(10.0)

    def unpack(th: np.ndarray) -> ECMParams:
        r0, r1, tau1, r2, dtau = np.exp(th[:5])
        beta = 1e3 * th[5] if thermal else 0.0
        return ECMParams(float(r0), float(r1), float(tau1), float(r2), float(tau1 + dtau), float(beta))

    def resid(th: np.ndarray) -> np.ndarray:
        p = unpack(th)
        return np.concatenate(
            [(predict_voltage(p, ocv, pr) - pr.voltage_v) / np.sqrt(len(pr.time_s)) for pr in profiles]
        )

    th0a = np.clip(th0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    sol = least_squares(resid, th0a, bounds=(lo, hi), x_scale="jac")
    p = unpack(sol.x)
    raw = np.concatenate([predict_voltage(p, ocv, pr) - pr.voltage_v for pr in profiles])
    n = len(raw)
    s2 = float(raw @ raw) / max(n - len(sol.x), 1)
    jac = (
        sol.jac
        * np.sqrt(np.repeat([len(pr.time_s) for pr in profiles], [len(pr.time_s) for pr in profiles]))[
            :, None
        ]
    )
    try:
        se = np.sqrt(np.diag(np.linalg.inv(jac.T @ jac) * s2))
    except np.linalg.LinAlgError:
        se = np.full(len(sol.x), np.nan)
    names = ["r0", "r1", "tau1", "r2", "dtau", "beta_kK"][: len(sol.x)]
    stats = {"rmse_mv": 1e3 * float(np.sqrt(np.mean(raw**2))), "n": float(n)}
    stats.update({f"se_{k}": float(v) for k, v in zip(names, se, strict=True)})
    return p, stats


def rmse_mv(p: ECMParams, ocv: OCVCurve, prof: Profile) -> float:
    e = predict_voltage(p, ocv, prof) - prof.voltage_v
    return 1e3 * float(np.sqrt(np.mean(e**2)))
