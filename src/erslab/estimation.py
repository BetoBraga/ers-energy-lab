"""State-of-charge estimation: coulomb counting, voltage look-up, EKF and UKF.

State ``x = [z, v1, v2]``, optionally augmented with random-walk states for the ohmic
resistance ``R0`` and the inverse capacity ``1/Q`` (joint estimation), which lets the filter
follow an ageing cell whose parameters no longer match the ones identified when it was new.
With ZOH current ``i_k``::

    x[k+1] = A_k x[k] + B_k i_k + w_k          w ~ N(0, Q_k)
    y_k    = OCV(z_k) - R0 f(T_k) i_k - v1 - v2 + n_k,   n ~ N(0, r)

A_k = diag(1, a1, a2) and B_k = [-dt/(3600 Q), R1 f (1-a1), R2 f (1-a2)]. The dynamics are
linear, the measurement is not: the EKF linearises it with H = [dOCV/dz, -1, -1, (-f i)], the
UKF propagates 2n+1 sigma points through it instead. Current-sensor noise enters the SoC
state, so its process variance is ``(sigma_i dt / 3600 Q)^2``.

Filter consistency is checked with the normalised innovation squared NIS = e^2 / S, whose
expected value is 1 for a scalar measurement when the noise model is honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from erslab.ecm import ECMParams, Profile
from erslab.ocv import OCVCurve


@dataclass
class FilterConfig:
    sigma_v: float = 0.010  # voltage measurement + model error (V)
    sigma_i: float = 0.025  # current sensor noise (A)
    sigma_rc: float = 2e-4  # RC-state process noise per step (V)
    sigma_z0: float = 0.30  # initial SoC uncertainty
    estimate_r0: bool = False
    sigma_r0_walk: float = 2e-5  # R0 random walk per step (ohm)
    sigma_r00: float = 0.02  # initial R0 uncertainty (ohm)
    estimate_capacity: bool = False
    sigma_qinv_walk: float = 1e-5  # 1/Q random walk per step (1/Ah)
    sigma_qinv0: float = 0.15  # initial 1/Q uncertainty (1/Ah)


@dataclass
class _Model:
    p: ECMParams
    ocv: OCVCurve
    q_ah: float
    cfg: FilterConfig = field(default_factory=FilterConfig)

    def __post_init__(self) -> None:
        self.i_r0 = 3 if self.cfg.estimate_r0 else None
        self.i_q = (3 + int(self.cfg.estimate_r0)) if self.cfg.estimate_capacity else None
        self.n = 3 + int(self.cfg.estimate_r0) + int(self.cfg.estimate_capacity)

    def qinv(self, x: np.ndarray) -> np.ndarray | float:
        return x[self.i_q] if self.i_q is not None else 1.0 / self.q_ah

    def r0(self, x: np.ndarray) -> np.ndarray | float:
        return x[self.i_r0] if self.i_r0 is not None else self.p.r0

    def f(self, x: np.ndarray, i: float, dt: float, tf: float) -> np.ndarray:
        """Process model; works on a single state (n,) or a set of sigma points (n, m)."""
        a1, a2 = np.exp(-dt / self.p.tau1), np.exp(-dt / self.p.tau2)
        out = np.array(x, dtype=float, copy=True)
        out[0] = x[0] - i * dt / 3600.0 * self.qinv(x)
        out[1] = a1 * x[1] + self.p.r1 * tf * (1 - a1) * i
        out[2] = a2 * x[2] + self.p.r2 * tf * (1 - a2) * i
        return out

    def A(self, dt: float, i: float) -> np.ndarray:
        A = np.eye(self.n)
        A[1, 1] = np.exp(-dt / self.p.tau1)
        A[2, 2] = np.exp(-dt / self.p.tau2)
        if self.i_q is not None:
            A[0, self.i_q] = -i * dt / 3600.0
        return A

    def h(self, x: np.ndarray, i: float, tf: float) -> np.ndarray:
        return self.ocv(x[0]) - self.r0(x) * tf * i - x[1] - x[2]

    def H(self, x: np.ndarray, i: float, tf: float) -> np.ndarray:
        H = np.zeros(self.n)
        H[:3] = [float(self.ocv.slope(x[0])), -1.0, -1.0]
        if self.i_r0 is not None:
            H[self.i_r0] = -tf * i
        return H

    def Qk(self, dt: float) -> np.ndarray:
        c = self.cfg
        d = [(c.sigma_i * dt / (3600.0 * self.q_ah)) ** 2, c.sigma_rc**2, c.sigma_rc**2]
        if self.i_r0 is not None:
            d.append(c.sigma_r0_walk**2)
        if self.i_q is not None:
            d.append(c.sigma_qinv_walk**2)
        return np.diag(d)

    def x0(self, z0: float) -> tuple[np.ndarray, np.ndarray]:
        x = [z0, 0.0, 0.0]
        P = [self.cfg.sigma_z0**2, 1e-4, 1e-4]
        if self.i_r0 is not None:
            x.append(self.p.r0)
            P.append(self.cfg.sigma_r00**2)
        if self.i_q is not None:
            x.append(1.0 / self.q_ah)
            P.append(self.cfg.sigma_qinv0**2)
        return np.array(x), np.diag(P)


def _result(prof: Profile, out: np.ndarray) -> pd.DataFrame:
    cols = ["soc", "soc_sd", "nis", "r0", "capacity_ah"]
    df = pd.DataFrame(out, columns=cols)
    df.insert(0, "time_s", prof.time_s)
    return df


def run_ekf(
    p: ECMParams, ocv: OCVCurve, prof: Profile, q_ah: float, z0: float, cfg: FilterConfig | None = None
) -> pd.DataFrame:
    """Extended Kalman filter over a measured profile. ``q_ah`` is the capacity the BMS believes."""
    m = _Model(p, ocv, q_ah, cfg or FilterConfig())
    x, P = m.x0(z0)
    n = len(prof.time_s)
    out = np.empty((n, 5))
    tfs = p.temp_factor(prof.temperature_c)
    dts = prof.dt
    rv = m.cfg.sigma_v**2
    for k in range(n):
        i, tf = prof.current_a[k], float(tfs[k])
        # measurement update
        Hk = m.H(x, i, tf)
        e = prof.voltage_v[k] - float(m.h(x, i, tf))
        S = float(Hk @ P @ Hk) + rv
        K = P @ Hk / S
        x = x + K * e
        P = (np.eye(m.n) - np.outer(K, Hk)) @ P
        P = 0.5 * (P + P.T)
        out[k] = (x[0], np.sqrt(P[0, 0]), e * e / S, m.r0(x), 1.0 / m.qinv(x))
        # time update
        A = m.A(dts[k], i)
        x = m.f(x, i, dts[k], tf)
        P = A @ P @ A.T + m.Qk(dts[k])
    return _result(prof, out)


def run_ukf(
    p: ECMParams,
    ocv: OCVCurve,
    prof: Profile,
    q_ah: float,
    z0: float,
    cfg: FilterConfig | None = None,
    alpha: float = 0.5,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> pd.DataFrame:
    """Unscented Kalman filter (scaled sigma points, Van der Merwe weights)."""
    m = _Model(p, ocv, q_ah, cfg or FilterConfig())
    x, P = m.x0(z0)
    nx = m.n
    lam = alpha**2 * (nx + kappa) - nx
    wm = np.full(2 * nx + 1, 0.5 / (nx + lam))
    wc = wm.copy()
    wm[0] = lam / (nx + lam)
    wc[0] = wm[0] + (1 - alpha**2 + beta)
    n = len(prof.time_s)
    out = np.empty((n, 5))
    tfs = p.temp_factor(prof.temperature_c)
    dts = prof.dt
    rv = m.cfg.sigma_v**2

    def sigma(x: np.ndarray, P: np.ndarray) -> np.ndarray:
        L = np.linalg.cholesky((nx + lam) * P + 1e-12 * np.eye(nx))
        return np.column_stack([x, x[:, None] + L, x[:, None] - L])

    for k in range(n):
        i, tf = prof.current_a[k], float(tfs[k])
        X = sigma(x, P)
        Y = m.h(X, i, tf)
        yhat = float(wm @ Y)
        S = float(wc @ (Y - yhat) ** 2) + rv
        Pxy = (X - x[:, None]) @ (wc * (Y - yhat))
        K = Pxy / S
        e = prof.voltage_v[k] - yhat
        x = x + K * e
        P = P - np.outer(K, K) * S
        P = 0.5 * (P + P.T)
        out[k] = (x[0], np.sqrt(max(P[0, 0], 0.0)), e * e / S, m.r0(x), 1.0 / m.qinv(x))
        # the process model is linear, so the time update is exact without sigma points
        A = m.A(dts[k], i)
        x = m.f(x, i, dts[k], tf)
        P = A @ P @ A.T + m.Qk(dts[k])
    return _result(prof, out)


def coulomb_counting(prof: Profile, q_ah: float, z0: float) -> np.ndarray:
    dt = prof.dt
    return z0 - np.concatenate([[0.0], np.cumsum(prof.current_a * dt)[:-1]]) / (3600.0 * q_ah)


def voltage_lookup(p: ECMParams, ocv: OCVCurve, prof: Profile) -> np.ndarray:
    """Invert OCV after removing only the ohmic drop: cheap, memoryless and biased under load."""
    f = p.temp_factor(prof.temperature_c)
    return np.asarray(ocv.inverse(prof.voltage_v + p.r0 * f * prof.current_a))


def corrupt(prof: Profile, bias_a: float, sigma_i: float, sigma_v: float, seed: int = 0) -> Profile:
    """What a BMS would actually see: biased, noisy current and noisy voltage."""
    rng = np.random.default_rng(seed)
    n = len(prof.time_s)
    return Profile(
        prof.time_s,
        prof.current_a + bias_a + sigma_i * rng.standard_normal(n),
        prof.voltage_v + sigma_v * rng.standard_normal(n),
        prof.temperature_c,
        prof.capacity_ah,
        prof.z0,
    )


def metrics(truth: np.ndarray, est: np.ndarray, time_s: np.ndarray, band: float = 0.02) -> dict[str, float]:
    err = est - truth
    outside = np.flatnonzero(np.abs(err) > band)
    t_conv = (
        float(time_s[outside[-1] + 1] - time_s[0])
        if outside.size and outside[-1] + 1 < len(time_s)
        else (float("nan") if outside.size else 0.0)
    )
    settled = time_s - time_s[0] > 600.0
    return {
        "rmse_pct": 100 * float(np.sqrt(np.mean(err**2))),
        "rmse_after_10min_pct": 100 * float(np.sqrt(np.mean(err[settled] ** 2))),
        "max_after_10min_pct": 100 * float(np.max(np.abs(err[settled]))),
        "final_err_pct": 100 * float(err[-1]),
        "t_converge_s": t_conv,
    }
