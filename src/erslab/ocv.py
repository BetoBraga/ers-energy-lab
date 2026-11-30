"""Open-circuit-voltage curve OCV(SoC) from a near-equilibrium (C/50) discharge.

At 0.04 A the polarisation of an 18650 cell is a few millivolts, so terminal voltage plus the
ohmic drop is a good estimate of the equilibrium voltage. The curve is stored as a monotone
piecewise-cubic Hermite interpolant (PCHIP): it is smooth (C1), never overshoots the data and
its derivative dOCV/dSoC, needed for the EKF Jacobian, is available in closed form.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator


@dataclass
class OCVCurve:
    soc: np.ndarray
    ocv: np.ndarray
    capacity_ah: float

    def __post_init__(self) -> None:
        self._f = PchipInterpolator(self.soc, self.ocv, extrapolate=True)
        self._df = self._f.derivative()

    def __call__(self, soc: np.ndarray | float) -> np.ndarray:
        """OCV, extended linearly outside [0, 1] so that a filter estimate that overshoots
        still sees a consistent value *and* slope (clipping would flatten the measurement
        function while its Jacobian stays non-zero, and the EKF can stall there)."""
        z = np.asarray(soc, dtype=float)
        zc = np.clip(z, 0.0, 1.0)
        return np.asarray(self._f(zc) + self._df(zc) * (z - zc))

    def slope(self, soc: np.ndarray | float) -> np.ndarray:
        """dOCV/dSoC in volts per unit SoC."""
        return np.asarray(self._df(np.clip(soc, 0.0, 1.0)))

    def inverse(self, v: np.ndarray | float) -> np.ndarray:
        """SoC that gives open-circuit voltage ``v`` (the 'voltage lookup' estimator)."""
        return np.interp(v, self.ocv, self.soc)

    def energy_wh(self, soc_lo: float, soc_hi: float, n: int = 400) -> float:
        """Energy stored between two SoC levels: Q * integral of OCV dSoC (Wh, one cell)."""
        s = np.linspace(soc_lo, soc_hi, n)
        return float(self.capacity_ah * np.trapezoid(self(s), s))


def fit_ocv(df: pd.DataFrame, r0_ohm: float = 0.07, n_grid: int = 101) -> OCVCurve:
    """Build OCV(SoC) from a low-current discharge table (``time_s``, ``voltage_v``, ``current_a``).

    SoC is defined by coulomb counting over the whole discharge: 1 at 4.2 V, 0 at 3.2 V.
    """
    t = df["time_s"].to_numpy()
    i = df["current_a"].to_numpy()
    v = df["voltage_v"].to_numpy() + r0_ohm * i
    ah = cumulative_trapezoid(i, t, initial=0.0) / 3600.0
    q = float(ah[-1])
    soc = 1.0 - ah / q
    grid = np.linspace(0.0, 1.0, n_grid)
    order = np.argsort(soc)
    ocv = np.interp(grid, soc[order], v[order])
    # enforce strict monotonicity (measurement noise can create tiny inversions)
    ocv = np.maximum.accumulate(ocv + 1e-6 * np.arange(n_grid))
    return OCVCurve(grid, ocv, q)
