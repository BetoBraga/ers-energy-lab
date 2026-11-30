"""Circuit geometry: a closed racing line resampled on a uniform distance grid with curvature.

Race lines come from the TUM racetrack database (minimum-curvature lines computed from
OpenStreetMap centre lines and satellite track widths, LGPL-3.0):
https://github.com/TUMFTM/racetrack-database. Files are downloaded once and cached.

Curvature of a planar curve parameterised by arc length s::

    kappa(s) = x'(s) y''(s) - y'(s) x''(s)

computed from a periodic cubic spline and lightly smoothed with a circular Gaussian kernel,
because second derivatives of GPS-derived geometry are noisy and the speed limit in a corner
scales with 1/sqrt(kappa).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

TUM_URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/racelines/{name}.csv"
CACHE_DIR = Path(os.environ.get("ERSLAB_CACHE", Path.home() / ".cache" / "erslab"))


@dataclass(frozen=True)
class Track:
    name: str
    s: np.ndarray  # distance at the start of each segment (m), s[0] = 0
    ds: float  # segment length (m)
    kappa: np.ndarray  # signed curvature (1/m)
    x: np.ndarray
    y: np.ndarray

    @property
    def length(self) -> float:
        return float(self.ds * len(self.s))

    @property
    def n(self) -> int:
        return len(self.s)

    def rotate(self, start_m: float) -> Track:
        """Same circuit, with distance measured from ``start_m`` (e.g. the start of a straight)."""
        k = round(start_m / self.ds) % self.n
        r = lambda a: np.roll(a, -k)  # noqa: E731
        return Track(self.name, self.s, self.ds, r(self.kappa), r(self.x), r(self.y))


def from_xy(name: str, x: np.ndarray, y: np.ndarray, ds: float = 10.0, smooth_m: float = 15.0) -> Track:
    """Resample a closed polyline to spacing ``ds`` and compute its curvature."""
    xy = np.column_stack([x, y])
    if np.hypot(*(xy[0] - xy[-1])) > 1e-6:
        xy = np.vstack([xy, xy[:1]])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    u = np.concatenate([[0.0], np.cumsum(seg)])
    sx = CubicSpline(u, xy[:, 0], bc_type="periodic")
    sy = CubicSpline(u, xy[:, 1], bc_type="periodic")
    # second pass on the spline's own arc length so the grid is uniform in true distance
    fine = np.linspace(0, u[-1], 20 * len(u))
    speed = np.hypot(sx(fine, 1), sy(fine, 1))
    arc = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(fine))])
    n = round(arc[-1] / ds)
    ds_true = arc[-1] / n
    s = np.arange(n) * ds_true
    uu = np.interp(s, arc, fine)
    dx, dy = sx(uu, 1), sy(uu, 1)
    ddx, ddy = sx(uu, 2), sy(uu, 2)
    kappa = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
    kappa = gaussian_filter1d(kappa, smooth_m / ds_true, mode="wrap")
    return Track(name, s, float(ds_true), kappa, sx(uu), sy(uu))


def load_tum(name: str, ds: float = 10.0, cache_dir: Path = CACHE_DIR) -> Track:
    """Load a TUM race line (``Monza``, ``Spa``, ``Silverstone``, ``Sakhir``, ...)."""
    path = cache_dir / f"{name}.csv"
    if not path.exists():
        import httpx

        r = httpx.get(TUM_URL.format(name=name), timeout=30.0, follow_redirects=True)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
    data = np.loadtxt(path, delimiter=",", comments="#")
    return from_xy(name, data[:, 0], data[:, 1], ds)


def stadium(straight_m: float = 900.0, radius_m: float = 60.0, ds: float = 10.0) -> Track:
    """Synthetic two-straight oval (used by tests: no network, known analytic answers)."""
    t = np.linspace(0, np.pi, 200, endpoint=False)
    right = np.column_stack([straight_m / 2 + radius_m * np.sin(t), radius_m * np.cos(t)])
    left = np.column_stack([-straight_m / 2 - radius_m * np.sin(t), -radius_m * np.cos(t)])
    top = np.column_stack(
        [np.linspace(-straight_m / 2, straight_m / 2, 90, endpoint=False), np.full(90, radius_m)]
    )
    bottom = np.column_stack(
        [np.linspace(straight_m / 2, -straight_m / 2, 90, endpoint=False), np.full(90, -radius_m)]
    )
    xy = np.vstack([top, right, bottom, left])
    return from_xy("Stadium", xy[:, 0], xy[:, 1], ds, smooth_m=5.0)
