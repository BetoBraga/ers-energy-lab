"""Car, power-unit regulation and energy-store (battery pack) parameters.

All numbers are public-domain order-of-magnitude values for a current F1 car, not any team's
data. The two regulation sets capture the headline energy rules of the MGU-K hybrid eras:

* ``REG_2025`` (2014-2025 style): MGU-K limited to 120 kW, at most 2 MJ per lap harvested by
  the MGU-K and 4 MJ per lap deployed from the energy store to the MGU-K. The MGU-H is not
  modelled, so here the 2 MJ harvest limit is binding and the lap must be energy neutral.
* ``REG_2026`` (2026 style): MGU-K raised to 350 kW, MGU-H removed, up to 8.5 MJ per lap
  harvested, combustion engine reduced to roughly 400 kW. Energy-store state-of-charge
  swing is limited by the usable window of the pack.

The figures are approximations meant to show *how* the optimal strategy changes with the
rules; the regulations contain more detail (e.g. speed-dependent MGU-K power limits) that can
be added as further constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from erslab.ecm import ECMParams
from erslab.ocv import OCVCurve

G = 9.81


@dataclass(frozen=True)
class Car:
    mass_kg: float = 850.0  # 798 kg minimum plus driver ballast and part fuel load
    cda_m2: float = 1.10  # drag area
    cla_m2: float = 4.00  # downforce area
    mu: float = 1.75  # tyre-road friction (lateral and longitudinal, friction circle)
    crr: float = 0.012  # rolling resistance
    rho: float = 1.20  # air density (kg/m^3)
    v_min: float = 15.0  # numerical floor on speed (m/s)

    def drag(self, v2: np.ndarray | float) -> np.ndarray | float:
        return 0.5 * self.rho * self.cda_m2 * v2

    def normal_load(self, v2: np.ndarray | float) -> np.ndarray | float:
        return self.mass_kg * G + 0.5 * self.rho * self.cla_m2 * v2

    def corner_speed(self, kappa: np.ndarray) -> np.ndarray:
        """Steady-state cornering speed with downforce: m v^2 |k| = mu (m g + q ClA v^2)."""
        k = np.abs(kappa)
        denom = self.mass_kg * k - self.mu * 0.5 * self.rho * self.cla_m2
        with np.errstate(divide="ignore"):
            v2 = np.where(denom > 0, self.mu * self.mass_kg * G / np.maximum(denom, 1e-12), np.inf)
        return np.sqrt(v2)


@dataclass(frozen=True)
class Regulation:
    name: str
    p_ice_w: float  # combustion engine power at the crank
    p_mguk_w: float  # MGU-K power limit (both directions)
    harvest_mj_per_lap: float  # MGU-K -> energy store
    deploy_mj_per_lap: float  # energy store -> MGU-K
    soc_window_mj: float  # usable energy swing of the store
    eta_motor: float = 0.95  # MGU-K + inverter efficiency, each direction


REG_2025 = Regulation("2014-25 style", 560e3, 120e3, 2.0, 4.0, 4.0)
REG_2026 = Regulation("2026 style", 400e3, 350e3, 8.5, np.inf, 4.0)
REGULATIONS = {"2025": REG_2025, "2026": REG_2026}


@dataclass(frozen=True)
class Pack:
    """Energy store built from the NASA-identified cell model.

    The OCV curve shape and the RC time constants come from the NASA 18650 identification;
    the DC resistance is set to a value representative of a high-power racing pack (public
    data for F1 energy stores do not exist), keeping the cell's split between R0, R1 and R2.
    """

    cell: ECMParams
    cell_ocv: OCVCurve
    series: int = 200
    capacity_ah: float = 2.1
    r_dc_ohm: float = 0.06  # pack DC resistance (R0 + R1 + R2) at T_ref
    temperature_c: float = 45.0
    soc_min: float = 0.15

    @property
    def params(self) -> ECMParams:
        c = self.cell
        k = self.r_dc_ohm / (c.r0 + c.r1 + c.r2)
        return ECMParams(c.r0 * k, c.r1 * k, c.tau1, c.r2 * k, c.tau2, c.beta)

    @property
    def ocv(self) -> OCVCurve:
        return OCVCurve(self.cell_ocv.soc, self.series * self.cell_ocv.ocv, self.capacity_ah)

    @property
    def v_nominal(self) -> float:
        return float(self.ocv(0.6))

    @property
    def r_effective(self) -> float:
        """Resistance seen by sub-second power pulses (ohmic + fast branch), temperature-corrected."""
        p = self.params
        return float((p.r0 + p.r1 * 0.3) * p.temp_factor(self.temperature_c))

    def energy_mj(self, soc: np.ndarray | float) -> np.ndarray:
        """Stored energy above ``soc_min`` (MJ), = 3600 Q * integral of OCV dz (negative below it)."""
        z = np.atleast_1d(np.asarray(soc, dtype=float))
        grid = np.linspace(0.0, 1.0, 501)
        mid = 0.5 * (self.ocv(grid[1:]) + self.ocv(grid[:-1]))
        e = np.concatenate([[0.0], np.cumsum(np.diff(grid) * mid)]) * 3600.0 * self.capacity_ah / 1e6
        e -= np.interp(self.soc_min, grid, e)
        out = np.interp(z, grid, e)
        return out if np.ndim(soc) else out[0]

    def soc_from_energy(self, e_mj: float) -> float:
        grid = np.linspace(0.0, 1.0, 501)
        return float(np.interp(e_mj, self.energy_mj(grid), grid))

    def with_resistance(self, factor: float) -> Pack:
        return replace(self, r_dc_ohm=self.r_dc_ohm * factor)
