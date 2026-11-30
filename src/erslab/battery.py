"""End-to-end battery pipeline on the shipped NASA subset: OCV, ECM identification, validation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from erslab import nasa
from erslab.ecm import ECMParams, Profile, identify, rmse_mv
from erslab.ocv import OCVCurve, fit_ocv

TRAIN = ("RW4_pulse", "RW4_rw001")
TEST = ("RW4_rw002", "RW4_rw003", "RW3_rw001", "RW3_rw002", "RW4_rw400")


@dataclass
class CellModel:
    ocv: OCVCurve
    params: ECMParams
    isothermal: ECMParams
    fit_stats: dict[str, float]
    q_ref0_ah: float  # first reference-discharge capacity of the identification cell

    def profile(self, name: str) -> Profile:
        """A shipped table as a Profile, with capacity scaled by the cell's measured ageing.

        Capacity on the OCV (C/50) scale is ``Q_ocv * Q_ref(t) / Q_ref(0)``: the reference
        discharge (1 A) gives the ageing ratio, the slow discharge gives the absolute value.
        """
        df = nasa.load(name)
        cell = name.split("_")[0]
        q0 = float(nasa.load(f"{cell}_capacity")["capacity_ah"].iloc[0])
        ratio = float(df["capacity_ah"].iloc[0]) / q0 if "capacity_ah" in df else 1.0
        q_ocv = fit_ocv(nasa.load(f"{cell}_ocv")).capacity_ah if cell != "RW4" else self.ocv.capacity_ah
        return Profile.from_frame(df, q_ocv * ratio)


def build_cell_model() -> CellModel:
    ocv = fit_ocv(nasa.load("RW4_ocv"))
    q0 = float(nasa.load("RW4_capacity")["capacity_ah"].iloc[0])
    tmp = CellModel(ocv, ECMParams(0, 0, 1, 0, 2), ECMParams(0, 0, 1, 0, 2), {}, q0)
    train = [tmp.profile(n) for n in TRAIN]
    params, stats = identify(train, ocv, thermal=True)
    iso, _ = identify(train, ocv, thermal=False)
    return CellModel(ocv, params, iso, stats, q0)


def validation_table(model: CellModel) -> pd.DataFrame:
    rows = []
    for name in TRAIN + TEST:
        prof = model.profile(name)
        rows.append(
            {
                "profile": name,
                "split": "train" if name in TRAIN else "test",
                "rmse_mv_thermal": rmse_mv(model.params, model.ocv, prof),
                "rmse_mv_isothermal": rmse_mv(model.isothermal, model.ocv, prof),
                "mean_temp_c": float(prof.temperature_c.mean()),
                "capacity_ah": prof.capacity_ah,
            }
        )
    return pd.DataFrame(rows)
