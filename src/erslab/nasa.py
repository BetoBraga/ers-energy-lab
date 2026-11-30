"""Loader for the NASA Ames *Randomized Battery Usage* data set (random-walk 18650 cells).

The raw data are MATLAB structs with one entry per charge, discharge or rest *step*. This module
turns them into tidy tables and extracts the compact subset that ships with the repository:

* ``ocv``      : the 0.04 A (about C/50) discharge, a near-equilibrium open-circuit-voltage curve
* ``pulse``    : the first pulsed-load discharge (1 A for 10 min, 20 min rest, repeated to empty)
* ``rw_<k>``   : complete random-walk discharges (0.5 A to 4 A, 5 min per level) from full charge
* ``capacity`` : capacity measured on every reference discharge, i.e. the cell's ageing curve

Source: B. Bole, C. Kulkarni, M. Daigle, "Randomized Battery Usage Data Set", NASA Ames Prognostics
Data Repository. Sign convention used everywhere in this package: current > 0 is discharge.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "nasa_rw"
RAW_URL = "https://phm-datasets.s3.amazonaws.com/NASA/11.+Randomized+Battery+Usage+Data+Set.zip"


@dataclass(frozen=True)
class Step:
    comment: str
    kind: str
    time: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    temperature: np.ndarray
    date: str


def load_mat(path: str | Path) -> list[Step]:
    """Read one ``RWx.mat`` file into a list of steps."""
    from scipy.io import loadmat

    raw = loadmat(str(path), squeeze_me=True, struct_as_record=False)["data"]
    steps = []
    for s in raw.step:
        steps.append(
            Step(
                comment=str(s.comment),
                kind=str(s.type),
                time=np.atleast_1d(np.asarray(s.time, dtype=float)),
                voltage=np.atleast_1d(np.asarray(s.voltage, dtype=float)),
                current=np.atleast_1d(np.asarray(s.current, dtype=float)),
                temperature=np.atleast_1d(np.asarray(s.temperature, dtype=float)),
                date=str(s.date),
            )
        )
    return steps


def _frame(steps: list[Step]) -> pd.DataFrame:
    parts = [
        pd.DataFrame(
            {
                "time_s": s.time,
                "voltage_v": s.voltage,
                "current_a": s.current,
                "temperature_c": s.temperature,
                "step": s.comment,
            }
        )
        for s in steps
        if s.time.size
    ]
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates("time_s", keep="last").sort_values("time_s", ignore_index=True)
    df["time_s"] -= df["time_s"].iloc[0]
    return df


def capacity_curve(steps: list[Step]) -> pd.DataFrame:
    """Capacity (Ah) of every reference discharge, integrated with the trapezoid rule."""
    rows = []
    for i, s in enumerate(steps):
        if s.comment == "reference discharge" and s.time.size > 10:
            ah = float(np.trapezoid(s.current, s.time) / 3600.0)
            rows.append({"step_index": i, "date": s.date, "time_s": s.time[0], "capacity_ah": ah})
    return pd.DataFrame(rows)


def ocv_discharge(steps: list[Step], every_s: float = 30.0) -> pd.DataFrame:
    s = next(s for s in steps if s.comment == "low current discharge at 0.04A")
    df = _frame([s])
    keep = np.unique(np.searchsorted(df["time_s"].to_numpy(), np.arange(0, df.time_s.max(), every_s)))
    return df.iloc[keep].reset_index(drop=True)


def first_pulse_sequence(steps: list[Step]) -> pd.DataFrame:
    """The first contiguous run of pulsed-load steps, starting from a full, rested cell."""
    start = next(i for i, s in enumerate(steps) if s.comment.startswith("pulsed load"))
    stop = start
    while stop < len(steps) and steps[stop].comment.startswith("pulsed load"):
        stop += 1
    return _frame(steps[start:stop])


def random_walk_cycles(steps: list[Step]) -> list[tuple[int, pd.DataFrame]]:
    """Complete random-walk discharges that start right after a full charge.

    Returns ``(index of the first step, frame)`` pairs. A cycle runs from the end of a
    "charge (after random walk discharge)" step up to the next charge of any kind.
    """
    cycles = []
    i = 0
    while i < len(steps):
        if steps[i].comment == "charge (after random walk discharge)":
            j = i + 1
            while j < len(steps) and steps[j].comment in ("rest (random walk)", "discharge (random walk)"):
                j += 1
            if j - i > 10:
                cycles.append((i + 1, _frame(steps[i + 1 : j])))
            i = j
        else:
            i += 1
    return cycles


def nearest_capacity(capacity: pd.DataFrame, step_index: int) -> float:
    """Capacity from the reference discharge closest (in step order) to ``step_index``."""
    k = int(np.argmin(np.abs(capacity["step_index"].to_numpy() - step_index)))
    return float(capacity["capacity_ah"].iloc[k])


def extract_subset(mat_path: str | Path, out_dir: str | Path, cycles: tuple[int, ...]) -> None:
    """Write the compact CSV subset used by the analysis and tests."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cell = Path(mat_path).stem
    steps = load_mat(mat_path)
    cap = capacity_curve(steps)
    cap.to_csv(out / f"{cell}_capacity.csv", index=False)
    ocv_discharge(steps).to_csv(out / f"{cell}_ocv.csv.gz", index=False, float_format="%.5g")
    first_pulse_sequence(steps).to_csv(out / f"{cell}_pulse.csv.gz", index=False, float_format="%.5g")
    rw = random_walk_cycles(steps)
    for k in cycles:
        idx, df = rw[k]
        df["capacity_ah"] = nearest_capacity(cap, idx)
        df.to_csv(out / f"{cell}_rw{k:03d}.csv.gz", index=False, float_format="%.5g")


def load(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load one shipped table, e.g. ``load("RW4_pulse")`` or ``load("RW4_rw001")``."""
    for suffix in (".csv.gz", ".csv"):
        p = data_dir / f"{name}{suffix}"
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(f"{name} not found in {data_dir}")
