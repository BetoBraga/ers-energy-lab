"""Regression tests on the shipped NASA subset: the headline numbers in the README."""

import numpy as np
import pytest

from erslab import estimation as est
from erslab import nasa
from erslab.battery import TEST, build_cell_model, validation_table


@pytest.fixture(scope="module")
def cell():
    return build_cell_model()


def test_shipped_tables_load():
    cap = nasa.load("RW4_capacity")
    assert cap["capacity_ah"].iloc[0] > 1.9
    assert cap["capacity_ah"].iloc[-1] < cap["capacity_ah"].iloc[0]  # the cell ages
    rw = nasa.load("RW4_rw002")
    assert {"time_s", "voltage_v", "current_a", "temperature_c", "capacity_ah"} <= set(rw.columns)
    assert rw.current_a.between(-0.01, 4.1).all()
    with pytest.raises(FileNotFoundError):
        nasa.load("does_not_exist")


def test_identified_parameters_are_physical(cell):
    p = cell.params
    assert 0.06 < p.r0 < 0.12
    assert p.tau1 < p.tau2
    assert 5 < p.activation_energy_kj_mol < 60


def test_thermal_model_generalises_to_unseen_cycles(cell):
    table = validation_table(cell).set_index("profile")
    fresh = [n for n in TEST if n != "RW4_rw400"]
    assert table.loc[fresh, "rmse_mv_thermal"].max() < 30
    same_cell = ["RW4_rw002", "RW4_rw003"]
    assert (table.loc[same_cell, "rmse_mv_thermal"] < table.loc[same_cell, "rmse_mv_isothermal"]).all()


def test_ekf_on_real_cycle_from_wrong_start(cell):
    prof = cell.profile("RW4_rw002")
    meas = est.corrupt(prof, 0.05, 0.02, 0.005, seed=1)
    out = est.run_ekf(cell.params, cell.ocv, meas, prof.capacity_ah, 0.6)
    m = est.metrics(prof.coulomb_soc(), out.soc.to_numpy(), prof.time_s)
    assert m["rmse_after_10min_pct"] < 1.5


def test_aged_cell_needs_resistance_tracking(cell):
    prof = cell.profile("RW4_rw400")
    meas = est.corrupt(prof, 0.05, 0.02, 0.005, seed=1)
    truth = prof.coulomb_soc()
    plain = est.run_ekf(cell.params, cell.ocv, meas, prof.capacity_ah, 0.6)
    joint = est.run_ekf(
        cell.params, cell.ocv, meas, prof.capacity_ah, 0.6, est.FilterConfig(estimate_r0=True)
    )
    e = [est.metrics(truth, r.soc.to_numpy(), prof.time_s)["rmse_after_10min_pct"] for r in (plain, joint)]
    assert e[1] < 2.5 < e[0]
    assert joint.r0.iloc[-1] > 1.2 * cell.params.r0
    assert np.isfinite(joint.nis).all()
