import numpy as np
import pytest
from conftest import random_walk_profile, synthesize

from erslab import estimation as est


@pytest.fixture(scope="module")
def case(ocv, params):
    prof = synthesize(params, ocv, random_walk_profile(3, minutes=50))
    meas = est.corrupt(prof, bias_a=0.03, sigma_i=0.02, sigma_v=0.005, seed=2)
    return prof, meas


@pytest.mark.parametrize("runner", [est.run_ekf, est.run_ukf])
def test_filters_converge_from_wrong_initial_soc(ocv, params, case, runner):
    prof, meas = case
    out = runner(params, ocv, meas, prof.capacity_ah, z0=0.6)
    m = est.metrics(prof.coulomb_soc(), out.soc.to_numpy(), prof.time_s)
    assert m["rmse_after_10min_pct"] < 1.0
    assert m["t_converge_s"] < 600
    # the reported uncertainty shrinks from the 30% prior to well under 2%
    assert out.soc_sd.iloc[-1] < 0.02


def test_nis_is_consistent_when_noise_model_is_honest(ocv, params, case):
    prof, _ = case
    meas = est.corrupt(prof, bias_a=0.0, sigma_i=0.0, sigma_v=0.01, seed=5)
    cfg = est.FilterConfig(sigma_v=0.01, sigma_i=1e-3, sigma_rc=1e-5)
    out = est.run_ekf(params, ocv, meas, prof.capacity_ah, z0=1.0, cfg=cfg)
    assert 0.8 < out.nis.iloc[60:].mean() < 1.2


def test_baselines_fail_the_way_theory_says(ocv, params, case):
    prof, meas = case
    truth = prof.coulomb_soc()
    cc = est.coulomb_counting(meas, prof.capacity_ah, z0=0.6)
    # coulomb counting never corrects its initial error
    assert np.mean(cc - truth) == pytest.approx(-0.4, abs=0.03)
    vl = est.voltage_lookup(params, ocv, meas)
    # voltage look-up is unbiased at rest only: under load the RC drop makes it read low
    loaded = prof.current_a > 2.0
    assert np.mean(vl[loaded] - truth[loaded]) < -0.02


def test_joint_r0_estimation_tracks_a_resistance_increase(ocv, params):
    aged = type(params)(params.r0 * 1.4, params.r1, params.tau1, params.r2, params.tau2, params.beta)
    prof = synthesize(aged, ocv, random_walk_profile(4, minutes=50))
    meas = est.corrupt(prof, 0.0, 0.01, 0.003, seed=1)
    plain = est.run_ekf(params, ocv, meas, prof.capacity_ah, z0=0.8)
    joint = est.run_ekf(params, ocv, meas, prof.capacity_ah, z0=0.8, cfg=est.FilterConfig(estimate_r0=True))
    truth = prof.coulomb_soc()
    e_plain = est.metrics(truth, plain.soc.to_numpy(), prof.time_s)["rmse_after_10min_pct"]
    e_joint = est.metrics(truth, joint.soc.to_numpy(), prof.time_s)["rmse_after_10min_pct"]
    assert e_joint < e_plain
    assert joint.r0.iloc[-1] == pytest.approx(aged.r0, rel=0.15)


def test_capacity_augmentation_runs_and_reports_capacity(ocv, params, case):
    prof, meas = case
    out = est.run_ekf(params, ocv, meas, prof.capacity_ah, 0.9, est.FilterConfig(estimate_capacity=True))
    assert np.isfinite(out.capacity_ah).all()
    assert out.capacity_ah.iloc[-1] == pytest.approx(prof.capacity_ah, rel=0.25)
