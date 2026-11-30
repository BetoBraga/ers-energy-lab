import numpy as np
import pytest
from conftest import random_walk_profile, synthesize

from erslab.ecm import ECMParams, Profile, coulomb_soc, identify, predict_voltage, rmse_mv
from erslab.ocv import fit_ocv


def test_ocv_monotone_inverse_and_linear_extension(ocv):
    z = np.linspace(0, 1, 500)
    v = ocv(z)
    assert np.all(np.diff(v) > 0)
    np.testing.assert_allclose(ocv.inverse(v), z, atol=2e-3)
    # outside [0, 1] the curve continues with the end slope (keeps the EKF consistent)
    eps = 0.02
    assert ocv(1 + eps) == pytest.approx(ocv(1.0) + eps * ocv.slope(1.0), rel=1e-9)
    assert ocv(-eps) == pytest.approx(ocv(0.0) - eps * ocv.slope(0.0), rel=1e-9)
    assert ocv.energy_wh(0, 1) == pytest.approx(2.0 * np.trapezoid(v, z), rel=1e-3)


def test_fit_ocv_recovers_curve_from_slow_discharge(ocv):
    t = np.arange(0, 50 * 3600, 60.0)
    i = np.full_like(t, 0.04)
    z = coulomb_soc(t, i, 2.0)
    keep = z >= 0
    import pandas as pd

    df = pd.DataFrame({"time_s": t[keep], "current_a": i[keep], "voltage_v": ocv(z[keep]) - 0.07 * 0.04})
    fitted = fit_ocv(df, r0_ohm=0.07)
    assert fitted.capacity_ah == pytest.approx(2.0, rel=0.01)
    zz = np.linspace(0.02, 0.98, 50)
    np.testing.assert_allclose(fitted(zz), ocv(zz), atol=5e-3)


def test_rc_branch_matches_analytic_step_response(ocv):
    p = ECMParams(r0=0.0, r1=0.05, tau1=20.0, r2=1e-9, tau2=1000.0)
    t = np.arange(0, 200, 1.0)
    prof = Profile(t, np.full_like(t, 1.0), np.zeros_like(t), np.full_like(t, 25.0), 1e6, 0.5)
    v = predict_voltage(p, ocv, prof)
    expected = ocv(0.5) - 0.05 * (1 - np.exp(-t / 20.0))
    np.testing.assert_allclose(v, expected, atol=1e-6)


def test_temperature_factor_is_arrhenius(params):
    assert params.temp_factor(25.0) == pytest.approx(1.0)
    assert params.temp_factor(45.0) < 1.0 < params.temp_factor(5.0)
    assert params.activation_energy_kj_mol == pytest.approx(1500 * 8.314 / 1e3)


@pytest.mark.parametrize("thermal", [False, True])
def test_identify_recovers_known_parameters(ocv, params, thermal):
    true = params if thermal else ECMParams(params.r0, params.r1, params.tau1, params.r2, params.tau2, 0.0)
    profs = [
        synthesize(true, ocv, random_walk_profile(s, temp=20 + 10 * s), noise_v=0.002, seed=s) for s in (0, 1)
    ]
    est, stats = identify(profs, ocv, thermal=thermal)
    assert est.r0 == pytest.approx(true.r0, rel=0.03)
    assert est.r1 == pytest.approx(true.r1, rel=0.15)
    assert est.tau1 == pytest.approx(true.tau1, rel=0.2)
    assert stats["rmse_mv"] < 2.5
    if thermal:
        assert est.beta == pytest.approx(true.beta, rel=0.25)
    test = synthesize(true, ocv, random_walk_profile(7))
    assert rmse_mv(est, ocv, test) < 3.0
