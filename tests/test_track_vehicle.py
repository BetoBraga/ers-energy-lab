import numpy as np
import pytest

from erslab import track, vehicle
from erslab.vehicle import G


def test_stadium_geometry_is_exact():
    t = track.stadium(straight_m=900, radius_m=60, ds=10)
    assert t.length == pytest.approx(2 * 900 + 2 * np.pi * 60, rel=1e-3)
    assert np.abs(t.kappa).max() == pytest.approx(1 / 60, rel=0.02)
    assert abs(np.sum(t.kappa) * t.ds) == pytest.approx(2 * np.pi, rel=0.05)  # one full turn
    r = t.rotate(100.0)
    assert r.n == t.n and np.allclose(np.sort(r.kappa), np.sort(t.kappa))


def test_corner_speed_balances_grip_and_downforce():
    car = vehicle.Car()
    k = np.array([1 / 50, 1 / 120])
    v = car.corner_speed(k)
    lhs = car.mass_kg * v**2 * k
    rhs = car.mu * car.normal_load(v**2)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-9)
    assert np.isinf(car.corner_speed(np.array([0.0]))[0])
    assert car.normal_load(0.0) == pytest.approx(car.mass_kg * G)


def test_pack_energy_mapping(ocv, params):
    pack = vehicle.Pack(params, ocv, series=200, capacity_ah=2.0)
    z = np.linspace(0.2, 1.0, 9)
    e = pack.energy_mj(z)
    assert np.all(np.diff(e) > 0) and pack.energy_mj(pack.soc_min) == pytest.approx(0.0, abs=1e-9)
    assert pack.soc_from_energy(float(e[4])) == pytest.approx(z[4], abs=1e-3)
    p = pack.params
    assert p.r0 + p.r1 + p.r2 == pytest.approx(pack.r_dc_ohm)
    assert pack.with_resistance(2.0).params.r0 == pytest.approx(2 * p.r0)
    assert params.scaled(10, 2).r0 == pytest.approx(params.r0 * 5)


@pytest.mark.network
def test_tum_race_line_downloads_and_closes(tmp_path):
    t = track.load_tum("Monza", cache_dir=tmp_path)
    assert 5600 < t.length < 5900
    assert abs(np.sum(t.kappa) * t.ds) == pytest.approx(2 * np.pi, rel=0.05)
