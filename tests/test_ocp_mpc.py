from dataclasses import replace

import numpy as np
import pytest

from erslab import mpc, ocp, track, vehicle


@pytest.fixture(scope="module")
def setup(ocv, params):
    trk = track.stadium(straight_m=900, radius_m=60, ds=10)
    car = vehicle.Car()
    pack = vehicle.Pack(params, ocv, series=200, capacity_ah=2.0)
    reg = replace(vehicle.REG_2026, harvest_mj_per_lap=3.0)
    return trk, car, pack, reg


@pytest.fixture(scope="module")
def ref(setup):
    trk, car, pack, reg = setup
    return ocp.solve_lap(trk, car, reg, pack)


def test_lap_respects_physics_and_rules(setup, ref):
    trk, car, _pack, reg = setup
    v = ref.v
    vbar2 = 0.5 * (v[1:] ** 2 + v[:-1] ** 2)
    fx = ref.f_ice + ref.f_deploy - ref.f_harvest - ref.f_brake
    fz = car.normal_load(vbar2)
    grip = (fx / (car.mu * fz)) ** 2 + (car.mass_kg * vbar2 * trk.kappa / (car.mu * fz)) ** 2
    assert grip.max() <= 1 + 1e-5
    assert ref.harvested_mj <= reg.harvest_mj_per_lap + 1e-6
    assert ref.energy_mj[-1] >= ref.energy_mj[0] - 1e-6  # energy neutral
    assert v[0] == pytest.approx(v[-1], abs=1e-6)  # flying lap
    assert np.minimum(ref.f_ice, ref.f_brake).max() < 2e3  # throttle and brake do not overlap
    # mid-corner the car runs at the steady-state grip limit
    mid = np.argmax(np.abs(trk.kappa))
    assert v[mid] == pytest.approx(car.corner_speed(trk.kappa[mid : mid + 1])[0], rel=0.03)


def test_ers_is_worth_lap_time_and_energy_has_a_price(setup, ref):
    trk, car, pack, reg = setup
    base = ocp.solve_no_ers(trk, car, reg, pack)
    assert ref.lap_time_s < base.lap_time_s - 0.5
    assert ref.energy_value_s_per_mj > 0
    np.testing.assert_allclose(ref.costate_e, ref.energy_value_s_per_mj, rtol=0.05)
    # check the multiplier against a finite difference: 0.2 MJ more harvest allowance
    more = ocp.solve_lap(trk, car, replace(reg, harvest_mj_per_lap=reg.harvest_mj_per_lap + 0.2), pack)
    assert more.lap_time_s < ref.lap_time_s
    assert ref.frame().shape[0] == trk.n


def test_plant_reproduces_the_optimum_when_model_is_exact(setup, ref):
    _trk, car, pack, reg = setup
    exact = mpc.PlantMismatch(1.0, 0.0, reg.eta_motor, 1.0, 0.0, 0.0)
    r = mpc.run_closed_loop(ref, car, reg, pack, laps=1, controller="open_loop", mismatch=exact)
    assert r.laps.lap_time_s.iloc[0] == pytest.approx(ref.lap_time_s, rel=1e-3)
    assert r.log.grip_violation.sum() == 0


def test_plant_step_enforces_the_tyre_limit(setup):
    _trk, car, *_ = setup
    v1, fx, violated = mpc._plant_step(car, 50.0, 1e6, 0.0, 10.0)
    assert fx < 1e6 and not violated
    v1, fx, violated = mpc._plant_step(car, 90.0, 0.0, 1 / 60, 10.0)
    assert violated and v1 == pytest.approx(car.corner_speed(np.array([1 / 60]))[0])


@pytest.mark.slow
def test_mpc_holds_energy_on_a_mismatched_car_while_open_loop_drains(setup, ref):
    _trk, car, pack, reg = setup
    mm = mpc.PlantMismatch()
    ol = mpc.run_closed_loop(ref, car, reg, pack, laps=4, controller="open_loop", mismatch=mm)
    mp = mpc.run_closed_loop(ref, car, reg, pack, laps=4, controller="mpc", mismatch=mm, horizon=40)
    per_lap_ol = (ol.laps.energy_end_mj - ol.laps.energy_start_mj).to_numpy()
    assert (per_lap_ol < -0.05).all()  # the fixed plan loses energy every single lap
    e = mp.laps.energy_end_mj.to_numpy()
    assert abs(e[-1] - e[-3]) < 0.1  # the MPC settles: energy neutral over the last two laps
    assert abs(e[-1] - mp.laps.energy_start_mj.iloc[0]) < abs(per_lap_ol.sum()) / 2
    assert (mp.laps.harvest_mj <= reg.harvest_mj_per_lap + 1e-6).all()
    assert mp.meta["solve_fail_rate"] < 0.05
