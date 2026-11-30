import numpy as np

from erslab import nasa


def _step(comment, kind, t0, n, current, dt=1.0):
    t = t0 + np.arange(n) * dt
    return nasa.Step(comment, kind, t, np.full(n, 3.7), np.full(n, current), np.full(n, 25.0), "01-Jan-2014")


def _fake_steps():
    s = [_step("low current discharge at 0.04A", "D", 0, 500, 0.04, 30.0)]
    s.append(_step("reference discharge", "D", 20000, 100, 1.0, 10.0))
    t = 30000.0
    for _ in range(3):  # pulsed sequence
        s.append(_step("pulsed load (rest)", "R", t, 20, 0.0))
        s.append(_step("pulsed load (discharge)", "D", t + 20, 10, 1.0))
        t += 30
    s.append(_step("rest post pulsed load", "R", t, 5, 0.0))
    t += 100
    for _cyc in range(2):
        s.append(_step("charge (after random walk discharge)", "C", t, 10, -2.0))
        t += 10
        for k in range(12):
            s.append(_step("discharge (random walk)", "D", t, 5, 1.0 + k % 3))
            s.append(_step("rest (random walk)", "R", t + 5, 1, 0.0))
            t += 6
    s.append(_step("reference discharge", "D", t + 10, 100, 1.0, 10.0))
    return s


def test_step_extraction_logic():
    steps = _fake_steps()
    cap = nasa.capacity_curve(steps)
    assert len(cap) == 2 and np.allclose(cap.capacity_ah, 990 / 3600)
    pulse = nasa.first_pulse_sequence(steps)
    assert pulse.time_s.iloc[0] == 0 and (pulse.step.str.startswith("pulsed")).all()
    cycles = nasa.random_walk_cycles(steps)
    assert len(cycles) == 2
    idx, df = cycles[0]
    assert steps[idx - 1].comment.startswith("charge") and df.current_a.max() == 3.0
    assert nasa.nearest_capacity(cap, idx) == cap.capacity_ah.iloc[0]
    ocv = nasa.ocv_discharge(steps, every_s=60)
    assert ocv.time_s.diff().dropna().ge(59).all()
