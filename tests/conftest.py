import numpy as np
import pytest

from erslab.ecm import ECMParams, Profile
from erslab.ocv import OCVCurve


@pytest.fixture(scope="session")
def ocv() -> OCVCurve:
    """A smooth, realistic Li-ion OCV shape (3.2-4.2 V) that needs no data files."""
    z = np.linspace(0, 1, 101)
    v = 3.2 + 0.65 * z + 0.25 * z**3 + 0.1 * (1 - np.exp(-25 * z)) - 0.2 * z**3 * (1 - z)
    return OCVCurve(z, v, 2.0)


@pytest.fixture(scope="session")
def params() -> ECMParams:
    return ECMParams(r0=0.08, r1=0.04, tau1=30.0, r2=0.03, tau2=600.0, beta=1500.0)


def random_walk_profile(seed: int = 0, minutes: int = 60, q: float = 2.0, temp: float = 25.0) -> Profile:
    """Random-walk discharge like the NASA protocol: a new level in 0.5-4 A every 5 minutes."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, minutes * 60, 1.0)
    levels = rng.uniform(0.5, 4.0, size=minutes // 5 + 1)
    i = levels[(t // 300).astype(int)]
    i[:30] = 0.0  # start from rest
    temp_c = temp + 3 * np.sin(t / 900)
    return Profile(t, i, np.zeros_like(t), temp_c, q, 1.0)


def synthesize(
    params: ECMParams, ocv: OCVCurve, prof: Profile, noise_v: float = 0.0, seed: int = 0
) -> Profile:
    from erslab.ecm import predict_voltage

    v = predict_voltage(params, ocv, prof)
    v = v + noise_v * np.random.default_rng(seed).standard_normal(len(v))
    return Profile(prof.time_s, prof.current_a, v, prof.temperature_c, prof.capacity_ah, prof.z0)
