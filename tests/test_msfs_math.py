"""Closed-form checks of the MSFS theory on Gaussian experts (no neural model needed).

For the rectified-flow path x_t = (1-t) x0 + t x1 with x0 ~ N(0, 1) and data N(m, s^2):
    v(x, t) = m + ((t s^2 - (1-t)) / sigma_t^2) (x - t m),   sigma_t^2 = (1-t)^2 + t^2 s^2
"""

import numpy as np
import pytest

from mirage.config import MSFSConfig
from mirage.synthesis.msfs import _RoundRobin, get_timesteps, steer_schedule


def velocity(x, t, m, s):
    var = (1 - t) ** 2 + t**2 * s**2
    return m + ((t * s**2 - (1 - t)) / var) * (x - t * m)


def score(x, t, m, s):
    var = (1 - t) ** 2 + t**2 * s**2
    return -(x - t * m) / var


def integrate(v_fn, n=200, samples=40000, seed=0):
    x = np.random.default_rng(seed).standard_normal(samples)
    ts = np.linspace(0, 1, n + 1)
    for t, t1 in zip(ts[:-1], ts[1:]):
        x = x + (t1 - t) * v_fn(x, t)
    return x


def test_velocity_score_identity():
    """v = (x + (1-t) * grad log p_t) / t  — the identity behind the product-of-experts reading."""
    x = np.linspace(-3, 3, 13)
    for t in (0.2, 0.5, 0.9):
        for m, s in ((0.0, 1.0), (2.0, 0.5), (-1.0, 1.7)):
            assert np.allclose(velocity(x, t, m, s), (x + (1 - t) * score(x, t, m, s)) / t, atol=1e-10)


def test_barycentric_velocity_is_geometric_mixture_velocity():
    """sum_k w_k v_k equals the velocity built from the score of prod_k p_k^{w_k} (unequal variances)."""
    ms, ss, ws = [-1.0, 0.5, 2.0], [0.6, 1.0, 1.4], np.array([0.5, 0.3, 0.2])
    x = np.linspace(-4, 4, 17)
    for t in (0.1, 0.4, 0.8):
        vbar = sum(w * velocity(x, t, m, s) for w, m, s in zip(ws, ms, ss))
        poe_score = sum(w * score(x, t, m, s) for w, m, s in zip(ws, ms, ss))
        assert np.allclose(vbar, (x + (1 - t) * poe_score) / t, atol=1e-10)


def test_equal_variance_barycentre_samples_the_product_of_experts():
    ms, s, ws = [-1.0, 0.5, 2.0], 0.7, np.array([0.5, 0.3, 0.2])
    x1 = integrate(lambda x, t: sum(w * velocity(x, t, m, s) for w, m in zip(ws, ms)))
    assert abs(x1.mean() - float(np.dot(ws, ms))) < 0.02
    assert abs(x1.std() - s) < 0.02


def test_single_expert_flow_reaches_its_target():
    x1 = integrate(lambda x, t: velocity(x, t, 1.5, 0.4))
    assert abs(x1.mean() - 1.5) < 0.02 and abs(x1.std() - 0.4) < 0.02


def test_round_robin_visits_proportionally():
    rr = _RoundRobin([0.5, 0.3, 0.2])
    picks = [rr.next() for _ in range(100)]
    assert [picks.count(k) for k in range(3)] == [50, 30, 20]


@pytest.mark.parametrize("nfe,epss", [(32, True), (16, True), (10, False)])
def test_timesteps_monotone(nfe, epss):
    t = get_timesteps(nfe, -1.0, epss, "cpu").numpy()
    assert t[0] == 0 and abs(t[-1] - 1) < 1e-6 and np.all(np.diff(t) > 0) and len(t) == nfe + 1


def test_opening_pause_adds_frames_to_the_length_estimate():
    import torch

    from mirage.config import FRAMES_PER_SEC
    from mirage.synthesis.msfs import MSFSSampler, PreparedAnchor

    anchor = PreparedAnchor(mel=torch.zeros(600, 100), prompt_text="x" * 98 + ". ", weight=1.0)  # 6 frames per byte
    base = MSFSSampler.estimate_frames([anchor], [1.0], "y" * 50)
    assert base == 300
    assert MSFSSampler.estimate_frames([anchor], [1.0], "y" * 50, opening_pause_sec=0.5) == base + round(
        0.5 * FRAMES_PER_SEC)


def test_steer_schedule():
    cfg = MSFSConfig(steer_strength=0.5, steer_t_start=0.1, steer_final=1.0)
    assert steer_schedule(0.05, False, cfg) == 0.0
    assert 0 < steer_schedule(0.15, False, cfg) < 0.5
    assert steer_schedule(0.6, False, cfg) == pytest.approx(0.5)
    assert steer_schedule(0.97, True, cfg) == 1.0
    assert steer_schedule(0.6, False, MSFSConfig(steer_mode="none")) == 0.0
