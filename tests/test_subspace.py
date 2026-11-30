import torch

from mirage.config import SubspaceConfig
from mirage.speaker.subspace import (WindowPlan, ellipsoid_project, envelope_correction, fit_subspace,
                                     gavish_donoho_rank, mahalanobis)


def test_fit_recovers_centroid_rank_and_basis(speaker_frames):
    mels, masks, mu, A = speaker_frames
    sub = fit_subspace(mels, masks, [0.5, 0.3, 0.2], SubspaceConfig(rank="auto", rank_min=1, rank_max=10))
    assert sub.rank == 3
    assert torch.allclose(sub.mu, mu, atol=0.15)
    assert torch.allclose(sub.basis.T @ sub.basis, torch.eye(3), atol=1e-4)
    # the estimated subspace spans the true one: principal angles ~ 0
    s = torch.linalg.svdvals(A.T @ sub.basis)
    assert float(s.min()) > 0.99
    assert sub.energy_captured > 0.95


def test_rank_options(speaker_frames):
    mels, masks, _, _ = speaker_frames
    assert fit_subspace(mels, masks, [1, 1, 1], SubspaceConfig(rank="5", rank_min=1)).rank == 5
    assert fit_subspace(mels, masks, [1, 1, 1], SubspaceConfig(rank="energy:0.5", rank_min=1)).rank >= 1


def test_gavish_donoho_on_pure_noise_is_small():
    x = torch.randn(3000, 40, dtype=torch.float64)
    ev = torch.linalg.eigvalsh(x.T @ x / 3000).flip(0)
    assert gavish_donoho_rank(ev, 3000) <= 2


def _ellipsoid(d=20, r=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(d, r, generator=g, dtype=torch.float64))
    return U, torch.tensor([4.0, 2.0, 1.0], dtype=torch.float64), 0.05


def test_ellipsoid_projection_feasible_minimal_and_idempotent():
    U, var_in, var_perp = _ellipsoid()
    radius = 2.0
    g = torch.Generator().manual_seed(2)
    D = torch.randn(64, 20, generator=g, dtype=torch.float64) * 1.5
    P, active, q = ellipsoid_project(D, U, var_in, var_perp, radius)
    after = mahalanobis(P, U, var_in, var_perp)
    assert bool(active.any())
    assert torch.allclose(after[active], torch.full_like(after[active], radius), atol=1e-4)
    assert torch.equal(P[~active], D[~active])  # plausible rows are untouched
    P2, active2, _ = ellipsoid_project(P, U, var_in, var_perp, radius * (1 + 1e-6))
    assert not bool(active2.any())  # idempotent
    # minimality: no random boundary point is closer than the projection
    C_half = U @ torch.diag(var_in.sqrt()) @ U.T + (var_perp**0.5) * (torch.eye(20, dtype=torch.float64) - U @ U.T)
    z = torch.randn(4000, 20, generator=g, dtype=torch.float64)
    z = radius * z / z.norm(dim=1, keepdim=True)
    boundary = z @ C_half.T
    for i in torch.nonzero(active).flatten()[:5]:
        best = (boundary - D[i]).norm(dim=1).min()
        assert float((P[i] - D[i]).norm()) <= float(best) + 1e-6


def test_projection_is_dominated_by_orthogonal_component():
    """Off-subspace deviations are removed far more strongly than in-subspace ones (poster's (I - P_S))."""
    U, var_in, var_perp = _ellipsoid()
    perp = torch.randn(20, dtype=torch.float64)
    perp = perp - U @ (U.T @ perp)
    perp = perp / perp.norm()
    D = (2.0 * U[:, 0] + 1.0 * perp)[None]
    P, _, _ = ellipsoid_project(D, U, var_in, var_perp, radius=2.0)
    keep_in = float((U.T @ P[0])[0] / 2.0)
    keep_perp = float(P[0] @ perp / 1.0)
    assert keep_in > 0.9 and keep_perp < 0.5
    assert (1 - keep_perp) > 10 * (1 - keep_in)  # the orthogonal residual absorbs almost all of the correction


def test_window_steering_only_acts_on_drift(speaker_frames):
    mels, masks, mu, A = speaker_frames
    sub = fit_subspace(mels, masks, [1, 1, 1], SubspaceConfig(rank="3", rank_min=1, window_sec=0.5, window_hop_sec=0.125))
    # in-distribution audio: (almost) nothing to correct
    clean = mels[0][:400].float()
    delta, stats = envelope_correction(clean, sub, "window")
    assert float(delta.abs().mean()) < 0.02
    # drift off the subspace: corrected, and the correction is smooth in time (an EQ, not an edit)
    perp = torch.randn(20)
    perp = perp - A @ (A.T @ perp)
    perp = perp / perp.norm()
    drifted = clean + 1.5 * perp
    delta, stats = envelope_correction(drifted, sub, "window")
    before = float((drifted - mu).mean(0) @ perp)
    after = float((drifted + delta - mu).mean(0) @ perp)
    assert stats["active"] > 0.5 and abs(after) < 0.35 * abs(before)
    in_change = float(((delta.mean(0)) @ A).norm())
    assert in_change < 0.25
    roughness = float((delta[1:] - delta[:-1]).abs().mean())
    assert roughness < 0.05 * float(delta.abs().mean() + 1e-9) + 0.01


def test_window_plan_partition_of_unity():
    plan = WindowPlan(300, 94, 23)
    An, valid = plan.weights(torch.ones(300, dtype=torch.bool))
    assert bool(valid.all())
    assert torch.allclose(An.sum(1), torch.ones(An.shape[0]))
    B = plan.raw / plan.raw.sum(0, keepdim=True)
    assert torch.allclose(B.sum(0), torch.ones(300), atol=1e-5)


def test_frame_modes_and_silence(speaker_frames):
    mels, masks, mu, A = speaker_frames
    sub = fit_subspace(mels, masks, [1, 1, 1], SubspaceConfig(rank="3", rank_min=1))
    X = mels[1][:200].float().clone()
    X[:50] = sub.energy_floor - 5.0  # 'silence' frames must never be touched
    for mode in ("frame_orthogonal", "frame_ellipsoid", "window"):
        delta, _ = envelope_correction(X, sub, mode)
        assert float(delta[:50].abs().max()) == 0.0
    delta, _ = envelope_correction(X, sub, "frame_orthogonal")
    resid = X[50:] + delta[50:] - sub.mu
    U = sub.basis
    assert float((resid - (resid @ U) @ U.T).norm(dim=1).max()) < 1e-4  # hard projection onto mu + span(U_r)
