r"""Speaker acoustic subspace (Stage 3) and the MSFS steering operator (Stage 5).

Notation follows the poster.  Frames :math:`h^{(n)}\in\mathbb R^d` are F5-TTS
log-mel frames (:math:`d=100`), i.e. *the same space the ODE state lives in* —
the projector :math:`P_\mathcal S` can therefore act on the sampler state.

Fit (training-free, closed form)
--------------------------------
* :math:`\mu_{id}` — quality-weighted mean of speech frames = long-term average
  spectrum (LTAS), the classic "vocal-tract" speaker signature.
* :math:`U_r` — top-r eigenvectors of the weighted frame covariance (truncated
  SVD of :math:`H_{ref}`); r chosen by the Gavish–Donoho optimal hard threshold.
* A probabilistic-PCA covariance :math:`C = U_r\,\mathrm{diag}(\tau^2)U_r^\top
  + \tau_\perp^2 (I-P_\mathcal S)` is estimated twice: for single frames and for
  ~1 s Hann-weighted *window means* (local LTAS), the latter with shrinkage.

Steering operator
-----------------
Given the ODE endpoint estimate :math:`\hat x_1`, each window mean :math:`m` is
replaced by the Euclidean-nearest point of the plausibility ellipsoid
:math:`\{m: (m-\mu)^\top C^{-1}(m-\mu)\le\rho^2\}`:

.. math:: m' = \mu + (I+\nu C^{-1})^{-1}(m-\mu),\qquad \nu\ge 0

(:math:`\nu=0` when already inside).  In the eigenbasis this scales in-subspace
coordinates by :math:`\tau_i^2/(\tau_i^2+\nu)` and the orthogonal residual by
:math:`\tau_\perp^2/(\tau_\perp^2+\nu)`; since :math:`\tau_\perp\ll\tau_i` the
correction is dominated by :math:`-(I-P_\mathcal S)(m-\mu)` — the poster's
orthogonal steering — but it is *minimal*, *only active outside the speaker's
natural range* and *exactly zero for plausible audio*.  The poster's hard
projection is the limit :math:`\tau_\perp,\rho\to 0`.  Window corrections are
spread back to frames with a partition of unity, so they act as a smooth,
time-varying EQ that never edits phonetic detail inside a window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from mirage.config import FRAMES_PER_SEC, SubspaceConfig

STEER_MODES = ("none", "window", "frame_ellipsoid", "frame_orthogonal")


# --------------------------------------------------------------------------- data


@dataclass
class SpeakerSubspace:
    mu: torch.Tensor  # (d,)
    basis: torch.Tensor  # (d, r)  orthonormal U_r
    eigvals: torch.Tensor  # (d,) frame-covariance spectrum, descending
    frame_var_in: torch.Tensor  # (r,)
    frame_var_perp: float
    frame_radius: float
    win_var_in: torch.Tensor  # (r,)
    win_var_perp: float
    win_radius: float
    tilt_lo: float
    tilt_hi: float
    band_lo: torch.Tensor  # (d,)
    band_hi: torch.Tensor  # (d,)
    energy_floor: float
    window_frames: int
    window_hop: int
    n_frames: int
    n_windows: int
    rank_method: str

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    @property
    def dim(self) -> int:
        return int(self.mu.shape[0])

    @property
    def energy_captured(self) -> float:
        ev = self.eigvals.clamp(min=0)
        return float(ev[: self.rank].sum() / ev.sum().clamp(min=1e-12))

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "SpeakerSubspace":
        kw = {}
        for name, value in self.__dict__.items():
            kw[name] = value.to(device=device, dtype=dtype) if torch.is_tensor(value) else value
        return SpeakerSubspace(**kw)

    _TENSORS = ("mu", "basis", "eigvals", "frame_var_in", "win_var_in", "band_lo", "band_hi")

    def tensors(self) -> dict[str, torch.Tensor]:
        return {f"sub.{k}": getattr(self, k).detach().cpu().float().contiguous() for k in self._TENSORS}

    def meta(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in self._TENSORS}

    @classmethod
    def from_parts(cls, tensors: dict[str, torch.Tensor], meta: dict) -> "SpeakerSubspace":
        kw = {k: tensors[f"sub.{k}"].float() for k in cls._TENSORS}
        kw.update(meta)
        return cls(**kw)

    def summary(self) -> dict:
        return {
            "rank": self.rank,
            "rank_method": self.rank_method,
            "energy_captured": round(self.energy_captured, 4),
            "frames": self.n_frames,
            "windows": self.n_windows,
            "window_sec": round(self.window_frames / FRAMES_PER_SEC, 3),
            "frame_radius": round(self.frame_radius, 3),
            "window_radius": round(self.win_radius, 3),
            "tilt_range": [round(self.tilt_lo, 5), round(self.tilt_hi, 5)],
            "size_bytes": int(sum(t.numel() for t in self.tensors().values()) * 4),
        }


# ---------------------------------------------------------------------- helpers


def frame_energy(mel: torch.Tensor) -> torch.Tensor:
    return mel.mean(dim=-1)


def tilt_vector(d: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """beta such that beta @ m is the least-squares slope of m over band index."""
    b = torch.arange(d, device=device, dtype=dtype)
    b = b - b.mean()
    return b / (b * b).sum()


def gavish_donoho_rank(eigvals: torch.Tensor, n: float) -> int:
    """Optimal hard threshold for singular values with unknown noise (Gavish & Donoho, 2014)."""
    d = eigvals.numel()
    sv = torch.sqrt(eigvals.clamp(min=0) * n)
    beta = min(d, n) / max(d, n)
    omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
    tau = omega * torch.median(sv)
    return int((sv > tau).sum().item())


def resolve_rank(spec: str | int, eigvals: torch.Tensor, n_eff: float, r_min: int, r_max: int) -> tuple[int, str]:
    d = eigvals.numel()
    spec = str(spec).strip().lower()
    if spec == "auto":
        r, method = gavish_donoho_rank(eigvals, n_eff), "gavish-donoho"
    elif spec.startswith("energy:"):
        frac = float(spec.split(":", 1)[1])
        cum = torch.cumsum(eigvals.clamp(min=0), 0) / eigvals.clamp(min=0).sum()
        r, method = int((cum < frac).sum().item()) + 1, f"energy>={frac:g}"
    else:
        r, method = int(spec), "fixed"
    r_max = min(r_max, d - 1, max(1, int(n_eff) - 1))
    r = int(max(min(r, r_max), min(r_min, r_max)))
    return r, method


def mahalanobis(D: torch.Tensor, U: torch.Tensor, var_in: torch.Tensor, var_perp: float) -> torch.Tensor:
    a = D @ U
    perp2 = ((D * D).sum(-1) - (a * a).sum(-1)).clamp(min=0)
    return torch.sqrt((a * a / var_in).sum(-1) + perp2 / var_perp)


def ellipsoid_project(D: torch.Tensor, U: torch.Tensor, var_in: torch.Tensor, var_perp: float, radius: float,
                      iters: int = 50) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Euclidean projection of rows of ``D`` onto {d : d^T C^{-1} d <= radius^2}.

    Returns ``(D_projected, active_mask, mahalanobis_before)``.
    """
    a = D @ U
    Dperp = D - a @ U.T
    p2 = (Dperp * Dperp).sum(-1)
    q2 = (a * a / var_in).sum(-1) + p2 / var_perp
    active = q2 > radius * radius
    if not bool(active.any()):
        return D, active, torch.sqrt(q2)
    A2, P2 = a[active] ** 2, p2[active]
    hi = torch.sqrt((var_in * A2).sum(-1) + var_perp * P2) / radius + 1e-9
    lo = torch.zeros_like(hi)
    r2 = radius * radius
    for _ in range(iters):  # f(nu) is strictly decreasing -> bisection
        mid = 0.5 * (lo + hi)
        f = (var_in * A2 / (var_in + mid[:, None]) ** 2).sum(-1) + var_perp * P2 / (var_perp + mid) ** 2 - r2
        pos = f > 0
        lo = torch.where(pos, mid, lo)
        hi = torch.where(pos, hi, mid)
    nu = hi
    s_in = var_in / (var_in + nu[:, None])
    s_perp = var_perp / (var_perp + nu)
    out = D.clone()
    out[active] = (a[active] * s_in) @ U.T + Dperp[active] * s_perp[:, None]
    return out, active, torch.sqrt(q2)


class WindowPlan:
    """Hann-tapered overlapping windows over T frames (fixed for one sampling run)."""

    def __init__(self, n_frames: int, window: int, hop: int, device=None) -> None:
        T = int(n_frames)
        W = max(1, min(int(window), T))
        hop = max(1, int(hop))
        starts = list(range(0, T - W + 1, hop)) or [0]
        if starts[-1] != T - W:
            starts.append(T - W)
        taper = torch.hann_window(W + 2, periodic=False, device=device)[1:-1]
        A = torch.zeros(len(starts), T, device=device)
        for j, s in enumerate(starts):
            A[j, s: s + W] = taper
        self.raw = A  # (J, T) taper weights
        self.starts = starts
        self.window = W

    def weights(self, mask: torch.Tensor, min_cover: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
        """Row-normalised masked window weights and the validity of each window."""
        m = mask.to(self.raw.dtype)
        Am = self.raw * m[None, :]
        cover = Am.sum(1) / self.raw.sum(1).clamp(min=1e-8)
        valid = (cover >= min_cover) & (Am.sum(1) > 0)
        An = Am / Am.sum(1, keepdim=True).clamp(min=1e-8)
        return An, valid


# --------------------------------------------------------------------------- fit


def _weighted_quantile(values: torch.Tensor, weights: torch.Tensor, q: float) -> float:
    order = torch.argsort(values)
    v, w = values[order], weights[order]
    cw = torch.cumsum(w, 0) / w.sum()
    idx = int(torch.searchsorted(cw, torch.tensor(q, dtype=cw.dtype)).clamp(max=v.numel() - 1))
    return float(v[idx])


def fit_subspace(mels: list[torch.Tensor], masks: list[torch.Tensor], weights: list[float],
                 cfg: SubspaceConfig | None = None) -> SpeakerSubspace:
    """Fit the speaker subspace from reference log-mels (frames x d) and speech masks."""
    cfg = cfg or SubspaceConfig()
    dt = torch.float64
    mels = [torch.as_tensor(m).to("cpu", dt) for m in mels]
    masks = [torch.as_tensor(k).to("cpu").bool() for k in masks]
    frames, fw = [], []
    for mel, mask, w in zip(mels, masks, weights):
        f = mel[mask] if mask.any() else mel
        frames.append(f)
        fw.append(torch.full((f.shape[0],), float(w), dtype=dt))
    H = torch.cat(frames)
    omega = torch.cat(fw)
    omega = omega / omega.mean()
    N, d = H.shape
    if N < 8:
        raise ValueError("Not enough speech frames to estimate a speaker subspace")

    mu = (omega[:, None] * H).sum(0) / omega.sum()
    Hc = H - mu
    C = (Hc * omega[:, None]).T @ Hc / omega.sum()
    evals, evecs = torch.linalg.eigh(C)
    evals, evecs = evals.flip(0).clamp(min=0), evecs.flip(1)
    n_eff = float(omega.sum() ** 2 / (omega**2).sum())
    r, method = resolve_rank(cfg.rank, evals, n_eff, cfg.rank_min, cfg.rank_max)
    U = evecs[:, :r].contiguous()
    f_var_in = evals[:r].clamp(min=1e-4)
    f_var_perp = float(evals[r:].mean().clamp(min=1e-5)) if r < d else 1e-5
    q_frames = mahalanobis(Hc, U, f_var_in, f_var_perp)
    frame_radius = _weighted_quantile(q_frames, omega, cfg.frame_radius_quantile)

    energies = H.mean(-1)
    energy_floor = float(torch.quantile(energies, 0.02)) - 0.5

    # window statistics (local LTAS)
    W = max(4, round(cfg.window_sec * FRAMES_PER_SEC))
    hop = max(1, round(cfg.window_hop_sec * FRAMES_PER_SEC))
    means, ww = [], []
    for mel, mask, w in zip(mels, masks, weights):
        plan = WindowPlan(mel.shape[0], W, hop)
        An, valid = plan.weights(mask)
        if valid.any():
            means.append(An[valid].to(dt) @ mel)
            ww.append(torch.full((int(valid.sum()),), float(w), dtype=dt))
    if means:
        M = torch.cat(means)
        wwin = torch.cat(ww)
    else:  # extremely short references: one "window" per clip
        M = torch.stack([m[k].mean(0) if k.any() else m.mean(0) for m, k in zip(mels, masks)])
        wwin = torch.tensor(weights, dtype=dt)
    wwin = wwin / wwin.sum()
    J = M.shape[0]
    Dw = M - mu
    a = Dw @ U
    perp = Dw - a @ U.T
    w_eff = max(1.0, W / cfg.frame_correlation)
    n0 = cfg.shrinkage_windows
    emp_in = (wwin[:, None] * a**2).sum(0)
    emp_perp = float((wwin * (perp**2).sum(1)).sum()) / max(1, d - r)
    win_var_in = ((J * emp_in + n0 * f_var_in / w_eff) / (J + n0)).clamp(min=1e-4)
    win_var_perp = max((J * emp_perp + n0 * f_var_perp / w_eff) / (J + n0), 1e-5)
    q_win = mahalanobis(Dw, U, win_var_in, win_var_perp)
    chi_radius = math.sqrt(d + 2.0 * math.sqrt(2.0 * d))
    win_radius = _weighted_quantile(q_win, wwin, cfg.radius_quantile) if J >= 8 else chi_radius
    win_radius = max(win_radius, 0.5 * chi_radius)

    beta = tilt_vector(d, dtype=dt)
    tilts = M @ beta
    t_std = float(tilts.std()) if J > 1 else 0.0
    t_margin = max(cfg.margin_tilt * t_std, 2e-3)
    b_std = M.std(0) if J > 1 else torch.zeros(d, dtype=dt)
    b_margin = torch.clamp(cfg.margin_band * b_std, min=0.15)

    return SpeakerSubspace(
        mu=mu.float(), basis=U.float(), eigvals=evals.float(), frame_var_in=f_var_in.float(),
        frame_var_perp=f_var_perp, frame_radius=float(frame_radius), win_var_in=win_var_in.float(),
        win_var_perp=float(win_var_perp), win_radius=float(win_radius),
        tilt_lo=float(tilts.min()) - t_margin, tilt_hi=float(tilts.max()) + t_margin,
        band_lo=(M.min(0).values - b_margin).float(), band_hi=(M.max(0).values + b_margin).float(),
        energy_floor=energy_floor, window_frames=int(W), window_hop=int(hop), n_frames=int(N), n_windows=int(J),
        rank_method=method,
    )


# ---------------------------------------------------------------- steering op


@torch.no_grad()
def envelope_correction(X: torch.Tensor, sub: SpeakerSubspace, mode: str = "window", plan: WindowPlan | None = None,
                        radius_scale: float = 1.0, guard_tilt: bool = True, guard_bands: bool = True,
                        passes: int = 2) -> tuple[torch.Tensor, dict]:
    """Minimal correction Delta such that X + Delta respects the speaker subspace model.

    ``X`` is a (T, d) float32 endpoint estimate on the same device as ``sub``.
    """
    T, d = X.shape
    zero = torch.zeros_like(X)
    stats = {"active": 0.0, "maha": 0.0, "corr_rms": 0.0, "speech": 0}
    if mode == "none":
        return zero, stats
    mask = frame_energy(X) > sub.energy_floor
    n_speech = int(mask.sum())
    stats["speech"] = n_speech
    if n_speech < 3:
        return zero, stats
    mu, U = sub.mu, sub.basis

    if mode == "frame_orthogonal":  # poster: -(I - P_S)(x - mu) on every speech frame
        D = X - mu
        perp = D - (D @ U) @ U.T
        delta = -perp * mask[:, None].to(X.dtype)
        q = mahalanobis(D[mask], U, sub.frame_var_in, sub.frame_var_perp)
        stats.update(active=1.0, maha=float(q.mean()))
    elif mode == "frame_ellipsoid":
        D = X[mask] - mu
        Dn, active, q = ellipsoid_project(D, U, sub.frame_var_in, sub.frame_var_perp, sub.frame_radius * radius_scale)
        delta = zero.clone()
        delta[mask] = Dn - D
        stats.update(active=float(active.float().mean()), maha=float(q.mean()))
    elif mode == "window":
        plan = plan or WindowPlan(T, sub.window_frames, sub.window_hop, device=X.device)
        An, valid = plan.weights(mask)
        if not bool(valid.any()):
            return zero, stats
        An, B = An[valid], plan.raw[valid]
        Bn = B / B.sum(0, keepdim=True).clamp(min=1e-8)  # partition of unity over covering windows
        beta = tilt_vector(d, device=X.device)
        delta = zero.clone()
        for p in range(passes):
            M = An @ (X + delta)
            D = M - mu
            Dn, active, q = ellipsoid_project(D, U, sub.win_var_in, sub.win_var_perp, sub.win_radius * radius_scale)
            Mn = mu + Dn
            if guard_tilt:
                tilt = Mn @ beta
                Mn = Mn + ((tilt.clamp(sub.tilt_lo, sub.tilt_hi) - tilt)[:, None] * beta[None, :]) / (beta @ beta)
            if guard_bands:
                Mn = torch.maximum(torch.minimum(Mn, sub.band_hi), sub.band_lo)
            dM = Mn - M
            if p == 0:
                stats.update(active=float(active.float().mean()), maha=float(q.mean()))
            if float(dM.abs().max()) < 1e-4:
                break
            delta = delta + (Bn.T @ dM) * mask[:, None].to(X.dtype)
    else:
        raise ValueError(f"Unknown steer mode '{mode}'. Choose from {STEER_MODES}")
    stats["corr_rms"] = float(delta.pow(2).mean().sqrt())
    return delta, stats


def window_mahalanobis(X: torch.Tensor, sub: SpeakerSubspace) -> np.ndarray:
    """Per-window Mahalanobis distance of a (T, d) mel to the speaker model (diagnostics)."""
    X = X.to(sub.mu.device, torch.float32)
    mask = frame_energy(X) > sub.energy_floor
    plan = WindowPlan(X.shape[0], sub.window_frames, sub.window_hop, device=X.device)
    An, valid = plan.weights(mask)
    if not bool(valid.any()):
        return np.zeros(0)
    q = mahalanobis(An[valid] @ X - sub.mu, sub.basis, sub.win_var_in, sub.win_var_perp)
    return q.cpu().numpy()
