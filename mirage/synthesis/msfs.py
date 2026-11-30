r"""Multi-Clip Subspace Flow Steering (MSFS) sampler.

Integrates the conditional-flow-matching ODE of a frozen F5-TTS model with

1. **Barycentric velocity** (poster Eq. 2)

   .. math:: \bar v(x_t,t)=\sum_k w_k\, v_\theta(x_t,t;c_k,y_{text}),\quad \sum_k w_k=1.

   For the linear (rectified-flow) path :math:`v=(x+(1-t)\nabla\log p_t)/t`, so
   :math:`\bar v` is exactly the velocity associated with the per-time
   *geometric mixture* :math:`\prod_k p_t(x\mid c_k)^{w_k}`: a product of
   experts that keeps what all reference clips agree on (identity) and
   averages away per-clip idiosyncrasies (channel, noise, one-off prosody).
   Every anchor sees the *same* generated region; only its own prompt differs.

2. **Endpoint-space subspace steering** (improved poster Eq. 3).  Instead of
   pulling the noisy state :math:`x_t` (mostly Gaussian noise at small t, which
   should *not* lie on a speaker subspace) the correction acts on the posterior
   endpoint estimate :math:`\hat x_1=x_t+(1-t)\bar v`.  Window means are linear
   in :math:`\hat x_1`, so they commute with the posterior expectation and are
   meaningful at every t.  With :math:`\Delta` the minimal plausibility
   correction from :func:`mirage.speaker.subspace.envelope_correction`:

   .. math:: \bar v \leftarrow \bar v + \lambda(t)\,\Delta(\hat x_1)/(1-t),

   which moves the corrected endpoint by exactly :math:`\lambda\Delta`; at the
   final Euler step (h = 1 - t) the output lands on :math:`\hat x_1+\lambda\Delta`.

Anchor schedules: ``full`` evaluates every anchor each step (exact
barycentre, K x cost); ``cyclic`` (smooth weighted round-robin) and
``stochastic`` evaluate one anchor per step — an unbiased random-batch
estimate of :math:`\bar v` at single-reference cost.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable

import torch

from mirage.config import FRAMES_PER_SEC, MSFSConfig, N_MELS
from mirage.speaker.subspace import SpeakerSubspace, WindowPlan, envelope_correction
from mirage.synthesis.backbone import F5Backbone

ProgressFn = Callable[[int, int], None]


@dataclass
class PreparedAnchor:
    mel: torch.Tensor  # (L, d) float32 on device
    prompt_text: str  # transcript ending in ". "
    weight: float

    @property
    def length(self) -> int:
        return int(self.mel.shape[0])

    @property
    def frames_per_byte(self) -> float:
        return self.length / max(1, len(self.prompt_text.encode("utf-8")))


@dataclass
class SampleOutput:
    mel: torch.Tensor  # (G, d) float32 on CPU
    frames: int
    seed: int
    forward_passes: int
    elapsed_sec: float
    trace: list[dict] = field(default_factory=list)


def get_timesteps(nfe: int, sway_coef: float | None, use_epss: bool, device) -> torch.Tensor:
    """F5-TTS time grid: empirically pruned steps (low NFE) and sway sampling."""
    t = None
    if use_epss:
        try:
            from f5_tts.model.utils import get_epss_timesteps

            t = get_epss_timesteps(nfe, device=device, dtype=torch.float32)
        except Exception:
            t = None
    if t is None:
        t = torch.linspace(0, 1, nfe + 1, device=device, dtype=torch.float32)
    if sway_coef is not None:
        t = t + sway_coef * (torch.cos(torch.pi / 2 * t) - 1 + t)
    return t


def steer_schedule(t: float, last: bool, cfg: MSFSConfig) -> float:
    """lambda(t): raised-cosine ramp-in after t_start, plateau, final-step strength."""
    if cfg.steer_mode == "none":
        return 0.0
    if last:
        return float(cfg.steer_final)
    if cfg.steer_strength <= 0 or t < cfg.steer_t_start or t > cfg.steer_t_end:
        return 0.0
    ramp = min(1.0, (t - cfg.steer_t_start) / 0.1)
    return float(cfg.steer_strength * 0.5 * (1 - math.cos(math.pi * ramp)))


class _RoundRobin:
    """Smooth weighted round-robin: deterministic, proportional anchor visits."""

    def __init__(self, weights: list[float]) -> None:
        self.w = weights
        self.cur = [0.0] * len(weights)
        self.total = sum(weights)

    def next(self) -> int:
        for i, w in enumerate(self.w):
            self.cur[i] += w
        k = max(range(len(self.w)), key=lambda i: self.cur[i])
        self.cur[k] -= self.total
        return k


class MSFSSampler:
    def __init__(self, backbone: F5Backbone) -> None:
        self.backbone = backbone

    # ------------------------------------------------------------ duration

    @staticmethod
    def resolve_weights(anchors: list[PreparedAnchor], mode: str) -> list[float]:
        if mode == "uniform":
            return [1.0 / len(anchors)] * len(anchors)
        s = sum(a.weight for a in anchors)
        return [a.weight / s for a in anchors]

    @staticmethod
    def estimate_frames(anchors: list[PreparedAnchor], weights: list[float], gen_text: str, speed: float = 1.0,
                        opening_pause_sec: float = 0.0) -> int:
        """Pooled speaking rate (frames per UTF-8 byte), as in F5-TTS but averaged over anchors.

        ``opening_pause_sec`` adds room for the pause the model makes before the first word.
        """
        nbytes = len(gen_text.encode("utf-8"))
        if nbytes < 10:
            speed = speed * 0.3
        rate = sum(w * a.frames_per_byte for w, a in zip(weights, anchors))
        pause = max(0, int(round(opening_pause_sec * FRAMES_PER_SEC)))
        return max(8, int(rate * nbytes / max(speed, 0.1))) + pause

    # -------------------------------------------------------------- sampling

    @torch.inference_mode()
    def sample(self, anchors: list[PreparedAnchor], gen_text: str, cfg: MSFSConfig,
               subspace: SpeakerSubspace | None = None, frames: int | None = None, seed: int | None = None,
               progress: ProgressFn | None = None) -> SampleOutput:
        if not anchors:
            raise ValueError("MSFS needs at least one anchor")
        bb = self.backbone
        dev = bb.device
        t0 = time.perf_counter()
        K = len(anchors)
        weights = self.resolve_weights(anchors, cfg.weighting)
        G = int(frames or self.estimate_frames(anchors, weights, gen_text, cfg.speed, cfg.opening_pause_sec))
        seed = int(seed if seed is not None else (cfg.seed if cfg.seed is not None else random.randrange(2**31)))
        gen = torch.Generator(device=dev).manual_seed(seed)

        d = N_MELS
        first = torch.randn((anchors[0].length + G, d), generator=gen, device=dev)
        x_gen = first[anchors[0].length:].clone()
        eps_ref = [first[: anchors[0].length]] + [torch.randn((a.length, d), generator=gen, device=dev) for a in anchors[1:]]
        x_ref = [e.clone() for e in eps_ref]
        zeros_gen = torch.zeros((G, d), device=dev)
        conds = [torch.cat([a.mel, zeros_gen])[None] for a in anchors]
        tokens = [bb.tokenize(a.prompt_text + gen_text) for a in anchors]

        schedule = cfg.anchor_schedule if K > 1 else "full"
        ref_mode = cfg.ref_mode
        if ref_mode == "auto":
            ref_mode = "free" if schedule == "full" else "replace"
        rr = _RoundRobin(weights) if schedule == "cyclic" else None
        rng = random.Random(seed)

        steer = subspace is not None and cfg.steer_mode != "none"
        sub = subspace.to(dev) if steer else None
        plan = WindowPlan(G, sub.window_frames, sub.window_hop, device=dev) if steer and cfg.steer_mode == "window" else None

        ts = get_timesteps(cfg.nfe_steps, cfg.sway_coef, cfg.use_epss, dev).tolist()
        n_steps = len(ts) - 1
        passes = 0
        trace: list[dict] = []
        for i in range(n_steps):
            t, t_next = ts[i], ts[i + 1]
            h = t_next - t
            if schedule == "full":
                sel = list(range(K))
            elif schedule == "cyclic":
                sel = [rr.next()]
            elif schedule == "stochastic":
                sel = [rng.choices(range(K), weights=weights)[0]]
            else:
                raise ValueError(f"Unknown anchor schedule '{schedule}'")

            v_acc = torch.zeros_like(x_gen)
            w_sum = 0.0
            for k in sel:
                a = anchors[k]
                L = a.length
                xr = x_ref[k] if ref_mode == "free" else (1.0 - t) * eps_ref[k] + t * a.mel
                v = bb.velocity(torch.cat([xr, x_gen])[None], conds[k], tokens[k], t, cfg.cfg_strength)[0]
                passes += 1
                wk = weights[k] if schedule == "full" else 1.0
                v_acc += wk * v[L:]
                w_sum += wk
                if ref_mode == "free":
                    x_ref[k] = x_ref[k] + h * v[:L]
            v_bar = v_acc / w_sum

            last = i == n_steps - 1
            lam = steer_schedule(t, last, cfg) if steer else 0.0
            if lam > 0:
                x1_hat = x_gen + (1.0 - t) * v_bar
                delta, st = envelope_correction(x1_hat, sub, cfg.steer_mode, plan=plan, radius_scale=cfg.radius_scale,
                                                guard_tilt=cfg.guard_tilt, guard_bands=cfg.guard_bands)
                v_bar = v_bar + lam * delta / max(1.0 - t, 1e-3)
                trace.append({"step": i, "t": round(t, 4), "lambda": round(lam, 3), **{k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()}})
            x_gen = x_gen + h * v_bar
            if progress:
                progress(i + 1, n_steps)

        return SampleOutput(mel=x_gen.float().cpu(), frames=G, seed=seed, forward_passes=passes,
                            elapsed_sec=time.perf_counter() - t0, trace=trace)


def frames_to_sec(frames: int) -> float:
    return frames / FRAMES_PER_SEC
