"""Configuration dataclasses, presets and YAML loading for Mirage."""

from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

# F5-TTS / Vocos acoustic constants (fixed by the pretrained models).
SAMPLE_RATE = 24_000
HOP_LENGTH = 256
N_MELS = 100
FRAMES_PER_SEC = SAMPLE_RATE / HOP_LENGTH  # 93.75
F5_TARGET_RMS = 0.1  # reference loudness F5-TTS was tuned for
MAX_SEQUENCE_SEC = 28.0  # reference + generated frames stay inside the training range (<=30 s)


def default_home() -> Path:
    """Directory for Mirage state (secret key, persisted cartridges, outputs)."""
    return Path(os.environ.get("MIRAGE_HOME", str(Path.home() / ".mirage")))


@dataclass
class FrontEndConfig:
    """Stage 2 — reference qualification."""

    min_speech_sec: float = 1.5  # less speech than this in a clip -> rejected
    min_anchor_sec: float = 2.0  # shortest anchor kept when a clip is segmented
    max_anchor_sec: float = 10.0  # longer clips are split at pauses into several anchors
    max_anchors: int = 5
    max_input_sec: float = 180.0
    edge_pad_sec: float = 0.10
    max_pause_sec: float = 0.40  # internal pauses are compressed to at most this
    denoise_below_snr_db: float = 20.0  # SNR-gated denoising: clean clips are never touched
    reject_below_snr_db: float = 3.0
    max_clipping_ratio: float = 0.02
    min_consistency: float = 0.30  # cosine to the leave-one-out centroid (different-speaker guard)
    weight_temperature: float = 0.5
    # Transcribes the reference clips (and the spoken consent). F5-TTS needs the prompt text to match the audio
    # exactly, so this uses the most accurate cached Whisper; it runs once per voice, not per sentence.
    asr_model: str = "large-v3-turbo"
    asr_device: str = "auto"  # auto = GPU when CUDA is available, else CPU
    asr_compute_type: str = "auto"  # auto = int8_float16 on GPU, int8 on CPU


@dataclass
class SubspaceConfig:
    """Stage 3 — speaker subspace estimation."""

    rank: str = "auto"  # "auto" (Gavish–Donoho), "energy:0.9", or an integer such as "16"
    rank_min: int = 4
    rank_max: int = 32
    window_sec: float = 1.0
    window_hop_sec: float = 0.25
    radius_quantile: float = 0.95  # window plausibility radius = this quantile of reference windows
    frame_radius_quantile: float = 0.99
    shrinkage_windows: float = 6.0  # pseudo-count for window-variance shrinkage
    frame_correlation: float = 4.0  # effective frames per independent sample inside a window
    margin_tilt: float = 0.5  # in units of reference window-tilt std
    margin_band: float = 0.5  # in units of reference window-band std


@dataclass
class MSFSConfig:
    """Stage 5 — Multi-Clip Subspace Flow Steering sampler."""

    # F5-TTS's sampler defaults; 64 steps and CFG 1.5 / 2.5 / 3 were checked and none was closer to held-out
    # speech (docs/EVALUATION.md, "ODE steps and guidance strength").
    nfe_steps: int = 32
    cfg_strength: float = 2.0
    sway_coef: float | None = -1.0
    use_epss: bool = True
    speed: float = 1.0
    # Seconds added to every chunk's length for the pause F5-TTS makes before its first word (it starts as if a
    # sentence had just ended). That pause otherwise comes out of the time the length formula allows for the speech.
    # Off by default: +0.5 s brought the clone's pace closer to the speaker's (speech time 0.92 -> 0.98 of the real
    # recording) but lowered WavLM similarity to held-out speech by 0.009 (p = 0.04) on the dev speakers
    # (docs/EVALUATION.md, "Speaking pace").
    opening_pause_sec: float = 0.0
    anchor_schedule: str = "full"  # full | cyclic | stochastic
    ref_mode: str = "auto"  # auto | free | replace  (how anchor prompt regions evolve)
    weighting: str = "quality"  # quality | uniform
    steer_mode: str = "window"  # none | window | frame_ellipsoid | frame_orthogonal
    steer_strength: float = 0.5  # lambda_max on the endpoint estimate
    steer_t_start: float = 0.10
    steer_t_end: float = 1.0
    steer_final: float = 1.0  # strength applied at the last ODE step
    radius_scale: float = 1.0
    guard_tilt: bool = True
    guard_bands: bool = True
    max_anchors: int | None = None
    seed: int | None = None


@dataclass
class GateConfig:
    """Stage 7a — verification gate (bounded re-sampling)."""

    enabled: bool = True
    max_retries: int = 2
    candidates: int = 1  # best-of-N: always generate at least this many takes per chunk and keep the best one
    # Under the full anchor schedule a take costs one transformer pass per anchor and step. With a budget B, a voice
    # with K anchors gets at most max(1, B // K) of the `candidates` takes (an explicit per-request value wins).
    take_budget: int | None = None
    select_wer_tolerance: float = 0.05  # takes within this WER of the most intelligible one compete on similarity
    wer_max: float = 0.20
    sim_min: float = 0.40
    f0_tolerance_st: float = 3.0
    min_sim_sec: float = 1.5  # SIM is not checked for shorter chunks
    asr_model: str = "small.en"  # fast round-trip transcription of every generated take
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"


@dataclass
class OutputConfig:
    crossfade_sec: float = 0.10
    chunk_max_sec: float = 18.0
    loudness: str = "match"  # match (median reference loudness) | fixed
    target_dbfs: float = -20.0
    min_dbfs: float = -28.0
    max_dbfs: float = -16.0
    peak_ceiling: float = 0.97


@dataclass
class SafetyConfig:
    watermark: bool = True
    watermark_backend: str = "auto"  # auto | audioseal | spread
    require_consent: bool = True
    require_spoken_consent: bool = False  # True = the speaker must read the consent sentence (verified by ASR + ECAPA)
    spoken_consent_max_wer: float = 0.35
    spoken_consent_min_sim: float = 0.45
    cartridge_ttl_hours: float = 24.0
    persist_cartridges: bool = False


@dataclass
class MirageConfig:
    device: str = "auto"
    dtype: str = "auto"
    home: str = field(default_factory=lambda: str(default_home()))
    f5_model: str = "F5TTS_v1_Base"
    f5_ckpt: str | None = None  # local checkpoint override (.safetensors / .pt)
    vocab: str | None = None
    vocoder: str = "charactr/vocos-mel-24khz"
    speaker_model: str = "speechbrain/spkrec-ecapa-voxceleb"
    frontend: FrontEndConfig = field(default_factory=FrontEndConfig)
    subspace: SubspaceConfig = field(default_factory=SubspaceConfig)
    msfs: MSFSConfig = field(default_factory=MSFSConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Synthesis presets (overrides of MSFSConfig / GateConfig fields). Quality = exact barycentre over every clip.
# Every preset keeps one take per chunk (the gate still re-samples takes that fail). Best-of-N (`candidates`) is
# opt-in: three takes of a 3-clip voice raised WavLM similarity to held-out speech on the 16 dev speakers
# (+0.004, p = 0.07) but not on the 20 test speakers (-0.000 [-0.004, +0.003]); pooled over all 36 speakers the
# gain is +0.002 (n.s.) for 3.4x the compute. See docs/EVALUATION.md, "Best-of-N take selection".
PRESETS: dict[str, dict[str, Any]] = {
    "fast": {"msfs": {"nfe_steps": 16, "anchor_schedule": "cyclic"}, "gate": {"max_retries": 0}},
    "balanced": {"msfs": {"nfe_steps": 32, "anchor_schedule": "cyclic"}, "gate": {"max_retries": 1}},
    "quality": {"msfs": {"nfe_steps": 32, "anchor_schedule": "full"}, "gate": {"max_retries": 2}},
}
# The web app, REST API and CLI default to the most faithful preset: the exact barycentre is measurably more
# natural than the cyclic schedule (SQUIM-MOS 4.36 vs 4.25, docs/EVALUATION.md).
DEFAULT_PRESET = "quality"


def _merge(obj: Any, overrides: dict[str, Any]) -> Any:
    """Recursively apply a dict of overrides to a (nested) dataclass, returning a copy."""
    obj = copy.deepcopy(obj)
    names = {f.name for f in fields(obj)}
    for key, value in (overrides or {}).items():
        if key not in names:
            raise KeyError(f"Unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            setattr(obj, key, _merge(current, value))
        else:
            setattr(obj, key, value)
    return obj


def apply_overrides(cfg: MirageConfig, overrides: dict[str, Any] | None) -> MirageConfig:
    return _merge(cfg, overrides or {})


def apply_preset(cfg: MirageConfig, preset: str | None) -> MirageConfig:
    if not preset:
        return copy.deepcopy(cfg)
    if preset not in PRESETS:
        raise KeyError(f"Unknown preset '{preset}'. Choose from {sorted(PRESETS)}")
    return _merge(cfg, PRESETS[preset])


def load_config(path: str | os.PathLike | None = None, overrides: dict[str, Any] | None = None) -> MirageConfig:
    """Build a config from defaults, an optional YAML file (or $MIRAGE_CONFIG) and overrides."""
    cfg = MirageConfig()
    path = path or os.environ.get("MIRAGE_CONFIG")
    if path:
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        cfg = _merge(cfg, data)
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg
