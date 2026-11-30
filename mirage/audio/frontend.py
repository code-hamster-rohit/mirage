"""Stage 2 — neural audio front-end and reference qualification.

Per clip: decode -> DC/clipping check -> Silero VAD -> SNR -> SNR-gated
denoising -> pause compression -> split long recordings into <=10 s anchors at
pauses -> transcript (user-supplied or faster-whisper) -> F0 statistics.
Across clips: ECAPA speaker-consistency (rejects clips from a different
speaker), quality scoring, diversity-aware anchor selection and weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from mirage.asr.whisper import Transcriber
from mirage.audio.denoise import denoise
from mirage.audio.dsp import clipping_ratio, remove_dc, rms, to_dbfs
from mirage.audio.io import load_audio, resample
from mirage.audio.mel import log_mel
from mirage.audio.pitch import F0Stats, f0_stats
from mirage.audio.snr import estimate_snr_db
from mirage.audio.vad import Segment as Span
from mirage.audio.vad import VoiceActivityDetector, segments_to_frame_mask, speech_duration
from mirage.config import F5_TARGET_RMS, FRAMES_PER_SEC, SAMPLE_RATE, FrontEndConfig
from mirage.speaker.weighting import acoustic_novelty, barycentric_weights, leave_one_out_consistency, quality_scores
from mirage.text.normalize import normalize_text
from mirage.utils.keys import sha256_hex

StageFn = Callable[[str, float], None]


@dataclass
class ClipInput:
    data: bytes | np.ndarray
    name: str = "clip"
    sr: int | None = None  # required when ``data`` is an array
    transcript: str | None = None


@dataclass(eq=False)  # identity semantics (fields hold arrays)
class QualifiedSegment:
    wave24: np.ndarray  # RMS-normalised to the F5-TTS target level
    wave16: np.ndarray  # original level, for ASR / ECAPA / F0
    mel: torch.Tensor  # (L, 100)
    speech_mask: np.ndarray  # (L,) bool
    transcript: str
    asr_confidence: float
    snr_db: float
    denoised: bool
    duration: float
    clipping: float
    rms_dbfs: float
    f0: F0Stats
    source: str
    source_index: int
    embedding: np.ndarray | None = None
    consistency: float = 1.0
    quality: float = 0.0
    novelty: float = 1.0  # share of its spectral variation not spanned by the other anchors
    weight: float = 0.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class FrontEndReport:
    segments: list[QualifiedSegment]
    rejected: list[dict]
    warnings: list[str]
    source_hashes: list[str]
    backends: dict
    timings: dict

    def summary(self) -> dict:
        return {"rejected": self.rejected, "warnings": self.warnings, "backends": self.backends,
                "timings": self.timings, "n_segments": len(self.segments)}


class FrontEndError(ValueError):
    pass


def _compressed_duration(islands: list[Span], max_pause: float, pad: float) -> float:
    if not islands:
        return 0.0
    total = sum(e - s for s, e in islands) + 2 * pad
    for (_, e0), (s1, _) in zip(islands[:-1], islands[1:]):
        total += min(s1 - e0, max_pause)
    return total


def _split_island(s: float, e: float, max_len: float) -> list[Span]:
    n = int(np.ceil((e - s) / max_len))
    if n <= 1:
        return [(s, e)]
    edges = np.linspace(s, e, n + 1)
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]


def plan_groups(speech: list[Span], cfg: FrontEndConfig) -> list[list[Span]]:
    """Group VAD islands into anchors of at most ``max_anchor_sec`` (pauses compressed)."""
    islands: list[Span] = []
    for s, e in speech:
        islands.extend(_split_island(s, e, cfg.max_anchor_sec - 2 * cfg.edge_pad_sec))
    groups: list[list[Span]] = []
    cur: list[Span] = []
    for isl in islands:
        if cur and _compressed_duration(cur + [isl], cfg.max_pause_sec, cfg.edge_pad_sec) > cfg.max_anchor_sec:
            groups.append(cur)
            cur = []
        cur.append(isl)
    if cur:
        groups.append(cur)
    # merge a short tail into its predecessor when it still fits a little over budget
    if len(groups) >= 2 and speech_duration(groups[-1]) < cfg.min_anchor_sec and \
            _compressed_duration(groups[-2] + groups[-1], cfg.max_pause_sec, cfg.edge_pad_sec) <= 1.2 * cfg.max_anchor_sec:
        tail = groups.pop()
        groups[-1] = groups[-1] + tail
    return groups


def assemble(x: np.ndarray, sr: int, islands: list[Span], max_pause: float, pad: float) -> tuple[np.ndarray, list[Span]]:
    """Cut the group's audio with padded edges and long pauses shortened; return new island times."""
    total = len(x) / sr
    pieces: list[Span] = []
    start = max(0.0, islands[0][0] - pad)
    for i, (s, e) in enumerate(islands):
        if i + 1 < len(islands):
            gap = islands[i + 1][0] - e
            if gap > max_pause:
                pieces.append((start, e + max_pause / 2))
                start = islands[i + 1][0] - max_pause / 2
        else:
            pieces.append((start, min(total, e + pad)))
    out, offsets, cursor = [], [], 0.0
    fade_n = int(0.005 * sr)
    for a, b in pieces:
        seg = x[int(a * sr): int(b * sr)].astype(np.float32).copy()
        if seg.size > 2 * fade_n > 0:
            ramp = np.linspace(0, 1, fade_n, dtype=np.float32)
            seg[:fade_n] *= ramp
            seg[-fade_n:] *= ramp[::-1]
        out.append(seg)
        offsets.append((a, cursor))
        cursor += seg.size / sr
    audio = np.concatenate(out) if out else np.zeros(0, np.float32)
    new_islands = []
    for s, e in islands:
        for (a, off), (pa, pb) in zip(offsets, pieces):
            if pa - 1e-6 <= s <= pb + 1e-6:
                new_islands.append((off + max(0.0, s - a), off + max(0.0, min(e, pb) - a)))
                break
    return audio, new_islands


class AudioFrontEnd:
    def __init__(self, cfg: FrontEndConfig, vad: VoiceActivityDetector, transcriber: Transcriber,
                 mel_device: str | torch.device = "cpu") -> None:
        self.cfg = cfg
        self.vad = vad
        self.transcriber = transcriber
        self.mel_device = mel_device

    def _clip_segments(self, clip: ClipInput, index: int, report: FrontEndReport,
                       timings: dict) -> list[QualifiedSegment]:
        cfg = self.cfg
        t0 = time.perf_counter()
        if isinstance(clip.data, np.ndarray):
            if not clip.sr:
                raise FrontEndError("ClipInput.sr is required for array input")
            x, sr = np.asarray(clip.data, dtype=np.float32), int(clip.sr)
            if x.ndim > 1:
                x = x.mean(axis=-1)
        else:
            x, sr = load_audio(clip.data)
        if len(x) / sr > cfg.max_input_sec:
            report.warnings.append(f"{clip.name}: longer than {cfg.max_input_sec:.0f} s, only the start is used")
            x = x[: int(cfg.max_input_sec * sr)]
        x = remove_dc(x)
        clip_frac = clipping_ratio(x)
        x24 = resample(x, sr, SAMPLE_RATE)
        x16 = resample(x, sr, 16000)
        timings["decode"] = timings.get("decode", 0) + time.perf_counter() - t0

        t0 = time.perf_counter()
        speech = self.vad.segments(x16)
        timings["vad"] = timings.get("vad", 0) + time.perf_counter() - t0
        if speech_duration(speech) < cfg.min_speech_sec:
            report.rejected.append({"source": clip.name, "reason": f"less than {cfg.min_speech_sec:.1f} s of speech detected"})
            return []
        snr = estimate_snr_db(x16, 16000, speech)
        if snr < cfg.reject_below_snr_db:
            report.rejected.append({"source": clip.name, "reason": f"too noisy (SNR {snr:.1f} dB)"})
            return []
        if clip_frac > 5 * cfg.max_clipping_ratio:
            report.rejected.append({"source": clip.name, "reason": f"heavily clipped ({100 * clip_frac:.1f}% of samples)"})
            return []
        denoised = False
        if snr < cfg.denoise_below_snr_db:
            t0 = time.perf_counter()
            x24, backend = denoise(x24, SAMPLE_RATE, speech)
            report.backends["denoise"] = backend
            x16 = resample(x24, SAMPLE_RATE, 16000)
            snr_after = estimate_snr_db(x16, 16000, speech)
            report.warnings.append(f"{clip.name}: background noise reduced ({snr:.1f} -> {snr_after:.1f} dB SNR)")
            snr, denoised = snr_after, True
            timings["denoise"] = timings.get("denoise", 0) + time.perf_counter() - t0

        user_text = normalize_text(clip.transcript) if clip.transcript and clip.transcript.strip() else None
        if user_text and _compressed_duration(speech, cfg.max_pause_sec, cfg.edge_pad_sec) <= 1.3 * cfg.max_anchor_sec:
            groups = [speech]
        else:
            if user_text:
                report.warnings.append(f"{clip.name}: too long for one prompt; split automatically and re-transcribed")
                user_text = None
            groups = plan_groups(speech, cfg)

        segments = []
        for g in groups:
            if speech_duration(g) < cfg.min_anchor_sec and len(groups) > 1:
                continue
            audio24, new_islands = assemble(x24, SAMPLE_RATE, g, cfg.max_pause_sec, cfg.edge_pad_sec)
            if audio24.size < int(0.5 * SAMPLE_RATE):
                continue
            level = rms(audio24)
            normalised = audio24 * (F5_TARGET_RMS / max(level, 1e-6))
            mel = log_mel(normalised, self.mel_device).cpu()
            mask = segments_to_frame_mask(new_islands, mel.shape[0], FRAMES_PER_SEC)
            w16 = resample(audio24, SAMPLE_RATE, 16000)
            t0 = time.perf_counter()
            if user_text:
                text, conf = user_text, 1.0
            else:
                tr = self.transcriber.transcribe(w16)
                text, conf = normalize_text(tr.text), tr.confidence
            timings["asr"] = timings.get("asr", 0) + time.perf_counter() - t0
            if len(text.split()) < 2:
                report.rejected.append({"source": clip.name, "reason": "no intelligible English speech found in a segment"})
                continue
            t0 = time.perf_counter()
            f0 = f0_stats(w16, 16000)
            timings["f0"] = timings.get("f0", 0) + time.perf_counter() - t0
            seg = QualifiedSegment(
                wave24=normalised.astype(np.float32), wave16=w16, mel=mel, speech_mask=mask, transcript=text,
                asr_confidence=float(conf), snr_db=float(snr), denoised=denoised, duration=len(audio24) / SAMPLE_RATE,
                clipping=float(clip_frac), rms_dbfs=to_dbfs(level), f0=f0, source=clip.name, source_index=index,
            )
            if clip_frac > cfg.max_clipping_ratio:
                seg.warnings.append("clipping detected")
            if conf < 0.5:
                seg.warnings.append("low transcription confidence - please check the transcript")
            segments.append(seg)
        return segments

    def process(self, clips: list[ClipInput], embed_fn: Callable[[list[np.ndarray]], np.ndarray],
                progress: StageFn | None = None) -> FrontEndReport:
        cfg = self.cfg
        if not clips:
            raise FrontEndError("No reference clips supplied")
        report = FrontEndReport([], [], [], [], {"vad": self.vad.backend, "denoise": "none",
                                                 "asr": f"faster-whisper/{self.transcriber.model_name}"}, {})
        timings: dict[str, float] = {}
        candidates: list[QualifiedSegment] = []
        for i, clip in enumerate(clips):
            if progress:
                progress(f"Analysing {clip.name}", i / max(1, len(clips)))
            if isinstance(clip.data, (bytes, bytearray)):
                report.source_hashes.append(sha256_hex(bytes(clip.data)))
            elif isinstance(clip.data, np.ndarray):
                report.source_hashes.append(sha256_hex(np.ascontiguousarray(clip.data, dtype=np.float32).tobytes()))
            try:
                candidates.extend(self._clip_segments(clip, i, report, timings))
            except Exception as exc:  # decoding problems etc. -> reject this clip only
                report.rejected.append({"source": clip.name, "reason": f"could not process audio ({exc})"})
        if not candidates:
            raise FrontEndError("No usable speech found. " + "; ".join(r["reason"] for r in report.rejected))

        if progress:
            progress("Checking speaker consistency", 0.9)
        t0 = time.perf_counter()
        embs = embed_fn([c.wave16 for c in candidates])
        timings["embedding"] = time.perf_counter() - t0
        for c, e in zip(candidates, embs):
            c.embedding = e
        cons = leave_one_out_consistency(embs)
        for c, v in zip(candidates, cons):
            c.consistency = float(v)
        candidates = self._reject_outliers(candidates, report)

        q = quality_scores(np.array([c.snr_db for c in candidates]), np.array([c.duration for c in candidates]),
                           np.array([c.consistency for c in candidates]), np.array([c.asr_confidence for c in candidates]),
                           np.array([c.clipping for c in candidates]))
        for c, v in zip(candidates, q):
            c.quality = float(v)
        if len(candidates) > cfg.max_anchors:  # diversity-aware choice among surplus segments
            self._set_novelty(candidates)
        selected = self._select(candidates, cfg.max_anchors)
        self._set_novelty(selected)  # report each anchor's novelty w.r.t. the final set
        dropped = len(candidates) - len(selected)
        if dropped > 0:
            report.warnings.append(f"{dropped} lower-quality segment(s) not used (max {cfg.max_anchors} anchors)")
        w = barycentric_weights(np.array([c.quality for c in selected]), cfg.weight_temperature)
        for c, wi in zip(selected, w):
            c.weight = float(wi)
        report.segments = selected
        report.timings = {k: round(v, 3) for k, v in timings.items()}
        return report

    def _reject_outliers(self, cands: list[QualifiedSegment], report: FrontEndReport) -> list[QualifiedSegment]:
        thr = self.cfg.min_consistency
        sources = {c.source_index for c in cands}
        if len(cands) < 2 or len(sources) < 2:
            return cands
        if len(cands) == 2:
            if cands[0].consistency < thr:
                keep = max(cands, key=lambda c: (c.snr_db, c.duration))
                drop = cands[1] if keep is cands[0] else cands[0]
                report.rejected.append({"source": drop.source, "reason": "voice does not match the other clip (different speaker?)"})
                report.warnings.append("Your clips may contain different speakers; only one was kept.")
                return [keep]
            return cands
        keep = [c for c in cands if c.consistency >= thr]
        if not keep:  # everything disagrees: keep the single best-quality segment
            keep = [max(cands, key=lambda c: (c.snr_db, c.duration))]
            report.warnings.append("Clips do not agree on a single speaker; using the cleanest one only.")
        for c in cands:
            if c not in keep:
                report.rejected.append({"source": c.source, "reason": f"voice does not match the others (similarity {c.consistency:.2f})"})
        return keep

    @staticmethod
    def _set_novelty(segs: list[QualifiedSegment]) -> None:
        nov = acoustic_novelty([s.mel for s in segs], [torch.from_numpy(s.speech_mask) for s in segs])
        for s, v in zip(segs, nov):
            s.novelty = float(v)

    @staticmethod
    def _select(cands: list[QualifiedSegment], k: int) -> list[QualifiedSegment]:
        """Rank by quality + acoustic novelty ("phonetic spread"), taking every source clip's best segment first."""
        ranked = sorted(cands, key=lambda c: c.quality + 0.5 * c.novelty, reverse=True)
        chosen, seen = [], set()
        for c in ranked:
            if c.source_index not in seen and len(chosen) < k:
                chosen.append(c)
                seen.add(c.source_index)
        for c in ranked:
            if len(chosen) >= k:
                break
            if c not in chosen:
                chosen.append(c)
        return chosen
