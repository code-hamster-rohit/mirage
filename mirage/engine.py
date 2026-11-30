"""End-to-end Mirage engine: onboarding (Stages 1-3) and synthesis (Stages 4-7)."""

from __future__ import annotations

import random
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from mirage import __version__
from mirage.asr.whisper import Transcriber
from mirage.audio.dsp import crossfade_concat, normalize_loudness
from mirage.audio.frontend import AudioFrontEnd, ClipInput, FrontEndReport
from mirage.audio.io import encode_wav, load_audio, read_wav_metadata, resample
from mirage.audio.pitch import pooled_f0_bounds
from mirage.audio.vad import VoiceActivityDetector
from mirage.config import (DEFAULT_PRESET, FRAMES_PER_SEC, MAX_SEQUENCE_SEC, SAMPLE_RATE, MirageConfig, apply_overrides,
                           apply_preset, load_config)
from mirage.safety.consent import ConsentError, ConsentRecord, assess_spoken_consent, spoken_consent_text
from mirage.safety.gate import QualityGate, select_best
from mirage.safety.provenance import build_manifest, wav_info
from mirage.safety.watermark import make_watermarker, payload_from_key
from mirage.speaker.cartridge import Anchor, SpeakerCartridge
from mirage.speaker.embedding import SpeakerEncoder, centroid, cosine
from mirage.speaker.subspace import fit_subspace
from mirage.speaker.weighting import pairwise_mean_similarity
from mirage.synthesis.msfs import MSFSSampler, PreparedAnchor
from mirage.text.chunking import chunk_text
from mirage.text.normalize import normalize_text
from mirage.utils.device import device_summary, resolve_device, resolve_dtype, track_peak_memory
from mirage.utils.keys import load_or_create_secret, sha256_hex
from mirage.utils.log import get_logger, quiet_third_party

log = get_logger("mirage.engine")
Progress = Callable[[str, float], None]


@dataclass
class SynthesisOptions:
    preset: str | None = DEFAULT_PRESET
    msfs: dict[str, Any] = field(default_factory=dict)  # MSFSConfig overrides
    gate: bool | None = None
    max_retries: int | None = None
    candidates: int | None = None  # best-of-N takes per chunk (needs the gate, which scores them)
    seed: int | None = None
    watermark: bool | None = None


@dataclass
class SynthesisResult:
    wave: np.ndarray
    sr: int
    wav_bytes: bytes
    report: dict
    manifest: dict


class MirageEngine:
    def __init__(self, cfg: MirageConfig | None = None) -> None:
        quiet_third_party()
        self.cfg = cfg or load_config()
        self.device = resolve_device(self.cfg.device)
        self.dtype = resolve_dtype(self.device, self.cfg.dtype)
        self.home = Path(self.cfg.home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.secret = load_or_create_secret(self.home)
        self._lock = threading.RLock()
        self._backbone = self._vocoder = self._encoder = self._transcriber = self._gate_transcriber = None
        self._vad = self._watermarker = self._sampler = None
        self._anchor_cache: dict[str, tuple[int, list[PreparedAnchor]]] = {}

    # ------------------------------------------------------------- components

    @property
    def backbone(self):
        with self._lock:
            if self._backbone is None:
                from mirage.synthesis.backbone import F5Backbone

                self._backbone = F5Backbone(self.cfg, self.device, self.dtype)
            return self._backbone

    @property
    def sampler(self) -> MSFSSampler:
        with self._lock:
            if self._sampler is None:
                self._sampler = MSFSSampler(self.backbone)
            return self._sampler

    @property
    def vocoder(self):
        with self._lock:
            if self._vocoder is None:
                from mirage.synthesis.vocoder import VocosVocoder

                self._vocoder = VocosVocoder(self.cfg.vocoder, self.device)
            return self._vocoder

    @property
    def encoder(self) -> SpeakerEncoder:
        with self._lock:
            if self._encoder is None:
                self._encoder = SpeakerEncoder(self.cfg.speaker_model, self.home / "models" / "ecapa", self.device)
            return self._encoder

    @property
    def transcriber(self) -> Transcriber:
        """Accurate ASR for the reference clips (the F5-TTS prompt text) and the spoken consent."""
        with self._lock:
            if self._transcriber is None:
                fe = self.cfg.frontend
                self._transcriber = Transcriber(fe.asr_model, fe.asr_device, fe.asr_compute_type)
            return self._transcriber

    @property
    def gate_transcriber(self) -> Transcriber:
        """Fast ASR for the per-take round-trip check (shared with :attr:`transcriber` when configured alike)."""
        with self._lock:
            if self._gate_transcriber is None:
                g, fe = self.cfg.gate, self.cfg.frontend
                if (g.asr_model, g.asr_device, g.asr_compute_type) == (fe.asr_model, fe.asr_device,
                                                                       fe.asr_compute_type):
                    self._gate_transcriber = self.transcriber
                else:
                    self._gate_transcriber = Transcriber(g.asr_model, g.asr_device, g.asr_compute_type)
            return self._gate_transcriber

    @property
    def vad(self) -> VoiceActivityDetector:
        with self._lock:
            if self._vad is None:
                self._vad = VoiceActivityDetector()
            return self._vad

    @property
    def watermarker(self):
        with self._lock:
            if self._watermarker is None:
                self._watermarker = make_watermarker(self.cfg.safety.watermark_backend, self.device, self.secret)
            return self._watermarker

    @property
    def frontend(self) -> AudioFrontEnd:
        return AudioFrontEnd(self.cfg.frontend, self.vad, self.transcriber)

    @property
    def gate(self) -> QualityGate:
        return QualityGate(self.cfg.gate, self.gate_transcriber, self.encoder)

    def warmup(self) -> dict:
        """Load every model up-front (used by the server at start-up)."""
        t0 = time.perf_counter()
        _ = self.backbone, self.vocoder, self.watermarker
        self.encoder._load()
        self.transcriber._load()
        self.gate_transcriber._load()
        self.vad._load()
        return {"seconds": round(time.perf_counter() - t0, 1), **self.status()}

    def status(self) -> dict:
        return {
            "version": __version__,
            **device_summary(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "loaded": {"f5_tts": self._backbone is not None, "vocos": self._vocoder is not None,
                       "ecapa": self._encoder is not None and self._encoder._model is not None,
                       "whisper": self._transcriber is not None and self._transcriber._model is not None,
                       "watermark": getattr(self._watermarker, "name", None)},
        }

    def model_ids(self) -> dict:
        return {"tts": f"F5-TTS {self.cfg.f5_model}", "vocoder": self.cfg.vocoder, "speaker": self.cfg.speaker_model,
                "asr": f"faster-whisper {self.cfg.frontend.asr_model}",
                "gate_asr": f"faster-whisper {self.cfg.gate.asr_model}",
                "watermark": getattr(self._watermarker, "name", self.cfg.safety.watermark_backend)}

    # -------------------------------------------------------------- onboarding

    def onboard(self, clips: list[ClipInput], consent: ConsentRecord, label: str | None = None,
                progress: Progress | None = None, consent_audio: bytes | None = None
                ) -> tuple[SpeakerCartridge, FrontEndReport]:
        """Stages 1-3: qualify clips, fit the speaker subspace, build a cartridge, drop raw audio.

        ``consent_audio`` (optional) is a recording of the speaker reading :func:`spoken_consent_text`;
        it is verified (words + voice) and the outcome is stored in the signed consent record.
        """
        if self.cfg.safety.require_consent:
            if consent is None:
                raise ConsentError("A consent record is required to create a voice cartridge")
            consent.validate()
        t0 = time.perf_counter()
        report = self.qualify(clips, progress)
        if progress:
            progress("Fitting speaker subspace", 0.95)
        cart = self.build_cartridge(report, consent, label)
        for s in report.segments:  # raw / near-raw audio is released immediately
            s.wave24 = s.wave16 = None  # type: ignore[assignment]
        if consent_audio:
            if progress:
                progress("Verifying spoken consent", 0.97)
            consent.spoken = self.verify_spoken_consent(consent_audio, consent.speaker_label, cart.embedding)
        if self.cfg.safety.require_spoken_consent and consent.verification != "spoken-verified":
            reasons = (consent.spoken or {}).get("reasons") or ["no consent recording was provided"]
            cart.purge()
            raise ConsentError("Spoken consent could not be verified: " + "; ".join(reasons))
        cart.frontend["onboarding_sec"] = round(time.perf_counter() - t0, 2)
        return cart, report

    def verify_spoken_consent(self, data: bytes, name: str, reference_embedding: np.ndarray) -> dict:
        """ASR the consent recording and compare its voice with the cartridge centroid."""
        x, _ = load_audio(data, 16000)
        transcript = self.transcriber.transcribe(x).text
        similarity = cosine(self.encoder.embed(x), reference_embedding)
        result = assess_spoken_consent(transcript, spoken_consent_text(name), similarity,
                                       self.cfg.safety.spoken_consent_max_wer, self.cfg.safety.spoken_consent_min_sim)
        # anti-spoofing: a consent sentence generated by Mirage itself carries its watermark
        det = self.watermarker.detect(x, 16000)
        result["synthetic_watermark"] = bool(det.detected)
        if det.detected:
            result["verified"] = False
            result["reasons"] = result["reasons"] + ["the consent recording is synthetic (Mirage watermark detected)"]
        result["sha256"] = sha256_hex(data)
        return result

    def qualify(self, clips: list[ClipInput], progress: Progress | None = None) -> FrontEndReport:
        """Stage 2 only (front-end report with qualified segments)."""
        return self.frontend.process(clips, self.encoder.embed_batch, progress)

    def build_cartridge(self, report: FrontEndReport, consent: ConsentRecord, label: str | None = None,
                        segments: list | None = None) -> SpeakerCartridge:
        """Stage 3: fit the subspace on ``segments`` (default: all qualified) and pack a cartridge."""
        from mirage.speaker.weighting import barycentric_weights

        segs = list(segments if segments is not None else report.segments)
        if segments is not None:  # re-normalise barycentric weights over the chosen subset
            w = barycentric_weights(np.array([s.quality for s in segs]), self.cfg.frontend.weight_temperature)
        else:
            w = np.array([s.weight for s in segs])
        t1 = time.perf_counter()
        sub = fit_subspace([s.mel for s in segs], [torch.from_numpy(s.speech_mask) for s in segs],
                           list(w), self.cfg.subspace)
        fit_sec = time.perf_counter() - t1
        weights = np.asarray(w, dtype=np.float64)
        anchors = [Anchor(mel=s.mel.to(torch.float16), speech_mask=torch.from_numpy(s.speech_mask.copy()),
                          text=s.transcript, weight=float(wi), duration_sec=s.duration, snr_db=s.snr_db,
                          asr_confidence=s.asr_confidence, consistency=s.consistency, quality=s.quality,
                          f0=s.f0.to_dict(), source=s.source, source_index=s.source_index, rms_dbfs=s.rms_dbfs,
                          denoised=s.denoised, novelty=s.novelty) for s, wi in zip(segs, weights)]
        embs = np.stack([s.embedding for s in segs])
        consent.source_sha256 = list(report.source_hashes)
        ttl = self.cfg.safety.cartridge_ttl_hours
        return SpeakerCartridge(
            label=label or consent.speaker_label, anchors=anchors, subspace=sub,
            embedding=centroid(embs, weights), f0=pooled_f0_bounds([s.f0 for s in segs], list(weights)),
            self_similarity=pairwise_mean_similarity(embs), consent=consent,
            frontend={**report.summary(), "subspace_fit_sec": round(fit_sec, 4)},
            models=self.model_ids(), expires_at=(time.time() + ttl * 3600) if ttl and ttl > 0 else None,
        )

    def update_transcript(self, cart: SpeakerCartridge, index: int, text: str) -> None:
        text = normalize_text(text)
        if len(text.split()) < 1:
            raise ValueError("Transcript cannot be empty")
        cart.anchors[index].text = text
        self._anchor_cache.pop(cart.id, None)

    def prepare_anchors(self, cart: SpeakerCartridge) -> list[PreparedAnchor]:
        stamp = hash(tuple((a.text, round(a.weight, 6)) for a in cart.anchors))
        cached = self._anchor_cache.get(cart.id)
        if cached and cached[0] == stamp:
            return cached[1]
        prepared = [PreparedAnchor(mel=a.mel.to(self.device, torch.float32), prompt_text=a.prompt_text, weight=a.weight)
                    for a in cart.anchors]
        self._anchor_cache[cart.id] = (stamp, prepared)
        return prepared

    def forget(self, cartridge_id: str) -> None:
        self._anchor_cache.pop(cartridge_id, None)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # --------------------------------------------------------------- synthesis

    def resolve_config(self, options: SynthesisOptions) -> MirageConfig:
        cfg = apply_preset(self.cfg, options.preset)
        if options.msfs:
            cfg = apply_overrides(cfg, {"msfs": options.msfs})
        if options.gate is not None:
            cfg.gate.enabled = bool(options.gate)
        if options.max_retries is not None:
            cfg.gate.max_retries = int(options.max_retries)
        if options.candidates is not None:
            cfg.gate.candidates = max(1, int(options.candidates))
        if options.watermark is not None:
            cfg.safety.watermark = bool(options.watermark)
        return cfg

    def synthesize(self, cart: SpeakerCartridge, text: str, options: SynthesisOptions | None = None,
                   progress: Progress | None = None) -> SynthesisResult:
        options = options or SynthesisOptions()
        cfg = self.resolve_config(options)
        if self.cfg.safety.require_consent:
            cart.consent.validate()
        if cart.expired():
            raise ConsentError("This voice cartridge has expired and must be re-created")
        norm = normalize_text(text)
        if not norm or len(norm) < 2:
            raise ValueError("Nothing to say: the text is empty after normalisation")

        anchors = self.prepare_anchors(cart)
        if cfg.msfs.max_anchors:
            order = sorted(range(len(anchors)), key=lambda i: -anchors[i].weight)[: cfg.msfs.max_anchors]
            anchors = [anchors[i] for i in sorted(order)]
        weights = MSFSSampler.resolve_weights(anchors, cfg.msfs.weighting)
        fpb = sum(w * a.frames_per_byte for w, a in zip(weights, anchors))
        max_anchor_sec = max(a.length for a in anchors) / FRAMES_PER_SEC
        room = min(cfg.output.chunk_max_sec, MAX_SEQUENCE_SEC - max_anchor_sec) - max(0.0, cfg.msfs.opening_pause_sec)
        budget = max(4.0, room)
        max_bytes = max(40, int(budget * FRAMES_PER_SEC / max(fpb, 1e-3) * cfg.msfs.speed))
        chunks = chunk_text(norm, max_bytes)
        base_seed = options.seed if options.seed is not None else random.randrange(2**31 - 10**6)
        gate_on = cfg.gate.enabled
        # best-of-N: at least `n_min` takes per chunk (scored by the gate, best one kept); extra takes up to
        # `n_max` only while no take has passed the gate. The take budget limits N for voices with many anchors under
        # the full schedule (one transformer pass per anchor and step), unless the request set N explicitly.
        n_min = max(1, int(cfg.gate.candidates)) if gate_on else 1
        if gate_on and options.candidates is None and cfg.gate.take_budget:
            passes_per_step = len(anchors) if cfg.msfs.anchor_schedule == "full" else 1
            n_min = max(1, min(n_min, int(cfg.gate.take_budget) // passes_per_step))
        n_max = max(n_min, int(cfg.gate.max_retries) + 1) if gate_on else 1
        t_start = time.perf_counter()

        waves, chunk_reports, traces = [], [], []
        sample_sec = vocode_sec = gate_sec = 0.0
        total_passes = 0
        with track_peak_memory(self.device) as mem:
            for ci, chunk in enumerate(chunks):
                takes: list[tuple[np.ndarray, Any, Any, int]] = []
                for attempt in range(n_max):
                    seed = base_seed + 7919 * ci + 104729 * attempt

                    def _p(step: int, n: int, ci=ci, attempt=attempt) -> None:
                        if progress:
                            within = min(1.0, (attempt + step / n) / n_min)
                            label = f"Chunk {ci + 1}/{len(chunks)}"
                            if attempt < n_min and n_min > 1:
                                label += f" (take {attempt + 1} of {n_min})"
                            elif attempt >= n_min:
                                label += f" (retry {attempt - n_min + 1})"
                            progress(label, (ci + within) / len(chunks))

                    out = self.sampler.sample(anchors, chunk, cfg.msfs, subspace=cart.subspace, seed=seed, progress=_p)
                    sample_sec += out.elapsed_sec
                    total_passes += out.forward_passes
                    t0 = time.perf_counter()
                    wav = self.vocoder.decode(out.mel)
                    vocode_sec += time.perf_counter() - t0
                    gres = None
                    if gate_on:
                        if progress:
                            progress(f"Verifying chunk {ci + 1}/{len(chunks)}",
                                     (ci + min(1.0, (attempt + 1) / n_min)) / len(chunks))
                        t0 = time.perf_counter()
                        gres = self.gate.evaluate(wav, SAMPLE_RATE, chunk, cart.embedding, cart.f0)
                        gate_sec += time.perf_counter() - t0
                    takes.append((wav, out, gres, attempt))
                    if gres is None or (len(takes) >= n_min and any(t[2].passed for t in takes)):
                        break
                pick = select_best([t[2] for t in takes], cfg.gate.select_wer_tolerance) if gate_on else 0
                wav, out, gres, attempt = takes[pick]
                waves.append(wav)
                traces.append(out.trace)
                chunk_reports.append({
                    "index": ci, "text": chunk, "seconds": round(len(wav) / SAMPLE_RATE, 2), "seed": out.seed,
                    "attempts": len(takes), "chosen_attempt": attempt, "best_of": n_min,
                    "gate": gres.to_dict() if gres else None, "steering": _steer_summary(out.trace),
                    "takes": [{"sim": None if t[2].sim is None else round(float(t[2].sim), 4),
                               "wer": None if t[2].wer is None else round(float(t[2].wer), 4),
                               "passed": bool(t[2].passed)} for t in takes] if gate_on and len(takes) > 1 else None,
                })

        wave = crossfade_concat(waves, SAMPLE_RATE, cfg.output.crossfade_sec)
        if cfg.output.loudness == "match":
            target = float(np.clip(cart.loudness_dbfs, cfg.output.min_dbfs, cfg.output.max_dbfs))
        else:
            target = cfg.output.target_dbfs
        wave = normalize_loudness(wave, target, cfg.output.peak_ceiling)
        duration = len(wave) / SAMPLE_RATE
        compute_sec = time.perf_counter() - t_start

        identity = self.identity_profile(wave, cart) if duration >= 6.0 else None

        wm_info = None
        if cfg.safety.watermark:
            job_ctx = f"{cart.id}:{uuid.uuid4().hex}"
            payload = payload_from_key(self.secret, job_ctx, nbits=16)
            wm = self.watermarker
            wave = wm.embed(wave, SAMPLE_RATE, payload)
            det = wm.detect(wave, SAMPLE_RATE)
            wm_info = {"backend": wm.name, "payload_hex": det.payload_hex, "embedded_payload": payload,
                       "verified": bool(det.detected), "payload_match": det.payload == payload,
                       "score": round(det.score, 4), "bit_confidence": round(det.bit_confidence or 0.0, 4)}

        info = wav_info(cart.id, wm_info["payload_hex"] if wm_info else None, wm_info["backend"] if wm_info else None)
        wav_bytes = encode_wav(wave, SAMPLE_RATE, info)
        params = {"preset": options.preset, "msfs": _jsonable(cfg.msfs.__dict__), "gate": cfg.gate.enabled,
                  "best_of": n_min, "base_seed": base_seed, "n_anchors": len(anchors)}
        metrics = {
            "duration_sec": round(duration, 2), "compute_sec": round(compute_sec, 2),
            "rtf": round(compute_sec / max(duration, 1e-3), 3),
            "sample_sec": round(sample_sec, 2), "vocode_sec": round(vocode_sec, 2), "gate_sec": round(gate_sec, 2),
            "forward_passes": total_passes, "peak_vram_mb": round(mem.peak_mb, 1),
        }
        manifest = build_manifest(audio_bytes=wav_bytes, text=norm, cartridge_id=cart.id,
                                  consent_sha256=sha256_hex(repr(cart.consent.to_dict()).encode()),
                                  watermark=wm_info, params=params, metrics=metrics, models=self.model_ids())
        report = {"text": norm, "chunks": chunk_reports, "metrics": metrics, "identity": identity,
                  "watermark": wm_info, "params": params, "disclosure": info["comment"]}
        return SynthesisResult(wave=wave, sr=SAMPLE_RATE, wav_bytes=wav_bytes, report=report, manifest=manifest)

    def identity_profile(self, wave: np.ndarray, cart: SpeakerCartridge) -> dict:
        """Windowed ECAPA similarity to the cartridge centroid (long-utterance drift)."""
        w16 = resample(wave, SAMPLE_RATE, 16000)
        times, embs = self.encoder.embed_windows(w16, 3.0, 1.5)
        sims = embs @ cart.embedding / (np.linalg.norm(cart.embedding) + 1e-9)
        slope = float(np.polyfit(times, sims, 1)[0] * 60.0) if len(times) >= 3 else 0.0
        return {"times": [round(float(t), 2) for t in times], "similarity": [round(float(s), 4) for s in sims],
                "mean": round(float(np.mean(sims)), 4), "min": round(float(np.min(sims)), 4),
                "slope_per_min": round(slope, 4)}

    # ---------------------------------------------------------------- detect

    def detect(self, data: bytes) -> dict:
        x, sr = load_audio(data)
        det = self.watermarker.detect(x, sr)
        meta = read_wav_metadata(data)
        return {"watermark": det.to_dict(), "metadata": meta, "duration_sec": round(len(x) / sr, 2),
                "disclosed_as_ai": "AI-GENERATED" in (meta.get("comment", "") or "").upper()}


def _steer_summary(trace: list[dict]) -> dict:
    if not trace:
        return {"active": False}
    active = [t for t in trace if t.get("corr_rms", 0) > 0]
    return {
        "active": bool(active),
        "steps": len(trace),
        "mean_active_windows": round(float(np.mean([t.get("active", 0) for t in trace])), 4),
        "mean_correction_rms": round(float(np.mean([t.get("corr_rms", 0) for t in trace])), 5),
        "final_correction_rms": round(float(trace[-1].get("corr_rms", 0)), 5),
        "mean_mahalanobis": round(float(np.mean([t.get("maha", 0) for t in trace])), 3),
    }


def _jsonable(d: dict) -> dict:
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in d.items()}
