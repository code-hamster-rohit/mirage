"""Imperceptible provenance watermarking.

* :class:`AudioSealWatermarker` — Meta AudioSeal (localized, 16-bit payload).
  AudioSeal >= 0.2 runs at 16 kHz only, so the watermark residual is generated
  on a 16 kHz copy and band-limited-upsampled back onto the 24 kHz output.
* :class:`SpreadSpectrumWatermarker` — keyed, dependency-free fallback that
  modulates STFT magnitudes with secret +-1 patterns (sync + 16 payload bits)
  and detects by correlation, with a z-score per block for localisation.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import threading
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torchaudio.functional as AF


@dataclass
class WatermarkDetection:
    backend: str
    detected: bool
    score: float  # audioseal: fraction of frames flagged; spread: sync z-score
    threshold: float
    payload: list[int] | None = None
    payload_hex: str | None = None
    bit_confidence: float | None = None
    curve: list[float] = field(default_factory=list)  # localisation curve (0..1)
    curve_hop_sec: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = round(float(self.score), 4)
        return d


def bits_to_hex(bits: list[int]) -> str:
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return f"{value:0{(len(bits) + 3) // 4}x}"


def payload_from_key(key: bytes, context: str, nbits: int = 16) -> list[int]:
    import hashlib
    import hmac

    digest = hmac.new(key, context.encode(), hashlib.sha256).digest()
    value = int.from_bytes(digest[:4], "big")
    return [(value >> (nbits - 1 - i)) & 1 for i in range(nbits)]


_HAS_TRITON = importlib.util.find_spec("triton") is not None
if not _HAS_TRITON:  # AudioSeal's moshi encoder calls torch.compile, which needs Triton (absent on Windows)
    os.environ.setdefault("NO_TORCH_COMPILE", "1")


def _no_compile():
    if _HAS_TRITON:
        return contextlib.nullcontext()
    try:
        from audioseal.libs.moshi.utils.compile import no_compile

        return no_compile()
    except Exception:
        return contextlib.nullcontext()


def _curve(values: np.ndarray, n_points: int = 200) -> list[float]:
    if values.size == 0:
        return []
    n = min(n_points, values.size)
    edges = np.linspace(0, values.size, n + 1).astype(int)
    return [round(float(values[a:b].mean()), 4) for a, b in zip(edges[:-1], edges[1:]) if b > a]


class AudioSealWatermarker:
    name = "audioseal"
    nbits = 16

    def __init__(self, device: torch.device | str = "cpu", threshold: float = 0.5) -> None:
        self.device = torch.device(device)
        self.threshold = threshold
        self._gen = None
        self._det = None
        self._lock = threading.Lock()

    def _load(self):
        if self._gen is None:
            from audioseal import AudioSeal

            self._gen = AudioSeal.load_generator("audioseal_wm_16bits").eval().to(self.device)
            self._det = AudioSeal.load_detector("audioseal_detector_16bits").eval().to(self.device)
            with _no_compile(), torch.inference_mode():  # smoke-test so 'auto' can fall back cleanly
                probe = torch.zeros(1, 1, 16000, device=self.device)
                self._det(self._gen(probe, message=torch.zeros(1, self.nbits, dtype=torch.long, device=self.device)))
        return self._gen, self._det

    @torch.inference_mode()
    def embed(self, wave: np.ndarray, sr: int, payload: list[int]) -> np.ndarray:
        gen, _ = self._load()
        x = torch.from_numpy(np.asarray(wave, dtype=np.float32)).to(self.device)
        x16 = AF.resample(x, sr, 16000) if sr != 16000 else x
        msg = torch.tensor(payload, dtype=torch.long, device=self.device)[None]
        with self._lock, _no_compile():
            wm16 = gen.get_watermark(x16[None, None], message=msg)[0, 0]
        wm = AF.resample(wm16, 16000, sr) if sr != 16000 else wm16
        if wm.numel() < x.numel():
            wm = torch.nn.functional.pad(wm, (0, x.numel() - wm.numel()))
        return (x + wm[: x.numel()]).cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def detect(self, wave: np.ndarray, sr: int) -> WatermarkDetection:
        _, det = self._load()
        x = torch.from_numpy(np.asarray(wave, dtype=np.float32)).to(self.device)
        x16 = AF.resample(x, sr, 16000) if sr != 16000 else x
        with self._lock, _no_compile():
            result, message = det(x16[None, None])
        frame_p = result[0, 1].float().cpu().numpy()
        score = float(np.mean(frame_p > 0.5))
        bits_p = message[0].float().cpu().numpy()
        bits = [int(b > 0.5) for b in bits_p]
        return WatermarkDetection(
            backend=self.name, detected=score >= self.threshold, score=score, threshold=self.threshold,
            payload=bits, payload_hex=bits_to_hex(bits), bit_confidence=float(np.mean(np.abs(bits_p - 0.5)) * 2),
            curve=_curve(frame_p), curve_hop_sec=len(frame_p) / 16000 / max(1, len(_curve(frame_p))),
        )


class SpreadSpectrumWatermarker:
    """Keyed multiplicative spread-spectrum watermark in the STFT-magnitude domain."""

    name = "spread"
    nbits = 16
    SR, N_FFT, HOP, BLOCK = 16000, 512, 256, 32
    LO_BIN, HI_BIN = 16, 160  # 500 Hz .. 5 kHz
    CELL_F, CELL_T = 4, 4  # pattern cells: wider than the Hann main lobe, longer than the 50 % overlap

    def __init__(self, key: bytes, alpha: float = 0.16, threshold: float = 5.0) -> None:
        import hashlib

        self.key = key
        self.alpha = alpha  # +-1.3 dB magnitude modulation, ~24 dB below the speech
        # z-score threshold: the max over the 256-way alignment search stays < 4 on clean speech
        self.threshold = threshold
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key + b"ss-wm").digest()[:8], "big"))
        self.nf = (self.HI_BIN - self.LO_BIN) // self.CELL_F
        self.nt = self.BLOCK // self.CELL_T
        self.sync = rng.choice([-1.0, 1.0], size=(self.nf, self.nt))
        self.bit_patterns = rng.choice([-1.0, 1.0], size=(self.nbits, self.nf, self.nt))

    def _pattern(self, payload: list[int]) -> np.ndarray:
        signs = np.array([1.0 if b else -1.0 for b in payload])[:, None, None]
        p = self.sync + (signs * self.bit_patterns).sum(0) / np.sqrt(self.nbits)
        p = p / np.sqrt(2.0)
        return np.repeat(np.repeat(p, self.CELL_F, 0), self.CELL_T, 1)  # (bins, BLOCK frames)

    def _stft(self, x: np.ndarray) -> torch.Tensor:
        return torch.stft(torch.from_numpy(x), self.N_FFT, self.HOP, window=torch.hann_window(self.N_FFT),
                          return_complex=True)

    def embed(self, wave: np.ndarray, sr: int, payload: list[int]) -> np.ndarray:
        from mirage.audio.io import resample

        x = np.asarray(wave, dtype=np.float32)
        x16 = resample(x, sr, self.SR)
        spec = self._stft(x16)
        T = spec.shape[1]
        pat = np.tile(self._pattern(payload), (1, int(np.ceil(T / self.BLOCK))))[:, :T]
        gain = np.ones(spec.shape, dtype=np.float32)
        gain[self.LO_BIN:self.LO_BIN + pat.shape[0]] = 1.0 + self.alpha * pat
        y16 = torch.istft(spec * torch.from_numpy(gain), self.N_FFT, self.HOP, window=torch.hann_window(self.N_FFT),
                          length=x16.size).numpy()
        residual = resample(y16 - x16, self.SR, sr)
        out = x.copy()
        n = min(out.size, residual.size)
        out[:n] += residual[:n]
        return out

    def _cells(self, x16: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Whitened, robustly standardised log-magnitude pooled into pattern cells -> (cells, energy)."""
        spec = self._stft(x16)
        mag = spec.abs().numpy()[self.LO_BIN:self.LO_BIN + self.nf * self.CELL_F] + 1e-7
        logm = np.log(mag)
        env = np.apply_along_axis(lambda c: np.convolve(c, np.ones(9) / 9.0, mode="same"), 0, logm)
        env = np.apply_along_axis(lambda r: np.convolve(r, np.ones(5) / 5.0, mode="same"), 1, env)
        res = logm - env
        res = np.clip(res / (res.std(axis=1, keepdims=True) + 1e-6), -2.5, 2.5)
        return (res, mag.mean(0)) if res.shape[1] >= self.BLOCK else None

    def _pool(self, res: np.ndarray, energy: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray]:
        n = (res.shape[1] - start) // self.CELL_T
        r = res[:, start: start + n * self.CELL_T].reshape(self.nf, self.CELL_F, n, self.CELL_T).mean(axis=(1, 3))
        e = energy[start: start + n * self.CELL_T].reshape(n, self.CELL_T).mean(1)
        return r, e > np.percentile(e, 30)

    @staticmethod
    def _highpass(a: np.ndarray) -> np.ndarray:
        """Cell minus the mean of its 8 neighbours: removes stationary harmonic structure."""
        p = np.pad(a, 1, mode="edge")
        nb = sum(p[1 + di: p.shape[0] - 1 + di, 1 + dj: p.shape[1] - 1 + dj]
                 for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0))
        return a - nb / 8.0

    def _z(self, pooled: np.ndarray, active: np.ndarray, pattern: np.ndarray, phase: int) -> float:
        n = pooled.shape[1]
        idx = (np.arange(n) + phase) % self.nt
        tmpl = self._highpass(pattern[:, idx])  # matched filter: same high-pass on the template
        prod = (self._highpass(pooled) * tmpl)[:, active]
        if prod.size < 8:
            return 0.0
        return float(prod.mean() / (prod.std() / np.sqrt(prod.size) + 1e-12))

    def detect(self, wave: np.ndarray, sr: int) -> WatermarkDetection:
        from mirage.audio.io import resample

        x16 = resample(np.asarray(wave, dtype=np.float32), sr, self.SR)
        best = None
        for offset in range(0, self.HOP, self.HOP // 8):  # sub-hop alignment
            cells = self._cells(x16[offset:])
            if cells is None:
                continue
            res, energy = cells
            for start in range(self.CELL_T):  # cell alignment
                pooled, active = self._pool(res, energy, start)
                for phase in range(self.nt):  # block phase
                    z = self._z(pooled, active, self.sync, phase)
                    if best is None or z > best[0]:
                        best = (z, pooled, active, phase, offset + start * self.HOP)
        if best is None:
            return WatermarkDetection(self.name, False, 0.0, self.threshold)
        z, pooled, active, phase, _ = best
        zs = [self._z(pooled, active, self.bit_patterns[b], phase) for b in range(self.nbits)]
        bits = [int(v > 0) for v in zs]
        idx = (np.arange(pooled.shape[1]) + phase) % self.nt
        per_cell = (pooled * self.sync[:, idx]).mean(0)
        win = np.convolve(per_cell, np.ones(self.nt) / self.nt, mode="same")
        curve = 1.0 / (1.0 + np.exp(-(win / (per_cell.std() / np.sqrt(self.nt) + 1e-9) - 2.0)))
        hop_sec = self.CELL_T * self.HOP / self.SR
        c = _curve(curve)
        return WatermarkDetection(
            backend=self.name, detected=bool(z >= self.threshold), score=z, threshold=self.threshold,
            payload=bits, payload_hex=bits_to_hex(bits), bit_confidence=float(np.mean([min(1.0, abs(v) / 4) for v in zs])),
            curve=c, curve_hop_sec=len(curve) * hop_sec / max(1, len(c)),
        )


def make_watermarker(backend: str, device: torch.device | str, key: bytes):
    if backend in ("auto", "audioseal"):
        try:
            wm = AudioSealWatermarker(device)
            wm._load()
            return wm
        except Exception:
            if backend == "audioseal":
                raise
    return SpreadSpectrumWatermarker(key)
