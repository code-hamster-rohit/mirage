"""Decoding/encoding audio without system FFmpeg.

* ``soundfile`` (bundled libsndfile) decodes WAV/FLAC/OGG/MP3.
* Anything else (m4a, webm/opus, ...) falls back to an FFmpeg binary — either
  one on PATH or the one shipped by the ``imageio-ffmpeg`` wheel.
* WAV output can carry RIFF ``LIST/INFO`` metadata (used for AI disclosure).
"""

from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf


class AudioDecodeError(ValueError):
    """Raised when an input cannot be decoded as audio."""


def _to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 2:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32)


def ffmpeg_executable() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _decode_with_ffmpeg(data: bytes, sr: int) -> np.ndarray:
    exe = ffmpeg_executable()
    if exe is None:
        raise AudioDecodeError("Unsupported audio format and no FFmpeg available (pip install imageio-ffmpeg).")
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-acodec", "pcm_f32le",
           "-ac", "1", "-ar", str(sr), "pipe:1"]
    try:
        proc = subprocess.run(cmd, input=data, capture_output=True, timeout=180)
    except subprocess.TimeoutExpired as exc:  # pragma: no cover
        raise AudioDecodeError("FFmpeg timed out while decoding audio") from exc
    if proc.returncode != 0 or not proc.stdout:
        raise AudioDecodeError("Could not decode audio: " + proc.stderr.decode(errors="ignore")[-300:])
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """High-quality band-limited resampling (soxr)."""
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    import soxr

    return soxr.resample(np.asarray(x, dtype=np.float32), sr_in, sr_out, quality="HQ").astype(np.float32)


def load_audio(src: str | Path | bytes | bytearray | BinaryIO, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Decode ``src`` into a mono float32 array, optionally resampled to ``target_sr``."""
    if isinstance(src, (str, Path)):
        data = Path(src).read_bytes()
    elif isinstance(src, (bytes, bytearray, memoryview)):
        data = bytes(src)
    else:
        data = src.read()
    if not data:
        raise AudioDecodeError("Empty upload")
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        x = _to_mono(np.asarray(x))
    except Exception:
        sr = int(target_sr or 24_000)
        x = _decode_with_ffmpeg(data, sr)
    if x.size == 0:
        raise AudioDecodeError("Audio contains no samples")
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if target_sr and sr != target_sr:
        x, sr = resample(x, sr, target_sr), int(target_sr)
    return x, int(sr)


_INFO_FIELDS = {"title", "copyright", "software", "artist", "comment", "date", "album", "license", "genre"}


def _ascii(value: str) -> str:
    return str(value).encode("ascii", "replace").decode("ascii")


def encode_wav(y: np.ndarray, sr: int, metadata: dict[str, str] | None = None, subtype: str = "PCM_16") -> bytes:
    """Encode a mono signal as WAV bytes with optional RIFF INFO metadata."""
    buf = io.BytesIO()
    y = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    with sf.SoundFile(buf, "w", samplerate=int(sr), channels=1, subtype=subtype, format="WAV") as fh:
        for key, value in (metadata or {}).items():
            if key in _INFO_FIELDS and value:
                setattr(fh, key, _ascii(value))
        fh.write(y)
    return buf.getvalue()


def save_wav(path: str | Path, y: np.ndarray, sr: int, metadata: dict[str, str] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_wav(y, sr, metadata))
    return path


def read_wav_metadata(src: str | Path | bytes) -> dict[str, str]:
    """Read RIFF INFO strings (e.g. the Mirage disclosure) from a WAV file."""
    data = Path(src).read_bytes() if isinstance(src, (str, Path)) else bytes(src)
    try:
        with sf.SoundFile(io.BytesIO(data)) as fh:
            return dict(fh.copy_metadata())
    except Exception:
        return {}
