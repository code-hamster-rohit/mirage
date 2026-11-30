"""Device / dtype selection and GPU-memory accounting."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch


def resolve_device(pref: str = "auto") -> torch.device:
    if pref and pref != "auto":
        dev = torch.device(pref)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda:0")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(device: torch.device, pref: str = "auto") -> torch.dtype:
    if pref == "float32":
        return torch.float32
    if pref == "float16":
        return torch.float16
    if pref == "bfloat16":
        return torch.bfloat16
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.float16 if major >= 7 else torch.float32
    return torch.float32


def device_summary(device: torch.device) -> dict:
    info = {"device": str(device), "cuda": torch.cuda.is_available(), "torch": torch.__version__}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            gpu=props.name,
            vram_total_mb=round(props.total_memory / 2**20),
            vram_allocated_mb=round(torch.cuda.memory_allocated(device) / 2**20),
        )
    return info


@dataclass
class PeakMemory:
    peak_mb: float = 0.0


@contextlib.contextmanager
def track_peak_memory(device: torch.device):
    """Context manager reporting peak allocated CUDA memory (MB) inside the block."""
    result = PeakMemory()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    try:
        yield result
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            result.peak_mb = torch.cuda.max_memory_allocated(device) / 2**20
