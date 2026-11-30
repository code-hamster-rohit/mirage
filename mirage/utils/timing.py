"""Lightweight stopwatch for per-stage latency reporting."""

from __future__ import annotations

import contextlib
import time
from collections import OrderedDict


class Stopwatch:
    def __init__(self) -> None:
        self.laps: "OrderedDict[str, float]" = OrderedDict()

    @contextlib.contextmanager
    def lap(self, name: str, sync_cuda: bool = False):
        if sync_cuda:
            _cuda_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if sync_cuda:
                _cuda_sync()
            self.laps[name] = self.laps.get(name, 0.0) + time.perf_counter() - t0

    def as_dict(self, digits: int = 3) -> dict[str, float]:
        return {k: round(v, digits) for k, v in self.laps.items()}

    @property
    def total(self) -> float:
        return sum(self.laps.values())


def _cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # pragma: no cover
        pass
