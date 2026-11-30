"""Logging setup shared by the CLI and the server."""

from __future__ import annotations

import logging
import os

_CONFIGURED = False


def get_logger(name: str = "mirage") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        level = os.environ.get("MIRAGE_LOG_LEVEL", "INFO").upper()
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
        _CONFIGURED = True
    return logging.getLogger(name)


def quiet_third_party() -> None:
    """Silence noisy third-party warnings/loggers that are irrelevant to users."""
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*weight_norm.*")
    warnings.filterwarnings("ignore", message=".*attn_mask_enabled.*")
    warnings.filterwarnings("ignore", message=".*sample_rate.*will be ignored.*")
    for noisy in ("speechbrain", "faster_whisper", "httpx", "urllib3", "huggingface_hub", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
