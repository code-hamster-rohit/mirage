"""Mirage — consent-first few-shot voice cloning.

Mirage implements *Multi-Clip Subspace Flow Steering* (MSFS), a training-free
inference layer over the pretrained F5-TTS conditional-flow-matching model:

* every consented reference clip becomes an *anchor* of a barycentric
  (product-of-experts) velocity field;
* the speaker's long-term spectral envelope is modelled as a probabilistic
  affine subspace (truncated SVD / PPCA) and used as a minimal-correction
  guardrail on the ODE's endpoint estimate;
* outputs pass a quality gate, are watermarked and carry disclosure metadata.

Heavy dependencies (torch models) are imported lazily, so ``import mirage``
is cheap.  Use :class:`mirage.engine.MirageEngine` for end-to-end work.
"""

from __future__ import annotations

__version__ = "1.1.0"

__all__ = ["__version__", "MirageEngine", "MirageConfig", "load_config"]


def __getattr__(name: str):  # lazy exports
    if name == "MirageEngine":
        from mirage.engine import MirageEngine

        return MirageEngine
    if name in {"MirageConfig", "load_config"}:
        from mirage import config

        return getattr(config, name)
    raise AttributeError(f"module 'mirage' has no attribute {name!r}")
