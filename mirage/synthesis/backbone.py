"""Frozen F5-TTS DiT backbone exposed as a conditional velocity field v_theta(x_t, t; c, y).

Only the transformer is used — the sampling loop lives in :mod:`mirage.synthesis.msfs`,
which is what lets MSFS blend several conditionings per ODE step.
"""

from __future__ import annotations

import inspect
import threading
from importlib.resources import files

import torch
import yaml

from mirage.config import MirageConfig, N_MELS
from mirage.utils.log import get_logger

log = get_logger("mirage.backbone")

CHECKPOINTS = {
    "F5TTS_v1_Base": ("SWivid/F5-TTS", "F5TTS_v1_Base/model_1250000.safetensors"),
    "F5TTS_Base": ("SWivid/F5-TTS", "F5TTS_Base/model_1200000.safetensors"),
}


class F5Backbone:
    def __init__(self, cfg: MirageConfig, device: torch.device, dtype: torch.dtype) -> None:
        from f5_tts.model.backbones.dit import DiT
        from f5_tts.model.utils import get_tokenizer

        self.device, self.dtype = device, dtype
        self.model_name = cfg.f5_model
        arch_path = files("f5_tts").joinpath(f"configs/{cfg.f5_model}.yaml")
        with open(str(arch_path), "r", encoding="utf-8") as fh:
            spec = yaml.safe_load(fh)["model"]
        if spec.get("backbone", "DiT") != "DiT":
            raise ValueError("Mirage supports DiT-based F5-TTS checkpoints")
        arch = dict(spec["arch"])
        vocab_path = cfg.vocab or str(files("f5_tts").joinpath("infer/examples/vocab.txt"))
        self.vocab_char_map, vocab_size = get_tokenizer(vocab_path, "custom")

        ckpt = cfg.f5_ckpt or self._download(cfg.f5_model)
        transformer = DiT(**arch, text_num_embeds=vocab_size, mel_dim=N_MELS)
        state = self._load_state(ckpt)
        missing, unexpected = transformer.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"F5-TTS checkpoint is missing {len(missing)} transformer weights, e.g. {missing[:3]}")
        self.transformer = transformer.to(device=device, dtype=dtype).eval()
        for p in self.transformer.parameters():
            p.requires_grad_(False)
        params = inspect.signature(self.transformer.forward).parameters
        self._has_cfg_infer = "cfg_infer" in params
        self._has_cache = "cache" in params
        self._lock = threading.Lock()
        self.ckpt_path = str(ckpt)
        log.info("F5-TTS %s loaded on %s (%s)", cfg.f5_model, device, str(dtype).replace("torch.", ""))

    @staticmethod
    def _download(model_name: str) -> str:
        from huggingface_hub import hf_hub_download

        if model_name not in CHECKPOINTS:
            raise ValueError(f"Unknown F5-TTS model '{model_name}'; set f5_ckpt to a local checkpoint")
        repo, filename = CHECKPOINTS[model_name]
        return hf_hub_download(repo, filename)

    @staticmethod
    def _load_state(path: str) -> dict[str, torch.Tensor]:
        if str(path).endswith(".safetensors"):
            from safetensors.torch import load_file

            raw = load_file(str(path), device="cpu")
        else:
            raw = torch.load(str(path), map_location="cpu", weights_only=True)
            raw = raw.get("ema_model_state_dict", raw.get("model_state_dict", raw))
        state = {}
        for k, v in raw.items():
            k = k.replace("ema_model.", "")
            if k.startswith("transformer."):
                state[k[len("transformer."):]] = v
        return state

    # --------------------------------------------------------------- API

    def tokenize(self, text: str) -> torch.Tensor:
        from f5_tts.model.utils import convert_char_to_pinyin, list_str_to_idx

        chars = convert_char_to_pinyin([text])
        return list_str_to_idx(chars, self.vocab_char_map).to(self.device)

    @torch.inference_mode()
    def velocity(self, x: torch.Tensor, cond: torch.Tensor, text: torch.Tensor, t: float,
                 cfg_strength: float = 2.0) -> torch.Tensor:
        """Classifier-free-guided velocity for a batch of sequences (returns float32)."""
        b = x.shape[0]
        x = x.to(self.dtype)
        cond = cond.to(self.dtype)
        time = torch.full((b,), float(t), device=self.device, dtype=self.dtype)
        kw = {"cache": False} if self._has_cache else {}
        with self._lock:
            if cfg_strength < 1e-5:
                out = self.transformer(x=x, cond=cond, text=text, time=time, mask=None,
                                       drop_audio_cond=False, drop_text=False, **kw)
                return out.float()
            if self._has_cfg_infer:
                both = self.transformer(x=x, cond=cond, text=text, time=time, mask=None, cfg_infer=True, **kw)
                pred, null = torch.chunk(both, 2, dim=0)
            else:  # older F5-TTS releases
                pred = self.transformer(x=x, cond=cond, text=text, time=time, drop_audio_cond=False, drop_text=False)
                null = self.transformer(x=x, cond=cond, text=text, time=time, drop_audio_cond=True, drop_text=True)
        pred, null = pred.float(), null.float()
        return pred + (pred - null) * cfg_strength
