from __future__ import annotations

from contextlib import nullcontext
from typing import ContextManager

import torch


def normalize_mixed_precision(mode: str | None) -> str:
    if mode is None:
        return "none"
    out = str(mode).strip().lower()
    if out not in {"none", "bf16", "fp16"}:
        raise ValueError(f"Unsupported mixed precision mode: {mode}")
    return out


def autocast_context(device: torch.device, mode: str | None) -> ContextManager:
    amp_mode = normalize_mixed_precision(mode)
    if device.type != "cuda" or amp_mode == "none":
        return nullcontext()
    dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_grad_scaler(device: torch.device, mode: str | None):
    amp_mode = normalize_mixed_precision(mode)
    enabled = bool(device.type == "cuda" and amp_mode == "fp16")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        if device.type == "cuda":
            return torch.amp.GradScaler("cuda", enabled=enabled)
        return torch.amp.GradScaler("cpu", enabled=False)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def is_scaler_enabled(scaler) -> bool:
    try:
        return bool(scaler is not None and scaler.is_enabled())
    except Exception:
        return False
