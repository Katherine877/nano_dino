from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover - allows source import before torch install
    torch = None
    nn = object  # type: ignore[assignment]


@dataclass
class IconModelConfig:
    input_dim: int = 1
    hidden_dim: int = 64
    output_dim: int = 1


class IconModel(nn.Module if torch is not None else object):
    """Minimal placeholder model.

    This is intentionally tiny; the next step is to wrap the upstream ICON transformer
    or a DINOv2-compatible backbone + ICON head.
    """

    def __init__(self, cfg: dict[str, Any] | None = None):
        if torch is None:
            raise RuntimeError("torch is required to instantiate IconModel")
        super().__init__()
        model_cfg = cfg or {}
        hidden_dim = model_cfg.get("head", {}).get("hidden_dim", 64)
        out_dim = model_cfg.get("head", {}).get("out_dim", 1)
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)
