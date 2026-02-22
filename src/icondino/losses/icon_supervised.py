from __future__ import annotations

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def mse_loss(pred, target):
    if torch is None:
        raise RuntimeError("torch is required")
    return torch.mean((pred - target) ** 2)
