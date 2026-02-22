from __future__ import annotations

import torch


def rmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
    if pred.numel() == 0:
        return torch.zeros((), device=pred.device)
    return torch.sqrt(torch.mean((pred - target) ** 2))
