from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = object  # type: ignore[assignment]

from .icon.icon_model import IconModel


class IconMetaArch(nn.Module if torch is not None else object):
    """DINOv2-style meta-arch interface shim for ICON tasks.

    Exposes methods used by the DINOv2 training loop so we can later swap this into
    upstream training with minimal surface changes.
    """

    def __init__(self, model_cfg: dict[str, Any], train_cfg: dict[str, Any]):
        if torch is None:
            raise RuntimeError("torch is required to instantiate IconMetaArch")
        super().__init__()
        self.student = IconModel(model_cfg)
        self.teacher = IconModel(model_cfg) if model_cfg.get("meta_arch", {}).get("teacher_student", True) else None
        if self.teacher is not None:
            self.teacher.load_state_dict(self.student.state_dict())
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self.train_cfg = train_cfg
        self.fp16_scaler = None

    def forward_backward(self, data: dict[str, Any], teacher_temp: float | None = None) -> dict[str, float]:
        # Placeholder loss. Real implementation should parse ICON batch tensors.
        if torch is None:
            raise RuntimeError("torch is required")
        loss = torch.tensor(0.0, requires_grad=True)
        return {"loss": float(loss.detach().cpu().item())}

    def update_teacher(self, momentum: float) -> None:
        if self.teacher is None:
            return
        with torch.no_grad():
            for t_param, s_param in zip(self.teacher.parameters(), self.student.parameters()):
                t_param.mul_(momentum).add_(s_param, alpha=1.0 - momentum)

    def get_params_groups(self):
        return [{"params": [p for p in self.student.parameters() if p.requires_grad]}]
