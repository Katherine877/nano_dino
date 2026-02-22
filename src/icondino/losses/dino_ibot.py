from __future__ import annotations

import torch
import torch.nn.functional as F


def teacher_probs_with_center(
    teacher_logits: torch.Tensor,
    center: torch.Tensor,
    teacher_temp: float,
) -> torch.Tensor:
    return F.softmax((teacher_logits - center) / teacher_temp, dim=-1)


def student_log_probs(student_logits: torch.Tensor, student_temp: float) -> torch.Tensor:
    return F.log_softmax(student_logits / student_temp, dim=-1)


def cross_entropy_from_probs(teacher_probs: torch.Tensor, student_log_probs: torch.Tensor) -> torch.Tensor:
    return -(teacher_probs * student_log_probs).sum(dim=-1)


def update_center_ema(center: torch.Tensor, logits: torch.Tensor, momentum: float) -> None:
    # logits shape [..., P]
    batch_center = logits.detach().mean(dim=tuple(range(logits.ndim - 1)), keepdim=False)
    center.mul_(momentum).add_(batch_center, alpha=1.0 - momentum)
