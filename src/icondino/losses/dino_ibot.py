from __future__ import annotations
import torch
import torch.nn.functional as F


def teacher_probs_with_center(
    teacher_logits: torch.Tensor,
    center: torch.Tensor,
    teacher_temp: float,
) -> torch.Tensor:
    logits_f = teacher_logits.float()
    center_f = center.float()
    return F.softmax((logits_f - center_f) / float(teacher_temp), dim=-1)


def teacher_probs_with_sinkhorn(
    teacher_logits: torch.Tensor,
    teacher_temp: float,
    n_iterations: int = 3,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Sinkhorn-Knopp normalization over flattened samples for teacher targets.

    Input shape is `[..., P]`; output matches input shape and sums to 1 over `P`.
    This is a single-process variant (no distributed all-reduce).
    """
    if teacher_logits.numel() == 0:
        return teacher_logits.float()

    orig_shape = teacher_logits.shape
    if teacher_logits.ndim < 2:
        raise ValueError(f"Expected teacher_logits shape [..., P], got {tuple(orig_shape)}")
    p_dim = orig_shape[-1]
    flat = teacher_logits.reshape(-1, p_dim).float()  # [M, P]
    if flat.shape[0] == 0:
        return teacher_logits

    # DINO-style notation: Q is K-by-B (prototypes x samples)
    q = torch.exp(flat / max(float(teacher_temp), eps)).t()  # [P, M]
    b = q.shape[1]
    k = q.shape[0]

    q_sum = torch.sum(q).clamp_min(eps)
    q = q / q_sum

    for _ in range(int(n_iterations)):
        # Row normalization: each prototype gets total mass 1/K
        q = q / torch.sum(q, dim=1, keepdim=True).clamp_min(eps)
        q = q / float(k)
        # Column normalization: each sample gets total mass 1/B
        q = q / torch.sum(q, dim=0, keepdim=True).clamp_min(eps)
        q = q / float(b)

    q = q * float(b)
    out = q.t().reshape(orig_shape)  # [M, P] -> [..., P]
    return out.float()


def student_log_probs(student_logits: torch.Tensor, student_temp: float) -> torch.Tensor:
    return F.log_softmax(student_logits.float() / float(student_temp), dim=-1)


def cross_entropy_from_probs(teacher_probs: torch.Tensor, student_log_probs: torch.Tensor) -> torch.Tensor:
    return -(teacher_probs * student_log_probs).sum(dim=-1)


def update_center_ema(center: torch.Tensor, logits: torch.Tensor, momentum: float) -> None:
    # logits shape [..., P]
    batch_center = logits.detach().float().mean(dim=tuple(range(logits.ndim - 1)), keepdim=False)
    center.mul_(momentum).add_(batch_center, alpha=1.0 - momentum)
