from __future__ import annotations

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def cosine_alignment(student_repr, teacher_repr):
    if torch is None:
        raise RuntimeError("torch is required")
    s = torch.nn.functional.normalize(student_repr, dim=-1)
    t = torch.nn.functional.normalize(teacher_repr, dim=-1)
    return 1.0 - (s * t).sum(dim=-1).mean()
