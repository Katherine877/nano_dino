from __future__ import annotations

import math
from typing import Sequence


def l2_error(pred: Sequence[float], target: Sequence[float]) -> float:
    if len(pred) != len(target):
        raise ValueError("pred and target must have the same length")
    num = sum((p - t) ** 2 for p, t in zip(pred, target))
    den = sum((t) ** 2 for t in target)
    if den == 0:
        return math.sqrt(num)
    return math.sqrt(num / den)
