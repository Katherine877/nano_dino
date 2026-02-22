from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import random


@dataclass
class DataAugmentationICON:
    """Placeholder for DINO-style multi-view augmentation on numerical prompts.

    Later this should generate multiple views from one PDE sample (subdomain crops,
    time-window crops, observation masks, resolution changes, etc.).
    """

    local_views: int = 2

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        views = [sample]
        for _ in range(self.local_views):
            views.append(self._mask_query_points(sample))
        return {"views": views, "raw": sample}

    def _mask_query_points(self, sample: dict[str, Any]) -> dict[str, Any]:
        masked = dict(sample)
        q = list(masked.get("quest_qoi_k", []))
        if q and len(q) > 1:
            keep = sorted(random.sample(range(len(q)), k=max(1, len(q) // 2)))
            masked["quest_qoi_k"] = [q[i] for i in keep]
        return masked
