from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _stack_views(instances: list[dict[str, Any]], key: str) -> dict[str, torch.Tensor]:
    n_views = len(instances[0][key])
    if any(len(x[key]) != n_views for x in instances):
        raise ValueError(f"Inconsistent number of {key} across batch")
    fields = list(instances[0][key][0].keys())
    out: dict[str, torch.Tensor] = {}
    for field in fields:
        arr = np.stack([[inst[key][v][field] for v in range(n_views)] for inst in instances], axis=0)
        tensor = torch.from_numpy(arr)
        if tensor.dtype == torch.bool:
            out[field] = tensor
        elif field in {"role_ids", "slot_ids", "x_patch_ids"}:
            out[field] = tensor.long()
        else:
            out[field] = tensor.float()
    return out


def _build_ibot_mask(
    eligible_mask: torch.Tensor,
    mask_ratio_min_max: tuple[float, float],
    mask_sample_probability: float,
) -> torch.Tensor:
    # eligible_mask: [B, G, N]
    bsz, n_views, n_tokens = eligible_mask.shape
    out = torch.zeros_like(eligible_mask, dtype=torch.bool)
    lo, hi = mask_ratio_min_max
    for b in range(bsz):
        for g in range(n_views):
            eligible = torch.nonzero(eligible_mask[b, g], as_tuple=False).flatten()
            if eligible.numel() == 0:
                continue
            if torch.rand(()) > mask_sample_probability:
                continue
            ratio = float(torch.empty(1).uniform_(lo, hi).item())
            n_mask = int(round(ratio * eligible.numel()))
            n_mask = max(1, min(n_mask, int(eligible.numel())))
            perm = torch.randperm(eligible.numel())[:n_mask]
            out[b, g, eligible[perm]] = True
    return out


def _apply_patch_value_mask(view_batch: dict[str, torch.Tensor], ibot_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {k: v.clone() if torch.is_tensor(v) else v for k, v in view_batch.items()}
    # Mask only values and observed-value flags; coordinates and metadata stay visible.
    out["values"][ibot_mask.unsqueeze(-1).unsqueeze(-1).expand_as(out["values"])] = 0.0
    out["value_obs_mask"][ibot_mask.unsqueeze(-1).expand_as(out["value_obs_mask"])] = False
    return out


class IconBatchCollator:
    def __init__(self, cfg: dict[str, Any]):
        self.mask_ratio_min_max = tuple(float(x) for x in cfg.get("patch_mask_ratio_min_max", [0.2, 0.4]))
        self.mask_sample_probability = float(cfg.get("patch_mask_sample_probability", 1.0))

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        global_views = _stack_views(batch, "global_views")
        local_views = _stack_views(batch, "local_views")

        ibot_mask_global = _build_ibot_mask(
            eligible_mask=global_views["eligible_mask"],
            mask_ratio_min_max=self.mask_ratio_min_max,
            mask_sample_probability=self.mask_sample_probability,
        )

        teacher_global = global_views
        student_global = _apply_patch_value_mask(global_views, ibot_mask_global)
        student_local = local_views

        metadata = {
            "equation": [inst["metadata"]["equation"] for inst in batch],
            "eqn_id": torch.tensor([inst["metadata"]["eqn_id"] for inst in batch], dtype=torch.long),
            "sid": torch.tensor([inst["metadata"]["sid"] for inst in batch], dtype=torch.long),
            "source_id": torch.tensor([int(inst["metadata"].get("source_id", 0)) for inst in batch], dtype=torch.long),
            "source_name": [str(inst["metadata"].get("source_name", "default")) for inst in batch],
            "data_time_stride": torch.tensor(
                [inst["metadata"]["data_time_stride"] for inst in batch], dtype=torch.float32
            ),
            "param": torch.stack(
                [torch.from_numpy(np.asarray(inst["metadata"]["param"], dtype=np.float32)) for inst in batch], dim=0
            ),
            "group_key_param": [
                f"{str(inst['metadata'].get('source_name', 'default'))}|"
                + "|".join(f"{float(v):+.8f}" for v in np.asarray(inst["metadata"]["param"]).tolist())
                for inst in batch
            ],
            "group_key_eqn": [
                f"{str(inst['metadata'].get('source_name', 'default'))}|eid{inst['metadata']['eqn_id']}" for inst in batch
            ],
        }

        return {
            "teacher_global": teacher_global,
            "student_global": student_global,
            "student_local": student_local,
            "ibot_mask_global": ibot_mask_global,
            "metadata": metadata,
        }
