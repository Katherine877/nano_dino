from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math

import numpy as np


ROLE_IDS = {
    "demo_cond": 0,
    "demo_qoi": 1,
    "quest_cond": 2,
    "quest_qoi": 3,
}


@dataclass
class PatchConfig:
    window_size: int
    window_stride: int


@dataclass
class ViewConfig:
    global_views: int
    local_views: int
    local_x_points: int
    local_view_mode: str
    local_demo_num: int | None
    global_noise_std: float
    local_noise_std: float
    noise_apply_prob: float


class DataAugmentationICON:
    """Create DINO-style global/local views from one sampled ICON episode.

    The episode identity is preserved; views differ via x-crop coverage (local views) and
    mild noise on observed values. Teacher/student asymmetry is handled later by the collator
    (student receives masked global patches for iBOT-style loss).
    """

    def __init__(self, patch_cfg: dict[str, Any], view_cfg: dict[str, Any]):
        self.patch = PatchConfig(
            window_size=int(patch_cfg["window_size"]),
            window_stride=int(patch_cfg["window_stride"]),
        )
        self.views = ViewConfig(
            global_views=int(view_cfg.get("global_views", 2)),
            local_views=int(view_cfg.get("local_views", 2)),
            local_x_points=int(view_cfg.get("local_x_points", 32)),
            local_view_mode=str(view_cfg.get("local_view_mode", "x_crop")),
            local_demo_num=(
                None
                if view_cfg.get("local_demo_num", None) is None
                else int(view_cfg.get("local_demo_num"))
            ),
            global_noise_std=float(view_cfg.get("global_noise_std", 0.0)),
            local_noise_std=float(view_cfg.get("local_noise_std", 0.0)),
            noise_apply_prob=float(view_cfg.get("noise_apply_prob", 1.0)),
        )
        if self.views.global_views != 2:
            raise ValueError("Phase-1 implementation expects exactly 2 global views")
        if self.views.local_view_mode not in {"x_crop", "demo_subset"}:
            raise ValueError(f"Unsupported local_view_mode={self.views.local_view_mode}")

    def __call__(self, episode: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        global_views = [
            self._make_view(episode, rng=rng, x_slice=None, noise_std=self.views.global_noise_std, demo_indices=None)
            for _ in range(self.views.global_views)
        ]
        local_views = []
        for _ in range(self.views.local_views):
            if self.views.local_view_mode == "x_crop":
                x_points = int(episode["x_points"])
                if self.views.local_x_points >= x_points:
                    x_slice = slice(0, x_points)
                else:
                    max_start = x_points - self.views.local_x_points
                    start = int(rng.integers(0, max_start + 1))
                    x_slice = slice(start, start + self.views.local_x_points)
                demo_indices = None
            else:
                x_slice = None
                n_demo = int(episode["demo_cond_k"].shape[0])
                local_demo_num = self.views.local_demo_num
                if local_demo_num is None:
                    local_demo_num = max(1, n_demo // 2)
                local_demo_num = max(1, min(int(local_demo_num), n_demo))
                if local_demo_num >= n_demo:
                    demo_indices = np.arange(n_demo, dtype=np.int64)
                else:
                    demo_indices = np.sort(rng.choice(n_demo, size=local_demo_num, replace=False)).astype(np.int64)
            local_views.append(
                self._make_view(
                    episode,
                    rng=rng,
                    x_slice=x_slice,
                    noise_std=self.views.local_noise_std,
                    demo_indices=demo_indices,
                )
            )
        return {
            "global_views": global_views,
            "local_views": local_views,
            "metadata": episode["metadata"],
        }

    def _make_view(
        self,
        episode: dict[str, Any],
        rng: np.random.Generator,
        x_slice: slice | None,
        noise_std: float,
        demo_indices: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        token_parts: list[dict[str, np.ndarray]] = []
        pair_only_ssl = bool(episode.get("metadata", {}).get("ssl_pair_only", False))

        def add_sequence(
            role: str,
            slot_id: int,
            x_seq: np.ndarray,
            value_seq: np.ndarray,
            observed: bool,
            target_seq: np.ndarray | None = None,
        ) -> None:
            token_parts.append(
                patchify_sequence(
                    x_seq=x_seq,
                    value_seq=value_seq,
                    role_id=ROLE_IDS[role],
                    slot_id=slot_id,
                    window_size=self.patch.window_size,
                    window_stride=self.patch.window_stride,
                    observed=observed,
                    target_seq=target_seq,
                    x_patch_start_offset=0 if x_slice is None else int(x_slice.start or 0),
                )
            )

        if demo_indices is None:
            demo_iter = range(episode["demo_cond_k"].shape[0])
        else:
            demo_iter = [int(i) for i in np.asarray(demo_indices).tolist()]

        for _local_slot, demo_idx in enumerate(demo_iter):
            add_sequence(
                role="demo_cond",
                slot_id=demo_idx,
                x_seq=self._slice_x(episode["demo_cond_k"][demo_idx], x_slice),
                value_seq=self._maybe_noise(self._slice_x(episode["demo_cond_v"][demo_idx], x_slice), noise_std, rng),
                observed=True,
            )
            add_sequence(
                role="demo_qoi",
                slot_id=demo_idx,
                x_seq=self._slice_x(episode["demo_qoi_k"][demo_idx], x_slice),
                value_seq=self._maybe_noise(self._slice_x(episode["demo_qoi_v"][demo_idx], x_slice), noise_std, rng),
                observed=True,
            )

        if not pair_only_ssl:
            add_sequence(
                role="quest_cond",
                slot_id=0,
                x_seq=self._slice_x(episode["quest_cond_k"][0], x_slice),
                value_seq=self._maybe_noise(self._slice_x(episode["quest_cond_v"][0], x_slice), noise_std, rng),
                observed=True,
            )
            add_sequence(
                role="quest_qoi",
                slot_id=0,
                x_seq=self._slice_x(episode["quest_qoi_k"][0], x_slice),
                value_seq=np.zeros_like(self._slice_x(episode["quest_qoi_v"][0], x_slice), dtype=np.float32),
                observed=False,
                target_seq=self._slice_x(episode["quest_qoi_v"][0], x_slice),
            )

        return concat_patch_dicts(token_parts)

    def _slice_x(self, arr: np.ndarray, x_slice: slice | None) -> np.ndarray:
        if x_slice is None:
            return arr.astype(np.float32, copy=False)
        return arr[x_slice].astype(np.float32, copy=False)

    def _maybe_noise(self, values: np.ndarray, noise_std: float, rng: np.random.Generator) -> np.ndarray:
        if noise_std <= 0:
            return values.astype(np.float32, copy=False)
        if rng.random() > self.views.noise_apply_prob:
            return values.astype(np.float32, copy=False)
        noise = rng.normal(loc=0.0, scale=noise_std, size=values.shape).astype(np.float32)
        return (values + noise).astype(np.float32)


def patchify_sequence(
    x_seq: np.ndarray,
    value_seq: np.ndarray,
    role_id: int,
    slot_id: int,
    window_size: int,
    window_stride: int,
    observed: bool,
    target_seq: np.ndarray | None,
    x_patch_start_offset: int,
) -> dict[str, np.ndarray]:
    if x_seq.ndim != 2 or value_seq.ndim != 2:
        raise ValueError(f"Expected sequence arrays [X, C], got {x_seq.shape} and {value_seq.shape}")
    x_len = x_seq.shape[0]
    value_dim = value_seq.shape[1]
    if x_len == 0:
        raise ValueError("x_len must be > 0")
    starts = list(range(0, x_len, window_stride))
    n_patches = len(starts)

    coords = np.zeros((n_patches, window_size, x_seq.shape[1]), dtype=np.float32)
    values = np.zeros((n_patches, window_size, value_dim), dtype=np.float32)
    target_values = np.zeros((n_patches, window_size, value_dim), dtype=np.float32)
    point_valid_mask = np.zeros((n_patches, window_size), dtype=bool)
    value_obs_mask = np.zeros((n_patches, window_size), dtype=bool)
    role_ids = np.full((n_patches,), role_id, dtype=np.int64)
    slot_ids = np.full((n_patches,), slot_id, dtype=np.int64)
    x_patch_ids = np.zeros((n_patches,), dtype=np.int64)
    supervise_mask = np.zeros((n_patches,), dtype=bool)
    eligible_mask = np.zeros((n_patches,), dtype=bool)

    for p_idx, start in enumerate(starts):
        end = min(start + window_size, x_len)
        valid = end - start
        coords[p_idx, :valid] = x_seq[start:end]
        values[p_idx, :valid] = value_seq[start:end]
        point_valid_mask[p_idx, :valid] = True
        x_patch_ids[p_idx] = int((x_patch_start_offset + start) // max(window_stride, 1))
        if observed:
            value_obs_mask[p_idx, :valid] = True
            eligible_mask[p_idx] = bool(valid > 0)
        if target_seq is not None:
            target_values[p_idx, :valid] = target_seq[start:end]
            supervise_mask[p_idx] = True

    return {
        "coords": coords,
        "values": values,
        "value_obs_mask": value_obs_mask,
        "point_valid_mask": point_valid_mask,
        "role_ids": role_ids,
        "slot_ids": slot_ids,
        "x_patch_ids": x_patch_ids,
        "target_values": target_values,
        "supervise_mask": supervise_mask,
        "eligible_mask": eligible_mask,
    }


def concat_patch_dicts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not parts:
        raise ValueError("No patch parts to concatenate")
    keys = parts[0].keys()
    out: dict[str, np.ndarray] = {}
    for key in keys:
        out[key] = np.concatenate([p[key] for p in parts], axis=0)
    return out
