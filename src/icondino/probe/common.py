from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import hydra
import torch
from torch import nn
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf

from icondino.data.collate import IconBatchCollator
from icondino.data.datasets.icon_prompts import IconOperatorPromptDataset, IconPromptDataset, MultiSourceRecordDataset
from icondino.data.transforms.icon_views import ROLE_IDS
from icondino.models.meta_arch import IconMetaArch
from icondino.train.train import choose_device, move_to_device, set_seed
from icondino.utils.wandb_utils import init_wandb_if_enabled, wandb_finish, wandb_log
from icondino.eval.run_eval import _slice_view_batch_demo_prefix


QUEST_QOI_ROLE_ID = int(ROLE_IDS["quest_qoi"])


@dataclass
class ProbeFeatureSpec:
    n_last_blocks: int
    use_avg_patchpool_concat: bool


@dataclass
class TeacherTokensByLayer:
    layer_indices: list[int]
    episode_cls_by_layer: dict[int, torch.Tensor]  # [B,V,D]
    patch_tokens_by_layer: dict[int, torch.Tensor]  # [B,V,N,D]


def build_probe_loader(
    cfg: DictConfig,
    *,
    split: str,
    demo_num: int,
    sample_demo_num: int | None = None,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data, resolve=True))
    data_cfg.demo_num = int(demo_num)
    if sample_demo_num is None:
        data_cfg.sample_demo_num = int(demo_num)
    else:
        data_cfg.sample_demo_num = int(sample_demo_num)
    data_cfg.num_workers = int(num_workers)

    views_cfg = OmegaConf.create(OmegaConf.to_container(cfg.views, resolve=True))
    views_cfg.global_noise_std = 0.0
    views_cfg.local_noise_std = 0.0
    views_cfg.noise_apply_prob = 0.0

    instance_level = str(data_cfg.get("instance_level", "record"))
    if bool(data_cfg.get("multi_source", {}).get("enabled", False)):
        dataset = MultiSourceRecordDataset(split=split, cfg=data_cfg, patch_cfg=cfg.patch, views_cfg=views_cfg)
    elif instance_level == "record":
        dataset = IconPromptDataset(split=split, cfg=data_cfg, patch_cfg=cfg.patch, views_cfg=views_cfg)
    elif instance_level in {"operator", "operator_image"}:
        dataset = IconOperatorPromptDataset(split=split, cfg=data_cfg, patch_cfg=cfg.patch, views_cfg=views_cfg)
    else:
        raise ValueError(f"Unsupported data.instance_level={instance_level}")

    loss_cfg = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    loss_cfg.patch_mask_sample_probability = 0.0
    collator = IconBatchCollator(loss_cfg)

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(cfg.data.get("pin_memory", False)),
        collate_fn=collator,
    )


def load_meta_arch_from_checkpoint(cfg: DictConfig, device: torch.device, ckpt_path: str | Path) -> IconMetaArch:
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = IconMetaArch(cfg).to(device)
    payload = torch.load(path, map_location=device)
    model.student.load_state_dict(payload["student"])
    if "teacher" in payload:
        model.teacher.load_state_dict(payload["teacher"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _resolve_probe_layer_indices(icon_model: nn.Module, n_last_blocks: int) -> list[int]:
    total_layers = len(icon_model.transformer.layers)  # type: ignore[attr-defined]
    if n_last_blocks == 1:
        return [total_layers - 1]
    if n_last_blocks == 2:
        if total_layers < 3:
            raise ValueError(f"Need >=3 transformer layers for n_last_blocks=2, got {total_layers}")
        # User-requested definition: last layer + third-last layer.
        return [total_layers - 1, total_layers - 3]
    raise ValueError(f"Unsupported n_last_blocks={n_last_blocks}; expected 1 or 2")


def _split_tokens_from_hidden(icon_model: nn.Module, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # hidden: [B,V,T,D] after applying final_norm for consistency with final outputs
    hierarchy_mode = str(icon_model.hierarchy_mode)  # type: ignore[attr-defined]
    if hierarchy_mode == "shared_token_dual_heads":
        episode_cls = hidden[:, :, 0]
        patch_tokens = hidden[:, :, 1:]
    elif hierarchy_mode == "dual_tokens":
        episode_cls = hidden[:, :, 0]
        patch_tokens = hidden[:, :, 2:]
    else:
        raise ValueError(f"Unsupported hierarchy_mode={hierarchy_mode}")
    return episode_cls, patch_tokens


def extract_teacher_tokens_by_layer(
    model: IconMetaArch,
    *,
    view_batch: dict[str, torch.Tensor],
    stride_values: torch.Tensor,
    n_last_blocks: int,
) -> TeacherTokensByLayer:
    teacher = model.teacher
    layer_indices = _resolve_probe_layer_indices(teacher, int(n_last_blocks))
    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(layer_idx: int):
        def _hook(_module, _inputs, output):
            captured[layer_idx] = output.detach()
        return _hook

    for li in layer_indices:
        hooks.append(teacher.transformer.layers[li].register_forward_hook(_make_hook(li)))  # type: ignore[attr-defined]

    try:
        with torch.no_grad():
            _ = teacher.forward_views(view_batch, stride_values=stride_values)
    finally:
        for h in hooks:
            h.remove()

    bsz, n_views = int(view_batch["coords"].shape[0]), int(view_batch["coords"].shape[1])
    d_model = int(teacher.d_model)  # type: ignore[attr-defined]

    cls_by_layer: dict[int, torch.Tensor] = {}
    patch_by_layer: dict[int, torch.Tensor] = {}
    for li in layer_indices:
        if li not in captured:
            raise RuntimeError(f"Failed to capture transformer layer output for layer={li}")
        hidden = captured[li]
        hidden = teacher.final_norm(hidden)  # type: ignore[attr-defined]
        hidden = hidden.view(bsz, n_views, hidden.shape[1], d_model)
        episode_cls, patch_tokens = _split_tokens_from_hidden(teacher, hidden)
        cls_by_layer[li] = episode_cls
        patch_by_layer[li] = patch_tokens

    return TeacherTokensByLayer(
        layer_indices=layer_indices,
        episode_cls_by_layer=cls_by_layer,
        patch_tokens_by_layer=patch_by_layer,
    )


def _quest_patch_mask(view0: dict[str, torch.Tensor]) -> torch.Tensor:
    return (view0["role_ids"] == QUEST_QOI_ROLE_ID) & view0["supervise_mask"]


def _gather_quest_patch_tokens(tokens_bnd: torch.Tensor, view0: dict[str, torch.Tensor]) -> torch.Tensor:
    # tokens_bnd: [B, N, D]
    qmask = _quest_patch_mask(view0)
    counts = qmask.sum(dim=1)
    if not torch.all(counts == counts[0]):
        raise RuntimeError("Inconsistent quest patch counts across batch; expected fixed count")
    return torch.stack([tokens_bnd[i, qmask[i]] for i in range(tokens_bnd.shape[0])], dim=0)


def _avg_patchpool(tokens_bnd: torch.Tensor) -> torch.Tensor:
    return tokens_bnd.mean(dim=1)


def build_patch_probe_features(
    layer_tokens: TeacherTokensByLayer,
    *,
    view_batch: dict[str, torch.Tensor],
    feature_spec: ProbeFeatureSpec,
    global_view_index: int = 0,
) -> torch.Tensor:
    # Returns [B, Nq, F]
    parts = []
    for li in layer_tokens.layer_indices:
        patch_tokens = layer_tokens.patch_tokens_by_layer[li][:, global_view_index]  # [B,N,D]
        qpatch = _gather_quest_patch_tokens(patch_tokens, {k: v[:, global_view_index] for k, v in view_batch.items()})
        parts.append(qpatch)
    x = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
    if feature_spec.use_avg_patchpool_concat:
        last_layer = layer_tokens.layer_indices[0]
        patch_tokens_last = layer_tokens.patch_tokens_by_layer[last_layer][:, global_view_index]
        pooled = _avg_patchpool(patch_tokens_last)  # [B,D]
        pooled = pooled[:, None, :].expand(x.shape[0], x.shape[1], pooled.shape[-1])
        x = torch.cat([x, pooled], dim=-1)
    return x


def build_global_probe_features(
    layer_tokens: TeacherTokensByLayer,
    *,
    feature_spec: ProbeFeatureSpec,
    global_view_index: int = 0,
) -> torch.Tensor:
    # Returns [B, F]
    cls_parts = [layer_tokens.episode_cls_by_layer[li][:, global_view_index] for li in layer_tokens.layer_indices]
    x = torch.cat(cls_parts, dim=-1) if len(cls_parts) > 1 else cls_parts[0]
    if feature_spec.use_avg_patchpool_concat:
        last_layer = layer_tokens.layer_indices[0]
        pooled = _avg_patchpool(layer_tokens.patch_tokens_by_layer[last_layer][:, global_view_index])
        x = torch.cat([x, pooled], dim=-1)
    return x


def patch_probe_targets(view_batch: dict[str, torch.Tensor], *, global_view_index: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    # Returns:
    # - target quest patch values [B,Nq,W,1]
    # - valid mask [B,Nq,W,1] bool
    view0 = {k: v[:, global_view_index] for k, v in view_batch.items()}
    qmask = _quest_patch_mask(view0)
    targets = []
    valids = []
    for i in range(qmask.shape[0]):
        idx = qmask[i]
        targets.append(view0["target_values"][i, idx])  # [Nq,W,1]
        valids.append(view0["point_valid_mask"][i, idx].unsqueeze(-1))  # [Nq,W,1]
    return torch.stack(targets, dim=0), torch.stack(valids, dim=0).bool()


def reconstruct_quest_curve_from_patch_values(
    patch_values: torch.Tensor,  # [B,Nq,W,1]
    view_batch: dict[str, torch.Tensor],  # full view batch [B,N,...] for one chosen global view
    *,
    patch_window_stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Returns:
    # - pred_curve [B,X,1]
    # - target_curve [B,X,1]
    # - valid_curve_mask [B,X,1]
    qmask = _quest_patch_mask(view_batch)
    bsz = qmask.shape[0]
    pred_curves = []
    tgt_curves = []
    valid_curves = []
    for bi in range(bsz):
        idx = qmask[bi]
        q_xpatch = view_batch["x_patch_ids"][bi, idx]  # [Nq]
        q_valid = view_batch["point_valid_mask"][bi, idx]  # [Nq,W]
        q_target = view_batch["target_values"][bi, idx]  # [Nq,W,1]
        q_pred = patch_values[bi]  # [Nq,W,1]

        max_x = 0
        for pj in range(q_xpatch.shape[0]):
            for w in range(q_valid.shape[1]):
                if bool(q_valid[pj, w]):
                    xi = int(q_xpatch[pj].item()) * int(patch_window_stride) + int(w)
                    max_x = max(max_x, xi + 1)
        pred_sum = torch.zeros((max_x, q_pred.shape[-1]), device=q_pred.device, dtype=q_pred.dtype)
        tgt_sum = torch.zeros_like(pred_sum)
        cnt = torch.zeros((max_x, 1), device=q_pred.device, dtype=q_pred.dtype)
        for pj in range(q_xpatch.shape[0]):
            base = int(q_xpatch[pj].item()) * int(patch_window_stride)
            for w in range(q_valid.shape[1]):
                if not bool(q_valid[pj, w]):
                    continue
                xi = base + int(w)
                pred_sum[xi] += q_pred[pj, w]
                tgt_sum[xi] += q_target[pj, w]
                cnt[xi] += 1.0
        valid = cnt > 0
        pred_curve = pred_sum / torch.clamp_min(cnt, 1.0)
        tgt_curve = tgt_sum / torch.clamp_min(cnt, 1.0)
        pred_curves.append(pred_curve)
        tgt_curves.append(tgt_curve)
        valid_curves.append(valid)

    max_len = max(x.shape[0] for x in pred_curves)
    def _pad(xs, fill=0.0):
        out = []
        for x in xs:
            if x.shape[0] == max_len:
                out.append(x)
                continue
            pad = torch.full((max_len - x.shape[0], x.shape[1]), fill, device=x.device, dtype=x.dtype)
            out.append(torch.cat([x, pad], dim=0))
        return torch.stack(out, dim=0)

    pred = _pad(pred_curves, 0.0)
    tgt = _pad(tgt_curves, 0.0)
    valid = _pad([v.float() for v in valid_curves], 0.0).bool()
    return pred, tgt, valid


def global_probe_targets(
    view_batch: dict[str, torch.Tensor],
    *,
    patch_window_stride: int,
    global_view_index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    view0 = {k: v[:, global_view_index] for k, v in view_batch.items()}
    q_targets, _ = patch_probe_targets(view_batch, global_view_index=global_view_index)
    pred_dummy = torch.zeros_like(q_targets)
    _, tgt_curve, valid_curve = reconstruct_quest_curve_from_patch_values(
        pred_dummy,
        view0,
        patch_window_stride=patch_window_stride,
    )
    return tgt_curve, valid_curve


def rmse_from_curve(pred_curve: torch.Tensor, tgt_curve: torch.Tensor, valid_curve: torch.Tensor) -> torch.Tensor:
    pred = pred_curve[valid_curve]
    tgt = tgt_curve[valid_curve]
    if pred.numel() == 0:
        return torch.zeros((), device=pred_curve.device)
    return torch.sqrt(torch.mean((pred - tgt) ** 2))


def quest_patch_mse(
    pred_patch_values: torch.Tensor,  # [B,Nq,W,1]
    target_patch_values: torch.Tensor,  # [B,Nq,W,1]
    valid_mask: torch.Tensor,  # [B,Nq,W,1]
) -> torch.Tensor:
    diff2 = (pred_patch_values - target_patch_values) ** 2
    if valid_mask is not None:
        diff2 = diff2[valid_mask]
    if diff2.numel() == 0:
        return torch.zeros((), device=pred_patch_values.device)
    return diff2.mean()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def load_probe_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return torch.load(p, map_location=device)


def candidate_grid(cfg: DictConfig) -> list[ProbeFeatureSpec]:
    out: list[ProbeFeatureSpec] = []
    for n_last in list(cfg.probe.grid.n_last_blocks):
        for use_avg in list(cfg.probe.grid.use_avg_patchpool_concat):
            out.append(
                ProbeFeatureSpec(
                    n_last_blocks=int(n_last),
                    use_avg_patchpool_concat=bool(use_avg),
                )
            )
    return out


def lr_grid(cfg: DictConfig) -> list[float]:
    return [float(x) for x in list(cfg.probe.grid.learning_rates)]


def maybe_slice_demo_prefix(view_batch: dict[str, torch.Tensor], demo_num: int) -> dict[str, torch.Tensor]:
    return _slice_view_batch_demo_prefix(view_batch, demo_num=int(demo_num))

