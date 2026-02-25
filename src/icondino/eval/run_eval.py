from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from icondino.data.collate import IconBatchCollator
from icondino.data.datasets.icon_prompts import IconOperatorPromptDataset, IconPromptDataset, MultiSourceRecordDataset
from icondino.data.transforms.icon_views import ROLE_IDS
from icondino.eval.icon_metrics import rmse
from icondino.models.meta_arch import IconMetaArch
from icondino.train.train import choose_device, move_to_device, set_seed
from icondino.utils.amp_utils import autocast_context, normalize_mixed_precision
from icondino.utils.wandb_utils import init_wandb_if_enabled, wandb_finish, wandb_log


def build_eval_loader(cfg: DictConfig, demo_num: int):
    from torch.utils.data import DataLoader

    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data, resolve=True))
    data_cfg.demo_num = demo_num
    if bool(cfg.eval.get("fix_sampling_across_demo_sweep", True)):
        data_cfg.sample_demo_num = int(cfg.eval.sample_demo_num)
    elif str(data_cfg.get("instance_level", "record")) in {"operator", "operator_image"}:
        data_cfg.sample_demo_num = demo_num
    else:
        data_cfg.sample_demo_num = int(cfg.eval.sample_demo_num)
    data_cfg.num_workers = 0  # deterministic and simpler HDF5 eval on login node/GPU node

    views_cfg = OmegaConf.create(OmegaConf.to_container(cfg.views, resolve=True))
    views_cfg.global_noise_std = 0.0
    views_cfg.local_noise_std = 0.0
    views_cfg.noise_apply_prob = 0.0

    instance_level = str(data_cfg.get("instance_level", "record"))
    if bool(data_cfg.get("multi_source", {}).get("enabled", False)):
        dataset = MultiSourceRecordDataset(split="valid", cfg=data_cfg, patch_cfg=cfg.patch, views_cfg=views_cfg)
    elif instance_level == "record":
        dataset = IconPromptDataset(split="valid", cfg=data_cfg, patch_cfg=cfg.patch, views_cfg=views_cfg)
    elif instance_level in {"operator", "operator_image"}:
        dataset = IconOperatorPromptDataset(split="valid", cfg=data_cfg, patch_cfg=cfg.patch, views_cfg=views_cfg)
    else:
        raise ValueError(f"Unsupported data.instance_level={instance_level}")

    loss_cfg = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    loss_cfg.patch_mask_sample_probability = 0.0  # no masking for direct prediction eval
    collator = IconBatchCollator(loss_cfg)

    loader = DataLoader(
        dataset,
        batch_size=int(cfg.eval.batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=bool(cfg.data.get("pin_memory", False)),
        collate_fn=collator,
    )
    return loader


def _slice_view_batch_demo_prefix(view_batch: dict[str, torch.Tensor], demo_num: int) -> dict[str, torch.Tensor]:
    """Mimic icon-tutorial's `get_n_demos(demos)` on patch-token batches.

    Keep all non-demo tokens, and keep only demo tokens whose slot_id < demo_num.
    """
    role_ids = view_batch["role_ids"]  # [B, V, N]
    slot_ids = view_batch["slot_ids"]  # [B, V, N]
    demo_roles = (role_ids == ROLE_IDS["demo_cond"]) | (role_ids == ROLE_IDS["demo_qoi"])
    keep = (~demo_roles) | (slot_ids < int(demo_num))

    bsz, n_views, n_tokens = keep.shape
    counts = keep.sum(dim=2)
    if not torch.all(counts == counts[:, :1]):
        raise RuntimeError("Inconsistent kept-token counts across views for demo slicing")
    if not torch.all(counts == counts[:1, :]):
        raise RuntimeError("Inconsistent kept-token counts across batch for demo slicing")

    out: dict[str, torch.Tensor] = {}
    for key, value in view_batch.items():
        if not torch.is_tensor(value):
            out[key] = value
            continue
        if value.ndim < 3 or value.shape[:3] != (bsz, n_views, n_tokens):
            out[key] = value
            continue
        flat_keep = keep.reshape(bsz * n_views, n_tokens)
        flat_value = value.reshape((bsz * n_views, n_tokens) + tuple(value.shape[3:]))
        slices = [flat_value[i, flat_keep[i]] for i in range(flat_value.shape[0])]
        out[key] = torch.stack(slices, dim=0).reshape((bsz, n_views, -1) + tuple(value.shape[3:]))
    return out


def _slice_batch_rows(x: Any, row_indices: list[int]) -> Any:
    """Slice nested batch structures on the leading batch dimension."""
    if torch.is_tensor(x):
        if x.ndim == 0:
            return x
        idx = torch.as_tensor(row_indices, device=x.device, dtype=torch.long)
        return x.index_select(0, idx)
    if isinstance(x, dict):
        return {k: _slice_batch_rows(v, row_indices) for k, v in x.items()}
    if isinstance(x, list):
        return [x[i] for i in row_indices]
    if isinstance(x, tuple):
        return tuple(_slice_batch_rows(list(x), row_indices))
    return x


def _eval_teacher_temp(cfg: DictConfig) -> float:
    sched = str(cfg.loss.get("teacher_temp_schedule", "constant"))
    if sched in {"constant", "warmup_constant"}:
        return float(cfg.loss.get("teacher_temp", 0.07))
    if sched == "warmup_cosine":
        return float(cfg.loss.get("teacher_temp_final", cfg.loss.get("teacher_temp", 0.07)))
    return float(cfg.loss.get("teacher_temp", 0.07))


def _eval_inference_network_name(cfg: DictConfig) -> str:
    name = str(cfg.eval.get("inference_network", "teacher")).strip().lower()
    if name not in {"teacher", "student"}:
        raise ValueError(f"Unsupported eval.inference_network={name}; expected 'teacher' or 'student'")
    return name


def _eval_mixed_precision_mode(cfg: DictConfig) -> str:
    raw = cfg.eval.get("mixed_precision", cfg.train.get("mixed_precision", "none"))
    return normalize_mixed_precision(str(raw))


def _forward_eval_predictor(model: IconMetaArch, cfg: DictConfig, view_batch, stride_vals):
    net_name = _eval_inference_network_name(cfg)
    net = model.teacher if net_name == "teacher" else model.student
    device = stride_vals.device if torch.is_tensor(stride_vals) else next(net.parameters()).device
    with autocast_context(device, _eval_mixed_precision_mode(cfg)):
        return net.forward_views(view_batch, stride_values=stride_vals)


def evaluate_loss_monitor_by_source(
    model: IconMetaArch,
    loader,
    device: torch.device,
    teacher_temp: float,
    cfg: DictConfig,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Aggregate eval losses overall and by source on the given loader.

    Per-source losses are computed by slicing each batch by `metadata.source_name` and
    re-running `compute_losses` on the subset. This makes DINO/iBOT losses source-specific
    (not just icon_sup), at the cost of extra eval compute.
    """
    model.eval()
    overall_sum: dict[str, float] = {}
    overall_count = 0
    per_source_sum: dict[str, dict[str, float]] = {}
    per_source_count: dict[str, int] = {}

    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            with autocast_context(device, _eval_mixed_precision_mode(cfg)):
                _, loss_dict = model.compute_losses(batch, teacher_temp=teacher_temp)
            bsz = int(batch["metadata"]["data_time_stride"].shape[0])
            overall_count += bsz
            for name, val in loss_dict.items():
                overall_sum[name] = overall_sum.get(name, 0.0) + float(val.detach().cpu().item()) * bsz

            source_names = [str(s) for s in batch["metadata"].get("source_name", ["default"] * bsz)]
            idx_by_src: dict[str, list[int]] = {}
            for i, src in enumerate(source_names):
                idx_by_src.setdefault(src, []).append(i)
            for src, idxs in idx_by_src.items():
                sub_batch = _slice_batch_rows(batch, idxs)
                with autocast_context(device, _eval_mixed_precision_mode(cfg)):
                    _, sub_loss_dict = model.compute_losses(sub_batch, teacher_temp=teacher_temp)
                per_source_count[src] = per_source_count.get(src, 0) + len(idxs)
                slot = per_source_sum.setdefault(src, {})
                for name, val in sub_loss_dict.items():
                    slot[name] = slot.get(name, 0.0) + float(val.detach().cpu().item()) * len(idxs)

    overall = {k: (v / max(overall_count, 1)) for k, v in overall_sum.items()}
    per_source = {
        src: {k: (v / max(per_source_count.get(src, 1), 1)) for k, v in loss_sums.items()}
        for src, loss_sums in per_source_sum.items()
    }
    return overall, per_source


def _decode_quest_sequence_from_patches(pred_patch_values, view_batch):
    """Reconstruct quest_qoi sequence from patch predictions.

    Inputs are for a single chosen global view and have shapes:
    - pred_patch_values: [B, N, W, 1]
    - view_batch fields: [B, N, ...]
    """
    role_ids = view_batch["role_ids"]
    x_patch_ids = view_batch["x_patch_ids"]
    point_valid_mask = view_batch["point_valid_mask"]
    supervise_mask = view_batch["supervise_mask"]
    target_values = view_batch["target_values"]

    quest_role_id = 3  # ROLE_IDS["quest_qoi"]
    bsz, n_tokens, window, vdim = pred_patch_values.shape
    max_x_patch = int(x_patch_ids.max().item()) if x_patch_ids.numel() > 0 else 0
    # x index inside patch is reconstructed as x_patch_id * window_stride + offset later outside; for RMSE we can stay in patch space.
    # We aggregate directly over quest patches/points, matching the patch target space used by training.
    quest_mask = (role_ids == quest_role_id) & supervise_mask
    point_mask = quest_mask.unsqueeze(-1).unsqueeze(-1) & point_valid_mask.unsqueeze(-1)

    pred = pred_patch_values
    target = target_values
    return pred, target, point_mask


def evaluate_demo_num(model: IconMetaArch, loader, device: torch.device, cfg: DictConfig) -> float:
    model.eval()
    sq_err_sum = 0.0
    n_points = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            stride_vals = batch["metadata"]["data_time_stride"]
            out = _forward_eval_predictor(model, cfg, batch["teacher_global"], stride_vals)
            # Evaluate on first global view only.
            pred_patch_values = out.quest_patch_pred[:, 0]
            teacher_global_view0 = {k: v[:, 0] if torch.is_tensor(v) else v for k, v in batch["teacher_global"].items()}
            pred, target, point_mask = _decode_quest_sequence_from_patches(pred_patch_values, teacher_global_view0)
            diff2 = (pred - target) ** 2
            masked_diff2 = diff2[point_mask]
            sq_err_sum += float(masked_diff2.sum().item())
            n_points += int(masked_diff2.numel())
    if n_points == 0:
        return 0.0
    return float((sq_err_sum / n_points) ** 0.5)


def evaluate_demo_sweep_icon_aligned(
    model: IconMetaArch,
    loader,
    device: torch.device,
    cfg: DictConfig,
    max_demo: int,
    compute_zero_baseline: bool = True,
) -> tuple[dict[int, float], dict[int, float], dict[str, dict[int, float]], dict[str, dict[int, float]]]:
    """ICON-tutorial-like eval protocol:

    - use one valid dataloader built at `sample_demo_num=max_demo`
    - for each batch, sweep demo_num by slicing the same batch (same quest / same sampled pair)
    - metric is RMSE over quest target values
    """
    model.eval()
    sq_err_sum = {d: 0.0 for d in range(max_demo + 1)}
    n_points = {d: 0 for d in range(max_demo + 1)}
    zero_sq_err_sum = {d: 0.0 for d in range(max_demo + 1)}
    zero_n_points = {d: 0 for d in range(max_demo + 1)}
    per_source_sq_err_sum: dict[str, dict[int, float]] = {}
    per_source_n_points: dict[str, dict[int, int]] = {}
    per_source_zero_sq_err_sum: dict[str, dict[int, float]] = {}
    per_source_zero_n_points: dict[str, dict[int, int]] = {}

    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            stride_vals = batch["metadata"]["data_time_stride"]
            teacher_global_full = batch["teacher_global"]

            for demos in range(max_demo + 1):
                teacher_global = _slice_view_batch_demo_prefix(teacher_global_full, demo_num=demos)
                out = _forward_eval_predictor(model, cfg, teacher_global, stride_vals)
                pred_patch_values = out.quest_patch_pred[:, 0]
                teacher_global_view0 = {k: v[:, 0] if torch.is_tensor(v) else v for k, v in teacher_global.items()}
                pred, target, point_mask = _decode_quest_sequence_from_patches(pred_patch_values, teacher_global_view0)
                diff2 = (pred - target) ** 2
                masked_diff2 = diff2[point_mask]
                sq_err_sum[demos] += float(masked_diff2.sum().item())
                n_points[demos] += int(masked_diff2.numel())

                if compute_zero_baseline:
                    zero_diff2 = (target**2)[point_mask]
                    zero_sq_err_sum[demos] += float(zero_diff2.sum().item())
                    zero_n_points[demos] += int(zero_diff2.numel())

                source_names = [str(s) for s in batch["metadata"].get("source_name", ["default"] * pred.shape[0])]
                for bi, src in enumerate(source_names):
                    per_source_sq_err_sum.setdefault(src, {d: 0.0 for d in range(max_demo + 1)})
                    per_source_n_points.setdefault(src, {d: 0 for d in range(max_demo + 1)})
                    src_mask = point_mask[bi]
                    src_diff2 = diff2[bi][src_mask]
                    per_source_sq_err_sum[src][demos] += float(src_diff2.sum().item())
                    per_source_n_points[src][demos] += int(src_diff2.numel())
                    if compute_zero_baseline:
                        per_source_zero_sq_err_sum.setdefault(src, {d: 0.0 for d in range(max_demo + 1)})
                        per_source_zero_n_points.setdefault(src, {d: 0 for d in range(max_demo + 1)})
                        src_zero = (target[bi] ** 2)[src_mask]
                        per_source_zero_sq_err_sum[src][demos] += float(src_zero.sum().item())
                        per_source_zero_n_points[src][demos] += int(src_zero.numel())

    results = {
        d: (float((sq_err_sum[d] / n_points[d]) ** 0.5) if n_points[d] > 0 else 0.0)
        for d in range(max_demo + 1)
    }
    zero_results = {
        d: (float((zero_sq_err_sum[d] / zero_n_points[d]) ** 0.5) if zero_n_points[d] > 0 else 0.0)
        for d in range(max_demo + 1)
    }
    if not compute_zero_baseline:
        zero_results = {}
    per_source_results = {
        src: {
            d: (float((per_source_sq_err_sum[src][d] / per_source_n_points[src][d]) ** 0.5) if per_source_n_points[src][d] > 0 else 0.0)
            for d in range(max_demo + 1)
        }
        for src in per_source_sq_err_sum
    }
    per_source_zero_results = {
        src: {
            d: (
                float((per_source_zero_sq_err_sum[src][d] / per_source_zero_n_points[src][d]) ** 0.5)
                if per_source_zero_n_points[src][d] > 0
                else 0.0
            )
            for d in range(max_demo + 1)
        }
        for src in per_source_zero_sq_err_sum
    }
    return results, zero_results, per_source_results, per_source_zero_results


@hydra.main(version_base=None, config_path="../../../configs", config_name="icondino_eval")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.eval.seed))
    device = choose_device(cfg)
    mp_mode = _eval_mixed_precision_mode(cfg)
    print(f"[eval] device={device}")
    print(f"[eval] mixed_precision={mp_mode}")
    ckpt_path = Path(str(cfg.eval.checkpoint_path))
    wandb_run = init_wandb_if_enabled(cfg, default_job_type="eval", run_name_suffix=ckpt_path.stem)

    try:
        model = IconMetaArch(cfg).to(device)

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location=device)
        model.student.load_state_dict(payload["student"])
        if "teacher" in payload:
            model.teacher.load_state_dict(payload["teacher"])
        print(f"[eval] loaded checkpoint: {ckpt_path}")
        print(f"[eval] inference_network={_eval_inference_network_name(cfg)}")

        max_demo = int(cfg.eval.demo_num_max)
        results: dict[int, float] = {}
        zero_baseline: dict[int, float] = {}
        per_source_results: dict[str, dict[int, float]] = {}
        per_source_zero_baseline: dict[str, dict[int, float]] = {}
        # Loss monitor loader (separate from demo-sweep slicing) for source-specific eval losses.
        loss_loader = build_eval_loader(cfg, demo_num=max_demo)
        eval_teacher_temp = _eval_teacher_temp(cfg)
        eval_loss_overall, eval_loss_by_source = evaluate_loss_monitor_by_source(
            model=model,
            loader=loss_loader,
            device=device,
            teacher_temp=eval_teacher_temp,
            cfg=cfg,
        )
        if eval_loss_overall:
            print(
                "[eval-loss] "
                + " ".join(f"{k}={v:.6f}" for k, v in sorted(eval_loss_overall.items()))
            )

        protocol = str(cfg.eval.get("protocol", "icon_tutorial_aligned"))
        if protocol == "icon_tutorial_aligned":
            loader = build_eval_loader(cfg, demo_num=max_demo)
            results, zero_baseline, per_source_results, per_source_zero_baseline = evaluate_demo_sweep_icon_aligned(
                model=model,
                loader=loader,
                device=device,
                cfg=cfg,
                max_demo=max_demo,
                compute_zero_baseline=bool(cfg.eval.get("compute_zero_baseline", True)),
            )
            for demos in range(max_demo + 1):
                err = results[demos]
                print(f"[eval] demo_num={demos} valid_error_rmse={err:.6f}")
                log_payload = {"eval/valid_error_rmse": err, "eval/demo_num": demos}
                if demos in zero_baseline:
                    log_payload["eval/zero_baseline_rmse"] = zero_baseline[demos]
                for src, src_res in per_source_results.items():
                    log_payload[f"eval/by_source/{src}/valid_error_rmse"] = src_res[demos]
                    if src in per_source_zero_baseline:
                        log_payload[f"eval/by_source/{src}/zero_baseline_rmse"] = per_source_zero_baseline[src][demos]
                wandb_log(wandb_run, log_payload, step=demos)
        elif protocol == "legacy_loader_per_demo":
            for demos in range(max_demo + 1):
                loader = build_eval_loader(cfg, demo_num=demos)
                err = evaluate_demo_num(model, loader, device, cfg)
                results[demos] = err
                print(f"[eval] demo_num={demos} valid_error_rmse={err:.6f}")
                wandb_log(wandb_run, {"eval/valid_error_rmse": err, "eval/demo_num": demos}, step=demos)
        else:
            raise ValueError(f"Unsupported eval.protocol={protocol}")

        if results:
            summary = {
                "eval/rmse_demo0": results.get(0, float("nan")),
                f"eval/rmse_demo{max_demo}": results.get(max_demo, float("nan")),
                "eval/rmse_best": min(results.values()),
            }
            if zero_baseline:
                summary["eval/zero_baseline_rmse"] = zero_baseline.get(max_demo, float("nan"))
            for src, src_res in per_source_results.items():
                summary[f"eval/by_source/{src}/rmse_demo{max_demo}"] = src_res.get(max_demo, float("nan"))
            for k, v in eval_loss_overall.items():
                summary[f"eval_loss/{k}"] = v
            for src, loss_map in eval_loss_by_source.items():
                for k, v in loss_map.items():
                    summary[f"eval_loss/by_source/{src}/{k}"] = v
            wandb_log(wandb_run, summary)
        # Important: log eval_loss payloads after demo-sweep logging so wandb auto-step
        # does not advance before explicit `step=demos` points (which would drop early demo steps).
        if eval_loss_overall:
            wandb_log(
                wandb_run,
                {f"eval_loss/{k}": v for k, v in eval_loss_overall.items()},
            )
            for src, loss_map in sorted(eval_loss_by_source.items()):
                wandb_log(
                    wandb_run,
                    {f"eval_loss/by_source/{src}/{k}": v for k, v in loss_map.items()},
                )
    finally:
        wandb_finish(wandb_run)


if __name__ == "__main__":
    main()
