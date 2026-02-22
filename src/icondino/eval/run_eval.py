from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from icondino.data.collate import IconBatchCollator
from icondino.data.datasets.icon_prompts import IconOperatorPromptDataset, IconPromptDataset
from icondino.eval.icon_metrics import rmse
from icondino.models.meta_arch import IconMetaArch
from icondino.train.train import choose_device, move_to_device, set_seed
from icondino.utils.wandb_utils import init_wandb_if_enabled, wandb_finish, wandb_log


def build_eval_loader(cfg: DictConfig, demo_num: int):
    from torch.utils.data import DataLoader

    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data, resolve=True))
    data_cfg.demo_num = demo_num
    if str(data_cfg.get("instance_level", "record")) in {"operator", "operator_image"}:
        data_cfg.sample_demo_num = demo_num
    else:
        data_cfg.sample_demo_num = int(cfg.eval.sample_demo_num)
    data_cfg.num_workers = 0  # deterministic and simpler HDF5 eval on login node/GPU node

    views_cfg = OmegaConf.create(OmegaConf.to_container(cfg.views, resolve=True))
    views_cfg.global_noise_std = 0.0
    views_cfg.local_noise_std = 0.0
    views_cfg.noise_apply_prob = 0.0

    instance_level = str(data_cfg.get("instance_level", "record"))
    if instance_level == "record":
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


def evaluate_demo_num(model: IconMetaArch, loader, device: torch.device) -> float:
    model.eval()
    sq_err_sum = 0.0
    n_points = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            stride_vals = batch["metadata"]["data_time_stride"]
            out = model.student.forward_views(batch["teacher_global"], stride_values=stride_vals)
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


@hydra.main(version_base=None, config_path="../../../configs", config_name="icondino_eval")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.eval.seed))
    device = choose_device(cfg)
    print(f"[eval] device={device}")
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

        max_demo = int(cfg.eval.demo_num_max)
        results: dict[int, float] = {}
        for demos in range(max_demo + 1):
            loader = build_eval_loader(cfg, demo_num=demos)
            err = evaluate_demo_num(model, loader, device)
            results[demos] = err
            print(f"[eval] demo_num={demos} valid_error_rmse={err:.6f}")
            wandb_log(wandb_run, {"eval/valid_error_rmse": err, "eval/demo_num": demos}, step=demos)

        if results:
            summary = {
                "eval/rmse_demo0": results.get(0, float("nan")),
                f"eval/rmse_demo{max_demo}": results.get(max_demo, float("nan")),
                "eval/rmse_best": min(results.values()),
            }
            wandb_log(wandb_run, summary)
    finally:
        wandb_finish(wandb_run)


if __name__ == "__main__":
    main()
