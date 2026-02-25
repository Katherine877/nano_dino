from __future__ import annotations

from pathlib import Path
from typing import Any
import math

import hydra
import torch
from torch import nn
from omegaconf import DictConfig, OmegaConf

from icondino.probe.common import (
    ProbeFeatureSpec,
    build_patch_probe_features,
    build_probe_loader,
    candidate_grid,
    ensure_dir,
    extract_teacher_tokens_by_layer,
    load_meta_arch_from_checkpoint,
    lr_grid,
    patch_probe_targets,
    quest_patch_mse,
    save_json,
)
from icondino.train.train import choose_device, move_to_device, set_seed
from icondino.utils.amp_utils import autocast_context, is_scaler_enabled, make_grad_scaler, normalize_mixed_precision
from icondino.utils.wandb_utils import init_wandb_if_enabled, wandb_finish, wandb_log


def _infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def _train_one_candidate(
    *,
    backbone_model,
    train_loader,
    valid_loader,
    device: torch.device,
    feature_spec: ProbeFeatureSpec,
    lr: float,
    train_steps: int,
    global_view_index: int,
    mp_mode: str,
) -> tuple[nn.Linear, dict[str, float]]:
    # Infer dimensions from one batch.
    first_batch = move_to_device(next(iter(train_loader)), device)
    with torch.no_grad():
        with autocast_context(device, mp_mode):
            layer_tokens = extract_teacher_tokens_by_layer(
                backbone_model,
                view_batch=first_batch["teacher_global"],
                stride_values=first_batch["metadata"]["data_time_stride"],
                n_last_blocks=feature_spec.n_last_blocks,
            )
            feat = build_patch_probe_features(
                layer_tokens,
                view_batch=first_batch["teacher_global"],
                feature_spec=feature_spec,
                global_view_index=global_view_index,
            )
            tgt, _valid = patch_probe_targets(first_batch["teacher_global"], global_view_index=global_view_index)
    in_dim = int(feat.shape[-1])
    out_dim = int(tgt.shape[-2] * tgt.shape[-1])  # W * value_dim

    probe = nn.Linear(in_dim, out_dim).to(device)
    opt = torch.optim.SGD(probe.parameters(), lr=float(lr), momentum=0.9)
    scaler = make_grad_scaler(device, mp_mode)
    train_iter = _infinite_loader(train_loader)

    backbone_model.eval()
    probe.train()
    last_train_loss = float("nan")
    for _step in range(1, int(train_steps) + 1):
        batch = move_to_device(next(train_iter), device)
        with torch.no_grad():
            with autocast_context(device, mp_mode):
                layer_tokens = extract_teacher_tokens_by_layer(
                    backbone_model,
                    view_batch=batch["teacher_global"],
                    stride_values=batch["metadata"]["data_time_stride"],
                    n_last_blocks=feature_spec.n_last_blocks,
                )
                feat = build_patch_probe_features(
                    layer_tokens,
                    view_batch=batch["teacher_global"],
                    feature_spec=feature_spec,
                    global_view_index=global_view_index,
                )  # [B,Nq,F]
                tgt, valid = patch_probe_targets(batch["teacher_global"], global_view_index=global_view_index)
        with autocast_context(device, mp_mode):
            pred = probe(feat).view_as(tgt)
            loss = quest_patch_mse(pred, tgt, valid)
        opt.zero_grad(set_to_none=True)
        if is_scaler_enabled(scaler):
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        last_train_loss = float(loss.detach().cpu().item())

    # Validate on full loader (RMSE in patch-space for model selection; eval script will do curve-space sweep).
    probe.eval()
    sq_sum = 0.0
    n_count = 0
    with torch.no_grad():
        for batch in valid_loader:
            batch = move_to_device(batch, device)
            with autocast_context(device, mp_mode):
                layer_tokens = extract_teacher_tokens_by_layer(
                    backbone_model,
                    view_batch=batch["teacher_global"],
                    stride_values=batch["metadata"]["data_time_stride"],
                    n_last_blocks=feature_spec.n_last_blocks,
                )
                feat = build_patch_probe_features(
                    layer_tokens,
                    view_batch=batch["teacher_global"],
                    feature_spec=feature_spec,
                    global_view_index=global_view_index,
                )
                tgt, valid = patch_probe_targets(batch["teacher_global"], global_view_index=global_view_index)
                pred = probe(feat).view_as(tgt)
            diff2 = (pred - tgt) ** 2
            masked = diff2[valid]
            sq_sum += float(masked.sum().item())
            n_count += int(masked.numel())
    val_rmse = float(math.sqrt(sq_sum / max(n_count, 1)))
    return probe, {"train_patch_mse_last": last_train_loss, "val_patch_rmse": val_rmse, "in_dim": float(in_dim), "out_dim": float(out_dim)}


@hydra.main(version_base=None, config_path="../../../configs", config_name="icondino_probe_patch_train")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.probe.seed))
    device = choose_device(cfg)
    mp_mode = normalize_mixed_precision(str(cfg.probe.get("mixed_precision", cfg.train.get("mixed_precision", "none"))))
    print(f"[probe-patch-train] device={device}")
    print(f"[probe-patch-train] mixed_precision={mp_mode}")

    train_loader = build_probe_loader(
        cfg,
        split="train",
        demo_num=int(cfg.probe.train_demo_num),
        sample_demo_num=int(cfg.probe.train_sample_demo_num),
        batch_size=int(cfg.probe.train_batch_size),
        shuffle=True,
        num_workers=int(cfg.probe.num_workers),
    )
    valid_loader = build_probe_loader(
        cfg,
        split="valid",
        demo_num=int(cfg.probe.valid_demo_num),
        sample_demo_num=int(cfg.probe.valid_sample_demo_num),
        batch_size=int(cfg.probe.valid_batch_size),
        shuffle=False,
        num_workers=0,
    )
    print(f"[probe-patch-train] train batches/epoch ~= {len(train_loader)}")
    print(f"[probe-patch-train] valid batches = {len(valid_loader)}")

    backbone = load_meta_arch_from_checkpoint(cfg, device, cfg.probe.ssl_checkpoint_path)

    out_dir = ensure_dir(cfg.probe.output_dir)
    wandb_run = init_wandb_if_enabled(cfg, default_job_type="probe-train-patch")
    try:
        results: list[dict[str, Any]] = []
        best_key = None
        best_rmse = float("inf")
        best_probe = None
        best_payload = None

        candidates = candidate_grid(cfg)
        lrs = lr_grid(cfg)
        total = len(candidates) * len(lrs)
        rank = 0
        for spec in candidates:
            for lr in lrs:
                rank += 1
                print(
                    "[probe-patch-train] "
                    f"candidate {rank}/{total}: n_last_blocks={spec.n_last_blocks} "
                    f"use_avg_patchpool_concat={spec.use_avg_patchpool_concat} lr={lr}"
                )
                probe, metrics = _train_one_candidate(
                    backbone_model=backbone,
                    train_loader=train_loader,
                    valid_loader=valid_loader,
                    device=device,
                    feature_spec=spec,
                    lr=lr,
                    train_steps=int(cfg.probe.train_steps),
                    global_view_index=int(cfg.probe.global_view_index),
                    mp_mode=mp_mode,
                )
                entry = {
                    "n_last_blocks": int(spec.n_last_blocks),
                    "use_avg_patchpool_concat": bool(spec.use_avg_patchpool_concat),
                    "lr": float(lr),
                    **metrics,
                }
                results.append(entry)
                wandb_log(
                    wandb_run,
                    {
                        "probe_patch/grid/val_patch_rmse": float(metrics["val_patch_rmse"]),
                        "probe_patch/grid/train_patch_mse_last": float(metrics["train_patch_mse_last"]),
                        "probe_patch/grid/lr": float(lr),
                        "probe_patch/grid/n_last_blocks": int(spec.n_last_blocks),
                        "probe_patch/grid/use_avg_patchpool_concat": int(bool(spec.use_avg_patchpool_concat)),
                        "probe_patch/grid/candidate_index": rank,
                    },
                    step=rank,
                )
                if metrics["val_patch_rmse"] < best_rmse:
                    best_rmse = float(metrics["val_patch_rmse"])
                    best_key = (spec.n_last_blocks, bool(spec.use_avg_patchpool_concat), float(lr))
                    best_probe = probe
                    best_payload = entry

        if best_probe is None or best_payload is None:
            raise RuntimeError("No probe candidate was trained")

        ckpt_path = out_dir / "best_patch_probe.pt"
        torch.save(
            {
                "probe_type": "patch_linear",
                "ssl_checkpoint_path": str(cfg.probe.ssl_checkpoint_path),
                "state_dict": best_probe.state_dict(),
                "best_metrics": best_payload,
                "feature_spec": {
                    "n_last_blocks": int(best_key[0]),
                    "use_avg_patchpool_concat": bool(best_key[1]),
                },
                "lr": float(best_key[2]),
                "patch": OmegaConf.to_container(cfg.patch, resolve=True),
                "data": {"x_points": int(cfg.probe.expected_x_points), "value_dim": int(cfg.model.get("value_dim", 1))},
            },
            ckpt_path,
        )
        save_json(out_dir / "grid_results.json", {"results": results, "best": best_payload})
        print(f"[probe-patch-train] best val_patch_rmse={best_rmse:.6f} saved={ckpt_path}")
        wandb_log(
            wandb_run,
            {
                "probe_patch/best/val_patch_rmse": float(best_rmse),
                "probe_patch/best/lr": float(best_key[2]),
                "probe_patch/best/n_last_blocks": int(best_key[0]),
                "probe_patch/best/use_avg_patchpool_concat": int(bool(best_key[1])),
            },
        )
    finally:
        wandb_finish(wandb_run)


if __name__ == "__main__":
    main()
