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
    build_global_probe_features,
    build_probe_loader,
    candidate_grid,
    ensure_dir,
    extract_teacher_tokens_by_layer,
    global_probe_targets,
    load_meta_arch_from_checkpoint,
    lr_grid,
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
    patch_window_stride: int,
    mp_mode: str,
) -> tuple[nn.Linear, dict[str, float]]:
    first_batch = move_to_device(next(iter(train_loader)), device)
    with torch.no_grad():
        with autocast_context(device, mp_mode):
            lt = extract_teacher_tokens_by_layer(
                backbone_model,
                view_batch=first_batch["teacher_global"],
                stride_values=first_batch["metadata"]["data_time_stride"],
                n_last_blocks=feature_spec.n_last_blocks,
            )
            feat = build_global_probe_features(lt, feature_spec=feature_spec, global_view_index=global_view_index)
            tgt_curve, valid_curve = global_probe_targets(
                first_batch["teacher_global"],
                patch_window_stride=patch_window_stride,
                global_view_index=global_view_index,
            )
    in_dim = int(feat.shape[-1])
    out_dim = int(tgt_curve.shape[1] * tgt_curve.shape[2])
    probe = nn.Linear(in_dim, out_dim).to(device)
    opt = torch.optim.SGD(probe.parameters(), lr=float(lr), momentum=0.9)
    scaler = make_grad_scaler(device, mp_mode)

    train_iter = _infinite_loader(train_loader)
    backbone_model.eval()
    probe.train()
    last_train_loss = float("nan")
    for _ in range(int(train_steps)):
        batch = move_to_device(next(train_iter), device)
        with torch.no_grad():
            with autocast_context(device, mp_mode):
                lt = extract_teacher_tokens_by_layer(
                    backbone_model,
                    view_batch=batch["teacher_global"],
                    stride_values=batch["metadata"]["data_time_stride"],
                    n_last_blocks=feature_spec.n_last_blocks,
                )
                feat = build_global_probe_features(lt, feature_spec=feature_spec, global_view_index=global_view_index)
                tgt_curve, valid_curve = global_probe_targets(
                    batch["teacher_global"],
                    patch_window_stride=patch_window_stride,
                    global_view_index=global_view_index,
                )
        with autocast_context(device, mp_mode):
            pred_curve = probe(feat).view_as(tgt_curve)
            diff2 = (pred_curve - tgt_curve) ** 2
            loss = diff2[valid_curve].mean()
        opt.zero_grad(set_to_none=True)
        if is_scaler_enabled(scaler):
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        last_train_loss = float(loss.detach().cpu().item())

    probe.eval()
    sq_sum = 0.0
    n_count = 0
    with torch.no_grad():
        for batch in valid_loader:
            batch = move_to_device(batch, device)
            with autocast_context(device, mp_mode):
                lt = extract_teacher_tokens_by_layer(
                    backbone_model,
                    view_batch=batch["teacher_global"],
                    stride_values=batch["metadata"]["data_time_stride"],
                    n_last_blocks=feature_spec.n_last_blocks,
                )
                feat = build_global_probe_features(lt, feature_spec=feature_spec, global_view_index=global_view_index)
                tgt_curve, valid_curve = global_probe_targets(
                    batch["teacher_global"],
                    patch_window_stride=patch_window_stride,
                    global_view_index=global_view_index,
                )
                pred_curve = probe(feat).view_as(tgt_curve)
            masked = ((pred_curve - tgt_curve) ** 2)[valid_curve]
            sq_sum += float(masked.sum().item())
            n_count += int(masked.numel())
    val_rmse = float(math.sqrt(sq_sum / max(n_count, 1)))
    return probe, {"train_mse_last": last_train_loss, "val_rmse": val_rmse, "in_dim": float(in_dim), "out_dim": float(out_dim)}


@hydra.main(version_base=None, config_path="../../../configs", config_name="icondino_probe_global_train")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.probe.seed))
    device = choose_device(cfg)
    mp_mode = normalize_mixed_precision(str(cfg.probe.get("mixed_precision", cfg.train.get("mixed_precision", "none"))))
    print(f"[probe-global-train] device={device}")
    print(f"[probe-global-train] mixed_precision={mp_mode}")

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
    print(f"[probe-global-train] train batches/epoch ~= {len(train_loader)}")
    print(f"[probe-global-train] valid batches = {len(valid_loader)}")

    backbone = load_meta_arch_from_checkpoint(cfg, device, cfg.probe.ssl_checkpoint_path)
    out_dir = ensure_dir(cfg.probe.output_dir)
    wandb_run = init_wandb_if_enabled(cfg, default_job_type="probe-train-global")
    try:
        results: list[dict[str, Any]] = []
        best_rmse = float("inf")
        best_probe = None
        best_payload = None
        best_key = None

        candidates = candidate_grid(cfg)
        lrs = lr_grid(cfg)
        total = len(candidates) * len(lrs)
        rank = 0
        for spec in candidates:
            for lr in lrs:
                rank += 1
                print(
                    "[probe-global-train] "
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
                    patch_window_stride=int(cfg.patch.window_stride),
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
                        "probe_global/grid/val_rmse": float(metrics["val_rmse"]),
                        "probe_global/grid/train_mse_last": float(metrics["train_mse_last"]),
                        "probe_global/grid/lr": float(lr),
                        "probe_global/grid/n_last_blocks": int(spec.n_last_blocks),
                        "probe_global/grid/use_avg_patchpool_concat": int(bool(spec.use_avg_patchpool_concat)),
                        "probe_global/grid/candidate_index": rank,
                    },
                    step=rank,
                )
                if metrics["val_rmse"] < best_rmse:
                    best_rmse = float(metrics["val_rmse"])
                    best_probe = probe
                    best_payload = entry
                    best_key = (spec.n_last_blocks, bool(spec.use_avg_patchpool_concat), float(lr))

        if best_probe is None or best_payload is None:
            raise RuntimeError("No global probe candidate was trained")

        ckpt_path = out_dir / "best_global_probe.pt"
        torch.save(
            {
                "probe_type": "global_linear",
                "ssl_checkpoint_path": str(cfg.probe.ssl_checkpoint_path),
                "state_dict": best_probe.state_dict(),
                "best_metrics": best_payload,
                "feature_spec": {
                    "n_last_blocks": int(best_key[0]),
                    "use_avg_patchpool_concat": bool(best_key[1]),
                },
                "lr": float(best_key[2]),
                "patch": OmegaConf.to_container(cfg.patch, resolve=True),
            },
            ckpt_path,
        )
        save_json(out_dir / "grid_results.json", {"results": results, "best": best_payload})
        print(f"[probe-global-train] best val_rmse={best_rmse:.6f} saved={ckpt_path}")
        wandb_log(
            wandb_run,
            {
                "probe_global/best/val_rmse": float(best_rmse),
                "probe_global/best/lr": float(best_key[2]),
                "probe_global/best/n_last_blocks": int(best_key[0]),
                "probe_global/best/use_avg_patchpool_concat": int(bool(best_key[1])),
            },
        )
    finally:
        wandb_finish(wandb_run)


if __name__ == "__main__":
    main()
