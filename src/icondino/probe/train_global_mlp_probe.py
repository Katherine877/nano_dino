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


class MLPProbe(nn.Module):
    """Sample-level MLP probe for whole-curve regression.

    n_layers counts linear layers including the output layer:
    - 1: Linear(in, out)  (equivalent to linear probe)
    - 2: Linear(in, h) + GELU + Linear(h, out)
    - 3: Linear(in, h) + GELU + Linear(h, h) + GELU + Linear(h, out)
    """

    def __init__(self, in_dim: int, out_dim: int, n_layers: int, hidden_dim: int):
        super().__init__()
        n_layers = int(n_layers)
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if n_layers == 1:
            self.net = nn.Linear(in_dim, out_dim)
            return
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
        for _ in range(n_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _save_best_probe_ckpt(
    *,
    cfg: DictConfig,
    out_dir: Path,
    probe: nn.Module,
    best_payload: dict[str, Any],
    best_key: dict[str, Any],
) -> Path:
    ckpt_path = out_dir / str(cfg.probe.get("save_best_filename", "best_global_mlp_probe.pt"))
    torch.save(
        {
            "probe_type": "global_mlp",
            "ssl_checkpoint_path": str(cfg.probe.ssl_checkpoint_path),
            "state_dict": probe.state_dict(),
            "best_metrics": best_payload,
            "feature_spec": {
                "n_last_blocks": int(best_key["n_last_blocks"]),
                "use_avg_patchpool_concat": bool(best_key["use_avg_patchpool_concat"]),
            },
            "probe_arch": {
                "mlp_layers": int(best_key["mlp_layers"]),
                "mlp_hidden_dim_mult": float(cfg.probe.mlp_hidden_dim_mult),
            },
            "lr": float(best_key["lr"]),
            "patch": OmegaConf.to_container(cfg.patch, resolve=True),
        },
        ckpt_path,
    )
    return ckpt_path


def _infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def _mlp_layer_grid(cfg: DictConfig) -> list[int]:
    return [int(x) for x in list(cfg.probe.grid.mlp_layers)]


def _concat_grid(cfg: DictConfig) -> list[bool]:
    return [bool(x) for x in list(cfg.probe.grid.use_avg_patchpool_concat)]


def _feature_spec(cfg: DictConfig, use_avg_patchpool_concat: bool) -> ProbeFeatureSpec:
    # For MLP probe we fix n_last_blocks and tune MLP depth, per user request.
    return ProbeFeatureSpec(
        n_last_blocks=int(cfg.probe.n_last_blocks),
        use_avg_patchpool_concat=bool(use_avg_patchpool_concat),
    )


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
    mlp_layers: int,
    hidden_dim_mult: float,
    mp_mode: str,
) -> tuple[MLPProbe, dict[str, float]]:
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
            tgt_curve, _valid_curve = global_probe_targets(
                first_batch["teacher_global"],
                patch_window_stride=patch_window_stride,
                global_view_index=global_view_index,
            )
    in_dim = int(feat.shape[-1])
    out_dim = int(tgt_curve.shape[1] * tgt_curve.shape[2])
    hidden_dim = max(1, int(round(in_dim * float(hidden_dim_mult))))

    probe = MLPProbe(in_dim, out_dim, n_layers=int(mlp_layers), hidden_dim=hidden_dim).to(device)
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
    return probe, {
        "train_mse_last": last_train_loss,
        "val_rmse": val_rmse,
        "in_dim": float(in_dim),
        "out_dim": float(out_dim),
        "hidden_dim": float(hidden_dim),
    }


@hydra.main(version_base=None, config_path="../../../configs", config_name="icondino_probe_global_mlp_train")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.probe.seed))
    device = choose_device(cfg)
    mp_mode = normalize_mixed_precision(str(cfg.probe.get("mixed_precision", cfg.train.get("mixed_precision", "none"))))
    print(f"[probe-global-mlp-train] device={device}")
    print(f"[probe-global-mlp-train] mixed_precision={mp_mode}")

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
    print(f"[probe-global-mlp-train] train batches/epoch ~= {len(train_loader)}")
    print(f"[probe-global-mlp-train] valid batches = {len(valid_loader)}")

    backbone = load_meta_arch_from_checkpoint(cfg, device, cfg.probe.ssl_checkpoint_path)
    out_dir = ensure_dir(cfg.probe.output_dir)
    wandb_run = init_wandb_if_enabled(cfg, default_job_type="probe-train-global-mlp")

    try:
        results: list[dict[str, Any]] = []
        best_probe = None
        best_payload = None
        best_key = None
        best_rmse = float("inf")

        lrs = lr_grid(cfg)
        mlp_layers_grid = _mlp_layer_grid(cfg)
        concat_grid = _concat_grid(cfg)
        total = len(lrs) * len(mlp_layers_grid) * len(concat_grid)
        rank = 0

        for mlp_layers in mlp_layers_grid:
            for use_avg in concat_grid:
                spec = _feature_spec(cfg, use_avg_patchpool_concat=use_avg)
                for lr in lrs:
                    rank += 1
                    print(
                        "[probe-global-mlp-train] "
                        f"candidate {rank}/{total}: mlp_layers={mlp_layers} "
                        f"use_avg_patchpool_concat={use_avg} lr={lr}"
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
                        mlp_layers=int(mlp_layers),
                        hidden_dim_mult=float(cfg.probe.mlp_hidden_dim_mult),
                        mp_mode=mp_mode,
                    )
                    entry = {
                        "n_last_blocks": int(spec.n_last_blocks),
                        "use_avg_patchpool_concat": bool(use_avg),
                        "mlp_layers": int(mlp_layers),
                        "lr": float(lr),
                        **metrics,
                    }
                    results.append(entry)
                    wandb_log(
                        wandb_run,
                        {
                            "probe_global_mlp/grid/val_rmse": float(metrics["val_rmse"]),
                            "probe_global_mlp/grid/train_mse_last": float(metrics["train_mse_last"]),
                            "probe_global_mlp/grid/lr": float(lr),
                            "probe_global_mlp/grid/mlp_layers": int(mlp_layers),
                            "probe_global_mlp/grid/use_avg_patchpool_concat": int(bool(use_avg)),
                            "probe_global_mlp/grid/candidate_index": rank,
                        },
                        step=rank,
                    )
                    if metrics["val_rmse"] < best_rmse:
                        best_rmse = float(metrics["val_rmse"])
                        best_probe = probe
                        best_payload = entry
                        best_key = {
                            "mlp_layers": int(mlp_layers),
                            "lr": float(lr),
                            "n_last_blocks": int(spec.n_last_blocks),
                            "use_avg_patchpool_concat": bool(use_avg),
                        }
                        if bool(cfg.probe.get("save_best_on_improve", True)):
                            ckpt_path = _save_best_probe_ckpt(
                                cfg=cfg,
                                out_dir=out_dir,
                                probe=best_probe,
                                best_payload=best_payload,
                                best_key=best_key,
                            )
                            if bool(cfg.probe.get("save_grid_results_on_improve", True)):
                                save_json(
                                    out_dir / "grid_results.partial.json",
                                    {"results": results, "best": best_payload, "best_key": best_key},
                                )
                            print(
                                "[probe-global-mlp-train] "
                                f"new best val_rmse={best_rmse:.6f} saved={ckpt_path}"
                            )

        if best_probe is None or best_payload is None or best_key is None:
            raise RuntimeError("No MLP probe candidate was trained")

        ckpt_path = _save_best_probe_ckpt(
            cfg=cfg,
            out_dir=out_dir,
            probe=best_probe,
            best_payload=best_payload,
            best_key=best_key,
        )
        save_json(out_dir / "grid_results.json", {"results": results, "best": best_payload, "best_key": best_key})
        print(f"[probe-global-mlp-train] best val_rmse={best_rmse:.6f} saved={ckpt_path}")
        wandb_log(
            wandb_run,
            {
                "probe_global_mlp/best/val_rmse": float(best_rmse),
                "probe_global_mlp/best/lr": float(best_key["lr"]),
                "probe_global_mlp/best/mlp_layers": int(best_key["mlp_layers"]),
                "probe_global_mlp/best/use_avg_patchpool_concat": int(bool(best_key["use_avg_patchpool_concat"])),
                "probe_global_mlp/best/n_last_blocks": int(best_key["n_last_blocks"]),
            },
        )
    finally:
        wandb_finish(wandb_run)


if __name__ == "__main__":
    main()
