from __future__ import annotations

from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from icondino.probe.common import (
    ProbeFeatureSpec,
    build_global_probe_features,
    build_probe_loader,
    extract_teacher_tokens_by_layer,
    global_probe_targets,
    load_meta_arch_from_checkpoint,
    load_probe_checkpoint,
    maybe_slice_demo_prefix,
)
from icondino.probe.train_global_mlp_probe import MLPProbe
from icondino.train.train import choose_device, move_to_device, set_seed
from icondino.utils.amp_utils import autocast_context, normalize_mixed_precision
from icondino.utils.wandb_utils import init_wandb_if_enabled, wandb_finish, wandb_log


def _build_probe_from_ckpt(payload: dict[str, Any], device: torch.device) -> MLPProbe:
    state = payload["state_dict"]
    weight_keys = [k for k in state.keys() if k.endswith("weight")]
    if not weight_keys:
        raise RuntimeError("Probe checkpoint missing linear weights")
    # Infer dims from first and last linear layers
    first_w = state[weight_keys[0]]
    last_w = state[weight_keys[-1]]
    in_dim = int(first_w.shape[1])
    out_dim = int(last_w.shape[0])
    arch = payload.get("probe_arch", {})
    n_layers = int(arch.get("mlp_layers", 2))
    hidden_mult = float(arch.get("mlp_hidden_dim_mult", 2.0))
    hidden_dim = max(1, int(round(in_dim * hidden_mult)))
    probe = MLPProbe(in_dim, out_dim, n_layers=n_layers, hidden_dim=hidden_dim).to(device)
    probe.load_state_dict(state)
    probe.eval()
    return probe


@hydra.main(version_base=None, config_path="../../../configs", config_name="icondino_probe_global_mlp_eval")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.eval.seed))
    device = choose_device(cfg)
    mp_mode = normalize_mixed_precision(str(cfg.eval.get("mixed_precision", cfg.train.get("mixed_precision", "none"))))
    print(f"[probe-global-mlp-eval] device={device}")
    print(f"[probe-global-mlp-eval] mixed_precision={mp_mode}")

    probe_payload = load_probe_checkpoint(cfg.probe.probe_checkpoint_path, device)
    feature_spec = ProbeFeatureSpec(
        n_last_blocks=int(probe_payload["feature_spec"]["n_last_blocks"]),
        use_avg_patchpool_concat=bool(probe_payload["feature_spec"]["use_avg_patchpool_concat"]),
    )
    ssl_ckpt = str(probe_payload["ssl_checkpoint_path"])
    backbone = load_meta_arch_from_checkpoint(cfg, device, ssl_ckpt)
    probe = _build_probe_from_ckpt(probe_payload, device)
    max_demo = int(cfg.eval.demo_num_max)
    loader = build_probe_loader(
        cfg,
        split="valid",
        demo_num=max_demo,
        sample_demo_num=int(cfg.eval.sample_demo_num),
        batch_size=int(cfg.eval.batch_size),
        shuffle=False,
        num_workers=0,
    )

    wandb_run = init_wandb_if_enabled(
        cfg,
        default_job_type="probe-eval-global-mlp",
        run_name_suffix=Path(str(cfg.probe.probe_checkpoint_path)).stem,
    )
    try:
        results = {d: {"sq_sum": 0.0, "n": 0} for d in range(max_demo + 1)}
        zero = {d: {"sq_sum": 0.0, "n": 0} for d in range(max_demo + 1)}
        by_source = {}
        by_source_zero = {}

        with torch.no_grad():
            for batch in loader:
                batch = move_to_device(batch, device)
                stride_vals = batch["metadata"]["data_time_stride"]
                full = batch["teacher_global"]
                for demos in range(max_demo + 1):
                    sliced = maybe_slice_demo_prefix(full, demos)
                    with autocast_context(device, mp_mode):
                        lt = extract_teacher_tokens_by_layer(
                            backbone,
                            view_batch=sliced,
                            stride_values=stride_vals,
                            n_last_blocks=feature_spec.n_last_blocks,
                        )
                        feat = build_global_probe_features(
                            lt,
                            feature_spec=feature_spec,
                            global_view_index=int(cfg.probe.global_view_index),
                        )
                        tgt_curve, valid_curve = global_probe_targets(
                            sliced,
                            patch_window_stride=int(cfg.patch.window_stride),
                            global_view_index=int(cfg.probe.global_view_index),
                        )
                        pred_curve = probe(feat).view_as(tgt_curve)
                    diff2 = (pred_curve - tgt_curve) ** 2
                    masked = diff2[valid_curve]
                    results[demos]["sq_sum"] += float(masked.sum().item())
                    results[demos]["n"] += int(masked.numel())
                    zero_masked = (tgt_curve**2)[valid_curve]
                    zero[demos]["sq_sum"] += float(zero_masked.sum().item())
                    zero[demos]["n"] += int(zero_masked.numel())

                    source_names = [str(s) for s in batch["metadata"].get("source_name", ["default"] * pred_curve.shape[0])]
                    for bi, src in enumerate(source_names):
                        by_source.setdefault(src, {d: {"sq_sum": 0.0, "n": 0} for d in range(max_demo + 1)})
                        by_source_zero.setdefault(src, {d: {"sq_sum": 0.0, "n": 0} for d in range(max_demo + 1)})
                        src_valid = valid_curve[bi]
                        src_diff2 = diff2[bi][src_valid]
                        by_source[src][demos]["sq_sum"] += float(src_diff2.sum().item())
                        by_source[src][demos]["n"] += int(src_diff2.numel())
                        src_zero = (tgt_curve[bi] ** 2)[src_valid]
                        by_source_zero[src][demos]["sq_sum"] += float(src_zero.sum().item())
                        by_source_zero[src][demos]["n"] += int(src_zero.numel())

        summary = {}
        for demos in range(max_demo + 1):
            err = (results[demos]["sq_sum"] / max(results[demos]["n"], 1)) ** 0.5
            z = (zero[demos]["sq_sum"] / max(zero[demos]["n"], 1)) ** 0.5
            print(f"[probe-global-mlp-eval] demo_num={demos} valid_error_rmse={err:.6f}")
            payload = {
                "probe_global_mlp_eval/valid_error_rmse": float(err),
                "probe_global_mlp_eval/zero_baseline_rmse": float(z),
                "probe_global_mlp_eval/demo_num": demos,
            }
            for src in sorted(by_source.keys()):
                s = by_source[src][demos]
                sz = by_source_zero[src][demos]
                payload[f"probe_global_mlp_eval/by_source/{src}/valid_error_rmse"] = float((s["sq_sum"] / max(s["n"], 1)) ** 0.5)
                payload[f"probe_global_mlp_eval/by_source/{src}/zero_baseline_rmse"] = float((sz["sq_sum"] / max(sz["n"], 1)) ** 0.5)
            wandb_log(wandb_run, payload, step=demos)
            summary[f"probe_global_mlp_eval/rmse_demo{demos}"] = float(err)
        wandb_log(wandb_run, summary)
    finally:
        wandb_finish(wandb_run)


if __name__ == "__main__":
    main()
