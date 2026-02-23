from __future__ import annotations

import random
import math
from pathlib import Path
from typing import Any
from copy import deepcopy

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from icondino.train.build import build_dataloaders, build_model, build_optimizer
from icondino.utils.wandb_utils import init_wandb_if_enabled, wandb_finish, wandb_log


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_to_device(x: Any, device: torch.device):
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [move_to_device(v, device) for v in x]
    return x


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def choose_device(cfg: DictConfig) -> torch.device:
    mode = str(cfg.train.device)
    if mode == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(mode)


def _clone_cfg(cfg: DictConfig) -> DictConfig:
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))


def _cosine_interp(start: float, end: float, t01: float) -> float:
    t = min(max(float(t01), 0.0), 1.0)
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * t)))


def teacher_momentum_at_step(cfg: DictConfig, step: int, max_steps: int) -> float:
    train_cfg = cfg.train
    schedule = str(train_cfg.get("teacher_momentum_schedule", "constant"))
    start = float(train_cfg.get("teacher_momentum_base", train_cfg.get("teacher_momentum", 0.996)))
    end = float(train_cfg.get("teacher_momentum_final", start))
    if schedule == "constant" or max_steps <= 1:
        return float(start)
    if schedule == "cosine":
        t = (step - 1) / max(max_steps - 1, 1)
        return _cosine_interp(start, end, t)
    raise ValueError(f"Unsupported train.teacher_momentum_schedule={schedule}")


def teacher_temp_at_step(cfg: DictConfig, step: int, max_steps: int) -> float:
    loss_cfg = cfg.loss
    schedule = str(loss_cfg.get("teacher_temp_schedule", "constant"))
    base = float(loss_cfg.get("teacher_temp", 0.04))
    if schedule == "constant":
        return base

    warmup_steps = int(loss_cfg.get("teacher_temp_warmup_steps", 0))
    warmup_start = float(loss_cfg.get("teacher_temp_warmup_start", base))
    warmup_end = float(loss_cfg.get("teacher_temp_warmup_end", base))
    if warmup_steps > 0 and step <= warmup_steps:
        t = (step - 1) / max(warmup_steps - 1, 1)
        return float(warmup_start + (warmup_end - warmup_start) * t)

    if schedule == "warmup_constant":
        return warmup_end if warmup_steps > 0 else base

    if schedule == "warmup_cosine":
        end_temp = float(loss_cfg.get("teacher_temp_final", warmup_end if warmup_steps > 0 else base))
        start_temp = warmup_end if warmup_steps > 0 else base
        remain_steps = max(max_steps - warmup_steps, 1)
        t = (step - warmup_steps - 1) / max(remain_steps - 1, 1)
        return _cosine_interp(start_temp, end_temp, t)

    raise ValueError(f"Unsupported loss.teacher_temp_schedule={schedule}")


def _curriculum_stages_for_training(cfg: DictConfig, max_steps: int) -> list[dict[str, Any]]:
    multi_cfg = cfg.data.get("multi_source", {})
    if not bool(multi_cfg.get("enabled", False)):
        return []
    sampling_cfg = multi_cfg.get("sampling", {})
    if str(sampling_cfg.get("strategy", "uniform")) != "curriculum":
        return []
    sources = [str(s["name"]) for s in list(multi_cfg.get("sources", []))]
    stages_cfg = list(sampling_cfg.get("curriculum", {}).get("stages", []))
    if not stages_cfg:
        return []
    stages: list[dict[str, Any]] = []
    prev_start_step = 0
    for idx, st in enumerate(stages_cfg):
        start_frac = float(st.get("start_frac", 0.0))
        start_step = int(max(1, min(max_steps, math.floor(start_frac * max_steps) + 1)))
        if start_step <= prev_start_step:
            # For very short smoke runs multiple fractional milestones can collapse to the same step.
            # Skip later duplicate stages so we keep the earliest stage semantics.
            continue
        raw_weights = {name: float(st.get("weights", {}).get(name, 0.0)) for name in sources}
        s = sum(max(v, 0.0) for v in raw_weights.values())
        if s <= 0:
            raise ValueError(f"Curriculum stage {idx} has non-positive total weight: {raw_weights}")
        norm_weights = {k: max(v, 0.0) / s for k, v in raw_weights.items()}
        stages.append(
            {
                "index": idx,
                "name": str(st.get("name", f"stage{idx}")),
                "start_step": start_step,
                "start_frac": start_frac,
                "weights": norm_weights,
            }
        )
        prev_start_step = start_step
    return stages


def _curriculum_stage_for_step(stages: list[dict[str, Any]], step: int) -> dict[str, Any] | None:
    if not stages:
        return None
    current = stages[0]
    for st in stages:
        if step >= int(st["start_step"]):
            current = st
        else:
            break
    return current


def _cfg_with_curriculum_stage(cfg: DictConfig, stage: dict[str, Any] | None) -> DictConfig:
    if stage is None:
        return cfg
    out = _clone_cfg(cfg)
    out.data.multi_source.sampling.strategy = "weighted"
    out.data.multi_source.sampling._runtime_current_stage_weights = stage["weights"]
    return out


def save_checkpoint(model, optimizer, cfg: DictConfig, step: int) -> str:
    save_dir = Path(str(cfg.train.checkpoint_dir))
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"step_{step:07d}.pt"
    payload = {
        "step": step,
        "student": model.student.state_dict(),
        "teacher": model.teacher.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    torch.save(payload, ckpt_path)
    latest = save_dir / "latest.pt"
    torch.save(payload, latest)
    return str(ckpt_path)


@hydra.main(version_base=None, config_path="../../../configs", config_name="icondino_train")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.train.seed))
    device = choose_device(cfg)
    print(f"[train] device={device}")
    wandb_run = init_wandb_if_enabled(cfg, default_job_type="train")

    try:
        max_steps = int(cfg.train.max_steps)
        curriculum_stages = _curriculum_stages_for_training(cfg, max_steps)
        current_stage = _curriculum_stage_for_step(curriculum_stages, step=1)
        active_loader_cfg = _cfg_with_curriculum_stage(cfg, current_stage)
        if current_stage is not None:
            weights_msg = ", ".join(f"{k}={v:.3f}" for k, v in current_stage["weights"].items())
            print(
                f"[train] curriculum enabled: stage={current_stage['name']} "
                f"start_step={current_stage['start_step']} weights: {weights_msg}"
            )
            for st in curriculum_stages:
                wmsg = ", ".join(f"{k}={v:.3f}" for k, v in st["weights"].items())
                print(f"[train] curriculum stage[{st['index']}] start_step={st['start_step']} ({st['start_frac']:.3f}) {wmsg}")
            expected_source_steps: dict[str, float] = {k: 0.0 for k in current_stage["weights"].keys()}
            for i, st in enumerate(curriculum_stages):
                start = int(st["start_step"])
                next_start = int(curriculum_stages[i + 1]["start_step"]) if (i + 1) < len(curriculum_stages) else (max_steps + 1)
                span = max(0, next_start - start)
                for src, w in st["weights"].items():
                    expected_source_steps[src] = expected_source_steps.get(src, 0.0) + span * float(w)
            emsg = ", ".join(f"{k}~{v:.0f}" for k, v in expected_source_steps.items())
            print(f"[train] curriculum expected source-equivalent steps over max_steps={max_steps}: {emsg}")

        train_loader, valid_loader = build_dataloaders(active_loader_cfg)
        print(f"[train] train batches/epoch ~= {len(train_loader)}")
        print(f"[train] valid batches = {len(valid_loader)}")

        model = build_model(cfg).to(device)
        optimizer = build_optimizer(model, cfg)

        grad_clip = float(cfg.train.grad_clip_norm)
        log_every = int(cfg.train.log_every)
        run_valid_smoke = bool(cfg.train.run_valid_smoke)
        save_every = int(cfg.train.save_every_steps)
        save_final = bool(cfg.train.save_final_checkpoint)

        train_iter = infinite_loader(train_loader)
        model.train()

        for step in range(1, max_steps + 1):
            if curriculum_stages:
                stage_now = _curriculum_stage_for_step(curriculum_stages, step)
                if stage_now is not None and (current_stage is None or stage_now["index"] != current_stage["index"]):
                    current_stage = stage_now
                    active_loader_cfg = _cfg_with_curriculum_stage(cfg, current_stage)
                    train_loader, valid_loader = build_dataloaders(active_loader_cfg)
                    train_iter = infinite_loader(train_loader)
                    weights_msg = ", ".join(f"{k}={v:.3f}" for k, v in current_stage["weights"].items())
                    print(
                        f"[train] curriculum stage switch at step={step}: "
                        f"stage={current_stage['name']} weights: {weights_msg}"
                    )
                    wandb_log(
                        wandb_run,
                        {f"train/curriculum_weight/{k}": float(v) for k, v in current_stage["weights"].items()},
                        step=step,
                    )

            batch = next(train_iter)
            batch = move_to_device(batch, device)

            optimizer.zero_grad(set_to_none=True)
            teacher_temp = teacher_temp_at_step(cfg, step, max_steps)
            total_loss, loss_dict, aux = model.compute_losses(batch, teacher_temp=teacher_temp, return_aux=True)
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.student.parameters(), grad_clip)
            optimizer.step()
            ema_momentum = teacher_momentum_at_step(cfg, step, max_steps)
            model.update_teacher(ema_momentum)

            if step % log_every == 0 or step == 1 or step == max_steps:
                metrics = {k: float(v.detach().cpu().item()) for k, v in loss_dict.items()}
                metrics["total_loss"] = float(total_loss.detach().cpu().item())
                metrics["teacher_temp"] = float(teacher_temp)
                metrics["teacher_momentum"] = float(ema_momentum)
                msg = " ".join([f"{k}={v:.6f}" for k, v in metrics.items()])
                print(f"[train] step={step} {msg}")
                wandb_payload = {f"train/{k}": v for k, v in metrics.items()}
                if "icon_sup_loss_per_sample" in aux and "source_name" in batch["metadata"]:
                    per_sample = aux["icon_sup_loss_per_sample"].detach().cpu()
                    source_names = [str(x) for x in batch["metadata"]["source_name"]]
                    by_src: dict[str, list[float]] = {}
                    for src, val in zip(source_names, per_sample.tolist()):
                        by_src.setdefault(src, []).append(float(val))
                    for src, vals in by_src.items():
                        wandb_payload[f"train/icon_sup_loss_by_source/{src}"] = float(sum(vals) / len(vals))
                        wandb_payload[f"train/batch_fraction_by_source/{src}"] = float(len(vals) / len(source_names))
                if current_stage is not None:
                    for src, w in current_stage["weights"].items():
                        wandb_payload[f"train/curriculum_weight/{src}"] = float(w)
                wandb_log(wandb_run, wandb_payload, step=step)
            if save_every > 0 and step % save_every == 0:
                path = save_checkpoint(model, optimizer, cfg, step)
                print(f"[train] checkpoint saved: {path}")

        if save_final:
            path = save_checkpoint(model, optimizer, cfg, max_steps)
            print(f"[train] final checkpoint saved: {path}")

        if run_valid_smoke:
            model.eval()
            with torch.no_grad():
                batch = next(iter(valid_loader))
                batch = move_to_device(batch, device)
                final_teacher_temp = teacher_temp_at_step(cfg, max_steps, max_steps)
                total_loss, loss_dict = model.compute_losses(batch, teacher_temp=final_teacher_temp)
                metrics = {k: float(v.detach().cpu().item()) for k, v in loss_dict.items()}
                metrics["total_loss"] = float(total_loss.detach().cpu().item())
                metrics["teacher_temp"] = float(final_teacher_temp)
                msg = " ".join([f"{k}={v:.6f}" for k, v in metrics.items()])
                print(f"[valid-smoke] {msg}")
                wandb_log(wandb_run, {f"valid_smoke/{k}": v for k, v in metrics.items()}, step=max_steps)
    finally:
        wandb_finish(wandb_run)


if __name__ == "__main__":
    main()
