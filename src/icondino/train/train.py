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
from icondino.utils.amp_utils import autocast_context, is_scaler_enabled, make_grad_scaler, normalize_mixed_precision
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


def _linear_interp(start: float, end: float, t01: float) -> float:
    t = min(max(float(t01), 0.0), 1.0)
    return float(start + (end - start) * t)


def _exp_ease_out_interp(start: float, end: float, t01: float, k: float = 4.0) -> float:
    t = min(max(float(t01), 0.0), 1.0)
    if abs(end - start) < 1e-12:
        return float(start)
    k = max(float(k), 1e-6)
    alpha = (1.0 - math.exp(-k * t)) / (1.0 - math.exp(-k))
    return float(start + (end - start) * alpha)


def _curriculum_restart_steps(stages: list[dict[str, Any]], max_steps: int) -> list[int]:
    """Restart points for phase transitions that introduce new distributions.

    We ignore stage starts at step=1 and stage starts at the final step (used as a terminal target anchor).
    """
    restarts = []
    for st in stages:
        s = int(st.get("start_step", 1))
        if s <= 1 or s >= max_steps:
            continue
        restarts.append(s)
    return sorted(set(restarts))


def teacher_momentum_at_step(
    cfg: DictConfig,
    step: int,
    max_steps: int,
    curriculum_stages: list[dict[str, Any]] | None = None,
) -> float:
    train_cfg = cfg.train
    schedule = str(train_cfg.get("teacher_momentum_schedule", "constant"))
    start = float(train_cfg.get("teacher_momentum_base", train_cfg.get("teacher_momentum", 0.996)))
    end = float(train_cfg.get("teacher_momentum_final", start))
    if schedule == "constant" or max_steps <= 1:
        return float(start)
    if schedule == "cosine":
        t = (step - 1) / max(max_steps - 1, 1)
        return _cosine_interp(start, end, t)
    if schedule == "curriculum_dipped_cosine":
        t = (step - 1) / max(max_steps - 1, 1)
        baseline = _cosine_interp(start, end, t)
        stages = curriculum_stages if curriculum_stages is not None else _curriculum_stages_for_training(cfg, max_steps)
        restart_steps = _curriculum_restart_steps(stages, max_steps)
        if not restart_steps:
            return baseline
        restart_value = float(train_cfg.get("teacher_momentum_restart_value", start))
        recover_steps = int(train_cfg.get("teacher_momentum_restart_recover_steps", 0))
        if recover_steps <= 0:
            recover_steps = max(
                int(float(train_cfg.get("teacher_momentum_restart_recover_frac", 0.03)) * max_steps),
                int(train_cfg.get("teacher_momentum_restart_recover_min_steps", 200)),
            )
        recover_steps = max(recover_steps, 1)
        for rs in restart_steps:
            if rs <= step < (rs + recover_steps):
                target_step = min(max_steps, rs + recover_steps - 1)
                target_t = (target_step - 1) / max(max_steps - 1, 1)
                target_baseline = _cosine_interp(start, end, target_t)
                local_t = (step - rs) / max(recover_steps - 1, 1)
                return _cosine_interp(restart_value, target_baseline, local_t)
        return baseline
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


def _curriculum_interp_mode(cfg: DictConfig) -> str:
    try:
        return str(cfg.data.multi_source.sampling.curriculum.get("interpolation", "step"))
    except Exception:
        return "step"


def _curriculum_weights_at_step(
    cfg: DictConfig,
    stages: list[dict[str, Any]],
    step: int,
    max_steps: int,
) -> dict[str, float] | None:
    if not stages:
        return None
    current = _curriculum_stage_for_step(stages, step)
    if current is None:
        return None
    mode = _curriculum_interp_mode(cfg)
    if mode == "step":
        return dict(current["weights"])

    # Find next anchor stage for interpolation.
    next_stage = None
    for st in stages:
        if int(st["start_step"]) > int(current["start_step"]):
            next_stage = st
            break
    if next_stage is None:
        return dict(current["weights"])

    start_step = int(current["start_step"])
    end_step = int(next_stage["start_step"])
    if end_step <= start_step:
        return dict(current["weights"])

    t = (step - start_step) / max(end_step - start_step, 1)
    t = min(max(float(t), 0.0), 1.0)
    exp_k = float(cfg.data.multi_source.sampling.curriculum.get("interp_exp_k", 4.0))
    out: dict[str, float] = {}
    for k in current["weights"].keys():
        a = float(current["weights"].get(k, 0.0))
        b = float(next_stage["weights"].get(k, 0.0))
        if mode == "linear":
            out[k] = _linear_interp(a, b, t)
        elif mode in {"exp_ease_out", "ease_out_exp"}:
            out[k] = _exp_ease_out_interp(a, b, t, k=exp_k)
        else:
            raise ValueError(f"Unsupported curriculum interpolation mode={mode}")
    s = sum(max(v, 0.0) for v in out.values())
    if s <= 0:
        return dict(current["weights"])
    return {k: max(v, 0.0) / s for k, v in out.items()}


def _optimizer_lr_at_step(
    cfg: DictConfig,
    step: int,
    max_steps: int,
    curriculum_stages: list[dict[str, Any]] | None = None,
) -> float:
    optim_cfg = cfg.optim
    base_lr = float(optim_cfg.get("lr", 1.0e-4))
    schedule = str(optim_cfg.get("lr_schedule", "constant"))
    if schedule == "constant" or max_steps <= 1:
        return base_lr

    if schedule != "curriculum_warm_restarts":
        raise ValueError(f"Unsupported optim.lr_schedule={schedule}")

    warmup_steps = int(optim_cfg.get("warmup_steps", 0))
    if warmup_steps <= 0:
        warmup_steps = max(1, int(float(optim_cfg.get("warmup_frac", 0.1)) * max_steps))

    # Curriculum phase starts define restart points. Ignore final-step terminal anchor.
    stages = curriculum_stages if curriculum_stages is not None else _curriculum_stages_for_training(cfg, max_steps)
    phase_starts = [1] + _curriculum_restart_steps(stages, max_steps)
    phase_starts = sorted(set(s for s in phase_starts if 1 <= s <= max_steps))
    phase_ends_exclusive = phase_starts[1:] + [max_steps + 1]

    phase_end_ratios = [float(x) for x in list(optim_cfg.get("phase_end_lr_ratios", [0.7, 0.5, 0.2]))]
    if not phase_end_ratios:
        phase_end_ratios = [0.2]

    restart_peak_ratio = float(optim_cfg.get("restart_peak_ratio", 1.0))
    restart_start_ratio = float(optim_cfg.get("restart_start_ratio", 0.35))
    restart_warmup_frac = float(optim_cfg.get("restart_warmup_frac", 0.1))
    restart_warmup_min_steps = int(optim_cfg.get("restart_warmup_min_steps", 200))

    # Find current phase index.
    phase_idx = 0
    for i, ps in enumerate(phase_starts):
        if step >= ps:
            phase_idx = i
        else:
            break
    phase_idx = min(phase_idx, len(phase_starts) - 1)
    phase_start = phase_starts[phase_idx]
    phase_end_excl = phase_ends_exclusive[phase_idx]
    phase_len = max(1, phase_end_excl - phase_start)
    phase_end_ratio = phase_end_ratios[min(phase_idx, len(phase_end_ratios) - 1)]

    if phase_idx == 0:
        if step <= warmup_steps:
            return _linear_interp(0.0, base_lr, (step - 1) / max(warmup_steps - 1, 1))
        # Cosine decay over the remainder of phase 1.
        decay_start = max(warmup_steps + 1, phase_start)
        t = (step - decay_start) / max((phase_end_excl - decay_start) - 1, 1)
        return _cosine_interp(base_lr, base_lr * phase_end_ratio, t)

    # Restarted phases: short warmup restart at phase boundary, then cosine decay.
    restart_warmup_steps = max(restart_warmup_min_steps, int(restart_warmup_frac * phase_len))
    restart_warmup_steps = min(restart_warmup_steps, max(1, phase_len - 1))
    if step < phase_start + restart_warmup_steps:
        t = (step - phase_start) / max(restart_warmup_steps - 1, 1)
        return _linear_interp(base_lr * restart_start_ratio, base_lr * restart_peak_ratio, t)
    decay_start = phase_start + restart_warmup_steps
    t = (step - decay_start) / max((phase_end_excl - decay_start) - 1, 1)
    return _cosine_interp(base_lr * restart_peak_ratio, base_lr * phase_end_ratio, t)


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


def _reset_module_parameters(module: torch.nn.Module) -> None:
    reset_fn = getattr(module, "reset_parameters", None)
    if callable(reset_fn):
        reset_fn()
    for sub in module.children():
        _reset_module_parameters(sub)


def _load_init_checkpoint_if_configured(model, cfg: DictConfig, device: torch.device) -> int | None:
    ckpt_path_cfg = cfg.train.get("init_checkpoint_path", None)
    if ckpt_path_cfg in (None, "", "null"):
        return None
    ckpt_path = Path(str(ckpt_path_cfg))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"train.init_checkpoint_path not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device)
    model.student.load_state_dict(payload["student"])
    if bool(cfg.train.get("init_checkpoint_load_teacher", True)) and "teacher" in payload:
        model.teacher.load_state_dict(payload["teacher"])
    else:
        model.teacher.load_state_dict(model.student.state_dict(), strict=False)
    loaded_step = payload.get("step")
    print(f"[train] initialized from checkpoint: {ckpt_path} (step={loaded_step})")
    return int(loaded_step) if loaded_step is not None else None


def _configure_finetune_mode(model, cfg: DictConfig) -> None:
    mode = str(cfg.train.get("finetune_mode", "full"))
    if bool(cfg.train.get("freeze_student_quest_head", False)):
        for p in model.student.quest_head.parameters():
            p.requires_grad_(False)
    if mode == "full":
        return
    if mode != "head_only_quest":
        raise ValueError(f"Unsupported train.finetune_mode={mode}")

    # Probe/finetune should start from the EMA teacher representation by default.
    # We copy teacher -> student because the training/eval path uses `model.student`.
    model.student.load_state_dict(model.teacher.state_dict(), strict=False)

    for p in model.student.parameters():
        p.requires_grad_(False)
    if bool(cfg.train.get("head_only_reset_quest_head", False)):
        _reset_module_parameters(model.student.quest_head)
    for p in model.student.quest_head.parameters():
        p.requires_grad_(True)


def _count_trainable_student_params(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.student.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.student.parameters())
    return int(trainable), int(total)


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
            interp_mode = _curriculum_interp_mode(cfg)
            print(f"[train] curriculum interpolation={interp_mode}")
            expected_source_steps: dict[str, float] = {k: 0.0 for k in current_stage["weights"].keys()}
            for s in range(1, max_steps + 1):
                w_now = _curriculum_weights_at_step(cfg, curriculum_stages, s, max_steps) or {}
                for src, w in w_now.items():
                    expected_source_steps[src] = expected_source_steps.get(src, 0.0) + float(w)
            emsg = ", ".join(f"{k}~{v:.0f}" for k, v in expected_source_steps.items())
            print(f"[train] curriculum expected source-equivalent steps over max_steps={max_steps}: {emsg}")

        train_loader, valid_loader = build_dataloaders(active_loader_cfg)
        print(f"[train] train batches/epoch ~= {len(train_loader)}")
        print(f"[train] valid batches = {len(valid_loader)}")

        model = build_model(cfg).to(device)
        _load_init_checkpoint_if_configured(model, cfg, device)
        _configure_finetune_mode(model, cfg)
        n_trainable, n_total = _count_trainable_student_params(model)
        print(f"[train] student trainable params: {n_trainable}/{n_total} ({(n_trainable / max(n_total, 1)):.2%})")
        optimizer = build_optimizer(model, cfg)
        mp_mode = normalize_mixed_precision(str(cfg.train.get("mixed_precision", "none")))
        scaler = make_grad_scaler(device, mp_mode)
        print(f"[train] mixed_precision={mp_mode} grad_scaler_enabled={is_scaler_enabled(scaler)}")

        grad_clip = float(cfg.train.grad_clip_norm)
        log_every = int(cfg.train.log_every)
        run_valid_smoke = bool(cfg.train.run_valid_smoke)
        save_every = int(cfg.train.save_every_steps)
        save_final = bool(cfg.train.save_final_checkpoint)

        train_iter = infinite_loader(train_loader)
        # Smooth curriculum pacing is implemented by updating source weights on the sampler at runtime.
        train_batch_sampler = getattr(train_loader, "batch_sampler", None)
        last_runtime_source_weights: dict[str, float] | None = None
        model.train()
        ssl_losses_active = any(
            [
                float(cfg.loss.get("episode_dino_weight", 0.0)) > 0.0,
                float(cfg.loss.get("operator_dino_weight", 0.0)) > 0.0,
                float(cfg.loss.get("patch_ibot_weight", 0.0)) > 0.0,
            ]
        )

        for step in range(1, max_steps + 1):
            current_runtime_source_weights = None
            if curriculum_stages:
                current_runtime_source_weights = _curriculum_weights_at_step(cfg, curriculum_stages, step, max_steps)
                if (
                    current_runtime_source_weights is not None
                    and hasattr(train_batch_sampler, "set_source_weights")
                    and current_runtime_source_weights != last_runtime_source_weights
                ):
                    train_batch_sampler.set_source_weights(current_runtime_source_weights)
                    last_runtime_source_weights = dict(current_runtime_source_weights)

                stage_now = _curriculum_stage_for_step(curriculum_stages, step)
                if stage_now is not None and (current_stage is None or stage_now["index"] != current_stage["index"]):
                    current_stage = stage_now
                    weights_msg = ", ".join(f"{k}={v:.3f}" for k, v in current_stage["weights"].items())
                    print(
                        f"[train] curriculum stage switch at step={step}: "
                        f"stage={current_stage['name']} weights: {weights_msg}"
                    )

            batch = next(train_iter)
            batch = move_to_device(batch, device)

            optimizer.zero_grad(set_to_none=True)
            lr_now = _optimizer_lr_at_step(cfg, step, max_steps, curriculum_stages=curriculum_stages)
            for pg in optimizer.param_groups:
                pg["lr"] = float(lr_now)
            teacher_temp = teacher_temp_at_step(cfg, step, max_steps)
            with autocast_context(device, mp_mode):
                total_loss, loss_dict, aux = model.compute_losses(batch, teacher_temp=teacher_temp, return_aux=True)
            if is_scaler_enabled(scaler):
                scaler.scale(total_loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.student.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.student.parameters(), grad_clip)
                optimizer.step()
            ema_momentum = teacher_momentum_at_step(cfg, step, max_steps, curriculum_stages=curriculum_stages)
            if ssl_losses_active:
                model.update_teacher(ema_momentum)
            elif str(cfg.train.get("finetune_mode", "full")) == "head_only_quest":
                # Keep EMA teacher and student identical on the trained quest head so
                # downstream eval can stay teacher-based (DINO-style) in head-only probe runs.
                model.teacher.quest_head.load_state_dict(model.student.quest_head.state_dict())

            if step % log_every == 0 or step == 1 or step == max_steps:
                metrics = {k: float(v.detach().cpu().item()) for k, v in loss_dict.items()}
                metrics["total_loss"] = float(total_loss.detach().cpu().item())
                metrics["lr"] = float(lr_now)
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
                with autocast_context(device, mp_mode):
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
