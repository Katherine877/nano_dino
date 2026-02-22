from __future__ import annotations

import random
from pathlib import Path
from typing import Any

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
        train_loader, valid_loader = build_dataloaders(cfg)
        print(f"[train] train batches/epoch ~= {len(train_loader)}")
        print(f"[train] valid batches = {len(valid_loader)}")

        model = build_model(cfg).to(device)
        optimizer = build_optimizer(model, cfg)

        max_steps = int(cfg.train.max_steps)
        grad_clip = float(cfg.train.grad_clip_norm)
        ema_momentum = float(cfg.train.teacher_momentum)
        log_every = int(cfg.train.log_every)
        run_valid_smoke = bool(cfg.train.run_valid_smoke)
        save_every = int(cfg.train.save_every_steps)
        save_final = bool(cfg.train.save_final_checkpoint)

        train_iter = infinite_loader(train_loader)
        model.train()

        for step in range(1, max_steps + 1):
            batch = next(train_iter)
            batch = move_to_device(batch, device)

            optimizer.zero_grad(set_to_none=True)
            total_loss, loss_dict = model.compute_losses(batch)
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.student.parameters(), grad_clip)
            optimizer.step()
            model.update_teacher(ema_momentum)

            if step % log_every == 0 or step == 1 or step == max_steps:
                metrics = {k: float(v.detach().cpu().item()) for k, v in loss_dict.items()}
                metrics["total_loss"] = float(total_loss.detach().cpu().item())
                msg = " ".join([f"{k}={v:.6f}" for k, v in metrics.items()])
                print(f"[train] step={step} {msg}")
                wandb_log(wandb_run, {f"train/{k}": v for k, v in metrics.items()}, step=step)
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
                total_loss, loss_dict = model.compute_losses(batch)
                metrics = {k: float(v.detach().cpu().item()) for k, v in loss_dict.items()}
                metrics["total_loss"] = float(total_loss.detach().cpu().item())
                msg = " ".join([f"{k}={v:.6f}" for k, v in metrics.items()])
                print(f"[valid-smoke] {msg}")
                wandb_log(wandb_run, {f"valid_smoke/{k}": v for k, v in metrics.items()}, step=max_steps)
    finally:
        wandb_finish(wandb_run)


if __name__ == "__main__":
    main()
