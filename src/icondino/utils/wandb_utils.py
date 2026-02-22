from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, key):
        return getattr(cfg, key)
    try:
        return cfg.get(key, default)
    except Exception:
        return default


def init_wandb_if_enabled(cfg: DictConfig, *, default_job_type: str, run_name_suffix: str | None = None):
    logging_cfg = _cfg_get(cfg, "logging", None)
    if logging_cfg is None or not bool(_cfg_get(logging_cfg, "enabled", False)):
        return None

    try:
        import wandb  # type: ignore
    except ImportError:
        print("[wandb] package not installed; skipping wandb logging.")
        return None

    run_name = _cfg_get(logging_cfg, "run_name", None)
    if run_name_suffix:
        base = str(run_name) if run_name else str(_cfg_get(cfg, "experiment", {}).get("name", "icondino"))
        run_name = f"{base}-{run_name_suffix}"

    init_kwargs = {
        "project": _cfg_get(logging_cfg, "project", "nano_dino"),
        "entity": _cfg_get(logging_cfg, "entity", None),
        "name": run_name,
        "group": _cfg_get(logging_cfg, "group", None),
        "job_type": _cfg_get(logging_cfg, "job_type", None) or default_job_type,
        "tags": list(_cfg_get(logging_cfg, "tags", []) or []),
        "notes": _cfg_get(logging_cfg, "notes", None),
        "mode": _cfg_get(logging_cfg, "mode", "online"),
        "dir": str(_cfg_get(logging_cfg, "dir", "./outputs/wandb")),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    # Drop None values to avoid wandb warnings.
    init_kwargs = {k: v for k, v in init_kwargs.items() if v is not None}
    Path(str(init_kwargs.get("dir", "./outputs/wandb"))).mkdir(parents=True, exist_ok=True)
    run = wandb.init(**init_kwargs)
    return run


def wandb_log(run, metrics: dict[str, Any], *, step: int | None = None) -> None:
    if run is None:
        return
    try:
        if step is None:
            run.log(metrics)
        else:
            run.log(metrics, step=step)
    except Exception as exc:
        print(f"[wandb] log failed: {exc}")


def wandb_finish(run) -> None:
    if run is None:
        return
    try:
        run.finish()
    except Exception as exc:
        print(f"[wandb] finish failed: {exc}")

