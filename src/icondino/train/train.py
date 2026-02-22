from __future__ import annotations

import argparse
from pathlib import Path

from icondino.train.build import build_datasets
from icondino.utils.config import load_experiment_config
from icondino.utils.paths import ProjectPaths


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICON+DINO training entrypoint (scaffold)")
    p.add_argument("--config", required=True, help="Path to experiment YAML")
    p.add_argument("--dry-run", action="store_true", help="Do not start training loop")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    paths = ProjectPaths.discover()
    paths.ensure_runtime_dirs()

    train_ds, valid_ds = build_datasets(cfg["data"])

    print("[train] scaffold entrypoint")
    print(f"[train] config: {Path(args.config).resolve()}")
    print(f"[train] repo_root: {paths.repo_root}")
    print(f"[train] data_root: {paths.data_root}")
    print(f"[train] output_root: {paths.outputs_root}")
    print(f"[train] experiment: {cfg.get('experiment', {})}")
    print(f"[train] train dataset len: {len(train_ds)}")
    print(f"[train] valid dataset len: {len(valid_ds)}")

    if args.dry_run or cfg.get("runtime", {}).get("dry_run", False):
        print("[train] dry-run complete (no training loop executed).")
        return

    raise NotImplementedError(
        "Training loop is not implemented yet. Next step: wire IconMetaArch into DINOv2 train loop or a compatible local loop."
    )


if __name__ == "__main__":
    main()
