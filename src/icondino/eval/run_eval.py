from __future__ import annotations

import argparse
from pathlib import Path

from icondino.utils.config import load_experiment_config
from icondino.utils.paths import ProjectPaths


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICON+DINO evaluation entrypoint (scaffold)")
    p.add_argument("--config", required=True, help="Path to experiment YAML")
    p.add_argument("--checkpoint", required=True, help="Checkpoint path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    paths = ProjectPaths.discover()
    paths.ensure_runtime_dirs()
    print("[eval] scaffold entrypoint")
    print(f"[eval] config: {Path(args.config).resolve()}")
    print(f"[eval] checkpoint: {args.checkpoint}")
    print(f"[eval] experiment: {cfg.get('experiment', {})}")


if __name__ == "__main__":
    main()
