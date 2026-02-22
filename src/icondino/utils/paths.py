from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class ProjectPaths:
    repo_root: Path
    data_root: Path
    outputs_root: Path
    checkpoints_root: Path

    @classmethod
    def discover(cls, repo_root: str | Path | None = None) -> "ProjectPaths":
        root = Path(repo_root or Path(__file__).resolve().parents[3]).resolve()
        data = Path(os.environ.get("ICON_DATA_ROOT", root / "data")).resolve()
        outputs = Path(os.environ.get("ICON_OUTPUT_ROOT", root / "outputs")).resolve()
        ckpts = Path(os.environ.get("ICON_CKPT_ROOT", root / "checkpoints")).resolve()
        return cls(root, data, outputs, ckpts)

    def ensure_runtime_dirs(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.outputs_root.mkdir(parents=True, exist_ok=True)
        self.checkpoints_root.mkdir(parents=True, exist_ok=True)
