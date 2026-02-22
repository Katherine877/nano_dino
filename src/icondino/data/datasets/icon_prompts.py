from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import glob


@dataclass
class IconPromptDatasetConfig:
    train_glob: str
    valid_glob: str
    sample_mode: str = "dummy"  # dummy | hdf5


class IconPromptDataset:
    """Thin adapter placeholder around ICON tutorial HDF5 data.

    This class intentionally supports a `dummy` mode so the repo can be tested before
    cluster data is wired in.
    """

    def __init__(self, split: str, cfg: dict[str, Any]):
        self.split = split
        self.cfg = cfg
        self.sample_mode = cfg.get("sample_mode", "dummy")
        pattern = cfg.get(f"{split}_glob", "")
        self.files = sorted(glob.glob(pattern)) if pattern else []

    def __len__(self) -> int:
        if self.sample_mode == "dummy":
            return 64 if self.split == "train" else 16
        return max(len(self.files), 0)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.sample_mode != "dummy":
            raise NotImplementedError(
                "HDF5 loading adapter is not implemented yet. Wire this to third_party/icon_tutorial/src/data_utils.py"
            )

        # Shape sketch loosely matches ICON prompt semantics.
        return {
            "equation": f"dummy_eqn_{idx}",
            "demo_cond_k": [[0.0], [0.5], [1.0]],
            "demo_cond_v": [[0.0], [1.0], [0.0]],
            "quest_qoi_k": [[0.25], [0.75]],
            "target_qoi_v": [[0.5], [0.5]],
        }
