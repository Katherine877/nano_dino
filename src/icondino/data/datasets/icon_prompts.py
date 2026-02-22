from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import glob
import re

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from icondino.data.transforms.icon_views import DataAugmentationICON

_EQUATION_RE = re.compile(r"eid(?P<eid>\d+)_sid(?P<sid>\d+)_(?P<dir>fwd|bwd)_.*_(?P<stride>\d+)$")


@dataclass
class RecordIndex:
    file_path: str
    group_name: str
    eqn_id: int
    sid: int


class IconPromptDataset(Dataset):
    """Forward-only WENO HDF5 dataset with episode sampling and DINO-style view generation."""

    def __init__(self, split: str, cfg: dict[str, Any], patch_cfg: dict[str, Any], views_cfg: dict[str, Any]):
        self.split = split
        self.cfg = cfg
        pattern = str(cfg[f"{split}_glob"])
        self.file_paths = sorted(glob.glob(pattern))
        if not self.file_paths:
            raise FileNotFoundError(f"No files matched pattern for split={split}: {pattern}")
        self.forward_only = bool(cfg.get("forward_only", True))
        self.demo_num = int(cfg.get("demo_num", 5))
        self.sample_demo_num = int(cfg.get("sample_demo_num", self.demo_num))
        self.quest_num = int(cfg.get("quest_num", 1))
        if self.quest_num != 1:
            raise ValueError("Phase-1 implementation supports quest_num=1")
        if self.sample_demo_num < self.demo_num:
            raise ValueError("sample_demo_num must be >= demo_num")
        self.kfeat = str(cfg.get("kfeat", "x"))
        if self.kfeat != "x":
            raise ValueError("Phase-1 implementation currently supports kfeat=x only")

        self.index: list[RecordIndex] = []
        self.group_key_eqn_by_index: list[str] = []
        for fp in self.file_paths:
            if self.forward_only and "forward" not in Path(fp).name:
                continue
            with h5py.File(fp, "r") as h5f:
                for k in h5f.keys():
                    gm = parse_group_name_metadata(k)
                    self.index.append(RecordIndex(file_path=fp, group_name=k, eqn_id=gm["eqn_id"], sid=gm["sid"]))
        if not self.index:
            raise RuntimeError(f"No indexed HDF5 records found for split={split}")
        self.group_key_eqn_by_index = [f"eid{rec.eqn_id}" for rec in self.index]

        self.view_transform = DataAugmentationICON(patch_cfg=patch_cfg, view_cfg=views_cfg)
        self._file_handles: dict[str, h5py.File] | None = None
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.index)

    def _ensure_worker_state(self) -> None:
        if self._file_handles is None:
            self._file_handles = {}
        if self._rng is None:
            info = get_worker_info()
            if info is None:
                seed = torch.initial_seed() % (2**32)
            else:
                seed = info.seed % (2**32)
            self._rng = np.random.default_rng(seed)

    def _open_group(self, rec: RecordIndex):
        assert self._file_handles is not None
        if rec.file_path not in self._file_handles:
            self._file_handles[rec.file_path] = h5py.File(rec.file_path, "r")
        return self._file_handles[rec.file_path][rec.group_name]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        self._ensure_worker_state()
        assert self._rng is not None
        rec = self.index[idx]
        g = self._open_group(rec)

        equation = g["equation"][()].decode("utf-8")
        meta = parse_equation_metadata(equation)
        if self.forward_only and meta["direction"] != "fwd":
            raise RuntimeError(f"forward_only dataset received non-forward record: {equation}")

        param = np.asarray(g["param"][()], dtype=np.float32)
        cond_k = np.asarray(g["cond_k"][()], dtype=np.float32)  # [pairs, X, 1]
        cond_v = np.asarray(g["cond_v"][()], dtype=np.float32)
        qoi_k = np.asarray(g["qoi_k"][()], dtype=np.float32)
        qoi_v = np.asarray(g["qoi_v"][()], dtype=np.float32)

        n_pairs = cond_k.shape[0]
        if n_pairs < self.sample_demo_num + self.quest_num:
            raise RuntimeError(
                f"Not enough pairs ({n_pairs}) for sample_demo_num={self.sample_demo_num}, quest_num={self.quest_num}"
            )
        perm = self._rng.permutation(n_pairs)
        sampled_demo_idx = perm[: self.sample_demo_num]
        demo_idx = sampled_demo_idx[: self.demo_num]
        quest_idx = perm[self.sample_demo_num : self.sample_demo_num + self.quest_num]

        episode = {
            "demo_cond_k": cond_k[demo_idx],
            "demo_cond_v": cond_v[demo_idx],
            "demo_qoi_k": qoi_k[demo_idx],
            "demo_qoi_v": qoi_v[demo_idx],
            "quest_cond_k": cond_k[quest_idx],
            "quest_cond_v": cond_v[quest_idx],
            "quest_qoi_k": qoi_k[quest_idx],
            "quest_qoi_v": qoi_v[quest_idx],
            "x_points": int(cond_k.shape[1]),
            "metadata": {
                "equation": equation,
                "param": param,
                "eqn_id": meta["eqn_id"],
                "sid": meta["sid"],
                "direction": meta["direction"],
                "data_time_stride": meta["data_time_stride"],
                "demo_num": self.demo_num,
                "sample_demo_num": self.sample_demo_num,
                "file_path": rec.file_path,
                "group_name": rec.group_name,
            },
        }
        return self.view_transform(episode, rng=self._rng)

    def get_group_keys_by_index(self, group_by: str = "eqn_id") -> list[str]:
        if group_by == "eqn_id":
            return list(self.group_key_eqn_by_index)
        raise ValueError(f"Unsupported group_by={group_by}; supported: eqn_id")


def parse_equation_metadata(equation: str) -> dict[str, Any]:
    m = _EQUATION_RE.search(equation)
    if m is None:
        raise ValueError(f"Could not parse equation metadata from: {equation}")
    return {
        "eqn_id": int(m.group("eid")),
        "sid": int(m.group("sid")),
        "direction": m.group("dir"),
        "data_time_stride": int(m.group("stride")),
    }


def parse_group_name_metadata(group_name: str) -> dict[str, int]:
    # HDF5 groups are named like: eid_0_sid_17
    m = re.match(r"^eid_(?P<eid>\d+)_sid_(?P<sid>\d+)$", group_name)
    if m is None:
        raise ValueError(f"Could not parse group metadata from group name: {group_name}")
    return {"eqn_id": int(m.group("eid")), "sid": int(m.group("sid"))}
