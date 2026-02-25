from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import glob
import re
from collections import defaultdict
from bisect import bisect_right
from copy import deepcopy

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
        self.ssl_pair_only = bool(cfg.get("ssl_pair_only", False))
        if self.quest_num != 1:
            raise ValueError("Phase-1 implementation supports quest_num=1")
        if self.sample_demo_num < self.demo_num:
            raise ValueError("sample_demo_num must be >= demo_num")
        self.kfeat = str(cfg.get("kfeat", "x"))
        if self.kfeat != "x":
            raise ValueError("Phase-1 implementation currently supports kfeat=x only")
        self.source_name = str(cfg.get("source_name", "default"))
        self.source_id = int(cfg.get("source_id", 0))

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
        required_pairs = self.sample_demo_num + (0 if self.ssl_pair_only else self.quest_num)
        if n_pairs < required_pairs:
            raise RuntimeError(
                f"Not enough pairs ({n_pairs}) for sample_demo_num={self.sample_demo_num}, "
                f"quest_num={0 if self.ssl_pair_only else self.quest_num}"
            )
        perm = self._rng.permutation(n_pairs)
        sampled_demo_idx = perm[: self.sample_demo_num]
        demo_idx = sampled_demo_idx[: self.demo_num]
        quest_idx = None if self.ssl_pair_only else perm[self.sample_demo_num : self.sample_demo_num + self.quest_num]

        episode = {
            "demo_cond_k": cond_k[demo_idx],
            "demo_cond_v": cond_v[demo_idx],
            "demo_qoi_k": qoi_k[demo_idx],
            "demo_qoi_v": qoi_v[demo_idx],
            "x_points": int(cond_k.shape[1]),
            "metadata": {
                "equation": equation,
                "param": param,
                "eqn_id": meta["eqn_id"],
                "sid": meta["sid"],
                "direction": meta["direction"],
                "data_time_stride": meta["data_time_stride"],
                "source_name": self.source_name,
                "source_id": self.source_id,
                "demo_num": self.demo_num,
                "sample_demo_num": self.sample_demo_num,
                "ssl_pair_only": self.ssl_pair_only,
                "file_path": rec.file_path,
                "group_name": rec.group_name,
            },
        }
        if quest_idx is not None:
            episode.update(
                {
                    "quest_cond_k": cond_k[quest_idx],
                    "quest_cond_v": cond_v[quest_idx],
                    "quest_qoi_k": qoi_k[quest_idx],
                    "quest_qoi_v": qoi_v[quest_idx],
                }
            )
        return self.view_transform(episode, rng=self._rng)

    def get_group_keys_by_index(self, group_by: str = "eqn_id") -> list[str]:
        if group_by == "eqn_id":
            return list(self.group_key_eqn_by_index)
        raise ValueError(f"Unsupported group_by={group_by}; supported: eqn_id")


class MultiSourceRecordDataset(Dataset):
    """Record-mode dataset wrapper over multiple roots with source-aware metadata."""

    def __init__(self, split: str, cfg: dict[str, Any], patch_cfg: dict[str, Any], views_cfg: dict[str, Any]):
        multi_cfg = dict(cfg.get("multi_source", {}))
        if not bool(multi_cfg.get("enabled", False)):
            raise ValueError("MultiSourceRecordDataset requires data.multi_source.enabled=true")
        sources = list(multi_cfg.get("sources", []))
        if not sources:
            raise ValueError("data.multi_source.sources must be non-empty")
        if str(cfg.get("instance_level", "record")) != "record":
            raise ValueError("MultiSourceRecordDataset currently supports record mode only")

        self.split = str(split)
        self.source_names: list[str] = []
        self.source_lengths: list[int] = []
        self.datasets: list[IconPromptDataset] = []
        self.offsets: list[int] = []

        offset = 0
        for source_id, src in enumerate(sources):
            src_name = str(src["name"])
            src_root = str(src["root"])
            sub_cfg = deepcopy(dict(cfg))
            sub_cfg["root"] = src_root
            sub_cfg["train_glob"] = str(src.get("train_glob", f"{src_root}/train*forward*.h5"))
            sub_cfg["valid_glob"] = str(src.get("valid_glob", f"{src_root}/valid*forward*.h5"))
            sub_cfg["forward_only"] = bool(src.get("forward_only", cfg.get("forward_only", True)))
            sub_cfg["source_name"] = src_name
            sub_cfg["source_id"] = int(source_id)
            sub_cfg.pop("multi_source", None)
            ds = IconPromptDataset(split=self.split, cfg=sub_cfg, patch_cfg=patch_cfg, views_cfg=views_cfg)
            self.datasets.append(ds)
            self.source_names.append(src_name)
            self.source_lengths.append(len(ds))
            self.offsets.append(offset)
            offset += len(ds)

        self.total_len = offset
        self.offset_ends = [off + ln for off, ln in zip(self.offsets, self.source_lengths)]

    def __len__(self) -> int:
        return self.total_len

    def _locate(self, idx: int) -> tuple[int, int]:
        if idx < 0 or idx >= self.total_len:
            raise IndexError(idx)
        src_idx = bisect_right(self.offset_ends, idx)
        if src_idx >= len(self.datasets):
            src_idx = len(self.datasets) - 1
        local_idx = idx - self.offsets[src_idx]
        return src_idx, local_idx

    def __getitem__(self, idx: int) -> dict[str, Any]:
        src_idx, local_idx = self._locate(idx)
        item = self.datasets[src_idx][local_idx]
        item["metadata"]["source_name"] = self.source_names[src_idx]
        item["metadata"]["source_id"] = int(src_idx)
        return item

    def get_group_keys_by_index(self, group_by: str = "eqn_id") -> list[str]:
        keys: list[str] = []
        for src_name, ds in zip(self.source_names, self.datasets):
            base = ds.get_group_keys_by_index(group_by)
            keys.extend([f"{src_name}|{k}" for k in base])
        return keys

    def get_source_names_by_index(self) -> list[str]:
        out: list[str] = []
        for src_name, ln in zip(self.source_names, self.source_lengths):
            out.extend([src_name] * ln)
        return out


@dataclass
class OperatorIndex:
    eqn_id: int
    record_indices: list[int]


class IconOperatorPromptDataset(Dataset):
    """Operator-level dataset: one instance corresponds to one fixed operator (one `eqn_id`).

    For each `eqn_id`, we use one record (sid) as quest and the remaining records as demos.
    We sample exactly one (cond, qoi) pair from each record, so the "image" spans multiple
    initial conditions under the same operator.
    """

    def __init__(self, split: str, cfg: dict[str, Any], patch_cfg: dict[str, Any], views_cfg: dict[str, Any]):
        self.split = split
        self.cfg = cfg
        pattern = str(cfg[f"{split}_glob"])
        self.file_paths = sorted(glob.glob(pattern))
        if not self.file_paths:
            raise FileNotFoundError(f"No files matched pattern for split={split}: {pattern}")
        self.forward_only = bool(cfg.get("forward_only", True))
        self.kfeat = str(cfg.get("kfeat", "x"))
        if self.kfeat != "x":
            raise ValueError("Phase-1 implementation currently supports kfeat=x only")
        self.quest_num = int(cfg.get("quest_num", 1))
        if self.quest_num != 1:
            raise ValueError("Operator-level mode currently supports quest_num=1")
        self.source_name = str(cfg.get("source_name", "default"))
        self.source_id = int(cfg.get("source_id", 0))

        self.records: list[RecordIndex] = []
        for fp in self.file_paths:
            if self.forward_only and "forward" not in Path(fp).name:
                continue
            with h5py.File(fp, "r") as h5f:
                for k in h5f.keys():
                    gm = parse_group_name_metadata(k)
                    self.records.append(RecordIndex(file_path=fp, group_name=k, eqn_id=gm["eqn_id"], sid=gm["sid"]))
        if not self.records:
            raise RuntimeError(f"No indexed HDF5 records found for split={split}")

        by_eqn: dict[int, list[int]] = defaultdict(list)
        for idx, rec in enumerate(self.records):
            by_eqn[rec.eqn_id].append(idx)
        self.operator_index: list[OperatorIndex] = []
        for eqn_id in sorted(by_eqn.keys()):
            rec_ids = sorted(by_eqn[eqn_id], key=lambda i: self.records[i].sid)
            if len(rec_ids) < 2:
                # need at least 1 quest + 1 demo
                continue
            self.operator_index.append(OperatorIndex(eqn_id=eqn_id, record_indices=rec_ids))
        if not self.operator_index:
            raise RuntimeError(f"No operator groups with >=2 records found for split={split}")

        # Keep demo_num compatible with model slot vocab / configs. Default to "all but one".
        default_demo_num = len(self.operator_index[0].record_indices) - 1
        self.demo_num = int(cfg.get("demo_num", default_demo_num))
        self.sample_demo_num = int(cfg.get("sample_demo_num", self.demo_num))
        if self.sample_demo_num < self.demo_num:
            raise ValueError("Operator-level mode expects sample_demo_num >= demo_num")

        # Optional cap for ablations / memory control.
        self.max_records_per_operator = cfg.get("max_records_per_operator", None)
        if self.max_records_per_operator is not None:
            self.max_records_per_operator = int(self.max_records_per_operator)
            if self.max_records_per_operator < 2:
                raise ValueError("max_records_per_operator must be >= 2")

        self.view_transform = DataAugmentationICON(patch_cfg=patch_cfg, view_cfg=views_cfg)
        self._file_handles: dict[str, h5py.File] | None = None
        self._rng: np.random.Generator | None = None
        self.group_key_eqn_by_index = [f"eid{item.eqn_id}" for item in self.operator_index]

    def __len__(self) -> int:
        return len(self.operator_index)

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
        op = self.operator_index[idx]

        record_indices = list(op.record_indices)
        if self.max_records_per_operator is not None and self.max_records_per_operator < len(record_indices):
            # Keep a random subset of records for this operator instance (still includes one quest + demos).
            record_indices = sorted(
                self._rng.choice(record_indices, size=self.max_records_per_operator, replace=False).tolist()
            )

        n_records = len(record_indices)
        max_available_demos = n_records - 1
        if self.demo_num > max_available_demos:
            raise ValueError(
                f"Operator-level mode expects data.demo_num <= n_records-1. "
                f"Got demo_num={self.demo_num}, but operator eqn_id={op.eqn_id} yields n_records={n_records}"
            )

        # Choose one record as quest; all others become demos.
        quest_pos = int(self._rng.integers(0, n_records))
        quest_record_global_idx = record_indices[quest_pos]
        demo_record_global_indices_all = [rid for j, rid in enumerate(record_indices) if j != quest_pos]
        if self.demo_num < len(demo_record_global_indices_all):
            picked = self._rng.choice(demo_record_global_indices_all, size=self.demo_num, replace=False).tolist()
            demo_record_global_indices = sorted(int(x) for x in picked)
        else:
            demo_record_global_indices = demo_record_global_indices_all

        demo_cond_k = []
        demo_cond_v = []
        demo_qoi_k = []
        demo_qoi_v = []
        demo_sids = []
        quest_sid = None
        param_ref = None
        data_time_stride_ref = None
        equation_ref = None
        x_points = None

        quest_cond_k = quest_cond_v = quest_qoi_k = quest_qoi_v = None

        # Process all selected records, sampling one pair from each.
        for rid in demo_record_global_indices + [quest_record_global_idx]:
            rec = self.records[rid]
            g = self._open_group(rec)
            equation = g["equation"][()].decode("utf-8")
            meta = parse_equation_metadata(equation)
            if self.forward_only and meta["direction"] != "fwd":
                raise RuntimeError(f"forward_only dataset received non-forward record: {equation}")

            param = np.asarray(g["param"][()], dtype=np.float32)
            cond_k = np.asarray(g["cond_k"][()], dtype=np.float32)
            cond_v = np.asarray(g["cond_v"][()], dtype=np.float32)
            qoi_k = np.asarray(g["qoi_k"][()], dtype=np.float32)
            qoi_v = np.asarray(g["qoi_v"][()], dtype=np.float32)

            n_pairs = cond_k.shape[0]
            pair_idx = int(self._rng.integers(0, n_pairs))

            if param_ref is None:
                param_ref = param
                data_time_stride_ref = int(meta["data_time_stride"])
                equation_ref = equation
                x_points = int(cond_k.shape[1])
            else:
                if not np.allclose(param_ref, param):
                    raise RuntimeError(f"Mixed params found inside one eqn_id group={op.eqn_id}")
                if int(meta["data_time_stride"]) != int(data_time_stride_ref):
                    raise RuntimeError(f"Mixed strides found inside one eqn_id group={op.eqn_id}")

            if rid == quest_record_global_idx:
                quest_sid = rec.sid
                quest_cond_k = cond_k[pair_idx : pair_idx + 1]
                quest_cond_v = cond_v[pair_idx : pair_idx + 1]
                quest_qoi_k = qoi_k[pair_idx : pair_idx + 1]
                quest_qoi_v = qoi_v[pair_idx : pair_idx + 1]
            else:
                demo_sids.append(rec.sid)
                demo_cond_k.append(cond_k[pair_idx])
                demo_cond_v.append(cond_v[pair_idx])
                demo_qoi_k.append(qoi_k[pair_idx])
                demo_qoi_v.append(qoi_v[pair_idx])

        assert param_ref is not None and data_time_stride_ref is not None and equation_ref is not None
        assert x_points is not None
        assert quest_cond_k is not None and quest_cond_v is not None and quest_qoi_k is not None and quest_qoi_v is not None

        if len(demo_cond_k) > 0:
            demo_cond_k_arr = np.stack(demo_cond_k, axis=0).astype(np.float32)
            demo_cond_v_arr = np.stack(demo_cond_v, axis=0).astype(np.float32)
            demo_qoi_k_arr = np.stack(demo_qoi_k, axis=0).astype(np.float32)
            demo_qoi_v_arr = np.stack(demo_qoi_v, axis=0).astype(np.float32)
        else:
            assert x_points is not None
            demo_cond_k_arr = np.zeros((0, x_points, 1), dtype=np.float32)
            demo_cond_v_arr = np.zeros((0, x_points, 1), dtype=np.float32)
            demo_qoi_k_arr = np.zeros((0, x_points, 1), dtype=np.float32)
            demo_qoi_v_arr = np.zeros((0, x_points, 1), dtype=np.float32)

        episode = {
            "demo_cond_k": demo_cond_k_arr,
            "demo_cond_v": demo_cond_v_arr,
            "demo_qoi_k": demo_qoi_k_arr,
            "demo_qoi_v": demo_qoi_v_arr,
            "quest_cond_k": np.asarray(quest_cond_k, dtype=np.float32),
            "quest_cond_v": np.asarray(quest_cond_v, dtype=np.float32),
            "quest_qoi_k": np.asarray(quest_qoi_k, dtype=np.float32),
            "quest_qoi_v": np.asarray(quest_qoi_v, dtype=np.float32),
            "x_points": x_points,
            "metadata": {
                "equation": equation_ref,
                "param": param_ref,
                "eqn_id": op.eqn_id,
                "sid": int(quest_sid if quest_sid is not None else -1),
                "direction": "fwd",
                "data_time_stride": data_time_stride_ref,
                "source_name": self.source_name,
                "source_id": self.source_id,
                "demo_num": self.demo_num,
                "sample_demo_num": self.sample_demo_num,
                "instance_level": "operator",
                "demo_sids": np.asarray(demo_sids, dtype=np.int64),
                "quest_sid": int(quest_sid if quest_sid is not None else -1),
                "n_records_in_operator": n_records,
                "n_available_demos": max_available_demos,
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
