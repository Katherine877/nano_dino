from __future__ import annotations

from typing import Any

from icondino.data.datasets.icon_prompts import IconPromptDataset
from icondino.models.meta_arch import IconMetaArch


def build_datasets(data_cfg: dict[str, Any]):
    train_ds = IconPromptDataset(split="train", cfg=data_cfg)
    valid_ds = IconPromptDataset(split="valid", cfg=data_cfg)
    return train_ds, valid_ds


def build_model(model_cfg: dict[str, Any], train_cfg: dict[str, Any]):
    return IconMetaArch(model_cfg=model_cfg, train_cfg=train_cfg)
