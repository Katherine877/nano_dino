from __future__ import annotations

from typing import Any

from torch.utils.data import DataLoader

from icondino.data.collate import IconBatchCollator
from icondino.data.datasets.icon_prompts import IconOperatorPromptDataset, IconPromptDataset
from icondino.data.samplers import OperatorGroupedBatchSampler
from icondino.models.meta_arch import IconMetaArch


def _build_dataset(split: str, cfg: Any):
    instance_level = str(cfg.data.get("instance_level", "record"))
    if instance_level == "record":
        return IconPromptDataset(split=split, cfg=cfg.data, patch_cfg=cfg.patch, views_cfg=cfg.views)
    if instance_level in {"operator", "operator_image"}:
        return IconOperatorPromptDataset(split=split, cfg=cfg.data, patch_cfg=cfg.patch, views_cfg=cfg.views)
    raise ValueError(f"Unsupported data.instance_level={instance_level}")


def build_dataloaders(cfg: Any):
    train_ds = _build_dataset(split="train", cfg=cfg)
    valid_ds = _build_dataset(split="valid", cfg=cfg)
    collator = IconBatchCollator(cfg.loss)

    group_sampling_cfg = cfg.data.get("operator_group_sampling", {})
    grouped_sampling_enabled = bool(group_sampling_cfg.get("enabled", False))
    if str(cfg.data.get("instance_level", "record")) in {"operator", "operator_image"}:
        # Dataset items are already operator-grouped; additional grouped sampling is redundant.
        grouped_sampling_enabled = False
    if grouped_sampling_enabled:
        batch_sampler = OperatorGroupedBatchSampler(
            batch_size=int(cfg.data.batch_size),
            dataset_len=len(train_ds),
            group_keys_by_index=train_ds.get_group_keys_by_index(str(group_sampling_cfg.get("group_by", "eqn_id"))),
            drop_last=True,
            shuffle=bool(group_sampling_cfg.get("shuffle", True)),
            records_per_operator=int(group_sampling_cfg.get("records_per_operator", 2)),
            seed=int(cfg.train.seed),
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=int(cfg.data.num_workers),
            pin_memory=bool(cfg.data.get("pin_memory", False)),
            collate_fn=collator,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=int(cfg.data.batch_size),
            shuffle=True,
            drop_last=True,
            num_workers=int(cfg.data.num_workers),
            pin_memory=bool(cfg.data.get("pin_memory", False)),
            collate_fn=collator,
        )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=int(cfg.data.valid_batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(cfg.data.num_workers),
        pin_memory=bool(cfg.data.get("pin_memory", False)),
        collate_fn=collator,
    )
    return train_loader, valid_loader


def build_model(cfg: Any):
    return IconMetaArch(cfg)


def build_optimizer(model, cfg: Any):
    import torch

    params = model.get_params_groups()
    return torch.optim.AdamW(
        params,
        lr=float(cfg.optim.lr),
        betas=(float(cfg.optim.beta1), float(cfg.optim.beta2)),
        weight_decay=float(cfg.optim.weight_decay),
    )
