from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class ForwardOutputs:
    patch_tokens: torch.Tensor
    episode_repr: torch.Tensor
    operator_repr: torch.Tensor
    episode_logits: torch.Tensor
    operator_logits: torch.Tensor
    patch_logits: torch.Tensor
    quest_patch_pred: torch.Tensor


class IconModel(nn.Module):
    """Transformer over typed x-window patches for ICON+DINO-style training."""

    def __init__(
        self,
        model_cfg: dict[str, Any],
        patch_cfg: dict[str, Any],
        data_cfg: dict[str, Any],
    ):
        super().__init__()
        self.hierarchy_mode = str(model_cfg.get("hierarchy_mode", "shared_token_dual_heads"))
        self.d_model = int(model_cfg.get("d_model", 256))
        self.window_size = int(patch_cfg["window_size"])
        self.coord_dim = int(model_cfg.get("coord_dim", 1))
        self.value_dim = int(model_cfg.get("value_dim", 1))
        self.max_patch_positions = int(model_cfg.get("max_patch_positions", 256))
        self.use_stride_embedding = bool(model_cfg.get("use_stride_embedding", True))

        # Per-point patch features: [x, u, observed_mask, valid_mask]
        self.point_feature_dim = self.coord_dim + self.value_dim + 2
        patch_feature_dim = self.window_size * self.point_feature_dim

        self.patch_proj = nn.Linear(patch_feature_dim, self.d_model)
        self.role_emb = nn.Embedding(int(model_cfg.get("role_vocab_size", 8)), self.d_model)
        slot_vocab_size = int(data_cfg.get("demo_num", 5)) + 4
        self.slot_emb = nn.Embedding(max(slot_vocab_size, 8), self.d_model)
        self.x_patch_emb = nn.Embedding(self.max_patch_positions, self.d_model)

        if self.use_stride_embedding:
            self.stride_mlp = nn.Sequential(
                nn.Linear(1, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
        else:
            self.stride_mlp = None

        self.hierarchy_mode = str(model_cfg.get("hierarchy_mode", "shared_token_dual_heads"))
        if self.hierarchy_mode not in {"shared_token_dual_heads", "dual_tokens"}:
            raise ValueError(f"Unsupported hierarchy_mode={self.hierarchy_mode}")

        if self.hierarchy_mode == "shared_token_dual_heads":
            self.cls_shared = nn.Parameter(torch.zeros(1, 1, self.d_model))
            self.cls_episode = None
            self.cls_operator = None
            n_cls = 1
        else:
            self.cls_shared = None
            self.cls_episode = nn.Parameter(torch.zeros(1, 1, self.d_model))
            self.cls_operator = nn.Parameter(torch.zeros(1, 1, self.d_model))
            n_cls = 2
        self.n_cls_tokens = n_cls

        n_heads = int(model_cfg.get("n_heads", 8))
        n_layers = int(model_cfg.get("n_layers", 6))
        ff_mult = int(model_cfg.get("ff_mult", 4))
        dropout = float(model_cfg.get("dropout", 0.0))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=self.d_model * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(self.d_model)

        head_cfg = model_cfg.get("heads", {})
        proj_hidden = int(head_cfg.get("proj_hidden_dim", self.d_model * 2))
        self.episode_head = MLPHead(self.d_model, proj_hidden, int(head_cfg.get("episode_prototypes", 1024)))
        self.operator_head = MLPHead(self.d_model, proj_hidden, int(head_cfg.get("operator_prototypes", 1024)))
        self.patch_head = MLPHead(self.d_model, proj_hidden, int(head_cfg.get("patch_prototypes", 1024)))
        self.quest_head = MLPHead(self.d_model, proj_hidden, self.window_size * self.value_dim)

        self._init_parameters()

    def _init_parameters(self) -> None:
        for cls_name in ["cls_shared", "cls_episode", "cls_operator"]:
            param = getattr(self, cls_name)
            if param is not None:
                nn.init.normal_(param, std=0.02)

    def forward_views(self, view_batch: dict[str, torch.Tensor], stride_values: torch.Tensor) -> ForwardOutputs:
        # view_batch tensors expected shape [B, V, N, ...]
        coords = view_batch["coords"]
        values = view_batch["values"]
        value_obs_mask = view_batch["value_obs_mask"]
        point_valid_mask = view_batch["point_valid_mask"]
        role_ids = view_batch["role_ids"]
        slot_ids = view_batch["slot_ids"]
        x_patch_ids = view_batch["x_patch_ids"]

        if coords.ndim != 5:
            raise ValueError(f"Expected coords [B,V,N,W,C], got {tuple(coords.shape)}")
        bsz, n_views, n_tokens, window, _ = coords.shape
        if window != self.window_size:
            raise ValueError(f"window mismatch: cfg={self.window_size}, batch={window}")

        point_feat = torch.cat(
            [
                coords,
                values,
                value_obs_mask.unsqueeze(-1).float(),
                point_valid_mask.unsqueeze(-1).float(),
            ],
            dim=-1,
        )
        patch_feat = point_feat.reshape(bsz, n_views, n_tokens, -1)
        x = self.patch_proj(patch_feat)
        x = x + self.role_emb(role_ids) + self.slot_emb(slot_ids)
        x = x + self.x_patch_emb(x_patch_ids.clamp(max=self.max_patch_positions - 1))

        if self.use_stride_embedding and self.stride_mlp is not None:
            # stride_values: [B]
            stride_emb = self.stride_mlp(stride_values[:, None].float())  # [B, D]
            x = x + stride_emb[:, None, None, :]

        x = x.reshape(bsz * n_views, n_tokens, self.d_model)

        if self.hierarchy_mode == "shared_token_dual_heads":
            cls_tokens = self.cls_shared.expand(bsz * n_views, -1, -1)
        else:
            cls_tokens = torch.cat(
                [
                    self.cls_episode.expand(bsz * n_views, -1, -1),
                    self.cls_operator.expand(bsz * n_views, -1, -1),
                ],
                dim=1,
            )

        x = torch.cat([cls_tokens, x], dim=1)
        x = self.transformer(x)
        x = self.final_norm(x)

        if self.hierarchy_mode == "shared_token_dual_heads":
            cls_shared = x[:, 0]
            episode_repr = cls_shared
            operator_repr = cls_shared
            patch_tokens = x[:, 1:]
        else:
            episode_repr = x[:, 0]
            operator_repr = x[:, 1]
            patch_tokens = x[:, 2:]

        episode_logits = self.episode_head(episode_repr)
        operator_logits = self.operator_head(operator_repr)
        patch_logits = self.patch_head(patch_tokens)
        quest_patch_pred = self.quest_head(patch_tokens).view(bsz * n_views, n_tokens, self.window_size, self.value_dim)

        return ForwardOutputs(
            patch_tokens=patch_tokens.view(bsz, n_views, n_tokens, self.d_model),
            episode_repr=episode_repr.view(bsz, n_views, self.d_model),
            operator_repr=operator_repr.view(bsz, n_views, self.d_model),
            episode_logits=episode_logits.view(bsz, n_views, -1),
            operator_logits=operator_logits.view(bsz, n_views, -1),
            patch_logits=patch_logits.view(bsz, n_views, n_tokens, -1),
            quest_patch_pred=quest_patch_pred.view(bsz, n_views, n_tokens, self.window_size, self.value_dim),
        )
