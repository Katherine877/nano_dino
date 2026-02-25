from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class RegressionMLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DINOProjectionHead(nn.Module):
    """DINO-style head: n-layer MLP -> L2 normalize -> linear prototypes."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        bottleneck_dim: int,
        out_dim: int,
        n_layers: int = 3,
        l2_norm: bool = True,
        linear_bias: bool = False,
    ):
        super().__init__()
        n_layers = max(1, int(n_layers))
        self.l2_norm = bool(l2_norm)

        if n_layers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
            for _ in range(n_layers - 2):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)

        self.prototypes = nn.Linear(bottleneck_dim, out_dim, bias=bool(linear_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        if self.l2_norm:
            x = F.normalize(x, p=2, dim=-1)
        return self.prototypes(x)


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
        ssl_head_type = str(head_cfg.get("ssl_head_type", "dino_mlp_l2_linear"))
        ssl_head_nlayers = int(head_cfg.get("ssl_head_nlayers", 3))
        ssl_head_hidden_dim = int(head_cfg.get("ssl_head_hidden_dim", proj_hidden))
        ssl_head_bottleneck_dim = int(head_cfg.get("ssl_head_bottleneck_dim", self.d_model))
        ssl_head_l2_norm = bool(head_cfg.get("ssl_head_l2_norm", True))
        ssl_head_linear_bias = bool(head_cfg.get("ssl_head_linear_bias", False))

        def make_ssl_head(out_dim: int) -> nn.Module:
            if ssl_head_type == "legacy_mlp":
                return RegressionMLPHead(self.d_model, proj_hidden, out_dim)
            if ssl_head_type != "dino_mlp_l2_linear":
                raise ValueError(f"Unsupported ssl_head_type={ssl_head_type}")
            return DINOProjectionHead(
                in_dim=self.d_model,
                hidden_dim=ssl_head_hidden_dim,
                bottleneck_dim=ssl_head_bottleneck_dim,
                out_dim=out_dim,
                n_layers=ssl_head_nlayers,
                l2_norm=ssl_head_l2_norm,
                linear_bias=ssl_head_linear_bias,
            )

        self.episode_head = make_ssl_head(int(head_cfg.get("episode_prototypes", 1024)))
        self.operator_head = make_ssl_head(int(head_cfg.get("operator_prototypes", 1024)))
        self.patch_head = make_ssl_head(int(head_cfg.get("patch_prototypes", 1024)))
        self.quest_head = RegressionMLPHead(self.d_model, proj_hidden, self.window_size * self.value_dim)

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
