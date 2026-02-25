from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from icondino.losses.dino_ibot import (
    cross_entropy_from_probs,
    student_log_probs,
    teacher_probs_with_center,
    teacher_probs_with_sinkhorn,
    update_center_ema,
)
from .icon.icon_model import IconModel


def _autocast_disabled_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=False)
    # For CPU / other backends this returns a no-op-style disabled autocast context.
    return torch.autocast(device_type=device.type, enabled=False)


@dataclass
class LossWeights:
    episode_dino: float
    operator_dino: float
    patch_ibot: float
    icon_sup: float


class IconMetaArch(nn.Module):
    """Teacher-student meta-architecture for ICON+DINO/iBOT style training."""

    def __init__(self, cfg: Any):
        super().__init__()
        model_cfg = to_plain_dict(cfg.model)
        patch_cfg = to_plain_dict(cfg.patch)
        data_cfg = to_plain_dict(cfg.data)
        self.loss_cfg = to_plain_dict(cfg.loss)

        self.student = IconModel(model_cfg=model_cfg, patch_cfg=patch_cfg, data_cfg=data_cfg)
        self.teacher = IconModel(model_cfg=model_cfg, patch_cfg=patch_cfg, data_cfg=data_cfg)
        self.teacher.load_state_dict(self.student.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        self.loss_weights = LossWeights(
            episode_dino=float(self.loss_cfg.get("episode_dino_weight", 1.0)),
            operator_dino=float(self.loss_cfg.get("operator_dino_weight", 0.0)),
            patch_ibot=float(self.loss_cfg.get("patch_ibot_weight", 1.0)),
            icon_sup=float(self.loss_cfg.get("icon_sup_weight", 1.0)),
        )
        self.use_icon_supervised = bool(self.loss_cfg.get("use_icon_supervised", True))
        self.teacher_temp = float(self.loss_cfg.get("teacher_temp", 0.04))
        self.student_temp = float(self.loss_cfg.get("student_temp", 0.1))
        self.center_momentum = float(self.loss_cfg.get("center_momentum", 0.9))
        self.teacher_target_mode = str(self.loss_cfg.get("teacher_target_mode", "centering"))
        if self.teacher_target_mode not in {"centering", "sinkhorn_knopp"}:
            raise ValueError(
                f"Unsupported loss.teacher_target_mode={self.teacher_target_mode}; "
                "expected one of {'centering', 'sinkhorn_knopp'}"
            )
        self.sinkhorn_iterations = int(self.loss_cfg.get("sinkhorn_iterations", 3))

        self.register_buffer("episode_center", torch.zeros(int(model_cfg["heads"]["episode_prototypes"])))
        self.register_buffer("operator_center", torch.zeros(int(model_cfg["heads"]["operator_prototypes"])))
        self.register_buffer("patch_center", torch.zeros(int(model_cfg["heads"]["patch_prototypes"])))

    def get_params_groups(self):
        return [{"params": [p for p in self.student.parameters() if p.requires_grad]}]

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        for t_param, s_param in zip(self.teacher.parameters(), self.student.parameters()):
            t_param.mul_(momentum).add_(s_param, alpha=1.0 - momentum)

    def forward_backward(self, batch: dict[str, Any], teacher_temp: float | None = None) -> dict[str, float]:
        total_loss, losses = self.compute_losses(batch, teacher_temp=teacher_temp)
        total_loss.backward()
        metrics = {k: float(v.detach().cpu().item()) for k, v in losses.items()}
        metrics["total_loss"] = float(total_loss.detach().cpu().item())
        return metrics

    def compute_losses(self, batch: dict[str, Any], teacher_temp: float | None = None, return_aux: bool = False):
        t_temp = float(self.teacher_temp if teacher_temp is None else teacher_temp)
        stride_vals = batch["metadata"]["data_time_stride"]

        with torch.no_grad():
            teacher_out = self.teacher.forward_views(batch["teacher_global"], stride_values=stride_vals)
        student_global_out = self.student.forward_views(batch["student_global"], stride_values=stride_vals)
        student_local_out = self.student.forward_views(batch["student_local"], stride_values=stride_vals)

        losses: dict[str, torch.Tensor] = {}
        total = torch.zeros((), device=stride_vals.device)

        episode_dino = self._dino_cls_loss(
            teacher_logits=teacher_out.episode_logits,
            student_global_logits=student_global_out.episode_logits,
            student_local_logits=student_local_out.episode_logits,
            center=self.episode_center,
            teacher_temp=t_temp,
            student_temp=self.student_temp,
        )
        losses["episode_dino_loss"] = episode_dino
        total = total + self.loss_weights.episode_dino * episode_dino

        if self.loss_weights.operator_dino > 0:
            operator_dino = self._operator_group_dino_loss(
                teacher_logits=teacher_out.operator_logits,
                student_global_logits=student_global_out.operator_logits,
                student_local_logits=student_local_out.operator_logits,
                center=self.operator_center,
                teacher_temp=t_temp,
                student_temp=self.student_temp,
                group_keys=batch["metadata"]["group_key_eqn"],
            )
        else:
            operator_dino = torch.zeros((), device=total.device)
        losses["operator_dino_loss"] = operator_dino
        total = total + self.loss_weights.operator_dino * operator_dino

        patch_ibot = self._ibot_patch_loss(
            teacher_patch_logits=teacher_out.patch_logits,
            student_patch_logits=student_global_out.patch_logits,
            ibot_mask=batch["ibot_mask_global"],
            center=self.patch_center,
            teacher_temp=t_temp,
            student_temp=self.student_temp,
        )
        losses["patch_ibot_loss"] = patch_ibot
        total = total + self.loss_weights.patch_ibot * patch_ibot

        aux: dict[str, torch.Tensor] = {}
        if self.use_icon_supervised and self.loss_weights.icon_sup > 0:
            icon_sup, icon_sup_per_sample = self._icon_supervised_loss(
                student_global_out.quest_patch_pred,
                batch["student_global"],
                return_per_sample=True,
            )
            aux["icon_sup_loss_per_sample"] = icon_sup_per_sample
        else:
            icon_sup = torch.zeros((), device=total.device)
        losses["icon_sup_loss"] = icon_sup
        total = total + self.loss_weights.icon_sup * icon_sup

        if self.teacher_target_mode == "centering":
            with torch.no_grad():
                # Center updates are numerically sensitive; keep them in FP32 under AMP.
                with _autocast_disabled_ctx(teacher_out.episode_logits.device):
                    update_center_ema(self.episode_center, teacher_out.episode_logits, self.center_momentum)
                    if self.loss_weights.operator_dino > 0:
                        update_center_ema(self.operator_center, teacher_out.operator_logits, self.center_momentum)
                    eligible_mask = batch["teacher_global"]["eligible_mask"]
                    if torch.any(eligible_mask):
                        update_center_ema(self.patch_center, teacher_out.patch_logits[eligible_mask], self.center_momentum)

        if return_aux:
            return total, losses, aux
        return total, losses

    def _teacher_probs(self, teacher_logits: torch.Tensor, center: torch.Tensor, teacher_temp: float) -> torch.Tensor:
        # Teacher-target formation (softmax / Sinkhorn) is kept in FP32 under AMP.
        with _autocast_disabled_ctx(teacher_logits.device):
            if self.teacher_target_mode == "centering":
                center_shape = (1,) * (teacher_logits.ndim - 1) + (-1,)
                return teacher_probs_with_center(teacher_logits, center.view(*center_shape), teacher_temp)
            return teacher_probs_with_sinkhorn(
                teacher_logits,
                teacher_temp=teacher_temp,
                n_iterations=self.sinkhorn_iterations,
            )

    def _dino_cls_loss(
        self,
        teacher_logits: torch.Tensor,
        student_global_logits: torch.Tensor,
        student_local_logits: torch.Tensor,
        center: torch.Tensor,
        teacher_temp: float,
        student_temp: float,
    ) -> torch.Tensor:
        # teacher/global: [B, G, P], student_global: [B, G, P], student_local: [B, L, P]
        teacher_probs = self._teacher_probs(teacher_logits, center, teacher_temp)
        student_global_logp = student_log_probs(student_global_logits, student_temp)
        student_local_logp = student_log_probs(student_local_logits, student_temp)

        losses = []
        n_global = teacher_logits.shape[1]
        for t_idx in range(n_global):
            for s_idx in range(n_global):
                if s_idx == t_idx:
                    continue
                ce = cross_entropy_from_probs(teacher_probs[:, t_idx], student_global_logp[:, s_idx]).mean()
                losses.append(ce)
            if student_local_logp.shape[1] > 0:
                ce_local = cross_entropy_from_probs(
                    teacher_probs[:, t_idx][:, None, :].expand(-1, student_local_logp.shape[1], -1),
                    student_local_logp,
                ).mean()
                losses.append(ce_local)
        if not losses:
            return torch.zeros((), device=teacher_logits.device)
        return torch.stack(losses).mean()

    def _operator_group_dino_loss(
        self,
        teacher_logits: torch.Tensor,
        student_global_logits: torch.Tensor,
        student_local_logits: torch.Tensor,
        center: torch.Tensor,
        teacher_temp: float,
        student_temp: float,
        group_keys: list[str],
    ) -> torch.Tensor:
        """DINO-style operator loss across different records of the same operator.

        Positives are records in the same batch sharing the same operator key (currently `eqn_id`).
        Teacher always uses global views; student uses global+local views of other records in the same group.
        """
        teacher_probs = self._teacher_probs(teacher_logits, center, teacher_temp)
        student_global_logp = student_log_probs(student_global_logits, student_temp)
        student_local_logp = student_log_probs(student_local_logits, student_temp)

        losses = []
        bsz = len(group_keys)
        for i in range(bsz):
            positives = [j for j in range(bsz) if j != i and group_keys[j] == group_keys[i]]
            if not positives:
                continue
            for t_idx in range(teacher_probs.shape[1]):
                tprob = teacher_probs[i, t_idx]  # [P]
                for j in positives:
                    # Global views of positive same-operator records.
                    t_expand_global = tprob.unsqueeze(0).expand(student_global_logp.shape[1], -1)
                    ce_g = cross_entropy_from_probs(t_expand_global, student_global_logp[j]).mean()
                    losses.append(ce_g)
                    # Local views of positive same-operator records.
                    if student_local_logp.shape[1] > 0:
                        t_expand_local = tprob.unsqueeze(0).expand(student_local_logp.shape[1], -1)
                        ce_l = cross_entropy_from_probs(t_expand_local, student_local_logp[j]).mean()
                        losses.append(ce_l)

        if not losses:
            return torch.zeros((), device=teacher_logits.device)
        return torch.stack(losses).mean()

    def _ibot_patch_loss(
        self,
        teacher_patch_logits: torch.Tensor,
        student_patch_logits: torch.Tensor,
        ibot_mask: torch.Tensor,
        center: torch.Tensor,
        teacher_temp: float,
        student_temp: float,
    ) -> torch.Tensor:
        # [B, G, N, P]
        if not torch.any(ibot_mask):
            return torch.zeros((), device=teacher_patch_logits.device)
        teacher_probs = self._teacher_probs(teacher_patch_logits, center, teacher_temp)
        student_logp = student_log_probs(student_patch_logits, student_temp)
        ce = cross_entropy_from_probs(teacher_probs[ibot_mask], student_logp[ibot_mask])
        return ce.mean()

    def _icon_supervised_loss(
        self,
        quest_patch_pred: torch.Tensor,
        student_global_batch: dict[str, torch.Tensor],
        return_per_sample: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Supervise on global view 0 (global views share same supervision layout/targets)
        pred = quest_patch_pred[:, 0]  # [B, N, W, 1]
        target = student_global_batch["target_values"][:, 0]
        supervise_mask = student_global_batch["supervise_mask"][:, 0]  # [B, N]
        point_valid_mask = student_global_batch["point_valid_mask"][:, 0]  # [B, N, W]
        mask = supervise_mask.unsqueeze(-1).unsqueeze(-1) & point_valid_mask.unsqueeze(-1)
        if not torch.any(mask):
            zero = torch.zeros((), device=pred.device)
            if return_per_sample:
                return zero, torch.zeros((pred.shape[0],), device=pred.device)
            return zero
        diff2 = (pred - target) ** 2
        mask_f = mask.float()
        per_sample_num = (diff2 * mask_f).sum(dim=(1, 2, 3))
        per_sample_den = mask_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
        per_sample = per_sample_num / per_sample_den
        total_loss = per_sample_num.sum() / mask_f.sum()
        if return_per_sample:
            return total_loss, per_sample
        return total_loss


def to_plain_dict(cfg_obj: Any) -> dict[str, Any]:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg_obj):
            return OmegaConf.to_container(cfg_obj, resolve=True)  # type: ignore[return-value]
    except Exception:
        pass
    return dict(cfg_obj)
