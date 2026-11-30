"""Retro-training QAT pipeline: restores accuracy and calibrates zero-computation routing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.config import Q1MoEConfig
from q1moe.device import is_xla_device, optimizer_step
from q1moe.losses.moe_losses import (
    compute_sparse_kd_loss,
    compute_tc_moe_load_balance_loss,
    compute_tc_moe_reward_loss,
)
from q1moe.models.tc_router import HeteroTernaryRouter, Q1MoESparseBlock
from q1moe.models.zero_experts import ConstantExpert
from q1moe.pipelines.teacher_cache import TeacherDistillationCache
from q1moe.quant.ternary_g128 import TernaryG128Linear


@dataclass
class RetroTrainMetrics:
    """Metrics produced by a RetroTrainer execution."""

    initial_loss: float
    final_loss: float
    ce_loss: float
    kd_loss: float
    aux_loss: float
    rwd_loss: float
    mean_skip_ratio: float
    effective_active_experts: float
    steps_completed: int
    step_losses: List[float] = field(default_factory=list)


class RetroTrainer:
    """Trains Ternary g128 scales/STE weights, TC-MoE routers, gating residuals, and ConstantExperts."""

    def __init__(self, model: nn.Module, cfg: Q1MoEConfig) -> None:
        self.model = model
        self.cfg = cfg

    def _collect_moe_blocks(self) -> List[Q1MoESparseBlock]:
        return [m for m in self.model.modules() if isinstance(m, Q1MoESparseBlock)]

    def _configure_trainable_params(
        self,
        mode: str,
        active_scale_layers: Optional[Set[int]] = None,
    ) -> List[Dict[str, object]]:
        for p in self.model.parameters():
            p.requires_grad_(False)

        router_params: List[nn.Parameter] = []
        scale_params: List[nn.Parameter] = []
        ste_params: List[nn.Parameter] = []

        for mod in self.model.modules():
            if isinstance(mod, (HeteroTernaryRouter, ConstantExpert)):
                for p in mod.parameters():
                    p.requires_grad_(True)
                    router_params.append(p)

        for block in self._collect_moe_blocks():
            layer_ok = active_scale_layers is None or block.layer_idx in active_scale_layers
            if not layer_ok:
                continue
            for mod in block.modules():
                if isinstance(mod, TernaryG128Linear):
                    mod.scales.requires_grad_(True)
                    scale_params.append(mod.scales)
                    if mode == "full_ste":
                        mod.enable_ste_mode()
                        if mod.latent_weight is not None:
                            mod.latent_weight.requires_grad_(True)
                            ste_params.append(mod.latent_weight)

        param_groups: List[Dict[str, object]] = []
        if router_params:
            param_groups.append({"params": router_params, "lr": self.cfg.retro_train.lr_router})
        if scale_params:
            param_groups.append({"params": scale_params, "lr": self.cfg.retro_train.lr_scales})
        if ste_params:
            param_groups.append({"params": ste_params, "lr": self.cfg.retro_train.lr_ste})
        return param_groups

    def _cleanup_ste(self) -> None:
        for mod in self.model.modules():
            if isinstance(mod, TernaryG128Linear) and mod.ste_mode:
                mod.disable_ste_mode_and_repack()

    def train(
        self,
        cache: TeacherDistillationCache,
        steps: Optional[int] = None,
        per_layer_target_skip: Optional[Union[float, List[float]]] = None,
        active_scale_layers: Optional[Set[int]] = None,
        verbose: bool = True,
    ) -> RetroTrainMetrics:
        """Run QAT + distillation retro-training over cached teacher log-probabilities."""
        rt_cfg = self.cfg.retro_train
        total_steps = int(steps if steps is not None else rt_cfg.steps_per_cycle)
        target_skip = (
            per_layer_target_skip
            if per_layer_target_skip is not None
            else self.cfg.tc_moe.target_skip_ratio
        )

        device = next(self.model.parameters()).device
        if (
            rt_cfg.gradient_checkpointing
            and not is_xla_device(device)
            and hasattr(self.model, "gradient_checkpointing_enable")
        ):
            self.model.gradient_checkpointing_enable()

        param_groups = self._configure_trainable_params(rt_cfg.mode, active_scale_layers)
        if not param_groups:
            raise RuntimeError("No trainable parameters found in RetroTrainer.")

        optimizer = torch.optim.AdamW(param_groups, weight_decay=rt_cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
        blocks = self._collect_moe_blocks()
        num_ffn = blocks[0].gate.num_ffn_experts if blocks else 1
        tc_enabled = blocks[0].gate.tc_enabled if blocks else self.cfg.tc_moe.enabled

        self.model.train()
        step_losses: List[float] = []
        last_ce = 0.0
        last_kd = 0.0
        last_aux = 0.0
        last_rwd = 0.0

        batch_iter = cache.iter_masked_batches(rt_cfg.batch_size, shuffle=True)
        for _step in range(total_steps):
            try:
                ids, mask, t_vals, t_idx = next(batch_iter)
            except StopIteration:
                batch_iter = cache.iter_masked_batches(rt_cfg.batch_size, shuffle=True)
                ids, mask, t_vals, t_idx = next(batch_iter)

            ids = ids.to(device)
            mask = mask.to(device)
            t_vals = t_vals.to(device)
            t_idx = t_idx.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits = out.logits  # [B, T, V]

            if ids.shape[1] > 1:
                shift_logits = logits[:, :-1, :].float()
                shift_mask = mask[:, 1:].bool()
                shift_labels = torch.where(
                    shift_mask,
                    ids[:, 1:].long(),
                    torch.full_like(ids[:, 1:].long(), -100),
                )
                ce_loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                )
            else:
                ce_loss = logits.float().sum() * 0.0

            kd_loss = compute_sparse_kd_loss(
                logits,
                t_vals,
                t_idx,
                temperature=rt_cfg.kd_temperature,
                attention_mask=mask,
            )

            tracker = getattr(self.model, "q1moe_tracker", None)
            router_outputs = tracker.router_outputs if tracker is not None else [
                b.last_router_output for b in blocks if b.last_router_output is not None
            ]

            aux_loss = compute_tc_moe_load_balance_loss(
                router_outputs,
                num_ffn_experts=num_ffn,
                tc_enabled=tc_enabled,
            )
            rwd_loss = compute_tc_moe_reward_loss(router_outputs, target_skip)

            total_loss = (
                rt_cfg.ce_weight * ce_loss
                + rt_cfg.kd_weight * kd_loss
                + self.cfg.tc_moe.aux_loss_alpha * aux_loss
                + self.cfg.tc_moe.reward_loss_alpha * rwd_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]], max_norm=1.0
            )
            optimizer_step(optimizer, device)
            scheduler.step()

            loss_val = float(total_loss.item())
            step_losses.append(loss_val)
            last_ce = float(ce_loss.item())
            last_kd = float(kd_loss.item())
            last_aux = float(aux_loss.item())
            last_rwd = float(rwd_loss.item())
            if verbose and total_steps >= 5:
                step_num = _step + 1
                if step_num == 1 or step_num == total_steps or (step_num % 5 == 0):
                    step_skip = (
                        float(tracker.summary().get("mean_zero_ratio", 0.0))
                        if tracker is not None
                        else 0.0
                    )
                    print(
                        f"[q1moe]   retro-train step {step_num}/{total_steps} | "
                        f"loss={loss_val:.4f} (ce={last_ce:.4f}, kd={last_kd:.4f}, skip={step_skip * 100:.1f}%)",
                        flush=True,
                    )

        if rt_cfg.mode == "full_ste":
            self._cleanup_ste()

        tracker = getattr(self.model, "q1moe_tracker", None)
        summary = tracker.summary() if tracker is not None else {}
        return RetroTrainMetrics(
            initial_loss=step_losses[0] if step_losses else 0.0,
            final_loss=step_losses[-1] if step_losses else 0.0,
            ce_loss=last_ce,
            kd_loss=last_kd,
            aux_loss=last_aux,
            rwd_loss=last_rwd,
            mean_skip_ratio=float(summary.get("mean_zero_ratio", 0.0)),
            effective_active_experts=float(summary.get("mean_effective_active_experts", 0.0)),
            steps_completed=total_steps,
            step_losses=step_losses,
        )
