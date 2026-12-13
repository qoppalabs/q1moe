"""Retro-training QAT pipeline: restores accuracy and calibrates zero-computation routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from q1moe.config import Q1MoEConfig
from q1moe.device import is_xla_device, optimizer_step
from q1moe.losses.moe_losses import (
    compute_sparse_kd_loss,
    compute_tc_moe_load_balance_loss,
    compute_tc_moe_reward_loss,
    shifted_ce_sum,
)
from q1moe.models.tc_router import HeteroTernaryRouter, Q1MoESparseBlock
from q1moe.models.zero_experts import ConstantExpert
from q1moe.pipelines.teacher_cache import TeacherDistillationCache
from q1moe.pipelines.training_checkpoint import (
    TrainingCheckpoint,
    check_checkpoint_path,
    restore_rng_state,
    restore_training_model,
)
from q1moe.quant.ternary_g128 import TernaryG128Linear


@torch.no_grad()
def _repeat_kd_weights(logits, ids, mask, teacher_indices, multiplier):
    """Focus distillation on repeated continuations rejected by both teacher and training text."""
    if multiplier == 1.0 or ids.shape[1] < 2:
        return mask
    predicted = logits[:, :-1].argmax(-1)
    tokens = ids.masked_fill(~mask.bool(), -1)
    # At position i, compare (ids[i], predicted[i]) only to bigrams ending at or before i.
    history = torch.nn.functional.pad(tokens[:, :-1], (32, 0), value=-1).unfold(1, 33, 1)
    repeats = (
        (history[:, :, :-1] == tokens[:, :-1, None])
        & (history[:, :, 1:] == predicted.unsqueeze(-1))
    ).any(-1)
    mistakes = repeats & (predicted != teacher_indices[:, :-1, 0]) & (predicted != tokens[:, 1:])
    mistakes &= mask[:, :-1].bool() & mask[:, 1:].bool()
    weights = mask.float().clone()
    weights[:, :-1].masked_fill_(mistakes, multiplier)
    return weights


def _final_eos_loss(logits, ids, mask, eos_ids):
    """Return summed CE and count for the last reply terminator in complete chats."""
    # ChatML also puts EOS after the system and user turns. Only accept a final
    # EOS or one followed by the template's single trailing token (Qwen newline).
    positions = torch.arange(ids.shape[1], device=ids.device)
    valid = mask.bool()
    last = torch.where(valid, positions, -1).amax(1)
    end = valid & torch.isin(ids, eos_ids)
    index = torch.where(end, positions, -1).amax(1)
    prev = (index - 1).clamp_min(0)
    rows = torch.arange(len(ids), device=ids.device)
    keep = (index > 0) & (last - index <= 1) & valid[rows, prev]
    labels = ids[rows, index.clamp_min(0)].masked_fill(~keep, -100)
    loss = torch.nn.functional.cross_entropy(logits[rows, prev].float(), labels, reduction="sum")
    return loss, keep.sum()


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
    step_losses: list[float] = field(default_factory=list)


class RetroTrainer:
    """Trains Ternary g128 scales/STE weights, TC-MoE routers, gating residuals, and ConstantExperts."""

    def __init__(self, model: nn.Module, cfg: Q1MoEConfig) -> None:
        self.model = model
        self.cfg = cfg

    def _collect_moe_blocks(self) -> list[Q1MoESparseBlock]:
        return [m for m in self.model.modules() if isinstance(m, Q1MoESparseBlock)]

    def _configure_trainable_params(
        self,
        mode: str,
        active_scale_layers: set[int] | None = None,
        *,
        resume: bool = False,
    ) -> list[dict[str, Any]]:
        for p in self.model.parameters():
            p.requires_grad_(False)

        router_params: list[nn.Parameter] = []
        scale_params: list[nn.Parameter] = []
        ste_params: list[nn.Parameter] = []

        for mod in self.model.modules():
            if isinstance(mod, (HeteroTernaryRouter, ConstantExpert)):
                for name, p in mod.named_parameters():
                    if isinstance(mod, HeteroTernaryRouter) and name == "bias" and not self.cfg.retro_train.train_router_bias:
                        continue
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
                        if not resume:
                            mod.enable_ste_mode()
                        if mod.latent_weight is None:
                            raise RuntimeError("Full STE training requires latent weights.")
                        mod.latent_weight.requires_grad_(True)
                        ste_params.append(mod.latent_weight)

        param_groups: list[dict[str, Any]] = []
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
        steps: int | None = None,
        per_layer_target_skip: float | list[float] | None = None,
        active_scale_layers: set[int] | None = None,
        verbose: bool = True,
        *,
        checkpoint_path: str | Path | None = None,
        checkpoint_every: int = 50,
        resume: bool = False,
        lr_scale: float = 1.0,
    ) -> RetroTrainMetrics:
        """Train through `steps` total updates, or resume using the saved training settings."""
        path = check_checkpoint_path(checkpoint_path, resume)
        if path is not None and checkpoint_every < 1:
            raise ValueError("checkpoint_every must be positive.")
        device = next(self.model.parameters()).device
        checkpoint = TrainingCheckpoint(path, "retro-train", cache) if path is not None else None
        state = checkpoint.load(device) if resume and checkpoint is not None else None
        if state is not None:
            restore_training_model(state, self.model, self.cfg)
            steps = state["total_steps"]
            per_layer_target_skip = state["target_skip"]
            saved_layers = state["active_scale_layers"]
            active_scale_layers = None if saved_layers is None else set(saved_layers)

        rt_cfg = self.cfg.retro_train
        eos_ids = None
        if rt_cfg.final_eos_weight != 1.0:
            eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            if eos is None:
                eos = getattr(getattr(self.model, "config", None), "eos_token_id", None)
            if eos is not None:
                eos_ids = torch.as_tensor(eos, dtype=torch.long, device=device).flatten()
        total_steps = int(steps if steps is not None else rt_cfg.steps_per_cycle)
        target_skip = self.cfg.tc_moe.target_skip_ratio if per_layer_target_skip is None else per_layer_target_skip
        if total_steps < 0 or rt_cfg.batch_size < 1 or (total_steps > 0 and cache.num_sequences == 0):
            raise ValueError("Retro-training requires non-negative steps, a positive batch size, and a non-empty cache.")

        enable_checkpointing = getattr(self.model, "gradient_checkpointing_enable", None)
        if rt_cfg.gradient_checkpointing and not is_xla_device(device) and callable(enable_checkpointing):
            # Frozen embeddings produce non-grad inputs, which reentrant checkpointing requires.
            enable_checkpointing(gradient_checkpointing_kwargs={"use_reentrant": False})

        param_groups = self._configure_trainable_params(rt_cfg.mode, active_scale_layers, resume=state is not None)
        if not param_groups:
            raise RuntimeError("No trainable parameters found in RetroTrainer.")

        for group in param_groups:
            group["lr"] *= lr_scale
        optimizer = torch.optim.AdamW(param_groups, weight_decay=rt_cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
        blocks = self._collect_moe_blocks()
        num_ffn = blocks[0].gate.num_ffn_experts if blocks else 1
        tc_enabled = blocks[0].gate.tc_enabled if blocks else self.cfg.tc_moe.enabled

        self.model.train()
        tracker = getattr(self.model, "q1moe_tracker", None)
        step_losses: list[float] = []
        last_ce = last_kd = last_aux = last_rwd = 0.0
        summary = tracker.summary() if total_steps == 0 and tracker is not None else {}
        global_step = batch_offset = 0
        batch_order = torch.empty(0, dtype=torch.long, device="cpu")
        if state is not None:
            scheduler.load_state_dict(state["scheduler"])
            optimizer.load_state_dict(state["optimizer"])
            # AdamW can retain CPU tensors from the mmap, pinning a replaced file on disk.
            for param_state in optimizer.state.values():
                for key, value in param_state.items():
                    if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                        param_state[key] = value.clone()
            global_step = state["global_step"]
            batch_order, batch_offset = state["batch_order"].clone(), state["batch_offset"]
            step_losses = state["step_losses"]
            last_ce, last_kd, last_aux, last_rwd = state["last_losses"]
            summary = state["summary"]
            restore_rng_state(state["rng"], device)
            del state
            if verbose:
                print(f"[q1moe] Resuming retro-training at step {global_step}/{total_steps}.", flush=True)

        for step_num in range(global_step + 1, total_steps + 1):
            if batch_offset == batch_order.numel():
                batch_order = torch.randperm(cache.num_sequences, device="cpu")
                batch_offset = 0
            indices = batch_order[batch_offset : batch_offset + rt_cfg.batch_size]
            batch_offset += indices.numel()
            ids, mask, t_vals, t_idx = cache.masked_batch(indices)

            ids = ids.to(device)
            mask = mask.to(device)
            t_vals = t_vals.to(device)
            t_idx = t_idx.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits = out.logits  # [B, T, V]

            ce_sum, ce_tokens = shifted_ce_sum(logits, ids, mask)
            if eos_ids is not None and ids.shape[1] > 1:
                end_sum, end_count = _final_eos_loss(logits, ids, mask, eos_ids)
                extra = rt_cfg.final_eos_weight - 1.0
                ce_sum = ce_sum + extra * end_sum
                ce_tokens = ce_tokens + extra * end_count
            ce_loss = ce_sum / ce_tokens.clamp_min(1)

            kd_loss = compute_sparse_kd_loss(
                logits,
                t_vals,
                t_idx,
                temperature=rt_cfg.kd_temperature,
                attention_mask=_repeat_kd_weights(logits, ids, mask, t_idx, rt_cfg.kd_repeat_weight),
                teacher_topk_mass=cache.topk_mass[indices] if cache.topk_mass is not None else None,
            )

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
                [p for g in optimizer.param_groups for p in g["params"]], max_norm=1.0
            )
            optimizer_step(optimizer, device)
            scheduler.step()

            loss_val = float(total_loss.item())
            step_losses.append(loss_val)
            last_ce = float(ce_loss.item())
            last_kd = float(kd_loss.item())
            last_aux = float(aux_loss.item())
            last_rwd = float(rwd_loss.item())
            save_now = checkpoint is not None and (step_num % checkpoint_every == 0 or step_num == total_steps)
            log_now = verbose and total_steps >= 5 and (step_num in (1, total_steps) or step_num % 5 == 0)
            if tracker is not None and (save_now or log_now or step_num == total_steps):
                summary = tracker.summary()
            if log_now:
                step_skip = float(summary.get("mean_zero_ratio", 0.0))
                print(
                    f"[q1moe]   retro-train step {step_num}/{total_steps} | "
                    f"loss={loss_val:.4f} (ce={last_ce:.4f}, kd={last_kd:.4f}, skip={step_skip * 100:.1f}%)",
                    flush=True,
                )
            if checkpoint is not None and save_now:
                # Preserve latent weights and their optimizer state before the final STE repack.
                checkpoint.save(
                    self.model,
                    self.cfg,
                    global_step=step_num,
                    total_steps=total_steps,
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    batch_order=batch_order,
                    batch_offset=batch_offset,
                    active_scale_layers=None if active_scale_layers is None else sorted(active_scale_layers),
                    target_skip=target_skip,
                    step_losses=step_losses,
                    last_losses=(last_ce, last_kd, last_aux, last_rwd),
                    summary=summary,
                )

        if rt_cfg.mode == "full_ste":
            self._cleanup_ste()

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
