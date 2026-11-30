"""Closed-loop Auto-Feedback Pareto controller balancing accuracy (PPL/KL) and speed (skip/tok/s)."""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.config import Q1MoEConfig
from q1moe.device import mark_step_if_xla
from q1moe.losses.moe_losses import compute_sparse_kd_loss
from q1moe.models.tc_router import Q1MoESparseBlock
from q1moe.pipelines.retro_trainer import RetroTrainer
from q1moe.pipelines.teacher_cache import TeacherDistillationCache


@dataclass
class CycleEvaluation:
    """Telemetry snapshot from one Auto-Feedback evaluation cycle."""

    cycle: int
    action_taken: str
    val_ppl: float
    ppl_delta_pct: float
    mean_kl_div: float
    mean_zero_ratio: float
    effective_active_experts: float
    mean_entropy_ratio: float
    tokens_per_sec: float
    mean_target_skip: float
    sla_passed: bool


@dataclass
class AutoFeedbackReport:
    """Complete closed-loop report across all Auto-Feedback cycles."""

    baseline_ppl: float
    best_cycle: int
    best_val_ppl: float
    best_ppl_delta_pct: float
    best_zero_ratio: float
    best_effective_active_experts: float
    cycles: List[CycleEvaluation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_ppl": self.baseline_ppl,
            "best_cycle": self.best_cycle,
            "best_val_ppl": self.best_val_ppl,
            "best_ppl_delta_pct": self.best_ppl_delta_pct,
            "best_zero_ratio": self.best_zero_ratio,
            "best_effective_active_experts": self.best_effective_active_experts,
            "cycles": [asdict(c) for c in self.cycles],
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


class AutoFeedbackPipeline:
    """Iteratively evaluates, diagnoses, adapts policies, and retro-trains until Pareto SLAs hold."""

    def __init__(self, model: nn.Module, cfg: Q1MoEConfig) -> None:
        self.model = model
        self.cfg = cfg

    def _moe_blocks(self) -> List[Q1MoESparseBlock]:
        return sorted(
            [m for m in self.model.modules() if isinstance(m, Q1MoESparseBlock)],
            key=lambda b: b.layer_idx,
        )

    def _init_per_layer_targets(self, num_layers: int) -> List[float]:
        base = float(self.cfg.tc_moe.target_skip_ratio)
        targets: List[float] = []
        for idx in range(num_layers):
            # Boundary layers keep lower skip ratios to protect representation quality
            if num_layers >= 6 and (idx < 2 or idx >= num_layers - 2):
                targets.append(max(0.05, 0.5 * base))
            else:
                targets.append(base)
        return targets

    def evaluate(
        self,
        cache: TeacherDistillationCache,
        cycle: int,
        action_taken: str,
        mean_target_skip: float,
    ) -> CycleEvaluation:
        was_training = self.model.training
        self.model.eval()
        device = next(self.model.parameters()).device

        total_nll = 0.0
        total_tokens = 0
        kl_sum = 0.0
        kl_batches = 0
        zero_ratios: List[float] = []
        eff_k_list: List[float] = []
        entropy_list: List[float] = []
        measured_tokens = 0

        t0 = time.perf_counter()
        with torch.no_grad():
            for ids, mask, t_vals, t_idx in cache.iter_masked_batches(self.cfg.retro_train.batch_size, shuffle=False):
                ids_dev = ids.to(device)
                mask_dev = mask.to(device)
                out = self.model(input_ids=ids_dev, attention_mask=mask_dev, use_cache=False)
                logits = out.logits
                batch_toks_t = mask_dev.sum()

                loss_t = None
                shift_toks_t = None
                if ids_dev.shape[1] > 1:
                    shift_logits = logits[:, :-1, :].float()
                    shift_mask = mask_dev[:, 1:].bool()
                    shift_labels = torch.where(
                        shift_mask,
                        ids_dev[:, 1:].long(),
                        torch.full_like(ids_dev[:, 1:].long(), -100),
                    )
                    loss_t = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    shift_toks_t = shift_mask.sum()

                kl_t = compute_sparse_kd_loss(
                    logits,
                    t_vals.to(device),
                    t_idx.to(device),
                    temperature=1.0,
                    attention_mask=mask_dev,
                )
                mark_step_if_xla(device)

                measured_tokens += int(batch_toks_t.item())
                if loss_t is not None and shift_toks_t is not None:
                    total_nll += float(loss_t.item())
                    total_tokens += int(shift_toks_t.item())
                kl_sum += float(kl_t.item())
                kl_batches += 1

                tracker = getattr(self.model, "q1moe_tracker", None)
                if tracker is not None:
                    summary = tracker.summary()
                    if summary:
                        zero_ratios.append(float(summary["mean_zero_ratio"]))
                        eff_k_list.append(float(summary["mean_effective_active_experts"]))
                        entropy_list.append(float(summary["mean_entropy_ratio"]))

        elapsed = max(time.perf_counter() - t0, 1e-6)
        if was_training:
            self.model.train()

        val_ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
        base_ppl = max(cache.baseline_ppl, 1e-8)
        ppl_delta_pct = ((val_ppl - base_ppl) / base_ppl) * 100.0
        mean_kl = kl_sum / max(kl_batches, 1)
        mean_zero = sum(zero_ratios) / max(len(zero_ratios), 1)
        mean_eff_k = sum(eff_k_list) / max(len(eff_k_list), 1)
        mean_ent = sum(entropy_list) / max(len(entropy_list), 1)
        tok_per_sec = measured_tokens / elapsed

        af_cfg = self.cfg.auto_feedback
        sla_ok = (
            ppl_delta_pct <= af_cfg.max_ppl_delta_pct
            and mean_kl <= af_cfg.max_kl_div
            and mean_zero >= af_cfg.min_skip_ratio
        )
        return CycleEvaluation(
            cycle=cycle,
            action_taken=action_taken,
            val_ppl=val_ppl,
            ppl_delta_pct=ppl_delta_pct,
            mean_kl_div=mean_kl,
            mean_zero_ratio=mean_zero,
            effective_active_experts=mean_eff_k,
            mean_entropy_ratio=mean_ent,
            tokens_per_sec=tok_per_sec,
            mean_target_skip=mean_target_skip,
            sla_passed=sla_ok,
        )

    def _snapshot_mutable_state(self) -> Dict[str, torch.Tensor]:
        """Snapshot only retro-trained parameters (routers, gating residuals, constant experts, scales)."""
        from q1moe.models.tc_router import HeteroTernaryRouter
        from q1moe.models.zero_experts import ConstantExpert
        from q1moe.quant.ternary_g128 import TernaryG128Linear

        snap: Dict[str, torch.Tensor] = {}
        for mod_name, mod in self.model.named_modules():
            prefix = f"{mod_name}." if mod_name else ""
            if isinstance(mod, (HeteroTernaryRouter, ConstantExpert)):
                for p_name, p in mod.named_parameters(recurse=False):
                    snap[f"{prefix}{p_name}"] = p.detach().cpu().clone()
            elif isinstance(mod, TernaryG128Linear):
                snap[f"{prefix}scales"] = mod.scales.detach().cpu().clone()
                if mod.bias is not None:
                    snap[f"{prefix}bias"] = mod.bias.detach().cpu().clone()
        return snap

    def run(
        self,
        cache: TeacherDistillationCache,
        steps_per_cycle: Optional[int] = None,
        verbose: bool = True,
    ) -> AutoFeedbackReport:
        """Execute closed-loop feedback: evaluate -> diagnose -> adapt -> retro-train."""
        af_cfg = self.cfg.auto_feedback
        blocks = self._moe_blocks()
        per_layer_targets = self._init_per_layer_targets(len(blocks))
        trainer = RetroTrainer(self.model, self.cfg)

        cycles: List[CycleEvaluation] = []
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_eval: Optional[CycleEvaluation] = None

        # Cycle 0: Baseline converted evaluation before retro-training
        ev0 = self.evaluate(
            cache,
            cycle=0,
            action_taken="initial_eval",
            mean_target_skip=sum(per_layer_targets) / max(len(per_layer_targets), 1),
        )
        cycles.append(ev0)
        best_eval = ev0
        best_state = self._snapshot_mutable_state()
        if verbose:
            print(
                f"[q1moe] [Auto-Feedback Cycle {ev0.cycle}] action={ev0.action_taken} | "
                f"PPL={ev0.val_ppl:.3f} ({ev0.ppl_delta_pct:+.2f}%) | KL={ev0.mean_kl_div:.4f} | "
                f"skip={ev0.mean_zero_ratio * 100:.1f}% (k_eff={ev0.effective_active_experts:.2f})",
                flush=True,
            )

        for c_idx in range(1, af_cfg.max_cycles + 1):
            prev = cycles[-1]
            accuracy_violated = (
                prev.ppl_delta_pct > af_cfg.max_ppl_delta_pct
                or prev.mean_kl_div > af_cfg.max_kl_div
            )
            speed_headroom = (
                prev.ppl_delta_pct <= 0.7 * af_cfg.max_ppl_delta_pct
                and prev.mean_zero_ratio < af_cfg.max_skip_ratio
            )

            if prev.mean_entropy_ratio < af_cfg.min_entropy_ratio:
                self.cfg.tc_moe.aux_loss_alpha = min(0.25, self.cfg.tc_moe.aux_loss_alpha * 1.5)

            if accuracy_violated:
                per_layer_targets = [max(0.05, t - af_cfg.skip_step_down) for t in per_layer_targets]
                self.cfg.retro_train.kd_weight = min(2.0, self.cfg.retro_train.kd_weight * 1.25)
                for b in blocks:
                    b.odp_threshold = max(0.0, b.odp_threshold - 0.02)
                action = "accuracy_recovery_lower_skip_boost_kd"
            elif speed_headroom:
                n_b = len(per_layer_targets)
                for i in range(n_b):
                    if n_b < 6 or (2 <= i < n_b - 2):
                        per_layer_targets[i] = min(af_cfg.max_skip_ratio, per_layer_targets[i] + af_cfg.skip_step_up)
                for b in blocks:
                    if self.cfg.mc_moe.enabled:
                        b.odp_threshold = min(0.15, b.odp_threshold + 0.01)
                action = "speed_ratchet_raise_zero_skip"
            else:
                action = "pareto_polish_retro_train"

            trainer.train(
                cache=cache,
                steps=steps_per_cycle,
                per_layer_target_skip=per_layer_targets,
                verbose=verbose,
            )
            ev = self.evaluate(
                cache,
                cycle=c_idx,
                action_taken=action,
                mean_target_skip=sum(per_layer_targets) / max(len(per_layer_targets), 1),
            )
            cycles.append(ev)
            if verbose:
                print(
                    f"[q1moe] [Auto-Feedback Cycle {ev.cycle}] action={ev.action_taken} | "
                    f"PPL={ev.val_ppl:.3f} ({ev.ppl_delta_pct:+.2f}%) | KL={ev.mean_kl_div:.4f} | "
                    f"skip={ev.mean_zero_ratio * 100:.1f}% (k_eff={ev.effective_active_experts:.2f})",
                    flush=True,
                )

            # Update Pareto-best: prefer SLA-passing states with higher skip, guarding against KL blow-ups
            kl_safe = ev.mean_kl_div <= max(best_eval.mean_kl_div * 1.15, af_cfg.max_kl_div)
            if ev.sla_passed and kl_safe:
                if (not best_eval.sla_passed) or (
                    ev.mean_zero_ratio >= best_eval.mean_zero_ratio - 1e-4
                    and ev.val_ppl <= best_eval.val_ppl * 1.02
                ) or (ev.mean_zero_ratio > best_eval.mean_zero_ratio + 0.03):
                    best_eval = ev
                    best_state = self._snapshot_mutable_state()
            elif (not best_eval.sla_passed) and (ev.mean_kl_div < best_eval.mean_kl_div):
                best_eval = ev
                best_state = self._snapshot_mutable_state()

            if ev.sla_passed and ev.mean_zero_ratio >= self.cfg.tc_moe.target_skip_ratio and not speed_headroom:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state, strict=False)

        return AutoFeedbackReport(
            baseline_ppl=cache.baseline_ppl,
            best_cycle=best_eval.cycle,
            best_val_ppl=best_eval.val_ppl,
            best_ppl_delta_pct=best_eval.ppl_delta_pct,
            best_zero_ratio=best_eval.mean_zero_ratio,
            best_effective_active_experts=best_eval.effective_active_experts,
            cycles=cycles,
        )
