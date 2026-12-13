"""Closed-loop Auto-Feedback Pareto controller balancing accuracy (PPL/KL) and speed (skip/tok/s)."""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from q1moe.config import Q1MoEConfig
from q1moe.device import is_xla_device, mark_step_if_xla
from q1moe.losses.moe_losses import compute_sparse_kd_loss, perplexity_from_nll, shifted_ce_sum
from q1moe.models.tc_router import HeteroTernaryRouter, Q1MoESparseBlock
from q1moe.models.zero_experts import ConstantExpert
from q1moe.quant.ternary_g128 import TernaryG128Linear
from q1moe.pipelines.retro_trainer import RetroTrainer
from q1moe.pipelines.teacher_cache import TeacherDistillationCache
from q1moe.pipelines.training_checkpoint import (
    TrainingCheckpoint,
    check_checkpoint_path,
    restore_rng_state,
    restore_training_model,
)

# Best-state snapshot key prefix for per-block ODP thresholds (plain attributes, not state_dict entries).
_ODP_KEY_PREFIX = "__odp_threshold__."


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
    # Held-out greedy generation (None when disabled); see repetition_metrics. gen_sla_passed compares
    # them with the loop caps and the first clean cycle (generation_gate) and is part of sla_passed.
    gen_distinct_1: Optional[float] = None
    gen_distinct_2: Optional[float] = None
    gen_repeat_4gram: Optional[float] = None
    gen_max_token_run: Optional[float] = None
    gen_max_repeat_span: Optional[float] = None
    gen_eos_rate: Optional[float] = None
    gen_empty_rate: Optional[float] = None
    gen_failed_prompts: Optional[int] = None
    gen_prompt_count: Optional[int] = None
    gen_mean_len: Optional[float] = None
    gen_sla_passed: Optional[bool] = None
    failed_checks: List[str] = field(default_factory=list)


_MAX_LOOP_PERIOD = 32


def _max_repeat_span(seq: Sequence[int], max_period: int = _MAX_LOOP_PERIOD) -> int:
    """Longest stretch made of a pattern (period <= max_period) occurring at least twice back to back."""
    best = 0
    for p in range(1, min(max_period, len(seq) // 2) + 1):
        cur = 0
        for i in range(p, len(seq)):
            cur = cur + 1 if seq[i] == seq[i - p] else 0
            if cur >= p:
                best = max(best, cur + p)
    return best


def repetition_metrics(seqs: List[List[int]], eos_ids: Sequence[int]) -> Dict[str, float]:
    """Loop telemetry over generated continuations (prompt removed), each cut at its first EOS.

    distinct_n: unique/total n-grams (low = looping); repeat_4gram: 1 - distinct_4;
    max_token_run: longest run of one token; max_repeat_span: longest back-to-back repeated pattern
    (period <= 32 tokens, e.g. a looping sentence); eos_rate: share of replies that stopped by themselves.
    """
    eos = set(eos_ids)
    distinct1, distinct2, repeat, lengths = [], [], [], []
    max_run = max_span = ended = 0
    for seq in seqs:
        cut = next((i for i, tok in enumerate(seq) if tok in eos), None)
        if cut is not None:
            ended += 1
            seq = seq[:cut]
        lengths.append(len(seq))
        if seq:
            distinct1.append(len(set(seq)) / len(seq))
        bigrams = list(zip(seq, seq[1:]))
        if bigrams:
            distinct2.append(len(set(bigrams)) / len(bigrams))
        fourgrams = [tuple(seq[i : i + 4]) for i in range(len(seq) - 3)]
        if fourgrams:
            repeat.append(1.0 - len(set(fourgrams)) / len(fourgrams))
        run = 0
        for i, tok in enumerate(seq):
            run = run + 1 if i and tok == seq[i - 1] else 1
            max_run = max(max_run, run)
        max_span = max(max_span, _max_repeat_span(seq))
    n = max(len(seqs), 1)
    return {
        "gen_distinct_1": sum(distinct1) / max(len(distinct1), 1),
        "gen_distinct_2": sum(distinct2) / max(len(distinct2), 1),
        "gen_repeat_4gram": sum(repeat) / max(len(repeat), 1),
        "gen_max_token_run": float(max_run),
        "gen_max_repeat_span": float(max_span),
        "gen_eos_rate": ended / n,
        "gen_empty_rate": lengths.count(0) / n,
        "gen_mean_len": sum(lengths) / n,
    }


def generation_gate(metrics: Dict[str, float], reference: Optional["CycleEvaluation"], af_cfg: Any) -> bool:
    """Absolute loop caps and regression limits relative to the first clean cycle."""
    return not _generation_failures(metrics, reference, af_cfg)


def _generation_failures(metrics: Dict[str, float], reference: Optional[CycleEvaluation], af_cfg: Any) -> List[str]:
    failures = []
    if metrics.get("gen_failed_prompts", 0):
        failures.append(f"{metrics['gen_failed_prompts']} empty or looping replies")
    elif metrics.get("gen_empty_rate", 0.0):
        failures.append("empty reply")
    rep_limit = af_cfg.gen_max_repeat_4gram
    span_limit = af_cfg.gen_max_repeat_span
    if reference is not None and reference.gen_repeat_4gram is not None:
        rep_limit = min(rep_limit, reference.gen_repeat_4gram + af_cfg.gen_max_rep4_increase)
        if reference.gen_max_repeat_span is not None:
            span_limit = min(span_limit, reference.gen_max_repeat_span + af_cfg.gen_max_span_increase)
        eos_floor = (reference.gen_eos_rate or 0.0) - af_cfg.gen_max_eos_rate_drop
        if not metrics["gen_eos_rate"] >= eos_floor:
            failures.append(f"EOS {metrics['gen_eos_rate']:.1%} below {eos_floor:.1%} vs cycle {reference.cycle}")
    if not metrics["gen_repeat_4gram"] <= rep_limit:
        failures.append(f"repeated 4-grams {metrics['gen_repeat_4gram']:.1%} above {rep_limit:.1%}")
    if not metrics["gen_max_repeat_span"] <= span_limit:
        failures.append(f"repeated span {metrics['gen_max_repeat_span']:g} above {span_limit:g}")
    return failures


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
    training_samples: int = 0
    validation_samples: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "training_samples": self.training_samples,
            "validation_samples": self.validation_samples,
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

    def __init__(self, model: nn.Module, cfg: Q1MoEConfig, tokenizer: Any = None) -> None:
        self.model = model
        self.cfg = cfg
        self.tokenizer = tokenizer  # enables the held-out generation check (auto_feedback.gen_eval_max_new_tokens)

    def _generation_eval(self, device: torch.device) -> Dict[str, float]:
        """Greedy replies to held-out prompts, scored for loops. Skipped on XLA (per-token recompiles)."""
        max_new = self.cfg.auto_feedback.gen_eval_max_new_tokens
        tok = self.tokenizer
        if max_new <= 0 or tok is None or is_xla_device(device):
            return {}
        from q1moe.calib_data import HELDOUT_EVAL_PROMPTS

        prompts = [
            tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            if getattr(tok, "chat_template", None)
            else f"User: {p}\nAssistant:"
            for p in HELDOUT_EVAL_PROMPTS
        ]
        gen_cfg = getattr(self.model, "generation_config", None)
        eos = getattr(gen_cfg, "eos_token_id", None)
        eos_ids = list(eos) if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
        if tok.eos_token_id is not None and tok.eos_token_id not in eos_ids:
            eos_ids.append(tok.eos_token_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        side, tok.padding_side = tok.padding_side, "left"
        try:
            enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        finally:
            tok.padding_side = side
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_ids or None,
                pad_token_id=tok.pad_token_id,
            )
        replies = out[:, enc["input_ids"].shape[1] :].tolist()
        metrics = repetition_metrics(replies, eos_ids)
        # A looping reply can be hidden by averaging it with five clean ones.
        metrics["gen_prompt_count"] = len(replies)
        metrics["gen_failed_prompts"] = sum(
            not generation_gate(repetition_metrics([reply], eos_ids), None, self.cfg.auto_feedback)
            for reply in replies
        )
        return metrics

    def _moe_blocks(self) -> List[Q1MoESparseBlock]:
        return sorted(
            [m for m in self.model.modules() if isinstance(m, Q1MoESparseBlock)],
            key=lambda b: b.layer_idx,
        )

    @staticmethod
    def _is_boundary_layer(idx: int, num_layers: int) -> bool:
        # Boundary layers keep lower skip ratios to protect representation quality
        return num_layers >= 6 and (idx < 2 or idx >= num_layers - 2)

    def _init_per_layer_targets(self, num_layers: int) -> List[float]:
        if not self.cfg.moe_pp.total_zero_experts:
            return [0.0] * num_layers
        base = float(self.cfg.tc_moe.target_skip_ratio)
        return [
            max(0.05, 0.5 * base) if self._is_boundary_layer(idx, num_layers) else base
            for idx in range(num_layers)
        ]

    def evaluate(
        self,
        cache: TeacherDistillationCache,
        cycle: int,
        action_taken: str,
        mean_target_skip: float,
        reference: Optional[CycleEvaluation] = None,
    ) -> CycleEvaluation:
        """reference: first earlier cycle whose generation met the loop caps (None = caps only)."""
        was_training = self.model.training
        self.model.eval()
        device = next(self.model.parameters()).device

        total_nll = 0.0
        total_tokens = 0
        kl_sum = 0.0  # token-weighted, so the result does not depend on how the cache is batched
        kl_tokens = 0
        zero_ratios: List[float] = []
        eff_k_list: List[float] = []
        entropy_list: List[float] = []
        stat_tokens = 0
        measured_tokens = 0

        t0 = time.perf_counter()
        with torch.no_grad():
            batch_size = self.cfg.retro_train.batch_size
            for start in range(0, cache.num_sequences, batch_size):
                indices = slice(start, start + batch_size)
                ids, mask, t_vals, t_idx = cache.masked_batch(indices)
                ids_dev = ids.to(device)
                mask_dev = mask.to(device)
                out = self.model(input_ids=ids_dev, attention_mask=mask_dev, use_cache=False)
                logits = out.logits
                batch_toks_t = mask_dev.sum()

                if ids_dev.shape[1] > 1:
                    loss_t, shift_toks_t = shifted_ce_sum(logits, ids_dev, mask_dev)
                else:
                    loss_t, shift_toks_t = None, None

                kl_t = compute_sparse_kd_loss(
                    logits,
                    t_vals.to(device),
                    t_idx.to(device),
                    temperature=1.0,
                    attention_mask=mask_dev,
                    teacher_topk_mass=cache.topk_mass[indices] if cache.topk_mass is not None else None,
                )
                mark_step_if_xla(device)

                batch_toks = int(batch_toks_t.item())
                measured_tokens += batch_toks
                if loss_t is not None and shift_toks_t is not None:
                    total_nll += float(loss_t.item())
                    total_tokens += int(shift_toks_t.item())
                kl_sum += float(kl_t.item()) * batch_toks  # kl_t is the mean over this batch's real tokens
                kl_tokens += batch_toks

                tracker = getattr(self.model, "q1moe_tracker", None)
                if tracker is not None:
                    summary = tracker.summary()
                    if summary:
                        # Router stats are per-token means over this batch: weight them like KL.
                        zero_ratios.append(float(summary["mean_zero_ratio"]) * batch_toks)
                        eff_k_list.append(float(summary["mean_effective_active_experts"]) * batch_toks)
                        entropy_list.append(float(summary["mean_entropy_ratio"]) * batch_toks)
                        stat_tokens += batch_toks

        elapsed = max(time.perf_counter() - t0, 1e-6)
        gen_metrics = self._generation_eval(device)
        if was_training:
            self.model.train()

        val_ppl = perplexity_from_nll(total_nll, total_tokens)
        base_ppl = max(cache.baseline_ppl, 1e-8)
        ppl_delta_pct = ((val_ppl - base_ppl) / base_ppl) * 100.0
        mean_kl = kl_sum / max(kl_tokens, 1)
        mean_zero = sum(zero_ratios) / max(stat_tokens, 1)
        mean_eff_k = sum(eff_k_list) / max(stat_tokens, 1)
        mean_ent = sum(entropy_list) / max(stat_tokens, 1)
        tok_per_sec = measured_tokens / elapsed

        af_cfg = self.cfg.auto_feedback
        failures = _generation_failures(gen_metrics, reference, af_cfg) if gen_metrics else []
        gen_ok = not failures if gen_metrics else None
        if not ppl_delta_pct <= af_cfg.max_ppl_delta_pct:
            failures.append(f"PPL delta {ppl_delta_pct:+.2f}% exceeds {af_cfg.max_ppl_delta_pct:g}%")
        if not mean_kl <= af_cfg.max_kl_div:
            failures.append(f"KL {mean_kl:.4f} exceeds {af_cfg.max_kl_div:.4f}")
        if not mean_zero >= af_cfg.min_skip_ratio:
            failures.append(f"skip {mean_zero:.1%} below {af_cfg.min_skip_ratio:.1%}")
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
            sla_passed=not failures,
            failed_checks=failures,
            gen_sla_passed=gen_ok,
            **gen_metrics,
        )

    def _snapshot_mutable_state(self) -> Dict[str, torch.Tensor]:
        """Snapshot everything a cycle can change: trained params, repacked trits, ODP thresholds."""
        snap: Dict[str, torch.Tensor] = {}
        # Full STE repacks trits after every cycle; other modes never touch them (~2.5 GB to copy).
        trits_change = self.cfg.retro_train.mode == "full_ste"
        for mod_name, mod in self.model.named_modules():
            prefix = f"{mod_name}." if mod_name else ""
            if isinstance(mod, (HeteroTernaryRouter, ConstantExpert)):
                # Recurse: gate_res_proj and ConstantExpert.proj are trained submodules too.
                for p_name, p in mod.named_parameters():
                    snap[f"{prefix}{p_name}"] = p.detach().cpu().clone()
            elif isinstance(mod, TernaryG128Linear):
                snap[f"{prefix}scales"] = mod.scales.detach().cpu().clone()
                if mod.bias is not None:
                    snap[f"{prefix}bias"] = mod.bias.detach().cpu().clone()
                if trits_change:
                    snap[f"{prefix}packed_trits"] = mod.packed_trits.detach().cpu().clone()
            elif isinstance(mod, Q1MoESparseBlock):
                snap[f"{_ODP_KEY_PREFIX}{mod_name}"] = torch.tensor(mod.odp_threshold, dtype=torch.float64)
        return snap

    def _restore_mutable_state(self, snap: Dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict({k: v for k, v in snap.items() if not k.startswith(_ODP_KEY_PREFIX)}, strict=False)
        for mod_name, mod in self.model.named_modules():
            key = f"{_ODP_KEY_PREFIX}{mod_name}"
            if isinstance(mod, Q1MoESparseBlock) and key in snap:
                mod.odp_threshold = float(snap[key])

    def _accuracy_ok(self, ev: CycleEvaluation) -> bool:
        """The SLA minus its skip floor: PPL, KL and the generation gate."""
        af_cfg = self.cfg.auto_feedback
        return (
            ev.ppl_delta_pct <= af_cfg.max_ppl_delta_pct
            and ev.mean_kl_div <= af_cfg.max_kl_div
            and ev.gen_sla_passed is not False
        )

    def _failed_generation_rank(self, ev: CycleEvaluation) -> tuple[float, ...]:
        """Minimize the worse of the two repetition ratios relative to their configured caps."""
        cfg = self.cfg.auto_feedback
        rep = (ev.gen_repeat_4gram or 0.0) / max(cfg.gen_max_repeat_4gram, 1e-8)
        span = (ev.gen_max_repeat_span or 0.0) / max(cfg.gen_max_repeat_span, 1e-8)
        return (ev.gen_empty_rate or 0.0, ev.gen_failed_prompts or 0,
                max(rep, span), rep + span, ev.val_ppl, ev.mean_kl_div)

    def _is_better(self, ev: CycleEvaluation, best: CycleEvaluation) -> bool:
        kl_limit = max(best.mean_kl_div * 1.15, self.cfg.auto_feedback.max_kl_div)
        if ev.sla_passed and ev.mean_kl_div <= kl_limit:
            return not best.sla_passed or (
                ev.mean_zero_ratio >= best.mean_zero_ratio - 1e-4
                and ev.val_ppl <= best.val_ppl * 1.02
            ) or ev.mean_zero_ratio > best.mean_zero_ratio + 0.03
        if best.sla_passed:
            return False
        # Even if both cycles miss the PPL/KL limits, keep usable generation over a lower KL.
        gen_ok, best_gen_ok = ev.gen_sla_passed, best.gen_sla_passed
        if gen_ok is not None and best_gen_ok is not None and gen_ok != best_gen_ok:
            return gen_ok
        if gen_ok is False and best_gen_ok is False:
            return self._failed_generation_rank(ev) < self._failed_generation_rank(best)
        # Neither meets the full SLA (often only the skip floor): a cycle within the accuracy limits beats one
        # outside them, else lower KL. Plain lowest-KL once picked PPL +48% over +14% on Qwen1.5-MoE.
        ev_ok, best_ok = self._accuracy_ok(ev), self._accuracy_ok(best)
        if ev_ok != best_ok:
            return ev_ok
        # Once both meet the KL limit, minimize the remaining validation PPL gap.
        cfg = self.cfg.auto_feedback
        if cfg.validation_samples and max(ev.mean_kl_div, best.mean_kl_div) <= cfg.max_kl_div:
            return (ev.val_ppl, ev.mean_kl_div) < (best.val_ppl, best.mean_kl_div)
        return ev.mean_kl_div < best.mean_kl_div

    def _prefer_for_recovery(self, ev: CycleEvaluation, current: CycleEvaluation | None) -> bool:
        """For further distillation, prefer teacher fidelity once validation PPL is in budget."""
        cfg = self.cfg.auto_feedback
        if not cfg.validation_samples or ev.gen_failed_prompts != 0:
            return False
        if not math.isfinite(ev.val_ppl) or not math.isfinite(ev.mean_kl_div):
            return False

        def rank(candidate: CycleEvaluation) -> tuple[bool, float, float]:
            return (candidate.ppl_delta_pct > cfg.max_ppl_delta_pct, candidate.mean_kl_div, candidate.val_ppl)

        return current is None or rank(ev) < rank(current)

    def run(
        self,
        cache: TeacherDistillationCache,
        steps_per_cycle: Optional[int] = None,
        verbose: bool = True,
        *,
        checkpoint_path: str | Path | None = None,
        resume: bool = False,
    ) -> AutoFeedbackReport:
        """Run feedback, optionally saving the baseline and every completed cycle."""
        path = check_checkpoint_path(checkpoint_path, resume)
        checkpoint = TrainingCheckpoint(path, "auto-feedback", cache) if path is not None else None
        blocks = self._moe_blocks()
        cycles: list[CycleEvaluation] = []
        best_state: dict[str, torch.Tensor] = {}
        best_eval: CycleEvaluation | None = None
        recovery_state: dict[str, torch.Tensor] = {}
        recovery_eval: CycleEvaluation | None = None
        finished = False
        if resume and checkpoint is not None:
            device = next(self.model.parameters()).device
            state = checkpoint.load(device)
            restore_training_model(state, self.model, self.cfg)
            cycles = [CycleEvaluation(**cycle) for cycle in state["cycles"]]
            best_eval = cycles[state["best_cycle"]]
            best_state = {name: tensor.clone() for name, tensor in state["best_state"].items()}
            if state.get("recovery_cycle") is not None:
                recovery_eval = cycles[state["recovery_cycle"]]
                recovery_state = best_state if recovery_eval is best_eval else {
                    name: tensor.clone() for name, tensor in state["recovery_state"].items()
                }
            per_layer_targets = state["per_layer_targets"]
            steps_per_cycle = state["steps_per_cycle"]
            finished = state["finished"]
            restore_rng_state(state["rng"], device)
            del state
            if verbose:
                print(f"[q1moe] Resuming Auto-Feedback after cycle {cycles[-1].cycle}.", flush=True)
        else:
            per_layer_targets = self._init_per_layer_targets(len(blocks))
            if steps_per_cycle is None:
                steps_per_cycle = self.cfg.retro_train.steps_per_cycle

        af_cfg = self.cfg.auto_feedback
        train_cache = eval_cache = cache
        split = "calibration"
        if af_cfg.validation_samples:
            train_cache, eval_cache = cache.split_validation(af_cfg.validation_samples)
            split = "validation"
            if verbose:
                print(
                    f"[q1moe] {train_cache.num_sequences} training chats, {eval_cache.num_sequences} validation "
                    f"chats | teacher validation PPL={eval_cache.baseline_ppl:.3f}", flush=True,
                )
        trainer = RetroTrainer(self.model, self.cfg)
        can_skip = self.cfg.moe_pp.total_zero_experts > 0

        for c_idx in range(len(cycles), max(af_cfg.max_cycles, 0) + 1):
            if finished:
                break
            action = "initial_eval"
            speed_headroom = False
            if cycles:
                prev = cycles[-1]
                accuracy_violated = (
                    prev.ppl_delta_pct > af_cfg.max_ppl_delta_pct
                    or prev.mean_kl_div > af_cfg.max_kl_div
                    or prev.gen_sla_passed is False  # looping or regressed generation: pull back toward the teacher
                )
                speed_headroom = (
                    can_skip and prev.ppl_delta_pct <= 0.7 * af_cfg.max_ppl_delta_pct
                    and prev.mean_zero_ratio < af_cfg.max_skip_ratio
                )

                if prev.mean_entropy_ratio < af_cfg.min_entropy_ratio:
                    self.cfg.tc_moe.aux_loss_alpha = min(0.25, self.cfg.tc_moe.aux_loss_alpha * 1.5)

                lr_scale = 1.0
                if not can_skip:
                    assert best_eval is not None
                    if self._prefer_for_recovery(prev, recovery_eval):
                        recovery_eval = prev
                        recovery_state = best_state if prev is best_eval else self._snapshot_mutable_state()
                    # Each train() starts a new cosine schedule. Reduce its peak after the first pass.
                    lr_scale = 0.5 ** (c_idx - 1)
                    parent = prev
                    if prev.gen_sla_passed is False:
                        # Missing EOS at the token budget can coexist with a large KL improvement.
                        # A later looping cycle should roll back to that progress, not the initial model.
                        parent = recovery_eval or best_eval
                        if parent is not prev:
                            self._restore_mutable_state(recovery_state if recovery_eval else best_state)
                    action = f"distill_no_skip_lr_x{lr_scale:g}_from_cycle_{parent.cycle}"
                elif accuracy_violated:
                    per_layer_targets = [max(0.05, t - af_cfg.skip_step_down) for t in per_layer_targets]
                    self.cfg.retro_train.kd_weight = min(2.0, self.cfg.retro_train.kd_weight * 1.25)
                    for b in blocks:
                        b.odp_threshold = max(0.0, b.odp_threshold - 0.02)
                    action = "accuracy_recovery_lower_skip_boost_kd"
                elif speed_headroom:
                    n_b = len(per_layer_targets)
                    for i in range(n_b):
                        if not self._is_boundary_layer(i, n_b):
                            per_layer_targets[i] = min(af_cfg.max_skip_ratio, per_layer_targets[i] + af_cfg.skip_step_up)
                    for b in blocks:
                        if self.cfg.mc_moe.enabled:
                            b.odp_threshold = min(0.15, b.odp_threshold + 0.01)
                    action = "speed_ratchet_raise_zero_skip"
                else:
                    action = "pareto_polish_retro_train"

                trainer.train(
                    train_cache, steps=steps_per_cycle, per_layer_target_skip=per_layer_targets,
                    verbose=verbose, lr_scale=lr_scale,
                )
            ev = self.evaluate(
                eval_cache,
                cycle=c_idx,
                action_taken=action,
                mean_target_skip=sum(per_layer_targets) / max(len(per_layer_targets), 1),
                reference=next((c for c in cycles if c.gen_sla_passed), None),
            )
            cycles.append(ev)
            if verbose:
                print(
                    f"[q1moe] [Auto-Feedback Cycle {ev.cycle}] action={ev.action_taken} | "
                    f"{split} PPL={ev.val_ppl:.3f} ({ev.ppl_delta_pct:+.2f}%) | KL={ev.mean_kl_div:.4f} | "
                    f"skip={ev.mean_zero_ratio * 100:.1f}% (k_eff={ev.effective_active_experts:.2f})"
                    + (
                        f" | held-out gen [{'ok' if ev.gen_sla_passed else 'FAIL'}]: "
                        f"empty/looping={ev.gen_failed_prompts}/{ev.gen_prompt_count} "
                        f"rep4={(ev.gen_repeat_4gram or 0) * 100:.1f}% d1={ev.gen_distinct_1 or 0:.2f} "
                        f"d2={ev.gen_distinct_2 or 0:.2f} run={ev.gen_max_token_run or 0:.0f} "
                        f"span={ev.gen_max_repeat_span or 0:.0f} eos={(ev.gen_eos_rate or 0) * 100:.0f}% "
                        f"empty={(ev.gen_empty_rate or 0) * 100:.0f}% "
                        f"len={ev.gen_mean_len or 0:.0f}"
                        if ev.gen_repeat_4gram is not None
                        else ""
                    )
                    + (" | missed " + ", ".join(ev.failed_checks) if ev.failed_checks else ""),
                    flush=True,
                )

            if best_eval is None or self._is_better(ev, best_eval):
                best_eval = ev
                best_state = self._snapshot_mutable_state()

            finished = (
                c_idx > 0 and ev.sla_passed
                and (not can_skip or ev.mean_zero_ratio >= self.cfg.tc_moe.target_skip_ratio) and not speed_headroom
            )
            if checkpoint is not None:
                # Continue with the last cycle's weights, not the best-cycle weights returned to callers.
                checkpoint.save(
                    self.model,
                    self.cfg,
                    cycles=[asdict(cycle) for cycle in cycles],
                    best_cycle=best_eval.cycle,
                    best_state=best_state,
                    recovery_cycle=recovery_eval.cycle if recovery_eval else None,
                    recovery_state=recovery_state if recovery_eval is not best_eval else None,
                    per_layer_targets=per_layer_targets,
                    steps_per_cycle=steps_per_cycle,
                    finished=finished,
                )

        assert best_eval is not None
        self._restore_mutable_state(best_state)
        if best_eval.gen_sla_passed is False:
            warnings.warn(
                f"Selected cycle {best_eval.cycle} failed held-out generation checks. "
                "Review the cycle metrics for repetition and EOS regressions before using this checkpoint.",
                stacklevel=2,
            )

        return AutoFeedbackReport(
            training_samples=train_cache.num_sequences,
            validation_samples=af_cfg.validation_samples,
            baseline_ppl=eval_cache.baseline_ppl,
            best_cycle=best_eval.cycle,
            best_val_ppl=best_eval.val_ppl,
            best_ppl_delta_pct=best_eval.ppl_delta_pct,
            best_zero_ratio=best_eval.mean_zero_ratio,
            best_effective_active_experts=best_eval.effective_active_experts,
            cycles=cycles,
        )
