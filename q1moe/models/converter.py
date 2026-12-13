"""Model-agnostic converter and zero-OOM safetensors streaming converter for Q1MoE."""

from __future__ import annotations

import json
import shutil
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.config import Q1MoEConfig
from q1moe.device import (
    empty_device_cache,
    mark_step_if_xla,
    resolve_device,
    safetensors_open_device,
)
from q1moe.models.inspector import MOE_ATTR_CANDIDATES, MoELayerSpec, find_decoder_layers, inspect_moe_model
from q1moe.models.shard_source import ShardSource
from q1moe.models.tc_router import (
    HeteroTernaryRouter,
    Q1MoESparseBlock,
    RouterOutput,
    SwiGLUBundleExpert,
)
from q1moe.models.zero_experts import build_zero_computation_experts
from q1moe.quant.mcmoe_profiler import MCMoEProfiler, solve_pmq_bit_allocation
from q1moe.quant.ternary_g128 import TernaryG128Linear


class Q1MoERuntimeTracker:
    """Tracks inter-layer gating residuals and routing telemetry across a forward pass."""

    def __init__(self) -> None:
        self._layer_logits: Dict[int, torch.Tensor] = {}
        self._router_outputs_by_layer: Dict[int, RouterOutput] = {}
        # Flattened [B*T] attention mask of the current forward; routers ignore it on a shape mismatch
        # (KV-cache decode steps). Kept until the next forward so checkpoint recomputation sees it too.
        self.token_mask: Optional[torch.Tensor] = None

    @property
    def router_outputs(self) -> List[RouterOutput]:
        return [self._router_outputs_by_layer[idx] for idx in sorted(self._router_outputs_by_layer)]

    def reset(self, attention_mask: Optional[torch.Tensor] = None) -> None:
        self._layer_logits.clear()
        self._router_outputs_by_layer.clear()
        is_2d = isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 2
        self.token_mask = attention_mask.reshape(-1) if is_2d else None

    def get_prev_logits(self, layer_idx: int) -> Optional[torch.Tensor]:
        return self._layer_logits.get(layer_idx - 1)

    def record(self, layer_idx: int, router_out: RouterOutput) -> None:
        # Idempotent under gradient-checkpointing backward recomputation: preserve forward
        # router outputs and per-layer logits so recomputed tensors match forward metadata.
        if layer_idx in self._layer_logits:
            return
        detached = router_out.logits.detach()
        self._layer_logits[layer_idx] = detached
        self._router_outputs_by_layer[layer_idx] = router_out

    def record_logits(self, layer_idx: int, logits: torch.Tensor) -> None:
        """Gating-residual input only (C++ runtime path: no RouterOutput telemetry)."""
        self._layer_logits.setdefault(layer_idx, logits.detach())

    def summary(self) -> Dict[str, float]:
        outs = self.router_outputs
        if not outs:
            return {}
        zero_ratios = [float(r.hard_zero_ratio.item()) for r in outs]
        eff_k = [float(r.effective_active_ffn_per_token.item()) for r in outs]
        entropies = [float(r.load_balance_entropy.item()) for r in outs]
        return {
            "mean_zero_ratio": sum(zero_ratios) / len(zero_ratios),
            "mean_effective_active_experts": sum(eff_k) / len(eff_k),
            "mean_entropy_ratio": sum(entropies) / len(entropies),
            "per_layer_zero_ratio": zero_ratios,
            "per_layer_entropy_ratio": entropies,
        }


def _reset_runtime_tracker(model: nn.Module, _args: tuple, kwargs: Dict[str, Any]) -> None:
    # Deep copies share the hook function, so resolve the tracker on the model being run.
    model.q1moe_tracker.reset(kwargs.get("attention_mask"))


def attach_tracker_reset_hook(model: nn.Module, tracker: Q1MoERuntimeTracker) -> None:
    if getattr(model, "_q1moe_reset_hook", None) is not None:
        model._q1moe_reset_hook.remove()
    model.q1moe_tracker = tracker
    model._q1moe_reset_hook = model.register_forward_pre_hook(_reset_runtime_tracker, with_kwargs=True)


def install_runtime_tracker(model: nn.Module, blocks: List[Q1MoESparseBlock]) -> Q1MoERuntimeTracker:
    """Create the runtime tracker, bind it to every sparse block, and reset it per forward."""
    tracker = Q1MoERuntimeTracker()
    for block in blocks:
        block._runtime_tracker = tracker
    attach_tracker_reset_hook(model, tracker)
    return tracker


def attach_generation_config(model: nn.Module, *sources: Any) -> None:
    """Use the first available generation_config.json (stop ids, pad id, repetition penalty).

    Models built with from_config() only get defaults derived from config.json, which drops the
    chat model's extra stop ids and repetition penalty and makes greedy replies loop and run long.
    """
    from transformers import GenerationConfig

    errors = []
    for src in sources:
        if src is None:
            continue
        try:
            model.generation_config = GenerationConfig.from_pretrained(str(src))
            return
        except Exception as exc:  # noqa: BLE001 - missing file / offline: keep the config-derived defaults
            errors.append(f"{src}: {type(exc).__name__}")
    warnings.warn(
        "No generation_config.json loaded; using config.json defaults (chat stop ids and repetition "
        f"penalty may be missing). Tried: {errors or 'no sources'}",
        stacklevel=2,
    )


def materialize_meta_buffers(model: nn.Module, hf_config: Any) -> None:
    """Replace leftover meta buffers (e.g. rotary inv_freq) with real CPU tensors."""
    for mod in model.modules():
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and getattr(buf, "is_meta", False):
                if b_name == "inv_freq" and hasattr(mod, "rope_init_fn"):
                    inv_freq, _ = mod.rope_init_fn(hf_config, device="cpu")
                    mod.register_buffer("inv_freq", inv_freq, persistent=False)
                else:
                    mod.register_buffer(
                        b_name,
                        torch.zeros(buf.shape, dtype=buf.dtype, device="cpu"),
                        persistent=False,
                    )


def _extract_linear_from_tensor(
    weight_2d: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> nn.Linear:
    out_f, in_f = weight_2d.shape
    lin = nn.Linear(in_f, out_f, bias=bias is not None, device="meta")
    lin.weight = nn.Parameter(weight_2d)
    if bias is not None:
        lin.bias = nn.Parameter(bias)
    return lin


def _convert_expert_stack_batched(
    w_gate_3d: torch.Tensor,
    w_up_3d: torch.Tensor,
    w_down_3d: torch.Tensor,
    layer_idx: int,
    num_experts: int,
    cfg: Q1MoEConfig,
    act_diags: List[Optional[torch.Tensor]],
) -> nn.ModuleList:
    """Quantize a stacked [E, out, in] expert tensor triple in one batched pass per projection."""
    tags = [f"L{layer_idx}.E{e_idx}" for e_idx in range(num_experts)]
    g_mods = TernaryG128Linear.from_batched_3d(w_gate_3d, cfg.ternary, [f"{t}.gate" for t in tags], act_diags)
    u_mods = TernaryG128Linear.from_batched_3d(w_up_3d, cfg.ternary, [f"{t}.up" for t in tags], act_diags)
    d_mods = TernaryG128Linear.from_batched_3d(w_down_3d, cfg.ternary, [f"{t}.down" for t in tags], None)
    return nn.ModuleList([SwiGLUBundleExpert(g, u, d) for g, u, d in zip(g_mods, u_mods, d_mods)])


def _sample_activations(samples: torch.Tensor) -> torch.Tensor:
    rows = torch.linspace(0, len(samples) - 1, min(len(samples), 384), device=samples.device).long()
    return samples.index_select(0, rows)


@torch.no_grad()
def _convert_single_expert(
    g_lin: nn.Linear,
    u_lin: nn.Linear,
    d_lin: nn.Linear,
    tag: str,
    cfg: Q1MoEConfig,
    fmt: str,
    act_diag: Optional[torch.Tensor],
    samples: Optional[torch.Tensor] = None,
    shared: bool = False,
) -> SwiGLUBundleExpert:
    """Convert one expert's gate/up/down linears, keeping FP16 when the allocation says so."""
    width = None if shared else cfg.ternary.routed_width
    # Leave rarely routed experts on the weight-only path. Bound the largest
    # intermediate (one contribution per group, token and output channel).
    fit = (
        samples is not None and len(samples) >= 64 and fmt != "fp16" and not cfg.ternary.ste_mode
        and all(p.bias is None for p in (g_lin, u_lin, d_lin))
    )
    if fit:
        x = _sample_activations(samples).float()
        gate = F.linear(x, g_lin.weight.float())
        up = F.linear(x, u_lin.weight.float())
        hidden = F.silu(gate) * up
        target = F.linear(hidden, d_lin.weight.float())
    if width is not None and width != g_lin.out_features:
        if any(p.bias is not None for p in (g_lin, u_lin, d_lin)):
            raise ValueError("Routed channel pruning requires bias-free experts.")
        # A channel contributes down[:, i] * SiLU(gate[i] @ x) * (up[i] @ x).
        score = g_lin.weight.float().square().sum(1) * u_lin.weight.float().square().sum(1)
        if fit:
            # Blend observed energy with the weight prior so infrequent channels retain some protection.
            observed = hidden.square().mean(0)
            score = score / score.mean().clamp_min(1e-12) + observed / observed.mean().clamp_min(1e-12)
        score *= d_lin.weight.float().square().sum(0)
        keep = score.topk(width).indices.sort().values
        g_lin = _extract_linear_from_tensor(g_lin.weight.index_select(0, keep))
        u_lin = _extract_linear_from_tensor(u_lin.weight.index_select(0, keep))
        d_lin = _extract_linear_from_tensor(d_lin.weight.index_select(1, keep))
        if fit:
            gate, up = gate[:, keep], up[:, keep]
    if fmt == "fp16":
        return SwiGLUBundleExpert(g_lin, u_lin, d_lin)
    expert = SwiGLUBundleExpert(
        TernaryG128Linear.from_linear(g_lin, cfg.ternary, f"{tag}.gate", act_diag),
        TernaryG128Linear.from_linear(u_lin, cfg.ternary, f"{tag}.up", act_diag),
        TernaryG128Linear.from_linear(d_lin, cfg.ternary, f"{tag}.down", None),
    )
    if fit:
        g = expert.gate_proj.fit_scales_(x, gate)
        u = expert.up_proj.fit_scales_(x, up)
        # Reconstruct the original full-width expert, including the contribution lost to pruning.
        expert.down_proj.fit_scales_(F.silu(g) * u, target)
    return expert


@torch.no_grad()
def _fit_shared_residual(teacher: nn.Module, block: Q1MoESparseBlock, samples: torch.Tensor) -> None:
    """Use the shared down projection to correct the combined MoE output after routing."""
    shared = block.shared_expert
    if not isinstance(shared, SwiGLUBundleExpert) or not isinstance(shared.down_proj, TernaryG128Linear):
        return
    if shared.down_proj.bias is not None or shared.down_proj.ste_mode:
        return
    x = _sample_activations(samples)
    reference = teacher(x.unsqueeze(0))
    estimate = block(x.unsqueeze(0))
    block.last_router_output = None  # don't retain calibration tensors when moving the layer to CPU
    reference = reference[0] if isinstance(reference, tuple) else reference
    estimate = estimate[0] if isinstance(estimate, tuple) else estimate
    residual = reference.squeeze(0).float() - estimate.squeeze(0).float()
    hidden = F.silu(shared.gate_proj(x.float())) * shared.up_proj(x.float())
    if block.shared_expert_gate is not None:
        # Move the scalar gate before the bias-free projection. No division by near-zero gates.
        gate = block.shared_expert_gate
        hidden *= gate(x.to(gate.weight.dtype)).float().sigmoid()
    shared.down_proj.fit_scales_(hidden, shared.down_proj(hidden) + residual)


def _convert_single_moe_layer(
    spec: MoELayerSpec,
    cfg: Q1MoEConfig,
    profiler: Optional[MCMoEProfiler] = None,
    bit_allocation: Optional[Dict[Tuple[int, int], str]] = None,
    samples: Optional[torch.Tensor] = None,
) -> Q1MoESparseBlock:
    moe_mod = spec.moe_module
    router_mod = getattr(moe_mod, spec.router_attr)
    experts_mod = getattr(moe_mod, spec.experts_attr)
    device = next(moe_mod.parameters()).device

    converted_experts = nn.ModuleList()
    # Whole-expert stacks plus float32 quantization scratch can exceed laptop GPU VRAM.
    width = cfg.ternary.routed_width
    if width is not None and (width <= 0 or width > spec.moe_intermediate_size or width % 128):
        raise ValueError(f"routed_width must be a positive multiple of 128 up to {spec.moe_intermediate_size}")
    if samples is not None:
        with torch.no_grad():
            routing = F.linear(samples.float(), router_mod.weight.float())
            selected = routing.topk(spec.top_k, dim=-1).indices

    def expert_samples(index: int) -> Optional[torch.Tensor]:
        return samples[(selected == index).any(dim=-1)] if samples is not None else None

    batch_ternary = samples is None and width is None and device.type != "cuda" and all(
        (bit_allocation or {}).get((spec.layer_idx, e_idx), "ternary_g128") != "fp16"
        for e_idx in range(spec.num_experts)
    )

    if spec.is_fused_3d_experts:
        gate_up = experts_mod.gate_up_proj.detach()
        down = experts_mod.down_proj.detach()
        # Handle both [E, 2*I, D] and [E, D, 2*I]
        transposed_gu = gate_up.shape[1] == spec.hidden_size and gate_up.shape[2] != spec.hidden_size
        transposed_dn = down.shape[1] == spec.moe_intermediate_size and down.shape[2] != spec.moe_intermediate_size

        if batch_ternary:
            gu_3d = gate_up.transpose(1, 2) if transposed_gu else gate_up
            w_gate_3d = gu_3d[:, : spec.moe_intermediate_size, :].contiguous()
            w_up_3d = gu_3d[:, spec.moe_intermediate_size :, :].contiguous()
            w_down_3d = (down.transpose(1, 2) if transposed_dn else down).contiguous()
            act_diags = [
                profiler.get_act_sq_diag(spec.layer_idx, e_idx) if profiler is not None else None
                for e_idx in range(spec.num_experts)
            ]
            converted_experts = _convert_expert_stack_batched(
                w_gate_3d, w_up_3d, w_down_3d, spec.layer_idx, spec.num_experts, cfg, act_diags
            )
        else:
            for e_idx in range(spec.num_experts):
                act_diag = profiler.get_act_sq_diag(spec.layer_idx, e_idx) if profiler is not None else None
                gu_slice = gate_up[e_idx].t() if transposed_gu else gate_up[e_idx]
                fmt = (bit_allocation or {}).get((spec.layer_idx, e_idx), "ternary_g128")
                dn_slice = down[e_idx].t() if transposed_dn else down[e_idx]
                if fmt == "fp16":
                    # Keeping views here would retain the full unquantized expert stack.
                    gu_slice, dn_slice = gu_slice.clone(), dn_slice.clone()
                converted_experts.append(
                    _convert_single_expert(
                        _extract_linear_from_tensor(gu_slice[: spec.moe_intermediate_size]),
                        _extract_linear_from_tensor(gu_slice[spec.moe_intermediate_size :]),
                        _extract_linear_from_tensor(dn_slice),
                        f"L{spec.layer_idx}.E{e_idx}",
                        cfg,
                        fmt,
                        act_diag,
                        expert_samples(e_idx),
                    )
                )
    else:
        no_bias = all(
            getattr(experts_mod[e_idx], spec.expert_proj_names[p]).bias is None
            for e_idx in range(spec.num_experts)
            for p in ("gate", "up", "down")
        )
        if batch_ternary and no_bias:
            w_gate_3d = torch.stack(
                [getattr(experts_mod[e_idx], spec.expert_proj_names["gate"]).weight.detach() for e_idx in range(spec.num_experts)],
                dim=0,
            )
            w_up_3d = torch.stack(
                [getattr(experts_mod[e_idx], spec.expert_proj_names["up"]).weight.detach() for e_idx in range(spec.num_experts)],
                dim=0,
            )
            w_down_3d = torch.stack(
                [getattr(experts_mod[e_idx], spec.expert_proj_names["down"]).weight.detach() for e_idx in range(spec.num_experts)],
                dim=0,
            )
            act_diags = [
                profiler.get_act_sq_diag(spec.layer_idx, e_idx) if profiler is not None else None
                for e_idx in range(spec.num_experts)
            ]
            converted_experts = _convert_expert_stack_batched(
                w_gate_3d, w_up_3d, w_down_3d, spec.layer_idx, spec.num_experts, cfg, act_diags
            )
        else:
            for e_idx in range(spec.num_experts):
                exp = experts_mod[e_idx]
                act_diag = profiler.get_act_sq_diag(spec.layer_idx, e_idx) if profiler is not None else None
                fmt = (bit_allocation or {}).get((spec.layer_idx, e_idx), "ternary_g128")
                converted_experts.append(
                    _convert_single_expert(
                        getattr(exp, spec.expert_proj_names["gate"]),
                        getattr(exp, spec.expert_proj_names["up"]),
                        getattr(exp, spec.expert_proj_names["down"]),
                        f"L{spec.layer_idx}.E{e_idx}",
                        cfg,
                        fmt,
                        act_diag,
                        expert_samples(e_idx),
                    )
                )

    shared_exp = None
    if spec.shared_expert_attr is not None:
        raw_shared = getattr(moe_mod, spec.shared_expert_attr)
        if cfg.ternary.quantize_shared_experts and hasattr(raw_shared, "gate_proj"):
            tag = f"L{spec.layer_idx}.shexp"
            shared_exp = _convert_single_expert(
                raw_shared.gate_proj, raw_shared.up_proj, raw_shared.down_proj,
                tag, cfg, "ternary_g128", None, samples, shared=True,
            )
        else:
            shared_exp = raw_shared

    shared_gate = getattr(moe_mod, spec.shared_expert_gate_attr) if spec.shared_expert_gate_attr else None
    zero_experts, zero_types = build_zero_computation_experts(spec.hidden_size, cfg.moe_pp)
    zero_experts = zero_experts.to(device=device)

    router_w = getattr(router_mod, "weight", None)
    router = HeteroTernaryRouter(
        hidden_size=spec.hidden_size,
        num_ffn_experts=spec.num_experts,
        top_k=spec.top_k,
        norm_topk_prob=spec.norm_topk_prob,
        layer_idx=spec.layer_idx,
        moe_pp_cfg=cfg.moe_pp,
        tc_cfg=cfg.tc_moe,
        pretrained_gate_weight=router_w,
    ).to(device=device)

    block = Q1MoESparseBlock(
        layer_idx=spec.layer_idx,
        hidden_size=spec.hidden_size,
        experts=converted_experts,
        router=router,
        zero_experts=zero_experts,
        zero_expert_types=zero_types,
        shared_expert=shared_exp,
        shared_expert_gate=shared_gate,
        merge_opposite_signs=cfg.tc_moe.merge_opposite_signs,
        return_tuple=spec.mlp_returns_tuple,
        odp_threshold=_initial_odp_threshold(cfg, spec.layer_idx),
    )
    block._original_width = spec.moe_intermediate_size
    if samples is not None and len(samples) >= 64 and cfg.ternary.quantize_shared_experts:
        _fit_shared_residual(moe_mod, block, samples)
    return block


def _module_storage_breakdown(mod: nn.Module) -> Tuple[int, int, int]:
    """Return (fp16_bytes, compressed_bytes, weight_count) for an expert submodule or Linear."""
    fp16_bytes = 0
    comp_bytes = 0
    weight_count = 0
    for sub in mod.modules():
        if isinstance(sub, TernaryG128Linear):
            w_cnt = sub.out_features * sub.in_features
            b_cnt = sub.bias.numel() if sub.bias is not None else 0
            fp16_bytes += (w_cnt + b_cnt) * 2
            comp_bytes += sub.memory_bytes()
            weight_count += w_cnt
        elif isinstance(sub, nn.Linear):
            w_cnt = sub.weight.numel()
            b_cnt = sub.bias.numel() if sub.bias is not None else 0
            b_sz = (w_cnt + b_cnt) * 2
            fp16_bytes += b_sz
            comp_bytes += b_sz
            weight_count += w_cnt
    return fp16_bytes, comp_bytes, weight_count


def model_storage_stats(model: nn.Module) -> Dict[str, float]:
    total_bytes = 0
    ternary_bytes = 0
    ternary_weights = 0
    other_params = 0

    for mod in model.modules():
        if isinstance(mod, TernaryG128Linear):
            b = mod.memory_bytes()
            total_bytes += b
            ternary_bytes += b
            ternary_weights += mod.out_features * mod.in_features

    for _name, p in model.named_parameters():
        # Skip scales/bias inside TernaryG128Linear already counted at FP16 size
        other_params += p.numel()
    # Subtract ternary scale/bias param elements from other_params
    for mod in model.modules():
        if isinstance(mod, TernaryG128Linear):
            other_params -= mod.scales.numel()
            if mod.bias is not None:
                other_params -= mod.bias.numel()
            if mod.latent_weight is not None:
                other_params -= mod.latent_weight.numel()

    total_bytes += max(other_params, 0) * 2  # FP16 non-ternary parameters
    fp16_total_bytes = getattr(model, "_q1moe_base_bytes", (ternary_weights + max(other_params, 0)) * 2)
    bpw = (ternary_bytes * 8.0 / ternary_weights) if ternary_weights > 0 else 16.0

    routed_fp16_b = 0
    routed_comp_b = 0
    routed_weights = 0
    shared_fp16_b = 0
    shared_comp_b = 0
    shared_weights = 0

    for mod in model.modules():
        if isinstance(mod, Q1MoESparseBlock):
            rf, rc, rw = _module_storage_breakdown(mod.experts)
            original_width = getattr(mod, "_original_width", mod.experts[0].gate_proj.out_features)
            removed = (original_width - mod.experts[0].gate_proj.out_features) * 3 * mod.hidden_size * len(mod.experts)
            rf += 2 * removed
            routed_fp16_b += rf
            routed_comp_b += rc
            routed_weights += rw
            if mod.shared_expert is not None:
                sf, sc, sw = _module_storage_breakdown(mod.shared_expert)
                shared_fp16_b += sf
                shared_comp_b += sc
                shared_weights += sw

    all_exp_fp16_b = routed_fp16_b + shared_fp16_b
    all_exp_comp_b = routed_comp_b + shared_comp_b
    all_exp_weights = routed_weights + shared_weights

    gib = float(1024**3)
    est_fp16_gb = fp16_total_bytes / gib
    q1moe_gb = total_bytes / gib
    saved_gb = max(fp16_total_bytes - total_bytes, 0) / gib
    tot_comp_pct = ((1.0 - (total_bytes / fp16_total_bytes)) * 100.0) if fp16_total_bytes > 0 else 0.0
    tot_comp_ratio = (fp16_total_bytes / total_bytes) if total_bytes > 0 else 1.0

    r_fp16_gb = routed_fp16_b / gib
    r_comp_gb = routed_comp_b / gib
    r_saved_gb = max(routed_fp16_b - routed_comp_b, 0) / gib
    r_bpw = (routed_comp_b * 8.0 / routed_weights) if routed_weights > 0 else 16.0
    r_pct = ((1.0 - (routed_comp_b / routed_fp16_b)) * 100.0) if routed_fp16_b > 0 else 0.0
    r_ratio = (routed_fp16_b / routed_comp_b) if routed_comp_b > 0 else 1.0

    a_fp16_gb = all_exp_fp16_b / gib
    a_comp_gb = all_exp_comp_b / gib
    a_saved_gb = max(all_exp_fp16_b - all_exp_comp_b, 0) / gib
    a_bpw = (all_exp_comp_b * 8.0 / all_exp_weights) if all_exp_weights > 0 else 16.0
    a_pct = ((1.0 - (all_exp_comp_b / all_exp_fp16_b)) * 100.0) if all_exp_fp16_b > 0 else 0.0
    a_ratio = (all_exp_fp16_b / all_exp_comp_b) if all_exp_comp_b > 0 else 1.0

    return {
        "estimated_fp16_gb": est_fp16_gb,
        "q1moe_storage_gb": q1moe_gb,
        "compressed_saved_gb": saved_gb,
        "total_compression_pct": tot_comp_pct,
        "total_compression_ratio": tot_comp_ratio,
        "ternary_effective_bpw": bpw,
        "ternary_weight_count": float(ternary_weights),
        "routed_experts_fp16_gb": r_fp16_gb,
        "routed_experts_compressed_gb": r_comp_gb,
        "routed_experts_saved_gb": r_saved_gb,
        "routed_experts_bpw": r_bpw,
        "routed_experts_compression_pct": r_pct,
        "routed_experts_compression_ratio": r_ratio,
        "all_experts_fp16_gb": a_fp16_gb,
        "all_experts_compressed_gb": a_comp_gb,
        "all_experts_saved_gb": a_saved_gb,
        "all_experts_bpw": a_bpw,
        "all_experts_compression_pct": a_pct,
        "all_experts_compression_ratio": a_ratio,
    }


def compression_pct_ratio(original_gb: float, compressed_gb: float) -> Tuple[float, float]:
    """(reduction %, ratio) of compressed vs original size, 0/1 when undefined."""
    pct = ((1.0 - (compressed_gb / original_gb)) * 100.0) if original_gb > 0 else 0.0
    ratio = (original_gb / compressed_gb) if compressed_gb > 0 else 1.0
    return pct, ratio


def format_compression_summary(stats: Dict[str, Any], gguf_bytes: Optional[int] = None) -> str:
    """Format model & expert compression sizes and rates into a readable summary."""
    gib = float(1024**3)
    orig_gb = float(stats.get("estimated_fp16_gb", 0.0))
    comp_gb = float(stats.get("q1moe_storage_gb", 0.0))
    tot_pct = float(stats.get("total_compression_pct", 0.0))
    tot_ratio = float(stats.get("total_compression_ratio", 1.0))

    r_orig = float(stats.get("routed_experts_fp16_gb", 0.0))
    r_comp = float(stats.get("routed_experts_compressed_gb", 0.0))
    r_pct = float(stats.get("routed_experts_compression_pct", 0.0))
    r_ratio = float(stats.get("routed_experts_compression_ratio", 1.0))
    r_bpw = float(stats.get("routed_experts_bpw", 16.0))

    a_orig = float(stats.get("all_experts_fp16_gb", 0.0))
    a_comp = float(stats.get("all_experts_compressed_gb", 0.0))
    a_pct = float(stats.get("all_experts_compression_pct", 0.0))
    a_ratio = float(stats.get("all_experts_compression_ratio", 1.0))

    lines = [
        "[q1moe] === Compression Summary ===",
        f"[q1moe] Total Model (FP16 -> Q1MoE) : {orig_gb:.2f} GiB -> {comp_gb:.2f} GiB | Compression Taxa: {tot_pct:.2f}% ({tot_ratio:.2f}x)",
        f"[q1moe] Routed Experts Compressed   : {r_orig:.2f} GiB -> {r_comp:.2f} GiB | Expert Taxa: {r_pct:.2f}% ({r_ratio:.2f}x @ {r_bpw:.2f} bpw)",
        f"[q1moe] All Experts (Routed+Shared) : {a_orig:.2f} GiB -> {a_comp:.2f} GiB | Compression Taxa: {a_pct:.2f}% ({a_ratio:.2f}x)",
    ]
    if gguf_bytes is not None and gguf_bytes > 0:
        gguf_gb = gguf_bytes / gib
        g_pct, g_ratio = compression_pct_ratio(orig_gb, gguf_gb)
        lines.append(
            f"[q1moe] Exported GGUF Size          : {gguf_gb:.2f} GiB | GGUF Compression Taxa: {g_pct:.2f}% ({g_ratio:.2f}x)"
        )
    return "\n".join(lines)


LM_HEAD_TAG = "lm_head"


def _round_dense_weights(model: nn.Module) -> None:
    """Round frozen Q4_0 weights only after the full-precision teacher pass."""
    from q1moe.quant.q4_0 import round_q4_0_

    modules = [model.get_input_embeddings(), model.get_output_embeddings()]
    for layer in find_decoder_layers(model):
        attn = getattr(layer, "self_attn", None)
        modules.extend(getattr(attn, name, None) for name in ("q_proj", "k_proj", "v_proj", "o_proj"))
    for module in modules:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            round_q4_0_(module.weight)


def _quantize_lm_head(model: nn.Module, cfg: Q1MoEConfig) -> None:
    """Ternary output head (untied heads only: a tied head shares its matrix with the embedding table)."""
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear):
        return
    if getattr(getattr(model, "config", None), "tie_word_embeddings", False):
        warnings.warn("quantize_lm_head skipped: the output head is tied to the token embeddings.", stacklevel=2)
        cfg.ternary.quantize_lm_head = False
        return
    model.lm_head = TernaryG128Linear.from_linear(head, cfg.ternary, LM_HEAD_TAG)


def _quantize_attention(layer: nn.Module, layer_idx: int, cfg: Q1MoEConfig) -> None:
    attn = getattr(layer, "self_attn", None)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        proj = getattr(attn, name, None)
        if isinstance(proj, nn.Linear):
            setattr(attn, name, TernaryG128Linear.from_linear(proj, cfg.ternary, f"L{layer_idx}.attn.{name}"))


def convert_moe_model(
    model: nn.Module,
    cfg: Q1MoEConfig,
    calibration_batches: Optional[List[torch.Tensor]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Convert any HuggingFace/PyTorch MoE model in-place into a Q1MoE Ternary+MoE+++TC-MoE model."""
    model._q1moe_base_bytes = 2 * sum(p.numel() for p in model.parameters())
    specs = inspect_moe_model(model)
    if not specs:
        raise ValueError("No MoE layers discovered on the supplied model.")

    profiler: Optional[MCMoEProfiler] = None
    bit_allocation: Dict[Tuple[int, int], str] = {}
    profiles_summary: Dict[str, Any] = {}

    if calibration_batches and cfg.mc_moe.enabled:
        profiler = MCMoEProfiler()
        profiler.attach(specs)
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device
        with torch.no_grad():
            for batch in calibration_batches:
                model(input_ids=batch.to(device), use_cache=False)
        profiler.clear()
        profiles = profiler.build_profiles(
            specs,
            hadamard_rotation=cfg.ternary.hadamard_rotation,
            group_size=cfg.ternary.group_size,
        )
        bit_allocation = solve_pmq_bit_allocation(profiles, target_avg_bits=cfg.mc_moe.target_avg_bits)
        if "int4_g128" in bit_allocation.values():
            warnings.warn(
                "MC-MoE selected int4_g128, which is not implemented; those experts use ternary g128.",
                stacklevel=2,
            )
        profiles_summary = {
            "num_experts_profiled": len(profiles),
            "mean_recon_rel_error": sum(p.recon_rel_error for p in profiles) / max(len(profiles), 1),
            "protected_fp16_experts": sum(1 for v in bit_allocation.values() if v == "fp16"),
        }
        if was_training:
            model.train()

    blocks: List[Q1MoESparseBlock] = []
    for spec in specs:
        block = _convert_single_moe_layer(spec, cfg, profiler=profiler, bit_allocation=bit_allocation)
        blocks.append(block)
        setattr(spec.layer_module, spec.moe_attr_name, block)

    if cfg.ternary.quantize_attention:
        for layer_idx, layer in enumerate(find_decoder_layers(model)):
            _quantize_attention(layer, layer_idx, cfg)
    if cfg.ternary.quantize_lm_head:
        _quantize_lm_head(model, cfg)
    if cfg.ternary.q4_dense:
        _round_dense_weights(model)

    install_runtime_tracker(model, blocks)
    stats = model_storage_stats(model)
    report: Dict[str, Any] = {
        "num_moe_layers": len(specs),
        "num_ffn_experts_per_layer": specs[0].num_experts,
        "top_k": specs[0].top_k,
        "hidden_size": specs[0].hidden_size,
        "moe_intermediate_size": blocks[0].experts[0].gate_proj.out_features,
        "zero_experts_per_layer": cfg.moe_pp.total_zero_experts,
        "tc_moe_enabled": cfg.tc_moe.enabled,
        "mc_moe_profile": profiles_summary,
        **stats,
    }
    return model, report


def save_converted_q1moe_checkpoint(
    model: nn.Module,
    cfg: Q1MoEConfig,
    output_dir: str | Path,
    hf_config: Optional[Any] = None,
) -> Path:
    """Save converted Q1MoE model state_dict, q1moe_config.json, and HF config."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Auto-Feedback tunes ODP per layer; these plain attributes are not part of the state_dict.
    blocks = [m for m in model.modules() if isinstance(m, Q1MoESparseBlock)]
    if blocks:
        cfg.mc_moe.layer_odp_thresholds = {str(b.layer_idx): float(b.odp_threshold) for b in blocks}
    cfg.save(out / "q1moe_config.json")
    if hf_config is not None and hasattr(hf_config, "save_pretrained"):
        hf_config.save_pretrained(out)
    elif getattr(model, "config", None) is not None and hasattr(model.config, "save_pretrained"):
        model.config.save_pretrained(out)
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        try:
            gen_cfg.save_pretrained(out)
        except ValueError as exc:  # transformers refuses to save configs that fail validation
            warnings.warn(f"generation_config.json not saved: {exc}", stacklevel=2)
    torch.save(model.state_dict(), out / "q1moe_model.pt")
    return out


def _empty_ternary(
    in_features: int, out_features: int, layer_tag: str, cfg: Q1MoEConfig, bias: bool = False
) -> TernaryG128Linear:
    """Empty TernaryG128Linear shell with the config's rotation/sign settings."""
    t = cfg.ternary
    return TernaryG128Linear(
        in_features,
        out_features,
        bias=bias,
        group_size=t.group_size,
        hadamard_rotation=t.hadamard_rotation,
        layer_tag=layer_tag,
        seed=t.seed,
        ste_mode=t.ste_mode,
        random_signs=t.random_signs,
        sign_scope=t.sign_scope,
    )


def match_saved_dense_projections(model: nn.Module, saved_keys: Iterable[str]) -> None:
    """Swap ternary shells for dense nn.Linear wherever the saved state holds a dense weight.

    Mixed-precision conversion keeps protected experts dense, but loader shells start all-ternary.
    Also allocates latent_weight shells for layers saved with live STE latents (ternary.ste_mode).
    """
    keys = set(saved_keys)
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, TernaryG128Linear):
            continue
        if f"{name}.latent_weight" in keys:
            mod.latent_weight = nn.Parameter(
                torch.empty((mod.out_features, mod.in_features), device="meta"), requires_grad=False
            )
            mod.ste_mode = True
        if f"{name}.weight" not in keys or f"{name}.packed_trits" in keys:
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        dense = nn.Linear(mod.in_features, mod.out_features, bias=f"{name}.bias" in keys, device="meta")
        setattr(parent, attr, dense)


def _initial_odp_threshold(cfg: Q1MoEConfig, layer_idx: int) -> float:
    """Per-layer ODP threshold saved by Auto-Feedback, else the global config value."""
    if not cfg.mc_moe.enabled:
        return 0.0
    per_layer = cfg.mc_moe.layer_odp_thresholds or {}
    return float(per_layer.get(str(layer_idx), cfg.mc_moe.odp_threshold))


def build_empty_moe_layer_shell(spec: MoELayerSpec, cfg: Q1MoEConfig) -> Q1MoESparseBlock:
    """Build an empty Q1MoESparseBlock shell for zero-OOM checkpoint loading."""
    width = cfg.ternary.routed_width or spec.moe_intermediate_size
    experts = nn.ModuleList()
    for e_idx in range(spec.num_experts):
        tag = f"L{spec.layer_idx}.E{e_idx}"
        experts.append(
            SwiGLUBundleExpert(
                _empty_ternary(spec.hidden_size, width, f"{tag}.gate", cfg),
                _empty_ternary(spec.hidden_size, width, f"{tag}.up", cfg),
                _empty_ternary(width, spec.hidden_size, f"{tag}.down", cfg),
            )
        )

    shared_exp = None
    if spec.shared_expert_attr is not None:
        raw_shared = getattr(spec.moe_module, spec.shared_expert_attr)
        if hasattr(raw_shared, "gate_proj"):
            sh_inter = int(raw_shared.gate_proj.out_features)
            if cfg.ternary.quantize_shared_experts:
                tag = f"L{spec.layer_idx}.shexp"
                shared_exp = SwiGLUBundleExpert(
                    _empty_ternary(spec.hidden_size, sh_inter, f"{tag}.gate", cfg),
                    _empty_ternary(spec.hidden_size, sh_inter, f"{tag}.up", cfg),
                    _empty_ternary(sh_inter, spec.hidden_size, f"{tag}.down", cfg),
                )
            else:
                shared_exp = raw_shared

    shared_gate = nn.Linear(spec.hidden_size, 1, bias=False) if spec.shared_expert_gate_attr else None
    zero_experts, zero_types = build_zero_computation_experts(spec.hidden_size, cfg.moe_pp)
    router = HeteroTernaryRouter(
        hidden_size=spec.hidden_size,
        num_ffn_experts=spec.num_experts,
        top_k=spec.top_k,
        norm_topk_prob=spec.norm_topk_prob,
        layer_idx=spec.layer_idx,
        moe_pp_cfg=cfg.moe_pp,
        tc_cfg=cfg.tc_moe,
        pretrained_gate_weight=torch.zeros((spec.num_experts, spec.hidden_size), dtype=torch.float32),
    )
    block = Q1MoESparseBlock(
        layer_idx=spec.layer_idx,
        hidden_size=spec.hidden_size,
        experts=experts,
        router=router,
        zero_experts=zero_experts,
        zero_expert_types=zero_types,
        shared_expert=shared_exp,
        shared_expert_gate=shared_gate,
        merge_opposite_signs=cfg.tc_moe.merge_opposite_signs,
        return_tuple=spec.mlp_returns_tuple,
        odp_threshold=_initial_odp_threshold(cfg, spec.layer_idx),
    )
    block._original_width = spec.moe_intermediate_size
    return block


def load_converted_q1moe_checkpoint(
    checkpoint_dir: str | Path,
    device: str = "cpu",
) -> Tuple[nn.Module, Q1MoEConfig]:
    """Reconstruct a converted Q1MoE model using meta-shell loading without FP32 OOM."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    ckpt = Path(checkpoint_dir)
    cfg = Q1MoEConfig.load(ckpt / "q1moe_config.json")
    hf_cfg = AutoConfig.from_pretrained(ckpt)

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(hf_cfg)
    model._q1moe_base_bytes = 2 * sum(p.numel() for p in model.parameters())

    specs = inspect_moe_model(model)
    blocks = []
    for spec in specs:
        block = build_empty_moe_layer_shell(spec, cfg)
        blocks.append(block)
        setattr(spec.layer_module, spec.moe_attr_name, block)

    state_dict = torch.load(ckpt / "q1moe_model.pt", map_location="cpu", weights_only=True)
    if cfg.ternary.quantize_attention and not any(
        ".self_attn." in key and key.endswith(".packed_trits") for key in state_dict
    ):
        # Older streaming converters saved dense attention despite this flag.
        cfg.ternary.quantize_attention = False
    if cfg.ternary.quantize_attention:
        for layer_idx, layer in enumerate(find_decoder_layers(model)):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(attn, proj_name, None)
                if isinstance(proj, nn.Linear):
                    setattr(
                        attn,
                        proj_name,
                        _empty_ternary(
                            proj.in_features,
                            proj.out_features,
                            f"L{layer_idx}.attn.{proj_name}",
                            cfg,
                            bias=proj.bias is not None,
                        ),
                    )

    head = getattr(model, "lm_head", None)
    if "lm_head.packed_trits" in state_dict and isinstance(head, nn.Linear):
        model.lm_head = _empty_ternary(head.in_features, head.out_features, LM_HEAD_TAG, cfg)

    match_saved_dense_projections(model, state_dict.keys())
    model.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict

    if getattr(hf_cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    materialize_meta_buffers(model, hf_cfg)
    install_runtime_tracker(model, blocks)
    attach_generation_config(model, ckpt if (ckpt / "generation_config.json").exists() else cfg.base_model_id)
    target_dev = resolve_device(device)
    return model.to(target_dev), cfg


def _reconcile_unfused_expert_keys(
    layer: nn.Module,
    stripped: Dict[str, torch.Tensor],
) -> None:
    """Pack unfused per-expert safetensors keys (Qwen/Mixtral) into fused 3D tensors if required."""
    for moe_attr in MOE_ATTR_CANDIDATES:
        moe_mod = getattr(layer, moe_attr, None)
        experts_mod = getattr(moe_mod, "experts", None) if moe_mod is not None else None
        if experts_mod is None or isinstance(experts_mod, nn.ModuleList) or not hasattr(experts_mod, "gate_up_proj"):
            continue
        if f"{moe_attr}.experts.gate_up_proj" in stripped:
            continue

        key_styles = [
            ("gate_proj", "up_proj", "down_proj"),
            ("w1", "w3", "w2"),
        ]
        matched_style = None
        for g_name, u_name, d_name in key_styles:
            if f"{moe_attr}.experts.0.{g_name}.weight" in stripped:
                matched_style = (g_name, u_name, d_name)
                break
        if matched_style is None:
            continue

        g_name, u_name, d_name = matched_style
        n_exp = int(experts_mod.gate_up_proj.shape[0])
        gu_list: List[torch.Tensor] = []
        dn_list: List[torch.Tensor] = []
        for e_idx in range(n_exp):
            g_w = stripped.pop(f"{moe_attr}.experts.{e_idx}.{g_name}.weight")
            u_w = stripped.pop(f"{moe_attr}.experts.{e_idx}.{u_name}.weight")
            d_w = stripped.pop(f"{moe_attr}.experts.{e_idx}.{d_name}.weight")
            gu_list.append(torch.cat([g_w, u_w], dim=0))
            dn_list.append(d_w)

        gu_stacked = torch.stack(gu_list, dim=0)
        dn_stacked = torch.stack(dn_list, dim=0)
        if experts_mod.gate_up_proj.shape[1:] != gu_stacked.shape[1:]:
            gu_stacked = gu_stacked.transpose(1, 2).contiguous()
        if experts_mod.down_proj.shape[1:] != dn_stacked.shape[1:]:
            dn_stacked = dn_stacked.transpose(1, 2).contiguous()
        stripped[f"{moe_attr}.experts.gate_up_proj"] = gu_stacked
        stripped[f"{moe_attr}.experts.down_proj"] = dn_stacked


def _build_streaming_causal_masks(
    hf_cfg: Any,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """Build causal masks compatible with transformers 5.x and 4.x decoder layers."""
    try:
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        mask_kwargs = {
            "config": hf_cfg,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": position_ids,
        }
        return {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
    except Exception:
        seq_len = inputs_embeds.shape[1]
        dtype = inputs_embeds.dtype
        dev = inputs_embeds.device
        mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=dev, dtype=dtype)
        mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)
        if attention_mask is not None:
            pad_mask = (1.0 - attention_mask.to(dtype)).unsqueeze(1).unsqueeze(2) * torch.finfo(dtype).min
            mask = mask + pad_mask
        return {"full_attention": mask, "sliding_attention": mask}


def stream_convert_hf_checkpoint(
    model_id_or_path: str,
    output_dir: str | Path,
    cfg: Q1MoEConfig,
    device: str = "cpu",
    cache_dir: Optional[str] = None,
    calibration_batches: Optional[List[torch.Tensor]] = None,
    calibration_masks: Optional[List[torch.Tensor]] = None,
    return_teacher_cache: bool = False,
    teacher_topk: int = 128,
    evict_shards: bool = True,
    verbose: bool = True,
) -> Any:
    """Stream-convert a large HF safetensors MoE checkpoint layer-by-layer without full FP16 OOM."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    from q1moe.losses.moe_losses import perplexity_from_nll
    from q1moe.pipelines.teacher_cache import (
        TeacherDistillationCache, calibration_indices, topk_logits_and_ce, topk_probability_mass,
    )

    if cfg.mc_moe.enabled and cfg.mc_moe.target_avg_bits != 1.75:
        warnings.warn(
            "Streaming conversion uses ternary g128 for every routed expert; "
            f"MC-MoE target_avg_bits={cfg.mc_moe.target_avg_bits} is not applied.",
            stacklevel=2,
        )

    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    target_dev = resolve_device(device)
    fit_rows = None
    if cfg.ternary.calibrate_experts and calibration_batches and target_dev.type != "xla":
        mask = (
            torch.cat(calibration_masks).cpu().bool() if calibration_masks is not None
            else torch.ones_like(torch.cat(calibration_batches), device="cpu", dtype=torch.bool)
        )
        train, _ = calibration_indices(len(mask), cfg.auto_feedback.validation_samples)
        # Use the same chat split as Auto-Feedback, and never fit padding positions.
        row, col = mask[train].nonzero(as_tuple=True)
        fit_rows = (train[row] * mask.shape[1] + col).to(target_dev)
        if verbose:
            print(f"[q1moe] Calibrating experts on {len(fit_rows)} tokens from {len(train)} training chats.", flush=True)
    source = ShardSource(
        model_id_or_path,
        cache_dir=cache_dir,
        staging_dir=out_dir_path / "_shard_cache",
        evict_shards=evict_shards,
        verbose=verbose,
    )

    try:
        hf_cfg = AutoConfig.from_pretrained(source.local_dir)

        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(hf_cfg)
        model._q1moe_base_bytes = 2 * sum(p.numel() for p in model.parameters())
        attach_generation_config(model, source.local_dir)

        layers = find_decoder_layers(model)
        num_layers = len(layers)

        # 1. Materialize non-layer weights (embeddings, final norm, lm_head)
        non_layer_tensors = source.load_non_layer_tensors(device="cpu")
        if "lm_head.weight" not in non_layer_tensors and "model.embed_tokens.weight" in non_layer_tensors:
            non_layer_tensors["lm_head.weight"] = non_layer_tensors["model.embed_tokens.weight"]

        model.load_state_dict(non_layer_tensors, strict=False, assign=True)
        if getattr(hf_cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
            model.tie_weights()
        materialize_meta_buffers(model, hf_cfg)
        del non_layer_tensors
        source.release_stage(0)

        # Prepare optional single-pass streaming teacher hidden states on device
        inner_model = getattr(model, "model", model)
        calib_h: Optional[List[torch.Tensor]] = None
        pos_ids_list: List[torch.Tensor] = []
        pos_embs_list: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        causal_masks_list: List[Dict[str, Optional[torch.Tensor]]] = []
        if calibration_batches:
            calib_h = []
            embed = inner_model.embed_tokens.to(target_dev)
            rotary = getattr(inner_model, "rotary_emb", None)
            if rotary is not None:
                rotary.to(target_dev)
            with torch.no_grad():
                for b_i, batch in enumerate(calibration_batches):
                    b_dev = batch.to(target_dev)
                    m_dev = calibration_masks[b_i].to(target_dev) if calibration_masks is not None else None
                    h = embed(b_dev)
                    pos_ids = torch.arange(h.shape[1], device=target_dev).unsqueeze(0)
                    pos_emb = rotary(h, pos_ids) if rotary is not None else None
                    masks = _build_streaming_causal_masks(hf_cfg, h, pos_ids, attention_mask=m_dev)
                    calib_h.append(h)
                    pos_ids_list.append(pos_ids)
                    pos_embs_list.append(pos_emb)
                    causal_masks_list.append(masks)
            mark_step_if_xla(target_dev)
            embed.to("cpu")
            if rotary is not None:
                rotary.to("cpu")

        streamed_blocks: List[Q1MoESparseBlock] = []

        # 2. Stream layer-by-layer: load 1 layer -> optional teacher forward + profile -> convert -> free FP16
        for l_idx in range(num_layers):
            t_layer = time.perf_counter()
            prefix = f"model.layers.{l_idx}."
            layer_tensors = source.load_prefix_tensors(prefix, device=target_dev)
            if not layer_tensors:
                prefix = f"layers.{l_idx}."
                layer_tensors = source.load_prefix_tensors(prefix, device=target_dev)

            stripped = {k[len(prefix) :]: v for k, v in layer_tensors.items()}
            _reconcile_unfused_expert_keys(layers[l_idx], stripped)

            layers[l_idx].load_state_dict(stripped, strict=False, assign=True)
            del layer_tensors, stripped

            temp_wrapper = nn.Module()
            temp_wrapper.layers = nn.ModuleList([layers[l_idx]])
            temp_wrapper.config = hf_cfg
            specs = inspect_moe_model(temp_wrapper)

            layer_profiler: Optional[MCMoEProfiler] = None
            moe_inputs: List[torch.Tensor] = []
            if calib_h is not None:
                layers[l_idx].eval()
                if specs and cfg.mc_moe.enabled:
                    specs[0].layer_idx = l_idx
                    layer_profiler = MCMoEProfiler()
                    layer_profiler.attach(specs)
                layer_type = (
                    hf_cfg.layer_types[l_idx]
                    if hasattr(hf_cfg, "layer_types") and l_idx < len(hf_cfg.layer_types)
                    else "full_attention"
                )

                def capture_inputs(_mod, args, kwargs):
                    x = args[0] if args else kwargs["hidden_states"]
                    moe_inputs.append(x.detach().reshape(-1, x.shape[-1]))

                capture = (
                    specs[0].moe_module.register_forward_pre_hook(capture_inputs, with_kwargs=True)
                    if specs and fit_rows is not None else nullcontext()
                )
                with torch.no_grad(), capture:
                    for b_i in range(len(calib_h)):
                        layer_kwargs: Dict[str, Any] = {
                            "attention_mask": causal_masks_list[b_i].get(layer_type),
                            "position_ids": pos_ids_list[b_i],
                            "use_cache": False,
                        }
                        if pos_embs_list[b_i] is not None:
                            layer_kwargs["position_embeddings"] = pos_embs_list[b_i]
                        out_h = layers[l_idx](calib_h[b_i], **layer_kwargs)
                        calib_h[b_i] = out_h[0] if isinstance(out_h, tuple) else out_h
                mark_step_if_xla(target_dev)
                if layer_profiler is not None:
                    layer_profiler.clear()

            n_exp_conv = 0
            if specs:
                spec = specs[0]
                spec.layer_idx = l_idx
                n_exp_conv = spec.num_experts
                samples = torch.cat(moe_inputs).index_select(0, fit_rows) if moe_inputs else None
                moe_inputs.clear()
                block = _convert_single_moe_layer(spec, cfg, profiler=layer_profiler, samples=samples)
                del samples
                streamed_blocks.append(block)
                setattr(layers[l_idx], spec.moe_attr_name, block)
                del spec
            del specs  # Do not keep the replaced MoE weights on device into the next layer.

            if cfg.ternary.quantize_attention:
                _quantize_attention(layers[l_idx], l_idx, cfg)
            layers[l_idx].to("cpu")
            source.release_stage(l_idx + 1)
            empty_device_cache(target_dev)

            if verbose:
                dt = time.perf_counter() - t_layer
                print(
                    f"[q1moe] [Layer {l_idx + 1}/{num_layers}] Converted {n_exp_conv} experts -> Ternary g128 ({dt:.2f}s)",
                    flush=True,
                )

        teacher_cache: Optional[TeacherDistillationCache] = None
        if return_teacher_cache and calib_h is not None and calibration_batches is not None:
            norm_mod = getattr(inner_model, "norm", None)
            lm_head = model.lm_head
            if norm_mod is not None:
                norm_mod.to(target_dev)
            lm_head.to(target_dev)
            all_ids: List[torch.Tensor] = []
            all_masks: List[torch.Tensor] = []
            all_vals: List[torch.Tensor] = []
            all_idx: List[torch.Tensor] = []
            all_mass: List[torch.Tensor] = []
            all_nll: List[torch.Tensor] = []
            total_tokens = 0
            with torch.no_grad():
                for b_i, (ids, h) in enumerate(zip(calibration_batches, calib_h)):
                    mask = (
                        calibration_masks[b_i].to(target_dev)
                        if calibration_masks is not None
                        else torch.ones_like(ids, dtype=torch.long, device=target_dev)
                    )
                    h_norm = norm_mod(h) if norm_mod is not None else h
                    logits = lm_head(h_norm)
                    ids_dev = ids.to(logits.device)
                    vals, idx, loss_t, shift_toks_t = topk_logits_and_ce(
                        logits, ids_dev, mask, teacher_topk, per_sequence=True,
                    )
                    mass = topk_probability_mass(logits, vals)
                    mark_step_if_xla(target_dev)
                    all_nll.append(loss_t.cpu())
                    total_tokens += int(shift_toks_t.sum().item())
                    all_ids.append(ids.cpu())
                    all_masks.append(mask.cpu())
                    all_vals.append(vals.half().cpu())
                    all_idx.append(idx.int().cpu())
                    all_mass.append(mass.cpu())
            if norm_mod is not None:
                norm_mod.to("cpu")
            lm_head.to("cpu")
            sequence_nll = torch.cat(all_nll)
            baseline_ppl = perplexity_from_nll(sequence_nll.double().sum().item(), total_tokens)
            teacher_cache = TeacherDistillationCache(
                input_ids=torch.cat(all_ids, dim=0),
                topk_logits=torch.cat(all_vals, dim=0),
                topk_indices=torch.cat(all_idx, dim=0),
                topk_mass=torch.cat(all_mass, dim=0),
                sequence_nll=sequence_nll,
                baseline_ppl=baseline_ppl,
                attention_mask=torch.cat(all_masks, dim=0),
            )

        if cfg.ternary.quantize_lm_head:
            _quantize_lm_head(model, cfg)  # after the teacher cache: its logits use the full-precision head
        if cfg.ternary.q4_dense:
            _round_dense_weights(model)
        install_runtime_tracker(model, streamed_blocks)
        stats = model_storage_stats(model)
        out_path = save_converted_q1moe_checkpoint(model, cfg, output_dir, hf_config=hf_cfg)
        report: Dict[str, Any] = {
            "checkpoint_dir": str(out_path),
            "num_layers_streamed": num_layers,
            **stats,
        }
        if return_teacher_cache:
            return model, report, teacher_cache
        return model, report
    finally:
        if evict_shards and source.is_remote and source.staging_dir.exists():
            shutil.rmtree(source.staging_dir, ignore_errors=True)
        source.cleanup()
