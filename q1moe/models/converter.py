"""Model-agnostic converter and zero-OOM safetensors streaming converter for Q1MoE."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open

from q1moe.config import Q1MoEConfig
from q1moe.device import (
    empty_device_cache,
    mark_step_if_xla,
    resolve_device,
    safetensors_open_device,
)
from q1moe.models.inspector import MoELayerSpec, find_decoder_layers, inspect_moe_model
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
        self._latest_logits: Optional[torch.Tensor] = None

    @property
    def prev_router_logits(self) -> Optional[torch.Tensor]:
        return self._latest_logits

    @property
    def router_outputs(self) -> List[RouterOutput]:
        return [self._router_outputs_by_layer[idx] for idx in sorted(self._router_outputs_by_layer)]

    def reset(self) -> None:
        self._layer_logits.clear()
        self._router_outputs_by_layer.clear()
        self._latest_logits = None

    def get_prev_logits(self, layer_idx: int) -> Optional[torch.Tensor]:
        return self._layer_logits.get(layer_idx - 1)

    def record(self, layer_idx: int, router_out: RouterOutput, detach_prev: bool = True) -> None:
        # Idempotent under gradient-checkpointing backward recomputation: preserve forward
        # router outputs and per-layer logits so recomputed tensors match forward metadata.
        if layer_idx in self._layer_logits:
            return
        detached = router_out.logits.detach()
        self._layer_logits[layer_idx] = detached
        self._router_outputs_by_layer[layer_idx] = router_out
        self._latest_logits = detached if detach_prev else router_out.logits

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


def _attach_tracker_reset_hook(model: nn.Module, tracker: Q1MoERuntimeTracker) -> None:
    if getattr(model, "_q1moe_reset_hook", None) is not None:
        model._q1moe_reset_hook.remove()
    handle = model.register_forward_pre_hook(lambda _mod, _args, _kwargs=None: tracker.reset())
    model._q1moe_reset_hook = handle
    model.q1moe_tracker = tracker


def _extract_linear_from_tensor(
    weight_2d: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> nn.Linear:
    out_f, in_f = weight_2d.shape
    lin = nn.Linear(in_f, out_f, bias=bias is not None, device=weight_2d.device, dtype=weight_2d.dtype)
    with torch.no_grad():
        lin.weight.copy_(weight_2d)
        if bias is not None and lin.bias is not None:
            lin.bias.copy_(bias)
    return lin


def _convert_single_moe_layer(
    spec: MoELayerSpec,
    cfg: Q1MoEConfig,
    profiler: Optional[MCMoEProfiler] = None,
    bit_allocation: Optional[Dict[Tuple[int, int], str]] = None,
) -> Q1MoESparseBlock:
    moe_mod = spec.moe_module
    router_mod = getattr(moe_mod, spec.router_attr)
    experts_mod = getattr(moe_mod, spec.experts_attr)
    device = next(moe_mod.parameters()).device

    converted_experts = nn.ModuleList()
    all_ternary = all(
        (bit_allocation or {}).get((spec.layer_idx, e_idx), "ternary_g128") != "fp16"
        for e_idx in range(spec.num_experts)
    )

    if spec.is_fused_3d_experts:
        gate_up = experts_mod.gate_up_proj.detach()
        down = experts_mod.down_proj.detach()
        # Handle both [E, 2*I, D] and [E, D, 2*I]
        transposed_gu = gate_up.shape[1] == spec.hidden_size and gate_up.shape[2] != spec.hidden_size
        transposed_dn = down.shape[1] == spec.moe_intermediate_size and down.shape[2] != spec.moe_intermediate_size

        if all_ternary:
            gu_3d = gate_up.transpose(1, 2) if transposed_gu else gate_up
            w_gate_3d = gu_3d[:, : spec.moe_intermediate_size, :].contiguous()
            w_up_3d = gu_3d[:, spec.moe_intermediate_size :, :].contiguous()
            w_down_3d = (down.transpose(1, 2) if transposed_dn else down).contiguous()
            act_diags = [
                profiler.get_act_sq_diag(spec.layer_idx, e_idx) if profiler is not None else None
                for e_idx in range(spec.num_experts)
            ]
            g_mods = TernaryG128Linear.from_batched_3d(
                w_gate_3d,
                cfg.ternary,
                [f"L{spec.layer_idx}.E{e_idx}.gate" for e_idx in range(spec.num_experts)],
                act_diags,
            )
            u_mods = TernaryG128Linear.from_batched_3d(
                w_up_3d,
                cfg.ternary,
                [f"L{spec.layer_idx}.E{e_idx}.up" for e_idx in range(spec.num_experts)],
                act_diags,
            )
            d_mods = TernaryG128Linear.from_batched_3d(
                w_down_3d,
                cfg.ternary,
                [f"L{spec.layer_idx}.E{e_idx}.down" for e_idx in range(spec.num_experts)],
                None,
            )
            for g_m, u_m, d_m in zip(g_mods, u_mods, d_mods):
                converted_experts.append(SwiGLUBundleExpert(g_m, u_m, d_m))
        else:
            for e_idx in range(spec.num_experts):
                act_diag = profiler.get_act_sq_diag(spec.layer_idx, e_idx) if profiler is not None else None
                gu_slice = gate_up[e_idx].t() if transposed_gu else gate_up[e_idx]
                w_gate = gu_slice[: spec.moe_intermediate_size]
                w_up = gu_slice[spec.moe_intermediate_size :]
                w_down = down[e_idx].t() if transposed_dn else down[e_idx]

                g_lin = _extract_linear_from_tensor(w_gate)
                u_lin = _extract_linear_from_tensor(w_up)
                d_lin = _extract_linear_from_tensor(w_down)

                fmt = (bit_allocation or {}).get((spec.layer_idx, e_idx), "ternary_g128")
                if fmt == "fp16":
                    converted_experts.append(SwiGLUBundleExpert(g_lin, u_lin, d_lin))
                else:
                    tag = f"L{spec.layer_idx}.E{e_idx}"
                    converted_experts.append(
                        SwiGLUBundleExpert(
                            TernaryG128Linear.from_linear(g_lin, cfg.ternary, f"{tag}.gate", act_diag),
                            TernaryG128Linear.from_linear(u_lin, cfg.ternary, f"{tag}.up", act_diag),
                            TernaryG128Linear.from_linear(d_lin, cfg.ternary, f"{tag}.down", None),
                        )
                    )
    else:
        no_bias = all(
            getattr(experts_mod[e_idx], spec.expert_proj_names[p]).bias is None
            for e_idx in range(spec.num_experts)
            for p in ("gate", "up", "down")
        )
        if all_ternary and no_bias:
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
            g_mods = TernaryG128Linear.from_batched_3d(
                w_gate_3d,
                cfg.ternary,
                [f"L{spec.layer_idx}.E{e_idx}.gate" for e_idx in range(spec.num_experts)],
                act_diags,
            )
            u_mods = TernaryG128Linear.from_batched_3d(
                w_up_3d,
                cfg.ternary,
                [f"L{spec.layer_idx}.E{e_idx}.up" for e_idx in range(spec.num_experts)],
                act_diags,
            )
            d_mods = TernaryG128Linear.from_batched_3d(
                w_down_3d,
                cfg.ternary,
                [f"L{spec.layer_idx}.E{e_idx}.down" for e_idx in range(spec.num_experts)],
                None,
            )
            for g_m, u_m, d_m in zip(g_mods, u_mods, d_mods):
                converted_experts.append(SwiGLUBundleExpert(g_m, u_m, d_m))
        else:
            for e_idx in range(spec.num_experts):
                exp = experts_mod[e_idx]
                act_diag = profiler.get_act_sq_diag(spec.layer_idx, e_idx) if profiler is not None else None
                g_lin = getattr(exp, spec.expert_proj_names["gate"])
                u_lin = getattr(exp, spec.expert_proj_names["up"])
                d_lin = getattr(exp, spec.expert_proj_names["down"])

                fmt = (bit_allocation or {}).get((spec.layer_idx, e_idx), "ternary_g128")
                if fmt == "fp16":
                    converted_experts.append(SwiGLUBundleExpert(g_lin, u_lin, d_lin))
                else:
                    tag = f"L{spec.layer_idx}.E{e_idx}"
                    converted_experts.append(
                        SwiGLUBundleExpert(
                            TernaryG128Linear.from_linear(g_lin, cfg.ternary, f"{tag}.gate", act_diag),
                            TernaryG128Linear.from_linear(u_lin, cfg.ternary, f"{tag}.up", act_diag),
                            TernaryG128Linear.from_linear(d_lin, cfg.ternary, f"{tag}.down", None),
                        )
                    )

    shared_exp = None
    if spec.shared_expert_attr is not None:
        raw_shared = getattr(moe_mod, spec.shared_expert_attr)
        if cfg.ternary.quantize_shared_experts and hasattr(raw_shared, "gate_proj"):
            tag = f"L{spec.layer_idx}.shexp"
            shared_exp = SwiGLUBundleExpert(
                TernaryG128Linear.from_linear(raw_shared.gate_proj, cfg.ternary, f"{tag}.gate"),
                TernaryG128Linear.from_linear(raw_shared.up_proj, cfg.ternary, f"{tag}.up"),
                TernaryG128Linear.from_linear(raw_shared.down_proj, cfg.ternary, f"{tag}.down"),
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

    return Q1MoESparseBlock(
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
        odp_threshold=cfg.mc_moe.odp_threshold if cfg.mc_moe.enabled else 0.0,
    )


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


def _model_storage_stats(model: nn.Module) -> Dict[str, float]:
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
    fp16_total_bytes = ternary_weights * 2 + max(other_params, 0) * 2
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
        g_pct = ((1.0 - (gguf_gb / orig_gb)) * 100.0) if orig_gb > 0 else 0.0
        g_ratio = (orig_gb / gguf_gb) if gguf_gb > 0 else 1.0
        lines.append(
            f"[q1moe] Exported GGUF Size          : {gguf_gb:.2f} GiB | GGUF Compression Taxa: {g_pct:.2f}% ({g_ratio:.2f}x)"
        )
    return "\n".join(lines)


def convert_moe_model(
    model: nn.Module,
    cfg: Q1MoEConfig,
    calibration_batches: Optional[List[torch.Tensor]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Convert any HuggingFace/PyTorch MoE model in-place into a Q1MoE Ternary+MoE+++TC-MoE model."""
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
        profiles_summary = {
            "num_experts_profiled": len(profiles),
            "mean_recon_rel_error": sum(p.recon_rel_error for p in profiles) / max(len(profiles), 1),
            "protected_fp16_experts": sum(1 for v in bit_allocation.values() if v == "fp16"),
        }
        if was_training:
            model.train()

    tracker = Q1MoERuntimeTracker()
    for spec in specs:
        block = _convert_single_moe_layer(spec, cfg, profiler=profiler, bit_allocation=bit_allocation)
        block._runtime_tracker = tracker
        setattr(spec.layer_module, spec.moe_attr_name, block)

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
                        TernaryG128Linear.from_linear(proj, cfg.ternary, f"L{layer_idx}.attn.{proj_name}"),
                    )

    _attach_tracker_reset_hook(model, tracker)
    stats = _model_storage_stats(model)
    report: Dict[str, Any] = {
        "num_moe_layers": len(specs),
        "num_ffn_experts_per_layer": specs[0].num_experts,
        "top_k": specs[0].top_k,
        "hidden_size": specs[0].hidden_size,
        "moe_intermediate_size": specs[0].moe_intermediate_size,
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
    cfg.save(out / "q1moe_config.json")
    if hf_config is not None and hasattr(hf_config, "save_pretrained"):
        hf_config.save_pretrained(out)
    elif getattr(model, "config", None) is not None and hasattr(model.config, "save_pretrained"):
        model.config.save_pretrained(out)
    torch.save(model.state_dict(), out / "q1moe_model.pt")
    return out


def _build_empty_moe_layer_shell(spec: MoELayerSpec, cfg: Q1MoEConfig) -> Q1MoESparseBlock:
    """Build an empty Q1MoESparseBlock shell for zero-OOM checkpoint loading."""
    experts = nn.ModuleList()
    for e_idx in range(spec.num_experts):
        tag = f"L{spec.layer_idx}.E{e_idx}"
        experts.append(
            SwiGLUBundleExpert(
                TernaryG128Linear(
                    spec.hidden_size,
                    spec.moe_intermediate_size,
                    bias=False,
                    group_size=cfg.ternary.group_size,
                    hadamard_rotation=cfg.ternary.hadamard_rotation,
                    layer_tag=f"{tag}.gate",
                    seed=cfg.ternary.seed,
                    ste_mode=cfg.ternary.ste_mode,
                ),
                TernaryG128Linear(
                    spec.hidden_size,
                    spec.moe_intermediate_size,
                    bias=False,
                    group_size=cfg.ternary.group_size,
                    hadamard_rotation=cfg.ternary.hadamard_rotation,
                    layer_tag=f"{tag}.up",
                    seed=cfg.ternary.seed,
                    ste_mode=cfg.ternary.ste_mode,
                ),
                TernaryG128Linear(
                    spec.moe_intermediate_size,
                    spec.hidden_size,
                    bias=False,
                    group_size=cfg.ternary.group_size,
                    hadamard_rotation=cfg.ternary.hadamard_rotation,
                    layer_tag=f"{tag}.down",
                    seed=cfg.ternary.seed,
                    ste_mode=cfg.ternary.ste_mode,
                ),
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
                    TernaryG128Linear(
                        spec.hidden_size,
                        sh_inter,
                        bias=False,
                        group_size=cfg.ternary.group_size,
                        hadamard_rotation=cfg.ternary.hadamard_rotation,
                        layer_tag=f"{tag}.gate",
                        seed=cfg.ternary.seed,
                        ste_mode=cfg.ternary.ste_mode,
                    ),
                    TernaryG128Linear(
                        spec.hidden_size,
                        sh_inter,
                        bias=False,
                        group_size=cfg.ternary.group_size,
                        hadamard_rotation=cfg.ternary.hadamard_rotation,
                        layer_tag=f"{tag}.up",
                        seed=cfg.ternary.seed,
                        ste_mode=cfg.ternary.ste_mode,
                    ),
                    TernaryG128Linear(
                        sh_inter,
                        spec.hidden_size,
                        bias=False,
                        group_size=cfg.ternary.group_size,
                        hadamard_rotation=cfg.ternary.hadamard_rotation,
                        layer_tag=f"{tag}.down",
                        seed=cfg.ternary.seed,
                        ste_mode=cfg.ternary.ste_mode,
                    ),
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
    return Q1MoESparseBlock(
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
        odp_threshold=cfg.mc_moe.odp_threshold if cfg.mc_moe.enabled else 0.0,
    )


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

    specs = inspect_moe_model(model)
    tracker = Q1MoERuntimeTracker()
    for spec in specs:
        block = _build_empty_moe_layer_shell(spec, cfg)
        block._runtime_tracker = tracker
        setattr(spec.layer_module, spec.moe_attr_name, block)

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
                        TernaryG128Linear(
                            proj.in_features,
                            proj.out_features,
                            bias=proj.bias is not None,
                            group_size=cfg.ternary.group_size,
                            hadamard_rotation=cfg.ternary.hadamard_rotation,
                            layer_tag=f"L{layer_idx}.attn.{proj_name}",
                            seed=cfg.ternary.seed,
                            ste_mode=cfg.ternary.ste_mode,
                        ),
                    )

    state_dict = torch.load(ckpt / "q1moe_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict

    if getattr(hf_cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    for mod in model.modules():
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and getattr(buf, "is_meta", False):
                if b_name == "inv_freq" and hasattr(mod, "rope_init_fn"):
                    inv_freq, _ = mod.rope_init_fn(hf_cfg, device="cpu")
                    mod.register_buffer("inv_freq", inv_freq, persistent=False)
                else:
                    mod.register_buffer(
                        b_name,
                        torch.zeros(buf.shape, dtype=buf.dtype, device="cpu"),
                        persistent=False,
                    )

    _attach_tracker_reset_hook(model, tracker)
    target_dev = resolve_device(device)
    return model.to(target_dev), cfg


_STAGE_LAYER_RE = re.compile(r"^(?:model\.layers|layers|transformer\.h)\.(\d+)\.")


class _ShardSource:
    """On-demand safetensors shard fetcher with HTTPS fallback and post-layer eviction."""

    def __init__(
        self,
        model_id_or_path: str,
        cache_dir: Optional[str] = None,
        staging_dir: Optional[Path] = None,
        evict_shards: bool = True,
        verbose: bool = True,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        self.repo_id = model_id_or_path
        self.cache_dir = cache_dir
        self.evict_shards = bool(evict_shards)
        self.verbose = bool(verbose)
        self.evicted_shards: List[str] = []

        p = Path(model_id_or_path)
        if p.exists():
            self.is_remote = False
            self.local_dir = p
            self.staging_dir = p
            self._owns_staging = False
        else:
            from huggingface_hub import snapshot_download

            self.is_remote = True
            if self.verbose:
                print(f"[q1moe] Fetching config & shard index for {model_id_or_path}...", flush=True)
            meta_dir = snapshot_download(
                repo_id=model_id_or_path,
                cache_dir=cache_dir,
                allow_patterns=["*.json", "tokenizer*", "*.tiktoken", "*.model"],
                ignore_patterns=["*.safetensors", "*.bin", "*.pt"],
            )
            self.local_dir = Path(meta_dir)
            if staging_dir is not None:
                self.staging_dir = Path(staging_dir)
                self.staging_dir.mkdir(parents=True, exist_ok=True)
                self._owns_staging = False
            else:
                self.staging_dir = Path(tempfile.mkdtemp(prefix="q1moe_shards_"))
                self._owns_staging = True

        index_path = self.local_dir / "model.safetensors.index.json"
        self.weight_map: Optional[Dict[str, str]] = None
        if index_path.exists():
            self.weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})

        self.shard_last_stage: Dict[str, int] = {}
        if self.weight_map is not None:
            for key, shard_name in self.weight_map.items():
                m = _STAGE_LAYER_RE.match(key)
                stage = (int(m.group(1)) + 1) if m else 0
                if stage > self.shard_last_stage.get(shard_name, -1):
                    self.shard_last_stage[shard_name] = stage
        else:
            local_shards = sorted(self.local_dir.glob("*.safetensors"))
            self.shard_names = [s.name for s in local_shards] if local_shards else ["model.safetensors"]

    def get_shard_path(self, shard_name: str) -> Path:
        if not self.is_remote:
            return self.local_dir / shard_name
        local_meta_candidate = self.local_dir / shard_name
        if local_meta_candidate.exists():
            return local_meta_candidate
        staged = self.staging_dir / shard_name
        if not staged.exists():
            from huggingface_hub import hf_hub_download

            if self.verbose:
                print(f"[q1moe] Fetching shard {shard_name}...", flush=True)
            hf_hub_download(
                repo_id=self.repo_id,
                filename=shard_name,
                local_dir=str(self.staging_dir),
                cache_dir=self.cache_dir,
            )
        return staged

    def load_non_layer_tensors(self, device: Any = "cpu") -> Dict[str, torch.Tensor]:
        target_dev = resolve_device(device)
        open_dev = safetensors_open_device(target_dev)
        tensors: Dict[str, torch.Tensor] = {}
        if self.weight_map is not None:
            needed: Dict[str, List[str]] = {}
            for key, shard_name in self.weight_map.items():
                if not _STAGE_LAYER_RE.match(key):
                    needed.setdefault(shard_name, []).append(key)
            for shard_name, keys in needed.items():
                with safe_open(self.get_shard_path(shard_name), framework="pt", device=open_dev) as f:
                    for k in keys:
                        t = f.get_tensor(k)
                        tensors[k] = t if target_dev.type == open_dev.split(":")[0] else t.to(target_dev)
        else:
            for shard_name in self.shard_names:
                with safe_open(self.get_shard_path(shard_name), framework="pt", device=open_dev) as f:
                    for k in f.keys():
                        if not _STAGE_LAYER_RE.match(k):
                            t = f.get_tensor(k)
                            tensors[k] = t if target_dev.type == open_dev.split(":")[0] else t.to(target_dev)
        return tensors

    def load_prefix_tensors(self, prefix: str, device: Any) -> Dict[str, torch.Tensor]:
        target_dev = resolve_device(device)
        open_dev = safetensors_open_device(target_dev)
        tensors: Dict[str, torch.Tensor] = {}
        if self.weight_map is not None:
            needed: Dict[str, List[str]] = {}
            for key, shard_name in self.weight_map.items():
                if key.startswith(prefix):
                    needed.setdefault(shard_name, []).append(key)
            for shard_name, keys in needed.items():
                with safe_open(self.get_shard_path(shard_name), framework="pt", device=open_dev) as f:
                    for k in keys:
                        t = f.get_tensor(k)
                        tensors[k] = t if target_dev.type == open_dev.split(":")[0] else t.to(target_dev)
        else:
            for shard_name in self.shard_names:
                with safe_open(self.get_shard_path(shard_name), framework="pt", device=open_dev) as f:
                    for k in f.keys():
                        if k.startswith(prefix):
                            t = f.get_tensor(k)
                            tensors[k] = t if target_dev.type == open_dev.split(":")[0] else t.to(target_dev)
        return tensors

    def release_stage(self, stage: int, force_evict: bool = False) -> None:
        if not (self.evict_shards and (self.is_remote or force_evict)):
            return
        if self.weight_map is None:
            return
        for shard_name in list(self.shard_last_stage.keys()):
            if stage >= self.shard_last_stage[shard_name]:
                target = (self.staging_dir if self.is_remote else self.local_dir) / shard_name
                if target.exists():
                    target.unlink()
                    self.evicted_shards.append(shard_name)
                self.shard_last_stage.pop(shard_name, None)

    def cleanup(self) -> None:
        if self._owns_staging and self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)


def _reconcile_unfused_expert_keys(
    layer: nn.Module,
    stripped: Dict[str, torch.Tensor],
) -> None:
    """Pack unfused per-expert safetensors keys (Qwen/Mixtral) into fused 3D tensors if required."""
    for moe_attr in ("mlp", "block_sparse_moe", "moe", "feed_forward"):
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
    import math
    import torch.nn.functional as F
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    from q1moe.pipelines.teacher_cache import TeacherDistillationCache

    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    target_dev = resolve_device(device)
    source = _ShardSource(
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

        layers = find_decoder_layers(model)
        num_layers = len(layers)

        # 1. Materialize non-layer weights (embeddings, final norm, lm_head)
        non_layer_tensors = source.load_non_layer_tensors(device="cpu")
        if "lm_head.weight" not in non_layer_tensors and "model.embed_tokens.weight" in non_layer_tensors:
            non_layer_tensors["lm_head.weight"] = non_layer_tensors["model.embed_tokens.weight"]

        model.load_state_dict(non_layer_tensors, strict=False, assign=True)
        if getattr(hf_cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
            model.tie_weights()
        # Materialize any remaining non-persistent meta buffers (e.g., rotary_emb.inv_freq)
        for mod in model.modules():
            for b_name, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and getattr(buf, "is_meta", False):
                    if b_name == "inv_freq" and hasattr(mod, "rope_init_fn"):
                        inv_freq, _ = mod.rope_init_fn(hf_cfg, device="cpu")
                        mod.register_buffer("inv_freq", inv_freq, persistent=False)
                    else:
                        mod.register_buffer(
                            b_name,
                            torch.zeros(buf.shape, dtype=buf.dtype, device="cpu"),
                            persistent=False,
                        )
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

        tracker = Q1MoERuntimeTracker()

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
                with torch.no_grad():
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
                block = _convert_single_moe_layer(spec, cfg, profiler=layer_profiler)
                block._runtime_tracker = tracker
                setattr(layers[l_idx], spec.moe_attr_name, block)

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
            total_nll = 0.0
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
                    k = min(int(teacher_topk), logits.shape[-1])
                    vals, idx = torch.topk(logits, k=k, dim=-1)
                    loss_t = None
                    shift_toks_t = None
                    if ids.shape[1] > 1:
                        shift_logits = logits[:, :-1, :].float()
                        shift_mask = mask[:, 1:].bool()
                        shift_labels = torch.where(
                            shift_mask,
                            ids[:, 1:].long().to(logits.device),
                            torch.full_like(ids[:, 1:].long().to(logits.device), -100),
                        )
                        loss_t = F.cross_entropy(
                            shift_logits.reshape(-1, shift_logits.shape[-1]),
                            shift_labels.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        shift_toks_t = shift_mask.sum()
                    mark_step_if_xla(target_dev)
                    if loss_t is not None and shift_toks_t is not None:
                        total_nll += float(loss_t.item())
                        total_tokens += int(shift_toks_t.item())
                    all_ids.append(ids.cpu())
                    all_masks.append(mask.cpu())
                    all_vals.append(vals.half().cpu())
                    all_idx.append(idx.int().cpu())
            if norm_mod is not None:
                norm_mod.to("cpu")
            lm_head.to("cpu")
            baseline_ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
            teacher_cache = TeacherDistillationCache(
                input_ids=torch.cat(all_ids, dim=0),
                topk_logits=torch.cat(all_vals, dim=0),
                topk_indices=torch.cat(all_idx, dim=0),
                baseline_ppl=baseline_ppl,
                attention_mask=torch.cat(all_masks, dim=0),
            )

        _attach_tracker_reset_hook(model, tracker)
        stats = _model_storage_stats(model)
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
