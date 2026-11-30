"""MC-MoE case study implementation: PMQ LP sensitivity profiler & Online Dynamic Pruning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from q1moe.quant.hadamard import apply_orthogonal_rotation, resolve_hadamard_block_size
from q1moe.quant.ternary_g128 import quantize_ternary_g128, unpack_trits_tq1_g128


@dataclass
class ExpertSensitivityProfile:
    """Calibration statistics and ternary reconstruction error for one routed expert."""

    layer_idx: int
    expert_idx: int
    num_params: int
    activation_freq: float
    mean_gate_score: float
    recon_rel_error: float
    importance_score: float
    act_sq_diag: Optional[torch.Tensor] = field(default=None, repr=False)


class MCMoEProfiler:
    """Collects per-expert routing frequency, gate mass, and activation second moments."""

    def __init__(self) -> None:
        self.expert_counts: Dict[Tuple[int, int], int] = {}
        self.expert_gate_sum: Dict[Tuple[int, int], float] = {}
        self.layer_token_totals: Dict[int, int] = {}
        self.act_sq_sum: Dict[Tuple[int, int], torch.Tensor] = {}
        self.act_sq_tokens: Dict[Tuple[int, int], int] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def clear(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def attach(self, layer_specs: list) -> None:
        """Attach lightweight forward hooks to MoE routers and experts."""
        self.clear()
        for spec in layer_specs:
            layer_idx = spec.layer_idx
            router = getattr(spec.moe_module, spec.router_attr)
            top_k = spec.top_k
            norm_topk = spec.norm_topk_prob

            def make_router_hook(l_idx: int, k: int, normalize: bool):
                def hook(_mod, _inp, out):
                    logits = out[0] if isinstance(out, tuple) else out
                    probs = torch.softmax(logits.detach().float(), dim=-1)
                    topk_w, topk_i = torch.topk(probs, k=k, dim=-1)
                    if normalize:
                        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    flat_i = topk_i.reshape(-1).cpu().tolist()
                    flat_w = topk_w.reshape(-1).cpu().tolist()
                    self.layer_token_totals[l_idx] = self.layer_token_totals.get(l_idx, 0) + topk_i.shape[0]
                    for e_idx, g_w in zip(flat_i, flat_w):
                        key = (l_idx, int(e_idx))
                        self.expert_counts[key] = self.expert_counts.get(key, 0) + 1
                        self.expert_gate_sum[key] = self.expert_gate_sum.get(key, 0.0) + float(g_w)

                return hook

            self._handles.append(router.register_forward_hook(make_router_hook(layer_idx, top_k, norm_topk)))

            if not spec.is_fused_3d_experts:
                experts = getattr(spec.moe_module, spec.experts_attr)
                for e_idx, expert in enumerate(experts):
                    first_proj = getattr(expert, spec.expert_proj_names["gate"])

                    def make_exp_hook(l_idx: int, exp_idx: int):
                        def hook(_mod, inp, _out):
                            x = inp[0].detach()
                            if x.numel() == 0:
                                return
                            x_flat = x.reshape(-1, x.shape[-1]).float()
                            sq = (x_flat * x_flat).sum(dim=0).cpu()
                            key = (l_idx, exp_idx)
                            if key in self.act_sq_sum:
                                self.act_sq_sum[key] = self.act_sq_sum[key] + sq
                            else:
                                self.act_sq_sum[key] = sq
                            self.act_sq_tokens[key] = self.act_sq_tokens.get(key, 0) + x_flat.shape[0]

                        return hook

                    self._handles.append(first_proj.register_forward_hook(make_exp_hook(layer_idx, e_idx)))
            else:
                def make_fused_hook(l_idx: int):
                    def hook(_mod, inp, _out):
                        x = inp[0].detach()
                        if x.numel() == 0:
                            return
                        x_flat = x.reshape(-1, x.shape[-1]).float()
                        sq = (x_flat * x_flat).sum(dim=0).cpu()
                        key = (l_idx, -1)
                        if key in self.act_sq_sum:
                            self.act_sq_sum[key] = self.act_sq_sum[key] + sq
                        else:
                            self.act_sq_sum[key] = sq
                        self.act_sq_tokens[key] = self.act_sq_tokens.get(key, 0) + x_flat.shape[0]

                    return hook

                self._handles.append(spec.moe_module.register_forward_hook(make_fused_hook(layer_idx)))

    def get_act_sq_diag(self, layer_idx: int, expert_idx: int) -> Optional[torch.Tensor]:
        key = (layer_idx, expert_idx)
        n = self.act_sq_tokens.get(key, 0)
        if n > 0 and key in self.act_sq_sum:
            return (self.act_sq_sum[key] / float(n)).clamp_min(1e-8)
        fallback = (layer_idx, -1)
        n_fb = self.act_sq_tokens.get(fallback, 0)
        if n_fb > 0 and fallback in self.act_sq_sum:
            return (self.act_sq_sum[fallback] / float(n_fb)).clamp_min(1e-8)
        return None

    def build_profiles(
        self,
        layer_specs: list,
        hadamard_rotation: bool = True,
        group_size: int = 128,
    ) -> List[ExpertSensitivityProfile]:
        """Compute MC-MoE importance scores across all routed experts."""
        profiles: List[ExpertSensitivityProfile] = []
        for spec in layer_specs:
            l_idx = spec.layer_idx
            total_tok = max(self.layer_token_totals.get(l_idx, 1), 1)
            experts_mod = getattr(spec.moe_module, spec.experts_attr)
            for e_idx in range(spec.num_experts):
                key = (l_idx, e_idx)
                cnt = self.expert_counts.get(key, 0)
                freq = cnt / float(total_tok * max(spec.top_k, 1))
                mean_g = self.expert_gate_sum.get(key, 0.0) / float(max(cnt, 1))
                act_diag = self.get_act_sq_diag(l_idx, e_idx)

                # Estimate ternary relative reconstruction error on gate projection
                if not spec.is_fused_3d_experts:
                    gate_lin = getattr(experts_mod[e_idx], spec.expert_proj_names["gate"])
                    w_sample = gate_lin.weight.detach().float()
                    num_params = (
                        w_sample.numel()
                        + getattr(experts_mod[e_idx], spec.expert_proj_names["up"]).weight.numel()
                        + getattr(experts_mod[e_idx], spec.expert_proj_names["down"]).weight.numel()
                    )
                else:
                    num_params = 3 * spec.hidden_size * spec.moe_intermediate_size
                    if hasattr(experts_mod, "gate_up_proj"):
                        g_up = experts_mod.gate_up_proj.detach()[e_idx]
                        if g_up.shape[0] == 2 * spec.moe_intermediate_size:
                            w_sample = g_up[: spec.moe_intermediate_size].float()
                        else:
                            w_sample = g_up[:, : spec.moe_intermediate_size].t().float()
                    else:
                        w_sample = torch.randn(spec.moe_intermediate_size, spec.hidden_size)

                b_sz = resolve_hadamard_block_size(w_sample.shape[1], max_block=group_size) if hadamard_rotation else 1
                w_rot = apply_orthogonal_rotation(w_sample, None, block_size=b_sz) if hadamard_rotation else w_sample
                trits, scales = quantize_ternary_g128(w_rot, group_size=group_size, grid_steps=5, alt_iters=1)
                w_rec = (trits.float() * scales.float()).reshape(w_rot.shape[0], -1)[:, : w_rot.shape[1]]
                rel_err = float(
                    (w_rot - w_rec).norm() / w_rot.norm().clamp_min(1e-8)
                )
                importance = (freq + 1e-4) * (mean_g + 1e-4) * rel_err
                profiles.append(
                    ExpertSensitivityProfile(
                        layer_idx=l_idx,
                        expert_idx=e_idx,
                        num_params=int(num_params),
                        activation_freq=float(freq),
                        mean_gate_score=float(mean_g),
                        recon_rel_error=rel_err,
                        importance_score=float(importance),
                        act_sq_diag=act_diag,
                    )
                )
        return profiles


def solve_pmq_bit_allocation(
    profiles: List[ExpertSensitivityProfile],
    target_avg_bits: float = 1.85,
) -> Dict[Tuple[int, int], str]:
    """Solve MC-MoE PMQ mixed-precision allocation via MILP over {ternary_g128, int4_g128, fp16}."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    if not profiles:
        return {}
    if target_avg_bits <= 1.75:
        return {(p.layer_idx, p.expert_idx): "ternary_g128" for p in profiles}

    # Candidate formats ordered by bit-width
    formats = ("ternary_g128", "int4_g128", "fp16")
    bpws = np.array([1.75, 4.25, 16.0], dtype=np.float64)
    err_mults = np.array([1.0, 0.25, 0.0], dtype=np.float64)

    n = len(profiles)
    m = len(formats)
    num_vars = n * m

    c = np.zeros(num_vars, dtype=np.float64)
    a_onehot = np.zeros((n, num_vars), dtype=np.float64)
    a_budget = np.zeros((1, num_vars), dtype=np.float64)
    total_params = float(sum(p.num_params for p in profiles))

    for i, prof in enumerate(profiles):
        for j in range(m):
            idx = i * m + j
            c[idx] = prof.importance_score * err_mults[j]
            a_onehot[i, idx] = 1.0
            a_budget[0, idx] = prof.num_params * bpws[j]

    a_mat = np.vstack([a_onehot, a_budget])
    lb = np.concatenate([np.ones(n), np.array([-np.inf])])
    ub = np.concatenate([np.ones(n), np.array([target_avg_bits * total_params])])

    res = milp(
        c=c,
        integrality=np.ones(num_vars, dtype=np.int32),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(a_mat, lb, ub),
    )

    allocation: Dict[Tuple[int, int], str] = {}
    if res.success and res.x is not None:
        x_bin = np.round(res.x).astype(int).reshape(n, m)
        for i, prof in enumerate(profiles):
            choice = int(np.argmax(x_bin[i]))
            allocation[(prof.layer_idx, prof.expert_idx)] = formats[choice]
    else:
        for prof in profiles:
            allocation[(prof.layer_idx, prof.expert_idx)] = "ternary_g128"
    return allocation


def online_dynamic_pruning(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    zero_expert_idx: int,
    odp_threshold: float,
    token_entropy: Optional[torch.Tensor] = None,
    protect_top_fraction: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MC-MoE Online Dynamic Pruning: prune weak tail FFN slots on non-critical tokens."""
    if odp_threshold <= 0.0 or topk_weights.shape[-1] <= 1:
        return topk_weights, topk_indices

    max_w = topk_weights[:, :1].clamp_min(1e-8)
    rel_w = topk_weights / max_w

    prune_mask = rel_w < odp_threshold
    prune_mask[:, 0] = False  # never prune top-1 slot

    if token_entropy is not None and protect_top_fraction > 0.0 and token_entropy.numel() > 1:
        q = max(0.0, min(1.0, 1.0 - protect_top_fraction))
        if token_entropy.device.type == "xla":
            flat_ent = torch.sort(token_entropy.detach().float().reshape(-1))[0]
            k_idx = max(0, min(flat_ent.numel() - 1, int(round(q * (flat_ent.numel() - 1)))))
            thresh = flat_ent[k_idx]
        else:
            thresh = torch.quantile(token_entropy.detach().float(), q)
        protected = token_entropy >= thresh
        prune_mask = prune_mask & (~protected.unsqueeze(-1))

    if prune_mask.device.type != "xla" and not prune_mask.any():
        return topk_weights, topk_indices

    orig_sum = topk_weights.sum(dim=-1, keepdim=True)
    new_indices = torch.where(prune_mask, torch.full_like(topk_indices, zero_expert_idx), topk_indices)
    new_weights = torch.where(prune_mask, torch.zeros_like(topk_weights), topk_weights)
    denom = new_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    scaled_weights = new_weights * (orig_sum / denom)
    has_pruned = prune_mask.any(dim=-1, keepdim=True)
    new_weights = torch.where(has_pruned, scaled_weights, topk_weights)
    return new_weights, new_indices
