"""Heterogeneous TC-MoE {-1, 0, +1} + MoE++ Gating-Residual Router and Sparse Block."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.config import MoEPlusPlusConfig, TCMoEConfig, TernaryG128Config
from q1moe.models.zero_experts import build_zero_computation_experts
from q1moe.quant.ternary_g128 import TernaryG128Linear

# ODP never prunes tokens whose router entropy is in this top fraction of the batch (C++ kernel mirrors it).
ODP_PROTECT_TOP_FRACTION = 0.15


def online_dynamic_pruning(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    zero_expert_idx: int,
    odp_threshold: float,
    token_entropy: Optional[torch.Tensor] = None,
    protect_top_fraction: float = ODP_PROTECT_TOP_FRACTION,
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

    # Shortcut only on CPU: on CUDA/XLA it is a host sync (blocks CUDA-graph capture); the result is the same.
    if prune_mask.device.type == "cpu" and not prune_mask.any():
        return topk_weights, topk_indices

    orig_sum = topk_weights.sum(dim=-1, keepdim=True)
    new_indices = torch.where(prune_mask, torch.full_like(topk_indices, zero_expert_idx), topk_indices)
    new_weights = torch.where(prune_mask, torch.zeros_like(topk_weights), topk_weights)
    denom = new_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    scaled_weights = new_weights * (orig_sum / denom)
    has_pruned = prune_mask.any(dim=-1, keepdim=True)
    new_weights = torch.where(has_pruned, scaled_weights, topk_weights)
    return new_weights, new_indices


@dataclass
class RouterOutput:
    """Routing tensors and telemetry returned by HeteroTernaryRouter."""

    logits: torch.Tensor
    probs: torch.Tensor
    topk_probs: torch.Tensor
    topk_indices: torch.Tensor
    expected_zero_ratio: torch.Tensor
    max_zero_prob: torch.Tensor
    hard_zero_ratio: torch.Tensor
    effective_active_ffn_per_token: torch.Tensor
    load_balance_entropy: torch.Tensor
    # [T] float weights (1 = real token, 0 = padding) used for the reductions above; None = all tokens.
    token_mask: Optional[torch.Tensor] = None


class HeteroTernaryRouter(nn.Module):
    """Combines MoE++ Gating Residuals with ByteDance TC-MoE {-1, 0, +1} choice expansion."""

    def __init__(
        self,
        hidden_size: int,
        num_ffn_experts: int,
        top_k: int,
        norm_topk_prob: bool,
        layer_idx: int,
        moe_pp_cfg: MoEPlusPlusConfig,
        tc_cfg: TCMoEConfig,
        pretrained_gate_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_ffn_experts = int(num_ffn_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.layer_idx = int(layer_idx)
        self.tc_enabled = bool(tc_cfg.enabled)
        self.num_zero_experts = moe_pp_cfg.total_zero_experts
        self.offset_zero = (2 * self.num_ffn_experts) if self.tc_enabled else self.num_ffn_experts
        self.total_choices = self.offset_zero + self.num_zero_experts

        self.weight = nn.Parameter(torch.empty((self.total_choices, self.hidden_size), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((self.total_choices,), dtype=torch.float32))

        with torch.no_grad():
            if pretrained_gate_weight is not None:
                w_base = pretrained_gate_weight.detach().float()
            else:
                w_base = torch.randn((self.num_ffn_experts, self.hidden_size), dtype=torch.float32) * 0.02

            self.weight[: self.num_ffn_experts].copy_(w_base)
            self.bias[: self.num_ffn_experts].zero_()

            if self.tc_enabled:
                # Zero-init weights so strongly negative pretrained logits never invert into +logits at Step 0.
                self.weight[self.num_ffn_experts : 2 * self.num_ffn_experts].zero_()
                self.bias[self.num_ffn_experts : 2 * self.num_ffn_experts].fill_(tc_cfg.neg_init_bias)

            if self.num_zero_experts > 0:
                self.weight[self.offset_zero :].zero_()
                self.bias[self.offset_zero :].fill_(moe_pp_cfg.zero_init_bias)

        self.use_gating_residual = bool(moe_pp_cfg.gating_residuals and layer_idx > 0)
        if self.use_gating_residual:
            self.gate_res_proj = nn.Linear(self.total_choices, self.total_choices, bias=False)
            nn.init.eye_(self.gate_res_proj.weight)
            # Zero-initialized gate preserves exact pretrained top-K at step 0.
            self.gate_res_beta = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            self.register_parameter("gate_res_proj", None)
            self.register_parameter("gate_res_beta", None)

    def forward(
        self,
        hidden_states_flat: torch.Tensor,
        prev_router_logits: Optional[torch.Tensor] = None,
        odp_threshold: float = 0.0,
        token_mask: Optional[torch.Tensor] = None,
    ) -> RouterOutput:
        logits = F.linear(hidden_states_flat.float(), self.weight, self.bias)
        m = None
        if token_mask is not None and token_mask.numel() == logits.shape[0]:
            m = token_mask.reshape(-1).to(device=logits.device, dtype=logits.dtype)

        def token_mean(v: torch.Tensor) -> torch.Tensor:
            # Padding must not steer the skip-ratio, reward, or balance statistics.
            return v.mean() if m is None else (v * m).sum() / m.sum().clamp_min(1.0)

        if (
            self.use_gating_residual
            and prev_router_logits is not None
            and self.gate_res_proj is not None
            and self.gate_res_beta is not None
            and prev_router_logits.shape[-1] == self.total_choices
        ):
            logits = logits + self.gate_res_beta * self.gate_res_proj(prev_router_logits.float())

        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_probs, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)

        if self.norm_topk_prob:
            topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        token_entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
        if (not self.training) and odp_threshold > 0.0 and self.num_zero_experts > 0:
            topk_probs, topk_indices = online_dynamic_pruning(
                topk_probs,
                topk_indices,
                zero_expert_idx=self.offset_zero,
                odp_threshold=odp_threshold,
                token_entropy=token_entropy,
            )

        if self.num_zero_experts > 0:
            zero_probs = probs[:, self.offset_zero :]
            expected_zero_ratio = token_mean(zero_probs.sum(dim=-1))
            max_zero_prob = token_mean(zero_probs.max(dim=-1).values)
            hard_zero_ratio = token_mean((topk_indices >= self.offset_zero).float().mean(dim=-1))
        else:
            expected_zero_ratio = logits.new_zeros(())
            max_zero_prob = logits.new_zeros(())
            hard_zero_ratio = logits.new_zeros(())

        effective_active_ffn = float(self.top_k) * (1.0 - hard_zero_ratio)
        max_entropy = float(torch.log(torch.tensor(float(self.total_choices))).item())
        load_balance_entropy = token_mean(token_entropy) / max(max_entropy, 1e-8)

        return RouterOutput(
            logits=logits,
            probs=probs,
            topk_probs=topk_probs,
            topk_indices=topk_indices,
            expected_zero_ratio=expected_zero_ratio,
            max_zero_prob=max_zero_prob,
            hard_zero_ratio=hard_zero_ratio,
            effective_active_ffn_per_token=effective_active_ffn,
            load_balance_entropy=load_balance_entropy,
            token_mask=m,
        )


class SwiGLUBundleExpert(nn.Module):
    """Single SwiGLU FFN expert wrapping TernaryG128Linear (or standard nn.Linear)."""

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Q1MoESparseBlock(nn.Module):
    """Drop-in replacement for any HF MoE block combining Ternary g128, MoE++, and TC-MoE."""

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        experts: nn.ModuleList,
        router: HeteroTernaryRouter,
        zero_experts: nn.ModuleList,
        zero_expert_types: List[str],
        shared_expert: Optional[nn.Module] = None,
        shared_expert_gate: Optional[nn.Module] = None,
        merge_opposite_signs: bool = True,
        return_tuple: bool = False,
        odp_threshold: float = 0.0,
        static_dispatch: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(hidden_size)
        self.experts = experts
        self.gate = router
        self.zero_experts = zero_experts
        self.zero_expert_types = list(zero_expert_types)
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self.merge_opposite_signs = bool(merge_opposite_signs)
        self.return_tuple = bool(return_tuple)
        self.odp_threshold = float(odp_threshold)
        self.static_dispatch = bool(static_dispatch)

        # Runtime tracker reference attached by converter
        self._runtime_tracker = None
        # Optional fused Triton dispatch (q1moe.export.triton_runtime.install_triton_moe_runtime)
        self._fused_runtime = None
        # Stats from most recent forward call (used by unit tests and telemetry)
        self.last_router_output: Optional[RouterOutput] = None
        self.last_ffn_expert_calls: int = 0
        self.last_zero_slots_skipped: int = 0

    def _forward_static(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_w: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape masked dispatch for XLA/TPU (avoids nonzero/unique HLO recompilations)."""
        num_ffn = self.gate.num_ffn_experts
        offset_zero = self.gate.offset_zero

        one_hot = F.one_hot(topk_idx.long(), num_classes=self.gate.total_choices).to(x_flat.dtype)
        choice_weights = (one_hot * topk_w.unsqueeze(-1)).sum(dim=1)  # [T, C]

        out = torch.zeros_like(x_flat)
        if self.gate.num_zero_experts > 0:
            for z_i, z_type in enumerate(self.zero_expert_types):
                if z_type == "zero":
                    continue
                choice_id = offset_zero + z_i
                z_out = self.zero_experts[z_i](x_flat).to(out.dtype)
                out = out + choice_weights[:, choice_id : choice_id + 1] * z_out
        self.last_zero_slots_skipped = 0

        if self.gate.tc_enabled:
            eff_ffn_weights = choice_weights[:, :num_ffn] - choice_weights[:, num_ffn : 2 * num_ffn]
        else:
            eff_ffn_weights = choice_weights[:, :num_ffn]

        for e_id in range(num_ffn):
            exp_out = self.experts[e_id](x_flat).to(out.dtype)
            out = out + eff_ffn_weights[:, e_id : e_id + 1] * exp_out
        self.last_ffn_expert_calls = num_ffn
        return out

    def forward(self, hidden_states: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, self.hidden_size)

        prev_logits = None
        token_mask = None
        if self._runtime_tracker is not None:
            prev_logits = self._runtime_tracker.get_prev_logits(self.layer_idx)
            token_mask = getattr(self._runtime_tracker, "token_mask", None)

        router_out = self.gate(
            x_flat,
            prev_router_logits=prev_logits,
            odp_threshold=self.odp_threshold,
            token_mask=token_mask,
        )
        self.last_router_output = router_out

        if self._runtime_tracker is not None:
            self._runtime_tracker.record(self.layer_idx, router_out)

        topk_idx = router_out.topk_indices  # [T, K]
        topk_w = router_out.topk_probs.to(x_flat.dtype)  # [T, K]

        fused = self._fused_runtime
        if fused is not None and not fused.accepts(x_flat):
            fused = None
        if fused is not None:
            out = fused.experts_forward(self, x_flat, topk_idx, topk_w)
        elif self.static_dispatch or x_flat.device.type == "xla":
            out = self._forward_static(x_flat, topk_idx, topk_w)
        else:
            num_ffn = self.gate.num_ffn_experts
            offset_zero = self.gate.offset_zero

            out = torch.zeros_like(x_flat)

            # 1. Dispatch Zero-Computation Experts (Zero = 0 ops, Copy = identity, Constant = affine)
            skipped_zero = 0
            if self.gate.num_zero_experts > 0:
                for z_i, z_type in enumerate(self.zero_expert_types):
                    choice_id = offset_zero + z_i
                    mask = topk_idx == choice_id
                    if not mask.any():
                        continue
                    if z_type == "zero":
                        skipped_zero += int(mask.sum().item())
                        continue
                    tok_ids, slot_ids = torch.where(mask)
                    w_sel = topk_w[tok_ids, slot_ids].unsqueeze(-1)
                    z_out = self.zero_experts[z_i](x_flat[tok_ids])
                    out.index_add_(0, tok_ids, w_sel * z_out)
            self.last_zero_slots_skipped = skipped_zero

            # 2. Dispatch FFN Experts with TC-MoE {-1, 0, +1} algebraic opposite-sign merging
            ffn_calls = 0
            pos_mask = topk_idx < num_ffn
            if self.gate.tc_enabled:
                neg_mask = (topk_idx >= num_ffn) & (topk_idx < 2 * num_ffn)
            else:
                neg_mask = torch.zeros_like(pos_mask)

            # Build per-physical-expert token weights to avoid running expert e twice if both +e & -e active
            if self.gate.tc_enabled and self.merge_opposite_signs:
                phys_idx = torch.where(neg_mask, topk_idx - num_ffn, topk_idx)
                signed_w = torch.where(neg_mask, -topk_w, topk_w)
                active_ffn_mask = pos_mask | neg_mask
                if active_ffn_mask.any():
                    # Identify unique active physical experts
                    active_experts = torch.unique(phys_idx[active_ffn_mask]).tolist()
                    for e_id in active_experts:
                        e_mask = active_ffn_mask & (phys_idx == e_id)
                        # Sum weights per token across slots in case both +e and -e hit the same token
                        tok_weights = torch.where(e_mask, signed_w, torch.zeros_like(signed_w)).sum(dim=-1)
                        active_toks = torch.nonzero(e_mask.any(dim=-1), as_tuple=False).squeeze(-1)
                        if active_toks.numel() == 0:
                            continue
                        ffn_calls += 1
                        exp_out = self.experts[e_id](x_flat[active_toks]).to(out.dtype)
                        out.index_add_(0, active_toks, tok_weights[active_toks].unsqueeze(-1) * exp_out)
            else:
                if pos_mask.any():
                    active_experts = torch.unique(topk_idx[pos_mask]).tolist()
                    for e_id in active_experts:
                        tok_ids, slot_ids = torch.where(topk_idx == e_id)
                        ffn_calls += 1
                        exp_out = self.experts[e_id](x_flat[tok_ids]).to(out.dtype)
                        out.index_add_(0, tok_ids, topk_w[tok_ids, slot_ids].unsqueeze(-1) * exp_out)
                if self.gate.tc_enabled and neg_mask.any():
                    active_neg = torch.unique(topk_idx[neg_mask]).tolist()
                    for choice_id in active_neg:
                        e_id = choice_id - num_ffn
                        tok_ids, slot_ids = torch.where(topk_idx == choice_id)
                        ffn_calls += 1
                        exp_out = self.experts[e_id](x_flat[tok_ids]).to(out.dtype)
                        out.index_add_(0, tok_ids, (-topk_w[tok_ids, slot_ids]).unsqueeze(-1) * exp_out)

            self.last_ffn_expert_calls = ffn_calls

        # 3. Optional Shared Expert (e.g., Qwen1.5-MoE)
        if self.shared_expert is not None:
            if fused is not None and fused.shared is not None:
                s_out = fused.shared_forward(x_flat).to(out.dtype)
            else:
                s_out = self.shared_expert(x_flat).to(out.dtype)
            if self.shared_expert_gate is not None:
                s_gate = torch.sigmoid(self.shared_expert_gate(x_flat.to(self.shared_expert_gate.weight.dtype)))
                s_out = s_gate.to(out.dtype) * s_out
            out = out + s_out

        out = out.reshape(orig_shape)
        if self.return_tuple:
            return out, router_out.logits
        return out
