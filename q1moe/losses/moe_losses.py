"""TC-MoE load balance loss, differentiable reward loss, and sparse/dense KD losses."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from q1moe.models.tc_router import RouterOutput


def compute_tc_moe_load_balance_loss(
    router_outputs: List[RouterOutput],
    num_ffn_experts: int,
    tc_enabled: bool,
    zero_capacity_factor: float = 2.0,
) -> torch.Tensor:
    """Compute TC-MoE + MoE++ heterogeneous load-balancing auxiliary loss."""
    if not router_outputs:
        return torch.tensor(0.0)

    ffn_branches = (2 * num_ffn_experts) if tc_enabled else num_ffn_experts
    losses: List[torch.Tensor] = []

    for r_out in router_outputs:
        probs = r_out.probs  # [T, M]
        topk_idx = r_out.topk_indices  # [T, K]
        total_choices = probs.shape[-1]
        num_tokens, top_k = topk_idx.shape

        # One-hot assignment fraction per expert choice, over real (non-padding) tokens only
        one_hot = F.one_hot(topk_idx, num_classes=total_choices).float()
        if r_out.token_mask is None:
            f_i = one_hot.sum(dim=1).mean(dim=0) / float(max(top_k, 1))
            p_i = probs.mean(dim=0)
        else:
            w = r_out.token_mask.to(probs.dtype).unsqueeze(-1)
            n_real = w.sum().clamp_min(1.0)
            f_i = (one_hot.sum(dim=1) * w).sum(dim=0) / n_real / float(max(top_k, 1))
            p_i = (probs * w).sum(dim=0) / n_real

        # Balance FFN branches strongly; apply damped factor on zero-computation experts
        weights = torch.ones((total_choices,), device=probs.device, dtype=probs.dtype)
        if total_choices > ffn_branches:
            weights[ffn_branches:] = 1.0 / max(zero_capacity_factor, 1.0)

        # Normalize against number of FFN branches so scale matches Switch/TC-MoE
        layer_loss = float(ffn_branches) * (weights * f_i * p_i).sum()
        losses.append(layer_loss)

    return torch.stack(losses).mean()


def compute_tc_moe_reward_loss(
    router_outputs: List[RouterOutput],
    per_layer_target_skip: Union[float, List[float]],
) -> torch.Tensor:
    """Differentiable TC-MoE reward loss steering expected zero-expert probability toward target."""
    if not router_outputs:
        return torch.tensor(0.0)

    losses: List[torch.Tensor] = []
    for idx, r_out in enumerate(router_outputs):
        target = (
            float(per_layer_target_skip[idx])
            if isinstance(per_layer_target_skip, (list, tuple))
            else float(per_layer_target_skip)
        )
        exp_zero = r_out.expected_zero_ratio
        diff = exp_zero - target
        shortfall = F.relu(target - exp_zero)
        hard_gap = F.relu(target - r_out.hard_zero_ratio.detach())
        # Encourage leading zero-computation expert into top-K whenever discrete skip lags target
        top_push = hard_gap * (1.0 - r_out.max_zero_prob)
        losses.append(diff * diff + 0.5 * shortfall + top_push)

    return torch.stack(losses).mean()


def shifted_ce_sum(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    *,
    per_sequence: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Summed next-token CE and scored-token count, optionally per sequence."""
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    if input_ids.shape[1] <= 1:
        if per_sequence:
            return logits.float().sum(dim=(1, 2)) * 0.0, attention_mask.new_zeros(input_ids.shape[0])
        return logits.float().sum() * 0.0, attention_mask.new_zeros(())
    # Score a target only if the position predicting it is also real (left padding: PAD -> first token).
    shift_mask = attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()
    shift_labels = torch.where(
        shift_mask,
        input_ids[:, 1:].long().to(logits.device),
        torch.full_like(input_ids[:, 1:].long().to(logits.device), -100),
    )
    shift_logits = logits[:, :-1, :].float()
    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none" if per_sequence else "sum",
    )
    if per_sequence:
        return loss_sum.view_as(shift_labels).sum(dim=1), shift_mask.sum(dim=1)
    return loss_sum, shift_mask.sum()


def perplexity_from_nll(total_nll: float, total_tokens: int) -> float:
    """Perplexity from a summed NLL, with the shared exp(20) overflow clamp."""
    return math.exp(min(total_nll / max(total_tokens, 1), 20.0))


def compute_sparse_kd_loss(
    student_logits: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    temperature: float = 2.0,
    attention_mask: Optional[torch.Tensor] = None,
    teacher_topk_mass: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """At T=1, include the remaining vocabulary as one event when its mass is cached."""
    t = float(temperature)
    t_probs = F.softmax(teacher_topk_logits.detach().float() / t, dim=-1)
    idx = teacher_topk_indices.long()
    if t == 1.0 and teacher_topk_mass is not None and idx.shape[-1] < student_logits.shape[-1]:
        # Renormalizing the teacher's top-M alone trains the student to suppress every omitted token.
        mass = teacher_topk_mass.to(t_probs).unsqueeze(-1)
        t_probs = torch.cat((t_probs * mass, 1.0 - mass), dim=-1)
        logits = student_logits.float()
        tail = logits.scatter(-1, idx, -torch.inf).logsumexp(dim=-1, keepdim=True)
        s_log_probs = F.log_softmax(torch.cat((logits.gather(-1, idx), tail), dim=-1), dim=-1)
    else:
        s_log_probs = F.log_softmax(student_logits.float() / t, dim=-1).gather(-1, idx)
    t_log_probs = torch.log(t_probs.clamp_min(1e-12))
    kl_per_token = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1)
    if attention_mask is not None:
        m = attention_mask.to(device=kl_per_token.device, dtype=kl_per_token.dtype)
        return ((kl_per_token * m).sum() / m.sum().clamp_min(1.0)) * (t * t)
    return kl_per_token.mean() * (t * t)
