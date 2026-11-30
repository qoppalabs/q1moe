"""Tests for MoE++ Zero-Computation Experts, Gating Residuals, and TC-MoE {-1, 0, +1} routing."""

import torch
import torch.nn as nn

from q1moe.config import MoEPlusPlusConfig, TCMoEConfig, TernaryG128Config
from q1moe.losses.moe_losses import (
    compute_tc_moe_load_balance_loss,
    compute_tc_moe_reward_loss,
)
from q1moe.models.tc_router import HeteroTernaryRouter, Q1MoESparseBlock, SwiGLUBundleExpert
from q1moe.models.zero_experts import ConstantExpert, CopyExpert, ZeroExpert, build_zero_computation_experts
from q1moe.quant.ternary_g128 import TernaryG128Linear


def test_zero_copy_constant_experts_and_gating_residual_zero_init():
    torch.manual_seed(0)
    x = torch.randn(4, 128)
    assert torch.equal(ZeroExpert()(x), torch.zeros_like(x))
    assert torch.equal(CopyExpert()(x), x)

    ce = ConstantExpert(128)
    y_ce = ce(x)
    # Zero-initialized proj => initial alpha = [0.5, 0.5]
    expected = 0.5 * x + 0.5 * ce.const_vec
    assert torch.allclose(y_ce, expected, atol=1e-6)

    moe_pp = MoEPlusPlusConfig()
    tc = TCMoEConfig(enabled=True, neg_init_bias=-2.5)
    base_w = torch.randn(4, 128) * 0.1
    router = HeteroTernaryRouter(
        hidden_size=128,
        num_ffn_experts=4,
        top_k=2,
        norm_topk_prob=True,
        layer_idx=1,
        moe_pp_cfg=moe_pp,
        tc_cfg=tc,
        pretrained_gate_weight=base_w,
    )
    prev_logits = torch.randn(4, router.total_choices)
    out_with_prev = router(x, prev_router_logits=prev_logits)
    out_no_prev = router(x, prev_router_logits=None)
    # Zero-init gate_res_beta == 0 preserves exact initial logits
    assert torch.allclose(out_with_prev.logits, out_no_prev.logits, atol=1e-6)


def test_tc_moe_opposite_sign_merging_and_loss_gradients():
    torch.manual_seed(3)
    t_cfg = TernaryG128Config(group_size=128)
    experts = nn.ModuleList([
        SwiGLUBundleExpert(
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"e{i}.g"),
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"e{i}.u"),
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"e{i}.d"),
        )
        for i in range(4)
    ])
    moe_pp = MoEPlusPlusConfig()
    tc = TCMoEConfig(enabled=True, neg_init_bias=0.0, merge_opposite_signs=True)
    router = HeteroTernaryRouter(128, 4, top_k=2, norm_topk_prob=False, layer_idx=1, moe_pp_cfg=moe_pp, tc_cfg=tc)
    # Force token 0 to pick +0 (idx 0) and -0 (idx 4) so physical expert 0 is hit with opposite signs
    with torch.no_grad():
        router.weight.zero_()
        router.bias.fill_(-10.0)
        router.bias[0] = 5.0
        router.bias[4] = 5.0

    z_exps, z_types = build_zero_computation_experts(128, moe_pp)
    block = Q1MoESparseBlock(
        layer_idx=1,
        hidden_size=128,
        experts=experts,
        router=router,
        zero_experts=z_exps,
        zero_expert_types=z_types,
        merge_opposite_signs=True,
    )
    x = torch.randn(2, 128)
    prev = torch.randn(2, router.total_choices, requires_grad=True)
    # Test forward with gating residual active
    with torch.no_grad():
        router.gate_res_beta.fill_(0.1)
    r_out = router(x, prev_router_logits=prev)
    y = block(x)
    # Only 1 physical expert call per token even when both +0 and -0 were selected
    assert block.last_ffn_expert_calls == 1
    assert torch.allclose(y, torch.zeros_like(y), atol=1e-5)

    # Verify gradients reach all router branches (+, -, zero) and gate_res_beta
    loss = (
        y.pow(2).mean()
        + compute_tc_moe_load_balance_loss([r_out], num_ffn_experts=4, tc_enabled=True)
        + compute_tc_moe_reward_loss([r_out], per_layer_target_skip=0.30)
    )
    loss.backward()
    assert router.weight.grad is not None
    assert router.weight.grad[:4].abs().sum() > 0
    assert router.weight.grad[4:8].abs().sum() > 0
    assert router.weight.grad[8:].abs().sum() > 0
    assert router.gate_res_beta.grad is not None and router.gate_res_beta.grad.abs().sum() > 0


def test_zero_shock_router_init_preserves_large_negative_logits():
    from q1moe.quant.mcmoe_profiler import online_dynamic_pruning

    torch.manual_seed(17)
    base_w = torch.randn(60, 128) * 1.5
    x = torch.randn(8, 128) * 2.0
    base_logits = x @ base_w.t()  # contains strongly negative logits (< -15)
    assert base_logits.min().item() < -10.0

    moe_pp = MoEPlusPlusConfig()
    tc = TCMoEConfig(enabled=True)
    router = HeteroTernaryRouter(
        hidden_size=128,
        num_ffn_experts=60,
        top_k=4,
        norm_topk_prob=False,
        layer_idx=0,
        moe_pp_cfg=moe_pp,
        tc_cfg=tc,
        pretrained_gate_weight=base_w,
    )
    out = router(x)
    base_topk = torch.topk(torch.softmax(base_logits, dim=-1), k=4, dim=-1).indices
    assert torch.equal(out.topk_indices, base_topk)

    # Verify ODP preserves unnormalized sum when norm_topk_prob=False
    w_in = torch.tensor([[0.20, 0.12, 0.03, 0.005]])
    idx_in = torch.tensor([[0, 1, 2, 3]])
    w_pruned, idx_pruned = online_dynamic_pruning(w_in, idx_in, zero_expert_idx=120, odp_threshold=0.2)
    assert idx_pruned[0, 2].item() == 120
    assert torch.allclose(w_pruned.sum(dim=-1), w_in.sum(dim=-1), atol=1e-6)


def test_xla_static_dispatch_matches_dynamic_and_propagates_grads():
    torch.manual_seed(21)
    t_cfg = TernaryG128Config(group_size=128)
    experts = nn.ModuleList([
        SwiGLUBundleExpert(
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"sx{i}.g"),
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"sx{i}.u"),
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"sx{i}.d"),
        )
        for i in range(4)
    ])
    shared_exp = SwiGLUBundleExpert(
        nn.Linear(128, 128, bias=False),
        nn.Linear(128, 128, bias=False),
        nn.Linear(128, 128, bias=False),
    )
    moe_pp = MoEPlusPlusConfig()
    tc = TCMoEConfig(enabled=True, neg_init_bias=-0.2, merge_opposite_signs=True)
    router = HeteroTernaryRouter(128, 4, top_k=2, norm_topk_prob=False, layer_idx=1, moe_pp_cfg=moe_pp, tc_cfg=tc)
    with torch.no_grad():
        router.gate_res_beta.fill_(0.05)

    z_exps, z_types = build_zero_computation_experts(128, moe_pp)
    block = Q1MoESparseBlock(
        layer_idx=1,
        hidden_size=128,
        experts=experts,
        router=router,
        zero_experts=z_exps,
        zero_expert_types=z_types,
        shared_expert=shared_exp,
        merge_opposite_signs=True,
        static_dispatch=False,
    )

    x_dyn = torch.randn(5, 128, requires_grad=True)
    y_dyn = block(x_dyn)

    block.static_dispatch = True
    x_stat = x_dyn.detach().clone().requires_grad_(True)
    y_stat = block(x_stat)
    assert block.last_ffn_expert_calls == 4
    assert torch.allclose(y_dyn, y_stat, atol=1e-5)

    y_stat.pow(2).mean().backward()
    assert x_stat.grad is not None and torch.isfinite(x_stat.grad).all()
    assert router.weight.grad is not None and router.weight.grad.abs().sum() > 0
