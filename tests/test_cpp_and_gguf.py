"""Tests for C++ TQ1_G128 + MoE++ numerical parity with PyTorch, GGUF v3, and Colab notebook."""

import pytest
import torch
import torch.nn as nn
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from q1moe.config import MoEPlusPlusConfig, Q1MoEConfig, TCMoEConfig, TernaryG128Config
from q1moe.export.ctypes_bridge import (
    cpp_dequantize_tq1_g128,
    cpp_fwht,
    cpp_gemv_tq1_g128,
    cpp_moe_layer_forward,
)
from q1moe.export.gguf_writer import (
    GGML_TYPE_F16,
    GGML_TYPE_TQ1_G128,
    GGUFReader,
    export_q1moe_to_gguf,
)
from q1moe.models.converter import convert_moe_model
from q1moe.models.tc_router import HeteroTernaryRouter, Q1MoESparseBlock, SwiGLUBundleExpert
from q1moe.models.zero_experts import build_zero_computation_experts
from q1moe.quant.hadamard import apply_orthogonal_rotation, deterministic_sign_vector
from q1moe.quant.ternary_g128 import TernaryG128Linear


def test_cpp_fwht_dequant_and_gemv_parity():
    torch.manual_seed(0)
    signs = deterministic_sign_vector(256, seed=0x514D4F45, layer_tag="parity.gemv")
    x = torch.randn(3, 256)
    y_pt = apply_orthogonal_rotation(x, signs, block_size=128)
    y_cpp = cpp_fwht(x, signs, block_size=128)
    assert torch.allclose(y_pt, y_cpp, atol=1e-5, rtol=1e-5)

    lin = nn.Linear(256, 64, bias=False)
    tlin = TernaryG128Linear.from_linear(lin, TernaryG128Config(), layer_tag="parity.gemv")
    w_pt = tlin.dequantize_weight_rot()
    w_cpp = cpp_dequantize_tq1_g128(tlin)
    assert torch.allclose(w_pt, w_cpp, atol=1e-5)

    y_lin_pt = tlin(x[0])
    y_lin_cpp = cpp_gemv_tq1_g128(tlin, y_cpp[0])
    assert torch.allclose(y_lin_pt, y_lin_cpp, atol=1e-4, rtol=1e-4)


def test_cpp_full_moe_forward_parity_with_zero_copy_const_tc_and_shexp():
    torch.manual_seed(5)
    t_cfg = TernaryG128Config(group_size=128)
    num_ffn = 4
    experts = nn.ModuleList([
        SwiGLUBundleExpert(
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"L1.E{i}.gate"),
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"L1.E{i}.up"),
            TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, f"L1.E{i}.down"),
        )
        for i in range(num_ffn)
    ])
    shexp = SwiGLUBundleExpert(
        TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, "L1.sh.gate"),
        TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, "L1.sh.up"),
        TernaryG128Linear.from_linear(nn.Linear(128, 128, bias=False), t_cfg, "L1.sh.down"),
    )
    sh_gate = nn.Linear(128, 1, bias=False)

    moe_pp = MoEPlusPlusConfig(num_zero_experts=1, num_copy_experts=1, num_constant_experts=2, gating_residuals=True)
    tc = TCMoEConfig(enabled=True, neg_init_bias=-0.2, merge_opposite_signs=True)
    router = HeteroTernaryRouter(128, num_ffn, top_k=3, norm_topk_prob=True, layer_idx=1, moe_pp_cfg=moe_pp, tc_cfg=tc)
    with torch.no_grad():
        router.gate_res_beta.fill_(0.25)
        # Encourage a mix of FFN (+ and -) and Zero/Copy/Constant choices across tokens
        router.bias[router.offset_zero :] = 1.2

    z_exps, z_types = build_zero_computation_experts(128, moe_pp)
    for ze in z_exps:
        if getattr(ze, "expert_type", "") == "constant":
            with torch.no_grad():
                ze.proj.weight.normal_(0, 0.2)

    block = Q1MoESparseBlock(
        layer_idx=1,
        hidden_size=128,
        experts=experts,
        router=router,
        zero_experts=z_exps,
        zero_expert_types=z_types,
        shared_expert=shexp,
        shared_expert_gate=sh_gate,
        merge_opposite_signs=True,
    )
    block.eval()

    x = torch.randn(4, 128)
    prev_logits = torch.randn(4, router.total_choices)

    # PyTorch reference path with explicit prev_router_logits tracker
    class _SinglePrevTracker:
        def __init__(self, p):
            self._prev = p
        def get_prev_logits(self, _layer_idx):
            return self._prev
        def record(self, *args, **kwargs):
            pass

    block._runtime_tracker = _SinglePrevTracker(prev_logits)
    with torch.no_grad():
        out_pt = block(x)
    out_cpp, logits_cpp, skipped_slots = cpp_moe_layer_forward(block, x, prev_router_logits=prev_logits)

    assert skipped_slots > 0
    assert torch.allclose(block.last_router_output.logits, logits_cpp, atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_pt, out_cpp, atol=5e-4, rtol=5e-4)


class _PrevTracker:
    """Feeds fixed prev_router_logits to a block (stands in for the runtime tracker)."""

    def __init__(self, prev):
        self._prev = prev

    def get_prev_logits(self, _layer_idx):
        return self._prev

    def record(self, *args, **kwargs):
        pass


def _tq1(in_f, out_f, tag, cfg=None):
    return TernaryG128Linear.from_linear(nn.Linear(in_f, out_f, bias=False), cfg or TernaryG128Config(), tag)


def _dense(in_f, out_f, std=0.05):
    lin = nn.Linear(in_f, out_f, bias=False)
    nn.init.normal_(lin.weight, std=std)
    return lin


def _block(experts, *, norm_topk, tc, merge, odp, shared=None, shared_gate=None, layer_idx=1, top_k=3):
    moe_pp = MoEPlusPlusConfig(num_zero_experts=1, num_copy_experts=1, num_constant_experts=2, gating_residuals=True)
    tc_cfg = TCMoEConfig(enabled=tc, neg_init_bias=-0.2, merge_opposite_signs=merge)
    router = HeteroTernaryRouter(
        128, len(experts), top_k=top_k, norm_topk_prob=norm_topk, layer_idx=layer_idx, moe_pp_cfg=moe_pp, tc_cfg=tc_cfg
    )
    with torch.no_grad():
        router.weight.normal_(0, 0.08)
        if router.gate_res_beta is not None:
            router.gate_res_beta.fill_(0.25)
    z_exps, z_types = build_zero_computation_experts(128, moe_pp)
    for ze in z_exps:
        if getattr(ze, "expert_type", "") == "constant":
            with torch.no_grad():
                ze.proj.weight.normal_(0, 0.2)
    block = Q1MoESparseBlock(
        layer_idx=layer_idx,
        hidden_size=128,
        experts=nn.ModuleList(experts),
        router=router,
        zero_experts=z_exps,
        zero_expert_types=z_types,
        shared_expert=shared,
        shared_expert_gate=shared_gate,
        merge_opposite_signs=merge,
        odp_threshold=odp,
    )
    return block.eval()


def _assert_block_parity(block, n_tokens=24):
    x = torch.randn(n_tokens, 128)
    prev = torch.randn(n_tokens, block.gate.total_choices)
    block._runtime_tracker = _PrevTracker(prev)
    with torch.no_grad():
        out_pt = block(x)
    out_cpp, logits_cpp, _ = cpp_moe_layer_forward(block, x, prev_router_logits=prev)
    assert torch.allclose(block.last_router_output.logits, logits_cpp, atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_pt, out_cpp, atol=5e-4, rtol=5e-4), (out_pt - out_cpp).abs().max().item()
    return x


def test_cpp_odp_entropy_protection_and_unnormalized_topk_parity():
    torch.manual_seed(11)
    experts = [
        SwiGLUBundleExpert(_tq1(128, 128, f"L1.E{i}.gate"), _tq1(128, 128, f"L1.E{i}.up"), _tq1(128, 128, f"L1.E{i}.down"))
        for i in range(4)
    ]
    # norm_topk_prob=False: pruned weights must keep the original top-k sum (Qwen default).
    block = _block(experts, norm_topk=False, tc=True, merge=True, odp=0.6)
    x = _assert_block_parity(block, n_tokens=40)

    # The test must exercise both ODP pruning and the entropy protection that limits it.
    from q1moe.models.tc_router import online_dynamic_pruning

    with torch.no_grad():
        r = block.gate(x, prev_router_logits=block._runtime_tracker.get_prev_logits(1))
        probs = r.probs
        ent = -(probs * probs.clamp_min(1e-8).log()).sum(-1)
        z = block.gate.offset_zero
        _, idx_open = online_dynamic_pruning(r.topk_probs, r.topk_indices, z, 0.6, ent, protect_top_fraction=0.0)
        _, idx_prot = online_dynamic_pruning(r.topk_probs, r.topk_indices, z, 0.6, ent)
    assert (idx_prot == z).any(), "ODP pruned nothing"
    assert not torch.equal(idx_open, idx_prot), "entropy protection had no effect"


@pytest.mark.parametrize("merge", [True, False])
def test_cpp_mixed_precision_experts_and_dense_shared_expert_parity(merge):
    torch.manual_seed(3)
    experts = []
    for i in range(5):
        if i in (1, 3):  # MC-MoE protected experts stay dense
            experts.append(SwiGLUBundleExpert(_dense(128, 128), _dense(128, 128), _dense(128, 128)))
        else:
            experts.append(
                SwiGLUBundleExpert(_tq1(128, 128, f"L1.E{i}.gate"), _tq1(128, 128, f"L1.E{i}.up"), _tq1(128, 128, f"L1.E{i}.down"))
            )
    # Default config keeps the shared expert dense (quantize_shared_experts=False); 256-wide like Qwen's.
    shared = SwiGLUBundleExpert(_dense(128, 256), _dense(128, 256), _dense(256, 128))
    block = _block(
        experts, norm_topk=True, tc=True, merge=merge, odp=0.0, shared=shared, shared_gate=nn.Linear(128, 1, bias=False)
    )
    _assert_block_parity(block)


def test_cpp_runtime_matches_pytorch_on_gguf_model(tmp_path):
    """GGUF contract end to end: per-layer ODP, norm_topk_prob, mixed stacks and dense shared experts."""
    from q1moe.export.ctypes_bridge import install_cpp_moe_runtime
    from q1moe.export.gguf_loader import load_q1moe_gguf

    torch.manual_seed(7)
    hf_cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=False,
    )
    qcfg = Q1MoEConfig()
    model, _ = convert_moe_model(Qwen2MoeForCausalLM(hf_cfg), qcfg)
    blocks = sorted((m for m in model.modules() if isinstance(m, Q1MoESparseBlock)), key=lambda b: b.layer_idx)
    odp = [0.5, 0.0, 0.8]
    for b, thr in zip(blocks, odp):
        b.odp_threshold = thr
    blocks[1].experts[2] = SwiGLUBundleExpert(_dense(128, 128), _dense(128, 128), _dense(128, 128))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".gate." in n:
                p.add_(torch.randn_like(p) * 0.05)

    path = export_q1moe_to_gguf(model, qcfg, tmp_path / "m.gguf", mode="q1moe_native")
    loaded, _ = load_q1moe_gguf(path, device="cpu", hf_config=hf_cfg, dtype=torch.float32)
    lblocks = sorted((m for m in loaded.modules() if isinstance(m, Q1MoESparseBlock)), key=lambda b: b.layer_idx)
    assert [b.odp_threshold for b in lblocks] == pytest.approx(odp)
    assert not any(b.gate.norm_topk_prob for b in lblocks)
    assert isinstance(lblocks[1].experts[2].gate_proj, nn.Linear)

    ids = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        ref = loaded(input_ids=ids, use_cache=False).logits
        assert install_cpp_moe_runtime(loaded) == 3
        out = loaded(input_ids=ids, use_cache=False).logits
    assert torch.equal(ref.argmax(-1), out.argmax(-1))
    assert torch.allclose(ref, out, atol=1e-3, rtol=1e-3), (ref - out).abs().max().item()


def test_gguf_export_roundtrip(tmp_path):
    torch.manual_seed(0)
    hf_cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
    )
    qcfg = Q1MoEConfig()
    qcfg.mc_moe.target_avg_bits = 1.75
    model, _ = convert_moe_model(Qwen2MoeForCausalLM(hf_cfg), qcfg)

    native_gguf = export_q1moe_to_gguf(model, qcfg, tmp_path / "model_native.gguf", mode="q1moe_native")
    reader_n = GGUFReader(native_gguf)
    assert reader_n.version == 3
    assert reader_n.metadata["general.architecture"] == "qwen2moe"
    assert reader_n.metadata["q1moe.hadamard_block_size"] == 128
    assert reader_n.metadata["q1moe.zero_expert_count"] == 4
    assert reader_n.tensors["blk.0.ffn_gate_exps.weight"].ggml_type == GGML_TYPE_TQ1_G128
    assert "blk.1.q1moe_gate_res.weight" in reader_n.tensors

    compat_gguf = export_q1moe_to_gguf(model, qcfg, tmp_path / "model_compat.gguf", mode="stock_compat")
    reader_c = GGUFReader(compat_gguf)
    assert reader_c.tensors["blk.0.ffn_gate_exps.weight"].ggml_type == GGML_TYPE_F16

