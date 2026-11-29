"""Tests for C++ TQ1_G128 + MoE++ numerical parity with PyTorch, GGUF v3, and Colab notebook."""

import ast
import json
from pathlib import Path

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
            self.prev_router_logits = p
        def record(self, *args, **kwargs):
            pass

    block._runtime_tracker = _SinglePrevTracker(prev_logits)
    with torch.no_grad():
        out_pt = block(x)
    out_cpp, logits_cpp, skipped_slots = cpp_moe_layer_forward(block, x, prev_router_logits=prev_logits)

    assert skipped_slots > 0
    assert torch.allclose(block.last_router_output.logits, logits_cpp, atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_pt, out_cpp, atol=5e-4, rtol=5e-4)


def test_gguf_export_roundtrip_and_colab_notebook_syntax(tmp_path):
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

    # Validate Colab notebook JSON + Python AST syntax in all code cells
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "q1moe_colab_prototype.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
