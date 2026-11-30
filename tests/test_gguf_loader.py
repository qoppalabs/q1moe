"""GGUF -> PyTorch loader round-trip: exported q1moe_native GGUF must reproduce the converted model."""

import pytest
import torch
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from q1moe.config import Q1MoEConfig
from q1moe.export.gguf_loader import load_q1moe_gguf
from q1moe.export.gguf_writer import export_q1moe_to_gguf
from q1moe.models.converter import convert_moe_model


def _mini_cfg():
    return Qwen2MoeConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=6,
        num_experts_per_tok=2,
        norm_topk_prob=False,
    )


@pytest.mark.parametrize("quantize_shared", [False, True])
def test_gguf_loader_reproduces_converted_model(tmp_path, quantize_shared):
    torch.manual_seed(5)
    hf_cfg = _mini_cfg()
    qcfg = Q1MoEConfig()
    qcfg.ternary.quantize_shared_experts = quantize_shared
    model, _ = convert_moe_model(Qwen2MoeForCausalLM(hf_cfg), qcfg)
    model.eval()

    # Perturb routers so zero-compute / constant experts and gate-residual weights are non-trivial.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".gate." in n or "zero_experts" in n:
                p.add_(torch.randn_like(p) * 0.05)

    path = export_q1moe_to_gguf(model, qcfg, tmp_path / "m.gguf", mode="q1moe_native")
    loaded, lcfg = load_q1moe_gguf(path, device="cpu", hf_config=hf_cfg, dtype=torch.float32)

    assert lcfg.ternary.quantize_shared_experts == quantize_shared
    ids = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        ref = model(input_ids=ids, use_cache=False).logits
        out = loaded(input_ids=ids, use_cache=False).logits
    # Attention/embedding weights are stored as FP16 in the GGUF, so allow FP16 rounding.
    assert torch.allclose(ref, out, atol=5e-2, rtol=5e-2), (ref - out).abs().max().item()
    assert torch.equal(ref.argmax(-1), out.argmax(-1))
