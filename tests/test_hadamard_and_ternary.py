"""Tests for Blockwise Hadamard rotation and Ternary g128 1.75 bpw quantization."""

import torch
import torch.nn as nn

from q1moe.config import TernaryG128Config
from q1moe.quant.hadamard import (
    apply_inverse_orthogonal_rotation,
    apply_orthogonal_rotation,
    deterministic_sign_vector,
    resolve_hadamard_block_size,
)
from q1moe.quant.ternary_g128 import (
    TernaryG128Linear,
    pack_trits_tq1_g128,
    quantize_ternary_g128,
    unpack_trits_tq1_g128,
)


def test_hadamard_orthogonality_and_inner_product_preservation():
    torch.manual_seed(0)
    # Test Qwen1.5-MoE-A2.7B dimensions: 2048 (16*128) and 1408 (11*128)
    assert resolve_hadamard_block_size(2048) == 128
    assert resolve_hadamard_block_size(1408) == 128
    assert resolve_hadamard_block_size(5632) == 128
    assert resolve_hadamard_block_size(192) == 64

    dim = 1408
    signs = deterministic_sign_vector(dim, seed=0x514D4F45, layer_tag="L0.E0.down")
    w = torch.randn(32, dim)
    x = torch.randn(4, dim)

    w_rot = apply_orthogonal_rotation(w, signs, block_size=128)
    x_rot = apply_orthogonal_rotation(x, signs, block_size=128)

    ref = x @ w.t()
    rot_dot = x_rot @ w_rot.t()
    assert torch.allclose(ref, rot_dot, atol=1e-4, rtol=1e-4)

    w_inv = apply_inverse_orthogonal_rotation(w_rot, signs, block_size=128)
    assert torch.allclose(w, w_inv, atol=1e-5, rtol=1e-5)


def test_hadamard_reduces_ternary_mse_on_outlier_weights():
    torch.manual_seed(7)
    w = torch.randn(64, 256) * 0.25
    # Inject a strong outlier channel alongside active bulk weights (classic LLM outlier pattern)
    w[:, 3] = 5.0
    w[:, 131] = -5.0

    trits_raw, scales_raw = quantize_ternary_g128(w, group_size=128)
    w_rec_raw = (trits_raw.float() * scales_raw.float()).reshape(64, 256)
    mse_raw = torch.mean((w - w_rec_raw) ** 2).item()

    signs = deterministic_sign_vector(256, seed=123, layer_tag="outlier")
    w_rot = apply_orthogonal_rotation(w, signs, block_size=128)
    trits_rot, scales_rot = quantize_ternary_g128(w_rot, group_size=128)
    w_rot_rec = (trits_rot.float() * scales_rot.float()).reshape(64, 256)
    w_rec_had = apply_inverse_orthogonal_rotation(w_rot_rec, signs, block_size=128)
    mse_had = torch.mean((w - w_rec_had) ** 2).item()

    assert mse_had * 2.0 < mse_raw


def test_pack_unpack_tq1_g128_bit_exact_and_175_bpw():
    torch.manual_seed(42)
    trits = torch.randint(-1, 2, (17, 128), dtype=torch.int8)
    packed = pack_trits_tq1_g128(trits)
    assert packed.shape == (17, 26)
    assert packed.dtype == torch.uint8

    unpacked = unpack_trits_tq1_g128(packed)
    assert unpacked.dtype == torch.int8
    assert torch.equal(trits, unpacked)

    lin = nn.Linear(1408, 256, bias=False)
    cfg = TernaryG128Config(group_size=128, hadamard_rotation=True)
    tlin = TernaryG128Linear.from_linear(lin, cfg, layer_tag="test.qwen_dim")
    assert abs(tlin.effective_bpw() - 1.75) < 1e-6

    x = torch.randn(2, 5, 1408)
    y = tlin(x)
    assert y.shape == (2, 5, 256)
    assert torch.isfinite(y).all()


def test_batched_3d_matches_per_expert_from_linear():
    torch.manual_seed(9)
    cfg = TernaryG128Config(group_size=128, hadamard_rotation=True)
    w_3d = torch.randn(4, 64, 256)
    tags = [f"L0.E{e}.gate" for e in range(4)]
    acts = [torch.rand(256) + 0.1 if e % 2 == 0 else None for e in range(4)]

    batched = TernaryG128Linear.from_batched_3d(w_3d, cfg, tags, act_sq_diags=acts)
    assert len(batched) == 4

    x = torch.randn(3, 256)
    for e in range(4):
        lin = nn.Linear(256, 64, bias=False)
        with torch.no_grad():
            lin.weight.copy_(w_3d[e])
        single = TernaryG128Linear.from_linear(lin, cfg, layer_tag=tags[e], act_sq_diag=acts[e])
        assert torch.equal(batched[e].packed_trits, single.packed_trits)
        assert torch.allclose(batched[e].scales, single.scales, atol=1e-6)
        assert torch.allclose(batched[e](x), single(x), atol=1e-5)
