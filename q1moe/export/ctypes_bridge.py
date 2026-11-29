"""Python ctypes bridge to libq1moe_ggml.so for C++ numerical parity and CPU acceleration."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np
    import torch
    from q1moe.models.tc_router import Q1MoESparseBlock
    from q1moe.quant.ternary_g128 import TernaryG128Linear

_CPP_DIR = Path(__file__).resolve().parents[2] / "cpp"
_BUILD_DIR = _CPP_DIR / "build"
_LIB_INSTANCE: Optional[ctypes.CDLL] = None


def _find_lib_path() -> Optional[Path]:
    for candidate in (_BUILD_DIR / "libq1moe_ggml.so", _BUILD_DIR / "libq1moe_ggml.dylib"):
        if candidate.exists():
            return candidate
    return None


def ensure_cpp_built() -> Path:
    """Compile libq1moe_ggml.so via CMake if not already built."""
    lib_path = _find_lib_path()
    if lib_path is not None:
        return lib_path
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["cmake", "-S", str(_CPP_DIR), "-B", str(_BUILD_DIR), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(_BUILD_DIR), "-j4"],
        check=True,
    )
    lib_path = _find_lib_path()
    if lib_path is None:
        raise FileNotFoundError(f"Failed to locate compiled libq1moe_ggml in {_BUILD_DIR}")
    return lib_path


def load_q1moe_cpp_lib() -> ctypes.CDLL:
    """Load libq1moe_ggml.so and configure ctypes function signatures."""
    global _LIB_INSTANCE
    if _LIB_INSTANCE is not None:
        return _LIB_INSTANCE

    lib = ctypes.CDLL(str(ensure_cpp_built()))
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_void_p = ctypes.c_void_p

    lib.q1moe_generate_signs.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_char_p, c_f32_p]
    lib.q1moe_generate_signs.restype = None

    lib.q1moe_fwht_inplace.argtypes = [c_f32_p, ctypes.c_int, ctypes.c_int, c_f32_p, ctypes.c_int]
    lib.q1moe_fwht_inplace.restype = None

    lib.q1moe_quantize_row_tq1_g128.argtypes = [c_f32_p, c_void_p, ctypes.c_int]
    lib.q1moe_quantize_row_tq1_g128.restype = None

    lib.q1moe_dequantize_row_tq1_g128.argtypes = [c_void_p, c_f32_p, ctypes.c_int]
    lib.q1moe_dequantize_row_tq1_g128.restype = None

    lib.q1moe_gemv_tq1_g128.argtypes = [ctypes.c_int, ctypes.c_int, c_void_p, c_f32_p, c_f32_p, c_f32_p]
    lib.q1moe_gemv_tq1_g128.restype = None

    lib.q1moe_moe_forward_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_i32_p, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_float, ctypes.c_float,
        c_void_p, c_void_p, c_void_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_int, c_void_p, c_void_p, c_void_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        c_f32_p, c_f32_p, c_i64_p,
    ]
    lib.q1moe_moe_forward_f32.restype = None

    _LIB_INSTANCE = lib
    return lib


def pack_ternary_layer_bytes(layer: "TernaryG128Linear") -> "np.ndarray":
    """Pack a TernaryG128Linear into contiguous C block_tq1_g128 bytes [num_groups, 28]."""
    import numpy as np
    import torch
    from q1moe.quant.ternary_g128 import TQ1_G128_PACKED_BYTES

    scales_f16 = layer.scales.detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    qs_u8 = layer.packed_trits.detach().cpu().numpy().reshape(-1, TQ1_G128_PACKED_BYTES)
    blocks = np.concatenate([scales_f16, qs_u8], axis=1)
    return np.ascontiguousarray(blocks, dtype=np.uint8)


def cpp_fwht(x: "torch.Tensor", signs: Optional["torch.Tensor"] = None, block_size: int = 128) -> "torch.Tensor":
    """Execute C++ q1moe_fwht_inplace on a 2D tensor [n_vecs, dim]."""
    import numpy as np
    import torch

    lib = load_q1moe_cpp_lib()
    arr = np.ascontiguousarray(x.detach().cpu().float().numpy().copy(), dtype=np.float32)
    n_vecs, dim = arr.shape
    signs_arr = (
        np.ascontiguousarray(signs.detach().cpu().float().numpy(), dtype=np.float32)
        if signs is not None
        else None
    )
    signs_ptr = signs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if signs_arr is not None else None
    lib.q1moe_fwht_inplace(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_vecs,
        dim,
        signs_ptr,
        int(block_size),
    )
    return torch.from_numpy(arr)


def cpp_dequantize_tq1_g128(layer: "TernaryG128Linear") -> "torch.Tensor":
    """Dequantize a TernaryG128Linear's rotated weight rows using C++ kernel."""
    import numpy as np
    import torch

    lib = load_q1moe_cpp_lib()
    blocks = pack_ternary_layer_bytes(layer)
    blocks_per_row = layer.padded_in_features // layer.group_size
    row_bytes = blocks_per_row * 28
    out = np.zeros((layer.out_features, layer.in_features), dtype=np.float32)
    for r in range(layer.out_features):
        ptr = ctypes.c_void_p(blocks.ctypes.data + r * row_bytes)
        row_out = np.ascontiguousarray(out[r])
        lib.q1moe_dequantize_row_tq1_g128(
            ptr,
            row_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            layer.in_features,
        )
        out[r] = row_out
    return torch.from_numpy(out)


def cpp_gemv_tq1_g128(layer: "TernaryG128Linear", x_rot: "torch.Tensor") -> "torch.Tensor":
    """Run C++ q1moe_gemv_tq1_g128 on an already rotated 1D vector x_rot."""
    import numpy as np
    import torch

    lib = load_q1moe_cpp_lib()
    blocks = pack_ternary_layer_bytes(layer)
    x_np = np.ascontiguousarray(x_rot.detach().cpu().float().numpy(), dtype=np.float32)
    bias_np = (
        np.ascontiguousarray(layer.bias.detach().cpu().float().numpy(), dtype=np.float32)
        if layer.bias is not None
        else None
    )
    out = np.zeros((layer.out_features,), dtype=np.float32)
    lib.q1moe_gemv_tq1_g128(
        layer.out_features,
        layer.in_features,
        ctypes.c_void_p(blocks.ctypes.data),
        x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        bias_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if bias_np is not None else None,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return torch.from_numpy(out)


def _gather_expert_blocks_and_signs(
    experts: "torch.nn.ModuleList",
    proj_name: str,
) -> Tuple["np.ndarray", Optional["np.ndarray"], int]:
    import numpy as np

    blocks_list = []
    signs_list = []
    block_size = 1
    for exp in experts:
        lin = getattr(exp, proj_name)
        block_size = lin.block_size
        blocks_list.append(pack_ternary_layer_bytes(lin))
        if lin.signs is not None:
            signs_list.append(lin.signs.detach().cpu().float().numpy())
    blocks_np = np.ascontiguousarray(np.concatenate(blocks_list, axis=0), dtype=np.uint8)
    signs_np = np.ascontiguousarray(np.stack(signs_list, axis=0), dtype=np.float32) if signs_list else None
    return blocks_np, signs_np, block_size


def cpp_moe_layer_forward(
    block: "Q1MoESparseBlock",
    x: "torch.Tensor",
    prev_router_logits: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", "torch.Tensor", int]:
    """Execute a full Q1MoESparseBlock via the compiled C++ q1moe_moe_forward_f32 kernel."""
    import numpy as np
    import torch

    lib = load_q1moe_cpp_lib()
    orig_shape = x.shape
    x_flat = np.ascontiguousarray(x.detach().cpu().float().reshape(-1, block.hidden_size).numpy(), dtype=np.float32)
    n_tokens, hidden_size = x_flat.shape
    moe_inter_size = block.experts[0].gate_proj.out_features

    gate_blocks, gate_signs, bs_in = _gather_expert_blocks_and_signs(block.experts, "gate_proj")
    up_blocks, up_signs, _ = _gather_expert_blocks_and_signs(block.experts, "up_proj")
    down_blocks, down_signs, bs_inter = _gather_expert_blocks_and_signs(block.experts, "down_proj")

    type_map = {"zero": 0, "copy": 1, "constant": 2}
    z_types = np.ascontiguousarray([type_map[t] for t in block.zero_expert_types], dtype=np.int32)

    const_w_list, const_b_list, const_v_list = [], [], []
    for ze in block.zero_experts:
        if getattr(ze, "expert_type", "") == "constant":
            const_w_list.append(ze.proj.weight.detach().cpu().float().numpy())
            const_b_list.append(ze.proj.bias.detach().cpu().float().numpy())
            const_v_list.append(ze.const_vec.detach().cpu().float().numpy())
    const_w = np.ascontiguousarray(np.stack(const_w_list, axis=0), dtype=np.float32) if const_w_list else None
    const_b = np.ascontiguousarray(np.stack(const_b_list, axis=0), dtype=np.float32) if const_b_list else None
    const_v = np.ascontiguousarray(np.stack(const_v_list, axis=0), dtype=np.float32) if const_v_list else None

    router = block.gate
    r_w = np.ascontiguousarray(router.weight.detach().cpu().float().numpy(), dtype=np.float32)
    r_b = np.ascontiguousarray(router.bias.detach().cpu().float().numpy(), dtype=np.float32)
    prev_np = (
        np.ascontiguousarray(prev_router_logits.detach().cpu().float().numpy(), dtype=np.float32)
        if prev_router_logits is not None
        else None
    )
    res_proj_np = (
        np.ascontiguousarray(router.gate_res_proj.weight.detach().cpu().float().numpy(), dtype=np.float32)
        if router.gate_res_proj is not None
        else None
    )
    res_beta = float(router.gate_res_beta.item()) if router.gate_res_beta is not None else 0.0

    has_sh = 1 if block.shared_expert is not None else 0
    sh_inter = block.shared_expert.gate_proj.out_features if has_sh else 0
    sh_g = pack_ternary_layer_bytes(block.shared_expert.gate_proj) if has_sh else None
    sh_u = pack_ternary_layer_bytes(block.shared_expert.up_proj) if has_sh else None
    sh_d = pack_ternary_layer_bytes(block.shared_expert.down_proj) if has_sh else None
    sh_gs = (
        np.ascontiguousarray(block.shared_expert.gate_proj.signs.detach().cpu().float().numpy(), dtype=np.float32)
        if has_sh and block.shared_expert.gate_proj.signs is not None
        else None
    )
    sh_us = (
        np.ascontiguousarray(block.shared_expert.up_proj.signs.detach().cpu().float().numpy(), dtype=np.float32)
        if has_sh and block.shared_expert.up_proj.signs is not None
        else None
    )
    sh_ds = (
        np.ascontiguousarray(block.shared_expert.down_proj.signs.detach().cpu().float().numpy(), dtype=np.float32)
        if has_sh and block.shared_expert.down_proj.signs is not None
        else None
    )
    sh_gate_inp = (
        np.ascontiguousarray(block.shared_expert_gate.weight.detach().cpu().float().reshape(-1).numpy(), dtype=np.float32)
        if block.shared_expert_gate is not None
        else None
    )

    out_np = np.zeros((n_tokens, hidden_size), dtype=np.float32)
    out_r_np = np.zeros((n_tokens, router.total_choices), dtype=np.float32)
    skipped_c = ctypes.c_int64(0)

    def _f32_p(arr: Optional[np.ndarray]):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if arr is not None else None

    def _void_p(arr: Optional[np.ndarray]):
        return ctypes.c_void_p(arr.ctypes.data) if arr is not None else None

    lib.q1moe_moe_forward_f32(
        n_tokens,
        hidden_size,
        moe_inter_size,
        router.num_ffn_experts,
        router.top_k,
        1 if router.norm_topk_prob else 0,
        router.num_zero_experts,
        z_types.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if z_types.size > 0 else None,
        1 if router.tc_enabled else 0,
        1 if block.merge_opposite_signs else 0,
        _f32_p(x_flat),
        _f32_p(r_w),
        _f32_p(r_b),
        _f32_p(prev_np),
        _f32_p(res_proj_np),
        res_beta,
        float(block.odp_threshold),
        _void_p(gate_blocks),
        _void_p(up_blocks),
        _void_p(down_blocks),
        _f32_p(gate_signs),
        _f32_p(up_signs),
        _f32_p(down_signs),
        bs_in,
        bs_inter,
        _f32_p(const_w),
        _f32_p(const_b),
        _f32_p(const_v),
        has_sh,
        sh_inter,
        _void_p(sh_g),
        _void_p(sh_u),
        _void_p(sh_d),
        _f32_p(sh_gs),
        _f32_p(sh_us),
        _f32_p(sh_ds),
        _f32_p(sh_gate_inp),
        _f32_p(out_np),
        _f32_p(out_r_np),
        ctypes.byref(skipped_c),
    )

    return torch.from_numpy(out_np).reshape(orig_shape), torch.from_numpy(out_r_np), int(skipped_c.value)
