"""Python ctypes bridge to libq1moe_ggml.so for C++ numerical parity and CPU acceleration."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Tuple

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
    """Compile libq1moe_ggml.so via CMake if missing or older than the C++ sources (the ABI changes)."""
    lib_path = _find_lib_path()
    sources = (_CPP_DIR / "q1moe_ggml.cpp", _CPP_DIR / "q1moe_ggml.h", _CPP_DIR / "CMakeLists.txt")
    if lib_path is not None and lib_path.stat().st_mtime >= max(s.stat().st_mtime for s in sources):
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

    lib.q1moe_dequantize_row_tq1_g128.argtypes = [c_void_p, c_f32_p, ctypes.c_int]
    lib.q1moe_dequantize_row_tq1_g128.restype = None
    lib.q1moe_quantize_row_tq1_g128.argtypes = [c_void_p, c_void_p, ctypes.c_int]
    lib.q1moe_quantize_row_tq1_g128.restype = None
    lib.q1moe_repack_q2.argtypes = [c_void_p, c_void_p, ctypes.c_int]
    lib.q1moe_repack_q2.restype = None
    lib.q1moe_from_ptq1.argtypes = [c_void_p, c_void_p, ctypes.c_int]
    lib.q1moe_from_ptq1.restype = None
    lib.q1moe_gemv_q4.argtypes = [ctypes.c_int, ctypes.c_int, c_void_p, c_void_p, c_void_p, c_void_p]
    lib.q1moe_gemv_q4.restype = None

    lib.q1moe_gemv_tq1_g128.argtypes = [ctypes.c_int, ctypes.c_int, c_void_p, c_f32_p, c_f32_p, c_f32_p]
    lib.q1moe_gemv_tq1_g128.restype = None

    c_int, c_float = ctypes.c_int, ctypes.c_float
    lib.q1moe_moe_forward_f32.argtypes = [
        c_int, c_int, c_int, c_int, c_int, c_int,  # n_tokens .. norm_topk_prob
        c_int, c_i32_p, c_int, c_int,  # num_zero_experts, zero_types, tc_enabled, dispatch_flags
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_float,  # x, router w/b, prev logits, gate residual
        c_float, c_float,  # odp_threshold, odp_protect_quantile
        c_void_p, c_void_p, c_void_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int,  # TQ1 experts, signs, blocks
        c_i32_p, c_f32_p, c_f32_p, c_f32_p,  # expert_dense_slot, dense gate/up/down
        c_f32_p, c_f32_p, c_f32_p,  # constant experts
        c_int, c_int, c_int,  # has_shared_expert, shexp_inter_size, shexp_dense
        c_void_p, c_void_p, c_void_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int,  # TQ1 shexp, signs, blocks
        c_f32_p, c_f32_p, c_f32_p, c_f32_p,  # dense shexp gate/up/down, shexp gate_inp
        c_f32_p, c_f32_p, c_i64_p,  # out, out_router_logits, out_skipped
    ]
    lib.q1moe_moe_forward_f32.restype = None

    _LIB_INSTANCE = lib
    return lib


def cpp_pack_g128(weight: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Quantize aligned rotated rows in one native call, without full-size grid-search temporaries."""
    import torch

    if weight.device.type != "cpu" or weight.shape[-1] % 128 or weight.numel() >= 2**31 - 128:
        raise ValueError("Expected a CPU matrix of aligned g128 rows fitting a signed int.")
    src = weight.detach().float().contiguous()
    blocks = torch.empty((src.numel() // 128, 28), dtype=torch.uint8)
    load_q1moe_cpp_lib().q1moe_quantize_row_tq1_g128(src.data_ptr(), blocks.data_ptr(), src.numel())
    return blocks[:, 2:], blocks[:, :2].view(torch.float16)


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

    from q1moe.quant.ternary_g128 import TQ1_G128_TOTAL_BYTES_PER_GROUP, pack_ternary_layer_bytes

    lib = load_q1moe_cpp_lib()
    blocks = pack_ternary_layer_bytes(layer)
    blocks_per_row = layer.padded_in_features // layer.group_size
    row_bytes = blocks_per_row * TQ1_G128_TOTAL_BYTES_PER_GROUP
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

    from q1moe.quant.ternary_g128 import pack_ternary_layer_bytes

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


_PROJS = ("gate_proj", "up_proj", "down_proj")


@dataclass
class CppMoEPack:
    """Kernel-ready numpy copy of one Q1MoESparseBlock (rebuild after its weights change)."""

    moe_inter: int
    bs_in: int
    bs_inter: int
    tq1: Dict[str, Optional["np.ndarray"]]  # proj -> uint8 [E * groups, 28]; dense experts' slots are zero blocks
    signs: Dict[str, Optional["np.ndarray"]]  # proj -> f32 [E, in]
    dense_slot: "np.ndarray"  # int32 [E]: -1 = TQ1, k = row in dense stacks
    dense: Dict[str, Optional["np.ndarray"]]  # proj -> f32 [n_dense, out, in]
    z_types: "np.ndarray"
    const_w: Optional["np.ndarray"]
    const_b: Optional["np.ndarray"]
    const_v: Optional["np.ndarray"]
    router_w: "np.ndarray"
    router_b: "np.ndarray"
    res_proj: Optional["np.ndarray"]
    res_beta: float
    sh_inter: int
    sh_dense: int
    sh_bs_in: int
    sh_bs_inter: int
    sh_tq1: Dict[str, Optional["np.ndarray"]]
    sh_signs: Dict[str, Optional["np.ndarray"]]
    sh_dense_w: Dict[str, Optional["np.ndarray"]]
    sh_gate_inp: Optional["np.ndarray"]
    packed_q2: bool = False


def _f32(t: Optional["torch.Tensor"]) -> Optional["np.ndarray"]:
    import numpy as np

    if t is None:
        return None
    return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)


def _dense_f32(lin: "torch.nn.Module") -> "np.ndarray":
    """F32 weight in the original (unrotated) basis for a dense or ternary projection."""
    import torch

    from q1moe.quant.hadamard import apply_inverse_orthogonal_rotation
    from q1moe.quant.ternary_g128 import TernaryG128Linear

    if getattr(lin, "bias", None) is not None:
        raise NotImplementedError(f"C++ MoE kernel has no expert biases ({type(lin).__name__} has one).")
    if isinstance(lin, TernaryG128Linear):
        w = lin.dequantize_weight_rot(dtype=torch.float32)
        if lin.hadamard_rotation:
            w = apply_inverse_orthogonal_rotation(w, lin.signs, block_size=lin.block_size)
        return _f32(w)
    return _f32(lin.weight)


def _check_silu(module: "torch.nn.Module") -> None:
    act = getattr(module, "act_fn", None)  # HF MLPs; SwiGLUBundleExpert always uses SiLU
    if act is not None and type(act).__name__ not in {"SiLU", "SiLUActivation"}:
        raise NotImplementedError(f"C++ MoE kernel implements SwiGLU only; got activation {type(act).__name__}.")


def _zero_tq1_blocks(num_groups: int) -> "np.ndarray":
    import numpy as np

    from q1moe.quant.ternary_g128 import TQ1_G128_TOTAL_BYTES_PER_GROUP

    blocks = np.full((num_groups, TQ1_G128_TOTAL_BYTES_PER_GROUP), 121, dtype=np.uint8)  # all trits 0
    blocks[:, :2] = 0  # fp16 scale 0
    return blocks


def prepare_cpp_moe_block(block: "Q1MoESparseBlock") -> CppMoEPack:
    """Pack a block for q1moe_moe_forward_f32 (ternary or dense experts, ternary or dense shared expert)."""
    import numpy as np

    from q1moe.quant.ternary_g128 import TernaryG128Linear, pack_ternary_layer_bytes

    experts = list(block.experts)
    for exp in experts:
        _check_silu(exp)
    is_tq1 = [all(isinstance(getattr(exp, p), TernaryG128Linear) for p in _PROJS) for exp in experts]
    ref = next((exp for exp, ok in zip(experts, is_tq1) if ok), None)
    dense_ids = [i for i, ok in enumerate(is_tq1) if not ok]

    tq1: Dict[str, Optional[np.ndarray]] = {}
    signs: Dict[str, Optional[np.ndarray]] = {}
    for p in _PROJS:
        if ref is None:
            tq1[p] = signs[p] = None
            continue
        lin_ref = getattr(ref, p)
        zero = _zero_tq1_blocks(lin_ref.num_groups)
        tq1[p] = np.ascontiguousarray(
            np.concatenate([pack_ternary_layer_bytes(getattr(exp, p)) if ok else zero for exp, ok in zip(experts, is_tq1)])
        )
        if lin_ref.signs is None:
            signs[p] = None
        else:
            ones = np.ones(lin_ref.in_features, dtype=np.float32)
            signs[p] = np.ascontiguousarray(
                np.stack([_f32(getattr(exp, p).signs) if ok else ones for exp, ok in zip(experts, is_tq1)])
            )
    dense_slot = np.full(len(experts), -1, dtype=np.int32)
    dense_slot[dense_ids] = np.arange(len(dense_ids), dtype=np.int32)
    dense = {
        p: np.ascontiguousarray(np.stack([_dense_f32(getattr(experts[i], p)) for i in dense_ids])) if dense_ids else None
        for p in _PROJS
    }

    type_map = {"zero": 0, "copy": 1, "constant": 2}
    consts = [z for z in block.zero_experts if getattr(z, "expert_type", "") == "constant"]
    router = block.gate

    sh = block.shared_expert
    sh_tq1: Dict[str, Optional[np.ndarray]] = {p: None for p in _PROJS}
    sh_signs: Dict[str, Optional[np.ndarray]] = {p: None for p in _PROJS}
    sh_dense_w: Dict[str, Optional[np.ndarray]] = {p: None for p in _PROJS}
    sh_inter = sh_dense = 0
    sh_bs_in = sh_bs_inter = 1
    if sh is not None:
        _check_silu(sh)
        sh_inter = int(sh.gate_proj.out_features)
        if all(isinstance(getattr(sh, p), TernaryG128Linear) for p in _PROJS):
            for p in _PROJS:
                sh_tq1[p] = pack_ternary_layer_bytes(getattr(sh, p))
                sh_signs[p] = _f32(getattr(sh, p).signs)
            sh_bs_in, sh_bs_inter = sh.gate_proj.block_size, sh.down_proj.block_size
        else:
            sh_dense = 1
            sh_dense_w = {p: _dense_f32(getattr(sh, p)) for p in _PROJS}

    return CppMoEPack(
        moe_inter=int(experts[0].gate_proj.out_features),
        bs_in=ref.gate_proj.block_size if ref is not None else 1,
        bs_inter=ref.down_proj.block_size if ref is not None else 1,
        tq1=tq1,
        signs=signs,
        dense_slot=dense_slot,
        dense=dense,
        z_types=np.ascontiguousarray([type_map[t] for t in block.zero_expert_types], dtype=np.int32),
        const_w=np.ascontiguousarray(np.stack([_f32(c.proj.weight) for c in consts])) if consts else None,
        const_b=np.ascontiguousarray(np.stack([_f32(c.proj.bias) for c in consts])) if consts else None,
        const_v=np.ascontiguousarray(np.stack([_f32(c.const_vec) for c in consts])) if consts else None,
        router_w=_f32(router.weight),
        router_b=_f32(router.bias),
        res_proj=_f32(router.gate_res_proj.weight) if router.gate_res_proj is not None else None,
        res_beta=float(router.gate_res_beta.item()) if router.gate_res_beta is not None else 0.0,
        sh_inter=sh_inter,
        sh_dense=sh_dense,
        sh_bs_in=sh_bs_in,
        sh_bs_inter=sh_bs_inter,
        sh_tq1=sh_tq1,
        sh_signs=sh_signs,
        sh_dense_w=sh_dense_w,
        sh_gate_inp=_f32(block.shared_expert_gate.weight.reshape(-1)) if block.shared_expert_gate is not None else None,
    )


def cpp_moe_layer_forward(
    block: "Q1MoESparseBlock",
    x: "torch.Tensor",
    prev_router_logits: Optional["torch.Tensor"] = None,
    pack: Optional[CppMoEPack] = None,
) -> Tuple["torch.Tensor", "torch.Tensor", int]:
    """Execute a full Q1MoESparseBlock (eval semantics) via the compiled C++ q1moe_moe_forward_f32 kernel."""
    import numpy as np
    import torch

    from q1moe.models.tc_router import ODP_PROTECT_TOP_FRACTION

    lib = load_q1moe_cpp_lib()
    pk = pack if pack is not None else prepare_cpp_moe_block(block)
    router = block.gate
    orig_shape = x.shape
    x_flat = _f32(x.reshape(-1, block.hidden_size))
    n_tokens, hidden_size = x_flat.shape
    prev_np = _f32(prev_router_logits) if (prev_router_logits is not None and pk.res_proj is not None) else None
    # Same gates as HeteroTernaryRouter: ODP only in eval mode; quantile q as torch.quantile receives it.
    odp = float(block.odp_threshold) if not router.training else 0.0
    protect_q = max(0.0, min(1.0, 1.0 - ODP_PROTECT_TOP_FRACTION)) if ODP_PROTECT_TOP_FRACTION > 0.0 else 1.0

    out_np = np.zeros((n_tokens, hidden_size), dtype=np.float32)
    out_r_np = np.zeros((n_tokens, router.total_choices), dtype=np.float32)
    skipped_c = ctypes.c_int64(0)

    def f32p(arr: Optional["np.ndarray"]):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if arr is not None else None

    def i32p(arr: Optional["np.ndarray"]):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if arr is not None and arr.size > 0 else None

    def voidp(arr: Optional["np.ndarray"]):
        return ctypes.c_void_p(arr.ctypes.data) if arr is not None else None

    lib.q1moe_moe_forward_f32(
        n_tokens,
        hidden_size,
        pk.moe_inter,
        router.num_ffn_experts,
        router.top_k,
        1 if router.norm_topk_prob else 0,
        router.num_zero_experts,
        i32p(pk.z_types),
        1 if router.tc_enabled else 0,
        int(block.merge_opposite_signs) | (int(pk.packed_q2) << 1),
        f32p(x_flat),
        f32p(pk.router_w),
        f32p(pk.router_b),
        f32p(prev_np),
        f32p(pk.res_proj),
        pk.res_beta,
        odp,
        protect_q,
        voidp(pk.tq1["gate_proj"]),
        voidp(pk.tq1["up_proj"]),
        voidp(pk.tq1["down_proj"]),
        f32p(pk.signs["gate_proj"]),
        f32p(pk.signs["up_proj"]),
        f32p(pk.signs["down_proj"]),
        pk.bs_in,
        pk.bs_inter,
        i32p(pk.dense_slot),
        f32p(pk.dense["gate_proj"]),
        f32p(pk.dense["up_proj"]),
        f32p(pk.dense["down_proj"]),
        f32p(pk.const_w),
        f32p(pk.const_b),
        f32p(pk.const_v),
        1 if pk.sh_inter > 0 else 0,
        pk.sh_inter,
        pk.sh_dense,
        voidp(pk.sh_tq1["gate_proj"]),
        voidp(pk.sh_tq1["up_proj"]),
        voidp(pk.sh_tq1["down_proj"]),
        f32p(pk.sh_signs["gate_proj"]),
        f32p(pk.sh_signs["up_proj"]),
        f32p(pk.sh_signs["down_proj"]),
        pk.sh_bs_in,
        pk.sh_bs_inter,
        f32p(pk.sh_dense_w["gate_proj"]),
        f32p(pk.sh_dense_w["up_proj"]),
        f32p(pk.sh_dense_w["down_proj"]),
        f32p(pk.sh_gate_inp),
        f32p(out_np),
        f32p(out_r_np),
        ctypes.byref(skipped_c),
    )

    out = torch.from_numpy(out_np).reshape(orig_shape)
    return out, torch.from_numpy(out_r_np), int(skipped_c.value)


def _repack_q2(pack: CppMoEPack) -> None:
    import numpy as np

    lib = load_q1moe_cpp_lib()
    for weights in (pack.tq1, pack.sh_tq1):
        for name, src in weights.items():
            if src is not None:
                dst = np.empty((len(src), 34), dtype=np.uint8)
                lib.q1moe_repack_q2(src.ctypes.data, dst.ctypes.data, len(src))
                weights[name] = dst
    pack.packed_q2 = True


def _install_q4_gemv(lin: "torch.nn.Linear", packed: "np.ndarray") -> None:
    import torch

    lib = load_q1moe_cpp_lib()
    original = lin.forward

    def forward(x):
        if torch.is_grad_enabled() or x.numel() != lin.in_features or x.device.type != "cpu":
            return original(x)
        src = x.float().contiguous()
        out = torch.empty((*x.shape[:-1], lin.out_features), dtype=torch.float32)
        bias = lin.bias.float().contiguous() if lin.bias is not None else None
        lib.q1moe_gemv_q4(lin.out_features, lin.in_features, packed.ctypes.data, src.data_ptr(),
                          bias.data_ptr() if bias is not None else None, out.data_ptr())
        return out.to(x.dtype)

    lin.forward = forward


def install_cpp_moe_runtime(model: "torch.nn.Module") -> int:
    """Route every Q1MoESparseBlock of a CPU eval model through the C++ kernel (weights are packed once).

    Q1MOE_CPP_INT8=1 repacks TQ1 and enables Q4_0 GEMV on single-token projections. Returns the block count.
    """
    import types

    from q1moe.models.tc_router import Q1MoESparseBlock

    def _cpp_forward(self, hidden_states):
        tracker = self._runtime_tracker
        prev = tracker.get_prev_logits(self.layer_idx) if tracker is not None else None
        x_flat = hidden_states.reshape(-1, self.hidden_size)
        if prev is not None and prev.shape[0] != x_flat.shape[0]:
            prev = None
        out, logits, skipped = cpp_moe_layer_forward(self, x_flat, prev_router_logits=prev, pack=self._q1moe_cpp_pack)
        self.last_zero_slots_skipped = skipped
        if tracker is not None:
            tracker.record_logits(self.layer_idx, logits)
        out = out.to(hidden_states.dtype).reshape(hidden_states.shape)
        return (out, logits) if self.return_tuple else out

    n = 0
    for mod in model.modules():
        if isinstance(mod, Q1MoESparseBlock):
            mod._q1moe_cpp_pack = prepare_cpp_moe_block(mod)
            if os.getenv("Q1MOE_CPP_INT8") == "1":
                _repack_q2(mod._q1moe_cpp_pack)
            mod.forward = types.MethodType(_cpp_forward, mod)
            n += 1
        elif hasattr(mod, "_q1moe_q4_blocks") and os.getenv("Q1MOE_CPP_INT8") == "1":
            _install_q4_gemv(mod, mod._q1moe_q4_blocks)
    return n
