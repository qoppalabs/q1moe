"""Triton kernels that read TQ1_G128 packed trits directly (no dequantized weight matrix).

Batch-1 decode is latency bound: a token touches top_k experts, so a layer's matmul has only 2 * top_k
(gate+up) or top_k (down) rows. The matmul therefore splits K over programs (deterministic fp32 partial sums,
reduced by the consuming kernel) so every SM has work, and its tile shape is autotuned per shape bucket.
The sign + Hadamard rotation of the activations and the SwiGLU between gate/up and down are one launch each.

Imported lazily by q1moe.export.triton_runtime: Triton ships with CUDA builds of PyTorch, not CPU ones.
Set TRITON_INTERPRET=1 before importing to run the kernels on CPU tensors (tests, no GPU).
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import triton
from triton import language as tl

from q1moe.quant.ternary_g128 import TQ1_G128_GROUP_SIZE, TQ1_G128_PACKED_BYTES

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def pow2_ceil(v: int) -> int:
    return 1 << max(0, int(v) - 1).bit_length()


@triton.jit
def _hadamard(v, BS: tl.constexpr, INV_SQRT_BS: tl.constexpr):
    """v @ H_BS / sqrt(BS) for a [BS] fp32 vector, H natural-order (Sylvester): H[i, j] = (-1)^popcount(i & j)."""
    q = tl.arange(0, BS)[:, None] & tl.arange(0, BS)[None, :]
    q = q ^ (q >> 8)
    q = q ^ (q >> 4)
    q = q ^ (q >> 2)
    q = q ^ (q >> 1)
    sign = (1 - 2 * (q & 1)).to(tl.float32)
    return tl.sum(v[:, None] * sign, axis=0) * INV_SQRT_BS


@triton.jit
def _rotate_rows_kernel(
    x_ptr,  # [T, K] activations
    eid_ptr,  # int32 [A] expert of each assignment, A = T * KSLOTS
    s_ptr,  # [E, P, K] Rademacher signs (HAS_SIGNS)
    y_ptr,  # fp32 [A * P, K]
    K,
    KSLOTS,
    P: tl.constexpr,
    HAS_SIGNS: tl.constexpr,
    ROT: tl.constexpr,
    BS: tl.constexpr,
    INV_SQRT_BS: tl.constexpr,
):
    r = tl.program_id(0)
    a = r // P
    p = r % P
    i = tl.program_id(1) * BS + tl.arange(0, BS)
    m = i < K
    v = tl.load(x_ptr + (a // KSLOTS).to(tl.int64) * K + i, mask=m, other=0.0).to(tl.float32)
    if HAS_SIGNS:
        e = tl.load(eid_ptr + a).to(tl.int64)
        v = v * tl.load(s_ptr + (e * P + p) * K + i, mask=m, other=0.0).to(tl.float32)
    if ROT:
        v = _hadamard(v, BS, INV_SQRT_BS)
    tl.store(y_ptr + r.to(tl.int64) * K + i, v, mask=m)


@triton.jit
def _swiglu_rotate_kernel(
    p_ptr,  # fp32 [S, 2 * A, N] gate/up partial sums: row 2a = gate, 2a + 1 = up
    eid_ptr,  # int32 [A]
    s_ptr,  # [E, N] signs of the down projection (HAS_SIGNS)
    y_ptr,  # fp32 [A, N]
    A,
    N,
    S,
    HAS_SIGNS: tl.constexpr,
    ROT: tl.constexpr,
    BS: tl.constexpr,
    INV_SQRT_BS: tl.constexpr,
):
    a = tl.program_id(0)
    i = tl.program_id(1) * BS + tl.arange(0, BS)
    m = i < N
    g = tl.zeros([BS], dtype=tl.float32)
    u = tl.zeros([BS], dtype=tl.float32)
    for s in range(S):
        base = (s * 2 * A + 2 * a).to(tl.int64) * N
        g += tl.load(p_ptr + base + i, mask=m, other=0.0)
        u += tl.load(p_ptr + base + N + i, mask=m, other=0.0)
    h = g * tl.sigmoid(g) * u
    if HAS_SIGNS:
        e = tl.load(eid_ptr + a).to(tl.int64)
        h = h * tl.load(s_ptr + e * N + i, mask=m, other=0.0).to(tl.float32)
    if ROT:
        h = _hadamard(h, BS, INV_SQRT_BS)
    tl.store(y_ptr + a.to(tl.int64) * N + i, h, mask=m)


@triton.jit
def _tq1_splitk_kernel(
    x_ptr,  # [R, K] rotated activations, R = A * P
    w_ptr,  # uint8 [E, P * N * G, 26]
    s_ptr,  # [E, P * N * G] group scales
    eid_ptr,  # int32 [A] expert of each assignment
    y_ptr,  # fp32 [S, R, N] partial sums, split s covers groups [s * GPS, (s + 1) * GPS)
    R,
    N,
    K,
    G,
    RB,  # row-count bucket (autotune key only)
    P: tl.constexpr,  # projections stacked per expert (gate+up = 2, down = 1)
    GPS: tl.constexpr,  # groups per split
    GROUP: tl.constexpr,
    NBYTES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GB: tl.constexpr,  # groups per loop iteration
):
    pid_n = tl.program_id(0)
    r = tl.program_id(1)
    sk = tl.program_id(2)
    a = r // P
    p = r % P
    e = tl.load(eid_ptr + a).to(tl.int64)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N
    row = (e * P + p) * N + n.to(tl.int64)  # weight row inside the expert stack
    gl = tl.arange(0, GB)
    j = tl.arange(0, 32)  # byte within a group (26 used)
    j_ok = j < NBYTES
    x_row = x_ptr + r.to(tl.int64) * K
    g_lo = sk * GPS
    g_hi = tl.minimum(g_lo + GPS, G)

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for g0 in range(g_lo, g_hi, GB):
        g = g0 + gl
        g_ok = g < g_hi
        grp = row[:, None] * G + g[None, :]  # [BLOCK_N, GB]
        b = tl.load(
            w_ptr + grp[:, :, None] * NBYTES + j[None, None, :],
            mask=n_mask[:, None, None] & g_ok[None, :, None] & j_ok[None, None, :],
            other=0,
        ).to(tl.int32)
        part = tl.zeros([BLOCK_N, GB, 32], dtype=tl.float32)
        # Byte j holds trits 5j..5j+4 as base-3 digits (least significant first), each stored as trit + 1.
        for d in tl.static_range(5):
            k = g[:, None] * GROUP + 5 * j[None, :] + d  # [GB, 32]
            k_ok = g_ok[:, None] & j_ok[None, :] & (5 * j[None, :] + d < GROUP) & (k < K)
            xv = tl.load(x_row + k, mask=k_ok, other=0.0).to(tl.float32)
            q = (b * 171) >> 9  # b // 3, exact for 0 <= b < 512
            part += (b - 3 * q - 1).to(tl.float32) * xv[None, :, :]
            b = q
        sc = tl.load(s_ptr + grp, mask=n_mask[:, None] & g_ok[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(tl.sum(part, axis=2) * sc, axis=1)
    tl.store(y_ptr + (sk * R + r).to(tl.int64) * N + n, acc, mask=n_mask)


# Each config keeps <= 64 tile elements per thread (two live [BLOCK_N, GB, 32] tensors).
_TQ1_CONFIGS = [
    triton.Config({"BLOCK_N": bn, "GB": gb}, num_warps=w)
    for bn, gb, w in ((16, 2, 1), (16, 4, 2), (32, 2, 2), (32, 4, 4), (64, 2, 4), (64, 4, 8))
]
_tq1_splitk_tuned = triton.autotune(configs=_TQ1_CONFIGS, key=["N", "K", "RB"])(_tq1_splitk_kernel)

_SM_COUNT: dict = {}


def _sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 1
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT:
        _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SM_COUNT[idx]


def groups_per_split(rows: int, n_out: int, groups: int, sms: int) -> int:
    """Shortest K slice per program (power of two) whose programs still fit in about one wave.

    Decode has few rows, so splitting K is what fills the GPU; prefill has enough rows and uses one split.
    """
    base = triton.cdiv(n_out, 32) * rows  # programs per split at the nominal BLOCK_N
    full = pow2_ceil(groups)
    gps = 1
    while gps < full and base * triton.cdiv(groups, gps) > 8 * sms:
        gps *= 2
    return gps


def tq1_rows_partials(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    eid: torch.Tensor,
    n_out: int,
    projs: int = 1,
    gps: Optional[int] = None,
) -> torch.Tensor:
    """Split-K partial sums of y[a * P + p] = W[eid[a], p] @ x[a * P + p] with W read as packed TQ1_G128.

    x: [A * P, K] activations already in the rotated basis; packed: uint8 [E, P * n_out * G, 26];
    scales: [E, P * n_out * G] (any float dtype); eid: int32 [A]. Returns fp32 [S, A * P, n_out]; sum over
    dim 0 for the product (the fused consumers do that in-kernel).
    """
    x = x.contiguous()
    rows, k = x.shape
    groups = packed.shape[1] // (projs * n_out)
    if gps is None:
        gps = groups_per_split(rows, n_out, groups, _sm_count(x.device))
    splits = triton.cdiv(groups, gps)
    y = torch.empty((splits, rows, n_out), device=x.device, dtype=torch.float32)
    if rows == 0:
        return y
    args = (x, packed, scales, eid, y, rows, n_out, k, groups, min(pow2_ceil(rows), 256))
    meta = dict(P=projs, GPS=gps, GROUP=TQ1_G128_GROUP_SIZE, NBYTES=TQ1_G128_PACKED_BYTES)
    if INTERPRET:  # the autotuner benchmarks with CUDA events
        _tq1_splitk_kernel[(triton.cdiv(n_out, 32), rows, splits)](*args, **meta, BLOCK_N=32, GB=2)
    else:
        grid = lambda m: (triton.cdiv(n_out, m["BLOCK_N"]), rows, splits)  # noqa: E731
        _tq1_splitk_tuned[grid](*args, **meta)
    return y


def tq1_rows_matmul(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    eid: torch.Tensor,
    n_out: int,
    projs: int = 1,
) -> torch.Tensor:
    """y[a * P + p] = W[eid[a], p] @ x[a * P + p]; [A * P, n_out] in x.dtype (see tq1_rows_partials)."""
    return tq1_rows_partials(x, packed, scales, eid, n_out, projs).sum(0).to(x.dtype)


def _rot_block(k: int, rot: bool, block_size: int):
    """(rotate?, block, 1/sqrt(block), num_warps): a [block, block] Hadamard tile wants 8 warps at 128."""
    rot = bool(rot) and block_size > 1
    bs = block_size if rot else min(128, pow2_ceil(k))
    return rot, bs, 1.0 / math.sqrt(bs), 8 if rot and bs >= 128 else 4


def rotate_rows(
    x: torch.Tensor,
    eid: torch.Tensor,
    signs: Optional[torch.Tensor],
    projs: int,
    kslots: int,
    rot: bool,
    block_size: int,
) -> torch.Tensor:
    """fp32 [A * projs, K]: row a * projs + p = H_block(signs[eid[a], p] * x[a // kslots]), A = len(eid).

    x: [T, K]; signs: [E, projs, K] or None. The same transform as apply_orthogonal_rotation, in fp32.
    """
    x = x.contiguous()
    k = x.shape[1]
    rows = eid.shape[0] * projs
    y = torch.empty((rows, k), device=x.device, dtype=torch.float32)
    if rows == 0:
        return y
    rot, bs, inv, warps = _rot_block(k, rot, block_size)
    _rotate_rows_kernel[(rows, triton.cdiv(k, bs))](
        x,
        eid,
        signs if signs is not None else x,
        y,
        k,
        kslots,
        P=projs,
        HAS_SIGNS=signs is not None,
        ROT=rot,
        BS=bs,
        INV_SQRT_BS=inv,
        num_warps=warps,
    )
    return y


def swiglu_rotate(
    gu_partials: torch.Tensor,
    eid: torch.Tensor,
    signs: Optional[torch.Tensor],
    rot: bool,
    block_size: int,
) -> torch.Tensor:
    """fp32 [A, N]: H_block(signs[eid[a]] * silu(gate[a]) * up[a]) from [S, 2A, N] gate/up partial sums."""
    s, rows2, n = gu_partials.shape
    a = rows2 // 2
    y = torch.empty((a, n), device=gu_partials.device, dtype=torch.float32)
    if a == 0:
        return y
    rot, bs, inv, warps = _rot_block(n, rot, block_size)
    _swiglu_rotate_kernel[(a, triton.cdiv(n, bs))](
        gu_partials,
        eid,
        signs if signs is not None else gu_partials,
        y,
        a,
        n,
        s,
        HAS_SIGNS=signs is not None,
        ROT=rot,
        BS=bs,
        INV_SQRT_BS=inv,
        num_warps=warps,
    )
    return y
