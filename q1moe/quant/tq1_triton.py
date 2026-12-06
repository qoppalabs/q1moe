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


# ---------------------------------------------------------------------------------------------------------------
# int8 path (PrismML mmvq-ptq1_0 style): Q8 activations, raw weight digits {0, 1, 2} packed four per int32 and
# accumulated with a mixed-sign dp4a, the -1 bias removed once per sub-block with the exact integer activation sum:
# sum((u - 1) * q) = sum(u * q) - sum(q).
#
# Activation layout per row and 128-group, matching the TQ1_G128 byte order (byte j holds elements 5j..5j+4):
#   xq   int8 [5 planes, 32]: plane d, byte j = quant of element 5j + d (0 past element 127), so weight bytes
#        4w..4w+3 and activation word w of plane d meet in one dp4a
#   da   fp32 [8]: scale of each activation word (one scale per 40 elements = 8 bytes x 5 digits, word w -> w // 2)
#   corr fp32: sum over the 4 sub-blocks of scale * integer sum of their quants
# ---------------------------------------------------------------------------------------------------------------
Q8_WORDS = 40  # int32 words of activation quants per 128-group (5 planes x 8; literal 40 inside the kernels)
_DP4A_ASM = not INTERPRET  # cleared if the PTX does not build on this GPU (portable fallback)


@triton.jit
def _dp4a(a, b, c, USE_ASM: tl.constexpr):
    """c + sum_k a.byte[k] (unsigned) * b.byte[k] (signed), per int32 element."""
    if USE_ASM:
        return tl.inline_asm_elementwise(
            "dp4a.u32.s32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.int32, is_pure=True, pack=1
        )
    else:
        acc = c
        for k in tl.static_range(4):
            acc += ((a >> (8 * k)) & 0xFF) * ((b << (24 - 8 * k)) >> 24)  # signed byte k of b
        return acc


@triton.jit
def _q8_rotate_quant_kernel(
    x_ptr,  # MODE 0: [T, K] activations; MODE 1: fp32 [S, 2A, K] gate/up partial sums
    eid_ptr,  # int32 [A]
    s_ptr,  # signs: MODE 0 [E, P, K]; MODE 1 [E, K]
    xq_ptr,  # out int8 [R, G, 5, 32]
    da_ptr,  # out fp32 [R, G, 8]
    corr_ptr,  # out fp32 [R, G]
    K,
    G,
    KSLOTS,
    S,
    A,
    MODE: tl.constexpr,  # 0: x rows, 1: SwiGLU of gate/up partials
    P: tl.constexpr,
    HAS_SIGNS: tl.constexpr,
    ROT: tl.constexpr,
    BS: tl.constexpr,
    INV_SQRT_BS: tl.constexpr,
):
    r = tl.program_id(0)
    g = tl.program_id(1)
    a = r // P
    p = r % P
    d = tl.arange(0, 8)[:, None]
    j = tl.arange(0, 32)[None, :]
    eo = 5 * j + d  # [8, 32] element of each output slot
    valid = (d < 5) & (eo < 128) & (g * 128 + eo < K)
    if HAS_SIGNS:
        e = tl.load(eid_ptr + a).to(tl.int64)

    if ROT:
        # y[d, j] = sum_i v[i] * Hbd[i, eo]: block-diagonal Hadamard (blocks of BS) evaluated straight into the
        # permuted layout, 32 input elements at a time.
        y = tl.zeros([8, 32], dtype=tl.float32)
        for i0 in tl.static_range(0, 128, 32):
            ic = i0 + tl.arange(0, 32)
            kc = g * 128 + ic
            mc = kc < K
            if MODE == 0:
                v = tl.load(x_ptr + (a // KSLOTS).to(tl.int64) * K + kc, mask=mc, other=0.0).to(tl.float32)
                if HAS_SIGNS:
                    v = v * tl.load(s_ptr + (e * P + p) * K + kc, mask=mc, other=0.0).to(tl.float32)
            else:
                gs = tl.zeros([32], dtype=tl.float32)
                us = tl.zeros([32], dtype=tl.float32)
                for s in range(S):
                    base = (s * 2 * A + 2 * a).to(tl.int64) * K
                    gs += tl.load(x_ptr + base + kc, mask=mc, other=0.0)
                    us += tl.load(x_ptr + base + K + kc, mask=mc, other=0.0)
                v = gs * tl.sigmoid(gs) * us
                if HAS_SIGNS:
                    v = v * tl.load(s_ptr + e * K + kc, mask=mc, other=0.0).to(tl.float32)
            q = (ic[:, None, None] & (BS - 1)) & (eo[None, :, :] & (BS - 1))  # position inside the BS-block
            q = q ^ (q >> 8)
            q = q ^ (q >> 4)
            q = q ^ (q >> 2)
            q = q ^ (q >> 1)
            same = (ic[:, None, None] // BS) == (eo[None, :, :] // BS)
            h = tl.where(same, (1 - 2 * (q & 1)).to(tl.float32), 0.0)
            y += tl.sum(v[:, None, None] * h, axis=0)
        y = y * INV_SQRT_BS
    else:
        ko = g * 128 + eo
        if MODE == 0:
            y = tl.load(x_ptr + (a // KSLOTS).to(tl.int64) * K + ko, mask=valid, other=0.0).to(tl.float32)
            if HAS_SIGNS:
                y = y * tl.load(s_ptr + (e * P + p) * K + ko, mask=valid, other=0.0).to(tl.float32)
        else:
            gs = tl.zeros([8, 32], dtype=tl.float32)
            us = tl.zeros([8, 32], dtype=tl.float32)
            for s in range(S):
                base = (s * 2 * A + 2 * a).to(tl.int64) * K
                gs += tl.load(x_ptr + base + ko, mask=valid, other=0.0)
                us += tl.load(x_ptr + base + K + ko, mask=valid, other=0.0)
            y = gs * tl.sigmoid(gs) * us
            if HAS_SIGNS:
                y = y * tl.load(s_ptr + e * K + ko, mask=valid, other=0.0).to(tl.float32)
    y = tl.where(valid, y, 0.0)

    # Q8 per 40-element sub-block (elements 40s .. 40s+39; the last one has 8)
    sub = eo // 40
    w = tl.arange(0, 8)
    qv = tl.zeros([8, 32], dtype=tl.float32)
    da = tl.zeros([8], dtype=tl.float32)
    corr = 0.0
    for sb in tl.static_range(4):
        m = valid & (sub == sb)
        amax = tl.max(tl.max(tl.where(m, tl.abs(y), 0.0), axis=1), axis=0)
        scale = amax / 127.0
        inv = tl.where(amax > 0, 127.0 / amax, 0.0)
        qs = tl.minimum(tl.maximum(tl.floor(y * inv + 0.5), -127.0), 127.0)
        qv = tl.where(m, qs, qv)
        corr += scale * tl.sum(tl.sum(tl.where(m, qs, 0.0), axis=1), axis=0)
        da = tl.where(w // 2 == sb, scale, da)
    rg = r.to(tl.int64) * G + g
    tl.store(xq_ptr + rg * 160 + d * 32 + j, qv.to(tl.int8), mask=(d < 5) & (j < 32))
    tl.store(da_ptr + rg * 8 + w, da)
    tl.store(corr_ptr + rg, corr)


@triton.jit
def _tq1_q8_kernel(
    xq_ptr,  # int32 [Rx, G, 5, 8] activation quant words
    da_ptr,  # fp32 [Rx, G, 8]
    corr_ptr,  # fp32 [Rx, G]
    w_ptr,  # uint8 [E, P * N * G, 26]
    s_ptr,  # [E, P * N * G] group scales
    eid_ptr,  # int32 [A]
    y_ptr,  # fp32 [S, R, N] partial sums
    R,
    N,
    G,
    XDIV,  # rows sharing one activation row (P * kslots when the rotation is expert-independent, else 1)
    RB,  # row-count bucket (autotune key only)
    P: tl.constexpr,
    GPS: tl.constexpr,
    NBYTES: tl.constexpr,
    USE_ASM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GB: tl.constexpr,
):
    pid_n = tl.program_id(0)
    r = tl.program_id(1)
    sk = tl.program_id(2)
    a = r // P
    p = r % P
    e = tl.load(eid_ptr + a).to(tl.int64)
    xr = (r // XDIV).to(tl.int64)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N
    row = (e * P + p) * N + n.to(tl.int64)
    gl = tl.arange(0, GB)
    wv = tl.arange(0, 8)
    g_lo = sk * GPS
    g_hi = tl.minimum(g_lo + GPS, G)

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for g0 in range(g_lo, g_hi, GB):
        g = g0 + gl
        g_ok = g < g_hi
        grp = row[:, None] * G + g[None, :]  # [BLOCK_N, GB]
        wb = w_ptr + grp[:, :, None] * NBYTES + 4 * wv[None, None, :]
        bmask = n_mask[:, None, None] & g_ok[None, :, None]
        word = tl.zeros([BLOCK_N, GB, 8], dtype=tl.int32)
        for k in tl.static_range(4):  # the 2-byte-aligned 26-byte groups cannot be read as int32 words
            ok = bmask & (4 * wv[None, None, :] + k < NBYTES)
            word = word | (tl.load(wb + k, mask=ok, other=0).to(tl.int32) << (8 * k))
        vlo = word & 0x00FF00FF  # bytes 0 and 2 in 16-bit lanes
        vhi = (word >> 8) & 0x00FF00FF  # bytes 1 and 3
        accw = tl.zeros([BLOCK_N, GB, 8], dtype=tl.int32)
        xg = (xr * G + g).to(tl.int64)  # [GB]
        for d in tl.static_range(5):
            # base-3 digit d of every byte (least significant first): v // 3 = (v * 171) >> 9 per lane, no borrows
            ql = ((vlo * 171) >> 9) & 0x007F007F
            qh = ((vhi * 171) >> 9) & 0x007F007F
            dig = (vlo - 3 * ql) | ((vhi - 3 * qh) << 8)
            vlo = ql
            vhi = qh
            xw = tl.load(xq_ptr + xg[:, None] * 40 + d * 8 + wv[None, :], mask=g_ok[:, None], other=0)
            accw = _dp4a(dig, tl.broadcast_to(xw[None, :, :], (BLOCK_N, GB, 8)), accw, USE_ASM)
        da = tl.load(da_ptr + xg[:, None] * 8 + wv[None, :], mask=g_ok[:, None], other=0.0)
        corr = tl.load(corr_ptr + xg, mask=g_ok, other=0.0)
        dot = tl.sum(accw.to(tl.float32) * da[None, :, :], axis=2) - corr[None, :]
        sc = tl.load(s_ptr + grp, mask=n_mask[:, None] & g_ok[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(dot * sc, axis=1)
    tl.store(y_ptr + (sk * R + r).to(tl.int64) * N + n, acc, mask=n_mask)


_tq1_q8_tuned = triton.autotune(configs=_TQ1_CONFIGS, key=["N", "G", "RB", "USE_ASM"])(_tq1_q8_kernel)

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


def _q8_quant(src, eid, signs, rows, k, kslots, s, a, mode, projs, rot, block_size):
    groups = triton.cdiv(k, TQ1_G128_GROUP_SIZE)
    dev = src.device
    xq = torch.empty((rows, groups, 5, 32), device=dev, dtype=torch.int8)
    da = torch.empty((rows, groups, 8), device=dev, dtype=torch.float32)
    corr = torch.empty((rows, groups), device=dev, dtype=torch.float32)
    if rows:
        rot, bs, inv, warps = _rot_block(k, rot, block_size)
        _q8_rotate_quant_kernel[(rows, groups)](
            src,
            eid,
            signs if signs is not None else src,
            xq,
            da,
            corr,
            k,
            groups,
            kslots,
            s,
            a,
            MODE=mode,
            P=projs,
            HAS_SIGNS=signs is not None,
            ROT=rot,
            BS=bs,
            INV_SQRT_BS=inv,
            num_warps=8 if rot else 4,
        )
    return xq.view(torch.int32), da, corr


def rotate_quant_rows(
    x: torch.Tensor,
    eid: torch.Tensor,
    signs: Optional[torch.Tensor],
    projs: int,
    kslots: int,
    rot: bool,
    block_size: int,
):
    """Q8 activations of H_block(signs[eid[a], p] * x[a // kslots]) for row a * projs + p, A = len(eid).

    Returns (xq int32 [R, G, 5, 8], da fp32 [R, G, 8], corr fp32 [R, G]) for tq1_rows_q8. Pass a single row per
    token (eid of length T, projs=1, kslots=1) when the rotation is the same for every expert and projection.
    """
    x = x.contiguous()
    return _q8_quant(x, eid, signs, eid.shape[0] * projs, x.shape[1], kslots, 0, 0, 0, projs, rot, block_size)


def swiglu_rotate_quant(gu_partials: torch.Tensor, eid: torch.Tensor, signs: Optional[torch.Tensor], rot: bool, block_size: int):
    """Q8 activations of H_block(signs[eid[a]] * silu(gate[a]) * up[a]) from [S, 2A, N] gate/up partial sums."""
    s, rows2, n = gu_partials.shape
    return _q8_quant(gu_partials, eid, signs, rows2 // 2, n, 1, s, rows2 // 2, 1, 1, rot, block_size)


def tq1_rows_q8(
    q8,
    packed: torch.Tensor,
    scales: torch.Tensor,
    eid: torch.Tensor,
    n_out: int,
    projs: int = 1,
    xdiv: int = 1,
    gps: Optional[int] = None,
) -> torch.Tensor:
    """Split-K partials (fp32 [S, A * P, n_out]) of W[eid[a], p] @ x for row a * P + p, x given as Q8 activations
    (rotate_quant_rows / swiglu_rotate_quant) whose row (a * P + p) // xdiv is used."""
    global _DP4A_ASM
    xq, da, corr = q8
    rows = eid.shape[0] * projs
    groups = packed.shape[1] // (projs * n_out)
    if gps is None:
        gps = groups_per_split(rows, n_out, groups, _sm_count(packed.device))
    splits = triton.cdiv(groups, gps)
    y = torch.empty((splits, rows, n_out), device=packed.device, dtype=torch.float32)
    if rows == 0:
        return y
    args = (xq, da, corr, packed, scales, eid, y, rows, n_out, groups, xdiv, min(pow2_ceil(rows), 256))
    meta = dict(P=projs, GPS=gps, NBYTES=TQ1_G128_PACKED_BYTES)
    if INTERPRET:
        _tq1_q8_kernel[(triton.cdiv(n_out, 32), rows, splits)](*args, **meta, USE_ASM=False, BLOCK_N=32, GB=2)
        return y
    grid = lambda m: (triton.cdiv(n_out, m["BLOCK_N"]), rows, splits)  # noqa: E731
    if _DP4A_ASM:
        try:
            _tq1_q8_tuned[grid](*args, **meta, USE_ASM=True)
            return y
        except Exception as exc:  # noqa: BLE001 - PTX dp4a not available here: use the portable byte loop
            import warnings

            _DP4A_ASM = False
            warnings.warn(f"q1moe: dp4a inline asm unavailable ({type(exc).__name__}); using the portable int8 dot")
    _tq1_q8_tuned[grid](*args, **meta, USE_ASM=False)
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
