"""Triton matmul that reads TQ1_G128 packed trits directly (no dequantized weight matrix).

Imported lazily by q1moe.export.triton_runtime: Triton ships with CUDA builds of PyTorch, not CPU ones.
Set TRITON_INTERPRET=1 before importing to run the kernel on CPU tensors (tests, no GPU).
"""

from __future__ import annotations

import torch
import triton
from triton import language as tl

from q1moe.quant.ternary_g128 import TQ1_G128_GROUP_SIZE, TQ1_G128_PACKED_BYTES

BLOCK_N = 64


@triton.jit
def _tq1_rows_kernel(
    x_ptr,  # [R, K] rotated activations, R = A * P
    w_ptr,  # uint8 [E, P * N * G, 26]
    s_ptr,  # [E, P * N * G] group scales
    eid_ptr,  # int32 [A] expert of each assignment
    y_ptr,  # [R, N]
    N,
    K,
    G,
    P: tl.constexpr,  # projections stacked per expert (gate+up = 2, down = 1)
    GROUP: tl.constexpr,
    NBYTES: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    r = tl.program_id(1)
    a = r // P
    p = r % P
    e = tl.load(eid_ptr + a).to(tl.int64)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N
    row = (e * P + p) * N + n.to(tl.int64)  # weight row inside the expert stack
    j = tl.arange(0, 32)  # byte within a group (26 used)
    j_mask = j < NBYTES
    x_row = x_ptr + r.to(tl.int64) * K

    acc = tl.zeros([BLOCK_N, 32], dtype=tl.float32)
    for g in range(G):
        grp = row * G + g
        b = tl.load(
            w_ptr + grp[:, None] * NBYTES + j[None, :], mask=n_mask[:, None] & j_mask[None, :], other=0
        ).to(tl.int32)
        part = tl.zeros([BLOCK_N, 32], dtype=tl.float32)
        # Byte j holds trits 5j..5j+4 as base-3 digits (least significant first), each stored as trit + 1.
        for d in tl.static_range(5):
            k = g * GROUP + 5 * j + d
            k_mask = j_mask & (5 * j + d < GROUP) & (k < K)
            xv = tl.load(x_row + k, mask=k_mask, other=0.0).to(tl.float32)
            part += ((b % 3) - 1).to(tl.float32) * xv[None, :]
            b = b // 3
        sc = tl.load(s_ptr + grp, mask=n_mask, other=0.0).to(tl.float32)
        acc += part * sc[:, None]
    y = tl.sum(acc, axis=1)
    tl.store(y_ptr + r.to(tl.int64) * N + n, y.to(y_ptr.dtype.element_ty), mask=n_mask)


def tq1_rows_matmul(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    eid: torch.Tensor,
    n_out: int,
    projs: int = 1,
) -> torch.Tensor:
    """y[a * P + p] = W[eid[a], p] @ x[a * P + p] with W read as packed TQ1_G128 groups.

    x: [A * P, K] activations already in the rotated basis; packed: uint8 [E, P * n_out * G, 26];
    scales: [E, P * n_out * G] (any float dtype); eid: int32 [A]. Returns [A * P, n_out] in x.dtype.
    """
    x = x.contiguous()
    rows, k = x.shape
    if rows == 0:
        return x.new_empty((0, n_out))
    groups = packed.shape[1] // (projs * n_out)
    y = torch.empty((rows, n_out), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(n_out, BLOCK_N), rows)
    _tq1_rows_kernel[grid](
        x,
        packed,
        scales,
        eid,
        y,
        n_out,
        k,
        groups,
        P=projs,
        GROUP=TQ1_G128_GROUP_SIZE,
        NBYTES=TQ1_G128_PACKED_BYTES,
        BLOCK_N=BLOCK_N,
    )
    return y
