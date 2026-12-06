"""Lossless transcoding between Q1MoE TQ1_G128 blocks and the PTQ1_0 blocks of PrismML's llama.cpp.

Both store 128 ternary weights and one fp16 scale in 28 bytes (1.75 bpw); only the byte layout differs.

TQ1_G128: fp16 scale, then 26 bytes; byte j holds trits 5j..5j+4 as base-3 digits (least significant first),
each stored as trit + 1 (two padding trits at the end).

PTQ1_0 (ggml type 143, `block_ptq1_0`): qs[24] with 5 trits per byte, qh[2] with 4, then the fp16 scale. Trits
are base-3 digits (most significant first) in upstream TQ1_0's fixed-point form q = ceil(v * 256 / 243), and the
element order is TQ1_0's strided staging generalised to stages of 32/16/8 bytes (quantize_row_ptq1_0_ref).
"""

from __future__ import annotations

import numpy as np

QK = 128
QS_BYTES = 24  # (QK - 4 * QK / 64) / 5
QH_BYTES = 2  # QK / 64
BLOCK_BYTES = QS_BYTES + QH_BYTES + 2
_STAGES = (32, 16, 8)
_POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint16)


def _layout():
    """Element index of every qs digit [24, 5] and qh digit [2, 4] (digit 0 = most significant)."""
    qs = np.empty((QS_BYTES, 5), dtype=np.int64)
    j = x = 0
    for c in _STAGES:
        while j + c <= QS_BYTES:
            for m in range(c):
                for n in range(5):
                    qs[j + m, n] = x + m + n * c
            j += c
            x += 5 * c
    qh = np.empty((QH_BYTES, 4), dtype=np.int64)
    for h in range(QH_BYTES):
        for m in range(4):
            qh[h, m] = x + h + m * QH_BYTES
    assert x + 4 * QH_BYTES == QK
    return qs, qh


_QS_IDX, _QH_IDX = _layout()
_TQ1_LUT = ((np.arange(256, dtype=np.int64)[:, None] // np.array([1, 3, 9, 27, 81])) % 3).astype(np.uint8)


def _tq1_digits(blocks: np.ndarray) -> np.ndarray:
    """TQ1_G128 [G, 28] -> stored digits (trit + 1) [G, 128] uint8."""
    return _TQ1_LUT[blocks[:, 2:]].reshape(blocks.shape[0], 130)[:, :QK]


def _fixed_point(q: np.ndarray) -> np.ndarray:
    return ((q.astype(np.uint32) * 256 + 242) // 243).astype(np.uint8)


def tq1_to_ptq1(blocks: np.ndarray) -> np.ndarray:
    """TQ1_G128 blocks uint8 [G, 28] -> PTQ1_0 blocks uint8 [G, 28] (same trits, same fp16 scale)."""
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    u = _tq1_digits(blocks).astype(np.uint32)
    out = np.empty_like(blocks)
    q = np.zeros((blocks.shape[0], QS_BYTES), dtype=np.uint32)
    for n in range(5):
        q = q * 3 + u[:, _QS_IDX[:, n]]
    out[:, :QS_BYTES] = _fixed_point(q)
    q = np.zeros((blocks.shape[0], QH_BYTES), dtype=np.uint32)
    for m in range(4):
        q = q * 3 + u[:, _QH_IDX[:, m]]
    out[:, QS_BYTES : QS_BYTES + QH_BYTES] = _fixed_point(q * 3)  # first value in the most significant trit
    out[:, QS_BYTES + QH_BYTES :] = blocks[:, :2]
    return out


def ptq1_digits(blocks: np.ndarray) -> np.ndarray:
    """PTQ1_0 blocks [G, 28] -> stored digits (trit + 1) [G, 128] uint8, as dequantize_row_ptq1_0 reads them."""
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    u = np.empty((blocks.shape[0], QK), dtype=np.uint8)
    qs = blocks[:, :QS_BYTES].astype(np.uint16)
    for n in range(5):
        u[:, _QS_IDX[:, n]] = ((((qs * _POW3[n]) & 0xFF) * 3) >> 8).astype(np.uint8)
    qh = blocks[:, QS_BYTES : QS_BYTES + QH_BYTES].astype(np.uint16)
    for n in range(4):
        u[:, _QH_IDX[:, n]] = ((((qh * _POW3[n]) & 0xFF) * 3) >> 8).astype(np.uint8)
    return u


def ptq1_to_tq1(blocks: np.ndarray) -> np.ndarray:
    """PTQ1_0 blocks uint8 [G, 28] -> TQ1_G128 blocks uint8 [G, 28]."""
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    u = np.concatenate([ptq1_digits(blocks), np.ones((blocks.shape[0], 2), dtype=np.uint8)], axis=1)
    packed = (u.reshape(-1, 26, 5).astype(np.uint16) * np.array([1, 3, 9, 27, 81], dtype=np.uint16)).sum(-1)
    out = np.empty_like(blocks)
    out[:, :2] = blocks[:, QS_BYTES + QH_BYTES :]
    out[:, 2:] = packed.astype(np.uint8)
    return out
