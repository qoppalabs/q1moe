"""Orthogonal blockwise Fast Walsh-Hadamard Transform (FWHT) and deterministic signs."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch


def resolve_hadamard_block_size(dim: int, max_block: int = 128) -> int:
    """Return largest power-of-2 block size <= max_block that evenly divides dim."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    block = 1
    while block * 2 <= max_block and dim % (block * 2) == 0:
        block *= 2
    return block


def _fnv1a_64(text: str) -> int:
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def deterministic_sign_vector(
    dim: int,
    seed: int,
    layer_tag: str,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate deterministic Rademacher signs in {-1, +1}^dim matching C++ PRNG."""
    state0 = _fnv1a_64(f"{seed}:{layer_tag}")
    with np.errstate(over="ignore"):
        idx = np.arange(1, dim + 1, dtype=np.uint64)
        z = np.uint64(state0) + idx * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    signs_np = np.where((z & np.uint64(1)) == 0, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(signs_np).to(device=device, dtype=dtype)


_HADAMARD_CACHE: dict[tuple, torch.Tensor] = {}


def _hadamard_matrix(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized natural-order (Sylvester) Hadamard matrix, cached per device/dtype."""
    key = (block_size, str(device), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        with torch.inference_mode(False):  # usable later under autograd too
            m = torch.ones((1, 1), dtype=torch.float64)
            while m.shape[0] < block_size:
                m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
            mat = (m / math.sqrt(block_size)).to(device=device, dtype=dtype)
        _HADAMARD_CACHE[key] = mat
    return mat


def fast_walsh_hadamard_block(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Apply normalized orthogonal Walsh-Hadamard transform along last dimension in blocks."""
    if block_size <= 1:
        return x
    if (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be power of 2, got {block_size}")
    last_dim = x.shape[-1]
    if last_dim % block_size != 0:
        raise ValueError(f"last dim {last_dim} is not divisible by block_size {block_size}")

    # One matmul instead of log2(block) butterfly stages: same transform, far fewer kernel
    # launches per decoded token, and a single rounding step in low precision.
    h = _hadamard_matrix(block_size, x.device, x.dtype)
    return (x.reshape(-1, block_size) @ h).reshape(x.shape)


def apply_orthogonal_rotation(
    x: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    block_size: int = 128,
) -> torch.Tensor:
    """Apply R(x) = H_block(s * x) orthogonally along the last dimension."""
    if signs is not None:
        x = x * signs.to(device=x.device, dtype=x.dtype)
    return fast_walsh_hadamard_block(x, block_size=block_size)


def apply_inverse_orthogonal_rotation(
    y: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    block_size: int = 128,
) -> torch.Tensor:
    """Apply R^{-1}(y) = s * H_block(y) along the last dimension."""
    x = fast_walsh_hadamard_block(y, block_size=block_size)
    if signs is not None:
        x = x * signs.to(device=x.device, dtype=x.dtype)
    return x
