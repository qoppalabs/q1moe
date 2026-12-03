"""Fused Triton decode path for Q1MoESparseBlock: packed-trit matmuls, all experts of a layer per launch.

The eager path unpacks every active expert to an FP16 matrix (about 14 ops per projection) and loops over
experts with GPU->CPU syncs (.tolist / .any / nonzero). Here every routing slot (token, k) is one row:
gate+up of all slots run in one kernel launch, down in a second, expert ids are read on the GPU, and
non-FFN slots (zero experts, pruned) get weight 0 instead of a host-side filter.

Inference only (no autograd, <= max_tokens tokens per call); everything else keeps the eager path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.quant.hadamard import fast_walsh_hadamard_block
from q1moe.quant.ternary_g128 import TernaryG128Linear

_PROJS = ("gate_proj", "up_proj", "down_proj")
FUSED_MAX_TOKENS = 512  # longer prefills: the eager path's tensor-core GEMMs amortize the unpacking


def triton_available(device: torch.device) -> bool:
    """CUDA device with Triton installed, or TRITON_INTERPRET=1 (CPU interpreter, for tests)."""
    if device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def _ternary_projs(module: nn.Module) -> Optional[List[TernaryG128Linear]]:
    act = getattr(module, "act_fn", None)  # HF MLPs; SwiGLUBundleExpert always uses SiLU
    if act is not None and type(act).__name__ not in {"SiLU", "SiLUActivation"}:
        return None
    projs: List[TernaryG128Linear] = []
    for name in _PROJS:
        p = getattr(module, name, None)
        # Biased or live STE (training) layers stay eager.
        if not isinstance(p, TernaryG128Linear) or p.bias is not None or p.latent_weight is not None:
            return None
        projs.append(p)
    return projs


@dataclass
class _SwiGLUStack:
    """Packed SwiGLU experts of one layer; the modules' own packed_trits/scales become views of these."""

    hidden: int
    inter: int
    packed_gu: torch.Tensor  # uint8 [E, 2 * inter * G_in, 26]: gate rows, then up rows
    scales_gu: torch.Tensor  # [E, 2 * inter * G_in]
    packed_d: torch.Tensor  # uint8 [E, hidden * G_mid, 26]
    scales_d: torch.Tensor  # [E, hidden * G_mid]
    signs_gu: Optional[torch.Tensor]  # [E, 2, hidden]
    signs_d: Optional[torch.Tensor]  # [E, inter]
    rot_in: bool
    rot_mid: bool
    bs_in: int
    bs_mid: int

    @classmethod
    def build(cls, modules: List[nn.Module]) -> Optional[_SwiGLUStack]:
        projs: List[List[TernaryG128Linear]] = []
        for m in modules:
            p = _ternary_projs(m)
            if p is None:
                return None
            projs.append(p)
        if not projs:
            return None
        g0, _, d0 = projs[0]
        for g, u, d in projs:
            same = all(
                a.in_features == b.in_features
                and a.out_features == b.out_features
                and a.hadamard_rotation == b.hadamard_rotation
                and a.block_size == b.block_size
                and (a.signs is None) == (b.signs is None)
                and a.scales.dtype == b.scales.dtype
                for a, b in ((g, g0), (u, g0), (d, d0))
            )
            if not same or d.in_features != g.out_features or d.out_features != g.in_features:
                return None

        def stack(layers: List[List[TernaryG128Linear]]):
            # Copy into one contiguous stack, then point every module at its slice (no duplicate memory).
            packed = torch.stack([torch.cat([l.packed_trits for l in ls]) for ls in layers])
            scales = torch.stack([torch.cat([l.scales.detach().reshape(-1) for l in ls]) for ls in layers])
            for e, ls in enumerate(layers):
                off = 0
                for lin in ls:
                    lin.packed_trits = packed[e, off : off + lin.num_groups]
                    lin.scales = nn.Parameter(
                        scales[e, off : off + lin.num_groups].unsqueeze(-1), requires_grad=lin.scales.requires_grad
                    )
                    off += lin.num_groups
            return packed, scales

        with torch.no_grad():
            packed_gu, scales_gu = stack([[g, u] for g, u, _ in projs])
            packed_d, scales_d = stack([[d] for _, _, d in projs])
            signs_gu = torch.stack([torch.stack([g.signs, u.signs]) for g, u, _ in projs]) if g0.signs is not None else None
            signs_d = torch.stack([d.signs for _, _, d in projs]) if d0.signs is not None else None
        return cls(
            hidden=g0.in_features,
            inter=g0.out_features,
            packed_gu=packed_gu,
            scales_gu=scales_gu,
            packed_d=packed_d,
            scales_d=scales_d,
            signs_gu=signs_gu,
            signs_d=signs_d,
            rot_in=g0.hadamard_rotation,
            rot_mid=d0.hadamard_rotation,
            bs_in=g0.block_size,
            bs_mid=d0.block_size,
        )

    def __call__(self, x: torch.Tensor, eid: torch.Tensor) -> torch.Tensor:
        """x: [A, hidden], eid: int32 [A] -> expert eid[a] applied to x[a]: [A, hidden]."""
        from q1moe.quant.tq1_triton import tq1_rows_matmul

        a = x.shape[0]
        xg = x.unsqueeze(1).expand(a, 2, self.hidden)
        if self.signs_gu is not None:
            xg = xg * self.signs_gu[eid.long()].to(x.dtype)
        if self.rot_in:
            xg = fast_walsh_hadamard_block(xg.contiguous(), block_size=self.bs_in)
        gu = tq1_rows_matmul(xg.reshape(2 * a, self.hidden), self.packed_gu, self.scales_gu, eid, self.inter, 2)
        gu = gu.view(a, 2, self.inter)
        h = F.silu(gu[:, 0]) * gu[:, 1]
        if self.signs_d is not None:
            h = h * self.signs_d[eid.long()].to(h.dtype)
        if self.rot_mid:
            h = fast_walsh_hadamard_block(h.contiguous(), block_size=self.bs_mid)
        return tq1_rows_matmul(h, self.packed_d, self.scales_d, eid, self.hidden, 1)


class FusedMoERuntime:
    """Per-block fused dispatch attached as block._fused_runtime (see Q1MoESparseBlock.forward)."""

    def __init__(self, routed: _SwiGLUStack, shared: Optional[_SwiGLUStack], device: torch.device, max_tokens: int):
        self.routed = routed
        self.shared = shared
        self.device = device
        self.max_tokens = int(max_tokens)

    def accepts(self, x_flat: torch.Tensor) -> bool:
        return (
            x_flat.device == self.device
            and not torch.is_grad_enabled()
            and 0 < x_flat.shape[0] <= self.max_tokens
        )

    def experts_forward(self, block: nn.Module, x_flat: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor):
        """Zero-computation + routed FFN experts, same math as the eager dispatch, without host syncs."""
        gate = block.gate
        t, k = topk_idx.shape
        num_ffn = gate.num_ffn_experts
        out = torch.zeros_like(x_flat)

        if gate.num_zero_experts > 0:
            for z_i, z_type in enumerate(block.zero_expert_types):
                if z_type == "zero":
                    continue
                w_z = (topk_w * (topk_idx == gate.offset_zero + z_i)).sum(dim=-1, keepdim=True)
                out = out + w_z * block.zero_experts[z_i](x_flat).to(out.dtype)
        block.last_zero_slots_skipped = 0  # counting would need a host sync; the router reports hard_zero_ratio

        if gate.tc_enabled:
            # -e slots run expert e with a negated weight; summing per slot equals the eager +e/-e merge.
            neg = (topk_idx >= num_ffn) & (topk_idx < 2 * num_ffn)
            phys = torch.where(neg, topk_idx - num_ffn, topk_idx)
            w = torch.where(neg, -topk_w, topk_w)
            active = (topk_idx < num_ffn) | neg
        else:
            phys, w, active = topk_idx, topk_w, topk_idx < num_ffn
        eid = torch.where(active, phys, torch.zeros_like(phys)).reshape(-1).to(torch.int32)
        w = torch.where(active, w, torch.zeros_like(w))

        x_rows = x_flat.unsqueeze(1).expand(t, k, x_flat.shape[-1]).reshape(t * k, -1)
        y = self.routed(x_rows, eid).view(t, k, -1)
        block.last_ffn_expert_calls = t * k
        return out + (y * w.unsqueeze(-1)).sum(dim=1)

    def shared_forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        eid = torch.zeros(x_flat.shape[0], dtype=torch.int32, device=x_flat.device)
        return self.shared(x_flat, eid)


def install_triton_moe_runtime(model: nn.Module, max_tokens: int = FUSED_MAX_TOKENS) -> int:
    """Attach the fused Triton path to every eligible Q1MoESparseBlock; returns how many blocks use it.

    Call after the model is on its final device. Layers with dense/mixed-precision experts, biases or
    live STE latents keep the eager path. Expert weights are restacked in place (no extra memory).
    """
    from q1moe.models.tc_router import Q1MoESparseBlock

    count = 0
    for block in model.modules():
        if not isinstance(block, Q1MoESparseBlock):
            continue
        routed_dev = next(block.experts.parameters()).device
        if not triton_available(routed_dev):
            continue
        routed = _SwiGLUStack.build(list(block.experts))
        if routed is None:
            continue
        shared = _SwiGLUStack.build([block.shared_expert]) if block.shared_expert is not None else None
        block._fused_runtime = FusedMoERuntime(routed, shared, routed_dev, max_tokens)
        count += 1
    return count
