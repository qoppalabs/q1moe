"""Fused Triton decode path for Q1MoESparseBlock: packed-trit matmuls, all experts of a layer per launch.

The eager path unpacks every active expert to an FP16 matrix (about 14 ops per projection) and loops over
experts with GPU->CPU syncs (.tolist / .any / nonzero). Here every routing slot (token, k) is one row and a
whole MoE layer is about 11 launches: one fp32 GEMV for router + shared-expert gate + constant-expert alphas,
a routing kernel (softmax, top-k, ODP, TC-MoE signs, zero-computation weights), sign+Hadamard rotation,
split-K gate+up, SwiGLU+rotation, split-K down, the shared expert (3 launches) and one combine kernel.
Non-FFN slots (zero experts, pruned) get weight 0 instead of a host-side filter, so nothing syncs the host.

Inference only (no autograd, <= max_tokens tokens per call); everything else keeps the eager path. Router,
shared-gate and constant-expert weights are snapshotted at install time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.quant.ternary_g128 import TernaryG128Linear

_PROJS = ("gate_proj", "up_proj", "down_proj")
FUSED_MAX_TOKENS = 4096  # prefill runs as expert-grouped tensor-core tiles; longer prompts use the eager path
GROUPED_MIN_ASSIGNMENTS = 64  # (token, slot) assignments from which a call takes the grouped prefill kernels
# Q8 activations + int8 dot (dp4a) for the ternary matmuls; Q1MOE_TQ1_FP32=1 keeps fp32 activations (exact
# reference for parity checks, slower).
INT8_ACTIVATIONS = os.environ.get("Q1MOE_TQ1_FP32") != "1"


def triton_available(device: torch.device) -> bool:
    """CUDA device Triton can compile for (compute capability 7.0+; e.g. not a P100) with Triton installed, or
    TRITON_INTERPRET=1 (CPU interpreter, for tests). Elsewhere the eager path runs instead of failing to compile."""
    if device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        return False
    if device.type == "cuda" and torch.cuda.get_device_capability(device) < (7, 0):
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
    shared_in: bool = False  # one sign vector for every expert and gate/up: rotate x once per token
    signs_in: Optional[torch.Tensor] = None  # [E, 1, hidden] contiguous gate signs (shared_in)
    prefill_int8: bool = True  # int8 tensor-core prefill (compute capability 8.0+); else prefill runs the fp32 path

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
            shared = signs_gu is None or bool((signs_gu == signs_gu[:1, :1]).all())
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
            shared_in=shared,
            signs_in=signs_gu[:, :1].contiguous() if shared and signs_gu is not None else None,
            prefill_int8=packed_gu.device.type != "cuda" or torch.cuda.get_device_capability(packed_gu.device) >= (8, 0),
        )

    def partials(self, x: torch.Tensor, eid: torch.Tensor, kslots: int) -> torch.Tensor:
        """x: [T, hidden], eid: int32 [T * kslots] -> fp32 [S, T * kslots, hidden] split-K partial sums of
        expert eid[a] applied to x[a // kslots] (4 launches: rotate+quantize, gate+up, SwiGLU+rotate+quantize,
        down). Activations go through Q8 and an int8 dot unless Q1MOE_TQ1_FP32=1 (fp32 activations)."""
        if not INT8_ACTIVATIONS:
            return self._partials_fp32(x, eid, kslots)

        from q1moe.quant.tq1_triton import (
            SCALES_PLANE,
            SCALES_WORD,
            expert_tiles,
            grouped_block_n,
            rotate_quant_rows,
            swiglu_rotate_quant,
            tq1_grouped,
            tq1_rows_q8,
        )

        grouped = eid.shape[0] >= GROUPED_MIN_ASSIGNMENTS and grouped_block_n(self.inter) and grouped_block_n(self.hidden)
        if grouped and not self.prefill_int8:
            # No int8 tensor cores (< sm_80): the fp16 grouped kernel took ~19 s per prefill on a T4 (vs 0.3 s here).
            return self._partials_fp32(x, eid, kslots)
        mode = SCALES_PLANE if grouped else SCALES_WORD
        if self.shared_in:
            # Same rotation for every (slot, projection): one activation row per token. Any expert id selects
            # the (identical) signs, so the first T slot ids serve as the per-row ids.
            t = x.shape[0]
            q_in = rotate_quant_rows(x, eid[:t], self.signs_in, 1, 1, self.rot_in, self.bs_in, mode)
            xdiv = 2 * kslots
        else:
            q_in = rotate_quant_rows(x, eid, self.signs_gu, 2, kslots, self.rot_in, self.bs_in, mode)
            xdiv = 1
        if grouped:
            # Prefill: assignments sorted by expert, each expert's weights streamed once per row tile.
            sched = expert_tiles(eid, self.packed_gu.shape[0])
            gu = tq1_grouped(q_in, self.packed_gu, self.scales_gu, eid, self.inter, 2, xdiv, self.prefill_int8, sched)
            q_mid = swiglu_rotate_quant(gu, eid, self.signs_d, self.rot_mid, self.bs_mid, mode)
            return tq1_grouped(q_mid, self.packed_d, self.scales_d, eid, self.hidden, 1, 1, self.prefill_int8, sched)
        gu = tq1_rows_q8(q_in, self.packed_gu, self.scales_gu, eid, self.inter, 2, xdiv)
        q_mid = swiglu_rotate_quant(gu, eid, self.signs_d, self.rot_mid, self.bs_mid)
        return tq1_rows_q8(q_mid, self.packed_d, self.scales_d, eid, self.hidden, 1)

    def _partials_fp32(self, x: torch.Tensor, eid: torch.Tensor, kslots: int) -> torch.Tensor:
        from q1moe.quant.tq1_triton import rotate_rows, swiglu_rotate, tq1_rows_partials

        xr = rotate_rows(x, eid, self.signs_gu, 2, kslots, self.rot_in, self.bs_in)
        gu = tq1_rows_partials(xr, self.packed_gu, self.scales_gu, eid, self.inter, 2)
        h = swiglu_rotate(gu, eid, self.signs_d, self.rot_mid, self.bs_mid)
        return tq1_rows_partials(h, self.packed_d, self.scales_d, eid, self.hidden, 1)


class _DenseSwiGLU:
    """Bias-free dense SwiGLU MLP as one gate+up GEMM, a fused silu*mul and the down GEMM (3 launches, not 5).

    gate_proj / up_proj weights become views of the concatenated matrix (no extra memory).
    """

    def __init__(self, w_gu: torch.Tensor, w_down: torch.Tensor) -> None:
        self.w_gu = w_gu
        self.w_down = w_down

    @classmethod
    def build(cls, module: nn.Module) -> Optional[_DenseSwiGLU]:
        act = getattr(module, "act_fn", None)
        if act is None or type(act).__name__ not in {"SiLU", "SiLUActivation"}:
            return None
        lins = [getattr(module, name, None) for name in _PROJS]
        if not all(type(lin) is nn.Linear and lin.bias is None for lin in lins):
            return None
        g, u, d = lins
        if g.weight.shape != u.weight.shape or g.weight.dtype != u.weight.dtype or g.weight.device != u.weight.device:
            return None
        with torch.no_grad():
            w_gu = torch.cat([g.weight, u.weight])
            n = g.out_features
            g.weight = nn.Parameter(w_gu[:n], requires_grad=g.weight.requires_grad)
            u.weight = nn.Parameter(w_gu[n:], requires_grad=u.weight.requires_grad)
        return cls(w_gu, d.weight)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from q1moe.export.fused_kernels import silu_mul

        return F.linear(silu_mul(F.linear(x, self.w_gu)), self.w_down)


_ZERO_KIND = {"zero": 0, "copy": 1, "constant": 2}


class FusedMoERuntime:
    """Per-block fused forward attached as block._fused_runtime (see Q1MoESparseBlock.forward)."""

    def __init__(
        self,
        block: nn.Module,
        routed: _SwiGLUStack,
        shared_ternary: Optional[_SwiGLUStack],
        shared_dense: Optional[_DenseSwiGLU],
        device: torch.device,
        max_tokens: int,
    ) -> None:
        gate = block.gate
        self.routed = routed
        self.shared_ternary = shared_ternary
        self.shared_dense = shared_dense
        self.device = device
        self.max_tokens = int(max_tokens)
        self.top_k = int(gate.top_k)

        sg = block.shared_expert_gate if block.shared_expert is not None else None
        consts = [z for z, kind in zip(block.zero_experts, block.zero_expert_types) if kind == "constant"]
        # One fp32 GEMV yields router logits, the shared-expert gate logit and every constant expert's alphas.
        with torch.no_grad():
            ws = [gate.weight.float()]
            bs = [gate.bias.float()]
            if sg is not None:
                ws.append(sg.weight.float())
                bs.append(sg.bias.float() if sg.bias is not None else torch.zeros(1, device=device))
            for z in consts:
                ws.append(z.proj.weight.float())
                bs.append(z.proj.bias.float())
            self.route_w_t = torch.cat(ws).t().contiguous()  # [hidden, CT]
            self.route_b = torch.cat(bs).contiguous()
            self.const_vecs = torch.stack([z.const_vec.float() for z in consts]).contiguous() if consts else None
            self.res_w = gate.gate_res_proj.weight.float().contiguous() if gate.gate_res_proj is not None else None
        self.has_sg = sg is not None
        self.has_x = any(kind in ("copy", "constant") for kind in block.zero_expert_types)
        kinds = [_ZERO_KIND[kind] for kind in block.zero_expert_types]
        cids, n = [], 0
        for kind in block.zero_expert_types:
            cids.append(n if kind == "constant" else 0)
            n += kind == "constant"
        # Sliced from a 1-element tensor so an empty list still has a valid device pointer for the kernel.
        self.ztype = torch.tensor(kinds or [0], dtype=torch.int32, device=device)[: len(kinds)]
        self.zcid = torch.tensor(cids or [0], dtype=torch.int32, device=device)[: len(cids)]
        self.zero_eid = torch.zeros(self.max_tokens, dtype=torch.int32, device=device)
        self.nan = torch.full((), float("nan"), device=device)  # telemetry the fused router does not compute

    @staticmethod
    def eligible(block: nn.Module) -> bool:
        sg = block.shared_expert_gate if block.shared_expert is not None else None
        if sg is not None and not (type(sg) is nn.Linear and sg.out_features == 1):
            return False
        return all(kind in _ZERO_KIND for kind in block.zero_expert_types)

    def accepts(self, x_flat: torch.Tensor) -> bool:
        return (
            x_flat.device == self.device
            and not torch.is_grad_enabled()
            and 0 < x_flat.shape[0] <= self.max_tokens
        )

    def forward(self, block: nn.Module, x_flat: torch.Tensor):
        """Same math as the eager Q1MoESparseBlock.forward (router, zero/copy/constant, TC-MoE, shared expert)."""
        from q1moe.export.fused_kernels import moe_combine, moe_route
        from q1moe.models.tc_router import ODP_PROTECT_TOP_FRACTION, RouterOutput

        gate = block.gate
        t, k = x_flat.shape[0], gate.top_k
        tracker = block._runtime_tracker
        prev = tracker.get_prev_logits(block.layer_idx) if tracker is not None else None
        has_res = (
            gate.use_gating_residual
            and prev is not None
            and self.res_w is not None
            and gate.gate_res_beta is not None
            and prev.shape[-1] == gate.total_choices
        )
        odp = block.odp_threshold if gate.num_zero_experts > 0 else 0.0
        z = torch.addmm(self.route_b, x_flat.float(), self.route_w_t)

        logits, tidx, tw, eid, w, cx, cv, sg = moe_route(
            z,
            num_choices=gate.total_choices,
            top_k=k,
            num_ffn=gate.num_ffn_experts,
            tc=gate.tc_enabled,
            offset_zero=gate.offset_zero,
            ztype=self.ztype,
            zcid=self.zcid,
            n_const=0 if self.const_vecs is None else self.const_vecs.shape[0],
            norm_topk=gate.norm_topk_prob,
            odp_threshold=odp,
            protect_top_fraction=ODP_PROTECT_TOP_FRACTION,
            has_sg=self.has_sg,
            prev=prev.float().expand(t, -1).contiguous() if has_res else None,  # eager broadcasts too
            res_w=self.res_w if has_res else None,
            beta=gate.gate_res_beta if has_res else None,
        )
        nan = self.nan
        router_out = RouterOutput(
            logits=logits,
            probs=nan,
            topk_probs=tw,
            topk_indices=tidx,
            expected_zero_ratio=nan,
            max_zero_prob=nan,
            hard_zero_ratio=nan,
            effective_active_ffn_per_token=nan,
            load_balance_entropy=nan,
        )
        block.last_router_output = router_out
        if tracker is not None:
            tracker.record(block.layer_idx, router_out)

        yd = self.routed.partials(x_flat, eid, k)
        ys = None
        if block.shared_expert is not None:
            if self.shared_ternary is not None:
                ys = self.shared_ternary.partials(x_flat, self.zero_eid[:t], 1)
            elif self.shared_dense is not None:
                ys = self.shared_dense(x_flat).unsqueeze(0)
            else:
                ys = block.shared_expert(x_flat).unsqueeze(0)
        out = moe_combine(
            yd,
            w,
            x_flat,
            k,
            cx=cx if self.has_x else None,
            cv=cv,
            const_vecs=self.const_vecs,
            ys=ys,
            sg=sg,
        )
        block.last_ffn_expert_calls = t * k
        block.last_zero_slots_skipped = 0  # counting would need a host sync
        return out, router_out

    def warmup(self, x: torch.Tensor) -> None:
        """Compile and autotune the decode-shape matmuls now, not on the first token (or inside graph capture)."""
        self.routed.partials(x, self.zero_eid[: self.top_k], self.top_k)
        if self.shared_ternary is not None:
            self.shared_ternary.partials(x, self.zero_eid[:1], 1)


def _fused_rmsnorm(module: nn.Module, original: Any, eps: float):
    from q1moe.export.fused_kernels import rmsnorm

    def forward(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if (
            args
            or kwargs
            or (torch.is_grad_enabled() and (hidden_states.requires_grad or module.weight.requires_grad))
            or hidden_states.device != module.weight.device
            or not hidden_states.is_contiguous()
        ):
            return original(hidden_states, *args, **kwargs)
        return rmsnorm(hidden_states, module.weight, eps)

    return forward


def install_fused_rmsnorm(model: nn.Module) -> int:
    """Replace each *RMSNorm module's forward (8 launches) with one Triton kernel when it computes exactly
    weight * (x * rsqrt(mean(x^2) + eps)).to(x.dtype); checked numerically per module, others are left alone."""
    from q1moe.export.fused_kernels import rmsnorm

    count = 0
    for module in model.modules():
        if not type(module).__name__.endswith("RMSNorm") or getattr(module, "_q1moe_fused_norm", False):
            continue
        weight = getattr(module, "weight", None)
        eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))
        if not isinstance(weight, torch.Tensor) or weight.dim() != 1 or not isinstance(eps, float):
            continue
        if not triton_available(weight.device):
            continue
        gen = torch.Generator(device="cpu").manual_seed(0)
        probe = (torch.randn((3, weight.shape[0]), generator=gen) * 3).to(device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            try:
                ref, out = module(probe), rmsnorm(probe, weight, eps)
            except Exception:  # noqa: BLE001 - unusual norm signature: leave it eager
                continue
        if ref.shape != out.shape or ref.dtype != out.dtype or not torch.allclose(out.float(), ref.float(), rtol=1e-2, atol=1e-2):
            continue
        module.forward = _fused_rmsnorm(module, module.forward, eps)
        module._q1moe_fused_norm = True
        count += 1
    return count


def _fused_rope(original: Any):
    from q1moe.export.fused_kernels import rope

    def apply_rotary_pos_emb(q, k, cos, sin, *args, **kwargs):
        plain = not args and all(
            (name == "unsqueeze_dim" and val == 1) or (name == "position_ids" and val is None)
            for name, val in kwargs.items()
        )
        if (
            plain
            and isinstance(q, torch.Tensor)
            and q.dim() == 4
            and k.dim() == 4
            and cos.dim() == 3
            and cos.shape == sin.shape
            and cos.shape[0] in (1, q.shape[0])
            and q.shape[0] == k.shape[0]
            and q.shape[2] == k.shape[2] == cos.shape[1]
            and q.shape[3] == k.shape[3] == cos.shape[2]
            and q.shape[3] % 2 == 0
            and q.dtype == k.dtype == cos.dtype == sin.dtype
            and all(t.stride(-1) == 1 for t in (q, k, cos, sin))
            and q.device == k.device == cos.device == sin.device
            and triton_available(q.device)
            and not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, cos, sin)))
        ):
            return rope(q, k, cos, sin)
        return original(q, k, cos, sin, *args, **kwargs)

    apply_rotary_pos_emb._q1moe_original = original
    return apply_rotary_pos_emb


def install_fused_rope(model: nn.Module) -> int:
    """One Triton launch for q and k rotary embeddings instead of ~10 elementwise ops per layer.

    Swaps `apply_rotary_pos_emb` in the modeling module of each attention class, after checking on a probe that
    the replacement is bit-identical to the original (rotate_half form). The swap is process-wide for that
    modeling module, which is harmless because the results are identical; other call shapes use the original.
    Returns how many modeling modules were patched.
    """
    import sys

    count = 0
    for attn in model.modules():
        head_dim = getattr(attn, "head_dim", None)
        q_proj = getattr(attn, "q_proj", None)
        mod = sys.modules.get(type(attn).__module__)
        fn = getattr(mod, "apply_rotary_pos_emb", None) if mod is not None else None
        if not isinstance(head_dim, int) or not isinstance(q_proj, nn.Linear) or fn is None:
            continue
        if getattr(fn, "_q1moe_original", None) is not None or not triton_available(q_proj.weight.device):
            continue
        dev, dtype = q_proj.weight.device, q_proj.weight.dtype
        gen = torch.Generator(device="cpu").manual_seed(0)

        def rnd(*shape):
            return torch.randn(shape, generator=gen).to(device=dev, dtype=dtype)

        q = rnd(1, 3, 3, head_dim).transpose(1, 2)  # [B, H, T, D] view of [B, T, H, D], as the attention does
        k = rnd(1, 2, 3, head_dim)
        cos, sin = rnd(1, 3, head_dim), rnd(1, 3, head_dim)
        fused = _fused_rope(fn)
        with torch.no_grad():
            try:
                ref, out = fn(q, k, cos, sin), fused(q, k, cos, sin)
            except Exception:  # noqa: BLE001 - other rotary signature (e.g. position_ids indexing): keep it
                continue
        if not all(isinstance(r, torch.Tensor) and torch.equal(r, o) for r, o in zip(ref, out)):
            continue
        setattr(mod, "apply_rotary_pos_emb", fused)
        count += 1
    return count


class _FusedQKV:
    """q_proj runs one GEMM for q, k and v; k_proj / v_proj called next on the same input take their slices."""

    def __init__(self, lins: List[nn.Linear], w: torch.Tensor, b: Optional[torch.Tensor]) -> None:
        self.original = [lin.forward for lin in lins]
        self.w, self.b = w, b
        self.sizes = [lin.out_features for lin in lins]
        self.x: Optional[torch.Tensor] = None
        self.kv: List[Optional[torch.Tensor]] = [None, None]

    def q(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            self.x, self.kv = None, [None, None]
            return self.original[0](x)
        q, k, v = F.linear(x, self.w, self.b).split(self.sizes, dim=-1)
        self.x, self.kv = x, [k, v]
        return q

    def _take(self, i: int, x: torch.Tensor) -> torch.Tensor:
        out = self.kv[i]
        if out is None or x is not self.x:
            return self.original[i + 1](x)
        self.kv[i] = None
        if self.kv[0] is None and self.kv[1] is None:
            self.x = None
        return out

    def k(self, x: torch.Tensor) -> torch.Tensor:
        return self._take(0, x)

    def v(self, x: torch.Tensor) -> torch.Tensor:
        return self._take(1, x)


def install_fused_qkv(model: nn.Module) -> int:
    """Concatenate each attention's q/k/v projections into one GEMM (weights become views: no extra memory)."""
    count = 0
    for attn in model.modules():
        lins = [getattr(attn, name, None) for name in ("q_proj", "k_proj", "v_proj")]
        if getattr(attn, "_q1moe_fused_qkv", False) or not all(type(lin) is nn.Linear for lin in lins):
            continue
        q = lins[0]
        if not triton_available(q.weight.device) or any(
            lin.in_features != q.in_features
            or lin.weight.dtype != q.weight.dtype
            or lin.weight.device != q.weight.device
            or (lin.bias is None) != (q.bias is None)
            for lin in lins
        ):
            continue
        with torch.no_grad():
            w = torch.cat([lin.weight for lin in lins])
            b = torch.cat([lin.bias for lin in lins]) if q.bias is not None else None
            off = 0
            for lin in lins:
                n = lin.out_features
                lin.weight = nn.Parameter(w[off : off + n], requires_grad=lin.weight.requires_grad)
                if b is not None:
                    lin.bias = nn.Parameter(b[off : off + n], requires_grad=lin.bias.requires_grad)
                off += n
        fused = _FusedQKV(lins, w, b)
        lins[0].forward, lins[1].forward, lins[2].forward = fused.q, fused.k, fused.v
        attn._q1moe_fused_qkv = True
        count += 1
    return count


def _fused_ternary_linear(module: TernaryG128Linear, original: Any, max_tokens: int):
    """Forward of a stand-alone TernaryG128Linear (attention projection, lm_head) through the int8 kernels:
    rotate+Q8 then the dp4a GEMV, or the tensor-core grouped kernel (one 'expert') from GROUPED_MIN_ASSIGNMENTS
    rows on. The packed weights are used in place."""
    from q1moe.quant.tq1_triton import SCALES_PLANE, grouped_block_n, rotate_quant_rows, tq1_grouped, tq1_rows_q8

    dev = module.packed_trits.device
    packed = module.packed_trits.unsqueeze(0)  # [1, N * G, 26]
    scales = module.scales.detach().view(1, -1)  # [1, N * G]
    signs = module.signs.view(1, 1, -1) if module.signs is not None else None
    n_out = module.out_features
    zero_eid = torch.zeros(max_tokens, dtype=torch.int32, device=dev)
    int8_prefill = dev.type != "cuda" or torch.cuda.get_device_capability(dev) >= (8, 0)
    grouped_ok = grouped_block_n(n_out) > 0

    def forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if args or kwargs or torch.is_grad_enabled() or x.device != dev or module.latent_weight is not None:
            return original(x, *args, **kwargs)
        x2 = x.reshape(-1, module.in_features)
        t = x2.shape[0]
        if t == 0 or t > max_tokens:
            return original(x)
        if t >= GROUPED_MIN_ASSIGNMENTS and not int8_prefill:
            return original(x)  # < sm_80: dequantized fp16 GEMM (as with Q1MOE_TQ1_FP32=1), not the fp16 grouped kernel
        eid = zero_eid[:t]
        if t >= GROUPED_MIN_ASSIGNMENTS and grouped_ok:
            q = rotate_quant_rows(x2, eid, signs, 1, 1, module.hadamard_rotation, module.block_size, SCALES_PLANE)
            y = tq1_grouped(q, packed, scales, eid, n_out, 1, 1, True)
        else:
            q = rotate_quant_rows(x2, eid, signs, 1, 1, module.hadamard_rotation, module.block_size)
            y = tq1_rows_q8(q, packed, scales, eid, n_out, 1, 1)
        y = y.sum(0).to(x.dtype)
        if module.bias is not None:
            y = y + module.bias.to(x.dtype)
        return y.view(*x.shape[:-1], n_out)

    return forward


def install_fused_ternary_linears(model: nn.Module, max_tokens: int = FUSED_MAX_TOKENS, warmup: bool = True) -> int:
    """Fused int8 forward for every TernaryG128Linear outside the MoE blocks (quantize_attention,
    quantize_lm_head); the experts and ternary shared experts already run through the stacked kernels."""
    from q1moe.models.tc_router import Q1MoESparseBlock

    inside = {id(m) for b in model.modules() if isinstance(b, Q1MoESparseBlock) for m in b.modules()}
    count = 0
    for module in model.modules():
        if (
            not isinstance(module, TernaryG128Linear)
            or id(module) in inside
            or getattr(module, "_q1moe_fused_linear", False)
            or not triton_available(module.packed_trits.device)
        ):
            continue
        module.forward = _fused_ternary_linear(module, module.forward, max_tokens)
        module._q1moe_fused_linear = True
        count += 1
        if warmup and INT8_ACTIVATIONS:
            with torch.no_grad():  # compile + autotune the decode shape now, never inside CUDA-graph capture
                module(torch.zeros((1, module.in_features), device=module.packed_trits.device, dtype=module.scales.dtype))
    return count


def install_triton_moe_runtime(model: nn.Module, max_tokens: int = FUSED_MAX_TOKENS, warmup: bool = True) -> int:
    """Attach the fused Triton path to every eligible Q1MoESparseBlock; returns how many blocks use it.

    Call after the model is on its final device. Layers with dense/mixed-precision experts, biases or
    live STE latents keep the eager path. Expert weights are restacked in place (no extra memory). When any
    block is fused, the model's RMSNorms, rotary embeddings and q/k/v projections get fused kernels too, and
    warmup=True compiles and autotunes the decode shapes up front.
    """
    from q1moe.models.tc_router import Q1MoESparseBlock

    runtimes: List[FusedMoERuntime] = []
    for block in model.modules():
        if not isinstance(block, Q1MoESparseBlock) or not FusedMoERuntime.eligible(block):
            continue
        routed_dev = next(block.experts.parameters()).device
        if not triton_available(routed_dev):
            continue
        routed = _SwiGLUStack.build(list(block.experts))
        if routed is None:
            continue
        shared_t = shared_d = None
        if block.shared_expert is not None:
            shared_t = _SwiGLUStack.build([block.shared_expert])
            if shared_t is None:
                shared_d = _DenseSwiGLU.build(block.shared_expert)
        block._fused_runtime = FusedMoERuntime(block, routed, shared_t, shared_d, routed_dev, max_tokens)
        runtimes.append(block._fused_runtime)
    if runtimes:
        install_fused_rmsnorm(model)
        install_fused_rope(model)
        install_fused_qkv(model)
        if INT8_ACTIVATIONS:
            install_fused_ternary_linears(model, max_tokens, warmup)
        if warmup:
            rt = runtimes[0]
            emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
            dtype = emb.weight.dtype if emb is not None else torch.float32
            with torch.no_grad():
                rt.warmup(torch.zeros((1, rt.routed.hidden), device=rt.device, dtype=dtype))
    return len(runtimes)
