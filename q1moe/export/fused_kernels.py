"""Small fused Triton kernels around the TQ1 matmuls: MoE routing, MoE output combine, SwiGLU, RMSNorm, rotary.

Each replaces a chain of 5-40 tiny PyTorch ops (one launch each). Inside a CUDA graph the CPU dispatch cost is
gone, but every kernel still costs a few microseconds of GPU time, so at batch 1 the op count is the cost.

Imported lazily by q1moe.export.triton_runtime (Triton only ships with CUDA builds of PyTorch).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
from triton import language as tl

from q1moe.quant.tq1_triton import pow2_ceil


@triton.jit
def _moe_route_kernel(
    z_ptr,  # fp32 [T, CT]: router logits (C), shared-expert gate logit (HAS_SG), 2 alpha logits per constant expert
    prev_ptr,  # fp32 [T, C] previous layer's router logits (HAS_RES)
    res_ptr,  # fp32 [C, C] gating-residual projection (HAS_RES)
    beta_ptr,  # fp32 [1] gating-residual scale (HAS_RES)
    ztype_ptr,  # int32 [NZ] zero-computation expert kind: 0 zero, 1 copy, 2 constant
    zcid_ptr,  # int32 [NZ] constant-expert index of each zero-computation expert
    logits_ptr,  # out fp32 [T, C]
    tidx_ptr,  # out int64 [T, K]
    tw_ptr,  # out fp32 [T, K]
    eid_ptr,  # out int32 [T * K] physical FFN expert per slot (0 for non-FFN slots)
    w_ptr,  # out fp32 [T * K] signed slot weight (0 for non-FFN slots)
    cx_ptr,  # out fp32 [T] coefficient of x (copy + constant experts)
    cv_ptr,  # out fp32 [T, NCONST] coefficient of each constant vector
    sg_ptr,  # out fp32 [T] sigmoid shared-expert gate
    ent_ptr,  # out fp32 [T] router entropy (ENT_ONLY)
    thr_ptr,  # fp32 [1] entropy at or above which a token is not pruned (PROTECT)
    CT,
    odp_threshold,
    C: tl.constexpr,
    C_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    F: tl.constexpr,
    OFFZ: tl.constexpr,
    NZ: tl.constexpr,
    NCONST: tl.constexpr,
    NC_PAD: tl.constexpr,
    ACOL: tl.constexpr,
    TC: tl.constexpr,
    NORM: tl.constexpr,
    HAS_RES: tl.constexpr,
    DO_ODP: tl.constexpr,
    HAS_SG: tl.constexpr,
    ENT_ONLY: tl.constexpr,  # first pass of multi-token ODP: write the router entropy and stop
    PROTECT: tl.constexpr,  # second pass: tokens with entropy >= thr keep all their slots
):
    t = tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, K_PAD)
    km = kk < K
    c = tl.arange(0, C_PAD)
    cm = c < C
    logit = tl.load(z_ptr + t * CT + c, mask=cm, other=float("-inf"))
    if HAS_RES:
        pv = tl.load(prev_ptr + t * C + c, mask=cm, other=0.0)
        wr = tl.load(res_ptr + c[:, None] * C + c[None, :], mask=cm[:, None] & cm[None, :], other=0.0)
        logit = logit + tl.load(beta_ptr) * tl.sum(wr * pv[None, :], axis=1)
    ex = tl.exp(logit - tl.max(logit, axis=0))
    prob = tl.where(cm, ex / tl.sum(ex, axis=0), -1.0)
    if ENT_ONLY or PROTECT:
        ent = -tl.sum(tl.where(cm, prob * tl.log(tl.maximum(prob, 1e-8)), 0.0), axis=0)
    if ENT_ONLY:
        tl.store(ent_ptr + t, ent)
        return
    tl.store(logits_ptr + t * C + c, logit, mask=cm)
    topv = tl.zeros([K_PAD], dtype=tl.float32)
    topi = tl.zeros([K_PAD], dtype=tl.int32)
    for k in tl.static_range(K):  # descending; ties go to the lower index
        pk = tl.max(prob, axis=0)
        ik = tl.min(tl.where(prob == pk, c, C_PAD), axis=0)
        topv = tl.where(kk == k, pk, topv)
        topi = tl.where(kk == k, ik, topi)
        prob = tl.where(c == ik, -1.0, prob)
    if NORM:
        topv = topv / tl.maximum(tl.sum(topv, axis=0), 1e-8)
    if DO_ODP:  # online_dynamic_pruning
        rel = topv / tl.maximum(tl.max(topv, axis=0), 1e-8)
        prune = (rel < odp_threshold) & (kk > 0) & km
        if PROTECT:
            prune = prune & ((tl.zeros([K_PAD], dtype=tl.float32) + ent) < tl.load(thr_ptr))
        kept = tl.where(prune, 0.0, topv)
        scaled = kept * (tl.sum(topv, axis=0) / tl.maximum(tl.sum(kept, axis=0), 1e-8))
        topv = tl.where(tl.sum(prune.to(tl.int32), axis=0) > 0, scaled, topv)
        topi = tl.where(prune, OFFZ, topi)
    tl.store(tidx_ptr + t * K + kk, topi.to(tl.int64), mask=km)
    tl.store(tw_ptr + t * K + kk, topv, mask=km)

    # TC-MoE: choice F + e is expert e with a negated weight.
    if TC:
        neg = (topi >= F) & (topi < 2 * F)
        active = ((topi < F) | neg) & km
        phys = tl.where(neg, topi - F, topi)
        sw = tl.where(neg, -topv, topv)
    else:
        active = (topi < F) & km
        phys = topi
        sw = topv
    tl.store(eid_ptr + t * K + kk, tl.where(active, phys, 0), mask=km)
    tl.store(w_ptr + t * K + kk, tl.where(active, sw, 0.0), mask=km)

    if NZ > 0:
        isz = (topi >= OFFZ) & (topi < OFFZ + NZ) & km
        zi = tl.where(isz, topi - OFFZ, 0)
        zt = tl.load(ztype_ptr + zi, mask=isz, other=0)
        cx = tl.sum(tl.where(isz & (zt == 1), topv, 0.0), axis=0)
        if NCONST > 0:
            ci = tl.load(zcid_ptr + zi, mask=isz, other=0)
            isc = isz & (zt == 2)
            l0 = tl.load(z_ptr + t * CT + ACOL + 2 * ci, mask=isc, other=0.0)
            l1 = tl.load(z_ptr + t * CT + ACOL + 2 * ci + 1, mask=isc, other=0.0)
            a1 = tl.sigmoid(l1 - l0)  # softmax([l0, l1])[1]
            cx += tl.sum(tl.where(isc, topv * (1.0 - a1), 0.0), axis=0)
            cc = tl.arange(0, NC_PAD)
            hit = isc[:, None] & (ci[:, None] == cc[None, :])
            cv = tl.sum(tl.where(hit, (topv * a1)[:, None], 0.0), axis=0)
            tl.store(cv_ptr + t * NCONST + cc, cv, mask=cc < NCONST)
        tl.store(cx_ptr + t, cx)
    if HAS_SG:
        tl.store(sg_ptr + t, tl.sigmoid(tl.load(z_ptr + t * CT + C)))


def moe_route(
    z: torch.Tensor,
    *,
    num_choices: int,
    top_k: int,
    num_ffn: int,
    tc: bool,
    offset_zero: int,
    ztype: torch.Tensor,
    zcid: torch.Tensor,
    n_const: int,
    norm_topk: bool,
    odp_threshold: float = 0.0,
    protect_top_fraction: float = 0.0,
    has_sg: bool = False,
    prev: Optional[torch.Tensor] = None,
    res_w: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
):
    """Routing of HeteroTernaryRouter + the dispatch tensors of Q1MoESparseBlock, one program per token.

    z: fp32 [T, CT] = x @ [router; shared gate; constant-expert alphas]^T + bias. With ODP on several tokens, the
    tokens whose router entropy is in the top protect_top_fraction of the batch are not pruned (as
    online_dynamic_pruning): an entropy pass, a GPU quantile, then the routing pass, without a host sync.
    Returns logits, topk_idx (int64), topk_w, eid (int32 [T*K]), w ([T*K]), cx ([T], None without
    zero-computation experts), cv ([T, NC], None without constant experts), sg ([T], None without has_sg).
    """
    t, ct = z.shape
    k = int(top_k)
    dev = z.device
    f32 = torch.float32
    nz = int(ztype.numel())
    logits = torch.empty((t, num_choices), device=dev, dtype=f32)
    tidx = torch.empty((t, k), device=dev, dtype=torch.long)
    tw = torch.empty((t, k), device=dev, dtype=f32)
    eid = torch.empty((t * k,), device=dev, dtype=torch.int32)
    w = torch.empty((t * k,), device=dev, dtype=f32)
    cx = torch.empty((t,), device=dev, dtype=f32) if nz else None
    cv = torch.empty((t, n_const), device=dev, dtype=f32) if nz and n_const else None
    sg = torch.empty((t,), device=dev, dtype=f32) if has_sg else None
    if t == 0:
        return logits, tidx, tw, eid, w, cx, cv, sg
    has_res = prev is not None
    do_odp = odp_threshold > 0.0 and nz > 0 and k > 1
    protect = do_odp and t > 1 and protect_top_fraction > 0.0

    def launch(ent, thr, ent_only):
        _moe_route_kernel[(t,)](
            z,
            prev if has_res else z,
            res_w if has_res else z,
            beta if has_res else z,
            ztype,
            zcid,
            logits,
            tidx,
            tw,
            eid,
            w,
            cx if cx is not None else w,
            cv if cv is not None else w,
            sg if sg is not None else w,
            ent,
            thr,
            ct,
            float(odp_threshold),
            C=num_choices,
            C_PAD=pow2_ceil(num_choices),
            K=k,
            K_PAD=pow2_ceil(k),
            F=num_ffn,
            OFFZ=offset_zero,
            NZ=nz,
            NCONST=n_const if nz else 0,
            NC_PAD=pow2_ceil(max(n_const, 1)),
            ACOL=num_choices + (1 if has_sg else 0),
            TC=bool(tc),
            NORM=bool(norm_topk),
            HAS_RES=has_res,
            DO_ODP=do_odp,
            HAS_SG=bool(has_sg),
            ENT_ONLY=ent_only,
            PROTECT=protect and not ent_only,
        )

    if protect:
        ent = torch.empty((t,), device=dev, dtype=f32)
        launch(ent, ent, True)
        q = max(0.0, min(1.0, 1.0 - protect_top_fraction))
        launch(ent, torch.quantile(ent, q).reshape(1), False)
    else:
        launch(w, w, False)
    return logits, tidx, tw, eid, w, cx, cv, sg


@triton.jit
def _moe_combine_kernel(
    yd_ptr,  # fp32 [SD, T * KSLOTS, H] routed-expert partial sums
    w_ptr,  # fp32 [T * KSLOTS] slot weights
    x_ptr,  # [T, H] block input (HAS_X)
    cx_ptr,  # fp32 [T] (HAS_X)
    cv_ptr,  # fp32 [T, NCONST]
    v_ptr,  # fp32 [NCONST, H] constant vectors
    ys_ptr,  # [SS, T, H] shared-expert output or partial sums (HAS_SHARED)
    sg_ptr,  # fp32 [T] shared-expert gate (HAS_SG)
    out_ptr,  # [T, H]
    T,
    H,
    SD,
    SS,
    KSLOTS: tl.constexpr,
    NCONST: tl.constexpr,
    HAS_X: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_SG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = i < H
    rows = T * KSLOTS
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(KSLOTS):
        a = t * KSLOTS + k
        y = tl.zeros([BLOCK], dtype=tl.float32)
        for s in range(SD):
            y += tl.load(yd_ptr + (s * rows + a).to(tl.int64) * H + i, mask=m, other=0.0)
        acc += tl.load(w_ptr + a) * y
    if HAS_X:
        acc += tl.load(cx_ptr + t) * tl.load(x_ptr + t.to(tl.int64) * H + i, mask=m, other=0.0).to(tl.float32)
    for c in tl.static_range(NCONST):
        acc += tl.load(cv_ptr + t * NCONST + c) * tl.load(v_ptr + c * H + i, mask=m, other=0.0).to(tl.float32)
    if HAS_SHARED:
        ys = tl.zeros([BLOCK], dtype=tl.float32)
        for s in range(SS):
            ys += tl.load(ys_ptr + (s * T + t).to(tl.int64) * H + i, mask=m, other=0.0).to(tl.float32)
        if HAS_SG:
            ys = ys * tl.load(sg_ptr + t)
        acc += ys
    tl.store(out_ptr + t.to(tl.int64) * H + i, acc.to(out_ptr.dtype.element_ty), mask=m)


def moe_combine(
    yd: torch.Tensor,
    w: torch.Tensor,
    x: torch.Tensor,
    kslots: int,
    cx: Optional[torch.Tensor] = None,
    cv: Optional[torch.Tensor] = None,
    const_vecs: Optional[torch.Tensor] = None,
    ys: Optional[torch.Tensor] = None,
    sg: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """out[t] = sum_k w[t,k] * sum_s yd[s, t*K+k] + cx[t] * x[t] + sum_c cv[t,c] * v[c] + sg[t] * sum_s ys[s, t].

    Every term but the routed one is optional; ys is [SS, T, H] (a dense output is passed as [1, T, H]).
    """
    t, h = x.shape
    out = torch.empty_like(x)
    if t == 0:
        return out
    n_const = 0 if const_vecs is None else int(const_vecs.shape[0])
    block = min(256, pow2_ceil(h))
    _moe_combine_kernel[(t, triton.cdiv(h, block))](
        yd,
        w,
        x,
        cx if cx is not None else w,
        cv if cv is not None else w,
        const_vecs if const_vecs is not None else w,
        ys if ys is not None else yd,
        sg if sg is not None else w,
        out,
        t,
        h,
        yd.shape[0],
        ys.shape[0] if ys is not None else 0,
        KSLOTS=int(kslots),
        NCONST=n_const,
        HAS_X=cx is not None,
        HAS_SHARED=ys is not None,
        HAS_SG=sg is not None,
        BLOCK=block,
    )
    return out


@triton.jit
def _silu_mul_kernel(gu_ptr, y_ptr, N, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    g = tl.load(gu_ptr + t * 2 * N + i, mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + t * 2 * N + N + i, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + t * N + i, (g * tl.sigmoid(g) * u).to(y_ptr.dtype.element_ty), mask=m)


def silu_mul(gu: torch.Tensor) -> torch.Tensor:
    """[T, 2N] (gate | up) -> silu(gate) * up, [T, N] in gu.dtype."""
    gu = gu.contiguous()
    t, n2 = gu.shape
    n = n2 // 2
    y = torch.empty((t, n), device=gu.device, dtype=gu.dtype)
    if t:
        block = min(1024, pow2_ceil(n))
        _silu_mul_kernel[(t, triton.cdiv(n, block))](gu, y, n, BLOCK=block)
    return y


@triton.jit
def _rope_kernel(
    q_ptr,  # [B, HQ, T, D], last stride 1
    k_ptr,  # [B, HK, T, D], last stride 1
    cos_ptr,  # [B or 1, T, D], last stride 1
    sin_ptr,
    qo_ptr,
    ko_ptr,
    T,
    HQ,
    q_sb,
    q_sh,
    q_st,
    k_sb,
    k_sh,
    k_st,
    qo_sb,
    qo_sh,
    qo_st,
    ko_sb,
    ko_sh,
    ko_st,
    c_sb,
    c_st,
    s_sb,
    s_st,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bt = tl.program_id(0)
    h = tl.program_id(1)
    b = (bt // T).to(tl.int64)
    t = (bt % T).to(tl.int64)
    i = tl.arange(0, BLOCK)
    m = i < D
    first = i < D // 2
    j = tl.where(first, i + D // 2, i - D // 2)
    c = tl.load(cos_ptr + b * c_sb + t * c_st + i, mask=m, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + b * s_sb + t * s_st + i, mask=m, other=0.0).to(tl.float32)
    if h < HQ:
        src = q_ptr + b * q_sb + h * q_sh + t * q_st
        dst = qo_ptr + b * qo_sb + h * qo_sh + t * qo_st
    else:
        src = k_ptr + b * k_sb + (h - HQ) * k_sh + t * k_st
        dst = ko_ptr + b * ko_sb + (h - HQ) * ko_sh + t * ko_st
    out_t = qo_ptr.dtype.element_ty
    x = tl.load(src + i, mask=m, other=0.0).to(tl.float32)
    xr = tl.load(src + j, mask=m, other=0.0).to(tl.float32)
    # Same roundings as x * cos + rotate_half(x) * sin in x.dtype: each op rounds once.
    a = (x * c).to(out_t).to(tl.float32)
    r = (tl.where(first, -xr, xr) * s).to(out_t).to(tl.float32)
    tl.store(dst + i, (a + r).to(out_t), mask=m)


def rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """HF apply_rotary_pos_emb (rotate_half form, unsqueeze_dim=1) for q and k in one launch, bit-identical.

    q: [B, HQ, T, D], k: [B, HK, T, D] (any strides with a unit last stride), cos/sin: [B or 1, T, D], one dtype.
    """
    b, hq, t, d = q.shape
    hk = k.shape[1]
    qo, ko = torch.empty_like(q), torch.empty_like(k)
    if b * t == 0:
        return qo, ko
    _rope_kernel[(b * t, hq + hk)](
        q,
        k,
        cos,
        sin,
        qo,
        ko,
        t,
        hq,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        qo.stride(0),
        qo.stride(1),
        qo.stride(2),
        ko.stride(0),
        ko.stride(1),
        ko.stride(2),
        cos.stride(0) if cos.shape[0] > 1 else 0,
        cos.stride(1),
        sin.stride(0) if sin.shape[0] > 1 else 0,
        sin.stride(1),
        D=d,
        BLOCK=pow2_ceil(d),
        enable_fp_fusion=False,  # no mul+add -> FMA contraction: keeps fp32 inputs bit-identical too
    )
    return qo, ko


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, H, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    m = i < H
    x = tl.load(x_ptr + r * H + i, mask=m, other=0.0).to(tl.float32)
    xn = x * tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    xn = xn.to(x_ptr.dtype.element_ty).to(tl.float32)  # HF rounds to the input dtype before the weight
    w = tl.load(w_ptr + i, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + r * H + i, (w * xn).to(y_ptr.dtype.element_ty), mask=m)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """weight * (x * rsqrt(mean(x^2) + eps)).to(x.dtype), computed in fp32 like the HF RMSNorm modules."""
    h = x.shape[-1]
    x2 = x.reshape(-1, h)
    y = torch.empty(x2.shape, device=x.device, dtype=torch.promote_types(weight.dtype, x.dtype))
    if x2.shape[0]:
        block = pow2_ceil(h)
        _rmsnorm_kernel[(x2.shape[0],)](x2, weight, y, h, float(eps), BLOCK=block, num_warps=8 if block >= 2048 else 4)
    return y.view(*x.shape[:-1], h)
