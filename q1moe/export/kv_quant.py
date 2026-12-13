"""int8 KV cache for the batch-1 decoder: quantized static cache + a Triton flash-decoding attention that reads it.

Keys and values are stored as int8 with one fp32 scale per (kv head, position) (absmax / 127 over head_dim), half
the bytes of an fp16 cache. Decode attention reads them directly: programs over (head, slice of positions) run an
online softmax on dequantized tiles, a second kernel merges the slices. Positions past the filled length are never
read, so the grid can stay fixed for CUDA-graph capture.

Wiring: QuantizedStaticCache.update quantizes the step's keys/values at the decoder's device-side write position
and returns the int8 buffers; an attention function registered in transformers' AttentionInterface recognises int8
keys and runs the kernel, everything else goes to the model's original attention. Prefill attends to its own exact
fp16 keys/values (they are written quantized for later steps). A layer's sliding window (passed by its attention
or set on the module) limits both: decode reads only the last `window` positions, prefill gets the window band on
its mask (the decoder's 4D mask reaches attention unchanged). Opt-in (Q1MOE_KV_INT8=1): it changes numerics.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import triton
from triton import language as tl

ATTN_NAME = "q1moe_kv8"
KV_SPLIT = 256  # positions per decode-attention program
KV_BLOCK = 64  # positions per inner tile


@triton.jit
def _kv_write_kernel(
    k_ptr,  # [Hkv, T, D] (strided) new keys
    v_ptr,  # [Hkv, T, D] new values
    k8_ptr,  # int8 [Hkv, L, D]
    ks_ptr,  # fp32 [Hkv, L]
    v8_ptr,
    vs_ptr,
    wpos_ptr,  # int64 [1] position of the first new token
    L,
    k_sh,
    k_st,
    v_sh,
    v_st,
    D: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1)
    kv = tl.program_id(2)  # 0: key, 1: value
    d = tl.arange(0, D)
    pos = tl.load(wpos_ptr) + t
    if kv == 0:
        x = tl.load(k_ptr + h * k_sh + t * k_st + d).to(tl.float32)
    else:
        x = tl.load(v_ptr + h * v_sh + t * v_st + d).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    q = tl.minimum(tl.maximum(tl.floor(x * inv + 0.5), -127.0), 127.0).to(tl.int8)
    row = h.to(tl.int64) * L + pos
    if kv == 0:
        tl.store(k8_ptr + row * D + d, q)
        tl.store(ks_ptr + row, amax / 127.0)
    else:
        tl.store(v8_ptr + row * D + d, q)
        tl.store(vs_ptr + row, amax / 127.0)


@triton.jit
def _kv_decode_kernel(
    q_ptr,  # [H, D] query of the one decode token
    k8_ptr,
    ks_ptr,
    v8_ptr,
    vs_ptr,
    wpos_ptr,  # int64 [1]: the new token sits at wpos, so positions 0 .. wpos are attended
    m_ptr,  # out fp32 [H, NSPLIT]
    l_ptr,  # out fp32 [H, NSPLIT]
    acc_ptr,  # out fp32 [H, NSPLIT, D]
    L,
    NSPLIT,
    WINDOW,  # positions wpos-WINDOW+1 .. wpos are attended (L when the layer has no sliding window)
    scaling,
    q_sh,
    GROUP: tl.constexpr,  # query heads per kv head
    D: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    hk = (h // GROUP).to(tl.int64)
    d = tl.arange(0, D)
    n = tl.load(wpos_ptr).to(tl.int64) + 1
    lo = tl.maximum(n - WINDOW, 0)
    start = sp.to(tl.int64) * SPLIT
    end = tl.minimum(start + SPLIT, n)
    start = tl.maximum(start, lo)
    q = tl.load(q_ptr + h * q_sh + d).to(tl.float32) * scaling
    m_i = tl.full([], float("-inf"), dtype=tl.float32)
    l_i = tl.full([], 0.0, dtype=tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    for p0 in range(start, end, BLOCK):
        pos = p0 + tl.arange(0, BLOCK)
        pm = pos < end
        row = hk * L + pos
        k = tl.load(k8_ptr + row[:, None] * D + d[None, :], mask=pm[:, None], other=0).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1) * tl.load(ks_ptr + row, mask=pm, other=0.0)
        s = tl.where(pm, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        v = tl.load(v8_ptr + row[:, None] * D + d[None, :], mask=pm[:, None], other=0).to(tl.float32)
        pv = p * tl.load(vs_ptr + row, mask=pm, other=0.0)
        acc = acc * alpha + tl.sum(pv[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new
    o = h.to(tl.int64) * NSPLIT + sp
    tl.store(m_ptr + o, m_i)
    tl.store(l_ptr + o, l_i)
    tl.store(acc_ptr + o * D + d, acc)


@triton.jit
def _kv_combine_kernel(m_ptr, l_ptr, acc_ptr, out_ptr, NSPLIT, out_sh, D: tl.constexpr, NS_PAD: tl.constexpr):
    h = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, NS_PAD)
    sm = s < NSPLIT
    m = tl.load(m_ptr + h * NSPLIT + s, mask=sm, other=float("-inf"))
    mx = tl.max(m, axis=0)
    w = tl.where(sm, tl.exp(m - mx), 0.0)  # empty slices have m = -inf -> weight 0 (wpos's slice is never empty)
    l = tl.sum(w * tl.load(l_ptr + h * NSPLIT + s, mask=sm, other=0.0), axis=0)
    d = tl.arange(0, D)
    acc = tl.load(acc_ptr + (h * NSPLIT + s)[:, None] * D + d[None, :], mask=sm[:, None], other=0.0)
    out = tl.sum(w[:, None] * acc, axis=0) / l
    tl.store(out_ptr + h * out_sh + d, out.to(out_ptr.dtype.element_ty))


def make_quantized_static_cache(config: Any, max_len: int, device: torch.device, wpos: torch.Tensor):
    """int8 static cache for `config` with room for max_len positions. wpos (int64 [1], on device) is the position
    of the first token of the next forward; the caller sets it before every forward (graph-capture friendly).
    Subclasses transformers.StaticCache so the model's cache bookkeeping works; with transformers >= 4.56 its fp16
    buffers are never allocated (they are created lazily by StaticCache.update, which is not called)."""
    from transformers import StaticCache

    class _Q8Cache(StaticCache):
        def __init__(self) -> None:
            try:
                super().__init__(config=config, max_cache_len=max_len)
            except TypeError:  # transformers < 4.56 allocates its own buffers here
                super().__init__(config=config, max_batch_size=1, max_cache_len=max_len, device=device)
            n_layers = int(config.num_hidden_layers)
            heads = int(config.num_attention_heads)
            kv_heads = int(getattr(config, "num_key_value_heads", None) or heads)
            head_dim = int(getattr(config, "head_dim", None) or config.hidden_size // heads)
            self.q8_len = int(max_len)
            self.q8_kv_heads = kv_heads
            self.q8_head_dim = head_dim
            self.wpos = wpos

            def buf(*shape, dtype):
                return [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layers)]

            self.k8 = buf(kv_heads, max_len, head_dim, dtype=torch.int8)
            self.v8 = buf(kv_heads, max_len, head_dim, dtype=torch.int8)
            self.ks = buf(kv_heads, max_len, dtype=torch.float32)
            self.vs = buf(kv_heads, max_len, dtype=torch.float32)

        def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any):
            t = key_states.shape[-2]
            k, v = key_states[0], value_states[0]  # batch 1: [Hkv, T, D]
            _kv_write_kernel[(self.q8_kv_heads, t, 2)](
                k,
                v,
                self.k8[layer_idx],
                self.ks[layer_idx],
                self.v8[layer_idx],
                self.vs[layer_idx],
                self.wpos,
                self.q8_len,
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                D=self.q8_head_dim,
            )
            if t > 1:  # prefill from an empty cache: attend to the exact keys/values of the prompt
                return key_states, value_states
            return self.k8[layer_idx], self.v8[layer_idx]

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return 0  # positions are tracked by the caller (wpos); nothing here reads it

        def reset(self) -> None:
            pass  # entries past the write position are never read

    return _Q8Cache()


def kv8_decode_attention(
    cache, layer_idx: int, query: torch.Tensor, scaling: float, sliding_window: Optional[int] = None
) -> torch.Tensor:
    """query [1, H, 1, D] -> attention output [1, 1, H, D] over cache positions 0 .. wpos (the last
    `sliding_window` of them when set)."""
    q = query[0, :, 0, :]  # [H, D]
    if q.stride(1) != 1:
        q = q.contiguous()
    heads, d = q.shape
    nsplit = triton.cdiv(cache.q8_len, KV_SPLIT)
    dev = q.device
    m = torch.empty((heads, nsplit), device=dev, dtype=torch.float32)
    l = torch.empty((heads, nsplit), device=dev, dtype=torch.float32)
    acc = torch.empty((heads, nsplit, d), device=dev, dtype=torch.float32)
    _kv_decode_kernel[(heads, nsplit)](
        q,
        cache.k8[layer_idx],
        cache.ks[layer_idx],
        cache.v8[layer_idx],
        cache.vs[layer_idx],
        cache.wpos,
        m,
        l,
        acc,
        cache.q8_len,
        nsplit,
        int(sliding_window) if sliding_window else cache.q8_len,
        float(scaling),
        q.stride(0),
        GROUP=heads // cache.q8_kv_heads,
        D=d,
        SPLIT=KV_SPLIT,
        BLOCK=KV_BLOCK,
    )
    out = torch.empty((1, 1, heads, d), device=dev, dtype=query.dtype)
    _kv_combine_kernel[(heads,)](m, l, acc, out, nsplit, d, D=d, NS_PAD=max(2, 1 << (nsplit - 1).bit_length()))
    return out


def _window_mask(mask: Optional[torch.Tensor], q_len: int, k_len: int, window: int, device: torch.device) -> torch.Tensor:
    """`mask` limited to a causal sliding window, for queries and keys both starting at position 0."""
    i = torch.arange(q_len, device=device)[:, None]
    j = torch.arange(k_len, device=device)[None, :]
    band = (j <= i) & (j > i - window)
    if mask is None:
        return band[None, None]
    if mask.dtype == torch.bool:
        return mask & band
    return mask.masked_fill(~band, torch.finfo(mask.dtype).min)


def install_kv8_attention(model: Any, cache) -> None:
    """Register the int8-KV attention, make the model use it, and point every attention module at `cache`.
    Non-int8 keys (prefill, other caches) go to the model's original attention implementation."""
    from transformers import AttentionInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    original = getattr(model.config, "_attn_implementation", None) or "sdpa"
    if original == ATTN_NAME:
        original = getattr(model, "_q1moe_attn_original", "sdpa")
    model._q1moe_attn_original = original
    fallback = ALL_ATTENTION_FUNCTIONS[original] if original in ALL_ATTENTION_FUNCTIONS else ALL_ATTENTION_FUNCTIONS["sdpa"]

    def kv8_attention(module, query, key, value, attention_mask, scaling: Optional[float] = None, **kwargs):
        q8 = getattr(module, "_q1moe_kv8_cache", None)
        # Mixtral passes its window; Qwen2-MoE sets it on its sliding layers and applies it only through its masks
        window = kwargs.get("sliding_window") or getattr(module, "sliding_window", None)
        if key.dtype == torch.int8 and q8 is not None and query.shape[0] == 1 and query.shape[2] == 1:
            s = scaling if scaling is not None else query.shape[-1] ** -0.5
            return kv8_decode_attention(q8, module.layer_idx, query, s, window), None
        if window and q8 is not None and query.shape[2] == key.shape[2] and query.shape[2] > window:
            # prefill from an empty cache (positions 0 ..): the decoder's causal mask has no window
            attention_mask = _window_mask(attention_mask, query.shape[2], key.shape[2], int(window), query.device)
        return fallback(module, query, key, value, attention_mask, scaling=scaling, **kwargs)

    AttentionInterface.register(ATTN_NAME, kv8_attention)
    try:  # the mask format follows the implementation name: reuse sdpa's (bool) masks
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

        AttentionMaskInterface.register(ATTN_NAME, sdpa_mask)
    except ImportError:
        pass
    try:
        model.set_attn_implementation(ATTN_NAME)
    except Exception:  # noqa: BLE001 - older transformers: the config attribute is read at call time
        model.config._attn_implementation = ATTN_NAME
    for module in model.modules():
        if hasattr(module, "layer_idx") and hasattr(module, "q_proj"):
            module._q1moe_kv8_cache = cache
