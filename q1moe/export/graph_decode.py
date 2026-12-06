"""Batch-1 generation with a static KV cache and the decode step replayed as one CUDA graph.

With the fused Triton MoE path, batch-1 decode is CPU-bound: ~21 ms of GPU work per token sits behind
~70 ms of Python/dispatch for ~2k small ops. Capturing one decode step as a CUDA graph and replaying it
launches all of them at once.

install_cuda_graph_generate(model) wraps model.generate: batch-1 greedy/sampling calls that only use
repetition_penalty, min_new_tokens, temperature, top_k and top_p (HF processor order) run here; anything
else falls back to the original generate(). A step that cannot be captured (a host sync in the forward)
is detected before capture and decoded eagerly instead.

A static cache would make every step attend over all max_cache_len slots. Instead each step attends to the
power-of-two bucket above its position (K/V and mask cut to that length) and every bucket gets its own graph.
"""

from __future__ import annotations

import copy
import inspect
import os
import warnings
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

MIN_CACHE_LEN = 512
MIN_ATTEND_LEN = 256  # smallest attended-length bucket (one CUDA graph per bucket)

# Generation features this decoder does not implement: a truthy value falls back to HF generate().
_UNSUPPORTED_IF_SET = (
    "no_repeat_ngram_size",
    "encoder_no_repeat_ngram_size",
    "bad_words_ids",
    "force_words_ids",
    "constraints",
    "suppress_tokens",
    "begin_suppress_tokens",
    "sequence_bias",
    "forced_bos_token_id",
    "forced_eos_token_id",
    "exponential_decay_length_penalty",
    "min_p",
    "epsilon_cutoff",
    "eta_cutoff",
    "diversity_penalty",
    "penalty_alpha",
    "guidance_scale",
    "stop_strings",
    "max_time",
    "watermarking_config",
    "dola_layers",
    "prompt_lookup_num_tokens",
    "assistant_early_exit",
    "prefill_chunk_size",
    "renormalize_logits",
    "return_dict_in_generate",
    "output_scores",
    "output_logits",
    "output_attentions",
    "output_hidden_states",
)


def _unsupported(gc: Any) -> Optional[str]:
    for name in _UNSUPPORTED_IF_SET:
        if getattr(gc, name, None):
            return name
    for name, default in (("num_beams", 1), ("num_return_sequences", 1), ("typical_p", 1.0)):
        value = getattr(gc, name, None)
        if value is not None and value != default:
            return name
    rp = getattr(gc, "encoder_repetition_penalty", None)
    if rp is not None and rp != 1.0:
        return "encoder_repetition_penalty"
    return None


def _eos_list(gc: Any) -> List[int]:
    eos = getattr(gc, "eos_token_id", None)
    if eos is None:
        return []
    return [int(e) for e in (eos if isinstance(eos, (list, tuple)) else [eos])]


class _TokenReader:
    """Device -> host copy of one token that blocks only on that copy, not on work queued after it."""

    def __init__(self, device: torch.device) -> None:
        self._cuda = device.type == "cuda"
        self._buf = torch.zeros(1, dtype=torch.long, pin_memory=self._cuda)
        self._event = torch.cuda.Event() if self._cuda else None

    def copy(self, tok: torch.Tensor) -> None:
        self._buf.copy_(tok.reshape(1), non_blocking=self._cuda)
        if self._event is not None:
            self._event.record()

    def read(self) -> int:
        if self._event is not None:
            self._event.synchronize()
        return int(self._buf[0])


class GraphDecoder:
    """Static-cache batch-1 decoder; the per-token step is a CUDA graph on CUDA, eager elsewhere."""

    def __init__(self, model: nn.Module, use_graph: bool = True, kv_int8: Optional[bool] = None) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.use_graph = bool(use_graph) and self.device.type == "cuda"
        self.disabled_reason: Optional[str] = None
        params = inspect.signature(model.forward).parameters
        # transformers < 5 positions the cache writes with cache_position; 5.x tracks it inside the cache.
        self._pass_cache_position = "cache_position" in params
        self._logits_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)
        self.max_positions = int(getattr(model.config, "max_position_embeddings", 0) or 0)

        self._cache_len = 0
        self._cache: Any = None
        # One graph per attended length (power-of-two buckets of filled positions): attention reads only that
        # much of the static cache instead of all of it. Each graph holds its logits output tensor.
        self._graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._slice_kv = False  # the cache's update() returns K/V cut to self._attend positions
        self._attend: Optional[int] = None  # None = whole cache (prefill)
        # int8 KV cache + Triton decode attention (q1moe.export.kv_quant); opt-in, it changes numerics.
        if kv_int8 is None:
            kv_int8 = os.environ.get("Q1MOE_KV_INT8") == "1"
        from q1moe.export.triton_runtime import triton_available

        self.kv_int8 = bool(kv_int8) and triton_available(self.device)
        # Step inputs live at fixed addresses so the captured graph reads the current values.
        self._ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._pos = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._cache_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._mask: Optional[torch.Tensor] = None  # bool [1, 1, 1, cache_len]: True = attend

    # ---------------------------------------------------------------- cache and forward
    def _new_cache(self, max_len: int) -> Any:
        from transformers import StaticCache

        if self.kv_int8:
            from q1moe.export.kv_quant import install_kv8_attention, make_quantized_static_cache

            # The write position is the decoder's _cache_pos; the kernel reads only filled positions, so no buckets.
            cache = make_quantized_static_cache(self.model.config, max_len, self.device, self._cache_pos)
            install_kv8_attention(self.model, cache)
            self._slice_kv = False
            return cache
        try:
            cache = StaticCache(config=self.model.config, max_cache_len=max_len)
        except TypeError:  # transformers < 4.56
            dtype = self.model.get_input_embeddings().weight.dtype
            cache = StaticCache(
                config=self.model.config, max_batch_size=1, max_cache_len=max_len, device=self.device, dtype=dtype
            )
        # Plain static layers only: sliding-window layers are ring buffers, so a prefix cut would be wrong.
        layers = getattr(cache, "layers", None)
        self._slice_kv = (
            all(type(lay).__name__ == "StaticLayer" for lay in layers)
            if layers is not None
            else type(cache).__name__ == "StaticCache"
        )
        if self._slice_kv:
            update = cache.update

            def sliced_update(key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any):
                keys, values = update(key_states, value_states, *args, **kwargs)
                n = self._attend
                return (keys, values) if n is None else (keys[..., :n, :], values[..., :n, :])

            cache.update = sliced_update
        return cache

    def _attend_len(self, pos: int) -> int:
        """Positions the step writing `pos` attends to: the power of two above pos (at least MIN_ATTEND_LEN)."""
        if not self._slice_kv:
            return self._cache_len
        return min(self._cache_len, max(MIN_ATTEND_LEN, 1 << pos.bit_length()))

    def _prepare_cache(self, needed: int) -> None:
        cache_len = max(MIN_CACHE_LEN, 1 << (needed - 1).bit_length())
        if self.max_positions:
            cache_len = min(cache_len, self.max_positions)
        if cache_len != self._cache_len:
            # One cache (and its graphs) at a time: a longer conversation moves to the next power of two.
            self._graphs, self._cache = {}, None
            self._cache = self._new_cache(cache_len)
            self._mask = torch.zeros((1, 1, 1, cache_len), dtype=torch.bool, device=self.device)
            self._cache_len = cache_len
        else:
            self._cache.reset()  # in place: the captured graph keeps pointing at the same tensors
            assert self._mask is not None
            self._mask.zero_()

    def _forward(self, ids: torch.Tensor, pos: torch.Tensor, cache_pos: torch.Tensor, mask: torch.Tensor):
        kw: Dict[str, Any] = {
            "input_ids": ids,
            "position_ids": pos,
            "attention_mask": mask,
            "past_key_values": self._cache,
            "use_cache": True,
        }
        if self._pass_cache_position:
            kw["cache_position"] = cache_pos
        if self._logits_kw:
            kw[self._logits_kw] = 1
        return self.model(**kw).logits[:, -1, :]

    def _prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        n = input_ids.shape[1]
        ar = torch.arange(n, device=self.device)
        cols = torch.arange(self._cache_len, device=self.device)
        mask = (cols[None, :] <= ar[:, None]).view(1, 1, n, self._cache_len)
        if self.kv_int8:  # the prompt attends to its own exact keys/values, written from position 0
            self._cache_pos.fill_(0)
            mask = mask[..., :n]
        logits = self._forward(input_ids, ar[None], ar, mask)
        assert self._mask is not None
        self._mask[..., :n] = True
        return logits

    def _counters(self) -> List[torch.Tensor]:
        layers = getattr(self._cache, "layers", None) or []
        return [lay.cumulative_length for lay in layers if isinstance(getattr(lay, "cumulative_length", None), torch.Tensor)]

    def _step(self, pos: int) -> torch.Tensor:
        """Logits of the token in self._ids written at position `pos` (inputs already set)."""
        assert self._mask is not None
        n = self._attend_len(pos)
        entry = self._graphs.get(n)
        if entry is not None:
            entry[0].replay()
            return entry[1]
        mask = self._mask[..., :n]
        self._attend = n if n < self._cache_len else None
        try:
            if self.use_graph:
                return self._capture(n, mask)
            return self._forward(self._ids, self._pos, self._cache_pos, mask)
        finally:
            self._attend = None

    def _capture(self, n: int, mask: torch.Tensor) -> torch.Tensor:
        """Warm up the step with host syncs forbidden, then capture it; on any failure decode eagerly."""
        counters = self._counters()
        saved = [c.clone() for c in counters]
        current = torch.cuda.current_stream(self.device)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(current)
        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            with torch.cuda.stream(side), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Synchronization debug mode is a prototype")
                torch.cuda.set_sync_debug_mode("error")
                try:
                    self._forward(self._ids, self._pos, self._cache_pos, mask)
                finally:
                    torch.cuda.set_sync_debug_mode(prev_mode)
            current.wait_stream(side)
            for c, s in zip(counters, saved):
                c.copy_(s)  # the warm-up advanced the cache's write position
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                logits = self._forward(self._ids, self._pos, self._cache_pos, mask)
        except Exception as exc:  # noqa: BLE001 - any capture problem: keep decoding eagerly
            torch.cuda.set_sync_debug_mode(prev_mode)
            torch.cuda.synchronize(self.device)
            for c, s in zip(counters, saved):
                c.copy_(s)
            self.use_graph = False
            self.disabled_reason = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
            warnings.warn(f"CUDA-graph decode disabled, decoding eagerly: {self.disabled_reason}", stacklevel=3)
            return self._forward(self._ids, self._pos, self._cache_pos, mask)
        self._graphs[n] = (graph, logits)
        graph.replay()
        return logits

    # ---------------------------------------------------------------- sampling
    @staticmethod
    def _select(logits: torch.Tensor, seen: torch.Tensor, n_new: int, gc: Any, eos: List[int]) -> torch.Tensor:
        """HF order: repetition penalty, min_new_tokens, then temperature / top-k / top-p when sampling."""
        scores = logits.float()
        rp = getattr(gc, "repetition_penalty", None)
        if rp is not None and rp != 1.0:
            scores = torch.where(seen, torch.where(scores < 0, scores * rp, scores / rp), scores)
        min_new = getattr(gc, "min_new_tokens", None)
        if min_new and n_new < min_new and eos:
            scores[:, eos] = -float("inf")
        if not getattr(gc, "do_sample", False):
            return scores.argmax(dim=-1)
        temperature = getattr(gc, "temperature", None)
        if temperature is not None and temperature != 1.0:
            scores = scores / temperature
        top_k = getattr(gc, "top_k", None)
        if top_k:
            kth = torch.topk(scores, min(int(top_k), scores.shape[-1]))[0][..., -1, None]
            scores = scores.masked_fill(scores < kth, -float("inf"))
        top_p = getattr(gc, "top_p", None)
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scores, descending=False)
            remove = sorted_logits.softmax(dim=-1).cumsum(dim=-1) <= (1 - top_p)
            remove[..., -1:] = False
            scores = scores.masked_fill(remove.scatter(1, sorted_idx, remove), -float("inf"))
        return torch.multinomial(scores.softmax(dim=-1), num_samples=1)[:, 0]

    # ---------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, gc: Any, max_new_tokens: int, streamer: Any = None) -> torch.Tensor:
        input_ids = input_ids.to(self.device)
        n_prompt = input_ids.shape[1]
        eos = _eos_list(gc)
        self._prepare_cache(n_prompt + max_new_tokens)
        logits = self._prefill(input_ids)
        if streamer is not None:  # after prefill: a failure before this point can still fall back cleanly
            streamer.put(input_ids.cpu())
        seen = torch.zeros((1, logits.shape[-1]), dtype=torch.bool, device=self.device)
        seen[0, input_ids[0]] = True
        tok = self._select(logits, seen, 0, gc, eos)
        reader = _TokenReader(self.device)
        new: List[int] = []
        nxt = tok
        for step in range(max_new_tokens):
            reader.copy(tok)
            last = step == max_new_tokens - 1
            if not last:
                # Queue the next step from the device-side token before the host reads it, so the GPU never
                # idles on Python. After an EOS that step is wasted and its cache write is dropped by the
                # next _prepare_cache().
                seen.index_fill_(1, tok, True)
                pos = n_prompt + step
                self._ids.copy_(tok.view(1, 1))
                self._pos.fill_(pos)
                self._cache_pos.fill_(pos)
                assert self._mask is not None
                self._mask[..., pos] = True
                nxt = self._select(self._step(pos), seen, step + 1, gc, eos)
            t = reader.read()
            new.append(t)
            if streamer is not None:
                streamer.put(torch.tensor([t]))
            if t in eos or last:
                break
            tok = nxt
        if streamer is not None:
            streamer.end()
        out = torch.tensor([new], dtype=input_ids.dtype, device=self.device)
        return torch.cat([input_ids, out], dim=1)

    @torch.no_grad()
    def score(self, input_ids: torch.Tensor, n_prompt: int) -> torch.Tensor:
        """Next-token logits for input_ids[:, n_prompt:] (rows for positions n_prompt-1 .. L-2, at least one)
        through the same prefill + decode step as generate(), i.e. graph replays on CUDA."""
        input_ids = input_ids.to(self.device)
        total = input_ids.shape[1]
        self._prepare_cache(total)
        rows = [self._prefill(input_ids[:, :n_prompt])]
        assert self._mask is not None
        for pos in range(n_prompt, total - 1):
            self._ids.copy_(input_ids[:, pos : pos + 1])
            self._pos.fill_(pos)
            self._cache_pos.fill_(pos)
            self._mask[..., pos] = True
            rows.append(self._step(pos).clone())  # graph output is overwritten by the next replay
        return torch.cat(rows, dim=0)

    def maybe_generate(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Handle a model.generate(...) call, or return None to let HF generate() run it."""
        if args or any(k in kwargs for k in ("generation_config", "logits_processor", "stopping_criteria")):
            return None
        kw = dict(kwargs)
        input_ids = kw.pop("input_ids", None)
        attention_mask = kw.pop("attention_mask", None)
        streamer = kw.pop("streamer", None)
        if not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2 or input_ids.shape[0] != 1:
            return None
        if attention_mask is not None and not bool(attention_mask.all()):
            return None
        gc = copy.deepcopy(self.model.generation_config)
        if gc.update(**kw) or _unsupported(gc):
            return None
        n_prompt = input_ids.shape[1]
        max_new = gc.max_new_tokens if gc.max_new_tokens is not None else (gc.max_length or 0) - n_prompt
        if max_new <= 0 or (self.max_positions and n_prompt + max_new > self.max_positions):
            return None
        try:
            return self.generate(input_ids, gc, int(max_new), streamer)
        except Exception as exc:  # noqa: BLE001 - e.g. a transformers version without this cache API
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self._cache_len, self._cache, self._graphs = 0, None, {}
            warnings.warn(f"Static-cache decode failed ({type(exc).__name__}: {exc}); using HF generate()", stacklevel=3)
            return None


def install_cuda_graph_generate(model: nn.Module, force: bool = False, kv_int8: Optional[bool] = None) -> Optional[GraphDecoder]:
    """Route model.generate through GraphDecoder (CUDA only unless force=True, which decodes eagerly).
    kv_int8: int8 KV cache + Triton decode attention (default: Q1MOE_KV_INT8=1)."""
    device = next(model.parameters()).device
    if device.type != "cuda" and not force:
        return None
    decoder = GraphDecoder(model, use_graph=device.type == "cuda", kv_int8=kv_int8)
    original = model.generate

    def generate(*args: Any, **kwargs: Any):
        out = decoder.maybe_generate(args, kwargs)
        return original(*args, **kwargs) if out is None else out

    model.generate = generate
    model._q1moe_graph_decoder = decoder
    return decoder
