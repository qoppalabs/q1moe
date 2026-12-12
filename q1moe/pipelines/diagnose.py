"""Cross-backend generation diagnosis: isolate decoding, quantization, export and runtime-parity bugs.

Runs the same prompts with the same greedy decoding through up to six backends, one at a time:
  hf        - base HF model (teacher)          converted - converted PyTorch checkpoint
  gguf      - q1moe_native GGUF, Python loader  triton    - same GGUF, fused Triton TQ1 MoE kernels (CUDA)
  graph     - triton + static KV cache, decode step replayed as a CUDA graph
  cpp       - same GGUF, MoE blocks on the C++ kernel (CPU, F32)
and logs the decoding config (eos ids, repetition penalty), generated ids, stop reason and loop metrics.
Every backend is also scored on the reference backend's own token path (teacher forcing), so adjacent
backends can be compared position by position: hf->converted = quantization, converted->gguf = export,
gguf->triton / ->cpp = runtime kernels, triton->graph = static-cache CUDA-graph decode.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from q1moe.pipelines.auto_feedback import repetition_metrics

BACKENDS = ("hf", "converted", "gguf", "triton", "graph", "cpp")


def _load_backend(name: str, hf_model: str, checkpoint: Optional[str], gguf: Optional[str], device: str):
    from q1moe.device import resolve_device

    if name == "cpp":  # the ctypes kernel runs on CPU in F32
        from q1moe.export.ctypes_bridge import install_cpp_moe_runtime

        if gguf:
            from q1moe.export.gguf_loader import load_q1moe_gguf

            model, _ = load_q1moe_gguf(gguf, device="cpu", hf_config=hf_model, dtype=torch.float32, cpp=True)
        else:
            from q1moe.models.converter import load_converted_q1moe_checkpoint

            model, _ = load_converted_q1moe_checkpoint(checkpoint, device="cpu")
            model = model.float()
        install_cpp_moe_runtime(model)
        return model.eval(), torch.device("cpu")

    dev = resolve_device(device)
    if name == "hf":
        from transformers import AutoModelForCausalLM

        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=dtype).to(dev)
    elif name == "converted":
        from q1moe.models.converter import load_converted_q1moe_checkpoint

        model, _ = load_converted_q1moe_checkpoint(checkpoint, device=str(dev))
        # Checkpoints keep training's bf16; run them in the gguf backend's dtype (the GGUF stores F16) so
        # converted->gguf measures the export, not bf16-vs-fp16 arithmetic.
        target = {"cuda": torch.float16, "cpu": torch.float32}.get(dev.type)
        if target is not None:
            for t in [*model.parameters(), *model.buffers()]:
                if t.dtype == torch.bfloat16:
                    t.data = t.data.to(target)
    elif name in ("gguf", "triton", "graph"):
        from q1moe.export.gguf_loader import load_q1moe_gguf

        # F32 on CPU so gguf->cpp isolates the kernel instead of bf16-vs-f32 rounding.
        dtype = torch.float32 if dev.type == "cpu" else None
        model, _ = load_q1moe_gguf(gguf, device=dev, hf_config=hf_model, dtype=dtype)
        if name in ("triton", "graph"):
            from q1moe.export.triton_runtime import install_triton_moe_runtime, triton_available

            if not triton_available(dev):
                raise RuntimeError(f"backend '{name}' needs a CUDA GPU with compute capability 7.0+ (not e.g. a P100) and Triton installed")
            if install_triton_moe_runtime(model) == 0:
                raise RuntimeError(f"backend '{name}': no MoE layer is eligible for the fused kernels")
        if name == "graph":
            from q1moe.export.graph_decode import install_cuda_graph_generate

            if install_cuda_graph_generate(model) is None:
                raise RuntimeError("backend 'graph' needs a CUDA device")
    else:
        raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")
    return model.eval(), dev


def _stop_reason(new_ids: Sequence[int], eos_ids: Sequence[int], max_new_tokens: int) -> Dict[str, Any]:
    eos = set(eos_ids)
    pos = next((i for i, t in enumerate(new_ids) if t in eos), None)
    if pos is not None:
        return {"stop_reason": "eos", "eos_position": pos, "eos_token_id": int(new_ids[pos])}
    if len(new_ids) >= max_new_tokens:
        return {"stop_reason": "max_new_tokens", "eos_position": None, "eos_token_id": None}
    return {"stop_reason": "other", "eos_position": None, "eos_token_id": None}


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


class _FirstTokenTimer:
    """generate() streamer: put() gets the prompt first, then each new token (already on CPU, so synced)."""

    def __init__(self) -> None:
        self.calls = 0
        self.first_token_at: Optional[float] = None

    def put(self, value: torch.Tensor) -> None:
        self.calls += 1
        if self.calls == 2:
            self.first_token_at = time.perf_counter()

    def end(self) -> None:
        pass


def _first_divergence(a: Sequence[int], b: Sequence[int]) -> Optional[int]:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _compare(lp_ref: torch.Tensor, lp: torch.Tensor) -> Dict[str, float]:
    """KL(ref || other) and top-1 agreement over the scored positions."""
    kl = (lp_ref.exp() * (lp_ref - lp)).sum(-1).clamp_min(0.0)  # float noise can dip below 0
    return {
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
        "top1_agree": float((lp_ref.argmax(-1) == lp.argmax(-1)).float().mean()),
    }


def _loops(s: Dict[str, float]) -> bool:
    return s["gen_repeat_4gram"] > 0.2 or s["gen_max_repeat_span"] >= 16


def _hints(summary: Dict[str, Dict[str, Any]], order: List[str], chat_end: Optional[int]) -> List[str]:
    hints: List[str] = []
    for name in order:
        dec = summary[name]["decoding"]
        if chat_end is not None and chat_end not in (dec["eos_token_id"] or []):
            hints.append(f"{name}: end-of-turn token id {chat_end} is not in eos_token_id -> decoding config bug.")
    if "hf" in summary and _loops(summary["hf"]["metrics"]):
        hints.append("hf (base model) already loops with this decoding -> teacher/decoding issue, not quantization.")
    prev = None
    for name in order:
        m, cmp = summary[name]["metrics"], summary[name].get("vs_previous")
        if prev is not None and cmp is not None:
            # From hf every quantized backend includes the quantization step (e.g. hf->gguf when
            # 'converted' is skipped), so only quantized->quantized neighbours must match.
            stage = "quantization/conversion" if prev == "hf" else {
                "gguf": "GGUF export/loader",
                "triton": "Triton fused kernel",
                "graph": "CUDA-graph decode",
                "cpp": "C++ runtime",
            }.get(name, "this stage")
            exact = prev != "hf" and name in {"gguf", "triton", "graph", "cpp"}  # match up to F16/F32 rounding
            # KL is the signal; top-1 flips at near-ties are rounding noise on short replies.
            if exact and (cmp["kl_mean"] > 1e-2 or cmp["top1_agree"] < 0.95):
                hints.append(
                    f"{prev}->{name}: KL={cmp['kl_mean']:.4f}, top1={cmp['top1_agree']:.3f} -> {stage} parity bug."
                )
            if _loops(m) and not _loops(summary[prev]["metrics"]):
                hints.append(f"{prev}->{name}: loops start at the {stage} step (KL={cmp['kl_mean']:.4f}).")
        prev = name
    return hints


def run_diagnosis(
    hf_model: str,
    *,
    checkpoint: Optional[str] = None,
    gguf: Optional[str] = None,
    backends: Optional[Sequence[str]] = None,
    prompts: Optional[Sequence[str]] = None,
    max_new_tokens: int = 64,
    repetition_penalty: Optional[float] = None,
    device: str = "auto",
    out_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the prompts through each backend (loaded one at a time) and return/save the report."""
    from transformers import AutoTokenizer

    from q1moe.calib_data import HELDOUT_EVAL_PROMPTS
    from q1moe.cli import _generation_kwargs

    if backends is None:
        from q1moe.device import resolve_device
        from q1moe.export.triton_runtime import triton_available

        fused = ["triton", "graph"] if gguf and triton_available(resolve_device(device)) else []
        backends = ["hf"] + (["converted"] if checkpoint else []) + (["gguf", *fused, "cpp"] if gguf else [])
    order = [b for b in BACKENDS if b in backends]
    for b in order:
        if b == "converted" and not checkpoint:
            raise ValueError("backend 'converted' needs --checkpoint")
        if b in ("gguf", "triton", "graph") and not gguf:
            raise ValueError(f"backend '{b}' needs --gguf")
        if b == "cpp" and not (gguf or checkpoint):
            raise ValueError("backend 'cpp' needs --gguf or --checkpoint")
    # Fail before loading any backend (the HF model alone takes minutes) when an input path is wrong.
    uses_ckpt = "converted" in order or ("cpp" in order and not gguf)
    if uses_ckpt and not (Path(checkpoint) / "q1moe_config.json").is_file():
        raise FileNotFoundError(f"--checkpoint {checkpoint}: no q1moe_config.json (use <run-all --out>/tuned)")
    if gguf and ({"gguf", "triton", "graph", "cpp"} & set(order)) and not Path(gguf).is_file():
        raise FileNotFoundError(f"--gguf {gguf}: file not found")

    tok = AutoTokenizer.from_pretrained(hf_model)
    texts = list(prompts or HELDOUT_EVAL_PROMPTS)
    prompt_ids = [
        tok(
            tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            if getattr(tok, "chat_template", None)
            else f"User: {p}\nAssistant:",
            return_tensors="pt",
        )["input_ids"]
        for p in texts
    ]
    chat_end = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else None

    report: Dict[str, Any] = {"hf_model": hf_model, "prompts": texts, "backends": {}}
    ref_new: List[List[int]] = []  # reference backend's continuations (the forced token path)
    lp_ref: List[torch.Tensor] = []
    lp_prev: List[torch.Tensor] = []
    prev_new: List[List[int]] = []

    for name in order:
        if verbose:
            print(f"[q1moe] diagnose: loading backend '{name}' ...", flush=True)
        model, dev = _load_backend(name, hf_model, checkpoint, gguf, device)
        gen_kwargs = _generation_kwargs(model, tok, max_new_tokens, 0.0, repetition_penalty)
        gen_cfg = getattr(model, "generation_config", None)
        eos_ids = list(gen_kwargs.get("eos_token_id") or [])
        decoding = {
            "eos_token_id": eos_ids,
            "eos_tokens": tok.convert_ids_to_tokens(eos_ids) if eos_ids else [],
            "pad_token_id": gen_kwargs.get("pad_token_id"),
            "repetition_penalty": gen_kwargs.get("repetition_penalty", getattr(gen_cfg, "repetition_penalty", None)),
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
        }
        records, new_all, lp_this = [], [], []
        gen_seconds = ttft_seconds = 0.0
        with torch.no_grad():
            # Warm-up (CUDA context, kernels, allocator) so the first timed prompt is not penalized.
            w = prompt_ids[0].to(dev)
            model.generate(input_ids=w, attention_mask=torch.ones_like(w), **{**gen_kwargs, "max_new_tokens": 4})
            for p_i, ids in enumerate(prompt_ids):
                ids_dev = ids.to(dev)
                timer = _FirstTokenTimer()
                _sync(dev)
                t0 = time.perf_counter()
                out = model.generate(
                    input_ids=ids_dev, attention_mask=torch.ones_like(ids_dev), streamer=timer, **gen_kwargs
                )
                _sync(dev)
                dt = time.perf_counter() - t0
                ttft = (timer.first_token_at - t0) if timer.first_token_at is not None else dt
                gen_seconds += dt
                ttft_seconds += ttft
                new_ids = out[0, ids.shape[1] :].tolist()
                new_all.append(new_ids)
                if name == order[0]:
                    ref_new.append(new_ids)
                # Score on the reference path: next-token distributions at every continuation position.
                forced = torch.cat([ids, torch.tensor([ref_new[p_i]], dtype=ids.dtype)], dim=1).to(dev)
                decoder = getattr(model, "_q1moe_graph_decoder", None)
                if decoder is not None:  # score through the static cache + graph replays it decodes with
                    lp_this.append(F.log_softmax(decoder.score(forced, ids.shape[1]).float().cpu(), dim=-1))
                else:
                    logits = model(input_ids=forced, use_cache=False).logits[0].float().cpu()
                    start = ids.shape[1] - 1
                    lp_this.append(F.log_softmax(logits[start : max(forced.shape[1] - 1, start + 1)], dim=-1))
                rec = {
                    "prompt": texts[p_i],
                    "generated_ids": new_ids,
                    "text": tok.decode(new_ids, skip_special_tokens=True),
                    **_stop_reason(new_ids, eos_ids, max_new_tokens),
                    **repetition_metrics([new_ids], eos_ids),
                    "gen_seconds": dt,
                    "ttft_seconds": ttft,
                    "tokens_per_sec": len(new_ids) / max(dt, 1e-9),
                }
                if name != order[0]:
                    rec["first_divergence_vs_reference"] = _first_divergence(ref_new[p_i], new_ids)
                    rec["first_divergence_vs_previous"] = _first_divergence(prev_new[p_i], new_ids)
                records.append(rec)

        n_new = sum(len(n) for n in new_all)
        entry: Dict[str, Any] = {
            "decoding": decoding,
            # Batch-1 greedy generate() wall time incl. prefill, warm-up excluded, GPU synchronized.
            "speed": {
                "device": str(dev),
                "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
                "generated_tokens": n_new,
                "gen_seconds": gen_seconds,
                "tokens_per_sec": n_new / max(gen_seconds, 1e-9),
                # Prefill + first token vs the steady per-token rate after it.
                "ttft_seconds_mean": ttft_seconds / max(len(prompt_ids), 1),
                "decode_tokens_per_sec": max(n_new - len(prompt_ids), 0) / max(gen_seconds - ttft_seconds, 1e-9),
            },
            "metrics": repetition_metrics(new_all, eos_ids),
            "stop_reasons": {r: sum(x["stop_reason"] == r for x in records) for r in ("eos", "max_new_tokens", "other")},
            "prompts": records,
        }
        if lp_ref:
            entry["vs_reference"] = _compare(torch.cat(lp_ref), torch.cat(lp_this))
            entry["vs_previous"] = _compare(torch.cat(lp_prev), torch.cat(lp_this))
        else:
            lp_ref = lp_this
        report["backends"][name] = entry
        lp_prev, prev_new = lp_this, new_all

        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    report["reference_backend"] = order[0]
    report["hints"] = _hints(report["backends"], order, chat_end)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        print(format_diagnosis(report), flush=True)
    return report


def format_diagnosis(report: Dict[str, Any]) -> str:
    lines = [
        (
            f"{'backend':<10} {'rep4':>6} {'span':>5} {'run':>4} {'eos%':>5} {'len':>5} "
            f"{'KL/prev':>9} {'top1/prev':>9} {'KL/ref':>9} {'div@ref':>8}  eos ids / rep. penalty"
        )
    ]

    def fmt(cmp: Optional[Dict[str, float]], key: str, spec: str) -> str:
        return format(cmp[key], spec) if cmp else "-"

    for name, e in report["backends"].items():
        m, prev, ref = e["metrics"], e.get("vs_previous"), e.get("vs_reference")
        divs = [p.get("first_divergence_vs_reference") for p in e["prompts"]]
        divs = [d for d in divs if d is not None]
        lines.append(
            f"{name:<10} {m['gen_repeat_4gram'] * 100:>5.1f}% {m['gen_max_repeat_span']:>5.0f} "
            f"{m['gen_max_token_run']:>4.0f} {m['gen_eos_rate'] * 100:>4.0f}% {m['gen_mean_len']:>5.1f} "
            f"{fmt(prev, 'kl_mean', '.2e'):>9} {fmt(prev, 'top1_agree', '.3f'):>9} "
            f"{fmt(ref, 'kl_mean', '.2e'):>9} {(str(min(divs)) if divs else '-'):>8}  "
            f"{e['decoding']['eos_tokens']} / {e['decoding']['repetition_penalty']}"
        )

    speeds = {name: e["speed"] for name, e in report["backends"].items() if "speed" in e}
    if speeds:
        ref_tps = next(iter(speeds.values()))["tokens_per_sec"]
        lines.append("speed (batch 1, greedy generate() incl. prefill, warm-up excluded):")
        lines.append(
            f"{'backend':<10} {'device':<8} {'dtype':<9} {'tokens':>7} {'seconds':>8} {'tok/s':>8} {'x ref':>6} "
            f"{'ttft s':>7} {'decode tok/s':>12}"
        )
        for name, s in speeds.items():
            lines.append(
                f"{name:<10} {s['device']:<8} {s['dtype']:<9} {s['generated_tokens']:>7} {s['gen_seconds']:>8.2f} "
                f"{s['tokens_per_sec']:>8.2f} {s['tokens_per_sec'] / max(ref_tps, 1e-9):>6.2f} "
                f"{s.get('ttft_seconds_mean', float('nan')):>7.2f} {s.get('decode_tokens_per_sec', float('nan')):>12.2f}"
            )
    lines += [f"[hint] {h}" for h in report["hints"]] or ["[hint] no parity or loop problem detected"]
    return "\n".join(lines)
