"""Command-line interface for Q1MoE with lazy imports for instant startup."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _build_calibration_batches(model_id: str, batch_size: int = 2, seq_len: int = 128, calib_jsonl: str | None = None):
    from q1moe.calib_data import build_chatml_calibration_batches, load_chat_jsonl

    extra = load_chat_jsonl(calib_jsonl) if calib_jsonl else None
    if extra:
        print(f"[q1moe] Calibration: built-in set + {len(extra)} conversations from {calib_jsonl}", flush=True)
    return build_chatml_calibration_batches(model_id, batch_size=batch_size, seq_len=seq_len, extra_conversations=extra)


def _generation_kwargs(model, tok, max_new_tokens: int, temperature: float, repetition_penalty: float | None = None) -> dict:
    """Stop on every end-of-turn id and decode greedily unless a temperature is given."""
    gen_cfg = getattr(model, "generation_config", None)
    eos = getattr(gen_cfg, "eos_token_id", None)
    eos_ids = list(eos) if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
    if tok.eos_token_id is not None and tok.eos_token_id not in eos_ids:
        eos_ids.append(tok.eos_token_id)  # chat tokenizers use the end-of-turn token (<|im_end|>)
    kwargs: dict = {"max_new_tokens": max_new_tokens}
    if eos_ids:
        kwargs["eos_token_id"] = eos_ids
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else None)
    if pad_id is not None:
        kwargs["pad_token_id"] = pad_id
    if repetition_penalty is not None:
        kwargs["repetition_penalty"] = repetition_penalty
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature)
    else:
        # Clear the base model's sampling defaults so greedy decoding does not warn.
        kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    return kwargs


def _gen_eval_tokenizer(model_id: str, max_new_tokens: int):
    """Tokenizer for Auto-Feedback's held-out generation check, or None when it is disabled."""
    if max_new_tokens <= 0:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def _run_unseen_sanity_check(model_id: str, model, device, max_new_tokens: int = 80) -> str:
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    msgs = [{"role": "user", "content": "Give me 3 concise bullet points explaining how photosynthesis works."}]
    if getattr(tok, "chat_template", None):
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt = "User: Give me 3 concise bullet points explaining how photosynthesis works.\nAssistant:"
    inputs = tok(prompt, return_tensors="pt").to(device)
    model.eval()
    with torch.no_grad():
        out = model.generate(**inputs, **_generation_kwargs(model, tok, max_new_tokens, temperature=0.0))
    return tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def _cmd_inspect(args: argparse.Namespace) -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM
    from q1moe.models.inspector import inspect_moe_model

    if args.synthetic:
        cfg = Qwen2MoeConfig(
            vocab_size=512,
            hidden_size=256,
            intermediate_size=512,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=8,
            num_experts_per_tok=2,
        )
        model = Qwen2MoeForCausalLM(cfg)
    else:
        hf_cfg = AutoConfig.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_config(hf_cfg)

    specs = inspect_moe_model(model)
    payload = [
        {
            "layer_idx": s.layer_idx,
            "moe_attr": s.moe_attr_name,
            "num_experts": s.num_experts,
            "top_k": s.top_k,
            "hidden_size": s.hidden_size,
            "moe_intermediate_size": s.moe_intermediate_size,
            "is_fused_3d_experts": s.is_fused_3d_experts,
            "has_shared_expert": s.shared_expert_attr is not None,
        }
        for s in specs
    ]
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    # Fail before loading anything: these flags are only read on the streaming teacher-cache path.
    if args.save_teacher_cache and not args.streaming:
        print("[q1moe] error: --save-teacher-cache requires --streaming.", file=sys.stderr)
        return 2
    if args.calib_jsonl and not args.save_teacher_cache:
        print(
            "[q1moe] error: --calib-jsonl only feeds the teacher cache; add --streaming --save-teacher-cache.",
            file=sys.stderr,
        )
        return 2

    import torch
    from q1moe.config import Q1MoEConfig
    from q1moe.models.converter import (
        convert_moe_model,
        format_compression_summary,
        save_converted_q1moe_checkpoint,
        stream_convert_hf_checkpoint,
    )

    cfg = Q1MoEConfig.load(args.config) if args.config else Q1MoEConfig()
    cfg.base_model_id = args.model
    if args.streaming:
        if args.save_teacher_cache:
            calib_batches, calib_masks = _build_calibration_batches(
                args.model,
                batch_size=cfg.retro_train.batch_size,
                seq_len=cfg.retro_train.seq_len,
                calib_jsonl=args.calib_jsonl,
            )
            _model, report, cache = stream_convert_hf_checkpoint(
                args.model,
                args.out,
                cfg,
                device=args.device,
                calibration_batches=calib_batches,
                calibration_masks=calib_masks,
                return_teacher_cache=True,
                evict_shards=not args.keep_shards,
            )
            cache.save(args.save_teacher_cache)
            report["teacher_cache_path"] = args.save_teacher_cache
            report["teacher_baseline_ppl"] = cache.baseline_ppl
        else:
            _model, report = stream_convert_hf_checkpoint(
                args.model,
                args.out,
                cfg,
                device=args.device,
                evict_shards=not args.keep_shards,
            )
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16)
        model, report = convert_moe_model(model, cfg)
        save_converted_q1moe_checkpoint(model, cfg, args.out)
    print(format_compression_summary(report), flush=True)
    print(json.dumps(report, indent=2))
    return 0


def _enable_gradient_checkpointing(model, cfg) -> None:
    """Match run-all: checkpointing on GPU/CPU (else full-model QAT OOMs), off on XLA."""
    from q1moe.device import is_xla_device

    cfg.retro_train.gradient_checkpointing = not is_xla_device(next(model.parameters()).device)


def _cmd_retro_train(args: argparse.Namespace) -> int:
    from q1moe.models.converter import (
        load_converted_q1moe_checkpoint,
        save_converted_q1moe_checkpoint,
    )
    from q1moe.pipelines.retro_trainer import RetroTrainer
    from q1moe.pipelines.teacher_cache import TeacherDistillationCache
    from q1moe.pipelines.training_checkpoint import check_checkpoint_path

    path = check_checkpoint_path(Path(args.out) / "retro_train_state.pt", args.resume_training)
    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device=args.device)
    _enable_gradient_checkpointing(model, cfg)
    cache = TeacherDistillationCache.load(args.cache)
    trainer = RetroTrainer(model, cfg)
    metrics = trainer.train(
        cache,
        steps=args.steps,
        checkpoint_path=path,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume_training,
    )
    save_converted_q1moe_checkpoint(model, cfg, args.out)
    print(json.dumps(metrics.__dict__, indent=2, default=str))
    return 0


def _cmd_auto_feedback(args: argparse.Namespace) -> int:
    from q1moe.models.converter import (
        load_converted_q1moe_checkpoint,
        save_converted_q1moe_checkpoint,
    )
    from q1moe.pipelines.auto_feedback import AutoFeedbackPipeline
    from q1moe.pipelines.teacher_cache import TeacherDistillationCache
    from q1moe.pipelines.training_checkpoint import check_checkpoint_path

    out_dir = Path(args.out)
    path = check_checkpoint_path(out_dir / "auto_feedback_state.pt", args.resume_training)
    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device=args.device)
    _enable_gradient_checkpointing(model, cfg)
    cache = TeacherDistillationCache.load(args.cache)
    cfg.auto_feedback.gen_eval_max_new_tokens = args.gen_eval_tokens
    af = AutoFeedbackPipeline(model, cfg, tokenizer=_gen_eval_tokenizer(cfg.base_model_id, args.gen_eval_tokens))
    if args.cycles is not None:
        cfg.auto_feedback.max_cycles = args.cycles
    report = af.run(cache, steps_per_cycle=args.steps_per_cycle, checkpoint_path=path, resume=args.resume_training)
    save_converted_q1moe_checkpoint(model, cfg, out_dir)
    report.save_json(out_dir / "auto_feedback_report.json")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_export_prism(args: argparse.Namespace) -> int:
    from q1moe.export.prism_export import export_prism_hf, prism_quantize_args
    from q1moe.models.converter import load_converted_q1moe_checkpoint

    import json
    import shlex

    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device="cpu")
    out = export_prism_hf(model, cfg, args.out, tokenizer_source=args.hf_model)
    quant = " ".join(shlex.quote(a) for a in prism_quantize_args(model))
    print(f"[q1moe] Wrote {out}. With PrismML llama.cpp (github.com/PrismML-Eng/llama.cpp):", flush=True)
    print(f"  python convert_hf_to_gguf.py {out} --outtype f16 --outfile model-f16.gguf")
    print(f"  llama-quantize {quant} model-f16.gguf model-ptq1_0.gguf PTQ1_0")
    if getattr(model.config, "model_type", "") == "qwen2_moe":
        print("  (qwen2moe needs cpp/prism_qwen2moe_hadamard.patch applied to that llama.cpp first)")
    if "q1moe" in json.loads((out / "config.json").read_text(encoding="utf-8")):
        print("  (MoE++/TC-MoE/gating-residual router: also apply cpp/prism_q1moe_moepp.patch; ODP is not applied there)")
    return 0


def _cmd_export_gguf(args: argparse.Namespace) -> int:
    from q1moe.export.gguf_writer import export_q1moe_to_gguf
    from q1moe.models.converter import (
        compression_pct_ratio,
        format_compression_summary,
        load_converted_q1moe_checkpoint,
        model_storage_stats,
    )

    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device="cpu")
    stats = model_storage_stats(model)
    out_file = export_q1moe_to_gguf(model, cfg, args.out, mode=args.mode)
    gguf_bytes = out_file.stat().st_size
    gguf_gb = gguf_bytes / (1024**3)
    orig_gb = float(stats.get("estimated_fp16_gb", 0.0))
    gguf_comp_pct, gguf_comp_ratio = compression_pct_ratio(orig_gb, gguf_gb)
    print(format_compression_summary(stats, gguf_bytes=gguf_bytes), flush=True)
    print(
        json.dumps(
            {
                "gguf_path": str(out_file),
                "bytes": gguf_bytes,
                "gguf_size_gb": gguf_gb,
                "original_fp16_gb": orig_gb,
                "gguf_compression_pct": gguf_comp_pct,
                "gguf_compression_ratio": gguf_comp_ratio,
                "routed_experts_compression_pct": stats.get("routed_experts_compression_pct", 0.0),
                "routed_experts_compression_ratio": stats.get("routed_experts_compression_ratio", 1.0),
                "mode": args.mode,
            },
            indent=2,
        )
    )
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    from q1moe.config import Q1MoEConfig
    from q1moe.device import is_xla_device, resolve_device
    from q1moe.export.gguf_writer import export_q1moe_to_gguf
    from q1moe.models.converter import (
        compression_pct_ratio,
        format_compression_summary,
        model_storage_stats,
        load_converted_q1moe_checkpoint,
        save_converted_q1moe_checkpoint,
        stream_convert_hf_checkpoint,
    )
    from q1moe.pipelines.auto_feedback import AutoFeedbackPipeline
    from q1moe.pipelines.teacher_cache import TeacherDistillationCache

    cfg = Q1MoEConfig.load(args.config) if args.config else Q1MoEConfig()
    cfg.base_model_id = args.model
    target_dev = resolve_device(args.device)
    xla_mode = is_xla_device(target_dev)
    cfg.retro_train.gradient_checkpointing = not xla_mode
    cfg.retro_train.steps_per_cycle = args.steps_per_cycle
    cfg.auto_feedback.max_cycles = args.cycles
    print(f"[q1moe] Using device: {target_dev}", flush=True)

    out_dir = Path(args.out)
    init_dir = out_dir / "init"
    tuned_dir = out_dir / "tuned"
    cache_path = out_dir / "teacher_cache.pt"

    if (not args.force_reconvert) and (init_dir / "q1moe_model.pt").exists() and cache_path.exists():
        print(f"[q1moe] Stage 1/3: Resuming from existing checkpoint {init_dir} and {cache_path}...", flush=True)
        if args.calib_jsonl:
            print(
                f"[q1moe] warning: --calib-jsonl ignored; reusing {cache_path}. "
                "Pass --force-reconvert to rebuild the teacher cache with it.",
                file=sys.stderr,
                flush=True,
            )
        model, loaded_cfg = load_converted_q1moe_checkpoint(init_dir, device="cpu")
        if args.config:
            # Reuse the converted weights and teacher logits, but honor new training settings.
            if (
                cfg.base_model_id != loaded_cfg.base_model_id
                or cfg.ternary != loaded_cfg.ternary
                or cfg.moe_pp != loaded_cfg.moe_pp
                or cfg.tc_moe != loaded_cfg.tc_moe
                or cfg.mc_moe.enabled != loaded_cfg.mc_moe.enabled
                or cfg.mc_moe.target_avg_bits != loaded_cfg.mc_moe.target_avg_bits
                or cfg.mc_moe.odp_threshold != loaded_cfg.mc_moe.odp_threshold
                or cfg.retro_train.seq_len != loaded_cfg.retro_train.seq_len
                or (
                    cfg.ternary.calibrate_experts
                    and cfg.auto_feedback.validation_samples != loaded_cfg.auto_feedback.validation_samples
                )
            ):
                raise ValueError("Conversion settings changed. Use a new --out directory or --force-reconvert.")
            loaded_cfg.retro_train = cfg.retro_train
            loaded_cfg.auto_feedback = cfg.auto_feedback
        cfg = loaded_cfg
        cfg.retro_train.gradient_checkpointing = not xla_mode
        cfg.retro_train.steps_per_cycle = args.steps_per_cycle
        cfg.auto_feedback.max_cycles = args.cycles
        cache = TeacherDistillationCache.load(cache_path)
        conv_report = {"resumed_from": str(init_dir), **model_storage_stats(model)}
    else:
        calib_batches, calib_masks = _build_calibration_batches(
            args.model,
            batch_size=cfg.retro_train.batch_size,
            seq_len=cfg.retro_train.seq_len,
            calib_jsonl=args.calib_jsonl,
        )
        print(f"[q1moe] Stage 1/3: Streaming conversion + teacher cache ({args.model})...", flush=True)
        model, conv_report, cache = stream_convert_hf_checkpoint(
            args.model,
            init_dir,
            cfg,
            device=target_dev,
            calibration_batches=calib_batches,
            calibration_masks=calib_masks,
            return_teacher_cache=True,
            evict_shards=not args.keep_shards,
        )
        cache.save(cache_path)

    print("[q1moe] Stage 2/3: Running Auto-Feedback + Retro-Training...", flush=True)
    rt = cfg.retro_train
    print(
        f"[q1moe] {cache.num_sequences} calibration chats | CE weight={rt.ce_weight:g}, "
        f"final EOS multiplier={rt.final_eos_weight:g} | "
        f"KD weight={rt.kd_weight:g}, T={rt.kd_temperature:g} | "
        f"KD includes vocabulary tail={cache.topk_mass is not None and rt.kd_temperature == 1.0}",
        flush=True,
    )
    model = model.to(target_dev)
    cfg.auto_feedback.gen_eval_max_new_tokens = args.gen_eval_tokens
    af = AutoFeedbackPipeline(model, cfg, tokenizer=_gen_eval_tokenizer(args.model, args.gen_eval_tokens))
    if args.training_seed is not None:
        import torch

        # Conversion and checkpoint loading consume different amounts of random state.
        torch.manual_seed(args.training_seed)
        print(f"[q1moe] Training seed={args.training_seed}", flush=True)
    af_report = af.run(cache=cache, steps_per_cycle=args.steps_per_cycle)
    af_report.save_json(tuned_dir / "auto_feedback_report.json")
    save_converted_q1moe_checkpoint(model, cfg, tuned_dir)

    if xla_mode:
        # Avoid per-token dynamic-length XLA recompilations during autoregressive generation
        model_gen = model.to("cpu")
        sanity_text = _run_unseen_sanity_check(args.model, model_gen, "cpu", max_new_tokens=48)
        model_cpu = model_gen
    else:
        sanity_text = _run_unseen_sanity_check(args.model, model, target_dev)
        model_cpu = model.to("cpu")
    print(f"[q1moe] Unseen Sanity Output:\n{sanity_text}", flush=True)

    print(f"[q1moe] Stage 3/3: Exporting GGUF ({args.mode}) -> {args.gguf}...", flush=True)
    gguf_path = export_q1moe_to_gguf(model_cpu, cfg, args.gguf, mode=args.mode)
    gguf_bytes = gguf_path.stat().st_size
    gguf_gb = gguf_bytes / (1024**3)
    orig_gb = float(conv_report.get("estimated_fp16_gb", 0.0))
    gguf_comp_pct, gguf_comp_ratio = compression_pct_ratio(orig_gb, gguf_gb)
    print(format_compression_summary(conv_report, gguf_bytes=gguf_bytes), flush=True)

    summary = {
        "device": str(target_dev),
        "conversion": conv_report,
        "compression": {
            "original_fp16_gb": orig_gb,
            "q1moe_storage_gb": conv_report.get("q1moe_storage_gb", 0.0),
            "total_compression_pct": conv_report.get("total_compression_pct", 0.0),
            "total_compression_ratio": conv_report.get("total_compression_ratio", 1.0),
            "routed_experts_fp16_gb": conv_report.get("routed_experts_fp16_gb", 0.0),
            "routed_experts_compressed_gb": conv_report.get("routed_experts_compressed_gb", 0.0),
            "routed_experts_compression_pct": conv_report.get("routed_experts_compression_pct", 0.0),
            "routed_experts_compression_ratio": conv_report.get("routed_experts_compression_ratio", 1.0),
            "routed_experts_bpw": conv_report.get("routed_experts_bpw", 16.0),
            "all_experts_compression_pct": conv_report.get("all_experts_compression_pct", 0.0),
            "all_experts_compression_ratio": conv_report.get("all_experts_compression_ratio", 1.0),
            "gguf_size_gb": gguf_gb,
            "gguf_compression_pct": gguf_comp_pct,
            "gguf_compression_ratio": gguf_comp_ratio,
        },
        "auto_feedback": af_report.to_dict(),
        "unseen_sanity_output": sanity_text,
        "gguf_path": str(gguf_path),
        "gguf_size_gb": gguf_gb,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _load_gguf_for_inference(args: argparse.Namespace):
    import torch
    from transformers import AutoTokenizer

    from q1moe.device import resolve_device
    from q1moe.export.gguf_loader import load_q1moe_gguf

    cpp = getattr(args, "cpp", False)
    dev = resolve_device("cpu" if cpp and args.device == "auto" else args.device)
    if cpp and dev.type != "cpu":
        raise ValueError("--cpp requires --device cpu or auto.")
    print(f"[q1moe] Loading {args.gguf} on {dev} ...", flush=True)
    model, cfg = load_q1moe_gguf(
        args.gguf, device=dev, hf_config=args.hf_model, dtype=torch.float32 if cpp else None, cpp=cpp
    )
    if cpp:
        from q1moe.export.ctypes_bridge import install_cpp_moe_runtime

        print(f"[q1moe] C++ CPU kernels on {install_cpp_moe_runtime(model)} MoE layer(s)", flush=True)
    elif not getattr(args, "no_fused", False):
        from q1moe.export.triton_runtime import install_triton_moe_runtime, triton_available

        if triton_available(dev):
            n = install_triton_moe_runtime(model)
            print(f"[q1moe] Fused Triton MoE kernels on {n} layer(s) (--no-fused to disable)", flush=True)
            if n and not getattr(args, "no_cuda_graph", False):
                from q1moe.export.graph_decode import install_cuda_graph_generate

                if install_cuda_graph_generate(model) is not None:
                    print("[q1moe] Static KV cache + CUDA-graph decode (--no-cuda-graph to disable)", flush=True)
    tok = AutoTokenizer.from_pretrained(args.hf_model or cfg.base_model_id)
    return model, tok, dev


def _chat_generate(
    model, tok, dev, messages, max_new_tokens, temperature, streamer=None, repetition_penalty=None
) -> str:
    import torch

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(dev)
    gen_kwargs = _generation_kwargs(model, tok, max_new_tokens, temperature, repetition_penalty)
    if streamer is not None:
        gen_kwargs["streamer"] = streamer
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def _cmd_chat(args: argparse.Namespace) -> int:
    from transformers import TextStreamer

    model, tok, dev = _load_gguf_for_inference(args)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    if args.prompt:
        messages.append({"role": "user", "content": args.prompt})
        _chat_generate(
            model, tok, dev, messages, args.max_new_tokens, args.temperature, streamer, args.repetition_penalty
        )
        print()
        return 0

    print("[q1moe] Chat ready. Type your message (empty line or Ctrl-D to quit).", flush=True)
    while True:
        try:
            user = input("\nyou> ").strip()
        except EOFError:
            break
        if not user:
            break
        messages.append({"role": "user", "content": user})
        print("q1moe> ", end="", flush=True)
        reply = _chat_generate(
            model, tok, dev, messages, args.max_new_tokens, args.temperature, streamer, args.repetition_penalty
        )
        messages.append({"role": "assistant", "content": reply})
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Lock

    model, tok, dev = _load_gguf_for_inference(args)
    lock = Lock()
    model_name = Path(args.gguf).stem

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            with lock:
                text = _chat_generate(
                    model,
                    tok,
                    dev,
                    req.get("messages", []),
                    int(req.get("max_tokens", args.max_new_tokens)),
                    float(req.get("temperature", 0.0)),
                    repetition_penalty=args.repetition_penalty,
                )
            self._send(
                200,
                {
                    "id": f"chatcmpl-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
                    ],
                },
            )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[q1moe] OpenAI-compatible server on http://{args.host}:{args.port}/v1/chat/completions", flush=True)
    server.serve_forever()
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    from q1moe.pipelines.diagnose import run_diagnosis

    prompts = None
    if args.prompts_file:
        prompts = [ln.strip() for ln in Path(args.prompts_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    run_diagnosis(
        args.hf_model,
        checkpoint=args.checkpoint,
        gguf=args.gguf,
        backends=args.backends.split(",") if args.backends else None,
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        device=args.device,
        out_path=args.out,
    )
    return 0


def _cmd_bench(_args: argparse.Namespace) -> int:
    from q1moe.export.ctypes_bridge import ensure_cpp_built

    lib_path = ensure_cpp_built()
    bench_bin = lib_path.parent / "q1moe_bench"
    if not bench_bin.exists():
        raise FileNotFoundError(f"Benchmark binary missing: {bench_bin}")
    res = subprocess.run([str(bench_bin)], check=False)
    return int(res.returncode)


GEN_EVAL_HELP = (
    "Greedy tokens per held-out prompt for the per-cycle loop check (distinct-1/2, 4-gram repeat, max "
    "token run / repeated span, EOS rate); looping or regressing cycles fail the SLA. 0 disables; skipped on TPU"
)

CALIB_JSONL_HELP = (
    'Extra calibration/distillation chats, one {"messages": [{"role": ..., "content": ...}]} per line '
    "(added to the 32 built-in chats; set retro_train.seq_len via --config for long chats)"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="q1moe", description="Q1MoE CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect MoE layers on a model")
    p_insp.add_argument("--model", default="Qwen/Qwen1.5-MoE-A2.7B-Chat")
    p_insp.add_argument("--synthetic", action="store_true")
    p_insp.set_defaults(func=_cmd_inspect)

    p_conv = sub.add_parser("convert", help="Convert HF MoE model to Q1MoE")
    p_conv.add_argument("--model", required=True)
    p_conv.add_argument("--out", required=True)
    p_conv.add_argument("--config", default=None)
    p_conv.add_argument("--streaming", action="store_true")
    p_conv.add_argument("--device", default="auto", help="auto, cuda, tpu, xla, or cpu")
    p_conv.add_argument("--save-teacher-cache", default=None)
    p_conv.add_argument("--calib-jsonl", default=None, help=CALIB_JSONL_HELP)
    p_conv.add_argument("--keep-shards", action="store_true")
    p_conv.set_defaults(func=_cmd_convert)

    p_rt = sub.add_parser("retro-train", help="Run QAT retro-training on a converted checkpoint")
    p_rt.add_argument("--checkpoint", required=True)
    p_rt.add_argument("--cache", required=True)
    p_rt.add_argument("--out", required=True)
    p_rt.add_argument("--steps", type=int, default=50, help="Total steps for a new run")
    p_rt.add_argument("--checkpoint-every", type=int, default=50, help="Save training state every N steps (default: 50)")
    p_rt.add_argument("--resume-training", action="store_true", help="Resume from --out/retro_train_state.pt")
    p_rt.add_argument("--device", default="auto", help="auto, cuda, tpu, xla, or cpu")
    p_rt.set_defaults(func=_cmd_retro_train)

    p_af = sub.add_parser("auto-feedback", help="Run closed-loop Auto-Feedback optimization")
    p_af.add_argument("--checkpoint", required=True)
    p_af.add_argument("--cache", required=True)
    p_af.add_argument("--out", required=True)
    p_af.add_argument("--cycles", type=int, default=None, help="Maximum training cycles for a new run")
    p_af.add_argument("--steps-per-cycle", type=int, default=None)
    p_af.add_argument("--resume-training", action="store_true", help="Resume from --out/auto_feedback_state.pt")
    p_af.add_argument("--device", default="auto", help="auto, cuda, tpu, xla, or cpu")
    p_af.add_argument("--gen-eval-tokens", type=int, default=64, help=GEN_EVAL_HELP)
    p_af.set_defaults(func=_cmd_auto_feedback)

    p_gguf = sub.add_parser("export-gguf", help="Export converted checkpoint to GGUF v3")
    p_gguf.add_argument("--checkpoint", required=True)
    p_gguf.add_argument("--out", required=True)
    p_gguf.add_argument("--mode", choices=["q1moe_native", "stock_compat"], default="q1moe_native")
    p_gguf.set_defaults(func=_cmd_export_gguf)

    p_prism = sub.add_parser(
        "export-prism", help="Export an HF checkpoint for PrismML llama.cpp (PTQ1_0 + prism.hadamard)"
    )
    p_prism.add_argument("--checkpoint", required=True)
    p_prism.add_argument("--out", required=True, help="output directory")
    p_prism.add_argument("--hf-model", default=None, help="tokenizer source (default: the checkpoint's base model)")
    p_prism.set_defaults(func=_cmd_export_prism)

    p_all = sub.add_parser("run-all", help="Stream-convert, auto-feedback retro-train, and export GGUF")
    p_all.add_argument("--model", default="Qwen/Qwen1.5-MoE-A2.7B-Chat")
    p_all.add_argument("--out", default="checkpoints/run_all")
    p_all.add_argument("--gguf", default="checkpoints/qwen15-moe-q1moe.gguf")
    p_all.add_argument("--config", default=None)
    p_all.add_argument("--device", default="auto", help="auto, cuda, tpu, xla, or cpu")
    p_all.add_argument("--cycles", type=int, default=3)
    p_all.add_argument("--steps-per-cycle", type=int, default=25)
    p_all.add_argument("--training-seed", type=int, help="Seed PyTorch immediately before Auto-Feedback")
    p_all.add_argument("--mode", choices=["q1moe_native", "stock_compat"], default="q1moe_native")
    p_all.add_argument("--calib-jsonl", default=None, help=CALIB_JSONL_HELP)
    p_all.add_argument("--gen-eval-tokens", type=int, default=64, help=GEN_EVAL_HELP)
    p_all.add_argument("--keep-shards", action="store_true")
    p_all.add_argument("--force-reconvert", action="store_true")
    p_all.set_defaults(func=_cmd_run_all)

    p_diag = sub.add_parser(
        "diagnose",
        help="Same prompts through base HF / converted / GGUF / C++ backends: loops, stop reasons, parity",
    )
    p_diag.add_argument("--hf-model", required=True, help="Base model id or dir (tokenizer, config, 'hf' backend)")
    p_diag.add_argument("--checkpoint", default=None, help="Converted checkpoint dir ('converted' backend)")
    p_diag.add_argument("--gguf", default=None, help="q1moe_native GGUF ('gguf' and 'cpp' backends)")
    p_diag.add_argument(
        "--backends",
        default=None,
        help="Comma list from hf,converted,gguf,triton,graph,cpp (default: all with inputs given; triton/graph on CUDA)",
    )
    p_diag.add_argument("--prompts-file", default=None, help="One user prompt per line (default: held-out set)")
    p_diag.add_argument("--max-new-tokens", type=int, default=64)
    p_diag.add_argument("--repetition-penalty", type=float, default=None, help="Override for every backend")
    p_diag.add_argument("--device", default="auto", help="auto, cuda, or cpu (the cpp backend always runs on CPU)")
    p_diag.add_argument("--out", default="diagnose_report.json")
    p_diag.set_defaults(func=_cmd_diagnose)

    p_bench = sub.add_parser("bench", help="Run C++ TQ1_G128 + MoE++ Zero-Compute benchmark")
    p_bench.add_argument("--cpp", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)

    for name, fn, helptxt in (
        ("chat", _cmd_chat, "Chat with a q1moe_native GGUF directly (no llama.cpp build needed)"),
        ("serve", _cmd_serve, "Serve a q1moe_native GGUF as an OpenAI-compatible HTTP API"),
    ):
        p = sub.add_parser(name, help=helptxt)
        p.add_argument("--gguf", required=True, help="Path to the q1moe_native .gguf")
        p.add_argument("--cpp", action="store_true", help="Use the C++ CPU MoE runtime (requires CMake and C++17)")
        p.add_argument("--device", default="auto", help="auto, cuda, or cpu")
        p.add_argument("--hf-model", default=None, help="Config/tokenizer source (default: base model id in the GGUF)")
        p.add_argument("--max-new-tokens", type=int, default=256)
        p.add_argument(
            "--repetition-penalty",
            type=float,
            default=None,
            help="Override the base model's repetition penalty (Qwen1.5 chat: 1.05); raise to ~1.1 if replies loop",
        )
        p.add_argument(
            "--no-fused",
            action="store_true",
            help="CUDA: use the eager PyTorch expert path instead of the fused Triton TQ1 kernels",
        )
        p.add_argument(
            "--no-cuda-graph",
            action="store_true",
            help="CUDA: decode with HF generate() instead of the static-cache CUDA-graph decoder",
        )
        if name == "chat":
            p.add_argument("--prompt", default=None, help="One-shot prompt (omit for interactive chat)")
            p.add_argument("--system", default=None)
            p.add_argument("--temperature", type=float, default=0.0)
        else:
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8000)
        p.set_defaults(func=fn)

    return parser


def main() -> int:
    try:
        parser = build_parser()
        args = parser.parse_args()
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n[q1moe] Interrupted by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
