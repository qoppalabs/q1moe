"""Command-line interface for Q1MoE with lazy imports for instant startup."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _build_calibration_batches(model_id: str, batch_size: int = 2, seq_len: int = 128):
    from q1moe.calib_data import build_chatml_calibration_batches

    return build_chatml_calibration_batches(model_id, batch_size=batch_size, seq_len=seq_len)


def _run_unseen_sanity_check(model_id: str, model, device: str) -> str:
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
        out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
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
    import torch
    from q1moe.config import Q1MoEConfig
    from q1moe.models.converter import (
        convert_moe_model,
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
    print(json.dumps(report, indent=2))
    return 0


def _cmd_retro_train(args: argparse.Namespace) -> int:
    from q1moe.models.converter import load_converted_q1moe_checkpoint, save_converted_q1moe_checkpoint
    from q1moe.pipelines.retro_trainer import RetroTrainer
    from q1moe.pipelines.teacher_cache import TeacherDistillationCache

    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device=args.device)
    cache = TeacherDistillationCache.load(args.cache)
    trainer = RetroTrainer(model, cfg)
    metrics = trainer.train(cache=cache, steps=args.steps)
    save_converted_q1moe_checkpoint(model, cfg, args.out)
    print(json.dumps(metrics.__dict__, indent=2, default=str))
    return 0


def _cmd_auto_feedback(args: argparse.Namespace) -> int:
    from q1moe.models.converter import load_converted_q1moe_checkpoint, save_converted_q1moe_checkpoint
    from q1moe.pipelines.auto_feedback import AutoFeedbackPipeline
    from q1moe.pipelines.teacher_cache import TeacherDistillationCache

    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device=args.device)
    cache = TeacherDistillationCache.load(args.cache)
    af = AutoFeedbackPipeline(model, cfg)
    if args.cycles is not None:
        cfg.auto_feedback.max_cycles = args.cycles
    report = af.run(cache=cache, steps_per_cycle=args.steps_per_cycle)
    out_dir = Path(args.out)
    save_converted_q1moe_checkpoint(model, cfg, out_dir)
    report.save_json(out_dir / "auto_feedback_report.json")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_export_gguf(args: argparse.Namespace) -> int:
    from q1moe.export.gguf_writer import export_q1moe_to_gguf
    from q1moe.models.converter import load_converted_q1moe_checkpoint

    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device="cpu")
    out_file = export_q1moe_to_gguf(model, cfg, args.out, mode=args.mode)
    print(json.dumps({"gguf_path": str(out_file), "bytes": out_file.stat().st_size, "mode": args.mode}, indent=2))
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    from q1moe.config import Q1MoEConfig
    from q1moe.export.gguf_writer import export_q1moe_to_gguf
    from q1moe.models.converter import (
        _model_storage_stats,
        load_converted_q1moe_checkpoint,
        save_converted_q1moe_checkpoint,
        stream_convert_hf_checkpoint,
    )
    from q1moe.pipelines.auto_feedback import AutoFeedbackPipeline
    from q1moe.pipelines.teacher_cache import TeacherDistillationCache

    cfg = Q1MoEConfig.load(args.config) if args.config else Q1MoEConfig()
    cfg.base_model_id = args.model
    cfg.retro_train.gradient_checkpointing = True
    cfg.retro_train.steps_per_cycle = args.steps_per_cycle
    cfg.auto_feedback.max_cycles = args.cycles

    out_dir = Path(args.out)
    init_dir = out_dir / "init"
    tuned_dir = out_dir / "tuned"
    cache_path = out_dir / "teacher_cache.pt"

    if (not args.force_reconvert) and (init_dir / "q1moe_model.pt").exists() and cache_path.exists():
        print(f"[q1moe] Stage 1/3: Resuming from existing checkpoint {init_dir} and {cache_path}...", flush=True)
        model, loaded_cfg = load_converted_q1moe_checkpoint(init_dir, device="cpu")
        cfg = loaded_cfg
        cfg.retro_train.gradient_checkpointing = True
        cfg.retro_train.steps_per_cycle = args.steps_per_cycle
        cfg.auto_feedback.max_cycles = args.cycles
        cache = TeacherDistillationCache.load(cache_path)
        conv_report = {"resumed_from": str(init_dir), **_model_storage_stats(model)}
    else:
        calib_batches, calib_masks = _build_calibration_batches(
            args.model,
            batch_size=cfg.retro_train.batch_size,
            seq_len=cfg.retro_train.seq_len,
        )
        print(f"[q1moe] Stage 1/3: Streaming conversion + teacher cache ({args.model})...", flush=True)
        model, conv_report, cache = stream_convert_hf_checkpoint(
            args.model,
            init_dir,
            cfg,
            device=args.device,
            calibration_batches=calib_batches,
            calibration_masks=calib_masks,
            return_teacher_cache=True,
            evict_shards=not args.keep_shards,
        )
        cache.save(cache_path)

    print("[q1moe] Stage 2/3: Running Auto-Feedback + Retro-Training...", flush=True)
    model = model.to(args.device)
    af = AutoFeedbackPipeline(model, cfg)
    af_report = af.run(cache=cache, steps_per_cycle=args.steps_per_cycle)
    af_report.save_json(tuned_dir / "auto_feedback_report.json")
    save_converted_q1moe_checkpoint(model, cfg, tuned_dir)

    sanity_text = _run_unseen_sanity_check(args.model, model, args.device)
    print(f"[q1moe] Unseen Sanity Output:\n{sanity_text}", flush=True)

    print(f"[q1moe] Stage 3/3: Exporting GGUF ({args.mode}) -> {args.gguf}...", flush=True)
    gguf_path = export_q1moe_to_gguf(model.to("cpu"), cfg, args.gguf, mode=args.mode)

    summary = {
        "conversion": conv_report,
        "auto_feedback": af_report.to_dict(),
        "unseen_sanity_output": sanity_text,
        "gguf_path": str(gguf_path),
        "gguf_size_gb": gguf_path.stat().st_size / (1024**3),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_bench(_args: argparse.Namespace) -> int:
    from q1moe.export.ctypes_bridge import ensure_cpp_built

    lib_path = ensure_cpp_built()
    bench_bin = lib_path.parent / "q1moe_bench"
    if not bench_bin.exists():
        raise FileNotFoundError(f"Benchmark binary missing: {bench_bin}")
    res = subprocess.run([str(bench_bin)], check=False)
    return int(res.returncode)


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
    p_conv.add_argument("--device", default="cpu")
    p_conv.add_argument("--save-teacher-cache", default=None)
    p_conv.add_argument("--keep-shards", action="store_true")
    p_conv.set_defaults(func=_cmd_convert)

    p_rt = sub.add_parser("retro-train", help="Run QAT retro-training on a converted checkpoint")
    p_rt.add_argument("--checkpoint", required=True)
    p_rt.add_argument("--cache", required=True)
    p_rt.add_argument("--out", required=True)
    p_rt.add_argument("--steps", type=int, default=50)
    p_rt.add_argument("--device", default="cpu")
    p_rt.set_defaults(func=_cmd_retro_train)

    p_af = sub.add_parser("auto-feedback", help="Run closed-loop Auto-Feedback optimization")
    p_af.add_argument("--checkpoint", required=True)
    p_af.add_argument("--cache", required=True)
    p_af.add_argument("--out", required=True)
    p_af.add_argument("--cycles", type=int, default=None)
    p_af.add_argument("--steps-per-cycle", type=int, default=None)
    p_af.add_argument("--device", default="cpu")
    p_af.set_defaults(func=_cmd_auto_feedback)

    p_gguf = sub.add_parser("export-gguf", help="Export converted checkpoint to GGUF v3")
    p_gguf.add_argument("--checkpoint", required=True)
    p_gguf.add_argument("--out", required=True)
    p_gguf.add_argument("--mode", choices=["q1moe_native", "stock_compat"], default="q1moe_native")
    p_gguf.set_defaults(func=_cmd_export_gguf)

    p_all = sub.add_parser("run-all", help="Stream-convert, auto-feedback retro-train, and export GGUF")
    p_all.add_argument("--model", default="Qwen/Qwen1.5-MoE-A2.7B-Chat")
    p_all.add_argument("--out", default="checkpoints/run_all")
    p_all.add_argument("--gguf", default="checkpoints/qwen15-moe-q1moe.gguf")
    p_all.add_argument("--config", default=None)
    p_all.add_argument("--device", default="cuda")
    p_all.add_argument("--cycles", type=int, default=3)
    p_all.add_argument("--steps-per-cycle", type=int, default=25)
    p_all.add_argument("--mode", choices=["q1moe_native", "stock_compat"], default="q1moe_native")
    p_all.add_argument("--keep-shards", action="store_true")
    p_all.add_argument("--force-reconvert", action="store_true")
    p_all.set_defaults(func=_cmd_run_all)

    p_bench = sub.add_parser("bench", help="Run C++ TQ1_G128 + MoE++ Zero-Compute benchmark")
    p_bench.add_argument("--cpp", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)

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
