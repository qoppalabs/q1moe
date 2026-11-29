"""Command-line interface for Q1MoE."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch

from q1moe.config import Q1MoEConfig
from q1moe.export.ctypes_bridge import ensure_cpp_built
from q1moe.export.gguf_writer import export_q1moe_to_gguf
from q1moe.models.converter import (
    convert_moe_model,
    load_converted_q1moe_checkpoint,
    save_converted_q1moe_checkpoint,
    stream_convert_hf_checkpoint,
)
from q1moe.models.inspector import inspect_moe_model
from q1moe.pipelines.auto_feedback import AutoFeedbackPipeline
from q1moe.pipelines.retro_trainer import RetroTrainer
from q1moe.pipelines.teacher_cache import TeacherDistillationCache


def _cmd_inspect(args: argparse.Namespace) -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM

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
    cfg = Q1MoEConfig.load(args.config) if args.config else Q1MoEConfig()
    if args.streaming:
        _model, report = stream_convert_hf_checkpoint(args.model, args.out, cfg, device=args.device)
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16)
        model, report = convert_moe_model(model, cfg)
        save_converted_q1moe_checkpoint(model, cfg, args.out)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_retro_train(args: argparse.Namespace) -> int:
    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device=args.device)
    cache = TeacherDistillationCache.load(args.cache)
    trainer = RetroTrainer(model, cfg)
    metrics = trainer.train(cache=cache, steps=args.steps)
    save_converted_q1moe_checkpoint(model, cfg, args.out)
    print(json.dumps(metrics.__dict__, indent=2, default=str))
    return 0


def _cmd_auto_feedback(args: argparse.Namespace) -> int:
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
    model, cfg = load_converted_q1moe_checkpoint(args.checkpoint, device="cpu")
    out_file = export_q1moe_to_gguf(model, cfg, args.out, mode=args.mode)
    print(json.dumps({"gguf_path": str(out_file), "bytes": out_file.stat().st_size, "mode": args.mode}, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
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

    p_bench = sub.add_parser("bench", help="Run C++ TQ1_G128 + MoE++ Zero-Compute benchmark")
    p_bench.add_argument("--cpp", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
