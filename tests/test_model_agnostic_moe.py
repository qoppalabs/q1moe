"""Tests for model-agnostic MoE inspection, conversion, and streaming safetensors loading."""

import torch
from transformers import MixtralConfig, MixtralForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM

from q1moe.config import Q1MoEConfig
from q1moe.models.converter import (
    convert_moe_model,
    load_converted_q1moe_checkpoint,
    save_converted_q1moe_checkpoint,
    stream_convert_hf_checkpoint,
)
from q1moe.models.inspector import inspect_moe_model
from q1moe.models.tc_router import Q1MoESparseBlock


def _make_mini_qwen2_moe():
    cfg = Qwen2MoeConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=6,
        num_experts_per_tok=2,
        norm_topk_prob=True,
    )
    return Qwen2MoeForCausalLM(cfg)


def _make_mini_mixtral():
    cfg = MixtralConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    return MixtralForCausalLM(cfg)


def test_convert_qwen2_moe_and_mixtral_agnostically(tmp_path):
    torch.manual_seed(0)
    qcfg = Q1MoEConfig()
    qcfg.mc_moe.target_avg_bits = 1.75

    # 1. Qwen2Moe (architectural twin of Qwen/Qwen1.5-MoE-A2.7B-Chat)
    qwen = _make_mini_qwen2_moe()
    specs_q = inspect_moe_model(qwen)
    assert len(specs_q) == 3
    assert specs_q[0].shared_expert_attr is not None

    calib = [torch.randint(0, 256, (2, 16))]
    qwen_conv, report_q = convert_moe_model(qwen, qcfg, calibration_batches=calib)
    assert report_q["num_moe_layers"] == 3
    assert abs(report_q["ternary_effective_bpw"] - 1.75) < 1e-4

    out_q = qwen_conv(input_ids=calib[0], use_cache=False)
    assert out_q.logits.shape == (2, 16, 256)
    assert torch.isfinite(out_q.logits).all()

    # Checkpoint save/load round-trip
    ckpt_dir = tmp_path / "qwen_ckpt"
    save_converted_q1moe_checkpoint(qwen_conv, qcfg, ckpt_dir)
    reloaded, _ = load_converted_q1moe_checkpoint(ckpt_dir)
    qwen_conv.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(
            qwen_conv(input_ids=calib[0], use_cache=False).logits,
            reloaded(input_ids=calib[0], use_cache=False).logits,
            atol=1e-5,
        )

    # 2. Mixtral (different architecture, no shared expert)
    mixtral = _make_mini_mixtral()
    specs_m = inspect_moe_model(mixtral)
    assert len(specs_m) == 2
    assert specs_m[0].shared_expert_attr is None

    mixtral_conv, report_m = convert_moe_model(mixtral, qcfg, calibration_batches=calib)
    assert report_m["num_moe_layers"] == 2
    assert isinstance(mixtral_conv.model.layers[0].mlp, Q1MoESparseBlock)
    out_m = mixtral_conv(input_ids=calib[0], use_cache=False)
    assert out_m.logits.shape == (2, 16, 256)
    assert torch.isfinite(out_m.logits).all()


def test_streaming_safetensors_converter_end_to_end(tmp_path):
    from q1moe.pipelines.teacher_cache import TeacherDistillationCache

    torch.manual_seed(1)
    qwen = _make_mini_qwen2_moe()
    qwen.eval()
    ids = torch.randint(0, 256, (1, 12))
    ref_cache = TeacherDistillationCache.build_from_model(qwen, [ids], topk=32, device="cpu")

    hf_dir = tmp_path / "hf_raw"
    # Save multi-shard safetensors (small max_shard_size forces sharded index.json)
    qwen.save_pretrained(hf_dir, safe_serialization=True, max_shard_size="1MB")

    qcfg = Q1MoEConfig()
    out_dir = tmp_path / "streamed_q1moe"
    streamed_model, report, streamed_cache = stream_convert_hf_checkpoint(
        str(hf_dir),
        out_dir,
        qcfg,
        device="cpu",
        calibration_batches=[ids],
        return_teacher_cache=True,
        teacher_topk=32,
    )
    assert report["num_layers_streamed"] == 3
    assert abs(report["ternary_effective_bpw"] - 1.75) < 1e-4
    assert streamed_cache is not None
    assert abs(streamed_cache.baseline_ppl - ref_cache.baseline_ppl) < 1e-3

    out = streamed_model(input_ids=ids, use_cache=False)
    assert out.logits.shape == (1, 12, 256)
    assert torch.isfinite(out.logits).all()


def test_shard_source_eviction_order(tmp_path):
    import json
    from safetensors.torch import save_file
    from q1moe.models.converter import _ShardSource

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    save_file({"model.embed_tokens.weight": torch.randn(4, 4)}, shard_dir / "s0.safetensors")
    save_file({"model.layers.0.weight": torch.randn(4, 4)}, shard_dir / "s1.safetensors")
    save_file({"model.layers.1.weight": torch.randn(4, 4)}, shard_dir / "s2.safetensors")
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({
            "weight_map": {
                "model.embed_tokens.weight": "s0.safetensors",
                "model.layers.0.weight": "s1.safetensors",
                "model.layers.1.weight": "s2.safetensors",
            }
        }),
        encoding="utf-8",
    )

    src = _ShardSource(str(shard_dir), evict_shards=True, verbose=False)
    assert src.shard_last_stage == {"s0.safetensors": 0, "s1.safetensors": 1, "s2.safetensors": 2}

    src.release_stage(0, force_evict=True)
    assert not (shard_dir / "s0.safetensors").exists()
    assert (shard_dir / "s1.safetensors").exists()

    src.release_stage(1, force_evict=True)
    assert not (shard_dir / "s1.safetensors").exists()
    assert (shard_dir / "s2.safetensors").exists()

    src.release_stage(2, force_evict=True)
    assert not (shard_dir / "s2.safetensors").exists()
    assert src.evicted_shards == ["s0.safetensors", "s1.safetensors", "s2.safetensors"]


def test_expert_compression_taxa_and_tpu_device_helpers():
    from q1moe.device import is_xla_device, resolve_device, safetensors_open_device
    from q1moe.models.converter import format_compression_summary

    assert is_xla_device("tpu")
    assert is_xla_device("xla:0")
    assert not is_xla_device("cuda")
    assert safetensors_open_device("tpu") == "cpu"
    assert safetensors_open_device("xla:0") == "cpu"
    assert safetensors_open_device("cuda:0") == "cuda:0"
    assert resolve_device("cpu").type == "cpu"

    qcfg = Q1MoEConfig()
    qwen = _make_mini_qwen2_moe()
    _conv, report = convert_moe_model(qwen, qcfg)

    # Routed experts use 1.75 bpw TQ1_G128 vs 16 bpw FP16 => 89.0625% reduction (9.1429x)
    assert abs(report["routed_experts_bpw"] - 1.75) < 1e-4
    assert abs(report["routed_experts_compression_pct"] - 89.0625) < 1e-2
    assert abs(report["routed_experts_compression_ratio"] - (16.0 / 1.75)) < 1e-2
    assert report["total_compression_pct"] > 0.0
    assert report["all_experts_compression_pct"] > 0.0

    summary_txt = format_compression_summary(report, gguf_bytes=int(report["q1moe_storage_gb"] * (1024**3)))
    assert "Expert Taxa:" in summary_txt
    assert "89.06%" in summary_txt
    assert "Exported GGUF Size" in summary_txt
