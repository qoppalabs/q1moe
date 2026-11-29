"""Tests for MC-MoE LP PMQ solver, TeacherDistillationCache, RetroTrainer, and AutoFeedbackPipeline."""

import torch
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from q1moe.config import Q1MoEConfig
from q1moe.models.converter import convert_moe_model
from q1moe.pipelines.auto_feedback import AutoFeedbackPipeline
from q1moe.pipelines.retro_trainer import RetroTrainer
from q1moe.pipelines.teacher_cache import TeacherDistillationCache
from q1moe.quant.mcmoe_profiler import ExpertSensitivityProfile, solve_pmq_bit_allocation


def test_mc_moe_pmq_linear_programming_budget():
    profiles = [
        ExpertSensitivityProfile(0, 0, 1000, 0.4, 0.5, 0.25, 0.05),
        ExpertSensitivityProfile(0, 1, 1000, 0.2, 0.3, 0.10, 0.01),
        ExpertSensitivityProfile(0, 2, 1000, 0.1, 0.2, 0.05, 0.002),
        ExpertSensitivityProfile(0, 3, 1000, 0.1, 0.2, 0.05, 0.002),
    ]
    alloc_tight = solve_pmq_bit_allocation(profiles, target_avg_bits=1.75)
    assert all(v == "ternary_g128" for v in alloc_tight.values())

    alloc_relaxed = solve_pmq_bit_allocation(profiles, target_avg_bits=2.50)
    # Highest sensitivity expert (0, 0) should be upgraded first under relaxed bit budget
    assert alloc_relaxed[(0, 0)] in {"int4_g128", "fp16"}
    bpw_map = {"ternary_g128": 1.75, "int4_g128": 4.25, "fp16": 16.0}
    avg_bpw = sum(bpw_map[alloc_relaxed[(p.layer_idx, p.expert_idx)]] for p in profiles) / len(profiles)
    assert avg_bpw <= 2.50 + 1e-6


def test_retro_trainer_and_auto_feedback_pipeline(tmp_path):
    torch.manual_seed(11)
    hf_cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
    )
    teacher = Qwen2MoeForCausalLM(hf_cfg)
    # Structured repeating pattern so CE/KD loss drops cleanly in a short test
    pattern = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8]])
    batches = [pattern.repeat(2, 1), pattern.repeat(2, 1)]

    cache = TeacherDistillationCache.build_from_model(teacher, batches, topk=32, device="cpu")
    cache_path = tmp_path / "teacher_cache.pt"
    cache.save(cache_path)
    cache_loaded = TeacherDistillationCache.load(cache_path)
    assert cache_loaded.num_sequences == 4

    qcfg = Q1MoEConfig()
    qcfg.mc_moe.target_avg_bits = 1.75
    qcfg.tc_moe.target_skip_ratio = 0.25
    qcfg.tc_moe.reward_loss_alpha = 0.8
    qcfg.retro_train.lr_router = 2e-2
    qcfg.retro_train.batch_size = 2
    qcfg.retro_train.steps_per_cycle = 12
    qcfg.auto_feedback.max_cycles = 2
    qcfg.auto_feedback.max_kl_div = 1.5

    student, _ = convert_moe_model(teacher, qcfg, calibration_batches=batches)

    trainer = RetroTrainer(student, qcfg)
    metrics = trainer.train(cache_loaded, steps=12)
    assert metrics.steps_completed == 12
    assert metrics.final_loss < metrics.initial_loss

    af = AutoFeedbackPipeline(student, qcfg)
    report = af.run(cache=cache_loaded, steps_per_cycle=6)
    report_path = tmp_path / "af_report.json"
    report.save_json(report_path)
    assert report_path.exists()
    assert len(report.cycles) >= 2
    assert report.best_zero_ratio > 0.0


def test_bfloat16_gradient_checkpointing_retro_train_and_zero_oom_reload(tmp_path):
    from q1moe.models.converter import (
        load_converted_q1moe_checkpoint,
        save_converted_q1moe_checkpoint,
    )

    torch.manual_seed(21)
    hf_cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=16,
        num_experts_per_tok=4,
        norm_topk_prob=True,
    )
    teacher = Qwen2MoeForCausalLM(hf_cfg).to(torch.bfloat16)
    batches = [torch.randint(0, 128, (2, 32))]
    cache = TeacherDistillationCache.build_from_model(teacher, batches, topk=16, device="cpu")

    qcfg = Q1MoEConfig()
    qcfg.mc_moe.target_avg_bits = 1.75
    qcfg.retro_train.gradient_checkpointing = True
    qcfg.retro_train.batch_size = 2
    qcfg.retro_train.steps_per_cycle = 5
    qcfg.auto_feedback.max_cycles = 2
    qcfg.auto_feedback.max_kl_div = 2.0

    student, _ = convert_moe_model(teacher, qcfg)
    ckpt_dir = tmp_path / "bf16_ckpt"
    save_converted_q1moe_checkpoint(student, qcfg, ckpt_dir)

    reloaded, _ = load_converted_q1moe_checkpoint(ckpt_dir, device="cpu")
    af = AutoFeedbackPipeline(reloaded, qcfg)
    report = af.run(cache=cache, steps_per_cycle=5, verbose=False)
    assert len(report.cycles) == 3
    reloaded.eval()
    with torch.no_grad():
        logits = reloaded(input_ids=batches[0], use_cache=False).logits
    assert torch.isfinite(logits).all()
