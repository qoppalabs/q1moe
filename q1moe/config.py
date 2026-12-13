"""Configuration dataclasses and serialization helpers for Q1MoE."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


@dataclass
class TernaryG128Config:
    """Configuration for PrismML Bonsai-style Ternary g128 + Hadamard quantization."""

    group_size: int = 128
    hadamard_rotation: bool = True
    random_signs: bool = True
    # "tensor": a sign vector seeded per weight (layer tag). "width": one sign vector per input width shared by
    # every weight, the layout PrismML's llama.cpp (prism.hadamard) can run; see `q1moe export-prism`.
    sign_scope: str = "tensor"
    seed: int = 0x514D4F45
    grid_steps: int = 15
    alt_iters: int = 4
    quantize_shared_experts: bool = False
    quantize_attention: bool = False
    quantize_lm_head: bool = False  # ternary output head (largest dense read at batch 1 after experts)
    ste_mode: bool = False
    routed_width: Optional[int] = None  # keep the strongest SwiGLU channels per routed expert
    calibrate_experts: bool = False  # fit channels and scales on streamed teacher activations
    q4_dense: bool = False  # Q4_0 embeddings, dense attention and output head in native GGUF


@dataclass
class MoEPlusPlusConfig:
    """Configuration for MoE++ zero-computation experts and gating residuals."""

    num_zero_experts: int = 1
    num_copy_experts: int = 1
    num_constant_experts: int = 2
    gating_residuals: bool = True
    zero_init_bias: float = -4.0

    @property
    def total_zero_experts(self) -> int:
        return self.num_zero_experts + self.num_copy_experts + self.num_constant_experts


@dataclass
class TCMoEConfig:
    """Configuration for ByteDance Seed TC-MoE ternary expert choice {-1, 0, +1}."""

    enabled: bool = True
    neg_init_bias: float = -6.0
    merge_opposite_signs: bool = True
    aux_loss_alpha: float = 0.01
    reward_loss_alpha: float = 0.15
    target_skip_ratio: float = 0.20


@dataclass
class MCMoEConfig:
    """Configuration for MC-MoE PMQ sensitivity profiling and Online Dynamic Pruning."""

    enabled: bool = True
    target_avg_bits: float = 1.85
    odp_threshold: float = 0.0
    # Per-layer thresholds chosen by Auto-Feedback, keyed by str(layer_idx); saved with checkpoints.
    layer_odp_thresholds: Optional[Dict[str, float]] = None


@dataclass
class RetroTrainConfig:
    """Configuration for teacher-cached QAT retro-training."""

    lr_router: float = 5e-4
    lr_scales: float = 1e-4
    lr_ste: float = 1e-4
    weight_decay: float = 0.01
    steps_per_cycle: int = 50
    batch_size: int = 2
    seq_len: int = 128
    kd_temperature: float = 1.5
    kd_weight: float = 1.0
    kd_repeat_weight: float = 1.0  # distillation multiplier for unsupported bigram repeats
    ce_weight: float = 0.0
    final_eos_weight: float = 1.0  # relative CE weight at the last reply's end token
    mode: str = "scales_and_router"
    # False keeps router biases at their init (0 for plain experts): stock llama.cpp routers have no bias.
    train_router_bias: bool = True
    gradient_checkpointing: bool = True  # ignored on XLA; without it full-model QAT OOMs on one GPU


@dataclass
class AutoFeedbackConfig:
    """Configuration for the closed-loop Pareto auto-feedback controller."""

    max_cycles: int = 4
    validation_samples: int = 0  # reserve chats from the teacher cache for PPL and KL
    max_ppl_delta_pct: float = 25.0
    max_kl_div: float = 0.80
    min_skip_ratio: float = 0.15
    max_skip_ratio: float = 0.45
    skip_step_up: float = 0.05
    skip_step_down: float = 0.05
    min_entropy_ratio: float = 0.40
    # Greedy-generate on held-out prompts each cycle (0 = off; needs a tokenizer). To pass the SLA a cycle must
    # then stay under the absolute loop caps and within the margins of the first cycle that met them.
    gen_eval_max_new_tokens: int = 0
    gen_max_repeat_4gram: float = 0.10
    gen_max_repeat_span: float = 16.0
    gen_max_rep4_increase: float = 0.05
    gen_max_span_increase: float = 8.0
    gen_max_eos_rate_drop: float = 0.34


@dataclass
class Q1MoEConfig:
    """Top-level configuration bundle for Q1MoE."""

    ternary: TernaryG128Config = field(default_factory=TernaryG128Config)
    moe_pp: MoEPlusPlusConfig = field(default_factory=MoEPlusPlusConfig)
    tc_moe: TCMoEConfig = field(default_factory=TCMoEConfig)
    mc_moe: MCMoEConfig = field(default_factory=MCMoEConfig)
    retro_train: RetroTrainConfig = field(default_factory=RetroTrainConfig)
    auto_feedback: AutoFeedbackConfig = field(default_factory=AutoFeedbackConfig)
    base_model_id: str = "Qwen/Qwen1.5-MoE-A2.7B-Chat"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Q1MoEConfig":
        return cls(
            ternary=TernaryG128Config(**data.get("ternary", {})),
            moe_pp=MoEPlusPlusConfig(**data.get("moe_pp", {})),
            tc_moe=TCMoEConfig(**data.get("tc_moe", {})),
            mc_moe=MCMoEConfig(**data.get("mc_moe", {})),
            retro_train=RetroTrainConfig(**data.get("retro_train", {})),
            auto_feedback=AutoFeedbackConfig(**data.get("auto_feedback", {})),
            base_model_id=data.get("base_model_id", "Qwen/Qwen1.5-MoE-A2.7B-Chat"),
        )

    def save(self, path: Union[str, Path]) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if out_path.suffix in {".yaml", ".yml"}:
            out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        else:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Q1MoEConfig":
        in_path = Path(path)
        text = in_path.read_text(encoding="utf-8")
        if in_path.suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        return cls.from_dict(data)
