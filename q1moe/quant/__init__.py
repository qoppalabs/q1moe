"""Quantization primitives: Hadamard rotation, Ternary g128, and MC-MoE profiling."""

from q1moe.quant.hadamard import (
    apply_inverse_orthogonal_rotation,
    apply_orthogonal_rotation,
    deterministic_sign_vector,
    fast_walsh_hadamard_block,
    resolve_hadamard_block_size,
)
from q1moe.quant.mcmoe_profiler import (
    ExpertSensitivityProfile,
    MCMoEProfiler,
    online_dynamic_pruning,
    solve_pmq_bit_allocation,
)
from q1moe.quant.ternary_g128 import (
    TernaryG128Linear,
    pack_trits_tq1_g128,
    quantize_ternary_g128,
    unpack_trits_tq1_g128,
)

__all__ = [
    "resolve_hadamard_block_size",
    "deterministic_sign_vector",
    "fast_walsh_hadamard_block",
    "apply_orthogonal_rotation",
    "apply_inverse_orthogonal_rotation",
    "quantize_ternary_g128",
    "pack_trits_tq1_g128",
    "unpack_trits_tq1_g128",
    "TernaryG128Linear",
    "ExpertSensitivityProfile",
    "MCMoEProfiler",
    "solve_pmq_bit_allocation",
    "online_dynamic_pruning",
]
