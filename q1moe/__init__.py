"""Q1MoE: Model-agnostic Ternary g128 + MoE++ Zero-Computation + TC-MoE framework."""

from q1moe.config import (
    AutoFeedbackConfig,
    MCMoEConfig,
    MoEPlusPlusConfig,
    Q1MoEConfig,
    RetroTrainConfig,
    TCMoEConfig,
    TernaryG128Config,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "TernaryG128Config",
    "MoEPlusPlusConfig",
    "TCMoEConfig",
    "MCMoEConfig",
    "RetroTrainConfig",
    "AutoFeedbackConfig",
    "Q1MoEConfig",
]
