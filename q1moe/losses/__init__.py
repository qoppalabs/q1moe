"""Loss functions for TC-MoE, MoE++, and knowledge distillation."""

from q1moe.losses.moe_losses import (
    compute_kd_loss,
    compute_sparse_kd_loss,
    compute_tc_moe_load_balance_loss,
    compute_tc_moe_reward_loss,
)

__all__ = [
    "compute_tc_moe_load_balance_loss",
    "compute_tc_moe_reward_loss",
    "compute_kd_loss",
    "compute_sparse_kd_loss",
]
