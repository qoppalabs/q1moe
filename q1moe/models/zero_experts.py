"""MoE++ Zero-Computation Experts (arXiv:2410.07348): Zero, Copy, and Constant."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.config import MoEPlusPlusConfig


class ZeroExpert(nn.Module):
    """MoE++ Zero Expert (discard operation): returns zeros with 0 params and 0 FLOPs."""

    expert_type: str = "zero"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class CopyExpert(nn.Module):
    """MoE++ Copy Expert (skip operation): identity mapping with 0 params and 0 matmul FLOPs."""

    expert_type: str = "copy"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ConstantExpert(nn.Module):
    """MoE++ Constant Expert (replace operation): y = alpha_1 * x + alpha_2 * v."""

    expert_type: str = "constant"

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.proj = nn.Linear(self.hidden_size, 2, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.const_vec = nn.Parameter(torch.randn(self.hidden_size) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = F.softmax(self.proj(x.to(self.proj.weight.dtype)), dim=-1).to(x.dtype)
        v = self.const_vec.to(device=x.device, dtype=x.dtype)
        return alpha[..., 0:1] * x + alpha[..., 1:2] * v


def build_zero_computation_experts(
    hidden_size: int,
    cfg: MoEPlusPlusConfig,
) -> Tuple[nn.ModuleList, List[str]]:
    """Construct the heterogeneous list of MoE++ Zero-Computation Experts."""
    experts = nn.ModuleList()
    types: List[str] = []
    for _ in range(cfg.num_zero_experts):
        experts.append(ZeroExpert())
        types.append("zero")
    for _ in range(cfg.num_copy_experts):
        experts.append(CopyExpert())
        types.append("copy")
    for _ in range(cfg.num_constant_experts):
        experts.append(ConstantExpert(hidden_size))
        types.append("constant")
    return experts, types
