"""Ternary g128 quantization, 1.75 bpw 5-trits/byte packing, and TernaryG128Linear."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.config import TernaryG128Config
from q1moe.quant.hadamard import (
    apply_orthogonal_rotation,
    deterministic_sign_vector,
    resolve_hadamard_block_size,
)

TQ1_G128_GROUP_SIZE = 128
TQ1_G128_PACKED_BYTES = 26
TQ1_G128_TOTAL_BYTES_PER_GROUP = 28  # 2 bytes FP16 scale + 26 bytes packed trits = 1.75 bpw


def _rotated_act_diag_approx(
    act_sq_diag: Optional[torch.Tensor],
    padded_in: int,
    block_size: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Compute diagonal second-moment under blockwise orthogonal rotation: block mean energy."""
    if act_sq_diag is None:
        return None
    h = act_sq_diag.detach().float().to(device).clamp_min(1e-8)
    if h.numel() < padded_in:
        h = F.pad(h, (0, padded_in - h.numel()), value=1.0)
    elif h.numel() > padded_in:
        h = h[:padded_in]
    if block_size > 1 and padded_in % block_size == 0:
        h = h.view(-1, block_size).mean(dim=-1, keepdim=True).expand(-1, block_size).reshape(-1)
    return h


def quantize_ternary_g128(
    weight_rot: torch.Tensor,
    group_size: int = TQ1_G128_GROUP_SIZE,
    act_sq_diag: Optional[torch.Tensor] = None,
    grid_steps: int = 15,
    alt_iters: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a rotated 2D weight matrix into strict ternary {-1,0,+1} and FP16 scales."""
    if weight_rot.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight_rot.shape)}")

    out_features, in_features = weight_rot.shape
    pad = (group_size - (in_features % group_size)) % group_size
    w_pad = F.pad(weight_rot.detach().float(), (0, pad)) if pad > 0 else weight_rot.detach().float()
    padded_in = w_pad.shape[1]
    w_groups = w_pad.reshape(-1, group_size)
    num_groups = w_groups.shape[0]

    h_groups: Optional[torch.Tensor] = None
    if act_sq_diag is not None:
        h_vec = act_sq_diag.detach().float().to(w_groups.device).clamp_min(1e-8)
        if h_vec.numel() < padded_in:
            h_vec = F.pad(h_vec, (0, padded_in - h_vec.numel()), value=1.0)
        h_groups = (
            h_vec[:padded_in]
            .unsqueeze(0)
            .expand(out_features, padded_in)
            .reshape(num_groups, group_size)
        )

    mu = w_groups.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    gammas = torch.linspace(0.45, 0.95, max(grid_steps, 1), device=w_groups.device)

    best_err = torch.full((num_groups,), float("inf"), device=w_groups.device)
    best_trits = torch.zeros_like(w_groups)
    best_scales = torch.zeros((num_groups, 1), device=w_groups.device)

    w_abs = w_groups.abs()
    w_sign = w_groups.sign()

    for gamma in gammas:
        thresh = gamma * mu
        trit_cand = torch.where(w_abs > thresh, w_sign, torch.zeros_like(w_groups))
        if h_groups is None:
            num = (w_groups * trit_cand).sum(dim=-1, keepdim=True)
            den = (trit_cand * trit_cand).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            delta = num / den
            err = ((w_groups - delta * trit_cand) ** 2).sum(dim=-1)
        else:
            num = (h_groups * w_groups * trit_cand).sum(dim=-1, keepdim=True)
            den = (h_groups * trit_cand * trit_cand).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            delta = num / den
            err = (h_groups * (w_groups - delta * trit_cand) ** 2).sum(dim=-1)

        better = err < best_err
        if better.any():
            best_err = torch.where(better, err, best_err)
            best_trits = torch.where(better.unsqueeze(-1), trit_cand, best_trits)
            best_scales = torch.where(better.unsqueeze(-1), delta, best_scales)

    for _ in range(max(alt_iters, 0)):
        safe_scale = torch.where(best_scales.abs() > 1e-8, best_scales, torch.ones_like(best_scales))
        best_trits = torch.clamp(torch.round(w_groups / safe_scale), -1.0, 1.0)
        if h_groups is None:
            num = (w_groups * best_trits).sum(dim=-1, keepdim=True)
            den = (best_trits * best_trits).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            num = (h_groups * w_groups * best_trits).sum(dim=-1, keepdim=True)
            den = (h_groups * best_trits * best_trits).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        best_scales = num / den

    return best_trits.to(torch.int8), best_scales.to(torch.float16)


def pack_trits_tq1_g128(trits: torch.Tensor) -> torch.Tensor:
    """Pack int8 trits of shape [N_groups, 128] in {-1, 0, +1} at 5 trits/byte (26 bytes/group)."""
    if trits.ndim != 2 or trits.shape[1] != TQ1_G128_GROUP_SIZE:
        raise ValueError(f"Expected shape [N_groups, 128], got {tuple(trits.shape)}")
    u = (trits.to(torch.int16) + 1).clamp(0, 2)
    u_pad = F.pad(u, (0, 2), value=1)  # 130 trits = 26 * 5
    u5 = u_pad.reshape(trits.shape[0], TQ1_G128_PACKED_BYTES, 5)
    powers = torch.tensor([1, 3, 9, 27, 81], device=trits.device, dtype=torch.int16)
    packed = (u5 * powers).sum(dim=-1).to(torch.uint8)
    return packed


def unpack_trits_tq1_g128(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [N_groups, 26] back to int8 [N_groups, 128] in {-1, 0, +1}."""
    if packed.ndim != 2 or packed.shape[1] != TQ1_G128_PACKED_BYTES:
        raise ValueError(f"Expected shape [N_groups, 26], got {tuple(packed.shape)}")
    powers = torch.tensor([1, 3, 9, 27, 81], device=packed.device, dtype=torch.int32)
    u5 = (packed.to(torch.int32).unsqueeze(-1) // powers) % 3
    trits = u5.reshape(packed.shape[0], TQ1_G128_PACKED_BYTES * 5)[:, :TQ1_G128_GROUP_SIZE] - 1
    return trits.to(torch.int8)


class TernaryG128Linear(nn.Module):
    """Drop-in replacement for nn.Linear storing 1.75 bpw packed TQ1_G128 weights + trainable scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = TQ1_G128_GROUP_SIZE,
        hadamard_rotation: bool = True,
        block_size: Optional[int] = None,
        layer_tag: str = "",
        seed: int = 0x514D4F45,
        ste_mode: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.hadamard_rotation = bool(hadamard_rotation)
        self.block_size = (
            int(block_size)
            if block_size is not None
            else (resolve_hadamard_block_size(in_features, max_block=group_size) if hadamard_rotation else 1)
        )
        self.layer_tag = layer_tag
        self.seed = int(seed)
        self.ste_mode = bool(ste_mode)

        pad = (self.group_size - (self.in_features % self.group_size)) % self.group_size
        self.padded_in_features = self.in_features + pad
        self.num_groups = self.out_features * (self.padded_in_features // self.group_size)

        self.register_buffer(
            "packed_trits",
            torch.full((self.num_groups, TQ1_G128_PACKED_BYTES), 121, dtype=torch.uint8),
        )
        self.scales = nn.Parameter(torch.ones((self.num_groups, 1), dtype=torch.float32))
        if self.hadamard_rotation:
            self.register_buffer(
                "signs",
                deterministic_sign_vector(self.in_features, self.seed, self.layer_tag, dtype=torch.float32),
            )
        else:
            self.register_buffer("signs", None)

        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self.latent_weight: Optional[nn.Parameter] = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        cfg: TernaryG128Config,
        layer_tag: str = "",
        act_sq_diag: Optional[torch.Tensor] = None,
    ) -> "TernaryG128Linear":
        """Convert an nn.Linear layer into a TernaryG128Linear module."""
        w = linear.weight.detach()
        device = w.device
        block_size = resolve_hadamard_block_size(linear.in_features, max_block=cfg.group_size) if cfg.hadamard_rotation else 1
        module = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            group_size=cfg.group_size,
            hadamard_rotation=cfg.hadamard_rotation,
            block_size=block_size,
            layer_tag=layer_tag,
            seed=cfg.seed,
            ste_mode=cfg.ste_mode,
        ).to(device=device)

        if cfg.hadamard_rotation:
            if not cfg.random_signs:
                module.signs = None
            signs_vec = module.signs
            w_rot = apply_orthogonal_rotation(w.float(), signs_vec, block_size=block_size)
        else:
            w_rot = w.float()

        pad = module.padded_in_features - module.in_features
        h_rot = _rotated_act_diag_approx(act_sq_diag, module.padded_in_features, block_size, device)
        trits, scales_fp16 = quantize_ternary_g128(
            w_rot,
            group_size=cfg.group_size,
            act_sq_diag=h_rot,
            grid_steps=cfg.grid_steps,
            alt_iters=cfg.alt_iters,
        )
        if pad > 0:
            # Keep padding trits strictly 0 so padded columns contribute nothing.
            trits = trits.view(module.out_features, -1)
            trits[:, module.in_features :] = 0
            trits = trits.view(-1, cfg.group_size)

        module.packed_trits.copy_(pack_trits_tq1_g128(trits))
        with torch.no_grad():
            module.scales.copy_(scales_fp16.float())
            if linear.bias is not None and module.bias is not None:
                module.bias.copy_(linear.bias.detach().float())

        if cfg.ste_mode:
            module.enable_ste_mode(w_rot)
        return module

    def enable_ste_mode(self, initial_rotated_weight: Optional[torch.Tensor] = None) -> None:
        """Allocate trainable latent rotated weights for Mode-2 Full STE QAT."""
        if initial_rotated_weight is None:
            initial_rotated_weight = self.dequantize_weight_rot(dtype=torch.float32)
        self.latent_weight = nn.Parameter(initial_rotated_weight.detach().clone().to(self.scales.device))
        self.ste_mode = True

    def disable_ste_mode_and_repack(self) -> None:
        """Re-quantize latent rotated weights into packed TQ1_G128 and free latent FP32 tensor."""
        if self.latent_weight is not None:
            with torch.no_grad():
                trits, scales_fp16 = quantize_ternary_g128(
                    self.latent_weight.detach(),
                    group_size=self.group_size,
                    grid_steps=9,
                    alt_iters=3,
                )
                self.packed_trits.copy_(pack_trits_tq1_g128(trits))
                self.scales.copy_(scales_fp16.float())
            self.latent_weight = None
        self.ste_mode = False

    def dequantize_weight_rot(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Unpack trits and multiply by group scales in the rotated basis."""
        trits = unpack_trits_tq1_g128(self.packed_trits).to(dtype)
        w_groups = trits * self.scales.to(dtype)
        w = w_groups.reshape(self.out_features, self.padded_in_features)
        if self.padded_in_features > self.in_features:
            w = w[:, : self.in_features]
        return w

    def _ste_quantize_weight_rot(self, w_rot: torch.Tensor) -> torch.Tensor:
        pad = self.padded_in_features - self.in_features
        w_pad = F.pad(w_rot, (0, pad)) if pad > 0 else w_rot
        w_groups = w_pad.reshape(self.num_groups, self.group_size)
        safe_scale = torch.where(self.scales.abs() > 1e-8, self.scales, torch.ones_like(self.scales))
        trits = torch.clamp(torch.round(w_groups / safe_scale), -1.0, 1.0)
        w_q = (trits * self.scales).reshape(self.out_features, self.padded_in_features)
        if pad > 0:
            w_q = w_q[:, : self.in_features]
        return w_rot + (w_q - w_rot).detach()

    def memory_bytes(self) -> int:
        """Exact packed storage footprint in bytes (packed trits + FP16 scales + optional bias)."""
        trit_bytes = int(self.packed_trits.numel())
        scale_bytes = int(self.scales.numel()) * 2  # exported as FP16
        bias_bytes = int(self.bias.numel()) * 2 if self.bias is not None else 0
        return trit_bytes + scale_bytes + bias_bytes

    def effective_bpw(self) -> float:
        """Effective bits per weight excluding bias."""
        total_bits = (int(self.packed_trits.numel()) + int(self.scales.numel()) * 2) * 8
        return total_bits / float(self.out_features * self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = apply_orthogonal_rotation(x, self.signs, self.block_size) if self.hadamard_rotation else x
        if self.ste_mode and self.latent_weight is not None:
            w_eff = self._ste_quantize_weight_rot(self.latent_weight).to(x_rot.dtype)
        else:
            w_eff = self.dequantize_weight_rot(dtype=x_rot.dtype)
        bias = self.bias.to(x_rot.dtype) if self.bias is not None else None
        return F.linear(x_rot, w_eff, bias)
