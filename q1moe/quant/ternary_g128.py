"""Ternary g128 quantization, 1.75 bpw 5-trits/byte packing, and TernaryG128Linear."""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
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
TQ1_G128_SCALE_BYTES = 2  # FP16 scale prefix in every serialized block
TQ1_G128_TOTAL_BYTES_PER_GROUP = TQ1_G128_SCALE_BYTES + TQ1_G128_PACKED_BYTES  # 28 B/group = 1.75 bpw
SIGN_SCOPES = ("tensor", "width")


def sign_tag(layer_tag: str, in_features: int, sign_scope: str = "tensor") -> str:
    """PRNG tag of a layer's Rademacher signs: its own tag, or one shared tag per input width."""
    if sign_scope not in SIGN_SCOPES:
        raise ValueError(f"sign_scope must be one of {SIGN_SCOPES}, got {sign_scope!r}")
    return layer_tag if sign_scope == "tensor" else f"width{int(in_features)}"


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
        if h_vec.ndim == 1:
            if h_vec.numel() < padded_in:
                h_vec = F.pad(h_vec, (0, padded_in - h_vec.numel()), value=1.0)
            h_groups = (
                h_vec[:padded_in]
                .unsqueeze(0)
                .expand(out_features, padded_in)
                .reshape(num_groups, group_size)
            )
        elif h_vec.ndim == 2:
            if h_vec.shape[1] < padded_in:
                h_vec = F.pad(h_vec, (0, padded_in - h_vec.shape[1]), value=1.0)
            h_groups = h_vec[:, :padded_in].reshape(num_groups, group_size)
        else:
            raise ValueError(f"Expected 1D or 2D act_sq_diag, got shape {tuple(h_vec.shape)}")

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


_TRIT_LUT_CACHE: dict[tuple, torch.Tensor] = {}


def _trit_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """[256, 5] table mapping each packed byte to its 5 trits in {-1, 0, +1}, cached per device/dtype."""
    key = (str(device), dtype)
    lut = _TRIT_LUT_CACHE.get(key)
    if lut is None:
        with torch.inference_mode(False):  # usable later under autograd too
            codes = torch.arange(256, dtype=torch.int32).unsqueeze(-1)
            powers = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32)
            lut = ((codes // powers) % 3 - 1).to(device=device, dtype=dtype)
        _TRIT_LUT_CACHE[key] = lut
    return lut


def _unpack_trits_as(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Unpack [N_groups, 26] bytes into [N_groups, 128] trits of `dtype` with a single table gather."""
    if packed.device.type == "xla":
        # Elementwise base-3 decode: lowers to plain TPU vector ops (no gather), as before the LUT.
        powers = torch.tensor([1, 3, 9, 27, 81], device=packed.device, dtype=torch.int32)
        u5 = (packed.to(torch.int32).unsqueeze(-1) // powers) % 3
        return (u5.reshape(packed.shape[0], TQ1_G128_PACKED_BYTES * 5)[:, :TQ1_G128_GROUP_SIZE] - 1).to(dtype)
    lut = _trit_lut(packed.device, dtype)
    trits = torch.index_select(lut, 0, packed.reshape(-1).to(torch.int32))
    return trits.reshape(packed.shape[0], TQ1_G128_PACKED_BYTES * 5)[:, :TQ1_G128_GROUP_SIZE]


def unpack_trits_tq1_g128(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [N_groups, 26] back to int8 [N_groups, 128] in {-1, 0, +1}."""
    if packed.ndim != 2 or packed.shape[1] != TQ1_G128_PACKED_BYTES:
        raise ValueError(f"Expected shape [N_groups, 26], got {tuple(packed.shape)}")
    return _unpack_trits_as(packed, torch.int8).contiguous()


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
        *,
        random_signs: bool = True,
        sign_scope: str = "tensor",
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
        if self.hadamard_rotation and random_signs:
            tag = sign_tag(self.layer_tag, self.in_features, sign_scope)
            self.register_buffer(
                "signs",
                deterministic_sign_vector(self.in_features, self.seed, tag, dtype=torch.float32),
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
            random_signs=cfg.random_signs,
            sign_scope=cfg.sign_scope,
        ).to(device=device)

        if cfg.hadamard_rotation:
            w_rot = apply_orthogonal_rotation(w.float(), module.signs, block_size=block_size)
        else:
            w_rot = w.float()

        pad = module.padded_in_features - module.in_features
        if (
            os.getenv("Q1MOE_CPP_QUANT") == "1" and device.type == "cpu" and pad == 0
            and cfg.group_size == 128 and cfg.grid_steps == 15 and cfg.alt_iters == 4
            and act_sq_diag is None and linear.bias is None and not cfg.ste_mode
        ):
            from q1moe.export.ctypes_bridge import cpp_pack_g128

            packed, scales = cpp_pack_g128(w_rot)
            module.packed_trits.copy_(packed)
            with torch.no_grad():
                module.scales.copy_(scales)
            return module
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

    @classmethod
    def from_batched_3d(
        cls,
        weights_3d: torch.Tensor,
        cfg: TernaryG128Config,
        layer_tags: List[str],
        act_sq_diags: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> List["TernaryG128Linear"]:
        """Quantize [E, out_features, in_features] in a single batched pass into E modules."""
        if weights_3d.ndim != 3:
            raise ValueError(f"Expected 3D tensor [E, out, in], got {tuple(weights_3d.shape)}")
        num_experts, out_features, in_features = weights_3d.shape
        if len(layer_tags) != num_experts:
            raise ValueError(f"Expected {num_experts} layer_tags, got {len(layer_tags)}")

        from q1moe.quant.hadamard import fast_walsh_hadamard_block

        device = weights_3d.device
        block_size = (
            resolve_hadamard_block_size(in_features, max_block=cfg.group_size)
            if cfg.hadamard_rotation
            else 1
        )
        pad = (cfg.group_size - (in_features % cfg.group_size)) % cfg.group_size
        padded_in = in_features + pad
        groups_per_exp = out_features * (padded_in // cfg.group_size)

        signs_list: Optional[List[torch.Tensor]] = None
        w_f = weights_3d.detach().float()
        if cfg.hadamard_rotation and cfg.random_signs:
            signs_list = [
                deterministic_sign_vector(
                    in_features, cfg.seed, sign_tag(tag, in_features, cfg.sign_scope), device=device, dtype=torch.float32
                )
                for tag in layer_tags
            ]
            signs_mat = torch.stack(signs_list, dim=0)  # [E, in_features]
            w_f = w_f * signs_mat.unsqueeze(1)

        w_rot = fast_walsh_hadamard_block(w_f, block_size=block_size) if cfg.hadamard_rotation else w_f
        w_rot_2d = w_rot.reshape(num_experts * out_features, in_features)

        act_2d: Optional[torch.Tensor] = None
        if act_sq_diags is not None and any(a is not None for a in act_sq_diags):
            rows: List[torch.Tensor] = []
            for a in act_sq_diags:
                h_rot = _rotated_act_diag_approx(a, padded_in, block_size, device)
                if h_rot is None:
                    h_rot = torch.ones((padded_in,), device=device, dtype=torch.float32)
                rows.append(h_rot.unsqueeze(0).expand(out_features, padded_in))
            act_2d = torch.cat(rows, dim=0)

        trits, scales_fp16 = quantize_ternary_g128(
            w_rot_2d,
            group_size=cfg.group_size,
            act_sq_diag=act_2d,
            grid_steps=cfg.grid_steps,
            alt_iters=cfg.alt_iters,
        )
        if pad > 0:
            trits = trits.view(num_experts * out_features, -1)
            trits[:, in_features:] = 0
            trits = trits.view(-1, cfg.group_size)

        packed_all = pack_trits_tq1_g128(trits)
        scales_all = scales_fp16.float()

        modules: List[TernaryG128Linear] = []
        for e_idx in range(num_experts):
            # Allocate module skipping redundant sign generation if signs_list already built
            mod = cls(
                in_features=in_features,
                out_features=out_features,
                bias=False,
                group_size=cfg.group_size,
                hadamard_rotation=cfg.hadamard_rotation,
                block_size=block_size,
                layer_tag=layer_tags[e_idx],
                seed=cfg.seed,
                ste_mode=cfg.ste_mode,
                random_signs=cfg.random_signs,
                sign_scope=cfg.sign_scope,
            ).to(device=device)
            if signs_list is not None and mod.signs is not None:
                mod.signs.copy_(signs_list[e_idx])

            s_i = e_idx * groups_per_exp
            e_i = s_i + groups_per_exp
            mod.packed_trits.copy_(packed_all[s_i:e_i])
            with torch.no_grad():
                mod.scales.copy_(scales_all[s_i:e_i])
            if cfg.ste_mode:
                mod.enable_ste_mode(w_rot[e_idx])
            modules.append(mod)
        return modules

    def enable_ste_mode(self, initial_rotated_weight: Optional[torch.Tensor] = None) -> None:
        """Allocate trainable latent rotated weights for Mode-2 Full STE QAT."""
        if initial_rotated_weight is None:
            initial_rotated_weight = self.dequantize_weight_rot(dtype=torch.float32)
        self.latent_weight = nn.Parameter(initial_rotated_weight.detach().clone().to(self.scales.device))
        self.ste_mode = True

    def disable_ste_mode_and_repack(self) -> None:
        """Pack the trained latent weights with the learned scales and free the latent FP32 tensor."""
        if self.latent_weight is not None:
            with torch.no_grad():
                # Same rounding and scales as the STE forward, so the packed layer equals the trained one.
                trits = self._ste_trits(self._latent_groups(self.latent_weight.detach()))
                self.packed_trits.copy_(pack_trits_tq1_g128(trits.to(torch.int8)))
            self.latent_weight = None
        self.ste_mode = False

    def dequantize_weight_rot(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Unpack trits and multiply by group scales in the rotated basis."""
        trits = _unpack_trits_as(self.packed_trits, dtype)
        w_groups = trits * self.scales.to(dtype)
        w = w_groups.reshape(self.out_features, self.padded_in_features)
        if self.padded_in_features > self.in_features:
            w = w[:, : self.in_features]
        return w

    @torch.no_grad()
    def fit_scales_(self, inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Fit fixed trits to teacher outputs with bounded least-squares updates per output row."""
        x = inputs.float()
        if self.hadamard_rotation:
            x = apply_orthogonal_rotation(x, self.signs, self.block_size)
        x = F.pad(x, (0, self.padded_in_features - self.in_features))
        # Each block contributes one independent term to the original linear projection.
        groups = self.padded_in_features // self.group_size
        x = x.view(len(x), groups, self.group_size).transpose(0, 1)
        w = _unpack_trits_as(self.packed_trits, torch.float32) * self.scales
        w = w.view(self.out_features, groups, self.group_size).permute(1, 2, 0)
        parts = torch.bmm(x, w)  # [groups, tokens, outputs]
        pred = parts.sum(0)
        if self.bias is not None:
            pred += self.bias
        error = target.float() - pred

        # Line search along the energy-preconditioned residual. Select the number of
        # updates per output on the last quarter of the expert's training tokens.
        fit = len(inputs) * 3 // 4
        z = parts[:, :fit]
        energy = z.square().sum(1)
        denom = (energy + energy.mean(0) * 0.1).clamp_min(1e-12)
        delta = best = torch.zeros_like(energy)
        best_error = error[fit:].square().sum(0)
        for _ in range(4):
            direction = (z * error[:fit]).sum(1) / denom
            direction = (delta + direction).clamp_(-0.5, 0.5) - delta
            change = (parts * direction[:, None, :]).sum(0)
            step = (change[:fit] * error[:fit]).sum(0) / change[:fit].square().sum(0).clamp_min(1e-12)
            step.clamp_(0, 1)
            delta = delta + direction * step
            error = error - change * step
            score = error[fit:].square().sum(0)
            improve = score < best_error
            best = torch.where(improve, delta, best)
            best_error = torch.where(improve, score, best_error)
        self.scales.view(self.out_features, groups).mul_(1.0 + best.T)
        return pred + (parts * best[:, None, :]).sum(0)

    def _latent_groups(self, w_rot: torch.Tensor) -> torch.Tensor:
        pad = self.padded_in_features - self.in_features
        w_pad = F.pad(w_rot, (0, pad)) if pad > 0 else w_rot
        return w_pad.reshape(self.num_groups, self.group_size)

    def _ste_trits(self, w_groups: torch.Tensor) -> torch.Tensor:
        scales = self.scales.detach()
        safe_scale = torch.where(scales.abs() > 1e-8, scales, torch.ones_like(scales))
        return torch.clamp(torch.round(w_groups.detach() / safe_scale), -1.0, 1.0)

    def _ste_quantize_weight_rot(self, w_rot: torch.Tensor) -> torch.Tensor:
        w_groups = self._latent_groups(w_rot)
        # Value = trits * scales. Gradients: straight-through to the latent weights, trits to the scales.
        w_q = self._ste_trits(w_groups) * self.scales + (w_groups - w_groups.detach())
        w_q = w_q.reshape(self.out_features, self.padded_in_features)
        return w_q[:, : self.in_features] if self.padded_in_features > self.in_features else w_q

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


def pack_ternary_layer_bytes(layer: "TernaryG128Linear") -> np.ndarray:
    """Serialize a layer as contiguous TQ1 blocks [num_groups, 28]: FP16 scale + packed trits."""
    scales_f16 = layer.scales.detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(-1, TQ1_G128_SCALE_BYTES)
    qs_u8 = layer.packed_trits.detach().cpu().numpy().reshape(-1, TQ1_G128_PACKED_BYTES)
    blocks = np.concatenate([scales_f16, qs_u8], axis=1)
    return np.ascontiguousarray(blocks, dtype=np.uint8)
