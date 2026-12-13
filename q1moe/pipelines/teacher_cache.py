"""Disk-backed top-M teacher distillation cache to avoid teacher/student VRAM co-residency."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import torch
import torch.nn as nn

from q1moe.device import mark_step_if_xla, resolve_device
from q1moe.losses.moe_losses import perplexity_from_nll, shifted_ce_sum


def topk_logits_and_ce(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Top-M teacher logits/indices for one batch, plus summed next-token CE and its token count."""
    k = min(int(topk), logits.shape[-1])
    vals, idx = torch.topk(logits, k=k, dim=-1)
    if input_ids.shape[1] <= 1:
        return vals, idx, None, None
    loss_sum, token_count = shifted_ce_sum(logits, input_ids, attention_mask)
    return vals, idx, loss_sum, token_count


def topk_probability_mass(logits: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    """Fraction of the teacher's probability covered by the cached tokens at temperature 1."""
    return (vals.float().logsumexp(-1) - logits.float().logsumexp(-1)).exp().clamp_max(1.0)


class TeacherDistillationCache:
    """Stores calibration input_ids, attention_masks, top-M teacher logits, and baseline PPL."""

    def __init__(
        self,
        input_ids: torch.Tensor,
        topk_logits: torch.Tensor,
        topk_indices: torch.Tensor,
        baseline_ppl: float,
        attention_mask: Optional[torch.Tensor] = None,
        topk_mass: Optional[torch.Tensor] = None,
    ) -> None:
        self.input_ids = input_ids.cpu().long()
        self.attention_mask = (
            attention_mask.cpu().long()
            if attention_mask is not None
            else torch.ones_like(self.input_ids, dtype=torch.long)
        )
        self.topk_logits = topk_logits.cpu().half()
        self.topk_indices = topk_indices.cpu().int()
        self.topk_mass = topk_mass.cpu().float() if topk_mass is not None else None
        self.baseline_ppl = float(baseline_ppl)

    @property
    def num_sequences(self) -> int:
        return int(self.input_ids.shape[0])

    @classmethod
    def build_from_model(
        cls,
        teacher_model: nn.Module,
        batches: List[torch.Tensor],
        topk: int = 128,
        device: Optional[str] = None,
        calibration_masks: Optional[List[torch.Tensor]] = None,
    ) -> "TeacherDistillationCache":
        """Run a no-grad forward pass on teacher_model and cache sparse top-K logits."""
        was_training = teacher_model.training
        teacher_model.eval()
        target_dev = resolve_device(device) if device is not None else next(teacher_model.parameters()).device

        all_ids: List[torch.Tensor] = []
        all_masks: List[torch.Tensor] = []
        all_vals: List[torch.Tensor] = []
        all_idx: List[torch.Tensor] = []
        all_mass: List[torch.Tensor] = []
        total_nll = 0.0
        total_tokens = 0

        with torch.no_grad():
            for b_i, batch in enumerate(batches):
                ids = batch.to(target_dev)
                mask = (
                    calibration_masks[b_i].to(target_dev)
                    if calibration_masks is not None
                    else torch.ones_like(ids, dtype=torch.long)
                )
                outputs = teacher_model(input_ids=ids, attention_mask=mask, use_cache=False)
                vals, idx, loss_t, shift_toks_t = topk_logits_and_ce(outputs.logits, ids, mask, topk)
                mass = topk_probability_mass(outputs.logits, vals)

                mark_step_if_xla(target_dev)
                if loss_t is not None and shift_toks_t is not None:
                    total_nll += float(loss_t.item())
                    total_tokens += int(shift_toks_t.item())

                all_ids.append(ids.cpu())
                all_masks.append(mask.cpu())
                all_vals.append(vals.half().cpu())
                all_idx.append(idx.int().cpu())
                all_mass.append(mass.cpu())

        if was_training:
            teacher_model.train()

        baseline_ppl = perplexity_from_nll(total_nll, total_tokens)
        return cls(
            input_ids=torch.cat(all_ids, dim=0),
            topk_logits=torch.cat(all_vals, dim=0),
            topk_indices=torch.cat(all_idx, dim=0),
            topk_mass=torch.cat(all_mass, dim=0),
            baseline_ppl=baseline_ppl,
            attention_mask=torch.cat(all_masks, dim=0),
        )

    def iter_masked_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        n = self.num_sequences
        perm = torch.randperm(n) if shuffle else torch.arange(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            yield self.masked_batch(idx)

    def masked_batch(self, indices: torch.Tensor | slice) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.input_ids[indices], self.attention_mask[indices], self.topk_logits[indices], self.topk_indices[indices]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "input_ids": self.input_ids,
                "attention_mask": self.attention_mask,
                "topk_logits": self.topk_logits,
                "topk_indices": self.topk_indices,
                "topk_mass": self.topk_mass,
                "baseline_ppl": self.baseline_ppl,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "TeacherDistillationCache":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(
            input_ids=payload["input_ids"],
            topk_logits=payload["topk_logits"],
            topk_indices=payload["topk_indices"],
            topk_mass=payload.get("topk_mass"),
            baseline_ppl=float(payload["baseline_ppl"]),
            attention_mask=payload.get("attention_mask"),
        )
