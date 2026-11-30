"""Disk-backed top-M teacher distillation cache to avoid teacher/student VRAM co-residency."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1moe.device import mark_step_if_xla, resolve_device


class TeacherDistillationCache:
    """Stores calibration input_ids, attention_masks, top-M teacher logits, and baseline PPL."""

    def __init__(
        self,
        input_ids: torch.Tensor,
        topk_logits: torch.Tensor,
        topk_indices: torch.Tensor,
        baseline_ppl: float,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> None:
        self.input_ids = input_ids.cpu().long()
        self.attention_mask = (
            attention_mask.cpu().long()
            if attention_mask is not None
            else torch.ones_like(self.input_ids, dtype=torch.long)
        )
        self.topk_logits = topk_logits.cpu().half()
        self.topk_indices = topk_indices.cpu().int()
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
                logits = outputs.logits  # [B, T, V]
                k = min(int(topk), logits.shape[-1])
                vals, idx = torch.topk(logits, k=k, dim=-1)

                loss_t = None
                shift_toks_t = None
                if ids.shape[1] > 1:
                    shift_logits = logits[:, :-1, :].float()
                    shift_mask = mask[:, 1:].bool()
                    shift_labels = torch.where(
                        shift_mask,
                        ids[:, 1:].long(),
                        torch.full_like(ids[:, 1:].long(), -100),
                    )
                    loss_t = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    shift_toks_t = shift_mask.sum()

                mark_step_if_xla(target_dev)
                if loss_t is not None and shift_toks_t is not None:
                    total_nll += float(loss_t.item())
                    total_tokens += int(shift_toks_t.item())

                all_ids.append(ids.cpu())
                all_masks.append(mask.cpu())
                all_vals.append(vals.half().cpu())
                all_idx.append(idx.int().cpu())

        if was_training:
            teacher_model.train()

        baseline_ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
        return cls(
            input_ids=torch.cat(all_ids, dim=0),
            topk_logits=torch.cat(all_vals, dim=0),
            topk_indices=torch.cat(all_idx, dim=0),
            baseline_ppl=baseline_ppl,
            attention_mask=torch.cat(all_masks, dim=0),
        )

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        n = self.num_sequences
        perm = torch.randperm(n) if shuffle else torch.arange(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            yield self.input_ids[idx], self.topk_logits[idx], self.topk_indices[idx]

    def iter_masked_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        n = self.num_sequences
        perm = torch.randperm(n) if shuffle else torch.arange(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            yield self.input_ids[idx], self.attention_mask[idx], self.topk_logits[idx], self.topk_indices[idx]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "input_ids": self.input_ids,
                "attention_mask": self.attention_mask,
                "topk_logits": self.topk_logits,
                "topk_indices": self.topk_indices,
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
            baseline_ppl=float(payload["baseline_ppl"]),
            attention_mask=payload.get("attention_mask"),
        )
