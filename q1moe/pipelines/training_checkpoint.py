"""Atomic checkpoints for a single training run."""

from __future__ import annotations

import errno
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn

from q1moe.config import Q1MoEConfig
from q1moe.device import import_torch_xla
from q1moe.models.tc_router import Q1MoESparseBlock
from q1moe.pipelines.teacher_cache import TeacherDistillationCache
from q1moe.quant.ternary_g128 import TernaryG128Linear


def check_checkpoint_path(path: str | Path | None, resume: bool) -> Path | None:
    if path is None:
        if resume:
            raise ValueError("Resuming requires a training checkpoint path.")
        return None
    path = Path(path)
    if resume and not path.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {path}")
    if not resume and path.exists():
        raise FileExistsError(f"Training checkpoint exists: {path}. Use --resume-training or a different output path.")
    return path


def _cache_fingerprint(cache: TeacherDistillationCache) -> str:
    digest = hashlib.sha256(repr(cache.baseline_ppl).encode())
    for tensor in (cache.input_ids, cache.attention_mask, cache.topk_logits, cache.topk_indices,
                   cache.topk_mass, cache.sequence_nll):
        if tensor is None:
            continue  # Preserve fingerprints for older caches.
        digest.update(repr((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.detach().contiguous().numpy().reshape(-1))
    return digest.hexdigest()


def _rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    elif device.type == "xla":
        _, xm = import_torch_xla()
        state["accelerator"] = xm.get_rng_state(str(device))
    return state


def restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"])
    elif device.type == "xla":
        _, xm = import_torch_xla()
        xm.set_rng_state(state["accelerator"], str(device))


def restore_training_model(state: dict[str, Any], model: nn.Module, cfg: Q1MoEConfig) -> None:
    weights = state["model"]
    for name, module in model.named_modules():
        if isinstance(module, TernaryG128Linear):
            prefix = f"{name}." if name else ""
            latent = weights.get(f"{prefix}latent_weight")
            # Converted checkpoints do not allocate the trainable STE weights.
            if latent is None:
                module.latent_weight = None
            elif module.latent_weight is None:
                module.latent_weight = nn.Parameter(torch.empty_like(latent, device=module.scales.device))
            module.ste_mode = latent is not None
        elif isinstance(module, Q1MoESparseBlock):
            module.odp_threshold = state["odp_thresholds"][name]
    model.load_state_dict(weights, strict=True)
    model.train(state["model_training"])
    vars(cfg).update(vars(Q1MoEConfig.from_dict(state["config"])))


class TrainingCheckpoint:
    def __init__(self, path: Path, kind: str, cache: TeacherDistillationCache) -> None:
        self.path = path
        self.kind = kind
        self.cache_fingerprint = _cache_fingerprint(cache)

    def load(self, device: torch.device) -> dict[str, Any]:
        state = torch.load(self.path, map_location="cpu", weights_only=True, mmap=True)
        if state.get("version") != 1 or state.get("kind") != self.kind:
            raise ValueError(f"Incompatible {self.kind} training checkpoint: {self.path}")
        if state["cache_fingerprint"] != self.cache_fingerprint:
            raise ValueError("Teacher cache differs from the saved run. Use the original cache.")
        if state["device_type"] != device.type:
            raise ValueError(f"Resume requires the original device type ({state['device_type']}), not {device.type}.")
        return state

    def save(self, model: nn.Module, cfg: Q1MoEConfig, **progress: Any) -> None:
        device = next(model.parameters()).device
        state = {
            **progress,
            "version": 1,
            "kind": self.kind,
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "model_training": model.training,
            "odp_thresholds": {
                name: mod.odp_threshold for name, mod in model.named_modules() if isinstance(mod, Q1MoESparseBlock)
            },
            "device_type": device.type,
            "cache_fingerprint": self.cache_fingerprint,
            "rng": _rng_state(device),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=f".{self.path.name}.", suffix=".tmp", delete=False) as f:
                temporary = Path(f.name)
                if device.type == "xla":
                    # Save CPU tensors, not NumPy-backed XLA serialization.
                    _, xm = import_torch_xla()
                    xm.save(state, f, master_only=False)
                else:
                    torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, self.path)
            if os.name == "posix":
                fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                        raise
                finally:
                    os.close(fd)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
