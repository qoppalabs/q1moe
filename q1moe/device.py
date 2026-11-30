"""Device resolution and torch_xla (TPU) execution helpers for Q1MoE."""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import torch


def _import_torch_xla() -> Tuple[Any, Any]:
    """Import torch_xla and xla_model if available, else return (None, None)."""
    try:
        import torch_xla  # type: ignore[import-not-found]
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        return torch_xla, xm
    except ImportError:
        return None, None


def is_xla_device(dev: Optional[Union[str, torch.device]]) -> bool:
    """Return True if dev refers to an XLA/TPU device."""
    if dev is None:
        return False
    if isinstance(dev, torch.device):
        return dev.type == "xla"
    spec = str(dev).strip().lower()
    return spec in {"tpu", "xla"} or spec.startswith(("tpu:", "xla:"))


def _get_xla_device() -> torch.device:
    torch_xla, xm = _import_torch_xla()
    if torch_xla is None and xm is None:
        raise RuntimeError(
            "TPU requested (--device tpu/xla), but 'torch_xla' is not installed. "
            "Select a Google Colab TPU runtime with torch_xla installed."
        )
    if torch_xla is not None and hasattr(torch_xla, "device"):
        return torch_xla.device()
    return xm.xla_device()


def resolve_device(device_spec: Optional[Union[str, torch.device]] = "auto") -> torch.device:
    """Resolve 'auto', 'tpu', 'xla', 'cuda', 'mps', or 'cpu' into a torch.device."""
    if isinstance(device_spec, torch.device):
        return device_spec
    spec = "auto" if device_spec is None else str(device_spec).strip()
    low = spec.lower()

    if low == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        torch_xla, xm = _import_torch_xla()
        if torch_xla is not None or xm is not None:
            return _get_xla_device()
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if low in {"tpu", "xla"} or low.startswith(("tpu:", "xla:")):
        return _get_xla_device()

    return torch.device(spec)


def safetensors_open_device(dev: Union[str, torch.device]) -> str:
    """Return a device string accepted by safetensors.safe_open ('cuda*' or 'cpu')."""
    if isinstance(dev, torch.device):
        if dev.type == "cuda":
            return str(dev)
        return "cpu"
    spec = str(dev).strip()
    low = spec.lower()
    if low == "cuda" or low.startswith("cuda:"):
        return spec
    return "cpu"


def mark_step_if_xla(dev: Optional[Union[str, torch.device]] = None) -> None:
    """Flush pending lazy XLA graphs when executing on a TPU/XLA device."""
    if not is_xla_device(dev):
        return
    torch_xla, xm = _import_torch_xla()
    if torch_xla is not None and hasattr(torch_xla, "sync"):
        torch_xla.sync()
    elif xm is not None:
        xm.mark_step()


def optimizer_step(optimizer: torch.optim.Optimizer, dev: Union[str, torch.device]) -> None:
    """Run xm.optimizer_step on XLA/TPU or standard optimizer.step() otherwise."""
    if is_xla_device(dev):
        _torch_xla, xm = _import_torch_xla()
        if xm is not None:
            xm.optimizer_step(optimizer, barrier=True)
            return
    optimizer.step()
    mark_step_if_xla(dev)


def empty_device_cache(dev: Optional[Union[str, torch.device]] = None) -> None:
    """Release cached device memory on CUDA or flush XLA graph execution on TPU."""
    if is_xla_device(dev):
        mark_step_if_xla(dev)
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
