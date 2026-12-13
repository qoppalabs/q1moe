"""GGML Q4_0 for frozen dense matrices. Each 32 weights share one signed FP16 scale."""

import numpy as np
import torch


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.reshape(-1, 32).float()
    peak = rows.gather(1, rows.abs().argmax(1, keepdim=True))
    scale = peak / -8
    codes = (rows / scale.masked_fill(scale == 0, 1) + 8.5).clamp_(0, 15).byte()
    return scale.half(), codes


@torch.no_grad()
def round_q4_0_(weight: torch.Tensor) -> None:
    """Expose the same quantization error to distillation as to inference."""
    if weight.shape[-1] % 32:
        raise ValueError("Q4_0 requires input width divisible by 32.")
    for part in weight.split(1024):
        scale, codes = _quantize(part)
        part.copy_(((codes.float() - 8) * scale).reshape_as(part))


def pack_q4_0(weight: torch.Tensor) -> bytes:
    if weight.shape[-1] % 32:
        raise ValueError("Q4_0 requires input width divisible by 32.")
    result = bytearray()
    for part in weight.detach().split(1024):
        scale, codes = _quantize(part)
        pairs = codes[:, :16] | (codes[:, 16:] << 4)
        result.extend(torch.cat((scale.view(torch.uint8), pairs), 1).cpu().numpy().tobytes())
    return bytes(result)


def unpack_q4_0(blocks: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    out = np.empty((len(blocks), 32), dtype=np.float16)
    for i in range(0, len(blocks), 65536):
        chunk = blocks[i : i + 65536]
        scale = chunk[:, :2].view(np.float16).astype(np.float32)
        pairs = chunk[:, 2:]
        rows = out[i : i + len(chunk)]
        rows[:, :16] = ((pairs & 15).astype(np.float32) - 8) * scale
        rows[:, 16:] = ((pairs >> 4).astype(np.float32) - 8) * scale
    return out.reshape(shape)
