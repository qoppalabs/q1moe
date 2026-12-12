"""Pure-Python GGUF v3 binary writer/reader: ternary experts as PTQ1_0 (q1moe_native) or FP16 (stock_compat)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from q1moe.config import Q1MoEConfig
from q1moe.export.ptq1 import ptq1_to_tq1, tq1_to_ptq1
from q1moe.models.inspector import find_decoder_layers
from q1moe.models.tc_router import Q1MoESparseBlock
from q1moe.quant.hadamard import apply_inverse_orthogonal_rotation
from q1moe.quant.q4_0 import pack_q4_0, unpack_q4_0
from q1moe.quant.ternary_g128 import TQ1_G128_TOTAL_BYTES_PER_GROUP, TernaryG128Linear, pack_ternary_layer_bytes

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
DENSE_FFN_PROJECTIONS = (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down"))

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_I32 = 26
# Ternary g128 (1.75 bpw, 28 bytes / 128 weights) is written as PrismML llama.cpp's PTQ1_0: the same trits and
# fp16 scale in its byte layout (q1moe.export.ptq1). Files from before used a private id 41, which upstream
# llama.cpp has since given to Q1_0; the reader still accepts them.
GGML_TYPE_PTQ1_0 = 143
GGML_TYPE_TQ1_G128 = GGML_TYPE_PTQ1_0  # the native ternary type of new files
GGML_TYPE_TQ1_G128_LEGACY = 41
TERNARY_TYPES = (GGML_TYPE_PTQ1_0, GGML_TYPE_TQ1_G128_LEGACY)


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _unpack_string(buf: bytes, offset: int) -> Tuple[str, int]:
    (length,) = struct.unpack_from("<Q", buf, offset)
    offset += 8
    val = buf[offset : offset + length].decode("utf-8")
    return val, offset + length


@dataclass
class _TensorRecord:
    name: str
    dims_ggml: Tuple[int, ...]  # reversed from PyTorch shape
    ggml_type: int
    data: Union[bytes, Callable[[], bytes]]  # callables are serialized only while writing
    nbytes: int
    offset: int = 0


class GGUFWriter:
    """Zero-dependency GGUF v3 serializer."""

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> None:
        self.alignment = int(alignment)
        self.metadata: List[Tuple[str, int, Any]] = []
        self.tensors: List[_TensorRecord] = []

    def add_uint32(self, key: str, val: int) -> None:
        self.metadata.append((key, GGUF_TYPE_UINT32, int(val)))

    def add_float32(self, key: str, val: float) -> None:
        self.metadata.append((key, GGUF_TYPE_FLOAT32, float(val)))

    def add_bool(self, key: str, val: bool) -> None:
        self.metadata.append((key, GGUF_TYPE_BOOL, bool(val)))

    def add_string(self, key: str, val: str) -> None:
        self.metadata.append((key, GGUF_TYPE_STRING, str(val)))

    def add_string_array(self, key: str, vals: List[str]) -> None:
        self.metadata.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [str(v) for v in vals])))

    def add_float32_array(self, key: str, vals: List[float]) -> None:
        self.metadata.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, [float(v) for v in vals])))

    def add_tensor(
        self,
        name: str,
        shape_pt: Tuple[int, ...],
        ggml_type: int,
        raw_bytes: Union[bytes, Callable[[], bytes]],
        nbytes: Optional[int] = None,
    ) -> None:
        """Queue a tensor. Pass a callable plus `nbytes` to serialize it lazily during write()."""
        if callable(raw_bytes):
            if nbytes is None:
                raise ValueError(f"Lazy tensor {name} needs an explicit nbytes.")
        else:
            nbytes = len(raw_bytes)
        dims_ggml = tuple(int(d) for d in reversed(shape_pt))
        self.tensors.append(
            _TensorRecord(name=name, dims_ggml=dims_ggml, ggml_type=int(ggml_type), data=raw_bytes, nbytes=int(nbytes))
        )

    def _encode_kv(self, key: str, vtype: int, val: Any) -> bytes:
        out = bytearray(_pack_string(key))
        out.extend(struct.pack("<I", vtype))
        if vtype == GGUF_TYPE_UINT32:
            out.extend(struct.pack("<I", val))
        elif vtype == GGUF_TYPE_INT32:
            out.extend(struct.pack("<i", val))
        elif vtype == GGUF_TYPE_FLOAT32:
            out.extend(struct.pack("<f", val))
        elif vtype == GGUF_TYPE_BOOL:
            out.extend(struct.pack("<?", val))
        elif vtype == GGUF_TYPE_STRING:
            out.extend(_pack_string(val))
        elif vtype == GGUF_TYPE_ARRAY:
            elem_type, elems = val
            out.extend(struct.pack("<IQ", elem_type, len(elems)))
            for elem in elems:
                if elem_type == GGUF_TYPE_STRING:
                    out.extend(_pack_string(elem))
                elif elem_type == GGUF_TYPE_FLOAT32:
                    out.extend(struct.pack("<f", elem))
                else:
                    raise ValueError(f"Unsupported GGUF array element type {elem_type}")
        else:
            raise ValueError(f"Unsupported GGUF metadata type {vtype}")
        return bytes(out)

    def write(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Compute aligned offsets inside data section
        cur_off = 0
        for rec in self.tensors:
            rec.offset = cur_off
            rem = rec.nbytes % self.alignment
            cur_off += rec.nbytes + ((self.alignment - rem) if rem else 0)

        header = bytearray()
        header.extend(GGUF_MAGIC)
        header.extend(struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.metadata)))
        for key, vtype, val in self.metadata:
            header.extend(self._encode_kv(key, vtype, val))

        for rec in self.tensors:
            header.extend(_pack_string(rec.name))
            header.extend(struct.pack("<I", len(rec.dims_ggml)))
            for d in rec.dims_ggml:
                header.extend(struct.pack("<Q", d))
            header.extend(struct.pack("<IQ", rec.ggml_type, rec.offset))

        pad_len = (self.alignment - (len(header) % self.alignment)) % self.alignment
        header.extend(b"\x00" * pad_len)

        # Stream tensor data one record at a time so peak RAM stays ~one tensor, not the whole file.
        with open(out_path, "wb") as f:
            f.write(header)
            for rec in self.tensors:
                data = rec.data() if callable(rec.data) else rec.data
                if len(data) != rec.nbytes:
                    raise ValueError(f"Tensor {rec.name}: expected {rec.nbytes} bytes, got {len(data)}.")
                f.write(data)
                del data
                rem = rec.nbytes % self.alignment
                if rem:
                    f.write(b"\x00" * (self.alignment - rem))
        return out_path


@dataclass
class GGUFTensorMeta:
    name: str
    dims_ggml: Tuple[int, ...]
    ggml_type: int
    offset: int


class GGUFReader:
    """Minimal GGUF v3 parser for verifying exported models."""

    def __init__(self, path: str | Path, *, cpp: bool = False) -> None:
        import mmap

        self.path = Path(path)
        self.cpp = cpp
        self._fh = open(self.path, "rb")
        raw = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._raw = raw
        if raw[:4] != GGUF_MAGIC:
            raise ValueError("Invalid GGUF magic header.")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
        self.version = int(version)
        pos = 4 + 4 + 8 + 8
        self.metadata: Dict[str, Any] = {}
        for _ in range(n_kv):
            key, pos = _unpack_string(raw, pos)
            (vtype,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            val, pos = self._decode_val(raw, pos, vtype)
            self.metadata[key] = val

        self.tensors: Dict[str, GGUFTensorMeta] = {}
        for _ in range(n_tensors):
            name, pos = _unpack_string(raw, pos)
            (n_dims,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            dims = struct.unpack_from(f"<{n_dims}Q", raw, pos)
            pos += 8 * n_dims
            ggml_type, offset = struct.unpack_from("<IQ", raw, pos)
            pos += 12
            self.tensors[name] = GGUFTensorMeta(name=name, dims_ggml=dims, ggml_type=int(ggml_type), offset=int(offset))

        align = int(self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        self.data_start = pos + ((align - (pos % align)) % align)

    def close(self) -> None:
        try:
            self._raw.close()
        except BufferError:
            pass  # numpy views still alive; the mmap is released when they are garbage-collected
        self._fh.close()

    def tensor_shape(self, name: str) -> Tuple[int, ...]:
        """PyTorch-order shape (reverse of stored ggml dims)."""
        return tuple(int(d) for d in reversed(self.tensors[name].dims_ggml))

    def q4_blocks(self, name: str) -> np.ndarray:
        meta = self.tensors[name]
        shape = self.tensor_shape(name)
        if meta.ggml_type != GGML_TYPE_Q4_0 or shape[-1] % 32:
            raise ValueError(f"Expected aligned Q4_0 tensor {name}")
        return np.frombuffer(self._raw, dtype=np.uint8, count=int(np.prod(shape)) // 32 * 18,
                             offset=self.data_start + meta.offset).reshape(-1, 18)

    def read_tensor(self, name: str) -> np.ndarray:
        """Return tensor data (memory-mapped for dense F32/F16, expanded to F16 for Q4_0).

        F32/F16 -> float arrays in PyTorch shape; ternary (PTQ1_0 or legacy TQ1_G128) -> uint8 [groups, 28] TQ1_G128
        blocks (fp16 scale + 26 packed bytes; PTQ1_0 is transcoded, so that one is a copy), groups = numel / 128.
        """
        meta = self.tensors[name]
        shape = self.tensor_shape(name)
        n = int(np.prod(shape))
        off = self.data_start + meta.offset
        if meta.ggml_type == GGML_TYPE_F32:
            return np.frombuffer(self._raw, dtype=np.float32, count=n, offset=off).reshape(shape)
        if meta.ggml_type == GGML_TYPE_F16:
            return np.frombuffer(self._raw, dtype=np.float16, count=n, offset=off).reshape(shape)
        if meta.ggml_type == GGML_TYPE_Q4_0:
            return unpack_q4_0(self.q4_blocks(name), shape)
        if meta.ggml_type == GGML_TYPE_I32:
            return np.frombuffer(self._raw, dtype=np.int32, count=n, offset=off).reshape(shape)
        if meta.ggml_type in TERNARY_TYPES:
            groups = n // 128
            flat = np.frombuffer(self._raw, dtype=np.uint8, count=groups * TQ1_G128_TOTAL_BYTES_PER_GROUP, offset=off)
            blocks = flat.reshape(groups, 28)
            if self.cpp and meta.ggml_type == GGML_TYPE_PTQ1_0:
                from q1moe.export.ctypes_bridge import load_q1moe_cpp_lib

                result = np.empty_like(blocks)
                load_q1moe_cpp_lib().q1moe_from_ptq1(blocks.ctypes.data, result.ctypes.data, groups)
                return result
            return ptq1_to_tq1(blocks) if meta.ggml_type == GGML_TYPE_PTQ1_0 else blocks
        raise ValueError(f"Unsupported ggml type {meta.ggml_type} for tensor {name}")

    def _decode_val(self, raw: bytes, pos: int, vtype: int) -> Tuple[Any, int]:
        if vtype == GGUF_TYPE_UINT32:
            (v,) = struct.unpack_from("<I", raw, pos)
            return int(v), pos + 4
        if vtype == GGUF_TYPE_INT32:
            (v,) = struct.unpack_from("<i", raw, pos)
            return int(v), pos + 4
        if vtype == GGUF_TYPE_FLOAT32:
            (v,) = struct.unpack_from("<f", raw, pos)
            return float(v), pos + 4
        if vtype == GGUF_TYPE_BOOL:
            (v,) = struct.unpack_from("<?", raw, pos)
            return bool(v), pos + 1
        if vtype == GGUF_TYPE_STRING:
            return _unpack_string(raw, pos)
        if vtype == GGUF_TYPE_ARRAY:
            elem_type, count = struct.unpack_from("<IQ", raw, pos)
            pos += 12
            arr = []
            for _ in range(count):
                v, pos = self._decode_val(raw, pos, elem_type)
                arr.append(v)
            return arr, pos
        if vtype == GGUF_TYPE_UINT64:
            (v,) = struct.unpack_from("<Q", raw, pos)
            return int(v), pos + 8
        raise ValueError(f"Unsupported GGUF metadata value type {vtype}")


def _tensor_to_f16_bytes(t: torch.Tensor) -> bytes:
    return np.ascontiguousarray(t.detach().cpu().to(torch.float16).numpy()).tobytes()


def _tensor_to_f32_bytes(t: torch.Tensor) -> bytes:
    return np.ascontiguousarray(t.detach().cpu().float().numpy()).tobytes()


def _unrotate_ternary_to_f16_bytes(layer: TernaryG128Linear) -> bytes:
    w_rot = layer.dequantize_weight_rot(dtype=torch.float32)
    if layer.hadamard_rotation:
        w = apply_inverse_orthogonal_rotation(w_rot, layer.signs, block_size=layer.block_size)
    else:
        w = w_rot
    return _tensor_to_f16_bytes(w)


def _linear_to_f16_bytes(lin: torch.nn.Module) -> bytes:
    return _unrotate_ternary_to_f16_bytes(lin) if isinstance(lin, TernaryG128Linear) else _tensor_to_f16_bytes(lin.weight)


def _zero_tq1_bytes(num_groups: int) -> bytes:
    """Placeholder ternary blocks (PTQ1_0) for a dense expert's slot: scale 0, all trits 0."""
    blocks = np.full((num_groups, TQ1_G128_TOTAL_BYTES_PER_GROUP), 121, dtype=np.uint8)
    blocks[:, :2] = 0
    return tq1_to_ptq1(blocks).tobytes()


def _ptq1_layer_bytes(layer: TernaryG128Linear) -> bytes:
    return tq1_to_ptq1(pack_ternary_layer_bytes(layer)).tobytes()


def export_q1moe_to_gguf(
    model: torch.nn.Module,
    cfg: Q1MoEConfig,
    output_path: str | Path,
    mode: str = "q1moe_native",
) -> Path:
    """Export a converted Q1MoE model into GGUF v3 (native TQ1_G128 or stock_compat FP16).

    Layers still holding STE latent weights are repacked in place first (packed_trits would be stale).
    """
    if mode not in {"q1moe_native", "stock_compat"}:
        raise ValueError(f"mode must be 'q1moe_native' or 'stock_compat', got {mode}")
    for mod in model.modules():
        if isinstance(mod, TernaryG128Linear) and mod.latent_weight is not None:
            mod.disable_ste_mode_and_repack()

    writer = GGUFWriter()
    hf_cfg = getattr(model, "config", None)
    arch = "qwen2moe"
    if hf_cfg is not None and "mixtral" in str(getattr(hf_cfg, "model_type", "")).lower():
        arch = "llama"

    layers = find_decoder_layers(model)
    first_moe = next((m for m in model.modules() if isinstance(m, Q1MoESparseBlock)), None)
    if first_moe is None:
        raise ValueError("Model contains no converted Q1MoESparseBlock modules.")

    writer.add_string("general.architecture", arch)
    writer.add_string("general.name", cfg.base_model_id)
    writer.add_uint32(f"{arch}.block_count", len(layers))
    writer.add_uint32(f"{arch}.embedding_length", first_moe.hidden_size)
    writer.add_uint32(f"{arch}.expert_count", first_moe.gate.num_ffn_experts)
    writer.add_uint32(f"{arch}.expert_used_count", first_moe.gate.top_k)

    # Q1MoE custom metadata for patched llama.cpp
    writer.add_string("q1moe.version", "0.1.0")
    writer.add_string("q1moe.export_mode", mode)
    if cfg.ternary.routed_width is not None:
        writer.add_uint32("q1moe.routed_width", first_moe.experts[0].gate_proj.out_features)
    writer.add_uint32("q1moe.hadamard_block_size", cfg.ternary.group_size if cfg.ternary.hadamard_rotation else 1)
    writer.add_uint32("q1moe.hadamard_seed", cfg.ternary.seed & 0xFFFFFFFF)
    writer.add_bool("q1moe.random_signs", cfg.ternary.random_signs)
    writer.add_string("q1moe.sign_scope", cfg.ternary.sign_scope)
    writer.add_uint32("q1moe.zero_expert_count", first_moe.gate.num_zero_experts)
    writer.add_string_array("q1moe.zero_expert_types", first_moe.zero_expert_types)
    writer.add_bool("q1moe.tc_moe_enabled", first_moe.gate.tc_enabled)
    writer.add_bool("q1moe.gating_residuals", cfg.moe_pp.gating_residuals)
    writer.add_bool("q1moe.norm_topk_prob", first_moe.gate.norm_topk_prob)
    # Per-layer ODP thresholds tuned by Auto-Feedback (0.0 = no pruning / no MoE in that layer).
    odp_by_layer = {m.layer_idx: m.odp_threshold for m in model.modules() if isinstance(m, Q1MoESparseBlock)}
    writer.add_float32_array("q1moe.odp_thresholds", [odp_by_layer.get(i, 0.0) for i in range(len(layers))])

    def add_dense(name: str, weight: torch.Tensor) -> None:
        q4 = cfg.ternary.q4_dense and mode == "q1moe_native"
        encode = pack_q4_0 if q4 else _tensor_to_f16_bytes
        writer.add_tensor(
            name, tuple(weight.shape), GGML_TYPE_Q4_0 if q4 else GGML_TYPE_F16,
            lambda: encode(weight), nbytes=weight.numel() // 32 * 18 if q4 else weight.numel() * 2,
        )

    # Export embeddings & lm_head
    inner = getattr(model, "model", model)
    if hasattr(inner, "embed_tokens"):
        add_dense("token_embd.weight", inner.embed_tokens.weight)
    if hasattr(inner, "norm"):
        writer.add_tensor("output_norm.weight", tuple(inner.norm.weight.shape), GGML_TYPE_F32, _tensor_to_f32_bytes(inner.norm.weight))
    head = getattr(model, "lm_head", None)
    if isinstance(head, TernaryG128Linear) and mode == "q1moe_native":
        writer.add_tensor(
            "output.weight",
            (head.out_features, head.in_features),
            GGML_TYPE_TQ1_G128,
            lambda p=head: _ptq1_layer_bytes(p),
            nbytes=head.num_groups * TQ1_G128_TOTAL_BYTES_PER_GROUP,
        )
    elif isinstance(head, torch.nn.Linear):
        add_dense("output.weight", head.weight)
    elif head is not None:
        shape = (head.out_features, head.in_features)
        writer.add_tensor(
            "output.weight", shape, GGML_TYPE_F16, lambda p=head: _linear_to_f16_bytes(p), nbytes=shape[0] * shape[1] * 2
        )

    # Export per-layer tensors
    for l_idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for hf_name, gguf_name in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                proj = getattr(attn, hf_name, None)
                if isinstance(proj, TernaryG128Linear) and mode == "q1moe_native":
                    # Ternary attention stays 1.75 bpw (PTQ1_0); stock_compat unrotates it to F16.
                    writer.add_tensor(
                        f"blk.{l_idx}.{gguf_name}.weight",
                        (proj.out_features, proj.in_features),
                        GGML_TYPE_TQ1_G128,
                        lambda p=proj: _ptq1_layer_bytes(p),
                        nbytes=proj.num_groups * TQ1_G128_TOTAL_BYTES_PER_GROUP,
                    )
                elif isinstance(proj, torch.nn.Linear):
                    add_dense(f"blk.{l_idx}.{gguf_name}.weight", proj.weight)
                elif isinstance(proj, TernaryG128Linear):
                    shape = (proj.out_features, proj.in_features)
                    writer.add_tensor(
                        f"blk.{l_idx}.{gguf_name}.weight",
                        shape,
                        GGML_TYPE_F16,
                        lambda p=proj: _linear_to_f16_bytes(p),
                        nbytes=shape[0] * shape[1] * 2,
                    )
                else:
                    continue
                if proj.bias is not None:
                    writer.add_tensor(
                        f"blk.{l_idx}.{gguf_name}.bias",
                        tuple(proj.bias.shape),
                        GGML_TYPE_F32,
                        _tensor_to_f32_bytes(proj.bias),
                    )
        for norm_hf, norm_gguf in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm")):
            n_mod = getattr(layer, norm_hf, None)
            if n_mod is not None and hasattr(n_mod, "weight"):
                writer.add_tensor(
                    f"blk.{l_idx}.{norm_gguf}.weight",
                    tuple(n_mod.weight.shape),
                    GGML_TYPE_F32,
                    _tensor_to_f32_bytes(n_mod.weight),
                )

        mlp = next((m for m in layer.children() if isinstance(m, Q1MoESparseBlock)), None)
        if mlp is None:
            # Qwen2MoE can interleave ordinary SwiGLU layers with routed layers.
            for proj_attr, gguf_name in DENSE_FFN_PROJECTIONS:
                proj = getattr(getattr(layer, "mlp", None), proj_attr, None)
                if not isinstance(proj, torch.nn.Linear) or proj.bias is not None:
                    raise ValueError(f"Unsupported dense FFN at layer {l_idx}: expected bias-free {proj_attr}.")
                writer.add_tensor(
                    f"blk.{l_idx}.{gguf_name}.weight",
                    tuple(proj.weight.shape),
                    GGML_TYPE_F16,
                    lambda p=proj: _tensor_to_f16_bytes(p.weight),
                    nbytes=proj.weight.numel() * 2,
                )
        else:
            n_ffn = mlp.gate.num_ffn_experts
            if mode == "q1moe_native":
                writer.add_tensor(
                    f"blk.{l_idx}.ffn_gate_inp.weight",
                    tuple(mlp.gate.weight.shape),
                    GGML_TYPE_F32,
                    _tensor_to_f32_bytes(mlp.gate.weight),
                )
                writer.add_tensor(
                    f"blk.{l_idx}.ffn_gate_inp.bias",
                    tuple(mlp.gate.bias.shape),
                    GGML_TYPE_F32,
                    _tensor_to_f32_bytes(mlp.gate.bias),
                )
                if mlp.gate.gate_res_proj is not None:
                    writer.add_tensor(
                        f"blk.{l_idx}.q1moe_gate_res.weight",
                        tuple(mlp.gate.gate_res_proj.weight.shape),
                        GGML_TYPE_F32,
                        _tensor_to_f32_bytes(mlp.gate.gate_res_proj.weight),
                    )
                    writer.add_tensor(
                        f"blk.{l_idx}.q1moe_gate_res.beta",
                        tuple(mlp.gate.gate_res_beta.shape),
                        GGML_TYPE_F32,
                        _tensor_to_f32_bytes(mlp.gate.gate_res_beta),
                    )
            else:
                # Stock llama.cpp sees standard [num_ffn_experts, hidden_size] router
                writer.add_tensor(
                    f"blk.{l_idx}.ffn_gate_inp.weight",
                    (n_ffn, mlp.hidden_size),
                    GGML_TYPE_F32,
                    _tensor_to_f32_bytes(mlp.gate.weight[:n_ffn]),
                )

            # Stacked routed experts: [E, out, in]
            # Mixed precision (native): the TQ1 stack keeps every expert slot so ids stay valid;
            # protected dense experts get zero blocks there plus FP16 weights in a side stack.
            projs = ("gate_proj", "up_proj", "down_proj")
            dense_ids = [
                e for e, exp in enumerate(mlp.experts)
                if not all(isinstance(getattr(exp, p), TernaryG128Linear) for p in projs)
            ]
            native_tq1 = mode == "q1moe_native" and len(dense_ids) < n_ffn
            if native_tq1 and dense_ids:
                writer.add_tensor(
                    f"blk.{l_idx}.q1moe_dense_expert_ids",
                    (len(dense_ids),),
                    GGML_TYPE_I32,
                    np.asarray(dense_ids, dtype=np.int32).tobytes(),
                )
            for proj_attr, gguf_exps in zip(projs, ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")):
                first_lin = getattr(mlp.experts[0], proj_attr)
                e_shape = (n_ffn, first_lin.out_features, first_lin.in_features)
                if native_tq1:
                    groups = next(
                        getattr(exp, proj_attr).num_groups for e, exp in enumerate(mlp.experts) if e not in dense_ids
                    )
                    writer.add_tensor(
                        f"blk.{l_idx}.{gguf_exps}.weight",
                        e_shape,
                        GGML_TYPE_TQ1_G128,
                        lambda m=mlp, p=proj_attr, d=frozenset(dense_ids), g=groups: b"".join(
                            _zero_tq1_bytes(g) if e in d else _ptq1_layer_bytes(getattr(exp, p))
                            for e, exp in enumerate(m.experts)
                        ),
                        nbytes=n_ffn * groups * TQ1_G128_TOTAL_BYTES_PER_GROUP,
                    )
                    if dense_ids:
                        writer.add_tensor(
                            f"blk.{l_idx}.q1moe_{gguf_exps}_dense.weight",
                            (len(dense_ids),) + e_shape[1:],
                            GGML_TYPE_F16,
                            lambda m=mlp, p=proj_attr, d=tuple(dense_ids): b"".join(
                                _linear_to_f16_bytes(getattr(m.experts[e], p)) for e in d
                            ),
                            nbytes=len(dense_ids) * e_shape[1] * e_shape[2] * 2,
                        )
                else:
                    writer.add_tensor(
                        f"blk.{l_idx}.{gguf_exps}.weight",
                        e_shape,
                        GGML_TYPE_F16,
                        lambda m=mlp, p=proj_attr: b"".join(_linear_to_f16_bytes(getattr(exp, p)) for exp in m.experts),
                        nbytes=e_shape[0] * e_shape[1] * e_shape[2] * 2,
                    )

            # Constant experts (native mode)
            if mode == "q1moe_native":
                const_exps = [z for z in mlp.zero_experts if getattr(z, "expert_type", "") == "constant"]
                if const_exps:
                    cw = torch.stack([c.proj.weight for c in const_exps], dim=0)
                    cb = torch.stack([c.proj.bias for c in const_exps], dim=0)
                    cv = torch.stack([c.const_vec for c in const_exps], dim=0)
                    writer.add_tensor(f"blk.{l_idx}.q1moe_const_proj.weight", tuple(cw.shape), GGML_TYPE_F32, _tensor_to_f32_bytes(cw))
                    writer.add_tensor(f"blk.{l_idx}.q1moe_const_proj.bias", tuple(cb.shape), GGML_TYPE_F32, _tensor_to_f32_bytes(cb))
                    writer.add_tensor(f"blk.{l_idx}.q1moe_const_vec.weight", tuple(cv.shape), GGML_TYPE_F32, _tensor_to_f32_bytes(cv))

            # Optional shared expert
            if mlp.shared_expert is not None:
                for proj_attr, gguf_shexp in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
                    lin = getattr(mlp.shared_expert, proj_attr)
                    if mode == "q1moe_native" and isinstance(lin, TernaryG128Linear):
                        writer.add_tensor(
                            f"blk.{l_idx}.{gguf_shexp}.weight",
                            (lin.out_features, lin.in_features),
                            GGML_TYPE_TQ1_G128,
                            lambda p=lin: _ptq1_layer_bytes(p),
                            nbytes=lin.num_groups * TQ1_G128_TOTAL_BYTES_PER_GROUP,
                        )
                    else:
                        writer.add_tensor(
                            f"blk.{l_idx}.{gguf_shexp}.weight",
                            (lin.out_features, lin.in_features),
                            GGML_TYPE_F16,
                            lambda p=lin: _unrotate_ternary_to_f16_bytes(p)
                            if isinstance(p, TernaryG128Linear)
                            else _tensor_to_f16_bytes(p.weight),
                            nbytes=lin.out_features * lin.in_features * 2,
                        )
                if mlp.shared_expert_gate is not None:
                    w_sg = mlp.shared_expert_gate.weight
                    writer.add_tensor(
                        f"blk.{l_idx}.ffn_gate_inp_shexp.weight",
                        tuple(w_sg.shape),
                        GGML_TYPE_F32,
                        _tensor_to_f32_bytes(w_sg),
                    )

    return writer.write(output_path)
