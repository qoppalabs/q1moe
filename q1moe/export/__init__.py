"""Export utilities: C++ ctypes bridge, fused Triton runtime, and GGUF v3 writer/reader for Q1MoE."""

from __future__ import annotations

from typing import Any

_CTYPES_EXPORTS = {
    "ensure_cpp_built",
    "load_q1moe_cpp_lib",
    "cpp_fwht",
    "cpp_dequantize_tq1_g128",
    "cpp_gemv_tq1_g128",
    "cpp_moe_layer_forward",
    "prepare_cpp_moe_block",
    "install_cpp_moe_runtime",
}

_GGUF_EXPORTS = {
    "GGML_TYPE_F32",
    "GGML_TYPE_F16",
    "GGML_TYPE_Q8_0",
    "GGML_TYPE_TQ1_G128",
    "GGUFWriter",
    "GGUFReader",
    "export_q1moe_to_gguf",
}

_TRITON_EXPORTS = {"install_triton_moe_runtime", "triton_available"}
_GRAPH_EXPORTS = {"GraphDecoder", "install_cuda_graph_generate"}

__all__ = sorted(_CTYPES_EXPORTS | _GGUF_EXPORTS | _TRITON_EXPORTS | _GRAPH_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _CTYPES_EXPORTS:
        from q1moe.export import ctypes_bridge

        return getattr(ctypes_bridge, name)
    if name in _GGUF_EXPORTS:
        from q1moe.export import gguf_writer

        return getattr(gguf_writer, name)
    if name in _GRAPH_EXPORTS:
        from q1moe.export import graph_decode

        return getattr(graph_decode, name)
    if name in _TRITON_EXPORTS:
        from q1moe.export import triton_runtime

        return getattr(triton_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
