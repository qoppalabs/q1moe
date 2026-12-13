"""Load a q1moe_native GGUF file straight into a runnable PyTorch model (no llama.cpp build)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from q1moe.config import Q1MoEConfig
from q1moe.export.gguf_writer import DENSE_FFN_PROJECTIONS, GGML_TYPE_Q4_0, TERNARY_TYPES, GGUFReader
from q1moe.models.converter import (
    LM_HEAD_TAG,
    _empty_ternary,
    attach_generation_config,
    build_empty_moe_layer_shell,
    install_runtime_tracker,
    match_saved_dense_projections,
    materialize_meta_buffers,
)
from q1moe.models.inspector import find_decoder_layers, inspect_moe_model

from q1moe.quant.ternary_g128 import TQ1_G128_GROUP_SIZE
from q1moe.quant.ternary_g128 import TQ1_G128_SCALE_BYTES, TQ1_G128_TOTAL_BYTES_PER_GROUP


def _f(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.array(arr, copy=True)).to(dtype)


def _tq1_into(
    sd: Dict[str, torch.Tensor],
    prefix: str,
    blocks: np.ndarray,
) -> None:
    """blocks: uint8 [num_groups, 28] = fp16 scale (2B) + 26 packed bytes."""
    scales = blocks[:, :TQ1_G128_SCALE_BYTES].copy().view(np.float16).reshape(-1, 1)
    sd[f"{prefix}.scales"] = torch.from_numpy(scales.astype(np.float32))
    sd[f"{prefix}.packed_trits"] = torch.from_numpy(np.ascontiguousarray(blocks[:, TQ1_G128_SCALE_BYTES:]))


def config_from_gguf(reader: GGUFReader) -> Q1MoEConfig:
    """Rebuild the Q1MoEConfig from GGUF metadata + tensor types."""
    md = reader.metadata
    cfg = Q1MoEConfig()
    cfg.base_model_id = str(md.get("general.name", cfg.base_model_id))
    hb = int(md.get("q1moe.hadamard_block_size", 128))
    cfg.ternary.group_size = TQ1_G128_GROUP_SIZE
    cfg.ternary.hadamard_rotation = hb > 1
    cfg.ternary.seed = int(md.get("q1moe.hadamard_seed", cfg.ternary.seed))
    cfg.ternary.random_signs = bool(md.get("q1moe.random_signs", True))
    cfg.ternary.sign_scope = str(md.get("q1moe.sign_scope", "tensor"))
    cfg.ternary.routed_width = md.get("q1moe.routed_width")
    cfg.ternary.q4_dense = reader.tensors["token_embd.weight"].ggml_type == GGML_TYPE_Q4_0
    types = list(md.get("q1moe.zero_expert_types", []))
    cfg.moe_pp.num_zero_experts = types.count("zero")
    cfg.moe_pp.num_copy_experts = types.count("copy")
    cfg.moe_pp.num_constant_experts = types.count("constant")
    cfg.moe_pp.gating_residuals = bool(md.get("q1moe.gating_residuals", True))
    cfg.tc_moe.enabled = bool(md.get("q1moe.tc_moe_enabled", True))
    # Any layer, not just blk.0 (it may be dense); dense layers are swapped back by match_saved_dense_projections.
    cfg.ternary.quantize_shared_experts = any(
        meta.ggml_type in TERNARY_TYPES
        for name, meta in reader.tensors.items()
        if name.endswith(".ffn_gate_shexp.weight")
    )
    cfg.ternary.quantize_attention = any(
        meta.ggml_type in TERNARY_TYPES for name, meta in reader.tensors.items() if ".attn_" in name
    )
    out = reader.tensors.get("output.weight")
    cfg.ternary.quantize_lm_head = out is not None and out.ggml_type in TERNARY_TYPES
    odp = md.get("q1moe.odp_thresholds")
    if odp:
        cfg.mc_moe.layer_odp_thresholds = {str(i): float(v) for i, v in enumerate(odp)}
    return cfg


def load_q1moe_gguf(
    gguf_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    hf_config: Optional[Any] = None,
    dtype: Optional[torch.dtype] = None,
    *,
    cpp: bool = False,
) -> Tuple[nn.Module, Q1MoEConfig]:
    """Reconstruct a runnable Q1MoE model from a q1moe_native GGUF.

    hf_config: a transformers config, a model id, or a local dir. Defaults to the base
    model id stored in the GGUF (only config.json is fetched, ~1 KB).
    """
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    from q1moe.device import resolve_device

    reader = GGUFReader(gguf_path, cpp=cpp)
    try:
        if reader.metadata.get("q1moe.export_mode") != "q1moe_native":
            raise ValueError(
                "This GGUF is not a q1moe_native export "
                f"(export_mode={reader.metadata.get('q1moe.export_mode')!r}); "
                "stock_compat files run in stock llama.cpp / Ollama instead."
            )
        cfg = config_from_gguf(reader)
        target_dev = resolve_device(device)
        if dtype is None:
            dtype = torch.float16 if target_dev.type == "cuda" else torch.bfloat16

        if hf_config is None or isinstance(hf_config, (str, Path)):
            hf_cfg = AutoConfig.from_pretrained(str(hf_config) if hf_config else cfg.base_model_id)
        else:
            hf_cfg = hf_config

        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(hf_cfg)
        model._q1moe_base_bytes = 2 * sum(p.numel() for p in model.parameters())

        specs = inspect_moe_model(model)
        moe_attrs = {spec.layer_idx: spec.moe_attr_name for spec in specs}
        moe_blocks = []
        # Older GGUFs lack this key and fall back to what the HF config implies.
        norm_topk = reader.metadata.get("q1moe.norm_topk_prob")
        for spec in specs:
            block = build_empty_moe_layer_shell(spec, cfg)
            if norm_topk is not None:
                block.gate.norm_topk_prob = bool(norm_topk)
            moe_blocks.append(block)
            setattr(spec.layer_module, spec.moe_attr_name, block)

        t = reader.tensors
        sd: Dict[str, torch.Tensor] = {}
        sd["model.embed_tokens.weight"] = _f(reader.read_tensor("token_embd.weight"), dtype)
        sd["model.norm.weight"] = _f(reader.read_tensor("output_norm.weight"), dtype)
        if "output.weight" in t and t["output.weight"].ggml_type in TERNARY_TYPES:
            head = model.lm_head
            model.lm_head = _empty_ternary(head.in_features, head.out_features, LM_HEAD_TAG, cfg)
            _tq1_into(sd, "lm_head", reader.read_tensor("output.weight"))
        else:
            if cpp and "output.weight" in t and t["output.weight"].ggml_type == GGML_TYPE_Q4_0:
                model.lm_head._q1moe_q4_blocks = reader.q4_blocks("output.weight").copy()
            sd["lm_head.weight"] = (
                _f(reader.read_tensor("output.weight"), dtype)
                if "output.weight" in t
                else sd["model.embed_tokens.weight"]
            )

        layers = find_decoder_layers(model)
        for l_idx in range(len(layers)):
            lp = f"model.layers.{l_idx}"
            bp = f"blk.{l_idx}"
            attn = getattr(layers[l_idx], "self_attn", None)
            for hf_n, g_n in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                meta = t.get(f"{bp}.{g_n}.weight")
                if meta is not None and meta.ggml_type in TERNARY_TYPES:
                    proj = getattr(attn, hf_n)
                    setattr(
                        attn,
                        hf_n,
                        _empty_ternary(
                            proj.in_features,
                            proj.out_features,
                            f"L{l_idx}.attn.{hf_n}",
                            cfg,
                            bias=f"{bp}.{g_n}.bias" in t,
                        ),
                    )
                    _tq1_into(sd, f"{lp}.self_attn.{hf_n}", reader.read_tensor(f"{bp}.{g_n}.weight"))
                elif meta is not None:
                    if cpp and meta.ggml_type == GGML_TYPE_Q4_0:
                        getattr(attn, hf_n)._q1moe_q4_blocks = reader.q4_blocks(f"{bp}.{g_n}.weight").copy()
                    sd[f"{lp}.self_attn.{hf_n}.weight"] = _f(reader.read_tensor(f"{bp}.{g_n}.weight"), dtype)
                if f"{bp}.{g_n}.bias" in t:
                    sd[f"{lp}.self_attn.{hf_n}.bias"] = _f(reader.read_tensor(f"{bp}.{g_n}.bias"), dtype)
            for hf_n, g_n in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm")):
                sd[f"{lp}.{hf_n}.weight"] = _f(reader.read_tensor(f"{bp}.{g_n}.weight"), dtype)

            if l_idx not in moe_attrs:
                for proj, g_n in DENSE_FFN_PROJECTIONS:
                    sd[f"{lp}.mlp.{proj}.weight"] = _f(reader.read_tensor(f"{bp}.{g_n}.weight"), dtype)
                continue

            mp = f"{lp}.{moe_attrs[l_idx]}"
            sd[f"{mp}.gate.weight"] = _f(reader.read_tensor(f"{bp}.ffn_gate_inp.weight"), torch.float32)
            sd[f"{mp}.gate.bias"] = _f(reader.read_tensor(f"{bp}.ffn_gate_inp.bias"), torch.float32)
            if f"{bp}.q1moe_gate_res.weight" in t:
                sd[f"{mp}.gate.gate_res_proj.weight"] = _f(reader.read_tensor(f"{bp}.q1moe_gate_res.weight"), torch.float32)
                sd[f"{mp}.gate.gate_res_beta"] = _f(reader.read_tensor(f"{bp}.q1moe_gate_res.beta"), torch.float32)

            n_exp = int(reader.tensor_shape(f"{bp}.ffn_gate_exps.weight")[0])
            # Protected (dense) experts of a mixed-precision layer: FP16 side stacks, zero slots in the TQ1 stack.
            ids_name = f"{bp}.q1moe_dense_expert_ids"
            dense_ids = [int(i) for i in reader.read_tensor(ids_name)] if ids_name in t else []
            for proj, g_n in (("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")):
                stack = reader.read_tensor(f"{bp}.{g_n}.weight")
                if t[f"{bp}.{g_n}.weight"].ggml_type in TERNARY_TYPES:
                    blocks = stack.reshape(n_exp, -1, TQ1_G128_TOTAL_BYTES_PER_GROUP)
                    for e in range(n_exp):
                        if e not in dense_ids:
                            _tq1_into(sd, f"{mp}.experts.{e}.{proj}", blocks[e])
                    if dense_ids:
                        dense = reader.read_tensor(f"{bp}.q1moe_{g_n}_dense.weight")
                        for k, e in enumerate(dense_ids):
                            sd[f"{mp}.experts.{e}.{proj}.weight"] = _f(dense[k], dtype)
                else:  # whole-layer F16 stack (stock_compat-style or older mixed-precision exports)
                    for e in range(n_exp):
                        sd[f"{mp}.experts.{e}.{proj}.weight"] = _f(stack[e], dtype)

            if f"{bp}.q1moe_const_proj.weight" in t:
                cw = reader.read_tensor(f"{bp}.q1moe_const_proj.weight")
                cb = reader.read_tensor(f"{bp}.q1moe_const_proj.bias")
                cv = reader.read_tensor(f"{bp}.q1moe_const_vec.weight")
                z_types = list(reader.metadata.get("q1moe.zero_expert_types", []))
                const_ids = [i for i, z in enumerate(z_types) if z == "constant"]
                for k, z_i in enumerate(const_ids):
                    sd[f"{mp}.zero_experts.{z_i}.proj.weight"] = _f(cw[k], torch.float32)
                    sd[f"{mp}.zero_experts.{z_i}.proj.bias"] = _f(cb[k], torch.float32)
                    sd[f"{mp}.zero_experts.{z_i}.const_vec"] = _f(cv[k], torch.float32)

            if f"{bp}.ffn_gate_shexp.weight" in t:
                for proj, g_n in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
                    meta = t[f"{bp}.{g_n}.weight"]
                    if meta.ggml_type in TERNARY_TYPES:
                        _tq1_into(sd, f"{mp}.shared_expert.{proj}", reader.read_tensor(f"{bp}.{g_n}.weight"))
                    else:
                        sd[f"{mp}.shared_expert.{proj}.weight"] = _f(reader.read_tensor(f"{bp}.{g_n}.weight"), dtype)
            if f"{bp}.ffn_gate_inp_shexp.weight" in t:
                sd[f"{mp}.shared_expert_gate.weight"] = _f(
                    reader.read_tensor(f"{bp}.ffn_gate_inp_shexp.weight"), torch.float32
                )

        match_saved_dense_projections(model, sd.keys())
        res = model.load_state_dict(sd, strict=False, assign=True)
        del sd
        # Signs / constant-expert defaults are regenerated deterministically (seed + layer tag).
        bad_missing = [k for k in res.missing_keys if not k.endswith(".signs")]
        if bad_missing or res.unexpected_keys:
            raise RuntimeError(
                f"GGUF/model mismatch. missing={bad_missing[:8]} unexpected={list(res.unexpected_keys)[:8]}"
            )

        materialize_meta_buffers(model, hf_cfg)
        leftover = [n for n, p in model.named_parameters() if p.is_meta]
        if leftover:
            raise RuntimeError(f"Parameters left uninitialised after GGUF load: {leftover[:8]}")

        install_runtime_tracker(model, moe_blocks)
        attach_generation_config(model, hf_config if isinstance(hf_config, (str, Path)) else None, cfg.base_model_id)
        model.eval()
        return model.to(target_dev), cfg
    finally:
        reader.close()
