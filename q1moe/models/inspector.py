"""Model-agnostic MoE structural inspector supporting Qwen2Moe, Mixtral, DeepSeek, OLMoE, etc."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch.nn as nn

# Routers that always renormalize the selected top-k weights but expose no norm_topk_prob flag.
_ALWAYS_NORM_TOPK_MODEL_TYPES = frozenset({"mixtral"})


@dataclass
class MoELayerSpec:
    """Structural metadata for a discovered Mixture-of-Experts block."""

    layer_idx: int
    layer_module: nn.Module
    moe_attr_name: str
    moe_module: nn.Module
    router_attr: str
    experts_attr: str
    is_fused_3d_experts: bool
    expert_proj_names: Dict[str, str]
    shared_expert_attr: Optional[str]
    shared_expert_gate_attr: Optional[str]
    hidden_size: int
    moe_intermediate_size: int
    num_experts: int
    top_k: int
    norm_topk_prob: bool
    mlp_returns_tuple: bool


MOE_ATTR_CANDIDATES = ("mlp", "block_sparse_moe", "moe", "feed_forward")


def find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer decoder block list across common HF architectures."""
    candidates = [
        ("model", "layers"),
        ("layers",),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        cur: object = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    for _name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            first = mod[0]
            if any(hasattr(first, a) for a in ("mlp", "block_sparse_moe", "moe")):
                return mod
    raise ValueError("Could not locate decoder layer ModuleList on model.")


def _detect_moe_attr(layer: nn.Module) -> Optional[str]:
    for attr in MOE_ATTR_CANDIDATES:
        mod = getattr(layer, attr, None)
        if mod is not None and any(hasattr(mod, e) for e in ("experts",)) and any(
            hasattr(mod, r) for r in ("gate", "router")
        ):
            return attr
    return None


def _detect_router_attr(moe_mod: nn.Module) -> str:
    for attr in ("gate", "router"):
        if hasattr(moe_mod, attr):
            return attr
    raise ValueError(f"MoE module {type(moe_mod).__name__} has no gate/router attribute.")


def _detect_proj_names(expert_mod: nn.Module) -> Dict[str, str]:
    if hasattr(expert_mod, "gate_proj") and hasattr(expert_mod, "up_proj") and hasattr(expert_mod, "down_proj"):
        return {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
    if hasattr(expert_mod, "w1") and hasattr(expert_mod, "w3") and hasattr(expert_mod, "w2"):
        return {"gate": "w1", "up": "w3", "down": "w2"}
    raise ValueError(f"Unsupported expert linear layout on {type(expert_mod).__name__}.")


def _detect_mlp_returns_tuple(layer: nn.Module, moe_attr: str, moe_mod: nn.Module) -> bool:
    try:
        src = inspect.getsource(type(layer).forward)
        if f", _ = self.{moe_attr}(" in src or f", router_logits = self.{moe_attr}(" in src:
            return True
        # The decoder's call wins over stale MoE return annotations (e.g. Qwen2Moe in Transformers 5.5).
        if any(line.lstrip().startswith(f"hidden_states = self.{moe_attr}(") for line in src.splitlines()):
            return False
    except (OSError, TypeError):
        pass
    try:
        sig = inspect.signature(type(moe_mod).forward)
        ret = str(sig.return_annotation)
        if "tuple" in ret.lower():
            return True
    except (ValueError, TypeError):
        pass
    return False


def inspect_moe_model(model: nn.Module) -> List[MoELayerSpec]:
    """Inspect any PyTorch/HF MoE model and return specs for every MoE layer."""
    layers = find_decoder_layers(model)
    cfg = getattr(model, "config", None)
    specs: List[MoELayerSpec] = []

    for idx, layer in enumerate(layers):
        moe_attr = _detect_moe_attr(layer)
        if moe_attr is None:
            continue
        moe_mod = getattr(layer, moe_attr)
        router_attr = _detect_router_attr(moe_mod)
        router_mod = getattr(moe_mod, router_attr)
        experts_attr = "experts"
        experts_mod = getattr(moe_mod, experts_attr)

        is_fused = not isinstance(experts_mod, nn.ModuleList)
        if is_fused:
            proj_names = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
            if hasattr(experts_mod, "gate_up_proj"):
                g_up = experts_mod.gate_up_proj
                num_experts = int(g_up.shape[0])
                hidden_size = int(getattr(router_mod, "hidden_dim", getattr(cfg, "hidden_size", g_up.shape[-1])))
                if g_up.shape[1] == hidden_size and g_up.shape[2] != hidden_size:
                    moe_inter = int(g_up.shape[2] // 2)
                else:
                    moe_inter = int(g_up.shape[1] // 2)
            elif hasattr(experts_mod, "num_experts"):
                num_experts = int(experts_mod.num_experts)
                hidden_size = int(getattr(cfg, "hidden_size"))
                moe_inter = int(getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size")))
            else:
                raise ValueError(f"Unsupported fused experts module {type(experts_mod).__name__}")
        else:
            num_experts = len(experts_mod)
            proj_names = _detect_proj_names(experts_mod[0])
            gate_lin = getattr(experts_mod[0], proj_names["gate"])
            hidden_size = int(gate_lin.in_features)
            moe_inter = int(gate_lin.out_features)

        top_k = int(
            getattr(
                router_mod,
                "top_k",
                getattr(moe_mod, "top_k", getattr(cfg, "num_experts_per_tok", 2)),
            )
        )
        norm_default = getattr(cfg, "model_type", None) in _ALWAYS_NORM_TOPK_MODEL_TYPES
        norm_topk_prob = bool(
            getattr(
                router_mod,
                "norm_topk_prob",
                getattr(moe_mod, "norm_topk_prob", getattr(cfg, "norm_topk_prob", norm_default)),
            )
        )

        shared_attr = "shared_expert" if hasattr(moe_mod, "shared_expert") else (
            "shared_experts" if hasattr(moe_mod, "shared_experts") else None
        )
        shared_gate_attr = "shared_expert_gate" if hasattr(moe_mod, "shared_expert_gate") else None
        mlp_returns_tuple = _detect_mlp_returns_tuple(layer, moe_attr, moe_mod)

        specs.append(
            MoELayerSpec(
                layer_idx=idx,
                layer_module=layer,
                moe_attr_name=moe_attr,
                moe_module=moe_mod,
                router_attr=router_attr,
                experts_attr=experts_attr,
                is_fused_3d_experts=is_fused,
                expert_proj_names=proj_names,
                shared_expert_attr=shared_attr,
                shared_expert_gate_attr=shared_gate_attr,
                hidden_size=hidden_size,
                moe_intermediate_size=moe_inter,
                num_experts=num_experts,
                top_k=top_k,
                norm_topk_prob=norm_topk_prob,
                mlp_returns_tuple=mlp_returns_tuple,
            )
        )

    return specs
