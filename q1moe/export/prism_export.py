"""Export a converted Q1MoE model as an HF checkpoint that PrismML's llama.cpp turns into a PTQ1_0 GGUF.

PrismML's fork (github.com/PrismML-Eng/llama.cpp) runs ternary g128 weights stored in a Hadamard-rotated basis
("folded": W_f = W * D * H) as PTQ1_0 and rotates the matmul inputs itself, from `prism.hadamard.*` metadata. Its
`convert_hf_to_gguf.py` reads that contract from a `hadamard_packing.json` manifest next to an HF checkpoint, and
`llama-quantize` packs the folded tensors to PTQ1_0 (lossless here: each 128-group is exactly {-s, 0, +s}).

The runtime applies one sign vector per input width and the stock architecture graph, so only models converted
with `ternary.sign_scope: width` and without MoE++ zero/copy/constant experts, TC-MoE negative choices, gating
residuals or router biases can be expressed; `prism_compat_problems` lists what blocks a given model.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from q1moe.config import Q1MoEConfig
from q1moe.models.tc_router import Q1MoESparseBlock
from q1moe.quant.ternary_g128 import TernaryG128Linear

MANIFEST_NAME = "hadamard_packing.json"
TRANSFORM_NAME = "normalized-signed-sylvester-walsh-hadamard"
SUPPORTED_MODEL_TYPES = ("qwen2_moe", "qwen3_moe")  # HF naming: mlp.gate / mlp.experts.{e}.* / mlp.shared_expert.*
_PROJS = ("gate_proj", "up_proj", "down_proj")


def _blocks(model: nn.Module) -> Dict[str, Q1MoESparseBlock]:
    return {name: mod for name, mod in model.named_modules() if isinstance(mod, Q1MoESparseBlock)}


def _ternary(model: nn.Module) -> Dict[str, TernaryG128Linear]:
    return {name: mod for name, mod in model.named_modules() if isinstance(mod, TernaryG128Linear)}


def prism_compat_problems(model: nn.Module) -> List[str]:
    """Why this model cannot run on PrismML llama.cpp as-is (empty list = exportable)."""
    problems: List[str] = []
    model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
    if model_type not in SUPPORTED_MODEL_TYPES:
        problems.append(f"model_type {model_type!r} is not one of {SUPPORTED_MODEL_TYPES}")
    blocks = _blocks(model)
    if not blocks:
        problems.append("no converted MoE blocks")
    for name, b in blocks.items():
        g = b.gate
        if g.num_zero_experts:
            problems.append(f"{name}: {g.num_zero_experts} MoE++ zero/copy/constant experts (set moe_pp counts to 0)")
        if g.tc_enabled:
            problems.append(f"{name}: TC-MoE negative choices (set tc_moe.enabled: false)")
        if g.gate_res_proj is not None and (g.gate_res_beta is None or bool(g.gate_res_beta.detach().ne(0).any())):
            problems.append(f"{name}: gating residuals (set moe_pp.gating_residuals: false)")
        if bool(g.bias.detach().ne(0).any()):
            problems.append(f"{name}: non-zero router bias (set retro_train.train_router_bias: false)")
        for e, exp in enumerate(b.experts):
            if not all(isinstance(getattr(exp, p, None), TernaryG128Linear) for p in _PROJS):
                problems.append(f"{name}.experts.{e}: not ternary (mixed precision; set mc_moe.enabled: false)")
                break
    ternary = _ternary(model)
    sizes = {m.block_size for m in ternary.values()}
    if len(sizes) > 1:
        problems.append(f"Hadamard block sizes differ across weights: {sorted(sizes)}")
    signs_by_width: Dict[int, torch.Tensor] = {}
    for name, m in ternary.items():
        if not m.hadamard_rotation:
            problems.append(f"{name}: no Hadamard rotation (PTQ1_0 weights must be in the rotated basis)")
        if m.bias is not None:
            problems.append(f"{name}: biased ternary weight")
        if m.in_features % 128 or m.in_features % m.block_size:
            problems.append(f"{name}: input width {m.in_features} is not a multiple of 128 and the block size")
        if m.signs is not None:
            ref = signs_by_width.setdefault(m.in_features, m.signs.detach().float().cpu())
            if not torch.equal(ref, m.signs.detach().float().cpu()):
                problems.append(f"{name}: per-tensor rotation signs (convert with ternary.sign_scope: width)")
    if len({m.signs is None for m in ternary.values()}) > 1:
        problems.append("some ternary weights have rotation signs and some do not")
    return list(dict.fromkeys(problems))


def _folded(m: TernaryG128Linear) -> torch.Tensor:
    """W * D * H as fp16: trits times the fp16 group scale, exactly the values the GGUF stores."""
    if m.latent_weight is not None:
        m.disable_ste_mode_and_repack()
    return m.dequantize_weight_rot(dtype=torch.float16).contiguous()


class _ShardWriter:
    def __init__(self, out_dir: Path, max_bytes: int) -> None:
        self.out_dir, self.max_bytes = out_dir, max_bytes
        self.cur: Dict[str, torch.Tensor] = {}
        self.cur_bytes = 0
        self.files: List[Dict[str, int]] = []  # per shard: tensor name -> bytes
        self.total = 0

    def add(self, name: str, t: torch.Tensor) -> None:
        t = t.detach().cpu().contiguous().clone()  # own storage: safetensors refuses shared tensors
        nbytes = t.numel() * t.element_size()
        if self.cur and self.cur_bytes + nbytes > self.max_bytes:
            self.flush()
        self.cur[name] = t
        self.cur_bytes += nbytes

    def flush(self) -> None:
        from safetensors.torch import save_file

        if not self.cur:
            return
        idx = len(self.files)
        save_file(self.cur, str(self.out_dir / f".shard-{idx:05d}.tmp"), metadata={"format": "pt"})
        self.files.append({k: v.numel() * v.element_size() for k, v in self.cur.items()})
        self.total += self.cur_bytes
        self.cur, self.cur_bytes = {}, 0

    def finish(self) -> None:
        self.flush()
        n = len(self.files)
        weight_map: Dict[str, str] = {}
        for i, names in enumerate(self.files):
            final = "model.safetensors" if n == 1 else f"model-{i + 1:05d}-of-{n:05d}.safetensors"
            (self.out_dir / f".shard-{i:05d}.tmp").rename(self.out_dir / final)
            weight_map.update({k: final for k in names})
        if n > 1:
            index = {"metadata": {"total_size": self.total}, "weight_map": dict(sorted(weight_map.items()))}
            (self.out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


def export_prism_hf(
    model: nn.Module,
    cfg: Q1MoEConfig,
    out_dir: str | Path,
    tokenizer_source: Optional[str] = None,
    max_shard_bytes: int = 4 << 30,
) -> Path:
    """Write config, tokenizer, folded-weight safetensors and hadamard_packing.json to out_dir.

    Then, with PrismML's llama.cpp: convert_hf_to_gguf.py out_dir --outtype f16, and llama-quantize
    <prism_quantize_args(model)> model-f16.gguf model.gguf PTQ1_0.
    """
    problems = prism_compat_problems(model)
    if problems:
        raise ValueError("model cannot be expressed for PrismML llama.cpp:\n  - " + "\n  - ".join(problems))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    blocks = _blocks(model)
    ternary = _ternary(model)
    skip_prefixes = tuple(f"{name}." for name in list(blocks) + list(ternary))
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    writer = _ShardWriter(out, max_shard_bytes)
    records: List[str] = []

    with torch.no_grad():
        # Everything outside MoE blocks and ternary layers keeps its HF name and dtype.
        for key, t in model.state_dict().items():
            if key.startswith(skip_prefixes) or (tied and key == "lm_head.weight"):
                continue
            writer.add(key, t)
        # Ternary layers outside MoE blocks (e.g. quantized attention) are folded in place.
        for name, m in ternary.items():
            if not any(name.startswith(f"{b}.") for b in blocks):
                writer.add(f"{name}.weight", _folded(m))
                records.append(f"{name}.weight")
        for prefix, b in blocks.items():
            n_ffn = b.gate.num_ffn_experts
            writer.add(f"{prefix}.gate.weight", b.gate.weight[:n_ffn].float())
            for e, exp in enumerate(b.experts):
                for p in _PROJS:
                    writer.add(f"{prefix}.experts.{e}.{p}.weight", _folded(getattr(exp, p)))
            # The converter stacks the experts; the manifest names the stacked tensors.
            records += [f"{prefix}.experts.{p}.weight" for p in _PROJS]
            if b.shared_expert is not None:
                for p in _PROJS:
                    lin = getattr(b.shared_expert, p)
                    if isinstance(lin, TernaryG128Linear):
                        writer.add(f"{prefix}.shared_expert.{p}.weight", _folded(lin))
                        records.append(f"{prefix}.shared_expert.{p}.weight")
                    else:
                        writer.add(f"{prefix}.shared_expert.{p}.weight", lin.weight)
                        if lin.bias is not None:
                            writer.add(f"{prefix}.shared_expert.{p}.bias", lin.bias)
                if b.shared_expert_gate is not None:
                    writer.add(f"{prefix}.shared_expert_gate.weight", b.shared_expert_gate.weight)
    writer.finish()

    signs: Dict[str, List[int]] = {}
    for m in ternary.values():
        if m.signs is not None:
            signs.setdefault(str(m.in_features), [int(v) for v in m.signs.detach().cpu().sign().tolist()])
    manifest = {
        "schema_version": 1,
        "kind": "hadamard-weight-fold",
        "status": "requires-matching-runtime",
        "transform": {
            "name": TRANSFORM_NAME,
            "block_size": next(iter(ternary.values())).block_size,
            "sign_mode": "explicit" if signs else "identity",
        },
        **({"signs": signs} if signs else {}),
        "tensors": [{"name": n, "axis": -1, "role": "fold-before-matmul"} for n in records],
        "tied_output": False,
        "producer": {"name": "q1moe", "base_model_id": cfg.base_model_id},
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    hf_config = copy.deepcopy(model.config)
    if not getattr(hf_config, "architectures", None):  # converters dispatch on it; from_pretrained sets it
        hf_config.architectures = [type(model).__name__]
    hf_config.save_pretrained(out)
    source = tokenizer_source or cfg.base_model_id
    from transformers import AutoTokenizer, GenerationConfig

    AutoTokenizer.from_pretrained(source).save_pretrained(out)
    try:
        GenerationConfig.from_pretrained(source).save_pretrained(out)
    except (OSError, ValueError):
        pass  # optional
    return out


def prism_quantize_args(model: nn.Module) -> List[str]:
    """llama-quantize arguments (before the file names; target type PTQ1_0) that pack exactly the folded tensors
    as PTQ1_0 and keep every other tensor F16. --tensor-type overrides only apply over a quantized target type,
    hence PTQ1_0 + --pure + a catch-all f16 override (first matching pattern wins)."""
    kinds = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
    for b in _blocks(model).values():
        if b.shared_expert is not None and isinstance(getattr(b.shared_expert, "gate_proj", None), TernaryG128Linear):
            kinds += ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"]
            break
    attn = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}
    for name in _ternary(model):
        leaf = name.rsplit(".", 1)[-1]
        if leaf in attn and ".mlp." not in name and attn[leaf] not in kinds:
            kinds.append(attn[leaf])
    folded = r"\.(" + "|".join(kinds) + r")\.weight$"
    if isinstance(getattr(model, "lm_head", None), TernaryG128Linear):
        folded = r"(^output\.weight$|" + folded + ")"
    return ["--pure", "--tensor-type", f"{folded}=ptq1_0", "--tensor-type", ".*=f16"]
