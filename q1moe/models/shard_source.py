"""On-demand safetensors shard source with HTTPS fallback and post-layer eviction."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from safetensors import safe_open

from q1moe.device import resolve_device, safetensors_open_device

STAGE_LAYER_RE = re.compile(r"^(?:model\.layers|layers|transformer\.h)\.(\d+)\.")


class ShardSource:
    """On-demand safetensors shard fetcher with HTTPS fallback and post-layer eviction."""

    def __init__(
        self,
        model_id_or_path: str,
        cache_dir: Optional[str] = None,
        staging_dir: Optional[Path] = None,
        evict_shards: bool = True,
        verbose: bool = True,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        self.repo_id = model_id_or_path
        self.cache_dir = cache_dir
        self.evict_shards = bool(evict_shards)
        self.verbose = bool(verbose)
        self.evicted_shards: List[str] = []

        p = Path(model_id_or_path)
        if p.exists():
            self.is_remote = False
            self.local_dir = p
            self.staging_dir = p
            self._owns_staging = False
        else:
            from huggingface_hub import snapshot_download

            self.is_remote = True
            if self.verbose:
                print(f"[q1moe] Fetching config & shard index for {model_id_or_path}...", flush=True)
            meta_dir = snapshot_download(
                repo_id=model_id_or_path,
                cache_dir=cache_dir,
                allow_patterns=["*.json", "tokenizer*", "*.tiktoken", "*.model"],
                ignore_patterns=["*.safetensors", "*.bin", "*.pt"],
            )
            self.local_dir = Path(meta_dir)
            if staging_dir is not None:
                self.staging_dir = Path(staging_dir)
                self.staging_dir.mkdir(parents=True, exist_ok=True)
                self._owns_staging = False
            else:
                self.staging_dir = Path(tempfile.mkdtemp(prefix="q1moe_shards_"))
                self._owns_staging = True

        index_path = self.local_dir / "model.safetensors.index.json"
        self.weight_map: Optional[Dict[str, str]] = None
        if index_path.exists():
            self.weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})

        self.shard_last_stage: Dict[str, int] = {}
        if self.weight_map is not None:
            for key, shard_name in self.weight_map.items():
                m = STAGE_LAYER_RE.match(key)
                stage = (int(m.group(1)) + 1) if m else 0
                if stage > self.shard_last_stage.get(shard_name, -1):
                    self.shard_last_stage[shard_name] = stage
        else:
            local_shards = sorted(self.local_dir.glob("*.safetensors"))
            self.shard_names = [s.name for s in local_shards] if local_shards else ["model.safetensors"]

    def get_shard_path(self, shard_name: str) -> Path:
        if not self.is_remote:
            return self.local_dir / shard_name
        local_meta_candidate = self.local_dir / shard_name
        if local_meta_candidate.exists():
            return local_meta_candidate
        staged = self.staging_dir / shard_name
        if not staged.exists():
            from huggingface_hub import hf_hub_download

            if self.verbose:
                print(f"[q1moe] Fetching shard {shard_name}...", flush=True)
            hf_hub_download(
                repo_id=self.repo_id,
                filename=shard_name,
                local_dir=str(self.staging_dir),
                cache_dir=self.cache_dir,
            )
        return staged

    def load_non_layer_tensors(self, device: Any = "cpu") -> Dict[str, torch.Tensor]:
        target_dev = resolve_device(device)
        open_dev = safetensors_open_device(target_dev)
        tensors: Dict[str, torch.Tensor] = {}
        if self.weight_map is not None:
            needed: Dict[str, List[str]] = {}
            for key, shard_name in self.weight_map.items():
                if not STAGE_LAYER_RE.match(key):
                    needed.setdefault(shard_name, []).append(key)
            for shard_name, keys in needed.items():
                with safe_open(self.get_shard_path(shard_name), framework="pt", device=open_dev) as f:
                    for k in keys:
                        t = f.get_tensor(k)
                        tensors[k] = t if target_dev.type == open_dev.split(":")[0] else t.to(target_dev)
        else:
            for shard_name in self.shard_names:
                with safe_open(self.get_shard_path(shard_name), framework="pt", device=open_dev) as f:
                    for k in f.keys():
                        if not STAGE_LAYER_RE.match(k):
                            t = f.get_tensor(k)
                            tensors[k] = t if target_dev.type == open_dev.split(":")[0] else t.to(target_dev)
        return tensors

    def load_prefix_tensors(self, prefix: str, device: Any) -> Dict[str, torch.Tensor]:
        target_dev = resolve_device(device)
        open_dev = safetensors_open_device(target_dev)
        tensors: Dict[str, torch.Tensor] = {}
        if self.weight_map is not None:
            needed: Dict[str, List[str]] = {}
            for key, shard_name in self.weight_map.items():
                if key.startswith(prefix):
                    needed.setdefault(shard_name, []).append(key)
            for shard_name, keys in needed.items():
                with safe_open(self.get_shard_path(shard_name), framework="pt", device=open_dev) as f:
                    for k in keys:
                        t = f.get_tensor(k)
                        tensors[k] = t if target_dev.type == open_dev.split(":")[0] else t.to(target_dev)
        else:
            for shard_name in self.shard_names:
                with safe_open(self.get_shard_path(shard_name), framework="pt", device=open_dev) as f:
                    for k in f.keys():
                        if k.startswith(prefix):
                            t = f.get_tensor(k)
                            tensors[k] = t if target_dev.type == open_dev.split(":")[0] else t.to(target_dev)
        return tensors

    def release_stage(self, stage: int, force_evict: bool = False) -> None:
        if not (self.evict_shards and (self.is_remote or force_evict)):
            return
        if self.weight_map is None:
            return
        for shard_name in list(self.shard_last_stage.keys()):
            if stage >= self.shard_last_stage[shard_name]:
                target = (self.staging_dir if self.is_remote else self.local_dir) / shard_name
                if target.exists():
                    target.unlink()
                    self.evicted_shards.append(shard_name)
                self.shard_last_stage.pop(shard_name, None)

    def cleanup(self) -> None:
        if self._owns_staging and self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)
