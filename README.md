# Q1MoE

**Model-agnostic Ternary `g128` + MoE++ Zero-Computation Experts + TC-MoE Compression, Retro-Training, Auto-Feedback, and `llama.cpp` Runtime Framework** (targeting `Qwen/Qwen1.5-MoE-A2.7B-Chat` as primary base model).

## Implemented Architecture & Specs

| Component | Reference / Spec | Implementation |
| --- | --- | --- |
| **Ternary `g128` + Blockwise Hadamard** | PrismML Bonsai (`bonsai-2-27b-whitepaper.pdf`) | [`q1moe/quant/hadamard.py`](q1moe/quant/hadamard.py), [`q1moe/quant/ternary_g128.py`](q1moe/quant/ternary_g128.py) — Orthogonal $H_{128}(s \odot x)$ rotation folded into weights, `g128` calibration-weighted threshold + alternating refinement, `1.75 bpw` 5-trits/byte packing (`28 bytes / 128 weights`). Divides Qwen1.5-MoE `moe_intermediate_size=1408` (`11 × 128`) cleanly. |
| **MoE++ Zero-Computation Experts** | `arXiv:2410.07348` (`SkyworkAI/MoE-Plus-Plus`) | [`q1moe/models/zero_experts.py`](q1moe/models/zero_experts.py) — `ZeroExpert` (`y = 0`), `CopyExpert` (`y = x`), `ConstantExpert` (`y = α₁ x + α₂ v`), and inter-layer **Gating Residuals** initialized at `β = 0` for shock-free retrofitting. |
| **TC-MoE Ternary Expert Choice** | ByteDance Seed `TC-MoE` (`{-1, 0, +1}`) | [`q1moe/models/tc_router.py`](q1moe/models/tc_router.py), [`q1moe/losses/moe_losses.py`](q1moe/losses/moe_losses.py) — Expands router choice space to $\{+E_e, -E_e, \mathcal{E}_0\}$, algebraically merging `+e` and `-e` into a single FFN execution `(g_+ - g_-) E_e(x)` with custom load-balance (`L_aux`) and differentiable reward (`L_rwd`) losses. |
| **MC-MoE Case Study** | `MC-MoE` (PMQ + ODP) | [`q1moe/quant/mcmoe_profiler.py`](q1moe/quant/mcmoe_profiler.py) — Calibration sensitivity profiler + MILP bit-allocation (`scipy.optimize.milp`) + Online Dynamic Pruning (`online_dynamic_pruning`) with high-entropy token protection. |
| **Model-Agnostic Converter & Zero-OOM Streamer** | `Qwen1.5-MoE-A2.7B`, `Mixtral`, etc. | [`q1moe/models/inspector.py`](q1moe/models/inspector.py), [`q1moe/models/converter.py`](q1moe/models/converter.py) — Supports both `nn.ModuleList` experts and fused 3D `gate_up_proj`/`down_proj` layouts, plus layer-by-layer `.safetensors` streaming conversion. |
| **Retro-Training & Auto-Feedback Pipelines** | Closed-loop accuracy + speed | [`q1moe/pipelines/teacher_cache.py`](q1moe/pipelines/teacher_cache.py), [`q1moe/pipelines/retro_trainer.py`](q1moe/pipelines/retro_trainer.py), [`q1moe/pipelines/auto_feedback.py`](q1moe/pipelines/auto_feedback.py) — Sparse top-128 teacher distillation cache, Mode-1 (scales + router) & Mode-2 (full STE) QAT, and closed-loop Pareto controller. |
| **`llama.cpp` Kernels & GGUF v3** | C++ / GGML runtime | [`cpp/q1moe_ggml.h`](cpp/q1moe_ggml.h), [`cpp/q1moe_ggml.cpp`](cpp/q1moe_ggml.cpp), [`q1moe/export/gguf_writer.py`](q1moe/export/gguf_writer.py), [`scripts/integrate_llama_cpp.py`](scripts/integrate_llama_cpp.py) — Native `block_tq1_g128` (`GGML_TYPE_TQ1_G128 = 41`), FWHT-128, OpenMP GEMV, and `q1moe_moe_forward_f32` skipping zero-compute slots. |
| **Colab Viability Prototype** | End-to-end GPU runbook | [`notebooks/q1moe_colab_prototype.ipynb`](notebooks/q1moe_colab_prototype.ipynb) |

## Quickstart (NixOS / Linux)

```bash
# Enter reproducible environment with PyTorch, Transformers, SciPy, CMake, GCC
nix-shell shell.nix

# Build C++ kernels and run Qwen1.5-MoE-A2.7B dimension benchmark
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j4
./cpp/build/q1moe_bench

# Run full test suite (PyTorch + C++ ctypes parity + GGUF + pipelines)
pytest tests -v

# CLI smoke check
python3 -m q1moe.cli inspect --synthetic
python3 -m q1moe.cli bench --cpp
```

## Integrating with `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp
python3 scripts/integrate_llama_cpp.py --llama-cpp-dir ./llama.cpp --verify-syntax
```
