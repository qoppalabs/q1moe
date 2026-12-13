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
| **`llama.cpp` Kernels & GGUF v3** | C++ / GGML runtime | [`cpp/q1moe_ggml.h`](cpp/q1moe_ggml.h), [`cpp/q1moe_ggml.cpp`](cpp/q1moe_ggml.cpp), [`q1moe/export/gguf_writer.py`](q1moe/export/gguf_writer.py), [`scripts/integrate_llama_cpp.py`](scripts/integrate_llama_cpp.py) — `GGML_TYPE_PTQ1_0 = 143` in native GGUF files, `block_tq1_g128` in the C++ runtime, FWHT-128, OpenMP GEMV, and `q1moe_moe_forward_f32` skipping zero-compute slots. |
| **Colab Viability Prototype** | End-to-end GPU / TPU runbook | [`notebooks/q1moe_colab_prototype.ipynb`](notebooks/q1moe_colab_prototype.ipynb) |
| **TPU (`torch_xla`) & Telemetry** | Static-shape XLA dispatch + Expert Taxa | [`q1moe/device.py`](q1moe/device.py), [`q1moe/models/tc_router.py`](q1moe/models/tc_router.py) — Auto-detects CUDA GPUs and Google Colab TPUs (`--device tpu`/`auto`), avoids XLA dynamic-shape recompiles via masked static dispatch, and reports expert/model compression taxa. |

## Compression Size & Expert Taxa (`Qwen/Qwen1.5-MoE-A2.7B-Chat`)

| Metric | Original (BF16 / FP16) | Q1MoE (`quantize_shared_experts=False`) | Q1MoE (`quantize_shared_experts=True`) |
| --- | --- | --- | --- |
| **Routed Experts (60 × 24 layers, `12.46B` params)** | `23.20 GiB` (`24.91 GB`) | **`2.54 GiB`** (`1.75 bpw`) | **`2.54 GiB`** (`1.75 bpw`) |
| **Routed Expert Compression Taxa** | — | **`89.06%` (`9.14x`)** | **`89.06%` (`9.14x`)** |
| **All Experts (Routed + Shared `13.28B` params)** | `24.75 GiB` | `4.08 GiB` (**`83.49%` / `6.06x`**) | `2.71 GiB` (**`89.06%` / `9.14x`**) |
| **Total Model / Exported GGUF Size** | `26.67 GiB` (`28.63 GB`) | **`~6.01 GiB`** (**`77.47%` / `4.44x`**) | **`4.64 GiB`** (**`82.60%` / `5.75x`**) |

## Local chat with the original expert layout

For a PC with enough memory for about 14.2 GiB of weights plus the runtime and KV cache, use
llama.cpp's Q8_0 conversion of the original Hugging Face model. It retains all 60 experts and
1,408 channels per expert. The source directory must include the weights, config and tokenizer.

```bash
python ~/llama.cpp/convert_hf_to_gguf.py /path/to/Qwen1.5-MoE-A2.7B-Chat \
  --outtype q8_0 --outfile checkpoints/qwen15-q8_0.gguf
~/llama.cpp/build/bin/llama-simple-chat -m checkpoints/qwen15-q8_0.gguf -ngl 0 -c 2048
```

## Run a native Q1MoE `.gguf` directly (no build, no llama.cpp)

```bash
pip install git+https://github.com/qoppalabs/q1moe          # torch + transformers only
q1moe chat  --gguf model.gguf --prompt "Explain photosynthesis in 3 bullets."   # one-shot
q1moe chat  --gguf model.gguf                                                   # interactive
q1moe serve --gguf model.gguf --port 8000                                       # OpenAI-compatible API
```

Needs ~6 GiB RAM/VRAM (`--device cuda` if you have a GPU, CPU is slow). Only the tokenizer, `config.json`
and `generation_config.json` of the base model are downloaded from Hugging Face; use `--hf-model <dir>` for
offline use. Replies stop at the chat end-of-turn token and use the base model's repetition penalty; pass
`--repetition-penalty 1.1` if a heavily compressed model starts looping.

On CUDA, `chat` and `serve` run each MoE layer through fused Triton kernels
([`q1moe/quant/tq1_triton.py`](q1moe/quant/tq1_triton.py), [`q1moe/export/fused_kernels.py`](q1moe/export/fused_kernels.py))
in about 11 launches instead of ~85 small ops: one fp32 GEMV for router + shared-expert gate + constant-expert
alphas, one routing kernel (softmax, top-k, ODP with the batch's entropy protection, TC-MoE signs,
zero-computation weights), sign + butterfly-Hadamard rotation fused with Q8 activation quantization, gate+up and
down matmuls that read the packed trits directly, SwiGLU, the shared expert and one combine kernel. Decode
multiplies with int8 `dp4a` (raw digits {0,1,2}, the bias removed with the exact integer activation sum, as
PrismML's PTQ1_0 kernels do; split over K so a single token fills the GPU, autotuned on first load). Prefill (64+
expert assignments) sorts the assignments by expert on the GPU and runs int8 tensor-core tiles per expert on
compute capability 8.0+; older GPUs (T4) prefill with fp32 activations instead (the fp16 tile variant took ~19 s
to the first token on a T4, vs 0.3 s). When every expert shares one rotation (`ternary.sign_scope: width`) the
activations are rotated once per token instead of once per expert slot. `Q1MOE_TQ1_FP32=1` keeps fp32
activations (exact, slower). RMSNorm, rotary embedding (bit-identical to the HF function) and the q/k/v
projections (one GEMM) are fused too, and ternary attention / output head (`ternary.quantize_attention`,
`ternary.quantize_lm_head`: model changes, retrain and check) run through the same int8 kernels and stay
1.75 bpw in the GGUF. Routing stays on the GPU (no host syncs). Up to 4096 tokens per call; longer prompts,
training, mixed-precision layers and GPUs below compute capability 7.0 (e.g. P100) use the eager path.
`--no-fused` turns it off.

From a source checkout, `q1moe chat` and `q1moe serve` accept `--cpp` for CPU inference (CMake and C++17).
`Q1MOE_CPP_INT8=1` enables Q8 activations, repacks trits into two-bit lanes in RAM, and runs single-token
Q4_0 projections directly on the packed weights. It changes numerics and uses additional RAM for the packed
copies. The default C++ path uses FP32 activations.

### Experimental compact preset

[`configs/compact.yaml`](configs/compact.yaml) keeps 1,024 channels per routed expert. During streaming
conversion on CPU or CUDA, `calibrate_experts` ranks channels by observed SwiGLU activation energy and
weight norms. It fits the existing ternary scales to the teacher's projections, including the full-width
down projection. Each fit uses up to 384 tokens and checks four bounded updates on a reserved quarter
of those tokens. The shared down projection then fits the remaining error of the combined MoE output.
Experts with fewer than 64 tokens use weight norms alone. Padding and validation chats are excluded.
The preset quantizes routed and shared experts to ternary g128 and stores
embeddings, attention and the output head as Q4_0. The CUDA path expands Q4_0 to FP16 on load.
The native GGUF reached 2.56 GiB on Qwen1.5-MoE-A2.7B-Chat. **The untrained conversion produced repetitive,
incorrect answers.** Use it for experiments, retrain with `run-all`, and check quality before deployment.
The compact preset mixes next-token cross-entropy (weight 0.025) with distillation (weight 1, temperature 1).
For complete Qwen chats, `final_eos_weight: 24.0` gives the final assistant end token 24 times the
weight of an ordinary token within the normalized cross-entropy loss. Validation stays unweighted.
During training, `kd_repeat_weight: 2.0` doubles the relative distillation weight when a predicted bigram
repeats within 32 tokens and both the teacher's top prediction and the training answer disagree with it.
New teacher caches record the probability mass of the top 128 tokens so the loss can treat all other tokens
as one group. Older caches still work with the original top-128 approximation. With no zero experts,
the peak learning rate halves on each subsequent cycle and the skip target stays zero.

Use a separate output directory for each conversion. When reusing `init` and `teacher_cache.pt`,
`run-all --config` applies the training and Auto-Feedback settings again. The compact YAML reserves
four chats for Auto-Feedback validation. Both teacher and student score the same tokens on this fixed split.
Compact requires zero increase in validation perplexity or better. Once two cycles pass generation and
meet the KL limit but miss this target, the lower validation perplexity wins.
The separate generation prompts check for loops. Older caches lack per-chat teacher losses, so use a fresh
output directory. For conversions without expert calibration, `auto_feedback.validation_samples: 0`
scores the training chats instead.

```bash
q1moe run-all --config configs/compact.yaml --out checkpoints/compact-training \
  --gguf checkpoints/compact-training/tuned.gguf --device cuda
```

For CPU conversion, `Q1MOE_CPP_QUANT=1` enables the native quantizer on aligned, bias-free projections
with default grid settings and no activation weighting or STE.

On top of that, generation uses a static KV cache and replays each decode step as one CUDA graph
([`q1moe/export/graph_decode.py`](q1moe/export/graph_decode.py)): at batch 1 the step is otherwise bound by
Python/dispatch overhead for thousands of small ops, not by the GPU. The next step is queued before the host
reads the current token, so the GPU does not wait on Python between tokens, and each step attends only to the
power-of-two bucket of filled cache positions (one graph per bucket) instead of the whole static cache.
`Q1MOE_KV_INT8=1` stores the KV cache as int8 (one scale per head and position: half the cache memory and read
traffic) and decodes with a Triton flash-decoding kernel that reads it directly
([`q1moe/export/kv_quant.py`](q1moe/export/kv_quant.py)); it changes numerics slightly, so check it with
`diagnose` before relying on it. Greedy and sampling (repetition
penalty, temperature, top-k, top-p) run there; other `generate()` options, or a step that cannot be captured, fall
back automatically. `--no-cuda-graph` turns it off.

## Run on PrismML llama.cpp (PTQ1_0)

[PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) has CPU (x86/ARM), CUDA, Metal, Vulkan and
SYCL kernels for `PTQ1_0`, which stores exactly our ternary g128 groups (128 trits + one fp16 scale in 28 bytes,
1.75 bpw) in another byte order. The native GGUF already writes its ternary tensors as `PTQ1_0` (type 143;
older files used a private id 41, which upstream llama.cpp now uses for `Q1_0`, and still load here).

The fork rotates matmul inputs itself (`prism.hadamard`: the same normalized Sylvester Hadamard, block 128) but
with one sign vector per input width, so a Prism-targeted model is converted with shared signs and without
mixed-precision experts. Its stock graph has no MoE++ zero/copy/constant experts, TC-MoE, gating residuals or
router biases; [`cpp/prism_q1moe_moepp.patch`](cpp/prism_q1moe_moepp.patch) adds them to the `qwen2moe` graph
(router `(2×)E + Z` wide, a slot that picks a zero-computation expert is skipped in the expert matmuls: ggml
`mul_mat_id` id −1; CUDA/ROCm/MUSA have no skip ids yet, so there that slot runs an unused expert with weight 0).
Two presets, each retro-trained as usual (different models: check `q1moe diagnose` against the default one):

```yaml
# q1moe_prism.yaml (q1moe router; needs prism_q1moe_moepp.patch) -> q1moe run-all --config q1moe_prism.yaml ...
ternary: {sign_scope: width}
mc_moe: {enabled: false}   # also disables ODP, which the patched graph does not apply
```

```yaml
# prism.yaml (stock PrismML graph)
ternary: {sign_scope: width}
moe_pp: {num_zero_experts: 0, num_copy_experts: 0, num_constant_experts: 0, gating_residuals: false}
tc_moe: {enabled: false, target_skip_ratio: 0.0}
mc_moe: {enabled: false}
retro_train: {train_router_bias: false}
auto_feedback: {min_skip_ratio: 0.0}
```

```bash
q1moe export-prism --checkpoint checkpoints/qwen15_prism/tuned --out checkpoints/qwen15_prism_hf
# in a PrismML-Eng/llama.cpp checkout; Qwen1.5-MoE (qwen2moe) first needs:
#   git apply /path/to/q1moe/cpp/prism_qwen2moe_hadamard.patch
#   git apply /path/to/q1moe/cpp/prism_q1moe_moepp.patch   # q1moe_prism preset
python convert_hf_to_gguf.py checkpoints/qwen15_prism_hf --outtype f16 --outfile qwen15-f16.gguf
llama-quantize --pure --tensor-type '\.(ffn_gate_exps|ffn_up_exps|ffn_down_exps)\.weight$=ptq1_0' \
  --tensor-type '.*=f16' qwen15-f16.gguf qwen15-ptq1_0.gguf PTQ1_0
```

`export-prism` writes an HF checkpoint of the folded fp16 weights (exactly trits × fp16 scale, so the `PTQ1_0`
pack is lossless), the tokenizer and the `hadamard_packing.json` manifest the fork's converter reads, refuses
models it cannot express, and prints the `llama-quantize` line for that model (it adds the shared expert when it
is ternary). With the q1moe router it also writes the full router, `q1moe_*` tensors (kept F32) and a `q1moe`
config entry that the patched converter turns into `q1moe.*` GGUF metadata. On a mini Qwen2-MoE the fork's CPU
build matches the PyTorch logits to KL 9e-8 (stock router) and 1.3e-7 (MoE++ + TC-MoE + gating residuals + router
bias, with skipped slots; the weight-0 fallback gives the same logits).

## Diagnose looping or bad replies

```bash
q1moe diagnose --hf-model Qwen/Qwen1.5-MoE-A2.7B-Chat \
  --checkpoint checkpoints/qwen15_run/tuned --gguf checkpoints/qwen15.gguf --device cuda
```

Runs the same prompts with the same greedy decoding through the base HF model, the converted checkpoint, the
GGUF Python loader, the fused Triton kernels (CUDA), the CUDA-graph decoder and the C++ MoE kernel (CPU), one at a
time. It logs eos ids, repetition penalty, generated
ids, stop reason and loop metrics, and scores each backend on the base model's own replies: a large KL between
neighbours pins the step (hf→converted quantization, converted→gguf export, gguf→triton / →cpp runtime). If the base
model already loops, it is a decoding/teacher issue, not compression. A speed table reports batch-1 greedy
tok/s per backend (warm-up excluded), split into time to first token (prefill) and the decode rate after it; compare
`--backends hf,gguf,triton,graph` on the same GPU. Pick backends with `--backends`
(e.g. `converted,gguf,cpp` when the base model does not fit). Auto-Feedback runs the same loop metrics on
held-out prompts every cycle (`--gen-eval-tokens`). By default, **each reply** must be nonempty, have at
most 10% repeated 4-grams and have no repeated span longer than 16 tokens. The report counts failures
per prompt. Excessive repetition or EOS regressions relative to the first clean cycle also fail the overall check.
Each cycle records `failed_checks` with the missed limits. Zero empty or looping replies can still
coincide with a low EOS rate, high KL or factual errors.
Auto-Feedback prefers cycles that pass these checks even if all cycles miss the PPL or KL targets. If every
cycle fails generation, it warns and prefers fewer empty replies, then fewer failed prompts, then the smallest worst repetition ratio
relative to the two caps. Ties use the sum of those ratios, then PPL and KL. A selected cycle can still fail.

With skipping disabled and validation enabled, training tracks a separate recovery checkpoint.
Among cycles with no empty or looping replies, it prefers those within the PPL budget, then lower KL.
If generation regresses, the next cycle starts from those weights. This keeps progress after a missed
EOS without changing the export checks. The cycle log names the starting cycle.

## Quickstart (GPU / TPU / NixOS)

On Kaggle, enable **GPU T4 x2** and **Internet**. Import one notebook per session.

- [Q8_0 vs FP16](notebooks/q1moe_kaggle_quality.ipynb) builds stock llama.cpp with CUDA, exports the full-width
  Q8_0 model for local chat and records prefill, decode, WikiText-2 perplexity and a greedy reply. It runs the
  same workload on FP16 when GPU memory and disk permit. Download the GGUF and JSON from the notebook output.
- [Q1MoE retraining](notebooks/q1moe_kaggle.ipynb) defaults to the experimental `compact` preset.
  In a fresh session it adds 112 short conversations from [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
  to the 32 built-ins. Each of up to four cycles uses 64 two-chat updates and scores the other 16 chats for model selection.
  `--training-seed 42` fixes the training shuffle across fresh and cached conversions. CUDA results can still vary.
  Validation guides checkpoint selection. Use independent prompts before judging baseline quality.
  For unpublished changes, attach this checkout at `/kaggle/input/q1moe` or import the bundled
  `checkpoints/q1moe_kaggle_ready.ipynb` if available. Training uses one GPU. On T4 the speed table
  compares Q1MoE backends only. The teacher cache supplies the baseline perplexity.

```bash
# Auto-detect CUDA GPU or Colab TPU (torch_xla)
python3 -m q1moe.cli run-all \
  --model Qwen/Qwen1.5-MoE-A2.7B-Chat \
  --out checkpoints/qwen15_run \
  --gguf checkpoints/qwen15-moe-a2.7b-q1moe-tq1_g128.gguf \
  --device auto

# Explicit Colab TPU execution
python3 -m q1moe.cli run-all --device tpu --out checkpoints/qwen15_tpu --gguf checkpoints/qwen15-tpu.gguf

# Distill on your own chats too (one {"messages": [{"role": ..., "content": ...}]} per line).
# The 32 built-in chats are only ~2.2k tokens; more data is the main lever for output quality.
python3 -m q1moe.cli run-all --calib-jsonl my_chats.jsonl --out checkpoints/qwen15_run --device auto
```

The shared expert stays FP16 by default and is then the largest per-token read at batch 1 (~1.66 GB for
Qwen1.5-MoE, ~1.1 ms on an A100). To make it ternary like the routed experts (1.75 bpw, ~0.18 GB), convert with
a config that sets it; retro-training then also trains its group scales, and the GGUF loader, `chat`/`serve`
and the fused kernels pick it up automatically. It changes the model, so compare `q1moe diagnose` KL/loop
metrics against the FP16-shared run before switching:

```yaml
# shared_ternary.yaml -> q1moe run-all --config shared_ternary.yaml ...
ternary:
  quantize_shared_experts: true
```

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

## Resume interrupted training

```bash
# Start a 1,000-step run; save after each 50 steps and after the final step.
q1moe retro-train --checkpoint checkpoints/init --cache checkpoints/teacher_cache.pt \
  --out checkpoints/retro --steps 1000 --checkpoint-every 50 --device cuda

# Resume from the last saved step, using the saved schedule and batch order.
q1moe retro-train --checkpoint checkpoints/init --cache checkpoints/teacher_cache.pt \
  --out checkpoints/retro --resume-training --device cuda

# Start Auto-Feedback; save its evaluation baseline and each completed cycle.
q1moe auto-feedback --checkpoint checkpoints/init --cache checkpoints/teacher_cache.pt \
  --out checkpoints/feedback --cycles 10 --device cuda
# After an interruption, rerun with --resume-training to skip completed cycles.
```

Resume needs the original converted checkpoint, the same teacher cache and device type, and the same `--out`.
The saved run settings take precedence over `--steps`, `--cycles`, and `--steps-per-cycle`.
Auto-Feedback restarts only the unfinished cycle; its optimizer and scheduler already start fresh each cycle.
Use a new output directory to start a new run.

`retro_train_state.pt` and `auto_feedback_state.pt` are separate from the final model. Each save replaces
its previous checkpoint only after writing the new one, so leave disk space for both copies. On Colab or
preemptible machines, keep the input files and output directory on persistent storage with atomic renames.

## Integrating with `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp
python3 scripts/integrate_llama_cpp.py --llama-cpp-dir ./llama.cpp --verify-syntax
```
