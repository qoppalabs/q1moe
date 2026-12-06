# q1moe results (2026-12-03, Qwen1.5-MoE-A2.7B-Chat, Colab Ampere GPU, batch 1, greedy, fp16)

| Area | Item | Result | Note |
|---|---|---|---|
| Compression | Whole model | 26.67 → 6.01 GiB (4.44×) | GGUF file 6.02 GiB |
| Compression | Routed experts | 23.20 → 2.54 GiB (9.14×) | ternary TQ1_G128, 1.75 bpw |
| Compression | Shared expert, attention, lm_head | FP16 | not quantized |
| Training | Fresh ternary PTQ | PPL 41863, KL 9.96 | loops |
| Training | Best cycle (25 steps, scales + router) | PPL 25.43 (+3.2% vs 24.64), KL 0.33 | exported |
| Parity | hf → converted (quantization) | KL 0.794, top-1 0.671 | all quality loss is here |
| Parity | converted → gguf (export) | KL 4.4e-5, top-1 1.000 | exact |
| Parity | gguf → triton (fused kernels) | KL 1.6e-5, top-1 1.000 | exact |
| Parity | triton → graph (CUDA graph) | KL 1.2e-5, top-1 1.000 | exact |
| Loops | All backends | EOS 100%, max repeat span 0 | no looping |
| Speed | hf FP16 | 23.4 tok/s, TTFT 0.09 s | baseline |
| Speed | gguf eager | 5.6 tok/s, TTFT 0.98 s | 0.24× |
| Speed | triton fused | 10.9 tok/s, TTFT 0.11 s | 0.46×, CPU dispatch bound |
| Speed | **graph (triton + CUDA graph)** | **68.0 tok/s, TTFT 0.10 s** | **2.9× HF** |
| Profile (triton, pre-graph) | GPU vs wall per token | 21.5 ms vs 92 ms | ~2k small ops/token from Python |
| Profile (triton, pre-graph) | `_tq1_rows_kernel` | 120 µs × 48 launches = 5.8 ms/token | 27% of GPU time; still to tune |
| Profile (graph path) | — | pending | not run yet |
| Roofline (est.) | Ternary expert reads | 0.18 GB/token ≈ 0.12 ms | kernel ~50× off |
| Roofline (est.) | FP16 dense reads | 3.1 GB/token ≈ 2 ms | shared 1.66, attn 0.80, lm_head 0.62 GB |
| Next (est.) | Byte-plane kernel + split-K + autotune | 5.8 → ~1 ms/token | ~95–100 tok/s |
| Next | Router/ODP op fusion, quantize shared expert, MTP drafting | not started | |
| Next | Quality: knowledge eval, more distill data/steps | not started | unseen-prompt KL 0.79 vs train 0.33 |
