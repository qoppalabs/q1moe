#include "q1moe_ggml.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

int main() {
    // Qwen/Qwen1.5-MoE-A2.7B-Chat exact dimensions:
    // hidden_size = 2048 (16 * 128), moe_intermediate_size = 1408 (11 * 128), E = 60, K = 4
    const int D = 2048;
    const int D_FF = 1408;
    const int E = 60;
    const int K = 4;
    const int Z = 4;
    const int n_tokens = 32;

    std::printf("=== Q1MoE C++ TQ1_G128 + MoE++ Zero-Compute Benchmark ===\n");
    std::printf("TQ1_G128 block size: %zu bytes (%.4f bpw)\n", sizeof(block_tq1_g128),
                (sizeof(block_tq1_g128) * 8.0) / static_cast<double>(QK_TQ1_G128));
    std::printf("Target architecture: Qwen1.5-MoE-A2.7B (D=%d, D_ff=%d, E=%d, K=%d)\n", D, D_FF, E, K);

    // 1. Accuracy sanity check on D=2048 -> D_FF=1408 with Hadamard rotation
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<float> w_fp32(static_cast<size_t>(D_FF) * D);
    for (float& v : w_fp32) v = dist(rng);
    // Inject outliers to test Hadamard rotation resilience
    for (int r = 0; r < D_FF; r += 32) w_fp32[static_cast<size_t>(r) * D + 7] = 1.8f;

    std::vector<float> x_ref(D);
    for (float& v : x_ref) v = dist(rng) * 5.0f;

    std::vector<float> y_fp32(D_FF, 0.0f);
    for (int r = 0; r < D_FF; ++r) {
        double acc = 0.0;
        for (int c = 0; c < D; ++c) acc += static_cast<double>(w_fp32[static_cast<size_t>(r) * D + c]) * x_ref[c];
        y_fp32[r] = static_cast<float>(acc);
    }

    std::vector<float> signs(D);
    q1moe_generate_signs(D, 0x514D4F45ULL, "bench.gate", signs.data());

    std::vector<float> w_rot = w_fp32;
    q1moe_fwht_inplace(w_rot.data(), D_FF, D, signs.data(), 128);
    const int blocks_in = D / QK_TQ1_G128;
    std::vector<block_tq1_g128> w_tq1(static_cast<size_t>(D_FF) * blocks_in);
    for (int r = 0; r < D_FF; ++r) {
        q1moe_quantize_row_tq1_g128(w_rot.data() + static_cast<size_t>(r) * D,
                                    w_tq1.data() + static_cast<size_t>(r) * blocks_in, D);
    }

    std::vector<float> x_rot = x_ref;
    q1moe_fwht_inplace(x_rot.data(), 1, D, signs.data(), 128);
    std::vector<float> y_tq1(D_FF, 0.0f);
    q1moe_gemv_tq1_g128(D_FF, D, w_tq1.data(), x_rot.data(), nullptr, y_tq1.data());
    std::printf("Hadamard + TQ1_G128 vs FP32 cosine similarity (D=2048->1408): %.5f\n", cosine_sim(y_fp32, y_tq1));

    // 2. Full MoE layer throughput sweep across Zero-Computation skip ratios (0%, 25%, 50%)
    const int blocks_inter = D_FF / QK_TQ1_G128;
    std::vector<block_tq1_g128> gate_exps(static_cast<size_t>(E) * D_FF * blocks_in);
    std::vector<block_tq1_g128> up_exps(static_cast<size_t>(E) * D_FF * blocks_in);
    std::vector<block_tq1_g128> down_exps(static_cast<size_t>(E) * D * blocks_inter);
    for (size_t i = 0; i < gate_exps.size(); ++i) {
        gate_exps[i].d = q1moe_fp32_to_fp16(0.02f);
        up_exps[i].d = q1moe_fp32_to_fp16(0.02f);
        std::memset(gate_exps[i].qs, 121, Q1MOE_TQ1_PACKED_BYTES);
        std::memset(up_exps[i].qs, 121, Q1MOE_TQ1_PACKED_BYTES);
    }
    for (size_t i = 0; i < down_exps.size(); ++i) {
        down_exps[i].d = q1moe_fp32_to_fp16(0.02f);
        std::memset(down_exps[i].qs, 121, Q1MOE_TQ1_PACKED_BYTES);
    }

    const int M = 2 * E + Z;
    const int32_t zero_types[4] = {0, 1, 2, 2};
    std::vector<float> x_batch(static_cast<size_t>(n_tokens) * D);
    for (float& v : x_batch) v = dist(rng);

    std::vector<float> router_w(static_cast<size_t>(M) * D, 0.0f);
    for (int m = 0; m < E; ++m) {
        for (int d = 0; d < D; ++d) router_w[static_cast<size_t>(m) * D + d] = dist(rng);
    }
    std::vector<float> router_b(M, 0.0f);
    for (int m = E; m < 2 * E; ++m) router_b[m] = -5.0f;

    std::vector<float> const_proj_w(2 * 2 * D, 0.0f);
    std::vector<float> const_proj_b(2 * 2, 0.0f);
    std::vector<float> const_vec(2 * D, 0.01f);
    std::vector<float> out(static_cast<size_t>(n_tokens) * D, 0.0f);

    const float skip_biases[3] = {-100.0f, 1.45f, 1.85f};
    const char* labels[3] = {"Baseline (0% zero-skip)", "Moderate MoE++ (~25%+ skip)", "Aggressive MoE++ (~50%+ skip)"};
    double base_tok_s = 0.0;

    for (int idx = 0; idx < 3; ++idx) {
        router_b[2 * E] = skip_biases[idx];
        router_b[2 * E + 1] = (idx == 2) ? skip_biases[idx] : -100.0f;
        router_b[2 * E + 2] = -100.0f;
        router_b[2 * E + 3] = -100.0f;
        int64_t skipped = 0;
        auto t0 = std::chrono::steady_clock::now();
        q1moe_moe_forward_f32(
            n_tokens, D, D_FF, E, K, 1, Z, zero_types, 1, 1,
            x_batch.data(), router_w.data(), router_b.data(),
            nullptr, nullptr, 0.0f,
            /*odp_threshold=*/0.0f, /*odp_protect_quantile=*/0.85f,
            gate_exps.data(), up_exps.data(), down_exps.data(),
            nullptr, nullptr, nullptr, 128, 128,
            /*expert_dense_slot=*/nullptr, nullptr, nullptr, nullptr,
            const_proj_w.data(), const_proj_b.data(), const_vec.data(),
            /*has_shared_expert=*/0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 128, 128,
            nullptr, nullptr, nullptr, nullptr,
            out.data(), nullptr, &skipped
        );
        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();
        double tok_s = n_tokens / std::max(secs, 1e-9);
        if (idx == 0) base_tok_s = tok_s;
        double skip_pct = (100.0 * static_cast<double>(skipped)) / static_cast<double>(n_tokens * K);
        std::printf("%-32s | skip=%5.1f%% | %.2f ms/tok | %.1f tok/s | %.2fx\n",
                    labels[idx], skip_pct, (secs * 1000.0) / n_tokens, tok_s, tok_s / std::max(base_tok_s, 1e-9));
    }
    return 0;
}
