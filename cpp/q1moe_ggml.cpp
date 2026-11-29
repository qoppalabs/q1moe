#include "q1moe_ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

int8_t g_tq1_lut[243][5];
std::once_flag g_lut_init_flag;

void init_tq1_lut() {
    for (int code = 0; code < 243; ++code) {
        int v = code;
        for (int i = 0; i < 5; ++i) {
            g_tq1_lut[code][i] = static_cast<int8_t>((v % 3) - 1);
            v /= 3;
        }
    }
}

inline void ensure_lut() {
    std::call_once(g_lut_init_flag, init_tq1_lut);
}

inline uint64_t fnv1a_64(const char* s) {
    uint64_t h = 0xCBF29CE484222325ULL;
    while (*s != '\0') {
        h ^= static_cast<uint8_t>(*s++);
        h *= 0x100000001B3ULL;
    }
    return h;
}

inline uint64_t splitmix64_next(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

void fwht_128_vec(float* v) {
    // 7-stage unrolled butterfly for block_size = 128
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                float a = v[base + j];
                float b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) {
        v[i] *= inv_sqrt_128;
    }
}

void fwht_generic_vec(float* v, int block_size) {
    for (int step = 1; step < block_size; step <<= 1) {
        for (int base = 0; base < block_size; base += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                float a = v[base + j];
                float b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(block_size));
    for (int i = 0; i < block_size; ++i) {
        v[i] *= inv_sqrt;
    }
}

}  // namespace

extern "C" {

uint16_t q1moe_fp32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 16) & 0x8000U;
    uint32_t exp = (x >> 23) & 0xFFU;
    uint32_t mant = x & 0x7FFFFFU;

    if (exp == 0xFFU) {
        return static_cast<uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0U));
    }
    int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x800000U) >> (1 - new_exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000U) >> 13));
    }
    uint32_t rounded_mant = mant + 0x1000U;
    if (rounded_mant & 0x800000U) {
        rounded_mant = 0;
        new_exp += 1;
        if (new_exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00U);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (rounded_mant >> 13));
}

float q1moe_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t out = 0;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFU;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(float));
    return res;
}

void q1moe_generate_signs(int dim, uint64_t seed, const char* layer_tag, float* out_signs) {
    std::string key = std::to_string(seed) + ":" + (layer_tag ? layer_tag : "");
    uint64_t state = fnv1a_64(key.c_str());
    for (int i = 0; i < dim; ++i) {
        uint64_t z = splitmix64_next(state);
        out_signs[i] = ((z & 1ULL) == 0ULL) ? 1.0f : -1.0f;
    }
}

void q1moe_fwht_inplace(
    float* x,
    int n_vecs,
    int dim,
    const float* signs,
    int block_size
) {
    for (int r = 0; r < n_vecs; ++r) {
        float* row = x + static_cast<size_t>(r) * dim;
        if (signs != nullptr) {
            for (int i = 0; i < dim; ++i) {
                row[i] *= signs[i];
            }
        }
        if (block_size <= 1) {
            continue;
        }
        int num_blocks = dim / block_size;
        if (block_size == 128) {
            for (int b = 0; b < num_blocks; ++b) {
                fwht_128_vec(row + b * 128);
            }
        } else {
            for (int b = 0; b < num_blocks; ++b) {
                fwht_generic_vec(row + b * block_size, block_size);
            }
        }
    }
}

void q1moe_quantize_row_tq1_g128(const float* src, block_tq1_g128* dst, int k) {
    const int nb = (k + QK_TQ1_G128 - 1) / QK_TQ1_G128;
    const int powers[5] = {1, 3, 9, 27, 81};

    for (int b = 0; b < nb; ++b) {
        float buf[QK_TQ1_G128];
        int valid = std::min(QK_TQ1_G128, k - b * QK_TQ1_G128);
        float sum_abs = 0.0f;
        for (int i = 0; i < QK_TQ1_G128; ++i) {
            float val = (i < valid) ? src[b * QK_TQ1_G128 + i] : 0.0f;
            buf[i] = val;
            sum_abs += std::fabs(val);
        }
        float mu = std::max(sum_abs / static_cast<float>(QK_TQ1_G128), 1e-8f);
        float best_err = 1e30f;
        float best_scale = 0.0f;
        int8_t best_trits[130];
        std::memset(best_trits, 0, sizeof(best_trits));

        for (int g = 0; g < 15; ++g) {
            float gamma = 0.45f + (0.50f * g) / 14.0f;
            float thresh = gamma * mu;
            float num = 0.0f;
            float den = 1e-8f;
            int8_t cand[128];
            for (int i = 0; i < 128; ++i) {
                int8_t t = 0;
                if (std::fabs(buf[i]) > thresh) {
                    t = (buf[i] >= 0.0f) ? 1 : -1;
                }
                cand[i] = t;
                num += buf[i] * static_cast<float>(t);
                den += static_cast<float>(t * t);
            }
            float delta = num / den;
            float err = 0.0f;
            for (int i = 0; i < 128; ++i) {
                float diff = buf[i] - delta * static_cast<float>(cand[i]);
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_scale = delta;
                std::memcpy(best_trits, cand, 128);
            }
        }

        for (int it = 0; it < 4; ++it) {
            float safe_s = (std::fabs(best_scale) > 1e-8f) ? best_scale : 1.0f;
            float num = 0.0f;
            float den = 1e-8f;
            for (int i = 0; i < 128; ++i) {
                float q = std::round(buf[i] / safe_s);
                int8_t t = static_cast<int8_t>(std::max(-1.0f, std::min(1.0f, q)));
                best_trits[i] = t;
                num += buf[i] * static_cast<float>(t);
                den += static_cast<float>(t * t);
            }
            best_scale = num / den;
        }

        dst[b].d = q1moe_fp32_to_fp16(best_scale);
        for (int p = 0; p < Q1MOE_TQ1_PACKED_BYTES; ++p) {
            int acc = 0;
            for (int j = 0; j < 5; ++j) {
                int u = static_cast<int>(best_trits[p * 5 + j]) + 1;
                acc += u * powers[j];
            }
            dst[b].qs[p] = static_cast<uint8_t>(acc);
        }
    }
}

void q1moe_dequantize_row_tq1_g128(const block_tq1_g128* src, float* dst, int k) {
    ensure_lut();
    const int nb = (k + QK_TQ1_G128 - 1) / QK_TQ1_G128;
    for (int b = 0; b < nb; ++b) {
        const float d = q1moe_fp16_to_fp32(src[b].d);
        const uint8_t* qs = src[b].qs;
        int out_base = b * QK_TQ1_G128;
        int valid = std::min(QK_TQ1_G128, k - out_base);

        // 25 full bytes (125 elements) + 3 elements from byte 25
        for (int p = 0; p < 25; ++p) {
            const int8_t* lut = g_tq1_lut[qs[p]];
            for (int j = 0; j < 5; ++j) {
                int idx = p * 5 + j;
                if (idx < valid) {
                    dst[out_base + idx] = d * static_cast<float>(lut[j]);
                }
            }
        }
        const int8_t* tail = g_tq1_lut[qs[25]];
        for (int j = 0; j < 3; ++j) {
            int idx = 125 + j;
            if (idx < valid) {
                dst[out_base + idx] = d * static_cast<float>(tail[j]);
            }
        }
    }
}

float q1moe_vec_dot_tq1_g128_f32(int n, const block_tq1_g128* vx, const float* y_rot) {
    ensure_lut();
    const int nb = (n + QK_TQ1_G128 - 1) / QK_TQ1_G128;
    float sumf = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const float d = q1moe_fp16_to_fp32(vx[b].d);
        const uint8_t* qs = vx[b].qs;
        const float* yb = y_rot + b * QK_TQ1_G128;
        const int valid = std::min(QK_TQ1_G128, n - b * QK_TQ1_G128);
        float block_acc = 0.0f;

        if (valid == QK_TQ1_G128) {
            for (int p = 0; p < 25; ++p) {
                const int8_t* lut = g_tq1_lut[qs[p]];
                const float* yp = yb + p * 5;
                block_acc += static_cast<float>(lut[0]) * yp[0]
                           + static_cast<float>(lut[1]) * yp[1]
                           + static_cast<float>(lut[2]) * yp[2]
                           + static_cast<float>(lut[3]) * yp[3]
                           + static_cast<float>(lut[4]) * yp[4];
            }
            const int8_t* tail = g_tq1_lut[qs[25]];
            block_acc += static_cast<float>(tail[0]) * yb[125]
                       + static_cast<float>(tail[1]) * yb[126]
                       + static_cast<float>(tail[2]) * yb[127];
        } else {
            for (int p = 0; p < 25; ++p) {
                const int8_t* lut = g_tq1_lut[qs[p]];
                for (int j = 0; j < 5; ++j) {
                    int idx = p * 5 + j;
                    if (idx < valid) {
                        block_acc += static_cast<float>(lut[j]) * yb[idx];
                    }
                }
            }
            const int8_t* tail = g_tq1_lut[qs[25]];
            for (int j = 0; j < 3; ++j) {
                int idx = 125 + j;
                if (idx < valid) {
                    block_acc += static_cast<float>(tail[j]) * yb[idx];
                }
            }
        }
        sumf += d * block_acc;
    }
    return sumf;
}

void q1moe_gemv_tq1_g128(
    int out_features,
    int in_features,
    const block_tq1_g128* weight,
    const float* x_rot,
    const float* bias,
    float* out
) {
    const int blocks_per_row = (in_features + QK_TQ1_G128 - 1) / QK_TQ1_G128;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out_features >= 256)
#endif
    for (int row = 0; row < out_features; ++row) {
        float acc = q1moe_vec_dot_tq1_g128_f32(
            in_features,
            weight + static_cast<size_t>(row) * blocks_per_row,
            x_rot
        );
        if (bias != nullptr) {
            acc += bias[row];
        }
        out[row] = acc;
    }
}

void q1moe_moe_forward_f32(
    int n_tokens,
    int hidden_size,
    int moe_inter_size,
    int num_ffn_experts,
    int top_k,
    int norm_topk_prob,
    int num_zero_experts,
    const int32_t* zero_types,
    int tc_enabled,
    int merge_opposite_signs,
    const float* x,
    const float* router_w,
    const float* router_b,
    const float* prev_router_logits,
    const float* gate_res_proj,
    float gate_res_beta,
    float odp_threshold,
    const block_tq1_g128* gate_exps,
    const block_tq1_g128* up_exps,
    const block_tq1_g128* down_exps,
    const float* gate_signs,
    const float* up_signs,
    const float* down_signs,
    int block_size_in,
    int block_size_inter,
    const float* const_proj_w,
    const float* const_proj_b,
    const float* const_vec,
    int has_shared_expert,
    int shexp_inter_size,
    const block_tq1_g128* shexp_gate,
    const block_tq1_g128* shexp_up,
    const block_tq1_g128* shexp_down,
    const float* shexp_gate_signs,
    const float* shexp_up_signs,
    const float* shexp_down_signs,
    const float* shexp_gate_inp_w,
    float* out,
    float* out_router_logits,
    int64_t* out_skipped_ffn_slots
) {
    const int offset_zero = tc_enabled ? (2 * num_ffn_experts) : num_ffn_experts;
    const int total_choices = offset_zero + num_zero_experts;
    const int blocks_in = (hidden_size + QK_TQ1_G128 - 1) / QK_TQ1_G128;
    const int blocks_inter = (moe_inter_size + QK_TQ1_G128 - 1) / QK_TQ1_G128;

    std::vector<int> zero_to_const_idx(std::max(num_zero_experts, 1), -1);
    int c_counter = 0;
    for (int z = 0; z < num_zero_experts; ++z) {
        if (zero_types[z] == 2) {
            zero_to_const_idx[z] = c_counter++;
        }
    }

    int64_t total_skipped = 0;
    std::vector<float> logits(total_choices);
    std::vector<float> probs(total_choices);
    std::vector<int> topk_idx(top_k);
    std::vector<float> topk_w(top_k);
    std::vector<float> x_rot_gate(hidden_size);
    std::vector<float> x_rot_up(hidden_size);
    std::vector<float> gate_buf(moe_inter_size);
    std::vector<float> up_buf(moe_inter_size);
    std::vector<float> down_buf(hidden_size);
    std::vector<float> sh_gate_buf(std::max(shexp_inter_size, 1));
    std::vector<float> sh_up_buf(std::max(shexp_inter_size, 1));
    std::vector<float> eff_ffn_w(num_ffn_experts, 0.0f);
    std::vector<uint8_t> eff_ffn_active(num_ffn_experts, 0);

    for (int t = 0; t < n_tokens; ++t) {
        const float* xt = x + static_cast<size_t>(t) * hidden_size;
        float* ot = out + static_cast<size_t>(t) * hidden_size;
        std::fill(ot, ot + hidden_size, 0.0f);

        // 1. Router logits + optional MoE++ gating residual
        for (int m = 0; m < total_choices; ++m) {
            const float* rw = router_w + static_cast<size_t>(m) * hidden_size;
            float acc = (router_b != nullptr) ? router_b[m] : 0.0f;
            for (int d = 0; d < hidden_size; ++d) {
                acc += rw[d] * xt[d];
            }
            if (prev_router_logits != nullptr && gate_res_proj != nullptr && gate_res_beta != 0.0f) {
                const float* prev_t = prev_router_logits + static_cast<size_t>(t) * total_choices;
                const float* res_row = gate_res_proj + static_cast<size_t>(m) * total_choices;
                float res_acc = 0.0f;
                for (int j = 0; j < total_choices; ++j) {
                    res_acc += res_row[j] * prev_t[j];
                }
                acc += gate_res_beta * res_acc;
            }
            logits[m] = acc;
        }
        if (out_router_logits != nullptr) {
            std::memcpy(
                out_router_logits + static_cast<size_t>(t) * total_choices,
                logits.data(),
                static_cast<size_t>(total_choices) * sizeof(float)
            );
        }

        // 2. Softmax & Top-K
        float max_l = logits[0];
        for (int m = 1; m < total_choices; ++m) {
            max_l = std::max(max_l, logits[m]);
        }
        float sum_exp = 0.0f;
        for (int m = 0; m < total_choices; ++m) {
            float e = std::exp(logits[m] - max_l);
            probs[m] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / std::max(sum_exp, 1e-8f);
        for (int m = 0; m < total_choices; ++m) {
            probs[m] *= inv_sum;
        }

        std::vector<int> order(total_choices);
        for (int m = 0; m < total_choices; ++m) {
            order[m] = m;
        }
        std::partial_sort(
            order.begin(),
            order.begin() + top_k,
            order.end(),
            [&probs](int a, int b) {
                if (probs[a] != probs[b]) return probs[a] > probs[b];
                return a < b;
            }
        );

        float w_sum = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            topk_idx[s] = order[s];
            topk_w[s] = probs[order[s]];
            w_sum += topk_w[s];
        }
        if (norm_topk_prob) {
            float inv_w = 1.0f / std::max(w_sum, 1e-8f);
            for (int s = 0; s < top_k; ++s) {
                topk_w[s] *= inv_w;
            }
        }

        // Optional MC-MoE ODP pruning on non-top-1 slots
        if (odp_threshold > 0.0f && num_zero_experts > 0 && top_k > 1) {
            float w0 = std::max(topk_w[0], 1e-8f);
            bool pruned = false;
            for (int s = 1; s < top_k; ++s) {
                if ((topk_w[s] / w0) < odp_threshold) {
                    topk_idx[s] = offset_zero;
                    topk_w[s] = 0.0f;
                    pruned = true;
                }
            }
            if (pruned) {
                float rem = 0.0f;
                for (int s = 0; s < top_k; ++s) rem += topk_w[s];
                float inv_rem = 1.0f / std::max(rem, 1e-8f);
                for (int s = 0; s < top_k; ++s) topk_w[s] *= inv_rem;
            }
        }

        // 3. Dispatch Zero-Computation Experts & accumulate FFN expert weights
        std::fill(eff_ffn_w.begin(), eff_ffn_w.end(), 0.0f);
        std::fill(eff_ffn_active.begin(), eff_ffn_active.end(), 0);
        bool any_ffn = false;

        for (int s = 0; s < top_k; ++s) {
            int choice = topk_idx[s];
            float w = topk_w[s];
            if (choice >= offset_zero) {
                int z_idx = choice - offset_zero;
                int z_type = zero_types[z_idx];
                if (z_type == 0) {
                    // ZERO expert: 0 FLOPs
                    total_skipped += 1;
                } else if (z_type == 1) {
                    // COPY expert: identity skip
                    total_skipped += 1;
                    for (int d = 0; d < hidden_size; ++d) {
                        ot[d] += w * xt[d];
                    }
                } else {
                    // CONSTANT expert: alpha_0 * x + alpha_1 * v
                    total_skipped += 1;
                    int c_id = zero_to_const_idx[z_idx];
                    const float* cpw = const_proj_w + static_cast<size_t>(c_id) * 2 * hidden_size;
                    const float* cpb = const_proj_b + static_cast<size_t>(c_id) * 2;
                    const float* cv = const_vec + static_cast<size_t>(c_id) * hidden_size;
                    float z0 = cpb[0], z1 = cpb[1];
                    for (int d = 0; d < hidden_size; ++d) {
                        z0 += cpw[d] * xt[d];
                        z1 += cpw[hidden_size + d] * xt[d];
                    }
                    float zm = std::max(z0, z1);
                    float e0 = std::exp(z0 - zm), e1 = std::exp(z1 - zm);
                    float a0 = e0 / (e0 + e1), a1 = e1 / (e0 + e1);
                    for (int d = 0; d < hidden_size; ++d) {
                        ot[d] += w * (a0 * xt[d] + a1 * cv[d]);
                    }
                }
            } else {
                any_ffn = true;
                int phys_e = (tc_enabled && choice >= num_ffn_experts) ? (choice - num_ffn_experts) : choice;
                float signed_w = (tc_enabled && choice >= num_ffn_experts) ? -w : w;
                if (merge_opposite_signs) {
                    eff_ffn_w[phys_e] += signed_w;
                    eff_ffn_active[phys_e] = 1;
                } else {
                    // Execute directly if merge disabled
                    std::memcpy(x_rot_gate.data(), xt, static_cast<size_t>(hidden_size) * sizeof(float));
                    std::memcpy(x_rot_up.data(), xt, static_cast<size_t>(hidden_size) * sizeof(float));
                    q1moe_fwht_inplace(
                        x_rot_gate.data(), 1, hidden_size,
                        gate_signs ? (gate_signs + static_cast<size_t>(phys_e) * hidden_size) : nullptr,
                        block_size_in
                    );
                    q1moe_fwht_inplace(
                        x_rot_up.data(), 1, hidden_size,
                        up_signs ? (up_signs + static_cast<size_t>(phys_e) * hidden_size) : nullptr,
                        block_size_in
                    );
                    const block_tq1_g128* wg = gate_exps + static_cast<size_t>(phys_e) * moe_inter_size * blocks_in;
                    const block_tq1_g128* wu = up_exps + static_cast<size_t>(phys_e) * moe_inter_size * blocks_in;
                    const block_tq1_g128* wd = down_exps + static_cast<size_t>(phys_e) * hidden_size * blocks_inter;
                    q1moe_gemv_tq1_g128(moe_inter_size, hidden_size, wg, x_rot_gate.data(), nullptr, gate_buf.data());
                    q1moe_gemv_tq1_g128(moe_inter_size, hidden_size, wu, x_rot_up.data(), nullptr, up_buf.data());
                    for (int i = 0; i < moe_inter_size; ++i) {
                        gate_buf[i] = silu_f32(gate_buf[i]) * up_buf[i];
                    }
                    q1moe_fwht_inplace(
                        gate_buf.data(), 1, moe_inter_size,
                        down_signs ? (down_signs + static_cast<size_t>(phys_e) * moe_inter_size) : nullptr,
                        block_size_inter
                    );
                    q1moe_gemv_tq1_g128(hidden_size, moe_inter_size, wd, gate_buf.data(), nullptr, down_buf.data());
                    for (int d = 0; d < hidden_size; ++d) {
                        ot[d] += signed_w * down_buf[d];
                    }
                }
            }
        }

        // 4. Merged TC-MoE FFN execution (at most once per active physical expert)
        if (any_ffn && merge_opposite_signs) {
            for (int e = 0; e < num_ffn_experts; ++e) {
                if (!eff_ffn_active[e]) continue;
                float sw = eff_ffn_w[e];
                if (sw == 0.0f) continue;

                std::memcpy(x_rot_gate.data(), xt, static_cast<size_t>(hidden_size) * sizeof(float));
                std::memcpy(x_rot_up.data(), xt, static_cast<size_t>(hidden_size) * sizeof(float));
                q1moe_fwht_inplace(
                    x_rot_gate.data(), 1, hidden_size,
                    gate_signs ? (gate_signs + static_cast<size_t>(e) * hidden_size) : nullptr,
                    block_size_in
                );
                q1moe_fwht_inplace(
                    x_rot_up.data(), 1, hidden_size,
                    up_signs ? (up_signs + static_cast<size_t>(e) * hidden_size) : nullptr,
                    block_size_in
                );
                const block_tq1_g128* wg = gate_exps + static_cast<size_t>(e) * moe_inter_size * blocks_in;
                const block_tq1_g128* wu = up_exps + static_cast<size_t>(e) * moe_inter_size * blocks_in;
                const block_tq1_g128* wd = down_exps + static_cast<size_t>(e) * hidden_size * blocks_inter;

                q1moe_gemv_tq1_g128(moe_inter_size, hidden_size, wg, x_rot_gate.data(), nullptr, gate_buf.data());
                q1moe_gemv_tq1_g128(moe_inter_size, hidden_size, wu, x_rot_up.data(), nullptr, up_buf.data());
                for (int i = 0; i < moe_inter_size; ++i) {
                    gate_buf[i] = silu_f32(gate_buf[i]) * up_buf[i];
                }
                q1moe_fwht_inplace(
                    gate_buf.data(), 1, moe_inter_size,
                    down_signs ? (down_signs + static_cast<size_t>(e) * moe_inter_size) : nullptr,
                    block_size_inter
                );
                q1moe_gemv_tq1_g128(hidden_size, moe_inter_size, wd, gate_buf.data(), nullptr, down_buf.data());
                for (int d = 0; d < hidden_size; ++d) {
                    ot[d] += sw * down_buf[d];
                }
            }
        }

        // 5. Optional Shared Expert (Qwen1.5-MoE)
        if (has_shared_expert && shexp_inter_size > 0) {
            const int sh_block_inter = 128;
            int sh_b_inter = sh_block_inter;
            while (sh_b_inter > 1 && (shexp_inter_size % sh_b_inter) != 0) {
                sh_b_inter >>= 1;
            }
            std::memcpy(x_rot_gate.data(), xt, static_cast<size_t>(hidden_size) * sizeof(float));
            std::memcpy(x_rot_up.data(), xt, static_cast<size_t>(hidden_size) * sizeof(float));
            q1moe_fwht_inplace(x_rot_gate.data(), 1, hidden_size, shexp_gate_signs, block_size_in);
            q1moe_fwht_inplace(x_rot_up.data(), 1, hidden_size, shexp_up_signs, block_size_in);

            q1moe_gemv_tq1_g128(shexp_inter_size, hidden_size, shexp_gate, x_rot_gate.data(), nullptr, sh_gate_buf.data());
            q1moe_gemv_tq1_g128(shexp_inter_size, hidden_size, shexp_up, x_rot_up.data(), nullptr, sh_up_buf.data());
            for (int i = 0; i < shexp_inter_size; ++i) {
                sh_gate_buf[i] = silu_f32(sh_gate_buf[i]) * sh_up_buf[i];
            }
            q1moe_fwht_inplace(sh_gate_buf.data(), 1, shexp_inter_size, shexp_down_signs, sh_b_inter);
            q1moe_gemv_tq1_g128(hidden_size, shexp_inter_size, shexp_down, sh_gate_buf.data(), nullptr, down_buf.data());

            float sh_scale = 1.0f;
            if (shexp_gate_inp_w != nullptr) {
                float s_dot = 0.0f;
                for (int d = 0; d < hidden_size; ++d) {
                    s_dot += shexp_gate_inp_w[d] * xt[d];
                }
                sh_scale = 1.0f / (1.0f + std::exp(-s_dot));
            }
            for (int d = 0; d < hidden_size; ++d) {
                ot[d] += sh_scale * down_buf[d];
            }
        }
    }

    if (out_skipped_ffn_slots != nullptr) {
        *out_skipped_ffn_slots = total_skipped;
    }
}

}  // extern "C"
