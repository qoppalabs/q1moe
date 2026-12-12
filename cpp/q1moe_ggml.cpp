#include "q1moe_ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define Q1MOE_AVX2 1
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

int8_t g_tq1_lut[243][5];
// 8-byte rows (5 values + 3 zeros) so a block decodes with overlapping 8-byte copies at stride 5.
int8_t g_tq1_lut8[256][8];   // trits -1, 0, +1
uint8_t g_tq1_lut8u[256][8]; // raw digits 0, 1, 2 (trit + 1), for the int8 dot
std::once_flag g_lut_init_flag;

void init_tq1_lut() {
    std::memset(g_tq1_lut8, 0, sizeof(g_tq1_lut8));
    std::memset(g_tq1_lut8u, 0, sizeof(g_tq1_lut8u));
    for (int code = 0; code < 243; ++code) {
        int v = code;
        for (int i = 0; i < 5; ++i) {
            g_tq1_lut[code][i] = static_cast<int8_t>((v % 3) - 1);
            g_tq1_lut8[code][i] = static_cast<int8_t>((v % 3) - 1);
            g_tq1_lut8u[code][i] = static_cast<uint8_t>(v % 3);
            v /= 3;
        }
    }
}

// Q1MOE_CPP_INT8=1: Q8 activations + an int8 dot (as PrismML's PTQ1_0 kernels); default keeps fp32 activations.
bool use_int8_dot() {
    static const bool on = [] {
        const char* e = std::getenv("Q1MOE_CPP_INT8");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

template <typename T>
inline void decode_block(const uint8_t* qs, const T (&lut)[256][8], T* out /* >= 136 */) {
    for (int p = 0; p < 26; ++p) {
        std::memcpy(out + 5 * p, lut[qs[p]], 8);
    }
}

#ifdef Q1MOE_AVX2
inline float hsum_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline int hsum_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
#endif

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

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nb >= 1024)
#endif
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * QK_TQ1_G128;
        const int valid = std::min(QK_TQ1_G128, k - b * QK_TQ1_G128);
        float mag[QK_TQ1_G128] = {};
        float sum_abs = 0.0f;
        for (int i = 0; i < valid; ++i) {
            mag[i] = std::fabs(x[i]);
            sum_abs += mag[i];
        }
        const float mu = std::max(sum_abs / QK_TQ1_G128, 1e-8f);
        float best_gain = -1.0f;
        float best_scale = 0.0f;
        float thresh = 0.0f;
        // For the least-squares scale, the reduction in SSE is sum(abs(x))^2 / count
        // on the retained entries. Only materialize trits after the four refinements.
        for (int step = 0; step < 19; ++step) {
            thresh = step < 15 ? (0.45f + 0.50f * step / 14) * mu
                               : (best_scale > 1e-8f ? best_scale : 1.0f) * 0.5f;
            float num = 0.0f;
            int count = 0;
#ifdef _OPENMP
#pragma omp simd reduction(+:num,count)
#endif
            for (int i = 0; i < QK_TQ1_G128; ++i) {
                const bool keep = mag[i] > thresh;
                num += keep ? mag[i] : 0.0f;
                count += keep;
            }
            const float scale = num / std::max(count, 1);
            if (step >= 15 || num * scale > best_gain) {
                best_gain = num * scale;
                best_scale = scale;
            }
        }
        int8_t best_trits[130] = {};
        for (int i = 0; i < valid; ++i) {
            best_trits[i] = mag[i] > thresh ? (x[i] < 0 ? -1 : 1) : 0;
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
#ifdef Q1MOE_AVX2
            alignas(32) int8_t t[136];
            decode_block(qs, g_tq1_lut8, t);
            __m256 acc = _mm256_setzero_ps();
            for (int i = 0; i < QK_TQ1_G128; i += 8) {
                const __m256i w32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t + i)));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(w32), _mm256_loadu_ps(yb + i), acc);
            }
            sumf += d * hsum_ps(acc);
            continue;
#endif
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
    if (use_int8_dot()) {
        ensure_lut();
        // Q8 per 128-block (zero past in_features): q = round(x / d_a), isum = sum(q). The weights are read as
        // raw digits u in {0,1,2}: sum((u - 1) * q) = sum(u * q) - isum, exact in int32.
        std::vector<int8_t> q8(static_cast<size_t>(blocks_per_row) * QK_TQ1_G128 + 32, 0);
        std::vector<float> da(blocks_per_row);
        std::vector<int> isum(blocks_per_row);
        for (int b = 0; b < blocks_per_row; ++b) {
            const int base = b * QK_TQ1_G128;
            const int valid = std::min(QK_TQ1_G128, in_features - base);
            float amax = 0.0f;
            for (int i = 0; i < valid; ++i) amax = std::max(amax, std::fabs(x_rot[base + i]));
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int s = 0;
            for (int i = 0; i < valid; ++i) {
                const int q = static_cast<int>(std::lround(x_rot[base + i] * inv));
                q8[base + i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                s += q8[base + i];
            }
            da[b] = amax / 127.0f;
            isum[b] = s;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out_features >= 256)
#endif
        for (int row = 0; row < out_features; ++row) {
            const block_tq1_g128* wr = weight + static_cast<size_t>(row) * blocks_per_row;
            float acc = 0.0f;
            alignas(32) uint8_t u[136];
            for (int b = 0; b < blocks_per_row; ++b) {
                decode_block(wr[b].qs, g_tq1_lut8u, u);
                const int8_t* qb = q8.data() + b * QK_TQ1_G128;
                int dot = 0;
#ifdef Q1MOE_AVX2
                const __m256i ones = _mm256_set1_epi16(1);
                __m256i s = _mm256_setzero_si256();
                for (int i = 0; i < QK_TQ1_G128; i += 32) {
                    const __m256i p16 = _mm256_maddubs_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + i)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + i)));
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(p16, ones));
                }
                dot = hsum_epi32(s);
#else
                for (int i = 0; i < QK_TQ1_G128; ++i) dot += static_cast<int>(u[i]) * qb[i];
#endif
                acc += q1moe_fp16_to_fp32(wr[b].d) * da[b] * static_cast<float>(dot - isum[b]);
            }
            out[row] = acc + (bias != nullptr ? bias[row] : 0.0f);
        }
        return;
    }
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

void q1moe_from_ptq1(const uint8_t* src, block_tq1_g128* dst, int blocks) {
    // PTQ1_0 digits are transposed in runs of 16, 8, then 2 bytes (see ptq1.py).
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = src + static_cast<size_t>(b) * 28;
        uint8_t u[130];
        for (int i = 0; i < 26; ++i) {
            const int start = i < 16 ? i : i < 24 ? 80 + i - 16 : 120 + i - 24;
            const int step = i < 16 ? 16 : i < 24 ? 8 : 2;
            uint8_t v = p[i];
            for (int j = 0; j < (i < 24 ? 5 : 4); ++j) {
                u[start + step * j] = (v * 3) >> 8;
                v *= 3;
            }
        }
        u[128] = u[129] = 1;
        for (int i = 0; i < 26; ++i) {
            const auto t = u + i * 5;
            dst[b].qs[i] = t[0] + 3*t[1] + 9*t[2] + 27*t[3] + 81*t[4];
        }
        std::memcpy(&dst[b].d, p + 26, 2);
    }
}

void q1moe_repack_q2(const block_tq1_g128* src, uint8_t* dst, int blocks) {
    ensure_lut();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int b = 0; b < blocks; ++b) {
        uint8_t digits[136];
        decode_block(src[b].qs, g_tq1_lut8u, digits);
        uint8_t* p = dst + static_cast<size_t>(b) * 34;
        std::memcpy(p, &src[b].d, 2);
        for (int j = 0; j < 32; ++j) {
            p[2 + j] = digits[j] | (digits[32 + j] << 2) | (digits[64 + j] << 4) | (digits[96 + j] << 6);
        }
    }
}

}  // extern "C"

namespace {

// Both layouts start with an fp16 scale. Quantize activations once, then reuse
// their integer sums to remove the unsigned weight offset from every dot.
template<int Bits>
void packed_gemv(int rows, int cols, const uint8_t* weight, const float* x, const float* bias, float* out) {
    constexpr int group = Bits == 2 ? 128 : 32;
    constexpr int stride = Bits == 2 ? 34 : 18;
    constexpr int offset = Bits == 2 ? 1 : 8;
    const int blocks = (cols + group - 1) / group;
    std::vector<int8_t> q(blocks * group, 0);
    std::vector<float> scales(blocks);
    std::vector<int> sums(blocks, 0);
    for (int b = 0; b < blocks; ++b) {
        const int end = std::min(cols, (b + 1) * group);
        float peak = 0;
        for (int i = b * group; i < end; ++i) peak = std::max(peak, std::fabs(x[i]));
        const float inv = peak > 0 ? 127 / peak : 0;
        scales[b] = peak / 127;
        for (int i = b * group; i < end; ++i) {
            q[i] = static_cast<int8_t>(std::round(x[i] * inv));
            sums[b] += offset * q[i];
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows >= 256)
#endif
    for (int row = 0; row < rows; ++row) {
        const uint8_t* p = weight + static_cast<size_t>(row) * blocks * stride;
        float acc = bias ? bias[row] : 0;
        for (int b = 0; b < blocks; ++b, p += stride) {
            const int8_t* a = q.data() + b * group;
            uint16_t h;
            std::memcpy(&h, p, 2);
            int dot = 0;
#ifdef Q1MOE_AVX2
            __m256i sum = _mm256_setzero_si256();
            const auto mask = _mm256_set1_epi8((1 << Bits) - 1);
            const auto packed = Bits == 2 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2))
                                          : _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2)));
            for (int i = 0; i < group / 32; ++i) {
                __m256i u;
                if constexpr (Bits == 2) {
                    u = _mm256_and_si256(_mm256_srli_epi16(packed, 2 * i), mask);
                } else {
                    u = _mm256_and_si256(_mm256_blend_epi32(packed, _mm256_srli_epi16(packed, 4), 0xf0), mask);
                }
                const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i));
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                sum = _mm256_dpbusd_epi32(sum, u, v);
#else
                const auto pairs = _mm256_maddubs_epi16(u, v);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
            }
            dot = hsum_epi32(sum);
#else
            constexpr int plane = stride - 2;
            for (int i = 0; i < group; ++i)
                dot += ((p[2 + i % plane] >> (Bits * (i / plane))) & ((1 << Bits) - 1)) * a[i];
#endif
#if defined(Q1MOE_AVX2) && defined(__F16C__)
            const float scale = _cvtsh_ss(h);
#else
            const float scale = q1moe_fp16_to_fp32(h);
#endif
            acc += scale * scales[b] * static_cast<float>(dot - sums[b]);
        }
        out[row] = acc;
    }
}

void gemv_f32(int out_features, int in_features, const float* w, const float* x, float* out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out_features >= 256)
#endif
    for (int row = 0; row < out_features; ++row) {
        const float* wr = w + static_cast<size_t>(row) * in_features;
        float acc = 0.0f;
        for (int c = 0; c < in_features; ++c) {
            acc += wr[c] * x[c];
        }
        out[row] = acc;
    }
}

// One SwiGLU FFN (routed or shared expert): TQ1_G128 in the Hadamard-rotated basis, or dense F32.
struct SwiGLUView {
    int inter = 0;
    bool dense = false;
    bool packed_q2 = false;
    const block_tq1_g128* gate = nullptr;
    const block_tq1_g128* up = nullptr;
    const block_tq1_g128* down = nullptr;
    const float* gate_signs = nullptr;
    const float* up_signs = nullptr;
    const float* down_signs = nullptr;
    int bs_in = 1;
    int bs_inter = 1;
    const float* gate_w = nullptr;
    const float* up_w = nullptr;
    const float* down_w = nullptr;
};

struct SwiGLUScratch {
    std::vector<float> x_gate, x_up, gate, up;
    SwiGLUScratch(int hidden, int inter) : x_gate(hidden), x_up(hidden), gate(inter), up(inter) {}
};

void swiglu_forward(const SwiGLUView& v, int hidden, const float* xt, SwiGLUScratch& s, float* out) {
    if (v.dense) {
        gemv_f32(v.inter, hidden, v.gate_w, xt, s.gate.data());
        gemv_f32(v.inter, hidden, v.up_w, xt, s.up.data());
        for (int i = 0; i < v.inter; ++i) {
            s.gate[i] = silu_f32(s.gate[i]) * s.up[i];
        }
        gemv_f32(hidden, v.inter, v.down_w, s.gate.data(), out);
        return;
    }
    std::memcpy(s.x_gate.data(), xt, static_cast<size_t>(hidden) * sizeof(float));
    std::memcpy(s.x_up.data(), xt, static_cast<size_t>(hidden) * sizeof(float));
    q1moe_fwht_inplace(s.x_gate.data(), 1, hidden, v.gate_signs, v.bs_in);
    q1moe_fwht_inplace(s.x_up.data(), 1, hidden, v.up_signs, v.bs_in);
    auto gemv = [&](int rows, int cols, const block_tq1_g128* w, const float* x, float* y) {
        if (v.packed_q2) packed_gemv<2>(rows, cols, reinterpret_cast<const uint8_t*>(w), x, nullptr, y);
        else q1moe_gemv_tq1_g128(rows, cols, w, x, nullptr, y);
    };
    gemv(v.inter, hidden, v.gate, s.x_gate.data(), s.gate.data());
    gemv(v.inter, hidden, v.up, s.x_up.data(), s.up.data());
    for (int i = 0; i < v.inter; ++i) {
        s.gate[i] = silu_f32(s.gate[i]) * s.up[i];
    }
    q1moe_fwht_inplace(s.gate.data(), 1, v.inter, v.down_signs, v.bs_inter);
    gemv(hidden, v.inter, v.down, s.gate.data(), out);
}

// torch.quantile(values, q) with linear interpolation, mirroring ATen's float32 arithmetic.
float quantile_linear(std::vector<float> values, float q) {
    std::sort(values.begin(), values.end());
    const float rank = q * static_cast<float>(values.size() - 1);
    const size_t below = static_cast<size_t>(rank);
    const size_t above = static_cast<size_t>(std::ceil(rank));
    const float weight = rank - static_cast<float>(below);
    const float lo = values[below];
    const float hi = values[above];
    return (std::abs(weight) < 0.5f) ? lo + weight * (hi - lo) : hi - (hi - lo) * (1.0f - weight);
}

}  // namespace

extern "C" {

void q1moe_gemv_q4(int rows, int cols, const uint8_t* weight, const float* x, const float* bias, float* out) {
    packed_gemv<4>(rows, cols, weight, x, bias, out);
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
    int dispatch_flags,
    const float* x,
    const float* router_w,
    const float* router_b,
    const float* prev_router_logits,
    const float* gate_res_proj,
    float gate_res_beta,
    float odp_threshold,
    float odp_protect_quantile,
    const block_tq1_g128* gate_exps,
    const block_tq1_g128* up_exps,
    const block_tq1_g128* down_exps,
    const float* gate_signs,
    const float* up_signs,
    const float* down_signs,
    int block_size_in,
    int block_size_inter,
    const int32_t* expert_dense_slot,
    const float* dense_gate_w,
    const float* dense_up_w,
    const float* dense_down_w,
    const float* const_proj_w,
    const float* const_proj_b,
    const float* const_vec,
    int has_shared_expert,
    int shexp_inter_size,
    int shexp_dense,
    const block_tq1_g128* shexp_gate,
    const block_tq1_g128* shexp_up,
    const block_tq1_g128* shexp_down,
    const float* shexp_gate_signs,
    const float* shexp_up_signs,
    const float* shexp_down_signs,
    int shexp_block_size_in,
    int shexp_block_size_inter,
    const float* shexp_gate_w,
    const float* shexp_up_w,
    const float* shexp_down_w,
    const float* shexp_gate_inp_w,
    float* out,
    float* out_router_logits,
    int64_t* out_skipped_ffn_slots
) {
    const bool merge_opposite_signs = dispatch_flags & 1;
    const bool packed_q2 = dispatch_flags & 2;
    const int offset_zero = tc_enabled ? (2 * num_ffn_experts) : num_ffn_experts;
    const int total_choices = offset_zero + num_zero_experts;
    const int blocks_in = (hidden_size + QK_TQ1_G128 - 1) / QK_TQ1_G128;
    const int blocks_inter = (moe_inter_size + QK_TQ1_G128 - 1) / QK_TQ1_G128;
    const size_t n_sel = static_cast<size_t>(n_tokens) * top_k;

    std::vector<int> zero_to_const_idx(std::max(num_zero_experts, 1), -1);
    int c_counter = 0;
    for (int z = 0; z < num_zero_experts; ++z) {
        if (zero_types[z] == 2) {
            zero_to_const_idx[z] = c_counter++;
        }
    }

    // Pass 1: route every token first; ODP entropy protection is a quantile over the whole call.
    std::vector<int> sel_idx(n_sel);
    std::vector<float> sel_w(n_sel);
    std::vector<float> entropy(n_tokens);
    std::vector<float> logits(total_choices);
    std::vector<float> probs(total_choices);
    std::vector<int> order(total_choices);

    for (int t = 0; t < n_tokens; ++t) {
        const float* xt = x + static_cast<size_t>(t) * hidden_size;

        // Router logits + optional MoE++ gating residual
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

        // Softmax, router entropy, Top-K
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
        float ent = 0.0f;
        for (int m = 0; m < total_choices; ++m) {
            probs[m] *= inv_sum;
            ent -= probs[m] * std::log(std::max(probs[m], 1e-8f));
        }
        entropy[t] = ent;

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

        int* idx = sel_idx.data() + static_cast<size_t>(t) * top_k;
        float* w = sel_w.data() + static_cast<size_t>(t) * top_k;
        float w_sum = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            idx[s] = order[s];
            w[s] = probs[order[s]];
            w_sum += w[s];
        }
        if (norm_topk_prob) {
            float inv_w = 1.0f / std::max(w_sum, 1e-8f);
            for (int s = 0; s < top_k; ++s) {
                w[s] *= inv_w;
            }
        }
    }

    // MC-MoE ODP: prune weak non-top-1 slots on tokens outside the high-entropy (protected) quantile.
    if (odp_threshold > 0.0f && num_zero_experts > 0 && top_k > 1) {
        float ent_thresh = 0.0f;
        const bool protect = odp_protect_quantile < 1.0f && n_tokens > 1;
        if (protect) {
            ent_thresh = quantile_linear(entropy, std::max(0.0f, odp_protect_quantile));
        }
        for (int t = 0; t < n_tokens; ++t) {
            if (protect && entropy[t] >= ent_thresh) {
                continue;
            }
            int* idx = sel_idx.data() + static_cast<size_t>(t) * top_k;
            float* w = sel_w.data() + static_cast<size_t>(t) * top_k;
            const float w0 = std::max(w[0], 1e-8f);
            float orig_sum = 0.0f;
            for (int s = 0; s < top_k; ++s) orig_sum += w[s];
            bool pruned = false;
            for (int s = 1; s < top_k; ++s) {
                if ((w[s] / w0) < odp_threshold) {
                    idx[s] = offset_zero;
                    w[s] = 0.0f;
                    pruned = true;
                }
            }
            if (pruned) {
                float kept = 0.0f;
                for (int s = 0; s < top_k; ++s) kept += w[s];
                const float scale = orig_sum / std::max(kept, 1e-8f);
                for (int s = 0; s < top_k; ++s) w[s] *= scale;
            }
        }
    }

    // Pass 2: dispatch zero-computation experts, routed FFN experts and the shared expert.
    auto routed_view = [&](int e) {
        SwiGLUView v;
        v.packed_q2 = packed_q2;
        v.inter = moe_inter_size;
        v.bs_in = block_size_in;
        v.bs_inter = block_size_inter;
        const int slot = (expert_dense_slot != nullptr) ? expert_dense_slot[e] : -1;
        if (slot >= 0) {
            v.dense = true;
            v.gate_w = dense_gate_w + static_cast<size_t>(slot) * moe_inter_size * hidden_size;
            v.up_w = dense_up_w + static_cast<size_t>(slot) * moe_inter_size * hidden_size;
            v.down_w = dense_down_w + static_cast<size_t>(slot) * hidden_size * moe_inter_size;
        } else {
            auto at = [&](const block_tq1_g128* w, size_t groups) {
                const size_t bytes = e * groups * (packed_q2 ? 34 : sizeof(block_tq1_g128));
                return reinterpret_cast<const block_tq1_g128*>(reinterpret_cast<const uint8_t*>(w) + bytes);
            };
            v.gate = at(gate_exps, moe_inter_size * blocks_in);
            v.up = at(up_exps, moe_inter_size * blocks_in);
            v.down = at(down_exps, hidden_size * blocks_inter);
            v.gate_signs = gate_signs ? (gate_signs + static_cast<size_t>(e) * hidden_size) : nullptr;
            v.up_signs = up_signs ? (up_signs + static_cast<size_t>(e) * hidden_size) : nullptr;
            v.down_signs = down_signs ? (down_signs + static_cast<size_t>(e) * moe_inter_size) : nullptr;
        }
        return v;
    };

    SwiGLUView shared_view;
    shared_view.packed_q2 = packed_q2;
    if (has_shared_expert && shexp_inter_size > 0) {
        shared_view.inter = shexp_inter_size;
        shared_view.dense = shexp_dense != 0;
        shared_view.gate = shexp_gate;
        shared_view.up = shexp_up;
        shared_view.down = shexp_down;
        shared_view.gate_signs = shexp_gate_signs;
        shared_view.up_signs = shexp_up_signs;
        shared_view.down_signs = shexp_down_signs;
        shared_view.bs_in = shexp_block_size_in;
        shared_view.bs_inter = shexp_block_size_inter;
        shared_view.gate_w = shexp_gate_w;
        shared_view.up_w = shexp_up_w;
        shared_view.down_w = shexp_down_w;
    }

    int64_t total_skipped = 0;
    SwiGLUScratch scratch(hidden_size, std::max(moe_inter_size, std::max(shexp_inter_size, 1)));
    std::vector<float> ffn_out(hidden_size);
    std::vector<float> eff_ffn_w(num_ffn_experts, 0.0f);
    std::vector<uint8_t> eff_ffn_active(num_ffn_experts, 0);

    for (int t = 0; t < n_tokens; ++t) {
        const float* xt = x + static_cast<size_t>(t) * hidden_size;
        float* ot = out + static_cast<size_t>(t) * hidden_size;
        std::fill(ot, ot + hidden_size, 0.0f);
        const int* idx = sel_idx.data() + static_cast<size_t>(t) * top_k;
        const float* sw_t = sel_w.data() + static_cast<size_t>(t) * top_k;

        std::fill(eff_ffn_w.begin(), eff_ffn_w.end(), 0.0f);
        std::fill(eff_ffn_active.begin(), eff_ffn_active.end(), 0);
        bool any_ffn = false;

        for (int s = 0; s < top_k; ++s) {
            int choice = idx[s];
            float w = sw_t[s];
            if (choice >= offset_zero) {
                int z_idx = choice - offset_zero;
                int z_type = zero_types[z_idx];
                total_skipped += 1;
                if (z_type == 1) {
                    // COPY expert: identity skip
                    for (int d = 0; d < hidden_size; ++d) {
                        ot[d] += w * xt[d];
                    }
                } else if (z_type == 2) {
                    // CONSTANT expert: alpha_0 * x + alpha_1 * v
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
                // ZERO expert (type 0): 0 FLOPs
            } else {
                any_ffn = true;
                int phys_e = (tc_enabled && choice >= num_ffn_experts) ? (choice - num_ffn_experts) : choice;
                float signed_w = (tc_enabled && choice >= num_ffn_experts) ? -w : w;
                if (merge_opposite_signs) {
                    eff_ffn_w[phys_e] += signed_w;
                    eff_ffn_active[phys_e] = 1;
                } else {
                    swiglu_forward(routed_view(phys_e), hidden_size, xt, scratch, ffn_out.data());
                    for (int d = 0; d < hidden_size; ++d) {
                        ot[d] += signed_w * ffn_out[d];
                    }
                }
            }
        }

        // Merged TC-MoE FFN execution (at most once per active physical expert)
        if (any_ffn && merge_opposite_signs) {
            for (int e = 0; e < num_ffn_experts; ++e) {
                if (!eff_ffn_active[e] || eff_ffn_w[e] == 0.0f) continue;
                swiglu_forward(routed_view(e), hidden_size, xt, scratch, ffn_out.data());
                for (int d = 0; d < hidden_size; ++d) {
                    ot[d] += eff_ffn_w[e] * ffn_out[d];
                }
            }
        }

        // Optional shared expert (Qwen1.5-MoE), sigmoid-gated
        if (has_shared_expert && shexp_inter_size > 0) {
            swiglu_forward(shared_view, hidden_size, xt, scratch, ffn_out.data());
            float sh_scale = 1.0f;
            if (shexp_gate_inp_w != nullptr) {
                float s_dot = 0.0f;
                for (int d = 0; d < hidden_size; ++d) {
                    s_dot += shexp_gate_inp_w[d] * xt[d];
                }
                sh_scale = 1.0f / (1.0f + std::exp(-s_dot));
            }
            for (int d = 0; d < hidden_size; ++d) {
                ot[d] += sh_scale * ffn_out[d];
            }
        }
    }

    if (out_skipped_ffn_slots != nullptr) {
        *out_skipped_ffn_slots = total_skipped;
    }
}

}  // extern "C"
