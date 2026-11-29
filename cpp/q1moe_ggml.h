#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

#define QK_TQ1_G128 128
#define Q1MOE_TQ1_PACKED_BYTES 26

#pragma pack(push, 1)
typedef struct block_tq1_g128 {
    uint16_t d;
    uint8_t qs[Q1MOE_TQ1_PACKED_BYTES];
} block_tq1_g128;
#pragma pack(pop)

static_assert(sizeof(block_tq1_g128) == 28, "block_tq1_g128 must be 28 bytes (1.75 bpw)");

uint16_t q1moe_fp32_to_fp16(float f);
float q1moe_fp16_to_fp32(uint16_t h);

void q1moe_generate_signs(int dim, uint64_t seed, const char* layer_tag, float* out_signs);

void q1moe_fwht_inplace(
    float* x,
    int n_vecs,
    int dim,
    const float* signs,
    int block_size
);

void q1moe_quantize_row_tq1_g128(const float* src, block_tq1_g128* dst, int k);
void q1moe_dequantize_row_tq1_g128(const block_tq1_g128* src, float* dst, int k);

float q1moe_vec_dot_tq1_g128_f32(int n, const block_tq1_g128* vx, const float* y_rot);

void q1moe_gemv_tq1_g128(
    int out_features,
    int in_features,
    const block_tq1_g128* weight,
    const float* x_rot,
    const float* bias,
    float* out
);

// Zero-computation expert types: 0 = ZERO, 1 = COPY, 2 = CONSTANT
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
);

#ifdef __cplusplus
}
#endif
