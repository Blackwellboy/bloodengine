/*
 * blackwell_dispatch.h — Runtime C-linkage dispatch ABI connecting libbloodengine_cuda_blackwell.so
 *                        into the live CUDA engine (spark_engine.cu) for:
 *                          - NVIDIA Datacenter Blackwell: GB300 / B300 (sm_103a/f), B200 (sm_100a)
 *                          - Discrete Workstation Blackwell: RTX PRO 6000 (sm_120a, !integrated, >=48 GiB)
 *
 * All runtime entrypoints use persistent lazily-grown device scratch buffers in `be_bw_ctx_t`
 * (zero per-call cudaMalloc/cudaFree, zero host syncs, 100% CUDA-Graph-capturable once prewarmed).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_BLACKWELL_DISPATCH_H
#define BLOODENGINE_BLACKWELL_DISPATCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct be_bw_ctx be_bw_ctx_t;

typedef struct be_bw_device_caps_t {
    int32_t  device_index;
    int32_t  cc_major;
    int32_t  cc_minor;
    int32_t  integrated;
    uint64_t total_vram_bytes;
    uint32_t sm_count;
    uint32_t is_blackwell;            /* 1 for datacenter cc==10 OR discrete workstation cc==12 >=48 GiB */
    uint32_t is_datacenter;           /* 1 for cc==10 (B200/GB200/B300/GB300) */
    uint32_t is_workstation_discrete; /* 1 for cc==12 && !integrated && vram >= 48 GiB (RTX PRO 6000) */
    uint32_t has_pdl;                 /* 1 for cc >= 9 (Programmatic Dependent Launch) */
    uint32_t has_tcgen05;             /* 1 when DynamicCublasTcgen05 strided-batched MoE is available */
} be_bw_device_caps_t;

/* Probe CUDA device capabilities and Blackwell routing eligibility (no allocation). */
int32_t be_bw_probe_device(int32_t device_index, be_bw_device_caps_t *out_caps);

/* Create / destroy persistent Blackwell dispatch context (owns lazily-grown scratch + cuBLAS handle). */
be_bw_ctx_t *be_bw_ctx_create(int32_t device_index);
void         be_bw_ctx_destroy(be_bw_ctx_t *ctx);

/* Prewarm all persistent device scratch buffers outside CUDA Graph capture so hot decode/verify
 * never allocates or synchronizes. */
int32_t be_bw_ctx_prewarm(
    be_bw_ctx_t *ctx,
    uint32_t max_m,
    uint32_t hidden,
    uint32_t num_q_heads,
    uint32_t head_dim,
    uint32_t gdn_hk,
    uint32_t gdn_hv,
    uint32_t gdn_dk,
    uint32_t gdn_dv,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t moe_inter);

/* Zero-cuBLAS PDL BF16 GEMV with direct F32 I/O (M=1..16, 0-ULP M=1 == M=2..16).
 * Returns BE_OK if dispatched, BE_ERR_UNAVAILABLE if shape/caps require Spark fallback. */
int32_t be_bw_bf16_gemv_f32io(
    be_bw_ctx_t *ctx,
    void *stream,
    const float *x,
    const void *w_bf16,
    float *out,
    uint32_t m,
    uint32_t n,
    uint32_t k);

/* Pure-SIMT 128-bit coalesced PDL Affine GEMV (4/6/8-bit, gs=32/64/128, M=1..16, direct F32 I/O). */
int32_t be_bw_affine_gemv_f32io(
    be_bw_ctx_t *ctx,
    void *stream,
    const uint32_t *w,
    const void *scales_bf16,
    const void *biases_bf16,
    const float *x,
    float *out,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t bits,
    uint32_t group_size);

/* Split-KV Direct-FP8 E4M3 GQA SDPA Decode (M=1, head_dim in {32..256} multiple of 32, PDL Stage 1+2). */
int32_t be_bw_fp8_splitk_sdpa_f32(
    be_bw_ctx_t *ctx,
    void *stream,
    const float *q,
    const uint8_t *k_fp8,
    const float *k_scale,
    const uint8_t *v_fp8,
    const float *v_scale,
    const float *gate,
    float *out,
    uint32_t start_pos,
    const int32_t *d_start_pos,
    uint32_t max_seq,
    uint32_t slot,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float inv_sqrt_d,
    float softcap,
    uint32_t window);

/* Blackwell GDN forward (consistent [hv, dv, dk] state layout across BOTH M>=16 2-phase WY TC prefill
 * and M<16 token-recurrent decode, plus fused post-RMSNorm * SiLU(z) epilogue). */
int32_t be_bw_gdn_forward_f32(
    be_bw_ctx_t *ctx,
    void *stream,
    const float *qkv_conv,
    const float *z_gate,
    const float *a_proj,
    const float *b_proj,
    const float *a_log,
    const float *dt_bias,
    const float *norm_w,
    float *state,
    float *out,
    uint32_t m,
    uint32_t hk,
    uint32_t hv,
    uint32_t dk,
    uint32_t dv,
    float norm_eps,
    uint32_t *out_launches);

/* Pack scattered per-expert BF16 weights into contiguous [E, 2*inter, H] and [E, H, inter] on GPU. */
int32_t be_bw_moe_bf16_pack_experts(
    void *stream,
    void *const *d_gate_ptrs,
    void *const *d_up_ptrs,
    void *const *d_down_ptrs,
    void *dst_gate_up_bf16,
    void *dst_down_bf16,
    uint32_t num_experts,
    uint32_t hidden,
    uint32_t inter);

/* Zero-Host-Sync Blackwell BF16 Routed MoE (SwiGLU):
 *   - M <= 16 (routes <= 1024): PDL plan8 -> gate_up_silu_plan_shared -> 1-launch down_combine_plan
 *   - M > 16  (prefill): DynamicCublasTcgen05::moe_bf16_strided_zerosync when available. */
int32_t be_bw_moe_bf16_forward_f32(
    be_bw_ctx_t *ctx,
    void *stream,
    const float *x_f32,
    const void *gate_up_bf16,
    const void *down_bf16,
    const int32_t *d_ids,
    const float *d_wts,
    float *out_f32,
    uint32_t m,
    uint32_t hidden,
    uint32_t inter,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t *out_launches);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_BLACKWELL_DISPATCH_H */
