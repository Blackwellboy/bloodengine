#ifndef BLOODENGINE_METAL_BRIDGE_H
#define BLOODENGINE_METAL_BRIDGE_H

#include "bloodengine_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional upstream ml-explore/mlx-c probe snapshot */
typedef struct be_mlxc_info_t {
    uint32_t available;
    uint32_t metal_available;
    uint64_t active_bytes;
    uint64_t cache_bytes;
    uint32_t version_len;
    uint8_t  version[64];
} be_mlxc_info_t;

int32_t be_mlxc_probe(be_mlxc_info_t *out_info);
int32_t be_mlxc_set_limits(uint64_t cache_limit_bytes, uint64_t wired_limit_bytes);

/* Core Metal device probe and compute primitives */
int32_t be_metal_probe(be_device_info_t *out_info);

int32_t be_metal_rmsnorm_f32(
    const float *x, size_t x_len,
    const float *weight, size_t weight_len,
    float eps,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe
);

int32_t be_metal_gemv_f32(
    const float *w, size_t w_len,
    const float *x, size_t x_len,
    uint32_t rows, uint32_t cols,
    float *y, size_t y_len,
    be_kernel_probe_t *out_probe
);

int32_t be_metal_swiglu_f32(
    const float *gate, size_t gate_len,
    const float *up, size_t up_len,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe
);

int32_t be_metal_rope_f32(
    const float *x, size_t x_len,
    uint32_t num_heads, uint32_t head_dim,
    uint32_t pos, float theta, float yarn_scale, uint32_t interleaved,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe
);

/* Mac default INT8 (Q8_0) KV cache quantize + zero-dequant GQA SDPA decode */
int32_t be_metal_q8_kv_sdpa_verify(
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    be_kernel_probe_t *out_probe
);

/* Multi-format quantized GEMV live Metal verification suite (vs CPU FP64):
 *   format_id:
 *     1 = Affine/JANG 4-bit (g64)
 *     2 = Affine/JANG 6-bit (g64)
 *     3 = JANGH OddCubicV2 H32 (bits=3)
 *     4 = JANGT 12-bit Trellis H128 (bits_x2=5 -> 2.5 bpw)
 *     5 = OCP MXFP4 (E2M1 + block-32 UE8M0)
 *     6 = NVIDIA NVFP4 (E2M1 + block-16 E4M3 + FP32 global scale)
 *     7 = GGUF Q4_0 (block-32)
 *     8 = EXL3 MUL1 Trellis H128
 */
int32_t be_metal_quant_gemv_verify(
    uint32_t format_id,
    uint32_t rows,
    uint32_t cols,
    be_kernel_probe_t *out_probe
);

/* MoE Top-K router verification (use_sigmoid=0 softmax, use_sigmoid=1 DeepSeek sigmoid+bias) */
int32_t be_metal_moe_route_verify(
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t use_sigmoid,
    be_kernel_probe_t *out_probe
);

/* Zero-copy pread + F_NOCACHE direct disk-to-Metal-arena loader + GPU checksum verification */
int32_t be_metal_arena_pread_verify(
    const uint8_t *path_bytes,
    size_t path_len,
    uint64_t expected_fnv1a,
    be_kernel_probe_t *out_probe
);

/* Extended Metal 3/4 NAX + Hybrid Family + macOS F_NOCACHE O(1) SSD Eviction Verifiers:
 *   op_id:
 *     1 = Metal 3 M1-M4 safe simdgroup_half8x8 -> float8x8 GEMM (BF_MMA == 0, <= 16 KiB TG)
 *     2 = Metal 4.0 M5 NAX INT8 x INT8 -> INT32 hardware Tensor Core (bit_exact == 0; skips M1-M4)
 *     3 = LayerNorm (BERT / ViT / SigLIP)
 *     4 = Gated DeltaNet (GDN, Qwen3.5 / Qwen4) recurrent step
 *     5 = ShortConv (LFM2 / LFM2.5) gated depthwise conv step
 *     6 = Mamba-2 SSD recurrent step
 *     7 = macOS F_NOCACHE O(1) Oldest-Cache SSD Evictor & In-Place Slab Recycling
 */
int32_t be_metal_ext_op_verify(
    uint32_t op_id,
    be_kernel_probe_t *out_probe
);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_METAL_BRIDGE_H */
