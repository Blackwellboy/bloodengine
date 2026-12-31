/*
 * blackwell_backend.cu — DGX Station GB300 / B300 (sm_103a/sm_103f/sm_100a) + RTX PRO 6000 (sm_120a)
 * shared library (`libbloodengine_cuda_blackwell.so`) AND live runtime dispatch backend for `spark_engine.cu`.
 *
 * Explicitly supports heterogeneous multi-GPU nodes containing BOTH GB300/B300 HBM3e GPUs (sm_103a)
 * and discrete RTX PRO 6000 GDDR7 GPUs (sm_120a) via per-device selection (`device_index`),
 * using persistent lazily-grown device scratch buffers (zero per-call cudaMalloc/cudaFree, zero
 * unnecessary host syncs, 100% CUDA-Graph-capturable runtime dispatch).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <mutex>
#include <new>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "bloodengine_abi.h"
#include "blackwell_dispatch.h"
#include "blackwell_kernels.cuh"
#include "blackwell_tcgen05.cuh"

/* Explicit template instantiations for sm_100a / sm_103a / sm_103f / sm_120a ptxas zero-spill audit */
namespace bloodengine::blackwell {
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_FP8_E4M3, 64>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_FP8_E4M3, 128>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_FP8_E4M3, 256>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_Q8_INT8, 64>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_Q8_INT8, 128>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_Q8_INT8, 256>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_BF16, 64>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_BF16, 128>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_BF16, 256>(const __grid_constant__ BlackwellSingleSdpa8wDesc);

template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_FP8_E4M3, 64>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_FP8_E4M3, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_FP8_E4M3, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_Q8_INT8, 64>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_Q8_INT8, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_Q8_INT8, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_BF16, 64>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_BF16, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_BF16, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);

template __global__ void k_blackwell_qsa_q8_gather_8w<64>(const __grid_constant__ BlackwellQsaQ8GatherDesc);
template __global__ void k_blackwell_qsa_q8_gather_8w<128>(const __grid_constant__ BlackwellQsaQ8GatherDesc);
template __global__ void k_blackwell_qsa_q8_gather_8w<256>(const __grid_constant__ BlackwellQsaQ8GatherDesc);

#define BW_INST_GEMV_M(M) \
    template __global__ void k_blackwell_bf16_gemv_pdl_kw1<M, 1u, false>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kw1<M, 2u, false>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kwn<M, 4u, false>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kwn<M, 8u, false>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_split5_pdl_kw1<M, 1u>(const __grid_constant__ BlackwellGemvSplit5Desc); \
    template __global__ void k_blackwell_bf16_gemv_split5_pdl_kw1<M, 2u>(const __grid_constant__ BlackwellGemvSplit5Desc); \
    template __global__ void k_blackwell_bf16_gemv_split5_pdl_kwn<M, 4u>(const __grid_constant__ BlackwellGemvSplit5Desc); \
    template __global__ void k_blackwell_bf16_gemv_split5_pdl_kwn<M, 8u>(const __grid_constant__ BlackwellGemvSplit5Desc);

BW_INST_GEMV_M(1u)
BW_INST_GEMV_M(4u)
BW_INST_GEMV_M(8u)
BW_INST_GEMV_M(16u)
#undef BW_INST_GEMV_M

#define BW_INST_GEMV_F32IO_M(M) \
    template __global__ void k_blackwell_bf16_gemv_pdl_kw1<M, 1u, true>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kw1<M, 2u, true>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kwn<M, 4u, true>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kwn<M, 8u, true>(const __grid_constant__ BlackwellGemvDesc);

BW_INST_GEMV_F32IO_M(1u)
BW_INST_GEMV_F32IO_M(4u)
BW_INST_GEMV_F32IO_M(8u)
BW_INST_GEMV_F32IO_M(16u)
#undef BW_INST_GEMV_F32IO_M

#define BW_INST_AFFINE_BM(B, M, F32) \
    template __global__ void k_blackwell_affine_gemv_pdl<B, M, 4u, 2u, F32>(const __grid_constant__ BlackwellAffineGemvDesc); \
    template __global__ void k_blackwell_affine_gemv_pdl<B, M, 4u, 1u, F32>(const __grid_constant__ BlackwellAffineGemvDesc); \
    template __global__ void k_blackwell_affine_gemv_pdl<B, M, 1u, 1u, F32>(const __grid_constant__ BlackwellAffineGemvDesc);

#define BW_INST_AFFINE_B(B) \
    BW_INST_AFFINE_BM(B, 1u, false) \
    BW_INST_AFFINE_BM(B, 4u, false) \
    BW_INST_AFFINE_BM(B, 8u, false) \
    BW_INST_AFFINE_BM(B, 16u, false) \
    BW_INST_AFFINE_BM(B, 1u, true) \
    BW_INST_AFFINE_BM(B, 4u, true) \
    BW_INST_AFFINE_BM(B, 8u, true) \
    BW_INST_AFFINE_BM(B, 16u, true)

BW_INST_AFFINE_B(4u)
BW_INST_AFFINE_B(6u)
BW_INST_AFFINE_B(8u)
#undef BW_INST_AFFINE_B
#undef BW_INST_AFFINE_BM
} // namespace bloodengine::blackwell

namespace {

static inline size_t bw_align256(size_t n) {
    return (n + 255ull) & ~255ull;
}

static inline bool bw_stream_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(s, &st) == cudaSuccess) && (st != cudaStreamCaptureStatusNone);
}

/* Lazily-grown persistent device buffer with 256B-aligned bump slicing (zero per-call malloc/free). */
struct BwScratchArena {
    void*  ptr   = nullptr;
    size_t bytes = 0;

    ~BwScratchArena() { release(); }

    void release() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        bytes = 0;
    }

    bool ensure(size_t need, cudaStream_t s = nullptr) {
        const size_t aligned = bw_align256(need);
        if (aligned <= bytes && ptr) return true;
        if (s != nullptr && bw_stream_capturing(s)) return false;
        void* next = nullptr;
        const size_t alloc = (aligned < 4096ull) ? 4096ull : ((aligned + 4095ull) & ~4095ull);
        if (cudaMalloc(&next, alloc) != cudaSuccess) return false;
        if (ptr) cudaFree(ptr);
        ptr = next;
        bytes = alloc;
        return true;
    }

    struct Cursor {
        uint8_t* base;
        size_t   off;
        template <typename T>
        T* alloc(size_t count) {
            T* p = reinterpret_cast<T*>(base + off);
            off += bw_align256(count * sizeof(T));
            return p;
        }
    };

    Cursor begin() const { return Cursor{ static_cast<uint8_t*>(ptr), 0ull }; }
};

/* Persistent per-device probe cache (eliminates per-call cudaMalloc/cudaFree/event/cuBLAS churn
 * across all standalone verification & benchmark probes, freed cleanly on process exit). */
struct BwProbeDeviceCache {
    std::mutex mutex;
    BwScratchArena arena;
    bloodengine::blackwell::DynamicCublasTcgen05 cublas;
    bool cublas_ready = false;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;

    ~BwProbeDeviceCache() {
        if (ev0) { cudaEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { cudaEventDestroy(ev1); ev1 = nullptr; }
        arena.release();
    }

    bool ensure_events() {
        if (!ev0 && cudaEventCreate(&ev0) != cudaSuccess) return false;
        if (!ev1 && cudaEventCreate(&ev1) != cudaSuccess) return false;
        return true;
    }

    bool ensure_cublas() {
        if (cublas_ready) return true;
        if (!cublas.init() || !cublas.has_strided_batched() || !cublas.warmup_for_capture(0)) return false;
        cublas_ready = true;
        return true;
    }
};

constexpr int kBwMaxCachedDevices = 16;

static BwProbeDeviceCache& bw_probe_cache(int dev) {
    static BwProbeDeviceCache caches[kBwMaxCachedDevices];
    const int idx = (dev >= 0 && dev < kBwMaxCachedDevices) ? dev : 0;
    return caches[idx];
}

static inline float be_host_bf16_to_f32(__nv_bfloat16 b) {
    uint16_t bits = 0;
    memcpy(&bits, &b, 2);
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static inline double be_host_fp8_e4m3(uint8_t raw) {
    __nv_fp8_e4m3 q;
    memcpy(&q, &raw, 1);
    return static_cast<double>(static_cast<float>(q));
}

static inline uint8_t be_host_f32_to_fp8_e4m3(float v) {
    float c = fminf(fmaxf(v, -448.0f), 448.0f);
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(c);
    uint8_t raw = 0;
    memcpy(&raw, &q, 1);
    return raw;
}

/* OCP MX v1.0 UE8M0 host reference (matches decode_ue8m0_f32: e=0 -> 2^-127, e=255 -> NaN). */
static inline double be_host_ue8m0(uint8_t e) {
    if (e == 255u) return NAN;
    if (e == 0u) return ldexp(1.0, -127);
    return ldexp(1.0, static_cast<int>(e) - 127);
}

static inline double be_host_e2m1(uint32_t nib) {
    static const double kLut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
       -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
    };
    return kLut[nib & 15u];
}

static inline double be_host_ue4m3(uint8_t b) {
    uint32_t exp = (static_cast<uint32_t>(b) >> 3u) & 15u;
    uint32_t man = static_cast<uint32_t>(b) & 7u;
    if (exp == 0u) return (static_cast<double>(man) * 0.125) * 0.015625;
    return ldexp(1.0 + static_cast<double>(man) * 0.125, static_cast<int>(exp) - 7);
}

} // namespace

/* ============================================================================
 * Persistent Blackwell Runtime Dispatch Context (`be_bw_ctx_t`)
 * ============================================================================ */
struct be_bw_ctx {
    be_bw_device_caps_t caps{};
    BwScratchArena sdpa_arena;
    BwScratchArena gdn_arena;
    BwScratchArena moe_arena;
    uint32_t*      d_moe_col_counters = nullptr;
    uint32_t       moe_col_counters_cap = 0;
    bloodengine::blackwell::DynamicCublasTcgen05 cublas;
    bool           cublas_inited = false;

    ~be_bw_ctx() {
        if (d_moe_col_counters) {
            cudaFree(d_moe_col_counters);
            d_moe_col_counters = nullptr;
        }
        moe_col_counters_cap = 0;
        sdpa_arena.release();
        gdn_arena.release();
        moe_arena.release();
    }

    bool ensure_col_counters(uint32_t col_blocks, cudaStream_t s) {
        if (col_blocks <= moe_col_counters_cap && d_moe_col_counters) return true;
        if (s != nullptr && bw_stream_capturing(s)) return false;
        uint32_t* next = nullptr;
        if (cudaMalloc(&next, static_cast<size_t>(col_blocks) * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMemset(next, 0, static_cast<size_t>(col_blocks) * sizeof(uint32_t)) != cudaSuccess) {
            cudaFree(next);
            return false;
        }
        if (d_moe_col_counters) cudaFree(d_moe_col_counters);
        d_moe_col_counters = next;
        moe_col_counters_cap = col_blocks;
        return true;
    }
};

extern "C" int32_t be_bw_probe_device(int32_t device_index, be_bw_device_caps_t *out_caps) {
    if (!out_caps) return BE_ERR_INVALID_ARG;
    memset(out_caps, 0, sizeof(*out_caps));
    int dev = device_index;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return BE_ERR_UNAVAILABLE;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return BE_ERR_UNAVAILABLE;
    out_caps->device_index = dev;
    out_caps->cc_major = prop.major;
    out_caps->cc_minor = prop.minor;
    out_caps->integrated = prop.integrated;
    out_caps->total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    out_caps->sm_count = static_cast<uint32_t>(prop.multiProcessorCount);
    /* Datacenter Blackwell: B200/GB200 (sm_100a), B300/GB300 (sm_103a/f). */
    const bool is_dc = (prop.major == 10);
    /* Discrete Workstation Blackwell: RTX PRO 6000 (sm_120a, discrete !integrated, >=48 GiB VRAM).
     * Excludes UMA integrated DGX Spark GB10 (cc 12.1 integrated=1) which uses the Spark path. */
    const bool is_ws = (prop.major == 12 && prop.integrated == 0 &&
                        static_cast<uint64_t>(prop.totalGlobalMem) >= (48ULL << 30));
    out_caps->is_datacenter = is_dc ? 1u : 0u;
    out_caps->is_workstation_discrete = is_ws ? 1u : 0u;
    out_caps->is_blackwell = (is_dc || is_ws) ? 1u : 0u;
    out_caps->has_pdl = (prop.major >= 9) ? 1u : 0u;
    out_caps->has_tcgen05 = 0u;
    return BE_OK;
}

extern "C" be_bw_ctx_t *be_bw_ctx_create(int32_t device_index) {
    be_bw_device_caps_t caps{};
    if (be_bw_probe_device(device_index, &caps) != BE_OK || !caps.is_blackwell) {
        return nullptr;
    }
    be_bw_ctx_t *ctx = new (std::nothrow) be_bw_ctx();
    if (!ctx) return nullptr;
    ctx->caps = caps;
    if (ctx->cublas.init() && ctx->cublas.has_strided_batched()) {
        ctx->cublas_inited = true;
        ctx->caps.has_tcgen05 = 1u;
    }
    return ctx;
}

extern "C" void be_bw_ctx_destroy(be_bw_ctx_t *ctx) {
    delete ctx;
}

extern "C" int32_t be_bw_ctx_prewarm(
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
    uint32_t moe_inter)
{
    if (!ctx) return BE_ERR_INVALID_ARG;
    const uint32_t m_cap = (max_m > 0u) ? max_m : 16u;

    /* 1. Split-KV FP8 SDPA scratch (up to split_k=16) */
    if (num_q_heads > 0u && head_dim > 0u && head_dim <= 256u) {
        const uint32_t max_sk = 16u;
        const size_t sdpa_need =
            bw_align256(static_cast<size_t>(num_q_heads) * max_sk * head_dim * sizeof(float)) +
            bw_align256(static_cast<size_t>(num_q_heads) * max_sk * 2u * sizeof(float));
        if (!ctx->sdpa_arena.ensure(sdpa_need)) return BE_ERR_ALLOC_FAILED;
    }

    /* 2. GDN scratch (pack Q/K/V/a/b/dt_bias + WY chunk records + y_bf16) */
    if (gdn_hv > 0u && gdn_hk > 0u && gdn_dk > 0u && gdn_dk <= 128u && gdn_dv > 0u) {
        const uint32_t n_chunks = (m_cap + 15u) >> 4u;
        const size_t gdn_need =
            bw_align256(static_cast<size_t>(m_cap) * gdn_hk * gdn_dk * sizeof(__nv_bfloat16)) * 2ull +
            bw_align256(static_cast<size_t>(m_cap) * gdn_hv * gdn_dv * sizeof(__nv_bfloat16)) * 2ull +
            bw_align256(static_cast<size_t>(m_cap) * gdn_hv * sizeof(__nv_bfloat16)) * 2ull +
            bw_align256(static_cast<size_t>(gdn_hv) * sizeof(__nv_bfloat16)) +
            bw_align256(static_cast<size_t>(gdn_hv) * n_chunks * sizeof(bloodengine::blackwell::BlackwellGdnChunkRecord));
        if (!ctx->gdn_arena.ensure(gdn_need)) return BE_ERR_ALLOC_FAILED;
    }

    /* 3. MoE scratch (decode Plan8 + strided tcgen05 prefill + self-resetting col_counters) */
    if (num_experts > 0u && top_k > 0u && hidden > 0u && moe_inter > 0u) {
        const uint32_t dec_m = (m_cap < 16u) ? m_cap : 16u;
        const uint32_t routes = dec_m * top_k;
        const size_t moe_need =
            bw_align256(static_cast<size_t>(m_cap) * hidden * sizeof(__nv_bfloat16)) * 2ull +
            bw_align256(sizeof(bloodengine::blackwell::BlackwellMoePlanHeader)) +
            bw_align256(static_cast<size_t>(routes + num_experts) * sizeof(bloodengine::blackwell::BlackwellMoePlanTile8)) +
            bw_align256(static_cast<size_t>(routes) * moe_inter * sizeof(__nv_bfloat16)) +
            bw_align256(static_cast<size_t>(routes) * hidden * sizeof(float));
        if (!ctx->moe_arena.ensure(moe_need)) return BE_ERR_ALLOC_FAILED;
        const uint32_t col_blocks = (hidden + 7u) >> 3u;
        if (!ctx->ensure_col_counters(col_blocks, nullptr)) return BE_ERR_ALLOC_FAILED;
        if (ctx->cublas_inited && m_cap > 16u && (hidden & 7u) == 0u && (moe_inter & 7u) == 0u) {
            (void)ctx->cublas.warmup_for_capture(nullptr);
            (void)ctx->cublas.prewarm_moe_strided_scratch(m_cap, num_experts, top_k, hidden, moe_inter, 8u);
        }
    }
    return BE_OK;
}

extern "C" int32_t be_bw_bf16_gemv_f32io(
    be_bw_ctx_t *ctx,
    void *stream,
    const float *x,
    const void *w_bf16,
    float *out,
    uint32_t m,
    uint32_t n,
    uint32_t k)
{
    using namespace bloodengine::blackwell;
    if (!ctx || !ctx->caps.is_blackwell || !x || !w_bf16 || !out) return BE_ERR_UNAVAILABLE;
    if (m == 0u || m > 16u || n == 0u || k == 0u) return BE_ERR_UNAVAILABLE;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    BlackwellGemvDesc desc{ x, static_cast<const __nv_bfloat16*>(w_bf16), out, m, n, k, 0u };
    blackwell_launch_bf16_gemv_f32io_pdl(s, ctx->caps.has_pdl != 0u, desc);
    return BE_OK;
}

extern "C" int32_t be_bw_affine_gemv_f32io(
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
    uint32_t group_size)
{
    using namespace bloodengine::blackwell;
    if (!ctx || !ctx->caps.is_blackwell || !w || !scales_bf16 || !biases_bf16 || !x || !out) {
        return BE_ERR_UNAVAILABLE;
    }
    if (m == 0u || m > 16u || n == 0u || k == 0u || (k & 31u) != 0u) return BE_ERR_UNAVAILABLE;
    if (bits != 4u && bits != 6u && bits != 8u) return BE_ERR_UNAVAILABLE;
    if (group_size < 32u || (group_size & (group_size - 1u)) != 0u || (k % group_size) != 0u) {
        return BE_ERR_UNAVAILABLE;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    BlackwellAffineGemvDesc desc{
        w,
        static_cast<const __nv_bfloat16*>(scales_bf16),
        static_cast<const __nv_bfloat16*>(biases_bf16),
        x,
        out,
        m, n, k,
        group_size,
        k >> 5u,
        k / group_size
    };
    blackwell_launch_affine_gemv_f32io_pdl(s, ctx->caps.has_pdl != 0u, bits, desc);
    return BE_OK;
}

extern "C" int32_t be_bw_fp8_splitk_sdpa_f32(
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
    uint32_t window)
{
    using namespace bloodengine::blackwell;
    if (!ctx || !ctx->caps.is_blackwell || !q || !k_fp8 || !k_scale || !v_fp8 || !v_scale || !out) {
        return BE_ERR_UNAVAILABLE;
    }
    if (num_q_heads == 0u || num_kv_heads == 0u || (num_q_heads % num_kv_heads) != 0u ||
        head_dim < 32u || head_dim > 256u || (head_dim & 31u) != 0u || max_seq == 0u) {
        return BE_ERR_UNAVAILABLE;
    }
    /* Choose split_k to saturate 152-188 Blackwell SMs cleanly (fixed upper bound = 16 for graph capture). */
    const uint32_t target_ctas = (ctx->caps.sm_count >= 128u) ? 256u : 128u;
    uint32_t split_k = (num_q_heads < target_ctas) ? ((target_ctas + num_q_heads - 1u) / num_q_heads) : 4u;
    if (split_k < 4u) split_k = 4u;
    if (split_k > 16u) split_k = 16u;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t po_elems   = static_cast<size_t>(num_q_heads) * split_k * head_dim;
    const size_t plse_elems = static_cast<size_t>(num_q_heads) * split_k * 2u;
    const size_t need = bw_align256(po_elems * sizeof(float)) + bw_align256(plse_elems * sizeof(float));
    if (!ctx->sdpa_arena.ensure(need, s)) return BE_ERR_UNAVAILABLE;

    auto cur = ctx->sdpa_arena.begin();
    float* d_po   = cur.alloc<float>(po_elems);
    float* d_plse = cur.alloc<float>(plse_elems);

    SplitKFp8SdpaDesc d1{
        q, k_fp8, k_scale, v_fp8, v_scale, d_po, d_plse,
        num_q_heads, num_kv_heads, head_dim, start_pos + 1u, split_k, inv_sqrt_d,
        d_start_pos, max_seq, slot, window, softcap
    };
    SplitKReduceDesc d2{ d_po, d_plse, out, num_q_heads, head_dim, split_k, gate };
    const bool pdl = (ctx->caps.has_pdl != 0u);
    (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(num_q_heads, split_k, 1u), dim3(32u), 0u, pdl, k_blackwell_fp8_sdpa_splitk, d1);
    (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(num_q_heads, 1u, 1u), dim3(32u), 0u, pdl, k_blackwell_fp8_sdpa_reduce, d2);
    return BE_OK;
}

extern "C" int32_t be_bw_gdn_forward_f32(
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
    uint32_t *out_launches)
{
    using namespace bloodengine::blackwell;
    if (!ctx || !ctx->caps.is_blackwell || !qkv_conv || !z_gate || !a_proj || !b_proj ||
        !a_log || !dt_bias || !state || !out) {
        return BE_ERR_UNAVAILABLE;
    }
    if (m == 0u || hk == 0u || hv == 0u || (hv % hk) != 0u || dk == 0u || dk > 128u || dv == 0u) {
        return BE_ERR_UNAVAILABLE;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool use_wy = (m >= 16u);
    const uint32_t n_chunks = use_wy ? ((m + 15u) >> 4u) : 0u;
    const size_t q_elems = static_cast<size_t>(m) * hk * dk;
    const size_t v_elems = static_cast<size_t>(m) * hv * dv;
    const size_t g_elems = static_cast<size_t>(m) * hv;
    const size_t rec_cnt = use_wy ? (static_cast<size_t>(hv) * n_chunks) : 0ull;

    const size_t need =
        bw_align256(q_elems * sizeof(__nv_bfloat16)) * 2ull +
        bw_align256(v_elems * sizeof(__nv_bfloat16)) * 2ull +
        bw_align256(g_elems * sizeof(__nv_bfloat16)) * 2ull +
        bw_align256(static_cast<size_t>(hv) * sizeof(__nv_bfloat16)) +
        bw_align256(rec_cnt * sizeof(BlackwellGdnChunkRecord));
    if (!ctx->gdn_arena.ensure(need, s)) return BE_ERR_UNAVAILABLE;

    auto cur = ctx->gdn_arena.begin();
    auto* d_q   = cur.alloc<__nv_bfloat16>(q_elems);
    auto* d_k   = cur.alloc<__nv_bfloat16>(q_elems);
    auto* d_v   = cur.alloc<__nv_bfloat16>(v_elems);
    auto* d_y   = cur.alloc<__nv_bfloat16>(v_elems);
    auto* d_a   = cur.alloc<__nv_bfloat16>(g_elems);
    auto* d_b   = cur.alloc<__nv_bfloat16>(g_elems);
    auto* d_dtb = cur.alloc<__nv_bfloat16>(hv);
    auto* d_rec = use_wy ? cur.alloc<BlackwellGdnChunkRecord>(rec_cnt) : nullptr;

    const bool pdl = (ctx->caps.has_pdl != 0u);
    const uint32_t q_dim = hk * dk;
    const uint32_t v_dim = hv * dv;
    const uint32_t conv_dim = q_dim * 2u + v_dim;
    const uint32_t pack_bx = (conv_dim + 255u) / 256u;

    BlackwellGdnPackInputsDesc pdesc{
        qkv_conv, a_proj, b_proj, dt_bias,
        d_q, d_k, d_v, d_a, d_b, d_dtb,
        m, q_dim, v_dim, hv
    };
    (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(pack_bx, m, 1u), dim3(256u), 0u, pdl,
                                                k_bw_gdn_pack_inputs_f32_to_bf16, pdesc);

    BlackwellGdnWyDesc gdesc{
        d_q, d_k, d_v, d_a, d_b, a_log, d_dtb, d_rec, nullptr, state, d_y,
        1u, m, hk, hv, dk, dv, 0u, m, 1.0f / sqrtf(static_cast<float>(dk)), 1.0f, 1e-6f
    };
    uint32_t launches = 1u;
    if (use_wy) {
        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(n_chunks, hv, 1u), dim3(128u), 0u, pdl,
                                                    k_blackwell_gdn_chunk_prep_bf16, gdesc);
        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3((dv + 31u) / 32u, hv, 1u), dim3(256u), 0u, pdl,
                                                    k_blackwell_gdn_chunk_scan_bf16, gdesc);
        launches += 2u;
    } else {
        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3((dv + 15u) / 16u, hv, 1u), dim3(128u), 0u, pdl,
                                                    k_blackwell_gdn_recurrent_bf16, gdesc);
        launches += 1u;
    }

    BlackwellGdnPostNormDesc ndesc{ d_y, z_gate, norm_w, out, m, hv, dv, norm_eps };
    (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(hv, m, 1u), dim3(256u), 0u, pdl,
                                                k_bw_gdn_post_rmsnorm_silu_bf16_to_f32, ndesc);
    launches += 1u;
    if (out_launches) *out_launches += launches;
    return BE_OK;
}

extern "C" int32_t be_bw_moe_bf16_pack_experts(
    void *stream,
    void *const *d_gate_ptrs,
    void *const *d_up_ptrs,
    void *const *d_down_ptrs,
    void *dst_gate_up_bf16,
    void *dst_down_bf16,
    uint32_t num_experts,
    uint32_t hidden,
    uint32_t inter)
{
    using namespace bloodengine::blackwell;
    if (!d_gate_ptrs || !d_up_ptrs || !d_down_ptrs || !dst_gate_up_bf16 || !dst_down_bf16 ||
        num_experts == 0u || hidden == 0u || inter == 0u) {
        return BE_ERR_INVALID_ARG;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t n_elem = static_cast<size_t>(inter) * hidden;
    const uint32_t bx = static_cast<uint32_t>((n_elem + 255ull) / 256ull);
    const uint32_t grid_x = (bx > 4096u) ? 4096u : bx;
    k_bw_pack_moe_experts_bf16<<<dim3(grid_x, num_experts, 1u), 256u, 0u, s>>>(
        d_gate_ptrs, d_up_ptrs, d_down_ptrs,
        static_cast<__nv_bfloat16*>(dst_gate_up_bf16),
        static_cast<__nv_bfloat16*>(dst_down_bf16),
        num_experts, hidden, inter);
    return BE_OK;
}

extern "C" int32_t be_bw_moe_bf16_forward_f32(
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
    uint32_t *out_launches)
{
    using namespace bloodengine::blackwell;
    if (!ctx || !ctx->caps.is_blackwell || !x_f32 || !gate_up_bf16 || !down_bf16 ||
        !d_ids || !d_wts || !out_f32 || m == 0u || hidden == 0u || inter == 0u ||
        num_experts == 0u || top_k == 0u) {
        return BE_ERR_UNAVAILABLE;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool pdl = (ctx->caps.has_pdl != 0u);
    const size_t x_elems = static_cast<size_t>(m) * hidden;
    const uint32_t cvt_grid = static_cast<uint32_t>((x_elems + 255ull) / 256ull);

    if (m <= 16u && m * top_k <= kBlackwellMoeMaxRoutes && num_experts <= kBlackwellMoeMaxExperts) {
        const uint32_t routes = m * top_k;
        const uint32_t col_blocks = (hidden + 7u) >> 3u;
        const size_t need =
            bw_align256(x_elems * sizeof(__nv_bfloat16)) * 2ull +
            bw_align256(sizeof(BlackwellMoePlanHeader)) +
            bw_align256(static_cast<size_t>(routes + num_experts) * sizeof(BlackwellMoePlanTile8)) +
            bw_align256(static_cast<size_t>(routes) * inter * sizeof(__nv_bfloat16)) +
            bw_align256(static_cast<size_t>(routes) * hidden * sizeof(float));
        if (!ctx->moe_arena.ensure(need, s) || !ctx->ensure_col_counters(col_blocks, s)) {
            return BE_ERR_UNAVAILABLE;
        }
        auto cur = ctx->moe_arena.begin();
        auto* d_x_bf16   = cur.alloc<__nv_bfloat16>(x_elems);
        auto* d_out_bf16 = cur.alloc<__nv_bfloat16>(x_elems);
        auto* d_hdr      = cur.alloc<BlackwellMoePlanHeader>(1u);
        auto* d_tiles    = cur.alloc<BlackwellMoePlanTile8>(static_cast<size_t>(routes) + num_experts);
        auto* d_mid      = cur.alloc<__nv_bfloat16>(static_cast<size_t>(routes) * inter);
        auto* d_tmp      = cur.alloc<float>(static_cast<size_t>(routes) * hidden);

        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(cvt_grid), dim3(256u), 0u, pdl,
                                                    k_bw_f32_to_bf16, x_f32, d_x_bf16, x_elems);
        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(1u), dim3(256u), 0u, pdl,
                                                    k_blackwell_moe_plan8, d_ids, d_hdr, d_tiles,
                                                    routes, num_experts, top_k);
        BlackwellMoeGateUpSharedDesc gu_desc{
            d_x_bf16, static_cast<const __nv_bfloat16*>(gate_up_bf16),
            d_hdr, d_tiles, d_mid, nullptr, nullptr,
            hidden, inter, 0u, 0u, m, 0u
        };
        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3((inter + 3u) >> 2u, routes, 1u), dim3(128u), 0u, pdl,
                                                    k_blackwell_bf16_moe_gate_up_silu_plan_shared, gu_desc);
        BlackwellMoeDownCombineDesc dn_desc{
            d_mid, static_cast<const __nv_bfloat16*>(down_bf16),
            d_hdr, d_tiles, d_tmp,
            nullptr, nullptr, nullptr,
            d_wts, nullptr, ctx->d_moe_col_counters, d_out_bf16,
            hidden, inter, num_experts, 0u, 0u, 0u, m, top_k, 0u
        };
        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(col_blocks, routes, 1u), dim3(128u), 0u, pdl,
                                                    k_blackwell_bf16_moe_down_combine_plan, dn_desc);
        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(cvt_grid), dim3(256u), 0u, pdl,
                                                    k_bw_bf16_to_f32, d_out_bf16, out_f32, x_elems);
        if (out_launches) *out_launches += 5u;
        return BE_OK;
    }

    if (m > 16u && ctx->cublas_inited && (hidden & 7u) == 0u && (inter & 7u) == 0u &&
        num_experts <= 2048u && top_k <= 32u) {
        const size_t need = bw_align256(x_elems * sizeof(__nv_bfloat16)) * 2ull;
        if (!ctx->moe_arena.ensure(need, s)) return BE_ERR_UNAVAILABLE;
        auto cur = ctx->moe_arena.begin();
        auto* d_x_bf16   = cur.alloc<__nv_bfloat16>(x_elems);
        auto* d_out_bf16 = cur.alloc<__nv_bfloat16>(x_elems);

        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(cvt_grid), dim3(256u), 0u, pdl,
                                                    k_bw_f32_to_bf16, x_f32, d_x_bf16, x_elems);
        const bool ok = ctx->cublas.moe_bf16_strided_zerosync(
            s, d_ids, d_wts, d_x_bf16,
            static_cast<const __nv_bfloat16*>(gate_up_bf16),
            static_cast<const __nv_bfloat16*>(down_bf16),
            nullptr, nullptr, d_out_bf16,
            m, num_experts, top_k, hidden, inter, 0u, 8u, pdl);
        if (!ok) return BE_ERR_UNAVAILABLE;
        (void)bloodengine::cuda_math::be_launch_pdl(s, dim3(cvt_grid), dim3(256u), 0u, pdl,
                                                    k_bw_bf16_to_f32, d_out_bf16, out_f32, x_elems);
        if (out_launches) *out_launches += 9u;
        return BE_OK;
    }

    return BE_ERR_UNAVAILABLE;
}

/* ============================================================================
 * Standalone Verification Probes (Zero Per-Call cudaMalloc/cudaFree/Event Churn)
 * ============================================================================ */

extern "C" int32_t be_cuda_blackwell_rmsnorm_f32(
    const float *x, size_t x_len,
    const float *weight, size_t weight_len,
    float eps,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe)
{
    if (!x || !weight || !out || !out_probe || x_len == 0 || x_len != weight_len || x_len != out_len) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = static_cast<uint32_t>(x_len);

    int dev = 0;
    (void)cudaGetDevice(&dev);
    auto& cache = bw_probe_cache(dev);
    std::lock_guard<std::mutex> lk(cache.mutex);

    const size_t bytes = x_len * sizeof(float);
    const size_t need = bw_align256(bytes) * 3ull;
    if (!cache.arena.ensure(need) || !cache.ensure_events()) {
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }
    auto cur = cache.arena.begin();
    float *dx   = cur.alloc<float>(x_len);
    float *dw   = cur.alloc<float>(x_len);
    float *dout = cur.alloc<float>(x_len);

    cudaMemcpyAsync(dx, x, bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dw, weight, bytes, cudaMemcpyHostToDevice, 0);

    bloodengine::blackwell::RmsNormDesc desc{ dx, dw, dout, static_cast<uint32_t>(x_len), eps };
    cudaEventRecord(cache.ev0, 0);
    bloodengine::blackwell::k_blackwell_rmsnorm_f32<<<1, 256, 0, 0>>>(desc);
    cudaEventRecord(cache.ev1, 0);
    cudaError_t err = cudaEventSynchronize(cache.ev1);
    float elapsed_ms = 0.0f;
    if (err == cudaSuccess) {
        cudaEventElapsedTime(&elapsed_ms, cache.ev0, cache.ev1);
        err = cudaMemcpy(out, dout, bytes, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    double ss = 0.0;
    for (size_t i = 0; i < x_len; i++) { double v = static_cast<double>(x[i]); ss += v * v; }
    double inv_rms = 1.0 / sqrt(ss / static_cast<double>(x_len) + static_cast<double>(eps));
    double max_err = 0.0;
    for (size_t i = 0; i < x_len; i++) {
        double ref = static_cast<double>(x[i]) * inv_rms * static_cast<double>(weight[i]);
        double d = fabs(static_cast<double>(out[i]) - ref);
        if (d > max_err) max_err = d;
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_fp8_splitk_sdpa_verify(
    uint32_t device_index,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    uint32_t split_k,
    be_kernel_probe_t *out_probe)
{
    if (!out_probe || num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim == 0 || (head_dim % 32) != 0 || head_dim > 256 || seq_len == 0 || split_k == 0) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = num_q_heads * head_dim;

    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto& cache = bw_probe_cache(static_cast<int>(device_index));
    std::lock_guard<std::mutex> lk(cache.mutex);

    const size_t q_elems = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t kv_elems = static_cast<size_t>(seq_len) * num_kv_heads * head_dim;
    const size_t kv_groups = kv_elems / 32u;
    const size_t part_o_elems = static_cast<size_t>(num_q_heads) * split_k * head_dim;
    const size_t part_lse_elems = static_cast<size_t>(num_q_heads) * split_k * 2u;

    std::vector<float> hq(q_elems), hk(kv_elems), hv(kv_elems), ho(q_elems);
    for (size_t i = 0; i < q_elems; i++) hq[i] = sinf((float)i * 0.17f + 0.3f) * 0.5f;
    for (size_t i = 0; i < kv_elems; i++) {
        hk[i] = cosf((float)i * 0.11f - 0.2f) * 0.6f;
        hv[i] = sinf((float)i * 0.07f + 0.5f) * 0.8f;
    }

    const size_t need =
        bw_align256(q_elems * sizeof(float)) * 2ull +
        bw_align256(kv_elems * sizeof(float)) * 2ull +
        bw_align256(kv_elems) * 2ull +
        bw_align256(kv_groups * sizeof(float)) * 2ull +
        bw_align256(part_o_elems * sizeof(float)) +
        bw_align256(part_lse_elems * sizeof(float));
    if (!cache.arena.ensure(need) || !cache.ensure_events()) {
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    auto cur = cache.arena.begin();
    float   *dq     = cur.alloc<float>(q_elems);
    float   *dout   = cur.alloc<float>(q_elems);
    float   *dk_f32 = cur.alloc<float>(kv_elems);
    float   *dv_f32 = cur.alloc<float>(kv_elems);
    uint8_t *dk_fp8 = cur.alloc<uint8_t>(kv_elems);
    uint8_t *dv_fp8 = cur.alloc<uint8_t>(kv_elems);
    float   *dks    = cur.alloc<float>(kv_groups);
    float   *dvs    = cur.alloc<float>(kv_groups);
    float   *dpo    = cur.alloc<float>(part_o_elems);
    float   *dplse  = cur.alloc<float>(part_lse_elems);

    cudaMemcpyAsync(dq, hq.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dk_f32, hk.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dv_f32, hv.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice, 0);

    cudaEventRecord(cache.ev0, 0);
    bloodengine::blackwell::k_blackwell_fp8_kv_quantize<<<static_cast<unsigned>(kv_groups), 32, 0, 0>>>(
        bloodengine::blackwell::BlackwellFp8KvQuantDesc{ dk_f32, dk_fp8, dks, static_cast<uint32_t>(kv_groups) });
    bloodengine::blackwell::k_blackwell_fp8_kv_quantize<<<static_cast<unsigned>(kv_groups), 32, 0, 0>>>(
        bloodengine::blackwell::BlackwellFp8KvQuantDesc{ dv_f32, dv_fp8, dvs, static_cast<uint32_t>(kv_groups) });
    dim3 sk_grid(num_q_heads, split_k, 1);
    bloodengine::blackwell::k_blackwell_fp8_sdpa_splitk<<<sk_grid, 32, 0, 0>>>(
        bloodengine::blackwell::SplitKFp8SdpaDesc{
            dq, dk_fp8, dks, dv_fp8, dvs, dpo, dplse,
            num_q_heads, num_kv_heads, head_dim, seq_len, split_k, 1.0f / sqrtf((float)head_dim)
        });
    bloodengine::blackwell::k_blackwell_fp8_sdpa_reduce<<<num_q_heads, 32, 0, 0>>>(
        bloodengine::blackwell::SplitKReduceDesc{
            dpo, dplse, dout, num_q_heads, head_dim, split_k
        });
    cudaEventRecord(cache.ev1, 0);
    cudaError_t err = cudaEventSynchronize(cache.ev1);
    float elapsed_ms = 0.0f;
    if (err == cudaSuccess) {
        cudaEventElapsedTime(&elapsed_ms, cache.ev0, cache.ev1);
        err = cudaMemcpy(ho.data(), dout, q_elems * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    const uint32_t gqa = num_q_heads / num_kv_heads;
    const double scale = 1.0 / sqrt((double)head_dim);
    double max_err = 0.0;
    std::vector<double> scores(seq_len);
    for (uint32_t qh = 0; qh < num_q_heads; qh++) {
        const uint32_t kvh = qh / gqa;
        double m = -INFINITY;
        for (uint32_t t = 0; t < seq_len; t++) {
            double dot = 0.0;
            const float *qp = hq.data() + (size_t)qh * head_dim;
            const float *kp = hk.data() + ((size_t)t * num_kv_heads + kvh) * head_dim;
            for (uint32_t d = 0; d < head_dim; d++) dot += (double)qp[d] * (double)kp[d];
            scores[t] = dot * scale;
            if (scores[t] > m) m = scores[t];
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < seq_len; t++) { scores[t] = exp(scores[t] - m); denom += scores[t]; }
        for (uint32_t d = 0; d < head_dim; d++) {
            double ref = 0.0;
            for (uint32_t t = 0; t < seq_len; t++) {
                const float *vp = hv.data() + ((size_t)t * num_kv_heads + kvh) * head_dim;
                ref += (scores[t] / denom) * (double)vp[d];
            }
            double e = fabs((double)ho[(size_t)qh * head_dim + d] - ref);
            if (e > max_err) max_err = e;
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_gemv_split5_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t total_n,
    uint32_t k,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || m == 0 || m > 16 || total_n < 5 || k == 0) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = m * total_n;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto& cache = bw_probe_cache(static_cast<int>(device_index));
    std::lock_guard<std::mutex> lk(cache.mutex);

    const uint32_t w0 = total_n / 5u;
    const uint32_t w1 = total_n / 5u;
    const uint32_t w2 = total_n / 5u;
    const uint32_t w3 = total_n / 5u;
    const uint32_t w4 = total_n - (w0 + w1 + w2 + w3);

    std::vector<__nv_bfloat16> hx(static_cast<size_t>(m) * k), hw(static_cast<size_t>(total_n) * k);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.019f) * 0.5f);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16_rn_exact(cosf((float)i * 0.013f) * 0.25f);

    const size_t need =
        bw_align256(hx.size() * 2) + bw_align256(hw.size() * 2) +
        bw_align256(static_cast<size_t>(m) * w0 * 2) + bw_align256(static_cast<size_t>(m) * w1 * 2) +
        bw_align256(static_cast<size_t>(m) * w2 * 2) + bw_align256(static_cast<size_t>(m) * w3 * 2) +
        bw_align256(static_cast<size_t>(m) * w4 * 2) +
        bw_align256(w0 * 2) + bw_align256(w1 * 2) + bw_align256(w2 * 2) + bw_align256(w3 * 2) + bw_align256(w4 * 2);
    if (!cache.arena.ensure(need) || !cache.ensure_events()) {
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    auto cur = cache.arena.begin();
    auto *dx   = cur.alloc<__nv_bfloat16>(hx.size());
    auto *dw   = cur.alloc<__nv_bfloat16>(hw.size());
    auto *dd0  = cur.alloc<__nv_bfloat16>(static_cast<size_t>(m) * w0);
    auto *dd1  = cur.alloc<__nv_bfloat16>(static_cast<size_t>(m) * w1);
    auto *dd2  = cur.alloc<__nv_bfloat16>(static_cast<size_t>(m) * w2);
    auto *dd3  = cur.alloc<__nv_bfloat16>(static_cast<size_t>(m) * w3);
    auto *dd4  = cur.alloc<__nv_bfloat16>(static_cast<size_t>(m) * w4);
    auto *d1_0 = cur.alloc<__nv_bfloat16>(w0);
    auto *d1_1 = cur.alloc<__nv_bfloat16>(w1);
    auto *d1_2 = cur.alloc<__nv_bfloat16>(w2);
    auto *d1_3 = cur.alloc<__nv_bfloat16>(w3);
    auto *d1_4 = cur.alloc<__nv_bfloat16>(w4);

    cudaMemcpyAsync(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice, 0);

    BlackwellGemvSplit5Desc desc1{
        dx, dw, d1_0, d1_1, d1_2, d1_3, d1_4,
        1u, total_n, k, 5u,
        0u, w0, w0 + w1, w0 + w1 + w2, w0 + w1 + w2 + w3,
        w0, w1, w2, w3, w4
    };
    BlackwellGemvSplit5Desc descM{
        dx, dw, dd0, dd1, dd2, dd3, dd4,
        m, total_n, k, 5u,
        0u, w0, w0 + w1, w0 + w1 + w2, w0 + w1 + w2 + w3,
        w0, w1, w2, w3, w4
    };

    blackwell_launch_bf16_gemv_split5_pdl(0, true, desc1);
    cudaEventRecord(cache.ev0, 0);
    blackwell_launch_bf16_gemv_split5_pdl(0, true, descM);
    cudaEventRecord(cache.ev1, 0);
    cudaError_t err = cudaEventSynchronize(cache.ev1);
    float elapsed_ms = 0.0f;
    std::vector<__nv_bfloat16> h0(static_cast<size_t>(m) * w0), h1(static_cast<size_t>(m) * w1);
    std::vector<__nv_bfloat16> h2(static_cast<size_t>(m) * w2), h3(static_cast<size_t>(m) * w3), h4(static_cast<size_t>(m) * w4);
    std::vector<__nv_bfloat16> r0(w0), r1(w1), r2(w2), r3(w3), r4(w4);
    if (err == cudaSuccess) {
        cudaEventElapsedTime(&elapsed_ms, cache.ev0, cache.ev1);
        cudaMemcpy(h0.data(), dd0, h0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h1.data(), dd1, h1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), dd2, h2.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h3.data(), dd3, h3.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h4.data(), dd4, h4.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r0.data(), d1_0, w0 * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r1.data(), d1_1, w1 * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r2.data(), d1_2, w2 * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r3.data(), d1_3, w3 * 2, cudaMemcpyDeviceToHost);
        err = cudaMemcpy(r4.data(), d1_4, w4 * 2, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }
    if (memcmp(r0.data(), h0.data(), w0 * 2) != 0 ||
        memcmp(r1.data(), h1.data(), w1 * 2) != 0 ||
        memcmp(r2.data(), h2.data(), w2 * 2) != 0 ||
        memcmp(r3.data(), h3.data(), w3 * 2) != 0 ||
        memcmp(r4.data(), h4.data(), w4 * 2) != 0) {
        out_probe->status = BE_ERR_INTERNAL;
        return BE_ERR_INTERNAL;
    }

    const uint32_t offs[5] = { 0u, w0, w0 + w1, w0 + w1 + w2, w0 + w1 + w2 + w3 };
    const uint32_t wids[5] = { w0, w1, w2, w3, w4 };
    const __nv_bfloat16* bufs[5] = { h0.data(), h1.data(), h2.data(), h3.data(), h4.data() };
    double max_err = 0.0;
    for (uint32_t row = 0; row < m; ++row) {
        for (int s = 0; s < 5; ++s) {
            for (uint32_t c = 0; c < wids[s]; ++c) {
                const uint32_t gcol = offs[s] + c;
                double acc = 0.0;
                for (uint32_t j = 0; j < k; ++j) {
                    acc += (double)be_host_bf16_to_f32(hx[(size_t)row * k + j]) *
                           (double)be_host_bf16_to_f32(hw[(size_t)gcol * k + j]);
                }
                double got = (double)be_host_bf16_to_f32(bufs[s][(size_t)row * wids[s] + c]);
                double e = fabs(got - acc);
                if (e > max_err) max_err = e;
            }
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_decode_collapse_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t hidden,
    uint32_t experts,
    uint32_t top_k,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || m == 0 || m > 16 || hidden < 8 || experts == 0 || experts > 512 ||
        top_k == 0 || top_k > 32 || top_k > experts) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = m * hidden;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto& cache = bw_probe_cache(static_cast<int>(device_index));
    std::lock_guard<std::mutex> lk(cache.mutex);

    const uint32_t inter = (hidden >= 128u) ? (hidden / 2u) : hidden;
    const uint32_t routes = m * top_k;
    const uint32_t col_blocks = (hidden + 7u) / 8u;
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(m) * hidden);
    std::vector<__nv_bfloat16> hwr(static_cast<size_t>(experts) * hidden);
    std::vector<__nv_bfloat16> hwgu(static_cast<size_t>(experts) * 2u * inter * hidden);
    std::vector<__nv_bfloat16> hwdn(static_cast<size_t>(experts) * hidden * inter);
    for (size_t i = 0; i < hx.size(); ++i)   hx[i]   = f32_to_bf16_rn_exact(sinf((float)i * 0.023f) * 0.4f);
    for (size_t i = 0; i < hwr.size(); ++i)  hwr[i]  = f32_to_bf16_rn_exact(cosf((float)i * 0.017f) * 0.2f);
    for (size_t i = 0; i < hwgu.size(); ++i) hwgu[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.007f) * 0.1f);
    for (size_t i = 0; i < hwdn.size(); ++i) hwdn[i] = f32_to_bf16_rn_exact(cosf((float)i * 0.011f) * 0.1f);

    const size_t need =
        bw_align256(hx.size() * 2) + bw_align256(hwr.size() * 2) +
        bw_align256(hwgu.size() * 2) + bw_align256(hwdn.size() * 2) +
        bw_align256(static_cast<size_t>(m) * 512u * 4) +
        bw_align256(4) + bw_align256(col_blocks * 4) +
        bw_align256(top_k * 4) * 2ull + bw_align256(routes * 4) * 2ull +
        bw_align256(sizeof(BlackwellMoePlanHeader)) +
        bw_align256((static_cast<size_t>(routes) + experts) * sizeof(BlackwellMoePlanTile8)) +
        bw_align256(static_cast<size_t>(top_k) * inter * 2) +
        bw_align256(static_cast<size_t>(routes) * inter * 2) +
        bw_align256(static_cast<size_t>(routes) * hidden * 4) +
        bw_align256(hidden * 2) + bw_align256(static_cast<size_t>(m) * hidden * 2);
    if (!cache.arena.ensure(need) || !cache.ensure_events()) {
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    auto cur = cache.arena.begin();
    auto *dx     = cur.alloc<__nv_bfloat16>(hx.size());
    auto *dwr    = cur.alloc<__nv_bfloat16>(hwr.size());
    auto *dwgu   = cur.alloc<__nv_bfloat16>(hwgu.size());
    auto *dwdn   = cur.alloc<__nv_bfloat16>(hwdn.size());
    auto *dlog   = cur.alloc<float>(static_cast<size_t>(m) * 512u);
    auto *drcnt  = cur.alloc<uint32_t>(1u);
    auto *dccnt  = cur.alloc<uint32_t>(col_blocks);
    auto *dids1  = cur.alloc<int32_t>(top_k);
    auto *drw1   = cur.alloc<float>(top_k);
    auto *didsM  = cur.alloc<int32_t>(routes);
    auto *drwM   = cur.alloc<float>(routes);
    auto *dhdr   = cur.alloc<BlackwellMoePlanHeader>(1u);
    auto *dtiles = cur.alloc<BlackwellMoePlanTile8>(static_cast<size_t>(routes) + experts);
    auto *dmid1  = cur.alloc<__nv_bfloat16>(static_cast<size_t>(top_k) * inter);
    auto *dmidM  = cur.alloc<__nv_bfloat16>(static_cast<size_t>(routes) * inter);
    auto *dtmp   = cur.alloc<float>(static_cast<size_t>(routes) * hidden);
    auto *dout1  = cur.alloc<__nv_bfloat16>(hidden);
    auto *doutM  = cur.alloc<__nv_bfloat16>(static_cast<size_t>(m) * hidden);

    cudaMemsetAsync(drcnt, 0, 4, 0);
    cudaMemsetAsync(dccnt, 0, col_blocks * 4, 0);
    cudaMemcpyAsync(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dwr, hwr.data(), hwr.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dwgu, hwgu.data(), hwgu.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dwdn, hwdn.data(), hwdn.size() * 2, cudaMemcpyHostToDevice, 0);

    const uint32_t router_ctas = (experts + 1u) / 2u;
    k_blackwell_bf16_router_topk_plan8<<<router_ctas, 256, 0, 0>>>(
        BlackwellRouterPlan8Desc{ dx, dwr, nullptr, nullptr, dlog, drcnt, dids1, drw1, nullptr, dhdr, dtiles,
            1u, hidden, experts, top_k, 0u, 1u, 0u, 1.0f });
    k_blackwell_bf16_moe_gate_up_silu_plan_shared<<<dim3((inter + 3u) / 4u, top_k), 128, 0, 0>>>(
        BlackwellMoeGateUpSharedDesc{ dx, dwgu, dhdr, dtiles, dmid1, nullptr, nullptr, hidden, inter, 0u, 0u, 1u, 0u });
    k_blackwell_bf16_moe_down_combine_plan<<<dim3(col_blocks, top_k), 128, 0, 0>>>(
        BlackwellMoeDownCombineDesc{ dmid1, dwdn, dhdr, dtiles, dtmp, nullptr, nullptr, nullptr,
            drw1, nullptr, dccnt, dout1, hidden, inter, experts, 0u, 0u, 0u, 1u, top_k, 0u });

    cudaEventRecord(cache.ev0, 0);
    k_blackwell_bf16_router_topk_plan8<<<router_ctas, 256, 0, 0>>>(
        BlackwellRouterPlan8Desc{ dx, dwr, nullptr, nullptr, dlog, drcnt, didsM, drwM, nullptr, dhdr, dtiles,
            m, hidden, experts, top_k, 0u, 1u, 0u, 1.0f });
    k_blackwell_bf16_moe_gate_up_silu_plan_shared<<<dim3((inter + 3u) / 4u, routes), 128, 0, 0>>>(
        BlackwellMoeGateUpSharedDesc{ dx, dwgu, dhdr, dtiles, dmidM, nullptr, nullptr, hidden, inter, 0u, 0u, m, 0u });
    k_blackwell_bf16_moe_down_combine_plan<<<dim3(col_blocks, routes), 128, 0, 0>>>(
        BlackwellMoeDownCombineDesc{ dmidM, dwdn, dhdr, dtiles, dtmp, nullptr, nullptr, nullptr,
            drwM, nullptr, dccnt, doutM, hidden, inter, experts, 0u, 0u, 0u, m, top_k, 0u });
    cudaEventRecord(cache.ev1, 0);
    cudaError_t err = cudaEventSynchronize(cache.ev1);
    float elapsed_ms = 0.0f;
    std::vector<__nv_bfloat16> ho1(hidden), hoM(static_cast<size_t>(m) * hidden);
    std::vector<int32_t> hidsM(routes);
    std::vector<float> hrwM(routes);
    if (err == cudaSuccess) {
        cudaEventElapsedTime(&elapsed_ms, cache.ev0, cache.ev1);
        cudaMemcpy(ho1.data(), dout1, hidden * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hoM.data(), doutM, hoM.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hidsM.data(), didsM, routes * 4, cudaMemcpyDeviceToHost);
        err = cudaMemcpy(hrwM.data(), drwM, routes * 4, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }
    if (memcmp(ho1.data(), hoM.data(), hidden * 2) != 0) {
        out_probe->status = BE_ERR_INTERNAL;
        return BE_ERR_INTERNAL;
    }

    double max_err = 0.0;
    std::vector<double> mid_ref(inter);
    for (uint32_t tok = 0; tok < m; ++tok) {
        std::vector<double> out_ref(hidden, 0.0);
        for (uint32_t s = 0; s < top_k; ++s) {
            const int32_t eid = hidsM[tok * top_k + s];
            const double rw = (double)hrwM[tok * top_k + s];
            for (uint32_t r = 0; r < inter; ++r) {
                double g = 0.0, u = 0.0;
                const __nv_bfloat16* wg = &hwgu[((size_t)eid * 2u * inter + r) * hidden];
                const __nv_bfloat16* wu = &hwgu[((size_t)eid * 2u * inter + inter + r) * hidden];
                for (uint32_t c = 0; c < hidden; ++c) {
                    double xv = (double)be_host_bf16_to_f32(hx[(size_t)tok * hidden + c]);
                    g += xv * (double)be_host_bf16_to_f32(wg[c]);
                    u += xv * (double)be_host_bf16_to_f32(wu[c]);
                }
                mid_ref[r] = (g / (1.0 + exp(-g))) * u;
            }
            for (uint32_t col = 0; col < hidden; ++col) {
                const __nv_bfloat16* wd = &hwdn[((size_t)eid * hidden + col) * inter];
                double dn = 0.0;
                for (uint32_t r = 0; r < inter; ++r) dn += mid_ref[r] * (double)be_host_bf16_to_f32(wd[r]);
                out_ref[col] += rw * dn;
            }
        }
        for (uint32_t col = 0; col < hidden; ++col) {
            double got = (double)be_host_bf16_to_f32(hoM[(size_t)tok * hidden + col]);
            double e = fabs(got - out_ref[col]);
            if (e > max_err) max_err = e;
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_gdn_wy_tc_verify(
    uint32_t device_index,
    uint32_t tokens,
    uint32_t key_heads,
    uint32_t value_heads,
    uint32_t value_dim,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || tokens == 0 || key_heads == 0 || value_heads == 0 ||
        (value_heads % key_heads) != 0 || value_dim == 0) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = tokens * value_heads * value_dim;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto& cache = bw_probe_cache(static_cast<int>(device_index));
    std::lock_guard<std::mutex> lk(cache.mutex);

    const uint32_t dk = 128u;
    const uint32_t n_chunks = (tokens + 15u) >> 4u;
    std::vector<__nv_bfloat16> hq((size_t)tokens * key_heads * dk), hk((size_t)tokens * key_heads * dk);
    std::vector<__nv_bfloat16> hv((size_t)tokens * value_heads * value_dim);
    std::vector<__nv_bfloat16> ha((size_t)tokens * value_heads), hb((size_t)tokens * value_heads), hdtb(value_heads);
    std::vector<float> halog(value_heads);

    for (size_t i = 0; i < hq.size(); ++i) {
        hq[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.017f) * 0.3f);
        hk[i] = f32_to_bf16_rn_exact(cosf((float)i * 0.013f) * 0.3f);
    }
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.011f) * 0.4f);
    for (size_t i = 0; i < ha.size(); ++i) {
        ha[i] = f32_to_bf16_rn_exact(-1.2f + 0.1f * sinf((float)i * 0.03f));
        hb[i] = f32_to_bf16_rn_exact(-0.8f + 0.2f * cosf((float)i * 0.02f));
    }
    for (uint32_t h = 0; h < value_heads; ++h) {
        halog[h] = -1.5f - 0.05f * (float)h;
        hdtb[h] = f32_to_bf16_rn_exact(-0.5f);
    }

    const size_t state_elems = (size_t)value_heads * value_dim * dk;
    const size_t need =
        bw_align256(hq.size() * 2) * 2ull +
        bw_align256(hv.size() * 2) * 2ull +
        bw_align256(ha.size() * 2) * 2ull +
        bw_align256(hdtb.size() * 2) +
        bw_align256(halog.size() * 4) +
        bw_align256((size_t)value_heads * n_chunks * sizeof(BlackwellGdnChunkRecord)) +
        bw_align256(state_elems * 4);
    if (!cache.arena.ensure(need) || !cache.ensure_events()) {
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    auto cur = cache.arena.begin();
    auto *dq     = cur.alloc<__nv_bfloat16>(hq.size());
    auto *dk_d   = cur.alloc<__nv_bfloat16>(hk.size());
    auto *dv     = cur.alloc<__nv_bfloat16>(hv.size());
    auto *dy     = cur.alloc<__nv_bfloat16>(hv.size());
    auto *da     = cur.alloc<__nv_bfloat16>(ha.size());
    auto *db     = cur.alloc<__nv_bfloat16>(hb.size());
    auto *ddtb   = cur.alloc<__nv_bfloat16>(hdtb.size());
    auto *dalog  = cur.alloc<float>(halog.size());
    auto *drecs  = cur.alloc<BlackwellGdnChunkRecord>((size_t)value_heads * n_chunks);
    auto *dstate = cur.alloc<float>(state_elems);

    cudaMemsetAsync(dstate, 0, state_elems * 4, 0);
    cudaMemcpyAsync(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dk_d, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(ddtb, hdtb.data(), hdtb.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dalog, halog.data(), halog.size() * 4, cudaMemcpyHostToDevice, 0);

    const float qsc = 1.0f / sqrtf((float)dk);
    BlackwellGdnWyDesc desc{
        dq, dk_d, dv, da, db, dalog, ddtb, drecs, nullptr, dstate, dy,
        1u, tokens, key_heads, value_heads, dk, value_dim, 0u, tokens, qsc, 1.0f, 1e-6f
    };

    /* Stream-ordered warmup + state reset (no extra host barrier) */
    k_blackwell_gdn_chunk_prep_bf16<<<dim3(n_chunks, value_heads), 128, 0, 0>>>(desc);
    k_blackwell_gdn_chunk_scan_bf16<<<dim3((value_dim + 31u) / 32u, value_heads), 256, 0, 0>>>(desc);
    cudaMemsetAsync(dstate, 0, state_elems * 4, 0);

    cudaEventRecord(cache.ev0, 0);
    k_blackwell_gdn_chunk_prep_bf16<<<dim3(n_chunks, value_heads), 128, 0, 0>>>(desc);
    k_blackwell_gdn_chunk_scan_bf16<<<dim3((value_dim + 31u) / 32u, value_heads), 256, 0, 0>>>(desc);
    cudaEventRecord(cache.ev1, 0);
    cudaError_t err = cudaEventSynchronize(cache.ev1);
    float elapsed_ms = 0.0f;
    std::vector<__nv_bfloat16> hy(hv.size());
    if (err == cudaSuccess) {
        cudaEventElapsedTime(&elapsed_ms, cache.ev0, cache.ev1);
        err = cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    double max_err = 0.0;
    std::vector<double> st((size_t)value_dim * dk);
    for (uint32_t h = 0; h < value_heads; ++h) {
        std::fill(st.begin(), st.end(), 0.0);
        const uint32_t kh = h / (value_heads / key_heads);
        const double dtb = (double)be_host_bf16_to_f32(hdtb[h]);
        const double alog = (double)halog[h];
        for (uint32_t t = 0; t < tokens; ++t) {
            double qss = 0.0, kss = 0.0;
            const __nv_bfloat16* qr = &hq[((size_t)t * key_heads + kh) * dk];
            const __nv_bfloat16* kr = &hk[((size_t)t * key_heads + kh) * dk];
            for (uint32_t j = 0; j < dk; ++j) {
                double qf = (double)be_host_bf16_to_f32(qr[j]);
                double kf = (double)be_host_bf16_to_f32(kr[j]);
                qss += qf * qf;
                kss += kf * kf;
            }
            double qinv = 1.0 / sqrt(qss + 1e-6);
            double kinv = 1.0 / sqrt(kss + 1e-6);
            double qn[128], kn[128];
            for (uint32_t j = 0; j < dk; ++j) {
                qn[j] = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact(
                    be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)((double)be_host_bf16_to_f32(qr[j]) * qinv))) * qsc));
                kn[j] = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact(
                    (float)((double)be_host_bf16_to_f32(kr[j]) * kinv)));
            }
            double x = (double)be_host_bf16_to_f32(ha[(size_t)t * value_heads + h]) + dtb;
            double sp = (x > 20.0) ? x : log1p(exp(x));
            double dec = exp(-exp(alog) * sp);
            double bt = 1.0 / (1.0 + exp(-(double)be_host_bf16_to_f32(hb[(size_t)t * value_heads + h])));
            for (uint32_t d = 0; d < value_dim; ++d) {
                double mem = 0.0;
                for (uint32_t j = 0; j < dk; ++j) {
                    st[(size_t)d * dk + j] *= dec;
                    mem += st[(size_t)d * dk + j] * kn[j];
                }
                double vv = (double)be_host_bf16_to_f32(hv[((size_t)t * value_heads + h) * value_dim + d]);
                double delta = (vv - mem) * bt;
                double y_acc = 0.0;
                for (uint32_t j = 0; j < dk; ++j) {
                    st[(size_t)d * dk + j] += kn[j] * delta;
                    y_acc += st[(size_t)d * dk + j] * qn[j];
                }
                double got = (double)be_host_bf16_to_f32(hy[((size_t)t * value_heads + h) * value_dim + d]);
                double e = fabs(got - y_acc);
                if (e > max_err) max_err = e;
            }
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_ple_vram_verify(
    uint32_t device_index,
    uint32_t n_tokens,
    uint32_t ngram_n,
    uint32_t heads,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    if (!out_probe || n_tokens == 0 || ngram_n < 2 || ngram_n > 8 ||
        heads == 0 || (ngram_n - 1u) * heads > 64u) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    const uint32_t keep = ngram_n - 1u;
    const uint32_t total_rows = n_tokens * keep * heads;
    out_probe->elements = total_rows;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto& cache = bw_probe_cache(static_cast<int>(device_index));
    std::lock_guard<std::mutex> lk(cache.mutex);

    const int32_t eos = 2;
    const uint32_t table_rows = 256u;
    const uint32_t row_bytes = 32u;
    std::vector<int32_t> h_ids(n_tokens), h_ssm(keep, eos);
    for (uint32_t i = 0; i < n_tokens; ++i) h_ids[i] = ((i % 29u) == 11u) ? eos : (int32_t)(100u + (i * 37u) % 997u);

    std::vector<uint8_t> h_shard0(128u * row_bytes), h_shard1(128u * row_bytes);
    for (size_t i = 0; i < h_shard0.size(); ++i) h_shard0[i] = (uint8_t)((i * 13u + 7u) & 0xffu);
    for (size_t i = 0; i < h_shard1.size(); ++i) h_shard1[i] = (uint8_t)((i * 29u + 3u) & 0xffu);

    const size_t need =
        bw_align256(n_tokens * 4) + bw_align256(keep * 4) +
        bw_align256(total_rows * 4) + bw_align256(h_shard0.size()) * 2ull +
        bw_align256(2 * sizeof(void*)) + bw_align256((size_t)total_rows * row_bytes);
    if (!cache.arena.ensure(need) || !cache.ensure_events()) {
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    auto cur = cache.arena.begin();
    auto *d_ids  = cur.alloc<int32_t>(n_tokens);
    auto *d_ssm  = cur.alloc<int32_t>(keep);
    auto *d_rows = cur.alloc<uint32_t>(total_rows);
    auto *d_sh0  = cur.alloc<uint8_t>(h_shard0.size());
    auto *d_sh1  = cur.alloc<uint8_t>(h_shard1.size());
    auto *d_ptrs = cur.alloc<const void*>(2u);
    auto *d_dst  = cur.alloc<uint8_t>((size_t)total_rows * row_bytes);

    const void* h_ptrs[2] = { d_sh0, d_sh1 };
    cudaMemcpyAsync(d_ids, h_ids.data(), n_tokens * 4, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_ssm, h_ssm.data(), keep * 4, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_sh0, h_shard0.data(), h_shard0.size(), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_sh1, h_shard1.data(), h_shard1.size(), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_ptrs, h_ptrs, sizeof(h_ptrs), cudaMemcpyHostToDevice, 0);

    BlackwellPleVramHashDesc hd{};
    hd.ids = d_ids;
    hd.ssm = d_ssm;
    hd.global_rows = d_rows;
    hd.n_tokens = n_tokens;
    hd.ngram_n = ngram_n;
    hd.heads = heads;
    hd.eos = eos;
    hd.is_unsigned = 1u;
    for (uint32_t i = 0; i < 8; ++i) hd.multipliers[i] = (int64_t)(0x9E3779B97F4A7C15ULL ^ ((uint64_t)i * 0xBF58476D1CE4E5B9ULL));
    for (uint32_t h = 0; h < keep * heads; ++h) {
        hd.sizes[h] = 197;
        hd.offsets[h] = (int64_t)((h * 11u) % (table_rows - 197u));
    }

    BlackwellPleVramGatherDesc gd{
        d_rows, nullptr, nullptr, d_ptrs,
        d_dst, nullptr, nullptr, nullptr,
        total_rows, 2u, 1u, 128u, row_bytes, 0u, 0u, 0u
    };

    /* Stream-ordered warmup + restore SSM history (zero extra host barrier) */
    k_blackwell_ple_vram_hash_history<<<1, 256, 0, 0>>>(hd);
    k_blackwell_ple_vram_gather_parts<<<dim3((total_rows < 256u) ? total_rows : 256u, 1u), 128, 0, 0>>>(gd);
    cudaMemcpyAsync(d_ssm, h_ssm.data(), keep * 4, cudaMemcpyHostToDevice, 0);

    cudaEventRecord(cache.ev0, 0);
    k_blackwell_ple_vram_hash_history<<<1, 256, 0, 0>>>(hd);
    k_blackwell_ple_vram_gather_parts<<<dim3((total_rows < 256u) ? total_rows : 256u, 1u), 128, 0, 0>>>(gd);
    cudaEventRecord(cache.ev1, 0);
    cudaError_t err = cudaEventSynchronize(cache.ev1);
    float elapsed_ms = 0.0f;
    std::vector<uint8_t> h_got((size_t)total_rows * row_bytes);
    if (err == cudaSuccess) {
        cudaEventElapsedTime(&elapsed_ms, cache.ev0, cache.ev1);
        err = cudaMemcpy(h_got.data(), d_dst, h_got.size(), cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    auto hist = [&](uint32_t idx) -> int32_t { return (idx < keep) ? h_ssm[idx] : h_ids[idx - keep]; };
    double max_err = 0.0;
    for (uint32_t tok = 0; tok < n_tokens; ++tok) {
        const uint32_t t = keep + tok;
        uint64_t mixed = (uint64_t)(int64_t)hist(t) * (uint64_t)hd.multipliers[0];
        for (uint32_t pos = 1; pos < ngram_n; ++pos) {
            bool saw = false;
            for (uint32_t k = t - pos; k < t; ++k) if (hist(k) == eos) { saw = true; break; }
            int32_t sh = (!saw) ? hist(t - pos) : eos;
            mixed ^= (uint64_t)(int64_t)sh * (uint64_t)hd.multipliers[pos];
            for (uint32_t j = 0; j < heads; ++j) {
                const uint32_t h = (pos - 1u) * heads + j;
                const uint32_t row = (uint32_t)((mixed % (uint64_t)hd.sizes[h]) + (uint64_t)hd.offsets[h]);
                const uint32_t out_idx = tok * (keep * heads) + h;
                const uint8_t* ref = (row < 128u)
                    ? &h_shard0[(size_t)row * row_bytes]
                    : &h_shard1[(size_t)(row - 128u) * row_bytes];
                for (uint32_t b = 0; b < row_bytes; ++b) {
                    double d = fabs((double)h_got[(size_t)out_idx * row_bytes + b] - (double)ref[b]);
                    if (d > max_err) max_err = d;
                }
            }
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_moe_strided_zerosync_verify(
    uint32_t device_index,
    uint32_t tokens,
    uint32_t hidden,
    uint32_t experts,
    uint32_t top_k,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || tokens == 0u || hidden < 8u || experts == 0u || experts > 2048u ||
        top_k == 0u || top_k > 32u || top_k > experts) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = tokens * hidden;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto& cache = bw_probe_cache(static_cast<int>(device_index));
    std::lock_guard<std::mutex> lk(cache.mutex);

    if (!cache.ensure_cublas() || !cache.ensure_events()) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    const uint32_t inter = ((hidden & 7u) == 0u && hidden >= 16u) ? ((hidden / 2u) & ~7u) : ((hidden + 1u) / 2u);
    const uint32_t routes = tokens * top_k;
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(tokens) * hidden);
    std::vector<__nv_bfloat16> hsh(static_cast<size_t>(tokens) * hidden);
    std::vector<__nv_bfloat16> hsg(tokens);
    std::vector<__nv_bfloat16> hwgu(static_cast<size_t>(experts) * 2ull * inter * hidden);
    std::vector<__nv_bfloat16> hwdn(static_cast<size_t>(experts) * hidden * inter);
    std::vector<int32_t> hids(routes);
    std::vector<float> hrw(routes);

    for (size_t i = 0; i < hx.size(); ++i)   hx[i]   = f32_to_bf16_rn_exact(sinf((float)i * 0.021f) * 0.4f);
    for (size_t i = 0; i < hsh.size(); ++i)  hsh[i]  = f32_to_bf16_rn_exact(cosf((float)i * 0.017f) * 0.15f);
    for (size_t i = 0; i < hsg.size(); ++i)  hsg[i]  = f32_to_bf16_rn_exact(sinf((float)i * 0.031f) * 0.5f);
    for (size_t i = 0; i < hwgu.size(); ++i) hwgu[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.007f) * 0.08f);
    for (size_t i = 0; i < hwdn.size(); ++i) hwdn[i] = f32_to_bf16_rn_exact(cosf((float)i * 0.011f) * 0.08f);

    const uint32_t hot_e = (experts < 4u) ? experts : 4u;
    for (uint32_t tok = 0; tok < tokens; ++tok) {
        float wsum = 0.0f;
        for (uint32_t s = 0; s < top_k; ++s) {
            uint32_t eid = (s == 0u) ? (tok % hot_e) : ((tok * 13u + s * 7u + hot_e) % experts);
            hids[tok * top_k + s] = static_cast<int32_t>(eid);
            float w = 1.0f / static_cast<float>(1u + s);
            hrw[tok * top_k + s] = w;
            wsum += w;
        }
        for (uint32_t s = 0; s < top_k; ++s) hrw[tok * top_k + s] /= wsum;
    }

    const size_t need =
        bw_align256(hx.size() * 2) * 3ull + bw_align256(hsg.size() * 2) +
        bw_align256(hwgu.size() * 2) + bw_align256(hwdn.size() * 2) +
        bw_align256(hids.size() * 4) + bw_align256(hrw.size() * 4);
    if (!cache.arena.ensure(need) ||
        !cache.cublas.prewarm_moe_strided_scratch(tokens, experts, top_k, hidden, inter, 8u)) {
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    auto cur = cache.arena.begin();
    auto *dx   = cur.alloc<__nv_bfloat16>(hx.size());
    auto *dsh  = cur.alloc<__nv_bfloat16>(hsh.size());
    auto *dout = cur.alloc<__nv_bfloat16>(hx.size());
    auto *dsg  = cur.alloc<__nv_bfloat16>(hsg.size());
    auto *dwgu = cur.alloc<__nv_bfloat16>(hwgu.size());
    auto *dwdn = cur.alloc<__nv_bfloat16>(hwdn.size());
    auto *dids = cur.alloc<int32_t>(hids.size());
    auto *drw  = cur.alloc<float>(hrw.size());

    cudaMemcpyAsync(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dsh, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dsg, hsg.data(), hsg.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dwgu, hwgu.data(), hwgu.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dwdn, hwdn.data(), hwdn.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(drw, hrw.data(), hrw.size() * 4, cudaMemcpyHostToDevice, 0);

    bool ok_warm = cache.cublas.moe_bf16_strided_zerosync(
        0, dids, drw, dx, dwgu, dwdn, dsh, dsg, dout,
        tokens, experts, top_k, hidden, inter, 2u, 8u, true);

    cudaEventRecord(cache.ev0, 0);
    bool ok_run = cache.cublas.moe_bf16_strided_zerosync(
        0, dids, drw, dx, dwgu, dwdn, dsh, dsg, dout,
        tokens, experts, top_k, hidden, inter, 2u, 8u, true);
    cudaEventRecord(cache.ev1, 0);
    cudaError_t err = cudaEventSynchronize(cache.ev1);
    float elapsed_ms = 0.0f;
    std::vector<__nv_bfloat16> hout(hx.size());
    if (ok_warm && ok_run && err == cudaSuccess) {
        cudaEventElapsedTime(&elapsed_ms, cache.ev0, cache.ev1);
        err = cudaMemcpy(hout.data(), dout, hout.size() * 2, cudaMemcpyDeviceToHost);
    }
    if (!ok_warm || !ok_run || err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    double max_err = 0.0;
    std::vector<double> mid_ref(inter);
    const uint32_t stride_tok = (tokens > 32u) ? (tokens / 16u) : 1u;
    for (uint32_t tok = 0; tok < tokens; tok += stride_tok) {
        const double g_sig = 1.0 / (1.0 + exp(-(double)be_host_bf16_to_f32(hsg[tok])));
        std::vector<double> out_ref(hidden);
        for (uint32_t col = 0; col < hidden; ++col) {
            out_ref[col] = (double)be_host_bf16_to_f32(hsh[(size_t)tok * hidden + col]) * g_sig;
        }
        for (uint32_t s = 0; s < top_k; ++s) {
            const uint32_t eid = static_cast<uint32_t>(hids[tok * top_k + s]);
            const double rw = (double)hrw[tok * top_k + s];
            for (uint32_t r = 0; r < inter; ++r) {
                double g = 0.0, u = 0.0;
                const __nv_bfloat16* wg = &hwgu[((size_t)eid * 2ull * inter + r) * hidden];
                const __nv_bfloat16* wu = &hwgu[((size_t)eid * 2ull * inter + inter + r) * hidden];
                for (uint32_t c = 0; c < hidden; ++c) {
                    const double xv = (double)be_host_bf16_to_f32(hx[(size_t)tok * hidden + c]);
                    g += xv * (double)be_host_bf16_to_f32(wg[c]);
                    u += xv * (double)be_host_bf16_to_f32(wu[c]);
                }
                const double gb = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)g));
                const double ub = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)u));
                mid_ref[r] = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)((gb / (1.0 + exp(-gb))) * ub)));
            }
            for (uint32_t col = 0; col < hidden; ++col) {
                const __nv_bfloat16* wd = &hwdn[((size_t)eid * hidden + col) * inter];
                double dn = 0.0;
                for (uint32_t r = 0; r < inter; ++r) dn += mid_ref[r] * (double)be_host_bf16_to_f32(wd[r]);
                out_ref[col] += rw * (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)dn));
            }
        }
        double ref_linf = 1.0;
        for (uint32_t col = 0; col < hidden; ++col) ref_linf = fmax(ref_linf, fabs(out_ref[col]));
        for (uint32_t col = 0; col < hidden; ++col) {
            const double got = (double)be_host_bf16_to_f32(hout[(size_t)tok * hidden + col]);
            const double e = fabs(got - out_ref[col]) / ref_linf;
            if (e > max_err) max_err = e;
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_sm120_blockscale_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || m == 0u || n == 0u || k < 64u || (k & 63u) != 0u) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = m * n;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto& cache = bw_probe_cache(static_cast<int>(device_index));
    std::lock_guard<std::mutex> lk(cache.mutex);

    const size_t a8_bytes = static_cast<size_t>(m) * k;
    const size_t b8_bytes = static_cast<size_t>(n) * k;
    const size_t sa8_bytes = static_cast<size_t>(m) * (k / 32u);
    const size_t sb8_bytes = static_cast<size_t>(n) * (k / 32u);
    const size_t a4_bytes = static_cast<size_t>(m) * (k / 2u);
    const size_t b4_bytes = static_cast<size_t>(n) * (k / 2u);
    const size_t sa4_bytes = static_cast<size_t>(m) * (k / 16u);
    const size_t sb4_bytes = static_cast<size_t>(n) * (k / 16u);

    std::vector<uint8_t> ha8(a8_bytes), hb8(b8_bytes), hsa8(sa8_bytes), hsb8(sb8_bytes);
    std::vector<uint8_t> ha4(a4_bytes), hb4(b4_bytes), hsa4(sa4_bytes), hsb4(sb4_bytes);
    for (size_t i = 0; i < a8_bytes; ++i) ha8[i] = be_host_f32_to_fp8_e4m3(sinf((float)i * 0.13f) * 1.75f);
    for (size_t i = 0; i < b8_bytes; ++i) hb8[i] = be_host_f32_to_fp8_e4m3(cosf((float)i * 0.09f) * 1.75f);
    for (size_t i = 0; i < sa8_bytes; ++i) hsa8[i] = static_cast<uint8_t>(126u + (i % 3u));
    for (size_t i = 0; i < sb8_bytes; ++i) hsb8[i] = static_cast<uint8_t>(126u + ((i + 1u) % 3u));

    for (size_t i = 0; i < a4_bytes; ++i) ha4[i] = static_cast<uint8_t>(((i * 7u + 3u) & 15u) | (((i * 11u + 5u) & 15u) << 4u));
    for (size_t i = 0; i < b4_bytes; ++i) hb4[i] = static_cast<uint8_t>(((i * 13u + 1u) & 15u) | (((i * 5u + 9u) & 15u) << 4u));
    for (size_t i = 0; i < sa4_bytes; ++i) hsa4[i] = static_cast<uint8_t>(((6u + (i % 3u)) << 3u) | (i & 7u));
    for (size_t i = 0; i < sb4_bytes; ++i) hsb4[i] = static_cast<uint8_t>(((6u + (i % 3u)) << 3u) | ((i * 3u) & 7u));

    const uint32_t m_aff = (m > 16u) ? 16u : ((m < 4u) ? 4u : m);
    const uint32_t gs = 32u, chunks = k / 32u, gpr = k / gs, wpr = chunks * 4u;
    std::vector<uint32_t> hqw(static_cast<size_t>(n) * wpr);
    std::vector<__nv_bfloat16> hsc(static_cast<size_t>(n) * gpr), hbi(static_cast<size_t>(n) * gpr), hax(static_cast<size_t>(m_aff) * k);
    for (size_t i = 0; i < hqw.size(); ++i) hqw[i] = 0x9E3779B9u ^ static_cast<uint32_t>(i * 2654435761u);
    for (size_t i = 0; i < hsc.size(); ++i) { hsc[i] = f32_to_bf16_rn_exact(0.015f); hbi[i] = f32_to_bf16_rn_exact(-0.11f); }
    for (size_t i = 0; i < hax.size(); ++i) hax[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.019f) * 0.4f);

    const size_t bs_need =
        bw_align256(a8_bytes) + bw_align256(b8_bytes) + bw_align256(sa8_bytes) + bw_align256(sb8_bytes) +
        bw_align256(a4_bytes) + bw_align256(b4_bytes) + bw_align256(sa4_bytes) + bw_align256(sb4_bytes) +
        bw_align256(static_cast<size_t>(m) * n * 4) * 2ull;
    const size_t aff_need =
        bw_align256(hqw.size() * 4) + bw_align256(hsc.size() * 2) * 2ull +
        bw_align256(hax.size() * 2) + bw_align256(static_cast<size_t>(n) * 2) +
        bw_align256(static_cast<size_t>(m_aff) * n * 2);
    const size_t need = (bs_need > aff_need) ? bs_need : aff_need;
    if (!cache.arena.ensure(need) || !cache.ensure_events()) {
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    auto cur = cache.arena.begin();
    auto *da8  = cur.alloc<uint8_t>(a8_bytes);
    auto *db8  = cur.alloc<uint8_t>(b8_bytes);
    auto *dsa8 = cur.alloc<uint8_t>(sa8_bytes);
    auto *dsb8 = cur.alloc<uint8_t>(sb8_bytes);
    auto *da4  = cur.alloc<uint8_t>(a4_bytes);
    auto *db4  = cur.alloc<uint8_t>(b4_bytes);
    auto *dsa4 = cur.alloc<uint8_t>(sa4_bytes);
    auto *dsb4 = cur.alloc<uint8_t>(sb4_bytes);
    auto *dc8  = cur.alloc<float>(static_cast<size_t>(m) * n);
    auto *dc4  = cur.alloc<float>(static_cast<size_t>(m) * n);

    cudaMemcpyAsync(da8, ha8.data(), a8_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(db8, hb8.data(), b8_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dsa8, hsa8.data(), sa8_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dsb8, hsb8.data(), sb8_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(da4, ha4.data(), a4_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(db4, hb4.data(), b4_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dsa4, hsa4.data(), sa4_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dsb4, hsb4.data(), sb4_bytes, cudaMemcpyHostToDevice, 0);

    const dim3 grid((n + 63u) / 64u, (m + 63u) / 64u, 1u);
    const float gscale = 0.25f;
    BlackwellSm120Mxfp8GemmDesc d8{ da8, dsa8, db8, dsb8, dc8, nullptr, m, n, k, 1.0f };
    BlackwellSm120Nvfp4GemmDesc d4{ da4, dsa4, db4, dsb4, dc4, nullptr, m, n, k, gscale };

    k_blackwell_sm120_mxfp8_gemm<<<grid, 128, 0, 0>>>(d8);
    k_blackwell_sm120_nvfp4_gemm<<<grid, 128, 0, 0>>>(d4);

    cudaEventRecord(cache.ev0, 0);
    k_blackwell_sm120_mxfp8_gemm<<<grid, 128, 0, 0>>>(d8);
    k_blackwell_sm120_nvfp4_gemm<<<grid, 128, 0, 0>>>(d4);
    cudaEventRecord(cache.ev1, 0);
    cudaError_t err = cudaEventSynchronize(cache.ev1);
    float elapsed_ms = 0.0f;
    std::vector<float> hc8(static_cast<size_t>(m) * n), hc4(static_cast<size_t>(m) * n);
    if (err == cudaSuccess) {
        cudaEventElapsedTime(&elapsed_ms, cache.ev0, cache.ev1);
        cudaMemcpy(hc8.data(), dc8, hc8.size() * 4, cudaMemcpyDeviceToHost);
        err = cudaMemcpy(hc4.data(), dc4, hc4.size() * 4, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    double max_err = 0.0;
    const uint32_t rm_step = (m > 32u) ? (m / 16u) : 1u;
    const uint32_t cn_step = (n > 32u) ? (n / 16u) : 1u;
    for (uint32_t r = 0; r < m; r += rm_step) {
        for (uint32_t c = 0; c < n; c += cn_step) {
            double acc8 = 0.0, acc4 = 0.0;
            for (uint32_t j = 0; j < k; ++j) {
                double va8 = be_host_fp8_e4m3(ha8[(size_t)r * k + j]) * be_host_ue8m0(hsa8[(size_t)r * (k / 32u) + (j >> 5u)]);
                double vb8 = be_host_fp8_e4m3(hb8[(size_t)c * k + j]) * be_host_ue8m0(hsb8[(size_t)c * (k / 32u) + (j >> 5u)]);
                acc8 += va8 * vb8;

                uint8_t ba4 = ha4[(size_t)r * (k / 2u) + (j >> 1u)];
                uint8_t bb4 = hb4[(size_t)c * (k / 2u) + (j >> 1u)];
                double va4 = be_host_e2m1((j & 1u) ? (ba4 >> 4u) : (ba4 & 15u)) * be_host_ue4m3(hsa4[(size_t)r * (k / 16u) + (j >> 4u)]);
                double vb4 = be_host_e2m1((j & 1u) ? (bb4 >> 4u) : (bb4 & 15u)) * be_host_ue4m3(hsb4[(size_t)c * (k / 16u) + (j >> 4u)]);
                acc4 += va4 * vb4;
            }
            double e8 = fabs((double)hc8[(size_t)r * n + c] - acc8);
            double e4 = fabs((double)hc4[(size_t)r * n + c] - acc4 * (double)gscale);
            if (e8 > max_err) max_err = e8;
            if (e4 > max_err) max_err = e4;
        }
    }

    /* Reuse the same persistent arena for Affine M=1 == M=m_aff parity verification */
    auto acur = cache.arena.begin();
    auto *dqw  = acur.alloc<uint32_t>(hqw.size());
    auto *dsc  = acur.alloc<__nv_bfloat16>(hsc.size());
    auto *dbi  = acur.alloc<__nv_bfloat16>(hbi.size());
    auto *dax  = acur.alloc<__nv_bfloat16>(hax.size());
    auto *dao1 = acur.alloc<__nv_bfloat16>(n);
    auto *daoM = acur.alloc<__nv_bfloat16>(static_cast<size_t>(m_aff) * n);

    cudaMemcpyAsync(dqw, hqw.data(), hqw.size() * 4, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dbi, hbi.data(), hbi.size() * 2, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(dax, hax.data(), hax.size() * 2, cudaMemcpyHostToDevice, 0);

    blackwell_launch_affine_gemv_pdl(0, true, 4u, BlackwellAffineGemvDesc{ dqw, dsc, dbi, dax, dao1, 1u, n, k, gs, chunks, gpr });
    blackwell_launch_affine_gemv_pdl(0, true, 4u, BlackwellAffineGemvDesc{ dqw, dsc, dbi, dax, daoM, m_aff, n, k, gs, chunks, gpr });
    std::vector<__nv_bfloat16> hao1(n), haoM(n);
    cudaError_t err_aff = cudaMemcpy(hao1.data(), dao1, n * 2, cudaMemcpyDeviceToHost);
    if (err_aff == cudaSuccess) err_aff = cudaMemcpy(haoM.data(), daoM, n * 2, cudaMemcpyDeviceToHost);
    if (err_aff != cudaSuccess || memcmp(hao1.data(), haoM.data(), n * 2) != 0) {
        out_probe->status = BE_ERR_INTERNAL;
        return BE_ERR_INTERNAL;
    }

    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}
