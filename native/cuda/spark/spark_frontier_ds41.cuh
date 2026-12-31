/*
 * spark_frontier_ds41.cuh — Complete Ds41Runtime (`load`, `forward_rows`, `reset_state`, `free_gpu`)
 *                           for DeepSeek-V4.1-1214 (`deepseek_v41`: JANGHT3.0, JANGHT1.4,
 *                           CyberSeek-1214) on 1x/2x/4x DGX Spark (including 4x Switchless
 *                           2-Hop ConnectX-7 RoCEv2 Ring).
 *
 * Included directly inside spark_engine.cu after spark_frontier_common.cuh (after run_linear() /
 * run_lm_head_argmax()). Defines `struct Ds41Runtime` at global scope to match forward-declaration
 * `struct Ds41Runtime;` in spark_engine.cu.
 *
 * Architecture Implemented:
 *   - 40 Layers (L0..19 encoder + L20..39 decoder), D=5120, V=129280, rms_eps=1e-20
 *   - 4-Stream 20-Iter Sinkhorn-Knopp mHC with Delayed-`pre_mix` Recurrence & Transpose Combine
 *     (Split-K decode path for M<=4 + single-launch path for M>4)
 *   - Single-Latent K=V MLA (64H, head_dim=512, q_lora=1280, o_lora=1024, o_groups=8)
 *   - Trailing-64 Interleaved RoPE (L0..1 std theta=10000; L2..39 YaRN theta=160000, f=16)
 *     with Fused Inverse Trailing-64 RoPE (-sin) inside joint SDPA
 *   - SWA-128 Ring Buffer (128 KiB/layer, race-free prefill via kv_swa_cur)
 *   - 4 Shared KV Compressor Pools ({L2,L8,L14} ratio=2 with odd-token carry; {L20} ratio=1)
 *     supporting compact FP4-288B KV + FP4-68B IK (default) and lossless BF16 KV (`--kv bf16`)
 *   - 8 CSA2/DSA Sparse Indexer Sources ({2,8,14,20,24,28,32,36}, Top-512) with L20 8-entry
 *     block candidate pre-filter when c_len > 16384
 *   - Grouped wo_a (native BF16/MXFP8 zero-spill kernel at M<=16, Tensor Core prefill at M>=17,
 *     and generic BeMatrix fallback) + column-sharded wo_b + deterministic FP32 RoCE AllReduce
 *   - 384E Top-6 MoE (I=2304, sqrt(max(softplus(z),0))+bias, scale=1.5, Pre-SiLU clamp 10.0)
 *     + Shared Experts with Asymmetric H128 TP=4 Sharding ({640,640,512,512} at {0,640,1280,1792})
 *     and fused single AllReduce on (routed_local + shared_local)
 *   - Engram Conditional Memory (L1, L14): 3 orders x 8 heads = 24x256=6144, wkv [25600,6144],
 *     O_DIRECT 4K-page-deduplicated SSD gather + optional VRAM preload, graceful skip if absent/off
 *   - Block-16 Cyclic Vocab-Sharded LM Head on TP=2/4 (129280 / (16 * 4) = 2020 exact!)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_ds41.cuh"
#include "spark_frontier_common.cuh"

#include <dirent.h>
#include <errno.h>
#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif

namespace bloodengine::spark::ds41_rt {

using namespace bloodengine::spark::ds41;

/* ============================================================================
 * 0. Host FP8 E4M3 / UE8M0 LUTs & Zero-Dependency Raw Linux io_uring Gatherer
 * ============================================================================ */

struct Ds41Fp8HostTables {
    float e4m3[256]{};
    float ue8m0[256]{};
    Ds41Fp8HostTables() {
        for (int i = 0; i < 256; ++i) {
            const uint8_t  b    = static_cast<uint8_t>(i);
            const uint32_t sign = (b >> 7) & 1u;
            const uint32_t exp  = (b >> 3) & 0xFu;
            const uint32_t mant = b & 0x7u;
            float val = 0.0f;
            if (exp == 0xFu && mant == 0x7u) {
                val = 0.0f;
            } else if (exp == 0u) {
                val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
            } else {
                val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
            }
            e4m3[i] = sign ? -val : val;
            if (i == 255) {
                ue8m0[i] = 0.0f;
            } else if (i == 0) {
                const uint32_t bits = 0x00400000u;
                memcpy(&ue8m0[i], &bits, sizeof(float));
            } else {
                const uint32_t bits = static_cast<uint32_t>(i) << 23u;
                memcpy(&ue8m0[i], &bits, sizeof(float));
            }
        }
    }
};

static inline const Ds41Fp8HostTables& ds41_fp8_host_tables() {
    static const Ds41Fp8HostTables tbl;
    return tbl;
}

static inline uint16_t ds41_f32_to_bf16_rn_host(float f) noexcept {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(uint32_t));
    u += 0x7fffu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

static inline void ds41_decode_fp8_ue8m0_row256_to_bf16(
    const uint8_t* w256, const uint8_t* s8, uint16_t* dst256) noexcept
{
    const Ds41Fp8HostTables& tbl = ds41_fp8_host_tables();
    for (int g = 0; g < 8; ++g) {
        const float sc = tbl.ue8m0[s8[g]];
        const uint8_t* wg = w256 + g * 32;
        uint16_t* dg = dst256 + g * 32;
        for (int j = 0; j < 32; ++j) {
            dg[j] = ds41_f32_to_bf16_rn_host(tbl.e4m3[wg[j]] * sc);
        }
    }
}

/* Raw Linux io_uring O_DIRECT Batched Gatherer (QD=256, IORING_OP_READ_FIXED, zero liburing dep!) */
struct SparkUringReadReq {
    int      fd          = -1;
    uint64_t aligned_off = 0;
    uint32_t read_len    = 4096u;
    uint32_t dst_off     = 0u;
};

struct SparkUringCtx {
    bool     ready                = false;
    bool     fixed_buf_registered = false;
    uint32_t qd                   = 0u;
#if defined(__linux__)
    int      ring_fd              = -1;
    void*    sq_ring_ptr          = nullptr;
    size_t   sq_ring_sz           = 0;
    void*    cq_ring_ptr          = nullptr;
    size_t   cq_ring_sz           = 0;
    bool     single_mmap          = false;
    struct io_uring_sqe* sqes     = nullptr;
    size_t   sqes_sz              = 0;
    uint32_t* sq_head             = nullptr;
    uint32_t* sq_tail             = nullptr;
    uint32_t* sq_mask             = nullptr;
    uint32_t* sq_array            = nullptr;
    uint32_t* cq_head             = nullptr;
    uint32_t* cq_tail             = nullptr;
    uint32_t* cq_mask             = nullptr;
    struct io_uring_cqe* cqes     = nullptr;
#endif

    void close() {
#if defined(__linux__)
        if (ring_fd >= 0 && fixed_buf_registered) {
            (void)::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
        }
        if (sqes && sqes != MAP_FAILED) ::munmap(sqes, sqes_sz);
        if (!single_mmap && cq_ring_ptr && cq_ring_ptr != MAP_FAILED) ::munmap(cq_ring_ptr, cq_ring_sz);
        if (sq_ring_ptr && sq_ring_ptr != MAP_FAILED) ::munmap(sq_ring_ptr, sq_ring_sz);
        if (ring_fd >= 0) ::close(ring_fd);
        ring_fd = -1;
        sq_ring_ptr = cq_ring_ptr = nullptr;
        sq_ring_sz = cq_ring_sz = sqes_sz = 0;
        single_mmap = false;
        sqes = nullptr;
        sq_head = sq_tail = sq_mask = sq_array = nullptr;
        cq_head = cq_tail = cq_mask = nullptr;
        cqes = nullptr;
#endif
        ready = false;
        fixed_buf_registered = false;
        qd = 0u;
    }

    bool init(uint32_t entries, void* fixed_slab, size_t fixed_slab_bytes) {
        close();
#if defined(__linux__)
        struct io_uring_params p{};
        p.flags = IORING_SETUP_COOP_TASKRUN;
        int fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        if (fd < 0) {
            memset(&p, 0, sizeof(p));
            fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        }
        if (fd < 0) return false;
        ring_fd = fd;

        sq_ring_sz = static_cast<size_t>(p.sq_off.array) + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_ring_sz = static_cast<size_t>(p.cq_off.cqes)  + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        single_mmap = ((p.features & IORING_FEAT_SINGLE_MMAP) != 0u);
        if (single_mmap) {
            if (cq_ring_sz > sq_ring_sz) sq_ring_sz = cq_ring_sz;
            cq_ring_sz = sq_ring_sz;
        }
        sq_ring_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                             ring_fd, static_cast<off_t>(IORING_OFF_SQ_RING));
        if (sq_ring_ptr == MAP_FAILED) { sq_ring_ptr = nullptr; close(); return false; }

        if (single_mmap) {
            cq_ring_ptr = sq_ring_ptr;
        } else {
            cq_ring_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                                 ring_fd, static_cast<off_t>(IORING_OFF_CQ_RING));
            if (cq_ring_ptr == MAP_FAILED) { cq_ring_ptr = nullptr; close(); return false; }
        }

        sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   ring_fd, static_cast<off_t>(IORING_OFF_SQES)));
        if (sqes == MAP_FAILED) { sqes = nullptr; close(); return false; }

        auto* sqb = static_cast<uint8_t*>(sq_ring_ptr);
        auto* cqb = static_cast<uint8_t*>(cq_ring_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);
        cq_head  = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);
        qd       = p.sq_entries;

        if (fixed_slab != nullptr && fixed_slab_bytes > 0u) {
            struct iovec iov{};
            iov.iov_base = fixed_slab;
            iov.iov_len  = fixed_slab_bytes;
            if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, &iov, 1u) == 0) {
                fixed_buf_registered = true;
            }
        }
        ready = true;
        return true;
#else
        (void)entries; (void)fixed_slab; (void)fixed_slab_bytes;
        return false;
#endif
    }
};

/* Submit a batch of aligned O_DIRECT reads via io_uring (with transparent ::pread fallback).
 * Writes per-request byte counts into out_res[0..n_reqs-1] (negative on error). */
static inline bool be_spark_uring_submit_gather(
    SparkUringCtx& ctx,
    const SparkUringReadReq* reqs,
    size_t n_reqs,
    uint8_t* slab_base,
    size_t slab_bytes,
    int32_t* out_res)
{
    if (n_reqs == 0u) return true;
    if (!reqs || !slab_base || !out_res) return false;
#if defined(__linux__)
    if (ctx.ready && ctx.ring_fd >= 0 && ctx.qd > 0u) {
        const uint32_t smask = *ctx.sq_mask;
        const uint32_t cmask = *ctx.cq_mask;
        size_t pos = 0u;
        while (pos < n_reqs) {
            const uint32_t batch = static_cast<uint32_t>(std::min<size_t>(n_reqs - pos, ctx.qd));
            uint32_t tail = *ctx.sq_tail;
            for (uint32_t i = 0u; i < batch; ++i) {
                const SparkUringReadReq& r = reqs[pos + i];
                if (static_cast<size_t>(r.dst_off) + r.read_len > slab_bytes) return false;
                const uint32_t idx = tail & smask;
                struct io_uring_sqe& sqe = ctx.sqes[idx];
                memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = ctx.fixed_buf_registered ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.fd        = r.fd;
                sqe.off       = r.aligned_off;
                sqe.addr      = reinterpret_cast<uint64_t>(slab_base + r.dst_off);
                sqe.len       = r.read_len;
                sqe.user_data = static_cast<uint64_t>(pos + i);
                sqe.buf_index = 0u;
                ctx.sq_array[idx] = idx;
                ++tail;
            }
            __atomic_store_n(ctx.sq_tail, tail, __ATOMIC_RELEASE);

            uint32_t reaped = 0u;
            uint32_t to_submit = batch;
            while (reaped < batch) {
                const uint32_t need = batch - reaped;
                long rc = ::syscall(__NR_io_uring_enter, ctx.ring_fd, to_submit, need,
                                    IORING_ENTER_GETEVENTS, nullptr, static_cast<size_t>(0));
                if (rc < 0) {
                    if (errno == EINTR) { to_submit = 0u; continue; }
                    return false;
                }
                to_submit = 0u;
                uint32_t chead = *ctx.cq_head;
                const uint32_t ctail = __atomic_load_n(ctx.cq_tail, __ATOMIC_ACQUIRE);
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = ctx.cqes[chead & cmask];
                    const size_t uid = static_cast<size_t>(cqe.user_data);
                    if (uid < n_reqs) out_res[uid] = cqe.res;
                    ++chead;
                    ++reaped;
                }
                __atomic_store_n(ctx.cq_head, chead, __ATOMIC_RELEASE);
            }
            pos += batch;
        }
        return true;
    }
#else
    (void)ctx;
#endif
    /* Fallback: synchronous ::pread() when io_uring is unavailable */
    for (size_t i = 0u; i < n_reqs; ++i) {
        const SparkUringReadReq& r = reqs[i];
        if (static_cast<size_t>(r.dst_off) + r.read_len > slab_bytes) return false;
        const ssize_t got = ::pread(r.fd, slab_base + r.dst_off, r.read_len, static_cast<off_t>(r.aligned_off));
        out_res[i] = (got < 0) ? -errno : static_cast<int32_t>(got);
    }
    return true;
}

static inline bool ds41_is_fast_mxfp8(const BeMatrix& w) {
    return (w.kind == MAT_MXFP8 && w.d_w != nullptr && w.d_s != nullptr && (w.K & 31u) == 0u);
}

static inline void ds41_add_mxfp8_proj(Ds41Mxfp8MultiParams& mp, const BeMatrix& w, float* y) {
    const int p = mp.n_proj++;
    mp.w[p]    = reinterpret_cast<const uint8_t*>(w.d_w);
    mp.sc[p]   = reinterpret_cast<const uint8_t*>(w.d_s);
    mp.bias[p] = w.d_bias;
    mp.y[p]    = y;
    mp.N[p]    = static_cast<int>(w.N);
    mp.row_off[p + 1] = mp.row_off[p] + static_cast<int>(w.N);
}

/* ============================================================================
 * 1. Lightweight Zero-Spill Runtime Helper Kernels
 * ============================================================================ */

static __global__ __launch_bounds__(256, 4) void k_ds41_rt_gather_grp_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src, /* [M, G, K] */
    float*               __restrict__ dst, /* [M, K] */
    uint32_t M, uint32_t G, uint32_t g, uint32_t K)
{
    DS41_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && k < K) {
        const __nv_bfloat16* sr = src + (static_cast<size_t>(m) * G + g) * K;
        dst[static_cast<size_t>(m) * K + k] = __bfloat162float(__ldg(sr + k));
    }
    DS41_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_ds41_rt_scatter_grp_f32(
    const float* __restrict__ src, /* [M, R] */
    float*       __restrict__ dst, /* [M, G, R] */
    uint32_t M, uint32_t G, uint32_t g, uint32_t R)
{
    DS41_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && r < R) {
        float* dr = dst + (static_cast<size_t>(m) * G + g) * R;
        dr[r] = src[static_cast<size_t>(m) * R + r];
    }
    DS41_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_ds41_rt_f16_to_bf16(
    const __half*  __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    DS41_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16_rn(__half2float(src[i]));
    }
    DS41_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_ds41_rt_embed_mxfp8(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const int32_t* __restrict__ ids,
    float*         __restrict__ out,
    uint32_t M, uint32_t H, float emb_scale)
{
    DS41_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && c < H) {
        const size_t tok = static_cast<size_t>(ids[m]);
        const uint32_t gpr = H >> 5u;
        const float sc = ds41_ue8m0_to_f32(__ldg(&scales[tok * gpr + (c >> 5u)]));
        const float v  = ds41_fp8_e4m3_to_f32(__ldg(&w[tok * H + c]));
        out[static_cast<size_t>(m) * H + c] = v * sc * emb_scale;
    }
    DS41_PDL_TAIL();
}

/* Resident VRAM Engram gather: [M * 24] rows of 256 BF16 each -> [M, 6144] BF16.
 * Grid: dim3(M * 24), Block: 256 (1 CTA per head slot, 1 thread per BF16 dim). */
static __global__ __launch_bounds__(256, 4) void k_ds41_rt_engram_vram_gather(
    const __nv_bfloat16* __restrict__ table, /* [total_rows, 256] */
    const int64_t*       __restrict__ rows,  /* [n_slots] */
    __nv_bfloat16*       __restrict__ out,   /* [n_slots, 256] */
    uint32_t n_slots, uint64_t total_rows)
{
    DS41_PDL_ENTRY();
    const uint32_t slot = blockIdx.x;
    const uint32_t d    = threadIdx.x;
    if (slot < n_slots && d < static_cast<uint32_t>(kEngramHeadDim)) {
        const int64_t r = rows[slot];
        __nv_bfloat16 v = __float2bfloat16_rn(0.0f);
        if (r >= 0 && static_cast<uint64_t>(r) < total_rows) {
            v = __ldg(table + static_cast<size_t>(r) * kEngramHeadDim + d);
        }
        out[static_cast<size_t>(slot) * kEngramHeadDim + d] = v;
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2. Host Utility Helpers (Naming, Loading, Engram Metadata & O_DIRECT Shards)
 * ============================================================================ */

static inline void invalidate_fp8_x_cache(be_engine* e) {
#ifdef BE_HAS_CUBLASLT
    if (e) e->fp8_pf.invalidate_x_cache();
#else
    (void)e;
#endif
}

static inline void precompute_affine_sw(be_engine* e, BeMatrix& m) {
#ifdef BE_HAS_CUBLASLT
    if (e && m.kind == MAT_JANG_AFFINE) {
        bloodengine::spark::prefill::SparkFp8PrefillEngine::precompute_affine_sw(m, e->stream);
    }
#else
    (void)e; (void)m;
#endif
}

static inline bool is_regular_file(const std::string& p, uint64_t* out_size = nullptr) {
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (out_size) *out_size = static_cast<uint64_t>(st.st_size);
    return true;
}

static inline bool is_directory(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static inline std::string trim_trailing_slash(std::string p) {
    while (p.size() > 1u && p.back() == '/') p.pop_back();
    return p;
}

static inline std::string parent_dir(const std::string& path) {
    std::string p = trim_trailing_slash(path);
    const size_t pos = p.rfind('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0u) return "/";
    return p.substr(0u, pos);
}

static inline bool load_vec_f32_any(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    float** out_d, uint32_t* out_len, uint64_t* tot_bytes,
    uint32_t start = 0u, uint32_t count = 0u)
{
    for (const auto& n : names) {
        if (ts.has(n) && load_vec_f32(ts, n, out_d, out_len, tot_bytes, start, count)) {
            return true;
        }
    }
    *out_d = nullptr;
    return false;
}

static inline bool load_vec_bf16_any(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    __nv_bfloat16** out_d, uint64_t* tot_bytes)
{
    for (const auto& n : names) {
        if (ts.has(n) && load_vec_bf16(ts, n, out_d, tot_bytes)) {
            return true;
        }
    }
    *out_d = nullptr;
    return false;
}

static inline std::string find_matrix_name(
    const TensorStore& ts, const std::vector<std::string>& names)
{
    for (const auto& n : names) {
        if (has_any_matrix(ts, n)) return n;
    }
    return {};
}

static inline bool load_matrix_any(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    uint32_t full_N, uint32_t full_K,
    uint32_t shard_mode, uint32_t tp_rank, uint32_t tp_ws,
    uint32_t weight_mode, BeMatrix& out, uint64_t& tot_bytes,
    bool allow_bias = true, uint32_t sub_r0 = 0u,
    uint32_t sub_c0 = 0u, uint32_t sub_k_loc = 0u)
{
    for (const auto& n : names) {
        if (has_any_matrix(ts, n)) {
            if (load_matrix(ts, n, full_N, full_K, shard_mode, tp_rank, tp_ws,
                            weight_mode, out, tot_bytes, allow_bias, sub_r0, {}, sub_c0, sub_k_loc)) {
                return true;
            }
        }
    }
    return false;
}

/* Load a small 2D control weight [N, K] (e.g. indexer.wk [128, 512]) into contiguous BF16 VRAM. */
static inline bool load_matrix_as_bf16(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    uint32_t N, uint32_t K,
    __nv_bfloat16** out_d, uint64_t& tot_bytes, cudaStream_t stream)
{
    *out_d = nullptr;
    BeMatrix tmp{};
    uint64_t tmp_bytes = 0;
    if (!load_matrix_any(ts, names, N, K, 0u, 0u, 1u, BE_WEIGHT_NATIVE, tmp, tmp_bytes, false)) {
        return false;
    }
    const size_t elems = static_cast<size_t>(N) * K;
    const size_t nbytes = elems * sizeof(__nv_bfloat16);
    if (tmp.kind == MAT_BF16 && tmp.d_w != nullptr) {
        *out_d = reinterpret_cast<__nv_bfloat16*>(tmp.d_w);
        tmp.d_w = nullptr; /* transfer ownership */
        tmp.free_gpu();
        tot_bytes += nbytes;
        return true;
    }

    __nv_bfloat16* d_bf = nullptr;
    if (cudaMalloc(&d_bf, nbytes) != cudaSuccess || !d_bf) {
        tmp.free_gpu();
        return false;
    }
    const unsigned grid = static_cast<unsigned>((elems + 255ULL) / 256ULL);
    bool ok = true;
    if (tmp.kind == MAT_F32) {
        k_eng_f32_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(tmp.d_w), d_bf, elems);
    } else if (tmp.kind == MAT_F16) {
        k_ds41_rt_f16_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(tmp.d_w), d_bf, elems);
    } else if (tmp.kind == MAT_MXFP8) {
        k_eng_dequant_mxfp8_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tmp.d_w),
            reinterpret_cast<const uint8_t*>(tmp.d_s),
            d_bf, N, K);
    } else if (tmp.kind == MAT_JANG_AFFINE) {
        k_eng_dequant_affine_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(tmp.d_w),
            reinterpret_cast<const __nv_bfloat16*>(tmp.d_s),
            reinterpret_cast<const __nv_bfloat16*>(tmp.d_b),
            d_bf, N, K, tmp.bits, tmp.gs, tmp.wpr);
    } else if (tmp.kind == MAT_FP4_MICRO) {
        k_eng_dequant_fp4_micro_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(tmp.d_w),
            reinterpret_cast<const uint8_t*>(tmp.d_s),
            d_bf, N, K, tmp.bits, tmp.global_mult);
    } else if (tmp.kind == MAT_BLOCK_FP8) {
        k_eng_dequant_block_fp8_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tmp.d_w),
            reinterpret_cast<const float*>(tmp.d_s),
            d_bf, N, K, tmp.bits, tmp.gs, 0u);
    } else {
        ok = false;
    }
    if (ok) cudaStreamSynchronize(stream);
    tmp.free_gpu();
    if (!ok) {
        cudaFree(d_bf);
        return false;
    }
    *out_d = d_bf;
    tot_bytes += nbytes;
    return true;
}

static inline uint32_t probe_mat_rows(
    const TensorStore& ts, const std::string& prefix, uint32_t fallback)
{
    for (const char* sfx : {".jt_packed", ".tq2_packed", ".weight", ".weight_packed", ".qweight"}) {
        if (const TensorEntry* te = ts.get(prefix + sfx)) {
            if (!te->shape.empty() && te->shape[0] > 0) {
                return static_cast<uint32_t>(te->shape[0]);
            }
        }
    }
    return fallback;
}

/* Compute (start, width) intermediate slice for TP=1/2/4.
 * For canonical I=2304, uses exact ds41_moe_inter_slice ({640,640,512,512} at {0,640,1280,1792}). */
static inline bool compute_inter_slice(
    uint32_t full_I, uint32_t rank, uint32_t ws, uint32_t& out_start, uint32_t& out_len)
{
    if (full_I == static_cast<uint32_t>(kMoeInterSize)) {
        int s = 0, w = 0;
        ds41_moe_inter_slice(static_cast<int>(rank), static_cast<int>(ws), s, w);
        if (w <= 0) return false;
        out_start = static_cast<uint32_t>(s);
        out_len   = static_cast<uint32_t>(w);
        return true;
    }
    if (ws == 1u) {
        out_start = 0u;
        out_len   = full_I;
        return true;
    }
    if ((full_I % (128u * ws)) == 0u) {
        out_len   = full_I / ws;
        out_start = rank * out_len;
        return true;
    }
    if ((full_I % 128u) == 0u) {
        const uint32_t nb  = full_I / 128u;
        const uint32_t rem = nb % ws;
        const uint32_t base_b = nb / ws;
        uint32_t b0 = 0u;
        for (uint32_t r = 0u; r < rank; ++r) b0 += base_b + ((r < rem) ? 1u : 0u);
        const uint32_t bl = base_b + ((rank < rem) ? 1u : 0u);
        out_start = b0 * 128u;
        out_len   = bl * 128u;
        return out_len > 0u;
    }
    if ((full_I % ws) == 0u) {
        out_len   = full_I / ws;
        out_start = rank * out_len;
        return true;
    }
    return false;
}

static inline bool read_int_tensor_i64(
    const TensorStore& ts, const std::string& name, std::vector<int64_t>& out)
{
    const TensorEntry* te = ts.get(name);
    if (!te) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    size_t n = 1;
    for (auto d : te->shape) n *= static_cast<size_t>(d);
    out.resize(n);
    if (te->dtype == "I64") {
        if (raw.size() < n * 8u) return false;
        memcpy(out.data(), raw.data(), n * 8u);
        return true;
    }
    if (te->dtype == "U64") {
        if (raw.size() < n * 8u) return false;
        const uint64_t* p = reinterpret_cast<const uint64_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
        return true;
    }
    if (te->dtype == "I32") {
        if (raw.size() < n * 4u) return false;
        const int32_t* p = reinterpret_cast<const int32_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
        return true;
    }
    if (te->dtype == "U32") {
        if (raw.size() < n * 4u) return false;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
        return true;
    }
    return false;
}

static inline bool validate_engram_hash_params(
    const int64_t mults[2][4],
    const int64_t primes[2][kEngramRowsPerTok],
    const int64_t offsets[2][kEngramRowsPerTok],
    const uint64_t total_rows[2])
{
    for (int l = 0; l < 2; ++l) {
        if (total_rows[l] == 0ULL) return false;
        bool any_m = false;
        for (int j = 0; j < 4; ++j) {
            if (mults[l][j] != 0) any_m = true;
        }
        if (!any_m) return false;
        for (int s = 0; s < kEngramRowsPerTok; ++s) {
            const int64_t p = primes[l][s];
            const int64_t o = offsets[l][s];
            if (p <= 1 || p > (1LL << 32) || o < 0) return false;
            if (static_cast<uint64_t>(o) + static_cast<uint64_t>(p) > total_rows[l]) return false;
        }
    }
    return true;
}

static inline bool parse_engram_meta_from_safetensors(
    const TensorStore& aux_ts,
    uint32_t vocab_size,
    const uint64_t total_rows[2],
    std::vector<int32_t>& out_token_map,
    int64_t& out_pad_id,
    int64_t out_mults[2][4],
    int64_t out_primes[2][kEngramRowsPerTok],
    int64_t out_offsets[2][kEngramRowsPerTok])
{
    out_token_map.clear();
    out_pad_id = kEngramPadTokenId;
    memset(out_mults, 0, sizeof(int64_t) * 8u);
    memset(out_primes, 0, sizeof(int64_t) * 2u * kEngramRowsPerTok);
    memset(out_offsets, 0, sizeof(int64_t) * 2u * kEngramRowsPerTok);

    /* Optional token compression LUT */
    for (const char* k : {"token_map", "compressed_vocab", "vocab_map", "engram_token_map", "engram.token_map", "id_map"}) {
        std::vector<int64_t> tmp;
        if (read_int_tensor_i64(aux_ts, k, tmp) && tmp.size() == static_cast<size_t>(vocab_size)) {
            out_token_map.resize(vocab_size);
            for (uint32_t i = 0; i < vocab_size; ++i) out_token_map[i] = static_cast<int32_t>(tmp[i]);
            break;
        }
    }
    {
        std::vector<int64_t> pv;
        if (read_int_tensor_i64(aux_ts, "pad_id", pv) && !pv.empty()) out_pad_id = pv[0];
    }

    /* Multipliers: [2, 4], [4], or per-layer */
    bool got_m = false;
    for (const char* k : {"multipliers", "engram.multipliers", "hash_multipliers"}) {
        std::vector<int64_t> mv;
        if (read_int_tensor_i64(aux_ts, k, mv)) {
            if (mv.size() == 8u) {
                memcpy(out_mults[0], mv.data(), 4 * sizeof(int64_t));
                memcpy(out_mults[1], mv.data() + 4, 4 * sizeof(int64_t));
                got_m = true;
                break;
            } else if (mv.size() == 4u) {
                memcpy(out_mults[0], mv.data(), 4 * sizeof(int64_t));
                memcpy(out_mults[1], mv.data(), 4 * sizeof(int64_t));
                got_m = true;
                break;
            }
        }
    }
    if (!got_m) {
        int found = 0;
        for (int l = 0; l < 2; ++l) {
            const std::string lid = std::to_string(kEngramLayers[l]);
            for (const std::string& k : {
                    "layers." + lid + ".engram.multipliers",
                    "engram.L" + lid + ".multipliers",
                    "l" + lid + "_multipliers",
                    "multipliers_" + lid}) {
                std::vector<int64_t> mv;
                if (read_int_tensor_i64(aux_ts, k, mv) && mv.size() == 4u) {
                    memcpy(out_mults[l], mv.data(), 4 * sizeof(int64_t));
                    ++found;
                    break;
                }
            }
        }
        got_m = (found == 2);
    }

    /* Primes: [2, 24] / [2, 3, 8] or per-layer [24] */
    bool got_p = false;
    for (const char* k : {"primes", "engram.primes", "hash_primes"}) {
        std::vector<int64_t> pv;
        if (read_int_tensor_i64(aux_ts, k, pv) && pv.size() == static_cast<size_t>(2 * kEngramRowsPerTok)) {
            memcpy(out_primes[0], pv.data(), kEngramRowsPerTok * sizeof(int64_t));
            memcpy(out_primes[1], pv.data() + kEngramRowsPerTok, kEngramRowsPerTok * sizeof(int64_t));
            got_p = true;
            break;
        }
    }
    if (!got_p) {
        int found = 0;
        for (int l = 0; l < 2; ++l) {
            const std::string lid = std::to_string(kEngramLayers[l]);
            for (const std::string& k : {
                    "layers." + lid + ".engram.primes",
                    "engram.L" + lid + ".primes",
                    "l" + lid + "_primes",
                    "primes_" + lid}) {
                std::vector<int64_t> pv;
                if (read_int_tensor_i64(aux_ts, k, pv) && pv.size() == static_cast<size_t>(kEngramRowsPerTok)) {
                    memcpy(out_primes[l], pv.data(), kEngramRowsPerTok * sizeof(int64_t));
                    ++found;
                    break;
                }
            }
        }
        got_p = (found == 2);
    }
    if (!got_m || !got_p) return false;

    /* Offsets: optional explicit tensor, otherwise exact prefix sum of primes */
    bool got_o = false;
    for (const char* k : {"offsets", "engram.offsets", "hash_offsets"}) {
        std::vector<int64_t> ov;
        if (read_int_tensor_i64(aux_ts, k, ov) && ov.size() == static_cast<size_t>(2 * kEngramRowsPerTok)) {
            memcpy(out_offsets[0], ov.data(), kEngramRowsPerTok * sizeof(int64_t));
            memcpy(out_offsets[1], ov.data() + kEngramRowsPerTok, kEngramRowsPerTok * sizeof(int64_t));
            got_o = true;
            break;
        }
    }
    if (!got_o) {
        int found = 0;
        for (int l = 0; l < 2; ++l) {
            const std::string lid = std::to_string(kEngramLayers[l]);
            for (const std::string& k : {
                    "layers." + lid + ".engram.offsets",
                    "engram.L" + lid + ".offsets",
                    "l" + lid + "_offsets",
                    "offsets_" + lid}) {
                std::vector<int64_t> ov;
                if (read_int_tensor_i64(aux_ts, k, ov) && ov.size() == static_cast<size_t>(kEngramRowsPerTok)) {
                    memcpy(out_offsets[l], ov.data(), kEngramRowsPerTok * sizeof(int64_t));
                    ++found;
                    break;
                }
            }
        }
        got_o = (found == 2);
    }
    if (!got_o) {
        for (int l = 0; l < 2; ++l) {
            int64_t acc = 0;
            for (int s = 0; s < kEngramRowsPerTok; ++s) {
                out_offsets[l][s] = acc;
                acc += out_primes[l][s];
            }
        }
    }

    return validate_engram_hash_params(out_mults, out_primes, out_offsets, total_rows);
}

static inline bool parse_engram_hash_meta_bin(
    const std::string& path,
    uint32_t vocab_size,
    const uint64_t total_rows[2],
    std::vector<int32_t>& out_token_map,
    int64_t& out_pad_id,
    int64_t out_mults[2][4],
    int64_t out_primes[2][kEngramRowsPerTok],
    int64_t out_offsets[2][kEngramRowsPerTok])
{
    uint64_t fsz = 0;
    if (!is_regular_file(path, &fsz) || fsz < 64ULL || fsz > (64ULL << 20)) return false;
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    const size_t rd = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (rd != buf.size()) return false;

    /* Exact DS41EGH1 binary format (517,632 B on DS4.1-1214):
     *   [0..8):      magic "DS41EGH1"
     *   [8..32):     u32[6] {ver, vocab, comp_vocab, pad_id, layer0, layer1}
     *   [32..96):    i64[2][4] multipliers
     *   [96..288):   u32[2][24] primes
     *   [288..480):  u32[2][24] offsets
     *   [480..480+vocab*4): i32[vocab] token_map (+ optional trailing 32B SHA-256) */
    if (buf.size() >= 480u + static_cast<size_t>(vocab_size) * sizeof(int32_t) &&
        memcmp(buf.data(), "DS41EGH1", 8u) == 0)
    {
        uint32_t hdr[6]{};
        memcpy(hdr, buf.data() + 8u, sizeof(hdr));
        const uint32_t file_vocab = hdr[1];
        const int64_t  pad_val    = static_cast<int64_t>(hdr[3]);
        if (file_vocab == vocab_size) {
            int64_t  m[2][4]{};
            uint32_t p32[2][kEngramRowsPerTok]{};
            uint32_t o32[2][kEngramRowsPerTok]{};
            int64_t  p[2][kEngramRowsPerTok]{};
            int64_t  o[2][kEngramRowsPerTok]{};
            memcpy(m,   buf.data() + 32u,  sizeof(m));
            memcpy(p32, buf.data() + 96u,  sizeof(p32));
            memcpy(o32, buf.data() + 288u, sizeof(o32));
            for (int l = 0; l < 2; ++l) {
                for (int s = 0; s < kEngramRowsPerTok; ++s) {
                    p[l][s] = static_cast<int64_t>(p32[l][s]);
                    o[l][s] = static_cast<int64_t>(o32[l][s]);
                }
            }
            if (validate_engram_hash_params(m, p, o, total_rows)) {
                std::vector<int32_t> tmap(vocab_size);
                memcpy(tmap.data(), buf.data() + 480u, static_cast<size_t>(vocab_size) * sizeof(int32_t));
                out_token_map = std::move(tmap);
                out_pad_id    = pad_val;
                memcpy(out_mults,   m, sizeof(m));
                memcpy(out_primes,  p, sizeof(p));
                memcpy(out_offsets, o, sizeof(o));
                return true;
            }
        }
    }

    auto try_extract = [&](size_t off, bool has_offsets, bool map_first,
                           bool has_layer_ids, int64_t pad_val) -> bool {
        const size_t map_bytes   = static_cast<size_t>(vocab_size) * sizeof(int32_t);
        const size_t per_l_bytes = (has_layer_ids ? 8u : 0u) +
                                   (4u + kEngramRowsPerTok + (has_offsets ? kEngramRowsPerTok : 0u)) * sizeof(int64_t);
        const size_t need = off + map_bytes + 2u * per_l_bytes;
        if (need != buf.size()) return false;

        std::vector<int32_t> tmap(vocab_size);
        int64_t m[2][4]{};
        int64_t p[2][kEngramRowsPerTok]{};
        int64_t o[2][kEngramRowsPerTok]{};

        size_t cur = off;
        if (map_first) {
            memcpy(tmap.data(), buf.data() + cur, map_bytes);
            cur += map_bytes;
        }
        for (int l = 0; l < 2; ++l) {
            if (has_layer_ids) cur += 8u;
            memcpy(m[l], buf.data() + cur, 4u * sizeof(int64_t));
            cur += 4u * sizeof(int64_t);
            memcpy(p[l], buf.data() + cur, kEngramRowsPerTok * sizeof(int64_t));
            cur += kEngramRowsPerTok * sizeof(int64_t);
            if (has_offsets) {
                memcpy(o[l], buf.data() + cur, kEngramRowsPerTok * sizeof(int64_t));
                cur += kEngramRowsPerTok * sizeof(int64_t);
            } else {
                int64_t acc = 0;
                for (int s = 0; s < kEngramRowsPerTok; ++s) { o[l][s] = acc; acc += p[l][s]; }
            }
        }
        if (!map_first) {
            memcpy(tmap.data(), buf.data() + cur, map_bytes);
            cur += map_bytes;
        }
        /* Sanity-check token map range */
        for (uint32_t i = 0; i < vocab_size; ++i) {
            if (tmap[i] < -1 || static_cast<uint32_t>(tmap[i]) >= vocab_size * 2u) return false;
        }
        if (!validate_engram_hash_params(m, p, o, total_rows)) return false;

        out_token_map = std::move(tmap);
        out_pad_id    = pad_val;
        memcpy(out_mults,   m, sizeof(m));
        memcpy(out_primes,  p, sizeof(p));
        memcpy(out_offsets, o, sizeof(o));
        return true;
    };

    /* Probe standard header sizes (0, 8, 16, 24, 32, 40, 48, 64 bytes) with exact total size + strict validation */
    static constexpr size_t kHdrCandidates[] = {0u, 8u, 16u, 20u, 24u, 28u, 32u, 40u, 48u, 64u};
    for (size_t hdr : kHdrCandidates) {
        if (hdr > buf.size()) continue;
        int64_t pad_val = kEngramPadTokenId;
        if (hdr >= 16u) {
            uint32_t h32[4]{};
            memcpy(h32, buf.data(), 16u);
            /* Detect (magic/ver, vocab_size, pad_id) or (vocab_size, pad_id, ...) */
            if (h32[0] == vocab_size && h32[1] < vocab_size) pad_val = static_cast<int64_t>(h32[1]);
            else if (h32[1] == vocab_size && h32[2] < vocab_size) pad_val = static_cast<int64_t>(h32[2]);
            else if (h32[2] == vocab_size && h32[3] < vocab_size) pad_val = static_cast<int64_t>(h32[3]);
        }
        for (int ho = 1; ho >= 0; --ho) {
            for (int mf = 1; mf >= 0; --mf) {
                for (int hl = 0; hl <= 1; ++hl) {
                    if (try_extract(hdr, ho != 0, mf != 0, hl != 0, pad_val)) return true;
                }
            }
        }
    }
    return false;
}

static inline int open_engram_shard_fd(const std::string& path, bool use_dio, bool& out_dio) {
    out_dio = false;
    int fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    if (use_dio) {
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) { out_dio = true; return fd; }
    }
    fd = ::open(path.c_str(), O_RDONLY);
    return fd;
#else
    (void)use_dio;
    fd = ::open(path.c_str(), O_RDONLY);
#ifdef F_NOCACHE
    if (fd >= 0) (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    if (fd >= 0) (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    return fd;
#endif
}

} // namespace bloodengine::spark::ds41_rt

/* ============================================================================
 * 3. Ds41Runtime (Global Scope — matches forward-declaration in spark_engine.cu)
 * ============================================================================ */

struct Ds41Runtime {
    struct KvPool {
        int      source_layer = 0;
        int      ratio        = 0;
        uint32_t cap          = 0;
        uint32_t comp_len     = 0;
        uint32_t has_carry    = 0;

        /* Compressor & Indexer Key weights (replicated) */
        __nv_bfloat16* d_comp_norm_bf16  = nullptr; /* [512] */
        BeMatrix       comp_wkv{};                  /* [512, D] */
        BeMatrix       comp_wgate{};                /* [512, D] (ratio==2 only) */
        __nv_bfloat16* d_idx_wk_bf16     = nullptr; /* [128, 512] */
        __nv_bfloat16* d_idx_k_norm_bf16 = nullptr; /* [128] */

        /* Compressed KV & Indexer Key pools (either BF16 or compact FP4) */
        __nv_bfloat16* d_kv_bf16 = nullptr; /* [cap, 512] */
        uint8_t*       d_kv_fp4  = nullptr; /* [cap, 288] */
        __nv_bfloat16* d_ik_bf16 = nullptr; /* [cap, 128] */
        uint8_t*       d_ik_fp4  = nullptr; /* [cap, 68] */

        /* Ratio=2 odd-token carry buffer */
        float*   d_carry_ckv   = nullptr; /* [512] */
        float*   d_carry_cgate = nullptr; /* [512] */
        int32_t* d_carry_pos   = nullptr; /* [1] */
    };

    struct Layer {
        int  kv_src     = -1;
        int  ratio      = 0;
        bool is_kv_src  = false;
        bool is_idx_src = false;
        bool uses_yarn  = false;

        /* 4-Stream mHC Hyper-Connections & Norms */
        __nv_bfloat16* d_attn_norm_bf16 = nullptr; /* [D] */
        __nv_bfloat16* d_ffn_norm_bf16  = nullptr; /* [D] */
        float*         d_hc_attn_fn     = nullptr; /* [24, 4*D] */
        float*         d_hc_attn_scale  = nullptr; /* [3] */
        float*         d_hc_attn_base   = nullptr; /* [24] */
        float*         d_hc_ffn_fn      = nullptr; /* [24, 4*D] */
        float*         d_hc_ffn_scale   = nullptr; /* [3] */
        float*         d_hc_ffn_base    = nullptr; /* [24] */

        /* Single-Latent K=V MLA + SWA-128 + Grouped wo_a/wo_b */
        BeMatrix              wq_a{};                  /* [q_lora, D] replicated */
        BeMatrix              wq_b{};                  /* [H_loc * 512, q_lora] row-sharded */
        BeMatrix              wkv{};                   /* [512, D] replicated */
        BeMatrix              wo_a{};                  /* [G_loc * o_lora, 4096] row-sharded (BF16/MXFP8) */
        std::vector<BeMatrix> wo_a_grp{};              /* fallback per-group if wo_a is non-BF16/MXFP8 */
        BeMatrix              wo_b{};                  /* [D, G_loc * o_lora] col-sharded */
        float*                d_q_norm    = nullptr;   /* [q_lora] */
        float*                d_kv_norm   = nullptr;   /* [512] */
        float*                d_attn_sink = nullptr;   /* [H_loc] */
        __nv_bfloat16*        d_swa_ring  = nullptr;   /* [128, 512] BF16 */

        /* CSA2 / DSA Sparse Indexer (L in {2,8,14,20,24,28,32,36}) */
        BeMatrix idx_wq_b{};         /* [32 * 128, q_lora] replicated */
        BeMatrix idx_weights_proj{}; /* [32, D] replicated */

        /* 384E Top-6 MoE + Shared Experts (Asymmetric H128 TP=4 Sharding) */
        BeMatrix  moe_router{};                /* [E, D] replicated, allow_bias=false */
        float*    d_router_bias    = nullptr;  /* [E] F32 text selection bias */
        float*    d_router_bias_vl = nullptr;  /* [E] F32 optional VL bias */
        Moe3DProj exp_gate{};
        Moe3DProj exp_up{};
        Moe3DProj exp_down{};
        bool      shared_gu_alloc   = false;
        bool      has_shared_expert = false;
        uint32_t  sh_i_len          = 0;
        BeMatrix  shared_gate{};               /* [sh_i_len, D] */
        BeMatrix  shared_up{};                 /* [sh_i_len, D] */
        BeMatrix  shared_down{};               /* [D, sh_i_len] */
    };

    enum EngramFormat : int {
        ENGRAM_FMT_NONE            = 0,
        ENGRAM_FMT_PACKED4K_SHARD  = 1, /* cyberseek-1214-pack-tp4: engram_L{1,14}_rank{r}.bin (264B rows, 15/4K page) */
        ENGRAM_FMT_SAFETENSORS_FP8 = 2, /* JANGHT1.4/3.0 engram/: model-0004{7,8}-of-00048.safetensors (FP8+UE8M0) */
        ENGRAM_FMT_RAW_BF16        = 3  /* legacy raw 512B BF16 engram_L{1,14}.bin */
    };

    struct EngramPackedShard {
        int      fd         = -1;
        bool     direct_io  = false;
        uint64_t start_row  = 0;
        uint64_t end_row    = 0;
        uint64_t file_bytes = 0;
    };

    struct EngramLayer {
        int            layer_id   = 0;
        EngramFormat   fmt        = ENGRAM_FMT_NONE;
        int64_t        mults[4]{};
        int64_t        primes[bloodengine::spark::ds41::kEngramRowsPerTok]{};
        int64_t        offsets[bloodengine::spark::ds41::kEngramRowsPerTok]{};
        __nv_bfloat16* d_k_w_bf16 = nullptr; /* [4, D] */
        __nv_bfloat16* d_q_w_bf16 = nullptr; /* [4, D] */
        BeMatrix       wkv{};                /* [25600, 6144] */
        /* Format 1 (PACKED4K_SHARD): */
        std::vector<EngramPackedShard> packed_shards{};
        uint32_t       page_bytes    = 4096u;
        uint32_t       row_bytes     = 264u;
        uint32_t       rows_per_page = 15u;
        bool           need_allreduce = false;
        /* Format 2 (SAFETENSORS_FP8): */
        int            w_fd       = -1;
        int            s_fd       = -1;
        bool           w_dio      = false;
        bool           s_dio      = false;
        uint64_t       w_data_off = 0;
        uint64_t       s_data_off = 0;
        /* Format 3 (RAW_BF16) & common metadata: */
        int            fd         = -1;
        bool           direct_io  = false;
        uint64_t       file_bytes = 0;
        uint64_t       total_rows = 0;
        __nv_bfloat16* d_table_vram = nullptr; /* optional resident VRAM table (raw BF16) */
    };

    /* Geometry & Runtime Flags */
    uint32_t num_layers   = bloodengine::spark::ds41::kNumLayers;
    uint32_t hidden_size  = bloodengine::spark::ds41::kHiddenSize;
    uint32_t vocab_size   = bloodengine::spark::ds41::kVocabSize;
    uint32_t num_heads    = bloodengine::spark::ds41::kNumHeads;
    uint32_t head_dim     = bloodengine::spark::ds41::kHeadDim;
    uint32_t q_lora       = bloodengine::spark::ds41::kQLoraRank;
    uint32_t o_lora       = bloodengine::spark::ds41::kOLoraRank;
    uint32_t o_groups     = bloodengine::spark::ds41::kOGroups;
    uint32_t o_group_in   = bloodengine::spark::ds41::kOGroupInDim;
    uint32_t num_experts  = bloodengine::spark::ds41::kNumRoutedExperts;
    uint32_t top_k        = bloodengine::spark::ds41::kMoeTopK;
    uint32_t moe_inter    = bloodengine::spark::ds41::kMoeInterSize;
    uint32_t tp_rank      = 0;
    uint32_t tp_ws        = 1;
    uint32_t h_loc        = bloodengine::spark::ds41::kNumHeads;
    uint32_t g_loc        = bloodengine::spark::ds41::kOGroups;
    uint32_t moe_i_start  = 0;
    uint32_t moe_i_len    = bloodengine::spark::ds41::kMoeInterSize;
    bool     ep_mode      = false; /* optional BE_DS41_EP=1 (96E/rank on TP=4) */
    uint32_t ep_start     = 0;
    uint32_t ep_end       = bloodengine::spark::ds41::kNumRoutedExperts;
    uint32_t max_sh_i_len = 0;
    uint32_t max_seq_len  = 2048;
    float    rms_eps      = bloodengine::spark::ds41::kRmsEps;
    float    routed_scale = bloodengine::spark::ds41::kRoutedScale;
    bool     use_bf16_kv  = false;
    bool     loaded       = false;

    /* Global Model Tables (note: e->embed_tokens, e->lm_head, e->d_final_norm are owned by be_engine) */
    __nv_bfloat16* d_final_norm_bf16 = nullptr;
    float*         d_std_inv_freq    = nullptr; /* [32] */
    float*         d_yarn_inv_freq   = nullptr; /* [32] */

    /* 4 Shared KV Compressor Pools & 40 Layers */
    KvPool             kv_pools[bloodengine::spark::ds41::kNumKvSources]{};
    std::vector<Layer> layers{};

    /* Engram Conditional Memory (L=1, 14) */
    bool                 engram_active    = false;
    bool                 engram_vram_mode = false;
    std::vector<int32_t> engram_token_map{};
    int64_t              engram_pad_id    = bloodengine::spark::ds41::kEngramPadTokenId;
    int32_t              engram_hist_prev3[3]{
        bloodengine::spark::ds41::kEngramPadTokenId,
        bloodengine::spark::ds41::kEngramPadTokenId,
        bloodengine::spark::ds41::kEngramPadTokenId
    };
    uint8_t*    engram_io_slab       = nullptr;
    size_t      engram_io_slab_bytes = 0;
    bloodengine::spark::ds41_rt::SparkUringCtx engram_uring{};
    EngramLayer engram_layers[bloodengine::spark::ds41::kNumEngramLayers]{};

    /* Persistent 3D MoE Scratch */
    Moe3DScratch moe_sc{};
    size_t moe_cap_rg = 0, moe_cap_ru = 0, moe_cap_act = 0;
    size_t moe_cap_ar = 0, moe_cap_ut = 0, moe_cap_ids = 0;

    /* Lazily Grown Activation Scratch (allocated for M_pad = (M+15)&~15 rows) */
    uint32_t       scratch_m_cap   = 0;
    __nv_bfloat16* d_h4            = nullptr; /* [M_cap, 4, D] */
    float*         d_pre_a         = nullptr; /* [M_cap, 4] */
    float*         d_pre_b         = nullptr; /* [M_cap, 4] */
    float*         d_post          = nullptr; /* [M_cap, 4] */
    float*         d_comb          = nullptr; /* [M_cap, 16] */
    float*         d_mhc_part_dot  = nullptr; /* [4, 24, 4] fixed for M<=4 Split-K */
    float*         d_mhc_part_sq   = nullptr; /* [4, 4]     fixed for M<=4 Split-K */
    __nv_bfloat16* d_x_norm_bf16   = nullptr; /* [M_cap, D] */
    float*         d_x_norm_f32    = nullptr; /* [M_cap, D] */
    float*         d_branch_f32    = nullptr; /* [M_cap, D] */
    __nv_bfloat16* d_branch_bf16   = nullptr; /* [M_cap, D] */
    float*         d_tmp_d_f32     = nullptr; /* [M_cap, D] */
    float*         d_q_lora_f32    = nullptr; /* [M_cap, q_lora] */
    float*         d_q_f32         = nullptr; /* [M_cap, H_loc * 512] */
    __nv_bfloat16* d_q_bf16        = nullptr; /* [M_cap, H_loc * 512] */
    float*         d_kv_f32        = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_kv_bf16       = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_ckv_bf16      = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_cgate_bf16    = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_iq_bf16       = nullptr; /* [M_cap, 32 * 128] */
    float*         d_iw_f32        = nullptr; /* [M_cap, 32] */
    __nv_bfloat16* d_iw_bf16       = nullptr; /* [M_cap, 32] */
    int32_t*       d_topk_idx      = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_attn_out_bf16 = nullptr; /* [M_cap, H_loc * 512] */
    __nv_bfloat16* d_o_mid_bf16    = nullptr; /* [M_cap, G_loc * o_lora] */
    float*         d_o_mid_f32     = nullptr; /* [M_cap, G_loc * o_lora] */
    float*         d_sh_gate_f32   = nullptr; /* [M_cap, max_sh_i_len] */
    float*         d_sh_up_f32     = nullptr; /* [M_cap, max_sh_i_len] */
    float*         d_sh_act_f32    = nullptr; /* [M_cap, max_sh_i_len] */

    /* Lazy-only scratch (allocated only if triggered at runtime) */
    uint32_t l20_cand_m_cap    = 0;
    int32_t* d_l20_cand_blocks = nullptr; /* [M_cap, 2048] */
    int32_t* d_l20_cand_counts = nullptr; /* [M_cap] */

    uint32_t wo_a_grp_m_cap   = 0;
    float*   d_wo_a_grp_x_f32 = nullptr; /* [M_cap, o_group_in] */
    float*   d_wo_a_grp_y_f32 = nullptr; /* [M_cap, o_lora] */

    uint32_t       eng_m_cap     = 0;
    int64_t*       d_eng_rows    = nullptr; /* [M_cap, 24] */
    __nv_bfloat16* d_eng_in_bf16 = nullptr; /* [M_cap, 6144] */
    float*         d_eng_in_f32  = nullptr; /* [M_cap, 6144] */
    float*         d_eng_kv_f32  = nullptr; /* [M_cap, 25600] */
    __nv_bfloat16* d_eng_kv_bf16 = nullptr; /* [M_cap, 25600] */

    uint32_t is_img_m_cap = 0;
    uint8_t* d_is_img     = nullptr; /* [M_cap] */

    uint32_t splitk_m_cap = 0;
    float*   d_split_o    = nullptr; /* [M_cap, H_loc, n_splits, 512] */
    float*   d_split_m    = nullptr; /* [M_cap, H_loc, n_splits] */
    float*   d_split_l    = nullptr; /* [M_cap, H_loc, n_splits] */

    /* Reusable host staging vectors (zero hot-path realloc) */
    std::vector<int32_t>  h_tok_stage{};
    std::vector<uint8_t>  h_is_img_stage{};
    std::vector<int64_t>  h_eng_rows_stage{};
    std::vector<uint16_t> h_eng_bf16_stage{};
    std::vector<uint8_t>  h_eng_packed_stage{};
    std::vector<uint8_t>  h_eng_slot_valid{};

    Ds41Runtime() = default;
    ~Ds41Runtime() { free_gpu(); }
    Ds41Runtime(const Ds41Runtime&) = delete;
    Ds41Runtime& operator=(const Ds41Runtime&) = delete;

    bool has_native_spec() const { return false; }

    /* ========================================================================
     * Scratch Management
     * ======================================================================== */
    bool ensure_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= scratch_m_cap && d_h4 != nullptr) return true;

        free_runtime_scratch();
        const size_t D = hidden_size;
        auto alloc = [](auto** p, size_t nbytes) -> bool {
            if (nbytes == 0u) { *p = nullptr; return true; }
            return cudaMalloc(p, nbytes) == cudaSuccess && (*p != nullptr);
        };
        bool ok =
            alloc(&d_h4,            static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kHcMult * D * sizeof(__nv_bfloat16)) &&
            alloc(&d_pre_a,         static_cast<size_t>(m_pad) * 4u * sizeof(float)) &&
            alloc(&d_pre_b,         static_cast<size_t>(m_pad) * 4u * sizeof(float)) &&
            alloc(&d_post,          static_cast<size_t>(m_pad) * 4u * sizeof(float)) &&
            alloc(&d_comb,          static_cast<size_t>(m_pad) * 16u * sizeof(float)) &&
            alloc(&d_mhc_part_dot,  4ULL * 24ULL * 4ULL * sizeof(float)) &&
            alloc(&d_mhc_part_sq,   4ULL * 4ULL * sizeof(float)) &&
            alloc(&d_x_norm_bf16,   static_cast<size_t>(m_pad) * D * sizeof(__nv_bfloat16)) &&
            alloc(&d_x_norm_f32,    static_cast<size_t>(m_pad) * D * sizeof(float)) &&
            alloc(&d_branch_f32,    static_cast<size_t>(m_pad) * D * sizeof(float)) &&
            alloc(&d_branch_bf16,   static_cast<size_t>(m_pad) * D * sizeof(__nv_bfloat16)) &&
            alloc(&d_tmp_d_f32,     static_cast<size_t>(m_pad) * D * sizeof(float)) &&
            alloc(&d_q_lora_f32,    static_cast<size_t>(m_pad) * q_lora * sizeof(float)) &&
            alloc(&d_q_f32,         static_cast<size_t>(m_pad) * std::max<size_t>(static_cast<size_t>(h_loc) * head_dim, static_cast<size_t>(bloodengine::spark::ds41::kIndexHeads) * bloodengine::spark::ds41::kIndexHeadDim) * sizeof(float)) &&
            alloc(&d_q_bf16,        static_cast<size_t>(m_pad) * h_loc * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_kv_f32,        static_cast<size_t>(m_pad) * head_dim * sizeof(float)) &&
            alloc(&d_kv_bf16,       static_cast<size_t>(m_pad) * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_ckv_bf16,      static_cast<size_t>(m_pad) * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_cgate_bf16,    static_cast<size_t>(m_pad) * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_iq_bf16,       static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kIndexHeads * bloodengine::spark::ds41::kIndexHeadDim * sizeof(__nv_bfloat16)) &&
            alloc(&d_iw_f32,        static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kIndexHeads * sizeof(float)) &&
            alloc(&d_iw_bf16,       static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kIndexHeads * sizeof(__nv_bfloat16)) &&
            alloc(&d_topk_idx,      static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kIndexTopK * sizeof(int32_t)) &&
            alloc(&d_attn_out_bf16, static_cast<size_t>(m_pad) * h_loc * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_o_mid_bf16,    static_cast<size_t>(m_pad) * g_loc * o_lora * sizeof(__nv_bfloat16)) &&
            alloc(&d_o_mid_f32,     static_cast<size_t>(m_pad) * g_loc * o_lora * sizeof(float));

        if (ok && max_sh_i_len > 0u) {
            const size_t sh_bytes = static_cast<size_t>(m_pad) * max_sh_i_len * sizeof(float);
            ok = alloc(&d_sh_gate_f32, sh_bytes) &&
                 alloc(&d_sh_up_f32,   sh_bytes) &&
                 alloc(&d_sh_act_f32,  sh_bytes);
        }
        if (!ok) {
            free_runtime_scratch();
            return false;
        }
        scratch_m_cap = m_pad;
        return true;
    }

    bool ensure_l20_cand_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= l20_cand_m_cap && d_l20_cand_blocks != nullptr) return true;
        if (d_l20_cand_blocks) { cudaFree(d_l20_cand_blocks); d_l20_cand_blocks = nullptr; }
        if (d_l20_cand_counts) { cudaFree(d_l20_cand_counts); d_l20_cand_counts = nullptr; }
        l20_cand_m_cap = 0;
        if (cudaMalloc(&d_l20_cand_blocks, static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kCandidateTopKBlocks * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_l20_cand_counts, static_cast<size_t>(m_pad) * sizeof(int32_t)) != cudaSuccess) {
            if (d_l20_cand_blocks) { cudaFree(d_l20_cand_blocks); d_l20_cand_blocks = nullptr; }
            if (d_l20_cand_counts) { cudaFree(d_l20_cand_counts); d_l20_cand_counts = nullptr; }
            return false;
        }
        l20_cand_m_cap = m_pad;
        return true;
    }

    bool ensure_wo_a_grp_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= wo_a_grp_m_cap && d_wo_a_grp_x_f32 != nullptr) return true;
        if (d_wo_a_grp_x_f32) { cudaFree(d_wo_a_grp_x_f32); d_wo_a_grp_x_f32 = nullptr; }
        if (d_wo_a_grp_y_f32) { cudaFree(d_wo_a_grp_y_f32); d_wo_a_grp_y_f32 = nullptr; }
        wo_a_grp_m_cap = 0;
        if (cudaMalloc(&d_wo_a_grp_x_f32, static_cast<size_t>(m_pad) * o_group_in * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_wo_a_grp_y_f32, static_cast<size_t>(m_pad) * o_lora * sizeof(float)) != cudaSuccess) {
            if (d_wo_a_grp_x_f32) { cudaFree(d_wo_a_grp_x_f32); d_wo_a_grp_x_f32 = nullptr; }
            if (d_wo_a_grp_y_f32) { cudaFree(d_wo_a_grp_y_f32); d_wo_a_grp_y_f32 = nullptr; }
            return false;
        }
        wo_a_grp_m_cap = m_pad;
        return true;
    }

    bool ensure_engram_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= eng_m_cap && d_eng_in_bf16 != nullptr) return true;
        if (d_eng_rows)    { cudaFree(d_eng_rows);    d_eng_rows    = nullptr; }
        if (d_eng_in_bf16) { cudaFree(d_eng_in_bf16); d_eng_in_bf16 = nullptr; }
        if (d_eng_in_f32)  { cudaFree(d_eng_in_f32);  d_eng_in_f32  = nullptr; }
        if (d_eng_kv_f32)  { cudaFree(d_eng_kv_f32);  d_eng_kv_f32  = nullptr; }
        if (d_eng_kv_bf16) { cudaFree(d_eng_kv_bf16); d_eng_kv_bf16 = nullptr; }
        eng_m_cap = 0;
        const size_t kv_out = static_cast<size_t>(5u) * hidden_size;
        if (cudaMalloc(&d_eng_rows,    static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramRowsPerTok * sizeof(int64_t)) != cudaSuccess ||
            cudaMalloc(&d_eng_in_bf16, static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramInDim * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_eng_in_f32,  static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramInDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_eng_kv_f32,  static_cast<size_t>(m_pad) * kv_out * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_eng_kv_bf16, static_cast<size_t>(m_pad) * kv_out * sizeof(__nv_bfloat16)) != cudaSuccess) {
            if (d_eng_rows)    { cudaFree(d_eng_rows);    d_eng_rows    = nullptr; }
            if (d_eng_in_bf16) { cudaFree(d_eng_in_bf16); d_eng_in_bf16 = nullptr; }
            if (d_eng_in_f32)  { cudaFree(d_eng_in_f32);  d_eng_in_f32  = nullptr; }
            if (d_eng_kv_f32)  { cudaFree(d_eng_kv_f32);  d_eng_kv_f32  = nullptr; }
            if (d_eng_kv_bf16) { cudaFree(d_eng_kv_bf16); d_eng_kv_bf16 = nullptr; }
            return false;
        }
        eng_m_cap = m_pad;
        return true;
    }

    bool ensure_is_img_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= is_img_m_cap && d_is_img != nullptr) return true;
        if (d_is_img) { cudaFree(d_is_img); d_is_img = nullptr; }
        is_img_m_cap = 0;
        if (cudaMalloc(&d_is_img, m_pad * sizeof(uint8_t)) != cudaSuccess) return false;
        is_img_m_cap = m_pad;
        return true;
    }

    bool ensure_splitk_scratch(uint32_t M) {
        using namespace bloodengine::spark::ds41;
        const uint32_t m_pad = std::max<uint32_t>(M, 8u);
        if (m_pad <= splitk_m_cap && d_split_o != nullptr) return true;
        if (d_split_o) { cudaFree(d_split_o); d_split_o = nullptr; }
        if (d_split_m) { cudaFree(d_split_m); d_split_m = nullptr; }
        if (d_split_l) { cudaFree(d_split_l); d_split_l = nullptr; }
        splitk_m_cap = 0;
        int swa_sp = 4, comp_sp = 16;
        ds41_splitk_counts(static_cast<int>(h_loc), swa_sp, comp_sp);
        const size_t n_sp = static_cast<size_t>(swa_sp + comp_sp);
        const size_t mh_sp = static_cast<size_t>(m_pad) * h_loc * n_sp;
        if (cudaMalloc(&d_split_o, mh_sp * kHeadDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_split_m, mh_sp * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_split_l, mh_sp * sizeof(float)) != cudaSuccess) {
            if (d_split_o) { cudaFree(d_split_o); d_split_o = nullptr; }
            if (d_split_m) { cudaFree(d_split_m); d_split_m = nullptr; }
            if (d_split_l) { cudaFree(d_split_l); d_split_l = nullptr; }
            return false;
        }
        splitk_m_cap = m_pad;
        return true;
    }

    void free_runtime_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_h4); cf(d_pre_a); cf(d_pre_b); cf(d_post); cf(d_comb);
        cf(d_mhc_part_dot); cf(d_mhc_part_sq);
        cf(d_x_norm_bf16); cf(d_x_norm_f32);
        cf(d_branch_f32); cf(d_branch_bf16); cf(d_tmp_d_f32);
        cf(d_q_lora_f32); cf(d_q_f32); cf(d_q_bf16);
        cf(d_kv_f32); cf(d_kv_bf16); cf(d_ckv_bf16); cf(d_cgate_bf16);
        cf(d_iq_bf16); cf(d_iw_f32); cf(d_iw_bf16); cf(d_topk_idx);
        cf(d_attn_out_bf16); cf(d_o_mid_bf16); cf(d_o_mid_f32);
        cf(d_sh_gate_f32); cf(d_sh_up_f32); cf(d_sh_act_f32);
        cf(d_l20_cand_blocks); cf(d_l20_cand_counts);
        cf(d_wo_a_grp_x_f32); cf(d_wo_a_grp_y_f32);
        cf(d_eng_rows); cf(d_eng_in_bf16); cf(d_eng_in_f32); cf(d_eng_kv_f32); cf(d_eng_kv_bf16);
        cf(d_is_img);
        cf(d_split_o); cf(d_split_m); cf(d_split_l);
        scratch_m_cap = l20_cand_m_cap = wo_a_grp_m_cap = eng_m_cap = is_img_m_cap = splitk_m_cap = 0;
    }

    /* ========================================================================
     * Engram Loader & Batched io_uring O_DIRECT Runtime Helper (L=1, 14)
     * Supports:
     *   1. cyberseek-1214-pack-tp4 (`engram_manifest.json` + `engram_L{1,14}_rank{r}.bin` + `DS41EGH1`)
     *   2. JANGHT1.4 / JANGHT3.0 `engram/` (`engram_aux.safetensors` + `model-0004{7,8}-of-00048.safetensors`)
     *   3. Legacy raw 512B BF16 `engram_L{1,14}.bin`
     * ======================================================================== */
    void close_engram() {
        engram_uring.close();
        for (int i = 0; i < bloodengine::spark::ds41::kNumEngramLayers; ++i) {
            auto& el = engram_layers[i];
            if (el.d_k_w_bf16)   { cudaFree(el.d_k_w_bf16);   el.d_k_w_bf16   = nullptr; }
            if (el.d_q_w_bf16)   { cudaFree(el.d_q_w_bf16);   el.d_q_w_bf16   = nullptr; }
            if (el.d_table_vram) { cudaFree(el.d_table_vram); el.d_table_vram = nullptr; }
            el.wkv.free_gpu();
            for (auto& ps : el.packed_shards) {
                if (ps.fd >= 0) { ::close(ps.fd); ps.fd = -1; }
            }
            el.packed_shards.clear();
            if (el.w_fd >= 0) { ::close(el.w_fd); el.w_fd = -1; }
            if (el.s_fd >= 0) { ::close(el.s_fd); el.s_fd = -1; }
            if (el.fd   >= 0) { ::close(el.fd);   el.fd   = -1; }
            el.fmt            = ENGRAM_FMT_NONE;
            el.need_allreduce = false;
            el.w_dio = el.s_dio = el.direct_io = false;
            el.w_data_off = el.s_data_off = el.file_bytes = el.total_rows = 0;
        }
        if (engram_io_slab) { free(engram_io_slab); engram_io_slab = nullptr; engram_io_slab_bytes = 0; }
        engram_token_map.clear();
        engram_active = false;
        engram_vram_mode = false;
    }

    void try_load_engram(
        be_engine* e, const TensorStore& ts, const std::string& pfx,
        const std::string& mpath, uint64_t& tot_bytes)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        close_engram();
        const char* env_mode = std::getenv("BE_ENGRAM_MODE");
        if (env_mode && (strcmp(env_mode, "off") == 0 || strcmp(env_mode, "0") == 0 ||
                         strcmp(env_mode, "false") == 0 || strcmp(env_mode, "none") == 0)) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[ds41] Engram disabled via --engram off; continuing without Engram.\n");
            }
            return;
        }
        engram_vram_mode = (env_mode && strcmp(env_mode, "vram") == 0);

        /* Candidate directories: opts.engram_dir, <mpath>/engram, <mpath>, <mpath>/../engram, <mpath>/../cyberseek-1214-pack-tp4 */
        std::vector<std::string> dirs;
        auto push_dir = [&](const std::string& d) {
            if (d.empty()) return;
            std::string clean = trim_trailing_slash(d);
            if (!is_directory(clean)) return;
            for (const auto& prev : dirs) if (prev == clean) return;
            dirs.push_back(clean);
        };
        if (e->opts.engram_dir && e->opts.engram_dir[0]) push_dir(e->opts.engram_dir);
        const std::string m_clean = trim_trailing_slash(mpath);
        const std::string m_par   = parent_dir(m_clean);
        push_dir(m_clean + "/engram");
        push_dir(m_clean);
        push_dir(m_par + "/engram");
        push_dir(m_par + "/cyberseek-1214-pack-tp4");

        struct CandidatePlan {
            EngramFormat fmt = ENGRAM_FMT_NONE;
            std::string  dir;
            bool         has_aux_st   = false;
            bool         has_meta_bin = false;
            std::string  meta_bin_path;
            uint64_t     total_rows[2]{0, 0};
            /* Format 1 (packed4k): */
            uint32_t page_bytes    = 4096u;
            uint32_t row_bytes     = 264u;
            uint32_t rows_per_page = 15u;
            bool     need_ar       = false;
            struct ShardSpec { std::string path; uint64_t srow, erow, fbytes; };
            std::vector<ShardSpec> packed_specs[2];
            /* Format 2 (safetensors FP8): */
            std::string st_w_file[2], st_s_file[2];
            uint64_t    st_w_off[2]{0, 0}, st_s_off[2]{0, 0};
            /* Format 3 (raw BF16): */
            std::string raw_paths[2];
            uint64_t    raw_bytes[2]{0, 0};
        };

        CandidatePlan plan{};
        TensorStore aux_ts;
        aux_ts.use_dio = false;
        constexpr uint64_t kRawRowBytes = static_cast<uint64_t>(kEngramHeadDim) * sizeof(__nv_bfloat16);

        for (const auto& d : dirs) {
            const std::string aux_fp  = d + "/engram_aux.safetensors";
            const std::string meta_fp = d + "/engram_hash_meta_1214.bin";
            const bool aux_ok  = is_regular_file(aux_fp);
            const bool meta_ok = is_regular_file(meta_fp);
            if (!aux_ok && !meta_ok) continue;

            /* 1. Try Format 1: cyberseek-1214-pack-tp4 (`engram_manifest.json` + `engram_L{1,14}_rank{r}.bin`) */
            {
                std::string mtxt;
                JVal mj;
                if (read_file_text(d + "/engram_manifest.json", mtxt) && parse_json(mtxt, mj) &&
                    mj.get_str("format") == "ds41-engram-packed4k-v1")
                {
                    const uint32_t m_ws   = static_cast<uint32_t>(mj.get_i64("world_size", 0));
                    const uint32_t pbytes = static_cast<uint32_t>(mj.get_i64("page_bytes", 4096));
                    const uint32_t rbytes = static_cast<uint32_t>(mj.get_i64("row_bytes", 264));
                    const uint32_t rpp    = static_cast<uint32_t>(mj.get_i64("rows_per_page", 15));
                    const JVal* layers_j  = mj.get("layers");
                    if (m_ws >= 1u && (m_ws % tp_ws) == 0u && pbytes == 4096u && rbytes == 264u && rpp > 0u &&
                        layers_j && layers_j->kind == JVal::JObj)
                    {
                        const uint32_t per_rank = m_ws / tp_ws;
                        const uint32_t r_begin  = tp_rank * per_rank;
                        const uint32_t r_end    = r_begin + per_rank;
                        CandidatePlan cand{};
                        cand.fmt           = ENGRAM_FMT_PACKED4K_SHARD;
                        cand.dir           = d;
                        cand.has_aux_st    = aux_ok;
                        cand.has_meta_bin  = meta_ok;
                        cand.meta_bin_path = meta_fp;
                        cand.page_bytes    = pbytes;
                        cand.row_bytes     = rbytes;
                        cand.rows_per_page = rpp;
                        cand.need_ar       = (tp_ws > 1u);
                        bool ok_all = true;
                        for (int i = 0; i < 2; ++i) {
                            const std::string lid = std::to_string(kEngramLayers[i]);
                            const JVal* lj = layers_j->get(lid);
                            const JVal* rj = lj ? lj->get("ranks") : nullptr;
                            if (!lj || !rj || rj->kind != JVal::JArr) { ok_all = false; break; }
                            cand.total_rows[i] = static_cast<uint64_t>(lj->get_i64("total_rows", 0));
                            if (cand.total_rows[i] == 0ULL) { ok_all = false; break; }
                            for (uint32_t rr = r_begin; rr < r_end; ++rr) {
                                bool found_r = false;
                                for (const auto& entry : rj->arr) {
                                    if (static_cast<uint32_t>(entry.get_i64("rank", -1)) == rr) {
                                        const std::string fn = entry.get_str("filename");
                                        const std::string full = d + "/" + fn;
                                        uint64_t fsz = 0;
                                        if (!fn.empty() && is_regular_file(full, &fsz) && fsz >= 4096ULL) {
                                            cand.packed_specs[i].push_back({
                                                full,
                                                static_cast<uint64_t>(entry.get_i64("start_row", 0)),
                                                static_cast<uint64_t>(entry.get_i64("end_row", 0)),
                                                fsz
                                            });
                                            found_r = true;
                                        }
                                        break;
                                    }
                                }
                                if (!found_r) { ok_all = false; break; }
                            }
                            if (!ok_all) break;
                        }
                        if (ok_all) { plan = std::move(cand); break; }
                    }
                }
            }

            /* 2. Try Format 2: Safetensors FP8+UE8M0 (`model-0004{7,8}-of-00048.safetensors` or any *.safetensors in d) */
            {
                std::set<std::string> st_files;
                if (DIR* dp = ::opendir(d.c_str())) {
                    while (struct dirent* de = ::readdir(dp)) {
                        const std::string fn(de->d_name);
                        if (fn.size() > 12u && fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0 &&
                            fn != "engram_aux.safetensors") {
                            st_files.insert(fn);
                        }
                    }
                    ::closedir(dp);
                }
                if (!st_files.empty()) {
                    TensorStore eng_ts;
                    eng_ts.use_dio = false;
                    if (eng_ts.index_safetensors_files(d, st_files, nullptr)) {
                        CandidatePlan cand{};
                        cand.fmt           = ENGRAM_FMT_SAFETENSORS_FP8;
                        cand.dir           = d;
                        cand.has_aux_st    = aux_ok;
                        cand.has_meta_bin  = meta_ok;
                        cand.meta_bin_path = meta_fp;
                        cand.need_ar       = false;
                        bool ok_st = true;
                        for (int i = 0; i < 2; ++i) {
                            const std::string lid = std::to_string(kEngramLayers[i]);
                            const TensorEntry* tw = eng_ts.get("layers." + lid + ".engram.embed.weight");
                            const TensorEntry* ts_sc = eng_ts.get("layers." + lid + ".engram.embed.scale");
                            if (!tw)    tw    = eng_ts.get(pfx + "layers." + lid + ".engram.embed.weight");
                            if (!ts_sc) ts_sc = eng_ts.get(pfx + "layers." + lid + ".engram.embed.scale");
                            if (!tw || !ts_sc || tw->shape.size() != 2u || ts_sc->shape.size() != 2u ||
                                tw->shape[1] != kEngramHeadDim || ts_sc->shape[1] != 8u ||
                                tw->shape[0] != ts_sc->shape[0] || tw->shape[0] == 0ULL) {
                                ok_st = false;
                                break;
                            }
                            cand.total_rows[i] = tw->shape[0];
                            cand.st_w_file[i]  = tw->file;
                            cand.st_w_off[i]   = tw->data_off;
                            cand.st_s_file[i]  = ts_sc->file;
                            cand.st_s_off[i]   = ts_sc->data_off;
                        }
                        if (ok_st) { plan = std::move(cand); break; }
                    }
                }
            }

            /* 3. Try Format 3: Legacy raw 512B BF16 `engram_L{1,14}.bin` */
            {
                CandidatePlan cand{};
                cand.fmt           = ENGRAM_FMT_RAW_BF16;
                cand.dir           = d;
                cand.has_aux_st    = aux_ok;
                cand.has_meta_bin  = meta_ok;
                cand.meta_bin_path = meta_fp;
                bool ok_raw = true;
                for (int i = 0; i < 2; ++i) {
                    const std::string lid = std::to_string(kEngramLayers[i]);
                    bool found = false;
                    for (const std::string& fn : {
                            "engram_L" + lid + ".bin", "engram_l" + lid + ".bin",
                            "engram_layer" + lid + ".bin", "engram_layer_" + lid + ".bin",
                            "engram_" + lid + ".bin", "engram_table_L" + lid + ".bin",
                            "engram_table_" + lid + ".bin"}) {
                        uint64_t sz = 0;
                        const std::string full = d + "/" + fn;
                        if (is_regular_file(full, &sz) && sz >= kRawRowBytes) {
                            cand.raw_paths[i]  = full;
                            cand.raw_bytes[i]  = sz;
                            cand.total_rows[i] = sz / kRawRowBytes;
                            found = true;
                            break;
                        }
                    }
                    if (!found) { ok_raw = false; break; }
                }
                if (ok_raw) { plan = std::move(cand); break; }
            }
        }

        if (plan.fmt == ENGRAM_FMT_NONE) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[ds41] Engram tables/metadata not found (checked packed4k, safetensors FP8, and raw BF16 in opts.engram_dir, <mpath>/engram, <mpath>/../engram, <mpath>/../cyberseek-1214-pack-tp4); skipping Engram.\n");
            }
            return;
        }

        bool parsed_meta = false;
        int64_t mults[2][4]{};
        int64_t primes[2][kEngramRowsPerTok]{};
        int64_t offsets[2][kEngramRowsPerTok]{};

        if (plan.has_aux_st && aux_ts.index_safetensors_files(plan.dir, {"engram_aux.safetensors"}, nullptr)) {
            parsed_meta = parse_engram_meta_from_safetensors(
                aux_ts, vocab_size, plan.total_rows, engram_token_map, engram_pad_id, mults, primes, offsets);
        }
        if (!parsed_meta && plan.has_meta_bin) {
            parsed_meta = parse_engram_hash_meta_bin(
                plan.meta_bin_path, vocab_size, plan.total_rows, engram_token_map, engram_pad_id, mults, primes, offsets);
        }
        if (!parsed_meta) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[ds41] Engram metadata in %s could not be validated against rows (%llu, %llu); skipping Engram.\n",
                        plan.dir.c_str(),
                        static_cast<unsigned long long>(plan.total_rows[0]),
                        static_cast<unsigned long long>(plan.total_rows[1]));
            }
            close_engram();
            return;
        }

        /* Allocate 4 MiB 4K-aligned DMA bounce slab (1,024 4K pages) & initialize raw io_uring (QD=256) */
        void* slab_raw = nullptr;
        engram_io_slab_bytes = 4ULL * 1024ULL * 1024ULL;
        if (posix_memalign(&slab_raw, 4096u, engram_io_slab_bytes) != 0 || !slab_raw) {
            engram_io_slab_bytes = 0;
            close_engram();
            return;
        }
        engram_io_slab = static_cast<uint8_t*>(slab_raw);
        (void)engram_uring.init(256u, engram_io_slab, engram_io_slab_bytes);

        /* Load per-layer Engram projection weights (k_weight [4,D], q_weight [4,D], wkv [5*D, 6144]) & open shards */
        const uint32_t kv_out_dim = 5u * hidden_size;
        const bool want_dio = (e->opts.use_direct_io != 0u);
        for (int i = 0; i < 2; ++i) {
            auto& el = engram_layers[i];
            el.layer_id       = kEngramLayers[i];
            el.fmt            = plan.fmt;
            el.total_rows     = plan.total_rows[i];
            el.page_bytes     = plan.page_bytes;
            el.row_bytes      = plan.row_bytes;
            el.rows_per_page  = plan.rows_per_page;
            el.need_allreduce = plan.need_ar;
            memcpy(el.mults,   mults[i],   sizeof(el.mults));
            memcpy(el.primes,  primes[i],  sizeof(el.primes));
            memcpy(el.offsets, offsets[i], sizeof(el.offsets));

            const std::string lid = std::to_string(el.layer_id);
            const std::string ep  = pfx + "layers." + lid + ".engram";
            const std::vector<std::string> k_names = {
                ep + ".k_weight", ep + ".k_weight.weight", "layers." + lid + ".engram.k_weight"
            };
            const std::vector<std::string> q_names = {
                ep + ".q_weight", ep + ".q_weight.weight", "layers." + lid + ".engram.q_weight"
            };
            const std::vector<std::string> wkv_names = {
                ep + ".wkv", "layers." + lid + ".engram.wkv"
            };

            const bool ok_k = load_vec_bf16_any(ts, k_names, &el.d_k_w_bf16, &tot_bytes) ||
                              (plan.has_aux_st && load_vec_bf16_any(aux_ts, k_names, &el.d_k_w_bf16, &tot_bytes));
            const bool ok_q = load_vec_bf16_any(ts, q_names, &el.d_q_w_bf16, &tot_bytes) ||
                              (plan.has_aux_st && load_vec_bf16_any(aux_ts, q_names, &el.d_q_w_bf16, &tot_bytes));
            const bool ok_w = load_matrix_any(ts, wkv_names, kv_out_dim, kEngramInDim, 0u, 0u, 1u,
                                              e->opts.weight_mode, el.wkv, tot_bytes, true) ||
                              (plan.has_aux_st && load_matrix_any(aux_ts, wkv_names, kv_out_dim, kEngramInDim, 0u, 0u, 1u,
                                                                  e->opts.weight_mode, el.wkv, tot_bytes, true));
            if (!ok_k || !ok_q || !ok_w) {
                if (tp_rank == 0u) {
                    fprintf(stderr, "[ds41] Missing Engram projection weights for L%d; skipping Engram.\n", el.layer_id);
                }
                close_engram();
                return;
            }
            precompute_affine_sw(e, el.wkv);

            if (el.fmt == ENGRAM_FMT_PACKED4K_SHARD) {
                for (const auto& sp : plan.packed_specs[i]) {
                    EngramPackedShard ps{};
                    ps.fd         = open_engram_shard_fd(sp.path, want_dio, ps.direct_io);
                    ps.start_row  = sp.srow;
                    ps.end_row    = sp.erow;
                    ps.file_bytes = sp.fbytes;
                    if (ps.fd < 0) {
                        if (tp_rank == 0u) fprintf(stderr, "[ds41] Cannot open Engram shard %s\n", sp.path.c_str());
                        close_engram();
                        return;
                    }
                    el.packed_shards.push_back(ps);
                }
            } else if (el.fmt == ENGRAM_FMT_SAFETENSORS_FP8) {
                el.w_data_off = plan.st_w_off[i];
                el.s_data_off = plan.st_s_off[i];
                el.w_fd = open_engram_shard_fd(plan.st_w_file[i], want_dio, el.w_dio);
                if (plan.st_s_file[i] == plan.st_w_file[i]) {
                    el.s_fd  = -1; /* shares el.w_fd */
                    el.s_dio = el.w_dio;
                } else {
                    el.s_fd = open_engram_shard_fd(plan.st_s_file[i], want_dio, el.s_dio);
                }
                if (el.w_fd < 0 || (plan.st_s_file[i] != plan.st_w_file[i] && el.s_fd < 0)) {
                    if (tp_rank == 0u) fprintf(stderr, "[ds41] Cannot open Engram safetensors shard %s\n", plan.st_w_file[i].c_str());
                    close_engram();
                    return;
                }
            } else {
                el.file_bytes = plan.raw_bytes[i];
                el.fd = open_engram_shard_fd(plan.raw_paths[i], want_dio, el.direct_io);
                if (el.fd < 0) {
                    if (tp_rank == 0u) fprintf(stderr, "[ds41] Cannot open Engram shard %s\n", plan.raw_paths[i].c_str());
                    close_engram();
                    return;
                }
                if (engram_vram_mode) {
                    __nv_bfloat16* d_tab = nullptr;
                    if (cudaMalloc(&d_tab, el.file_bytes) == cudaSuccess && d_tab != nullptr) {
                        const size_t chunk = 16ULL * 1024ULL * 1024ULL;
                        void* stg = nullptr;
                        bool ok_rd = (posix_memalign(&stg, 4096u, chunk) == 0 && stg != nullptr);
                        uint64_t off = 0;
                        while (ok_rd && off < el.file_bytes) {
                            const uint64_t rem = el.file_bytes - off;
                            const size_t want_io = static_cast<size_t>(rem < chunk ? ((rem + 4095ULL) & ~4095ULL) : chunk);
                            const size_t copy_b  = static_cast<size_t>(rem < chunk ? rem : chunk);
                            const ssize_t got = ::pread(el.fd, stg, want_io, static_cast<off_t>(off));
                            if (got < static_cast<ssize_t>(copy_b)) { ok_rd = false; break; }
                            cudaMemcpy(reinterpret_cast<uint8_t*>(d_tab) + off, stg, copy_b, cudaMemcpyHostToDevice);
                            off += copy_b;
                        }
                        if (stg) free(stg);
                        if (ok_rd) { el.d_table_vram = d_tab; tot_bytes += el.file_bytes; }
                        else cudaFree(d_tab);
                    }
                }
            }
        }

        engram_active = true;
        if (tp_rank == 0u) {
            const char* fmt_s = (plan.fmt == ENGRAM_FMT_PACKED4K_SHARD) ? "packed4k_tp"
                              : (plan.fmt == ENGRAM_FMT_SAFETENSORS_FP8) ? "safetensors_fp8"
                              : ((engram_layers[0].d_table_vram && engram_layers[1].d_table_vram) ? "raw_bf16_vram" : "raw_bf16_ssd");
            const bool any_dio = (plan.fmt == ENGRAM_FMT_PACKED4K_SHARD)
                ? (!engram_layers[0].packed_shards.empty() && engram_layers[0].packed_shards[0].direct_io)
                : ((plan.fmt == ENGRAM_FMT_SAFETENSORS_FP8) ? engram_layers[0].w_dio : engram_layers[0].direct_io);
            fprintf(stderr, "[ds41] Engram ACTIVE (L1/L14) fmt=%s dir=%s rows=(%llu,%llu) dio=%u uring=%u(qd=%u,fixed=%u)\n",
                    fmt_s, plan.dir.c_str(),
                    static_cast<unsigned long long>(engram_layers[0].total_rows),
                    static_cast<unsigned long long>(engram_layers[1].total_rows),
                    any_dio ? 1u : 0u,
                    engram_uring.ready ? 1u : 0u,
                    engram_uring.qd,
                    engram_uring.fixed_buf_registered ? 1u : 0u);
        }
    }

    /* Unified 4K-page-deduplicated LBA-sorted io_uring O_DIRECT scatter gather. */
    struct EngramPageCopy {
        int      fd;
        uint64_t page_off;
        uint16_t src_off;
        uint16_t copy_len;
        uint32_t dst_off;
    };

    bool execute_engram_uring_copies(std::vector<EngramPageCopy>& copies, uint8_t* dst_buf) {
        using namespace bloodengine::spark::ds41_rt;
        if (copies.empty()) return true;
        std::sort(copies.begin(), copies.end(), [](const EngramPageCopy& a, const EngramPageCopy& b) {
            if (a.fd != b.fd) return a.fd < b.fd;
            if (a.page_off != b.page_off) return a.page_off < b.page_off;
            return a.src_off < b.src_off;
        });

        const size_t max_pages_slab = std::max<size_t>(1u, std::min<size_t>(256u, engram_io_slab_bytes / 4096u));
        std::vector<SparkUringReadReq> batch_reqs;
        std::vector<int32_t>           batch_res;
        std::vector<uint32_t>          copy_page_idx;
        batch_reqs.reserve(max_pages_slab);
        batch_res.resize(max_pages_slab);

        size_t ci = 0u;
        const size_t nc = copies.size();
        while (ci < nc) {
            batch_reqs.clear();
            copy_page_idx.clear();
            const size_t ci_start = ci;
            int      prev_fd   = -1;
            uint64_t prev_poff = ~0ULL;

            while (ci < nc) {
                const EngramPageCopy& cp = copies[ci];
                const bool is_new = (batch_reqs.empty() || cp.fd != prev_fd || cp.page_off != prev_poff);
                if (is_new) {
                    if (batch_reqs.size() >= max_pages_slab) break;
                    const uint32_t pslot = static_cast<uint32_t>(batch_reqs.size());
                    batch_reqs.push_back(SparkUringReadReq{cp.fd, cp.page_off, 4096u, pslot * 4096u});
                    prev_fd   = cp.fd;
                    prev_poff = cp.page_off;
                }
                copy_page_idx.push_back(static_cast<uint32_t>(batch_reqs.size() - 1u));
                ++ci;
            }

            if (!be_spark_uring_submit_gather(
                    engram_uring, batch_reqs.data(), batch_reqs.size(),
                    engram_io_slab, engram_io_slab_bytes, batch_res.data())) {
                return false;
            }

            const size_t n_sub = ci - ci_start;
            for (size_t k = 0u; k < n_sub; ++k) {
                const EngramPageCopy& cp = copies[ci_start + k];
                const uint32_t pslot = copy_page_idx[k];
                const int32_t  got   = batch_res[pslot];
                if (got < static_cast<int32_t>(cp.src_off + cp.copy_len)) return false;
                memcpy(dst_buf + cp.dst_off,
                       engram_io_slab + static_cast<size_t>(pslot) * 4096u + cp.src_off,
                       cp.copy_len);
            }
        }
        return true;
    }

    bool apply_engram_layer(
        be_engine* e, int eidx, const int32_t* tok_host, uint32_t M,
        const uint8_t* d_is_img_ptr)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        if (!engram_active || eidx < 0 || eidx >= kNumEngramLayers || !tok_host || M == 0u) return true;
        if (!ensure_engram_scratch(M)) return false;

        EngramLayer& el = engram_layers[eidx];
        const size_t n_slots = static_cast<size_t>(M) * kEngramRowsPerTok;
        h_eng_rows_stage.resize(n_slots);
        ds41_engram_compute_rows(
            engram_token_map.empty() ? nullptr : engram_token_map.data(),
            static_cast<int>(vocab_size),
            engram_pad_id,
            el.mults, el.primes, el.offsets,
            engram_hist_prev3,
            tok_host, static_cast<int>(M),
            h_eng_rows_stage.data(),
            kEngramImgTokenId, -1);

        e->prof_mark(be_engine::PB_ENGRAM_PLE);
        auto push_slice = [](std::vector<EngramPageCopy>& out, int fd, uint64_t boff, uint32_t len, uint32_t dst_off) {
            uint64_t cur = boff;
            uint32_t rem = len;
            uint32_t dst = dst_off;
            while (rem > 0u) {
                const uint64_t poff = cur & ~4095ULL;
                const uint16_t in_p = static_cast<uint16_t>(cur - poff);
                const uint16_t take = static_cast<uint16_t>(std::min<uint32_t>(rem, 4096u - in_p));
                out.push_back(EngramPageCopy{fd, poff, in_p, take, dst});
                cur += take;
                dst += take;
                rem -= take;
            }
        };

        bool do_engram_ar = false;
        if (el.fmt == ENGRAM_FMT_RAW_BF16 && el.d_table_vram != nullptr) {
            cudaMemcpyAsync(d_eng_rows, h_eng_rows_stage.data(), n_slots * sizeof(int64_t),
                            cudaMemcpyHostToDevice, e->stream);
            k_ds41_rt_engram_vram_gather<<<static_cast<unsigned>(n_slots), 256, 0, e->stream>>>(
                el.d_table_vram, d_eng_rows, d_eng_in_bf16,
                static_cast<uint32_t>(n_slots), el.total_rows);
            e->cur_launches++;
        } else if (el.fmt == ENGRAM_FMT_PACKED4K_SHARD) {
            h_eng_packed_stage.assign(n_slots * 264u, 0u);
            h_eng_slot_valid.assign(n_slots, 0u);
            std::vector<EngramPageCopy> copies;
            copies.reserve(n_slots);
            for (size_t s = 0u; s < n_slots; ++s) {
                const int64_t r = h_eng_rows_stage[s];
                if (r < 0 || static_cast<uint64_t>(r) >= el.total_rows) continue;
                const uint64_t ur = static_cast<uint64_t>(r);
                for (const auto& ps : el.packed_shards) {
                    if (ur >= ps.start_row && ur < ps.end_row) {
                        const uint64_t lrow = ur - ps.start_row;
                        const uint64_t pidx = lrow / el.rows_per_page;
                        const uint64_t in_r = lrow % el.rows_per_page;
                        const uint64_t boff = pidx * el.page_bytes + in_r * el.row_bytes;
                        push_slice(copies, ps.fd, boff, 264u, static_cast<uint32_t>(s * 264u));
                        h_eng_slot_valid[s] = 1u;
                        break;
                    }
                }
            }
            if (!execute_engram_uring_copies(copies, h_eng_packed_stage.data())) return false;
            h_eng_bf16_stage.assign(static_cast<size_t>(M) * kEngramInDim, 0u);
            for (size_t s = 0u; s < n_slots; ++s) {
                if (h_eng_slot_valid[s]) {
                    const uint8_t* p = h_eng_packed_stage.data() + s * 264u;
                    ds41_decode_fp8_ue8m0_row256_to_bf16(
                        p, p + 256u, h_eng_bf16_stage.data() + s * kEngramHeadDim);
                }
            }
            cudaMemcpyAsync(d_eng_in_bf16, h_eng_bf16_stage.data(),
                            static_cast<size_t>(M) * kEngramInDim * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, e->stream);
            do_engram_ar = el.need_allreduce;
        } else if (el.fmt == ENGRAM_FMT_SAFETENSORS_FP8) {
            /* Shard slots across TP ranks when tp_ws > 1 for aggregate multi-Spark NVMe IOPS! */
            const bool shard_tp = (tp_ws > 1u);
            h_eng_packed_stage.assign(n_slots * 264u, 0u);
            h_eng_slot_valid.assign(n_slots, 0u);
            std::vector<EngramPageCopy> copies;
            copies.reserve(n_slots * 3u);
            const int s_fd_eff = (el.s_fd >= 0) ? el.s_fd : el.w_fd;
            for (size_t s = 0u; s < n_slots; ++s) {
                if (shard_tp && (static_cast<uint32_t>(s % tp_ws) != tp_rank)) continue;
                const int64_t r = h_eng_rows_stage[s];
                if (r < 0 || static_cast<uint64_t>(r) >= el.total_rows) continue;
                const uint64_t ur = static_cast<uint64_t>(r);
                push_slice(copies, el.w_fd,   el.w_data_off + ur * 256ULL, 256u, static_cast<uint32_t>(s * 264u));
                push_slice(copies, s_fd_eff,  el.s_data_off + ur * 8ULL,   8u,   static_cast<uint32_t>(s * 264u + 256u));
                h_eng_slot_valid[s] = 1u;
            }
            if (!execute_engram_uring_copies(copies, h_eng_packed_stage.data())) return false;
            h_eng_bf16_stage.assign(static_cast<size_t>(M) * kEngramInDim, 0u);
            for (size_t s = 0u; s < n_slots; ++s) {
                if (h_eng_slot_valid[s]) {
                    const uint8_t* p = h_eng_packed_stage.data() + s * 264u;
                    ds41_decode_fp8_ue8m0_row256_to_bf16(
                        p, p + 256u, h_eng_bf16_stage.data() + s * kEngramHeadDim);
                }
            }
            cudaMemcpyAsync(d_eng_in_bf16, h_eng_bf16_stage.data(),
                            static_cast<size_t>(M) * kEngramInDim * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, e->stream);
            do_engram_ar = shard_tp;
        } else {
            /* Format 3: Raw 512B BF16 via batched io_uring O_DIRECT */
            constexpr uint64_t kRowBytes = static_cast<uint64_t>(kEngramHeadDim) * sizeof(uint16_t);
            h_eng_bf16_stage.assign(static_cast<size_t>(M) * kEngramInDim, 0u);
            std::vector<EngramPageCopy> copies;
            copies.reserve(n_slots);
            for (size_t s = 0u; s < n_slots; ++s) {
                const int64_t r = h_eng_rows_stage[s];
                if (r >= 0 && static_cast<uint64_t>(r) < el.total_rows) {
                    push_slice(copies, el.fd, static_cast<uint64_t>(r) * kRowBytes,
                               static_cast<uint32_t>(kRowBytes),
                               static_cast<uint32_t>(s * kRowBytes));
                }
            }
            if (!execute_engram_uring_copies(copies, reinterpret_cast<uint8_t*>(h_eng_bf16_stage.data()))) return false;
            cudaMemcpyAsync(d_eng_in_bf16, h_eng_bf16_stage.data(),
                            static_cast<size_t>(M) * kEngramInDim * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, e->stream);
        }

        const size_t in_elems = static_cast<size_t>(M) * kEngramInDim;
        k_eng_bf16_to_f32<<<static_cast<unsigned>((in_elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
            d_eng_in_bf16, d_eng_in_f32, in_elems);
        e->cur_launches++;
        if (do_engram_ar) {
            if (!frontier_allreduce_f32(e, d_eng_in_f32, in_elems, "ds41_engram_ar")) return false;
        }

        invalidate_fp8_x_cache(e);
        if (M <= 16u && ds41_is_fast_mxfp8(el.wkv)) {
            Ds41Mxfp8MultiParams mp{};
            ds41_add_mxfp8_proj(mp, el.wkv, d_eng_kv_f32);
            launch_ds41_mxfp8_multi_gemv(mp, d_eng_in_f32, static_cast<int>(M), static_cast<int>(el.wkv.K), e->stream);
            e->cur_launches++;
        } else {
            run_linear(e, el.wkv, d_eng_in_f32, d_eng_kv_f32, M, true);
        }

        const size_t kv_elems = static_cast<size_t>(M) * 5u * hidden_size;
        k_eng_f32_to_bf16<<<static_cast<unsigned>((kv_elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
            d_eng_kv_f32, d_eng_kv_bf16, kv_elems);
        e->cur_launches++;

        launch_ds41_engram_gate_add_4stream(
            d_eng_kv_bf16, d_h4, el.d_q_w_bf16, el.d_k_w_bf16,
            d_is_img_ptr, static_cast<int>(M), static_cast<int>(hidden_size), e->stream);
        e->cur_launches++;
        return true;
    }

    /* ========================================================================
     * 4-Stream mHC Sinkhorn-20 Dispatcher (Split-K for M<=4, Single CTA for M>4)
     * ======================================================================== */
    void run_mhc_sinkhorn20(
        be_engine* e,
        const __nv_bfloat16* h4,
        const float* hc_fn, const float* hc_scale, const float* hc_base,
        float* out_next_pre, float* out_post, float* out_comb,
        uint32_t M)
    {
        using namespace bloodengine::spark::ds41;
        const int d_flat = static_cast<int>(kHcMult * hidden_size);
        if (M <= 4u) {
            constexpr int kSplitK = 4;
            k_ds41_mhc_fn_splitk<<<dim3(24u, static_cast<unsigned>(kSplitK), M), 256, 0, e->stream>>>(
                h4, hc_fn, d_mhc_part_dot, d_mhc_part_sq, static_cast<int>(M), d_flat, kSplitK);
            k_ds41_mhc_sinkhorn20_from_dots<<<static_cast<unsigned>((M + 7u) / 8u), 256, 0, e->stream>>>(
                d_mhc_part_dot, d_mhc_part_sq, hc_scale, hc_base,
                out_next_pre, out_post, out_comb, static_cast<int>(M), d_flat, kSplitK);
            e->cur_launches += 2u;
        } else {
            launch_ds41_mhc_compute_sinkhorn20(
                h4, hc_fn, hc_scale, hc_base,
                out_next_pre, out_post, out_comb,
                static_cast<int>(M), d_flat, e->stream);
            e->cur_launches++;
        }
    }

    /* ========================================================================
     * Public API: load()
     * ======================================================================== */
    bool load(be_engine* e, const TensorStore& ts, const JVal* cfg, const JVal& root_cfg,
              const std::string& mpath, bool is_gguf, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        free_gpu();
        if (!e || !cfg) return false;
        if (is_gguf) {
            fprintf(stderr, "[ds41] GGUF input is not supported for DeepSeek-V4.1-1214 (use safetensors).\n");
            return false;
        }

        tp_ws   = e->opts.tp_world_size;
        tp_rank = e->opts.tp_rank;
        if ((tp_ws != 1u && tp_ws != 2u && tp_ws != 4u) || tp_rank >= tp_ws) {
            fprintf(stderr, "[ds41] Unsupported TP config rank=%u world_size=%u (expected TP=1, 2, or 4).\n",
                    tp_rank, tp_ws);
            return false;
        }

        /* 1. Geometry from config.json with exact DS4.1-1214 defaults */
        num_layers   = static_cast<uint32_t>(cfg->get_i64("num_hidden_layers", kNumLayers));
        hidden_size  = static_cast<uint32_t>(cfg->get_i64("hidden_size", kHiddenSize));
        vocab_size   = static_cast<uint32_t>(cfg->get_i64("vocab_size", kVocabSize));
        num_heads    = static_cast<uint32_t>(cfg->get_i64("num_attention_heads", kNumHeads));
        head_dim     = static_cast<uint32_t>(cfg->get_i64("head_dim", kHeadDim));
        q_lora       = static_cast<uint32_t>(cfg->get_i64("q_lora_rank", kQLoraRank));
        o_lora       = static_cast<uint32_t>(cfg->get_i64("o_lora_rank", kOLoraRank));
        o_groups     = static_cast<uint32_t>(cfg->get_i64("o_groups", kOGroups));
        num_experts  = static_cast<uint32_t>(cfg->get_i64("n_routed_experts",
                                             cfg->get_i64("num_experts", kNumRoutedExperts)));
        top_k        = static_cast<uint32_t>(cfg->get_i64("num_experts_per_tok", kMoeTopK));
        moe_inter    = static_cast<uint32_t>(cfg->get_i64("moe_intermediate_size",
                                             cfg->get_i64("intermediate_size", kMoeInterSize)));
        rms_eps      = static_cast<float>(cfg->get_f64("rms_norm_eps", cfg->get_f64("norm_eps", kRmsEps)));
        routed_scale = static_cast<float>(cfg->get_f64("routed_scaling_factor", kRoutedScale));
        max_seq_len  = std::max<uint32_t>(e->opts.max_seq_len, 256u);
        use_bf16_kv  = (e->opts.kv_mode == BE_KV_BF16);

        if (num_layers == 0u || head_dim != static_cast<uint32_t>(kHeadDim) ||
            (num_heads % tp_ws) != 0u || (o_groups % tp_ws) != 0u || (num_heads % o_groups) != 0u) {
            fprintf(stderr, "[ds41] Invalid DS4.1 geometry: L=%u H=%u HD=%u G=%u tp=%u\n",
                    num_layers, num_heads, head_dim, o_groups, tp_ws);
            return false;
        }
        h_loc      = num_heads / tp_ws;
        g_loc      = o_groups / tp_ws;
        o_group_in = (num_heads / o_groups) * head_dim;

        const char* ep_env = std::getenv("BE_DS41_EP");
        ep_mode = (ep_env && std::atoi(ep_env) != 0 && tp_ws > 1u && (num_experts % tp_ws) == 0u);
        if (ep_mode) {
            const uint32_t e_loc = num_experts / tp_ws;
            ep_start    = tp_rank * e_loc;
            ep_end      = ep_start + e_loc;
            moe_i_start = 0u;
            moe_i_len   = moe_inter;
        } else {
            ep_start = 0u;
            ep_end   = num_experts;
            if (!compute_inter_slice(moe_inter, tp_rank, tp_ws, moe_i_start, moe_i_len)) {
                fprintf(stderr, "[ds41] Failed to compute H128 MoE inter slice for I=%u rank=%u/%u\n",
                        moe_inter, tp_rank, tp_ws);
                return false;
            }
        }

        /* 2. Detect top-level prefix (DS4.1 native "" vs optional "model.") */
        if (!has_any_matrix(ts, "embed") && !has_any_matrix(ts, "model.embed") &&
            !has_any_matrix(ts, "model.embed_tokens") && !has_any_matrix(ts, "embed_tokens")) {
            ts.find_left_out_files("");
        }
        std::string pfx = "";
        if (!has_any_matrix(ts, "embed") && !ts.has("layers.0.attn_norm.weight") &&
            (has_any_matrix(ts, "model.embed") || has_any_matrix(ts, "model.embed_tokens") ||
             ts.has("model.layers.0.attn_norm.weight"))) {
            pfx = "model.";
        }
        ts.find_left_out_files(pfx);

        /* Probe actual vocab_size from embed tensor if present */
        const std::string emb_name = find_matrix_name(ts, {
            pfx + "embed", pfx + "embed_tokens", "embed", "model.embed", "model.embed_tokens"
        });
        if (emb_name.empty()) {
            fprintf(stderr, "[ds41] Missing embedding tensor (expected embed or model.embed).\n");
            return false;
        }
        vocab_size = probe_mat_rows(ts, emb_name, vocab_size);

        /* Populate be_engine info & flags */
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "%s", "deepseek_v41");
        e->info.num_layers        = num_layers;
        e->info.hidden_size       = hidden_size;
        e->info.intermediate_size = moe_inter;
        e->info.num_q_heads       = num_heads;
        e->info.num_kv_heads      = 1u;
        e->info.head_dim          = head_dim;
        e->info.vocab_size        = vocab_size;
        e->info.num_experts       = num_experts;
        e->info.top_k             = top_k;
        e->q_heads_loc            = h_loc;
        e->kv_heads_loc           = 1u;
        e->inter_loc              = moe_i_len;
        e->rms_eps                = rms_eps;
        e->post_norm_eps          = rms_eps;
        e->routed_scaling_factor  = routed_scale;
        e->can_graph_decode       = false;
        e->tie_embeddings         = false;
        e->embed_scale            = 1.0f;
        e->output_mult            = 1.0f;
        e->final_softcap          = 0.0f;

        if (e->eos_ids.empty()) {
            std::string gen_txt;
            JVal gen_cfg;
            if (read_file_text(mpath + "/generation_config.json", gen_txt) && parse_json(gen_txt, gen_cfg)) {
                e->eos_ids = read_eos_ids(gen_cfg, vocab_size);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*cfg, vocab_size);
            if (e->eos_ids.empty() && cfg != &root_cfg) e->eos_ids = read_eos_ids(root_cfg, vocab_size);
        }

        /* 3. Top-level weights: embed, norm.weight, head (Block-16 vocab-sharded when ws > 1) */
        if (!load_matrix(ts, emb_name, vocab_size, hidden_size, 0u, 0u, 1u,
                         BE_WEIGHT_NATIVE, e->embed_tokens, tot_bytes, false)) {
            fprintf(stderr, "[ds41] Failed to load embedding matrix %s\n", emb_name.c_str());
            free_gpu();
            return false;
        }

        const std::vector<std::string> norm_names = {
            pfx + "norm.weight", "norm.weight", "model.norm.weight"
        };
        if (!load_vec_f32_any(ts, norm_names, &e->d_final_norm, nullptr, &tot_bytes) ||
            !load_vec_bf16_any(ts, norm_names, &d_final_norm_bf16, &tot_bytes)) {
            fprintf(stderr, "[ds41] Missing final norm.weight\n");
            free_gpu();
            return false;
        }

        const std::string head_name = find_matrix_name(ts, {
            pfx + "head", "head", pfx + "lm_head", "lm_head", "model.lm_head"
        });
        if (!head_name.empty()) {
            const bool shard_lm = (tp_ws > 1u) && ((vocab_size % (16u * tp_ws)) == 0u) &&
                                  !ts.has(head_name + ".trellis");
            e->lm_head_sharded_b16 = shard_lm;
            if (!load_matrix(ts, head_name, vocab_size, hidden_size,
                             shard_lm ? 3u : 0u, shard_lm ? tp_rank : 0u, shard_lm ? tp_ws : 1u,
                             BE_WEIGHT_NATIVE, e->lm_head, tot_bytes, false)) {
                fprintf(stderr, "[ds41] Failed to load LM head %s\n", head_name.c_str());
                free_gpu();
                return false;
            }
        } else {
            e->tie_embeddings = true;
        }

        /* 4. RoPE inverse frequencies (L0..1 std theta=10000; L2..39 YaRN theta=160000 f=16) */
        {
            float h_std[kRopeHalfDim]{};
            float h_yarn[kRopeHalfDim]{};
            ds41_build_std_inv_freq(h_std);
            ds41_build_yarn_inv_freq(h_yarn);
            const size_t rb = sizeof(float) * kRopeHalfDim;
            if (cudaMalloc(&d_std_inv_freq, rb) != cudaSuccess ||
                cudaMalloc(&d_yarn_inv_freq, rb) != cudaSuccess) {
                free_gpu();
                return false;
            }
            cudaMemcpy(d_std_inv_freq,  h_std,  rb, cudaMemcpyHostToDevice);
            cudaMemcpy(d_yarn_inv_freq, h_yarn, rb, cudaMemcpyHostToDevice);
            tot_bytes += 2ULL * rb;
        }

        /* 5. Allocate 4 Shared KV Compressor Pools ({L2,L8,L14} ratio=2; {L20} ratio=1) */
        for (int s = 0; s < kNumKvSources; ++s) {
            KvPool& kp = kv_pools[s];
            kp.source_layer = kKvSourceLayers[s];
            kp.ratio        = kKvCompressRatios[s];
            kp.cap          = (kp.ratio == 2) ? ((max_seq_len + 1u) / 2u + 1u) : max_seq_len;
            kp.comp_len     = 0u;
            kp.has_carry    = 0u;
            if (kp.source_layer >= static_cast<int>(num_layers)) continue;

            if (use_bf16_kv) {
                const size_t kv_b = static_cast<size_t>(kp.cap) * kHeadDim * sizeof(__nv_bfloat16);
                const size_t ik_b = static_cast<size_t>(kp.cap) * kIndexHeadDim * sizeof(__nv_bfloat16);
                if (cudaMalloc(&kp.d_kv_bf16, kv_b) != cudaSuccess ||
                    cudaMalloc(&kp.d_ik_bf16, ik_b) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(kp.d_kv_bf16, 0, kv_b);
                cudaMemset(kp.d_ik_bf16, 0, ik_b);
                kv_tot += kv_b + ik_b;
            } else {
                const size_t kv_b = static_cast<size_t>(kp.cap) * kKvEntryBytes;
                const size_t ik_b = static_cast<size_t>(kp.cap) * kIndexKeyBytes;
                if (cudaMalloc(&kp.d_kv_fp4, kv_b) != cudaSuccess ||
                    cudaMalloc(&kp.d_ik_fp4, ik_b) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(kp.d_kv_fp4, 0, kv_b);
                cudaMemset(kp.d_ik_fp4, 0, ik_b);
                kv_tot += kv_b + ik_b;
            }
            if (kp.ratio == 2) {
                const size_t cb = static_cast<size_t>(kHeadDim) * sizeof(float);
                if (cudaMalloc(&kp.d_carry_ckv,   cb) != cudaSuccess ||
                    cudaMalloc(&kp.d_carry_cgate, cb) != cudaSuccess ||
                    cudaMalloc(&kp.d_carry_pos,   sizeof(int32_t)) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(kp.d_carry_ckv,   0, cb);
                cudaMemset(kp.d_carry_cgate, 0, cb);
                cudaMemset(kp.d_carry_pos,   0, sizeof(int32_t));
                kv_tot += 2ULL * cb + sizeof(int32_t);
            }
        }

        /* 6. Load All 40 Layers (mHC + MLA + SWA-128 + Compressor/Indexer + 384E MoE + Shared Experts) */
        layers.resize(num_layers);
        max_sh_i_len = 0u;
        const uint32_t wmode = e->opts.weight_mode;

        for (uint32_t li = 0; li < num_layers; ++li) {
            Layer& L = layers[li];
            const int ili = static_cast<int>(li);
            L.kv_src     = ds41_kv_source_idx(ili);
            L.ratio      = (ili < kNumLayers) ? kLayerCompressRatio[ili] : ((ili >= 20) ? 1 : 0);
            L.is_kv_src  = ds41_is_kv_source(ili);
            L.is_idx_src = ds41_is_index_source(ili);
            L.uses_yarn  = ds41_layer_uses_yarn(ili);

            const std::string lp = pfx + "layers." + std::to_string(li);

            /* 6a. Norms & 4-stream mHC Hyper-Connections */
            if (!load_vec_bf16_any(ts, {lp + ".attn_norm.weight", lp + ".input_layernorm.weight"}, &L.d_attn_norm_bf16, &tot_bytes) ||
                !load_vec_bf16_any(ts, {lp + ".ffn_norm.weight", lp + ".post_attention_layernorm.weight"}, &L.d_ffn_norm_bf16, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_fn", lp + ".hc_attn_fn.weight", lp + ".hc_attn.fn"}, &L.d_hc_attn_fn, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_scale", lp + ".hc_attn_scale.weight", lp + ".hc_attn.scale"}, &L.d_hc_attn_scale, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_base", lp + ".hc_attn_base.weight", lp + ".hc_attn.base"}, &L.d_hc_attn_base, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_ffn_fn", lp + ".hc_ffn_fn.weight", lp + ".hc_ffn.fn"}, &L.d_hc_ffn_fn, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_ffn_scale", lp + ".hc_ffn_scale.weight", lp + ".hc_ffn.scale"}, &L.d_hc_ffn_scale, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_ffn_base", lp + ".hc_ffn_base.weight", lp + ".hc_ffn.base"}, &L.d_hc_ffn_base, nullptr, &tot_bytes)) {
                fprintf(stderr, "[ds41] Missing mHC/norm tensors on %s\n", lp.c_str());
                free_gpu();
                return false;
            }

            /* 6b. Single-Latent K=V MLA Attention */
            const std::string ap = has_any_matrix(ts, lp + ".attn.wq_a") ? (lp + ".attn")
                                 : (has_any_matrix(ts, lp + ".self_attn.wq_a") ? (lp + ".self_attn") : (lp + ".attn"));

            if (!load_matrix_any(ts, {ap + ".wq_a", ap + ".q_a_proj"}, q_lora, hidden_size, 0u, 0u, 1u, wmode, L.wq_a, tot_bytes) ||
                !load_vec_f32_any(ts, {ap + ".q_norm.weight", ap + ".q_a_layernorm.weight"}, &L.d_q_norm, nullptr, &tot_bytes) ||
                !load_matrix_any(ts, {ap + ".wq_b", ap + ".q_b_proj"}, num_heads * head_dim, q_lora, 1u, tp_rank, tp_ws, wmode, L.wq_b, tot_bytes) ||
                !load_matrix_any(ts, {ap + ".wkv", ap + ".kv_proj"}, head_dim, hidden_size, 0u, 0u, 1u, wmode, L.wkv, tot_bytes) ||
                !load_vec_f32_any(ts, {ap + ".kv_norm.weight", ap + ".kv_a_layernorm.weight"}, &L.d_kv_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[ds41] Missing MLA Q/KV weights on %s\n", ap.c_str());
                free_gpu();
                return false;
            }
            precompute_affine_sw(e, L.wq_a);
            precompute_affine_sw(e, L.wq_b);
            precompute_affine_sw(e, L.wkv);

            if (!load_vec_f32_any(ts, {ap + ".attn_sink", ap + ".attn_sink.weight", ap + ".sinks"},
                                  &L.d_attn_sink, nullptr, &tot_bytes, tp_rank * h_loc, h_loc)) {
                /* Safe fallback if a synthetic checkpoint omits attn_sink: -1e20f disables virtual sink */
                std::vector<float> no_sink(h_loc, -1.0e20f);
                if (cudaMalloc(&L.d_attn_sink, static_cast<size_t>(h_loc) * sizeof(float)) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemcpy(L.d_attn_sink, no_sink.data(), static_cast<size_t>(h_loc) * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += static_cast<size_t>(h_loc) * sizeof(float);
            }

            /* Grouped wo_a [o_groups * o_lora, o_group_in] row-sharded -> G_loc * o_lora rows */
            const std::string wo_a_name = find_matrix_name(ts, {ap + ".wo_a", lp + ".wo_a"});
            if (wo_a_name.empty()) {
                fprintf(stderr, "[ds41] Missing wo_a on %s\n", ap.c_str());
                free_gpu();
                return false;
            }
            uint64_t wo_a_bytes = 0;
            if (!load_matrix(ts, wo_a_name, o_groups * o_lora, o_group_in, 1u, tp_rank, tp_ws,
                             wmode, L.wo_a, wo_a_bytes, true)) {
                fprintf(stderr, "[ds41] Failed to load wo_a %s\n", wo_a_name.c_str());
                free_gpu();
                return false;
            }
            if (L.wo_a.kind == MAT_BF16 || L.wo_a.kind == MAT_MXFP8) {
                tot_bytes += wo_a_bytes;
            } else {
                /* Non-BF16/MXFP8 codec: reload per-group BeMatrix slices for universal run_linear dispatch */
                L.wo_a.free_gpu();
                L.wo_a_grp.resize(g_loc);
                for (uint32_t g = 0u; g < g_loc; ++g) {
                    const uint32_t r0 = (tp_rank * g_loc + g) * o_lora;
                    if (!load_matrix(ts, wo_a_name, o_lora, o_group_in, 0u, 0u, 1u,
                                     wmode, L.wo_a_grp[g], tot_bytes, true, r0)) {
                        fprintf(stderr, "[ds41] Failed to load wo_a group %u of %s\n", g, wo_a_name.c_str());
                        free_gpu();
                        return false;
                    }
                    precompute_affine_sw(e, L.wo_a_grp[g]);
                }
            }

            /* Column-sharded wo_b [D, o_groups * o_lora] -> G_loc * o_lora cols */
            if (!load_matrix_any(ts, {ap + ".wo_b", lp + ".wo_b"}, hidden_size, o_groups * o_lora,
                                 2u, tp_rank, tp_ws, wmode, L.wo_b, tot_bytes, true)) {
                fprintf(stderr, "[ds41] Missing wo_b on %s\n", ap.c_str());
                free_gpu();
                return false;
            }
            precompute_affine_sw(e, L.wo_b);

            /* Per-layer SWA-128 Ring Buffer [128, 512] BF16 (128 KiB/layer = 5 MiB total) */
            const size_t swa_bytes = static_cast<size_t>(kSwaWindow) * head_dim * sizeof(__nv_bfloat16);
            if (cudaMalloc(&L.d_swa_ring, swa_bytes) != cudaSuccess) {
                free_gpu();
                return false;
            }
            cudaMemset(L.d_swa_ring, 0, swa_bytes);
            kv_tot += swa_bytes;

            /* 6c. KV Compressor source weights (L in {2, 8, 14, 20}) */
            if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
                KvPool& kp = kv_pools[L.kv_src];
                const std::string cp = (ts.has(ap + ".compressor.norm.weight") || has_any_matrix(ts, ap + ".compressor.wkv"))
                                       ? (ap + ".compressor") : (lp + ".compressor");
                const std::string ip = (has_any_matrix(ts, ap + ".indexer.wk") || has_any_matrix(ts, ap + ".indexer.wq_b"))
                                       ? (ap + ".indexer") : (lp + ".indexer");

                if (!load_vec_bf16_any(ts, {cp + ".norm.weight", cp + ".norm"}, &kp.d_comp_norm_bf16, &tot_bytes) ||
                    !load_matrix_any(ts, {cp + ".wkv"}, head_dim, hidden_size, 0u, 0u, 1u, wmode, kp.comp_wkv, tot_bytes)) {
                    fprintf(stderr, "[ds41] Missing KV compressor weights on %s\n", cp.c_str());
                    free_gpu();
                    return false;
                }
                precompute_affine_sw(e, kp.comp_wkv);

                if (kp.ratio == 2) {
                    if (!load_matrix_any(ts, {cp + ".wgate"}, head_dim, hidden_size, 0u, 0u, 1u, wmode, kp.comp_wgate, tot_bytes)) {
                        fprintf(stderr, "[ds41] Missing ratio=2 compressor.wgate on %s\n", cp.c_str());
                        free_gpu();
                        return false;
                    }
                    precompute_affine_sw(e, kp.comp_wgate);
                }

                if (!load_matrix_as_bf16(ts, {ip + ".wk"}, kIndexHeadDim, head_dim, &kp.d_idx_wk_bf16, tot_bytes, e->stream) ||
                    !load_vec_bf16_any(ts, {ip + ".k_norm.weight", ip + ".k_norm"}, &kp.d_idx_k_norm_bf16, &tot_bytes)) {
                    fprintf(stderr, "[ds41] Missing indexer.wk / k_norm on %s\n", ip.c_str());
                    free_gpu();
                    return false;
                }
            }

            /* 6d. CSA2/DSA Indexer Query source weights (L in {2,8,14,20,24,28,32,36}) */
            if (L.is_idx_src) {
                const std::string ip = (has_any_matrix(ts, ap + ".indexer.wq_b") || has_any_matrix(ts, ap + ".indexer.weights_proj"))
                                       ? (ap + ".indexer") : (lp + ".indexer");
                if (!load_matrix_any(ts, {ip + ".wq_b"}, kIndexHeads * kIndexHeadDim, q_lora,
                                     0u, 0u, 1u, wmode, L.idx_wq_b, tot_bytes) ||
                    !load_matrix_any(ts, {ip + ".weights_proj"}, kIndexHeads, hidden_size,
                                     0u, 0u, 1u, wmode, L.idx_weights_proj, tot_bytes)) {
                    fprintf(stderr, "[ds41] Missing indexer.wq_b / weights_proj on %s\n", ip.c_str());
                    free_gpu();
                    return false;
                }
                precompute_affine_sw(e, L.idx_wq_b);
                precompute_affine_sw(e, L.idx_weights_proj);
            }

            /* 6e. 384E Top-6 MoE + Shared Experts (Asymmetric H128 TP=4 Sharding) */
            const std::string mp = (has_any_matrix(ts, lp + ".ffn.gate") || has_any_matrix(ts, lp + ".ffn.router") ||
                                    has_any_matrix(ts, lp + ".ffn.shared_experts.w1"))
                                   ? (lp + ".ffn")
                                   : (has_any_matrix(ts, lp + ".mlp.gate") || has_any_matrix(ts, lp + ".mlp.router")
                                      ? (lp + ".mlp") : (lp + ".feed_forward"));

            /* Router: allow_bias=false! Bias is applied POST sqrt(softplus(z)) inside ROUTE_SQRTSOFTPLUS_BIAS_TOPK! */
            if (!load_matrix_any(ts, {mp + ".gate", mp + ".router"}, num_experts, hidden_size,
                                 0u, 0u, 1u, BE_WEIGHT_NATIVE, L.moe_router, tot_bytes, /*allow_bias=*/false)) {
                fprintf(stderr, "[ds41] Missing MoE router on %s\n", mp.c_str());
                free_gpu();
                return false;
            }
            load_vec_f32_any(ts, {
                mp + ".gate.bias",
                mp + ".gate.e_score_correction_bias",
                mp + ".gate.expert_bias",
                mp + ".expert_bias",
                mp + ".router.bias",
                mp + ".router_bias"
            }, &L.d_router_bias, nullptr, &tot_bytes);
            load_vec_f32_any(ts, {
                mp + ".gate.bias_vl",
                mp + ".gate.vl_bias",
                mp + ".gate.e_score_correction_bias_vl",
                mp + ".expert_bias_vl"
            }, &L.d_router_bias_vl, nullptr, &tot_bytes);

            /* 3D Stacked Experts (JANGT / JANGH2 / Affine / fused gate_up / per-expert NVFP4)
             * Supports BOTH default asymmetric H128 TP=4 ({640,640,512,512}) AND optional EP=4 (96E/rank)! */
            const uint32_t e_load_start = ep_start;
            const uint32_t e_load_cnt   = ep_end - ep_start;
            bool ok_moe = false;
            auto try_stacked_triple = [&](const std::string& g_pfx, const std::string& u_pfx, const std::string& d_pfx) -> bool {
                if (!load_moe3d_stacked_proj(ts, g_pfx, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                             hidden_size, 0u, hidden_size, L.exp_gate, tot_bytes)) return false;
                if (!load_moe3d_stacked_proj(ts, u_pfx, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                             hidden_size, 0u, hidden_size, L.exp_up, tot_bytes)) {
                    L.exp_gate.free_gpu();
                    return false;
                }
                if (!load_moe3d_stacked_proj(ts, d_pfx, e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                             moe_inter, moe_i_start, moe_i_len, L.exp_down, tot_bytes)) {
                    L.exp_gate.free_gpu(); L.exp_up.free_gpu();
                    return false;
                }
                return true;
            };

            ok_moe = try_stacked_triple(mp + ".experts.gate_proj", mp + ".experts.up_proj", mp + ".experts.down_proj");
            if (!ok_moe) {
                ok_moe = try_stacked_triple(mp + ".experts.w1", mp + ".experts.w3", mp + ".experts.w2");
            }
            if (!ok_moe) {
                ok_moe = try_stacked_triple(mp + ".switch_mlp.gate_proj", mp + ".switch_mlp.up_proj", mp + ".switch_mlp.down_proj");
            }
            if (!ok_moe) {
                const std::string fgu = mp + ".experts.gate_up_proj";
                if (load_moe3d_fused_gu(ts, fgu, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                        hidden_size, L.exp_gate, L.exp_up, L.shared_gu_alloc, tot_bytes)) {
                    if (load_moe3d_stacked_proj(ts, mp + ".experts.down_proj", e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                                moe_inter, moe_i_start, moe_i_len, L.exp_down, tot_bytes)) {
                        ok_moe = true;
                    } else {
                        L.exp_gate.free_gpu();
                        if (!L.shared_gu_alloc) L.exp_up.free_gpu();
                        L.exp_up = Moe3DProj{};
                        L.shared_gu_alloc = false;
                    }
                }
            }
            if (!ok_moe) {
                /* Per-expert NVFP4 safetensors fallback (CyberSeek-1214 NVFP4 layout) */
                const std::string epfx = mp + ".experts";
                const bool use_w123 = ts.has(epfx + ".0.w1.weight_packed");
                const std::string gn = use_w123 ? "w1" : "gate_proj";
                const std::string un = use_w123 ? "w3" : "up_proj";
                const std::string dn = use_w123 ? "w2" : "down_proj";
                if (load_moe3d_nvfp4_experts(ts, epfx, gn, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                             hidden_size, 0u, hidden_size, L.exp_gate, tot_bytes) &&
                    load_moe3d_nvfp4_experts(ts, epfx, un, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                             hidden_size, 0u, hidden_size, L.exp_up, tot_bytes) &&
                    load_moe3d_nvfp4_experts(ts, epfx, dn, e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                             moe_inter, moe_i_start, moe_i_len, L.exp_down, tot_bytes)) {
                    ok_moe = true;
                }
            }
            if (!ok_moe) {
                fprintf(stderr, "[ds41] Failed to load 384E MoE experts on %s (i_start=%u i_len=%u)\n",
                        mp.c_str(), moe_i_start, moe_i_len);
                free_gpu();
                return false;
            }

            /* Shared Experts: shared_experts.{w1,w3,w2} or {gate_proj,up_proj,down_proj} with exact H128 slice */
            const std::string sh_g = find_matrix_name(ts, {
                mp + ".shared_experts.w1", mp + ".shared_experts.gate_proj",
                mp + ".shared_expert.w1",  mp + ".shared_expert.gate_proj"
            });
            const std::string sh_u = find_matrix_name(ts, {
                mp + ".shared_experts.w3", mp + ".shared_experts.up_proj",
                mp + ".shared_expert.w3",  mp + ".shared_expert.up_proj"
            });
            const std::string sh_d = find_matrix_name(ts, {
                mp + ".shared_experts.w2", mp + ".shared_experts.down_proj",
                mp + ".shared_expert.w2",  mp + ".shared_expert.down_proj"
            });
            if (!sh_g.empty() && !sh_u.empty() && !sh_d.empty()) {
                const uint32_t sh_full_i = probe_mat_rows(ts, sh_g, moe_inter);
                uint32_t sh_start = 0u, sh_len = 0u;
                if (!compute_inter_slice(sh_full_i, tp_rank, tp_ws, sh_start, sh_len)) {
                    fprintf(stderr, "[ds41] Failed to compute shared_experts slice for I=%u rank=%u/%u\n",
                            sh_full_i, tp_rank, tp_ws);
                    free_gpu();
                    return false;
                }
                if (!load_matrix(ts, sh_g, sh_len, hidden_size, 0u, 0u, 1u, wmode, L.shared_gate, tot_bytes, true, sh_start) ||
                    !load_matrix(ts, sh_u, sh_len, hidden_size, 0u, 0u, 1u, wmode, L.shared_up,   tot_bytes, true, sh_start) ||
                    !load_matrix(ts, sh_d, hidden_size, sh_full_i, 0u, 0u, 1u, wmode, L.shared_down, tot_bytes,
                                 /*allow_bias=*/(tp_rank == 0u), 0u, {}, sh_start, sh_len)) {
                    fprintf(stderr, "[ds41] Failed to load shared_experts on %s (start=%u len=%u)\n",
                            mp.c_str(), sh_start, sh_len);
                    free_gpu();
                    return false;
                }
                precompute_affine_sw(e, L.shared_gate);
                precompute_affine_sw(e, L.shared_up);
                precompute_affine_sw(e, L.shared_down);
                L.has_shared_expert = true;
                L.sh_i_len          = sh_len;
                if (sh_len > max_sh_i_len) max_sh_i_len = sh_len;
            }
        }

        /* 7. Optional Engram Conditional Memory (L=1, 14) */
        try_load_engram(e, ts, pfx, mpath, tot_bytes);

        /* 8. Summarize Quantization for e->info.quant_summary */
        if (!layers.empty()) {
            const auto& L0 = layers[0];
            const char* attn_q = (L0.wo_a.kind == MAT_MXFP8) ? "MXFP8"
                               : (L0.wo_a.kind == MAT_BF16)  ? "BF16"
                               : (L0.wq_b.kind == MAT_JANGT) ? "JANGT"
                               : (L0.wq_b.kind == MAT_JANGH2)? "JANGH2"
                               : (L0.wq_b.kind == MAT_JANG_AFFINE) ? "Affine" : "Mixed";
            if (L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGT) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-JANGT(%.1fb)+%s%s", 0.5 * static_cast<double>(L0.exp_gate.bits),
                         attn_q, engram_active ? "+Engram" : "");
            } else if (L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-JANGH2(%ub)+%s%s", L0.exp_gate.bits,
                         attn_q, engram_active ? "+Engram" : "");
            } else if (L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-NVFP4+%s%s", attn_q, engram_active ? "+Engram" : "");
            } else if (L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_AFFINE) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-Affine(%ub)+%s%s", L0.exp_gate.bits,
                         attn_q, engram_active ? "+Engram" : "");
            } else {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "DS4.1-%s", attn_q);
            }
        }

        cudaStreamSynchronize(e->stream);
        loaded = true;
        return true;
    }

    /* ========================================================================
     * Public API: reset_state()
     * ======================================================================== */
    void reset_state(be_engine* e) {
        using namespace bloodengine::spark::ds41;
        if (!loaded) return;
        cudaStream_t st = e ? e->stream : nullptr;

        for (int s = 0; s < kNumKvSources; ++s) {
            KvPool& kp = kv_pools[s];
            kp.comp_len  = 0u;
            kp.has_carry = 0u;
            if (kp.d_carry_ckv)   cudaMemsetAsync(kp.d_carry_ckv,   0, static_cast<size_t>(kHeadDim) * sizeof(float), st);
            if (kp.d_carry_cgate) cudaMemsetAsync(kp.d_carry_cgate, 0, static_cast<size_t>(kHeadDim) * sizeof(float), st);
            if (kp.d_carry_pos)   cudaMemsetAsync(kp.d_carry_pos,   0, sizeof(int32_t), st);
        }
        const size_t swa_bytes = static_cast<size_t>(kSwaWindow) * head_dim * sizeof(__nv_bfloat16);
        for (auto& L : layers) {
            if (L.d_swa_ring) cudaMemsetAsync(L.d_swa_ring, 0, swa_bytes, st);
        }
        engram_hist_prev3[0] = static_cast<int32_t>(engram_pad_id);
        engram_hist_prev3[1] = static_cast<int32_t>(engram_pad_id);
        engram_hist_prev3[2] = static_cast<int32_t>(engram_pad_id);
        if (st) cudaStreamSynchronize(st);
    }

    /* ========================================================================
     * Public API: free_gpu()
     * ======================================================================== */
    void free_gpu() {
        using namespace bloodengine::spark::ds41;

        free_runtime_scratch();
        frontier_free_moe3d_scratch(moe_sc);
        moe_cap_rg = moe_cap_ru = moe_cap_act = moe_cap_ar = moe_cap_ut = moe_cap_ids = 0;
        close_engram();

        if (d_final_norm_bf16) { cudaFree(d_final_norm_bf16); d_final_norm_bf16 = nullptr; }
        if (d_std_inv_freq)    { cudaFree(d_std_inv_freq);    d_std_inv_freq    = nullptr; }
        if (d_yarn_inv_freq)   { cudaFree(d_yarn_inv_freq);   d_yarn_inv_freq   = nullptr; }

        for (int s = 0; s < kNumKvSources; ++s) {
            KvPool& kp = kv_pools[s];
            if (kp.d_comp_norm_bf16)  { cudaFree(kp.d_comp_norm_bf16);  kp.d_comp_norm_bf16  = nullptr; }
            if (kp.d_idx_wk_bf16)     { cudaFree(kp.d_idx_wk_bf16);     kp.d_idx_wk_bf16     = nullptr; }
            if (kp.d_idx_k_norm_bf16) { cudaFree(kp.d_idx_k_norm_bf16); kp.d_idx_k_norm_bf16 = nullptr; }
            kp.comp_wkv.free_gpu();
            kp.comp_wgate.free_gpu();
            if (kp.d_kv_bf16)     { cudaFree(kp.d_kv_bf16);     kp.d_kv_bf16     = nullptr; }
            if (kp.d_kv_fp4)      { cudaFree(kp.d_kv_fp4);      kp.d_kv_fp4      = nullptr; }
            if (kp.d_ik_bf16)     { cudaFree(kp.d_ik_bf16);     kp.d_ik_bf16     = nullptr; }
            if (kp.d_ik_fp4)      { cudaFree(kp.d_ik_fp4);      kp.d_ik_fp4      = nullptr; }
            if (kp.d_carry_ckv)   { cudaFree(kp.d_carry_ckv);   kp.d_carry_ckv   = nullptr; }
            if (kp.d_carry_cgate) { cudaFree(kp.d_carry_cgate); kp.d_carry_cgate = nullptr; }
            if (kp.d_carry_pos)   { cudaFree(kp.d_carry_pos);   kp.d_carry_pos   = nullptr; }
            kp.cap = kp.comp_len = kp.has_carry = 0u;
        }

        for (auto& L : layers) {
            if (L.d_attn_norm_bf16) { cudaFree(L.d_attn_norm_bf16); L.d_attn_norm_bf16 = nullptr; }
            if (L.d_ffn_norm_bf16)  { cudaFree(L.d_ffn_norm_bf16);  L.d_ffn_norm_bf16  = nullptr; }
            if (L.d_hc_attn_fn)     { cudaFree(L.d_hc_attn_fn);     L.d_hc_attn_fn     = nullptr; }
            if (L.d_hc_attn_scale)  { cudaFree(L.d_hc_attn_scale);  L.d_hc_attn_scale  = nullptr; }
            if (L.d_hc_attn_base)   { cudaFree(L.d_hc_attn_base);   L.d_hc_attn_base   = nullptr; }
            if (L.d_hc_ffn_fn)      { cudaFree(L.d_hc_ffn_fn);      L.d_hc_ffn_fn      = nullptr; }
            if (L.d_hc_ffn_scale)   { cudaFree(L.d_hc_ffn_scale);   L.d_hc_ffn_scale   = nullptr; }
            if (L.d_hc_ffn_base)    { cudaFree(L.d_hc_ffn_base);    L.d_hc_ffn_base    = nullptr; }
            L.wq_a.free_gpu(); L.wq_b.free_gpu(); L.wkv.free_gpu(); L.wo_a.free_gpu(); L.wo_b.free_gpu();
            for (auto& wg : L.wo_a_grp) wg.free_gpu();
            L.wo_a_grp.clear();
            if (L.d_q_norm)         { cudaFree(L.d_q_norm);         L.d_q_norm         = nullptr; }
            if (L.d_kv_norm)        { cudaFree(L.d_kv_norm);        L.d_kv_norm        = nullptr; }
            if (L.d_attn_sink)      { cudaFree(L.d_attn_sink);      L.d_attn_sink      = nullptr; }
            if (L.d_swa_ring)       { cudaFree(L.d_swa_ring);       L.d_swa_ring       = nullptr; }
            L.idx_wq_b.free_gpu();
            L.idx_weights_proj.free_gpu();
            L.moe_router.free_gpu();
            if (L.d_router_bias)    { cudaFree(L.d_router_bias);    L.d_router_bias    = nullptr; }
            if (L.d_router_bias_vl) { cudaFree(L.d_router_bias_vl); L.d_router_bias_vl = nullptr; }
            L.exp_gate.free_gpu();
            if (!L.shared_gu_alloc) L.exp_up.free_gpu();
            L.exp_up = Moe3DProj{};
            L.exp_down.free_gpu();
            L.shared_gate.free_gpu();
            L.shared_up.free_gpu();
            L.shared_down.free_gpu();
        }
        layers.clear();
        loaded = false;
    }

    /* ========================================================================
     * Public API: forward_rows()
     * ======================================================================== */
    bool forward_rows(be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
                      uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        if (!loaded || !e || !d_ids || M == 0u) return false;
        if (!ensure_scratch(M)) return false;

        uint32_t eff_start_pos = start_pos;
        if (d_start_pos != nullptr) {
            int32_t sp = 0;
            cudaStreamSynchronize(e->stream);
            cudaMemcpy(&sp, d_start_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);
            eff_start_pos = (sp >= 0) ? static_cast<uint32_t>(sp) : 0u;
        }
        if (eff_start_pos == 0u) {
            for (int s = 0; s < kNumKvSources; ++s) {
                kv_pools[s].comp_len  = 0u;
                kv_pools[s].has_carry = 0u;
            }
            engram_hist_prev3[0] = static_cast<int32_t>(engram_pad_id);
            engram_hist_prev3[1] = static_cast<int32_t>(engram_pad_id);
            engram_hist_prev3[2] = static_cast<int32_t>(engram_pad_id);
        }

        const uint32_t D = hidden_size;
        const size_t   MD = static_cast<size_t>(M) * D;
        const unsigned grid_md = static_cast<unsigned>((MD + 255ULL) / 256ULL);

        /* Prepare host tokens & optional image-token mask (only when Engram or VL bias is present) */
        const int32_t* tok_host = h_ids;
        bool any_vl_bias = false;
        for (const auto& L : layers) {
            if (L.d_router_bias_vl != nullptr) { any_vl_bias = true; break; }
        }
        if ((engram_active || any_vl_bias) && tok_host == nullptr) {
            h_tok_stage.resize(M);
            cudaStreamSynchronize(e->stream);
            cudaMemcpy(h_tok_stage.data(), d_ids, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost);
            tok_host = h_tok_stage.data();
        }
        bool any_img_tok = false;
        const uint8_t* d_is_img_ptr = nullptr;
        if (tok_host != nullptr && (engram_active || any_vl_bias)) {
            for (uint32_t m = 0u; m < M; ++m) {
                if (tok_host[m] == kEngramImgTokenId) { any_img_tok = true; break; }
            }
            if (any_img_tok) {
                if (!ensure_is_img_scratch(M)) return false;
                h_is_img_stage.resize(M);
                for (uint32_t m = 0u; m < M; ++m) {
                    h_is_img_stage[m] = (tok_host[m] == kEngramImgTokenId) ? 1u : 0u;
                }
                cudaMemcpyAsync(d_is_img, h_is_img_stage.data(), M * sizeof(uint8_t),
                                cudaMemcpyHostToDevice, e->stream);
                d_is_img_ptr = d_is_img;
            }
        }

        /* 1. Token Embedding Lookup -> 4-Stream mHC Init (H[0..3]=emb, prev_pre={1,0,0,0}) */
        e->prof_mark(be_engine::PB_EMBED);
        const dim3 emb_grid((D + 255u) / 256u, M);
        if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
            k_eng_embed_affine<<<emb_grid, 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                d_ids, d_x_norm_f32, M, D,
                e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, 1.0f);
        } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
            k_eng_embed_fp4_micro<<<emb_grid, 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_x_norm_f32, M, D,
                e->embed_tokens.bits, e->embed_tokens.global_mult, 1.0f);
        } else if (e->embed_tokens.kind == MAT_MXFP8) {
            k_ds41_rt_embed_mxfp8<<<emb_grid, 256, 0, e->stream>>>(
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_x_norm_f32, M, D, 1.0f);
        } else {
            const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                              : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
            k_eng_embed_dense<<<emb_grid, 256, 0, e->stream>>>(
                e->embed_tokens.d_w, d_ids, d_x_norm_f32, M, D, dt, 1.0f);
        }
        k_eng_f32_to_bf16<<<grid_md, 256, 0, e->stream>>>(d_x_norm_f32, d_x_norm_bf16, MD);
        float* cur_pre  = d_pre_a;
        float* next_pre = d_pre_b;
        launch_ds41_init_4stream(d_x_norm_bf16, d_h4, cur_pre, static_cast<int>(M), static_cast<int>(D), e->stream);
        e->cur_launches += 3u;

        bool l20_cands_valid = false;

        /* 2. 40-Layer Forward Pass */
        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];

            /* 2a. Optional Engram Conditional Memory on L=1, 14 (updates 4-stream H in-place) */
            if (engram_active) {
                if (li == static_cast<uint32_t>(kEngramLayers[0])) {
                    if (!apply_engram_layer(e, 0, tok_host, M, d_is_img_ptr)) return false;
                } else if (li == static_cast<uint32_t>(kEngramLayers[1])) {
                    if (!apply_engram_layer(e, 1, tok_host, M, d_is_img_ptr)) return false;
                }
            }

            /* ----------------------------------------------------------------
             * 2b. ATTENTION SUBLAYER (mHC collapse + Sinkhorn20 -> MLA -> mHC post-combine)
             * ---------------------------------------------------------------- */
            e->prof_mark(be_engine::PB_NORM_HC);
            launch_ds41_mhc_collapse_norm(
                d_h4, cur_pre, L.d_attn_norm_bf16, d_x_norm_bf16, nullptr,
                static_cast<int>(M), static_cast<int>(D), rms_eps, e->stream);
            k_eng_bf16_to_f32<<<grid_md, 256, 0, e->stream>>>(d_x_norm_bf16, d_x_norm_f32, MD);
            e->cur_launches += 2u;
            run_mhc_sinkhorn20(e, d_h4, L.d_hc_attn_fn, L.d_hc_attn_scale, L.d_hc_attn_base,
                               next_pre, d_post, d_comb, M);

            /* Q & Single-Latent KV projections + RMSNorm(1e-20) + Forward trailing-64 RoPE
             * At M<=16: fuse all MXFP8 projections sharing d_x_norm_f32 into ONE 128-bit streaming launch! */
            e->prof_mark(be_engine::PB_QKV);
            const float* layer_inv_freq = L.uses_yarn ? d_yarn_inv_freq : d_std_inv_freq;
            invalidate_fp8_x_cache(e);
            const bool can_fast_qkv_mxfp8 = (M <= 16u && ds41_is_fast_mxfp8(L.wq_a) && ds41_is_fast_mxfp8(L.wkv));
            if (can_fast_qkv_mxfp8) {
                Ds41Mxfp8MultiParams mp{};
                ds41_add_mxfp8_proj(mp, L.wq_a, d_q_lora_f32);
                ds41_add_mxfp8_proj(mp, L.wkv,  d_kv_f32);
                const bool has_kv_src = (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources);
                const bool fuse_ckv   = has_kv_src && ds41_is_fast_mxfp8(kv_pools[L.kv_src].comp_wkv);
                const bool fuse_cg    = has_kv_src && (kv_pools[L.kv_src].ratio == 2) && ds41_is_fast_mxfp8(kv_pools[L.kv_src].comp_wgate);
                const bool fuse_iw    = L.is_idx_src && ds41_is_fast_mxfp8(L.idx_weights_proj);
                /* Use non-aliasing slices of d_tmp_d_f32 (M * 5120 >= M * 1024) for fused comp_wkv & comp_wgate! */
                float* d_ckv_f32_tmp   = d_tmp_d_f32;
                float* d_cgate_f32_tmp = d_tmp_d_f32 + static_cast<size_t>(M) * head_dim;
                if (fuse_ckv) ds41_add_mxfp8_proj(mp, kv_pools[L.kv_src].comp_wkv,   d_ckv_f32_tmp);
                if (fuse_cg)  ds41_add_mxfp8_proj(mp, kv_pools[L.kv_src].comp_wgate, d_cgate_f32_tmp);
                if (fuse_iw)  ds41_add_mxfp8_proj(mp, L.idx_weights_proj,            d_iw_f32);
                launch_ds41_mxfp8_multi_gemv(mp, d_x_norm_f32, static_cast<int>(M), static_cast<int>(D), e->stream);
                e->cur_launches++;

                if (has_kv_src) {
                    KvPool& kp = kv_pools[L.kv_src];
                    const size_t mkv = static_cast<size_t>(M) * head_dim;
                    const unsigned g_kv = static_cast<unsigned>((mkv + 255ULL) / 256ULL);
                    if (!fuse_ckv) run_linear(e, kp.comp_wkv, d_x_norm_f32, d_ckv_f32_tmp, M, true);
                    k_eng_f32_to_bf16<<<g_kv, 256, 0, e->stream>>>(d_ckv_f32_tmp, d_ckv_bf16, mkv);
                    e->cur_launches++;
                    if (kp.ratio == 2) {
                        if (!fuse_cg) run_linear(e, kp.comp_wgate, d_x_norm_f32, d_cgate_f32_tmp, M, true);
                        k_eng_f32_to_bf16<<<g_kv, 256, 0, e->stream>>>(d_cgate_f32_tmp, d_cgate_bf16, mkv);
                        e->cur_launches++;
                    }
                }
                if (L.is_idx_src) {
                    if (!fuse_iw) run_linear(e, L.idx_weights_proj, d_x_norm_f32, d_iw_f32, M, true);
                    const size_t miw = static_cast<size_t>(M) * kIndexHeads;
                    k_eng_f32_to_bf16<<<static_cast<unsigned>((miw + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_iw_f32, d_iw_bf16, miw);
                    e->cur_launches++;
                }
            } else {
                run_linear(e, L.wq_a, d_x_norm_f32, d_q_lora_f32, M, true);
                run_linear(e, L.wkv,  d_x_norm_f32, d_kv_f32,     M, true);

                /* KV Compressor projection (uses same d_x_norm_f32 -> reuses fp8_pf x-cache!) */
                if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
                    KvPool& kp = kv_pools[L.kv_src];
                    const size_t mkv = static_cast<size_t>(M) * head_dim;
                    const unsigned g_kv = static_cast<unsigned>((mkv + 255ULL) / 256ULL);
                    run_linear(e, kp.comp_wkv, d_x_norm_f32, d_tmp_d_f32, M, true);
                    k_eng_f32_to_bf16<<<g_kv, 256, 0, e->stream>>>(d_tmp_d_f32, d_ckv_bf16, mkv);
                    e->cur_launches++;
                    if (kp.ratio == 2) {
                        run_linear(e, kp.comp_wgate, d_x_norm_f32, d_tmp_d_f32, M, true);
                        k_eng_f32_to_bf16<<<g_kv, 256, 0, e->stream>>>(d_tmp_d_f32, d_cgate_bf16, mkv);
                        e->cur_launches++;
                    }
                }
                /* Indexer weights_proj (also reads d_x_norm_f32!) */
                if (L.is_idx_src) {
                    run_linear(e, L.idx_weights_proj, d_x_norm_f32, d_iw_f32, M, true);
                    const size_t miw = static_cast<size_t>(M) * kIndexHeads;
                    k_eng_f32_to_bf16<<<static_cast<unsigned>((miw + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_iw_f32, d_iw_bf16, miw);
                    e->cur_launches++;
                }
            }

            /* q_norm [1280] -> wq_b [H_loc*512, 1280] (+ indexer.wq_b [32*128, 1280]) */
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                d_q_lora_f32, L.d_q_norm, d_q_lora_f32, M, q_lora, rms_eps, 0u);
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                d_kv_f32, L.d_kv_norm, d_kv_f32, M, head_dim, rms_eps, 0u);
            const size_t mkv = static_cast<size_t>(M) * head_dim;
            k_eng_f32_to_bf16<<<static_cast<unsigned>((mkv + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                d_kv_f32, d_kv_bf16, mkv);
            e->cur_launches += 3u;

            invalidate_fp8_x_cache(e);
            if (M <= 16u && ds41_is_fast_mxfp8(L.wq_b)) {
                Ds41Mxfp8MultiParams mq{};
                ds41_add_mxfp8_proj(mq, L.wq_b, d_q_f32);
                /* Only fuse idx_wq_b if non-aliasing staging d_tmp_d_f32 can hold M*4096 <= M*5120 (always true!) */
                const bool fuse_iq = L.is_idx_src && ds41_is_fast_mxfp8(L.idx_wq_b) &&
                                     (static_cast<uint32_t>(kIndexHeads * kIndexHeadDim) <= D);
                if (fuse_iq) ds41_add_mxfp8_proj(mq, L.idx_wq_b, d_tmp_d_f32);
                launch_ds41_mxfp8_multi_gemv(mq, d_q_lora_f32, static_cast<int>(M), static_cast<int>(q_lora), e->stream);
                e->cur_launches++;
                const size_t mq_el = static_cast<size_t>(M) * h_loc * head_dim;
                k_eng_f32_to_bf16<<<static_cast<unsigned>((mq_el + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_q_f32, d_q_bf16, mq_el);
                e->cur_launches++;
                if (L.is_idx_src) {
                    const float* iq_src = fuse_iq ? d_tmp_d_f32 : d_q_f32;
                    if (!fuse_iq) run_linear(e, L.idx_wq_b, d_q_lora_f32, d_q_f32, M, true);
                    const size_t miq = static_cast<size_t>(M) * kIndexHeads * kIndexHeadDim;
                    k_eng_f32_to_bf16<<<static_cast<unsigned>((miq + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        iq_src, d_iq_bf16, miq);
                    e->cur_launches++;
                    launch_ds41_rope_tail64(
                        d_iq_bf16, d_yarn_inv_freq, nullptr,
                        static_cast<int>(eff_start_pos), static_cast<int>(M),
                        kIndexHeads, kIndexHeadDim, /*inv=*/0, e->stream);
                    e->cur_launches++;
                }
            } else {
                run_linear(e, L.wq_b, d_q_lora_f32, d_q_f32, M, true);
                const size_t mq = static_cast<size_t>(M) * h_loc * head_dim;
                k_eng_f32_to_bf16<<<static_cast<unsigned>((mq + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_q_f32, d_q_bf16, mq);
                e->cur_launches++;

                if (L.is_idx_src) {
                    run_linear(e, L.idx_wq_b, d_q_lora_f32, d_q_f32, M, true);
                    const size_t miq = static_cast<size_t>(M) * kIndexHeads * kIndexHeadDim;
                    k_eng_f32_to_bf16<<<static_cast<unsigned>((miq + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_q_f32, d_iq_bf16, miq);
                    e->cur_launches++;
                    launch_ds41_rope_tail64(
                        d_iq_bf16, d_yarn_inv_freq, nullptr,
                        static_cast<int>(eff_start_pos), static_cast<int>(M),
                        kIndexHeads, kIndexHeadDim, /*inv=*/0, e->stream);
                    e->cur_launches++;
                }
            }

            /* Forward trailing-64 interleaved RoPE on Q and single-latent KV */
            launch_ds41_rope_tail64(
                d_q_bf16, layer_inv_freq, nullptr,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                static_cast<int>(h_loc), static_cast<int>(head_dim), /*inv=*/0, e->stream);
            launch_ds41_rope_tail64(
                d_kv_bf16, layer_inv_freq, nullptr,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                1, static_cast<int>(head_dim), /*inv=*/0, e->stream);
            e->cur_launches += 2u;

            /* KV Compression (on KV source layers L2, L8, L14, L20) */
            e->prof_mark(be_engine::PB_ATTN_KV);
            if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
                KvPool& kp = kv_pools[L.kv_src];
                if (kp.ratio == 2) {
                    const uint32_t comp_start   = eff_start_pos / 2u;
                    const uint32_t in_has_carry = (eff_start_pos & 1u);
                    const uint32_t tot_after    = eff_start_pos + M;
                    uint32_t n_out = (in_has_carry + M) / 2u;
                    if (comp_start >= kp.cap) {
                        n_out = 0u;
                    } else if (comp_start + n_out > kp.cap) {
                        n_out = kp.cap - comp_start;
                    }
                    if (n_out > 0u) {
                        launch_ds41_kv_compress_ratio2(
                            d_ckv_bf16, d_cgate_bf16,
                            kp.d_carry_ckv, kp.d_carry_cgate,
                            kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                            d_yarn_inv_freq,
                            kp.d_kv_bf16 ? (kp.d_kv_bf16 + static_cast<size_t>(comp_start) * kHeadDim) : nullptr,
                            kp.d_kv_fp4  ? (kp.d_kv_fp4  + static_cast<size_t>(comp_start) * kKvEntryBytes) : nullptr,
                            kp.d_ik_bf16 ? (kp.d_ik_bf16 + static_cast<size_t>(comp_start) * kIndexHeadDim) : nullptr,
                            kp.d_ik_fp4  ? (kp.d_ik_fp4  + static_cast<size_t>(comp_start) * kIndexKeyBytes) : nullptr,
                            static_cast<int>(comp_start), static_cast<int>(in_has_carry), static_cast<int>(n_out),
                            e->stream);
                        e->cur_launches++;
                    }
                    const uint32_t out_has_carry = (tot_after & 1u);
                    if (out_has_carry != 0u) {
                        k_ds41_kv_save_ratio2_carry<<<1, 256, 0, e->stream>>>(
                            d_ckv_bf16, d_cgate_bf16,
                            kp.d_carry_ckv, kp.d_carry_cgate, kp.d_carry_pos,
                            static_cast<int>(eff_start_pos), static_cast<int>(M));
                        e->cur_launches++;
                    }
                    kp.comp_len  = std::min<uint32_t>(kp.cap, comp_start + n_out);
                    kp.has_carry = out_has_carry;
                } else {
                    const uint32_t comp_start = eff_start_pos;
                    uint32_t n_out = M;
                    if (comp_start >= kp.cap) {
                        n_out = 0u;
                    } else if (comp_start + n_out > kp.cap) {
                        n_out = kp.cap - comp_start;
                    }
                    if (n_out > 0u) {
                        launch_ds41_kv_compress_ratio1(
                            d_ckv_bf16, kp.d_comp_norm_bf16,
                            kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                            d_yarn_inv_freq,
                            kp.d_kv_bf16 ? (kp.d_kv_bf16 + static_cast<size_t>(comp_start) * kHeadDim) : nullptr,
                            kp.d_kv_fp4  ? (kp.d_kv_fp4  + static_cast<size_t>(comp_start) * kKvEntryBytes) : nullptr,
                            kp.d_ik_bf16 ? (kp.d_ik_bf16 + static_cast<size_t>(comp_start) * kIndexHeadDim) : nullptr,
                            kp.d_ik_fp4  ? (kp.d_ik_fp4  + static_cast<size_t>(comp_start) * kIndexKeyBytes) : nullptr,
                            static_cast<int>(comp_start), static_cast<int>(n_out),
                            e->stream);
                        e->cur_launches++;
                    }
                    kp.comp_len  = std::min<uint32_t>(kp.cap, comp_start + n_out);
                    kp.has_carry = 0u;
                }
            }

            /* CSA2/DSA Top-512 Indexer (on index sources {2,8,14,20,24,28,32,36}; reused until next source) */
            const KvPool* active_kp = (L.kv_src >= 0 && L.kv_src < kNumKvSources) ? &kv_pools[L.kv_src] : nullptr;
            const int active_c_len  = active_kp ? static_cast<int>(active_kp->comp_len) : 0;

            if (L.is_idx_src && active_kp != nullptr) {
                if (li == static_cast<uint32_t>(kCandidateSourceLayer)) {
                    if (active_c_len > kCandidateThreshold) {
                        if (!ensure_l20_cand_scratch(M)) return false;
                        launch_ds41_csa2_l20_cand_blocks(
                            d_iq_bf16, d_iw_bf16,
                            active_kp->d_ik_bf16, active_kp->d_ik_fp4,
                            nullptr, d_l20_cand_blocks, d_l20_cand_counts,
                            static_cast<int>(eff_start_pos), static_cast<int>(M), active_c_len, e->stream);
                        e->cur_launches++;
                        l20_cands_valid = true;
                    } else {
                        l20_cands_valid = false;
                    }
                }
                const bool use_l20_cands = (L.kv_src == 3) && l20_cands_valid && (active_c_len > kCandidateThreshold);
                launch_ds41_csa2_score_topk512(
                    d_iq_bf16, d_iw_bf16,
                    active_kp->d_ik_bf16, active_kp->d_ik_fp4,
                    nullptr,
                    use_l20_cands ? d_l20_cand_blocks : nullptr,
                    use_l20_cands ? d_l20_cand_counts : nullptr,
                    d_topk_idx,
                    static_cast<int>(eff_start_pos), static_cast<int>(M),
                    L.ratio, active_c_len, kCandidateTopKBlocks, e->stream);
                e->cur_launches++;
            }

            /* Joint SWA-128 + Top-512 Compressed SDPA + Virtual Sink + Fused Inverse Trailing-64 RoPE!
             *   - M >= 9 && H_loc%16==0: BF16 TC FlashAttention (mma.sync.aligned.m16n8k16, 16x less KV BW!)
             *   - M <= 8 && H_loc%16==0: Multi-CTA TC Split-KV Decode (constant splits per H_loc -> 0-ULP M=1==M>1!)
             *   - Fallback (odd H_loc): scalar SDPA */
            if (M <= 8u && (h_loc & 15u) == 0u && ensure_splitk_scratch(M)) {
                launch_ds41_kv_joint_swa_comp_sdpa_splitk(
                    d_q_bf16, L.d_swa_ring,
                    active_kp ? active_kp->d_kv_bf16 : nullptr,
                    active_kp ? active_kp->d_kv_fp4  : nullptr,
                    (active_kp != nullptr) ? d_topk_idx : nullptr,
                    L.d_attn_sink, layer_inv_freq, nullptr,
                    d_split_o, d_split_m, d_split_l,
                    d_attn_out_bf16,
                    static_cast<int>(eff_start_pos), static_cast<int>(M),
                    static_cast<int>(h_loc), L.ratio, active_c_len,
                    /*swa_is_ring=*/1, d_kv_bf16, e->stream);
                e->cur_launches += 2u;
            } else if ((h_loc & 15u) == 0u) {
                launch_ds41_kv_joint_swa_comp_sdpa_tc(
                    d_q_bf16, L.d_swa_ring,
                    active_kp ? active_kp->d_kv_bf16 : nullptr,
                    active_kp ? active_kp->d_kv_fp4  : nullptr,
                    (active_kp != nullptr) ? d_topk_idx : nullptr,
                    L.d_attn_sink, layer_inv_freq, nullptr,
                    d_attn_out_bf16,
                    static_cast<int>(eff_start_pos), static_cast<int>(M),
                    static_cast<int>(h_loc), L.ratio, active_c_len,
                    /*swa_is_ring=*/1, d_kv_bf16, e->stream);
                e->cur_launches++;
            } else {
                launch_ds41_kv_joint_swa_comp_sdpa(
                    d_q_bf16, L.d_swa_ring,
                    active_kp ? active_kp->d_kv_bf16 : nullptr,
                    active_kp ? active_kp->d_kv_fp4  : nullptr,
                    (active_kp != nullptr) ? d_topk_idx : nullptr,
                    L.d_attn_sink, layer_inv_freq, nullptr,
                    d_attn_out_bf16,
                    static_cast<int>(eff_start_pos), static_cast<int>(M),
                    static_cast<int>(h_loc), L.ratio, active_c_len,
                    /*swa_is_ring=*/1, d_kv_bf16, e->stream);
                e->cur_launches++;
            }
            k_ds41_kv_commit_swa_ring<<<M, 256, 0, e->stream>>>(
                d_kv_bf16, L.d_swa_ring, nullptr, static_cast<int>(eff_start_pos), static_cast<int>(M));
            e->cur_launches++;

            /* Grouped wo_a ([M, G_loc, 4096] -> [M, G_loc, 1024], direct F32 + fused bias at M<=16!) */
            const bool native_wo_a = (L.wo_a.kind == MAT_BF16 || L.wo_a.kind == MAT_MXFP8);
            if (native_wo_a && M <= 16u) {
                launch_ds41_grouped_wo_a(
                    d_attn_out_bf16,
                    (L.wo_a.kind == MAT_BF16)  ? reinterpret_cast<const __nv_bfloat16*>(L.wo_a.d_w) : nullptr,
                    (L.wo_a.kind == MAT_MXFP8) ? reinterpret_cast<const uint8_t*>(L.wo_a.d_w)       : nullptr,
                    (L.wo_a.kind == MAT_MXFP8) ? reinterpret_cast<const uint8_t*>(L.wo_a.d_s)       : nullptr,
                    nullptr,
                    static_cast<int>(M), static_cast<int>(g_loc),
                    static_cast<int>(o_lora), static_cast<int>(o_group_in), e->stream,
                    d_o_mid_f32, L.wo_a.d_bias);
                e->cur_launches++;
            } else {
                if (!ensure_wo_a_grp_scratch(M)) return false;
                const dim3 g_gath((o_group_in + 255u) / 256u, M);
                const dim3 g_scat((o_lora + 255u) / 256u, M);
                for (uint32_t g = 0u; g < g_loc; ++g) {
                    k_ds41_rt_gather_grp_bf16_to_f32<<<g_gath, 256, 0, e->stream>>>(
                        d_attn_out_bf16, d_wo_a_grp_x_f32, M, g_loc, g, o_group_in);
                    e->cur_launches++;
                    invalidate_fp8_x_cache(e);
                    if (native_wo_a) {
                        /* Non-owning per-group view into L.wo_a for Tensor Core prefill at M>=17 */
                        BeMatrix wg = L.wo_a;
                        wg.N = o_lora;
                        if (L.wo_a.kind == MAT_BF16) {
                            wg.d_w = static_cast<uint8_t*>(L.wo_a.d_w) +
                                     static_cast<size_t>(g) * o_lora * o_group_in * sizeof(__nv_bfloat16);
                        } else {
                            wg.d_w = static_cast<uint8_t*>(L.wo_a.d_w) +
                                     static_cast<size_t>(g) * o_lora * o_group_in;
                            wg.d_s = static_cast<uint8_t*>(L.wo_a.d_s) +
                                     static_cast<size_t>(g) * o_lora * (o_group_in / 32u);
                        }
                        if (L.wo_a.d_bias != nullptr) wg.d_bias = L.wo_a.d_bias + static_cast<size_t>(g) * o_lora;
                        run_linear(e, wg, d_wo_a_grp_x_f32, d_wo_a_grp_y_f32, M, true);
                    } else {
                        run_linear(e, L.wo_a_grp[g], d_wo_a_grp_x_f32, d_wo_a_grp_y_f32, M, true);
                    }
                    k_ds41_rt_scatter_grp_f32<<<g_scat, 256, 0, e->stream>>>(
                        d_wo_a_grp_y_f32, d_o_mid_f32, M, g_loc, g, o_lora);
                    e->cur_launches++;
                }
            }

            /* Column-sharded wo_b -> RoCE AllReduce -> mHC post-combine -> swap prev_pre */
            invalidate_fp8_x_cache(e);
            if (M <= 16u && ds41_is_fast_mxfp8(L.wo_b)) {
                Ds41Mxfp8MultiParams mob{};
                ds41_add_mxfp8_proj(mob, L.wo_b, d_branch_f32);
                launch_ds41_mxfp8_multi_gemv(mob, d_o_mid_f32, static_cast<int>(M), static_cast<int>(L.wo_b.K), e->stream);
                e->cur_launches++;
            } else {
                run_linear(e, L.wo_b, d_o_mid_f32, d_branch_f32, M, true);
            }
            if (!frontier_allreduce_f32(e, d_branch_f32, MD, "ds41_attn_wo_b")) return false;

            e->prof_mark(be_engine::PB_NORM_HC);
            k_eng_f32_to_bf16<<<grid_md, 256, 0, e->stream>>>(d_branch_f32, d_branch_bf16, MD);
            launch_ds41_mhc_post_combine(
                d_h4, d_branch_bf16, d_post, d_comb, d_h4,
                static_cast<int>(M), static_cast<int>(D), nullptr, e->stream);
            e->cur_launches += 2u;
            std::swap(cur_pre, next_pre);

            /* ----------------------------------------------------------------
             * 2c. FFN / 384E MoE + SHARED EXPERT SUBLAYER
             * ---------------------------------------------------------------- */
            launch_ds41_mhc_collapse_norm(
                d_h4, cur_pre, L.d_ffn_norm_bf16, d_x_norm_bf16, nullptr,
                static_cast<int>(M), static_cast<int>(D), rms_eps, e->stream);
            k_eng_bf16_to_f32<<<grid_md, 256, 0, e->stream>>>(d_x_norm_bf16, d_x_norm_f32, MD);
            e->cur_launches += 2u;
            run_mhc_sinkhorn20(e, d_h4, L.d_hc_ffn_fn, L.d_hc_ffn_scale, L.d_hc_ffn_base,
                               next_pre, d_post, d_comb, M);

            e->prof_mark(be_engine::PB_MOE_MLP);
            invalidate_fp8_x_cache(e);
            if (any_img_tok && L.d_router_bias_vl != nullptr) {
                /* Multimodal VL path: per-token text/VL router bias via k_ds41_moe_router_topk */
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * num_experts;
                if (need_lg > e->moe_grp_logits_cap) {
                    if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                    cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float));
                    e->moe_grp_logits_cap = need_lg;
                }
                run_linear(e, L.moe_router, d_x_norm_f32, e->d_moe_grp_logits, M, false);
                const bool need_rg = (L.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
                const bool need_ru = (L.exp_up.kind   == bloodengine::spark::moe3d::MOE3D_JANGT || L.exp_up.kind   == bloodengine::spark::moe3d::MOE3D_JANGH2);
                const bool need_ar = (L.exp_down.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.exp_down.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
                const bool need_ut = (L.exp_gate.kind != L.exp_up.kind);
                for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
                    const uint32_t mc = std::min<uint32_t>(16u, M - m0);
                    frontier_ensure_moe3d_scratch(e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act,
                                                  moe_cap_ar, moe_cap_ut, moe_cap_ids,
                                                  mc, top_k, D, moe_i_len, need_rg, need_ru, need_ar, need_ut);
                    launch_ds41_moe_router_topk(
                        e->d_moe_grp_logits + static_cast<size_t>(m0) * num_experts,
                        L.d_router_bias, L.d_router_bias_vl, d_is_img_ptr + m0,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        static_cast<int>(mc), static_cast<int>(num_experts), static_cast<int>(top_k),
                        routed_scale, e->stream);
                    bloodengine::spark::moe3d::launch_moe3d_forward_m1_16(
                        L.exp_gate, L.exp_up, L.exp_down,
                        d_x_norm_f32 + static_cast<size_t>(m0) * D,
                        nullptr, nullptr,
                        d_branch_f32 + static_cast<size_t>(m0) * D,
                        moe_sc, mc, num_experts, top_k,
                        bloodengine::spark::moe3d::ROUTE_SQRTSOFTPLUS_BIAS_TOPK,
                        1u, 1u, routed_scale,
                        bloodengine::spark::moe3d::ACT_PRESILU_CLAMP10, kSwiGluClamp,
                        ep_start, ep_end, /*pre_routed=*/true, /*enable_pdl=*/false, e->stream);
                    e->cur_launches += 6u;
                }
            } else {
                /* Standard unified 3D MoE path (M=1..16 zero-spill + M>=17 FP8 TC Expert-Grouped Prefill!) */
                run_moe3d_forward(
                    e, L.moe_router, L.d_router_bias,
                    L.exp_gate, L.exp_up, L.exp_down,
                    d_x_norm_f32, d_x_norm_f32, d_branch_f32,
                    moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                    M, num_experts, top_k,
                    bloodengine::spark::moe3d::ROUTE_SQRTSOFTPLUS_BIAS_TOPK,
                    1u, 1u, routed_scale,
                    bloodengine::spark::moe3d::ACT_PRESILU_CLAMP10, kSwiGluClamp,
                    ep_start, ep_end);
            }

            /* Shared Expert (asymmetric H128 TP slice) -> add into routed_local -> ONE AllReduce! */
            if (L.has_shared_expert) {
                invalidate_fp8_x_cache(e);
                if (M <= 16u && ds41_is_fast_mxfp8(L.shared_gate) && ds41_is_fast_mxfp8(L.shared_up)) {
                    Ds41Mxfp8MultiParams msh{};
                    ds41_add_mxfp8_proj(msh, L.shared_gate, d_sh_gate_f32);
                    ds41_add_mxfp8_proj(msh, L.shared_up,   d_sh_up_f32);
                    launch_ds41_mxfp8_multi_gemv(msh, d_x_norm_f32, static_cast<int>(M), static_cast<int>(D), e->stream);
                    e->cur_launches++;
                } else {
                    run_linear(e, L.shared_gate, d_x_norm_f32, d_sh_gate_f32, M, true);
                    run_linear(e, L.shared_up,   d_x_norm_f32, d_sh_up_f32,   M, true);
                }
                const size_t n_sh = static_cast<size_t>(M) * L.sh_i_len;
                k_eng_mlp_act_f32<<<static_cast<unsigned>((n_sh + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_sh_gate_f32, d_sh_up_f32, d_sh_act_f32, n_sh, /*act_kind=*/2u, kSwiGluClamp);
                e->cur_launches++;
                invalidate_fp8_x_cache(e);
                if (M <= 16u && ds41_is_fast_mxfp8(L.shared_down)) {
                    Ds41Mxfp8MultiParams msd{};
                    ds41_add_mxfp8_proj(msd, L.shared_down, d_tmp_d_f32);
                    launch_ds41_mxfp8_multi_gemv(msd, d_sh_act_f32, static_cast<int>(M), static_cast<int>(L.sh_i_len), e->stream);
                    e->cur_launches++;
                } else {
                    run_linear(e, L.shared_down, d_sh_act_f32, d_tmp_d_f32, M, true);
                }
                k_eng_add_f32<<<grid_md, 256, 0, e->stream>>>(d_branch_f32, d_tmp_d_f32, MD);
                e->cur_launches++;
            }

            if (!frontier_allreduce_f32(e, d_branch_f32, MD, "ds41_moe_down")) return false;

            e->prof_mark(be_engine::PB_NORM_HC);
            k_eng_f32_to_bf16<<<grid_md, 256, 0, e->stream>>>(d_branch_f32, d_branch_bf16, MD);
            launch_ds41_mhc_post_combine(
                d_h4, d_branch_bf16, d_post, d_comb, d_h4,
                static_cast<int>(M), static_cast<int>(D), nullptr, e->stream);
            e->cur_launches += 2u;
            std::swap(cur_pre, next_pre);
        }

        /* 3. Final Collapse after L39.ffn (using carried cur_pre + norm.weight) -> LM Head Argmax */
        e->prof_mark(be_engine::PB_NORM_HC);
        launch_ds41_mhc_collapse_norm(
            d_h4, cur_pre, d_final_norm_bf16, d_x_norm_bf16, d_branch_bf16,
            static_cast<int>(M), static_cast<int>(D), rms_eps, e->stream);
        e->cur_launches++;
        /* Populate e->d_x [M, D] with pre-final-norm collapsed states for full spark_engine compatibility */
        if (e->d_x != nullptr) {
            k_eng_bf16_to_f32<<<grid_md, 256, 0, e->stream>>>(d_branch_bf16, e->d_x, MD);
            e->cur_launches++;
        }

        if (compute_logits) {
            const __nv_bfloat16* last_norm_bf16 = d_x_norm_bf16 + static_cast<size_t>(M - 1u) * D;
            float* head_in = (e->d_norm != nullptr) ? e->d_norm : d_branch_f32;
            k_eng_bf16_to_f32<<<static_cast<unsigned>((D + 255u) / 256u), 256, 0, e->stream>>>(
                last_norm_bf16, head_in, D);
            e->cur_launches++;
            invalidate_fp8_x_cache(e);
            e->prof_mark(be_engine::PB_LM_HEAD);
            run_lm_head_argmax(e, head_in, 1u);
        }

        /* Update 3-token Engram rolling history */
        if (engram_active && tok_host != nullptr) {
            if (M >= 3u) {
                engram_hist_prev3[0] = tok_host[M - 3u];
                engram_hist_prev3[1] = tok_host[M - 2u];
                engram_hist_prev3[2] = tok_host[M - 1u];
            } else if (M == 2u) {
                engram_hist_prev3[0] = engram_hist_prev3[2];
                engram_hist_prev3[1] = tok_host[0];
                engram_hist_prev3[2] = tok_host[1];
            } else {
                engram_hist_prev3[0] = engram_hist_prev3[1];
                engram_hist_prev3[1] = engram_hist_prev3[2];
                engram_hist_prev3[2] = tok_host[0];
            }
        }

        e->prof_mark(be_engine::PB_NONE);
        return true;
    }
};
