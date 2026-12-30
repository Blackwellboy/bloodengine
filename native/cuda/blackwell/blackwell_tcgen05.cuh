/*
 * blackwell_tcgen05.cuh — Dynamic `libcublas.so.13` / `libcublas.so.12` 5th-gen `tcgen05` UMMA
 *                         dense M_PAD=8 & Grouped-Batched MoE GEMM dispatcher for Blackwell.
 *
 * Architectural laws enforced here:
 *   1. Lazy `dlopen` with zero build-time `libcublas` link dependency.
 *   2. Exact FP32 reduction (`CUBLAS_COMPUTE_32F`) with `CUBLAS_PEDANTIC_MATH` +
 *      `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` + `CUBLAS_ATOMICS_NOT_ALLOWED`
 *      and a 32 MiB pre-allocated device workspace.
 *   3. Pre-capture `warmup_for_capture(stream)` outside `cudaStreamBeginCapture` so hybrid
 *      top-level CUDA Graphs never hit lazy `cublasLt` heuristic initialization.
 *   4. Zero-copy `M_PAD=8` (`gemm_bf16_mpad8`): when `x_alloc_rows >= 8` and `out_alloc_rows >= 8`
 *      (16-byte aligned), executes `cublasGemmEx(M=8, N, K)` directly in-place with ZERO
 *      `pad_rows` / `unpad_rows` launches across `m = 1..8` (0-ULP `M=1 == M=2..=8`).
 *   5. Reusable pinned/device staging for `cublasGemmGroupedBatchedEx` MoE prefill (`Path B`),
 *      emitting `CUDA_R_16BF` / `CUDA_R_16F` output type as required by CUDA 13.3 while
 *      accumulating in exact `CUBLAS_COMPUTE_32F`.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include "blackwell_kernels.cuh"

namespace bloodengine::blackwell {

class DynamicCublasTcgen05 {
public:
    static constexpr int kCudaR32F  = 0;
    static constexpr int kCudaR16F  = 2;
    static constexpr int kCudaR16BF = 14;

    static constexpr int kOpN = 0;
    static constexpr int kOpT = 1;
    static constexpr int kAtomicsNotAllowed = 0;
    static constexpr int kPedanticMath = 2;
    static constexpr int kDisallowReducedPrecisionReduction = 16;
    static constexpr int kCompute32F = 68;
    static constexpr int kGemmDefault = -1;

    static constexpr size_t kWorkspaceBytes = 32ull * 1024ull * 1024ull;
    static constexpr uint32_t kMaxGroupedExperts = 2048u;

    using Handle = void*;
    using CreateFn = int (*)(Handle*);
    using DestroyFn = int (*)(Handle);
    using SetStreamFn = int (*)(Handle, cudaStream_t);
    using SetWorkspaceFn = int (*)(Handle, void*, size_t);
    using SetAtomicsFn = int (*)(Handle, int);
    using SetMathFn = int (*)(Handle, int);
    using GemmExFn = int (*)(
        Handle, int, int, int, int, int,
        const void*, const void*, int, int,
        const void*, int, int,
        const void*, void*, int, int,
        int, int);
    using GemmGroupedBatchedExFn = int (*)(
        Handle,
        const int*, const int*, const int*, const int*, const int*,
        const void*, const void* const*, int, const int*,
        const void* const*, int, const int*,
        const void*, void* const*, int, const int*,
        int, const int*, int);

    DynamicCublasTcgen05() = default;
    ~DynamicCublasTcgen05() { shutdown(); }

    DynamicCublasTcgen05(const DynamicCublasTcgen05&) = delete;
    DynamicCublasTcgen05& operator=(const DynamicCublasTcgen05&) = delete;

    bool init() {
        if (initialized_) return handle_ != nullptr;
        initialized_ = true;

        const char* libs[] = { "libcublas.so.13", "libcublas.so.12", "libcublas.so" };
        for (const char* name : libs) {
            lib_ = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (lib_) break;
        }
        if (!lib_) return false;

        auto create_fn = reinterpret_cast<CreateFn>(dlsym(lib_, "cublasCreate_v2"));
        destroy_fn_ = reinterpret_cast<DestroyFn>(dlsym(lib_, "cublasDestroy_v2"));
        set_stream_fn_ = reinterpret_cast<SetStreamFn>(dlsym(lib_, "cublasSetStream_v2"));
        auto set_ws_fn = reinterpret_cast<SetWorkspaceFn>(dlsym(lib_, "cublasSetWorkspace_v2"));
        auto set_atom_fn = reinterpret_cast<SetAtomicsFn>(dlsym(lib_, "cublasSetAtomicsMode"));
        auto set_math_fn = reinterpret_cast<SetMathFn>(dlsym(lib_, "cublasSetMathMode"));
        gemm_ex_fn_ = reinterpret_cast<GemmExFn>(dlsym(lib_, "cublasGemmEx"));
        grouped_fn_ = reinterpret_cast<GemmGroupedBatchedExFn>(dlsym(lib_, "cublasGemmGroupedBatchedEx"));

        if (!create_fn || !destroy_fn_ || !set_stream_fn_ || !gemm_ex_fn_) {
            return false;
        }
        if (create_fn(&handle_) != 0 || !handle_) {
            handle_ = nullptr;
            return false;
        }
        if (set_atom_fn) {
            (void)set_atom_fn(handle_, kAtomicsNotAllowed);
        }
        if (set_math_fn) {
            (void)set_math_fn(handle_, kPedanticMath | kDisallowReducedPrecisionReduction);
        }
        if (set_ws_fn && cudaMalloc(&d_workspace_, kWorkspaceBytes) == cudaSuccess) {
            if (set_ws_fn(handle_, d_workspace_, kWorkspaceBytes) != 0) {
                cudaFree(d_workspace_);
                d_workspace_ = nullptr;
            }
        }
        /* Allocate reusable pinned + device pointer staging for cublasGemmGroupedBatchedEx */
        if (grouped_fn_) {
            const size_t ptr_bytes = static_cast<size_t>(kMaxGroupedExperts) * sizeof(void*) * 6u;
            const size_t starts_bytes = static_cast<size_t>(kMaxGroupedExperts + 1u) * sizeof(int32_t);
            if (cudaMalloc(&d_ptr_staging_, ptr_bytes) == cudaSuccess &&
                cudaHostAlloc(&h_pinned_staging_, ptr_bytes + starts_bytes, cudaHostAllocDefault) == cudaSuccess) {
                grouped_ready_ = true;
            } else {
                if (d_ptr_staging_) { cudaFree(d_ptr_staging_); d_ptr_staging_ = nullptr; }
                if (h_pinned_staging_) { cudaFreeHost(h_pinned_staging_); h_pinned_staging_ = nullptr; }
            }
        }
        return true;
    }

    void shutdown() {
        if (d_pad_scratch_) { cudaFree(d_pad_scratch_); d_pad_scratch_ = nullptr; pad_scratch_bytes_ = 0; }
        if (d_ptr_staging_) { cudaFree(d_ptr_staging_); d_ptr_staging_ = nullptr; }
        if (h_pinned_staging_) { cudaFreeHost(h_pinned_staging_); h_pinned_staging_ = nullptr; }
        if (d_workspace_) { cudaFree(d_workspace_); d_workspace_ = nullptr; }
        if (handle_ && destroy_fn_) {
            (void)destroy_fn_(handle_);
            handle_ = nullptr;
        }
        grouped_ready_ = false;
        capture_warmed_ = false;
    }

    bool available() const { return handle_ != nullptr; }
    bool has_grouped_batched() const { return grouped_ready_ && grouped_fn_ != nullptr; }

    /* Warm internal cublasLt heuristic tables outside stream capture */
    bool warmup_for_capture(cudaStream_t stream) {
        if (!handle_) return false;
        if (capture_warmed_) return true;
        void* tmp = nullptr;
        if (cudaMalloc(&tmp, 4096) != cudaSuccess) return false;
        cudaMemsetAsync(tmp, 0, 4096, stream);
        bool ok = gemm_row_major_raw(
            stream, tmp, static_cast<char*>(tmp) + 1024, static_cast<char*>(tmp) + 2048,
            8, 16, 16, 16, kCudaR16BF, kCudaR16BF, kCudaR16BF);
        ok = ok && gemm_row_major_raw(
            stream, tmp, static_cast<char*>(tmp) + 1024, static_cast<char*>(tmp) + 2048,
            8, 16, 16, 16, kCudaR16BF, kCudaR16BF, kCudaR32F);
        cudaStreamSynchronize(stream);
        cudaFree(tmp);
        capture_warmed_ = ok;
        return ok;
    }

    /* Raw row-major out[m, n] = x[m, k] @ w[n, k]^T via column-major cublasGemmEx(T, N, n, m, k) */
    bool gemm_row_major_raw(
        cudaStream_t stream,
        const void* w_nk,
        const void* x_mk,
        void* out_mn,
        int m, int n, int k, int ldx,
        int w_type, int x_type, int out_type)
    {
        if (!handle_ || m <= 0 || n <= 0 || k <= 0) return false;
        if (set_stream_fn_(handle_, stream) != 0) return false;
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        int st = gemm_ex_fn_(
            handle_, kOpT, kOpN,
            n, m, k,
            &alpha,
            w_nk, w_type, k,
            x_mk, x_type, ldx,
            &beta,
            out_mn, out_type, n,
            kCompute32F, kGemmDefault);
        return st == 0;
    }

    /* Zero-copy M_PAD=8 BF16 GEMM (0-ULP M=1 == M=2..=8, zero pad/unpad launches when pre-sized!) */
    bool gemm_bf16_mpad8(
        cudaStream_t stream,
        const __nv_bfloat16* w_nk,
        const __nv_bfloat16* x_mk,
        uint32_t x_alloc_rows,
        __nv_bfloat16* out_mn,
        uint32_t out_alloc_rows,
        uint32_t m, uint32_t n, uint32_t k,
        bool enable_pdl = false,
        uint32_t* out_pad_launches = nullptr)
    {
        if (!handle_ || m == 0 || (n & 7u) != 0u || (k & 7u) != 0u) return false;
        if (out_pad_launches) *out_pad_launches = 0u;
        if (m > 8u) {
            return gemm_row_major_raw(
                stream, w_nk, x_mk, out_mn,
                static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), static_cast<int>(k),
                kCudaR16BF, kCudaR16BF, kCudaR16BF);
        }

        const bool aligned_w = (reinterpret_cast<uintptr_t>(w_nk) & 15ull) == 0ull;
        const bool zero_copy_x = (x_alloc_rows >= 8u) &&
                                 ((reinterpret_cast<uintptr_t>(x_mk) & 15ull) == 0ull);
        const bool zero_copy_out = (out_alloc_rows >= 8u) &&
                                   ((reinterpret_cast<uintptr_t>(out_mn) & 15ull) == 0ull);
        if (!aligned_w) return false;

        if (zero_copy_x && zero_copy_out) {
            return gemm_row_major_raw(
                stream, w_nk, x_mk, out_mn,
                8, static_cast<int>(n), static_cast<int>(k), static_cast<int>(k),
                kCudaR16BF, kCudaR16BF, kCudaR16BF);
        }

        const size_t x_pad_bytes = 8ull * k * sizeof(__nv_bfloat16);
        const size_t x_pad_aligned = (x_pad_bytes + 255ull) & ~255ull;
        const size_t y_pad_bytes = 8ull * n * sizeof(__nv_bfloat16);
        if (!ensure_pad_scratch(x_pad_aligned + y_pad_bytes)) return false;

        __nv_bfloat16* x_pad = reinterpret_cast<__nv_bfloat16*>(d_pad_scratch_);
        __nv_bfloat16* y_pad = reinterpret_cast<__nv_bfloat16*>(static_cast<char*>(d_pad_scratch_) + x_pad_aligned);

        const __nv_bfloat16* x_use = x_mk;
        if (!zero_copy_x) {
            uint32_t total_g8 = 8u * (k >> 3u);
            (void)cuda_math::be_launch_pdl(
                stream, dim3((total_g8 + 255u) / 256u), dim3(256u), 0u, enable_pdl,
                k_blackwell_pad_rows_bf16, x_mk, x_pad, m, k);
            x_use = x_pad;
            if (out_pad_launches) *out_pad_launches += 1u;
        }

        __nv_bfloat16* out_use = zero_copy_out ? out_mn : y_pad;
        if (!gemm_row_major_raw(
                stream, w_nk, x_use, out_use,
                8, static_cast<int>(n), static_cast<int>(k), static_cast<int>(k),
                kCudaR16BF, kCudaR16BF, kCudaR16BF)) {
            return false;
        }

        if (!zero_copy_out) {
            uint32_t total_g8 = (m * n) >> 3u;
            (void)cuda_math::be_launch_pdl(
                stream, dim3((total_g8 + 255u) / 256u), dim3(256u), 0u, enable_pdl,
                k_blackwell_unpad_rows_bf16, y_pad, out_mn, m, n);
            if (out_pad_launches) *out_pad_launches += 1u;
        }
        return true;
    }

    /* Fused 2-stage pre-materialized BF16 Routed MoE Path B via cublasGemmGroupedBatchedEx:
     * Reads route_starts[0..=E] ONCE, uploads A/B/C pointer arrays for BOTH gate_up and down,
     * then runs GroupedGemm(gate_up, BF16 out) -> silu_mul_split -> GroupedGemm(down, BF16 out). */
    bool moe_bf16_grouped_fused(
        cudaStream_t stream,
        const int32_t* d_route_starts,
        uint32_t experts,
        uint32_t hidden,
        uint32_t inter,
        const __nv_bfloat16* d_gate_up_w, /* [experts, 2*inter, hidden] */
        const __nv_bfloat16* d_down_w,    /* [experts, hidden, inter] */
        const __nv_bfloat16* d_x_sorted,  /* [valid_routes, hidden] */
        __nv_bfloat16* d_gu_sorted,        /* [valid_routes, 2*inter] */
        __nv_bfloat16* d_mid_sorted,      /* [valid_routes, inter] */
        __nv_bfloat16* d_down_sorted,     /* [valid_routes, hidden] */
        bool enable_pdl = false)
    {
        if (!has_grouped_batched() || experts == 0 || experts > kMaxGroupedExperts) return false;
        if (set_stream_fn_(handle_, stream) != 0) return false;

        const size_t ptr_table_bytes = static_cast<size_t>(kMaxGroupedExperts) * sizeof(void*) * 6u;
        int32_t* h_starts = reinterpret_cast<int32_t*>(static_cast<char*>(h_pinned_staging_) + ptr_table_bytes);
        if (cudaMemcpyAsync(h_starts, d_route_starts, (experts + 1u) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

        const uint32_t valid_routes = static_cast<uint32_t>(h_starts[experts]);
        if (valid_routes == 0u) return true;

        void** h_raw = static_cast<void**>(h_pinned_staging_);
        const void** h_a1 = const_cast<const void**>(h_raw + 0u * kMaxGroupedExperts);
        const void** h_b1 = const_cast<const void**>(h_raw + 1u * kMaxGroupedExperts);
        void**       h_c1 = h_raw + 2u * kMaxGroupedExperts;
        const void** h_a2 = const_cast<const void**>(h_raw + 3u * kMaxGroupedExperts);
        const void** h_b2 = const_cast<const void**>(h_raw + 4u * kMaxGroupedExperts);
        void**       h_c2 = h_raw + 5u * kMaxGroupedExperts;

        transa_.clear(); transb_.clear();
        m1_.clear(); n1_.clear(); k1_.clear(); lda1_.clear(); ldb1_.clear(); ldc1_.clear();
        m2_.clear(); n2_.clear(); k2_.clear(); lda2_.clear(); ldb2_.clear(); ldc2_.clear();
        alpha_.clear(); beta_.clear(); gsize_.clear();

        uint32_t active = 0u;
        for (uint32_t e = 0u; e < experts; ++e) {
            int32_t s0 = h_starts[e];
            int32_t s1 = h_starts[e + 1u];
            if (s1 <= s0) continue;
            int32_t cnt = s1 - s0;

            h_a1[active] = d_gate_up_w + static_cast<size_t>(e) * (2ull * inter) * hidden;
            h_b1[active] = d_x_sorted + static_cast<size_t>(s0) * hidden;
            h_c1[active] = d_gu_sorted + static_cast<size_t>(s0) * (2ull * inter);

            h_a2[active] = d_down_w + static_cast<size_t>(e) * hidden * inter;
            h_b2[active] = d_mid_sorted + static_cast<size_t>(s0) * inter;
            h_c2[active] = d_down_sorted + static_cast<size_t>(s0) * hidden;

            transa_.push_back(kOpT);
            transb_.push_back(kOpN);

            m1_.push_back(static_cast<int>(2u * inter));
            n1_.push_back(cnt);
            k1_.push_back(static_cast<int>(hidden));
            lda1_.push_back(static_cast<int>(hidden));
            ldb1_.push_back(static_cast<int>(hidden));
            ldc1_.push_back(static_cast<int>(2u * inter));

            m2_.push_back(static_cast<int>(hidden));
            n2_.push_back(cnt);
            k2_.push_back(static_cast<int>(inter));
            lda2_.push_back(static_cast<int>(inter));
            ldb2_.push_back(static_cast<int>(inter));
            ldc2_.push_back(static_cast<int>(hidden));

            alpha_.push_back(1.0f);
            beta_.push_back(0.0f);
            gsize_.push_back(1);
            ++active;
        }
        if (active == 0u) return true;

        if (cudaMemcpyAsync(d_ptr_staging_, h_pinned_staging_, ptr_table_bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }

        void** d_raw = static_cast<void**>(d_ptr_staging_);
        const void* const* d_a1 = const_cast<const void* const*>(d_raw + 0u * kMaxGroupedExperts);
        const void* const* d_b1 = const_cast<const void* const*>(d_raw + 1u * kMaxGroupedExperts);
        void* const*       d_c1 = d_raw + 2u * kMaxGroupedExperts;
        const void* const* d_a2 = const_cast<const void* const*>(d_raw + 3u * kMaxGroupedExperts);
        const void* const* d_b2 = const_cast<const void* const*>(d_raw + 4u * kMaxGroupedExperts);
        void* const*       d_c2 = d_raw + 5u * kMaxGroupedExperts;

        /* Stage 1: Gate+Up Grouped GEMM (CUDA 13.3 requires BF16/F16 out_type with CUBLAS_COMPUTE_32F) */
        int st1 = grouped_fn_(
            handle_,
            transa_.data(), transb_.data(),
            m1_.data(), n1_.data(), k1_.data(),
            alpha_.data(),
            d_a1, kCudaR16BF, lda1_.data(),
            d_b1, kCudaR16BF, ldb1_.data(),
            beta_.data(),
            d_c1, kCudaR16BF, ldc1_.data(),
            static_cast<int>(active), gsize_.data(), kCompute32F);
        if (st1 != 0) return false;

        /* Stage 2: Fused 128-bit SiLU(gate) * up */
        uint64_t total_g8 = static_cast<uint64_t>(valid_routes) * (inter >> 3u);
        (void)cuda_math::be_launch_pdl(
            stream,
            dim3(static_cast<unsigned>((total_g8 + 255ull) / 256ull)),
            dim3(256u), 0u, enable_pdl,
            k_blackwell_bf16_silu_mul_split,
            d_gu_sorted, d_mid_sorted, valid_routes, inter);

        /* Stage 3: Down Grouped GEMM (zero host sync between stages!) */
        int st2 = grouped_fn_(
            handle_,
            transa_.data(), transb_.data(),
            m2_.data(), n2_.data(), k2_.data(),
            alpha_.data(),
            d_a2, kCudaR16BF, lda2_.data(),
            d_b2, kCudaR16BF, ldb2_.data(),
            beta_.data(),
            d_c2, kCudaR16BF, ldc2_.data(),
            static_cast<int>(active), gsize_.data(), kCompute32F);
        return st2 == 0;
    }

private:
    bool ensure_pad_scratch(size_t need) {
        if (need <= pad_scratch_bytes_ && d_pad_scratch_) return true;
        if (d_pad_scratch_) cudaFree(d_pad_scratch_);
        d_pad_scratch_ = nullptr;
        pad_scratch_bytes_ = 0;
        size_t alloc = (need + 4095ull) & ~4095ull;
        if (cudaMalloc(&d_pad_scratch_, alloc) != cudaSuccess) return false;
        pad_scratch_bytes_ = alloc;
        return true;
    }

    bool initialized_ = false;
    bool grouped_ready_ = false;
    bool capture_warmed_ = false;
    void* lib_ = nullptr;
    Handle handle_ = nullptr;
    DestroyFn destroy_fn_ = nullptr;
    SetStreamFn set_stream_fn_ = nullptr;
    GemmExFn gemm_ex_fn_ = nullptr;
    GemmGroupedBatchedExFn grouped_fn_ = nullptr;

    void* d_workspace_ = nullptr;
    void* d_pad_scratch_ = nullptr;
    size_t pad_scratch_bytes_ = 0;
    void* d_ptr_staging_ = nullptr;
    void* h_pinned_staging_ = nullptr;

    std::vector<int> transa_, transb_;
    std::vector<int> m1_, n1_, k1_, lda1_, ldb1_, ldc1_;
    std::vector<int> m2_, n2_, k2_, lda2_, ldb2_, ldc2_;
    std::vector<float> alpha_, beta_;
    std::vector<int> gsize_;
};

} // namespace bloodengine::blackwell
