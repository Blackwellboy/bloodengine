/*
 * be_tb5_comm.h — Zero-Copy Striped Thunderbolt 5 (80-120 Gbps) Distributed
 *                 Collectives & Pipeline-Parallel Transport with ARM64 NEON
 *                 0-ULP Deterministic Reductions and Metal UMA Page-Aligned Staging.
 *
 * Architecture:
 *   1. Multi-Stream Striped Thunderbolt 5 Bridge Transport (BeTb5Comm):
 *        - Supports world_size = 2, 3, 4 ranks over Thunderbolt Bridge Ethernet
 *          (direct IPv4/IPv6 TCP sockets, TCP_NODELAY=1, SO_NOSIGPIPE=1,
 *           16 MiB SO_SNDBUF/SO_RCVBUF target with graceful kernel-cap stepdown,
 *           num_stripes = 1..4 parallel lanes per peer).
 *        - Deterministic deadlock-free pairwise full-mesh / ring bootstrap with
 *          bounded handshake windows so stray clients cannot wedge startup.
 *        - Strict 48-byte authenticated wire header carrying 64-bit session magic,
 *          cluster_epoch, monotonic step_seq, op_kind, stripe_idx, tag, payload_bytes,
 *          and header checksum so stray packets from prior crashed runs NEVER corrupt
 *          a fresh session.
 *        - Fail-closed link-drop timeout (default 30 s, configurable via
 *          BE_TB5_TIMEOUT_MS) enforced by poll() with a single overall deadline
 *          and sticky fault latch (BE_TB5_ERR_LINK_LOST — never hangs on unplug).
 *   2. Zero-Allocation 16 KiB-Aligned UMA Staging Buffers (BeTb5UmaBuffer):
 *        - Pre-registered 16 KiB (Apple Silicon vm_page_size) aligned buffers
 *          directly compatible with Metal newBufferWithBytesNoCopy (optional
 *          Objective-C++ wrapper under __OBJC__) for zero-copy socket <-> GPU UMA I/O.
 *   3. ARM64 NEON Hardware-Vectorized 0-ULP Deterministic Collectives:
 *        - BF16, FP16, FP32, INT8 reductions accumulated in FP32 (INT16/32 for INT8)
 *          in canonical rank order (0 -> 1 -> ... -> W-1) with single final RNE
 *          rounding so TP=2/3/4 is bit-identical across ranks and matches TP=1.
 *        - Small-message direct single-RTT exchange (<= 128 KiB, M=1..16 decode)
 *          using single-syscall sendmsg/recvmsg gather I/O.
 *        - Large-message bandwidth-saturated striped Reduce-Scatter + All-Gather
 *          (> 128 KiB, M >= 32 prefill) with double-buffered DMA/NEON overlap.
 *        - Async Pipeline Parallelism (PP=2/3) microbatch send/recv overlapping
 *          Metal GPU compute with striped TB5 activation transfers.
 *        - Exact AllGather, Broadcast, Barrier, and built-in wire-speed micro-bench.
 *
 * Environment Controls (optional via be_tb5_config_from_env):
 *   BE_TB5_PEERS                - Comma-separated host:port list (rank 0..W-1)
 *   BE_TB5_RANK                 - Local rank (0..world_size-1)
 *   BE_TB5_WORLD_SIZE           - Cluster rank count (2..4)
 *   BE_TB5_PORT                 - Base TCP port when peer entry omits :port
 *   BE_TB5_STRIPES              - Parallel socket stripes per peer (1..4)
 *   BE_TB5_EPOCH                - 64-bit cluster session epoch (non-zero)
 *   BE_TB5_TIMEOUT_MS           - Collective link-drop timeout in ms (default 30000)
 *   BE_TB5_BOOTSTRAP_TIMEOUT_MS - Bootstrap deadline in ms (default 30000)
 *   BE_TB5_BIND_ADDR            - Optional explicit local interface IP to bind
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#if !defined(__cplusplus)
#error "be_tb5_comm.h requires C++20 (-std=c++20)"
#endif

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BE_TB5_HAS_NEON 1
#else
#define BE_TB5_HAS_NEON 0
#endif

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

#if defined(SO_NOSIGPIPE)
static constexpr int BE_TB5_SEND_FLAGS = 0;
#elif defined(MSG_NOSIGNAL)
static constexpr int BE_TB5_SEND_FLAGS = MSG_NOSIGNAL;
#else
static constexpr int BE_TB5_SEND_FLAGS = 0;
#endif

/* =========================================================================
 * Protocol Constants & Status Codes
 * ========================================================================= */

static constexpr uint64_t BE_TB5_MAGIC                   = 0x4245544235434F4DULL; /* "BETB5COM" */
static constexpr uint32_t BE_TB5_MAX_WORLD               = 4u;
static constexpr uint32_t BE_TB5_MAX_STRIPES             = 4u;
static constexpr size_t   BE_TB5_PAGE_ALIGN              = 16384u;                /* Apple Silicon 16 KiB Metal page */
static constexpr size_t   BE_TB5_SMALL_MSG_THRESHOLD     = 131072u;               /* 128 KiB direct vs striped ring */
static constexpr size_t   BE_TB5_DEFAULT_PIPE_CHUNK      = 1048576u;              /* 1 MiB pipeline wave per peer */
static constexpr size_t   BE_TB5_SOCKBUF_TARGET          = 16u * 1024u * 1024u;   /* 16 MiB SO_SNDBUF/SO_RCVBUF */
static constexpr uint32_t BE_TB5_DEFAULT_TIMEOUT_MS      = 30000u;                /* Fail-closed 30 s link-drop fence */
static constexpr uint32_t BE_TB5_DEFAULT_BOOTSTRAP_MS    = 30000u;
static constexpr uint32_t BE_TB5_HANDSHAKE_SLICE_MS      = 1000u;                 /* Bounds single stray accept */
static constexpr uint16_t BE_TB5_DEFAULT_PORT            = 29500u;

static constexpr uint32_t BE_TB5_HELLO_ACCEPT            = 0xA11CE001u;
static constexpr uint32_t BE_TB5_HELLO_REJECT_EPOCH      = 0xE90C0BADu;
static constexpr uint32_t BE_TB5_HELLO_REJECT_PARAM      = 0xBADC0DE1u;

typedef enum be_tb5_status_t : int32_t {
    BE_TB5_OK                    =  0,
    BE_TB5_ERR_INVALID_ARG       = -1,
    BE_TB5_ERR_ALLOC_FAILED      = -2,
    BE_TB5_ERR_SOCKET            = -3,
    BE_TB5_ERR_BOOTSTRAP_TIMEOUT = -4,
    BE_TB5_ERR_EPOCH_MISMATCH    = -5,
    BE_TB5_ERR_SEQ_MISMATCH      = -6,
    BE_TB5_ERR_LINK_LOST         = -7,
    BE_TB5_ERR_PROTOCOL          = -8,
    BE_TB5_ERR_NOT_READY         = -9,
    BE_TB5_ERR_FAULTED           = -10,
} be_tb5_status_t;

typedef enum be_tb5_dtype_t : uint32_t {
    BE_TB5_DTYPE_BF16 = 0,
    BE_TB5_DTYPE_FP16 = 1,
    BE_TB5_DTYPE_FP32 = 2,
    BE_TB5_DTYPE_INT8 = 3,
} be_tb5_dtype_t;

typedef enum be_tb5_op_t : uint16_t {
    BE_TB5_OP_HELLO             = 1,
    BE_TB5_OP_HELLO_ACK         = 2,
    BE_TB5_OP_ALLREDUCE_DIRECT  = 3,
    BE_TB5_OP_ALLREDUCE_RING_RS = 4,
    BE_TB5_OP_ALLREDUCE_RING_AG = 5,
    BE_TB5_OP_ALLGATHER         = 6,
    BE_TB5_OP_BROADCAST         = 7,
    BE_TB5_OP_PP_MICROBATCH     = 8,
    BE_TB5_OP_BARRIER           = 9,
} be_tb5_op_t;

static inline size_t be_tb5_dtype_size(be_tb5_dtype_t dtype) {
    switch (dtype) {
        case BE_TB5_DTYPE_BF16: return 2u;
        case BE_TB5_DTYPE_FP16: return 2u;
        case BE_TB5_DTYPE_FP32: return 4u;
        case BE_TB5_DTYPE_INT8: return 1u;
        default:                return 0u;
    }
}

static inline size_t be_tb5_align_up(size_t n, size_t align) {
    if (align == 0u) return n;
    return ((n + align - 1u) / align) * align;
}

static inline uint64_t be_tb5_now_ns() {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

/* =========================================================================
 * Strict 48-Byte Wire Framing Header (Session Magic + Epoch + Step Seq)
 * ========================================================================= */

struct BeTb5FrameHdr {
    uint64_t magic;
    uint64_t cluster_epoch;
    uint64_t step_seq;
    uint32_t src_rank;
    uint32_t dst_rank;
    uint16_t op_kind;
    uint16_t stripe_idx;
    uint32_t tag;
    uint32_t payload_bytes;
    uint32_t hdr_hash;
};

static_assert(sizeof(BeTb5FrameHdr) == 48u, "BeTb5FrameHdr must be exactly 48 bytes");
static_assert(offsetof(BeTb5FrameHdr, hdr_hash) == 44u, "hdr_hash must sit at offset 44");

static inline uint32_t be_tb5_hdr_hash(const BeTb5FrameHdr& h) {
    const auto* p = reinterpret_cast<const uint8_t*>(&h);
    uint32_t acc = 2166136261u;
    for (size_t i = 0u; i < offsetof(BeTb5FrameHdr, hdr_hash); ++i) {
        acc ^= static_cast<uint32_t>(p[i]);
        acc *= 16777619u;
    }
    acc ^= acc >> 16;
    acc *= 0x85EBCA6Bu;
    acc ^= acc >> 13;
    return acc;
}

static inline BeTb5FrameHdr be_tb5_make_hdr(
    uint64_t epoch,
    uint64_t step_seq,
    uint32_t src_rank,
    uint32_t dst_rank,
    be_tb5_op_t op,
    uint16_t stripe_idx,
    uint32_t tag,
    uint32_t payload_bytes)
{
    BeTb5FrameHdr h{};
    h.magic         = BE_TB5_MAGIC;
    h.cluster_epoch = epoch;
    h.step_seq      = step_seq;
    h.src_rank      = src_rank;
    h.dst_rank      = dst_rank;
    h.op_kind       = static_cast<uint16_t>(op);
    h.stripe_idx    = stripe_idx;
    h.tag           = tag;
    h.payload_bytes = payload_bytes;
    h.hdr_hash      = be_tb5_hdr_hash(h);
    return h;
}

static inline bool be_tb5_hdr_integrity_ok(const BeTb5FrameHdr& h) {
    return h.magic == BE_TB5_MAGIC && h.hdr_hash == be_tb5_hdr_hash(h);
}

/* =========================================================================
 * Zero-Copy 16 KiB-Aligned Apple Silicon Metal UMA Staging Buffer
 * ========================================================================= */

class BeTb5UmaBuffer {
public:
    BeTb5UmaBuffer() = default;
    ~BeTb5UmaBuffer() { release(); }

    BeTb5UmaBuffer(const BeTb5UmaBuffer&) = delete;
    BeTb5UmaBuffer& operator=(const BeTb5UmaBuffer&) = delete;

    BeTb5UmaBuffer(BeTb5UmaBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), cap_aligned_(other.cap_aligned_) {
        other.ptr_ = nullptr;
        other.size_ = 0u;
        other.cap_aligned_ = 0u;
    }

    BeTb5UmaBuffer& operator=(BeTb5UmaBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            cap_aligned_ = other.cap_aligned_;
            other.ptr_ = nullptr;
            other.size_ = 0u;
            other.cap_aligned_ = 0u;
        }
        return *this;
    }

    be_tb5_status_t allocate(size_t min_bytes) {
        const size_t aligned = be_tb5_align_up(std::max<size_t>(min_bytes, BE_TB5_PAGE_ALIGN), BE_TB5_PAGE_ALIGN);
        if (ptr_ && cap_aligned_ >= aligned) {
            size_ = min_bytes;
            return BE_TB5_OK;
        }
        void* fresh = nullptr;
        if (::posix_memalign(&fresh, BE_TB5_PAGE_ALIGN, aligned) != 0 || !fresh) {
            return BE_TB5_ERR_ALLOC_FAILED;
        }
        std::memset(fresh, 0, aligned);
        release();
        ptr_ = static_cast<uint8_t*>(fresh);
        size_ = min_bytes;
        cap_aligned_ = aligned;
        return BE_TB5_OK;
    }

    void release() {
        if (ptr_) {
            std::free(ptr_);
            ptr_ = nullptr;
        }
        size_ = 0u;
        cap_aligned_ = 0u;
    }

    uint8_t* data() { return ptr_; }
    const uint8_t* data() const { return ptr_; }
    size_t size() const { return size_; }
    size_t capacity_aligned() const { return cap_aligned_; }

    bool is_metal_page_aligned() const {
        return ptr_ != nullptr &&
               (reinterpret_cast<uintptr_t>(ptr_) % BE_TB5_PAGE_ALIGN) == 0u &&
               (cap_aligned_ % BE_TB5_PAGE_ALIGN) == 0u &&
               cap_aligned_ >= BE_TB5_PAGE_ALIGN;
    }

#ifdef __OBJC__
    /* Zero-copy Metal UMA buffer binding over the exact 16 KiB-aligned staging pages. */
    id<MTLBuffer> wrap_metal_nocopy(id<MTLDevice> device) const {
        if (!device || !is_metal_page_aligned()) return nil;
        return [device newBufferWithBytesNoCopy:ptr_
                                         length:cap_aligned_
                                        options:MTLResourceStorageModeShared
                                    deallocator:nil];
    }
#endif

private:
    uint8_t* ptr_         = nullptr;
    size_t   size_        = 0u;
    size_t   cap_aligned_ = 0u;
};

/* =========================================================================
 * Scalar & ARM64 NEON Hardware-Vectorized 0-ULP Deterministic Reductions
 * ========================================================================= */

static inline float be_tb5_bf16_to_f32_scalar(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(u);
}

static inline uint16_t be_tb5_f32_to_bf16_rne_scalar(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); /* preserve quiet NaN */
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline float be_tb5_f16_to_f32_scalar(uint16_t h) {
#if BE_TB5_HAS_NEON
    __fp16 fh = std::bit_cast<__fp16>(h);
    return static_cast<float>(fh);
#else
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
#endif
}

static inline uint16_t be_tb5_f32_to_f16_rne_scalar(float f) {
#if BE_TB5_HAS_NEON
    __fp16 fh = static_cast<__fp16>(f);
    return std::bit_cast<uint16_t>(fh);
#else
    const uint32_t u    = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -24) return static_cast<uint16_t>(sign);
    if (exp < -14) {
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t lsb = (m >> shift) & 1u;
        return static_cast<uint16_t>(sign | ((m + half - 1u + lsb) >> shift));
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = mant + 0x0FFFu + lsb;
    if (rounded & 0x00800000u) {
        const uint32_t next_exp = h_exp + 0x0400u;
        return static_cast<uint16_t>(sign | (next_exp >= 0x7C00u ? 0x7C00u : next_exp));
    }
    return static_cast<uint16_t>(sign | h_exp | (rounded >> 13));
#endif
}

#if BE_TB5_HAS_NEON
static inline uint16x4_t be_tb5_neon_f32x4_to_bf16x4_rne(float32x4_t f) {
    const uint32x4_t u      = vreinterpretq_u32_f32(f);
    const uint32x4_t abs_u  = vandq_u32(u, vdupq_n_u32(0x7FFFFFFFu));
    const uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000u));
    const uint32x4_t lsb    = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
    const uint32x4_t bias   = vaddq_u32(vdupq_n_u32(0x7FFFu), lsb);
    const uint32x4_t rnd    = vshrq_n_u32(vaddq_u32(u, bias), 16);
    const uint32x4_t qnan   = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040u));
    return vmovn_u32(vbslq_u32(is_nan, qnan, rnd));
}
#endif

/* 2-way NEON FP32-accumulated BF16 vector sum (0-ULP exact IEEE RNE). */
static inline void be_tb5_neon_add_bf16(
    uint16_t* dst, const uint16_t* a, const uint16_t* b, size_t n)
{
    size_t i = 0u;
#if BE_TB5_HAS_NEON
    for (; i + 8u <= n; i += 8u) {
        const uint16x8_t va = vld1q_u16(a + i);
        const uint16x8_t vb = vld1q_u16(b + i);
        const float32x4_t fa_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(va), 16));
        const float32x4_t fa_hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(va), 16));
        const float32x4_t fb_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vb), 16));
        const float32x4_t fb_hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vb), 16));
        const float32x4_t s_lo  = vaddq_f32(fa_lo, fb_lo);
        const float32x4_t s_hi  = vaddq_f32(fa_hi, fb_hi);
        const uint16x8_t  out   = vcombine_u16(
            be_tb5_neon_f32x4_to_bf16x4_rne(s_lo),
            be_tb5_neon_f32x4_to_bf16x4_rne(s_hi));
        vst1q_u16(dst + i, out);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = be_tb5_f32_to_bf16_rne_scalar(
            be_tb5_bf16_to_f32_scalar(a[i]) + be_tb5_bf16_to_f32_scalar(b[i]));
    }
}

/* 2-way NEON FP32-accumulated FP16 vector sum (0-ULP exact IEEE RNE). */
static inline void be_tb5_neon_add_f16(
    uint16_t* dst, const uint16_t* a, const uint16_t* b, size_t n)
{
    size_t i = 0u;
#if BE_TB5_HAS_NEON
    for (; i + 8u <= n; i += 8u) {
        const float16x8_t va = vreinterpretq_f16_u16(vld1q_u16(a + i));
        const float16x8_t vb = vreinterpretq_f16_u16(vld1q_u16(b + i));
        const float32x4_t s_lo = vaddq_f32(vcvt_f32_f16(vget_low_f16(va)),
                                           vcvt_f32_f16(vget_low_f16(vb)));
        const float32x4_t s_hi = vaddq_f32(vcvt_f32_f16(vget_high_f16(va)),
                                           vcvt_f32_f16(vget_high_f16(vb)));
        const float16x8_t out = vcombine_f16(vcvt_f16_f32(s_lo), vcvt_f16_f32(s_hi));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(out));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = be_tb5_f32_to_f16_rne_scalar(
            be_tb5_f16_to_f32_scalar(a[i]) + be_tb5_f16_to_f32_scalar(b[i]));
    }
}

/* 2-way NEON FP32 vector sum (4x unrolled = 64 B / iteration). */
static inline void be_tb5_neon_add_f32(
    float* dst, const float* a, const float* b, size_t n)
{
    size_t i = 0u;
#if BE_TB5_HAS_NEON
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i,       vaddq_f32(vld1q_f32(a + i),       vld1q_f32(b + i)));
        vst1q_f32(dst + i + 4u,  vaddq_f32(vld1q_f32(a + i + 4u),  vld1q_f32(b + i + 4u)));
        vst1q_f32(dst + i + 8u,  vaddq_f32(vld1q_f32(a + i + 8u),  vld1q_f32(b + i + 8u)));
        vst1q_f32(dst + i + 12u, vaddq_f32(vld1q_f32(a + i + 12u), vld1q_f32(b + i + 12u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}

/* 2-way NEON INT8 exact widened saturating sum (clamped to [-128, 127]). */
static inline void be_tb5_neon_add_i8(
    int8_t* dst, const int8_t* a, const int8_t* b, size_t n)
{
    size_t i = 0u;
#if BE_TB5_HAS_NEON
    for (; i + 16u <= n; i += 16u) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x16_t vb = vld1q_s8(b + i);
        const int16x8_t s_lo = vaddl_s8(vget_low_s8(va), vget_low_s8(vb));
        const int16x8_t s_hi = vaddl_s8(vget_high_s8(va), vget_high_s8(vb));
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(s_lo), vqmovn_s16(s_hi)));
    }
#endif
    for (; i < n; ++i) {
        const int32_t s = static_cast<int32_t>(a[i]) + static_cast<int32_t>(b[i]);
        dst[i] = static_cast<int8_t>(std::clamp<int32_t>(s, -128, 127));
    }
}

/* Multi-way canonical rank-order FP32-accumulated BF16 sum: (((s[0]+s[1])+s[2])+...).
 * Single final RNE rounding ensures 0-ULP bit-identical results across all ranks! */
static inline void be_tb5_neon_sum_n_bf16(
    uint16_t* dst, const uint16_t* const* srcs, uint32_t num_srcs, size_t n)
{
    if (num_srcs == 0u || n == 0u) return;
    if (num_srcs == 1u) {
        if (dst != srcs[0]) std::memcpy(dst, srcs[0], n * sizeof(uint16_t));
        return;
    }
    if (num_srcs == 2u) {
        be_tb5_neon_add_bf16(dst, srcs[0], srcs[1], n);
        return;
    }
    size_t i = 0u;
#if BE_TB5_HAS_NEON
    for (; i + 8u <= n; i += 8u) {
        const uint16x8_t v0 = vld1q_u16(srcs[0] + i);
        float32x4_t acc_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v0), 16));
        float32x4_t acc_hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v0), 16));
        for (uint32_t r = 1u; r < num_srcs; ++r) {
            const uint16x8_t vr = vld1q_u16(srcs[r] + i);
            acc_lo = vaddq_f32(acc_lo, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vr), 16)));
            acc_hi = vaddq_f32(acc_hi, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vr), 16)));
        }
        vst1q_u16(dst + i, vcombine_u16(
            be_tb5_neon_f32x4_to_bf16x4_rne(acc_lo),
            be_tb5_neon_f32x4_to_bf16x4_rne(acc_hi)));
    }
#endif
    for (; i < n; ++i) {
        float acc = be_tb5_bf16_to_f32_scalar(srcs[0][i]);
        for (uint32_t r = 1u; r < num_srcs; ++r) {
            acc += be_tb5_bf16_to_f32_scalar(srcs[r][i]);
        }
        dst[i] = be_tb5_f32_to_bf16_rne_scalar(acc);
    }
}

/* Multi-way canonical rank-order FP32-accumulated FP16 sum (single final rounding). */
static inline void be_tb5_neon_sum_n_f16(
    uint16_t* dst, const uint16_t* const* srcs, uint32_t num_srcs, size_t n)
{
    if (num_srcs == 0u || n == 0u) return;
    if (num_srcs == 1u) {
        if (dst != srcs[0]) std::memcpy(dst, srcs[0], n * sizeof(uint16_t));
        return;
    }
    if (num_srcs == 2u) {
        be_tb5_neon_add_f16(dst, srcs[0], srcs[1], n);
        return;
    }
    size_t i = 0u;
#if BE_TB5_HAS_NEON
    for (; i + 8u <= n; i += 8u) {
        const float16x8_t v0 = vreinterpretq_f16_u16(vld1q_u16(srcs[0] + i));
        float32x4_t acc_lo = vcvt_f32_f16(vget_low_f16(v0));
        float32x4_t acc_hi = vcvt_f32_f16(vget_high_f16(v0));
        for (uint32_t r = 1u; r < num_srcs; ++r) {
            const float16x8_t vr = vreinterpretq_f16_u16(vld1q_u16(srcs[r] + i));
            acc_lo = vaddq_f32(acc_lo, vcvt_f32_f16(vget_low_f16(vr)));
            acc_hi = vaddq_f32(acc_hi, vcvt_f32_f16(vget_high_f16(vr)));
        }
        const float16x8_t out = vcombine_f16(vcvt_f16_f32(acc_lo), vcvt_f16_f32(acc_hi));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(out));
    }
#endif
    for (; i < n; ++i) {
        float acc = be_tb5_f16_to_f32_scalar(srcs[0][i]);
        for (uint32_t r = 1u; r < num_srcs; ++r) {
            acc += be_tb5_f16_to_f32_scalar(srcs[r][i]);
        }
        dst[i] = be_tb5_f32_to_f16_rne_scalar(acc);
    }
}

/* Multi-way canonical rank-order FP32 sum: (((s[0]+s[1])+s[2])+...). */
static inline void be_tb5_neon_sum_n_f32(
    float* dst, const float* const* srcs, uint32_t num_srcs, size_t n)
{
    if (num_srcs == 0u || n == 0u) return;
    if (num_srcs == 1u) {
        if (dst != srcs[0]) std::memcpy(dst, srcs[0], n * sizeof(float));
        return;
    }
    if (num_srcs == 2u) {
        be_tb5_neon_add_f32(dst, srcs[0], srcs[1], n);
        return;
    }
    size_t i = 0u;
#if BE_TB5_HAS_NEON
    for (; i + 4u <= n; i += 4u) {
        float32x4_t acc = vld1q_f32(srcs[0] + i);
        for (uint32_t r = 1u; r < num_srcs; ++r) {
            acc = vaddq_f32(acc, vld1q_f32(srcs[r] + i));
        }
        vst1q_f32(dst + i, acc);
    }
#endif
    for (; i < n; ++i) {
        float acc = srcs[0][i];
        for (uint32_t r = 1u; r < num_srcs; ++r) {
            acc += srcs[r][i];
        }
        dst[i] = acc;
    }
}

/* Multi-way canonical INT8 exact int16-accumulated sum clamped once to [-128, 127]. */
static inline void be_tb5_neon_sum_n_i8(
    int8_t* dst, const int8_t* const* srcs, uint32_t num_srcs, size_t n)
{
    if (num_srcs == 0u || n == 0u) return;
    if (num_srcs == 1u) {
        if (dst != srcs[0]) std::memcpy(dst, srcs[0], n);
        return;
    }
    if (num_srcs == 2u) {
        be_tb5_neon_add_i8(dst, srcs[0], srcs[1], n);
        return;
    }
    size_t i = 0u;
#if BE_TB5_HAS_NEON
    for (; i + 16u <= n; i += 16u) {
        const int8x16_t v0 = vld1q_s8(srcs[0] + i);
        int16x8_t acc_lo = vmovl_s8(vget_low_s8(v0));
        int16x8_t acc_hi = vmovl_s8(vget_high_s8(v0));
        for (uint32_t r = 1u; r < num_srcs; ++r) {
            const int8x16_t vr = vld1q_s8(srcs[r] + i);
            acc_lo = vaddw_s8(acc_lo, vget_low_s8(vr));
            acc_hi = vaddw_s8(acc_hi, vget_high_s8(vr));
        }
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(acc_lo), vqmovn_s16(acc_hi)));
    }
#endif
    for (; i < n; ++i) {
        int32_t acc = static_cast<int32_t>(srcs[0][i]);
        for (uint32_t r = 1u; r < num_srcs; ++r) {
            acc += static_cast<int32_t>(srcs[r][i]);
        }
        dst[i] = static_cast<int8_t>(std::clamp<int32_t>(acc, -128, 127));
    }
}

static inline void be_tb5_neon_reduce_dispatch(
    be_tb5_dtype_t dtype, void* dst, const void* const* srcs, uint32_t num_srcs, size_t elems)
{
    switch (dtype) {
        case BE_TB5_DTYPE_BF16:
            be_tb5_neon_sum_n_bf16(
                static_cast<uint16_t*>(dst),
                reinterpret_cast<const uint16_t* const*>(srcs),
                num_srcs,
                elems);
            break;
        case BE_TB5_DTYPE_FP16:
            be_tb5_neon_sum_n_f16(
                static_cast<uint16_t*>(dst),
                reinterpret_cast<const uint16_t* const*>(srcs),
                num_srcs,
                elems);
            break;
        case BE_TB5_DTYPE_FP32:
            be_tb5_neon_sum_n_f32(
                static_cast<float*>(dst),
                reinterpret_cast<const float* const*>(srcs),
                num_srcs,
                elems);
            break;
        case BE_TB5_DTYPE_INT8:
            be_tb5_neon_sum_n_i8(
                static_cast<int8_t*>(dst),
                reinterpret_cast<const int8_t* const*>(srcs),
                num_srcs,
                elems);
            break;
    }
}

/* =========================================================================
 * Cluster Configuration & Environment Parser
 * ========================================================================= */

struct BeTb5PeerAddr {
    std::string host;
    uint16_t    port = BE_TB5_DEFAULT_PORT;
};

struct BeTb5Config {
    uint32_t rank                 = 0u;
    uint32_t world_size           = 2u;
    uint32_t num_stripes          = 2u;
    uint64_t cluster_epoch        = 1u;
    uint32_t timeout_ms           = BE_TB5_DEFAULT_TIMEOUT_MS;
    uint32_t bootstrap_timeout_ms = BE_TB5_DEFAULT_BOOTSTRAP_MS;
    size_t   pipe_chunk_bytes     = BE_TB5_DEFAULT_PIPE_CHUNK;
    std::string bind_addr;
    std::array<BeTb5PeerAddr, BE_TB5_MAX_WORLD> peers{};
};

static inline uint32_t be_tb5_parse_u32_env(const char* name, uint32_t def_v, uint32_t lo, uint32_t hi) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_v;
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v) return def_v;
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return static_cast<uint32_t>(parsed);
}

static inline uint64_t be_tb5_parse_u64_env(const char* name, uint64_t def_v) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_v;
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v || parsed == 0ULL) return def_v;
    return static_cast<uint64_t>(parsed);
}

/* Parse a peer endpoint "host:port", "[ipv6]:port", or bare "host" (uses default_port). */
static inline bool be_tb5_parse_peer_spec(const std::string& token, uint16_t default_port, BeTb5PeerAddr& out) {
    if (token.empty()) return false;
    out.port = default_port;
    if (token.front() == '[') {
        const size_t rb = token.find(']');
        if (rb == std::string::npos || rb <= 1u) return false;
        out.host = token.substr(1u, rb - 1u);
        if (rb + 1u < token.size()) {
            if (token[rb + 1u] != ':') return false;
            const unsigned long p = std::strtoul(token.c_str() + rb + 2u, nullptr, 10);
            if (p == 0ul || p > 65535ul) return false;
            out.port = static_cast<uint16_t>(p);
        }
        return !out.host.empty();
    }
    const size_t first_colon = token.find(':');
    const size_t last_colon  = token.rfind(':');
    if (first_colon != std::string::npos && first_colon == last_colon) {
        out.host = token.substr(0u, first_colon);
        const unsigned long p = std::strtoul(token.c_str() + first_colon + 1u, nullptr, 10);
        if (p == 0ul || p > 65535ul) return false;
        out.port = static_cast<uint16_t>(p);
        return !out.host.empty();
    }
    out.host = token;
    return true;
}

/* Load runtime cluster config from BE_TB5_* environment variables (zero hardcoded private IPs). */
static inline be_tb5_status_t be_tb5_config_from_env(BeTb5Config& cfg) {
    const uint16_t base_port = static_cast<uint16_t>(
        be_tb5_parse_u32_env("BE_TB5_PORT", BE_TB5_DEFAULT_PORT, 1024u, 65000u));
    cfg.num_stripes          = be_tb5_parse_u32_env("BE_TB5_STRIPES", 2u, 1u, BE_TB5_MAX_STRIPES);
    cfg.cluster_epoch        = be_tb5_parse_u64_env("BE_TB5_EPOCH", 1u);
    cfg.timeout_ms           = be_tb5_parse_u32_env("BE_TB5_TIMEOUT_MS", BE_TB5_DEFAULT_TIMEOUT_MS, 50u, 600000u);
    cfg.bootstrap_timeout_ms = be_tb5_parse_u32_env("BE_TB5_BOOTSTRAP_TIMEOUT_MS", BE_TB5_DEFAULT_BOOTSTRAP_MS, 100u, 600000u);
    if (const char* bind_ip = std::getenv("BE_TB5_BIND_ADDR"); bind_ip && bind_ip[0]) {
        cfg.bind_addr = bind_ip;
    }
    const char* peers_env = std::getenv("BE_TB5_PEERS");
    if (!peers_env || !peers_env[0]) {
        return BE_TB5_ERR_INVALID_ARG;
    }
    std::string raw(peers_env);
    uint32_t count = 0u;
    size_t pos = 0u;
    while (pos <= raw.size() && count < BE_TB5_MAX_WORLD) {
        size_t comma = raw.find(',', pos);
        if (comma == std::string::npos) comma = raw.size();
        std::string tok = raw.substr(pos, comma - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
        if (!tok.empty()) {
            if (!be_tb5_parse_peer_spec(tok, base_port, cfg.peers[count])) {
                return BE_TB5_ERR_INVALID_ARG;
            }
            ++count;
        }
        if (comma >= raw.size()) break;
        pos = comma + 1u;
    }
    if (count < 2u || count > BE_TB5_MAX_WORLD) {
        return BE_TB5_ERR_INVALID_ARG;
    }
    cfg.world_size = be_tb5_parse_u32_env("BE_TB5_WORLD_SIZE", count, 2u, BE_TB5_MAX_WORLD);
    if (cfg.world_size != count) {
        return BE_TB5_ERR_INVALID_ARG;
    }
    cfg.rank = be_tb5_parse_u32_env("BE_TB5_RANK", 0u, 0u, cfg.world_size - 1u);
    return BE_TB5_OK;
}

/* =========================================================================
 * Socket Configuration & Bounded Poll I/O Primitives
 * ========================================================================= */

static inline void be_tb5_tune_socket(int fd, uint32_t timeout_ms) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    /* Request 16 MiB socket buffers; step down cleanly to respect macOS kern.ipc.maxsockbuf. */
    static constexpr int kBufSteps[] = {
        static_cast<int>(BE_TB5_SOCKBUF_TARGET),
        8 * 1024 * 1024,
        4 * 1024 * 1024,
        2 * 1024 * 1024,
        1 * 1024 * 1024,
    };
    for (int sz : kBufSteps) {
        if (::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz)) == 0) break;
    }
    for (int sz : kBufSteps) {
        if (::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz)) == 0) break;
    }
    struct timeval tv{};
    tv.tv_sec  = static_cast<time_t>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000u) * 1000u);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static inline bool be_tb5_send_by(
    int fd, const void* buf, size_t len, std::chrono::steady_clock::time_point deadline)
{
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0u;
    while (sent < len) {
        const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem_ms <= 0) return false;
        struct pollfd pfd{fd, POLLOUT, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(rem_ms, 5000)));
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) continue;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        const ssize_t n = ::send(fd, p + sent, len - sent, MSG_DONTWAIT | BE_TB5_SEND_FLAGS);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static inline bool be_tb5_recv_by(
    int fd, void* buf, size_t len, std::chrono::steady_clock::time_point deadline)
{
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0u;
    while (got < len) {
        const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem_ms <= 0) return false;
        struct pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(rem_ms, 5000)));
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) continue;
        if (pfd.revents & (POLLERR | POLLNVAL)) return false;
        const ssize_t n = ::recv(fd, p + got, len - got, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

/* =========================================================================
 * Full-Duplex Poll-Multiplexed Striped Lane Exchange Engine
 * ========================================================================= */

struct BeTb5LaneTask {
    int            fd               = -1;
    BeTb5FrameHdr  tx_hdr{};
    const uint8_t* tx_data          = nullptr;
    size_t         tx_len           = 0u;
    size_t         tx_off           = 0u;
    bool           do_tx            = false;

    BeTb5FrameHdr  rx_hdr{};
    uint8_t*       rx_data          = nullptr;
    size_t         rx_len           = 0u;
    size_t         rx_off           = 0u;
    bool           do_rx            = false;
    bool           rx_hdr_validated = false;

    uint64_t       expected_epoch   = 0u;
    uint64_t       expected_seq     = 0u;
    uint32_t       expected_src     = 0u;
    uint32_t       expected_dst     = 0u;
    uint16_t       expected_op      = 0u;
    uint16_t       expected_stripe  = 0u;
    uint32_t       expected_tag     = 0u;
};

static inline be_tb5_status_t be_tb5_validate_rx_hdr(const BeTb5LaneTask& t) {
    if (!be_tb5_hdr_integrity_ok(t.rx_hdr)) {
        return BE_TB5_ERR_PROTOCOL;
    }
    if (t.rx_hdr.cluster_epoch != t.expected_epoch) {
        return BE_TB5_ERR_EPOCH_MISMATCH;
    }
    if (t.rx_hdr.step_seq != t.expected_seq) {
        return BE_TB5_ERR_SEQ_MISMATCH;
    }
    if (t.rx_hdr.src_rank != t.expected_src ||
        t.rx_hdr.dst_rank != t.expected_dst ||
        t.rx_hdr.op_kind != t.expected_op ||
        t.rx_hdr.stripe_idx != t.expected_stripe ||
        t.rx_hdr.tag != t.expected_tag ||
        t.rx_hdr.payload_bytes != t.rx_len) {
        return BE_TB5_ERR_PROTOCOL;
    }
    return BE_TB5_OK;
}

static inline be_tb5_status_t be_tb5_xchg_lanes(
    BeTb5LaneTask* tasks,
    size_t num_tasks,
    std::chrono::steady_clock::time_point deadline)
{
    static constexpr size_t kMaxLanes = BE_TB5_MAX_WORLD * BE_TB5_MAX_STRIPES;
    if (num_tasks == 0u) return BE_TB5_OK;
    if (num_tasks > kMaxLanes) return BE_TB5_ERR_INVALID_ARG;

    struct pollfd pfds[kMaxLanes];
    size_t lane_map[kMaxLanes];

    /* Opportunistic non-blocking TX kick: avoids a redundant leading poll() syscall on small decode frames. */
    for (size_t i = 0u; i < num_tasks; ++i) {
        BeTb5LaneTask& t = tasks[i];
        if (!t.do_tx || t.tx_off >= sizeof(BeTb5FrameHdr) + t.tx_len) continue;
        if (t.fd < 0) return BE_TB5_ERR_LINK_LOST;
        struct iovec iov[2];
        int iovcnt = 0;
        iov[iovcnt].iov_base = reinterpret_cast<uint8_t*>(&t.tx_hdr) + t.tx_off;
        iov[iovcnt].iov_len  = sizeof(BeTb5FrameHdr) - t.tx_off;
        ++iovcnt;
        if (t.tx_len > 0u) {
            iov[iovcnt].iov_base = const_cast<uint8_t*>(t.tx_data);
            iov[iovcnt].iov_len  = t.tx_len;
            ++iovcnt;
        }
        struct msghdr msg{};
        msg.msg_iov    = iov;
        msg.msg_iovlen = iovcnt;
        const ssize_t n = ::sendmsg(t.fd, &msg, MSG_DONTWAIT | BE_TB5_SEND_FLAGS);
        if (n < 0) {
            if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return BE_TB5_ERR_LINK_LOST;
            }
        } else if (n == 0) {
            return BE_TB5_ERR_LINK_LOST;
        } else {
            t.tx_off += static_cast<size_t>(n);
        }
    }

    for (;;) {
        size_t active = 0u;
        for (size_t i = 0u; i < num_tasks; ++i) {
            BeTb5LaneTask& t = tasks[i];
            short ev = 0;
            if (t.do_tx && t.tx_off < sizeof(BeTb5FrameHdr) + t.tx_len) {
                ev |= POLLOUT;
            }
            if (t.do_rx && t.rx_off < sizeof(BeTb5FrameHdr) + t.rx_len) {
                ev |= POLLIN;
            }
            if (ev != 0) {
                if (t.fd < 0) return BE_TB5_ERR_LINK_LOST;
                pfds[active].fd      = t.fd;
                pfds[active].events  = ev;
                pfds[active].revents = 0;
                lane_map[active]     = i;
                ++active;
            }
        }
        if (active == 0u) return BE_TB5_OK;

        const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem_ms <= 0) {
            return BE_TB5_ERR_LINK_LOST;
        }
        const int wait_ms = static_cast<int>(std::min<int64_t>(rem_ms, 5000));
        const int pr = ::poll(pfds, static_cast<nfds_t>(active), wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return BE_TB5_ERR_LINK_LOST;
        }
        if (pr == 0) continue;

        for (size_t k = 0u; k < active; ++k) {
            const short rev = pfds[k].revents;
            if (rev == 0) continue;
            BeTb5LaneTask& t = tasks[lane_map[k]];

            if (rev & (POLLERR | POLLNVAL)) {
                return BE_TB5_ERR_LINK_LOST;
            }
            if ((rev & POLLHUP) && !(rev & (POLLIN | POLLOUT)) &&
                !(t.do_rx && t.rx_off < sizeof(BeTb5FrameHdr) + t.rx_len)) {
                return BE_TB5_ERR_LINK_LOST;
            }

            if ((rev & POLLOUT) && t.do_tx && t.tx_off < sizeof(BeTb5FrameHdr) + t.tx_len) {
                struct iovec iov[2];
                int iovcnt = 0;
                if (t.tx_off < sizeof(BeTb5FrameHdr)) {
                    iov[iovcnt].iov_base = reinterpret_cast<uint8_t*>(&t.tx_hdr) + t.tx_off;
                    iov[iovcnt].iov_len  = sizeof(BeTb5FrameHdr) - t.tx_off;
                    ++iovcnt;
                    if (t.tx_len > 0u) {
                        iov[iovcnt].iov_base = const_cast<uint8_t*>(t.tx_data);
                        iov[iovcnt].iov_len  = t.tx_len;
                        ++iovcnt;
                    }
                } else {
                    const size_t body_off = t.tx_off - sizeof(BeTb5FrameHdr);
                    iov[iovcnt].iov_base  = const_cast<uint8_t*>(t.tx_data + body_off);
                    iov[iovcnt].iov_len   = t.tx_len - body_off;
                    ++iovcnt;
                }
                struct msghdr msg{};
                msg.msg_iov    = iov;
                msg.msg_iovlen = iovcnt;
                const ssize_t n = ::sendmsg(t.fd, &msg, MSG_DONTWAIT | BE_TB5_SEND_FLAGS);
                if (n < 0) {
                    if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                        return BE_TB5_ERR_LINK_LOST;
                    }
                } else if (n == 0) {
                    return BE_TB5_ERR_LINK_LOST;
                } else {
                    t.tx_off += static_cast<size_t>(n);
                }
            }

            if ((rev & (POLLIN | POLLHUP)) && t.do_rx && t.rx_off < sizeof(BeTb5FrameHdr) + t.rx_len) {
                struct iovec iov[2];
                int iovcnt = 0;
                if (t.rx_off < sizeof(BeTb5FrameHdr)) {
                    iov[iovcnt].iov_base = reinterpret_cast<uint8_t*>(&t.rx_hdr) + t.rx_off;
                    iov[iovcnt].iov_len  = sizeof(BeTb5FrameHdr) - t.rx_off;
                    ++iovcnt;
                    if (t.rx_len > 0u) {
                        iov[iovcnt].iov_base = t.rx_data;
                        iov[iovcnt].iov_len  = t.rx_len;
                        ++iovcnt;
                    }
                } else {
                    const size_t body_off = t.rx_off - sizeof(BeTb5FrameHdr);
                    iov[iovcnt].iov_base  = t.rx_data + body_off;
                    iov[iovcnt].iov_len   = t.rx_len - body_off;
                    ++iovcnt;
                }
                struct msghdr msg{};
                msg.msg_iov    = iov;
                msg.msg_iovlen = iovcnt;
                const ssize_t n = ::recvmsg(t.fd, &msg, MSG_DONTWAIT);
                if (n < 0) {
                    if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                        return BE_TB5_ERR_LINK_LOST;
                    }
                } else if (n == 0) {
                    return BE_TB5_ERR_LINK_LOST;
                } else {
                    t.rx_off += static_cast<size_t>(n);
                    if (!t.rx_hdr_validated && t.rx_off >= sizeof(BeTb5FrameHdr)) {
                        const be_tb5_status_t vst = be_tb5_validate_rx_hdr(t);
                        if (vst != BE_TB5_OK) return vst;
                        t.rx_hdr_validated = true;
                    }
                }
            }
        }
    }
}

/* =========================================================================
 * Async Pipeline-Parallel Microbatch Ticket & Telemetry Stats
 * ========================================================================= */

struct BeTb5PpTicket {
    std::mutex              mu;
    std::condition_variable cv;
    bool                    done   = true;
    be_tb5_status_t         status = BE_TB5_OK;
    uint32_t                dst_rank = 0u;
    uint32_t                tag      = 0u;
    uint64_t                seq      = 0u;
    size_t                  bytes    = 0u;
};

struct BeTb5Stats {
    uint64_t collectives_completed  = 0u;
    uint64_t pp_sends_completed     = 0u;
    uint64_t pp_recvs_completed     = 0u;
    uint64_t bytes_sent             = 0u;
    uint64_t bytes_received         = 0u;
    uint64_t stray_epoch_rejections = 0u;
    uint64_t link_drop_faults       = 0u;
};

struct BeTb5BenchResult {
    size_t   payload_bytes = 0u;
    uint32_t warmup_iters  = 0u;
    uint32_t measure_iters = 0u;
    double   min_us        = 0.0;
    double   median_us     = 0.0;
    double   p99_us        = 0.0;
    double   mean_us       = 0.0;
    double   alg_bw_gb_s   = 0.0;
    double   bus_bw_gb_s   = 0.0;
};

/* =========================================================================
 * Main Multi-Stream Striped Thunderbolt 5 Communicator (BeTb5Comm)
 * ========================================================================= */

class BeTb5Comm {
public:
    BeTb5Comm() {
        for (uint32_t r = 0u; r < BE_TB5_MAX_WORLD; ++r) {
            for (uint32_t s = 0u; s < BE_TB5_MAX_STRIPES; ++s) {
                peer_fds_[r][s] = -1;
            }
            pp_tx_seq_[r] = 1u;
            pp_rx_seq_[r] = 1u;
        }
    }

    ~BeTb5Comm() { destroy(); }

    BeTb5Comm(const BeTb5Comm&) = delete;
    BeTb5Comm& operator=(const BeTb5Comm&) = delete;

    be_tb5_status_t init(const BeTb5Config& cfg) {
        if (ready_) destroy();
        if (cfg.world_size < 2u || cfg.world_size > BE_TB5_MAX_WORLD ||
            cfg.rank >= cfg.world_size ||
            cfg.num_stripes < 1u || cfg.num_stripes > BE_TB5_MAX_STRIPES ||
            cfg.cluster_epoch == 0u || cfg.timeout_ms < 50u) {
            return BE_TB5_ERR_INVALID_ARG;
        }
        for (uint32_t r = 0u; r < cfg.world_size; ++r) {
            if (cfg.peers[r].host.empty() || cfg.peers[r].port == 0u) {
                return BE_TB5_ERR_INVALID_ARG;
            }
        }

        cfg_ = cfg;
        if (cfg_.pipe_chunk_bytes < BE_TB5_PAGE_ALIGN) {
            cfg_.pipe_chunk_bytes = BE_TB5_DEFAULT_PIPE_CHUNK;
        }
        cfg_.pipe_chunk_bytes = be_tb5_align_up(cfg_.pipe_chunk_bytes, BE_TB5_PAGE_ALIGN);

        faulted_.store(false, std::memory_order_relaxed);
        last_fault_.store(static_cast<int32_t>(BE_TB5_OK), std::memory_order_relaxed);
        coll_seq_ = 1u;
        reset_stats();
        for (uint32_t r = 0u; r < BE_TB5_MAX_WORLD; ++r) {
            pp_tx_seq_[r] = 1u;
            pp_rx_seq_[r] = 1u;
        }

        /* Pre-register 16 KiB-aligned UMA staging buffers (zero hot-path mallocs). */
        for (uint32_t r = 0u; r < cfg_.world_size; ++r) {
            if (small_rx_[r].allocate(BE_TB5_SMALL_MSG_THRESHOLD) != BE_TB5_OK) {
                destroy();
                return BE_TB5_ERR_ALLOC_FAILED;
            }
            for (int bank = 0; bank < 2; ++bank) {
                if (ring_rx_[bank][r].allocate(cfg_.pipe_chunk_bytes) != BE_TB5_OK) {
                    destroy();
                    return BE_TB5_ERR_ALLOC_FAILED;
                }
            }
        }

        const be_tb5_status_t bst = bootstrap_mesh();
        if (bst != BE_TB5_OK) {
            destroy();
            return bst;
        }

        start_workers();
        ready_ = true;

        /* Startup synchronization barrier (step_seq = 0). */
        const be_tb5_status_t bar = barrier_internal(0u);
        if (bar != BE_TB5_OK) {
            destroy();
            return bar;
        }
        return BE_TB5_OK;
    }

    void destroy() {
        stop_workers();
        ready_ = false;
        for (uint32_t r = 0u; r < BE_TB5_MAX_WORLD; ++r) {
            for (uint32_t s = 0u; s < BE_TB5_MAX_STRIPES; ++s) {
                if (peer_fds_[r][s] >= 0) {
                    ::close(peer_fds_[r][s]);
                    peer_fds_[r][s] = -1;
                }
            }
            small_rx_[r].release();
            ring_rx_[0][r].release();
            ring_rx_[1][r].release();
        }
    }

    bool is_ready() const { return ready_ && !faulted_.load(std::memory_order_acquire); }
    bool is_faulted() const { return faulted_.load(std::memory_order_acquire); }
    be_tb5_status_t last_fault() const { return static_cast<be_tb5_status_t>(last_fault_.load(std::memory_order_acquire)); }
    uint32_t rank() const { return cfg_.rank; }
    uint32_t world_size() const { return cfg_.world_size; }
    uint32_t num_stripes() const { return cfg_.num_stripes; }
    uint64_t cluster_epoch() const { return cfg_.cluster_epoch; }
    uint64_t next_step_seq() const { return coll_seq_; }
    BeTb5Stats stats() const {
        BeTb5Stats out{};
        out.collectives_completed  = stat_collectives_.load(std::memory_order_relaxed);
        out.pp_sends_completed     = stat_pp_sends_.load(std::memory_order_relaxed);
        out.pp_recvs_completed     = stat_pp_recvs_.load(std::memory_order_relaxed);
        out.bytes_sent             = stat_bytes_sent_.load(std::memory_order_relaxed);
        out.bytes_received         = stat_bytes_recv_.load(std::memory_order_relaxed);
        out.stray_epoch_rejections = stat_stray_epoch_.load(std::memory_order_relaxed);
        out.link_drop_faults       = stat_link_faults_.load(std::memory_order_relaxed);
        return out;
    }

    /* Access pre-registered 16 KiB-aligned Metal UMA staging buffer for inspection or no-copy binding. */
    const BeTb5UmaBuffer& small_staging_buffer(uint32_t peer_idx) const {
        return small_rx_[peer_idx % BE_TB5_MAX_WORLD];
    }

    /* Raw peer socket accessor for fault-injection testing only. */
    int peer_fd_for_test(uint32_t peer_rank, uint32_t stripe_idx) const {
        if (peer_rank >= BE_TB5_MAX_WORLD || stripe_idx >= BE_TB5_MAX_STRIPES) return -1;
        return peer_fds_[peer_rank][stripe_idx];
    }

    /* =====================================================================
     * Barrier
     * ===================================================================== */
    be_tb5_status_t barrier() {
        be_tb5_status_t pre = check_ready();
        if (pre != BE_TB5_OK) return pre;
        const uint64_t seq = coll_seq_++;
        return barrier_internal(seq);
    }

    /* =====================================================================
     * AllReduce (Small Direct Exchange <= 128 KiB / Striped Ring > 128 KiB)
     * ===================================================================== */
    be_tb5_status_t allreduce(void* buf, size_t elems, be_tb5_dtype_t dtype) {
        be_tb5_status_t pre = check_ready();
        if (pre != BE_TB5_OK) return pre;
        if (elems == 0u) return BE_TB5_OK;
        const size_t elem_bytes = be_tb5_dtype_size(dtype);
        if (!buf || elem_bytes == 0u) return BE_TB5_ERR_INVALID_ARG;
        const size_t total_bytes = elems * elem_bytes;
        if (total_bytes > std::numeric_limits<uint32_t>::max()) return BE_TB5_ERR_INVALID_ARG;

        const uint64_t seq = coll_seq_++;
        be_tb5_status_t st = BE_TB5_OK;
        if (total_bytes <= BE_TB5_SMALL_MSG_THRESHOLD) {
            st = allreduce_small_direct(buf, elems, elem_bytes, dtype, seq);
        } else {
            st = allreduce_large_striped(buf, elems, elem_bytes, dtype, seq);
        }
        if (st == BE_TB5_OK) {
            stat_collectives_.fetch_add(1u, std::memory_order_relaxed);
        }
        return st;
    }

    /* =====================================================================
     * AllGather (Exact Token-ID / Sampling / Router-Route Synchronization)
     * ===================================================================== */
    be_tb5_status_t allgather(const void* send_buf, void* recv_buf, size_t bytes_per_rank) {
        be_tb5_status_t pre = check_ready();
        if (pre != BE_TB5_OK) return pre;
        if (bytes_per_rank == 0u) return BE_TB5_OK;
        if (!send_buf || !recv_buf) return BE_TB5_ERR_INVALID_ARG;
        if (bytes_per_rank > std::numeric_limits<uint32_t>::max()) return BE_TB5_ERR_INVALID_ARG;

        auto* dst_base = static_cast<uint8_t*>(recv_buf);
        uint8_t* local_slot = dst_base + cfg_.rank * bytes_per_rank;
        if (local_slot != send_buf) {
            std::memcpy(local_slot, send_buf, bytes_per_rank);
        }

        const uint64_t seq = coll_seq_++;
        const uint32_t use_stripes = (bytes_per_rank <= BE_TB5_SMALL_MSG_THRESHOLD) ? 1u : cfg_.num_stripes;
        const auto deadline = make_deadline();

        BeTb5LaneTask tasks[BE_TB5_MAX_WORLD * BE_TB5_MAX_STRIPES];
        size_t ntasks = 0u;
        const auto* src_bytes = static_cast<const uint8_t*>(send_buf);

        for (uint32_t p = 0u; p < cfg_.world_size; ++p) {
            if (p == cfg_.rank) continue;
            uint8_t* peer_dst = dst_base + p * bytes_per_rank;
            for (uint32_t s = 0u; s < use_stripes; ++s) {
                size_t off = 0u;
                size_t len = 0u;
                stripe_span(bytes_per_rank, use_stripes, s, off, len);
                if (len == 0u) continue;
                BeTb5LaneTask& t = tasks[ntasks++];
                t = BeTb5LaneTask{};
                t.fd              = peer_fds_[p][s];
                t.do_tx           = true;
                t.tx_data         = src_bytes + off;
                t.tx_len          = len;
                t.tx_hdr          = be_tb5_make_hdr(
                    cfg_.cluster_epoch, seq, cfg_.rank, p,
                    BE_TB5_OP_ALLGATHER, static_cast<uint16_t>(s), 0u, static_cast<uint32_t>(len));
                t.do_rx           = true;
                t.rx_data         = peer_dst + off;
                t.rx_len          = len;
                t.expected_epoch  = cfg_.cluster_epoch;
                t.expected_seq    = seq;
                t.expected_src    = p;
                t.expected_dst    = cfg_.rank;
                t.expected_op     = static_cast<uint16_t>(BE_TB5_OP_ALLGATHER);
                t.expected_stripe = static_cast<uint16_t>(s);
                t.expected_tag    = 0u;
            }
        }

        const be_tb5_status_t st = be_tb5_xchg_lanes(tasks, ntasks, deadline);
        if (st != BE_TB5_OK) return trip_fault(st);

        stat_bytes_sent_.fetch_add(static_cast<uint64_t>(cfg_.world_size - 1u) * bytes_per_rank, std::memory_order_relaxed);
        stat_bytes_recv_.fetch_add(static_cast<uint64_t>(cfg_.world_size - 1u) * bytes_per_rank, std::memory_order_relaxed);
        stat_collectives_.fetch_add(1u, std::memory_order_relaxed);
        return BE_TB5_OK;
    }

    /* =====================================================================
     * Broadcast (Root -> All Ranks)
     * ===================================================================== */
    be_tb5_status_t broadcast(void* buf, size_t bytes, uint32_t root_rank) {
        be_tb5_status_t pre = check_ready();
        if (pre != BE_TB5_OK) return pre;
        if (root_rank >= cfg_.world_size) return BE_TB5_ERR_INVALID_ARG;
        if (bytes == 0u) return BE_TB5_OK;
        if (!buf || bytes > std::numeric_limits<uint32_t>::max()) return BE_TB5_ERR_INVALID_ARG;

        const uint64_t seq = coll_seq_++;
        const uint32_t use_stripes = (bytes <= BE_TB5_SMALL_MSG_THRESHOLD) ? 1u : cfg_.num_stripes;
        const auto deadline = make_deadline();

        BeTb5LaneTask tasks[BE_TB5_MAX_WORLD * BE_TB5_MAX_STRIPES];
        size_t ntasks = 0u;
        auto* raw = static_cast<uint8_t*>(buf);

        if (cfg_.rank == root_rank) {
            for (uint32_t p = 0u; p < cfg_.world_size; ++p) {
                if (p == root_rank) continue;
                for (uint32_t s = 0u; s < use_stripes; ++s) {
                    size_t off = 0u;
                    size_t len = 0u;
                    stripe_span(bytes, use_stripes, s, off, len);
                    if (len == 0u) continue;
                    BeTb5LaneTask& t = tasks[ntasks++];
                    t = BeTb5LaneTask{};
                    t.fd      = peer_fds_[p][s];
                    t.do_tx   = true;
                    t.tx_data = raw + off;
                    t.tx_len  = len;
                    t.tx_hdr  = be_tb5_make_hdr(
                        cfg_.cluster_epoch, seq, root_rank, p,
                        BE_TB5_OP_BROADCAST, static_cast<uint16_t>(s), root_rank, static_cast<uint32_t>(len));
                }
            }
        } else {
            for (uint32_t s = 0u; s < use_stripes; ++s) {
                size_t off = 0u;
                size_t len = 0u;
                stripe_span(bytes, use_stripes, s, off, len);
                if (len == 0u) continue;
                BeTb5LaneTask& t = tasks[ntasks++];
                t = BeTb5LaneTask{};
                t.fd              = peer_fds_[root_rank][s];
                t.do_rx           = true;
                t.rx_data         = raw + off;
                t.rx_len          = len;
                t.expected_epoch  = cfg_.cluster_epoch;
                t.expected_seq    = seq;
                t.expected_src    = root_rank;
                t.expected_dst    = cfg_.rank;
                t.expected_op     = static_cast<uint16_t>(BE_TB5_OP_BROADCAST);
                t.expected_stripe = static_cast<uint16_t>(s);
                t.expected_tag    = root_rank;
            }
        }

        const be_tb5_status_t st = be_tb5_xchg_lanes(tasks, ntasks, deadline);
        if (st != BE_TB5_OK) return trip_fault(st);

        if (cfg_.rank == root_rank) {
            stat_bytes_sent_.fetch_add(static_cast<uint64_t>(cfg_.world_size - 1u) * bytes, std::memory_order_relaxed);
        } else {
            stat_bytes_recv_.fetch_add(bytes, std::memory_order_relaxed);
        }
        stat_collectives_.fetch_add(1u, std::memory_order_relaxed);
        return BE_TB5_OK;
    }

    /* =====================================================================
     * Pipeline Parallelism (PP=2/3) Async Microbatch Send & Stage Recv Wait
     * ===================================================================== */
    be_tb5_status_t pp_send_async(
        uint32_t dst_rank,
        uint16_t stage_id,
        uint16_t microbatch_id,
        const void* buf,
        size_t bytes,
        BeTb5PpTicket* ticket)
    {
        be_tb5_status_t pre = check_ready();
        if (pre != BE_TB5_OK) return pre;
        if (dst_rank >= cfg_.world_size || dst_rank == cfg_.rank || !ticket) {
            return BE_TB5_ERR_INVALID_ARG;
        }
        if (bytes > 0u && !buf) return BE_TB5_ERR_INVALID_ARG;
        if (bytes > std::numeric_limits<uint32_t>::max()) return BE_TB5_ERR_INVALID_ARG;

        const uint32_t tag = (static_cast<uint32_t>(stage_id) << 16) | static_cast<uint32_t>(microbatch_id);
        uint64_t seq = 0u;
        {
            std::lock_guard<std::mutex> lk(pp_queue_mu_);
            seq = pp_tx_seq_[dst_rank]++;
            {
                std::lock_guard<std::mutex> tlk(ticket->mu);
                ticket->done     = false;
                ticket->status   = BE_TB5_OK;
                ticket->dst_rank = dst_rank;
                ticket->tag      = tag;
                ticket->seq      = seq;
                ticket->bytes    = bytes;
            }
            pp_queue_.push_back(PpJob{dst_rank, tag, seq, static_cast<const uint8_t*>(buf), bytes, ticket});
        }
        pp_queue_cv_.notify_one();
        return BE_TB5_OK;
    }

    be_tb5_status_t pp_send_wait(BeTb5PpTicket* ticket) {
        if (!ticket) return BE_TB5_ERR_INVALID_ARG;
        std::unique_lock<std::mutex> lk(ticket->mu);
        ticket->cv.wait(lk, [ticket]() { return ticket->done; });
        return ticket->status;
    }

    be_tb5_status_t pp_recv_wait(
        uint32_t src_rank,
        uint16_t stage_id,
        uint16_t microbatch_id,
        void* buf,
        size_t bytes)
    {
        be_tb5_status_t pre = check_ready();
        if (pre != BE_TB5_OK) return pre;
        if (src_rank >= cfg_.world_size || src_rank == cfg_.rank) {
            return BE_TB5_ERR_INVALID_ARG;
        }
        if (bytes > 0u && !buf) return BE_TB5_ERR_INVALID_ARG;
        if (bytes > std::numeric_limits<uint32_t>::max()) return BE_TB5_ERR_INVALID_ARG;

        const uint32_t tag = (static_cast<uint32_t>(stage_id) << 16) | static_cast<uint32_t>(microbatch_id);
        const uint64_t seq = pp_rx_seq_[src_rank]++;
        const uint32_t use_stripes = (bytes <= BE_TB5_SMALL_MSG_THRESHOLD) ? 1u : cfg_.num_stripes;
        const auto deadline = make_deadline();

        BeTb5LaneTask tasks[BE_TB5_MAX_STRIPES];
        size_t ntasks = 0u;
        auto* raw = static_cast<uint8_t*>(buf);

        for (uint32_t s = 0u; s < use_stripes; ++s) {
            size_t off = 0u;
            size_t len = 0u;
            if (bytes == 0u) {
                if (s > 0u) continue;
                off = 0u;
                len = 0u;
            } else {
                stripe_span(bytes, use_stripes, s, off, len);
                if (len == 0u) continue;
            }
            BeTb5LaneTask& t = tasks[ntasks++];
            t = BeTb5LaneTask{};
            t.fd              = peer_fds_[src_rank][s];
            t.do_rx           = true;
            t.rx_data         = raw + off;
            t.rx_len          = len;
            t.expected_epoch  = cfg_.cluster_epoch;
            t.expected_seq    = seq;
            t.expected_src    = src_rank;
            t.expected_dst    = cfg_.rank;
            t.expected_op     = static_cast<uint16_t>(BE_TB5_OP_PP_MICROBATCH);
            t.expected_stripe = static_cast<uint16_t>(s);
            t.expected_tag    = tag;
        }

        const be_tb5_status_t st = be_tb5_xchg_lanes(tasks, ntasks, deadline);
        if (st != BE_TB5_OK) return trip_fault(st);

        stat_bytes_recv_.fetch_add(bytes, std::memory_order_relaxed);
        stat_pp_recvs_.fetch_add(1u, std::memory_order_relaxed);
        return BE_TB5_OK;
    }

    /* =====================================================================
     * Built-in TB5 Wire-Speed AllReduce Micro-Bench Helper
     * ===================================================================== */
    be_tb5_status_t bench_allreduce(
        size_t payload_bytes,
        be_tb5_dtype_t dtype,
        uint32_t warmup_iters,
        uint32_t measure_iters,
        BeTb5BenchResult& out)
    {
        be_tb5_status_t pre = check_ready();
        if (pre != BE_TB5_OK) return pre;
        const size_t eb = be_tb5_dtype_size(dtype);
        if (eb == 0u || payload_bytes < eb || (payload_bytes % eb) != 0u || measure_iters == 0u) {
            return BE_TB5_ERR_INVALID_ARG;
        }
        const size_t elems = payload_bytes / eb;

        BeTb5UmaBuffer buf;
        be_tb5_status_t ast = buf.allocate(payload_bytes);
        if (ast != BE_TB5_OK) return ast;

        /* Deterministic finite pattern so BF16/FP16 never overflows during repeated iterations. */
        if (dtype == BE_TB5_DTYPE_BF16) {
            auto* p = reinterpret_cast<uint16_t*>(buf.data());
            const uint16_t val = be_tb5_f32_to_bf16_rne_scalar(0.015625f * static_cast<float>(cfg_.rank + 1u));
            std::fill_n(p, elems, val);
        } else if (dtype == BE_TB5_DTYPE_FP16) {
            auto* p = reinterpret_cast<uint16_t*>(buf.data());
            const uint16_t val = be_tb5_f32_to_f16_rne_scalar(0.015625f * static_cast<float>(cfg_.rank + 1u));
            std::fill_n(p, elems, val);
        } else if (dtype == BE_TB5_DTYPE_FP32) {
            auto* p = reinterpret_cast<float*>(buf.data());
            std::fill_n(p, elems, 0.015625f * static_cast<float>(cfg_.rank + 1u));
        } else {
            std::memset(buf.data(), static_cast<int>(cfg_.rank + 1u), elems);
        }

        for (uint32_t i = 0u; i < warmup_iters; ++i) {
            be_tb5_status_t st = allreduce(buf.data(), elems, dtype);
            if (st != BE_TB5_OK) return st;
        }
        be_tb5_status_t bst = barrier();
        if (bst != BE_TB5_OK) return bst;

        std::vector<double> samples_us;
        samples_us.reserve(measure_iters);
        double sum_us = 0.0;

        for (uint32_t i = 0u; i < measure_iters; ++i) {
            const uint64_t t0 = be_tb5_now_ns();
            be_tb5_status_t st = allreduce(buf.data(), elems, dtype);
            const uint64_t t1 = be_tb5_now_ns();
            if (st != BE_TB5_OK) return st;
            const double us = static_cast<double>(t1 - t0) / 1000.0;
            samples_us.push_back(us);
            sum_us += us;
        }

        std::sort(samples_us.begin(), samples_us.end());
        out.payload_bytes = payload_bytes;
        out.warmup_iters  = warmup_iters;
        out.measure_iters = measure_iters;
        out.min_us        = samples_us.front();
        out.median_us     = samples_us[samples_us.size() / 2u];
        const size_t p99i = std::min<size_t>(
            samples_us.size() - 1u,
            static_cast<size_t>(std::ceil(0.99 * static_cast<double>(samples_us.size()))) - 1u);
        out.p99_us        = samples_us[p99i];
        out.mean_us       = sum_us / static_cast<double>(measure_iters);

        /* Algorithmic BW = payload / median_time; Bus BW = Alg BW * 2*(W-1)/W. */
        if (out.median_us > 0.0) {
            out.alg_bw_gb_s = static_cast<double>(payload_bytes) / (out.median_us * 1000.0);
            const double w = static_cast<double>(cfg_.world_size);
            out.bus_bw_gb_s = out.alg_bw_gb_s * (2.0 * (w - 1.0) / w);
        } else {
            out.alg_bw_gb_s = 0.0;
            out.bus_bw_gb_s = 0.0;
        }
        return BE_TB5_OK;
    }

private:
    struct PpJob {
        uint32_t       dst_rank = 0u;
        uint32_t       tag      = 0u;
        uint64_t       seq      = 0u;
        const uint8_t* data     = nullptr;
        size_t         bytes    = 0u;
        BeTb5PpTicket* ticket   = nullptr;
    };

    struct ReduceJob {
        be_tb5_dtype_t dtype = BE_TB5_DTYPE_BF16;
        void*          dst   = nullptr;
        const void*    srcs[BE_TB5_MAX_WORLD]{};
        uint32_t       num_srcs = 0u;
        size_t         elems    = 0u;
    };

    be_tb5_status_t check_ready() const {
        if (!ready_) return BE_TB5_ERR_NOT_READY;
        if (faulted_.load(std::memory_order_acquire)) {
            const be_tb5_status_t prev = last_fault();
            return (prev != BE_TB5_OK) ? prev : BE_TB5_ERR_FAULTED;
        }
        return BE_TB5_OK;
    }

    void reset_stats() {
        stat_collectives_.store(0u, std::memory_order_relaxed);
        stat_pp_sends_.store(0u, std::memory_order_relaxed);
        stat_pp_recvs_.store(0u, std::memory_order_relaxed);
        stat_bytes_sent_.store(0u, std::memory_order_relaxed);
        stat_bytes_recv_.store(0u, std::memory_order_relaxed);
        stat_stray_epoch_.store(0u, std::memory_order_relaxed);
        stat_link_faults_.store(0u, std::memory_order_relaxed);
    }

    be_tb5_status_t trip_fault(be_tb5_status_t st) {
        if (st == BE_TB5_ERR_LINK_LOST) {
            stat_link_faults_.fetch_add(1u, std::memory_order_relaxed);
        } else if (st == BE_TB5_ERR_EPOCH_MISMATCH) {
            stat_stray_epoch_.fetch_add(1u, std::memory_order_relaxed);
        }
        int32_t expected = static_cast<int32_t>(BE_TB5_OK);
        last_fault_.compare_exchange_strong(expected, static_cast<int32_t>(st), std::memory_order_acq_rel);
        faulted_.store(true, std::memory_order_release);
        return st;
    }

    std::chrono::steady_clock::time_point make_deadline() const {
        return std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.timeout_ms);
    }

    static inline void stripe_span(size_t total, uint32_t stripes, uint32_t s, size_t& off, size_t& len) {
        const size_t base = total / stripes;
        const size_t rem  = total % stripes;
        len = base + (s < rem ? 1u : 0u);
        off = static_cast<size_t>(s) * base + std::min<size_t>(s, rem);
    }

    static inline void rank_slice_elems(size_t total_elems, uint32_t world, uint32_t r, size_t& begin, size_t& len) {
        const size_t base = total_elems / world;
        const size_t rem  = total_elems % world;
        len   = base + (r < rem ? 1u : 0u);
        begin = static_cast<size_t>(r) * base + std::min<size_t>(r, rem);
    }

    /* Bind listening TCP socket supporting IPv4 and IPv6 without triggering needless wildcard binds. */
    int open_listen_socket(const std::string& host, uint16_t port) const {
        struct addrinfo hints{};
        hints.ai_family   = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags    = AI_PASSIVE;

        const char* bind_host = nullptr;
        if (!cfg_.bind_addr.empty()) {
            bind_host = cfg_.bind_addr.c_str();
        } else if (!host.empty()) {
            struct in_addr  v4{};
            struct in6_addr v6{};
            if (::inet_pton(AF_INET, host.c_str(), &v4) == 1 ||
                ::inet_pton(AF_INET6, host.c_str(), &v6) == 1) {
                bind_host = host.c_str();
            }
        }

        char pbuf[16];
        std::snprintf(pbuf, sizeof(pbuf), "%u", static_cast<unsigned>(port));
        struct addrinfo* res = nullptr;
        if (::getaddrinfo(bind_host, pbuf, &hints, &res) != 0 || !res) {
            return -1;
        }

        int srv = -1;
        for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
            int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (fd < 0) continue;
            int one = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
            if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 32) == 0) {
                srv = fd;
                break;
            }
            ::close(fd);
        }
        ::freeaddrinfo(res);
        return srv;
    }

    /* Deadlock-free symmetric pairwise full-mesh bootstrap:
     * For every pair (lo < hi), lo accepts num_stripes lanes from hi while hi connects to lo. */
    be_tb5_status_t bootstrap_mesh() {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(cfg_.bootstrap_timeout_ms);
        const uint32_t expected_tag = (cfg_.world_size << 8) | cfg_.num_stripes;
        const bool need_accept = (cfg_.rank + 1u < cfg_.world_size);

        int listen_fd = -1;
        if (need_accept) {
            listen_fd = open_listen_socket(cfg_.peers[cfg_.rank].host, cfg_.peers[cfg_.rank].port);
            if (listen_fd < 0) return BE_TB5_ERR_SOCKET;
        }

        std::atomic<int32_t> accept_status{static_cast<int32_t>(BE_TB5_OK)};
        std::atomic<uint64_t> stray_epoch_cnt{0u};
        std::atomic<bool> cancel_accept{false};
        std::thread accept_thr;

        if (need_accept) {
            accept_thr = std::thread([this, listen_fd, deadline, expected_tag,
                                      &accept_status, &stray_epoch_cnt, &cancel_accept]() {
                const uint32_t expected_lanes = (cfg_.world_size - 1u - cfg_.rank) * cfg_.num_stripes;
                uint32_t accepted_lanes = 0u;
                while (accepted_lanes < expected_lanes && !cancel_accept.load(std::memory_order_acquire)) {
                    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        deadline - std::chrono::steady_clock::now()).count();
                    if (rem_ms <= 0) {
                        accept_status.store(static_cast<int32_t>(BE_TB5_ERR_BOOTSTRAP_TIMEOUT), std::memory_order_release);
                        break;
                    }
                    struct pollfd pfd{listen_fd, POLLIN, 0};
                    const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(rem_ms, 100)));
                    if (pr < 0) {
                        if (errno == EINTR) continue;
                        accept_status.store(static_cast<int32_t>(BE_TB5_ERR_SOCKET), std::memory_order_release);
                        break;
                    }
                    if (pr == 0) continue;

                    int cli = ::accept(listen_fd, nullptr, nullptr);
                    if (cli < 0) {
                        if (errno == EINTR) continue;
                        continue;
                    }
                    const auto rem_now = std::chrono::duration_cast<std::chrono::milliseconds>(
                        deadline - std::chrono::steady_clock::now()).count();
                    const uint32_t hs_ms = static_cast<uint32_t>(
                        std::max<int64_t>(1, std::min<int64_t>(rem_now, BE_TB5_HANDSHAKE_SLICE_MS)));
                    be_tb5_tune_socket(cli, hs_ms);

                    const auto hs_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(hs_ms);
                    BeTb5FrameHdr hello{};
                    if (!be_tb5_recv_by(cli, &hello, sizeof(hello), hs_deadline) ||
                        !be_tb5_hdr_integrity_ok(hello) ||
                        hello.op_kind != static_cast<uint16_t>(BE_TB5_OP_HELLO)) {
                        ::close(cli);
                        continue;
                    }

                    if (hello.cluster_epoch != cfg_.cluster_epoch) {
                        stray_epoch_cnt.fetch_add(1u, std::memory_order_relaxed);
                        BeTb5FrameHdr nack = be_tb5_make_hdr(
                            cfg_.cluster_epoch, 0u, cfg_.rank, hello.src_rank,
                            BE_TB5_OP_HELLO_ACK, hello.stripe_idx, BE_TB5_HELLO_REJECT_EPOCH, 0u);
                        (void)be_tb5_send_by(cli, &nack, sizeof(nack), hs_deadline);
                        ::close(cli);
                        continue;
                    }

                    if (hello.src_rank <= cfg_.rank || hello.src_rank >= cfg_.world_size ||
                        hello.dst_rank != cfg_.rank || hello.stripe_idx >= cfg_.num_stripes ||
                        hello.tag != expected_tag || hello.payload_bytes != 0u ||
                        peer_fds_[hello.src_rank][hello.stripe_idx] >= 0) {
                        BeTb5FrameHdr nack = be_tb5_make_hdr(
                            cfg_.cluster_epoch, 0u, cfg_.rank, hello.src_rank,
                            BE_TB5_OP_HELLO_ACK, hello.stripe_idx, BE_TB5_HELLO_REJECT_PARAM, 0u);
                        (void)be_tb5_send_by(cli, &nack, sizeof(nack), hs_deadline);
                        ::close(cli);
                        continue;
                    }

                    BeTb5FrameHdr ack = be_tb5_make_hdr(
                        cfg_.cluster_epoch, 0u, cfg_.rank, hello.src_rank,
                        BE_TB5_OP_HELLO_ACK, hello.stripe_idx, BE_TB5_HELLO_ACCEPT, 0u);
                    if (!be_tb5_send_by(cli, &ack, sizeof(ack), hs_deadline)) {
                        ::close(cli);
                        continue;
                    }

                    be_tb5_tune_socket(cli, cfg_.timeout_ms);
                    peer_fds_[hello.src_rank][hello.stripe_idx] = cli;
                    ++accepted_lanes;
                }
            });
        }

        /* Outgoing connects to every lower rank (0 .. rank-1), num_stripes lanes each. */
        be_tb5_status_t conn_status = BE_TB5_OK;
        for (uint32_t peer = 0u; peer < cfg_.rank && conn_status == BE_TB5_OK; ++peer) {
            struct addrinfo hints{};
            hints.ai_family   = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            char pbuf[16];
            std::snprintf(pbuf, sizeof(pbuf), "%u", static_cast<unsigned>(cfg_.peers[peer].port));
            struct addrinfo* res = nullptr;
            if (::getaddrinfo(cfg_.peers[peer].host.c_str(), pbuf, &hints, &res) != 0 || !res) {
                conn_status = BE_TB5_ERR_SOCKET;
                break;
            }

            for (uint32_t s = 0u; s < cfg_.num_stripes && conn_status == BE_TB5_OK; ++s) {
                int cli = -1;
                while (std::chrono::steady_clock::now() < deadline) {
                    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        deadline - std::chrono::steady_clock::now()).count();
                    if (rem_ms <= 0) break;

                    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
                        int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
                        if (fd < 0) continue;
                        const uint32_t try_ms = static_cast<uint32_t>(
                            std::max<int64_t>(50, std::min<int64_t>(rem_ms, 2000)));
                        be_tb5_tune_socket(fd, try_ms);
                        if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
                            cli = fd;
                            break;
                        }
                        ::close(fd);
                    }

                    if (cli >= 0) {
                        const auto hs_deadline = std::min(
                            deadline,
                            std::chrono::steady_clock::now() + std::chrono::milliseconds(2000));
                        BeTb5FrameHdr hello = be_tb5_make_hdr(
                            cfg_.cluster_epoch, 0u, cfg_.rank, peer,
                            BE_TB5_OP_HELLO, static_cast<uint16_t>(s), expected_tag, 0u);
                        BeTb5FrameHdr ack{};
                        if (be_tb5_send_by(cli, &hello, sizeof(hello), hs_deadline) &&
                            be_tb5_recv_by(cli, &ack, sizeof(ack), hs_deadline) &&
                            be_tb5_hdr_integrity_ok(ack) &&
                            ack.op_kind == static_cast<uint16_t>(BE_TB5_OP_HELLO_ACK)) {
                            if (ack.tag == BE_TB5_HELLO_REJECT_EPOCH) {
                                ::close(cli);
                                cli = -1;
                                conn_status = BE_TB5_ERR_EPOCH_MISMATCH;
                                break;
                            }
                            if (ack.tag == BE_TB5_HELLO_ACCEPT &&
                                ack.cluster_epoch == cfg_.cluster_epoch &&
                                ack.src_rank == peer &&
                                ack.stripe_idx == s) {
                                be_tb5_tune_socket(cli, cfg_.timeout_ms);
                                peer_fds_[peer][s] = cli;
                                break;
                            }
                        }
                        ::close(cli);
                        cli = -1;
                    }
                    if (conn_status != BE_TB5_OK) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                if (conn_status == BE_TB5_OK && peer_fds_[peer][s] < 0) {
                    conn_status = BE_TB5_ERR_BOOTSTRAP_TIMEOUT;
                }
            }
            ::freeaddrinfo(res);
        }

        if (conn_status != BE_TB5_OK) {
            cancel_accept.store(true, std::memory_order_release);
        }
        if (accept_thr.joinable()) accept_thr.join();
        if (listen_fd >= 0) ::close(listen_fd);
        stat_stray_epoch_.fetch_add(stray_epoch_cnt.load(std::memory_order_relaxed), std::memory_order_relaxed);

        if (conn_status != BE_TB5_OK) return conn_status;
        const auto ast = static_cast<be_tb5_status_t>(accept_status.load(std::memory_order_acquire));
        if (ast != BE_TB5_OK) return ast;
        return BE_TB5_OK;
    }

    be_tb5_status_t barrier_internal(uint64_t seq) {
        const auto deadline = make_deadline();
        BeTb5LaneTask tasks[BE_TB5_MAX_WORLD];
        size_t ntasks = 0u;
        for (uint32_t p = 0u; p < cfg_.world_size; ++p) {
            if (p == cfg_.rank) continue;
            BeTb5LaneTask& t = tasks[ntasks++];
            t = BeTb5LaneTask{};
            t.fd              = peer_fds_[p][0];
            t.do_tx           = true;
            t.tx_len          = 0u;
            t.tx_hdr          = be_tb5_make_hdr(
                cfg_.cluster_epoch, seq, cfg_.rank, p, BE_TB5_OP_BARRIER, 0u, 0u, 0u);
            t.do_rx           = true;
            t.rx_len          = 0u;
            t.expected_epoch  = cfg_.cluster_epoch;
            t.expected_seq    = seq;
            t.expected_src    = p;
            t.expected_dst    = cfg_.rank;
            t.expected_op     = static_cast<uint16_t>(BE_TB5_OP_BARRIER);
            t.expected_stripe = 0u;
            t.expected_tag    = 0u;
        }
        const be_tb5_status_t st = be_tb5_xchg_lanes(tasks, ntasks, deadline);
        if (st != BE_TB5_OK) return trip_fault(st);
        return BE_TB5_OK;
    }

    /* Small-Message Low-Latency Direct Exchange (<= 128 KiB, 1 RTT full-duplex + canonical NEON sum). */
    be_tb5_status_t allreduce_small_direct(
        void* buf, size_t elems, size_t elem_bytes, be_tb5_dtype_t dtype, uint64_t seq)
    {
        const size_t total_bytes = elems * elem_bytes;
        const auto deadline = make_deadline();
        BeTb5LaneTask tasks[BE_TB5_MAX_WORLD];
        size_t ntasks = 0u;

        for (uint32_t p = 0u; p < cfg_.world_size; ++p) {
            if (p == cfg_.rank) continue;
            BeTb5LaneTask& t = tasks[ntasks++];
            t = BeTb5LaneTask{};
            t.fd              = peer_fds_[p][0];
            t.do_tx           = true;
            t.tx_data         = static_cast<const uint8_t*>(buf);
            t.tx_len          = total_bytes;
            t.tx_hdr          = be_tb5_make_hdr(
                cfg_.cluster_epoch, seq, cfg_.rank, p,
                BE_TB5_OP_ALLREDUCE_DIRECT, 0u, static_cast<uint32_t>(dtype), static_cast<uint32_t>(total_bytes));
            t.do_rx           = true;
            t.rx_data         = small_rx_[p].data();
            t.rx_len          = total_bytes;
            t.expected_epoch  = cfg_.cluster_epoch;
            t.expected_seq    = seq;
            t.expected_src    = p;
            t.expected_dst    = cfg_.rank;
            t.expected_op     = static_cast<uint16_t>(BE_TB5_OP_ALLREDUCE_DIRECT);
            t.expected_stripe = 0u;
            t.expected_tag    = static_cast<uint32_t>(dtype);
        }

        const be_tb5_status_t st = be_tb5_xchg_lanes(tasks, ntasks, deadline);
        if (st != BE_TB5_OK) return trip_fault(st);

        /* Canonical rank order (0, 1, ..., W-1) guarantees 0-ULP bit-identical output on every rank! */
        const void* srcs[BE_TB5_MAX_WORLD];
        for (uint32_t r = 0u; r < cfg_.world_size; ++r) {
            srcs[r] = (r == cfg_.rank) ? buf : static_cast<const void*>(small_rx_[r].data());
        }
        be_tb5_neon_reduce_dispatch(dtype, buf, srcs, cfg_.world_size, elems);

        stat_bytes_sent_.fetch_add(static_cast<uint64_t>(cfg_.world_size - 1u) * total_bytes, std::memory_order_relaxed);
        stat_bytes_recv_.fetch_add(static_cast<uint64_t>(cfg_.world_size - 1u) * total_bytes, std::memory_order_relaxed);
        return BE_TB5_OK;
    }

    /* Large-Message Bandwidth-Saturated Striped Reduce-Scatter + All-Gather (> 128 KiB)
     * with double-buffered DMA/NEON overlap and 0-ULP canonical rank-order FP32 reduction. */
    be_tb5_status_t allreduce_large_striped(
        void* buf, size_t elems, size_t elem_bytes, be_tb5_dtype_t dtype, uint64_t seq)
    {
        const uint32_t W = cfg_.world_size;
        const uint32_t S = cfg_.num_stripes;
        auto* raw = static_cast<uint8_t*>(buf);

        size_t s_begin[BE_TB5_MAX_WORLD]{};
        size_t s_len[BE_TB5_MAX_WORLD]{};
        for (uint32_t r = 0u; r < W; ++r) {
            rank_slice_elems(elems, W, r, s_begin[r], s_len[r]);
        }

        const size_t max_wave_elems = std::max<size_t>(1u, cfg_.pipe_chunk_bytes / elem_bytes);
        const size_t max_slice      = s_len[0]; /* rank 0 always holds >= every other slice */
        const size_t num_waves      = (max_slice + max_wave_elems - 1u) / max_wave_elems;
        const auto   deadline       = make_deadline();

        uint64_t total_tx = 0u;
        uint64_t total_rx = 0u;

        /* Phase 1: Striped Reduce-Scatter with double-buffered async NEON overlap across waves. */
        bool pending_reduce = false;
        for (size_t w = 0u; w < num_waves; ++w) {
            const int    bank     = static_cast<int>(w & 1u);
            const size_t wave_off = w * max_wave_elems;
            const size_t my_rem   = (wave_off < s_len[cfg_.rank]) ? (s_len[cfg_.rank] - wave_off) : 0u;
            const size_t my_elems = std::min<size_t>(my_rem, max_wave_elems);
            const size_t my_bytes = my_elems * elem_bytes;

            BeTb5LaneTask tasks[BE_TB5_MAX_WORLD * BE_TB5_MAX_STRIPES];
            size_t ntasks = 0u;
            const uint32_t wave_tag = (static_cast<uint32_t>(dtype) << 24) | static_cast<uint32_t>(w & 0x00FFFFFFu);

            for (uint32_t p = 0u; p < W; ++p) {
                if (p == cfg_.rank) continue;
                const size_t peer_rem   = (wave_off < s_len[p]) ? (s_len[p] - wave_off) : 0u;
                const size_t peer_elems = std::min<size_t>(peer_rem, max_wave_elems);
                const size_t peer_bytes = peer_elems * elem_bytes;
                const uint8_t* tx_base  = raw + (s_begin[p] + wave_off) * elem_bytes;
                uint8_t*       rx_base  = ring_rx_[bank][p].data();

                for (uint32_t s = 0u; s < S; ++s) {
                    size_t tx_off = 0u, tx_len = 0u;
                    size_t rx_off = 0u, rx_len = 0u;
                    if (peer_bytes > 0u) stripe_span(peer_bytes, S, s, tx_off, tx_len);
                    if (my_bytes > 0u)   stripe_span(my_bytes, S, s, rx_off, rx_len);
                    if (tx_len == 0u && rx_len == 0u) continue;

                    BeTb5LaneTask& t = tasks[ntasks++];
                    t = BeTb5LaneTask{};
                    t.fd = peer_fds_[p][s];
                    if (tx_len > 0u) {
                        t.do_tx   = true;
                        t.tx_data = tx_base + tx_off;
                        t.tx_len  = tx_len;
                        t.tx_hdr  = be_tb5_make_hdr(
                            cfg_.cluster_epoch, seq, cfg_.rank, p,
                            BE_TB5_OP_ALLREDUCE_RING_RS, static_cast<uint16_t>(s),
                            wave_tag, static_cast<uint32_t>(tx_len));
                        total_tx += tx_len;
                    }
                    if (rx_len > 0u) {
                        t.do_rx           = true;
                        t.rx_data         = rx_base + rx_off;
                        t.rx_len          = rx_len;
                        t.expected_epoch  = cfg_.cluster_epoch;
                        t.expected_seq    = seq;
                        t.expected_src    = p;
                        t.expected_dst    = cfg_.rank;
                        t.expected_op     = static_cast<uint16_t>(BE_TB5_OP_ALLREDUCE_RING_RS);
                        t.expected_stripe = static_cast<uint16_t>(s);
                        t.expected_tag    = wave_tag;
                        total_rx += rx_len;
                    }
                }
            }

            /* While wave w transfers into bank (w&1), wait for wave w-1 reduction ONLY after bank (w&1) is free.
             * Wave w-1 reads bank ((w-1)&1), so wave w DMA into bank (w&1) overlaps 100% with wave w-1 NEON! */
            const be_tb5_status_t st = be_tb5_xchg_lanes(tasks, ntasks, deadline);
            if (pending_reduce) {
                wait_reduce_worker();
                pending_reduce = false;
            }
            if (st != BE_TB5_OK) return trip_fault(st);

            if (my_elems > 0u) {
                ReduceJob job{};
                job.dtype    = dtype;
                job.dst      = raw + (s_begin[cfg_.rank] + wave_off) * elem_bytes;
                job.num_srcs = W;
                job.elems    = my_elems;
                for (uint32_t r = 0u; r < W; ++r) {
                    job.srcs[r] = (r == cfg_.rank)
                        ? job.dst
                        : static_cast<const void*>(ring_rx_[bank][r].data());
                }
                if (w + 1u < num_waves) {
                    submit_reduce_worker(job);
                    pending_reduce = true;
                } else {
                    be_tb5_neon_reduce_dispatch(job.dtype, job.dst, job.srcs, job.num_srcs, job.elems);
                }
            }
        }
        if (pending_reduce) {
            wait_reduce_worker();
            pending_reduce = false;
        }

        /* Phase 2: Striped All-Gather directly into final destination buffer (zero extra copy). */
        const size_t my_total_bytes = s_len[cfg_.rank] * elem_bytes;
        const uint8_t* my_slice_ptr = raw + s_begin[cfg_.rank] * elem_bytes;
        const uint32_t ag_tag       = static_cast<uint32_t>(dtype) << 24;

        BeTb5LaneTask ag_tasks[BE_TB5_MAX_WORLD * BE_TB5_MAX_STRIPES];
        size_t nag = 0u;

        for (uint32_t p = 0u; p < W; ++p) {
            if (p == cfg_.rank) continue;
            const size_t peer_total_bytes = s_len[p] * elem_bytes;
            uint8_t* peer_slice_ptr       = raw + s_begin[p] * elem_bytes;

            for (uint32_t s = 0u; s < S; ++s) {
                size_t tx_off = 0u, tx_len = 0u;
                size_t rx_off = 0u, rx_len = 0u;
                if (my_total_bytes > 0u)   stripe_span(my_total_bytes, S, s, tx_off, tx_len);
                if (peer_total_bytes > 0u) stripe_span(peer_total_bytes, S, s, rx_off, rx_len);
                if (tx_len == 0u && rx_len == 0u) continue;

                BeTb5LaneTask& t = ag_tasks[nag++];
                t = BeTb5LaneTask{};
                t.fd = peer_fds_[p][s];
                if (tx_len > 0u) {
                    t.do_tx   = true;
                    t.tx_data = my_slice_ptr + tx_off;
                    t.tx_len  = tx_len;
                    t.tx_hdr  = be_tb5_make_hdr(
                        cfg_.cluster_epoch, seq, cfg_.rank, p,
                        BE_TB5_OP_ALLREDUCE_RING_AG, static_cast<uint16_t>(s),
                        ag_tag, static_cast<uint32_t>(tx_len));
                    total_tx += tx_len;
                }
                if (rx_len > 0u) {
                    t.do_rx           = true;
                    t.rx_data         = peer_slice_ptr + rx_off;
                    t.rx_len          = rx_len;
                    t.expected_epoch  = cfg_.cluster_epoch;
                    t.expected_seq    = seq;
                    t.expected_src    = p;
                    t.expected_dst    = cfg_.rank;
                    t.expected_op     = static_cast<uint16_t>(BE_TB5_OP_ALLREDUCE_RING_AG);
                    t.expected_stripe = static_cast<uint16_t>(s);
                    t.expected_tag    = ag_tag;
                    total_rx += rx_len;
                }
            }
        }

        const be_tb5_status_t ag_st = be_tb5_xchg_lanes(ag_tasks, nag, deadline);
        if (ag_st != BE_TB5_OK) return trip_fault(ag_st);

        stat_bytes_sent_.fetch_add(total_tx, std::memory_order_relaxed);
        stat_bytes_recv_.fetch_add(total_rx, std::memory_order_relaxed);
        return BE_TB5_OK;
    }

    /* =====================================================================
     * Persistent Background Workers (Async PP Send + Wave NEON Overlap)
     * ===================================================================== */
    void start_workers() {
        workers_stop_ = false;
        reduce_has_job_ = false;
        reduce_done_ = true;

        pp_worker_ = std::thread([this]() { pp_worker_loop(); });
        reduce_worker_ = std::thread([this]() { reduce_worker_loop(); });
    }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lk1(pp_queue_mu_);
            std::lock_guard<std::mutex> lk2(reduce_mu_);
            workers_stop_ = true;
        }
        pp_queue_cv_.notify_all();
        reduce_cv_.notify_all();
        if (pp_worker_.joinable()) pp_worker_.join();
        if (reduce_worker_.joinable()) reduce_worker_.join();
    }

    void pp_worker_loop() {
        for (;;) {
            PpJob job{};
            {
                std::unique_lock<std::mutex> lk(pp_queue_mu_);
                pp_queue_cv_.wait(lk, [this]() { return workers_stop_ || !pp_queue_.empty(); });
                if (workers_stop_ && pp_queue_.empty()) break;
                job = pp_queue_.front();
                pp_queue_.pop_front();
            }

            be_tb5_status_t st = BE_TB5_OK;
            if (faulted_.load(std::memory_order_acquire)) {
                st = last_fault();
                if (st == BE_TB5_OK) st = BE_TB5_ERR_FAULTED;
            } else {
                const uint32_t use_stripes = (job.bytes <= BE_TB5_SMALL_MSG_THRESHOLD) ? 1u : cfg_.num_stripes;
                const auto deadline = make_deadline();
                BeTb5LaneTask tasks[BE_TB5_MAX_STRIPES];
                size_t ntasks = 0u;
                for (uint32_t s = 0u; s < use_stripes; ++s) {
                    size_t off = 0u, len = 0u;
                    if (job.bytes == 0u) {
                        if (s > 0u) continue;
                    } else {
                        stripe_span(job.bytes, use_stripes, s, off, len);
                        if (len == 0u) continue;
                    }
                    BeTb5LaneTask& t = tasks[ntasks++];
                    t = BeTb5LaneTask{};
                    t.fd      = peer_fds_[job.dst_rank][s];
                    t.do_tx   = true;
                    t.tx_data = job.data + off;
                    t.tx_len  = len;
                    t.tx_hdr  = be_tb5_make_hdr(
                        cfg_.cluster_epoch, job.seq, cfg_.rank, job.dst_rank,
                        BE_TB5_OP_PP_MICROBATCH, static_cast<uint16_t>(s),
                        job.tag, static_cast<uint32_t>(len));
                }
                st = be_tb5_xchg_lanes(tasks, ntasks, deadline);
                if (st != BE_TB5_OK) {
                    st = trip_fault(st);
                } else {
                    stat_bytes_sent_.fetch_add(job.bytes, std::memory_order_relaxed);
                    stat_pp_sends_.fetch_add(1u, std::memory_order_relaxed);
                }
            }

            if (job.ticket) {
                {
                    std::lock_guard<std::mutex> tlk(job.ticket->mu);
                    job.ticket->status = st;
                    job.ticket->done   = true;
                }
                job.ticket->cv.notify_all();
            }
        }
    }

    void submit_reduce_worker(const ReduceJob& job) {
        {
            std::lock_guard<std::mutex> lk(reduce_mu_);
            reduce_job_     = job;
            reduce_has_job_ = true;
            reduce_done_    = false;
        }
        reduce_cv_.notify_one();
    }

    void wait_reduce_worker() {
        std::unique_lock<std::mutex> lk(reduce_mu_);
        reduce_done_cv_.wait(lk, [this]() { return reduce_done_; });
    }

    void reduce_worker_loop() {
        for (;;) {
            ReduceJob job{};
            {
                std::unique_lock<std::mutex> lk(reduce_mu_);
                reduce_cv_.wait(lk, [this]() { return workers_stop_ || reduce_has_job_; });
                if (workers_stop_ && !reduce_has_job_) break;
                job = reduce_job_;
                reduce_has_job_ = false;
            }
            be_tb5_neon_reduce_dispatch(job.dtype, job.dst, job.srcs, job.num_srcs, job.elems);
            {
                std::lock_guard<std::mutex> lk(reduce_mu_);
                reduce_done_ = true;
            }
            reduce_done_cv_.notify_one();
        }
    }

    BeTb5Config cfg_{};
    bool        ready_ = false;
    std::atomic<bool>    faulted_{false};
    std::atomic<int32_t> last_fault_{static_cast<int32_t>(BE_TB5_OK)};
    uint64_t    coll_seq_ = 1u;
    uint64_t    pp_tx_seq_[BE_TB5_MAX_WORLD]{};
    uint64_t    pp_rx_seq_[BE_TB5_MAX_WORLD]{};
    int         peer_fds_[BE_TB5_MAX_WORLD][BE_TB5_MAX_STRIPES]{};
    BeTb5UmaBuffer small_rx_[BE_TB5_MAX_WORLD];
    BeTb5UmaBuffer ring_rx_[2][BE_TB5_MAX_WORLD];
    std::atomic<uint64_t> stat_collectives_{0u};
    std::atomic<uint64_t> stat_pp_sends_{0u};
    std::atomic<uint64_t> stat_pp_recvs_{0u};
    std::atomic<uint64_t> stat_bytes_sent_{0u};
    std::atomic<uint64_t> stat_bytes_recv_{0u};
    std::atomic<uint64_t> stat_stray_epoch_{0u};
    std::atomic<uint64_t> stat_link_faults_{0u};

    bool                    workers_stop_ = false;
    std::mutex              pp_queue_mu_;
    std::condition_variable pp_queue_cv_;
    std::deque<PpJob>       pp_queue_;
    std::thread             pp_worker_;

    std::mutex              reduce_mu_;
    std::condition_variable reduce_cv_;
    std::condition_variable reduce_done_cv_;
    ReduceJob               reduce_job_{};
    bool                    reduce_has_job_ = false;
    bool                    reduce_done_    = true;
    std::thread             reduce_worker_;
};

/* =========================================================================
 * C-Style Thin Convenience Wrappers matching BloodEngine Native ABI Naming
 * ========================================================================= */

static inline be_tb5_status_t be_tb5_allreduce(
    BeTb5Comm* comm, void* buf, size_t elems, be_tb5_dtype_t dtype)
{
    if (!comm) return BE_TB5_ERR_INVALID_ARG;
    return comm->allreduce(buf, elems, dtype);
}

static inline be_tb5_status_t be_tb5_allgather(
    BeTb5Comm* comm, const void* send_buf, void* recv_buf, size_t bytes_per_rank)
{
    if (!comm) return BE_TB5_ERR_INVALID_ARG;
    return comm->allgather(send_buf, recv_buf, bytes_per_rank);
}

static inline be_tb5_status_t be_tb5_broadcast(
    BeTb5Comm* comm, void* buf, size_t bytes, uint32_t root_rank)
{
    if (!comm) return BE_TB5_ERR_INVALID_ARG;
    return comm->broadcast(buf, bytes, root_rank);
}

static inline be_tb5_status_t be_tb5_pp_send_async(
    BeTb5Comm* comm,
    uint32_t dst_rank,
    uint16_t stage_id,
    uint16_t microbatch_id,
    const void* buf,
    size_t bytes,
    BeTb5PpTicket* ticket)
{
    if (!comm) return BE_TB5_ERR_INVALID_ARG;
    return comm->pp_send_async(dst_rank, stage_id, microbatch_id, buf, bytes, ticket);
}

static inline be_tb5_status_t be_tb5_pp_send_wait(BeTb5Comm* comm, BeTb5PpTicket* ticket) {
    if (!comm) return BE_TB5_ERR_INVALID_ARG;
    return comm->pp_send_wait(ticket);
}

static inline be_tb5_status_t be_tb5_pp_recv_wait(
    BeTb5Comm* comm,
    uint32_t src_rank,
    uint16_t stage_id,
    uint16_t microbatch_id,
    void* buf,
    size_t bytes)
{
    if (!comm) return BE_TB5_ERR_INVALID_ARG;
    return comm->pp_recv_wait(src_rank, stage_id, microbatch_id, buf, bytes);
}

static inline be_tb5_status_t be_tb5_bench_allreduce(
    BeTb5Comm* comm,
    size_t payload_bytes,
    be_tb5_dtype_t dtype,
    uint32_t warmup_iters,
    uint32_t measure_iters,
    BeTb5BenchResult* out)
{
    if (!comm || !out) return BE_TB5_ERR_INVALID_ARG;
    return comm->bench_allreduce(payload_bytes, dtype, warmup_iters, measure_iters, *out);
}
