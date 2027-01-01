/*
 * be_ssd_cache.h — High-Efficiency O(1) Hash-Indexed MFlashKV 4K-Block Delta & Direct-I/O SSD Cache
 *                  for BOTH macOS (F_NOCACHE + F_RDAHEAD=0) and Linux (O_DIRECT + fadvise).
 *
 * Design highlights:
 *   1. Fixed 4 MiB mmap/munmap aligned bounce window (ZERO unbounded heap growth & ZERO libmalloc
 *      large-buffer retention across multi-turn sessions!), plus zero-concat scatter/gather
 *      be_ssd_cache_put_iov / be_ssd_cache_get_iov streaming straight to/from GPU StorageModeShared!
 *   2. Content-addressed 4K-token immutable KV block delta storage (blocks/<hex>.bkb): untouched
 *      earlier 4K blocks are written ONCE and restored directly via pread(F_NOCACHE) with 0 concat!
 *   3. O(1) FNV hash-bucket lookup + O(1) intrusive doubly-linked LRU + O(1) online checkpoint
 *      thinning (<= 16 hybrid checkpoints) + off-lock two-phase `.evict.rm` rename+unlink!
 *   4. Low-watermark batch eviction (85% budget), prefix-parent age protection, and 128-bit
 *      collision-resistant checksum + model/token-prefix tag validation on every load.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if (defined(__aarch64__) || defined(__ARM_NEON)) && !defined(__CUDACC__)
#include <arm_neon.h>
#define BE_SSD_HAS_NEON 1
#else
#define BE_SSD_HAS_NEON 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define BE_SSD_NONE                 0xFFFFFFFFu
#define BE_SSD_ALIGN                4096u
#define BE_SSD_IO_CHUNK             (4u << 20) /* Fixed 4 MiB mmap bounce window — O(1) RAM ceiling! */
#define BE_SSD_HASH_BUCKETS         512u
#define BE_SSD_HDR_MAGIC            0x31435342u /* 'BSC1' */
#define BE_SSD_HDR_VERSION          3u
#define BE_SSD_BLK_MAGIC            0x314B4242u /* 'BBK1' */
#define BE_SSD_BLK_VERSION          2u
#define BE_SSD_MAN_MAGIC            0x324D5342u /* 'BSM2' */
#define BE_SSD_MAN_VERSION          4u
#define BE_SSD_UNLINK_Q_CAP         64u

/* Optional lossless ARM64 NEON exponent-split float compression flags (stored in hdr.reserved / slot.reserved_pad).
 * 100% backward-compatible with uncompressed slabs (flag == 0). */
#define BE_SSD_FLAG_NONE            0u
#define BE_SSD_FLAG_EXPSPLIT_BF16   (1u << 0)
#define BE_SSD_FLAG_EXPSPLIT_F16    (1u << 1)
#define BE_SSD_FLAG_CODEC_MASK      (BE_SSD_FLAG_EXPSPLIT_BF16 | BE_SSD_FLAG_EXPSPLIT_F16)
#define BE_SSD_EXPSPLIT_MAGIC       0x32505345u /* 'ESP2' */
#define BE_SSD_EXPSPLIT_FRAME_MAGIC 0x46454542u /* 'BEEF' */
#define BE_SSD_EXPSPLIT_CHUNK_BYTES ((1u << 20) - 4096u) /* 1,044,480 B: multiple of 4096 & 32 */
#define BE_SSD_EXPSPLIT_IO_WIN      (2u << 20)           /* 2 MiB aligned I/O window inside 4 MiB slot */

typedef struct be_ssd_iov {
    void  *ptr;
    size_t len;
} be_ssd_iov_t;

typedef struct be_ssd_slot_meta {
    uint64_t key_hash;
    uint64_t parent_hash;
    uint64_t payload_sum_lo;
    uint64_t payload_sum_hi;
    uint64_t model_tag;      /* Model/architecture/KV-layout tag verified on lookup */
    uint64_t token_hash_lo;  /* 128-bit token-prefix verification tag (low 64 bits) */
    uint64_t token_hash_hi;  /* 128-bit token-prefix verification tag (high 64 bits) */
    uint64_t payload_bytes;
    uint64_t aligned_bytes;
    uint64_t last_tick;
    uint32_t slot_id;
    uint32_t prev;
    uint32_t next;
    uint32_t hash_next;
    uint32_t pinned;
    uint32_t active;
    uint32_t token_count;
    uint32_t reserved_pad;
} be_ssd_slot_meta_t;

typedef struct be_ssd_cache_stats {
    uint64_t budget_bytes;
    uint64_t low_watermark_bytes;
    uint64_t used_bytes;
    uint32_t active_entries;
    uint32_t total_slots;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t recycled_slabs;
    uint64_t checksum_rejects;
    uint64_t block_hits;
    uint64_t block_writes;
} be_ssd_cache_stats_t;

typedef struct be_ssd_cache {
    char dir_path[512];
    uint64_t budget_bytes;
    uint64_t low_watermark_bytes;
    uint64_t used_bytes;
    uint64_t tick;
    uint32_t max_slots;
    uint32_t head; /* newest */
    uint32_t tail; /* oldest */
    uint32_t active_entries;
    uint32_t free_head;
    uint32_t use_direct_io;
    uint32_t hash_heads[BE_SSD_HASH_BUCKETS];
    be_ssd_slot_meta_t *slots;
    void *io_buf;
    size_t io_buf_cap;
    int io_buf_is_mmap;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t recycled_slabs;
    uint64_t checksum_rejects;
    uint64_t block_hits;
    uint64_t block_writes;
    uint64_t evict_seq;
    pthread_mutex_t mu;
    int mu_init;
    /* Background off-lock `.evict.rm` unlink worker (0 KV RAM copy!) */
    pthread_t bg_thr;
    pthread_cond_t bg_cv;
    int bg_started;
    int bg_stop;
    char unlink_q[BE_SSD_UNLINK_Q_CAP][608];
    uint32_t uq_head;
    uint32_t uq_tail;
    uint32_t uq_cnt;
    /* Optional pre-read coherence hook (e.g. async prefix flusher drain before external stats/free) */
    void (*pre_read_drain)(void *ctx);
    void *pre_read_ctx;
} be_ssd_cache_t;

typedef struct be_ssd_entry_hdr {
    uint32_t magic;
    uint32_t version;
    uint64_t key_hash;
    uint64_t parent_hash;
    uint64_t payload_bytes;
    uint64_t payload_sum_lo;
    uint64_t payload_sum_hi;
    uint64_t model_tag;
    uint64_t token_hash_lo;
    uint64_t token_hash_hi;
    uint32_t token_count;
    uint32_t reserved;
} be_ssd_entry_hdr_t;

typedef struct be_ssd_blk_hdr {
    uint32_t magic;
    uint32_t version;
    uint64_t block_hash;
    uint64_t model_tag;
    uint64_t payload_bytes;
    uint64_t payload_sum_lo;
    uint64_t payload_sum_hi;
    uint64_t reserved;
} be_ssd_blk_hdr_t;

typedef struct be_ssd_expsplit_frame_hdr {
    uint32_t magic;
    uint32_t raw_bytes;
    uint32_t packed_bytes;
    uint32_t mode; /* 0 = raw passthrough, 1 = expsplit BF16, 2 = expsplit FP16 */
} be_ssd_expsplit_frame_hdr_t;

/* ============================================================================
 * ARM64 NEON Single-Pass Bijective Exponent-Split Lossless BF16/FP16 Codec
 *
 * Bijective 1-bit left rotation per uint16_t: r = (w << 1) | (w >> 15).
 *   - For BF16: hi = pure 8-bit exponent e[7:0] (no sign bit!), lo = [m[6:0] | sign].
 *   - For FP16: hi = [e[4:0] | m[9:7]] (no sign bit!),          lo = [m[6:0] | sign].
 * Single-pass sequential stream (zero memmove, zero heap allocs, 0-bit diff across all 65,536 patterns):
 *   24-byte header: [magic='ESP2', dtype_flag, uint64_t count, uint64_t stream_bytes]
 *   Block opcodes (16 uint16_t = 32 B per block, followed by verbatim raw tail of (count & 15) * 2 B):
 *     0x00..0x3F: uniform (lo, hi) run of (op + 1) blocks [1..64] + 2 B [lv, hv]
 *     0x40:       uniform hi + raw lo (1 B hv + 16 B lo = 18 B)
 *     0x41:       1-bit hi delta (span<=1) + raw lo (1 B base + 2 B bits + 16 B lo = 20 B)
 *     0x42:       2-bit hi delta (span<=3) + raw lo (1 B base + 4 B bits + 16 B lo = 22 B)
 *     0x43:       3-bit hi delta (span<=7) + raw lo (1 B base + 4 B lo2 + 2 B hi1 + 16 B lo = 24 B)
 *     0x44:       4-bit hi delta (span<=15) + raw lo (1 B base + 8 B nibs + 16 B lo = 26 B)
 *     0x45:       5-bit hi delta (span<=31) + raw lo (1 B base + 8 B lo4 + 2 B hi1 + 16 B lo = 28 B)
 *     0x46:       uniform lo + raw hi (1 B lv + 16 B hi = 18 B)
 *     0x47:       uniform hi + 1-bit lo delta (lo_span<=1) (1 B hv + 1 B lo_min + 2 B bits = 5 B)
 *     0x48:       zero-aware 4-bit hi + raw lo (0 -> 0x00, 1..15 -> nz_base + k - 1) (26 B)
 *     0x49:       zero-aware 2-bit hi + raw lo (0 -> 0x00, 1..3  -> nz_base + k - 1) (22 B)
 *     0x4A:       sparse zero-elided block (2 B nz_mask + 2*k B non-zero uint16_t values, k <= 9)
 *     0x80..0xBF: raw literal run of (op - 0x80 + 1) blocks [1..64] + (run * 32) B verbatim uint16_t
 * ============================================================================ */

static inline size_t be_ssd_expsplit_max_packed_bytes(size_t count) {
    size_t n_blocks = count >> 4u;
    size_t max_opcodes = (n_blocks + 63u) / 64u + 4u;
    return 24u + count * 2u + max_opcodes + 32u;
}

static inline int be_ssd_expsplit_flush_run(
    int *run_kind, uint8_t run_lv, uint8_t run_hv, size_t *run_blocks,
    uint8_t **lit_hdr, uint8_t **cur, uint8_t *end)
{
    if (*run_kind == 1) {
        if (*cur + 3 > end) return 0;
        *(*cur)++ = (uint8_t)(*run_blocks - 1u);
        *(*cur)++ = run_lv;
        *(*cur)++ = run_hv;
    } else if (*run_kind == 2) {
        **lit_hdr = (uint8_t)(0x80u | (*run_blocks - 1u));
    }
    *run_kind = 0;
    *run_blocks = 0u;
    *lit_hdr = NULL;
    return 1;
}

static inline int be_ssd_expsplit_pack_impl(
    const uint16_t *src,
    size_t count,
    uint32_t dtype_flag,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_bytes)
{
    if (!dst || !out_bytes) return 0;
    if (count > 0u && !src) return 0;
    if (dst_cap < 24u) return 0;

    uint8_t *cur = dst + 24u;
    uint8_t *end = dst + dst_cap;
    const size_t n_blocks = count >> 4u;
    const size_t tail = count & 15u;

    int run_kind = 0; /* 0 = none, 1 = uniform(lo,hi), 2 = raw literal */
    uint8_t run_lv = 0u, run_hv = 0u;
    size_t run_blocks = 0u;
    uint8_t *lit_hdr = NULL;

#if BE_SSD_HAS_NEON
    static const uint8_t kBitPos8[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    const uint8x8_t v_bitpos = vld1_u8(kBitPos8);
    const uint8x16_t v_zero8 = vdupq_n_u8(0u);
    const uint8x16_t v_ff8   = vdupq_n_u8(255u);
    const uint16x8_t v_zero16 = vdupq_n_u16(0u);

    for (size_t b = 0u; b < n_blocks; ++b) {
        const uint16_t *wp = src + (b << 4u);
        uint16x8_t w0 = vld1q_u16(wp);
        uint16x8_t w1 = vld1q_u16(wp + 8u);
        uint16x8_t r0 = vsriq_n_u16(vshlq_n_u16(w0, 1), w0, 15);
        uint16x8_t r1 = vsriq_n_u16(vshlq_n_u16(w1, 1), w1, 15);
        uint8x16_t b0 = vreinterpretq_u8_u16(r0);
        uint8x16_t b1 = vreinterpretq_u8_u16(r1);
        uint8x16_t lo = vuzp1q_u8(b0, b1);
        uint8x16_t hi = vuzp2q_u8(b0, b1);

        uint8_t hmin = vminvq_u8(hi);
        uint8_t hmax = vmaxvq_u8(hi);
        uint8_t lmin = vminvq_u8(lo);
        uint8_t lmax = vmaxvq_u8(lo);
        uint32_t hspan = (uint32_t)hmax - (uint32_t)hmin;
        uint32_t lspan = (uint32_t)lmax - (uint32_t)lmin;

        /* 1. Uniform (lo, hi) block run (catches zero blocks & constant blocks -> up to 682x!) */
        if (hspan == 0u && lspan == 0u) {
            if (run_kind == 1 && run_lv == lmin && run_hv == hmin && run_blocks < 64u) {
                ++run_blocks;
            } else {
                if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                run_kind = 1; run_lv = lmin; run_hv = hmin; run_blocks = 1u;
            }
            continue;
        }

        /* 2. Uniform hi + 1-bit lo (catches mixed +/-0.0 blocks -> 6.4x!) */
        if (hspan == 0u && lspan <= 1u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 5 > end) return 0;
            uint8x16_t ld = vsubq_u8(lo, vdupq_n_u8(lmin));
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(ld), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(ld), v_bitpos));
            *cur++ = 0x47u; *cur++ = hmin; *cur++ = lmin; *cur++ = m_lo; *cur++ = m_hi;
            continue;
        }

        /* 3. Sparse zero-elided block when block contains zeros and <= 9 non-zero uint16_t values */
        if (hmin == 0u) {
            uint16x8_t nz0 = vmvnq_u16(vceqq_u16(w0, v_zero16));
            uint16x8_t nz1 = vmvnq_u16(vceqq_u16(w1, v_zero16));
            uint8x8_t m0 = vmovn_u16(vshrq_n_u16(nz0, 15));
            uint8x8_t m1 = vmovn_u16(vshrq_n_u16(nz1, 15));
            uint32_t nz_lo = (uint32_t)vaddv_u8(vmul_u8(m0, v_bitpos));
            uint32_t nz_hi = (uint32_t)vaddv_u8(vmul_u8(m1, v_bitpos));
            uint32_t nz_mask = nz_lo | (nz_hi << 8u);
            uint32_t k = (uint32_t)__builtin_popcount(nz_mask);
            if (k <= 9u) {
                if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                if (cur + 3u + (size_t)k * 2u > end) return 0;
                *cur++ = 0x4Au;
                *cur++ = (uint8_t)(nz_mask & 0xFFu);
                *cur++ = (uint8_t)(nz_mask >> 8u);
                uint32_t tmp = nz_mask;
                while (tmp) {
                    int idx = __builtin_ctz(tmp);
                    tmp &= tmp - 1u;
                    memcpy(cur, &wp[idx], 2u);
                    cur += 2u;
                }
                continue;
            }
        }

        /* 4. Uniform lo + raw hi (e.g. exact powers-of-2 / quantized scales) */
        if (lspan == 0u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 18 > end) return 0;
            *cur++ = 0x46u; *cur++ = lmin;
            vst1q_u8(cur, hi); cur += 16;
            continue;
        }

        /* 5. Pure exponent-delta bit-packing: 0b / 1b / 2b / 3b / 4b / 5b */
        if (hspan == 0u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 18 > end) return 0;
            *cur++ = 0x40u; *cur++ = hmin;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 1u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 20 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(d), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(d), v_bitpos));
            *cur++ = 0x41u; *cur++ = hmin; *cur++ = m_lo; *cur++ = m_hi;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 3u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 22 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8x16_t pair = vsliq_n_u8(vuzp1q_u8(d, d), vuzp2q_u8(d, d), 2);
            uint8x16_t quad = vsliq_n_u8(vuzp1q_u8(pair, pair), vuzp2q_u8(pair, pair), 4);
            uint32_t pk32 = vgetq_lane_u32(vreinterpretq_u32_u8(quad), 0);
            *cur++ = 0x42u; *cur++ = hmin;
            memcpy(cur, &pk32, 4u); cur += 4;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 7u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 24 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8x16_t d2 = vandq_u8(d, vdupq_n_u8(3u));
            uint8x16_t d1 = vshrq_n_u8(d, 2);
            uint8x16_t pair = vsliq_n_u8(vuzp1q_u8(d2, d2), vuzp2q_u8(d2, d2), 2);
            uint8x16_t quad = vsliq_n_u8(vuzp1q_u8(pair, pair), vuzp2q_u8(pair, pair), 4);
            uint32_t pk32 = vgetq_lane_u32(vreinterpretq_u32_u8(quad), 0);
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(d1), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(d1), v_bitpos));
            *cur++ = 0x43u; *cur++ = hmin;
            memcpy(cur, &pk32, 4u); cur += 4;
            *cur++ = m_lo; *cur++ = m_hi;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 15u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 26 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8x16_t pk = vsliq_n_u8(vuzp1q_u8(d, d), vuzp2q_u8(d, d), 4);
            uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(pk), 0);
            *cur++ = 0x44u; *cur++ = hmin;
            memcpy(cur, &pk64, 8u); cur += 8;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 31u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 28 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8x16_t d4 = vandq_u8(d, vdupq_n_u8(15u));
            uint8x16_t d1 = vshrq_n_u8(d, 4);
            uint8x16_t pk = vsliq_n_u8(vuzp1q_u8(d4, d4), vuzp2q_u8(d4, d4), 4);
            uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(pk), 0);
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(d1), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(d1), v_bitpos));
            *cur++ = 0x45u; *cur++ = hmin;
            memcpy(cur, &pk64, 8u); cur += 8;
            *cur++ = m_lo; *cur++ = m_hi;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }

        /* 6. Zero-aware exponent packing (handles normal floats mixed with 0.0 outliers!) */
        if (hmin == 0u) {
            uint8x16_t isz = vceqq_u8(hi, v_zero8);
            uint8_t nz_min = vminvq_u8(vbslq_u8(isz, v_ff8, hi));
            if (nz_min >= 1u && hmax >= nz_min) {
                uint32_t nz_span = (uint32_t)hmax - (uint32_t)nz_min;
                if (nz_span <= 2u) {
                    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                    if (cur + 22 > end) return 0;
                    uint8x16_t code = vbslq_u8(isz, v_zero8, vaddq_u8(vsubq_u8(hi, vdupq_n_u8(nz_min)), vdupq_n_u8(1u)));
                    uint8x16_t pair = vsliq_n_u8(vuzp1q_u8(code, code), vuzp2q_u8(code, code), 2);
                    uint8x16_t quad = vsliq_n_u8(vuzp1q_u8(pair, pair), vuzp2q_u8(pair, pair), 4);
                    uint32_t pk32 = vgetq_lane_u32(vreinterpretq_u32_u8(quad), 0);
                    *cur++ = 0x49u; *cur++ = nz_min;
                    memcpy(cur, &pk32, 4u); cur += 4;
                    vst1q_u8(cur, lo); cur += 16;
                    continue;
                }
                if (nz_span <= 14u) {
                    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                    if (cur + 26 > end) return 0;
                    uint8x16_t code = vbslq_u8(isz, v_zero8, vaddq_u8(vsubq_u8(hi, vdupq_n_u8(nz_min)), vdupq_n_u8(1u)));
                    uint8x16_t pk = vsliq_n_u8(vuzp1q_u8(code, code), vuzp2q_u8(code, code), 4);
                    uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(pk), 0);
                    *cur++ = 0x48u; *cur++ = nz_min;
                    memcpy(cur, &pk64, 8u); cur += 8;
                    vst1q_u8(cur, lo); cur += 16;
                    continue;
                }
            }
        }

        /* 7. Fallback: raw literal 32-byte block run */
        if (run_kind != 2 || run_blocks >= 64u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 33 > end) return 0;
            lit_hdr = cur++;
            run_kind = 2; run_blocks = 0u;
        } else {
            if (cur + 32 > end) return 0;
        }
        vst1q_u8(cur, vreinterpretq_u8_u16(w0));
        vst1q_u8(cur + 16, vreinterpretq_u8_u16(w1));
        cur += 32;
        ++run_blocks;
    }
#else
    for (size_t b = 0u; b < n_blocks; ++b) {
        const uint16_t *wp = src + (b << 4u);
        uint8_t lo[16], hi[16];
        uint8_t hmin = 255u, hmax = 0u, lmin = 255u, lmax = 0u;
        uint32_t nz_mask = 0u;
        for (size_t j = 0u; j < 16u; ++j) {
            uint16_t w = wp[j];
            if (w != 0u) nz_mask |= (1u << j);
            uint16_t r = (uint16_t)((w << 1u) | (w >> 15u));
            lo[j] = (uint8_t)(r & 0xFFu);
            hi[j] = (uint8_t)(r >> 8u);
            if (hi[j] < hmin) hmin = hi[j];
            if (hi[j] > hmax) hmax = hi[j];
            if (lo[j] < lmin) lmin = lo[j];
            if (lo[j] > lmax) lmax = lo[j];
        }
        uint32_t hspan = (uint32_t)hmax - (uint32_t)hmin;
        uint32_t lspan = (uint32_t)lmax - (uint32_t)lmin;

        if (hspan == 0u && lspan == 0u) {
            if (run_kind == 1 && run_lv == lmin && run_hv == hmin && run_blocks < 64u) {
                ++run_blocks;
            } else {
                if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                run_kind = 1; run_lv = lmin; run_hv = hmin; run_blocks = 1u;
            }
            continue;
        }
        if (hspan == 0u && lspan <= 1u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 5 > end) return 0;
            uint32_t bm = 0u;
            for (size_t j = 0u; j < 16u; ++j) if (lo[j] != lmin) bm |= (1u << j);
            *cur++ = 0x47u; *cur++ = hmin; *cur++ = lmin;
            *cur++ = (uint8_t)(bm & 0xFFu); *cur++ = (uint8_t)(bm >> 8u);
            continue;
        }
        if (hmin == 0u) {
            uint32_t k = (uint32_t)__builtin_popcount(nz_mask);
            if (k <= 9u) {
                if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                if (cur + 3u + (size_t)k * 2u > end) return 0;
                *cur++ = 0x4Au;
                *cur++ = (uint8_t)(nz_mask & 0xFFu);
                *cur++ = (uint8_t)(nz_mask >> 8u);
                for (size_t j = 0u; j < 16u; ++j) {
                    if (nz_mask & (1u << j)) { memcpy(cur, &wp[j], 2u); cur += 2u; }
                }
                continue;
            }
        }
        if (lspan == 0u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 18 > end) return 0;
            *cur++ = 0x46u; *cur++ = lmin; memcpy(cur, hi, 16u); cur += 16u;
            continue;
        }
        if (hspan == 0u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 18 > end) return 0;
            *cur++ = 0x40u; *cur++ = hmin; memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 1u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 20 > end) return 0;
            uint32_t bm = 0u;
            for (size_t j = 0u; j < 16u; ++j) if (hi[j] != hmin) bm |= (1u << j);
            *cur++ = 0x41u; *cur++ = hmin;
            *cur++ = (uint8_t)(bm & 0xFFu); *cur++ = (uint8_t)(bm >> 8u);
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 3u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 22 > end) return 0;
            uint8_t pk[4] = {0u, 0u, 0u, 0u};
            for (size_t j = 0u; j < 16u; ++j) pk[j >> 2u] |= (uint8_t)(((hi[j] - hmin) & 3u) << ((j & 3u) * 2u));
            *cur++ = 0x42u; *cur++ = hmin; memcpy(cur, pk, 4u); cur += 4u;
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 7u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 24 > end) return 0;
            uint8_t pk[4] = {0u, 0u, 0u, 0u};
            uint32_t bm = 0u;
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t dv = (uint32_t)(hi[j] - hmin);
                pk[j >> 2u] |= (uint8_t)((dv & 3u) << ((j & 3u) * 2u));
                if (dv & 4u) bm |= (1u << j);
            }
            *cur++ = 0x43u; *cur++ = hmin; memcpy(cur, pk, 4u); cur += 4u;
            *cur++ = (uint8_t)(bm & 0xFFu); *cur++ = (uint8_t)(bm >> 8u);
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 15u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 26 > end) return 0;
            uint8_t pk[8] = {0u};
            for (size_t j = 0u; j < 16u; ++j) pk[j >> 1u] |= (uint8_t)(((hi[j] - hmin) & 15u) << ((j & 1u) * 4u));
            *cur++ = 0x44u; *cur++ = hmin; memcpy(cur, pk, 8u); cur += 8u;
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 31u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 28 > end) return 0;
            uint8_t pk[8] = {0u};
            uint32_t bm = 0u;
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t dv = (uint32_t)(hi[j] - hmin);
                pk[j >> 1u] |= (uint8_t)((dv & 15u) << ((j & 1u) * 4u));
                if (dv & 16u) bm |= (1u << j);
            }
            *cur++ = 0x45u; *cur++ = hmin; memcpy(cur, pk, 8u); cur += 8u;
            *cur++ = (uint8_t)(bm & 0xFFu); *cur++ = (uint8_t)(bm >> 8u);
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hmin == 0u) {
            uint8_t nz_min = 255u;
            for (size_t j = 0u; j < 16u; ++j) if (hi[j] != 0u && hi[j] < nz_min) nz_min = hi[j];
            if (nz_min >= 1u && hmax >= nz_min) {
                uint32_t nz_span = (uint32_t)hmax - (uint32_t)nz_min;
                if (nz_span <= 2u) {
                    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                    if (cur + 22 > end) return 0;
                    uint8_t pk[4] = {0u};
                    for (size_t j = 0u; j < 16u; ++j) {
                        uint32_t c = (hi[j] == 0u) ? 0u : (uint32_t)(hi[j] - nz_min + 1u);
                        pk[j >> 2u] |= (uint8_t)((c & 3u) << ((j & 3u) * 2u));
                    }
                    *cur++ = 0x49u; *cur++ = nz_min; memcpy(cur, pk, 4u); cur += 4u;
                    memcpy(cur, lo, 16u); cur += 16u;
                    continue;
                }
                if (nz_span <= 14u) {
                    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                    if (cur + 26 > end) return 0;
                    uint8_t pk[8] = {0u};
                    for (size_t j = 0u; j < 16u; ++j) {
                        uint32_t c = (hi[j] == 0u) ? 0u : (uint32_t)(hi[j] - nz_min + 1u);
                        pk[j >> 1u] |= (uint8_t)((c & 15u) << ((j & 1u) * 4u));
                    }
                    *cur++ = 0x48u; *cur++ = nz_min; memcpy(cur, pk, 8u); cur += 8u;
                    memcpy(cur, lo, 16u); cur += 16u;
                    continue;
                }
            }
        }
        if (run_kind != 2 || run_blocks >= 64u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 33 > end) return 0;
            lit_hdr = cur++; run_kind = 2; run_blocks = 0u;
        } else {
            if (cur + 32 > end) return 0;
        }
        memcpy(cur, wp, 32u); cur += 32u;
        ++run_blocks;
    }
#endif

    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;

    if (tail > 0u) {
        if (cur + tail * 2u > end) return 0;
        memcpy(cur, src + (n_blocks << 4u), tail * 2u);
        cur += tail * 2u;
    }

    uint32_t magic = BE_SSD_EXPSPLIT_MAGIC;
    uint64_t cnt64 = (uint64_t)count;
    uint64_t sbytes = (uint64_t)(cur - (dst + 24u));
    memcpy(dst + 0u,  &magic,      4u);
    memcpy(dst + 4u,  &dtype_flag, 4u);
    memcpy(dst + 8u,  &cnt64,      8u);
    memcpy(dst + 16u, &sbytes,     8u);
    *out_bytes = (size_t)(cur - dst);
    return 1;
}

static inline int be_ssd_expsplit_unpack_impl(
    const uint8_t *src,
    size_t src_bytes,
    uint32_t expected_dtype_flag,
    uint16_t *dst,
    size_t expected_count)
{
    if (!src || src_bytes < 24u) return 0;
    if (expected_count > 0u && !dst) return 0;

    uint32_t magic = 0u, dflag = 0u;
    uint64_t cnt64 = 0ULL, sbytes = 0ULL;
    memcpy(&magic,  src + 0u,  4u);
    memcpy(&dflag,  src + 4u,  4u);
    memcpy(&cnt64,  src + 8u,  8u);
    memcpy(&sbytes, src + 16u, 8u);
    if (magic != BE_SSD_EXPSPLIT_MAGIC || dflag != expected_dtype_flag) return 0;
    if (cnt64 != (uint64_t)expected_count) return 0;
    if (sbytes > (uint64_t)(src_bytes - 24u)) return 0;

    const uint8_t *cur = src + 24u;
    const uint8_t *end = cur + (size_t)sbytes;
    const size_t n_blocks = expected_count >> 4u;
    const size_t tail = expected_count & 15u;
    size_t b = 0u;

#if BE_SSD_HAS_NEON
    static const uint8_t kBitPos8[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    static const uint8_t kTbl2[16]   = {0u,0u,0u,0u, 1u,1u,1u,1u, 2u,2u,2u,2u, 3u,3u,3u,3u};
    static const int8_t  kSh2[16]    = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};
    const uint8x8_t  v_bitpos = vld1_u8(kBitPos8);
    const uint8x16_t v_tbl2   = vld1q_u8(kTbl2);
    const int8x16_t  v_sh2    = vld1q_s8(kSh2);
    const uint8x16_t v_one8   = vdupq_n_u8(1u);
    const uint8x16_t v_m3     = vdupq_n_u8(3u);
    const uint8x16_t v_m15    = vdupq_n_u8(15u);
    const uint8x16_t v_zero8  = vdupq_n_u8(0u);

    #define BE_SSD_EMIT_LOHI(DST_U16, LO_V, HI_V) do { \
        uint16x8_t _r0 = vreinterpretq_u16_u8(vzip1q_u8((LO_V), (HI_V))); \
        uint16x8_t _r1 = vreinterpretq_u16_u8(vzip2q_u8((LO_V), (HI_V))); \
        vst1q_u16((DST_U16),      vsliq_n_u16(vshrq_n_u16(_r0, 1), _r0, 15)); \
        vst1q_u16((DST_U16) + 8u, vsliq_n_u16(vshrq_n_u16(_r1, 1), _r1, 15)); \
    } while (0)

    while (b < n_blocks) {
        if (cur >= end) return 0;
        uint8_t op = *cur++;
        if (op <= 0x3Fu) {
            size_t run = (size_t)op + 1u;
            if (cur + 2 > end || b + run > n_blocks) return 0;
            uint8_t lv = *cur++, hv = *cur++;
            uint16_t r = (uint16_t)((uint16_t)lv | ((uint16_t)hv << 8u));
            uint16_t w = (uint16_t)((r >> 1u) | (r << 15u));
            uint16x8_t vw = vdupq_n_u16(w);
            for (size_t k = 0u; k < run; ++k, ++b) {
                vst1q_u16(dst + (b << 4u),      vw);
                vst1q_u16(dst + (b << 4u) + 8u, vw);
            }
        } else if (op >= 0x80u && op <= 0xBFu) {
            size_t run = (size_t)(op - 0x80u) + 1u;
            if (cur + run * 32u > end || b + run > n_blocks) return 0;
            memcpy(dst + (b << 4u), cur, run * 32u);
            cur += run * 32u;
            b += run;
        } else if (op == 0x40u) {
            if (cur + 17 > end) return 0;
            uint8x16_t hi = vdupq_n_u8(*cur++);
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x41u) {
            if (cur + 19 > end) return 0;
            uint8_t base = *cur++;
            uint8_t m_lo = *cur++, m_hi = *cur++;
            uint8x8_t bl = vtst_u8(vdup_n_u8(m_lo), v_bitpos);
            uint8x8_t bh = vtst_u8(vdup_n_u8(m_hi), v_bitpos);
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), vandq_u8(vcombine_u8(bl, bh), v_one8));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x42u) {
            if (cur + 21 > end) return 0;
            uint8_t base = *cur++;
            uint32_t pk32 = 0u; memcpy(&pk32, cur, 4u); cur += 4;
            uint8x16_t raw = vreinterpretq_u8_u32(vdupq_n_u32(pk32));
            uint8x16_t d = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, v_tbl2), v_sh2), v_m3);
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), d);
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x43u) {
            if (cur + 23 > end) return 0;
            uint8_t base = *cur++;
            uint32_t pk32 = 0u; memcpy(&pk32, cur, 4u); cur += 4;
            uint8_t m_lo = *cur++, m_hi = *cur++;
            uint8x16_t raw = vreinterpretq_u8_u32(vdupq_n_u32(pk32));
            uint8x16_t d2 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, v_tbl2), v_sh2), v_m3);
            uint8x16_t d1 = vandq_u8(vcombine_u8(vtst_u8(vdup_n_u8(m_lo), v_bitpos),
                                                 vtst_u8(vdup_n_u8(m_hi), v_bitpos)), v_one8);
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), vsliq_n_u8(d2, d1, 2));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x44u) {
            if (cur + 25 > end) return 0;
            uint8_t base = *cur++;
            uint64_t pk64 = 0ULL; memcpy(&pk64, cur, 8u); cur += 8;
            uint8x16_t raw = vreinterpretq_u8_u64(vdupq_n_u64(pk64));
            uint8x16_t d = vzip1q_u8(vandq_u8(raw, v_m15), vshrq_n_u8(raw, 4));
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), d);
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x45u) {
            if (cur + 27 > end) return 0;
            uint8_t base = *cur++;
            uint64_t pk64 = 0ULL; memcpy(&pk64, cur, 8u); cur += 8;
            uint8_t m_lo = *cur++, m_hi = *cur++;
            uint8x16_t raw = vreinterpretq_u8_u64(vdupq_n_u64(pk64));
            uint8x16_t d4 = vzip1q_u8(vandq_u8(raw, v_m15), vshrq_n_u8(raw, 4));
            uint8x16_t d1 = vandq_u8(vcombine_u8(vtst_u8(vdup_n_u8(m_lo), v_bitpos),
                                                 vtst_u8(vdup_n_u8(m_hi), v_bitpos)), v_one8);
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), vsliq_n_u8(d4, d1, 4));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x46u) {
            if (cur + 17 > end) return 0;
            uint8x16_t lo = vdupq_n_u8(*cur++);
            uint8x16_t hi = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x47u) {
            if (cur + 4 > end) return 0;
            uint8x16_t hi = vdupq_n_u8(*cur++);
            uint8_t lbase = *cur++;
            uint8_t m_lo = *cur++, m_hi = *cur++;
            uint8x16_t lo = vaddq_u8(vdupq_n_u8(lbase),
                                     vandq_u8(vcombine_u8(vtst_u8(vdup_n_u8(m_lo), v_bitpos),
                                                          vtst_u8(vdup_n_u8(m_hi), v_bitpos)), v_one8));
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x48u) {
            if (cur + 25 > end) return 0;
            uint8_t nz_base = *cur++;
            uint64_t pk64 = 0ULL; memcpy(&pk64, cur, 8u); cur += 8;
            uint8x16_t raw = vreinterpretq_u8_u64(vdupq_n_u64(pk64));
            uint8x16_t code = vzip1q_u8(vandq_u8(raw, v_m15), vshrq_n_u8(raw, 4));
            uint8x16_t hi = vbslq_u8(vceqq_u8(code, v_zero8), v_zero8,
                                     vaddq_u8(vsubq_u8(code, v_one8), vdupq_n_u8(nz_base)));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x49u) {
            if (cur + 21 > end) return 0;
            uint8_t nz_base = *cur++;
            uint32_t pk32 = 0u; memcpy(&pk32, cur, 4u); cur += 4;
            uint8x16_t raw = vreinterpretq_u8_u32(vdupq_n_u32(pk32));
            uint8x16_t code = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, v_tbl2), v_sh2), v_m3);
            uint8x16_t hi = vbslq_u8(vceqq_u8(code, v_zero8), v_zero8,
                                     vaddq_u8(vsubq_u8(code, v_one8), vdupq_n_u8(nz_base)));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x4Au) {
            if (cur + 2 > end) return 0;
            uint32_t mask = (uint32_t)cur[0] | ((uint32_t)cur[1] << 8u);
            cur += 2;
            uint32_t k = (uint32_t)__builtin_popcount(mask);
            if (cur + (size_t)k * 2u > end) return 0;
            uint16_t *outp = dst + (b << 4u);
            vst1q_u16(outp,      vdupq_n_u16(0u));
            vst1q_u16(outp + 8u, vdupq_n_u16(0u));
            uint32_t tmp = mask;
            while (tmp) {
                int idx = __builtin_ctz(tmp);
                tmp &= tmp - 1u;
                memcpy(&outp[idx], cur, 2u);
                cur += 2;
            }
            ++b;
        } else {
            return 0;
        }
    }
    #undef BE_SSD_EMIT_LOHI
#else
    while (b < n_blocks) {
        if (cur >= end) return 0;
        uint8_t op = *cur++;
        uint8_t lo[16], hi[16];
        if (op <= 0x3Fu) {
            size_t run = (size_t)op + 1u;
            if (cur + 2 > end || b + run > n_blocks) return 0;
            uint8_t lv = *cur++, hv = *cur++;
            uint16_t r = (uint16_t)((uint16_t)lv | ((uint16_t)hv << 8u));
            uint16_t w = (uint16_t)((r >> 1u) | (r << 15u));
            for (size_t k = 0u; k < run; ++k, ++b) {
                for (size_t j = 0u; j < 16u; ++j) dst[(b << 4u) + j] = w;
            }
            continue;
        } else if (op >= 0x80u && op <= 0xBFu) {
            size_t run = (size_t)(op - 0x80u) + 1u;
            if (cur + run * 32u > end || b + run > n_blocks) return 0;
            memcpy(dst + (b << 4u), cur, run * 32u);
            cur += run * 32u;
            b += run;
            continue;
        } else if (op == 0x4Au) {
            if (cur + 2 > end) return 0;
            uint32_t mask = (uint32_t)cur[0] | ((uint32_t)cur[1] << 8u);
            cur += 2;
            uint32_t k = (uint32_t)__builtin_popcount(mask);
            if (cur + (size_t)k * 2u > end) return 0;
            uint16_t *outp = dst + (b << 4u);
            memset(outp, 0, 32u);
            for (size_t j = 0u; j < 16u; ++j) {
                if (mask & (1u << j)) { memcpy(&outp[j], cur, 2u); cur += 2u; }
            }
            ++b;
            continue;
        } else if (op == 0x40u) {
            if (cur + 17 > end) return 0;
            uint8_t hv = *cur++;
            memset(hi, hv, 16u); memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x41u) {
            if (cur + 19 > end) return 0;
            uint8_t base = *cur++;
            uint32_t bm = (uint32_t)cur[0] | ((uint32_t)cur[1] << 8u); cur += 2u;
            for (size_t j = 0u; j < 16u; ++j) hi[j] = (uint8_t)(base + ((bm >> j) & 1u));
            memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x42u) {
            if (cur + 21 > end) return 0;
            uint8_t base = *cur++;
            for (size_t j = 0u; j < 16u; ++j) hi[j] = (uint8_t)(base + ((cur[j >> 2u] >> ((j & 3u) * 2u)) & 3u));
            cur += 4u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x43u) {
            if (cur + 23 > end) return 0;
            uint8_t base = *cur++;
            uint32_t bm = (uint32_t)cur[4] | ((uint32_t)cur[5] << 8u);
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t d = ((uint32_t)(cur[j >> 2u] >> ((j & 3u) * 2u)) & 3u) | (((bm >> j) & 1u) << 2u);
                hi[j] = (uint8_t)(base + d);
            }
            cur += 6u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x44u) {
            if (cur + 25 > end) return 0;
            uint8_t base = *cur++;
            for (size_t j = 0u; j < 16u; ++j) hi[j] = (uint8_t)(base + ((cur[j >> 1u] >> ((j & 1u) * 4u)) & 15u));
            cur += 8u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x45u) {
            if (cur + 27 > end) return 0;
            uint8_t base = *cur++;
            uint32_t bm = (uint32_t)cur[8] | ((uint32_t)cur[9] << 8u);
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t d = ((uint32_t)(cur[j >> 1u] >> ((j & 1u) * 4u)) & 15u) | (((bm >> j) & 1u) << 4u);
                hi[j] = (uint8_t)(base + d);
            }
            cur += 10u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x46u) {
            if (cur + 17 > end) return 0;
            uint8_t lv = *cur++;
            memset(lo, lv, 16u); memcpy(hi, cur, 16u); cur += 16u;
        } else if (op == 0x47u) {
            if (cur + 4 > end) return 0;
            uint8_t hv = *cur++, lbase = *cur++;
            uint32_t bm = (uint32_t)cur[0] | ((uint32_t)cur[1] << 8u); cur += 2u;
            memset(hi, hv, 16u);
            for (size_t j = 0u; j < 16u; ++j) lo[j] = (uint8_t)(lbase + ((bm >> j) & 1u));
        } else if (op == 0x48u) {
            if (cur + 25 > end) return 0;
            uint8_t nz_base = *cur++;
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t c = (uint32_t)(cur[j >> 1u] >> ((j & 1u) * 4u)) & 15u;
                hi[j] = (c == 0u) ? 0u : (uint8_t)(nz_base + c - 1u);
            }
            cur += 8u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x49u) {
            if (cur + 21 > end) return 0;
            uint8_t nz_base = *cur++;
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t c = (uint32_t)(cur[j >> 2u] >> ((j & 3u) * 2u)) & 3u;
                hi[j] = (c == 0u) ? 0u : (uint8_t)(nz_base + c - 1u);
            }
            cur += 4u; memcpy(lo, cur, 16u); cur += 16u;
        } else {
            return 0;
        }
        for (size_t j = 0u; j < 16u; ++j) {
            uint16_t r = (uint16_t)((uint16_t)lo[j] | ((uint16_t)hi[j] << 8u));
            dst[(b << 4u) + j] = (uint16_t)((r >> 1u) | (r << 15u));
        }
        ++b;
    }
#endif

    if (tail > 0u) {
        if (cur + tail * 2u > end) return 0;
        memcpy(dst + (n_blocks << 4u), cur, tail * 2u);
        cur += tail * 2u;
    }
    return (cur == end) ? 1 : 0;
}

static inline int be_ssd_expsplit_pack_bf16(
    const uint16_t *src, size_t count, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_expsplit_pack_impl(src, count, 0u, dst, dst_cap, out_bytes);
}

static inline int be_ssd_expsplit_unpack_bf16(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t expected_count)
{
    return be_ssd_expsplit_unpack_impl(src, src_bytes, 0u, dst, expected_count);
}

static inline int be_ssd_expsplit_pack_f16(
    const uint16_t *src, size_t count, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_expsplit_pack_impl(src, count, 1u, dst, dst_cap, out_bytes);
}

static inline int be_ssd_expsplit_unpack_f16(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t expected_count)
{
    return be_ssd_expsplit_unpack_impl(src, src_bytes, 1u, dst, expected_count);
}

static inline uint64_t be_ssd_fnv1a_64_step(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t be_ssd_fnv1a_64(const void *data, size_t len) {
    return be_ssd_fnv1a_64_step(14695981039346656037ULL, data, len);
}

static inline uint64_t be_ssd_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

typedef struct be_ssd_mix_state {
    uint64_t h1;
    uint64_t h2;
    uint64_t total_len;
    uint8_t  rem[8];
    size_t   rem_len;
} be_ssd_mix_state_t;

static inline void be_ssd_mix_64_init(be_ssd_mix_state_t *st, uint64_t total_len) {
    st->h1 = 0x9E3779B97F4A7C15ULL ^ total_len;
    st->h2 = 0xBF58476D1CE4E5B9ULL + (total_len * 0x94D049BB133111EBULL);
    st->total_len = total_len;
    st->rem_len = 0u;
}

static inline void be_ssd_mix_64_block(be_ssd_mix_state_t *st, uint64_t v) {
    v *= 0xBF58476D1CE4E5B9ULL;
    v = be_ssd_rotl64(v, 31u);
    v *= 0x94D049BB133111EBULL;
    st->h1 ^= v;
    st->h1 = be_ssd_rotl64(st->h1, 27u) * 5ULL + 0x52DCE729ULL;
    st->h2 ^= (v + st->h1);
    st->h2 = be_ssd_rotl64(st->h2, 33u) * 0xFF51AFD7ED558CCDULL;
}

static inline void be_ssd_mix_64_update(be_ssd_mix_state_t *st, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t i = 0u;
    if (st->rem_len > 0u) {
        size_t need = 8u - st->rem_len;
        size_t take = (len < need) ? len : need;
        memcpy(st->rem + st->rem_len, p, take);
        st->rem_len += take;
        i += take;
        if (st->rem_len == 8u) {
            uint64_t v = 0;
            memcpy(&v, st->rem, 8u);
            be_ssd_mix_64_block(st, v);
            st->rem_len = 0u;
        }
    }
    while (i + 8u <= len) {
        uint64_t v = 0;
        memcpy(&v, p + i, 8u);
        be_ssd_mix_64_block(st, v);
        i += 8u;
    }
    if (i < len) {
        st->rem_len = len - i;
        memcpy(st->rem, p + i, st->rem_len);
    }
}

static inline uint64_t be_ssd_mix_64_final(const be_ssd_mix_state_t *st) {
    uint64_t h1 = st->h1, h2 = st->h2;
    if (st->rem_len > 0u) {
        uint64_t tail = 0;
        for (size_t j = 0; j < st->rem_len; ++j) tail |= ((uint64_t)st->rem[j]) << (j * 8u);
        h1 ^= tail * 0xBF58476D1CE4E5B9ULL;
        h2 ^= be_ssd_rotl64(tail, 23u) * 0x94D049BB133111EBULL;
    }
    uint64_t z = h1 ^ be_ssd_rotl64(h2, 17u) ^ st->total_len;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

/* Independent 64-bit SplitMix/wyhash-style avalanche digest, for short keys. */
static inline uint64_t be_ssd_mix_64(const void *data, size_t len) {
    be_ssd_mix_state_t st;
    be_ssd_mix_64_init(&st, (uint64_t)len);
    be_ssd_mix_64_update(&st, data, len);
    return be_ssd_mix_64_final(&st);
}

static inline uint64_t be_ssd_fmix_64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

/* Streaming 128-bit checksum of a payload. A saved prompt can be several GiB and the reply waits for it, so this reads
 * 64 bytes at a time in eight independent lanes. Every step of a lane is one-to-one: a change within one 8-byte word
 * always changes the lane. The sum does not depend on how the payload is cut into pieces. */
typedef struct be_ssd_sum_state {
    uint64_t h[8];
    uint64_t total_len;
    uint8_t  rem[64];
    size_t   rem_len;
} be_ssd_sum_state_t;

static inline void be_ssd_sum_128_init(be_ssd_sum_state_t *st, uint64_t total_len) {
    for (unsigned k = 0; k < 8u; ++k) st->h[k] = be_ssd_fmix_64(total_len + (k + 1u) * 0x9E3779B97F4A7C15ULL);
    st->total_len = total_len;
    st->rem_len = 0u;
}

static inline void be_ssd_sum_128_blocks(uint64_t *h_io, const uint8_t *p, size_t n_blocks) {
    uint64_t h[8], w[8];
    memcpy(h, h_io, 64u); /* local, so the compiler keeps the lanes in registers */
    for (; n_blocks; --n_blocks, p += 64u) {
        memcpy(w, p, 64u);
        for (unsigned k = 0; k < 8u; ++k) h[k] = be_ssd_rotl64(h[k] + w[k] * 0xC2B2AE3D27D4EB4FULL, 31u) * 0x9E3779B185EBCA87ULL;
    }
    memcpy(h_io, h, 64u);
}

static inline void be_ssd_sum_128_update(be_ssd_sum_state_t *st, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    if (len == 0u) return;
    if (st->rem_len > 0u) {
        size_t need = 64u - st->rem_len;
        size_t take = (len < need) ? len : need;
        memcpy(st->rem + st->rem_len, p, take);
        st->rem_len += take;
        p += take;
        len -= take;
        if (st->rem_len < 64u) return;
        be_ssd_sum_128_blocks(st->h, st->rem, 1u);
        st->rem_len = 0u;
    }
    be_ssd_sum_128_blocks(st->h, p, len / 64u);
    st->rem_len = len % 64u;
    if (st->rem_len > 0u) memcpy(st->rem, p + (len - st->rem_len), st->rem_len);
}

static inline void be_ssd_sum_128_final(const be_ssd_sum_state_t *st, uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t h[8];
    memcpy(h, st->h, 64u);
    if (st->rem_len > 0u) {
        uint8_t last[64];
        memset(last, 0, 64u);
        memcpy(last, st->rem, st->rem_len);
        be_ssd_sum_128_blocks(h, last, 1u);
    }
    uint64_t lo = st->total_len, hi = ~st->total_len;
    for (unsigned k = 0; k < 8u; ++k) {
        lo = be_ssd_fmix_64(lo ^ h[k]);
        hi = be_ssd_fmix_64(hi + be_ssd_rotl64(h[7u - k], 23u));
    }
    *out_lo = lo;
    *out_hi = hi;
}

static inline void be_ssd_sum_128(const void *data, size_t len, uint64_t *out_lo, uint64_t *out_hi) {
    be_ssd_sum_state_t st;
    be_ssd_sum_128_init(&st, (uint64_t)len);
    be_ssd_sum_128_update(&st, data, len);
    be_ssd_sum_128_final(&st, out_lo, out_hi);
}

/* Compute collision-resistant 128-bit verification tag over (model_tag, token_count, tokens[0..n-1]). */
static inline void be_ssd_hash_tokens_128(
    const int32_t *tokens, size_t n_tokens, uint64_t model_tag,
    uint64_t *out_lo, uint64_t *out_hi)
{
    uint64_t lo = 14695981039346656037ULL ^ model_tag;
    uint64_t hi = 0xD6E8FEB86659FD93ULL ^ (model_tag * 0x9E3779B97F4A7C15ULL);
    lo = (lo ^ (uint64_t)n_tokens) * 1099511628211ULL;
    hi = be_ssd_rotl64(hi ^ ((uint64_t)n_tokens * 0xBF58476D1CE4E5B9ULL), 29u);
    for (size_t i = 0; i < n_tokens; ++i) {
        const uint64_t t = (uint64_t)(uint32_t)tokens[i];
        lo = (lo ^ t) * 1099511628211ULL;
        uint64_t m = (t + 0x9E3779B97F4A7C15ULL + (uint64_t)i) * 0xBF58476D1CE4E5B9ULL;
        hi = be_ssd_rotl64(hi ^ m, 31u) * 0x94D049BB133111EBULL + lo;
    }
    lo ^= lo >> 33u; lo *= 0xFF51AFD7ED558CCDULL; lo ^= lo >> 33u;
    hi ^= hi >> 30u; hi *= 0xC4CEB9FE1A85EC53ULL; hi ^= hi >> 31u;
    if (out_lo) *out_lo = lo;
    if (out_hi) *out_hi = hi;
}

/* NaN/Inf guard for restored FP32 KV / scale buffers (bit-exact, immune to -ffast-math). */
static inline int be_ssd_check_f32_finite(const float *data, size_t count) {
    if (!data && count > 0) return 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits = 0;
        memcpy(&bits, &data[i], sizeof(bits));
        if ((bits & 0x7F800000u) == 0x7F800000u) return 0;
    }
    return 1;
}

static inline uint32_t be_ssd_hash_bucket(uint64_t key_hash) {
    uint64_t x = key_hash ^ (key_hash >> 33);
    x *= 0xff51afd7ed558ccdULL;
    return (uint32_t)((x ^ (x >> 33)) & (BE_SSD_HASH_BUCKETS - 1u));
}

static inline uint64_t be_ssd_align_up(uint64_t v) {
    return (v + (BE_SSD_ALIGN - 1ULL)) & ~((uint64_t)BE_SSD_ALIGN - 1ULL);
}

static inline void be_ssd_slot_path(const be_ssd_cache_t *c, uint32_t slot_id, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/slab_%05u.bkv", c->dir_path, slot_id);
}

static inline void be_ssd_block_path(const be_ssd_cache_t *c, uint64_t block_hash, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/blocks/%016llx.bkb", c->dir_path, (unsigned long long)block_hash);
}

static inline void be_ssd_manifest_path(const be_ssd_cache_t *c, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/manifest.bin", c->dir_path);
}

/* Fixed 4 MiB mmap bounce window — NEVER grows with payload size and NEVER leaks libmalloc Malloc Large! */
static inline void *be_ssd_get_bounce(be_ssd_cache_t *c) {
    if (!c) return NULL;
    if (c->io_buf && c->io_buf_cap >= BE_SSD_IO_CHUNK) return c->io_buf;
    void *p = mmap(NULL, BE_SSD_IO_CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p != MAP_FAILED) {
        c->io_buf = p;
        c->io_buf_cap = BE_SSD_IO_CHUNK;
        c->io_buf_is_mmap = 1;
        return c->io_buf;
    }
    void *nb = NULL;
    if (posix_memalign(&nb, BE_SSD_ALIGN, BE_SSD_IO_CHUNK) == 0 && nb) {
        c->io_buf = nb;
        c->io_buf_cap = BE_SSD_IO_CHUNK;
        c->io_buf_is_mmap = 0;
        return c->io_buf;
    }
    return NULL;
}

static inline int be_ssd_open_direct(const char *path, int for_write, int want_dio) {
    int flags = for_write ? (O_RDWR | O_CREAT) : O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    if (want_dio) flags |= O_DIRECT;
#endif
    int fd = open(path, flags, 0644);
#if defined(__linux__) && defined(O_DIRECT)
    if (fd < 0 && want_dio && (errno == EINVAL || errno == EPERM)) {
        flags &= ~O_DIRECT;
        fd = open(path, flags, 0644);
    }
#endif
    if (fd < 0) return -1;
#if defined(__APPLE__)
    if (want_dio) {
        (void)fcntl(fd, F_NOCACHE, 1);
        (void)fcntl(fd, F_RDAHEAD, 0);
    }
#endif
    return fd;
}

static inline void *be_ssd_bg_unlink_main(void *arg) {
    be_ssd_cache_t *c = (be_ssd_cache_t *)arg;
    for (;;) {
        char path[608];
        pthread_mutex_lock(&c->mu);
        while (c->uq_cnt == 0u && !c->bg_stop) {
            pthread_cond_wait(&c->bg_cv, &c->mu);
        }
        if (c->uq_cnt == 0u && c->bg_stop) {
            pthread_mutex_unlock(&c->mu);
            break;
        }
        memcpy(path, c->unlink_q[c->uq_head], sizeof(path));
        c->uq_head = (c->uq_head + 1u) % BE_SSD_UNLINK_Q_CAP;
        c->uq_cnt--;
        pthread_mutex_unlock(&c->mu);
        /* Off-lock unlink of `.evict.rm` tombstones so APFS unlink latency never blocks inference! */
        (void)unlink(path);
    }
    return NULL;
}

/* Two-phase off-lock `.evict.rm` unlink: fast rename to `<path>.evict.rm`, unlink asynchronously outside lock. */
static inline void be_ssd_evict_unlink_offlock(be_ssd_cache_t *c, const char *path) {
    if (!c || !path || !path[0]) return;
    char rm_path[608];
    uint64_t seq = ++c->evict_seq;
    snprintf(rm_path, sizeof(rm_path), "%s.%llu.evict.rm", path, (unsigned long long)seq);
    if (rename(path, rm_path) != 0) return;
    if (c->bg_started) {
        int queued = 0;
        pthread_mutex_lock(&c->mu);
        if (c->uq_cnt < BE_SSD_UNLINK_Q_CAP) {
            memcpy(c->unlink_q[c->uq_tail], rm_path, sizeof(rm_path));
            c->uq_tail = (c->uq_tail + 1u) % BE_SSD_UNLINK_Q_CAP;
            c->uq_cnt++;
            pthread_cond_signal(&c->bg_cv);
            queued = 1;
        }
        pthread_mutex_unlock(&c->mu);
        if (!queued) (void)unlink(rm_path);
    } else {
        (void)unlink(rm_path);
    }
}

static inline void be_ssd_hash_insert(be_ssd_cache_t *c, uint32_t idx) {
    uint32_t b = be_ssd_hash_bucket(c->slots[idx].key_hash);
    c->slots[idx].hash_next = c->hash_heads[b];
    c->hash_heads[b] = idx;
}

static inline void be_ssd_hash_remove(be_ssd_cache_t *c, uint32_t idx) {
    uint32_t b = be_ssd_hash_bucket(c->slots[idx].key_hash);
    uint32_t *pp = &c->hash_heads[b];
    while (*pp != BE_SSD_NONE) {
        if (*pp == idx) {
            *pp = c->slots[idx].hash_next;
            c->slots[idx].hash_next = BE_SSD_NONE;
            return;
        }
        pp = &c->slots[*pp].hash_next;
    }
}

static inline void be_ssd_return_slot_free(be_ssd_cache_t *c, uint32_t idx) {
    if (idx >= c->max_slots) return;
    c->slots[idx].active = 0;
    c->slots[idx].key_hash = 0;
    c->slots[idx].parent_hash = 0;
    c->slots[idx].reserved_pad = 0u;
    c->slots[idx].prev = BE_SSD_NONE;
    c->slots[idx].hash_next = BE_SSD_NONE;
    c->slots[idx].next = c->free_head;
    c->free_head = idx;
}

static inline void be_ssd_unlink_lru(be_ssd_cache_t *c, uint32_t idx) {
    be_ssd_slot_meta_t *s = &c->slots[idx];
    if (s->prev != BE_SSD_NONE) c->slots[s->prev].next = s->next;
    else if (c->head == idx) c->head = s->next;
    if (s->next != BE_SSD_NONE) c->slots[s->next].prev = s->prev;
    else if (c->tail == idx) c->tail = s->prev;
    s->prev = BE_SSD_NONE;
    s->next = BE_SSD_NONE;
}

static inline void be_ssd_push_head(be_ssd_cache_t *c, uint32_t idx) {
    be_ssd_slot_meta_t *s = &c->slots[idx];
    s->prev = BE_SSD_NONE;
    s->next = c->head;
    if (c->head != BE_SSD_NONE) c->slots[c->head].prev = idx;
    c->head = idx;
    if (c->tail == BE_SSD_NONE) c->tail = idx;
}

static inline uint32_t be_ssd_find_by_key(const be_ssd_cache_t *c, uint64_t key_hash) {
    uint32_t cur = c->hash_heads[be_ssd_hash_bucket(key_hash)];
    while (cur != BE_SSD_NONE && cur < c->max_slots) {
        if (c->slots[cur].active && c->slots[cur].key_hash == key_hash) return cur;
        cur = c->slots[cur].hash_next;
    }
    return BE_SSD_NONE;
}

static inline void be_ssd_touch_slot(be_ssd_cache_t *c, uint32_t idx) {
    if (idx >= c->max_slots || !c->slots[idx].active) return;
    c->tick++;
    c->slots[idx].last_tick = c->tick;
    if (c->head != idx) {
        be_ssd_unlink_lru(c, idx);
        be_ssd_push_head(c, idx);
    }
    uint64_t p_hash = c->slots[idx].parent_hash;
    if (p_hash != 0 && p_hash != c->slots[idx].key_hash) {
        uint32_t pidx = be_ssd_find_by_key(c, p_hash);
        if (pidx != BE_SSD_NONE && c->head != pidx) {
            c->slots[pidx].last_tick = c->tick;
            be_ssd_unlink_lru(c, pidx);
            be_ssd_push_head(c, pidx);
        }
    }
}

static inline uint32_t be_ssd_evict_one_oldest(be_ssd_cache_t *c, int keep_for_reuse) {
    uint32_t cur = c->tail;
    while (cur != BE_SSD_NONE) {
        if (!c->slots[cur].pinned) {
            be_ssd_hash_remove(c, cur);
            be_ssd_unlink_lru(c, cur);
            if (c->used_bytes >= c->slots[cur].aligned_bytes) c->used_bytes -= c->slots[cur].aligned_bytes;
            else c->used_bytes = 0;
            c->slots[cur].active = 0;
            c->slots[cur].key_hash = 0;
            c->slots[cur].parent_hash = 0;
            c->slots[cur].payload_bytes = 0;
            c->slots[cur].aligned_bytes = 0;
            c->slots[cur].reserved_pad = 0u;
            if (c->active_entries > 0) c->active_entries--;
            c->evictions++;
            if (keep_for_reuse) {
                c->recycled_slabs++;
                return cur;
            }
            {
                char spath[576];
                be_ssd_slot_path(c, cur, spath, sizeof(spath));
                be_ssd_evict_unlink_offlock(c, spath);
            }
            c->slots[cur].next = c->free_head;
            c->free_head = cur;
            return cur;
        }
        cur = c->slots[cur].prev;
    }
    return BE_SSD_NONE;
}

/* O(1) Online-Thinned Hybrid Checkpoints: keep at most `max_keep` (e.g. 16) active checkpoints! */
static inline void be_ssd_cache_thin_checkpoints(be_ssd_cache_t *c, uint32_t max_keep) {
    if (!c || !c->slots || max_keep == 0u) return;
    while (c->active_entries > max_keep) {
        if (be_ssd_evict_one_oldest(c, 0) == BE_SSD_NONE) break;
    }
}

static inline void be_ssd_save_manifest(const be_ssd_cache_t *c) {
    char mpath[576], tpath[584];
    be_ssd_manifest_path(c, mpath, sizeof(mpath));
    snprintf(tpath, sizeof(tpath), "%s.tmp", mpath);
    FILE *f = fopen(tpath, "wb");
    if (!f) return;
    uint32_t hdr[8] = {
        BE_SSD_MAN_MAGIC, BE_SSD_MAN_VERSION, c->max_slots, c->head,
        c->tail, c->active_entries, c->free_head, 0u
    };
    fwrite(hdr, sizeof(uint32_t), 8, f);
    fwrite(&c->used_bytes, sizeof(uint64_t), 1, f);
    fwrite(&c->tick, sizeof(uint64_t), 1, f);
    fwrite(c->slots, sizeof(be_ssd_slot_meta_t), c->max_slots, f);
    fclose(f);
    (void)rename(tpath, mpath);
}

static inline int be_ssd_cache_init(
    be_ssd_cache_t *c,
    const char *dir_path,
    uint64_t budget_bytes,
    uint32_t max_slots,
    uint32_t use_direct_io)
{
    if (!c || !dir_path || !dir_path[0]) return -1;
    memset(c, 0, sizeof(*c));
    snprintf(c->dir_path, sizeof(c->dir_path), "%s", dir_path);
    (void)mkdir(c->dir_path, 0755);
    {
        char bdir[544];
        snprintf(bdir, sizeof(bdir), "%s/blocks", c->dir_path);
        (void)mkdir(bdir, 0755);
    }
    c->budget_bytes = budget_bytes ? budget_bytes : (512ULL << 20);
    c->low_watermark_bytes = (c->budget_bytes * 85ULL) / 100ULL;
    c->max_slots = max_slots ? max_slots : 256u;
    c->use_direct_io = use_direct_io;
    c->head = BE_SSD_NONE;
    c->tail = BE_SSD_NONE;
    c->free_head = BE_SSD_NONE;
    for (uint32_t b = 0; b < BE_SSD_HASH_BUCKETS; ++b) c->hash_heads[b] = BE_SSD_NONE;
    c->slots = (be_ssd_slot_meta_t *)calloc(c->max_slots, sizeof(be_ssd_slot_meta_t));
    if (!c->slots) return -1;

    if (pthread_mutex_init(&c->mu, NULL) == 0) {
        c->mu_init = 1;
        if (pthread_cond_init(&c->bg_cv, NULL) == 0) {
            if (pthread_create(&c->bg_thr, NULL, be_ssd_bg_unlink_main, c) == 0) {
                c->bg_started = 1;
            } else {
                pthread_cond_destroy(&c->bg_cv);
            }
        }
    }

    char mpath[576];
    be_ssd_manifest_path(c, mpath, sizeof(mpath));
    FILE *f = fopen(mpath, "rb");
    if (f) {
        uint32_t hdr[8] = {0};
        if (fread(hdr, sizeof(uint32_t), 8, f) == 8 && hdr[0] == BE_SSD_MAN_MAGIC &&
            hdr[1] == BE_SSD_MAN_VERSION && hdr[2] == c->max_slots) {
            uint64_t ub = 0, tk = 0;
            if (fread(&ub, sizeof(uint64_t), 1, f) == 1 &&
                fread(&tk, sizeof(uint64_t), 1, f) == 1 &&
                fread(c->slots, sizeof(be_ssd_slot_meta_t), c->max_slots, f) == c->max_slots) {
                int valid = 1;
                if (hdr[3] != BE_SSD_NONE && hdr[3] >= c->max_slots) valid = 0;
                if (hdr[4] != BE_SSD_NONE && hdr[4] >= c->max_slots) valid = 0;
                if (hdr[6] != BE_SSD_NONE && hdr[6] >= c->max_slots) valid = 0;
                if (hdr[5] > c->max_slots) valid = 0;
                for (uint32_t i = 0; valid && i < c->max_slots; ++i) {
                    if (c->slots[i].prev != BE_SSD_NONE && c->slots[i].prev >= c->max_slots) valid = 0;
                    if (c->slots[i].next != BE_SSD_NONE && c->slots[i].next >= c->max_slots) valid = 0;
                }
                if (valid) {
                    c->head = hdr[3];
                    c->tail = hdr[4];
                    c->active_entries = hdr[5];
                    c->free_head = hdr[6];
                    c->used_bytes = ub;
                    c->tick = tk;
                    for (uint32_t i = 0; i < c->max_slots; ++i) {
                        c->slots[i].slot_id = i;
                        c->slots[i].pinned = 0u;
                        c->slots[i].hash_next = BE_SSD_NONE;
                        if (c->slots[i].active) be_ssd_hash_insert(c, i);
                    }
                    fclose(f);
                    return 0;
                }
                memset(c->slots, 0, (size_t)c->max_slots * sizeof(be_ssd_slot_meta_t));
            }
        }
        fclose(f);
    }

    for (uint32_t i = 0; i < c->max_slots; ++i) {
        c->slots[i].slot_id = i;
        c->slots[i].prev = BE_SSD_NONE;
        c->slots[i].next = (i + 1u < c->max_slots) ? (i + 1u) : BE_SSD_NONE;
        c->slots[i].hash_next = BE_SSD_NONE;
    }
    c->free_head = 0u;
    return 0;
}

static inline void be_ssd_cache_free(be_ssd_cache_t *c) {
    if (!c) return;
    if (c->pre_read_drain) {
        void (*drain_fn)(void *) = c->pre_read_drain;
        void *drain_ctx = c->pre_read_ctx;
        c->pre_read_drain = NULL;
        c->pre_read_ctx = NULL;
        drain_fn(drain_ctx);
    }
    if (c->bg_started) {
        pthread_mutex_lock(&c->mu);
        c->bg_stop = 1;
        pthread_cond_signal(&c->bg_cv);
        pthread_mutex_unlock(&c->mu);
        pthread_join(c->bg_thr, NULL);
        pthread_cond_destroy(&c->bg_cv);
        c->bg_started = 0;
    }
    if (c->mu_init) {
        pthread_mutex_destroy(&c->mu);
        c->mu_init = 0;
    }
    if (c->slots) {
        be_ssd_save_manifest(c);
        free(c->slots);
        c->slots = NULL;
    }
    if (c->io_buf) {
        if (c->io_buf_is_mmap) (void)munmap(c->io_buf, c->io_buf_cap);
        else free(c->io_buf);
        c->io_buf = NULL;
        c->io_buf_cap = 0;
        c->io_buf_is_mmap = 0;
    }
}

#if defined(__cplusplus)
static_assert(BE_SSD_EXPSPLIT_IO_WIN + BE_SSD_EXPSPLIT_CHUNK_BYTES + (1u << 20) + BE_SSD_ALIGN == BE_SSD_IO_CHUNK,
              "4 MiB bounce slot partition must fit 2 MiB I/O window + raw chunk + 1 MiB pack scratch + 4K header page");
#else
_Static_assert(BE_SSD_EXPSPLIT_IO_WIN + BE_SSD_EXPSPLIT_CHUNK_BYTES + (1u << 20) + BE_SSD_ALIGN == BE_SSD_IO_CHUNK,
               "4 MiB bounce slot partition must fit 2 MiB I/O window + raw chunk + 1 MiB pack scratch + 4K header page");
#endif

static inline int be_ssd_valid_codec_flags(uint32_t flags) {
    if ((flags & ~BE_SSD_FLAG_CODEC_MASK) != 0u) return 0;
    if ((flags & BE_SSD_FLAG_CODEC_MASK) == BE_SSD_FLAG_CODEC_MASK) return 0;
    return 1;
}

static inline int be_ssd_pwrite_all(int fd, const uint8_t *ptr, size_t len, off_t file_off) {
    size_t done = 0u;
    while (done < len) {
        ssize_t n = pwrite(fd, ptr + done, len - done, file_off + (off_t)done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -6;
        done += (size_t)n;
    }
    return 0;
}

static inline size_t be_ssd_pread_chunk(int fd, uint8_t *dst, size_t want, uint64_t file_off) {
    size_t got = 0u;
    while (got < want) {
        ssize_t n = pread(fd, dst + got, want - got, (off_t)(file_off + (uint64_t)got));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        got += (size_t)n;
    }
    return got;
}

/*
 * Single-pass streaming writer through a caller-supplied 4 MiB aligned bounce slot (`bounce4m`):
 *   - `codec_flags == BE_SSD_FLAG_NONE`: writes raw uncompressed header + payload (100% binary-identical
 *     to legacy slabs/blocks), computing PR #58 8-lane 128-bit checksum inline in one pass.
 *   - `codec_flags == BE_SSD_FLAG_EXPSPLIT_{BF16,F16}`: partitions `bounce4m` into
 *     [2 MiB I/O window | 1,044,480 B raw chunk | 1 MiB pack scratch | 4 KiB header page] (ZERO heap
 *     allocations!), hashes raw logical bytes inline, compresses each chunk via ARM64 NEON bijective
 *     exponent-split (with automatic passthrough frame fallback for incompressible/odd tails), and
 *     writes 4 KiB-aligned `F_NOCACHE`/`O_DIRECT` chunks.
 */
static inline int be_ssd_stream_write_single_pass_flags(
    int fd,
    uint8_t *bounce4m,
    void *hdr_template,
    size_t hdr_len,
    size_t sum_lo_off,
    size_t sum_hi_off,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint64_t payload_bytes,
    uint32_t codec_flags,
    uint64_t *out_sum_lo,
    uint64_t *out_sum_hi,
    uint64_t *out_aligned_bytes)
{
    if (!bounce4m || !hdr_template || hdr_len == 0u || hdr_len > BE_SSD_ALIGN ||
        !be_ssd_valid_codec_flags(codec_flags)) {
        return -1;
    }

    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, payload_bytes);

    if (codec_flags == BE_SSD_FLAG_NONE) {
        const size_t raw_win = BE_SSD_IO_CHUNK - BE_SSD_ALIGN;
        uint8_t *hdr_page = bounce4m + raw_win;
        size_t filled = hdr_len;
        memcpy(bounce4m, hdr_template, hdr_len);
        off_t file_off = 0;
        int multi_chunk = 0;

        for (size_t i = 0u; i < n_iovs; ++i) {
            const uint8_t *sp = (const uint8_t *)iovs[i].ptr;
            size_t sl = iovs[i].len;
            if (!sp || sl == 0u) continue;
            while (sl > 0u) {
                size_t room = raw_win - filled;
                size_t take = (sl < room) ? sl : room;
                memcpy(bounce4m + filled, sp, take);
                be_ssd_sum_128_update(&sum, bounce4m + filled, take);
                filled += take;
                sp += take;
                sl -= take;
                if (filled == raw_win) {
                    if (file_off == 0) {
                        memcpy(hdr_page, bounce4m, BE_SSD_ALIGN);
                        multi_chunk = 1;
                    }
                    int rc = be_ssd_pwrite_all(fd, bounce4m, filled, file_off);
                    if (rc != 0) return rc;
                    file_off += (off_t)filled;
                    filled = 0u;
                }
            }
        }

        uint64_t sum_lo = 0ULL, sum_hi = 0ULL;
        be_ssd_sum_128_final(&sum, &sum_lo, &sum_hi);
        memcpy((uint8_t *)hdr_template + sum_lo_off, &sum_lo, sizeof(sum_lo));
        memcpy((uint8_t *)hdr_template + sum_hi_off, &sum_hi, sizeof(sum_hi));

        if (!multi_chunk) {
            memcpy(bounce4m, hdr_template, hdr_len);
            size_t pad_end = (size_t)be_ssd_align_up((uint64_t)filled);
            if (pad_end > filled) memset(bounce4m + filled, 0, pad_end - filled);
            int rc = be_ssd_pwrite_all(fd, bounce4m, pad_end, 0);
            if (rc != 0) return rc;
            file_off = (off_t)pad_end;
        } else {
            if (filled > 0u) {
                size_t pad_end = (size_t)be_ssd_align_up((uint64_t)filled);
                if (pad_end > filled) memset(bounce4m + filled, 0, pad_end - filled);
                int rc = be_ssd_pwrite_all(fd, bounce4m, pad_end, file_off);
                if (rc != 0) return rc;
                file_off += (off_t)pad_end;
            }
            memcpy(hdr_page, hdr_template, hdr_len);
            int rc = be_ssd_pwrite_all(fd, hdr_page, BE_SSD_ALIGN, 0);
            if (rc != 0) return rc;
        }

        if (out_sum_lo) *out_sum_lo = sum_lo;
        if (out_sum_hi) *out_sum_hi = sum_hi;
        if (out_aligned_bytes) *out_aligned_bytes = (uint64_t)file_off;
        return 0;
    }

    /* Framed ARM64 NEON bijective exponent-split path (0 heap allocations!) */
    uint8_t *io_win = bounce4m;
    uint8_t *raw_chunk = bounce4m + BE_SSD_EXPSPLIT_IO_WIN;
    const size_t pack_cap = BE_SSD_IO_CHUNK - BE_SSD_EXPSPLIT_IO_WIN - BE_SSD_EXPSPLIT_CHUNK_BYTES - BE_SSD_ALIGN;
    uint8_t *pack_buf = raw_chunk + BE_SSD_EXPSPLIT_CHUNK_BYTES;
    uint8_t *hdr_page = pack_buf + pack_cap;

    size_t io_filled = hdr_len;
    memcpy(io_win, hdr_template, hdr_len);
    off_t file_off = 0;
    int multi_chunk = 0;
    size_t chunk_filled = 0u;

    #define BE_SSD_EXPSPLIT_IO_PUSH(SRC_PTR, SRC_LEN) do { \
        const uint8_t *_ep = (const uint8_t *)(SRC_PTR); \
        size_t _el = (SRC_LEN); \
        while (_el > 0u) { \
            size_t _eroom = BE_SSD_EXPSPLIT_IO_WIN - io_filled; \
            size_t _etake = (_el < _eroom) ? _el : _eroom; \
            memcpy(io_win + io_filled, _ep, _etake); \
            io_filled += _etake; \
            _ep += _etake; \
            _el -= _etake; \
            if (io_filled == BE_SSD_EXPSPLIT_IO_WIN) { \
                if (file_off == 0) { \
                    memcpy(hdr_page, io_win, BE_SSD_ALIGN); \
                    multi_chunk = 1; \
                } \
                int _erc = be_ssd_pwrite_all(fd, io_win, BE_SSD_EXPSPLIT_IO_WIN, file_off); \
                if (_erc != 0) return _erc; \
                file_off += (off_t)BE_SSD_EXPSPLIT_IO_WIN; \
                io_filled = 0u; \
            } \
        } \
    } while (0)

    #define BE_SSD_EXPSPLIT_FLUSH_CHUNK() do { \
        be_ssd_expsplit_frame_hdr_t _fh; \
        _fh.magic = BE_SSD_EXPSPLIT_FRAME_MAGIC; \
        _fh.raw_bytes = (uint32_t)chunk_filled; \
        size_t _pk_len = 0u; \
        int _pk_ok = 0; \
        if ((chunk_filled & 1u) == 0u) { \
            size_t _n_u16 = chunk_filled >> 1u; \
            if (codec_flags == BE_SSD_FLAG_EXPSPLIT_BF16) { \
                _pk_ok = be_ssd_expsplit_pack_bf16((const uint16_t *)raw_chunk, _n_u16, pack_buf, pack_cap, &_pk_len); \
            } else { \
                _pk_ok = be_ssd_expsplit_pack_f16((const uint16_t *)raw_chunk, _n_u16, pack_buf, pack_cap, &_pk_len); \
            } \
        } \
        const uint8_t *_fbody = raw_chunk; \
        if (_pk_ok && _pk_len > 0u && _pk_len < chunk_filled) { \
            _fh.packed_bytes = (uint32_t)_pk_len; \
            _fh.mode = (codec_flags == BE_SSD_FLAG_EXPSPLIT_BF16) ? 1u : 2u; \
            _fbody = pack_buf; \
        } else { \
            _fh.packed_bytes = (uint32_t)chunk_filled; \
            _fh.mode = 0u; \
            _fbody = raw_chunk; \
        } \
        BE_SSD_EXPSPLIT_IO_PUSH(&_fh, sizeof(_fh)); \
        BE_SSD_EXPSPLIT_IO_PUSH(_fbody, (size_t)_fh.packed_bytes); \
        chunk_filled = 0u; \
    } while (0)

    for (size_t i = 0u; i < n_iovs; ++i) {
        const uint8_t *sp = (const uint8_t *)iovs[i].ptr;
        size_t sl = iovs[i].len;
        if (!sp || sl == 0u) continue;
        while (sl > 0u) {
            size_t room = BE_SSD_EXPSPLIT_CHUNK_BYTES - chunk_filled;
            size_t take = (sl < room) ? sl : room;
            memcpy(raw_chunk + chunk_filled, sp, take);
            be_ssd_sum_128_update(&sum, raw_chunk + chunk_filled, take);
            chunk_filled += take;
            sp += take;
            sl -= take;
            if (chunk_filled == BE_SSD_EXPSPLIT_CHUNK_BYTES) {
                BE_SSD_EXPSPLIT_FLUSH_CHUNK();
            }
        }
    }
    if (chunk_filled > 0u) {
        BE_SSD_EXPSPLIT_FLUSH_CHUNK();
    }

    #undef BE_SSD_EXPSPLIT_FLUSH_CHUNK
    #undef BE_SSD_EXPSPLIT_IO_PUSH

    uint64_t sum_lo = 0ULL, sum_hi = 0ULL;
    be_ssd_sum_128_final(&sum, &sum_lo, &sum_hi);
    memcpy((uint8_t *)hdr_template + sum_lo_off, &sum_lo, sizeof(sum_lo));
    memcpy((uint8_t *)hdr_template + sum_hi_off, &sum_hi, sizeof(sum_hi));

    if (!multi_chunk) {
        memcpy(io_win, hdr_template, hdr_len);
        size_t pad_end = (size_t)be_ssd_align_up((uint64_t)io_filled);
        if (pad_end > io_filled) memset(io_win + io_filled, 0, pad_end - io_filled);
        int rc = be_ssd_pwrite_all(fd, io_win, pad_end, 0);
        if (rc != 0) return rc;
        file_off = (off_t)pad_end;
    } else {
        if (io_filled > 0u) {
            size_t pad_end = (size_t)be_ssd_align_up((uint64_t)io_filled);
            if (pad_end > io_filled) memset(io_win + io_filled, 0, pad_end - io_filled);
            int rc = be_ssd_pwrite_all(fd, io_win, pad_end, file_off);
            if (rc != 0) return rc;
            file_off += (off_t)pad_end;
        }
        memcpy(hdr_page, hdr_template, hdr_len);
        int rc = be_ssd_pwrite_all(fd, hdr_page, BE_SSD_ALIGN, 0);
        if (rc != 0) return rc;
    }

    if (out_sum_lo) *out_sum_lo = sum_lo;
    if (out_sum_hi) *out_sum_hi = sum_hi;
    if (out_aligned_bytes) *out_aligned_bytes = (uint64_t)file_off;
    return 0;
}

/*
 * Auto-detecting single-pass streaming reader through a caller-supplied 4 MiB aligned bounce slot:
 * inspects on-disk header codec flags (`BE_SSD_FLAG_NONE` vs `BE_SSD_FLAG_EXPSPLIT_{BF16,F16}`),
 * transparently unpacks framed NEON exponent-split streams directly into target scatter-gather
 * `iovs` (0 heap allocations!), and computes the full PR #58 8-lane 128-bit checksum inline.
 */
static inline int be_ssd_stream_read_single_pass_auto(
    int fd,
    uint8_t *bounce4m,
    uint64_t max_file_bytes,
    void *out_hdr,
    size_t hdr_len,
    size_t flags_off,
    size_t flags_width,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint64_t expected_payload_bytes,
    uint32_t *out_codec_flags,
    uint64_t *out_sum_lo,
    uint64_t *out_sum_hi,
    uint64_t *out_phys_read)
{
    if (out_phys_read) *out_phys_read = 0ULL;
    if (!bounce4m || !out_hdr || hdr_len == 0u || hdr_len > BE_SSD_ALIGN) return -3;
    if (max_file_bytes < (uint64_t)hdr_len) return 1;

    size_t first_want = (max_file_bytes > (uint64_t)BE_SSD_EXPSPLIT_IO_WIN)
        ? BE_SSD_EXPSPLIT_IO_WIN : (size_t)max_file_bytes;
    size_t got = be_ssd_pread_chunk(fd, bounce4m, first_want, 0ULL);
    uint64_t file_pos = (uint64_t)got;
    if (got < hdr_len) {
        if (out_phys_read) *out_phys_read = file_pos;
        return 1;
    }
    memcpy(out_hdr, bounce4m, hdr_len);

    uint32_t cflags = BE_SSD_FLAG_NONE;
    if (flags_width == 4u) {
        uint32_t raw_f = 0u;
        memcpy(&raw_f, (const uint8_t *)out_hdr + flags_off, 4u);
        if (!be_ssd_valid_codec_flags(raw_f)) {
            if (out_phys_read) *out_phys_read = file_pos;
            return -4;
        }
        cflags = raw_f;
    } else if (flags_width == 8u) {
        uint64_t raw_f64 = 0ULL;
        memcpy(&raw_f64, (const uint8_t *)out_hdr + flags_off, 8u);
        if ((raw_f64 >> 32u) != 0ULL || !be_ssd_valid_codec_flags((uint32_t)raw_f64)) {
            if (out_phys_read) *out_phys_read = file_pos;
            return -4;
        }
        cflags = (uint32_t)raw_f64;
    } else {
        return -1;
    }
    if (out_codec_flags) *out_codec_flags = cflags;

    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, expected_payload_bytes);
    size_t iov_idx = 0u, iov_off = 0u;
    uint64_t pay_got = 0ULL;
    size_t cur = hdr_len;

    if (cflags == BE_SSD_FLAG_NONE) {
        const uint64_t raw_need = (uint64_t)hdr_len + expected_payload_bytes;
        if (max_file_bytes < raw_need) {
            if (out_phys_read) *out_phys_read = file_pos;
            return 1;
        }
        const uint64_t raw_aligned = be_ssd_align_up(raw_need);
        if (raw_aligned < max_file_bytes) max_file_bytes = raw_aligned;

        for (;;) {
            while (cur < got && pay_got < expected_payload_bytes && iov_idx < n_iovs) {
                if (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u) {
                    ++iov_idx;
                    iov_off = 0u;
                    continue;
                }
                size_t rem_iov = iovs[iov_idx].len - iov_off;
                uint64_t rem_pay = expected_payload_bytes - pay_got;
                size_t take = got - cur;
                if (rem_iov < take) take = rem_iov;
                if (rem_pay < (uint64_t)take) take = (size_t)rem_pay;
                memcpy((uint8_t *)iovs[iov_idx].ptr + iov_off, bounce4m + cur, take);
                be_ssd_sum_128_update(&sum, bounce4m + cur, take);
                cur += take;
                iov_off += take;
                pay_got += (uint64_t)take;
                if (iov_off == iovs[iov_idx].len) {
                    ++iov_idx;
                    iov_off = 0u;
                }
            }
            if (pay_got >= expected_payload_bytes || file_pos >= max_file_bytes) break;
            uint64_t rem_file = max_file_bytes - file_pos;
            size_t want = (rem_file > (uint64_t)BE_SSD_IO_CHUNK) ? BE_SSD_IO_CHUNK : (size_t)rem_file;
            got = be_ssd_pread_chunk(fd, bounce4m, want, file_pos);
            if (got == 0u) break;
            file_pos += (uint64_t)got;
            cur = 0u;
        }

        if (out_phys_read) *out_phys_read = file_pos;
        if (pay_got < expected_payload_bytes) return 1;
        be_ssd_sum_128_final(&sum, out_sum_lo, out_sum_hi);
        return 0;
    }

    /* Framed ARM64 NEON bijective exponent-split decode path */
    uint8_t *io_win = bounce4m;
    uint8_t *raw_chunk = bounce4m + BE_SSD_EXPSPLIT_IO_WIN;
    const size_t pack_cap = BE_SSD_IO_CHUNK - BE_SSD_EXPSPLIT_IO_WIN - BE_SSD_EXPSPLIT_CHUNK_BYTES - BE_SSD_ALIGN;
    uint8_t *pack_buf = raw_chunk + BE_SSD_EXPSPLIT_CHUNK_BYTES;

    #define BE_SSD_EXPSPLIT_IO_PULL(DST_PTR, WANT_LEN, ON_EOF_RC) do { \
        uint8_t *_dp = (uint8_t *)(DST_PTR); \
        size_t _rem = (WANT_LEN); \
        while (_rem > 0u) { \
            if (cur == got) { \
                if (file_pos >= max_file_bytes) { \
                    if (out_phys_read) *out_phys_read = file_pos; \
                    return (ON_EOF_RC); \
                } \
                uint64_t _frem = max_file_bytes - file_pos; \
                size_t _fwant = (_frem > (uint64_t)BE_SSD_EXPSPLIT_IO_WIN) ? BE_SSD_EXPSPLIT_IO_WIN : (size_t)_frem; \
                got = be_ssd_pread_chunk(fd, io_win, _fwant, file_pos); \
                if (got == 0u) { \
                    if (out_phys_read) *out_phys_read = file_pos; \
                    return (ON_EOF_RC); \
                } \
                file_pos += (uint64_t)got; \
                cur = 0u; \
            } \
            size_t _avail = got - cur; \
            size_t _take = (_rem < _avail) ? _rem : _avail; \
            memcpy(_dp, io_win + cur, _take); \
            _dp += _take; \
            cur += _take; \
            _rem -= _take; \
        } \
    } while (0)

    #define BE_SSD_EXPSPLIT_SCATTER_RAW(SRC_RAW, RAW_LEN) do { \
        const uint8_t *_sr = (const uint8_t *)(SRC_RAW); \
        size_t _rl = (RAW_LEN); \
        while (_rl > 0u) { \
            while (iov_idx < n_iovs && (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u)) { \
                ++iov_idx; \
                iov_off = 0u; \
            } \
            if (iov_idx >= n_iovs) { \
                if (out_phys_read) *out_phys_read = file_pos; \
                return -2; \
            } \
            size_t _riov = iovs[iov_idx].len - iov_off; \
            size_t _rtake = (_rl < _riov) ? _rl : _riov; \
            memcpy((uint8_t *)iovs[iov_idx].ptr + iov_off, _sr, _rtake); \
            _sr += _rtake; \
            _rl -= _rtake; \
            iov_off += _rtake; \
            if (iov_off == iovs[iov_idx].len) { \
                ++iov_idx; \
                iov_off = 0u; \
            } \
        } \
    } while (0)

    while (pay_got < expected_payload_bytes) {
        be_ssd_expsplit_frame_hdr_t fhdr;
        BE_SSD_EXPSPLIT_IO_PULL(&fhdr, sizeof(fhdr), -4);
        if (fhdr.magic != BE_SSD_EXPSPLIT_FRAME_MAGIC ||
            fhdr.raw_bytes == 0u ||
            fhdr.raw_bytes > BE_SSD_EXPSPLIT_CHUNK_BYTES ||
            (uint64_t)fhdr.raw_bytes > (expected_payload_bytes - pay_got)) {
            if (out_phys_read) *out_phys_read = file_pos;
            return -4;
        }

        if (fhdr.mode == 0u) {
            if (fhdr.packed_bytes != fhdr.raw_bytes) {
                if (out_phys_read) *out_phys_read = file_pos;
                return -4;
            }
            BE_SSD_EXPSPLIT_IO_PULL(raw_chunk, (size_t)fhdr.raw_bytes, -4);
            be_ssd_sum_128_update(&sum, raw_chunk, (size_t)fhdr.raw_bytes);
            BE_SSD_EXPSPLIT_SCATTER_RAW(raw_chunk, (size_t)fhdr.raw_bytes);
            pay_got += (uint64_t)fhdr.raw_bytes;
        } else if ((fhdr.mode == 1u && cflags == BE_SSD_FLAG_EXPSPLIT_BF16) ||
                   (fhdr.mode == 2u && cflags == BE_SSD_FLAG_EXPSPLIT_F16)) {
            if ((fhdr.raw_bytes & 1u) != 0u ||
                fhdr.packed_bytes < 24u ||
                fhdr.packed_bytes > fhdr.raw_bytes ||
                (size_t)fhdr.packed_bytes > pack_cap) {
                if (out_phys_read) *out_phys_read = file_pos;
                return -4;
            }
            const uint8_t *packed_ptr = NULL;
            if ((got - cur) >= (size_t)fhdr.packed_bytes) {
                packed_ptr = io_win + cur;
                cur += (size_t)fhdr.packed_bytes;
            } else {
                BE_SSD_EXPSPLIT_IO_PULL(pack_buf, (size_t)fhdr.packed_bytes, -4);
                packed_ptr = pack_buf;
            }

            while (iov_idx < n_iovs && (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u)) {
                ++iov_idx;
                iov_off = 0u;
            }
            if (iov_idx >= n_iovs) {
                if (out_phys_read) *out_phys_read = file_pos;
                return -2;
            }

            uint8_t *direct_dst = (uint8_t *)iovs[iov_idx].ptr + iov_off;
            size_t rem_iov = iovs[iov_idx].len - iov_off;
            const size_t n_u16 = (size_t)fhdr.raw_bytes >> 1u;

            if (rem_iov >= (size_t)fhdr.raw_bytes && (((uintptr_t)direct_dst & 1u) == 0u)) {
                int uok = (fhdr.mode == 1u)
                    ? be_ssd_expsplit_unpack_bf16(packed_ptr, (size_t)fhdr.packed_bytes, (uint16_t *)direct_dst, n_u16)
                    : be_ssd_expsplit_unpack_f16(packed_ptr, (size_t)fhdr.packed_bytes, (uint16_t *)direct_dst, n_u16);
                if (!uok) {
                    if (out_phys_read) *out_phys_read = file_pos;
                    return -4;
                }
                be_ssd_sum_128_update(&sum, direct_dst, (size_t)fhdr.raw_bytes);
                iov_off += (size_t)fhdr.raw_bytes;
                if (iov_off == iovs[iov_idx].len) {
                    ++iov_idx;
                    iov_off = 0u;
                }
            } else {
                int uok = (fhdr.mode == 1u)
                    ? be_ssd_expsplit_unpack_bf16(packed_ptr, (size_t)fhdr.packed_bytes, (uint16_t *)raw_chunk, n_u16)
                    : be_ssd_expsplit_unpack_f16(packed_ptr, (size_t)fhdr.packed_bytes, (uint16_t *)raw_chunk, n_u16);
                if (!uok) {
                    if (out_phys_read) *out_phys_read = file_pos;
                    return -4;
                }
                be_ssd_sum_128_update(&sum, raw_chunk, (size_t)fhdr.raw_bytes);
                BE_SSD_EXPSPLIT_SCATTER_RAW(raw_chunk, (size_t)fhdr.raw_bytes);
            }
            pay_got += (uint64_t)fhdr.raw_bytes;
        } else {
            if (out_phys_read) *out_phys_read = file_pos;
            return -4;
        }
    }

    #undef BE_SSD_EXPSPLIT_SCATTER_RAW
    #undef BE_SSD_EXPSPLIT_IO_PULL

    if (out_phys_read) *out_phys_read = file_pos;
    be_ssd_sum_128_final(&sum, out_sum_lo, out_sum_hi);
    return 0;
}

/* Stream-write hdr + scatter-gather iovs through fixed 4 MiB aligned mmap bounce buffer via pwrite! */
static inline int be_ssd_stream_write_iov(
    be_ssd_cache_t *c, int fd, const void *hdr_ptr, size_t hdr_len,
    const be_ssd_iov_t *iovs, size_t n_iovs, uint64_t *out_aligned)
{
    uint8_t *buf = (uint8_t *)be_ssd_get_bounce(c);
    if (!buf) return -4;
    size_t filled = 0u;
    off_t file_off = 0;

    /* Helper macro to push bytes into fixed 4 MiB bounce and flush when full */
    #define BE_SSD_PUSH(SRC_PTR, SRC_LEN) do { \
        const uint8_t *_sp = (const uint8_t *)(SRC_PTR); \
        size_t _sl = (SRC_LEN); \
        while (_sl > 0u) { \
            size_t _room = BE_SSD_IO_CHUNK - filled; \
            size_t _take = (_sl < _room) ? _sl : _room; \
            memcpy(buf + filled, _sp, _take); \
            filled += _take; \
            _sp += _take; \
            _sl -= _take; \
            if (filled == BE_SSD_IO_CHUNK) { \
                size_t _w = 0u; \
                while (_w < filled) { \
                    ssize_t _n = pwrite(fd, buf + _w, filled - _w, file_off + (off_t)_w); \
                    if (_n < 0 && errno == EINTR) continue; \
                    if (_n <= 0) return -6; \
                    _w += (size_t)_n; \
                } \
                file_off += (off_t)filled; \
                filled = 0u; \
            } \
        } \
    } while (0)

    if (hdr_ptr && hdr_len > 0u) BE_SSD_PUSH(hdr_ptr, hdr_len);
    for (size_t i = 0u; i < n_iovs; ++i) {
        if (iovs[i].ptr && iovs[i].len > 0u) BE_SSD_PUSH(iovs[i].ptr, iovs[i].len);
    }
    #undef BE_SSD_PUSH

    if (filled > 0u) {
        size_t pad_end = (size_t)be_ssd_align_up((uint64_t)filled);
        if (pad_end > filled) memset(buf + filled, 0, pad_end - filled);
        size_t w = 0u;
        while (w < pad_end) {
            ssize_t n = pwrite(fd, buf + w, pad_end - w, file_off + (off_t)w);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return -6;
            w += (size_t)n;
        }
        file_off += (off_t)pad_end;
    }
    if (out_aligned) *out_aligned = (uint64_t)file_off;
    return 0;
}

/* Stream-read hdr + scatter-gather iovs through fixed 4 MiB aligned mmap bounce buffer via pread
 * while computing the streaming 128-bit checksum! */
static inline int be_ssd_stream_read_iov(
    be_ssd_cache_t *c, int fd, uint64_t aligned_bytes,
    void *out_hdr, size_t hdr_len,
    const be_ssd_iov_t *iovs, size_t n_iovs,
    uint64_t expected_payload_bytes,
    uint64_t *out_sum_lo, uint64_t *out_sum_hi)
{
    uint8_t *buf = (uint8_t *)be_ssd_get_bounce(c);
    if (!buf) return -3;
    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, expected_payload_bytes);

    size_t hdr_got = 0u;
    size_t iov_idx = 0u, iov_off = 0u;
    uint64_t pay_got = 0u;
    uint64_t file_pos = 0u;

    while (file_pos < aligned_bytes && (hdr_got < hdr_len || pay_got < expected_payload_bytes)) {
        uint64_t rem_file = aligned_bytes - file_pos;
        size_t want = (rem_file > (uint64_t)BE_SSD_IO_CHUNK) ? BE_SSD_IO_CHUNK : (size_t)rem_file;
        size_t got = 0u;
        while (got < want) {
            ssize_t n = pread(fd, buf + got, want - got, (off_t)(file_pos + got));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            got += (size_t)n;
        }
        if (got == 0u) break;
        file_pos += (uint64_t)got;

        size_t cur = 0u;
        if (hdr_got < hdr_len) {
            size_t need = hdr_len - hdr_got;
            size_t take = ((got - cur) < need) ? (got - cur) : need;
            if (out_hdr) memcpy((uint8_t *)out_hdr + hdr_got, buf + cur, take);
            hdr_got += take;
            cur += take;
        }
        while (cur < got && pay_got < expected_payload_bytes && iov_idx < n_iovs) {
            if (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u) { iov_idx++; iov_off = 0u; continue; }
            size_t rem_iov = iovs[iov_idx].len - iov_off;
            uint64_t rem_pay = expected_payload_bytes - pay_got;
            size_t avail = got - cur;
            size_t take = avail;
            if (rem_iov < take) take = rem_iov;
            if (rem_pay < (uint64_t)take) take = (size_t)rem_pay;
            memcpy((uint8_t *)iovs[iov_idx].ptr + iov_off, buf + cur, take);
            be_ssd_sum_128_update(&sum, buf + cur, take);
            cur += take;
            iov_off += take;
            pay_got += (uint64_t)take;
            if (iov_off == iovs[iov_idx].len) { iov_idx++; iov_off = 0u; }
        }
    }
    if (hdr_got < hdr_len || pay_got < expected_payload_bytes) return 1;
    be_ssd_sum_128_final(&sum, out_sum_lo, out_sum_hi);
    return 0;
}

/* Zero-Concat Scatter/Gather Direct-I/O Put with optional NEON exponent-split compression flags
 * (`BE_SSD_FLAG_NONE`, `BE_SSD_FLAG_EXPSPLIT_BF16`, or `BE_SSD_FLAG_EXPSPLIT_F16`). */
static inline int be_ssd_cache_put_iov_flags(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint32_t pinned,
    uint32_t flags)
{
    if (!c || !c->slots || !iovs || n_iovs == 0u || !be_ssd_valid_codec_flags(flags)) return -1;
    size_t payload_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) payload_bytes += iovs[i].len;
    if (payload_bytes == 0u) return -1;

    uint64_t total_raw = sizeof(be_ssd_entry_hdr_t) + payload_bytes;
    uint64_t aligned_est = be_ssd_align_up(total_raw);
    if (flags == BE_SSD_FLAG_NONE && aligned_est > c->budget_bytes) return -2;

    uint8_t *bounce = (uint8_t *)be_ssd_get_bounce(c);
    if (!bounce) return -4;

    uint32_t slot_idx = be_ssd_find_by_key(c, key_hash);
    if (slot_idx != BE_SSD_NONE) {
        be_ssd_hash_remove(c, slot_idx);
        be_ssd_unlink_lru(c, slot_idx);
        if (c->used_bytes >= c->slots[slot_idx].aligned_bytes) c->used_bytes -= c->slots[slot_idx].aligned_bytes;
        else c->used_bytes = 0;
        if (c->active_entries > 0) c->active_entries--;
        c->slots[slot_idx].active = 0;
        c->slots[slot_idx].reserved_pad = 0u;
        c->recycled_slabs++;
    }

    uint64_t pre_need = (aligned_est <= c->budget_bytes) ? aligned_est : BE_SSD_ALIGN;
    if (c->used_bytes + pre_need > c->budget_bytes) {
        uint64_t target = (c->low_watermark_bytes > pre_need) ? (c->low_watermark_bytes - pre_need) : 0ULL;
        while (c->used_bytes + pre_need > c->budget_bytes || (c->used_bytes > target && c->active_entries > 0)) {
            int keep = (slot_idx == BE_SSD_NONE);
            uint32_t evicted = be_ssd_evict_one_oldest(c, keep);
            if (evicted == BE_SSD_NONE) break;
            if (keep) slot_idx = evicted;
            if (c->used_bytes + pre_need <= c->low_watermark_bytes) break;
        }
    }

    if (slot_idx == BE_SSD_NONE) {
        if (c->free_head != BE_SSD_NONE) {
            slot_idx = c->free_head;
            c->free_head = c->slots[slot_idx].next;
        } else {
            slot_idx = be_ssd_evict_one_oldest(c, 1);
            if (slot_idx == BE_SSD_NONE) return -3;
        }
    }

    be_ssd_entry_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = BE_SSD_HDR_MAGIC;
    hdr.version = BE_SSD_HDR_VERSION;
    hdr.key_hash = key_hash;
    hdr.parent_hash = parent_hash;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    hdr.model_tag = model_tag;
    hdr.token_hash_lo = token_hash_lo;
    hdr.token_hash_hi = token_hash_hi;
    hdr.token_count = token_count;
    hdr.reserved = flags;

    char spath[576];
    be_ssd_slot_path(c, slot_idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 1, (int)c->use_direct_io);
    if (fd < 0) { be_ssd_return_slot_free(c, slot_idx); return -5; }

    uint64_t written_aligned = 0u;
    int rc = be_ssd_stream_write_single_pass_flags(
        fd, bounce, &hdr, sizeof(hdr),
        offsetof(be_ssd_entry_hdr_t, payload_sum_lo),
        offsetof(be_ssd_entry_hdr_t, payload_sum_hi),
        iovs, n_iovs, (uint64_t)payload_bytes, flags,
        &hdr.payload_sum_lo, &hdr.payload_sum_hi, &written_aligned);
    if (rc != 0) { close(fd); be_ssd_return_slot_free(c, slot_idx); return rc; }
    { int tr_rc = ftruncate(fd, (off_t)written_aligned); (void)tr_rc; }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);

    if (written_aligned > c->budget_bytes) {
        (void)unlink(spath);
        be_ssd_return_slot_free(c, slot_idx);
        return -2;
    }
    while (c->used_bytes + written_aligned > c->budget_bytes) {
        if (be_ssd_evict_one_oldest(c, 0) == BE_SSD_NONE) {
            (void)unlink(spath);
            be_ssd_return_slot_free(c, slot_idx);
            return -3;
        }
    }

    c->tick++;
    be_ssd_slot_meta_t *s = &c->slots[slot_idx];
    s->slot_id = slot_idx;
    s->key_hash = key_hash;
    s->parent_hash = parent_hash;
    s->payload_sum_lo = hdr.payload_sum_lo;
    s->payload_sum_hi = hdr.payload_sum_hi;
    s->model_tag = model_tag;
    s->token_hash_lo = token_hash_lo;
    s->token_hash_hi = token_hash_hi;
    s->payload_bytes = (uint64_t)payload_bytes;
    s->aligned_bytes = written_aligned;
    s->last_tick = c->tick;
    s->pinned = pinned ? 1u : 0u;
    s->active = 1u;
    s->token_count = token_count;
    s->reserved_pad = flags;
    be_ssd_hash_insert(c, slot_idx);
    be_ssd_push_head(c, slot_idx);
    c->used_bytes += written_aligned;
    c->active_entries++;
    be_ssd_save_manifest(c);
    return 0;
}

/* Zero-Concat Scatter/Gather Direct-I/O Put (streams straight from GPU StorageModeShared via 4 MiB mmap bounce!) */
static inline int be_ssd_cache_put_iov(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint32_t pinned)
{
    return be_ssd_cache_put_iov_flags(
        c, key_hash, parent_hash, token_count, model_tag,
        token_hash_lo, token_hash_hi, iovs, n_iovs, pinned, BE_SSD_FLAG_NONE);
}

/* Zero-Concat Scatter/Gather Direct-I/O Get (auto-detects uncompressed vs NEON exponent-split slabs!) */
static inline int be_ssd_cache_get_iov(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t expected_model_tag,
    uint64_t expected_token_hash_lo,
    uint64_t expected_token_hash_hi,
    uint32_t expected_token_count,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    size_t *out_bytes,
    uint32_t *out_token_count)
{
    if (!c || !c->slots || !iovs || n_iovs == 0u) return -1;
    uint32_t idx = be_ssd_find_by_key(c, key_hash);
    if (idx == BE_SSD_NONE) { c->misses++; return 1; }

    be_ssd_slot_meta_t *s = &c->slots[idx];
    if (expected_model_tag != 0ULL && s->model_tag != expected_model_tag) {
        c->checksum_rejects++; c->misses++; return -4;
    }
    if ((expected_token_hash_lo != 0ULL || expected_token_hash_hi != 0ULL) &&
        (s->token_hash_lo != expected_token_hash_lo || s->token_hash_hi != expected_token_hash_hi)) {
        c->checksum_rejects++; c->misses++; return -4;
    }
    if (expected_token_count != 0u && s->token_count != expected_token_count) {
        c->checksum_rejects++; c->misses++; return -4;
    }
    if (!be_ssd_valid_codec_flags(s->reserved_pad)) {
        c->checksum_rejects++; c->misses++; return -4;
    }
    size_t cap_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) cap_bytes += iovs[i].len;
    const uint64_t min_aligned = (s->reserved_pad == BE_SSD_FLAG_NONE)
        ? (sizeof(be_ssd_entry_hdr_t) + s->payload_bytes)
        : (uint64_t)BE_SSD_ALIGN;
    if (s->payload_bytes > cap_bytes || s->aligned_bytes < min_aligned) {
        c->misses++; return -2;
    }

    uint8_t *bounce = (uint8_t *)be_ssd_get_bounce(c);
    if (!bounce) { c->misses++; return -3; }

    char spath[576];
    be_ssd_slot_path(c, idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 0, (int)c->use_direct_io);
    if (fd < 0) { c->misses++; return 1; }

    be_ssd_entry_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    uint32_t cflags = BE_SSD_FLAG_NONE;
    uint64_t chk1 = 0u, chk2 = 0u, phys = 0u;
    int rc = be_ssd_stream_read_single_pass_auto(
        fd, bounce, s->aligned_bytes, &hdr, sizeof(hdr),
        offsetof(be_ssd_entry_hdr_t, reserved), sizeof(hdr.reserved),
        iovs, n_iovs, s->payload_bytes, &cflags, &chk1, &chk2, &phys);
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rc == -4) { c->checksum_rejects++; c->misses++; return -4; }
    if (rc != 0) { c->misses++; return rc; }

    if (hdr.magic != BE_SSD_HDR_MAGIC || hdr.version != BE_SSD_HDR_VERSION ||
        hdr.key_hash != key_hash || hdr.payload_bytes != s->payload_bytes ||
        hdr.reserved != s->reserved_pad ||
        (expected_model_tag != 0ULL && hdr.model_tag != expected_model_tag) ||
        ((expected_token_hash_lo != 0ULL || expected_token_hash_hi != 0ULL) &&
         (hdr.token_hash_lo != expected_token_hash_lo || hdr.token_hash_hi != expected_token_hash_hi)) ||
        (expected_token_count != 0u && hdr.token_count != expected_token_count) ||
        chk1 != hdr.payload_sum_lo || chk1 != s->payload_sum_lo ||
        chk2 != hdr.payload_sum_hi || chk2 != s->payload_sum_hi) {
        c->checksum_rejects++;
        c->misses++;
        return -4;
    }

    if (out_bytes) *out_bytes = (size_t)hdr.payload_bytes;
    if (out_token_count) *out_token_count = hdr.token_count;
    be_ssd_touch_slot(c, idx);
    c->hits++;
    return 0;
}

/* Does this block file have a header of this version and all of its payload? Reads headers only, not the payload. */
static inline int be_ssd_block_is_complete(FILE *f, uint64_t payload_bytes) {
    be_ssd_blk_hdr_t bh;
    if (fread(&bh, sizeof(bh), 1, f) != 1 || bh.magic != BE_SSD_BLK_MAGIC || bh.version != BE_SSD_BLK_VERSION ||
        bh.payload_bytes != payload_bytes || bh.reserved > UINT32_MAX || !be_ssd_valid_codec_flags((uint32_t)bh.reserved)) {
        return 0;
    }
    uint64_t end = sizeof(bh);
    if (bh.reserved == BE_SSD_FLAG_NONE) {
        end += payload_bytes;
    } else { /* compressed: the length of each frame is in its own header */
        for (uint64_t raw = 0u; raw < payload_bytes;) {
            be_ssd_expsplit_frame_hdr_t fh;
            if (fseek(f, (long)end, SEEK_SET) != 0 || fread(&fh, sizeof(fh), 1, f) != 1 ||
                fh.magic != BE_SSD_EXPSPLIT_FRAME_MAGIC || fh.raw_bytes == 0u) {
                return 0;
            }
            raw += fh.raw_bytes;
            end += sizeof(fh) + (uint64_t)fh.packed_bytes;
        }
    }
    return fseek(f, 0, SEEK_END) == 0 && (uint64_t)ftell(f) >= end;
}

/* MFlashKV Content-Addressed Immutable 4K-Token Block Delta Put with optional NEON exponent-split flags. */
static inline int be_ssd_block_put_iov_flags(
    be_ssd_cache_t *c, uint64_t block_hash, uint64_t model_tag,
    const be_ssd_iov_t *iovs, size_t n_iovs, uint32_t flags)
{
    if (!c || !iovs || n_iovs == 0u || !be_ssd_valid_codec_flags(flags)) return -1;
    char bpath[592];
    be_ssd_block_path(c, block_hash, bpath, sizeof(bpath));
    size_t payload_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) payload_bytes += iovs[i].len;
    if (payload_bytes == 0u) return -1;
    /* Content-addressed deduplication: a complete block of this version is already on the SSD. One that was cut short is replaced. */
    FILE *old = fopen(bpath, "rb");
    if (old) {
        const int same = be_ssd_block_is_complete(old, (uint64_t)payload_bytes);
        fclose(old);
        if (same) return 0;
    }
    uint8_t *bounce = (uint8_t *)be_ssd_get_bounce(c);
    if (!bounce) return -4;

    be_ssd_blk_hdr_t bh;
    memset(&bh, 0, sizeof(bh));
    bh.magic = BE_SSD_BLK_MAGIC;
    bh.version = BE_SSD_BLK_VERSION;
    bh.block_hash = block_hash;
    bh.model_tag = model_tag;
    bh.payload_bytes = (uint64_t)payload_bytes;
    bh.reserved = (uint64_t)flags;

    char tpath[608];
    snprintf(tpath, sizeof(tpath), "%s.tmp", bpath);
    int fd = be_ssd_open_direct(tpath, 1, (int)c->use_direct_io);
    if (fd < 0) return -5;
    uint64_t written_aligned = 0u;
    int rc = be_ssd_stream_write_single_pass_flags(
        fd, bounce, &bh, sizeof(bh),
        offsetof(be_ssd_blk_hdr_t, payload_sum_lo),
        offsetof(be_ssd_blk_hdr_t, payload_sum_hi),
        iovs, n_iovs, (uint64_t)payload_bytes, flags,
        &bh.payload_sum_lo, &bh.payload_sum_hi, &written_aligned);
    if (rc == 0) { int tr_rc = ftruncate(fd, (off_t)written_aligned); (void)tr_rc; }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rc != 0) { (void)unlink(tpath); return rc; }
    if (rename(tpath, bpath) != 0) { (void)unlink(tpath); return -6; }
    c->block_writes++;
    return 0;
}

/* MFlashKV Content-Addressed Immutable 4K-Token Block Delta Put (writes ONCE per unique 4K block, 0 concat!) */
static inline int be_ssd_block_put_iov(
    be_ssd_cache_t *c, uint64_t block_hash, uint64_t model_tag,
    const be_ssd_iov_t *iovs, size_t n_iovs)
{
    return be_ssd_block_put_iov_flags(c, block_hash, model_tag, iovs, n_iovs, BE_SSD_FLAG_NONE);
}

/* MFlashKV Content-Addressed 4K-Token Block Delta Direct-pread Get (auto-detects uncompressed vs NEON exponent-split!) */
static inline int be_ssd_block_get_iov(
    be_ssd_cache_t *c, uint64_t block_hash, uint64_t expected_model_tag,
    const be_ssd_iov_t *iovs, size_t n_iovs)
{
    if (!c || !iovs || n_iovs == 0u) return -1;
    size_t want_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) want_bytes += iovs[i].len;
    if (want_bytes == 0u) return -1;
    uint8_t *bounce = (uint8_t *)be_ssd_get_bounce(c);
    if (!bounce) return -3;

    char bpath[592];
    be_ssd_block_path(c, block_hash, bpath, sizeof(bpath));
    int fd = be_ssd_open_direct(bpath, 0, (int)c->use_direct_io);
    if (fd < 0) return 1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(be_ssd_blk_hdr_t)) {
        close(fd);
        return 1;
    }
    be_ssd_blk_hdr_t bh;
    memset(&bh, 0, sizeof(bh));
    uint32_t cflags = BE_SSD_FLAG_NONE;
    uint64_t chk1 = 0u, chk2 = 0u, phys = 0u;
    int rc = be_ssd_stream_read_single_pass_auto(
        fd, bounce, (uint64_t)st.st_size, &bh, sizeof(bh),
        offsetof(be_ssd_blk_hdr_t, reserved), sizeof(bh.reserved),
        iovs, n_iovs, (uint64_t)want_bytes, &cflags, &chk1, &chk2, &phys);
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rc == -4) { c->checksum_rejects++; return -4; }
    if (rc != 0) return rc;
    if (bh.magic != BE_SSD_BLK_MAGIC || bh.version != BE_SSD_BLK_VERSION ||
        bh.block_hash != block_hash ||
        (expected_model_tag != 0ULL && bh.model_tag != expected_model_tag) ||
        bh.payload_bytes != (uint64_t)want_bytes ||
        chk1 != bh.payload_sum_lo || chk2 != bh.payload_sum_hi) {
        c->checksum_rejects++;
        return -4;
    }
    c->block_hits++;
    return 0;
}

static inline int be_ssd_cache_put_tagged_flags(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const void *payload,
    size_t payload_bytes,
    uint32_t pinned,
    uint32_t flags)
{
    be_ssd_iov_t iov = { (void *)payload, payload_bytes };
    return be_ssd_cache_put_iov_flags(
        c, key_hash, parent_hash, token_count, model_tag, token_hash_lo, token_hash_hi,
        &iov, 1u, pinned, flags);
}

static inline int be_ssd_cache_put_tagged(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const void *payload,
    size_t payload_bytes,
    uint32_t pinned)
{
    be_ssd_iov_t iov = { (void *)payload, payload_bytes };
    return be_ssd_cache_put_iov(
        c, key_hash, parent_hash, token_count, model_tag, token_hash_lo, token_hash_hi, &iov, 1u, pinned);
}

static inline int be_ssd_cache_put(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    const void *payload,
    size_t payload_bytes,
    uint32_t pinned)
{
    return be_ssd_cache_put_tagged(
        c, key_hash, parent_hash, token_count, 0ULL, 0ULL, 0ULL, payload, payload_bytes, pinned);
}

static inline int be_ssd_cache_get_tagged(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t expected_model_tag,
    uint64_t expected_token_hash_lo,
    uint64_t expected_token_hash_hi,
    uint32_t expected_token_count,
    void *out_payload,
    size_t max_payload_bytes,
    size_t *out_bytes,
    uint32_t *out_token_count)
{
    be_ssd_iov_t iov = { out_payload, max_payload_bytes };
    return be_ssd_cache_get_iov(
        c, key_hash, expected_model_tag, expected_token_hash_lo, expected_token_hash_hi,
        expected_token_count, &iov, 1u, out_bytes, out_token_count);
}

static inline int be_ssd_cache_get(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    void *out_payload,
    size_t max_payload_bytes,
    size_t *out_bytes,
    uint32_t *out_token_count)
{
    return be_ssd_cache_get_tagged(
        c, key_hash, 0ULL, 0ULL, 0ULL, 0u, out_payload, max_payload_bytes, out_bytes, out_token_count);
}

static inline void be_ssd_cache_get_stats_nodrain(const be_ssd_cache_t *c, be_ssd_cache_stats_t *st) {
    if (!c || !st) return;
    st->budget_bytes = c->budget_bytes;
    st->low_watermark_bytes = c->low_watermark_bytes;
    st->used_bytes = c->used_bytes;
    st->active_entries = c->active_entries;
    st->total_slots = c->max_slots;
    st->hits = c->hits;
    st->misses = c->misses;
    st->evictions = c->evictions;
    st->recycled_slabs = c->recycled_slabs;
    st->checksum_rejects = c->checksum_rejects;
    st->block_hits = c->block_hits;
    st->block_writes = c->block_writes;
}

static inline void be_ssd_cache_get_stats(const be_ssd_cache_t *c, be_ssd_cache_stats_t *st) {
    if (!c || !st) return;
    if (c->pre_read_drain) c->pre_read_drain(c->pre_read_ctx);
    be_ssd_cache_get_stats_nodrain(c, st);
}

#ifdef __cplusplus
}
#endif
