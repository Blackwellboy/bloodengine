/*
 * be_expert_offload.h — Universal 15-Codec SSD MoE Expert Offload & L+1/L+2 Lookahead Engine
 *                       for Apple Silicon UMA & Linux.
 *
 * Design highlights:
 *   1. Universal 15+ quant codec descriptors (AFFINE, JANGH, JANGT, JANGHT, JANGTQ, EXL3 with
 *      uniform bias-free Individual -> Stacked promotion, GGUF Q4K/Q6K/Q8/IQ/NVFP4 with fused
 *      [E, 2N, K] ffn_gate_up_exps split-read support, NVFP4, MXFP4, MXFP8, FP8, NF4, BONSAI).
 *   2. Exact 0..=100% partial offload slot planner (`be_expert_plan_slots`) enforcing Apple
 *      Silicon UMA `ram_bytes = 0` (zero duplicate CPU RAM tier) + proportional headroom capping
 *      (`cap_gpu_slots_for_headroom`) below macOS memory-compressor cliff, never below `top_k`.
 *   3. Symlink-resolved bundle residency sizing (`be_sum_bundle_safetensors_bytes`) using `stat()`
 *      on symlink targets (never `lstat()`), preventing ENOTDIR -> 0 B bugs on external mounts.
 *   4. Critical-path NVMe I/O pool (`BeExpertIoPool`, 4..16 workers) pinned to
 *      `QOS_CLASS_USER_INITIATED` on macOS (never `QOS_CLASS_UTILITY`), shared FD cache with
 *      `F_NOCACHE=1` + `F_RDAHEAD=0`, soft `RLIMIT_NOFILE` elevation (`be_raise_nofile_limit`),
 *      offset-sorted `<= 16 KiB` coalesced `PrefetchBlobJob` parallel `pread` with EINTR/short-read
 *      loops, zero-copy direct-to-slot fast path, and exact `read_amp` telemetry.
 *   5. Double-buffered `BePrefillAheadRing` overlapping Layer L+1 NVMe reads with Layer L compute
 *      (reusable for SpecDec verify overflow).
 *   6. L+1/L+2 eager-router lookahead (`Standard`, `Gemma4`, `Lfm`, `DeepSeek`, `Ergo`, and online
 *      cross-layer `MarkovTransitionTable` fallback) registered at model build (fires from token 0),
 *      O(1) dense `layer * max_E + expert` slot table, 4-row 4-bit Count-Min Sketch `W-TinyLFU`
 *      with periodic halving, `GDSF` eviction, and `in_flight` bitset dedup.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_EXPERT_OFFLOAD_H
#define BLOODENGINE_EXPERT_OFFLOAD_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Universal 15-Codec Expert Descriptors & Layouts (C11-clean)
 * ============================================================================ */

#define BE_EXPERT_MAX_COMPONENTS     6u
#define BE_EXPERT_DEFAULT_COALESCE_B 16384u
#define BE_EXPERT_MAX_BLOB_BYTES     (4u * 1024u * 1024u)
#define BE_EXPERT_GIB                (1024ULL * 1024ULL * 1024ULL)

typedef enum BeExpertCodecKind {
    BE_EXPERT_CODEC_AFFINE     = 0,
    BE_EXPERT_CODEC_JANGH      = 1,
    BE_EXPERT_CODEC_JANGT      = 2,
    BE_EXPERT_CODEC_JANGHT     = 3,
    BE_EXPERT_CODEC_JANGTQ     = 4,
    BE_EXPERT_CODEC_EXL3       = 5,
    BE_EXPERT_CODEC_GGUF_Q4K   = 6,
    BE_EXPERT_CODEC_GGUF_Q6K   = 7,
    BE_EXPERT_CODEC_GGUF_Q8    = 8,
    BE_EXPERT_CODEC_GGUF_IQ    = 9,
    BE_EXPERT_CODEC_GGUF_NVFP4 = 10,
    BE_EXPERT_CODEC_NVFP4      = 11,
    BE_EXPERT_CODEC_MXFP4      = 12,
    BE_EXPERT_CODEC_MXFP8      = 13,
    BE_EXPERT_CODEC_FP8        = 14,
    BE_EXPERT_CODEC_NF4        = 15,
    BE_EXPERT_CODEC_BONSAI     = 16,
    BE_EXPERT_CODEC_COUNT      = 17
} BeExpertCodecKind;

typedef enum BeExpertLayoutKind {
    BE_EXPERT_LAYOUT_STACKED       = 0, /* [E, ...] contiguous strided tensor */
    BE_EXPERT_LAYOUT_INDIVIDUAL    = 1, /* per-expert separate tensor spans   */
    BE_EXPERT_LAYOUT_FUSED_GATE_UP = 2  /* [E, 2N, K] fused ffn_gate_up_exps  */
} BeExpertLayoutKind;

typedef enum BeLookaheadKind {
    BE_LOOKAHEAD_STANDARD        = 0,
    BE_LOOKAHEAD_GEMMA4          = 1,
    BE_LOOKAHEAD_LFM             = 2,
    BE_LOOKAHEAD_DEEPSEEK        = 3,
    BE_LOOKAHEAD_ERGO            = 4,
    BE_LOOKAHEAD_MARKOV_FALLBACK = 5
} BeLookaheadKind;

typedef struct BeExpertCodecInfo {
    BeExpertCodecKind kind;
    const char* name;
    uint8_t default_components;
    uint8_t is_gguf;
    uint8_t supports_fused_gate_up;
    uint8_t supports_stacked_promotion;
    uint16_t default_group_size;
} BeExpertCodecInfo;

static inline const BeExpertCodecInfo* be_expert_codec_info(BeExpertCodecKind kind) {
    static const BeExpertCodecInfo kTable[BE_EXPERT_CODEC_COUNT] = {
        { BE_EXPERT_CODEC_AFFINE,     "AFFINE",     3u, 0u, 1u, 1u,  64u },
        { BE_EXPERT_CODEC_JANGH,      "JANGH",      4u, 0u, 1u, 1u,  64u },
        { BE_EXPERT_CODEC_JANGT,      "JANGT",      3u, 0u, 0u, 1u,  64u },
        { BE_EXPERT_CODEC_JANGHT,     "JANGHT",     4u, 0u, 0u, 1u,  64u },
        { BE_EXPERT_CODEC_JANGTQ,     "JANGTQ",     3u, 0u, 0u, 1u, 128u },
        { BE_EXPERT_CODEC_EXL3,       "EXL3",       3u, 0u, 0u, 1u,  16u },
        { BE_EXPERT_CODEC_GGUF_Q4K,   "GGUF_Q4K",   1u, 1u, 1u, 0u, 256u },
        { BE_EXPERT_CODEC_GGUF_Q6K,   "GGUF_Q6K",   1u, 1u, 1u, 0u, 256u },
        { BE_EXPERT_CODEC_GGUF_Q8,    "GGUF_Q8",    1u, 1u, 1u, 0u,  32u },
        { BE_EXPERT_CODEC_GGUF_IQ,    "GGUF_IQ",    1u, 1u, 1u, 0u, 256u },
        { BE_EXPERT_CODEC_GGUF_NVFP4, "GGUF_NVFP4", 1u, 1u, 1u, 0u,  16u },
        { BE_EXPERT_CODEC_NVFP4,      "NVFP4",      3u, 0u, 1u, 1u,  16u },
        { BE_EXPERT_CODEC_MXFP4,      "MXFP4",      2u, 0u, 1u, 1u,  32u },
        { BE_EXPERT_CODEC_MXFP8,      "MXFP8",      2u, 0u, 1u, 1u,  32u },
        { BE_EXPERT_CODEC_FP8,        "FP8",        2u, 0u, 1u, 1u, 128u },
        { BE_EXPERT_CODEC_NF4,        "NF4",        2u, 0u, 1u, 1u,  64u },
        { BE_EXPERT_CODEC_BONSAI,     "BONSAI",     2u, 0u, 1u, 1u, 128u }
    };
    if ((uint32_t)kind >= (uint32_t)BE_EXPERT_CODEC_COUNT) return &kTable[0];
    return &kTable[(uint32_t)kind];
}

static inline const char* be_expert_codec_name(BeExpertCodecKind kind) {
    return be_expert_codec_info(kind)->name;
}

typedef struct BeExpertIndivSpan {
    uint32_t shard_id;
    uint32_t bits_per_weight;
    uint64_t file_offset;
    uint64_t byte_len;
    uint32_t rows;
    uint32_t cols;
    uint8_t  has_bias;
    uint8_t  reserved[3];
} BeExpertIndivSpan;

typedef struct BeExpertComponentDesc {
    BeExpertLayoutKind layout;
    uint32_t shard_id;          /* Used for STACKED and FUSED_GATE_UP */
    uint64_t base_offset;       /* Byte offset of expert 0 in shard   */
    uint64_t bytes_per_expert;  /* Payload bytes per expert           */
    uint64_t stride_per_expert; /* Byte stride between expert e and e+1 (>= bytes_per_expert) */
    uint64_t split_half_bytes;  /* For FUSED_GATE_UP [E, 2N, K]: bytes per half ([N, K]) */
    uint64_t dst_slot_offset;   /* Offset inside unified GPU expert slot */
    uint64_t dst_up_offset;     /* Optional separate destination offset for split up-half */
    uint8_t  split_fused_read;  /* 1 = emit split gate & up read jobs from fused tensor */
    uint8_t  has_bias;
    uint16_t bits_per_weight;
    uint32_t num_experts;
    const BeExpertIndivSpan* indiv_spans; /* Non-null when layout == INDIVIDUAL */
} BeExpertComponentDesc;

typedef struct BeExpertDescriptor {
    BeExpertCodecKind codec;
    uint32_t layer_id;
    uint32_t num_experts;
    uint32_t num_components;
    uint64_t total_bytes_per_expert;
    BeExpertComponentDesc components[BE_EXPERT_MAX_COMPONENTS];
} BeExpertDescriptor;

typedef struct BeExpertReadJob {
    int      fd;
    uint32_t shard_id;
    uint64_t file_offset;
    uint64_t byte_len;
    uint8_t* dst_ptr;
} BeExpertReadJob;

typedef struct BePrefetchBlobJob {
    int      fd;
    uint32_t shard_id;
    uint64_t file_offset;
    uint64_t byte_len;
    uint32_t first_job_idx;
    uint32_t job_count;
    uint8_t  direct_to_dst; /* 1 = zero-copy pread directly into jobs[first_job_idx].dst_ptr */
    uint8_t  reserved[7];
} BePrefetchBlobJob;

typedef struct BeExpertIoStats {
    uint64_t logical_bytes;
    uint64_t bytes_read;
    uint64_t syscalls;
    uint64_t coalesced_blobs;
    uint64_t direct_blobs;
    double   read_amp;
} BeExpertIoStats;

/*
 * EXL3 uniform bias-free Individual -> Stacked promotion validation.
 * Returns 1 if all `num_experts` individual EXL3 spans share uniform shape, byte length,
 * bit-width, and have `has_bias == 0`. Sets `*out_disk_contiguous = 1` if all experts also
 * reside sequentially in a single shard with uniform `stride_per_expert`.
 */
static inline int be_exl3_can_promote_to_stacked(
    const BeExpertIndivSpan* spans,
    uint32_t num_experts,
    int* out_disk_contiguous,
    uint64_t* out_disk_stride
) {
    if (out_disk_contiguous) *out_disk_contiguous = 0;
    if (out_disk_stride) *out_disk_stride = 0ULL;
    if (!spans || num_experts == 0u) return 0;

    const BeExpertIndivSpan* s0 = &spans[0];
    if (s0->has_bias != 0u || s0->byte_len == 0u) return 0;

    int contiguous = 1;
    uint64_t stride = s0->byte_len;
    for (uint32_t e = 1u; e < num_experts; ++e) {
        const BeExpertIndivSpan* se = &spans[e];
        if (se->has_bias != 0u ||
            se->byte_len != s0->byte_len ||
            se->bits_per_weight != s0->bits_per_weight ||
            se->rows != s0->rows ||
            se->cols != s0->cols) {
            return 0;
        }
        if (se->shard_id != s0->shard_id || se->file_offset < spans[e - 1u].file_offset) {
            contiguous = 0;
        } else {
            uint64_t diff = se->file_offset - spans[e - 1u].file_offset;
            if (e == 1u) {
                if (diff < s0->byte_len) contiguous = 0;
                else stride = diff;
            } else if (diff != stride) {
                contiguous = 0;
            }
        }
    }
    if (out_disk_contiguous) *out_disk_contiguous = contiguous;
    if (out_disk_stride) *out_disk_stride = contiguous ? stride : s0->byte_len;
    return 1;
}

/*
 * Promote uniform bias-free Individual EXL3 component into Stacked descriptor.
 * - If disk-contiguous in one shard: promotes on-disk layout directly to BE_EXPERT_LAYOUT_STACKED
 *   with exact `base_offset` and `stride_per_expert` (zero copies).
 * - If scattered across shards/offsets: validates uniform stacked slot stride (`dst_slot_offset`,
 *   `bytes_per_expert`, `stride_per_expert`) so GPU pool slots use uniform stacked indexing while
 *   keeping per-expert source offsets intact (`*out_disk_promoted = 0`).
 * Returns 1 if eligible for stacked promotion, 0 if ineligible (e.g. non-uniform or biased).
 */
static inline int be_exl3_promote_individual_to_stacked(
    BeExpertComponentDesc* comp,
    uint64_t dst_slot_offset,
    int* out_disk_promoted
) {
    if (out_disk_promoted) *out_disk_promoted = 0;
    if (!comp || comp->layout != BE_EXPERT_LAYOUT_INDIVIDUAL || !comp->indiv_spans || comp->num_experts == 0u) {
        return 0;
    }
    int disk_contig = 0;
    uint64_t disk_stride = 0ULL;
    if (!be_exl3_can_promote_to_stacked(comp->indiv_spans, comp->num_experts, &disk_contig, &disk_stride)) {
        return 0;
    }
    comp->bytes_per_expert = comp->indiv_spans[0].byte_len;
    comp->bits_per_weight  = (uint16_t)comp->indiv_spans[0].bits_per_weight;
    comp->has_bias         = 0u;
    comp->dst_slot_offset  = dst_slot_offset;
    if (disk_contig) {
        comp->layout            = BE_EXPERT_LAYOUT_STACKED;
        comp->shard_id          = comp->indiv_spans[0].shard_id;
        comp->base_offset       = comp->indiv_spans[0].file_offset;
        comp->stride_per_expert = disk_stride;
        comp->indiv_spans       = NULL;
        if (out_disk_promoted) *out_disk_promoted = 1;
    } else {
        comp->stride_per_expert = comp->bytes_per_expert;
        if (out_disk_promoted) *out_disk_promoted = 0;
    }
    return 1;
}

/*
 * Emit split-read jobs for a GGUF fused [E, 2N, K] `ffn_gate_up_exps` tensor (or single fused
 * read when `dst_up == NULL` or `dst_up == dst_gate + half_bytes`).
 * Returns number of jobs emitted (1 or 2), or 0 on invalid arguments.
 */
static inline uint32_t be_expert_build_fused_gate_up_spans(
    int fd,
    uint32_t shard_id,
    uint64_t base_offset,
    uint64_t stride_per_expert,
    uint64_t half_bytes,
    uint32_t expert_id,
    uint8_t* dst_gate,
    uint8_t* dst_up,
    BeExpertReadJob* out_jobs,
    uint32_t max_jobs
) {
    if (!out_jobs || !dst_gate || half_bytes == 0u || max_jobs == 0u) return 0u;
    const uint64_t eff_stride = (stride_per_expert >= 2ULL * half_bytes) ? stride_per_expert : (2ULL * half_bytes);
    const uint64_t e_base = base_offset + (uint64_t)expert_id * eff_stride;

    if (!dst_up || dst_up == dst_gate + half_bytes) {
        out_jobs[0].fd          = fd;
        out_jobs[0].shard_id    = shard_id;
        out_jobs[0].file_offset = e_base;
        out_jobs[0].byte_len    = 2ULL * half_bytes;
        out_jobs[0].dst_ptr     = dst_gate;
        return 1u;
    }
    if (max_jobs < 2u) return 0u;
    out_jobs[0].fd          = fd;
    out_jobs[0].shard_id    = shard_id;
    out_jobs[0].file_offset = e_base;
    out_jobs[0].byte_len    = half_bytes;
    out_jobs[0].dst_ptr     = dst_gate;

    out_jobs[1].fd          = fd;
    out_jobs[1].shard_id    = shard_id;
    out_jobs[1].file_offset = e_base + half_bytes;
    out_jobs[1].byte_len    = half_bytes;
    out_jobs[1].dst_ptr     = dst_up;
    return 2u;
}

/*
 * Resolve all read jobs required to load `expert_id` from a `BeExpertDescriptor` into `dst_slot_base`.
 * `shard_fds[shard_id]` supplies open file descriptors.
 */
static inline uint32_t be_expert_resolve_read_jobs(
    const BeExpertDescriptor* desc,
    uint32_t expert_id,
    const int* shard_fds,
    uint32_t num_shard_fds,
    uint8_t* dst_slot_base,
    BeExpertReadJob* out_jobs,
    uint32_t max_jobs
) {
    if (!desc || !shard_fds || !dst_slot_base || !out_jobs || expert_id >= desc->num_experts) return 0u;
    uint32_t n = 0u;
    for (uint32_t c = 0u; c < desc->num_components && c < BE_EXPERT_MAX_COMPONENTS; ++c) {
        const BeExpertComponentDesc* comp = &desc->components[c];
        if (comp->layout == BE_EXPERT_LAYOUT_INDIVIDUAL) {
            if (!comp->indiv_spans || expert_id >= comp->num_experts) continue;
            const BeExpertIndivSpan* sp = &comp->indiv_spans[expert_id];
            if (sp->shard_id >= num_shard_fds || sp->byte_len == 0u || n >= max_jobs) continue;
            out_jobs[n].fd          = shard_fds[sp->shard_id];
            out_jobs[n].shard_id    = sp->shard_id;
            out_jobs[n].file_offset = sp->file_offset;
            out_jobs[n].byte_len    = sp->byte_len;
            out_jobs[n].dst_ptr     = dst_slot_base + comp->dst_slot_offset;
            ++n;
        } else if (comp->layout == BE_EXPERT_LAYOUT_FUSED_GATE_UP && comp->split_fused_read) {
            if (comp->shard_id >= num_shard_fds) continue;
            const uint64_t half_b = (comp->split_half_bytes > 0u) ? comp->split_half_bytes : (comp->bytes_per_expert / 2ULL);
            uint8_t* dst_g = dst_slot_base + comp->dst_slot_offset;
            uint8_t* dst_u = (comp->dst_up_offset > 0u) ? (dst_slot_base + comp->dst_up_offset) : (dst_g + half_b);
            n += be_expert_build_fused_gate_up_spans(
                shard_fds[comp->shard_id], comp->shard_id, comp->base_offset,
                comp->stride_per_expert, half_b, expert_id, dst_g, dst_u,
                out_jobs + n, max_jobs - n);
        } else {
            if (comp->shard_id >= num_shard_fds || comp->bytes_per_expert == 0u || n >= max_jobs) continue;
            const uint64_t stride = (comp->stride_per_expert >= comp->bytes_per_expert)
                ? comp->stride_per_expert : comp->bytes_per_expert;
            out_jobs[n].fd          = shard_fds[comp->shard_id];
            out_jobs[n].shard_id    = comp->shard_id;
            out_jobs[n].file_offset = comp->base_offset + (uint64_t)expert_id * stride;
            out_jobs[n].byte_len    = comp->bytes_per_expert;
            out_jobs[n].dst_ptr     = dst_slot_base + comp->dst_slot_offset;
            ++n;
        }
    }
    return n;
}

/* ============================================================================
 * 2. Exact 0..=100% Partial Offload Planner & Apple Silicon UMA Headroom Cap
 * ============================================================================ */

typedef struct BeExpertSlotPlan {
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t offload_pct;
    uint32_t gpu_slots;      /* Resident hot slots in GPU/UMA pool */
    uint32_t ram_slots;      /* ALWAYS 0 on Apple Silicon UMA!     */
    uint32_t ssd_offloaded;  /* num_experts - gpu_slots            */
    uint64_t gpu_bytes;
    uint64_t ram_bytes;      /* ALWAYS 0 on Apple Silicon UMA!     */
    uint64_t ssd_bytes;
} BeExpertSlotPlan;

static inline uint32_t be_platform_is_uma(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    return 1u;
#else
    return 0u;
#endif
}

static inline uint64_t be_platform_total_ram_bytes(void) {
#ifdef __APPLE__
    uint64_t mem = 0ULL;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 && mem > 0ULL) {
        return mem;
    }
    return 0ULL;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long ps    = sysconf(_SC_PAGESIZE);
    if (pages > 0 && ps > 0) return (uint64_t)pages * (uint64_t)ps;
    return 0ULL;
#endif
}

/*
 * Exact 0..=100% Partial Offload Slot Planner:
 *  - offload_pct == 0   => 100% resident (gpu_slots = E)
 *  - offload_pct == 100 => max(top_k, 1) hot slots/layer (clamped to E)
 *  - offload_pct 1..99  => round(E * (100 - P) / 100) clamped to [max(top_k, 1), E]
 *  - Apple Silicon UMA (`is_uma != 0`): ram_slots = 0, ram_bytes = 0 ALWAYS!
 */
static inline BeExpertSlotPlan be_expert_plan_slots(
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t offload_pct,
    uint32_t is_uma,
    uint64_t bytes_per_expert,
    uint64_t discrete_ram_budget_bytes
) {
    BeExpertSlotPlan p;
    memset(&p, 0, sizeof(p));
    if (offload_pct > 100u) offload_pct = 100u;
    p.num_experts = num_experts;
    p.top_k       = top_k;
    p.offload_pct = offload_pct;
    if (num_experts == 0u) return p;

    uint32_t min_hot = (top_k > 0u) ? top_k : 1u;
    if (min_hot > num_experts) min_hot = num_experts;

    uint32_t gpu_slots = num_experts;
    if (offload_pct == 0u) {
        gpu_slots = num_experts;
    } else if (offload_pct >= 100u) {
        gpu_slots = min_hot;
    } else {
        uint64_t numer = (uint64_t)num_experts * (uint64_t)(100u - offload_pct);
        uint32_t rounded = (uint32_t)((numer + 50ULL) / 100ULL);
        if (rounded < min_hot) rounded = min_hot;
        if (rounded > num_experts) rounded = num_experts;
        gpu_slots = rounded;
    }

    p.gpu_slots     = gpu_slots;
    p.ssd_offloaded = (num_experts > gpu_slots) ? (num_experts - gpu_slots) : 0u;
    p.gpu_bytes     = (uint64_t)gpu_slots * bytes_per_expert;
    p.ssd_bytes     = (uint64_t)p.ssd_offloaded * bytes_per_expert;

    /* Apple Silicon UMA Rule: NEVER allocate a redundant CPU RAM tier (ram_bytes = 0). */
    if (is_uma != 0u) {
        p.ram_slots = 0u;
        p.ram_bytes = 0ULL;
    } else if (discrete_ram_budget_bytes > 0ULL && bytes_per_expert > 0ULL && p.ssd_offloaded > 0u) {
        uint64_t fit = discrete_ram_budget_bytes / bytes_per_expert;
        if (fit > (uint64_t)p.ssd_offloaded) fit = (uint64_t)p.ssd_offloaded;
        p.ram_slots = (uint32_t)fit;
        p.ram_bytes = (uint64_t)p.ram_slots * bytes_per_expert;
    }
    return p;
}

/*
 * macOS memory-compressor headroom reserve:
 *  - >= 192 GiB UMA: 40–56 GiB reserve (linearly scaled 40 GiB @ 192 GiB .. 56 GiB @ >= 384 GiB)
 *  - < 192 GiB UMA:  min(0.35 * total_uma_bytes, 24 GiB)
 */
static inline uint64_t be_uma_headroom_reserve_bytes(uint64_t total_uma_bytes) {
    const uint64_t gib192 = 192ULL * BE_EXPERT_GIB;
    const uint64_t gib384 = 384ULL * BE_EXPERT_GIB;
    const uint64_t gib40  = 40ULL  * BE_EXPERT_GIB;
    const uint64_t gib56  = 56ULL  * BE_EXPERT_GIB;
    const uint64_t gib24  = 24ULL  * BE_EXPERT_GIB;

    if (total_uma_bytes >= gib384) {
        return gib56;
    }
    if (total_uma_bytes >= gib192) {
        uint64_t num = (total_uma_bytes - gib192) * (gib56 - gib40);
        uint64_t den = (gib384 - gib192);
        return gib40 + (num / den);
    }
    uint64_t pct35 = (uint64_t)((double)total_uma_bytes * 0.35);
    return (pct35 < gib24) ? pct35 : gib24;
}

typedef struct BeHeadroomCapResult {
    uint64_t reserve_bytes;
    uint64_t usable_expert_bytes;
    uint64_t requested_expert_bytes;
    uint64_t capped_expert_bytes;
    uint32_t was_capped;
    uint32_t hit_topk_floor;
} BeHeadroomCapResult;

/*
 * Scale per-layer GPU hot slots proportionally downward below macOS memory-compressor cliff.
 * Never scales any layer below `max(top_k_per_layer[L], 1)`.
 */
static inline BeHeadroomCapResult cap_gpu_slots_for_headroom(
    uint64_t total_uma_bytes,
    uint64_t base_resident_bytes,
    uint32_t num_moe_layers,
    const uint32_t* requested_gpu_slots,
    const uint64_t* bytes_per_expert,
    const uint32_t* top_k_per_layer,
    uint32_t* out_capped_gpu_slots,
    uint64_t custom_reserve_bytes
) {
    BeHeadroomCapResult res;
    memset(&res, 0, sizeof(res));
    if (num_moe_layers == 0u || !requested_gpu_slots || !bytes_per_expert || !top_k_per_layer || !out_capped_gpu_slots) {
        return res;
    }

    const uint64_t reserve = (custom_reserve_bytes > 0ULL)
        ? custom_reserve_bytes : be_uma_headroom_reserve_bytes(total_uma_bytes);
    res.reserve_bytes = reserve;

    const uint64_t non_expert_need = reserve + base_resident_bytes;
    const uint64_t usable = (total_uma_bytes > non_expert_need) ? (total_uma_bytes - non_expert_need) : 0ULL;
    res.usable_expert_bytes = usable;

    uint64_t req_bytes = 0ULL;
    uint64_t floor_bytes = 0ULL;
    for (uint32_t l = 0u; l < num_moe_layers; ++l) {
        uint32_t min_hot = (top_k_per_layer[l] > 0u) ? top_k_per_layer[l] : 1u;
        uint32_t req = requested_gpu_slots[l];
        if (req < min_hot) req = min_hot;
        out_capped_gpu_slots[l] = req;
        req_bytes   += (uint64_t)req * bytes_per_expert[l];
        floor_bytes += (uint64_t)min_hot * bytes_per_expert[l];
    }
    res.requested_expert_bytes = req_bytes;

    if (req_bytes <= usable) {
        res.capped_expert_bytes = req_bytes;
        res.was_capped = 0u;
        return res;
    }

    res.was_capped = 1u;
    if (usable <= floor_bytes || req_bytes <= floor_bytes) {
        for (uint32_t l = 0u; l < num_moe_layers; ++l) {
            uint32_t min_hot = (top_k_per_layer[l] > 0u) ? top_k_per_layer[l] : 1u;
            out_capped_gpu_slots[l] = min_hot;
        }
        res.capped_expert_bytes = floor_bytes;
        res.hit_topk_floor = 1u;
        return res;
    }

    const double scale = (double)(usable - floor_bytes) / (double)(req_bytes - floor_bytes);
    uint64_t used_bytes = 0ULL;
    for (uint32_t l = 0u; l < num_moe_layers; ++l) {
        uint32_t min_hot = (top_k_per_layer[l] > 0u) ? top_k_per_layer[l] : 1u;
        uint32_t req = (requested_gpu_slots[l] > min_hot) ? requested_gpu_slots[l] : min_hot;
        uint32_t reducible = req - min_hot;
        uint32_t kept_extra = (uint32_t)floor((double)reducible * scale);
        if (kept_extra > reducible) kept_extra = reducible;
        out_capped_gpu_slots[l] = min_hot + kept_extra;
        used_bytes += (uint64_t)out_capped_gpu_slots[l] * bytes_per_expert[l];
    }

    /* Trim if floating-point rounding slightly exceeded usable budget (never below min_hot). */
    while (used_bytes > usable) {
        uint32_t best_l = num_moe_layers;
        uint32_t best_excess = 0u;
        for (uint32_t l = 0u; l < num_moe_layers; ++l) {
            uint32_t min_hot = (top_k_per_layer[l] > 0u) ? top_k_per_layer[l] : 1u;
            if (out_capped_gpu_slots[l] > min_hot && bytes_per_expert[l] > 0ULL) {
                uint32_t ex = out_capped_gpu_slots[l] - min_hot;
                if (ex > best_excess) {
                    best_excess = ex;
                    best_l = l;
                }
            }
        }
        if (best_l >= num_moe_layers) break;
        out_capped_gpu_slots[best_l] -= 1u;
        used_bytes -= bytes_per_expert[best_l];
    }

    /* Greedily pack remaining slack if any layer can absorb +1 slot within requested cap. */
    for (uint32_t l = 0u; l < num_moe_layers; ++l) {
        uint32_t req = requested_gpu_slots[l];
        if (out_capped_gpu_slots[l] < req && bytes_per_expert[l] > 0ULL &&
            used_bytes + bytes_per_expert[l] <= usable) {
            out_capped_gpu_slots[l] += 1u;
            used_bytes += bytes_per_expert[l];
        }
    }

    res.capped_expert_bytes = used_bytes;
    return res;
}

static inline BeHeadroomCapResult be_cap_gpu_slots_for_headroom(
    uint64_t total_uma_bytes,
    uint64_t base_resident_bytes,
    uint32_t num_moe_layers,
    const uint32_t* requested_gpu_slots,
    const uint64_t* bytes_per_expert,
    const uint32_t* top_k_per_layer,
    uint32_t* out_capped_gpu_slots,
    uint64_t custom_reserve_bytes
) {
    return cap_gpu_slots_for_headroom(
        total_uma_bytes, base_resident_bytes, num_moe_layers,
        requested_gpu_slots, bytes_per_expert, top_k_per_layer,
        out_capped_gpu_slots, custom_reserve_bytes);
}

/* ============================================================================
 * 3. Symlink-Resolved Bundle Residency Sizing & RLIMIT_NOFILE Elevation
 * ============================================================================ */

static inline int be_has_suffix(const char* str, const char* suffix) {
    if (!str || !suffix) return 0;
    size_t sl = strlen(str);
    size_t xl = strlen(suffix);
    return (sl >= xl && strcmp(str + (sl - xl), suffix) == 0) ? 1 : 0;
}

typedef struct BeDevIno {
    dev_t dev;
    ino_t ino;
} BeDevIno;

static inline int be_dev_ino_seen(const BeDevIno* arr, size_t n, dev_t dev, ino_t ino) {
    for (size_t i = 0; i < n; ++i) {
        if (arr[i].dev == dev && arr[i].ino == ino) return 1;
    }
    return 0;
}

static inline uint64_t be_sum_bundle_safetensors_walk(
    const char* path,
    int depth,
    BeDevIno* visited_dirs,
    size_t* visited_dir_count,
    size_t visited_dir_cap
) {
    if (!path || !path[0] || depth > 8) return 0ULL;

    /* CRITICAL: Always stat() symlink targets, NEVER lstat()! */
    struct stat st;
    if (stat(path, &st) != 0) return 0ULL;

    if (S_ISREG(st.st_mode)) {
        return be_has_suffix(path, ".safetensors") ? (uint64_t)st.st_size : 0ULL;
    }
    if (!S_ISDIR(st.st_mode)) return 0ULL;

    if (be_dev_ino_seen(visited_dirs, *visited_dir_count, st.st_dev, st.st_ino)) {
        return 0ULL;
    }
    if (*visited_dir_count < visited_dir_cap) {
        visited_dirs[*visited_dir_count].dev = st.st_dev;
        visited_dirs[*visited_dir_count].ino = st.st_ino;
        (*visited_dir_count)++;
    }

    DIR* d = opendir(path);
    if (!d) return 0ULL;

    uint64_t total = 0ULL;
    struct dirent* ent = NULL;
    char child[4096];
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.' &&
            (ent->d_name[1] == '\0' || (ent->d_name[1] == '.' && ent->d_name[2] == '\0'))) {
            continue;
        }
        int wn = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
        if (wn <= 0 || (size_t)wn >= sizeof(child)) continue;

        /* Follow symlinks on every child via stat() — never rely on dirent->d_type or lstat(). */
        struct stat cst;
        if (stat(child, &cst) != 0) continue;
        if (S_ISREG(cst.st_mode)) {
            if (be_has_suffix(ent->d_name, ".safetensors")) {
                total += (uint64_t)cst.st_size;
            }
        } else if (S_ISDIR(cst.st_mode)) {
            total += be_sum_bundle_safetensors_walk(
                child, depth + 1, visited_dirs, visited_dir_count, visited_dir_cap);
        }
    }
    closedir(d);
    return total;
}

/*
 * Symlink-resolved safetensors bundle size (follows symlinked bundle dirs and symlinked shard
 * files via stat(), guarding against directory symlink cycles).
 */
static inline uint64_t be_sum_bundle_safetensors_bytes(const char* bundle_path) {
    BeDevIno visited_dirs[128];
    size_t visited_count = 0u;
    return be_sum_bundle_safetensors_walk(bundle_path, 0, visited_dirs, &visited_count, 128u);
}

/*
 * Raise soft RLIMIT_NOFILE at init so multi-hundred-shard safetensors/PLE bundles never hit EMFILE.
 * Clamps safely to kern.maxfilesperproc on macOS to avoid EINVAL.
 */
static inline uint64_t be_raise_nofile_limit(uint64_t desired_soft) {
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) return 0ULL;

    uint64_t cap = desired_soft;
#ifdef __APPLE__
    int max_per_proc = 0;
    size_t len = sizeof(max_per_proc);
    if (sysctlbyname("kern.maxfilesperproc", &max_per_proc, &len, NULL, 0) == 0 && max_per_proc > 0) {
        if (cap > (uint64_t)max_per_proc) cap = (uint64_t)max_per_proc;
    }
#endif
    if (rl.rlim_max != RLIM_INFINITY && cap > (uint64_t)rl.rlim_max) {
        struct rlimit try_both = rl;
        try_both.rlim_cur = (rlim_t)cap;
        try_both.rlim_max = (rlim_t)cap;
        if (setrlimit(RLIMIT_NOFILE, &try_both) == 0) {
            return cap;
        }
        cap = (uint64_t)rl.rlim_max;
    }
    if ((uint64_t)rl.rlim_cur < cap) {
        rl.rlim_cur = (rlim_t)cap;
        (void)setrlimit(RLIMIT_NOFILE, &rl);
    }
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        return (uint64_t)rl.rlim_cur;
    }
    return 0ULL;
}

/* Exact EINTR + short-read safe pread wrapper. Returns 0 on full success, -errno or -EIO on failure. */
static inline int be_expert_pread_all(
    int fd,
    void* dst,
    size_t len,
    uint64_t file_offset,
    uint64_t* out_bytes_read,
    uint64_t* out_syscalls
) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0u;
    uint64_t calls = 0ULL;
    while (done < len) {
        ssize_t got = pread(fd, p + done, len - done, (off_t)(file_offset + (uint64_t)done));
        ++calls;
        if (got < 0) {
            if (errno == EINTR) continue;
            if (out_bytes_read) *out_bytes_read += (uint64_t)done;
            if (out_syscalls)   *out_syscalls   += calls;
            return -errno;
        }
        if (got == 0) {
            if (out_bytes_read) *out_bytes_read += (uint64_t)done;
            if (out_syscalls)   *out_syscalls   += calls;
            return -EIO; /* Unexpected EOF */
        }
        done += (size_t)got;
    }
    if (out_bytes_read) *out_bytes_read += (uint64_t)done;
    if (out_syscalls)   *out_syscalls   += calls;
    return 0;
}

/* Open a shard FD configured for direct/non-cached random NVMe reads (F_NOCACHE=1, F_RDAHEAD=0 on macOS). */
static inline int be_expert_open_shard_fd(const char* path, int use_nocache) {
    if (!path || !path[0]) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
#ifdef __APPLE__
    if (use_nocache) {
        (void)fcntl(fd, F_NOCACHE, 1);
    }
    (void)fcntl(fd, F_RDAHEAD, 0);
#elif defined(__linux__)
    (void)use_nocache;
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#else
    (void)use_nocache;
#endif
    return fd;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

/* ============================================================================
 * C++17 Runtime Engine: BeExpertIoPool, BePrefillAheadRing, Lookahead, Store
 * ============================================================================ */
#ifdef __cplusplus

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

/* ----------------------------------------------------------------------------
 * 4. Critical-Path NVMe QoS Shared-FD Pool & Coalesced Parallel pread
 * ---------------------------------------------------------------------------- */

class BeShardFdCache {
public:
    struct Entry {
        std::string path;
        int fd = -1;
        uint64_t file_size = 0ULL;
        bool nocache = true;
    };

    explicit BeShardFdCache(bool default_nocache = true, uint64_t min_nofile = 4096ULL)
        : default_nocache_(default_nocache) {
        (void)be_raise_nofile_limit(min_nofile);
    }

    ~BeShardFdCache() { close_all(); }

    BeShardFdCache(const BeShardFdCache&) = delete;
    BeShardFdCache& operator=(const BeShardFdCache&) = delete;

    /* Register or return cached shard_id for path. Returns -1 on open failure. */
    int register_shard(const std::string& path, bool* out_was_cached = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = path_to_id_.find(path);
        if (it != path_to_id_.end()) {
            if (out_was_cached) *out_was_cached = true;
            return static_cast<int>(it->second);
        }
        int fd = be_expert_open_shard_fd(path.c_str(), default_nocache_ ? 1 : 0);
        if (fd < 0) return -1;
        struct stat st{};
        uint64_t fsz = (fstat(fd, &st) == 0 && st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
        uint32_t id = static_cast<uint32_t>(entries_.size());
        entries_.push_back(Entry{path, fd, fsz, default_nocache_});
        fds_.push_back(fd);
        path_to_id_[path] = id;
        if (out_was_cached) *out_was_cached = false;
        return static_cast<int>(id);
    }

    int fd_for(uint32_t shard_id) const {
        return (shard_id < fds_.size()) ? fds_[shard_id] : -1;
    }

    const int* raw_fds() const { return fds_.data(); }
    uint32_t size() const { return static_cast<uint32_t>(fds_.size()); }

    uint64_t file_size(uint32_t shard_id) const {
        return (shard_id < entries_.size()) ? entries_[shard_id].file_size : 0ULL;
    }

    void close_all() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e.fd >= 0) {
                ::close(e.fd);
                e.fd = -1;
            }
        }
        entries_.clear();
        fds_.clear();
        path_to_id_.clear();
    }

private:
    bool default_nocache_ = true;
    std::mutex mu_;
    std::vector<Entry> entries_;
    std::vector<int> fds_;
    std::unordered_map<std::string, uint32_t> path_to_id_;
};

class BeExpertIoPool {
public:
    explicit BeExpertIoPool(uint32_t num_threads = 0u, uint64_t min_nofile = 4096ULL) {
        (void)be_raise_nofile_limit(min_nofile);
        uint32_t hw = std::thread::hardware_concurrency();
        if (num_threads == 0u) {
            num_threads = std::min<uint32_t>(16u, std::max<uint32_t>(4u, hw ? hw : 8u));
        } else {
            num_threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, num_threads));
        }
        num_threads_ = num_threads;
        worker_qos_ok_.assign(num_threads_, 0u);
        workers_.reserve(num_threads_);
        for (uint32_t i = 0u; i < num_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
        /* Wait until all workers have set QOS_CLASS_USER_INITIATED */
        std::unique_lock<std::mutex> lk(wake_mu_);
        init_cv_.wait(lk, [this]() { return ready_workers_ == num_threads_; });
    }

    ~BeExpertIoPool() { shutdown(); }

    BeExpertIoPool(const BeExpertIoPool&) = delete;
    BeExpertIoPool& operator=(const BeExpertIoPool&) = delete;

    uint32_t num_threads() const { return num_threads_; }

    bool all_workers_user_initiated_qos() const {
        for (uint8_t ok : worker_qos_ok_) {
            if (!ok) return false;
        }
        return !worker_qos_ok_.empty();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            if (stop_) return;
            stop_ = true;
        }
        wake_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    /*
     * Offset-sort jobs, coalesce adjacent spans within `coalesce_gap_bytes` (default 16 KiB)
     * into `BePrefetchBlobJob`s, and execute lock-free static-partitioned `pread` directly into
     * unified-memory GPU slots (zero-copy when contiguous in file & dst, reusable thread-local
     * bounce buffer otherwise).
     */
    int read_stacked_parallel(
        const BeExpertReadJob* jobs,
        size_t job_count,
        BeExpertIoStats* out_stats = nullptr,
        uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B,
        uint32_t max_blob_bytes = BE_EXPERT_MAX_BLOB_BYTES
    ) {
        BeExpertIoStats local_stats{};
        if (job_count == 0u || !jobs) {
            local_stats.read_amp = 1.0;
            if (out_stats) *out_stats = local_stats;
            return 0;
        }

        std::vector<BeExpertReadJob> sorted(jobs, jobs + job_count);
        std::sort(sorted.begin(), sorted.end(), [](const BeExpertReadJob& a, const BeExpertReadJob& b) {
            if (a.fd != b.fd) return a.fd < b.fd;
            if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
            return a.byte_len > b.byte_len;
        });

        std::vector<BePrefetchBlobJob> blobs;
        blobs.reserve(sorted.size());

        uint64_t logical_total = 0ULL;
        size_t i = 0u;
        while (i < sorted.size()) {
            const auto& first = sorted[i];
            if (first.byte_len == 0u || first.fd < 0 || !first.dst_ptr) {
                ++i;
                continue;
            }
            uint64_t blob_start = first.file_offset;
            uint64_t blob_end   = first.file_offset + first.byte_len;
            uint8_t* dst_end    = first.dst_ptr + first.byte_len;
            bool all_direct     = true;
            uint32_t first_idx  = static_cast<uint32_t>(i);
            uint32_t count      = 1u;
            logical_total      += first.byte_len;
            ++i;

            while (i < sorted.size()) {
                const auto& nxt = sorted[i];
                if (nxt.byte_len == 0u || nxt.fd < 0 || !nxt.dst_ptr) { ++i; continue; }
                if (nxt.fd != first.fd) break;
                const uint64_t nxt_end = nxt.file_offset + nxt.byte_len;
                const uint64_t gap = (nxt.file_offset > blob_end) ? (nxt.file_offset - blob_end) : 0ULL;
                if (gap > static_cast<uint64_t>(coalesce_gap_bytes)) break;
                const uint64_t new_end = std::max(blob_end, nxt_end);
                if (new_end - blob_start > static_cast<uint64_t>(max_blob_bytes)) break;

                if (nxt.file_offset != blob_end || nxt.dst_ptr != dst_end) {
                    all_direct = false;
                } else {
                    dst_end += nxt.byte_len;
                }
                blob_end = new_end;
                logical_total += nxt.byte_len;
                ++count;
                ++i;
            }

            BePrefetchBlobJob b{};
            b.fd            = first.fd;
            b.shard_id      = first.shard_id;
            b.file_offset   = blob_start;
            b.byte_len      = blob_end - blob_start;
            b.first_job_idx = first_idx;
            b.job_count     = count;
            b.direct_to_dst = all_direct ? 1u : 0u;
            blobs.push_back(b);
        }

        if (blobs.empty()) {
            local_stats.read_amp = 1.0;
            if (out_stats) *out_stats = local_stats;
            return 0;
        }

        /* Serialize concurrent batch callers through dispatch_mu_ while lanes run lock-free */
        std::lock_guard<std::mutex> batch_lk(dispatch_mu_);

        const uint32_t active_lanes = static_cast<uint32_t>(
            std::min<size_t>(blobs.size(), static_cast<size_t>(num_threads_)));

        struct LaneResult {
            uint64_t bytes_read = 0ULL;
            uint64_t syscalls   = 0ULL;
            uint64_t direct_cnt = 0ULL;
            int      err        = 0;
        };
        std::vector<LaneResult> results(active_lanes);

        auto run_lane = [&](uint32_t lane, std::vector<uint8_t>& bounce) {
            const size_t total = blobs.size();
            const size_t begin = (static_cast<size_t>(lane) * total) / active_lanes;
            const size_t end   = (static_cast<size_t>(lane + 1u) * total) / active_lanes;
            LaneResult& lr = results[lane];
            for (size_t bi = begin; bi < end; ++bi) {
                const BePrefetchBlobJob& b = blobs[bi];
                if (b.direct_to_dst) {
                    int rc = be_expert_pread_all(
                        b.fd, sorted[b.first_job_idx].dst_ptr, static_cast<size_t>(b.byte_len),
                        b.file_offset, &lr.bytes_read, &lr.syscalls);
                    ++lr.direct_cnt;
                    if (rc != 0 && lr.err == 0) lr.err = rc;
                } else {
                    if (bounce.size() < static_cast<size_t>(b.byte_len)) {
                        bounce.resize(static_cast<size_t>(b.byte_len));
                    }
                    int rc = be_expert_pread_all(
                        b.fd, bounce.data(), static_cast<size_t>(b.byte_len),
                        b.file_offset, &lr.bytes_read, &lr.syscalls);
                    if (rc != 0) {
                        if (lr.err == 0) lr.err = rc;
                        continue;
                    }
                    for (uint32_t k = 0u; k < b.job_count; ++k) {
                        const BeExpertReadJob& j = sorted[b.first_job_idx + k];
                        const size_t rel = static_cast<size_t>(j.file_offset - b.file_offset);
                        memcpy(j.dst_ptr, bounce.data() + rel, static_cast<size_t>(j.byte_len));
                    }
                }
            }
        };

        if (active_lanes <= 1u) {
            thread_local std::vector<uint8_t> inline_bounce;
            run_lane(0u, inline_bounce);
        } else {
            LaneFn bound_lane = run_lane;
            {
                std::lock_guard<std::mutex> dlk(done_mu_);
                batch_done_ = false;
            }
            {
                std::lock_guard<std::mutex> wlk(wake_mu_);
                active_fn_    = &bound_lane;
                active_lanes_ = active_lanes;
                remaining_.store(active_lanes, std::memory_order_release);
                ++batch_epoch_;
            }
            wake_cv_.notify_all();

            std::unique_lock<std::mutex> dlk(done_mu_);
            done_cv_.wait(dlk, [this]() { return batch_done_; });
            {
                std::lock_guard<std::mutex> wlk(wake_mu_);
                active_fn_    = nullptr;
                active_lanes_ = 0u;
            }
        }

        int first_err = 0;
        for (const auto& lr : results) {
            local_stats.bytes_read   += lr.bytes_read;
            local_stats.syscalls     += lr.syscalls;
            local_stats.direct_blobs += lr.direct_cnt;
            if (first_err == 0 && lr.err != 0) first_err = lr.err;
        }
        local_stats.logical_bytes   = logical_total;
        local_stats.coalesced_blobs = blobs.size();
        local_stats.read_amp        = (logical_total > 0ULL)
            ? static_cast<double>(local_stats.bytes_read) / static_cast<double>(logical_total)
            : 1.0;

        if (out_stats) *out_stats = local_stats;
        return first_err;
    }

private:
    using LaneFn = std::function<void(uint32_t, std::vector<uint8_t>&)>;

    void worker_loop(uint32_t lane_id) {
        uint8_t qos_ok = 1u;
#ifdef __APPLE__
        /* CRITICAL: ALWAYS QOS_CLASS_USER_INITIATED (NEVER QOS_CLASS_UTILITY!) */
        if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0) {
            qos_class_t actual = QOS_CLASS_UNSPECIFIED;
            int rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &actual, &rel) == 0 &&
                actual == QOS_CLASS_USER_INITIATED) {
                qos_ok = 1u;
            } else {
                qos_ok = 0u;
            }
        } else {
            qos_ok = 0u;
        }
#endif
        worker_qos_ok_[lane_id] = qos_ok;
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            ++ready_workers_;
        }
        init_cv_.notify_one();

        std::vector<uint8_t> local_bounce;
        uint64_t seen_epoch = 0ULL;
        while (true) {
            uint32_t local_active = 0u;
            const LaneFn* local_fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [this, seen_epoch]() {
                    return stop_ || batch_epoch_ != seen_epoch;
                });
                if (stop_) break;
                seen_epoch   = batch_epoch_;
                local_active = active_lanes_;
                local_fn     = active_fn_;
            }
            if (lane_id < local_active && local_fn) {
                (*local_fn)(lane_id, local_bounce);
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> dlk(done_mu_);
                    batch_done_ = true;
                    done_cv_.notify_one();
                }
            }
        }
    }

    uint32_t num_threads_ = 4u;
    uint32_t ready_workers_ = 0u;
    std::vector<uint8_t> worker_qos_ok_;
    std::vector<std::thread> workers_;

    std::mutex dispatch_mu_;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::condition_variable init_cv_;
    bool stop_ = false;
    uint64_t batch_epoch_ = 0ULL;

    const LaneFn* active_fn_ = nullptr;
    uint32_t active_lanes_ = 0u;
    std::atomic<uint32_t> remaining_{0u};

    std::mutex done_mu_;
    std::condition_variable done_cv_;
    bool batch_done_ = false;
};

/* Free-function wrapper matching C/C++ API name `be_expert_read_stacked_parallel` */
static inline int be_expert_read_stacked_parallel(
    BeExpertIoPool& pool,
    const BeExpertReadJob* jobs,
    size_t job_count,
    BeExpertIoStats* out_stats = nullptr,
    uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B,
    uint32_t max_blob_bytes = BE_EXPERT_MAX_BLOB_BYTES
) {
    return pool.read_stacked_parallel(jobs, job_count, out_stats, coalesce_gap_bytes, max_blob_bytes);
}

/* ----------------------------------------------------------------------------
 * 5. Double-Buffered BePrefillAheadRing (Layer L+1 / SpecDec Verify Overlap)
 * ---------------------------------------------------------------------------- */

class BePrefillAheadRing {
public:
    enum class SlotState : uint8_t { IDLE = 0, LOADING = 1, READY = 2, IN_USE = 3 };

    struct StageBuffer {
        uint8_t* ptr = nullptr;
        size_t   capacity_bytes = 0u;
        bool     owns_mem = false;
        uint32_t layer_id = 0u;
        uint64_t tag = 0ULL;
        bool     is_verify_overflow = false;
        SlotState state = SlotState::IDLE;
        int      last_err = 0;
        BeExpertIoStats last_io{};
        std::vector<uint32_t> expert_ids;
        std::vector<uint64_t> expert_offsets;
    };

    BePrefillAheadRing() = default;
    ~BePrefillAheadRing() { shutdown(); }

    BePrefillAheadRing(const BePrefillAheadRing&) = delete;
    BePrefillAheadRing& operator=(const BePrefillAheadRing&) = delete;

    /* Initialize double-buffered 4K-aligned UMA/host staging buffers (`slot[0]`, `slot[1]`). */
    int init(size_t bytes_per_buffer, BeExpertIoPool* io_pool, uint8_t* ext_buf0 = nullptr, uint8_t* ext_buf1 = nullptr) {
        shutdown();
        if (bytes_per_buffer == 0u || !io_pool) return -EINVAL;
        io_pool_ = io_pool;
        for (int s = 0; s < 2; ++s) {
            uint8_t* ext = (s == 0) ? ext_buf0 : ext_buf1;
            if (ext) {
                slots_[s].ptr = ext;
                slots_[s].owns_mem = false;
            } else {
                void* raw = nullptr;
                size_t aligned = (bytes_per_buffer + 4095u) & ~size_t(4095u);
                if (posix_memalign(&raw, 4096u, aligned) != 0 || !raw) {
                    shutdown();
                    return -ENOMEM;
                }
                slots_[s].ptr = static_cast<uint8_t*>(raw);
                slots_[s].owns_mem = true;
            }
            slots_[s].capacity_bytes = bytes_per_buffer;
            slots_[s].state = SlotState::IDLE;
        }
        stop_ = false;
        active_idx_ = 0;
        bg_thread_ = std::thread([this]() { bg_loop(); });
        return 0;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (bg_thread_.joinable()) bg_thread_.join();
        for (int s = 0; s < 2; ++s) {
            if (slots_[s].owns_mem && slots_[s].ptr) {
                free(slots_[s].ptr);
            }
            slots_[s] = StageBuffer{};
        }
        pending_jobs_.clear();
        has_pending_ = false;
    }

    /* Return pointer to the inactive (`staging_next`) buffer for building jobs into it. */
    uint8_t* staging_next_ptr() {
        std::unique_lock<std::mutex> lk(mu_);
        int next_idx = 1 - active_idx_;
        cv_.wait(lk, [this, next_idx]() {
            return stop_ || slots_[next_idx].state == SlotState::IDLE;
        });
        return slots_[next_idx].ptr;
    }

    /*
     * Submit async NVMe read into `staging_next` to overlap Layer L+1 reads (or SpecDec verify
     * overflow reads) with Layer L GPU compute on `staging_cur`.
     */
    int submit_next(
        uint32_t layer_id,
        uint64_t tag,
        std::vector<uint32_t> expert_ids,
        std::vector<uint64_t> expert_offsets,
        std::vector<BeExpertReadJob> jobs,
        bool is_verify_overflow = false,
        uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B
    ) {
        std::unique_lock<std::mutex> lk(mu_);
        int next_idx = 1 - active_idx_;
        cv_.wait(lk, [this, next_idx]() {
            return stop_ || slots_[next_idx].state == SlotState::IDLE;
        });
        if (stop_) return -ECANCELED;

        StageBuffer& sb = slots_[next_idx];
        sb.layer_id           = layer_id;
        sb.tag                = tag;
        sb.is_verify_overflow = is_verify_overflow;
        sb.expert_ids         = std::move(expert_ids);
        sb.expert_offsets     = std::move(expert_offsets);
        sb.state              = SlotState::LOADING;
        sb.last_err           = 0;

        pending_slot_     = next_idx;
        pending_coalesce_ = coalesce_gap_bytes;
        pending_jobs_     = std::move(jobs);
        has_pending_      = true;
        lk.unlock();
        cv_.notify_all();
        return 0;
    }

    /*
     * Wait for `staging_next` async I/O to complete, flip `active_idx`, and mark it `IN_USE`.
     * Caller MUST call `release_active()` when Layer compute completes.
     */
    const StageBuffer* acquire_ready(uint32_t expected_layer_id, int* out_err = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        int next_idx = 1 - active_idx_;
        cv_.wait(lk, [this, next_idx]() {
            return stop_ || slots_[next_idx].state == SlotState::READY;
        });
        if (stop_ || slots_[next_idx].state != SlotState::READY) {
            if (out_err) *out_err = -ECANCELED;
            return nullptr;
        }
        if (slots_[next_idx].layer_id != expected_layer_id) {
            if (out_err) *out_err = -ENOENT;
            return nullptr;
        }
        active_idx_ = next_idx;
        slots_[active_idx_].state = SlotState::IN_USE;
        if (out_err) *out_err = slots_[active_idx_].last_err;
        return &slots_[active_idx_];
    }

    void release_active() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (slots_[active_idx_].state == SlotState::IN_USE) {
                slots_[active_idx_].state = SlotState::IDLE;
            }
        }
        cv_.notify_all();
    }

    int active_slot_index() const { return active_idx_; }

private:
    void bg_loop() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (true) {
            int slot_idx = -1;
            uint32_t gap = BE_EXPERT_DEFAULT_COALESCE_B;
            std::vector<BeExpertReadJob> jobs;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || has_pending_; });
                if (stop_) break;
                slot_idx = pending_slot_;
                gap      = pending_coalesce_;
                jobs     = std::move(pending_jobs_);
                has_pending_ = false;
            }
            BeExpertIoStats st{};
            int rc = io_pool_->read_stacked_parallel(jobs.data(), jobs.size(), &st, gap);
            {
                std::lock_guard<std::mutex> lk(mu_);
                slots_[slot_idx].last_err = rc;
                slots_[slot_idx].last_io  = st;
                slots_[slot_idx].state    = SlotState::READY;
            }
            cv_.notify_all();
        }
    }

    BeExpertIoPool* io_pool_ = nullptr;
    StageBuffer slots_[2];
    int active_idx_ = 0;

    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    bool has_pending_ = false;
    int pending_slot_ = 1;
    uint32_t pending_coalesce_ = BE_EXPERT_DEFAULT_COALESCE_B;
    std::vector<BeExpertReadJob> pending_jobs_;
    std::thread bg_thread_;
};

/* ----------------------------------------------------------------------------
 * 6. W-TinyLFU 4-Row 4-Bit Count-Min Sketch & Online Cross-Layer Markov Table
 * ---------------------------------------------------------------------------- */

class BeWTinyLfuSketch {
public:
    explicit BeWTinyLfuSketch(size_t capacity_hint = 1024u) {
        init(capacity_hint);
    }

    void init(size_t capacity_hint) {
        size_t w = 256u;
        while (w < capacity_hint && w < (1u << 20)) w <<= 1u;
        width_ = w;
        mask_  = w - 1u;
        /* 4 rows, 4 bits per counter => 2 counters per byte => width / 2 bytes per row */
        bytes_per_row_ = width_ / 2u;
        table_.assign(4u * bytes_per_row_, 0u);
        reset_threshold_ = std::max<uint64_t>(256ULL, static_cast<uint64_t>(capacity_hint) * 10ULL);
        ops_ = 0ULL;
        halvings_ = 0ULL;
    }

    void increment(uint64_t key) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            size_t idx = hash_row(key, r) & mask_;
            uint8_t& byte = table_[static_cast<size_t>(r) * bytes_per_row_ + (idx >> 1u)];
            if ((idx & 1u) == 0u) {
                uint8_t lo = byte & 0x0Fu;
                if (lo < 15u) byte = static_cast<uint8_t>((byte & 0xF0u) | (lo + 1u));
            } else {
                uint8_t hi = (byte >> 4u) & 0x0Fu;
                if (hi < 15u) byte = static_cast<uint8_t>((byte & 0x0Fu) | ((hi + 1u) << 4u));
            }
        }
        ++ops_;
        if (ops_ >= reset_threshold_) {
            halve_all();
        }
    }

    uint8_t estimate(uint64_t key) const {
        uint8_t mn = 15u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            size_t idx = hash_row(key, r) & mask_;
            uint8_t byte = table_[static_cast<size_t>(r) * bytes_per_row_ + (idx >> 1u)];
            uint8_t v = ((idx & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            if (v < mn) mn = v;
        }
        return mn;
    }

    void halve_all() {
        for (uint8_t& b : table_) {
            b = static_cast<uint8_t>((b >> 1u) & 0x77u);
        }
        ops_ = 0ULL;
        ++halvings_;
    }

    uint64_t halvings() const { return halvings_; }
    size_t width() const { return width_; }

private:
    static inline uint64_t hash_row(uint64_t x, uint32_t row) {
        static const uint64_t kSeeds[4] = {
            0x9E3779B97F4A7C15ULL,
            0xBF58476D1CE4E5B9ULL,
            0x94D049BB133111EBULL,
            0xD6E8FEB86659FD93ULL
        };
        uint64_t z = x ^ kSeeds[row];
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    size_t width_ = 256u;
    size_t mask_ = 255u;
    size_t bytes_per_row_ = 128u;
    uint64_t reset_threshold_ = 2560ULL;
    uint64_t ops_ = 0ULL;
    uint64_t halvings_ = 0ULL;
    std::vector<uint8_t> table_;
};

/*
 * Online cross-layer MarkovTransitionTable fallback (supports delta = +1 and +2 layers).
 */
class BeMarkovTransitionTable {
public:
    static constexpr uint32_t kFanout = 16u;

    struct Bucket {
        uint32_t dst_expert[kFanout];
        uint16_t weight[kFanout];
        uint8_t  used = 0u;
    };

    void init(uint32_t num_layers, uint32_t max_experts) {
        num_layers_  = num_layers;
        max_experts_ = max_experts;
        /* Slot 0 = delta +1 (L -> L+1), Slot 1 = delta +2 (L -> L+2) */
        const size_t total = static_cast<size_t>(num_layers_) * max_experts_;
        delta1_.assign(total, Bucket{});
        delta2_.assign(total, Bucket{});
    }

    void observe(
        uint32_t src_layer,
        const uint32_t* src_experts,
        size_t n_src,
        uint32_t dst_layer,
        const uint32_t* dst_experts,
        size_t n_dst
    ) {
        if (dst_layer != src_layer + 1u && dst_layer != src_layer + 2u) return;
        if (src_layer >= num_layers_ || dst_layer >= num_layers_) return;
        auto& tbl = (dst_layer == src_layer + 1u) ? delta1_ : delta2_;

        for (size_t i = 0u; i < n_src; ++i) {
            uint32_t se = src_experts[i];
            if (se >= max_experts_) continue;
            Bucket& bk = tbl[static_cast<size_t>(src_layer) * max_experts_ + se];
            for (size_t j = 0u; j < n_dst; ++j) {
                uint32_t de = dst_experts[j];
                if (de >= max_experts_) continue;
                add_transition(bk, de);
            }
        }
    }

    uint32_t predict(
        uint32_t src_layer,
        const uint32_t* src_experts,
        size_t n_src,
        uint32_t dst_layer,
        uint32_t top_n,
        uint32_t* out_experts
    ) const {
        if (!out_experts || top_n == 0u || max_experts_ == 0u) return 0u;
        if (dst_layer != src_layer + 1u && dst_layer != src_layer + 2u) return 0u;
        if (src_layer >= num_layers_ || dst_layer >= num_layers_) return 0u;
        const auto& tbl = (dst_layer == src_layer + 1u) ? delta1_ : delta2_;

        struct Cand { uint32_t expert; uint32_t score; };
        Cand cands[64];
        size_t nc = 0u;

        for (size_t i = 0u; i < n_src; ++i) {
            uint32_t se = src_experts[i];
            if (se >= max_experts_) continue;
            const Bucket& bk = tbl[static_cast<size_t>(src_layer) * max_experts_ + se];
            for (uint8_t k = 0u; k < bk.used; ++k) {
                uint32_t de = bk.dst_expert[k];
                uint32_t w  = bk.weight[k];
                bool merged = false;
                for (size_t c = 0u; c < nc; ++c) {
                    if (cands[c].expert == de) {
                        cands[c].score += w;
                        merged = true;
                        break;
                    }
                }
                if (!merged && nc < 64u) {
                    cands[nc++] = Cand{de, w};
                }
            }
        }
        std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
            return (a.score != b.score) ? (a.score > b.score) : (a.expert < b.expert);
        });
        uint32_t emitted = static_cast<uint32_t>(std::min<size_t>(nc, top_n));
        for (uint32_t i = 0u; i < emitted; ++i) out_experts[i] = cands[i].expert;
        return emitted;
    }

private:
    static inline void add_transition(Bucket& bk, uint32_t dst_expert) {
        for (uint8_t k = 0u; k < bk.used; ++k) {
            if (bk.dst_expert[k] == dst_expert) {
                if (bk.weight[k] >= 60000u) {
                    for (uint8_t m = 0u; m < bk.used; ++m) {
                        bk.weight[m] = static_cast<uint16_t>((bk.weight[m] + 1u) >> 1u);
                    }
                }
                bk.weight[k] = static_cast<uint16_t>(bk.weight[k] + 1u);
                return;
            }
        }
        if (bk.used < kFanout) {
            bk.dst_expert[bk.used] = dst_expert;
            bk.weight[bk.used]     = 1u;
            ++bk.used;
            return;
        }
        /* Replace lowest-weight entry */
        uint8_t min_k = 0u;
        for (uint8_t k = 1u; k < kFanout; ++k) {
            if (bk.weight[k] < bk.weight[min_k]) min_k = k;
        }
        if (bk.weight[min_k] <= 1u) {
            bk.dst_expert[min_k] = dst_expert;
            bk.weight[min_k]     = 1u;
        } else {
            for (uint8_t m = 0u; m < kFanout; ++m) {
                bk.weight[m] = static_cast<uint16_t>(bk.weight[m] >> 1u);
            }
            bk.dst_expert[min_k] = dst_expert;
            bk.weight[min_k]     = 1u;
        }
    }

    uint32_t num_layers_ = 0u;
    uint32_t max_experts_ = 0u;
    std::vector<Bucket> delta1_;
    std::vector<Bucket> delta2_;
};

using MarkovTransitionTable = BeMarkovTransitionTable;

/* ----------------------------------------------------------------------------
 * 7. Eager Router Projection for L+1 / L+2 Lookahead from Token 0
 * ---------------------------------------------------------------------------- */

struct BeRouterProjection {
    BeLookaheadKind kind = BE_LOOKAHEAD_STANDARD;
    uint32_t layer_id = 0u;
    uint32_t num_experts = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t top_k = 2u;
    uint32_t n_group = 1u;       /* DeepSeek group-limited routing */
    uint32_t topk_group = 1u;
    float    rms_eps = 1e-6f;
    float    root_scale = 1.0f;  /* Gemma4 optional scalar scale   */
    std::vector<float> weight;   /* [num_experts, hidden_dim] row-major */
    std::vector<float> norm_w;   /* optional [hidden_dim] RMSNorm weight */
    std::vector<float> bias;     /* optional [num_experts] router / correction bias */
};

static inline uint32_t be_eval_router_lookahead(
    const BeRouterProjection& rp,
    const float* hidden_state,
    uint32_t top_n,
    uint32_t* out_experts
) {
    if (!hidden_state || !out_experts || rp.num_experts == 0u || rp.hidden_dim == 0u ||
        rp.weight.size() < static_cast<size_t>(rp.num_experts) * rp.hidden_dim) {
        return 0u;
    }
    const uint32_t D = rp.hidden_dim;
    const uint32_t E = rp.num_experts;
    const uint32_t K = std::min<uint32_t>(top_n > 0u ? top_n : rp.top_k, E);

    /* Apply architecture-specific pre-router RMSNorm if norm_w is registered */
    std::vector<float> normed;
    const float* h_ptr = hidden_state;
    if (rp.norm_w.size() == D) {
        normed.resize(D);
        double ss = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            double v = static_cast<double>(hidden_state[d]);
            ss += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + rp.rms_eps);
        const float w_add = (rp.kind == BE_LOOKAHEAD_GEMMA4) ? 1.0f : 0.0f;
        const float scale = (rp.kind == BE_LOOKAHEAD_GEMMA4) ? rp.root_scale : 1.0f;
        for (uint32_t d = 0u; d < D; ++d) {
            normed[d] = hidden_state[d] * inv_rms * (rp.norm_w[d] + w_add) * scale;
        }
        h_ptr = normed.data();
    }

    std::vector<std::pair<float, uint32_t>> scores(E);
    for (uint32_t e = 0u; e < E; ++e) {
        const float* wrow = rp.weight.data() + static_cast<size_t>(e) * D;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) {
            dot += wrow[d] * h_ptr[d];
        }
        float sc = dot;
        if (rp.kind == BE_LOOKAHEAD_DEEPSEEK || rp.kind == BE_LOOKAHEAD_LFM) {
            /* Sigmoid + e_score_correction_bias / router_bias */
            sc = 1.0f / (1.0f + std::exp(-dot));
            if (rp.bias.size() == E) sc += rp.bias[e];
        } else if (rp.kind == BE_LOOKAHEAD_ERGO || rp.kind == BE_LOOKAHEAD_STANDARD ||
                   rp.kind == BE_LOOKAHEAD_GEMMA4) {
            if (rp.bias.size() == E) sc += rp.bias[e];
        }
        scores[e] = {sc, e};
    }

    /* DeepSeek group-limited selection if n_group > 1 */
    if (rp.kind == BE_LOOKAHEAD_DEEPSEEK && rp.n_group > 1u &&
        rp.topk_group > 0u && rp.topk_group < rp.n_group && (E % rp.n_group) == 0u) {
        const uint32_t gsz = E / rp.n_group;
        std::vector<std::pair<float, uint32_t>> gscores(rp.n_group);
        for (uint32_t g = 0u; g < rp.n_group; ++g) {
            float m1 = -std::numeric_limits<float>::infinity();
            float m2 = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0u; j < gsz; ++j) {
                float v = scores[g * gsz + j].first;
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            gscores[g] = {(gsz >= 2u) ? (m1 + m2) : m1, g};
        }
        std::partial_sort(gscores.begin(), gscores.begin() + rp.topk_group, gscores.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<uint8_t> gkeep(rp.n_group, 0u);
        for (uint32_t i = 0u; i < rp.topk_group; ++i) gkeep[gscores[i].second] = 1u;
        for (uint32_t e = 0u; e < E; ++e) {
            if (!gkeep[e / gsz]) scores[e].first = -std::numeric_limits<float>::infinity();
        }
    }

    std::partial_sort(scores.begin(), scores.begin() + K, scores.end(),
        [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
    for (uint32_t i = 0u; i < K; ++i) out_experts[i] = scores[i].second;
    return K;
}

/* ----------------------------------------------------------------------------
 * 8. BeExpertOffloadStore: O(1) Dense Slot Map + W-TinyLFU + GDSF + In-Flight Dedup
 * ---------------------------------------------------------------------------- */

struct BeExpertStoreStats {
    uint64_t cache_hits = 0ULL;
    uint64_t cache_misses = 0ULL;
    uint64_t in_flight_dedup_hits = 0ULL;
    uint64_t prefetch_issued = 0ULL;
    uint64_t prefetch_completed = 0ULL;
    uint64_t prefetch_skipped_resident = 0ULL;
    uint64_t prefetch_skipped_inflight = 0ULL;
    uint64_t prefetch_rejected_wtinylfu = 0ULL;
    uint64_t evictions = 0ULL;
    uint64_t bytes_read = 0ULL;
    uint64_t logical_bytes_read = 0ULL;
    uint64_t syscalls = 0ULL;
    uint64_t router_lookahead_calls = 0ULL;
    uint64_t markov_fallback_calls = 0ULL;
    double   read_amp() const {
        return logical_bytes_read ? static_cast<double>(bytes_read) / static_cast<double>(logical_bytes_read) : 1.0;
    }
};

class BeExpertOffloadStore {
public:
    struct HotSlot {
        int32_t  expert_id = -1;
        uint32_t pin_count = 0u;
        uint64_t byte_size = 0ULL;
        uint64_t last_tick = 0ULL;
        double   gdsf_priority = 0.0;
        bool     valid = false;
        bool     loading = false;
        uint8_t* uma_ptr = nullptr;
    };

    struct LayerPool {
        uint32_t layer_id = 0u;
        uint32_t num_experts = 0u;
        uint32_t num_slots = 0u;
        uint64_t slot_stride = 0ULL;
        double   gdsf_clock = 0.0;
        uint8_t* pool_base = nullptr;
        bool     owns_pool = false;
        BeExpertDescriptor desc{};
        std::vector<HotSlot> slots;
        bool has_router = false;
        BeRouterProjection router{};
    };

    BeExpertOffloadStore() = default;
    ~BeExpertOffloadStore() { shutdown(); }

    BeExpertOffloadStore(const BeExpertOffloadStore&) = delete;
    BeExpertOffloadStore& operator=(const BeExpertOffloadStore&) = delete;

    int init(
        uint32_t num_layers,
        uint32_t max_experts,
        BeExpertIoPool* io_pool,
        BeShardFdCache* fd_cache,
        uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B
    ) {
        shutdown();
        if (num_layers == 0u || max_experts == 0u || !io_pool || !fd_cache) return -EINVAL;
        num_layers_         = num_layers;
        max_experts_        = max_experts;
        io_pool_            = io_pool;
        fd_cache_           = fd_cache;
        coalesce_gap_bytes_ = coalesce_gap_bytes;

        const size_t dense_n = static_cast<size_t>(num_layers_) * max_experts_;
        slot_table_.assign(dense_n, -1);
        in_flight_bits_.assign((dense_n + 63u) / 64u, 0ULL);
        layers_.resize(num_layers_);
        for (uint32_t l = 0u; l < num_layers_; ++l) layers_[l].layer_id = l;

        sketch_.init(std::max<size_t>(1024u, dense_n));
        markov_.init(num_layers_, max_experts_);
        stats_ = BeExpertStoreStats{};
        tick_  = 0ULL;

        stop_prefetch_ = false;
        prefetch_thread_ = std::thread([this]() { prefetch_loop(); });
        return 0;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            stop_prefetch_ = true;
        }
        pf_cv_.notify_all();
        if (prefetch_thread_.joinable()) prefetch_thread_.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& lp : layers_) {
                if (lp.owns_pool && lp.pool_base) {
                    free(lp.pool_base);
                    lp.pool_base = nullptr;
                }
            }
            layers_.clear();
            slot_table_.clear();
            in_flight_bits_.clear();
        }
    }

    /* Configure a MoE layer's descriptor & allocate (or attach) its unified-memory hot slot pool. */
    int configure_layer(
        uint32_t layer_id,
        const BeExpertDescriptor& desc,
        uint32_t gpu_slots,
        uint8_t* external_uma_pool = nullptr
    ) {
        if (layer_id >= num_layers_ || desc.num_experts == 0u || desc.num_experts > max_experts_ || gpu_slots == 0u) {
            return -EINVAL;
        }
        std::lock_guard<std::mutex> lk(mu_);
        LayerPool& lp = layers_[layer_id];
        if (lp.owns_pool && lp.pool_base) {
            free(lp.pool_base);
            lp.pool_base = nullptr;
            lp.owns_pool = false;
        }
        lp.layer_id    = layer_id;
        lp.num_experts = desc.num_experts;
        lp.num_slots   = std::min(gpu_slots, desc.num_experts);
        lp.slot_stride = (desc.total_bytes_per_expert + 63ULL) & ~63ULL;
        lp.desc        = desc;
        lp.gdsf_clock  = 0.0;

        const size_t total_bytes = static_cast<size_t>(lp.num_slots) * static_cast<size_t>(lp.slot_stride);
        if (external_uma_pool) {
            lp.pool_base = external_uma_pool;
            lp.owns_pool = false;
        } else {
            void* raw = nullptr;
            size_t alloc_sz = (total_bytes + 4095u) & ~size_t(4095u);
            if (alloc_sz == 0u) alloc_sz = 4096u;
            if (posix_memalign(&raw, 4096u, alloc_sz) != 0 || !raw) return -ENOMEM;
            memset(raw, 0, alloc_sz);
            lp.pool_base = static_cast<uint8_t*>(raw);
            lp.owns_pool = true;
        }

        lp.slots.assign(lp.num_slots, HotSlot{});
        for (uint32_t s = 0u; s < lp.num_slots; ++s) {
            lp.slots[s].uma_ptr = lp.pool_base + static_cast<size_t>(s) * static_cast<size_t>(lp.slot_stride);
        }
        return 0;
    }

    /*
     * Eagerly register router projection during model build so L+1 / L+2 lookahead
     * fires from decode token 0!
     */
    int register_router(uint32_t layer_id, const BeRouterProjection& proj) {
        if (layer_id >= num_layers_) return -EINVAL;
        std::lock_guard<std::mutex> lk(mu_);
        layers_[layer_id].router     = proj;
        layers_[layer_id].has_router = (proj.kind != BE_LOOKAHEAD_MARKOV_FALLBACK &&
                                        proj.num_experts > 0u && proj.hidden_dim > 0u &&
                                        !proj.weight.empty());
        return 0;
    }

    /* O(1) dense lookup: returns hot slot index >= 0 or -1 if not resident. */
    int32_t lookup_slot_fast(uint32_t layer_id, uint32_t expert_id) const {
        if (layer_id >= num_layers_ || expert_id >= max_experts_) return -1;
        return slot_table_[dense_idx(layer_id, expert_id)];
    }

    bool is_in_flight(uint32_t layer_id, uint32_t expert_id) const {
        if (layer_id >= num_layers_ || expert_id >= max_experts_) return false;
        size_t idx = dense_idx(layer_id, expert_id);
        return ((in_flight_bits_[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0ULL;
    }

    uint8_t* slot_ptr(uint32_t layer_id, int32_t slot_idx) const {
        if (layer_id >= num_layers_ || slot_idx < 0 ||
            static_cast<uint32_t>(slot_idx) >= layers_[layer_id].num_slots) return nullptr;
        return layers_[layer_id].slots[static_cast<size_t>(slot_idx)].uma_ptr;
    }

    /*
     * Predict & dispatch async L+1 and/or L+2 lookahead prefetches from current layer's hidden
     * state (and/or current active experts for Markov fallback). Fires from decode token 0!
     */
    uint32_t predict_and_prefetch_lookahead(
        uint32_t current_layer,
        const float* hidden_state,
        const uint32_t* current_experts,
        size_t n_current_experts,
        uint32_t target_layer,
        uint32_t top_n,
        bool use_wtinylfu_admission = false
    ) {
        if (target_layer >= num_layers_ || top_n == 0u) return 0u;
        uint32_t predicted[64];
        const uint32_t want = std::min<uint32_t>(top_n, 64u);
        uint32_t got = 0u;

        {
            std::lock_guard<std::mutex> lk(mu_);
            const LayerPool& tlp = layers_[target_layer];
            if (tlp.has_router && hidden_state) {
                got = be_eval_router_lookahead(tlp.router, hidden_state, want, predicted);
                ++stats_.router_lookahead_calls;
            } else if (current_experts && n_current_experts > 0u) {
                got = markov_.predict(current_layer, current_experts, n_current_experts, target_layer, want, predicted);
                ++stats_.markov_fallback_calls;
            }
        }
        if (got == 0u) return 0u;
        return enqueue_prefetch(target_layer, predicted, got, use_wtinylfu_admission);
    }

    /* Update online cross-layer Markov table (L -> L+1 / L+2). */
    void observe_transition(
        uint32_t src_layer,
        const uint32_t* src_experts,
        size_t n_src,
        uint32_t dst_layer,
        const uint32_t* dst_experts,
        size_t n_dst
    ) {
        std::lock_guard<std::mutex> lk(mu_);
        markov_.observe(src_layer, src_experts, n_src, dst_layer, dst_experts, n_dst);
    }

    /* Enqueue async background prefetch for specific (layer, experts[]) with in_flight dedup. */
    uint32_t enqueue_prefetch(
        uint32_t layer_id,
        const uint32_t* expert_ids,
        size_t n_experts,
        bool use_wtinylfu_admission = true
    ) {
        if (layer_id >= num_layers_ || !expert_ids || n_experts == 0u) return 0u;
        std::vector<std::pair<uint32_t, int32_t>> reserved;
        reserved.reserve(n_experts);

        {
            std::lock_guard<std::mutex> lk(mu_);
            LayerPool& lp = layers_[layer_id];
            if (lp.num_slots == 0u) return 0u;
            for (size_t i = 0u; i < n_experts; ++i) {
                uint32_t e = expert_ids[i];
                if (e >= lp.num_experts) continue;
                size_t didx = dense_idx(layer_id, e);
                if (slot_table_[didx] >= 0) {
                    ++stats_.prefetch_skipped_resident;
                    continue;
                }
                if (get_in_flight_locked(didx)) {
                    ++stats_.prefetch_skipped_inflight;
                    continue;
                }
                int32_t slot = allocate_or_evict_locked(lp, e, use_wtinylfu_admission);
                if (slot < 0) continue;
                set_in_flight_locked(didx, true);
                lp.slots[static_cast<size_t>(slot)].expert_id = static_cast<int32_t>(e);
                lp.slots[static_cast<size_t>(slot)].loading   = true;
                lp.slots[static_cast<size_t>(slot)].valid     = false;
                reserved.push_back({e, slot});
                ++stats_.prefetch_issued;
            }
        }

        if (reserved.empty()) return 0u;
        {
            std::lock_guard<std::mutex> plk(pf_mu_);
            pf_queue_.push(PrefetchTask{layer_id, reserved});
        }
        pf_cv_.notify_one();
        return static_cast<uint32_t>(reserved.size());
    }

    /*
     * Foreground demand acquire for Layer `layer_id` experts:
     *  - O(1) resident hits -> immediately pinned
     *  - Active `in_flight` experts -> awaits prefetch completion (ZERO duplicate NVMe reads!)
     *  - Cold misses -> batched into ONE coalesced parallel `pread` via `BeExpertIoPool`
     * Caller MUST call `release_experts(layer_id, expert_ids, n)` after compute.
     */
    int acquire_experts(
        uint32_t layer_id,
        const uint32_t* expert_ids,
        size_t n_experts,
        int32_t* out_slots,
        uint8_t** out_ptrs = nullptr
    ) {
        if (layer_id >= num_layers_ || !expert_ids || !out_slots || n_experts == 0u) return -EINVAL;

        /* Deduplicate requested expert_ids for this call while preserving caller order */
        std::vector<uint32_t> unique_req;
        unique_req.reserve(n_experts);
        for (size_t i = 0u; i < n_experts; ++i) {
            uint32_t e = expert_ids[i];
            if (std::find(unique_req.begin(), unique_req.end(), e) == unique_req.end()) {
                unique_req.push_back(e);
            }
        }

        struct LoadItem { uint32_t expert_id; int32_t slot_idx; uint8_t* dst_ptr; };
        std::vector<LoadItem> to_load;
        to_load.reserve(unique_req.size());

        {
            std::unique_lock<std::mutex> lk(mu_);
            LayerPool& lp = layers_[layer_id];
            if (lp.num_slots < unique_req.size()) return -ENOSPC;

            for (uint32_t e : unique_req) {
                if (e >= lp.num_experts) return -EINVAL;
                size_t didx = dense_idx(layer_id, e);

                /* If an async prefetch is already loading this expert, await it instead of re-reading! */
                if (get_in_flight_locked(didx)) {
                    ++stats_.in_flight_dedup_hits;
                    in_flight_cv_.wait(lk, [this, didx]() { return !get_in_flight_locked(didx); });
                }

                int32_t s = slot_table_[didx];
                if (s >= 0) {
                    ++stats_.cache_hits;
                    touch_slot_locked(lp, s, e);
                    lp.slots[static_cast<size_t>(s)].pin_count += 1u;
                } else {
                    /* Cold miss: allocate/evict slot, pin immediately, mark in_flight */
                    int32_t ns = allocate_or_evict_locked(lp, e, /*allow_wtinylfu_reject=*/false);
                    if (ns < 0) return -ENOSPC;
                    ++stats_.cache_misses;
                    set_in_flight_locked(didx, true);
                    HotSlot& hs = lp.slots[static_cast<size_t>(ns)];
                    hs.expert_id = static_cast<int32_t>(e);
                    hs.loading   = true;
                    hs.valid     = false;
                    hs.pin_count += 1u;
                    to_load.push_back(LoadItem{e, ns, hs.uma_ptr});
                }
            }
        }

        /* Execute all foreground cold misses in ONE coalesced parallel NVMe batch */
        int io_rc = 0;
        if (!to_load.empty()) {
            std::vector<BeExpertReadJob> jobs;
            jobs.reserve(to_load.size() * BE_EXPERT_MAX_COMPONENTS);
            BeExpertDescriptor desc_copy{};
            {
                std::lock_guard<std::mutex> lk(mu_);
                desc_copy = layers_[layer_id].desc;
            }
            for (const auto& kv : to_load) {
                BeExpertReadJob tmp[BE_EXPERT_MAX_COMPONENTS * 2u];
                uint32_t nj = be_expert_resolve_read_jobs(
                    &desc_copy, kv.expert_id, fd_cache_->raw_fds(), fd_cache_->size(),
                    kv.dst_ptr, tmp, BE_EXPERT_MAX_COMPONENTS * 2u);
                for (uint32_t j = 0u; j < nj; ++j) jobs.push_back(tmp[j]);
            }

            BeExpertIoStats ist{};
            io_rc = io_pool_->read_stacked_parallel(jobs.data(), jobs.size(), &ist, coalesce_gap_bytes_);

            {
                std::lock_guard<std::mutex> lk(mu_);
                LayerPool& lp = layers_[layer_id];
                stats_.bytes_read         += ist.bytes_read;
                stats_.logical_bytes_read += ist.logical_bytes;
                stats_.syscalls           += ist.syscalls;
                for (const auto& kv : to_load) {
                    size_t didx = dense_idx(layer_id, kv.expert_id);
                    HotSlot& hs = lp.slots[static_cast<size_t>(kv.slot_idx)];
                    hs.loading = false;
                    if (io_rc == 0) {
                        hs.valid     = true;
                        hs.byte_size = lp.desc.total_bytes_per_expert;
                        slot_table_[didx] = kv.slot_idx;
                        touch_slot_locked(lp, kv.slot_idx, kv.expert_id);
                    } else {
                        hs.expert_id = -1;
                        hs.valid     = false;
                        if (hs.pin_count > 0u) hs.pin_count -= 1u;
                    }
                    set_in_flight_locked(didx, false);
                }
            }
            in_flight_cv_.notify_all();
        }

        if (io_rc != 0) {
            /* Release any slots pinned from hits before returning error */
            std::lock_guard<std::mutex> lk(mu_);
            LayerPool& lp = layers_[layer_id];
            for (uint32_t e : unique_req) {
                int32_t s = slot_table_[dense_idx(layer_id, e)];
                if (s >= 0 && lp.slots[static_cast<size_t>(s)].pin_count > 0u) {
                    lp.slots[static_cast<size_t>(s)].pin_count -= 1u;
                }
            }
            return io_rc;
        }

        /* Fill caller output slot indices & UMA pointers */
        {
            std::lock_guard<std::mutex> lk(mu_);
            LayerPool& lp = layers_[layer_id];
            for (size_t i = 0u; i < n_experts; ++i) {
                int32_t s = slot_table_[dense_idx(layer_id, expert_ids[i])];
                out_slots[i] = s;
                if (out_ptrs) out_ptrs[i] = (s >= 0) ? lp.slots[static_cast<size_t>(s)].uma_ptr : nullptr;
            }
        }
        return 0;
    }

    void release_experts(uint32_t layer_id, const uint32_t* expert_ids, size_t n_experts) {
        if (layer_id >= num_layers_ || !expert_ids || n_experts == 0u) return;
        std::vector<uint32_t> unique_req;
        unique_req.reserve(n_experts);
        for (size_t i = 0u; i < n_experts; ++i) {
            if (std::find(unique_req.begin(), unique_req.end(), expert_ids[i]) == unique_req.end()) {
                unique_req.push_back(expert_ids[i]);
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        LayerPool& lp = layers_[layer_id];
        for (uint32_t e : unique_req) {
            if (e >= lp.num_experts) continue;
            int32_t s = slot_table_[dense_idx(layer_id, e)];
            if (s >= 0 && lp.slots[static_cast<size_t>(s)].pin_count > 0u) {
                lp.slots[static_cast<size_t>(s)].pin_count -= 1u;
            }
        }
    }

    /* Block until all currently queued background prefetches finish. */
    void wait_all_prefetches() {
        std::unique_lock<std::mutex> lk(pf_mu_);
        pf_idle_cv_.wait(lk, [this]() { return pf_queue_.empty() && !pf_busy_; });
    }

    BeExpertStoreStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    const BeWTinyLfuSketch& sketch() const { return sketch_; }

private:
    struct PrefetchTask {
        uint32_t layer_id = 0u;
        std::vector<std::pair<uint32_t, int32_t>> reserved;
    };

    inline size_t dense_idx(uint32_t layer_id, uint32_t expert_id) const {
        return static_cast<size_t>(layer_id) * max_experts_ + expert_id;
    }

    inline uint64_t sketch_key(uint32_t layer_id, uint32_t expert_id) const {
        return (static_cast<uint64_t>(layer_id) << 32u) | static_cast<uint64_t>(expert_id);
    }

    inline bool get_in_flight_locked(size_t didx) const {
        return ((in_flight_bits_[didx >> 6u] >> (didx & 63u)) & 1ULL) != 0ULL;
    }

    inline void set_in_flight_locked(size_t didx, bool v) {
        if (v) in_flight_bits_[didx >> 6u] |= (1ULL << (didx & 63u));
        else   in_flight_bits_[didx >> 6u] &= ~(1ULL << (didx & 63u));
    }

    void touch_slot_locked(LayerPool& lp, int32_t slot_idx, uint32_t expert_id) {
        uint64_t sk = sketch_key(lp.layer_id, expert_id);
        sketch_.increment(sk);
        uint8_t freq = sketch_.estimate(sk);
        if (freq == 0u) freq = 1u;

        HotSlot& hs = lp.slots[static_cast<size_t>(slot_idx)];
        double norm_sz = std::max(1.0, static_cast<double>(hs.byte_size ? hs.byte_size : lp.desc.total_bytes_per_expert) / 65536.0);
        hs.gdsf_priority = lp.gdsf_clock + (static_cast<double>(freq) / norm_sz);
        hs.last_tick     = ++tick_;
    }

    /* Find an empty slot or evict lowest-GDSF unpinned slot (optionally filtered by W-TinyLFU). */
    int32_t allocate_or_evict_locked(LayerPool& lp, uint32_t cand_expert, bool allow_wtinylfu_reject) {
        /* 1. Prefer any completely free slot first */
        for (uint32_t s = 0u; s < lp.num_slots; ++s) {
            const HotSlot& hs = lp.slots[s];
            if (!hs.valid && !hs.loading && hs.pin_count == 0u) {
                return static_cast<int32_t>(s);
            }
        }

        /* 2. Find minimum-GDSF unpinned, non-loading victim */
        int32_t victim = -1;
        double min_prio = std::numeric_limits<double>::infinity();
        uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
        for (uint32_t s = 0u; s < lp.num_slots; ++s) {
            const HotSlot& hs = lp.slots[s];
            if (hs.pin_count > 0u || hs.loading) continue;
            if (hs.gdsf_priority < min_prio ||
                (hs.gdsf_priority == min_prio && hs.last_tick < oldest_tick)) {
                min_prio    = hs.gdsf_priority;
                oldest_tick = hs.last_tick;
                victim      = static_cast<int32_t>(s);
            }
        }
        if (victim < 0) return -1;

        HotSlot& vs = lp.slots[static_cast<size_t>(victim)];
        if (allow_wtinylfu_reject && vs.valid && vs.expert_id >= 0) {
            uint64_t cand_sk = sketch_key(lp.layer_id, cand_expert);
            uint64_t vict_sk = sketch_key(lp.layer_id, static_cast<uint32_t>(vs.expert_id));
            sketch_.increment(cand_sk);
            uint8_t f_cand = sketch_.estimate(cand_sk);
            uint8_t f_vict = sketch_.estimate(vict_sk);
            if (f_cand < f_vict) {
                ++stats_.prefetch_rejected_wtinylfu;
                return -1;
            }
        }

        /* Evict victim and advance GDSF inflation clock */
        if (vs.valid && vs.expert_id >= 0) {
            size_t vdidx = dense_idx(lp.layer_id, static_cast<uint32_t>(vs.expert_id));
            if (slot_table_[vdidx] == victim) slot_table_[vdidx] = -1;
            lp.gdsf_clock = vs.gdsf_priority;
            ++stats_.evictions;
        }
        vs.valid     = false;
        vs.expert_id = -1;
        return victim;
    }

    void prefetch_loop() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (true) {
            PrefetchTask task;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [this]() { return stop_prefetch_ || !pf_queue_.empty(); });
                if (stop_prefetch_ && pf_queue_.empty()) break;
                task = std::move(pf_queue_.front());
                pf_queue_.pop();
                pf_busy_ = true;
            }

            BeExpertDescriptor desc_copy{};
            std::vector<BeExpertReadJob> jobs;
            jobs.reserve(task.reserved.size() * BE_EXPERT_MAX_COMPONENTS);
            {
                std::lock_guard<std::mutex> lk(mu_);
                desc_copy = layers_[task.layer_id].desc;
                for (const auto& kv : task.reserved) {
                    uint8_t* dst = layers_[task.layer_id].slots[static_cast<size_t>(kv.second)].uma_ptr;
                    BeExpertReadJob tmp[BE_EXPERT_MAX_COMPONENTS * 2u];
                    uint32_t nj = be_expert_resolve_read_jobs(
                        &desc_copy, kv.first, fd_cache_->raw_fds(), fd_cache_->size(),
                        dst, tmp, BE_EXPERT_MAX_COMPONENTS * 2u);
                    for (uint32_t j = 0u; j < nj; ++j) jobs.push_back(tmp[j]);
                }
            }

            BeExpertIoStats ist{};
            int rc = io_pool_->read_stacked_parallel(jobs.data(), jobs.size(), &ist, coalesce_gap_bytes_);

            {
                std::lock_guard<std::mutex> lk(mu_);
                LayerPool& lp = layers_[task.layer_id];
                stats_.bytes_read         += ist.bytes_read;
                stats_.logical_bytes_read += ist.logical_bytes;
                stats_.syscalls           += ist.syscalls;
                for (const auto& kv : task.reserved) {
                    size_t didx = dense_idx(task.layer_id, kv.first);
                    HotSlot& hs = lp.slots[static_cast<size_t>(kv.second)];
                    hs.loading = false;
                    if (rc == 0) {
                        hs.valid     = true;
                        hs.byte_size = lp.desc.total_bytes_per_expert;
                        slot_table_[didx] = kv.second;
                        touch_slot_locked(lp, kv.second, kv.first);
                        ++stats_.prefetch_completed;
                    } else {
                        hs.valid     = false;
                        hs.expert_id = -1;
                    }
                    set_in_flight_locked(didx, false);
                }
            }
            in_flight_cv_.notify_all();

            {
                std::lock_guard<std::mutex> lk(pf_mu_);
                pf_busy_ = false;
            }
            pf_idle_cv_.notify_all();
        }
    }

    uint32_t num_layers_ = 0u;
    uint32_t max_experts_ = 0u;
    uint32_t coalesce_gap_bytes_ = BE_EXPERT_DEFAULT_COALESCE_B;
    BeExpertIoPool* io_pool_ = nullptr;
    BeShardFdCache* fd_cache_ = nullptr;

    mutable std::mutex mu_;
    std::condition_variable in_flight_cv_;
    std::vector<LayerPool> layers_;
    std::vector<int32_t> slot_table_;
    std::vector<uint64_t> in_flight_bits_;
    BeWTinyLfuSketch sketch_;
    BeMarkovTransitionTable markov_;
    BeExpertStoreStats stats_{};
    uint64_t tick_ = 0ULL;

    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::condition_variable pf_idle_cv_;
    std::queue<PrefetchTask> pf_queue_;
    bool stop_prefetch_ = false;
    bool pf_busy_ = false;
    std::thread prefetch_thread_;
};

#endif /* __cplusplus */

#endif /* BLOODENGINE_EXPERT_OFFLOAD_H */
