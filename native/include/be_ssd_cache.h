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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BE_SSD_NONE           0xFFFFFFFFu
#define BE_SSD_ALIGN          4096u
#define BE_SSD_IO_CHUNK       (4u << 20) /* Fixed 4 MiB mmap bounce window — O(1) RAM ceiling! */
#define BE_SSD_HASH_BUCKETS   512u
#define BE_SSD_HDR_MAGIC      0x31435342u /* 'BSC1' */
#define BE_SSD_HDR_VERSION    3u
#define BE_SSD_BLK_MAGIC      0x314B4242u /* 'BBK1' */
#define BE_SSD_BLK_VERSION    2u
#define BE_SSD_MAN_MAGIC      0x324D5342u /* 'BSM2' */
#define BE_SSD_MAN_VERSION    4u
#define BE_SSD_UNLINK_Q_CAP   64u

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
    if (!c || !c->slots || !iovs || n_iovs == 0u) return -1;
    size_t payload_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) payload_bytes += iovs[i].len;
    if (payload_bytes == 0u) return -1;

    uint64_t total_raw = sizeof(be_ssd_entry_hdr_t) + payload_bytes;
    uint64_t aligned = be_ssd_align_up(total_raw);
    if (aligned > c->budget_bytes) return -2;

    uint32_t slot_idx = be_ssd_find_by_key(c, key_hash);
    if (slot_idx != BE_SSD_NONE) {
        be_ssd_hash_remove(c, slot_idx);
        be_ssd_unlink_lru(c, slot_idx);
        if (c->used_bytes >= c->slots[slot_idx].aligned_bytes) c->used_bytes -= c->slots[slot_idx].aligned_bytes;
        else c->used_bytes = 0;
        if (c->active_entries > 0) c->active_entries--;
        c->slots[slot_idx].active = 0;
        c->recycled_slabs++;
    }

    if (c->used_bytes + aligned > c->budget_bytes) {
        uint64_t target = (c->low_watermark_bytes > aligned) ? (c->low_watermark_bytes - aligned) : 0ULL;
        while (c->used_bytes + aligned > c->budget_bytes || (c->used_bytes > target && c->active_entries > 0)) {
            int keep = (slot_idx == BE_SSD_NONE);
            uint32_t evicted = be_ssd_evict_one_oldest(c, keep);
            if (evicted == BE_SSD_NONE) break;
            if (keep) slot_idx = evicted;
            if (c->used_bytes + aligned <= c->low_watermark_bytes) break;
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

    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, (uint64_t)payload_bytes);
    for (size_t i = 0u; i < n_iovs; ++i) {
        if (iovs[i].ptr && iovs[i].len > 0u) be_ssd_sum_128_update(&sum, iovs[i].ptr, iovs[i].len);
    }

    be_ssd_entry_hdr_t hdr;
    hdr.magic = BE_SSD_HDR_MAGIC;
    hdr.version = BE_SSD_HDR_VERSION;
    hdr.key_hash = key_hash;
    hdr.parent_hash = parent_hash;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    be_ssd_sum_128_final(&sum, &hdr.payload_sum_lo, &hdr.payload_sum_hi);
    hdr.model_tag = model_tag;
    hdr.token_hash_lo = token_hash_lo;
    hdr.token_hash_hi = token_hash_hi;
    hdr.token_count = token_count;
    hdr.reserved = 0u;

    char spath[576];
    be_ssd_slot_path(c, slot_idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 1, (int)c->use_direct_io);
    if (fd < 0) { be_ssd_return_slot_free(c, slot_idx); return -5; }

    uint64_t written_aligned = 0u;
    int rc = be_ssd_stream_write_iov(c, fd, &hdr, sizeof(hdr), iovs, n_iovs, &written_aligned);
    if (rc != 0) { close(fd); be_ssd_return_slot_free(c, slot_idx); return rc; }
    { int tr_rc = ftruncate(fd, (off_t)written_aligned); (void)tr_rc; }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);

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
    be_ssd_hash_insert(c, slot_idx);
    be_ssd_push_head(c, slot_idx);
    c->used_bytes += written_aligned;
    c->active_entries++;
    be_ssd_save_manifest(c);
    return 0;
}

/* Zero-Concat Scatter/Gather Direct-I/O Get (streams straight into GPU StorageModeShared via 4 MiB mmap bounce!) */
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
    size_t cap_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) cap_bytes += iovs[i].len;
    if (s->payload_bytes > cap_bytes || s->aligned_bytes < sizeof(be_ssd_entry_hdr_t) + s->payload_bytes) {
        c->misses++; return -2;
    }

    char spath[576];
    be_ssd_slot_path(c, idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 0, (int)c->use_direct_io);
    if (fd < 0) { c->misses++; return 1; }

    be_ssd_entry_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    uint64_t chk1 = 0u, chk2 = 0u;
    int rc = be_ssd_stream_read_iov(c, fd, s->aligned_bytes, &hdr, sizeof(hdr), iovs, n_iovs, s->payload_bytes, &chk1, &chk2);
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rc != 0) { c->misses++; return rc; }

    if (hdr.magic != BE_SSD_HDR_MAGIC || hdr.version != BE_SSD_HDR_VERSION ||
        hdr.key_hash != key_hash || hdr.payload_bytes != s->payload_bytes ||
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

/* MFlashKV Content-Addressed Immutable 4K-Token Block Delta Put (writes ONCE per unique 4K block, 0 concat!) */
static inline int be_ssd_block_put_iov(
    be_ssd_cache_t *c, uint64_t block_hash, uint64_t model_tag,
    const be_ssd_iov_t *iovs, size_t n_iovs)
{
    if (!c || !iovs || n_iovs == 0u) return -1;
    char bpath[592];
    be_ssd_block_path(c, block_hash, bpath, sizeof(bpath));
    FILE *old = fopen(bpath, "rb");
    if (old) {
        uint32_t head[2] = { 0u, 0u };
        const int same = fread(head, sizeof(head), 1, old) == 1 && head[0] == BE_SSD_BLK_MAGIC && head[1] == BE_SSD_BLK_VERSION;
        fclose(old);
        if (same) return 0; /* Content-addressed deduplication: already persisted on SSD! A block of another version is replaced. */
    }
    size_t payload_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) payload_bytes += iovs[i].len;
    if (payload_bytes == 0u) return -1;
    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, (uint64_t)payload_bytes);
    for (size_t i = 0u; i < n_iovs; ++i) {
        if (iovs[i].ptr && iovs[i].len > 0u) be_ssd_sum_128_update(&sum, iovs[i].ptr, iovs[i].len);
    }
    be_ssd_blk_hdr_t bh;
    bh.magic = BE_SSD_BLK_MAGIC;
    bh.version = BE_SSD_BLK_VERSION;
    bh.block_hash = block_hash;
    bh.model_tag = model_tag;
    bh.payload_bytes = (uint64_t)payload_bytes;
    be_ssd_sum_128_final(&sum, &bh.payload_sum_lo, &bh.payload_sum_hi);
    bh.reserved = 0u;

    char tpath[608];
    snprintf(tpath, sizeof(tpath), "%s.tmp", bpath);
    int fd = be_ssd_open_direct(tpath, 1, (int)c->use_direct_io);
    if (fd < 0) return -5;
    uint64_t written_aligned = 0u;
    int rc = be_ssd_stream_write_iov(c, fd, &bh, sizeof(bh), iovs, n_iovs, &written_aligned);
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

/* MFlashKV Content-Addressed 4K-Token Block Delta Direct-pread Get (zero concat straight into GPU KV slices!) */
static inline int be_ssd_block_get_iov(
    be_ssd_cache_t *c, uint64_t block_hash, uint64_t expected_model_tag,
    const be_ssd_iov_t *iovs, size_t n_iovs)
{
    if (!c || !iovs || n_iovs == 0u) return -1;
    size_t want_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) want_bytes += iovs[i].len;
    if (want_bytes == 0u) return -1;
    char bpath[592];
    be_ssd_block_path(c, block_hash, bpath, sizeof(bpath));
    int fd = be_ssd_open_direct(bpath, 0, (int)c->use_direct_io);
    if (fd < 0) return 1;
    uint64_t aligned = be_ssd_align_up(sizeof(be_ssd_blk_hdr_t) + want_bytes);
    be_ssd_blk_hdr_t bh;
    memset(&bh, 0, sizeof(bh));
    uint64_t chk1 = 0u, chk2 = 0u;
    int rc = be_ssd_stream_read_iov(c, fd, aligned, &bh, sizeof(bh), iovs, n_iovs, (uint64_t)want_bytes, &chk1, &chk2);
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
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
