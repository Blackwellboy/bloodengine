/*
 * be_ssd_cache.h — High-Efficiency O(1) Hash-Indexed Oldest-Cache Evicting Direct-I/O SSD Cache
 *                  for BOTH macOS (F_NOCACHE + F_RDAHEAD=0) and Linux (O_DIRECT + fadvise).
 *
 * Design highlights:
 *   1. Zero OS page-cache pollution on macOS (F_NOCACHE, F_RDAHEAD=0) & Linux (O_DIRECT,
 *      posix_fadvise(DONTNEED)), with a reusable 4096-byte aligned scratch buffer (zero per-call
 *      posix_memalign/free churn on hot puts/gets).
 *   2. O(1) FNV hash-bucket lookup + O(1) intrusive doubly-linked LRU list (head = newest,
 *      tail = oldest) over a flat contiguous slot array — zero O(N) scans, zero directory readdir().
 *   3. Safe in-place NVMe slab recycling with ftruncate(fd, aligned) + slot leak protection on
 *      I/O error so recycled slabs never retain stale tail bytes or leak slot indices.
 *   4. Low-watermark batch eviction (default 85% of budget) + prefix-parent age protection.
 *   5. FNV-1a 64-bit checksum + magic/version header validation on every load.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BE_SSD_NONE         0xFFFFFFFFu
#define BE_SSD_ALIGN        4096u
#define BE_SSD_HASH_BUCKETS 512u
#define BE_SSD_HDR_MAGIC    0x31435342u /* 'BSC1' */
#define BE_SSD_HDR_VERSION  2u
#define BE_SSD_MAN_MAGIC    0x324D5342u /* 'BSM2' */
#define BE_SSD_MAN_VERSION  3u

typedef struct be_ssd_slot_meta {
    uint64_t key_hash;
    uint64_t parent_hash;
    uint64_t payload_fnv1a;
    uint64_t payload_hash2;  /* Independent 64-bit digest (paired with payload_fnv1a = 128-bit check) */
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
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t recycled_slabs;
    uint64_t checksum_rejects;
} be_ssd_cache_t;

typedef struct be_ssd_entry_hdr {
    uint32_t magic;
    uint32_t version;
    uint64_t key_hash;
    uint64_t parent_hash;
    uint64_t payload_bytes;
    uint64_t payload_fnv1a;
    uint64_t payload_hash2;
    uint64_t model_tag;
    uint64_t token_hash_lo;
    uint64_t token_hash_hi;
    uint32_t token_count;
    uint32_t reserved;
} be_ssd_entry_hdr_t;

static inline uint64_t be_ssd_fnv1a_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t be_ssd_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

/* Independent 64-bit SplitMix/wyhash-style avalanche digest paired with FNV-1a for 128-bit integrity. */
static inline uint64_t be_ssd_mix_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h1 = 0x9E3779B97F4A7C15ULL ^ (uint64_t)len;
    uint64_t h2 = 0xBF58476D1CE4E5B9ULL + ((uint64_t)len * 0x94D049BB133111EBULL);
    size_t i = 0;
    while (i + 8u <= len) {
        uint64_t v = 0;
        memcpy(&v, p + i, 8u);
        v *= 0xBF58476D1CE4E5B9ULL;
        v = be_ssd_rotl64(v, 31u);
        v *= 0x94D049BB133111EBULL;
        h1 ^= v;
        h1 = be_ssd_rotl64(h1, 27u) * 5ULL + 0x52DCE729ULL;
        h2 ^= (v + h1);
        h2 = be_ssd_rotl64(h2, 33u) * 0xFF51AFD7ED558CCDULL;
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0;
        for (size_t j = 0; j < len - i; ++j) tail |= ((uint64_t)p[i + j]) << (j * 8u);
        h1 ^= tail * 0xBF58476D1CE4E5B9ULL;
        h2 ^= be_ssd_rotl64(tail, 23u) * 0x94D049BB133111EBULL;
    }
    uint64_t z = h1 ^ be_ssd_rotl64(h2, 17u) ^ (uint64_t)len;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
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

static inline void be_ssd_manifest_path(const be_ssd_cache_t *c, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/manifest.bin", c->dir_path);
}

static inline void *be_ssd_ensure_io_buf(be_ssd_cache_t *c, size_t need_bytes) {
    if (!c || need_bytes == 0) return NULL;
    if (c->io_buf && c->io_buf_cap >= need_bytes) return c->io_buf;
    void *nb = NULL;
    if (posix_memalign(&nb, BE_SSD_ALIGN, need_bytes) != 0 || !nb) return NULL;
    free(c->io_buf);
    c->io_buf = nb;
    c->io_buf_cap = need_bytes;
    return c->io_buf;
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
            c->slots[cur].next = c->free_head;
            c->free_head = cur;
            return cur;
        }
        cur = c->slots[cur].prev;
    }
    return BE_SSD_NONE;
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
                        c->slots[i].pinned = 0u; /* Clear stale pinned flags on cold open so crash cannot wedge eviction */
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
    if (c->slots) {
        be_ssd_save_manifest(c);
        free(c->slots);
        c->slots = NULL;
    }
    if (c->io_buf) {
        free(c->io_buf);
        c->io_buf = NULL;
        c->io_buf_cap = 0;
    }
}

/* Store 4K-aligned Direct-I/O payload with 128-bit digest + model/token-prefix tag verification,
 * O(1) oldest eviction, ftruncate slab hygiene & zero leaks. */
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
    if (!c || !c->slots || !payload || payload_bytes == 0) return -1;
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

    void *abuf = be_ssd_ensure_io_buf(c, (size_t)aligned);
    if (!abuf) { be_ssd_return_slot_free(c, slot_idx); return -4; }
    if ((size_t)aligned > total_raw) {
        memset((uint8_t *)abuf + total_raw, 0, (size_t)(aligned - total_raw));
    }

    be_ssd_entry_hdr_t hdr;
    hdr.magic = BE_SSD_HDR_MAGIC;
    hdr.version = BE_SSD_HDR_VERSION;
    hdr.key_hash = key_hash;
    hdr.parent_hash = parent_hash;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    hdr.payload_fnv1a = be_ssd_fnv1a_64(payload, payload_bytes);
    hdr.payload_hash2 = be_ssd_mix_64(payload, payload_bytes);
    hdr.model_tag = model_tag;
    hdr.token_hash_lo = token_hash_lo;
    hdr.token_hash_hi = token_hash_hi;
    hdr.token_count = token_count;
    hdr.reserved = 0u;
    memcpy(abuf, &hdr, sizeof(hdr));
    memcpy((uint8_t *)abuf + sizeof(hdr), payload, payload_bytes);

    char spath[576];
    be_ssd_slot_path(c, slot_idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 1, (int)c->use_direct_io);
    if (fd < 0) { be_ssd_return_slot_free(c, slot_idx); return -5; }

    size_t written = 0;
    while (written < (size_t)aligned) {
        ssize_t n = pwrite(fd, (const uint8_t *)abuf + written, (size_t)aligned - written, (off_t)written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { close(fd); be_ssd_return_slot_free(c, slot_idx); return -6; }
        written += (size_t)n;
    }
    /* Truncate recycled slab so smaller entries never leave stale tail bytes on disk. */
    { int tr_rc = ftruncate(fd, (off_t)aligned); (void)tr_rc; }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);

    c->tick++;
    be_ssd_slot_meta_t *s = &c->slots[slot_idx];
    s->slot_id = slot_idx;
    s->key_hash = key_hash;
    s->parent_hash = parent_hash;
    s->payload_fnv1a = hdr.payload_fnv1a;
    s->payload_hash2 = hdr.payload_hash2;
    s->model_tag = model_tag;
    s->token_hash_lo = token_hash_lo;
    s->token_hash_hi = token_hash_hi;
    s->payload_bytes = (uint64_t)payload_bytes;
    s->aligned_bytes = aligned;
    s->last_tick = c->tick;
    s->pinned = pinned ? 1u : 0u;
    s->active = 1u;
    s->token_count = token_count;
    be_ssd_hash_insert(c, slot_idx);
    be_ssd_push_head(c, slot_idx);
    c->used_bytes += aligned;
    c->active_entries++;
    be_ssd_save_manifest(c);
    return 0;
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
    if (!c || !c->slots || !out_payload) return -1;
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
    if (s->payload_bytes > max_payload_bytes || s->aligned_bytes < sizeof(be_ssd_entry_hdr_t) + s->payload_bytes) {
        c->misses++; return -2;
    }

    void *abuf = be_ssd_ensure_io_buf(c, (size_t)s->aligned_bytes);
    if (!abuf) return -3;

    char spath[576];
    be_ssd_slot_path(c, idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 0, (int)c->use_direct_io);
    if (fd < 0) { c->misses++; return 1; }

    size_t got = 0;
    while (got < (size_t)s->aligned_bytes) {
        ssize_t n = pread(fd, (uint8_t *)abuf + got, (size_t)s->aligned_bytes - got, (off_t)got);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        got += (size_t)n;
    }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);

    if (got < sizeof(be_ssd_entry_hdr_t) + (size_t)s->payload_bytes) {
        c->misses++;
        return 1;
    }
    be_ssd_entry_hdr_t hdr;
    memcpy(&hdr, abuf, sizeof(hdr));
    if (hdr.magic != BE_SSD_HDR_MAGIC || hdr.version != BE_SSD_HDR_VERSION ||
        hdr.key_hash != key_hash || hdr.payload_bytes != s->payload_bytes ||
        (expected_model_tag != 0ULL && hdr.model_tag != expected_model_tag) ||
        ((expected_token_hash_lo != 0ULL || expected_token_hash_hi != 0ULL) &&
         (hdr.token_hash_lo != expected_token_hash_lo || hdr.token_hash_hi != expected_token_hash_hi)) ||
        (expected_token_count != 0u && hdr.token_count != expected_token_count)) {
        c->checksum_rejects++;
        c->misses++;
        return -4;
    }
    const uint8_t *pay = (const uint8_t *)abuf + sizeof(hdr);
    uint64_t chk1 = be_ssd_fnv1a_64(pay, (size_t)hdr.payload_bytes);
    uint64_t chk2 = be_ssd_mix_64(pay, (size_t)hdr.payload_bytes);
    if (chk1 != hdr.payload_fnv1a || chk1 != s->payload_fnv1a ||
        chk2 != hdr.payload_hash2 || chk2 != s->payload_hash2) {
        c->checksum_rejects++;
        c->misses++;
        return -4;
    }

    memcpy(out_payload, pay, (size_t)hdr.payload_bytes);
    if (out_bytes) *out_bytes = (size_t)hdr.payload_bytes;
    if (out_token_count) *out_token_count = hdr.token_count;
    be_ssd_touch_slot(c, idx);
    c->hits++;
    return 0;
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

static inline void be_ssd_cache_get_stats(const be_ssd_cache_t *c, be_ssd_cache_stats_t *st) {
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
}

#ifdef __cplusplus
}
#endif
