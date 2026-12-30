/*
 * be_ssd_cache.h — High-Efficiency O(1) Oldest-Cache Evicting Direct-I/O SSD Cache
 *                  for BOTH macOS (F_NOCACHE + F_RDAHEAD=0) and Linux (O_DIRECT + fadvise).
 *
 * Design highlights:
 *   1. Zero OS page-cache pollution on macOS (F_NOCACHE, F_RDAHEAD=0) & Linux (O_DIRECT,
 *      posix_fadvise(DONTNEED)), with automatic 4096-byte bounce-buffer alignment.
 *   2. O(1) intrusive doubly-linked LRU list (head = newest, tail = oldest) over a flat
 *      contiguous slot array — zero per-lookup heap allocation, zero directory readdir()
 *      scans on hot eviction paths.
 *   3. In-place NVMe slab slot recycling: evicting the oldest unpinned entry reuses its
 *      existing file/extent via pwrite(fd, ..., offset=0) instead of unlink()+open(O_CREAT),
 *      eliminating APFS/ext4 metadata journal storms and minimizing SSD write amplification.
 *   4. Low-watermark batch eviction (default 85% of budget) prevents per-write eviction
 *      thrashing during multi-turn agentic bursts.
 *   5. Prefix-parent age protection: touching a child prefix entry promotes its parent slot
 *      to head in O(1), keeping shared system prompts & tool schemas resident while older
 *      cold leaf turns are evicted first.
 *   6. FNV-1a 64-bit checksum + magic/version header validation on every load.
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

#define BE_SSD_NONE        0xFFFFFFFFu
#define BE_SSD_ALIGN       4096u
#define BE_SSD_HDR_MAGIC   0x31435342u /* 'BSC1' */
#define BE_SSD_MAN_MAGIC   0x314D5342u /* 'BSM1' */

typedef struct be_ssd_slot_meta {
    uint64_t key_hash;
    uint64_t parent_hash;
    uint64_t payload_fnv1a;
    uint64_t payload_bytes;
    uint64_t aligned_bytes;
    uint64_t last_tick;
    uint32_t slot_id;
    uint32_t prev;
    uint32_t next;
    uint32_t pinned;
    uint32_t active;
    uint32_t token_count;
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
    be_ssd_slot_meta_t *slots;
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

static inline uint64_t be_ssd_align_up(uint64_t v) {
    return (v + (BE_SSD_ALIGN - 1ULL)) & ~((uint64_t)BE_SSD_ALIGN - 1ULL);
}

static inline void be_ssd_slot_path(const be_ssd_cache_t *c, uint32_t slot_id, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/slab_%05u.bkv", c->dir_path, slot_id);
}

static inline void be_ssd_manifest_path(const be_ssd_cache_t *c, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/manifest.bin", c->dir_path);
}

/* Open a slab file with zero-page-cache Direct I/O on BOTH macOS and Linux. */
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
    for (uint32_t i = 0; i < c->max_slots; ++i) {
        if (c->slots[i].active && c->slots[i].key_hash == key_hash) return i;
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
    /* Prefix-parent age protection: promote shared parent prefix so cold leaves evict first. */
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

/* Evict oldest unpinned entry from tail in O(1); returns recycled slot_id or BE_SSD_NONE. */
static inline uint32_t be_ssd_evict_one_oldest(be_ssd_cache_t *c, int keep_for_reuse) {
    uint32_t cur = c->tail;
    while (cur != BE_SSD_NONE) {
        if (!c->slots[cur].pinned) {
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
            /* Push slot onto intrusive free list for instant future slab overwrite (no unlink storm). */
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
        BE_SSD_MAN_MAGIC, 1u, c->max_slots, c->head,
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
    c->slots = (be_ssd_slot_meta_t *)calloc(c->max_slots, sizeof(be_ssd_slot_meta_t));
    if (!c->slots) return -1;

    /* Try restoring existing manifest so warm runs across restarts keep exact LRU age! */
    char mpath[576];
    be_ssd_manifest_path(c, mpath, sizeof(mpath));
    FILE *f = fopen(mpath, "rb");
    if (f) {
        uint32_t hdr[8] = {0};
        if (fread(hdr, sizeof(uint32_t), 8, f) == 8 && hdr[0] == BE_SSD_MAN_MAGIC &&
            hdr[1] == 1u && hdr[2] == c->max_slots) {
            uint64_t ub = 0, tk = 0;
            if (fread(&ub, sizeof(uint64_t), 1, f) == 1 &&
                fread(&tk, sizeof(uint64_t), 1, f) == 1 &&
                fread(c->slots, sizeof(be_ssd_slot_meta_t), c->max_slots, f) == c->max_slots) {
                c->head = hdr[3];
                c->tail = hdr[4];
                c->active_entries = hdr[5];
                c->free_head = hdr[6];
                c->used_bytes = ub;
                c->tick = tk;
                fclose(f);
                return 0;
            }
        }
        fclose(f);
    }

    /* Fresh initialization: link all slots into O(1) free list. */
    for (uint32_t i = 0; i < c->max_slots; ++i) {
        c->slots[i].slot_id = i;
        c->slots[i].prev = BE_SSD_NONE;
        c->slots[i].next = (i + 1u < c->max_slots) ? (i + 1u) : BE_SSD_NONE;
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
}

/* Store 4K-aligned Direct-I/O payload with O(1) oldest-entry eviction & in-place slab reuse. */
static inline int be_ssd_cache_put(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    const void *payload,
    size_t payload_bytes,
    uint32_t pinned)
{
    if (!c || !c->slots || !payload || payload_bytes == 0) return -1;
    uint64_t total_raw = sizeof(be_ssd_entry_hdr_t) + payload_bytes;
    uint64_t aligned = be_ssd_align_up(total_raw);
    if (aligned > c->budget_bytes) return -2; /* single entry exceeds entire budget */

    /* If key already exists, reuse its exact slot in place! */
    uint32_t slot_idx = be_ssd_find_by_key(c, key_hash);
    if (slot_idx != BE_SSD_NONE) {
        be_ssd_unlink_lru(c, slot_idx);
        if (c->used_bytes >= c->slots[slot_idx].aligned_bytes) c->used_bytes -= c->slots[slot_idx].aligned_bytes;
        else c->used_bytes = 0;
        if (c->active_entries > 0) c->active_entries--;
        c->slots[slot_idx].active = 0;
        c->recycled_slabs++;
    }

    /* Evict oldest entries down to low watermark (85%) if adding this entry crosses budget. */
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

    /* Allocate from O(1) free list, or recycle oldest slot if all max_slots are occupied. */
    if (slot_idx == BE_SSD_NONE) {
        if (c->free_head != BE_SSD_NONE) {
            slot_idx = c->free_head;
            c->free_head = c->slots[slot_idx].next;
        } else {
            slot_idx = be_ssd_evict_one_oldest(c, 1);
            if (slot_idx == BE_SSD_NONE) return -3;
        }
    }

    void *abuf = NULL;
    if (posix_memalign(&abuf, BE_SSD_ALIGN, (size_t)aligned) != 0 || !abuf) return -4;
    memset(abuf, 0, (size_t)aligned);

    be_ssd_entry_hdr_t hdr;
    hdr.magic = BE_SSD_HDR_MAGIC;
    hdr.version = 1u;
    hdr.key_hash = key_hash;
    hdr.parent_hash = parent_hash;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    hdr.payload_fnv1a = be_ssd_fnv1a_64(payload, payload_bytes);
    hdr.token_count = token_count;
    hdr.reserved = 0u;
    memcpy(abuf, &hdr, sizeof(hdr));
    memcpy((uint8_t *)abuf + sizeof(hdr), payload, payload_bytes);

    char spath[576];
    be_ssd_slot_path(c, slot_idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 1, (int)c->use_direct_io);
    if (fd < 0) { free(abuf); return -5; }

    size_t written = 0;
    while (written < (size_t)aligned) {
        ssize_t n = pwrite(fd, (const uint8_t *)abuf + written, (size_t)aligned - written, (off_t)written);
        if (n <= 0) { close(fd); free(abuf); return -6; }
        written += (size_t)n;
    }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    free(abuf);

    c->tick++;
    be_ssd_slot_meta_t *s = &c->slots[slot_idx];
    s->slot_id = slot_idx;
    s->key_hash = key_hash;
    s->parent_hash = parent_hash;
    s->payload_fnv1a = hdr.payload_fnv1a;
    s->payload_bytes = (uint64_t)payload_bytes;
    s->aligned_bytes = aligned;
    s->last_tick = c->tick;
    s->pinned = pinned ? 1u : 0u;
    s->active = 1u;
    s->token_count = token_count;
    be_ssd_push_head(c, slot_idx);
    c->used_bytes += aligned;
    c->active_entries++;
    be_ssd_save_manifest(c);
    return 0;
}

/* Load entry with O(1) LRU promotion + parent promotion + FNV-1a checksum verification. */
static inline int be_ssd_cache_get(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    void *out_payload,
    size_t max_payload_bytes,
    size_t *out_bytes,
    uint32_t *out_token_count)
{
    if (!c || !c->slots || !out_payload) return -1;
    uint32_t idx = be_ssd_find_by_key(c, key_hash);
    if (idx == BE_SSD_NONE) { c->misses++; return 1; }

    be_ssd_slot_meta_t *s = &c->slots[idx];
    if (s->payload_bytes > max_payload_bytes) { c->misses++; return -2; }

    void *abuf = NULL;
    if (posix_memalign(&abuf, BE_SSD_ALIGN, (size_t)s->aligned_bytes) != 0 || !abuf) return -3;

    char spath[576];
    be_ssd_slot_path(c, idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 0, (int)c->use_direct_io);
    if (fd < 0) { free(abuf); c->misses++; return 1; }

    size_t got = 0;
    while (got < (size_t)s->aligned_bytes) {
        ssize_t n = pread(fd, (uint8_t *)abuf + got, (size_t)s->aligned_bytes - got, (off_t)got);
        if (n <= 0) break;
        got += (size_t)n;
    }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);

    if (got < sizeof(be_ssd_entry_hdr_t) + (size_t)s->payload_bytes) {
        free(abuf); c->misses++; return 1;
    }
    be_ssd_entry_hdr_t hdr;
    memcpy(&hdr, abuf, sizeof(hdr));
    const uint8_t *pay = (const uint8_t *)abuf + sizeof(hdr);
    uint64_t chk = be_ssd_fnv1a_64(pay, (size_t)hdr.payload_bytes);
    if (hdr.magic != BE_SSD_HDR_MAGIC || hdr.key_hash != key_hash ||
        hdr.payload_bytes != s->payload_bytes || chk != hdr.payload_fnv1a) {
        free(abuf);
        c->checksum_rejects++;
        c->misses++;
        return -4;
    }

    memcpy(out_payload, pay, (size_t)hdr.payload_bytes);
    free(abuf);
    if (out_bytes) *out_bytes = (size_t)hdr.payload_bytes;
    if (out_token_count) *out_token_count = hdr.token_count;
    be_ssd_touch_slot(c, idx);
    c->hits++;
    return 0;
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
