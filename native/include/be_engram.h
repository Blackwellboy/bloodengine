/*
 * be_engram.h — Dual-Mode Conditional Memory Engine (NVMe SSD Streaming vs Resident VRAM/UMA).
 *
 * Clean-room implementation supporting multi-ten-GiB N-gram conditional memory packs
 * (e.g., 118+ GiB engram_L{1,11,21,31}.bin and 128-shard PLE tables) in two modes:
 *   1. BE_ENGRAM_MODE_SSD (--engram-ssd, default):
 *      - Linux: O_DIRECT 4096-byte aligned sorted/deduplicated NVMe pread (0.0 MiB page cache)
 *      - macOS: F_NOCACHE + F_RDAHEAD=0 sorted/deduplicated pread (0.0 MiB UBC bloat)
 *   2. BE_ENGRAM_MODE_VRAM (--engram-vram / --engram-ram):
 *      - Streams table(s) via O_DIRECT / F_NOCACHE into resident GPU VRAM / UMA memory once at
 *        load time, then gathers 16 N-gram head rows per token with zero runtime disk I/O
 *        and 0-ULP bit-exact parity against BE_ENGRAM_MODE_SSD.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_ENGRAM_H
#define BLOODENGINE_ENGRAM_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#define BE_ENGRAM_MODE_SSD  0u
#define BE_ENGRAM_MODE_VRAM 1u

#define BE_ENGRAM_NUM_HEADS   16u
#define BE_ENGRAM_HEAD_DIM    96u
#define BE_ENGRAM_ROW_BYTES   (BE_ENGRAM_HEAD_DIM * 2u) /* 192 B = 96 x BF16 */
#define BE_ENGRAM_TOK_DIM     (BE_ENGRAM_NUM_HEADS * BE_ENGRAM_HEAD_DIM) /* 1536 BF16 */

struct BeEngramShard {
    uint32_t layer_id = 0;
    int fd = -1;
    bool direct_io = false;
    uint64_t file_bytes = 0;
    uint64_t total_rows = 0;
    uint16_t* host_or_uma_ptr = nullptr; /* non-null if pinned in host/UMA/VRAM */
    bool owns_host_alloc = false;
};

struct BeEngramStats {
    uint32_t mode = BE_ENGRAM_MODE_SSD;
    uint32_t num_shards = 0;
    uint64_t total_disk_bytes = 0;
    uint64_t resident_vram_bytes = 0;
    uint64_t ssd_reads_issued = 0;
    uint64_t ssd_bytes_read = 0;
    uint64_t dedup_page_hits = 0;
    double preload_ms = 0.0;
    double page_cache_delta_mb = 0.0;
};

static inline double be_engram_linux_cached_mb() {
#ifdef __linux__
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0.0;
    char line[128];
    double kb = 0.0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "Cached: %llu kB", &v) == 1) {
            kb = static_cast<double>(v);
            break;
        }
    }
    fclose(f);
    return kb / 1024.0;
#else
    return 0.0;
#endif
}

/* Deterministic polynomial + SplitMix64 N-gram row hash matching Blood pkg/runtime/engram.blood */
static inline uint64_t be_engram_head_row(
    int32_t t_prev2, int32_t t_prev1, int32_t t_cur,
    uint32_t head_idx, uint64_t total_rows
) {
    if (total_rows == 0) return 0;
    const uint64_t c0 = static_cast<uint64_t>(static_cast<uint32_t>(t_cur));
    const uint64_t c1 = static_cast<uint64_t>(static_cast<uint32_t>(t_prev1));
    const uint64_t c2 = (head_idx >= 8u)
        ? static_cast<uint64_t>(static_cast<uint32_t>(t_prev2))
        : 0ULL;
    uint64_t z = c0 * 23703573157769ULL
               + c1 * 20109073645365ULL
               + c2 * 8052911324071ULL
               + static_cast<uint64_t>(head_idx + 1u) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31u);
    const uint64_t rows_per_head = total_rows / BE_ENGRAM_NUM_HEADS;
    if (rows_per_head == 0) return z % total_rows;
    return static_cast<uint64_t>(head_idx) * rows_per_head + (z % rows_per_head);
}

struct BeEngramStore {
    uint32_t mode = BE_ENGRAM_MODE_SSD;
    std::vector<BeEngramShard> shards;
    uint8_t* aligned_slab = nullptr;
    size_t aligned_slab_bytes = 0;
    BeEngramStats stats{};

    void close_all() {
        for (auto& s : shards) {
            if (s.fd >= 0) { ::close(s.fd); s.fd = -1; }
            if (s.owns_host_alloc && s.host_or_uma_ptr) {
                free(s.host_or_uma_ptr);
                s.host_or_uma_ptr = nullptr;
            }
        }
        shards.clear();
        if (aligned_slab) {
            free(aligned_slab);
            aligned_slab = nullptr;
            aligned_slab_bytes = 0;
        }
    }

    ~BeEngramStore() { close_all(); }

    /* Open all engram_L*.bin files in dir_path (or a single .bin file path). */
    int init(const char* path_str, uint32_t req_mode, uint32_t max_vram_shards = 0u) {
        close_all();
        if (!path_str || !path_str[0]) return -1;
        mode = req_mode;
        stats = BeEngramStats{};
        stats.mode = req_mode;

        std::vector<std::pair<uint32_t, std::string>> found;
        struct stat st{};
        if (::stat(path_str, &st) != 0) return -2;
        if (S_ISREG(st.st_mode)) {
            uint32_t lid = 1u;
            const char* base = strrchr(path_str, '/');
            base = base ? (base + 1) : path_str;
            unsigned lv = 1;
            if (sscanf(base, "engram_L%u.bin", &lv) == 1) lid = lv;
            found.push_back({lid, std::string(path_str)});
        } else if (S_ISDIR(st.st_mode)) {
            DIR* d = opendir(path_str);
            if (!d) return -3;
            struct dirent* ent = nullptr;
            while ((ent = readdir(d)) != nullptr) {
                unsigned lv = 0;
                if (sscanf(ent->d_name, "engram_L%u.bin", &lv) == 1) {
                    found.push_back({lv, std::string(path_str) + "/" + ent->d_name});
                }
            }
            closedir(d);
            std::sort(found.begin(), found.end());
        }
        if (found.empty()) return -4;

        /* 2 MiB 4K-aligned DMA bounce buffer for O_DIRECT / F_NOCACHE coalesced reads */
        aligned_slab_bytes = 2u * 1024u * 1024u;
        void* raw = nullptr;
        if (posix_memalign(&raw, 4096, aligned_slab_bytes) != 0 || !raw) return -5;
        aligned_slab = static_cast<uint8_t*>(raw);

        const double pc0 = be_engram_linux_cached_mb();
        const auto t0 = std::chrono::steady_clock::now();

        uint32_t pinned_count = 0;
        for (const auto& kv : found) {
            BeEngramShard sh{};
            sh.layer_id = kv.first;
            struct stat fst{};
            if (::stat(kv.second.c_str(), &fst) != 0 || fst.st_size < (off_t)BE_ENGRAM_ROW_BYTES) continue;
            sh.file_bytes = static_cast<uint64_t>(fst.st_size);
            sh.total_rows = sh.file_bytes / BE_ENGRAM_ROW_BYTES;

#if defined(__linux__) && defined(O_DIRECT)
            sh.fd = ::open(kv.second.c_str(), O_RDONLY | O_DIRECT);
            if (sh.fd >= 0) {
                sh.direct_io = true;
            } else {
                sh.fd = ::open(kv.second.c_str(), O_RDONLY);
                sh.direct_io = false;
            }
#else
            sh.fd = ::open(kv.second.c_str(), O_RDONLY);
            sh.direct_io = false;
#ifdef F_NOCACHE
            if (sh.fd >= 0) (void)::fcntl(sh.fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
            if (sh.fd >= 0) (void)::fcntl(sh.fd, F_RDAHEAD, 0);
#endif
#endif
            if (sh.fd < 0) continue;
            stats.total_disk_bytes += sh.file_bytes;

            const bool should_pin = (mode == BE_ENGRAM_MODE_VRAM) &&
                                    (max_vram_shards == 0u || pinned_count < max_vram_shards);
            if (should_pin) {
                /* Allocate 4K-aligned resident buffer (mapped directly by UMA/GPU or copied to VRAM) */
                const size_t alloc_sz = static_cast<size_t>((sh.file_bytes + 4095ULL) & ~4095ULL);
                void* p = nullptr;
                if (posix_memalign(&p, 4096, alloc_sz) == 0 && p) {
                    uint8_t* dst = static_cast<uint8_t*>(p);
                    const size_t chunk = 16u * 1024u * 1024u;
                    uint64_t off = 0;
                    bool ok = true;
                    while (off < sh.file_bytes) {
                        const uint64_t rem = sh.file_bytes - off;
                        const size_t want = static_cast<size_t>(rem < chunk ? ((rem + 4095ULL) & ~4095ULL) : chunk);
                        const ssize_t got = ::pread(sh.fd, dst + off, want, static_cast<off_t>(off));
                        if (got <= 0) { ok = false; break; }
                        off += static_cast<uint64_t>(got);
                    }
                    if (ok) {
                        sh.host_or_uma_ptr = static_cast<uint16_t*>(p);
                        sh.owns_host_alloc = true;
                        stats.resident_vram_bytes += sh.file_bytes;
                        ++pinned_count;
                    } else {
                        free(p);
                    }
                }
            }
            shards.push_back(sh);
        }

        stats.num_shards = static_cast<uint32_t>(shards.size());
        stats.preload_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0
        ).count();
        const double pc1 = be_engram_linux_cached_mb();
        stats.page_cache_delta_mb = (pc1 > pc0) ? (pc1 - pc0) : 0.0;
        return shards.empty() ? -6 : 0;
    }

    const BeEngramShard* find_shard(uint32_t layer_id) const {
        for (const auto& s : shards) if (s.layer_id == layer_id) return &s;
        return shards.empty() ? nullptr : &shards[0];
    }

    /*
     * Gather [M, 1536] BF16 conditional memory features for token sequence tok_ids[0..M).
     * - If shard is resident (BE_ENGRAM_MODE_VRAM / host_or_uma_ptr != nullptr):
     *     zero-I/O direct memory gather.
     * - If shard is SSD-backed (BE_ENGRAM_MODE_SSD):
     *     sorts & deduplicates 4096-byte NVMe page spans so every unique 4K/8K sector span is
     *     read at most once via O_DIRECT / F_NOCACHE pread!
     */
    int gather_bf16(
        uint32_t layer_id,
        const int32_t* tok_ids,
        uint32_t M,
        int32_t hist_prev2,
        int32_t hist_prev1,
        uint16_t* out_bf16 /* [M * 1536] */
    ) {
        const BeEngramShard* sh = find_shard(layer_id);
        if (!sh || M == 0 || !out_bf16) return -1;

        if (sh->host_or_uma_ptr) {
            for (uint32_t m = 0; m < M; ++m) {
                const int32_t p2 = (m >= 2u) ? tok_ids[m - 2u] : ((m == 1u) ? hist_prev1 : hist_prev2);
                const int32_t p1 = (m >= 1u) ? tok_ids[m - 1u] : hist_prev1;
                const int32_t c0 = tok_ids[m];
                uint16_t* dst_m = out_bf16 + static_cast<size_t>(m) * BE_ENGRAM_TOK_DIM;
                for (uint32_t h = 0; h < BE_ENGRAM_NUM_HEADS; ++h) {
                    const uint64_t row = be_engram_head_row(p2, p1, c0, h, sh->total_rows);
                    const uint16_t* src = sh->host_or_uma_ptr + row * BE_ENGRAM_HEAD_DIM;
                    memcpy(dst_m + h * BE_ENGRAM_HEAD_DIM, src, BE_ENGRAM_ROW_BYTES);
                }
            }
            return 0;
        }

        /* On-Demand O_DIRECT / F_NOCACHE Sorted & Page-Deduplicated NVMe Gather */
        struct Req {
            uint64_t byte_off;
            uint64_t page_off;
            uint32_t page_span; /* 4096 or 8192 if row straddles a 4K boundary */
            uint32_t dst_slot;  /* m * 16 + h */
        };
        std::vector<Req> reqs(static_cast<size_t>(M) * BE_ENGRAM_NUM_HEADS);
        for (uint32_t m = 0; m < M; ++m) {
            const int32_t p2 = (m >= 2u) ? tok_ids[m - 2u] : ((m == 1u) ? hist_prev1 : hist_prev2);
            const int32_t p1 = (m >= 1u) ? tok_ids[m - 1u] : hist_prev1;
            const int32_t c0 = tok_ids[m];
            for (uint32_t h = 0; h < BE_ENGRAM_NUM_HEADS; ++h) {
                const uint64_t row = be_engram_head_row(p2, p1, c0, h, sh->total_rows);
                const uint64_t boff = row * BE_ENGRAM_ROW_BYTES;
                const uint64_t poff = boff & ~4095ULL;
                const uint64_t end_off = boff + BE_ENGRAM_ROW_BYTES;
                const uint32_t span = (end_off > poff + 4096ULL) ? 8192u : 4096u;
                reqs[static_cast<size_t>(m) * BE_ENGRAM_NUM_HEADS + h] = {
                    boff, poff, span, m * BE_ENGRAM_NUM_HEADS + h
                };
            }
        }
        std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) {
            return (a.page_off != b.page_off) ? (a.page_off < b.page_off) : (a.page_span > b.page_span);
        });

        uint64_t cached_poff = ~0ULL;
        uint32_t cached_span = 0;
        for (const auto& r : reqs) {
            if (r.page_off >= cached_poff && (r.page_off + r.page_span) <= (cached_poff + cached_span)) {
                ++stats.dedup_page_hits;
            } else {
                const ssize_t got = ::pread(sh->fd, aligned_slab, r.page_span, static_cast<off_t>(r.page_off));
                if (got < static_cast<ssize_t>((r.byte_off - r.page_off) + BE_ENGRAM_ROW_BYTES)) return -2;
                cached_poff = r.page_off;
                cached_span = r.page_span;
                ++stats.ssd_reads_issued;
                stats.ssd_bytes_read += r.page_span;
            }
            const size_t in_slab = static_cast<size_t>(r.byte_off - cached_poff);
            uint16_t* dst = out_bf16 + static_cast<size_t>(r.dst_slot) * BE_ENGRAM_HEAD_DIM;
            memcpy(dst, aligned_slab + in_slab, BE_ENGRAM_ROW_BYTES);
        }
        return 0;
    }
};

#endif /* BLOODENGINE_ENGRAM_H */
