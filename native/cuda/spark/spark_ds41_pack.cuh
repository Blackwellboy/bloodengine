/*
 * spark_ds41_pack.cuh — Clean-Room O_DIRECT Pre-Packed DS4.1 Rank Loader (`DS41JHT1` v1)
 *                       for 1x / 2x / 4x NVIDIA DGX Spark (GB10, sm_121a).
 *
 * Streams pre-sharded `rank{r}.ds41j` binary rank packs directly into a single 256-byte-aligned
 * GPU weight slab via 8 parallel O_DIRECT reader threads (4 MiB aligned chunks, ~0 MiB OS page
 * cache delta), validates TOC bounds & balanced intermediate-dimension invariants (`I_rank =
 * 2304 / world_size`), parses inline Engram hash metadata, and exposes Vision weight views.
 *
 * Pure C++17 header/TOC parsing compiles cleanly on host without CUDA for unit verification.
 *
 * Copyright (c) 2026 BloodEngine Contributors
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace bloodengine::spark::ds41_pack {

inline constexpr char     kPackMagic[8]          = {'D', 'S', '4', '1', 'J', 'H', 'T', '1'};
inline constexpr uint32_t kPackVersion           = 1u;
inline constexpr uint64_t kPackPageAlign         = 4096ULL;
inline constexpr uint64_t kPackTensorAlign       = 256ULL;
inline constexpr uint32_t kPackFlagBalancedInter = 1u << 0; /* I_rank = 2304 / world_size (576 on TP=4) */
inline constexpr uint32_t kDefaultMoeInter       = 2304u;
inline constexpr uint32_t kDefaultVocabSize      = 129280u;
inline constexpr uint32_t kVisionBlockCount      = 32u;

enum class BeDs41PackDType : uint32_t {
    F32  = 0u,
    BF16 = 1u,
    F16  = 2u,
    U8   = 3u, /* FP8 E4M3, E2M1x2 packed FP4, or UE8M0 scales */
    I32  = 4u,
    U32  = 5u,
    I64  = 6u,
};

enum class BeDs41PackSection : uint32_t {
    EmbedHead  = 0u,
    DenseAttn  = 1u,
    SharedFfn  = 2u,
    MoeExperts = 3u,
    MhcNorms   = 4u,
    DsparkMtp  = 5u,
    VisionVit  = 6u,
    EngramProj = 7u,
    EngramMeta = 8u,
};

struct BeDs41PackHeader {
    char     magic[8];
    uint32_t version;
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_entries;
    uint32_t embed_bits;
    uint32_t head_bits;
    uint32_t has_dspark;
    uint32_t has_vision;
    uint32_t dspark_noise_id;
    uint32_t flags;          /* bit 0: kPackFlagBalancedInter */
    uint64_t toc_offset;
    uint64_t data_offset;
    uint64_t data_bytes;
    uint64_t total_file_bytes;
    uint8_t  model_hash[32];
    uint8_t  reserved[32];
};
static_assert(sizeof(BeDs41PackHeader) == 144, "BeDs41PackHeader must be 144 bytes");

struct BeDs41PackEntry {
    char     name[128];
    uint32_t dtype;
    uint32_t section;
    uint32_t ndim;
    uint32_t flags;
    uint64_t shape[4];
    uint64_t offset;         /* byte offset relative to data_offset */
    uint64_t nbytes;
};
static_assert(sizeof(BeDs41PackEntry) == 192, "BeDs41PackEntry must be 192 bytes");

struct BeDs41PackEngramMeta {
    bool                 valid = false;
    int64_t              pad_id = 0;
    int64_t              multipliers[2][4]{};
    int64_t              primes[2][24]{};
    int64_t              offsets[2][24]{};
    std::vector<int32_t> token_map;
};

struct BeDs41VisionLinear {
    const void*     bf16_weight = nullptr; /* BF16 [N, K] when bits == 16 */
    const uint32_t* affine_w    = nullptr; /* U32 [N, K*bits/32] when bits in {6, 8} */
    const void*     affine_s    = nullptr; /* BF16 [N, K/64] */
    const void*     affine_b    = nullptr; /* BF16 [N, K/64] */
    const void*     add_bias    = nullptr; /* optional BF16 [N] */
    uint32_t        N           = 0u;
    uint32_t        K           = 0u;
    uint32_t        bits        = 0u;
    uint32_t        group_size  = 0u;

    bool valid() const noexcept {
        if (N == 0u || K == 0u) return false;
        if (bits == 16u) return bf16_weight != nullptr;
        return affine_w != nullptr && affine_s != nullptr && affine_b != nullptr;
    }
};

struct BeDs41VisionBlockWeights {
    const void*        norm1 = nullptr; /* BF16 [1024] */
    const void*        norm2 = nullptr; /* BF16 [1024] */
    BeDs41VisionLinear wqkv{};          /* [3072, 1024] + bias */
    BeDs41VisionLinear wo{};            /* [1024, 1024] + bias */
    BeDs41VisionLinear w1{};            /* [5632, 1024] */
    BeDs41VisionLinear w2{};            /* [1024, 2816] */
};

struct BeDs41VisionWeights {
    bool                     valid         = false;
    const void*              patch_w       = nullptr; /* BF16 [1024, 588] */
    const void*              patch_bias    = nullptr; /* BF16 [1024] */
    const void*              norm          = nullptr; /* BF16 [1024] */
    BeDs41VisionBlockWeights blocks[kVisionBlockCount]{};
    BeDs41VisionLinear       aligner_w1{};            /* [5120, 9216] + bias */
    BeDs41VisionLinear       aligner_w2{};            /* [5120, 5120] + bias */
    const void*              image_start   = nullptr; /* BF16 [5120] */
    const void*              image_newline = nullptr; /* BF16 [5120] */
    const void*              image_end     = nullptr; /* BF16 [5120] */
};

static inline bool be_ds41_pack_pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) noexcept {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0u;
    while (got < nbytes) {
        const ssize_t r = ::pread(fd, p + got, nbytes - got, static_cast<off_t>(offset + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static inline bool be_ds41_pack_compute_inter_slice(
    uint32_t full_inter,
    uint32_t rank,
    uint32_t world_size,
    uint32_t header_flags,
    uint32_t& out_start,
    uint32_t& out_len) noexcept
{
    out_start = 0u;
    out_len   = 0u;
    if (full_inter == 0u || world_size == 0u || rank >= world_size) return false;
    if (world_size == 1u) {
        out_start = 0u;
        out_len   = full_inter;
        return true;
    }
    if ((header_flags & kPackFlagBalancedInter) != 0u) {
        if ((full_inter % world_size) != 0u) return false;
        out_len   = full_inter / world_size;
        out_start = rank * out_len;
        return out_len > 0u;
    }
    /* Legacy H128-aligned slice (e.g. {640, 640, 512, 512} on TP=4 for I=2304). */
    if ((full_inter & 127u) != 0u) {
        if ((full_inter % world_size) != 0u) return false;
        out_len   = full_inter / world_size;
        out_start = rank * out_len;
        return out_len > 0u;
    }
    const uint32_t total_b = full_inter >> 7u;
    const uint32_t base_b  = total_b / world_size;
    const uint32_t rem_b   = total_b % world_size;
    const uint32_t b_start = rank * base_b + (rank < rem_b ? rank : rem_b);
    const uint32_t b_len   = base_b + (rank < rem_b ? 1u : 0u);
    out_start = b_start << 7u;
    out_len   = b_len << 7u;
    return out_len > 0u;
}

static inline bool be_ds41_pack_validate_header(
    const BeDs41PackHeader& hdr,
    uint64_t actual_file_bytes,
    std::string* out_err = nullptr)
{
    if (std::memcmp(hdr.magic, kPackMagic, 8u) != 0) {
        if (out_err) *out_err = "Invalid DS41JHT1 magic";
        return false;
    }
    if (hdr.version != kPackVersion) {
        if (out_err) *out_err = "Unsupported DS41JHT1 version=" + std::to_string(hdr.version);
        return false;
    }
    if (hdr.world_size == 0u || hdr.world_size > 4u || hdr.rank >= hdr.world_size) {
        if (out_err) *out_err = "Invalid rank/world_size in DS41JHT1 header";
        return false;
    }
    if (hdr.num_entries == 0u || hdr.num_entries > 65536u) {
        if (out_err) *out_err = "Invalid num_entries in DS41JHT1 header";
        return false;
    }
    const uint64_t toc_bytes = static_cast<uint64_t>(hdr.num_entries) * sizeof(BeDs41PackEntry);
    if (hdr.toc_offset < sizeof(BeDs41PackHeader) ||
        hdr.toc_offset > actual_file_bytes ||
        toc_bytes > actual_file_bytes - hdr.toc_offset) {
        if (out_err) *out_err = "DS41JHT1 TOC exceeds file size";
        return false;
    }
    if ((hdr.data_offset & (kPackPageAlign - 1ULL)) != 0ULL ||
        hdr.data_offset < hdr.toc_offset + toc_bytes ||
        hdr.data_offset > actual_file_bytes ||
        hdr.data_bytes == 0ULL ||
        hdr.data_bytes > actual_file_bytes - hdr.data_offset) {
        if (out_err) *out_err = "DS41JHT1 data payload bounds invalid";
        return false;
    }
    if (hdr.total_file_bytes != 0ULL && hdr.total_file_bytes > actual_file_bytes) {
        if (out_err) *out_err = "DS41JHT1 file truncated relative to total_file_bytes";
        return false;
    }
    return true;
}

static inline bool be_ds41_pack_validate_entries(
    const BeDs41PackHeader& hdr,
    const std::vector<BeDs41PackEntry>& entries,
    std::string* out_err = nullptr)
{
    if (entries.size() != static_cast<size_t>(hdr.num_entries)) {
        if (out_err) *out_err = "TOC count mismatch";
        return false;
    }
    for (size_t i = 0u; i < entries.size(); ++i) {
        const BeDs41PackEntry& e = entries[i];
        if (e.ndim > 4u) {
            if (out_err) *out_err = "TOC entry ndim > 4 at index " + std::to_string(i);
            return false;
        }
        if (e.offset > hdr.data_bytes || e.nbytes > hdr.data_bytes - e.offset) {
            if (out_err) *out_err = "TOC entry payload out of bounds at index " + std::to_string(i);
            return false;
        }
    }
    return true;
}

static inline bool be_ds41_pack_detect(
    const std::string& dir_path,
    uint32_t tp_rank,
    uint32_t tp_world_size,
    std::string& out_pack_path)
{
    out_pack_path.clear();
    if (dir_path.empty()) return false;
    std::string clean = dir_path;
    while (clean.size() > 1u && clean.back() == '/') clean.pop_back();

    const std::string cand = clean + "/rank" + std::to_string(tp_rank) + ".ds41j";
    struct stat st{};
    if (::stat(cand.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
        static_cast<uint64_t>(st.st_size) < sizeof(BeDs41PackHeader)) {
        return false;
    }
    const int fd = ::open(cand.c_str(), O_RDONLY);
    if (fd < 0) return false;
    BeDs41PackHeader hdr{};
    const bool ok_rd = be_ds41_pack_pread_exact(fd, &hdr, sizeof(hdr), 0ULL);
#if defined(__linux__)
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);
    if (!ok_rd) return false;
    if (!be_ds41_pack_validate_header(hdr, static_cast<uint64_t>(st.st_size))) return false;
    if (hdr.rank != tp_rank || hdr.world_size != tp_world_size) return false;
    out_pack_path = cand;
    return true;
}

static inline bool be_ds41_pack_parse_header_and_toc(
    const std::string& pack_path,
    BeDs41PackHeader& out_hdr,
    std::vector<BeDs41PackEntry>& out_entries,
    BeDs41PackEngramMeta* out_engram_meta = nullptr,
    std::string* out_err = nullptr)
{
    out_entries.clear();
    if (out_engram_meta) {
        out_engram_meta->valid = false;
        out_engram_meta->token_map.clear();
    }
    struct stat st{};
    if (::stat(pack_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        if (out_err) *out_err = "Cannot stat pack file: " + pack_path;
        return false;
    }
    const uint64_t file_sz = static_cast<uint64_t>(st.st_size);
    const int fd = ::open(pack_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (out_err) *out_err = "Cannot open pack file: " + pack_path;
        return false;
    }
    if (!be_ds41_pack_pread_exact(fd, &out_hdr, sizeof(out_hdr), 0ULL) ||
        !be_ds41_pack_validate_header(out_hdr, file_sz, out_err)) {
#if defined(__linux__)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
        return false;
    }

    out_entries.resize(out_hdr.num_entries);
    const size_t toc_bytes = out_entries.size() * sizeof(BeDs41PackEntry);
    if (!be_ds41_pack_pread_exact(fd, out_entries.data(), toc_bytes, out_hdr.toc_offset) ||
        !be_ds41_pack_validate_entries(out_hdr, out_entries, out_err)) {
#if defined(__linux__)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
        out_entries.clear();
        return false;
    }

    if (out_engram_meta != nullptr) {
        std::unordered_map<std::string, size_t> idx_map;
        idx_map.reserve(out_entries.size() * 2u);
        for (size_t i = 0u; i < out_entries.size(); ++i) {
            const size_t nlen = ::strnlen(out_entries[i].name, sizeof(out_entries[i].name));
            idx_map.emplace(std::string(out_entries[i].name, nlen), i);
        }
        auto read_meta_blob = [&](const char* key, void* dst, size_t nb) -> bool {
            auto it = idx_map.find(key);
            if (it == idx_map.end() || out_entries[it->second].nbytes != nb) return false;
            return be_ds41_pack_pread_exact(fd, dst, nb, out_hdr.data_offset + out_entries[it->second].offset);
        };
        auto tm_it = idx_map.find("engram_aux.token_map");
        if (tm_it != idx_map.end() && (out_entries[tm_it->second].nbytes % sizeof(int32_t)) == 0u &&
            out_entries[tm_it->second].nbytes > 0u) {
            const size_t tm_elems = static_cast<size_t>(out_entries[tm_it->second].nbytes / sizeof(int32_t));
            out_engram_meta->token_map.resize(tm_elems);
            if (read_meta_blob("engram_aux.pad_id", &out_engram_meta->pad_id, sizeof(int64_t)) &&
                read_meta_blob("engram_aux.multipliers", out_engram_meta->multipliers, sizeof(out_engram_meta->multipliers)) &&
                read_meta_blob("engram_aux.primes", out_engram_meta->primes, sizeof(out_engram_meta->primes)) &&
                read_meta_blob("engram_aux.offsets", out_engram_meta->offsets, sizeof(out_engram_meta->offsets)) &&
                read_meta_blob("engram_aux.token_map", out_engram_meta->token_map.data(), tm_elems * sizeof(int32_t))) {
                out_engram_meta->valid = true;
            } else {
                out_engram_meta->token_map.clear();
            }
        }
    }

#if defined(__linux__)
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);
    return true;
}

#if defined(__CUDACC__)

struct BeDs41PackSlab {
    BeDs41PackHeader                     hdr{};
    std::vector<BeDs41PackEntry>         entries{};
    std::unordered_map<std::string, size_t> name_to_idx{};
    BeDs41PackEngramMeta                 engram_meta{};
    uint8_t*                             d_slab       = nullptr;
    size_t                               d_slab_bytes = 0u;
    uint32_t                             i_start      = 0u;
    uint32_t                             i_rank       = 0u;
    double                               load_seconds = 0.0;

    void destroy() noexcept {
        if (d_slab != nullptr) {
            cudaFree(d_slab);
            d_slab = nullptr;
        }
        d_slab_bytes = 0u;
        entries.clear();
        name_to_idx.clear();
        engram_meta.valid = false;
        engram_meta.token_map.clear();
        i_start = 0u;
        i_rank  = 0u;
        load_seconds = 0.0;
    }

    const BeDs41PackEntry* find(const std::string& name) const noexcept {
        auto it = name_to_idx.find(name);
        return (it == name_to_idx.end()) ? nullptr : &entries[it->second];
    }

    uint8_t* ptr_of(const std::string& name, const BeDs41PackEntry** out_ent = nullptr) const noexcept {
        auto it = name_to_idx.find(name);
        if (it == name_to_idx.end() || d_slab == nullptr) {
            if (out_ent) *out_ent = nullptr;
            return nullptr;
        }
        const BeDs41PackEntry& e = entries[it->second];
        if (out_ent) *out_ent = &e;
        return d_slab + e.offset;
    }

    bool contains_ptr(const void* p) const noexcept {
        if (d_slab == nullptr || p == nullptr || d_slab_bytes == 0u) return false;
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        const uintptr_t b = reinterpret_cast<uintptr_t>(d_slab);
        return (a >= b) && (a < b + d_slab_bytes);
    }

    bool load(const std::string& pack_path, uint32_t full_moe_inter, bool use_direct_io, std::string* out_err = nullptr) {
        destroy();
        const auto t0 = std::chrono::steady_clock::now();

        if (!be_ds41_pack_parse_header_and_toc(pack_path, hdr, entries, &engram_meta, out_err)) {
            return false;
        }
        if (!be_ds41_pack_compute_inter_slice(full_moe_inter, hdr.rank, hdr.world_size, hdr.flags, i_start, i_rank)) {
            if (out_err) *out_err = "Failed to compute inter slice for DS41JHT1 rank pack";
            destroy();
            return false;
        }

        name_to_idx.reserve(entries.size() * 2u);
        for (size_t i = 0u; i < entries.size(); ++i) {
            const size_t nlen = ::strnlen(entries[i].name, sizeof(entries[i].name));
            name_to_idx.emplace(std::string(entries[i].name, nlen), i);
        }

        d_slab_bytes = static_cast<size_t>(hdr.data_bytes);
        if (cudaMalloc(&d_slab, d_slab_bytes) != cudaSuccess || d_slab == nullptr) {
            if (out_err) {
                *out_err = "cudaMalloc failed for DS41JHT1 slab (" +
                           std::to_string(d_slab_bytes >> 20u) + " MiB)";
            }
            destroy();
            return false;
        }

        int dev_id = 0;
        (void)cudaGetDevice(&dev_id);

        int fd = -1;
        bool dio_active = false;
#if defined(__linux__) && defined(O_DIRECT)
        if (use_direct_io) {
            fd = ::open(pack_path.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) dio_active = true;
        }
#else
        (void)use_direct_io;
#endif
        if (fd < 0) {
            fd = ::open(pack_path.c_str(), O_RDONLY);
        }
        if (fd < 0) {
            if (out_err) *out_err = "Failed to open DS41JHT1 payload fd: " + pack_path;
            destroy();
            return false;
        }

        constexpr int    kLoadThreads = 8;
        constexpr size_t kChunkBytes  = 4ULL * 1024ULL * 1024ULL; /* 4 MiB page-aligned chunks */
        std::atomic<size_t> next_off{0u};
        std::atomic<bool>   io_err{false};

        std::vector<std::thread> workers;
        workers.reserve(kLoadThreads);
        for (int t = 0; t < kLoadThreads; ++t) {
            workers.emplace_back([&]() {
                if (cudaSetDevice(dev_id) != cudaSuccess) {
                    io_err.store(true, std::memory_order_relaxed);
                    return;
                }
                void* h_bounce = nullptr;
                if (cudaHostAlloc(&h_bounce, kChunkBytes, cudaHostAllocDefault) != cudaSuccess || h_bounce == nullptr) {
                    io_err.store(true, std::memory_order_relaxed);
                    return;
                }
                cudaStream_t st = nullptr;
                if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess || st == nullptr) {
                    cudaFreeHost(h_bounce);
                    io_err.store(true, std::memory_order_relaxed);
                    return;
                }
                while (!io_err.load(std::memory_order_relaxed)) {
                    const size_t off = next_off.fetch_add(kChunkBytes, std::memory_order_relaxed);
                    if (off >= d_slab_bytes) break;
                    const size_t len = std::min(kChunkBytes, d_slab_bytes - off);
                    const size_t rd_len = dio_active
                        ? ((len + static_cast<size_t>(kPackPageAlign - 1ULL)) & ~static_cast<size_t>(kPackPageAlign - 1ULL))
                        : len;
                    uint8_t* dst_p = static_cast<uint8_t*>(h_bounce);
                    size_t got = 0u;
                    bool ok_chunk = true;
                    while (got < len) {
                        const size_t req = (rd_len > got) ? (rd_len - got) : (len - got);
                        const ssize_t r = ::pread(fd, dst_p + got, req, static_cast<off_t>(hdr.data_offset + off + got));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) { ok_chunk = false; break; }
                        got += static_cast<size_t>(r);
                    }
                    if (!ok_chunk) {
                        io_err.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (cudaMemcpyAsync(d_slab + off, h_bounce, len, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess) {
                        io_err.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
                cudaStreamDestroy(st);
                cudaFreeHost(h_bounce);
            });
        }
        for (auto& th : workers) th.join();
#if defined(__linux__)
        if (!dio_active) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);

        if (io_err.load(std::memory_order_relaxed)) {
            if (out_err) *out_err = "Parallel O_DIRECT read failed on " + pack_path;
            destroy();
            return false;
        }

        load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        size_t free_b = 0u, tot_b = 0u;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        std::fprintf(stderr,
                     "[ds41_pack] Rank %u/%u loaded %.2f GiB (entries=%u, I_rank=%u, dio=%u) in %.2f s (%.2f GB/s) | free=%.2f GiB\n",
                     hdr.rank, hdr.world_size,
                     static_cast<double>(d_slab_bytes) / (1024.0 * 1024.0 * 1024.0),
                     hdr.num_entries, i_rank, dio_active ? 1u : 0u,
                     load_seconds,
                     (static_cast<double>(d_slab_bytes) / 1e9) / std::max(load_seconds, 1e-3),
                     static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    void bind_vision(BeDs41VisionWeights& out) const noexcept {
        out = BeDs41VisionWeights{};
        if (hdr.has_vision == 0u || hdr.rank != 0u || d_slab == nullptr) return;
        auto bind_lin = [&](BeDs41VisionLinear& dst, const std::string& pfx) {
            const BeDs41PackEntry* ew = nullptr;
            uint8_t* pw = ptr_of(pfx + ".weight", &ew);
            if (!ew || !pw) return;
            if (ew->dtype == static_cast<uint32_t>(BeDs41PackDType::BF16)) {
                dst.bf16_weight = pw;
                dst.add_bias    = ptr_of(pfx + ".bias");
                dst.N           = static_cast<uint32_t>(ew->shape[0]);
                dst.K           = static_cast<uint32_t>(ew->shape[1]);
                dst.bits        = 16u;
                dst.group_size  = 0u;
                return;
            }
            const BeDs41PackEntry* es = nullptr;
            const BeDs41PackEntry* eb = nullptr;
            uint8_t* ps = ptr_of(pfx + ".scales", &es);
            uint8_t* pb = ptr_of(pfx + ".biases", &eb);
            if (!es || !eb || !ps || !pb) return;
            dst.affine_w   = reinterpret_cast<const uint32_t*>(pw);
            dst.affine_s   = ps;
            dst.affine_b   = pb;
            dst.add_bias   = ptr_of(pfx + ".bias");
            dst.N          = static_cast<uint32_t>(ew->shape[0]);
            dst.K          = static_cast<uint32_t>(es->shape[1] * 64ULL);
            dst.bits       = (dst.K > 0u) ? static_cast<uint32_t>((ew->shape[1] * 32ULL) / dst.K) : 6u;
            dst.group_size = 64u;
        };

        out.patch_w    = ptr_of("vision.patch_embed.proj.weight");
        out.patch_bias = ptr_of("vision.patch_embed.proj.bias");
        out.norm       = ptr_of("vision.norm.weight");
        for (uint32_t b = 0u; b < kVisionBlockCount; ++b) {
            const std::string p = "vision.blocks." + std::to_string(b);
            out.blocks[b].norm1 = ptr_of(p + ".norm1.weight");
            out.blocks[b].norm2 = ptr_of(p + ".norm2.weight");
            bind_lin(out.blocks[b].wqkv, p + ".attn.wqkv");
            bind_lin(out.blocks[b].wo,   p + ".attn.wo");
            bind_lin(out.blocks[b].w1,   p + ".mlp.w1");
            bind_lin(out.blocks[b].w2,   p + ".mlp.w2");
        }
        bind_lin(out.aligner_w1, "aligner.w1");
        bind_lin(out.aligner_w2, "aligner.w2");
        out.image_start   = ptr_of("image_start");
        out.image_newline = ptr_of("image_newline");
        out.image_end     = ptr_of("image_end");
        out.valid = (out.patch_w != nullptr && out.aligner_w1.valid() && out.aligner_w2.valid());
    }
};

#endif /* defined(__CUDACC__) */

} // namespace bloodengine::spark::ds41_pack
