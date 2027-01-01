/*
 * be_engram_fast.h — Extreme Disk-Backed & In-RAM Engram / PLE Streaming Engine
 *                    for Apple Silicon UMA & Linux.
 *
 * Design highlights:
 *   1. Exact NumPy SeedSequence (128-bit mixpool -> generate_state(4)) + PCG64 (XSL-RR & DXSM)
 *      + Lemire bounded uint64/uint32 hashing (`be_engram_pcg64_*`) matching Python
 *      `numpy.random.default_rng(SeedSequence(seed))` bit-for-bit (`Hy4.1` Engram parity).
 *   2. All 5 Qwen4 PLE shard key prefixes (`be_ple_match_shard_key`), single-file `ngram_table.bin`
 *      support, and multimodal placeholder masking to pad ID `0`.
 *   3. Adaptive `BeFastEngramReader`:
 *      - Optional read-only `SharedMmap` per shard + `< 0.5 us` `fstat` live-size fail-closed
 *        guard (`part_file_intact`) preventing SIGBUS on truncated/replaced shards.
 *      - 32-sample zero-page-fault `mincore()` probe:
 *        * Warm hit: `<= 256` unique rows copy inline from `SharedMmap`; `> 256` rows run parallel
 *          memcpy across up to 16 threads.
 *        * Cold miss: lock-free `StaticLanding` (`std::atomic<size_t> remaining`, only final lane
 *          wakes CV) across up to 32 worker lanes pinned to `QOS_CLASS_USER_INITIATED` +
 *          `F_RDAHEAD=0` `pread` + configurable 4 KiB (exact `1.000x` read amp) / 16 KiB (cold
 *          APFS syscall reduction) coalescing.
 *   4. Bounded Direct-Mapped Host Hot-Row Cache (`65,536` / `131,072` slots, `0 B` GPU RAM) +
 *      O(1)-clear Generation-Stamped Fibonacci-Hash `BeRowDedup` (zero per-chunk allocations).
 *   5. 3-Slot Rotating `BeEngramStageRing` with `is_idle()` refcount/fence check (eliminates
 *      multi-chunk GPU/CPU overwrite NaN race) + Chained (`L1->L11->L21->L31`) & Parallel
 *      (`L1+L14`) async prefetch.
 *   6. Dual Mode (`BE_ENGRAM_SSD` vs `BE_ENGRAM_VRAM`): single-allocation UMA preload under
 *      `BE_ENGRAM_VRAM` guaranteeing 0 bit diffs against `BE_ENGRAM_SSD`.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_ENGRAM_FAST_H
#define BLOODENGINE_ENGRAM_FAST_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

/* ============================================================================
 * 1. Exact NumPy SeedSequence + PCG64 (XSL-RR / DXSM) + Lemire Bounded uint64
 * ============================================================================ */

enum BePcg64Variant : uint32_t {
    BE_PCG64_XSL_RR = 0u, /* NumPy default_rng / PCG64 */
    BE_PCG64_DXSM   = 1u  /* NumPy PCG64DXSM           */
};

struct BeSeedSequence {
    static constexpr uint32_t kPoolSize = 4u; /* 128-bit mixpool */
    static constexpr uint32_t kInitA    = 0x43b0d7e5u;
    static constexpr uint32_t kMultA    = 0x931e8875u;
    static constexpr uint32_t kInitB    = 0x8b51f9ddu;
    static constexpr uint32_t kMultB    = 0x58f38dedu;
    static constexpr uint32_t kMixMultL = 0xca01f9ddu;
    static constexpr uint32_t kMixMultR = 0x4973f715u;
    static constexpr uint32_t kXShift   = 16u;

    uint32_t pool[kPoolSize]{0u, 0u, 0u, 0u};

    static inline uint32_t hashmix(uint32_t val, uint32_t& hash_const) {
        val ^= hash_const;
        hash_const *= kMultA;
        val *= hash_const;
        val ^= (val >> kXShift);
        return val;
    }

    static inline uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t res = (kMixMultL * x) - (kMixMultR * y);
        res ^= (res >> kXShift);
        return res;
    }

    void init_words(const uint32_t* words, size_t n_words) {
        uint32_t hc = kInitA;
        for (uint32_t i = 0u; i < kPoolSize; ++i) {
            uint32_t w = (words && i < n_words) ? words[i] : 0u;
            pool[i] = hashmix(w, hc);
        }
        for (uint32_t i_src = 0u; i_src < kPoolSize; ++i_src) {
            for (uint32_t i_dst = 0u; i_dst < kPoolSize; ++i_dst) {
                if (i_src != i_dst) {
                    uint32_t v = hashmix(pool[i_src], hc);
                    pool[i_dst] = mix(pool[i_dst], v);
                }
            }
        }
        for (size_t i_src = kPoolSize; words && i_src < n_words; ++i_src) {
            for (uint32_t i_dst = 0u; i_dst < kPoolSize; ++i_dst) {
                uint32_t v = hashmix(words[i_src], hc);
                pool[i_dst] = mix(pool[i_dst], v);
            }
        }
    }

    void init_u64(uint64_t entropy) {
        uint32_t words[2];
        size_t n = 1u;
        words[0] = static_cast<uint32_t>(entropy & 0xFFFFFFFFULL);
        if (entropy > 0xFFFFFFFFULL) {
            words[1] = static_cast<uint32_t>(entropy >> 32u);
            n = 2u;
        }
        init_words(words, n);
    }

    void init_u64_list(const uint64_t* seeds, size_t n_seeds) {
        std::vector<uint32_t> words;
        words.reserve(n_seeds * 2u);
        for (size_t i = 0u; i < n_seeds; ++i) {
            uint64_t v = seeds[i];
            words.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
            if (v > 0xFFFFFFFFULL) {
                words.push_back(static_cast<uint32_t>(v >> 32u));
            }
        }
        init_words(words.data(), words.size());
    }

    void generate_state_u32(uint32_t* out, size_t n_words) const {
        uint32_t hc = kInitB;
        for (size_t i = 0u; i < n_words; ++i) {
            uint32_t v = pool[i % kPoolSize] ^ hc;
            hc *= kMultB;
            v *= hc;
            v ^= (v >> kXShift);
            out[i] = v;
        }
    }

    void generate_state_u64(uint64_t* out, size_t n_u64) const {
        uint32_t hc = kInitB;
        for (size_t i = 0u; i < n_u64; ++i) {
            uint32_t lo = pool[(2u * i) % kPoolSize] ^ hc;
            hc *= kMultB;
            lo *= hc;
            lo ^= (lo >> kXShift);

            uint32_t hi = pool[(2u * i + 1u) % kPoolSize] ^ hc;
            hc *= kMultB;
            hi *= hc;
            hi ^= (hi >> kXShift);

            out[i] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
        }
    }
};

struct BePcg64 {
    using u128 = unsigned __int128;

    static constexpr u128 kMult128 =
        (static_cast<u128>(2549297995355413924ULL) << 64u) |
        static_cast<u128>(4865540595714422341ULL);
    static constexpr uint64_t kMultDxsm = 0xda942042e4dd58b5ULL;

    u128 state = 0;
    u128 inc   = 1;
    BePcg64Variant variant = BE_PCG64_XSL_RR;
    uint32_t has_uint32 = 0u;
    uint32_t uinteger   = 0u;
};

static inline uint64_t be_engram_rotr64(uint64_t v, unsigned r) {
    r &= 63u;
    return (r == 0u) ? v : ((v >> r) | (v << (64u - r)));
}

static inline void be_engram_pcg64_from_seed_seq(
    BePcg64* rng,
    const BeSeedSequence* ss,
    BePcg64Variant variant = BE_PCG64_XSL_RR
) {
    uint64_t s4[4];
    ss->generate_state_u64(s4, 4u);
    const BePcg64::u128 initstate = (static_cast<BePcg64::u128>(s4[0]) << 64u) | s4[1];
    const BePcg64::u128 initseq   = (static_cast<BePcg64::u128>(s4[2]) << 64u) | s4[3];

    rng->variant    = variant;
    rng->has_uint32 = 0u;
    rng->uinteger   = 0u;
    rng->inc        = (initseq << 1u) | static_cast<BePcg64::u128>(1u);
    rng->state      = 0;
    rng->state      = rng->state * BePcg64::kMult128 + rng->inc;
    rng->state     += initstate;
    rng->state      = rng->state * BePcg64::kMult128 + rng->inc;
}

static inline void be_engram_pcg64_seed(
    BePcg64* rng,
    uint64_t seed,
    BePcg64Variant variant = BE_PCG64_XSL_RR
) {
    BeSeedSequence ss;
    ss.init_u64(seed);
    be_engram_pcg64_from_seed_seq(rng, &ss, variant);
}

static inline void be_engram_pcg64_seed_u64_list(
    BePcg64* rng,
    const uint64_t* seeds,
    size_t n_seeds,
    BePcg64Variant variant = BE_PCG64_XSL_RR
) {
    BeSeedSequence ss;
    ss.init_u64_list(seeds, n_seeds);
    be_engram_pcg64_from_seed_seq(rng, &ss, variant);
}

static inline uint64_t be_engram_pcg64_next_u64(BePcg64* rng) {
    if (rng->variant == BE_PCG64_DXSM) {
        uint64_t hi = static_cast<uint64_t>(rng->state >> 64u);
        uint64_t lo = static_cast<uint64_t>(rng->state) | 1ULL;
        rng->state  = rng->state * static_cast<BePcg64::u128>(BePcg64::kMultDxsm) + rng->inc;
        hi ^= (hi >> 32u);
        hi *= BePcg64::kMultDxsm;
        hi ^= (hi >> 48u);
        hi *= lo;
        return hi;
    }
    rng->state = rng->state * BePcg64::kMult128 + rng->inc;
    const uint64_t x   = static_cast<uint64_t>(rng->state >> 64u) ^ static_cast<uint64_t>(rng->state);
    const unsigned rot = static_cast<unsigned>(rng->state >> 122u);
    return be_engram_rotr64(x, rot);
}

static inline uint32_t be_engram_pcg64_next_u32(BePcg64* rng) {
    if (rng->has_uint32) {
        rng->has_uint32 = 0u;
        return rng->uinteger;
    }
    uint64_t v = be_engram_pcg64_next_u64(rng);
    rng->has_uint32 = 1u;
    rng->uinteger   = static_cast<uint32_t>(v >> 32u);
    return static_cast<uint32_t>(v & 0xFFFFFFFFULL);
}

/* Pure unbuffered 128-bit Lemire bounded draw in [0, bound). */
static inline uint64_t be_engram_pcg64_lemire_u64(BePcg64* rng, uint64_t bound) {
    if (bound <= 1ULL) return 0ULL;
    BePcg64::u128 m = static_cast<BePcg64::u128>(be_engram_pcg64_next_u64(rng)) * static_cast<BePcg64::u128>(bound);
    uint64_t l = static_cast<uint64_t>(m);
    if (l < bound) {
        const uint64_t t = (0ULL - bound) % bound;
        while (l < t) {
            m = static_cast<BePcg64::u128>(be_engram_pcg64_next_u64(rng)) * static_cast<BePcg64::u128>(bound);
            l = static_cast<uint64_t>(m);
        }
    }
    return static_cast<uint64_t>(m >> 64u);
}

/*
 * Exact bit-for-bit match to NumPy `random_bounded_uint64(bitgen, off, range_inclusive)`:
 *  - range_inclusive <= 0xFFFFFFFF => buffered Lemire uint32 (matching np.random.Generator.integers)
 *  - range_inclusive >  0xFFFFFFFF => 128-bit Lemire uint64
 */
static inline uint64_t be_engram_pcg64_bounded_u64(BePcg64* rng, uint64_t off, uint64_t range_inclusive) {
    if (range_inclusive == 0ULL) return off;
    if (range_inclusive == 0xFFFFFFFFULL) {
        return off + static_cast<uint64_t>(be_engram_pcg64_next_u32(rng));
    }
    if (range_inclusive < 0xFFFFFFFFULL) {
        const uint32_t bound32 = static_cast<uint32_t>(range_inclusive + 1ULL);
        uint64_t m = static_cast<uint64_t>(be_engram_pcg64_next_u32(rng)) * static_cast<uint64_t>(bound32);
        uint32_t l = static_cast<uint32_t>(m);
        if (l < bound32) {
            const uint32_t t = static_cast<uint32_t>((0u - bound32) % bound32);
            while (l < t) {
                m = static_cast<uint64_t>(be_engram_pcg64_next_u32(rng)) * static_cast<uint64_t>(bound32);
                l = static_cast<uint32_t>(m);
            }
        }
        return off + (m >> 32u);
    }
    if (range_inclusive == UINT64_MAX) {
        return off + be_engram_pcg64_next_u64(rng);
    }
    return off + be_engram_pcg64_lemire_u64(rng, range_inclusive + 1ULL);
}

/* Exact match to NumPy `rng.integers(low, high, dtype=np.uint64, endpoint=endpoint)`. */
static inline uint64_t be_engram_pcg64_integers_u64(
    BePcg64* rng,
    uint64_t low,
    uint64_t high,
    bool endpoint = false
) {
    if (endpoint) {
        if (high <= low) return low;
        return be_engram_pcg64_bounded_u64(rng, low, high - low);
    }
    if (high <= low + 1ULL) return low;
    return be_engram_pcg64_bounded_u64(rng, low, (high - low) - 1ULL);
}

/* ============================================================================
 * 2. Multimodal Placeholder Masking + Hy4.1 Engram N-Gram Hasher
 * ============================================================================ */

struct BeEngramPlaceholderMask {
    struct Range {
        int32_t lo = 0;
        int32_t hi = -1; /* inclusive [lo, hi] */
    };
    int32_t vocab_size = 0; /* 0 = unchecked upper bound */
    std::vector<Range> ranges;
    std::vector<int32_t> exact_ids;

    void add_range(int32_t lo, int32_t hi) {
        if (lo <= hi) ranges.push_back(Range{lo, hi});
    }

    void add_id(int32_t token_id) {
        exact_ids.push_back(token_id);
    }

    /* Mask multimodal placeholder / invalid token IDs to canonical pad ID 0. */
    inline int32_t mask(int32_t tok_id) const {
        if (tok_id <= 0) return 0;
        if (vocab_size > 0 && tok_id >= vocab_size) return 0;
        for (const auto& r : ranges) {
            if (tok_id >= r.lo && tok_id <= r.hi) return 0;
        }
        for (int32_t x : exact_ids) {
            if (tok_id == x) return 0;
        }
        return tok_id;
    }
};

static inline void be_engram_mask_tokens(
    const int32_t* in_tokens,
    int32_t* out_tokens,
    size_t count,
    const BeEngramPlaceholderMask* mask
) {
    for (size_t i = 0u; i < count; ++i) {
        int32_t t = in_tokens[i];
        out_tokens[i] = mask ? mask->mask(t) : ((t < 0) ? 0 : t);
    }
}

/*
 * Deterministic Hy4.1-parity Engram N-gram Hasher initialized from NumPy SeedSequence + PCG64.
 */
struct BeEngramNgramHasher {
    uint32_t layer_id = 1u;
    uint32_t max_ngram_order = 3u;
    uint32_t heads_per_order = 8u;
    std::vector<uint64_t> multipliers; /* [max_ngram_order] odd 64-bit multipliers */
    std::vector<uint64_t> head_primes; /* [(max_ngram_order - 1) * heads_per_order] */
    std::vector<uint64_t> head_offsets;

    void init_from_seed(
        uint64_t base_seed,
        uint32_t lid,
        uint32_t max_order,
        uint32_t heads_per_n,
        const std::vector<uint64_t>& primes,
        uint64_t max_mult_half = (1ULL << 62),
        BePcg64Variant variant = BE_PCG64_XSL_RR
    ) {
        layer_id        = lid;
        max_ngram_order = std::max<uint32_t>(2u, max_order);
        heads_per_order = std::max<uint32_t>(1u, heads_per_n);

        BePcg64 rng;
        const uint64_t seed_val = base_seed + 10007ULL * static_cast<uint64_t>(lid);
        be_engram_pcg64_seed(&rng, seed_val, variant);

        multipliers.resize(max_ngram_order);
        for (uint32_t i = 0u; i < max_ngram_order; ++i) {
            uint64_t r = be_engram_pcg64_integers_u64(&rng, 0ULL, max_mult_half, false);
            multipliers[i] = (r << 1u) | 1ULL; /* guaranteed odd multiplier */
        }

        head_primes = primes;
        head_offsets.resize(primes.size(), 0ULL);
        uint64_t acc = 0ULL;
        for (size_t i = 0u; i < primes.size(); ++i) {
            head_offsets[i] = acc;
            acc += primes[i];
        }
    }

    /* Hash an N-gram ending at `tokens[pos]` (orders 2..max_ngram_order) with placeholder masking. */
    inline uint64_t hash_head(
        const int32_t* tokens,
        size_t pos,
        int32_t hist_prev2,
        int32_t hist_prev1,
        uint32_t order,     /* 2 .. max_ngram_order */
        uint32_t head_idx,  /* 0 .. head_primes.size()-1 */
        const BeEngramPlaceholderMask* mm_mask = nullptr
    ) const {
        if (head_idx >= head_primes.size() || head_primes[head_idx] == 0ULL) return 0ULL;
        auto get_tok = [&](uint32_t back) -> uint64_t {
            int32_t raw = 0;
            if (back <= pos) {
                raw = tokens[pos - back];
            } else {
                size_t hist_back = static_cast<size_t>(back) - pos;
                if (hist_back == 1u) raw = hist_prev1;
                else if (hist_back == 2u) raw = hist_prev2;
                else raw = 0;
            }
            int32_t clean = mm_mask ? mm_mask->mask(raw) : ((raw < 0) ? 0 : raw);
            return static_cast<uint64_t>(static_cast<uint32_t>(clean));
        };

        uint64_t mix = 0ULL;
        const uint32_t ord = std::min(order, max_ngram_order);
        for (uint32_t k = 0u; k < ord; ++k) {
            mix ^= (get_tok(k) * multipliers[k]);
        }
        return head_offsets[head_idx] + (mix % head_primes[head_idx]);
    }
};

/* ============================================================================
 * 3. All 5 Qwen4 PLE Shard Key Prefixes + Single-File ngram_table.bin Matcher
 * ============================================================================ */

enum BePlePrefixKind : uint32_t {
    BE_PLE_PREFIX_MODEL_DIRECT     = 0u, /* model.layers.<L>.ple.ngram_embedding.shards. */
    BE_PLE_PREFIX_MODEL_NESTED     = 1u, /* model.layers.<L>.ple.ple_embedding.ngram_embedding.shards. */
    BE_PLE_PREFIX_LANG_MODEL       = 2u, /* language_model.model.layers.<L>.ple.[ple_embedding.]ngram_embedding.shards. */
    BE_PLE_PREFIX_MODEL_LANG_MODEL = 3u, /* model.language_model.layers.<L>.ple.[ple_embedding.]ngram_embedding.shards. */
    BE_PLE_PREFIX_LAYERS_BARE      = 4u, /* layers.<L>.ple.[ple_embedding.]ngram_embedding.shards. */
    BE_PLE_PREFIX_COUNT            = 5u
};

enum BePleTensorKind : uint32_t {
    BE_PLE_TENSOR_WEIGHT       = 0u,
    BE_PLE_TENSOR_SCALES       = 1u,
    BE_PLE_TENSOR_BIASES       = 2u,
    BE_PLE_TENSOR_WEIGHT_SCALE = 3u
};

struct BePleShardKeyMatch {
    BePlePrefixKind prefix_kind = BE_PLE_PREFIX_MODEL_DIRECT;
    BePleTensorKind tensor_kind = BE_PLE_TENSOR_WEIGHT;
    uint32_t layer_id = 0u;
    uint32_t shard_id = 0u;
    bool is_sharded = true;
};

static inline bool be_ple_parse_u32(const char* s, uint32_t* out_val, const char** out_next) {
    if (!s || *s < '0' || *s > '9') return false;
    uint64_t v = 0ULL;
    while (*s >= '0' && *s <= '9') {
        v = v * 10ULL + static_cast<uint64_t>(*s - '0');
        if (v > 0xFFFFFFFFULL) return false;
        ++s;
    }
    *out_val = static_cast<uint32_t>(v);
    *out_next = s;
    return true;
}

/*
 * Match ALL 5 Qwen4 PLE shard key prefixes:
 *   0: model.layers.<L>.ple.ngram_embedding.shards.<S>.{weight,scales,biases}
 *   1: model.layers.<L>.ple.ple_embedding.ngram_embedding.shards.<S>.{weight,scales,biases}
 *   2: language_model.model.layers.<L>.ple.[ple_embedding.]ngram_embedding.shards.<S>.{weight,scales,biases}
 *   3: model.language_model.layers.<L>.ple.[ple_embedding.]ngram_embedding.shards.<S>.{weight,scales,biases}
 *   4: layers.<L>.ple.[ple_embedding.]ngram_embedding.shards.<S>.{weight,scales,biases}
 * Also accepts unsharded `*.ngram_embedding.weight_scale` across all 5 prefixes.
 */
static inline bool be_ple_match_shard_key(const char* key, BePleShardKeyMatch* out) {
    if (!key || !key[0]) return false;

    const char* p = key;
    BePlePrefixKind base_kind = BE_PLE_PREFIX_MODEL_DIRECT;
    bool is_model_layers = false;

    if (strncmp(p, "model.language_model.layers.", 28u) == 0) {
        p += 28u;
        base_kind = BE_PLE_PREFIX_MODEL_LANG_MODEL;
    } else if (strncmp(p, "language_model.model.layers.", 28u) == 0) {
        p += 28u;
        base_kind = BE_PLE_PREFIX_LANG_MODEL;
    } else if (strncmp(p, "model.layers.", 13u) == 0) {
        p += 13u;
        is_model_layers = true;
    } else if (strncmp(p, "layers.", 7u) == 0) {
        p += 7u;
        base_kind = BE_PLE_PREFIX_LAYERS_BARE;
    } else {
        return false;
    }

    uint32_t lid = 0u;
    if (!be_ple_parse_u32(p, &lid, &p)) return false;

    bool has_nested_ple_emb = false;
    if (strncmp(p, ".ple.ple_embedding.ngram_embedding.", 35u) == 0) {
        p += 35u;
        has_nested_ple_emb = true;
    } else if (strncmp(p, ".ple.ngram_embedding.", 21u) == 0) {
        p += 21u;
        has_nested_ple_emb = false;
    } else {
        return false;
    }

    if (is_model_layers) {
        base_kind = has_nested_ple_emb ? BE_PLE_PREFIX_MODEL_NESTED : BE_PLE_PREFIX_MODEL_DIRECT;
    }

    BePleShardKeyMatch m{};
    m.prefix_kind = base_kind;
    m.layer_id    = lid;

    if (strcmp(p, "weight_scale") == 0) {
        m.tensor_kind = BE_PLE_TENSOR_WEIGHT_SCALE;
        m.shard_id    = 0u;
        m.is_sharded  = false;
        if (out) *out = m;
        return true;
    }

    if (strncmp(p, "shards.", 7u) != 0) return false;
    p += 7u;

    uint32_t sid = 0u;
    if (!be_ple_parse_u32(p, &sid, &p)) return false;
    m.shard_id   = sid;
    m.is_sharded = true;

    if (strcmp(p, ".weight") == 0) {
        m.tensor_kind = BE_PLE_TENSOR_WEIGHT;
    } else if (strcmp(p, ".scales") == 0) {
        m.tensor_kind = BE_PLE_TENSOR_SCALES;
    } else if (strcmp(p, ".biases") == 0) {
        m.tensor_kind = BE_PLE_TENSOR_BIASES;
    } else {
        return false;
    }

    if (out) *out = m;
    return true;
}

static inline std::string be_ple_format_shard_prefix(BePlePrefixKind kind, uint32_t layer_id) {
    const std::string ls = std::to_string(layer_id);
    switch (kind) {
        case BE_PLE_PREFIX_MODEL_DIRECT:
            return "model.layers." + ls + ".ple.ngram_embedding.shards.";
        case BE_PLE_PREFIX_MODEL_NESTED:
            return "model.layers." + ls + ".ple.ple_embedding.ngram_embedding.shards.";
        case BE_PLE_PREFIX_LANG_MODEL:
            return "language_model.model.layers." + ls + ".ple.ple_embedding.ngram_embedding.shards.";
        case BE_PLE_PREFIX_MODEL_LANG_MODEL:
            return "model.language_model.layers." + ls + ".ple.ple_embedding.ngram_embedding.shards.";
        case BE_PLE_PREFIX_LAYERS_BARE:
            return "layers." + ls + ".ple.ple_embedding.ngram_embedding.shards.";
        default:
            return "model.layers." + ls + ".ple.ngram_embedding.shards.";
    }
}

/* ============================================================================
 * 4. O(1)-Clear Generation-Stamped Fibonacci-Hash BeRowDedup
 * ============================================================================ */

class BeRowDedup {
public:
    static constexpr uint64_t kFibMult = 11400714819323198485ULL;

    struct Slot {
        uint64_t key = 0ULL;
        uint32_t gen = 0u;
        uint32_t unique_idx = 0u;
    };

    explicit BeRowDedup(size_t initial_pow2_cap = 4096u) {
        reserve(initial_pow2_cap);
    }

    void reserve(size_t min_expected_entries) {
        size_t need = std::max<size_t>(64u, min_expected_entries * 2u);
        size_t cap = 64u;
        uint32_t log2_c = 6u;
        while (cap < need && log2_c < 26u) {
            cap <<= 1u;
            ++log2_c;
        }
        if (cap > slots_.size()) {
            slots_.assign(cap, Slot{});
            mask_ = cap - 1u;
            shift_ = 64u - log2_c;
            current_gen_ = 1u;
        }
    }

    /* Strictly O(1) clear: bump generation counter (zero memset / heap alloc!). */
    inline void clear() {
        ++current_gen_;
        if (current_gen_ == 0u) {
            std::fill(slots_.begin(), slots_.end(), Slot{});
            current_gen_ = 1u;
        }
        unique_count_ = 0u;
    }

    /*
     * Returns true if `key` is new in this generation (assigned `*out_unique_idx = unique_count++`),
     * or false if already seen (returning its existing `*out_unique_idx`).
     */
    inline bool find_or_insert(uint64_t key, uint32_t* out_unique_idx) {
        size_t idx = static_cast<size_t>((key * kFibMult) >> shift_);
        while (slots_[idx].gen == current_gen_) {
            if (slots_[idx].key == key) {
                *out_unique_idx = slots_[idx].unique_idx;
                return false;
            }
            idx = (idx + 1u) & mask_;
        }
        slots_[idx].key        = key;
        slots_[idx].gen        = current_gen_;
        slots_[idx].unique_idx = unique_count_;
        *out_unique_idx        = unique_count_;
        ++unique_count_;
        return true;
    }

    uint32_t unique_count() const { return unique_count_; }
    size_t capacity() const { return slots_.size(); }
    uint32_t generation() const { return current_gen_; }

private:
    std::vector<Slot> slots_;
    size_t mask_ = 0u;
    uint32_t shift_ = 58u;
    uint32_t current_gen_ = 1u;
    uint32_t unique_count_ = 0u;
};

/* ============================================================================
 * 5. Bounded Direct-Mapped Host Hot-Row Cache (65,536 / 131,072 slots, 0 B GPU)
 * ============================================================================ */

class BeEngramHotRowCache {
public:
    static constexpr uint32_t kDefaultSlots64K  = 65536u;
    static constexpr uint32_t kDefaultSlots128K = 131072u;
    static constexpr uint64_t kEmptyTag = UINT64_MAX;
    static constexpr uint64_t kFibMult  = 11400714819323198485ULL;

    BeEngramHotRowCache() = default;

    int init(uint32_t num_slots_pow2, uint32_t row_bytes) {
        if (row_bytes == 0u) return -EINVAL;
        uint32_t cap = 1024u;
        uint32_t log2_c = 10u;
        while (cap < num_slots_pow2 && log2_c < 22u) {
            cap <<= 1u;
            ++log2_c;
        }
        num_slots_ = cap;
        row_bytes_ = row_bytes;
        shift_     = 64u - log2_c;
        tags_.assign(num_slots_, kEmptyTag);
        data_.assign(static_cast<size_t>(num_slots_) * row_bytes_, 0u);
        hits_ = misses_ = inserts_ = evictions_ = 0ULL;
        return 0;
    }

    inline bool lookup(uint64_t key, uint8_t* dst) {
        if (num_slots_ == 0u || key == kEmptyTag) {
            ++misses_;
            return false;
        }
        const size_t idx = static_cast<size_t>((key * kFibMult) >> shift_);
        if (tags_[idx] == key) {
            memcpy(dst, data_.data() + idx * row_bytes_, row_bytes_);
            ++hits_;
            return true;
        }
        ++misses_;
        return false;
    }

    inline void insert(uint64_t key, const uint8_t* src) {
        if (num_slots_ == 0u || key == kEmptyTag) return;
        const size_t idx = static_cast<size_t>((key * kFibMult) >> shift_);
        if (tags_[idx] != kEmptyTag && tags_[idx] != key) ++evictions_;
        tags_[idx] = key;
        memcpy(data_.data() + idx * row_bytes_, src, row_bytes_);
        ++inserts_;
    }

    void clear() {
        std::fill(tags_.begin(), tags_.end(), kEmptyTag);
    }

    uint32_t num_slots() const { return num_slots_; }
    uint32_t row_bytes() const { return row_bytes_; }
    uint64_t host_bytes() const { return static_cast<uint64_t>(data_.size()) + static_cast<uint64_t>(tags_.size()) * sizeof(uint64_t); }
    uint64_t gpu_bytes() const { return 0ULL; } /* Strictly 0 B GPU RAM! */
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t inserts() const { return inserts_; }
    uint64_t evictions() const { return evictions_; }

private:
    uint32_t num_slots_ = 0u;
    uint32_t row_bytes_ = 0u;
    uint32_t shift_     = 48u;
    std::vector<uint64_t> tags_;
    std::vector<uint8_t>  data_;
    uint64_t hits_      = 0ULL;
    uint64_t misses_    = 0ULL;
    uint64_t inserts_   = 0ULL;
    uint64_t evictions_ = 0ULL;
};

/* ============================================================================
 * 6. Lock-Free 32-Lane StaticLanding Worker Pool (QOS_CLASS_USER_INITIATED)
 * ============================================================================ */

class BeStaticLandingPool {
public:
    static constexpr uint32_t kMaxLanes = 32u;

    explicit BeStaticLandingPool(uint32_t num_lanes = 32u) {
        num_lanes_ = std::min<uint32_t>(kMaxLanes, std::max<uint32_t>(1u, num_lanes));
        lane_qos_ok_.assign(num_lanes_, 0u);
        workers_.reserve(num_lanes_);
        for (uint32_t i = 0u; i < num_lanes_; ++i) {
            workers_.emplace_back([this, i]() { worker_main(i); });
        }
        std::unique_lock<std::mutex> lk(wake_mu_);
        init_cv_.wait(lk, [this]() { return ready_lanes_ == num_lanes_; });
    }

    ~BeStaticLandingPool() { shutdown(); }

    BeStaticLandingPool(const BeStaticLandingPool&) = delete;
    BeStaticLandingPool& operator=(const BeStaticLandingPool&) = delete;

    uint32_t num_lanes() const { return num_lanes_; }

    bool all_lanes_user_initiated_qos() const {
        for (uint8_t ok : lane_qos_ok_) {
            if (!ok) return false;
        }
        return !lane_qos_ok_.empty();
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
     * Dispatch `fn(lane_idx, active_lanes)` across `active_lanes` lock-free lanes.
     * ONLY the final finishing lane (`remaining.fetch_sub(1) == 1`) acquires `done_mu_` and wakes CV!
     */
    template <typename Fn>
    void dispatch(uint32_t requested_lanes, Fn&& fn) {
        const uint32_t active = std::min<uint32_t>(num_lanes_, std::max<uint32_t>(1u, requested_lanes));
        if (active <= 1u) {
            fn(0u, 1u);
            return;
        }
        std::lock_guard<std::mutex> call_lk(dispatch_mu_);
        std::function<void(uint32_t, uint32_t)> bound = fn;
        {
            std::lock_guard<std::mutex> dlk(done_mu_);
            done_flag_ = false;
        }
        {
            std::lock_guard<std::mutex> wlk(wake_mu_);
            active_fn_    = &bound;
            active_lanes_ = active;
            remaining_.store(static_cast<size_t>(active), std::memory_order_release);
            ++epoch_;
        }
        wake_cv_.notify_all();

        std::unique_lock<std::mutex> dlk(done_mu_);
        done_cv_.wait(dlk, [this]() { return done_flag_; });
        {
            std::lock_guard<std::mutex> wlk(wake_mu_);
            active_fn_    = nullptr;
            active_lanes_ = 0u;
        }
    }

private:
    void worker_main(uint32_t lane) {
        uint8_t qos_ok = 1u;
#ifdef __APPLE__
        if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0) {
            qos_class_t cls = QOS_CLASS_UNSPECIFIED;
            int rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &cls, &rel) == 0 &&
                cls == QOS_CLASS_USER_INITIATED) {
                qos_ok = 1u;
            } else {
                qos_ok = 0u;
            }
        } else {
            qos_ok = 0u;
        }
#endif
        lane_qos_ok_[lane] = qos_ok;
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            ++ready_lanes_;
        }
        init_cv_.notify_one();

        uint64_t seen_epoch = 0ULL;
        while (true) {
            uint32_t local_active = 0u;
            const std::function<void(uint32_t, uint32_t)>* local_fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [this, seen_epoch]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) break;
                seen_epoch   = epoch_;
                local_active = active_lanes_;
                local_fn     = active_fn_;
            }
            if (lane < local_active && local_fn) {
                (*local_fn)(lane, local_active);
                /* Lock-free StaticLanding: ONLY final completing lane wakes CV! */
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> dlk(done_mu_);
                    done_flag_ = true;
                    done_cv_.notify_one();
                }
            }
        }
    }

    uint32_t num_lanes_ = 32u;
    uint32_t ready_lanes_ = 0u;
    std::vector<uint8_t> lane_qos_ok_;
    std::vector<std::thread> workers_;

    std::mutex dispatch_mu_;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::condition_variable init_cv_;
    bool stop_ = false;
    uint64_t epoch_ = 0ULL;

    const std::function<void(uint32_t, uint32_t)>* active_fn_ = nullptr;
    uint32_t active_lanes_ = 0u;
    std::atomic<size_t> remaining_{0u};

    std::mutex done_mu_;
    std::condition_variable done_cv_;
    bool done_flag_ = false;
};

/* ============================================================================
 * 7. SharedMmap + < 0.5 us fstat Guard + 32-Sample mincore + BeFastEngramReader
 * ============================================================================ */

enum BeFastEngramMode : uint32_t {
    BE_ENGRAM_SSD  = 0u, /* 0 B GPU RAM: adaptive mincore warm-mmap + 32-lane StaticLanding pread */
    BE_ENGRAM_VRAM = 1u  /* Single contiguous UMA allocation preload, 0-bit-diff parity vs SSD    */
};

enum BeEngramCoalesceMode : uint32_t {
    BE_ENGRAM_COALESCE_EXACT_4K = 0u, /* Merge contiguous runs only => exact 1.000x read_amp */
    BE_ENGRAM_COALESCE_GAP_4K   = 1u, /* Merge gaps <= 4 KiB                                 */
    BE_ENGRAM_COALESCE_GAP_16K  = 2u  /* Merge gaps <= 16 KiB (cold APFS syscall reduction)  */
};

struct BeSharedMmap {
    std::string path;
    int fd = -1;
    uint8_t* map_ptr = nullptr;
    size_t map_len = 0u;
    uint64_t expected_file_size = 0ULL;
    dev_t expected_dev = 0;
    ino_t expected_ino = 0;

    void close_mmap() {
        if (map_ptr && map_ptr != MAP_FAILED && map_len > 0u) {
            munmap(map_ptr, map_len);
        }
        map_ptr = nullptr;
        map_len = 0u;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        expected_file_size = 0ULL;
        expected_dev = 0;
        expected_ino = 0;
    }

    /* < 0.5 us fstat live-size fail-closed guard preventing SIGBUS on truncated/replaced shards. */
    inline bool part_file_intact() const {
        if (fd < 0 || !map_ptr || expected_file_size == 0ULL) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0) return false;
        if (!S_ISREG(st.st_mode)) return false;
        if (st.st_dev != expected_dev || st.st_ino != expected_ino) return false;
        if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) < expected_file_size) return false;
        return true;
    }
};

struct BeFastEngramShard {
    uint32_t layer_id = 0u;
    uint32_t shard_idx = 0u;
    uint32_t row_bytes = 192u;
    uint64_t region_offset = 0ULL;
    uint64_t region_bytes = 0ULL;
    uint64_t total_rows = 0ULL;
    uint64_t uma_offset = 0ULL; /* Offset inside single contiguous UMA preload buffer (BE_ENGRAM_VRAM) */
    BeSharedMmap mmap_file;
};

struct BeFastEngramStats {
    uint32_t mode = BE_ENGRAM_SSD;
    uint32_t num_shards = 0u;
    uint32_t uma_alloc_count = 0u;
    uint64_t total_disk_bytes = 0ULL;
    uint64_t resident_uma_bytes = 0ULL;
    uint64_t host_cache_bytes = 0ULL;
    uint64_t total_row_queries = 0ULL;
    uint64_t dedup_hits = 0ULL;
    uint64_t hot_cache_hits = 0ULL;
    uint64_t hot_cache_misses = 0ULL;
    uint64_t warm_mmap_inline_batches = 0ULL;
    uint64_t warm_mmap_parallel_batches = 0ULL;
    uint64_t cold_pread_batches = 0ULL;
    uint64_t vram_gather_batches = 0ULL;
    uint64_t intact_guard_failures = 0ULL;
    uint64_t pread_syscalls = 0ULL;
    uint64_t pread_bytes = 0ULL;
    uint64_t pread_logical_bytes = 0ULL;
    double   preload_ms = 0.0;
    double   read_amp() const {
        return pread_logical_bytes ? static_cast<double>(pread_bytes) / static_cast<double>(pread_logical_bytes) : 1.0;
    }
};

static inline uint64_t be_engram_raise_nofile(uint64_t desired_soft = 4096ULL) {
    struct rlimit rl{};
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) return 0ULL;
    uint64_t cap = desired_soft;
#ifdef __APPLE__
    int max_per_proc = 0;
    size_t len = sizeof(max_per_proc);
    if (sysctlbyname("kern.maxfilesperproc", &max_per_proc, &len, nullptr, 0) == 0 && max_per_proc > 0) {
        if (cap > static_cast<uint64_t>(max_per_proc)) cap = static_cast<uint64_t>(max_per_proc);
    }
#endif
    if (rl.rlim_max != RLIM_INFINITY && cap > static_cast<uint64_t>(rl.rlim_max)) {
        cap = static_cast<uint64_t>(rl.rlim_max);
    }
    if (static_cast<uint64_t>(rl.rlim_cur) < cap) {
        rl.rlim_cur = static_cast<rlim_t>(cap);
        (void)setrlimit(RLIMIT_NOFILE, &rl);
    }
    return (getrlimit(RLIMIT_NOFILE, &rl) == 0) ? static_cast<uint64_t>(rl.rlim_cur) : 0ULL;
}

static inline int be_engram_pread_all(
    int fd,
    void* dst,
    size_t len,
    uint64_t file_offset,
    uint64_t* out_bytes,
    uint64_t* out_calls
) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    uint64_t calls = 0ULL;
    while (done < len) {
        ssize_t got = ::pread(fd, p + done, len - done, static_cast<off_t>(file_offset + done));
        ++calls;
        if (got < 0) {
            if (errno == EINTR) continue;
            if (out_bytes) *out_bytes += done;
            if (out_calls) *out_calls += calls;
            return -errno;
        }
        if (got == 0) {
            if (out_bytes) *out_bytes += done;
            if (out_calls) *out_calls += calls;
            return -EIO;
        }
        done += static_cast<size_t>(got);
    }
    if (out_bytes) *out_bytes += done;
    if (out_calls) *out_calls += calls;
    return 0;
}

class BeFastEngramReader {
public:
    struct Config {
        BeFastEngramMode mode = BE_ENGRAM_SSD;
        BeEngramCoalesceMode coalesce_mode = BE_ENGRAM_COALESCE_EXACT_4K;
        uint32_t cold_lanes = 32u;
        uint32_t warm_parallel_lanes = 16u;
        uint32_t warm_inline_threshold = 256u;
        uint32_t mincore_samples = 32u;
        uint32_t warm_resident_pct = 90u;
        uint32_t hot_cache_slots = BeEngramHotRowCache::kDefaultSlots64K; /* 65,536 or 131,072, 0=disable */
        uint32_t default_row_bytes = 192u;
        uint32_t max_coalesce_blob_bytes = 256u * 1024u;
        bool enable_shared_mmap = true;
        bool force_cold_for_test = false; /* Optional deterministic cold-path test hook */
    };

    BeFastEngramReader() = default;
    ~BeFastEngramReader() { close_all(); }

    BeFastEngramReader(const BeFastEngramReader&) = delete;
    BeFastEngramReader& operator=(const BeFastEngramReader&) = delete;

    int init(const Config& cfg) {
        close_all();
        cfg_ = cfg;
        (void)be_engram_raise_nofile(4096ULL);
        page_size_ = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        if (page_size_ == 0u) page_size_ = 4096u;
        pool_ = std::make_unique<BeStaticLandingPool>(cfg_.cold_lanes);
        if (cfg_.hot_cache_slots > 0u && cfg_.default_row_bytes > 0u) {
            hot_cache_.init(cfg_.hot_cache_slots, cfg_.default_row_bytes);
        }
        stats_ = BeFastEngramStats{};
        stats_.mode = cfg_.mode;
        stats_.host_cache_bytes = hot_cache_.host_bytes();
        return 0;
    }

    void close_all() {
        for (auto& s : shards_) {
            s.mmap_file.close_mmap();
        }
        shards_.clear();
        layer_to_shard_idx_.clear();
        if (uma_single_alloc_) {
            free(uma_single_alloc_);
            uma_single_alloc_ = nullptr;
            uma_single_alloc_bytes_ = 0u;
        }
        pool_.reset();
    }

    /*
     * Register a shard (either raw .bin file, single-file `ngram_table.bin`, or byte region inside
     * a `.safetensors` file). Opens shared FD with `F_RDAHEAD=0` + optional read-only `SharedMmap`.
     */
    int register_shard(
        uint32_t layer_id,
        uint32_t shard_idx,
        const std::string& path,
        uint32_t row_bytes,
        uint64_t region_offset = 0ULL,
        uint64_t region_bytes = 0ULL
    ) {
        if (path.empty() || row_bytes == 0u) return -EINVAL;
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            return -ENOENT;
        }
        const uint64_t fsz = static_cast<uint64_t>(st.st_size);
        if (region_offset >= fsz) return -EINVAL;
        const uint64_t avail = fsz - region_offset;
        const uint64_t rbytes = (region_bytes == 0ULL || region_bytes > avail) ? avail : region_bytes;
        if (rbytes < row_bytes) return -EINVAL;

        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return -errno;
#ifdef __APPLE__
        (void)::fcntl(fd, F_RDAHEAD, 0);
#elif defined(__linux__)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
        BeFastEngramShard sh{};
        sh.layer_id      = layer_id;
        sh.shard_idx     = shard_idx;
        sh.row_bytes     = row_bytes;
        sh.region_offset = region_offset;
        sh.region_bytes  = rbytes;
        sh.total_rows    = rbytes / row_bytes;

        sh.mmap_file.path               = path;
        sh.mmap_file.fd                 = fd;
        sh.mmap_file.expected_file_size = fsz;
        sh.mmap_file.expected_dev       = st.st_dev;
        sh.mmap_file.expected_ino       = st.st_ino;

        if (cfg_.enable_shared_mmap && cfg_.mode == BE_ENGRAM_SSD) {
            void* mp = ::mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_SHARED, fd, 0);
            if (mp != MAP_FAILED) {
                sh.mmap_file.map_ptr = static_cast<uint8_t*>(mp);
                sh.mmap_file.map_len = static_cast<size_t>(fsz);
            }
        }

        const uint32_t idx = static_cast<uint32_t>(shards_.size());
        shards_.push_back(std::move(sh));
        layer_to_shard_idx_[pack_layer_shard(layer_id, shard_idx)] = idx;
        stats_.num_shards = static_cast<uint32_t>(shards_.size());
        stats_.total_disk_bytes += rbytes;

        /* Resize hot cache row size if first shard defines a different row_bytes */
        if (shards_.size() == 1u && cfg_.hot_cache_slots > 0u && hot_cache_.row_bytes() != row_bytes) {
            hot_cache_.init(cfg_.hot_cache_slots, row_bytes);
            stats_.host_cache_bytes = hot_cache_.host_bytes();
        }
        return static_cast<int>(idx);
    }

    /*
     * Auto-open either:
     *  - Single file `ngram_table.bin` (or `engram_L*.bin`)
     *  - Directory containing `engram_L*.bin` and/or `ngram_table.bin`
     */
    int open_path(const std::string& path, uint32_t row_bytes) {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) return -errno;
        if (S_ISREG(st.st_mode)) {
            uint32_t lid = 1u;
            const char* base = strrchr(path.c_str(), '/');
            base = base ? (base + 1) : path.c_str();
            unsigned parsed = 1u;
            if (sscanf(base, "engram_L%u.bin", &parsed) == 1 ||
                sscanf(base, "engram_%u.bin", &parsed) == 1 ||
                sscanf(base, "engram_table_L%u.bin", &parsed) == 1) {
                lid = parsed;
            } else if (strcmp(base, "ngram_table.bin") == 0) {
                lid = 0u; /* Single-file monolithic ngram_table.bin */
            }
            int rc = register_shard(lid, 0u, path, row_bytes);
            if (rc < 0) return rc;
            return (cfg_.mode == BE_ENGRAM_VRAM) ? finalize_vram_preload() : 0;
        }
        if (!S_ISDIR(st.st_mode)) return -ENOTDIR;

        DIR* d = ::opendir(path.c_str());
        if (!d) return -errno;
        std::vector<std::pair<uint32_t, std::string>> found;
        struct dirent* ent = nullptr;
        while ((ent = ::readdir(d)) != nullptr) {
            if (strcmp(ent->d_name, "ngram_table.bin") == 0) {
                found.push_back({0u, path + "/" + ent->d_name});
                continue;
            }
            unsigned lid = 0u;
            if (sscanf(ent->d_name, "engram_L%u.bin", &lid) == 1 ||
                sscanf(ent->d_name, "engram_%u.bin", &lid) == 1 ||
                sscanf(ent->d_name, "engram_table_L%u.bin", &lid) == 1) {
                found.push_back({lid, path + "/" + ent->d_name});
            }
        }
        ::closedir(d);
        if (found.empty()) return -ENOENT;
        std::sort(found.begin(), found.end());
        for (const auto& kv : found) {
            int rc = register_shard(kv.first, 0u, kv.second, row_bytes);
            if (rc < 0) return rc;
        }
        return (cfg_.mode == BE_ENGRAM_VRAM) ? finalize_vram_preload() : 0;
    }

    /*
     * Single-allocation UMA preload under BE_ENGRAM_VRAM (1 contiguous 4K-aligned allocation
     * across ALL registered shards, zero CPU/GPU duplication, 0-bit-diff parity vs BE_ENGRAM_SSD).
     */
    int finalize_vram_preload() {
        if (cfg_.mode != BE_ENGRAM_VRAM) return 0;
        if (shards_.empty()) return -ENOENT;

        const auto t0 = std::chrono::steady_clock::now();
        uint64_t total_sz = 0ULL;
        for (auto& s : shards_) {
            s.uma_offset = total_sz;
            total_sz += (s.region_bytes + 63ULL) & ~63ULL;
        }
        const size_t alloc_sz = static_cast<size_t>((total_sz + 4095ULL) & ~4095ULL);
        if (uma_single_alloc_) {
            free(uma_single_alloc_);
            uma_single_alloc_ = nullptr;
        }
        void* raw = nullptr;
        if (posix_memalign(&raw, 4096u, alloc_sz) != 0 || !raw) return -ENOMEM;
        uma_single_alloc_       = static_cast<uint8_t*>(raw);
        uma_single_alloc_bytes_ = alloc_sz;

        /* Parallel chunked preload across StaticLanding lanes */
        struct Chunk { int fd; uint64_t file_off; uint8_t* dst; size_t len; };
        std::vector<Chunk> chunks;
        constexpr size_t kChunk = 2u * 1024u * 1024u;
        for (const auto& s : shards_) {
            uint64_t off = 0ULL;
            while (off < s.region_bytes) {
                size_t len = static_cast<size_t>(std::min<uint64_t>(kChunk, s.region_bytes - off));
                chunks.push_back(Chunk{
                    s.mmap_file.fd,
                    s.region_offset + off,
                    uma_single_alloc_ + s.uma_offset + off,
                    len
                });
                off += len;
            }
        }

        std::atomic<int> first_err{0};
        const uint32_t lanes = static_cast<uint32_t>(std::min<size_t>(chunks.size(), cfg_.cold_lanes));
        pool_->dispatch(lanes, [&](uint32_t lane, uint32_t active) {
            const size_t begin = (static_cast<size_t>(lane) * chunks.size()) / active;
            const size_t end   = (static_cast<size_t>(lane + 1u) * chunks.size()) / active;
            for (size_t i = begin; i < end; ++i) {
                int rc = be_engram_pread_all(chunks[i].fd, chunks[i].dst, chunks[i].len, chunks[i].file_off, nullptr, nullptr);
                if (rc != 0) {
                    int expected = 0;
                    first_err.compare_exchange_strong(expected, rc);
                }
            }
        });

        int rc = first_err.load();
        if (rc != 0) {
            free(uma_single_alloc_);
            uma_single_alloc_ = nullptr;
            uma_single_alloc_bytes_ = 0u;
            return rc;
        }
        stats_.uma_alloc_count    = 1u;
        stats_.resident_uma_bytes = alloc_sz;
        stats_.preload_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    /*
     * 32-sample zero-page-fault mincore() probe on `sorted_file_offsets[0..n)`.
     * Returns true iff `part_file_intact()` passes AND resident sample fraction >= warm_resident_pct.
     */
    bool probe_warm_mincore(
        const BeFastEngramShard& sh,
        const uint64_t* sorted_file_offsets,
        size_t n_offsets,
        uint32_t* out_resident_samples = nullptr,
        uint32_t* out_total_samples = nullptr
    ) const {
        if (out_resident_samples) *out_resident_samples = 0u;
        if (out_total_samples) *out_total_samples = 0u;
        if (cfg_.force_cold_for_test || n_offsets == 0u || !sh.mmap_file.map_ptr) return false;
        if (!sh.mmap_file.part_file_intact()) return false;

        const size_t samples = std::min<size_t>(n_offsets, std::max<size_t>(1u, cfg_.mincore_samples));
        uint32_t resident = 0u;
        const size_t pmask = ~(page_size_ - 1u);

        for (size_t i = 0u; i < samples; ++i) {
            const size_t idx = (i * n_offsets) / samples;
            const uint64_t foff = sorted_file_offsets[idx];
            if (foff >= sh.mmap_file.map_len) return false;
            const uintptr_t base = reinterpret_cast<uintptr_t>(sh.mmap_file.map_ptr + foff) & pmask;
#ifdef __APPLE__
            char vec = 0;
            if (::mincore(reinterpret_cast<const void*>(base), page_size_, &vec) == 0) {
                if ((vec & MINCORE_INCORE) != 0) ++resident;
            }
#else
            unsigned char vec = 0u;
            if (::mincore(reinterpret_cast<void*>(base), page_size_, &vec) == 0) {
                if ((vec & 1u) != 0u) ++resident;
            }
#endif
        }
        if (out_resident_samples) *out_resident_samples = resident;
        if (out_total_samples) *out_total_samples = static_cast<uint32_t>(samples);
        return (resident * 100u) >= (cfg_.warm_resident_pct * static_cast<uint32_t>(samples));
    }

    /*
     * Gather `num_queries` rows (`row_indices[0..num_queries)`) from `(layer_id, shard_idx)` into
     * contiguous output buffer `out_rows` (`num_queries * row_bytes` bytes).
     *
     * Execution path:
     *  - BE_ENGRAM_VRAM: direct zero-I/O gather from single contiguous UMA allocation.
     *  - BE_ENGRAM_SSD:
     *    1. O(1)-clear Fibonacci-hash `BeRowDedup` collapses duplicate row queries in chunk.
     *    2. Bounded direct-mapped host hot-row cache serves hot rows with 0 disk I/O (0 B GPU).
     *    3. Remaining misses are sorted by file offset and probed with 32-sample `mincore()`:
     *       - Warm hit: `<= 256` unique rows inline memcpy from `SharedMmap`; `> 256` parallel
     *         memcpy across up to 16 threads (guarded by `< 0.5 us` `fstat` `part_file_intact`!).
     *       - Cold miss: lock-free 32-lane `StaticLanding` `F_RDAHEAD=0` `pread` with configured
     *         4 KiB exact (`1.000x` read amp) / 16 KiB coalescing!
     *    4. Scatter unique rows to all query slots & populate host hot-row cache.
     */
    int gather_rows(
        uint32_t layer_id,
        uint32_t shard_idx,
        const uint64_t* row_indices,
        size_t num_queries,
        uint8_t* out_rows
    ) {
        if (!row_indices || !out_rows || num_queries == 0u) return 0;
        const BeFastEngramShard* sh = find_shard(layer_id, shard_idx);
        if (!sh) return -ENOENT;
        const uint32_t rb = sh->row_bytes;

        std::lock_guard<std::mutex> glk(gather_mu_);
        stats_.total_row_queries += num_queries;

        /* Fast Path 0: Resident Single-Allocation UMA VRAM Mode (0 bit diffs vs SSD!) */
        if (cfg_.mode == BE_ENGRAM_VRAM && uma_single_alloc_) {
            const uint8_t* base = uma_single_alloc_ + sh->uma_offset;
            const uint64_t max_r = sh->total_rows;
            if (num_queries <= cfg_.warm_inline_threshold) {
                for (size_t q = 0u; q < num_queries; ++q) {
                    const uint64_t r = row_indices[q] % max_r;
                    memcpy(out_rows + q * rb, base + r * rb, rb);
                }
            } else {
                const uint32_t lanes = static_cast<uint32_t>(std::min<size_t>(cfg_.warm_parallel_lanes, num_queries));
                pool_->dispatch(lanes, [&](uint32_t lane, uint32_t active) {
                    const size_t begin = (static_cast<size_t>(lane) * num_queries) / active;
                    const size_t end   = (static_cast<size_t>(lane + 1u) * num_queries) / active;
                    for (size_t q = begin; q < end; ++q) {
                        const uint64_t r = row_indices[q] % max_r;
                        memcpy(out_rows + q * rb, base + r * rb, rb);
                    }
                });
            }
            ++stats_.vram_gather_batches;
            return 0;
        }

        /* Step 1: O(1)-Clear Generation-Stamped Fibonacci-Hash Deduplication */
        dedup_.reserve(num_queries);
        dedup_.clear();

        if (query_to_unique_.size() < num_queries) query_to_unique_.resize(num_queries);
        unique_rows_.clear();

        const uint64_t shard_tag = (pack_layer_shard(layer_id, shard_idx) + 1ULL) << 38u;
        const uint64_t max_r = sh->total_rows;

        for (size_t q = 0u; q < num_queries; ++q) {
            const uint64_t r = row_indices[q] % max_r;
            const uint64_t key = shard_tag | (r & ((1ULL << 38u) - 1ULL));
            uint32_t uid = 0u;
            if (dedup_.find_or_insert(key, &uid)) {
                unique_rows_.push_back(UniqueRow{r, key, sh->region_offset + r * rb, uid, false});
            } else {
                ++stats_.dedup_hits;
            }
            query_to_unique_[q] = uid;
        }

        const size_t n_unique = unique_rows_.size();
        const size_t unique_buf_bytes = n_unique * rb;
        if (unique_scratch_.size() < unique_buf_bytes) unique_scratch_.resize(unique_buf_bytes);

        /* Step 2: Check Bounded Direct-Mapped Host Hot-Row Cache (0 B GPU RAM) */
        misses_.clear();
        const bool use_cache = (cfg_.hot_cache_slots > 0u && hot_cache_.row_bytes() == rb);
        for (size_t u = 0u; u < n_unique; ++u) {
            uint8_t* dst = unique_scratch_.data() + u * rb;
            if (use_cache && hot_cache_.lookup(unique_rows_[u].cache_key, dst)) {
                unique_rows_[u].from_cache = true;
                ++stats_.hot_cache_hits;
            } else {
                if (use_cache) ++stats_.hot_cache_misses;
                misses_.push_back(u);
            }
        }

        /* Step 3: Fetch remaining misses via Adaptive mincore Warm-Mmap OR 32-Lane StaticLanding pread */
        if (!misses_.empty()) {
            std::sort(misses_.begin(), misses_.end(), [&](size_t a, size_t b) {
                return unique_rows_[a].file_off < unique_rows_[b].file_off;
            });

            sorted_offs_.resize(misses_.size());
            for (size_t i = 0u; i < misses_.size(); ++i) {
                sorted_offs_[i] = unique_rows_[misses_[i]].file_off;
            }

            bool intact = true;
            if (sh->mmap_file.map_ptr) {
                intact = sh->mmap_file.part_file_intact();
                if (!intact) ++stats_.intact_guard_failures;
            } else {
                intact = false;
            }

            bool warm_hit = intact && probe_warm_mincore(*sh, sorted_offs_.data(), sorted_offs_.size());

            if (warm_hit) {
                const uint8_t* base = sh->mmap_file.map_ptr;
                if (misses_.size() <= cfg_.warm_inline_threshold) {
                    for (size_t idx : misses_) {
                        const UniqueRow& ur = unique_rows_[idx];
                        memcpy(unique_scratch_.data() + idx * rb, base + ur.file_off, rb);
                    }
                    ++stats_.warm_mmap_inline_batches;
                } else {
                    const uint32_t lanes = static_cast<uint32_t>(
                        std::min<size_t>(cfg_.warm_parallel_lanes, misses_.size()));
                    pool_->dispatch(lanes, [&](uint32_t lane, uint32_t active) {
                        const size_t begin = (static_cast<size_t>(lane) * misses_.size()) / active;
                        const size_t end   = (static_cast<size_t>(lane + 1u) * misses_.size()) / active;
                        for (size_t k = begin; k < end; ++k) {
                            const size_t idx = misses_[k];
                            const UniqueRow& ur = unique_rows_[idx];
                            memcpy(unique_scratch_.data() + idx * rb, base + ur.file_off, rb);
                        }
                    });
                    ++stats_.warm_mmap_parallel_batches;
                }
            } else {
                /* Cold Miss: Coalesced Lock-Free 32-Lane StaticLanding F_RDAHEAD=0 pread */
                int rc = execute_cold_pread_locked(*sh);
                if (rc != 0) return rc;
                ++stats_.cold_pread_batches;
            }

            /* Insert freshly fetched misses into bounded host hot-row cache */
            if (use_cache) {
                for (size_t idx : misses_) {
                    hot_cache_.insert(unique_rows_[idx].cache_key, unique_scratch_.data() + idx * rb);
                }
            }
        }

        /* Step 4: Scatter unique rows into final caller output buffer */
        for (size_t q = 0u; q < num_queries; ++q) {
            const uint32_t uid = query_to_unique_[q];
            memcpy(out_rows + q * rb, unique_scratch_.data() + static_cast<size_t>(uid) * rb, rb);
        }
        return 0;
    }

    const BeFastEngramShard* find_shard(uint32_t layer_id, uint32_t shard_idx = 0u) const {
        auto it = layer_to_shard_idx_.find(pack_layer_shard(layer_id, shard_idx));
        if (it != layer_to_shard_idx_.end()) return &shards_[it->second];
        /* Fallback to monolithic ngram_table.bin registered at layer_id=0 */
        auto it0 = layer_to_shard_idx_.find(pack_layer_shard(0u, shard_idx));
        if (it0 != layer_to_shard_idx_.end()) return &shards_[it0->second];
        return nullptr;
    }

    bool all_lanes_user_initiated_qos() const {
        return pool_ && pool_->all_lanes_user_initiated_qos();
    }

    void set_coalesce_mode(BeEngramCoalesceMode m) { cfg_.coalesce_mode = m; }
    void set_force_cold_for_test(bool v) { cfg_.force_cold_for_test = v; }
    void clear_hot_cache() { hot_cache_.clear(); }

    BeFastEngramStats stats() const {
        std::lock_guard<std::mutex> lk(gather_mu_);
        return stats_;
    }

    const BeEngramHotRowCache& hot_cache() const { return hot_cache_; }
    const BeRowDedup& dedup() const { return dedup_; }
    const uint8_t* uma_base_ptr() const { return uma_single_alloc_; }

private:
    struct UniqueRow {
        uint64_t row_idx = 0ULL;
        uint64_t cache_key = 0ULL;
        uint64_t file_off = 0ULL;
        uint32_t uid = 0u;
        bool     from_cache = false;
    };

    struct ColdSpan {
        uint64_t file_off = 0ULL;
        uint64_t byte_len = 0ULL;
        size_t   first_miss_idx = 0u;
        size_t   miss_count = 0u;
        bool     single_direct = false;
    };

    static inline uint64_t pack_layer_shard(uint32_t layer_id, uint32_t shard_idx) {
        return (static_cast<uint64_t>(layer_id) << 16u) | static_cast<uint64_t>(shard_idx & 0xFFFFu);
    }

    int execute_cold_pread_locked(const BeFastEngramShard& sh) {
        const uint32_t rb = sh.row_bytes;
        uint64_t max_gap = 0ULL;
        if (cfg_.coalesce_mode == BE_ENGRAM_COALESCE_GAP_4K)       max_gap = 4096ULL;
        else if (cfg_.coalesce_mode == BE_ENGRAM_COALESCE_GAP_16K) max_gap = 16384ULL;
        else                                                       max_gap = 0ULL; /* exact 1.000x read amp */

        const uint64_t max_blob = std::max<uint64_t>(rb, cfg_.max_coalesce_blob_bytes);

        cold_spans_.clear();
        size_t i = 0u;
        while (i < misses_.size()) {
            const uint64_t f0 = unique_rows_[misses_[i]].file_off;
            uint64_t span_start = f0;
            uint64_t span_end   = f0 + rb;
            size_t first_idx = i;
            size_t cnt = 1u;
            ++i;
            while (i < misses_.size()) {
                const uint64_t fn = unique_rows_[misses_[i]].file_off;
                const uint64_t gap = (fn > span_end) ? (fn - span_end) : 0ULL;
                if (gap > max_gap) break;
                const uint64_t new_end = std::max(span_end, fn + rb);
                if (new_end - span_start > max_blob) break;
                span_end = new_end;
                ++cnt;
                ++i;
            }
            cold_spans_.push_back(ColdSpan{
                span_start, span_end - span_start, first_idx, cnt, (cnt == 1u)
            });
        }

        const uint32_t active_lanes = static_cast<uint32_t>(
            std::min<size_t>(cfg_.cold_lanes, cold_spans_.size()));
        struct LaneStats { uint64_t bytes = 0ULL; uint64_t calls = 0ULL; int err = 0; };
        std::vector<LaneStats> lstats(active_lanes);

        pool_->dispatch(active_lanes, [&](uint32_t lane, uint32_t active) {
            const size_t begin = (static_cast<size_t>(lane) * cold_spans_.size()) / active;
            const size_t end   = (static_cast<size_t>(lane + 1u) * cold_spans_.size()) / active;
            LaneStats& ls = lstats[lane];
            std::vector<uint8_t> bounce;
            for (size_t si = begin; si < end; ++si) {
                const ColdSpan& sp = cold_spans_[si];
                if (sp.single_direct) {
                    const size_t u_idx = misses_[sp.first_miss_idx];
                    int rc = be_engram_pread_all(
                        sh.mmap_file.fd, unique_scratch_.data() + u_idx * rb,
                        static_cast<size_t>(sp.byte_len), sp.file_off, &ls.bytes, &ls.calls);
                    if (rc != 0 && ls.err == 0) ls.err = rc;
                } else {
                    if (bounce.size() < static_cast<size_t>(sp.byte_len)) {
                        bounce.resize(static_cast<size_t>(sp.byte_len));
                    }
                    int rc = be_engram_pread_all(
                        sh.mmap_file.fd, bounce.data(),
                        static_cast<size_t>(sp.byte_len), sp.file_off, &ls.bytes, &ls.calls);
                    if (rc != 0) {
                        if (ls.err == 0) ls.err = rc;
                        continue;
                    }
                    for (size_t k = 0u; k < sp.miss_count; ++k) {
                        const size_t u_idx = misses_[sp.first_miss_idx + k];
                        const size_t rel = static_cast<size_t>(unique_rows_[u_idx].file_off - sp.file_off);
                        memcpy(unique_scratch_.data() + u_idx * rb, bounce.data() + rel, rb);
                    }
                }
            }
        });

        int first_err = 0;
        for (const auto& ls : lstats) {
            stats_.pread_bytes    += ls.bytes;
            stats_.pread_syscalls += ls.calls;
            if (first_err == 0 && ls.err != 0) first_err = ls.err;
        }
        stats_.pread_logical_bytes += static_cast<uint64_t>(misses_.size()) * rb;
        return first_err;
    }

    Config cfg_{};
    size_t page_size_ = 4096u;
    std::unique_ptr<BeStaticLandingPool> pool_;
    std::vector<BeFastEngramShard> shards_;
    std::unordered_map<uint64_t, uint32_t> layer_to_shard_idx_;

    uint8_t* uma_single_alloc_ = nullptr;
    size_t   uma_single_alloc_bytes_ = 0u;

    mutable std::mutex gather_mu_;
    BeRowDedup dedup_;
    BeEngramHotRowCache hot_cache_;
    std::vector<uint32_t> query_to_unique_;
    std::vector<UniqueRow> unique_rows_;
    std::vector<uint8_t> unique_scratch_;
    std::vector<size_t> misses_;
    std::vector<uint64_t> sorted_offs_;
    std::vector<ColdSpan> cold_spans_;
    BeFastEngramStats stats_{};
};

/* ============================================================================
 * 8. 3-Slot Rotating BeEngramStageRing (is_idle() Refcount/Fence Race Fix)
 *    & Chained (L1->L11->L21->L31) / Parallel (L1+L14) Async Prefetch
 * ============================================================================ */

class BeEngramStageRing {
public:
    static constexpr uint32_t kNumSlots = 3u;

    struct Slot {
        uint8_t* ptr = nullptr;
        size_t   capacity_bytes = 0u;
        bool     owns_mem = false;
        uint32_t layer_id = 0u;
        uint32_t chunk_id = 0u;
        size_t   valid_bytes = 0u;
        int      last_err = 0;
        std::atomic<uint32_t> refcount{0u};
        std::atomic<bool>     io_in_flight{false};
        std::atomic<bool>     ready{false};
        std::atomic<uint64_t> required_fence{0ULL};
        std::atomic<uint64_t> completed_fence{0ULL};

        /* Zero-overwrite race invariant: slot is writable ONLY when refcount==0, no I/O, and GPU fence cleared! */
        inline bool is_idle() const {
            return refcount.load(std::memory_order_acquire) == 0u &&
                   !io_in_flight.load(std::memory_order_acquire) &&
                   completed_fence.load(std::memory_order_acquire) >= required_fence.load(std::memory_order_acquire);
        }
    };

    BeEngramStageRing() = default;
    ~BeEngramStageRing() { destroy(); }

    BeEngramStageRing(const BeEngramStageRing&) = delete;
    BeEngramStageRing& operator=(const BeEngramStageRing&) = delete;

    int init(size_t bytes_per_slot, uint8_t* ext_slots[3] = nullptr) {
        destroy();
        if (bytes_per_slot == 0u) return -EINVAL;
        const size_t aligned = (bytes_per_slot + 4095u) & ~size_t(4095u);
        for (uint32_t i = 0u; i < kNumSlots; ++i) {
            if (ext_slots && ext_slots[i]) {
                slots_[i].ptr = ext_slots[i];
                slots_[i].owns_mem = false;
            } else {
                void* raw = nullptr;
                if (posix_memalign(&raw, 4096u, aligned) != 0 || !raw) {
                    destroy();
                    return -ENOMEM;
                }
                memset(raw, 0, aligned);
                slots_[i].ptr = static_cast<uint8_t*>(raw);
                slots_[i].owns_mem = true;
            }
            slots_[i].capacity_bytes = bytes_per_slot;
            slots_[i].refcount.store(0u, std::memory_order_relaxed);
            slots_[i].io_in_flight.store(false, std::memory_order_relaxed);
            slots_[i].ready.store(false, std::memory_order_relaxed);
            slots_[i].required_fence.store(0ULL, std::memory_order_relaxed);
            slots_[i].completed_fence.store(0ULL, std::memory_order_relaxed);
        }
        cursor_ = 0u;
        waits_on_busy_ = 0ULL;
        return 0;
    }

    void destroy() {
        for (uint32_t i = 0u; i < kNumSlots; ++i) {
            if (slots_[i].owns_mem && slots_[i].ptr) {
                free(slots_[i].ptr);
            }
            slots_[i].ptr = nullptr;
            slots_[i].capacity_bytes = 0u;
            slots_[i].owns_mem = false;
        }
    }

    /*
     * Acquire the next rotating idle slot for CPU prefetch writing.
     * NEVER overwrites a slot whose `is_idle()` is false (blocks cleanly until GPU finishes!).
     */
    uint32_t acquire_writable_slot(uint32_t layer_id, uint32_t chunk_id) {
        std::unique_lock<std::mutex> lk(mu_);
        while (true) {
            for (uint32_t step = 0u; step < kNumSlots; ++step) {
                const uint32_t cand = (cursor_ + step) % kNumSlots;
                if (slots_[cand].is_idle()) {
                    slots_[cand].refcount.store(1u, std::memory_order_release);
                    slots_[cand].io_in_flight.store(true, std::memory_order_release);
                    slots_[cand].ready.store(false, std::memory_order_release);
                    slots_[cand].layer_id    = layer_id;
                    slots_[cand].chunk_id    = chunk_id;
                    slots_[cand].valid_bytes = 0u;
                    slots_[cand].last_err    = 0;
                    cursor_ = (cand + 1u) % kNumSlots;
                    return cand;
                }
            }
            ++waits_on_busy_;
            cv_.wait(lk);
        }
    }

    void mark_io_ready(uint32_t slot_idx, size_t valid_bytes, int err) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            Slot& s = slots_[slot_idx];
            s.valid_bytes = valid_bytes;
            s.last_err    = err;
            s.io_in_flight.store(false, std::memory_order_release);
            s.ready.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    /* Wait until a slot containing `(layer_id, chunk_id)` finishes I/O; retains ref for GPU consumer. */
    int wait_ready_slot(uint32_t layer_id, uint32_t chunk_id, uint32_t* out_slot_idx) {
        std::unique_lock<std::mutex> lk(mu_);
        uint32_t found = kNumSlots;
        cv_.wait(lk, [&]() {
            for (uint32_t i = 0u; i < kNumSlots; ++i) {
                if (slots_[i].refcount.load(std::memory_order_acquire) > 0u &&
                    slots_[i].ready.load(std::memory_order_acquire) &&
                    slots_[i].layer_id == layer_id &&
                    slots_[i].chunk_id == chunk_id) {
                    found = i;
                    return true;
                }
            }
            return false;
        });
        if (out_slot_idx) *out_slot_idx = found;
        return slots_[found].last_err;
    }

    /* Retain slot with a GPU fence value (e.g. Metal command buffer serial) before releasing CPU ref. */
    void attach_gpu_fence(uint32_t slot_idx, uint64_t fence_val) {
        std::lock_guard<std::mutex> lk(mu_);
        slots_[slot_idx].refcount.fetch_add(1u, std::memory_order_acq_rel);
        slots_[slot_idx].required_fence.store(fence_val, std::memory_order_release);
    }

    /* Called by GPU completion handler (or synchronous consumer) when GPU is done reading slot. */
    void release_slot(uint32_t slot_idx, uint64_t completed_fence_val = 0ULL) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            Slot& s = slots_[slot_idx];
            if (completed_fence_val > 0ULL) {
                uint64_t cur = s.completed_fence.load(std::memory_order_acquire);
                if (completed_fence_val > cur) {
                    s.completed_fence.store(completed_fence_val, std::memory_order_release);
                }
            }
            uint32_t prev = s.refcount.load(std::memory_order_acquire);
            if (prev > 0u) {
                uint32_t rem = s.refcount.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
                if (rem == 0u) {
                    s.ready.store(false, std::memory_order_release);
                }
            }
        }
        cv_.notify_all();
    }

    Slot& slot(uint32_t idx) { return slots_[idx]; }
    const Slot& slot(uint32_t idx) const { return slots_[idx]; }
    uint64_t waits_on_busy() const { return waits_on_busy_; }

private:
    Slot slots_[kNumSlots];
    uint32_t cursor_ = 0u;
    uint64_t waits_on_busy_ = 0ULL;
    std::mutex mu_;
    std::condition_variable cv_;
};

enum BeEngramPrefetchTopology : uint32_t {
    BE_ENGRAM_PREFETCH_CHAINED  = 0u, /* e.g., L1 -> L11 -> L21 -> L31 -> nextChunk */
    BE_ENGRAM_PREFETCH_PARALLEL = 1u  /* e.g., L1 + L14 launched concurrently       */
};

/*
 * Async Prefetch Scheduler supporting Chained (L1->L11->L21->L31) & Parallel (L1+L14)
 * topologies writing into the 3-slot race-free `BeEngramStageRing`.
 */
class BeEngramPrefetchScheduler {
public:
    struct Job {
        uint32_t layer_id = 0u;
        uint32_t shard_idx = 0u;
        uint32_t chunk_id = 0u;
        std::vector<uint64_t> row_indices;
    };

    BeEngramPrefetchScheduler() = default;
    ~BeEngramPrefetchScheduler() { shutdown(); }

    BeEngramPrefetchScheduler(const BeEngramPrefetchScheduler&) = delete;
    BeEngramPrefetchScheduler& operator=(const BeEngramPrefetchScheduler&) = delete;

    int init(BeFastEngramReader* reader, BeEngramStageRing* ring, BeEngramPrefetchTopology topo, std::vector<uint32_t> layers) {
        shutdown();
        if (!reader || !ring || layers.empty()) return -EINVAL;
        reader_   = reader;
        ring_     = ring;
        topology_ = topo;
        layers_   = std::move(layers);
        stop_     = false;
        completed_jobs_.store(0u, std::memory_order_relaxed);
        worker_ = std::thread([this]() { run_loop(); });
        return 0;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        queue_.clear();
    }

    /* Enqueue one prefetch job directly. */
    void enqueue(Job job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(job));
        }
        cv_.notify_one();
    }

    /*
     * Start a chunk according to the configured topology:
     *  - CHAINED (`L1 -> L11 -> L21 -> L31`): starts `layers_[0]` (`L1`) immediately; subsequent
     *    layers are chained automatically when `acquire_and_advance()` is called!
     *  - PARALLEL (`L1 + L14`): enqueues ALL layers in `layers_` immediately into separate slots!
     */
    void start_chunk(
        uint32_t chunk_id,
        const std::function<std::vector<uint64_t>(uint32_t /*layer_id*/)>& build_rows_fn
    ) {
        if (topology_ == BE_ENGRAM_PREFETCH_PARALLEL) {
            for (uint32_t lid : layers_) {
                enqueue(Job{lid, 0u, chunk_id, build_rows_fn(lid)});
            }
        } else {
            enqueue(Job{layers_[0], 0u, chunk_id, build_rows_fn(layers_[0])});
        }
    }

    /*
     * Wait for `(layer_id, chunk_id)` to land in the 3-slot ring, AND if in CHAINED mode,
     * immediately trigger async prefetch of the next layer in the chain (`L1->L11->L21->L31`)!
     */
    int acquire_and_advance(
        uint32_t layer_id,
        uint32_t chunk_id,
        uint32_t* out_slot_idx,
        const std::function<std::vector<uint64_t>(uint32_t /*next_layer_id*/)>& next_rows_fn = nullptr
    ) {
        int rc = ring_->wait_ready_slot(layer_id, chunk_id, out_slot_idx);
        if (topology_ == BE_ENGRAM_PREFETCH_CHAINED && next_rows_fn) {
            for (size_t i = 0u; i + 1u < layers_.size(); ++i) {
                if (layers_[i] == layer_id) {
                    uint32_t next_lid = layers_[i + 1u];
                    enqueue(Job{next_lid, 0u, chunk_id, next_rows_fn(next_lid)});
                    break;
                }
            }
        }
        return rc;
    }

    uint64_t completed_jobs() const { return completed_jobs_.load(std::memory_order_acquire); }

private:
    void run_loop() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }

            const BeFastEngramShard* sh = reader_->find_shard(job.layer_id, job.shard_idx);
            const size_t need_bytes = sh ? (job.row_indices.size() * sh->row_bytes) : 0u;
            uint32_t slot_idx = ring_->acquire_writable_slot(job.layer_id, job.chunk_id);
            BeEngramStageRing::Slot& s = ring_->slot(slot_idx);

            int rc = 0;
            if (!sh) {
                rc = -ENOENT;
            } else if (need_bytes > s.capacity_bytes) {
                rc = -ENOSPC;
            } else {
                rc = reader_->gather_rows(
                    job.layer_id, job.shard_idx,
                    job.row_indices.data(), job.row_indices.size(), s.ptr);
            }
            ring_->mark_io_ready(slot_idx, (rc == 0) ? need_bytes : 0u, rc);
            completed_jobs_.fetch_add(1u, std::memory_order_release);
        }
    }

    BeFastEngramReader* reader_ = nullptr;
    BeEngramStageRing* ring_ = nullptr;
    BeEngramPrefetchTopology topology_ = BE_ENGRAM_PREFETCH_CHAINED;
    std::vector<uint32_t> layers_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    bool stop_ = false;
    std::atomic<uint64_t> completed_jobs_{0u};
    std::thread worker_;
};

#endif /* BLOODENGINE_ENGRAM_FAST_H */
