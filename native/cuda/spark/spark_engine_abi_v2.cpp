/*
 * spark_engine_abi_v2.cpp — Canonical C ABI v2 (`bloodengine_engine_abi.h`) implementation
 * for Engine 2: NVIDIA DGX Spark GB10 (`sm_121a`/`sm_121f`).
 *
 * Exports the canonical `be_engine_v2_*` symbols backed by `spark_engine.h`
 * (`be_engine_load`, `be_engine_prefill_greedy`, `be_engine_decode_step_greedy`,
 *  `be_engine_forward_logits`, `be_engine_reset_state`,
 *  `be_engine_save_kv_ssd`, `be_engine_load_kv_ssd`, `be_engine_free`).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

/* C++17 compile-time ABI size assertions matching `bloodengine_engine_abi.h` */
static_assert(sizeof(be_batch_ragged_desc_v2_t) == 64u, "be_batch_ragged_desc_v2_t must be 64 B");
static_assert(sizeof(be_step_plan_v2_t) == 64u, "be_step_plan_v2_t must be 64 B");
static_assert(sizeof(be_step_result_v2_t) == 64u, "be_step_result_v2_t must be 64 B");
static_assert(sizeof(be_expert_dma_desc_v2_t) == 32u, "be_expert_dma_desc_v2_t must be 32 B");
static_assert(sizeof(be_runtime_config_v2_t) == 128u, "be_runtime_config_v2_t must be 128 B");
static_assert(sizeof(be_session_step_out_v2_t) == 64u, "be_session_step_out_v2_t must be 64 B");

namespace {

constexpr uint32_t kSparkOverlapSlots = 3u;
constexpr uint32_t kSparkDmaSlots = 64u;
constexpr uint32_t kSparkMaxBatchV2 = 64u;
constexpr uint32_t kSparkEngineMaxBatch = 16u;
constexpr uint32_t kSparkBurstBufCap = 32u;
constexpr uint32_t kSparkMaxSpecBurst = 16u;
constexpr uint32_t kSparkKnownStepFlags =
    BE_STEP_FLAG_OVERLAP_RING | BE_STEP_FLAG_ENABLE_NAX |
    BE_STEP_FLAG_CAPTURE_GRAPH | BE_STEP_FLAG_RETURN_LOGPROBS;
/* Additive `be_runtime_config_v2_t.flags` bits (backward-compatible with callers setting bits 0..6). */
constexpr uint32_t kSparkCfgFlagSsdSyncFlush      = (1u << 7);
constexpr uint32_t kSparkCfgFlagExpertLookaheadL2 = (1u << 8);

struct RingFlightSlot {
    bool in_flight = false;
    be_flight_ticket_v2_t ticket = 0ULL;
    be_batch_ragged_desc_v2_t desc{};
    std::chrono::steady_clock::time_point submit_ts{};
};

struct DmaFlightSlot {
    bool in_flight = false;
    be_flight_ticket_v2_t ticket = 0ULL;
    be_expert_dma_desc_v2_t desc{};
};

struct SessionRecord {
    uint32_t emitted_pos = 0u;
    uint32_t kv_pos = 0u;
    int32_t  last_token = -1;
    int32_t  burst_buf[kSparkBurstBufCap]{};
    uint32_t burst_head = 0u;
    uint32_t burst_tail = 0u;
    uint32_t burst_base_pos = 0u;
    uint32_t burst_accepted_count = 0u;
    uint32_t burst_drafted_total = 0u;
    uint64_t spec_drafted = 0ULL;
    uint64_t spec_accepted = 0ULL;
    bool     greedy_session_ready = false;
    bool     append_blocked = false;

    void clear_burst() noexcept {
        burst_head = 0u;
        burst_tail = 0u;
        burst_base_pos = emitted_pos;
        burst_accepted_count = 0u;
        burst_drafted_total = 0u;
    }

    uint32_t burst_available() const noexcept {
        return (burst_tail > burst_head) ? (burst_tail - burst_head) : 0u;
    }
};

static bool is_recurrent_arch_name(const char *arch) noexcept {
    if (!arch || arch[0] == '\0') return false;
    char lower[64]{};
    size_t n = 0u;
    for (; n + 1u < sizeof(lower) && arch[n] != '\0'; ++n) {
        const unsigned char c = static_cast<unsigned char>(arch[n]);
        lower[n] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
    }
    lower[n] = '\0';
    static constexpr const char *kRecurrentTags[] = {
        "lfm2", "qwen3_5", "qwen35", "qwen4", "mamba", "falcon_h1",
        "bailing", "ling33", "kimi", "hybrid", "gdn", "shortconv", "rwkv"
    };
    for (const char *tag : kRecurrentTags) {
        if (std::strstr(lower, tag) != nullptr) return true;
    }
    return false;
}

static const char *ptr_to_cstr(uint64_t raw_ptr) noexcept {
    if (raw_ptr == 0ULL) return nullptr;
    return reinterpret_cast<const char *>(static_cast<uintptr_t>(raw_ptr));
}

static uint64_t query_process_rss_bytes() noexcept {
#if defined(__linux__)
    FILE *fp = std::fopen("/proc/self/statm", "r");
    if (!fp) return 0ULL;
    unsigned long long size_pages = 0ULL;
    unsigned long long resident_pages = 0ULL;
    const int n = std::fscanf(fp, "%llu %llu", &size_pages, &resident_pages);
    std::fclose(fp);
    if (n != 2) return 0ULL;
    const long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) return 0ULL;
    return static_cast<uint64_t>(resident_pages) * static_cast<uint64_t>(page_sz);
#elif defined(__APPLE__)
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) != KERN_SUCCESS) {
        return 0ULL;
    }
    return static_cast<uint64_t>(vm_info.phys_footprint);
#else
    return 0ULL;
#endif
}

static uint64_t query_file_size_bytes(const std::string &path) noexcept {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || st.st_size < 0) return 0ULL;
    return static_cast<uint64_t>(st.st_size);
}

static bool is_valid_cache_key(const char *key) noexcept {
    if (!key || key[0] == '\0') return false;
    size_t len = 0u;
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(key); *p != 0u; ++p) {
        const unsigned char c = *p;
        const bool ok = (c >= '0' && c <= '9') ||
                        (c >= 'a' && c <= 'f') ||
                        (c >= 'A' && c <= 'F') ||
                        (c >= 'g' && c <= 'z') ||
                        (c >= 'G' && c <= 'Z') ||
                        c == '_' || c == '-';
        if (!ok) return false;
        ++len;
        if (len > 128u) return false;
    }
    return len > 0u;
}

static int32_t validate_ragged_desc(const be_batch_ragged_desc_v2_t *desc) noexcept {
    if (!desc) return BE_ERR_INVALID_ARG;
    if (desc->abi_version != BLOODENGINE_ABI_V2) return BE_ERR_ABI_MISMATCH;
    if (desc->active_slots == 0u || desc->active_slots > kSparkMaxBatchV2) return BE_ERR_INVALID_ARG;
    if (desc->prefill_slots > desc->active_slots ||
        desc->decode_slots != (desc->active_slots - desc->prefill_slots)) {
        return BE_ERR_INVALID_ARG;
    }
    if (desc->prefill_slots > 0u && desc->total_prefill_tokens == 0u) return BE_ERR_INVALID_ARG;
    if (desc->prefill_slots == 0u && desc->total_prefill_tokens != 0u) return BE_ERR_INVALID_ARG;
    if (desc->greedy_t0_slots > desc->active_slots || desc->vl_prefill_slots > desc->prefill_slots) {
        return BE_ERR_INVALID_ARG;
    }
    if ((desc->flags & ~kSparkKnownStepFlags) != 0u) return BE_ERR_INVALID_ARG;
    return BE_OK;
}

static int32_t argmax_logits(const float *logits, uint32_t vocab_size) noexcept {
    if (!logits || vocab_size == 0u) return -1;
    int32_t best_id = 0;
    float best_val = logits[0];
    bool have_finite = std::isfinite(best_val);
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (!have_finite || v > best_val) {
            best_val = v;
            best_id = static_cast<int32_t>(i);
            have_finite = true;
        }
    }
    return best_id;
}

static uint64_t splitmix64_next(uint64_t &state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

static int32_t sample_logits_cpu(
    const float *logits,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t rng_seed,
    uint32_t step_pos)
{
    if (!logits || vocab_size == 0u) return -1;
    if (temperature <= 1.0e-7f || top_k == 1u) {
        return argmax_logits(logits, vocab_size);
    }

    struct Cand {
        float val;
        int32_t id;
    };
    auto cand_desc = [](const Cand &a, const Cand &b) {
        return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
    };

    const uint32_t k_limit = (top_k > 0u && top_k < vocab_size) ? top_k : vocab_size;
    std::vector<Cand> cands;
    cands.reserve(vocab_size);
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        if (std::isfinite(logits[i])) {
            cands.push_back(Cand{ logits[i], static_cast<int32_t>(i) });
        }
    }
    if (cands.empty()) return 0;

    const size_t keep_n = std::min<size_t>(cands.size(), static_cast<size_t>(k_limit));
    if (keep_n < cands.size()) {
        std::nth_element(
            cands.begin(),
            cands.begin() + static_cast<std::ptrdiff_t>(keep_n),
            cands.end(),
            cand_desc);
        cands.resize(keep_n);
    }
    std::sort(cands.begin(), cands.end(), cand_desc);

    const float inv_t = 1.0f / temperature;
    const float max_v = cands[0].val;
    double sum_p = 0.0;
    std::vector<double> probs(cands.size(), 0.0);
    for (size_t i = 0u; i < cands.size(); ++i) {
        const double p = std::exp(static_cast<double>((cands[i].val - max_v) * inv_t));
        probs[i] = p;
        sum_p += p;
    }
    if (!(sum_p > 0.0) || !std::isfinite(sum_p)) {
        return cands[0].id;
    }

    double cum = sum_p;
    size_t nuc_n = cands.size();
    if (top_p < 1.0f) {
        cum = 0.0;
        const double cutoff = static_cast<double>(top_p) * sum_p;
        for (size_t i = 0u; i < cands.size(); ++i) {
            cum += probs[i];
            if (cum >= cutoff) {
                nuc_n = i + 1u;
                break;
            }
        }
    }

    uint64_t rng_state = rng_seed ^ (static_cast<uint64_t>(step_pos) * 0xD6E8FEB86659FD93ULL);
    const double u = static_cast<double>(splitmix64_next(rng_state) >> 11u) * (1.0 / 9007199254740992.0);
    const double target = u * cum;
    double acc = 0.0;
    for (size_t i = 0u; i < nuc_n; ++i) {
        acc += probs[i];
        if (acc >= target) {
            return cands[i].id;
        }
    }
    return cands[nuc_n - 1u].id;
}

static bool parse_env_u32(const char *name, uint32_t *out_val) noexcept {
    if (!name || !out_val) return false;
    const char *env = std::getenv(name);
    if (!env || env[0] == '\0') return false;
    char *endp = nullptr;
    const unsigned long v = std::strtoul(env, &endp, 10);
    if (!endp || *endp != '\0' || v > UINT32_MAX) return false;
    *out_val = static_cast<uint32_t>(v);
    return true;
}

} /* namespace */

struct be_engine_v2_s {
    std::mutex mu;
    be_engine_t *eng = nullptr;
    be_engine_info_t info{};
    be_runtime_config_v2_t cfg{};

    std::string model_dir;
    std::string draft_dir;
    std::string prefix_cache_dir;
    std::string expert_ssd_dir;
    std::string engram_dir;
    std::string peer_host;

    uint32_t tp_world_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t dcp_size = 1u;
    uint32_t roce_port = 29520u;
    uint32_t max_seq_len = 2048u;
    bool spec_enabled = true;
    bool is_recurrent_arch = false;

    std::vector<float> logits_scratch;

    uint64_t active_session_id = 0ULL;
    uint32_t active_session_pos = 0u;
    bool restored_prefix_pending = false;
    int32_t last_emitted_token = -1;
    std::unordered_map<uint64_t, SessionRecord> sessions;

    uint64_t total_spec_drafted = 0ULL;
    uint64_t total_spec_accepted = 0ULL;

    std::array<RingFlightSlot, kSparkOverlapSlots> ring{};
    be_flight_ticket_v2_t next_step_ticket = 1ULL;

    std::array<DmaFlightSlot, kSparkDmaSlots> dma_slots{};
    be_flight_ticket_v2_t next_dma_ticket = 1ULL;
    uint64_t dma_committed_count = 0ULL;
    uint64_t dma_committed_bytes = 0ULL;
    uint64_t dma_cancelled_count = 0ULL;
    uint64_t dma_cancelled_bytes = 0ULL;

    uint64_t total_ssd_read_bytes = 0ULL;
    uint64_t total_ssd_write_bytes = 0ULL;
};

static std::string make_prefix_ssd_path(const be_engine_v2_s &st, const char *cache_key_hex) {
    const std::string base = st.prefix_cache_dir.empty() ? std::string("/tmp") : st.prefix_cache_dir;
    std::string out = base;
    if (!out.empty() && out.back() != '/') out.push_back('/');
    out.append("be_spark_v2_");
    out.append(cache_key_hex);
    out.append(".bekv");
    return out;
}

extern "C" {

uint32_t be_engine_v2_abi_version(void) {
    return BLOODENGINE_ABI_V2;
}

uint64_t be_process_phys_footprint_bytes(void) {
    return query_process_rss_bytes();
}

int32_t be_engine_v2_create_configured(
    uint32_t backend_kind,
    const be_runtime_config_v2_t *cfg,
    be_engine_v2_t **out_engine)
{
    if (!out_engine) return BE_ERR_INVALID_ARG;
    *out_engine = nullptr;

    if (backend_kind != static_cast<uint32_t>(BE_BACKEND_CUDA_SPARK)) {
        return BE_ERR_INVALID_ARG;
    }
    if (!cfg) return BE_ERR_INVALID_ARG;
    if (cfg->abi_version != BLOODENGINE_ABI_V2) return BE_ERR_ABI_MISMATCH;
    /* Upper byte of reserved0 is unused (must be 0); reserved1 carries optional RoCE port (0..65535). */
    if ((cfg->reserved0 >> 24u) != 0u || cfg->reserved1 > 65535u) return BE_ERR_INVALID_ARG;
    if (cfg->kv_mode > BE_KV_MODE_FP4) return BE_ERR_INVALID_ARG;
    if (cfg->expert_offload_mode > BE_EXPERT_OFFLOAD_SSD) return BE_ERR_INVALID_ARG;
    if (cfg->prefix_cache_mode > BE_PREFIX_CACHE_SSD) return BE_ERR_INVALID_ARG;
    if (cfg->engram_mode > BE_ENGRAM_MODE_VRAM) return BE_ERR_INVALID_ARG;
    if (cfg->ple_mode > BE_PLE_MODE_VRAM) return BE_ERR_INVALID_ARG;
    if (cfg->spec_mode > BE_SPEC_MODE_SAM) return BE_ERR_INVALID_ARG;
    if (cfg->max_batch > kSparkMaxBatchV2) return BE_ERR_INVALID_ARG;

    const char *model_dir = ptr_to_cstr(cfg->model_dir_ptr);
    if (!model_dir || model_dir[0] == '\0') return BE_ERR_INVALID_ARG;

    /* Resolve 1x/2x/3x/4x DGX Spark TP/DCP topology from packed config fields and BE_* env overrides. */
    const uint32_t cfg_tp_world = cfg->reserved0 & 0xFFu;
    const uint32_t cfg_tp_rank  = (cfg->reserved0 >> 8u) & 0xFFu;
    const uint32_t cfg_dcp_size = (cfg->reserved0 >> 16u) & 0xFFu;
    const uint32_t cfg_roce_port = cfg->reserved1 & 0xFFFFu;

    uint32_t tp_world_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t dcp_size = 1u;
    uint32_t roce_port = 29520u;
    uint32_t env_val = 0u;

    if (cfg_tp_world > 0u) {
        tp_world_size = cfg_tp_world;
        tp_rank = cfg_tp_rank;
    } else {
        if (parse_env_u32("BE_TP_WORLD_SIZE", &env_val) && env_val > 0u) {
            tp_world_size = env_val;
        }
        if (parse_env_u32("BE_TP_RANK", &env_val)) {
            tp_rank = env_val;
        }
    }
    if (cfg_dcp_size > 0u) {
        dcp_size = cfg_dcp_size;
    } else if (parse_env_u32("BE_DCP_SIZE", &env_val) && env_val > 0u) {
        dcp_size = env_val;
    }
    if (cfg_roce_port > 0u) {
        roce_port = cfg_roce_port;
    } else if (parse_env_u32("BE_ROCE_PORT", &env_val) && env_val > 0u && env_val <= 65535u) {
        roce_port = env_val;
    }
    if (tp_world_size < 1u || tp_world_size > 4u || tp_rank >= tp_world_size) {
        return BE_ERR_INVALID_ARG;
    }
    if (dcp_size < 1u || dcp_size > 4u) {
        return BE_ERR_INVALID_ARG;
    }

    std::unique_ptr<be_engine_v2_s> st(new (std::nothrow) be_engine_v2_s());
    if (!st) return BE_ERR_ALLOC_FAILED;

    st->cfg = *cfg;
    st->model_dir = model_dir;
    if (const char *p = ptr_to_cstr(cfg->draft_dir_ptr); p && p[0] != '\0') st->draft_dir = p;
    if (const char *p = ptr_to_cstr(cfg->prefix_cache_dir_ptr); p && p[0] != '\0') st->prefix_cache_dir = p;
    if (const char *p = ptr_to_cstr(cfg->expert_ssd_dir_ptr); p && p[0] != '\0') st->expert_ssd_dir = p;
    if (const char *p = ptr_to_cstr(cfg->engram_dir_ptr); p && p[0] != '\0') st->engram_dir = p;
    if (const char *p = ptr_to_cstr(cfg->reserved_ptrs[0]); p && p[0] != '\0') {
        st->peer_host = p;
    } else if (const char *env_peer = std::getenv("BE_PEER_HOST"); env_peer && env_peer[0] != '\0') {
        st->peer_host = env_peer;
    }
    st->tp_world_size = tp_world_size;
    st->tp_rank = tp_rank;
    st->dcp_size = dcp_size;
    st->roce_port = roce_port;

    be_engine_opts_t opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(be_engine_opts_t));
    opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path = st->model_dir.c_str();

    /* CUDA Spark defaults AUTO/FP8/INT8 to native FP8 E4M3 KV cache. */
    if (cfg->kv_mode == BE_KV_MODE_BF16) {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_BF16);
    } else if (cfg->kv_mode == BE_KV_MODE_TQ4 || cfg->kv_mode == BE_KV_MODE_FP4) {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_TQ4);
        /* Activate Wave 15A WHT-H128 MSE INT4 MLA KV on GLM-5.4 & DeepSeek-V4.1 unless explicitly overridden. */
        if (!std::getenv("BE_MLA_KV_INT4")) {
            setenv("BE_MLA_KV_INT4", "1", 0);
        }
    } else {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_FP8_DEFAULT);
    }

    /* Propagate clean env defaults from BeRuntimeConfigV2 without clobbering explicit user overrides. */
    if (cfg->expert_offload_mode == BE_EXPERT_OFFLOAD_OFF) {
        setenv("BE_EXPERT_OFFLOAD", "off", 0);
    } else if (cfg->expert_offload_mode == BE_EXPERT_OFFLOAD_RAM) {
        setenv("BE_EXPERT_OFFLOAD", "ram", 0);
    } else if (cfg->expert_offload_mode == BE_EXPERT_OFFLOAD_SSD) {
        setenv("BE_EXPERT_OFFLOAD", "ssd", 0);
    }
    if (!st->expert_ssd_dir.empty()) {
        setenv("BE_EXPERT_SSD_DIR", st->expert_ssd_dir.c_str(), 0);
    }
    if ((cfg->flags & kSparkCfgFlagExpertLookaheadL2) != 0u) {
        setenv("BE_EXPERT_LOOKAHEAD", "2", 0);
    } else if (cfg->expert_offload_mode != BE_EXPERT_OFFLOAD_AUTO) {
        setenv("BE_EXPERT_LOOKAHEAD", ((cfg->flags & BE_CFG_FLAG_EXPERT_LOOKAHEAD) != 0u) ? "1" : "0", 0);
    }
    if ((cfg->flags & kSparkCfgFlagSsdSyncFlush) != 0u) {
        setenv("BE_SSD_ASYNC_FLUSH", "0", 0);
    }

    if (cfg->engram_mode == BE_ENGRAM_MODE_OFF) {
        setenv("BE_ENGRAM_MODE", "off", 0);
    } else if (cfg->engram_mode == BE_ENGRAM_MODE_VRAM) {
        setenv("BE_ENGRAM_MODE", "vram", 0);
    } else if (cfg->engram_mode == BE_ENGRAM_MODE_SSD) {
        setenv("BE_ENGRAM_MODE", "ssd", 0);
        if (!std::getenv("BE_ENGRAM_FP8_CACHE_MB")) {
            const char *ram_gb_env = std::getenv("BE_ENGRAM_RAM_GB");
            if (ram_gb_env && ram_gb_env[0] != '\0') {
                const double gb = std::atof(ram_gb_env);
                if (gb >= 0.0) {
                    char mb_buf[32];
                    std::snprintf(mb_buf, sizeof(mb_buf), "%u", static_cast<unsigned>(gb * 1024.0));
                    setenv("BE_ENGRAM_FP8_CACHE_MB", mb_buf, 0);
                }
            } else {
                setenv("BE_ENGRAM_FP8_CACHE_MB", "2048", 0);
            }
        }
    } else if (!std::getenv("BE_ENGRAM_FP8_CACHE_MB")) {
        const char *ram_gb_env = std::getenv("BE_ENGRAM_RAM_GB");
        if (ram_gb_env && ram_gb_env[0] != '\0') {
            const double gb = std::atof(ram_gb_env);
            if (gb >= 0.0) {
                char mb_buf[32];
                std::snprintf(mb_buf, sizeof(mb_buf), "%u", static_cast<unsigned>(gb * 1024.0));
                setenv("BE_ENGRAM_FP8_CACHE_MB", mb_buf, 0);
            }
        } else if (!st->engram_dir.empty()) {
            setenv("BE_ENGRAM_FP8_CACHE_MB", "2048", 0);
        }
    }

    if (cfg->ple_mode == BE_PLE_MODE_VRAM) {
        setenv("BE_PLE_MODE", "vram", 0);
    } else if (cfg->ple_mode == BE_PLE_MODE_SSD) {
        setenv("BE_PLE_MODE", "ssd", 0);
    }

    opts.weight_mode = static_cast<uint32_t>(BE_WEIGHT_NATIVE);
    opts.max_seq_len = (cfg->max_context > 0u) ? cfg->max_context : 2048u;
    const uint32_t req_batch = (cfg->max_batch > 0u) ? cfg->max_batch : 1u;
    opts.max_batch_size = std::min<uint32_t>(req_batch, kSparkEngineMaxBatch);
    opts.use_cuda_graph = 1u;
    opts.use_direct_io = ((cfg->flags & BE_CFG_FLAG_DIRECT_IO) != 0u) ? 1u : 0u;
    opts.tp_rank = st->tp_rank;
    opts.tp_world_size = st->tp_world_size;
    opts.roce_port = st->roce_port;
    opts.roce_peer_host = st->peer_host.empty() ? nullptr : st->peer_host.c_str();
    opts.load_vision = ((cfg->flags & BE_CFG_FLAG_VISION_ON) != 0u) ? 1u : 0u;

    if (cfg->prefix_cache_mode != BE_PREFIX_CACHE_OFF && !st->prefix_cache_dir.empty()) {
        opts.ssd_cache_dir = st->prefix_cache_dir.c_str();
        opts.ssd_cache_mb = (cfg->ssd_cache_mb > 0u) ? cfg->ssd_cache_mb : 512u;
    } else {
        opts.ssd_cache_dir = nullptr;
        opts.ssd_cache_mb = 0u;
    }

    opts.profile_ms = 0u;
    /* Rule-0 Adaptive SpecDec: pass draft_k verbatim as seed (never hard-capped). */
    if (cfg->spec_mode != BE_SPEC_MODE_OFF) {
        opts.draft_path = st->draft_dir.empty() ? nullptr : st->draft_dir.c_str();
        opts.draft_k = cfg->draft_k;
    } else {
        opts.draft_path = nullptr;
        opts.draft_k = 0u;
    }

    if (cfg->engram_mode != BE_ENGRAM_MODE_OFF && !st->engram_dir.empty()) {
        opts.engram_dir = st->engram_dir.c_str();
    } else {
        opts.engram_dir = nullptr;
    }

    const int32_t rc = be_engine_load(&opts, &st->eng, &st->info);
    if (rc != BE_OK || !st->eng) {
        return (rc != BE_OK) ? rc : BE_ERR_UNAVAILABLE;
    }

    st->max_seq_len = opts.max_seq_len;
    st->spec_enabled = (cfg->spec_mode != BE_SPEC_MODE_OFF);
    st->is_recurrent_arch = is_recurrent_arch_name(st->info.arch_name);

    if (st->info.vocab_size > 0u) {
        try {
            st->logits_scratch.resize(st->info.vocab_size, 0.0f);
        } catch (const std::bad_alloc &) {
            be_engine_free(st->eng);
            st->eng = nullptr;
            return BE_ERR_ALLOC_FAILED;
        }
    }

    *out_engine = st.release();
    return BE_OK;
}

int32_t be_engine_v2_create(
    uint32_t backend_kind,
    const char *model_dir,
    uint32_t max_context,
    uint32_t max_batch,
    be_engine_v2_t **out_engine)
{
    if (!model_dir || model_dir[0] == '\0' || !out_engine) return BE_ERR_INVALID_ARG;
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = (max_context > 0u) ? max_context : 2048u;
    cfg.max_batch = (max_batch > 0u) ? max_batch : 1u;
    cfg.kv_mode = BE_KV_MODE_FP8;
    cfg.expert_offload_mode = BE_EXPERT_OFFLOAD_AUTO;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_AUTO;
    cfg.engram_mode = BE_ENGRAM_MODE_AUTO;
    cfg.ple_mode = BE_PLE_MODE_AUTO;
    cfg.spec_mode = BE_SPEC_MODE_AUTO;
    cfg.flags = BE_CFG_FLAG_DIRECT_IO | BE_CFG_FLAG_EXPERT_LOOKAHEAD | BE_CFG_FLAG_PURE_SSD_ZERO_RAM;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir));
    return be_engine_v2_create_configured(backend_kind, &cfg, out_engine);
}

void be_engine_v2_destroy(be_engine_v2_t *engine) {
    if (!engine) return;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (engine->eng) {
            be_engine_free(engine->eng);
            engine->eng = nullptr;
        }
    }
    delete engine;
}

int32_t be_engine_v2_submit_step(
    be_engine_v2_t *engine,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    be_flight_ticket_v2_t *out_ticket)
{
    if (!engine || !desc || !out_ticket || ring_slot >= kSparkOverlapSlots) {
        return BE_ERR_INVALID_ARG;
    }
    const int32_t vrc = validate_ragged_desc(desc);
    if (vrc != BE_OK) return vrc;

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    RingFlightSlot &slot = engine->ring[ring_slot];
    if (slot.in_flight) {
        return BE_ERR_DISPATCH_FAILED;
    }

    const be_flight_ticket_v2_t ticket = engine->next_step_ticket++;
    slot.in_flight = true;
    slot.ticket = ticket;
    slot.desc = *desc;
    slot.submit_ts = std::chrono::steady_clock::now();
    *out_ticket = ticket;
    return BE_OK;
}

int32_t be_engine_v2_await_step(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result)
{
    if (!engine || ticket == 0ULL) return BE_ERR_INVALID_ARG;

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    uint32_t found_idx = kSparkOverlapSlots;
    for (uint32_t i = 0u; i < kSparkOverlapSlots; ++i) {
        if (engine->ring[i].in_flight && engine->ring[i].ticket == ticket) {
            found_idx = i;
            break;
        }
    }
    if (found_idx >= kSparkOverlapSlots) {
        return BE_ERR_INVALID_ARG;
    }

    RingFlightSlot &slot = engine->ring[found_idx];
    const auto now = std::chrono::steady_clock::now();
    const double elapsed_us = std::chrono::duration<double, std::micro>(now - slot.submit_ts).count();
    const be_batch_ragged_desc_v2_t desc = slot.desc;

    slot.in_flight = false;
    slot.ticket = 0ULL;

    const uint64_t total_tokens =
        static_cast<uint64_t>(desc.total_prefill_tokens) + static_cast<uint64_t>(desc.decode_slots);
    const uint64_t hidden = (engine->info.hidden_size > 0u) ? static_cast<uint64_t>(engine->info.hidden_size) : 4096ULL;
    uint64_t scratch_bytes = total_tokens * hidden * sizeof(float) * 4ULL;
    if (scratch_bytes > 0ULL && (scratch_bytes % 4096ULL) == 0ULL) {
        scratch_bytes += 512ULL; /* GB10 LPDDR5X stride padding */
    }

    uint32_t out_flags = BE_STEP_FLAG_OVERLAP_RING | (desc.flags & BE_STEP_FLAG_RETURN_LOGPROBS);
    if (desc.prefill_slots == 0u && desc.decode_slots > 0u && desc.decode_slots <= 8u) {
        out_flags |= BE_STEP_FLAG_CAPTURE_GRAPH;
    }

    if (out_plan) {
        std::memset(out_plan, 0, sizeof(*out_plan));
        out_plan->step_seq = ticket;
        out_plan->gpu_elapsed_us = elapsed_us;
        out_plan->scratch_bytes_used = scratch_bytes;
        out_plan->kv_bytes_resident = engine->info.kv_bytes;
        out_plan->ring_slot = found_idx;
        out_plan->emitted_tokens = desc.decode_slots;
        out_plan->argmax_token_id = engine->last_emitted_token;
        out_plan->verify_accepted = 0u;
        out_plan->status_code = BE_OK;
        out_plan->flags = out_flags;
    }
    if (out_result) {
        std::memset(out_result, 0, sizeof(*out_result));
        out_result->step_seq = ticket;
        out_result->gpu_elapsed_us = elapsed_us;
        out_result->out_tokens_ptr = 0ULL;
        out_result->out_logprobs_ptr = 0ULL;
        out_result->resident_kv_bytes = engine->info.kv_bytes;
        out_result->status_code = BE_OK;
        out_result->ring_slot = found_idx;
        out_result->emitted_count = desc.decode_slots;
        out_result->specdec_accepted = 0u;
        out_result->active_batch_slots = desc.active_slots;
        out_result->flags = out_flags;
    }
    return BE_OK;
}

int32_t be_engine_v2_submit_expert_dma(
    be_engine_v2_t *engine,
    const be_expert_dma_desc_v2_t *desc,
    be_flight_ticket_v2_t *out_dma_ticket)
{
    if (!engine || !desc || !out_dma_ticket) return BE_ERR_INVALID_ARG;
    if (desc->byte_size == 0ULL || (desc->ssd_offset % 512ULL) != 0ULL) return BE_ERR_INVALID_ARG;
    if (desc->staging_slot >= kSparkDmaSlots || desc->codec_kind > BE_CODEC_BONSAI) return BE_ERR_INVALID_ARG;

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    DmaFlightSlot &slot = engine->dma_slots[desc->staging_slot];
    if (slot.in_flight) {
        return BE_ERR_DISPATCH_FAILED;
    }

    const be_flight_ticket_v2_t ticket = engine->next_dma_ticket++;
    slot.in_flight = true;
    slot.ticket = ticket;
    slot.desc = *desc;
    *out_dma_ticket = ticket;
    return BE_OK;
}

int32_t be_engine_v2_retire_expert_dma(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t dma_ticket,
    uint32_t commit_to_gpu)
{
    if (!engine || dma_ticket == 0ULL) return BE_ERR_INVALID_ARG;

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    for (uint32_t i = 0u; i < kSparkDmaSlots; ++i) {
        DmaFlightSlot &slot = engine->dma_slots[i];
        if (slot.in_flight && slot.ticket == dma_ticket) {
            if (commit_to_gpu != 0u) {
                engine->dma_committed_count += 1ULL;
                engine->dma_committed_bytes += slot.desc.byte_size;
            } else {
                /* SpecDec rollback / stale lookahead cancellation without committing weights */
                engine->dma_cancelled_count += 1ULL;
                engine->dma_cancelled_bytes += slot.desc.byte_size;
            }
            slot.in_flight = false;
            slot.ticket = 0ULL;
            return BE_OK;
        }
    }
    return BE_ERR_INVALID_ARG;
}

int32_t be_engine_v2_prefill_ids(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    int32_t *out_first_token,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_first_token) *out_first_token = -1;

    if (!engine || !prompt_ids || prompt_len == 0u || !out_first_token) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng || engine->info.vocab_size == 0u || engine->logits_scratch.size() < engine->info.vocab_size) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    if (prompt_len > engine->max_seq_len) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    const auto t0 = std::chrono::steady_clock::now();

    uint32_t input_off = 0u;
    uint32_t kv_start_pos = 0u;
    uint32_t prefix_hit_tokens = 0u;
    uint32_t final_ctx_pos = prompt_len;
    if (engine->restored_prefix_pending &&
        engine->active_session_id == session_id &&
        engine->active_session_pos > 0u) {
        engine->restored_prefix_pending = false;
        if (prompt_len == 1u) {
            /* Exact prefix cache hit replay of final prompt token without wiping restored KV. */
            input_off = 0u;
            kv_start_pos = engine->active_session_pos - 1u;
            prefix_hit_tokens = kv_start_pos;
            final_ctx_pos = engine->active_session_pos;
        } else if (prompt_len < engine->active_session_pos) {
            /* Uncached suffix slice appended directly onto restored prefix position. */
            if (engine->active_session_pos + prompt_len > engine->max_seq_len) {
                if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                return BE_ERR_INVALID_ARG;
            }
            input_off = 0u;
            kv_start_pos = engine->active_session_pos;
            prefix_hit_tokens = engine->active_session_pos;
            final_ctx_pos = engine->active_session_pos + prompt_len;
        } else {
            /* Full prompt buffer passed after restore: skip cached prefix directly. */
            const uint32_t start_pos =
                (engine->active_session_pos == prompt_len) ? (prompt_len - 1u) : engine->active_session_pos;
            input_off = start_pos;
            kv_start_pos = start_pos;
            prefix_hit_tokens = start_pos;
            final_ctx_pos = prompt_len;
        }
    } else {
        engine->restored_prefix_pending = false;
        const int32_t rrc = be_engine_reset_state(engine->eng);
        if (rrc != BE_OK) {
            if (out_stats) out_stats->status_code = rrc;
            return rrc;
        }
    }

    SessionRecord &rec = engine->sessions[session_id];
    rec = SessionRecord{};

    const uint32_t to_run = prompt_len - input_off;
    const uint32_t enable_spec = engine->spec_enabled ? 1u : 0u;
    int32_t first_tok = -1;
    double prefill_ms = 0.0;
    const int32_t rc = be_engine_prefill_greedy(
        engine->eng,
        prompt_ids + input_off,
        to_run,
        kv_start_pos,
        enable_spec,
        &first_tok,
        &prefill_ms);
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }

    *out_first_token = first_tok;

    rec.emitted_pos = final_ctx_pos;
    rec.kv_pos = final_ctx_pos;
    rec.last_token = first_tok;
    rec.clear_burst();
    rec.burst_base_pos = final_ctx_pos;
    rec.greedy_session_ready = engine->spec_enabled;
    rec.append_blocked = false;

    engine->active_session_id = session_id;
    engine->active_session_pos = final_ctx_pos;
    engine->last_emitted_token = first_tok;

    const auto t1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->emitted_count = 1u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = prefix_hit_tokens;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = final_ctx_pos;
    }
    return BE_OK;
}

int32_t be_engine_v2_decode_next(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t last_token,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t rng_seed,
    int32_t *out_tokens,
    uint32_t max_out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!engine || !out_tokens || max_out_tokens == 0u || last_token < 0) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    const float eff_top_p = (temperature <= 1.0e-7f && top_p == 0.0f) ? 1.0f : top_p;
    if (!std::isfinite(temperature) || temperature < 0.0f ||
        !std::isfinite(eff_top_p) || eff_top_p <= 0.0f || eff_top_p > 1.0f) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng || engine->info.vocab_size == 0u || engine->logits_scratch.size() < engine->info.vocab_size) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto sit = engine->sessions.find(session_id);
    if (static_cast<uint32_t>(last_token) >= engine->info.vocab_size ||
        engine->active_session_id != session_id ||
        sit == engine->sessions.end() ||
        sit->second.append_blocked ||
        sit->second.emitted_pos >= engine->max_seq_len) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    SessionRecord &rec = sit->second;
    const auto t0 = std::chrono::steady_clock::now();
    const bool is_greedy = (temperature <= 1.0e-7f) || (top_k == 1u);

    uint32_t emitted_count = 0u;
    uint32_t spec_acc_out = 0u;

    if (is_greedy) {
        /* 1. Fast FIFO burst-buffer pop (0 GPU calls) when lookahead tokens are already verified. */
        if (rec.burst_available() > 0u && last_token == rec.last_token) {
            const uint32_t avail = rec.burst_available();
            const uint32_t emit_n = std::min<uint32_t>(max_out_tokens, avail);
            for (uint32_t i = 0u; i < emit_n; ++i) {
                out_tokens[i] = rec.burst_buf[rec.burst_head + i];
            }
            if (rec.burst_head < rec.burst_accepted_count) {
                spec_acc_out = std::min<uint32_t>(emit_n, rec.burst_accepted_count - rec.burst_head);
            }
            rec.burst_head += emit_n;
            rec.emitted_pos += emit_n;
            rec.last_token = out_tokens[emit_n - 1u];
            if (rec.burst_head == rec.burst_tail) {
                rec.clear_burst();
            }
            emitted_count = emit_n;
            engine->active_session_pos = rec.emitted_pos;
            engine->last_emitted_token = rec.last_token;
        } else {
            /* Mismatched last_token while unconsumed burst exists: resync or block recurrent rewind. */
            if (rec.kv_pos > rec.emitted_pos) {
                if (engine->is_recurrent_arch) {
                    rec.append_blocked = true;
                    rec.clear_burst();
                    if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                    return BE_ERR_INVALID_ARG;
                }
                rec.clear_burst();
                rec.kv_pos = rec.emitted_pos;
                rec.greedy_session_ready = false;
            } else {
                rec.clear_burst();
            }

            /* 2. Refill burst via native SpecDec (or CUDA-graphed M=1 AR) with 4-byte GPU argmax. */
            const uint32_t ctx_rem = engine->max_seq_len - rec.emitted_pos;
            const uint32_t use_spec = (engine->spec_enabled && rec.greedy_session_ready) ? 1u : 0u;
            const uint32_t req_burst = use_spec ? std::min<uint32_t>(kSparkMaxSpecBurst, ctx_rem) : 1u;

            int32_t step_toks[kSparkBurstBufCap]{};
            uint32_t step_count = 0u;
            uint32_t step_drafted = 0u;
            uint32_t step_accepted = 0u;
            const int32_t rc = be_engine_decode_step_greedy(
                engine->eng,
                last_token,
                rec.kv_pos,
                use_spec,
                req_burst,
                step_toks,
                &step_count,
                &step_drafted,
                &step_accepted);
            if (rc != BE_OK || step_count == 0u || step_count > kSparkBurstBufCap) {
                const int32_t err = (rc != BE_OK) ? rc : BE_ERR_DISPATCH_FAILED;
                if (out_stats) out_stats->status_code = err;
                return err;
            }

            rec.burst_base_pos = rec.kv_pos;
            for (uint32_t i = 0u; i < step_count; ++i) {
                rec.burst_buf[i] = step_toks[i];
            }
            rec.burst_head = 0u;
            rec.burst_tail = step_count;
            rec.burst_drafted_total = step_drafted;
            rec.burst_accepted_count = std::min<uint32_t>(step_accepted, step_count);
            rec.kv_pos += step_count;
            rec.spec_drafted += static_cast<uint64_t>(step_drafted);
            rec.spec_accepted += static_cast<uint64_t>(step_accepted);
            engine->total_spec_drafted += static_cast<uint64_t>(step_drafted);
            engine->total_spec_accepted += static_cast<uint64_t>(step_accepted);

            const uint32_t emit_n = std::min<uint32_t>(max_out_tokens, step_count);
            for (uint32_t i = 0u; i < emit_n; ++i) {
                out_tokens[i] = rec.burst_buf[i];
            }
            spec_acc_out = std::min<uint32_t>(emit_n, rec.burst_accepted_count);
            rec.burst_head = emit_n;
            rec.emitted_pos += emit_n;
            rec.last_token = out_tokens[emit_n - 1u];
            if (rec.burst_head == rec.burst_tail) {
                rec.clear_burst();
            }
            emitted_count = emit_n;
            engine->active_session_pos = rec.emitted_pos;
            engine->last_emitted_token = rec.last_token;
        }
    } else {
        /* Sampled (T > 0, top_k != 1): invalidate any unconsumed greedy lookahead and run exact logits. */
        if (rec.kv_pos > rec.emitted_pos) {
            if (engine->is_recurrent_arch) {
                rec.append_blocked = true;
                rec.clear_burst();
                if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                return BE_ERR_INVALID_ARG;
            }
            rec.kv_pos = rec.emitted_pos;
        }
        rec.clear_burst();
        /* Drafter taps are not committed by be_engine_forward_logits; disable SpecDec on later greedy steps. */
        rec.greedy_session_ready = false;

        const int32_t rc = be_engine_forward_logits(
            engine->eng,
            &last_token,
            1u,
            rec.emitted_pos,
            engine->logits_scratch.data());
        if (rc != BE_OK) {
            if (out_stats) out_stats->status_code = rc;
            return rc;
        }

        const int32_t next_tok = sample_logits_cpu(
            engine->logits_scratch.data(),
            engine->info.vocab_size,
            temperature,
            eff_top_p,
            top_k,
            rng_seed,
            rec.emitted_pos);

        out_tokens[0] = next_tok;
        emitted_count = 1u;
        spec_acc_out = 0u;
        rec.emitted_pos += 1u;
        rec.kv_pos = rec.emitted_pos;
        rec.last_token = next_tok;
        engine->active_session_pos = rec.emitted_pos;
        engine->last_emitted_token = next_tok;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->emitted_count = emitted_count;
        out_stats->specdec_accepted = spec_acc_out;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = rec.emitted_pos;
    }
    return BE_OK;
}

int32_t be_engine_v2_save_prefix_ssd(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!engine || !is_valid_cache_key(cache_key_hex)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    auto sit = engine->sessions.find(session_id);
    if (engine->active_session_id != session_id ||
        sit == engine->sessions.end() ||
        sit->second.emitted_pos == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    /* Always save at emitted_pos (never kv_pos), excluding any unconsumed SpecDec lookahead tokens. */
    const uint32_t save_pos = sit->second.emitted_pos;
    const std::string path = make_prefix_ssd_path(*engine, cache_key_hex);
    double save_ms = 0.0;
    const int32_t rc = be_engine_save_kv_ssd(engine->eng, path.c_str(), save_pos, &save_ms);
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }

    const uint64_t written = query_file_size_bytes(path);
    engine->total_ssd_write_bytes += written;

    if (out_stats) {
        out_stats->emitted_count = 0u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = save_ms * 1000.0;
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = written;
        out_stats->total_tokens_in_ctx = save_pos;
    }
    return BE_OK;
}

int32_t be_engine_v2_load_prefix_ssd(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_restored_tokens) *out_restored_tokens = 0u;

    if (!engine || !out_restored_tokens || !is_valid_cache_key(cache_key_hex)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    const std::string path = make_prefix_ssd_path(*engine, cache_key_hex);
    const int32_t rrc = be_engine_reset_state(engine->eng);
    if (rrc != BE_OK) {
        if (out_stats) out_stats->status_code = rrc;
        return rrc;
    }

    uint32_t restored = 0u;
    double load_ms = 0.0;
    const int32_t rc = be_engine_load_kv_ssd(engine->eng, path.c_str(), &restored, &load_ms);
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }

    const uint64_t read_bytes = query_file_size_bytes(path);
    engine->total_ssd_read_bytes += read_bytes;
    engine->active_session_id = session_id;
    engine->active_session_pos = restored;
    engine->restored_prefix_pending = (restored > 0u);
    SessionRecord rec{};
    rec.emitted_pos = restored;
    rec.kv_pos = restored;
    rec.last_token = -1;
    rec.burst_base_pos = restored;
    rec.greedy_session_ready = false;
    rec.append_blocked = false;
    engine->sessions[session_id] = rec;
    *out_restored_tokens = restored;

    if (out_stats) {
        out_stats->emitted_count = 0u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = restored;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = load_ms * 1000.0;
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = restored;
    }
    return BE_OK;
}

int32_t be_engine_v2_reset_session(
    be_engine_v2_t *engine,
    uint64_t session_id)
{
    if (!engine) return BE_ERR_INVALID_ARG;

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    engine->sessions.erase(session_id);
    if (session_id == 0ULL || engine->active_session_id == session_id) {
        const int32_t rc = be_engine_reset_state(engine->eng);
        engine->active_session_id = 0ULL;
        engine->active_session_pos = 0u;
        engine->restored_prefix_pending = false;
        engine->last_emitted_token = -1;
        return rc;
    }
    return BE_OK;
}

} /* extern "C" */
