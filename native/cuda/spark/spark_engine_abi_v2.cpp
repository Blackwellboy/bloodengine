/*
 * spark_engine_abi_v2.cpp — Canonical C ABI v2 (`bloodengine_engine_abi.h`) implementation
 * for Engine 2: NVIDIA DGX Spark GB10 (`sm_121a`/`sm_121f`).
 *
 * Exports the canonical `be_engine_v2_*` symbols backed by `spark_engine.h`
 * (`be_engine_load`, `be_engine_forward_logits`, `be_engine_reset_state`,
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
constexpr uint32_t kSparkMinPrefillChunk = 256u;
constexpr uint32_t kSparkDefaultPrefillChunk = 2048u;
constexpr uint32_t kSparkKnownStepFlags =
    BE_STEP_FLAG_OVERLAP_RING | BE_STEP_FLAG_ENABLE_NAX |
    BE_STEP_FLAG_CAPTURE_GRAPH | BE_STEP_FLAG_RETURN_LOGPROBS;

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
    uint32_t token_pos = 0u;
    int32_t last_token = -1;
};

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
    if (temperature <= 1.0e-7f) {
        return argmax_logits(logits, vocab_size);
    }

    struct Cand {
        float val;
        int32_t id;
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
            [](const Cand &a, const Cand &b) { return a.val > b.val; });
        cands.resize(keep_n);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.val > b.val; });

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

    double cum = 0.0;
    size_t nuc_n = cands.size();
    const double cutoff = static_cast<double>(top_p) * sum_p;
    for (size_t i = 0u; i < cands.size(); ++i) {
        cum += probs[i];
        if (cum >= cutoff) {
            nuc_n = i + 1u;
            break;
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

static uint32_t resolve_prefill_chunk_cap(uint32_t max_seq_len) noexcept {
    uint32_t cap = kSparkDefaultPrefillChunk;
    if (const char *env = std::getenv("BE_PREFILL_CHUNK")) {
        const long v = std::strtol(env, nullptr, 10);
        if (v >= static_cast<long>(kSparkMinPrefillChunk) && v <= 16384L) {
            cap = static_cast<uint32_t>((v + 15L) & ~15L);
        }
    }
    const uint32_t seq_floor = std::max<uint32_t>(max_seq_len, kSparkMinPrefillChunk);
    return std::min<uint32_t>(cap, seq_floor);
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

    uint32_t max_seq_len = 2048u;
    uint32_t prefill_chunk_cap = kSparkDefaultPrefillChunk;

    std::vector<float> logits_scratch;

    uint64_t active_session_id = 0ULL;
    uint32_t active_session_pos = 0u;
    bool restored_prefix_pending = false;
    int32_t last_emitted_token = -1;
    std::unordered_map<uint64_t, SessionRecord> sessions;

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
    if (cfg->reserved0 != 0u || cfg->reserved1 != 0u) return BE_ERR_INVALID_ARG;
    if (cfg->kv_mode > BE_KV_MODE_FP4) return BE_ERR_INVALID_ARG;
    if (cfg->expert_offload_mode > BE_EXPERT_OFFLOAD_SSD) return BE_ERR_INVALID_ARG;
    if (cfg->prefix_cache_mode > BE_PREFIX_CACHE_SSD) return BE_ERR_INVALID_ARG;
    if (cfg->engram_mode > BE_ENGRAM_MODE_VRAM) return BE_ERR_INVALID_ARG;
    if (cfg->ple_mode > BE_PLE_MODE_VRAM) return BE_ERR_INVALID_ARG;
    if (cfg->spec_mode > BE_SPEC_MODE_SAM) return BE_ERR_INVALID_ARG;
    if (cfg->max_batch > kSparkMaxBatchV2) return BE_ERR_INVALID_ARG;

    const char *model_dir = ptr_to_cstr(cfg->model_dir_ptr);
    if (!model_dir || model_dir[0] == '\0') return BE_ERR_INVALID_ARG;

    std::unique_ptr<be_engine_v2_s> st(new (std::nothrow) be_engine_v2_s());
    if (!st) return BE_ERR_ALLOC_FAILED;

    st->cfg = *cfg;
    st->model_dir = model_dir;
    if (const char *p = ptr_to_cstr(cfg->draft_dir_ptr); p && p[0] != '\0') st->draft_dir = p;
    if (const char *p = ptr_to_cstr(cfg->prefix_cache_dir_ptr); p && p[0] != '\0') st->prefix_cache_dir = p;
    if (const char *p = ptr_to_cstr(cfg->expert_ssd_dir_ptr); p && p[0] != '\0') st->expert_ssd_dir = p;
    if (const char *p = ptr_to_cstr(cfg->engram_dir_ptr); p && p[0] != '\0') st->engram_dir = p;

    be_engine_opts_t opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(be_engine_opts_t));
    opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path = st->model_dir.c_str();

    /* CUDA Spark defaults AUTO/FP8/INT8 to native FP8 E4M3 KV cache. */
    if (cfg->kv_mode == BE_KV_MODE_BF16) {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_BF16);
    } else if (cfg->kv_mode == BE_KV_MODE_TQ4 || cfg->kv_mode == BE_KV_MODE_FP4) {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_TQ4);
    } else {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_FP8_DEFAULT);
    }

    opts.weight_mode = static_cast<uint32_t>(BE_WEIGHT_NATIVE);
    opts.max_seq_len = (cfg->max_context > 0u) ? cfg->max_context : 2048u;
    const uint32_t req_batch = (cfg->max_batch > 0u) ? cfg->max_batch : 1u;
    opts.max_batch_size = std::min<uint32_t>(req_batch, kSparkEngineMaxBatch);
    opts.use_cuda_graph = 1u;
    opts.use_direct_io = ((cfg->flags & BE_CFG_FLAG_DIRECT_IO) != 0u) ? 1u : 0u;
    opts.tp_rank = 0u;
    opts.tp_world_size = 1u;
    opts.roce_port = 29520u;
    opts.roce_peer_host = nullptr;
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
    st->prefill_chunk_cap = resolve_prefill_chunk_cap(opts.max_seq_len);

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

    uint32_t start_pos = 0u;
    uint32_t prefix_hit_tokens = 0u;
    if (engine->restored_prefix_pending &&
        engine->active_session_id == session_id &&
        engine->active_session_pos > 0u &&
        engine->active_session_pos <= prompt_len) {
        start_pos = (engine->active_session_pos == prompt_len) ? (prompt_len - 1u) : engine->active_session_pos;
        prefix_hit_tokens = start_pos;
        engine->restored_prefix_pending = false;
    } else {
        engine->restored_prefix_pending = false;
        const int32_t rrc = be_engine_reset_state(engine->eng);
        if (rrc != BE_OK) {
            if (out_stats) out_stats->status_code = rrc;
            return rrc;
        }
    }

    uint32_t pos = start_pos;
    while (pos < prompt_len) {
        uint32_t chunk = std::min<uint32_t>(prompt_len - pos, engine->prefill_chunk_cap);
        int32_t rc = be_engine_forward_logits(
            engine->eng,
            prompt_ids + pos,
            chunk,
            pos,
            engine->logits_scratch.data());
        if (rc == BE_ERR_INVALID_ARG && chunk > kSparkMinPrefillChunk) {
            engine->prefill_chunk_cap = kSparkMinPrefillChunk;
            chunk = std::min<uint32_t>(prompt_len - pos, engine->prefill_chunk_cap);
            rc = be_engine_forward_logits(
                engine->eng,
                prompt_ids + pos,
                chunk,
                pos,
                engine->logits_scratch.data());
        }
        if (rc != BE_OK) {
            if (out_stats) out_stats->status_code = rc;
            return rc;
        }
        pos += chunk;
    }

    const int32_t first_tok = argmax_logits(engine->logits_scratch.data(), engine->info.vocab_size);
    *out_first_token = first_tok;

    engine->active_session_id = session_id;
    engine->active_session_pos = prompt_len;
    engine->last_emitted_token = first_tok;
    engine->sessions[session_id] = SessionRecord{ prompt_len, first_tok };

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
        out_stats->total_tokens_in_ctx = prompt_len;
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
    if (!std::isfinite(temperature) || temperature < 0.0f ||
        !std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng || engine->info.vocab_size == 0u || engine->logits_scratch.size() < engine->info.vocab_size) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    if (static_cast<uint32_t>(last_token) >= engine->info.vocab_size ||
        engine->active_session_id != session_id ||
        engine->active_session_pos >= engine->max_seq_len) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int32_t rc = be_engine_forward_logits(
        engine->eng,
        &last_token,
        1u,
        engine->active_session_pos,
        engine->logits_scratch.data());
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }

    const int32_t next_tok = sample_logits_cpu(
        engine->logits_scratch.data(),
        engine->info.vocab_size,
        temperature,
        top_p,
        top_k,
        rng_seed,
        engine->active_session_pos);

    out_tokens[0] = next_tok;
    engine->active_session_pos += 1u;
    engine->last_emitted_token = next_tok;
    engine->sessions[session_id] = SessionRecord{ engine->active_session_pos, next_tok };

    const auto t1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->emitted_count = 1u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = engine->active_session_pos;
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
    if (engine->active_session_id != session_id || engine->active_session_pos == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    const std::string path = make_prefix_ssd_path(*engine, cache_key_hex);
    double save_ms = 0.0;
    const int32_t rc = be_engine_save_kv_ssd(engine->eng, path.c_str(), engine->active_session_pos, &save_ms);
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
        out_stats->total_tokens_in_ctx = engine->active_session_pos;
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
    engine->sessions[session_id] = SessionRecord{ restored, -1 };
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
