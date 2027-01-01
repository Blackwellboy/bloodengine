/* A chat saved under a key, loaded again and continued, through spark_engine_abi_v2.cpp. The stand-in engine knows every
 * token each slot has read, and its next token depends on all of them, so a token that is left out or read twice changes
 * the reply. */
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

static constexpr uint32_t kVocab = 97u;

struct be_engine {
    std::vector<int32_t> fed[16];
    uint32_t kept_pos[16]{};
    uint32_t slots = 1u;
};

static struct {
    bool     share = true;
    bool     keep = true;
    uint32_t read = 0u;     /* tokens read in all */
    uint32_t passes = 0u;   /* shared passes */
    uint32_t misplaced = 0u;
    uint32_t guess_on = 0u; /* calls with the drafter on, one bit per slot */
} g;

static int32_t next_of(const std::vector<int32_t>& t) {
    uint32_t h = 17u;
    for (int32_t x : t) h = h * 31u + static_cast<uint32_t>(x) + 1u;
    return static_cast<int32_t>((h >> 3u) % kVocab);
}
static void feed(be_engine* e, uint32_t slot, uint32_t pos, int32_t tok) {
    if (e->fed[slot].size() != pos) g.misplaced++;
    e->fed[slot].resize(pos);
    e->fed[slot].push_back(tok);
    g.read++;
}
static void scores_of(const be_engine* e, uint32_t slot, float* out, uint32_t cap) {
    const int32_t best = next_of(e->fed[slot]);
    for (uint32_t v = 0u; v < std::min(cap, kVocab); ++v) out[v] = (static_cast<int32_t>(v) == best) ? 5.0f : 0.0f;
}
static uint32_t write_tokens(be_engine* e, uint32_t slot, uint32_t pos, int32_t cur, uint32_t n, int32_t* out) {
    for (uint32_t k = 0u; k < n; ++k) {
        feed(e, slot, pos + k, cur);
        cur = next_of(e->fed[slot]);
        out[k] = cur;
    }
    return n;
}

extern "C" {
int32_t be_engine_load(const be_engine_opts_t* o, be_engine_t** out, be_engine_info_t* info) {
    auto* e = new be_engine();
    e->slots = std::max(1u, std::min(o->max_batch_size, 4u)); /* memory for four chats, whatever was asked */
    std::memset(info, 0, sizeof(*info));
    std::snprintf(info->arch_name, sizeof(info->arch_name), "deepseek_v41");
    info->vocab_size = kVocab;
    info->num_layers = 1u;
    *out = e;
    return BE_OK;
}
void be_engine_free(be_engine_t* e) { delete e; }
uint32_t be_engine_max_batch_slots(const be_engine_t* e) { return e->slots; }
int32_t be_engine_reset_slot_state(be_engine_t* e, uint32_t s) { e->fed[s].clear(); e->kept_pos[s] = 0u; return BE_OK; }
int32_t be_engine_reset_state(be_engine_t* e) {
    for (uint32_t s = 0u; s < 16u; ++s) { e->fed[s].clear(); e->kept_pos[s] = 0u; }
    return BE_OK;
}
int32_t be_engine_prefill_sampled_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, uint32_t start, uint32_t spec, uint32_t,
    const int32_t*, uint32_t, const be_sampling_desc_v2_t*, int32_t* first, double* ms, uint64_t* wr) {
    if (ms) *ms = 0.0;
    if (wr) *wr = 0u;
    if (spec) g.guess_on |= 1u << slot;
    for (uint32_t i = 0u; i < n; ++i) feed(e, slot, start + i, ids[i]);
    e->kept_pos[slot] = start + n;
    *first = next_of(e->fed[slot]);
    return BE_OK;
}
int32_t be_engine_decode_sampled_slot(
    be_engine_t* e, uint32_t slot, int32_t cur, uint32_t pos, uint32_t spec, uint32_t burst,
    const be_sampling_desc_v2_t*, const int32_t*, uint32_t, int32_t* out, uint32_t* n, uint32_t* d, uint32_t* a) {
    if (spec) g.guess_on |= 1u << slot;
    *n = write_tokens(e, slot, pos, cur, spec ? std::min(burst, 5u) : 1u, out);
    if (d) *d = *n - 1u;
    if (a) *a = *n - 1u;
    return BE_OK;
}
int32_t be_engine_forward_logits_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, uint32_t start, float* out, uint32_t cap, uint32_t* len) {
    for (uint32_t i = 0u; i < n; ++i) feed(e, slot, start + i, ids[i]);
    scores_of(e, slot, out, cap);
    *len = std::min(cap, kVocab);
    return BE_OK;
}
/* One-chat entry points the interface links to but has no reason to call here. */
int32_t be_engine_forward_logits(be_engine_t*, const int32_t*, uint32_t, uint32_t, float*) { std::abort(); }
int32_t be_engine_save_kv_ssd(be_engine_t*, const char*, uint32_t, double*) { std::abort(); }
int32_t be_engine_load_kv_ssd(be_engine_t*, const char*, uint32_t*, double*) { std::abort(); }
int32_t be_engine_prefill_greedy(be_engine_t*, const int32_t*, uint32_t, uint32_t, uint32_t, int32_t*, double*) { std::abort(); }
int32_t be_engine_decode_step_greedy(
    be_engine_t*, int32_t, uint32_t, uint32_t, uint32_t, int32_t*, uint32_t*, uint32_t*, uint32_t*) { std::abort(); }
}

/* Saved chats. They outlive an engine, as the files of a real one do. */
static std::map<std::string, std::vector<int32_t>> g_files;
extern "C" uint32_t be_engine_has_verified_prefix_pool(const be_engine_t*) { return 1u; }
extern "C" int32_t be_engine_save_prefix_verified_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, uint32_t, const char* key, uint64_t* wr, double* ms) {
    CHECK(e->fed[slot].size() >= n && std::equal(ids, ids + n, e->fed[slot].begin()));
    if (key && key[0]) g_files[key].assign(ids, ids + n);
    if (wr) *wr = 0u;
    if (ms) *ms = 0.0;
    return BE_OK;
}
extern "C" int32_t be_engine_peek_prefix_key_tokens(be_engine_t*, const char* key, uint32_t* n) {
    *n = 0u;
    if (!g_files.count(key)) return BE_ERR_IO_FAILED;
    *n = static_cast<uint32_t>(g_files[key].size());
    return BE_OK;
}
extern "C" int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, const char* key, uint32_t* got, uint64_t* rd, double* ms) {
    *got = 0u;
    if (rd) *rd = 0u;
    if (ms) *ms = 0.0;
    if (!key || !g_files.count(key)) return BE_OK;
    const auto& f = g_files[key];
    const uint32_t use = std::min<uint32_t>(static_cast<uint32_t>(f.size()), n - 1u);
    if (!std::equal(ids, ids + use, f.begin())) return BE_OK;
    e->fed[slot].assign(ids, ids + use);
    *got = use;
    return BE_OK;
}

static be_engine_v2_t* open_engine(uint32_t batch, uint32_t spec) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 20000u;
    cfg.max_batch = batch;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_AUTO;
    cfg.spec_mode = spec;
    be_engine_v2_t* h = nullptr;
    cfg.model_dir_ptr = reinterpret_cast<uintptr_t>("/nowhere");
    CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &h) == BE_OK && h);
    return h;
}
static std::vector<int32_t> prompt_of(uint32_t n, uint32_t seed) {
    std::vector<int32_t> p(n);
    for (uint32_t i = 0u; i < n; ++i) p[i] = static_cast<int32_t>((i * 7u + seed * 13u + i / 5u) % kVocab);
    return p;
}
/* What the chat server does: ask for its keys until one reports tokens, then send only what comes after them, or
 * everything when none did. */
static int32_t go_on(be_engine_v2_t* h, uint64_t sid, const std::vector<int32_t>& all, uint32_t* hit,
                     const std::vector<const char*>& keys = {"a1b2c3"}) {
    uint32_t at = 0u;
    be_session_step_out_v2_t so{};
    for (const char* key : keys) {
        be_session_step_out_v2_t lo{};
        if (be_engine_v2_load_prefix_ssd(h, sid, key, &at, &lo) != BE_OK) at = 0u;
        else CHECK(at == 0u && lo.prefix_hit_tokens > 0u); /* found, but read only with the prompt */
        if (at) break;
    }
    if (at == all.size()) at--;
    int32_t first = -1;
    CHECK(be_engine_v2_prefill_ids(h, sid, all.data() + at, static_cast<uint32_t>(all.size()) - at, &first, &so) == BE_OK);
    CHECK(so.total_tokens_in_ctx == all.size());
    *hit = so.prefix_hit_tokens;
    return first;
}

int main() {
    const auto chat = prompt_of(300u, 1u);
    for (const bool restarted : {false, true}) {
        g_files.clear();
        auto* h = open_engine(1u, BE_SPEC_MODE_OFF);
        int32_t first = -1;
        CHECK(be_engine_v2_prefill_ids(h, 1u, chat.data(), 300u, &first, nullptr) == BE_OK);
        CHECK(be_engine_v2_save_prefix_ssd(h, 1u, "a1b2c3", nullptr) == BE_OK && g_files["a1b2c3"] == chat);
        if (restarted) {
            be_engine_v2_destroy(h);
            h = open_engine(1u, BE_SPEC_MODE_OFF);
        }
        uint64_t sid = 2u;
        /* The next message is shorter than, as long as, and longer than the saved chat; 0 is the same prompt again.
         * It may also repeat the beginning of the chat, or all of it: the same question asked twice. */
        for (const bool repeats : {false, true}) {
            for (const uint32_t more : {0u, 1u, 2u, 17u, 299u, 300u, 301u, 400u, 900u}) {
                auto all = chat;
                const auto add = prompt_of(more, repeats ? 1u : 5u);
                all.insert(all.end(), add.begin(), add.end());
                uint32_t hit = 0u;
                g.misplaced = 0u;
                const int32_t got = go_on(h, sid++, all, &hit);
                std::printf("%s, %u more%s: %s, %u tokens reused\n", restarted ? "restarted" : "same process", more,
                            repeats ? " (a repeat)" : "", got == next_of(all) ? "right" : "WRONG", hit);
                CHECK(got == next_of(all) && g.misplaced == 0u && hit == (more ? 300u : 299u));
            }
        }
        /* Of several keys the longest one counts, whatever the order, also when the last one isn't there. */
        g_files["0b"].assign(chat.begin(), chat.begin() + 40);
        auto all = chat;
        all.push_back(3);
        for (const auto& keys : std::vector<std::vector<const char*>>{{"a1b2c3", "0b"}, {"0b", "a1b2c3"}, {"a1b2c3", "ff"}}) {
            uint32_t hit = 0u;
            CHECK(go_on(h, sid++, all, &hit, keys) == next_of(all) && hit == 300u);
        }
        be_engine_v2_destroy(h);
    }
    std::puts("ALL saved key tests passed");
}
