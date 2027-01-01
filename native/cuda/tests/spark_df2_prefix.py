"""Test DFlash2 KV prefix save/restore (BE_DF2_PREFIX=1): direct file, SSD pool, wraparound, integrity, and TP=2 vote."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


def test_df2_prefix_single_and_pool():
    """Verify BE_DF2_PREFIX=1 keeps DFlash2 active after prefix restore (without it the drafter starts empty)."""
    src = forward_source().replace(
        "#define be_roce_allreduce_f32(comm,ptr,size,stream) sum(ptr,size)",
        r"""
#define be_roce_allreduce_f32(comm,ptr,size,stream) sum(ptr,size)
#undef df2_commit_taps
#undef df2_propose
static int g_commit_calls = 0;
static int g_propose_calls = 0;
static uint32_t g_first_commit_kv_len = 0;
static uint32_t g_first_propose_kv_len = 0;

static uint16_t pattern_val(uint32_t li, uint32_t is_v, uint32_t kh, uint32_t pos, uint32_t d) {
    return static_cast<uint16_t>(1u + ((li * 97u + is_v * 53u + kh * 29u + pos * 13u + d * 7u) % 65000u));
}

static void mock_df2_commit_taps(be_engine* e, uint32_t M_taps) {
    auto& df2 = e->df2;
    if (g_commit_calls == 0) g_first_commit_kv_len = df2.kv_len;
    ++g_commit_calls;
    if (M_taps > df2.sliding_window) {  // like the real commit, which leaves older rows alone
        df2.kv_len += M_taps - df2.sliding_window;
        M_taps = df2.sliding_window;
    }
    for (uint32_t m = 0u; m < M_taps; ++m) {
        const uint32_t pos = df2.kv_len + m;
        const uint32_t slot = pos % df2.kv_cap;
        for (uint32_t li = 0u; li < df2.num_layers; ++li) {
            auto* kc = reinterpret_cast<uint16_t*>(df2.layers[li].d_k_cache);
            auto* vc = reinterpret_cast<uint16_t*>(df2.layers[li].d_v_cache);
            for (uint32_t kh = 0u; kh < df2.kv_heads_loc; ++kh) {
                const size_t base = (static_cast<size_t>(kh) * df2.kv_cap + slot) * df2.head_dim;
                for (uint32_t d = 0u; d < df2.head_dim; ++d) {
                    kc[base + d] = pattern_val(li, 0u, kh, pos, d);
                    vc[base + d] = pattern_val(li, 1u, kh, pos, d);
                }
            }
        }
    }
    df2.kv_len += M_taps;
}

static void mock_df2_propose(be_engine* e, int32_t, uint32_t K, std::vector<int32_t>& out) {
    if (g_propose_calls == 0) g_first_propose_kv_len = e->df2.kv_len;
    ++g_propose_calls;
    out.assign(K, 0);
}
#define df2_commit_taps mock_df2_commit_taps
#define df2_propose mock_df2_propose
""",
    )
    setup = r"""
    opts.use_cuda_graph = 0;
    opts.max_seq_len = 128;
    opts.max_batch_size = 1;
    opts.kv_mode = BE_KV_BF16;
    opts.ssd_cache_dir = getenv("POOL_DIR");
"""
    check = r"""
    // Initialize lightweight synthetic DFlash2 ring-KV cache on CPU host stubs.
    auto init_df2 = [&](uint32_t kv_cap, uint32_t win) {
        for (auto& L : e->df2.layers) L.free_gpu();
        e->df2.layers.clear();
        e->df2.loaded = true;
        e->df2.num_layers = 2;
        e->df2.hidden_size = 32;
        e->df2.kv_heads = 2;
        e->df2.kv_heads_loc = 2;
        e->df2.head_dim = 8;
        e->df2.kv_cap = kv_cap;
        e->df2.sliding_window = win;
        e->df2.block_size = 8;
        e->df2.vocab_size = e->info.vocab_size;
        e->df2.vocab_loc = e->info.vocab_size;
        e->df2.weight_bytes = 1234567ULL;
        e->df2.checkpoint = 42ULL;
        e->df2.layers.resize(e->df2.num_layers);
        const size_t bytes = static_cast<size_t>(e->df2.kv_heads_loc) * kv_cap * e->df2.head_dim * sizeof(uint16_t);
        for (auto& L : e->df2.layers) {
            assert(cudaMalloc(&L.d_k_cache, bytes) == cudaSuccess);
            assert(cudaMalloc(&L.d_v_cache, bytes) == cudaSuccess);
        }
        e->df2.reset_active_vocab();
        e->df2.ctrl.reset(7u);
    };
    auto clear_df2_kv = [&]() {
        const size_t bytes = static_cast<size_t>(e->df2.kv_heads_loc) * e->df2.kv_cap * e->df2.head_dim * sizeof(uint16_t);
        for (auto& L : e->df2.layers) {
            memset(L.d_k_cache, 0, bytes);
            memset(L.d_v_cache, 0, bytes);
        }
        e->df2.kv_len = 0;
    };
    auto verify_ring_positions = [&](uint32_t lo, uint32_t hi) {
        for (uint32_t pos = lo; pos < hi; ++pos) {
            const uint32_t slot = pos % e->df2.kv_cap;
            for (uint32_t li = 0u; li < e->df2.num_layers; ++li) {
                const auto* kc = reinterpret_cast<const uint16_t*>(e->df2.layers[li].d_k_cache);
                const auto* vc = reinterpret_cast<const uint16_t*>(e->df2.layers[li].d_v_cache);
                for (uint32_t kh = 0u; kh < e->df2.kv_heads_loc; ++kh) {
                    const size_t base = (static_cast<size_t>(kh) * e->df2.kv_cap + slot) * e->df2.head_dim;
                    for (uint32_t d = 0u; d < e->df2.head_dim; ++d) {
                        assert(kc[base + d] == pattern_val(li, 0u, kh, pos, d));
                        assert(vc[base + d] == pattern_val(li, 1u, kh, pos, d));
                    }
                }
            }
        }
    };

    int32_t prompt[64];
    for (int i = 0; i < 64; ++i) prompt[i] = (i % 7) + 1;
    int32_t tokens[32] = {};
    uint32_t out_len = 0;
    be_gen_stats_t st{};
    const char* pfx = getenv("PFX_PATH");

    if (!getenv("POOL_DIR")) {
        const std::string sidecar = std::string(pfx) + ".df2kv";
        init_df2(/*kv_cap=*/32u, /*win=*/24u);

        // 1. Default-off (BE_DF2_PREFIX unset): cold save writes no sidecar; warm restore starts with an empty drafter.
        unsetenv("BE_DF2_PREFIX");
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 0 && g_propose_calls >= 1 && access(sidecar.c_str(), F_OK) != 0);

        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);

        // 2. BE_DF2_PREFIX=1: cold save writes sidecar; warm restore keeps DFlash2 ON and restores exact KV!
        ::unlink(pfx);
        setenv("BE_DF2_PREFIX", "1", 1);
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 0 && g_propose_calls >= 1 && access(sidecar.c_str(), F_OK) == 0);

        // Warm restore (exact length 24 -> start_pos=23, tail=1 token, then DFlash2 decode!).
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        g_first_commit_kv_len = g_first_propose_kv_len = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23);
        assert(g_first_commit_kv_len == 23);
        assert(g_first_propose_kv_len == 24);
        assert(g_propose_calls >= 1);
        verify_ring_positions(0u, 24u);

        // Warm restore on LONGER prompt (length=30 sharing first 23 tokens -> commits 7 tail tokens, DFlash2 ON!).
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        g_first_commit_kv_len = g_first_propose_kv_len = 0;
        assert(be_engine_generate(e, prompt, 30, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23);
        assert(g_first_commit_kv_len == 23);
        assert(g_first_propose_kv_len == 30);
        assert(g_propose_calls >= 1);
        verify_ring_positions(0u, 30u);

        // That reply saved the longer prompt together with its drafter rows.
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 30, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 29 && g_first_commit_kv_len == 29 && g_propose_calls >= 1);
        verify_ring_positions(6u, 30u);

        // A drafter that started empty in the middle of the prompt must not be saved as the whole window.
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 0 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);
        ::unlink(sidecar.c_str());
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 30, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 30, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 29 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);
        ::unlink(pfx);
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 0 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);

        // 3. Integrity fallbacks: wrong drafter weight_bytes -> target prefix hits, the drafter starts empty.
        const uint64_t saved_wb = e->df2.weight_bytes;
        e->df2.weight_bytes = saved_wb + 1ULL;
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);
        e->df2.weight_bytes = saved_wb;

        // Another drafter of the same shape and size is refused too.
        e->df2.checkpoint = 43ULL;
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);
        e->df2.checkpoint = 42ULL;

        // Corrupt 1 payload byte in sidecar -> checksum rejects, target prefix still hits, the drafter starts empty.
        {
            FILE* f = fopen(sidecar.c_str(), "r+b");
            assert(f != nullptr);
            assert(fseek(f, 4096 + 17, SEEK_SET) == 0);
            unsigned char b = 0;
            assert(fread(&b, 1, 1, f) == 1);
            b ^= 0x5Au;
            assert(fseek(f, 4096 + 17, SEEK_SET) == 0);
            assert(fwrite(&b, 1, 1, f) == 1);
            fclose(f);
        }
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);

        // Missing sidecar -> target prefix hits, the drafter starts empty.
        ::unlink(sidecar.c_str());
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23 && g_first_commit_kv_len == 0 && g_propose_calls >= 1);

        // 4. Ring-wraparound test (prompt=50 > kv_cap=32, sliding_window=24):
        //    Cold prefill wraps around the 32-slot ring; warm restore preserves all 24 window positions [26..49] bit-exact!
        ::unlink(pfx);
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 50, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 0 && g_propose_calls >= 1);

        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        g_first_commit_kv_len = g_first_propose_kv_len = 0;
        assert(be_engine_generate(e, prompt, 50, 1, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 49 && g_first_commit_kv_len == 49 && e->df2.kv_len == 50);
        // Every active window position [50 - 24 .. 50) == [26 .. 50) must match bit-for-bit!
        verify_ring_positions(26u, 50u);

        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        g_first_propose_kv_len = 0;
        assert(be_engine_generate(e, prompt, 50, 6, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 49 && g_first_propose_kv_len == 50 && g_propose_calls >= 1);

        // Rows outside the window must not reach the file: it is the same whatever the ring held before.
        std::vector<char> files[2];
        for (int fill = 0; fill < 2; ++fill) {
            ::unlink(pfx);
            const size_t bytes = static_cast<size_t>(e->df2.kv_heads_loc) * e->df2.kv_cap * e->df2.head_dim * 2u;
            for (auto& L : e->df2.layers) {
                memset(L.d_k_cache, fill ? 0x5A : 0, bytes);
                memset(L.d_v_cache, fill ? 0x5A : 0, bytes);
            }
            assert(be_engine_generate(e, prompt, 50, 1, -1, 1, pfx, tokens, &out_len, &st) == BE_OK);
            FILE* f = fopen(sidecar.c_str(), "rb");
            assert(f != nullptr);
            for (int c; (c = fgetc(f)) != EOF;) files[fill].push_back(static_cast<char>(c));
            fclose(f);
        }
        assert(!files[0].empty() && files[0] == files[1]);
    } else {
        // 5. SSD Pool path (e->has_ssd_cache == true) with BE_DF2_PREFIX=1!
        setenv("BE_DF2_PREFIX", "1", 1);
        init_df2(/*kv_cap=*/32u, /*win=*/24u);
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, nullptr, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 0 && g_propose_calls >= 1);

        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        g_first_commit_kv_len = g_first_propose_kv_len = 0;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, nullptr, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23 && g_first_commit_kv_len == 23 && g_first_propose_kv_len == 24 && g_propose_calls >= 1);
        verify_ring_positions(0u, 24u);

        // A longer chat starts from the saved part, drafter included, and saves both again.
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 30, 6, -1, 1, nullptr, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23 && g_first_commit_kv_len == 23 && g_propose_calls >= 1);
        clear_df2_kv();
        g_commit_calls = g_propose_calls = 0;
        assert(be_engine_generate(e, prompt, 30, 6, -1, 1, nullptr, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 29 && g_first_commit_kv_len == 29 && g_propose_calls >= 1);
        verify_ring_positions(6u, 30u);

        // 6. A pool with room for the prompt but not for both entries keeps the prompt.
        unsetenv("BE_DF2_PREFIX");
        for (int i = 0; i < 64; ++i) prompt[i] = (i % 5) + 2;
        be_ssd_cache_stats_t before{}, after{};
        be_ssd_cache_get_stats(&e->ssd_cache, &before);
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, nullptr, tokens, &out_len, &st) == BE_OK);
        be_ssd_cache_get_stats(&e->ssd_cache, &after);
        e->ssd_cache.budget_bytes = e->ssd_cache.low_watermark_bytes = after.used_bytes - before.used_bytes + 4095u;
        setenv("BE_DF2_PREFIX", "1", 1);
        for (int i = 0; i < 64; ++i) prompt[i] = (i % 3) + 3;
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, nullptr, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 0);
        assert(be_engine_generate(e, prompt, 24, 6, -1, 1, nullptr, tokens, &out_len, &st) == BE_OK);
        assert(st.prefix_hit_tokens == 23);
    }
    e->df2.destroy();
"""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp, check, extra=src, setup=setup)
        cfg, weights = dense(2)
        cfg.update(num_attention_heads=2, head_dim=32, intermediate_size=318)
        for key in weights:
            if ".self_attn." in key:
                weights[key] = [64, 32] if ".q_proj." in key else [32, 64] if ".o_proj." in key else [32, 32]
            elif ".mlp." in key:
                weights[key] = [318 if d == 317 else d for d in weights[key]]
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)

        # Run direct-file + integrity + ring-wraparound suite
        p1 = subprocess.run([tmp / "loader", tmp, "buffered"],
                            env=dict(os.environ, PFX_PATH=str(tmp / "test.pfx")),
                            capture_output=True, text=True)
        assert p1.returncode == 0, (p1.returncode, p1.stderr)

        # Run SSD-pool suite
        pool_dir = tmp / "pool"
        pool_dir.mkdir()
        p2 = subprocess.run([tmp / "loader", tmp, "buffered"],
                            env=dict(os.environ, POOL_DIR=str(pool_dir), PFX_PATH=str(tmp / "unused.pfx")),
                            capture_output=True, text=True)
        assert p2.returncode == 0, (p2.returncode, p2.stderr)


def test_tp2_df2_prefix_vote():
    """Verify TP=2 ranks agree on df2_restored in vote[3]: matching sidecars keep DFlash2 ON; missing rank-1 sidecar falls back in lockstep."""
    stubs = r"""
#include <poll.h>
static int g_rfd = -1, g_wfd = -1;
static uint32_t g_rank = 0;
static bool pipe_io(bool is_write, int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        struct pollfd pfd{fd, static_cast<short>(is_write ? POLLOUT : POLLIN), 0};
        int pr = ::poll(&pfd, 1, 3000);
        if (pr <= 0) return false;
        ssize_t k = is_write ? ::write(fd, p + done, n - done) : ::read(fd, p + done, n - done);
        if (k <= 0) return false;
        done += static_cast<size_t>(k);
    }
    return true;
}
static int32_t pipe_agree64(be_roce_comm_t*, const void* msg, int* agree) {
    unsigned char peer[64]{};
    if (g_rank == 0u) {
        if (!pipe_io(true, g_wfd, const_cast<void*>(msg), 64) || !pipe_io(false, g_rfd, peer, 64)) return BE_ERR_COMM_FAILED;
    } else {
        if (!pipe_io(false, g_rfd, peer, 64) || !pipe_io(true, g_wfd, const_cast<void*>(msg), 64)) return BE_ERR_COMM_FAILED;
    }
    *agree = (memcmp(msg, peer, 64) == 0) ? 1 : 0;
    return BE_OK;
}
static int32_t pipe_bcast64(be_roce_comm_t*, void* msg) {
    if (g_rank == 0u) {
        if (!pipe_io(true, g_wfd, msg, 64)) return BE_ERR_COMM_FAILED;
        uint8_t ack = 0;
        if (!pipe_io(false, g_rfd, &ack, 1) || ack != 0xA1) return BE_ERR_COMM_FAILED;
    } else {
        if (!pipe_io(false, g_rfd, msg, 64)) return BE_ERR_COMM_FAILED;
        uint8_t ack = 0xA1;
        if (!pipe_io(true, g_wfd, &ack, 1)) return BE_ERR_COMM_FAILED;
    }
    return BE_OK;
}
#undef be_roce_agree_ctrl_64b
#undef be_roce_bcast_ctrl_64b
#define be_roce_agree_ctrl_64b pipe_agree64
#define be_roce_bcast_ctrl_64b pipe_bcast64
"""
    src = forward_source().replace(
        "return ++calls == fail_at ? BE_ERR_COMM_FAILED : BE_OK;",
        r"""
    uint64_t my_sz = static_cast<uint64_t>(size), peer_sz = 0;
    if (g_rank == 0u) {
        if (!pipe_io(true, g_wfd, &my_sz, 8) || !pipe_io(false, g_rfd, &peer_sz, 8) || peer_sz != my_sz)
            return BE_ERR_COMM_FAILED;
    } else {
        if (!pipe_io(false, g_rfd, &peer_sz, 8) || peer_sz != my_sz || !pipe_io(true, g_wfd, &my_sz, 8))
            return BE_ERR_COMM_FAILED;
    }
    return ++calls == fail_at ? BE_ERR_COMM_FAILED : BE_OK;
""",
    ).replace(
        "#define be_roce_allreduce_f32(comm,ptr,size,stream) sum(ptr,size)",
        r"""
#define be_roce_allreduce_f32(comm,ptr,size,stream) sum(ptr,size)
#undef df2_commit_taps
#undef df2_propose
static int g_tp_propose_calls = 0;
static void mock_tp_commit_taps(be_engine* e, uint32_t M_taps) { e->df2.kv_len += M_taps; }
static void mock_tp_propose(be_engine*, int32_t, uint32_t K, std::vector<int32_t>& out) {
    ++g_tp_propose_calls;
    out.assign(K, 0);
}
#define df2_commit_taps mock_tp_commit_taps
#define df2_propose mock_tp_propose
""",
    )
    setup = r"""
    g_rank = static_cast<uint32_t>(atoi(getenv("TP_RANK")));
    g_rfd = atoi(getenv("PIPE_RFD"));
    g_wfd = atoi(getenv("PIPE_WFD"));
    opts.tp_world_size = 2;
    opts.tp_rank = g_rank;
    opts.use_cuda_graph = 0;
    opts.max_seq_len = 128;
    opts.kv_mode = BE_KV_BF16;
"""
    check = r"""
    setenv("BE_DF2_PREFIX", "1", 1);
    e->df2.loaded = true;
    e->df2.num_layers = 2;
    e->df2.hidden_size = 32;
    e->df2.kv_heads = 2;
    e->df2.kv_heads_loc = 1;
    e->df2.head_dim = 8;
    e->df2.kv_cap = 32;
    e->df2.sliding_window = 24;
    e->df2.block_size = 8;
    e->df2.tp_rank = g_rank;
    e->df2.tp_ws = 2;
    e->df2.vocab_size = e->info.vocab_size;
    e->df2.vocab_loc = e->info.vocab_size;
    e->df2.weight_bytes = 9999ULL;
    e->df2.checkpoint = 42ULL;
    e->df2.layers.resize(2);
    const size_t bytes = 1u * 32u * 8u * sizeof(uint16_t);
    for (auto& L : e->df2.layers) {
        assert(cudaMalloc(&L.d_k_cache, bytes) == cudaSuccess);
        assert(cudaMalloc(&L.d_v_cache, bytes) == cudaSuccess);
    }
    e->df2.reset_active_vocab();

    const char* pfx = getenv("PFX_PATH");
    int32_t prompt[24];
    for (int i = 0; i < 24; ++i) prompt[i] = (i % 5) + 1;
    int32_t tokens[16] = {};
    uint32_t len = 0;
    be_gen_stats_t st{};

    // 1. Cold save on both ranks -> writes per-rank pfx + pfx.df2kv.
    g_tp_propose_calls = 0;
    assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &len, &st) == BE_OK);
    assert(st.prefix_hit_tokens == 0 && g_tp_propose_calls >= 1);

    // 2. Both ranks have matching pfx + pfx.df2kv -> vote agrees, BOTH restore and run DFlash2!
    g_tp_propose_calls = 0;
    assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &len, &st) == BE_OK);
    assert(st.prefix_hit_tokens == 23 && g_tp_propose_calls >= 1);

    // 3. Delete rank 1's .df2kv only -> vote[3] detects rank mismatch, BOTH fall back to cold prefill (0 deadlock!).
    if (g_rank == 1u) {
        std::string sc = std::string(pfx) + ".df2kv";
        ::unlink(sc.c_str());
    }
    g_tp_propose_calls = 0;
    assert(be_engine_generate(e, prompt, 24, 6, -1, 1, pfx, tokens, &len, &st) == BE_OK);
    assert(st.prefix_hit_tokens == 0 && g_tp_propose_calls >= 1);
    e->df2.destroy();
"""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp, check, extra=src, stubs=stubs, setup=setup)
        cfg, weights = dense(2)
        cfg.update(num_key_value_heads=2, intermediate_size=318)
        for name in weights:
            if ".mlp." in name:
                weights[name] = [318 if d == 317 else d for d in weights[name]]
            elif ".k_proj." in name or ".v_proj." in name:
                weights[name] = [64, 32]
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)

        r0_to_r1_r, r0_to_r1_w = os.pipe()
        r1_to_r0_r, r1_to_r0_w = os.pipe()
        try:
            env0 = dict(os.environ, TP_RANK="0", PIPE_RFD=str(r1_to_r0_r), PIPE_WFD=str(r0_to_r1_w), PFX_PATH=str(tmp / "r0.pfx"))
            env1 = dict(os.environ, TP_RANK="1", PIPE_RFD=str(r0_to_r1_r), PIPE_WFD=str(r1_to_r0_w), PFX_PATH=str(tmp / "r1.pfx"))
            p0 = subprocess.Popen([tmp / "loader", tmp, "buffered"], env=env0,
                                  pass_fds=(r1_to_r0_r, r0_to_r1_w), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            p1 = subprocess.Popen([tmp / "loader", tmp, "buffered"], env=env1,
                                  pass_fds=(r0_to_r1_r, r1_to_r0_w), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            os.close(r0_to_r1_r); os.close(r0_to_r1_w); os.close(r1_to_r0_r); os.close(r1_to_r0_w)
            _, err0 = p0.communicate(timeout=15)
            _, err1 = p1.communicate(timeout=15)
            assert p0.returncode == 0 and p1.returncode == 0, (p0.returncode, err0, p1.returncode, err1)
        except Exception:
            for fd in (r0_to_r1_r, r0_to_r1_w, r1_to_r0_r, r1_to_r0_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise


if __name__ == "__main__":
    test_df2_prefix_single_and_pool()
    test_tp2_df2_prefix_vote()
