/*
 * test_spark_w19b_jangh2_vit_kimi31.cu — Self-Contained GB10 (sm_121a) Verification &
 * Benchmark Suite for Wave 19B:
 *   1. JANGH2 (.tq2_packed / .tq2_scales) rank-3 singleton [1, N, words] / [1, N] loader
 *      + rank-2 backwards compatibility + odd-shape prefill/decode parity vs CPU FP64 ref.
 *   2. Universal Vision Tower loader (visual.blocks.*, model.visual.blocks.*):
 *      - RMSNorm (no .bias) + fused attn.qkv + SwiGLU mlp.{gate_proj,up_proj,down_proj}
 *        with unindexed left-out shard discovery (`visual.safetensors`)
 *      - LayerNorm (with .bias) + fused attn.qkv + mlp.{linear_fc1,linear_fc2}
 *      - Separate attn.{q,k,v}_proj + mlp.{fc1,fc2}
 *      Verified at odd small & prefill patch counts against CPU FP64 exact reference.
 *   3. Kimi-K3.1 Q8 & Q6 Prefill Tiled Dequant-BF16 + cuBLASLt Tensor Core GEMM speedup,
 *      LDG128NA + PDL GEMV/dequant kernels, odd shapes (M=1,7,16,137,512,2048; N=3584,K=3072
 *      and N=137,K=320), Law-7 0-ULP (M=1 == M=7), FP64 parity, and before/after GB10 bench.
 *
 * Copyright (c) 2026 Jinho Jang <eric@jangq.ai>
 * Licensed under the MIT License.
 */

#include "bloodengine_abi.h"
#include "spark_engine.h"
#include "spark_kimi31.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace bloodengine::spark::kimi31;

#define W19B_CHECK(cond, fmt, ...)                                                        \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[W19B FAIL %s:%d] " fmt "\n",                           \
                         __FILE__, __LINE__, ##__VA_ARGS__);                              \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

#define W19B_CUDA(call)                                                                   \
    do {                                                                                  \
        cudaError_t _e = (call);                                                          \
        if (_e != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[W19B CUDA %s:%d] %s\n",                                \
                         __FILE__, __LINE__, cudaGetErrorString(_e));                     \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

namespace {

/* ============================================================================
 * 0. Deterministic RNG, FP16/BF16/FP64 Helpers, Safetensors Writer
 * ============================================================================ */

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t u32() { return static_cast<uint32_t>(u64() >> 32u); }
    float f32(float lo, float hi) {
        const double u = (static_cast<double>(u64() >> 11u) + 0.5) * 0x1.0p-53;
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static inline uint16_t f32_to_bf16(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_fp16(float v) {
    __half h = __float2half_rn(v);
    uint16_t u = 0u;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline float fp16_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    return u;
}

struct StTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_safetensors(const std::string& path, const std::vector<StTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0u;
    for (size_t i = 0u; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0u) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0u; d < t.shape.size(); ++d) {
            if (d > 0u) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + t.bytes.size()) << "]}";
        off += t.bytes.size();
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() & 7u) != 0u) hstr.push_back(' ');
    const uint64_t hlen = hstr.size();
    std::ofstream f(path, std::ios::binary);
    W19B_CHECK(f.good(), "failed to open %s for write", path.c_str());
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hlen));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        }
    }
    W19B_CHECK(f.good(), "failed to write %s", path.c_str());
}

static void write_text(const std::string& path, const std::string& txt) {
    std::ofstream f(path);
    W19B_CHECK(f.good(), "failed to open %s", path.c_str());
    f.write(txt.data(), static_cast<std::streamsize>(txt.size()));
    W19B_CHECK(f.good(), "failed to write %s", path.c_str());
}

static void rm_rf_tmp(const std::string& path) {
    if (path.rfind("/tmp/be_w19b_test_", 0) != 0) return;
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR* d = opendir(path.c_str());
        if (d) {
            while (struct dirent* ent = readdir(d)) {
                if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
                rm_rf_tmp(path + "/" + ent->d_name);
            }
            closedir(d);
        }
        rmdir(path.c_str());
    } else {
        unlink(path.c_str());
    }
}

static StTensor make_bf16_tensor(const std::string& name, const std::vector<uint64_t>& shape,
                                 const std::vector<float>& vals, std::vector<double>* out_q = nullptr) {
    StTensor t;
    t.name = name;
    t.dtype = "BF16";
    t.shape = shape;
    t.bytes.resize(vals.size() * 2u);
    if (out_q) out_q->resize(vals.size());
    for (size_t i = 0u; i < vals.size(); ++i) {
        const uint16_t b = f32_to_bf16(vals[i]);
        std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
        if (out_q) (*out_q)[i] = static_cast<double>(bf16_to_f32(b));
    }
    return t;
}

/* Exact FWHT-32 in FP64 */
static void cpu_fwht32_row(const double* in, double* out, uint32_t K) {
    const double inv_sqrt32 = 1.0 / std::sqrt(32.0);
    for (uint32_t b = 0u; b < K; b += 32u) {
        double v[32];
        for (uint32_t i = 0u; i < 32u; ++i) v[i] = in[b + i];
        for (uint32_t len = 1u; len < 32u; len <<= 1u) {
            for (uint32_t i = 0u; i < 32u; i += (len << 1u)) {
                for (uint32_t j = 0u; j < len; ++j) {
                    const double a = v[i + j];
                    const double c = v[i + j + len];
                    v[i + j]       = a + c;
                    v[i + j + len] = a - c;
                }
            }
        }
        for (uint32_t i = 0u; i < 32u; ++i) out[b + i] = v[i] * inv_sqrt32;
    }
}

/* Exact JANGH2 2-bit odd-cubic levels */
static constexpr double kJangh2Levels[4] = {
    -1.51044375, -0.45283125, 0.45283125, 1.51044375
};

struct Jangh2Synth {
    uint32_t N = 0u, K = 0u, wpr = 0u;
    std::vector<uint32_t> packed;
    std::vector<uint16_t> scales_f16;
    std::vector<double>   w_had; /* [N, K] dequantized weights in Hadamard-32 domain */
};

static Jangh2Synth make_jangh2_synth(Rng& rng, uint32_t N, uint32_t K, float scale_lo, float scale_hi) {
    W19B_CHECK((K & 31u) == 0u, "JANGH2 K must be multiple of 32");
    Jangh2Synth j;
    j.N = N;
    j.K = K;
    j.wpr = (K * 2u) / 32u;
    j.packed.assign(static_cast<size_t>(N) * j.wpr, 0u);
    j.scales_f16.resize(N);
    j.w_had.resize(static_cast<size_t>(N) * K);
    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t sh = f32_to_fp16(rng.f32(scale_lo, scale_hi));
        j.scales_f16[r] = sh;
        const double sc = static_cast<double>(fp16_to_f32(sh));
        for (uint32_t c = 0u; c < K; ++c) {
            const uint32_t q = rng.u32() & 3u;
            j.packed[static_cast<size_t>(r) * j.wpr + (c >> 4u)] |= (q << ((c & 15u) * 2u));
            j.w_had[static_cast<size_t>(r) * K + c] = kJangh2Levels[q] * sc;
        }
    }
    return j;
}

static void append_jangh2_tensors(std::vector<StTensor>& out, const std::string& pfx,
                                  const Jangh2Synth& j, bool rank3_singleton) {
    StTensor tp;
    tp.name = pfx + ".tq2_packed";
    tp.dtype = "U32";
    if (rank3_singleton) tp.shape = { 1u, j.N, j.wpr };
    else                 tp.shape = { j.N, j.wpr };
    tp.bytes.resize(j.packed.size() * 4u);
    std::memcpy(tp.bytes.data(), j.packed.data(), tp.bytes.size());
    out.push_back(std::move(tp));

    StTensor ts;
    ts.name = pfx + ".tq2_scales";
    ts.dtype = "F16";
    if (rank3_singleton) ts.shape = { 1u, j.N };
    else                 ts.shape = { j.N };
    ts.bytes.resize(j.scales_f16.size() * 2u);
    std::memcpy(ts.bytes.data(), j.scales_f16.data(), ts.bytes.size());
    out.push_back(std::move(ts));
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rmse_rel = 0.0;
    double cos_sim = 1.0;
    uint32_t nan_cnt = 0u;
};

static ErrStats compare_f32_fp64(const float* got, const double* ref, size_t n) {
    ErrStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0, sse = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(got[i])) { ++st.nan_cnt; continue; }
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        const double d = std::abs(g - r);
        st.max_abs = std::max(st.max_abs, d);
        st.max_rel = std::max(st.max_rel, d / std::max(std::abs(r), 1e-3));
        sse += d * d;
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
    }
    st.rmse_rel = (nr > 0.0) ? std::sqrt(sse / nr) : std::sqrt(sse);
    st.cos_sim  = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    return st;
}

static void cpu_linear_fp64(const std::vector<double>& x, const std::vector<double>& w,
                            const std::vector<double>* bias,
                            std::vector<double>& y, uint32_t M, uint32_t N, uint32_t K) {
    y.assign(static_cast<size_t>(M) * N, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            double acc = 0.0;
            const double* xr = x.data() + static_cast<size_t>(m) * K;
            const double* wr = w.data() + static_cast<size_t>(n) * K;
            for (uint32_t k = 0u; k < K; ++k) acc += xr[k] * wr[k];
            if (bias && !bias->empty()) acc += (*bias)[n];
            y[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

static void cpu_linear_jangh2_fp64(const std::vector<double>& x, const Jangh2Synth& j,
                                   std::vector<double>& y, uint32_t M) {
    std::vector<double> xh(static_cast<size_t>(M) * j.K);
    for (uint32_t m = 0u; m < M; ++m) {
        cpu_fwht32_row(x.data() + static_cast<size_t>(m) * j.K,
                       xh.data() + static_cast<size_t>(m) * j.K, j.K);
    }
    cpu_linear_fp64(xh, j.w_had, nullptr, y, M, j.N, j.K);
}

static void cpu_rmsnorm_fp64(const std::vector<double>& x, const std::vector<double>& w,
                             std::vector<double>& out, uint32_t M, uint32_t H, double eps) {
    out.resize(static_cast<size_t>(M) * H);
    for (uint32_t m = 0u; m < M; ++m) {
        double ss = 0.0;
        for (uint32_t i = 0u; i < H; ++i) {
            const double v = x[static_cast<size_t>(m) * H + i];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + eps);
        for (uint32_t i = 0u; i < H; ++i) {
            out[static_cast<size_t>(m) * H + i] = x[static_cast<size_t>(m) * H + i] * inv * w[i];
        }
    }
}

static void cpu_layernorm_fp64(const std::vector<double>& x, const std::vector<double>& w,
                               const std::vector<double>& b,
                               std::vector<double>& out, uint32_t M, uint32_t H, double eps) {
    out.resize(static_cast<size_t>(M) * H);
    for (uint32_t m = 0u; m < M; ++m) {
        double mean = 0.0;
        for (uint32_t i = 0u; i < H; ++i) mean += x[static_cast<size_t>(m) * H + i];
        mean /= static_cast<double>(H);
        double var = 0.0;
        for (uint32_t i = 0u; i < H; ++i) {
            const double d = x[static_cast<size_t>(m) * H + i] - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / static_cast<double>(H) + eps);
        for (uint32_t i = 0u; i < H; ++i) {
            out[static_cast<size_t>(m) * H + i] = (x[static_cast<size_t>(m) * H + i] - mean) * inv * w[i] + b[i];
        }
    }
}

/* ============================================================================
 * Suite 1: JANGH2 Rank-3 Singleton [1, N, words] / [1, N] + Odd Prefill Parity
 * ============================================================================ */

static void test_suite1_jangh2_rank3(const std::string& root) {
    std::printf("\n=== Suite 1: JANGH2 Rank-3 Singleton [1,N,W]/[1,N] & Rank-2 Loader + FP64 Parity ===\n");
    const std::string dir = root + "/jangh2_r3";
    mkdir(dir.c_str(), 0755);

    constexpr uint32_t L = 2u, H = 128u, I = 256u, NH = 4u, NKVH = 2u, HD = 32u, V = 137u;
    constexpr double kEps = 1e-5;
    constexpr double kTheta = 10000.0;

    std::ostringstream cfg;
    cfg << "{"
        << "\"model_type\":\"llama\","
        << "\"num_hidden_layers\":" << L << ","
        << "\"hidden_size\":" << H << ","
        << "\"intermediate_size\":" << I << ","
        << "\"num_attention_heads\":" << NH << ","
        << "\"num_key_value_heads\":" << NKVH << ","
        << "\"head_dim\":" << HD << ","
        << "\"vocab_size\":" << V << ","
        << "\"rms_norm_eps\":1e-5,"
        << "\"rope_theta\":10000.0,"
        << "\"tie_word_embeddings\":false"
        << "}";
    write_text(dir + "/config.json", cfg.str());

    Rng rng(0x19B00001ULL);
    auto gen_vec = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (size_t i = 0u; i < n; ++i) v[i] = rng.f32(lo, hi);
        return v;
    };

    std::vector<StTensor> tensors;
    std::vector<double> emb_w, fn_w, lm_w;
    tensors.push_back(make_bf16_tensor("model.embed_tokens.weight", {V, H}, gen_vec(V * H, -0.4f, 0.4f), &emb_w));
    tensors.push_back(make_bf16_tensor("model.norm.weight", {H}, gen_vec(H, 0.8f, 1.2f), &fn_w));
    tensors.push_back(make_bf16_tensor("lm_head.weight", {V, H}, gen_vec(V * H, -0.2f, 0.2f), &lm_w));

    struct RefLayer {
        std::vector<double> in_n, post_n, qw, kw, vw, ow;
        Jangh2Synth gate, up, down;
    };
    std::vector<RefLayer> rlayers(L);
    for (uint32_t li = 0u; li < L; ++li) {
        const std::string lp = "model.layers." + std::to_string(li);
        auto& R = rlayers[li];
        tensors.push_back(make_bf16_tensor(lp + ".input_layernorm.weight", {H}, gen_vec(H, 0.8f, 1.2f), &R.in_n));
        tensors.push_back(make_bf16_tensor(lp + ".post_attention_layernorm.weight", {H}, gen_vec(H, 0.8f, 1.2f), &R.post_n));
        tensors.push_back(make_bf16_tensor(lp + ".self_attn.q_proj.weight", {NH * HD, H}, gen_vec(NH * HD * H, -0.15f, 0.15f), &R.qw));
        tensors.push_back(make_bf16_tensor(lp + ".self_attn.k_proj.weight", {NKVH * HD, H}, gen_vec(NKVH * HD * H, -0.15f, 0.15f), &R.kw));
        tensors.push_back(make_bf16_tensor(lp + ".self_attn.v_proj.weight", {NKVH * HD, H}, gen_vec(NKVH * HD * H, -0.15f, 0.15f), &R.vw));
        tensors.push_back(make_bf16_tensor(lp + ".self_attn.o_proj.weight", {H, NH * HD}, gen_vec(H * NH * HD, -0.15f, 0.15f), &R.ow));

        /* Layer 0: rank-3 singleton [1, N, words] + [1, N]; Layer 1: standard rank-2 [N, words] + [N] */
        const bool r3 = (li == 0u);
        R.gate = make_jangh2_synth(rng, I, H, 0.04f, 0.12f);
        R.up   = make_jangh2_synth(rng, I, H, 0.04f, 0.12f);
        R.down = make_jangh2_synth(rng, H, I, 0.03f, 0.09f);
        append_jangh2_tensors(tensors, lp + ".mlp.gate_proj", R.gate, r3);
        append_jangh2_tensors(tensors, lp + ".mlp.up_proj",   R.up,   r3);
        append_jangh2_tensors(tensors, lp + ".mlp.down_proj", R.down, r3);
    }
    write_safetensors(dir + "/model.safetensors", tensors);

    auto ref_forward_last = [&](const std::vector<int32_t>& ids) -> std::vector<double> {
        const uint32_t M = static_cast<uint32_t>(ids.size());
        std::vector<double> x(static_cast<size_t>(M) * H);
        for (uint32_t m = 0u; m < M; ++m) {
            std::memcpy(x.data() + static_cast<size_t>(m) * H,
                        emb_w.data() + static_cast<size_t>(ids[m]) * H, H * sizeof(double));
        }
        auto apply_rope = [&](std::vector<double>& t, uint32_t nh) {
            const uint32_t half = HD / 2u;
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t h = 0u; h < nh; ++h) {
                    double* p = t.data() + (static_cast<size_t>(m) * nh + h) * HD;
                    for (uint32_t i = 0u; i < half; ++i) {
                        const double invf = std::pow(kTheta, -2.0 * static_cast<double>(i) / static_cast<double>(HD));
                        const double ang = static_cast<double>(m) * invf;
                        const double c = std::cos(ang), s = std::sin(ang);
                        const double a = p[i], b = p[i + half];
                        p[i]        = a * c - b * s;
                        p[i + half] = a * s + b * c;
                    }
                }
            }
        };
        std::vector<double> xn, q, k, v, attn, o, g, u, act, dn;
        const double inv_sd = 1.0 / std::sqrt(static_cast<double>(HD));
        for (uint32_t li = 0u; li < L; ++li) {
            const auto& R = rlayers[li];
            cpu_rmsnorm_fp64(x, R.in_n, xn, M, H, kEps);
            cpu_linear_fp64(xn, R.qw, nullptr, q, M, NH * HD, H);
            cpu_linear_fp64(xn, R.kw, nullptr, k, M, NKVH * HD, H);
            cpu_linear_fp64(xn, R.vw, nullptr, v, M, NKVH * HD, H);
            apply_rope(q, NH);
            apply_rope(k, NKVH);
            attn.assign(static_cast<size_t>(M) * NH * HD, 0.0);
            const uint32_t gqa = NH / NKVH;
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t h = 0u; h < NH; ++h) {
                    const uint32_t kh = h / gqa;
                    const double* qp = q.data() + (static_cast<size_t>(m) * NH + h) * HD;
                    std::vector<double> sc(m + 1u);
                    double mx = -1e300;
                    for (uint32_t t = 0u; t <= m; ++t) {
                        const double* kp = k.data() + (static_cast<size_t>(t) * NKVH + kh) * HD;
                        double d = 0.0;
                        for (uint32_t j = 0u; j < HD; ++j) d += qp[j] * kp[j];
                        sc[t] = d * inv_sd;
                        mx = std::max(mx, sc[t]);
                    }
                    double sum = 0.0;
                    for (uint32_t t = 0u; t <= m; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                    double* ap = attn.data() + (static_cast<size_t>(m) * NH + h) * HD;
                    for (uint32_t t = 0u; t <= m; ++t) {
                        const double w = sc[t] / sum;
                        const double* vp = v.data() + (static_cast<size_t>(t) * NKVH + kh) * HD;
                        for (uint32_t j = 0u; j < HD; ++j) ap[j] += w * vp[j];
                    }
                }
            }
            cpu_linear_fp64(attn, R.ow, nullptr, o, M, H, NH * HD);
            for (size_t i = 0u; i < x.size(); ++i) x[i] += o[i];

            cpu_rmsnorm_fp64(x, R.post_n, xn, M, H, kEps);
            cpu_linear_jangh2_fp64(xn, R.gate, g, M);
            cpu_linear_jangh2_fp64(xn, R.up,   u, M);
            act.resize(static_cast<size_t>(M) * I);
            for (size_t i = 0u; i < act.size(); ++i) {
                act[i] = (g[i] / (1.0 + std::exp(-g[i]))) * u[i];
            }
            cpu_linear_jangh2_fp64(act, R.down, dn, M);
            for (size_t i = 0u; i < x.size(); ++i) x[i] += dn[i];
        }
        std::vector<double> last_x(x.end() - H, x.end()), last_n, logits;
        cpu_rmsnorm_fp64(last_x, fn_w, last_n, 1u, H, kEps);
        cpu_linear_fp64(last_n, lm_w, nullptr, logits, 1u, V, H);
        return logits;
    };

    be_engine_opts_t opts{};
    opts.struct_size    = sizeof(opts);
    opts.abi_version    = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path     = dir.c_str();
    opts.kv_mode        = BE_KV_BF16;
    opts.max_seq_len    = 512u;
    opts.max_batch_size = 1u;
    opts.use_cuda_graph = 0u;
    opts.use_direct_io  = 0u;
    opts.tp_world_size  = 1u;

    be_engine_t* eng = nullptr;
    be_engine_info_t info{};
    const int32_t rc = be_engine_load(&opts, &eng, &info);
    W19B_CHECK(rc == BE_OK && eng != nullptr, "JANGH2 rank-3 checkpoint load failed (rc=%d)", rc);
    W19B_CHECK(info.num_layers == L, "unexpected layers %u", info.num_layers);
    W19B_CHECK(std::strstr(info.quant_summary, "JANGH") != nullptr,
               "expected JANGH quant_summary, got '%s'", info.quant_summary);
    std::printf("  Loaded synthetic JANGH2 (L0=[1,N,W], L1=[N,W]): quant='%s', %.2f MB\n",
                info.quant_summary, static_cast<double>(info.weight_bytes) / (1024.0 * 1024.0));

    const uint32_t test_ms[3] = { 1u, 33u, 137u };
    for (uint32_t M : test_ms) {
        std::vector<int32_t> ids(M);
        for (uint32_t i = 0u; i < M; ++i) ids[i] = static_cast<int32_t>((i * 29u + 7u) % V);
        std::vector<double> ref = ref_forward_last(ids);
        const int32_t r_arg = static_cast<int32_t>(std::max_element(ref.begin(), ref.end()) - ref.begin());

        /* Exact path check (M=1 decode / M=33,137 exact_prefill_parity=1) */
        be_engine_set_exact_prefill_parity(eng, 1u);
        std::vector<float> got_ex(V, 0.0f);
        W19B_CHECK(be_engine_reset_state(eng) == BE_OK, "reset failed");
        W19B_CHECK(be_engine_forward_logits(eng, ids.data(), M, 0u, got_ex.data()) == BE_OK,
                   "forward_logits exact failed for M=%u", M);
        const ErrStats st_ex = compare_f32_fp64(got_ex.data(), ref.data(), V);
        const int32_t g_arg_ex = static_cast<int32_t>(std::max_element(got_ex.begin(), got_ex.end()) - got_ex.begin());
        std::printf("  M=%3u [exact]: nan=%u max_abs=%.3e rmse_rel=%.3e cos=%.6f argmax=%d (ref=%d)\n",
                    M, st_ex.nan_cnt, st_ex.max_abs, st_ex.rmse_rel, st_ex.cos_sim, g_arg_ex, r_arg);
        W19B_CHECK(st_ex.nan_cnt == 0u, "NaN/Inf in JANGH2 exact M=%u", M);
        W19B_CHECK(st_ex.cos_sim > 0.999, "JANGH2 exact M=%u cosine too low: %.6f", M, st_ex.cos_sim);
        W19B_CHECK(st_ex.rmse_rel < 2e-2, "JANGH2 exact M=%u rmse_rel too high: %.4e", M, st_ex.rmse_rel);
        W19B_CHECK(g_arg_ex == r_arg, "JANGH2 exact M=%u argmax mismatch: got %d vs ref %d", M, g_arg_ex, r_arg);

        if (M > 16u) {
            /* Default FP8 Tensor Core prefill path */
            be_engine_set_exact_prefill_parity(eng, 0u);
            std::vector<float> got_fp8(V, 0.0f);
            W19B_CHECK(be_engine_reset_state(eng) == BE_OK, "reset failed");
            W19B_CHECK(be_engine_forward_logits(eng, ids.data(), M, 0u, got_fp8.data()) == BE_OK,
                       "forward_logits fp8 failed for M=%u", M);
            const ErrStats st_fp8 = compare_f32_fp64(got_fp8.data(), ref.data(), V);
            const int32_t g_arg_fp8 = static_cast<int32_t>(std::max_element(got_fp8.begin(), got_fp8.end()) - got_fp8.begin());
            std::printf("  M=%3u [fp8tc]: nan=%u max_abs=%.3e rmse_rel=%.3e cos=%.6f argmax=%d (ref=%d)\n",
                        M, st_fp8.nan_cnt, st_fp8.max_abs, st_fp8.rmse_rel, st_fp8.cos_sim, g_arg_fp8, r_arg);
            W19B_CHECK(st_fp8.nan_cnt == 0u, "NaN/Inf in JANGH2 fp8tc M=%u", M);
            W19B_CHECK(st_fp8.cos_sim > 0.990, "JANGH2 fp8tc M=%u cosine too low: %.6f", M, st_fp8.cos_sim);
            W19B_CHECK(g_arg_fp8 == r_arg, "JANGH2 fp8tc M=%u argmax mismatch: got %d vs ref %d", M, g_arg_fp8, r_arg);
        }
    }

    be_engine_free(eng);
    std::printf("  [PASS] Suite 1 JANGH2 Rank-3 Singleton & Odd-M Parity\n");
}

/* ============================================================================
 * Suite 2: Universal Vision Tower (`visual.blocks.*` & `model.visual.blocks.*`)
 * ============================================================================ */

enum VitVariant { VIT_QWEN25_SWIGLU_RMS = 0, VIT_QWEN3_LINFC_LN = 1, VIT_SEP_QKV_FC_LN = 2 };

static void run_vit_variant_test(const std::string& root, const char* tag, VitVariant var,
                                 const std::string& vis_pfx, bool left_out_shard,
                                 uint32_t VH, uint32_t VI, uint32_t VNH, uint32_t VL) {
    const std::string dir = root + "/" + tag;
    mkdir(dir.c_str(), 0755);
    const uint32_t VHD = VH / VNH;
    constexpr double kVisEps = 1e-6;

    /* Minimal 1-layer causal backbone so be_engine_load initializes cleanly */
    constexpr uint32_t LH = 64u, LI = 128u, LV = 64u;
    std::ostringstream cfg;
    cfg << "{"
        << "\"model_type\":\"llama\","
        << "\"num_hidden_layers\":1,"
        << "\"hidden_size\":" << LH << ","
        << "\"intermediate_size\":" << LI << ","
        << "\"num_attention_heads\":2,"
        << "\"num_key_value_heads\":2,"
        << "\"head_dim\":32,"
        << "\"vocab_size\":" << LV << ","
        << "\"tie_word_embeddings\":true,"
        << "\"vision_config\":{"
        << "\"hidden_size\":" << VH << ","
        << "\"intermediate_size\":" << VI << ","
        << "\"num_heads\":" << VNH << ","
        << "\"layer_norm_eps\":1e-6"
        << "}}";
    write_text(dir + "/config.json", cfg.str());

    Rng rng(0x19B20000ULL + static_cast<uint64_t>(var) * 997ULL);
    auto gen_vec = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (size_t i = 0u; i < n; ++i) v[i] = rng.f32(lo, hi);
        return v;
    };

    std::vector<StTensor> llm_t, vis_t;
    llm_t.push_back(make_bf16_tensor("model.embed_tokens.weight", {LV, LH}, gen_vec(LV * LH, -0.1f, 0.1f)));
    llm_t.push_back(make_bf16_tensor("model.norm.weight", {LH}, gen_vec(LH, 0.9f, 1.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.input_layernorm.weight", {LH}, gen_vec(LH, 0.9f, 1.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.post_attention_layernorm.weight", {LH}, gen_vec(LH, 0.9f, 1.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.self_attn.q_proj.weight", {LH, LH}, gen_vec(LH * LH, -0.1f, 0.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.self_attn.k_proj.weight", {LH, LH}, gen_vec(LH * LH, -0.1f, 0.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.self_attn.v_proj.weight", {LH, LH}, gen_vec(LH * LH, -0.1f, 0.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.self_attn.o_proj.weight", {LH, LH}, gen_vec(LH * LH, -0.1f, 0.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.mlp.gate_proj.weight", {LI, LH}, gen_vec(LI * LH, -0.1f, 0.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.mlp.up_proj.weight",   {LI, LH}, gen_vec(LI * LH, -0.1f, 0.1f)));
    llm_t.push_back(make_bf16_tensor("model.layers.0.mlp.down_proj.weight", {LH, LI}, gen_vec(LH * LI, -0.1f, 0.1f)));

    struct RefVitLayer {
        std::vector<double> n1w, n1b, n2w, n2b;
        std::vector<double> qw, qb, kw, kb, vw, vb, pw, pb;
        std::vector<double> fc1w, fc1b, upw, upb, fc2w, fc2b;
        bool is_rms = false, is_swiglu = false;
    };
    std::vector<RefVitLayer> rv(VL);

    for (uint32_t vl = 0u; vl < VL; ++vl) {
        const std::string vp = vis_pfx + std::to_string(vl);
        auto& R = rv[vl];
        R.is_rms    = (var == VIT_QWEN25_SWIGLU_RMS);
        R.is_swiglu = (var == VIT_QWEN25_SWIGLU_RMS);

        vis_t.push_back(make_bf16_tensor(vp + ".norm1.weight", {VH}, gen_vec(VH, 0.8f, 1.2f), &R.n1w));
        if (!R.is_rms) vis_t.push_back(make_bf16_tensor(vp + ".norm1.bias", {VH}, gen_vec(VH, -0.1f, 0.1f), &R.n1b));
        vis_t.push_back(make_bf16_tensor(vp + ".norm2.weight", {VH}, gen_vec(VH, 0.8f, 1.2f), &R.n2w));
        if (!R.is_rms) vis_t.push_back(make_bf16_tensor(vp + ".norm2.bias", {VH}, gen_vec(VH, -0.1f, 0.1f), &R.n2b));

        if (var != VIT_SEP_QKV_FC_LN) {
            std::vector<double> qkv_w, qkv_b;
            vis_t.push_back(make_bf16_tensor(vp + ".attn.qkv.weight", {3u * VH, VH}, gen_vec(3u * VH * VH, -0.15f, 0.15f), &qkv_w));
            vis_t.push_back(make_bf16_tensor(vp + ".attn.qkv.bias",   {3u * VH},     gen_vec(3u * VH, -0.08f, 0.08f), &qkv_b));
            R.qw.assign(qkv_w.begin(), qkv_w.begin() + static_cast<ptrdiff_t>(VH * VH));
            R.kw.assign(qkv_w.begin() + static_cast<ptrdiff_t>(VH * VH), qkv_w.begin() + static_cast<ptrdiff_t>(2u * VH * VH));
            R.vw.assign(qkv_w.begin() + static_cast<ptrdiff_t>(2u * VH * VH), qkv_w.end());
            R.qb.assign(qkv_b.begin(), qkv_b.begin() + VH);
            R.kb.assign(qkv_b.begin() + VH, qkv_b.begin() + 2u * VH);
            R.vb.assign(qkv_b.begin() + 2u * VH, qkv_b.end());
        } else {
            vis_t.push_back(make_bf16_tensor(vp + ".attn.q_proj.weight", {VH, VH}, gen_vec(VH * VH, -0.15f, 0.15f), &R.qw));
            vis_t.push_back(make_bf16_tensor(vp + ".attn.q_proj.bias",   {VH},     gen_vec(VH, -0.08f, 0.08f), &R.qb));
            vis_t.push_back(make_bf16_tensor(vp + ".attn.k_proj.weight", {VH, VH}, gen_vec(VH * VH, -0.15f, 0.15f), &R.kw));
            vis_t.push_back(make_bf16_tensor(vp + ".attn.k_proj.bias",   {VH},     gen_vec(VH, -0.08f, 0.08f), &R.kb));
            vis_t.push_back(make_bf16_tensor(vp + ".attn.v_proj.weight", {VH, VH}, gen_vec(VH * VH, -0.15f, 0.15f), &R.vw));
            vis_t.push_back(make_bf16_tensor(vp + ".attn.v_proj.bias",   {VH},     gen_vec(VH, -0.08f, 0.08f), &R.vb));
        }
        vis_t.push_back(make_bf16_tensor(vp + ".attn.proj.weight", {VH, VH}, gen_vec(VH * VH, -0.15f, 0.15f), &R.pw));
        vis_t.push_back(make_bf16_tensor(vp + ".attn.proj.bias",   {VH},     gen_vec(VH, -0.05f, 0.05f), &R.pb));

        if (var == VIT_QWEN25_SWIGLU_RMS) {
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.gate_proj.weight", {VI, VH}, gen_vec(VI * VH, -0.15f, 0.15f), &R.fc1w));
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.up_proj.weight",   {VI, VH}, gen_vec(VI * VH, -0.15f, 0.15f), &R.upw));
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.down_proj.weight", {VH, VI}, gen_vec(VH * VI, -0.15f, 0.15f), &R.fc2w));
        } else if (var == VIT_QWEN3_LINFC_LN) {
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.linear_fc1.weight", {VI, VH}, gen_vec(VI * VH, -0.15f, 0.15f), &R.fc1w));
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.linear_fc1.bias",   {VI},     gen_vec(VI, -0.05f, 0.05f), &R.fc1b));
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.linear_fc2.weight", {VH, VI}, gen_vec(VH * VI, -0.15f, 0.15f), &R.fc2w));
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.linear_fc2.bias",   {VH},     gen_vec(VH, -0.05f, 0.05f), &R.fc2b));
        } else {
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.fc1.weight", {VI, VH}, gen_vec(VI * VH, -0.15f, 0.15f), &R.fc1w));
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.fc1.bias",   {VI},     gen_vec(VI, -0.05f, 0.05f), &R.fc1b));
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.fc2.weight", {VH, VI}, gen_vec(VH * VI, -0.15f, 0.15f), &R.fc2w));
            vis_t.push_back(make_bf16_tensor(vp + ".mlp.fc2.bias",   {VH},     gen_vec(VH, -0.05f, 0.05f), &R.fc2b));
        }
    }

    if (left_out_shard) {
        /* Index ONLY model.safetensors, leaving visual.safetensors unindexed to verify find_left_out_files("visual.")! */
        write_safetensors(dir + "/model.safetensors", llm_t);
        write_safetensors(dir + "/visual.safetensors", vis_t);
        std::ostringstream idx;
        idx << "{\"weight_map\":{";
        for (size_t i = 0u; i < llm_t.size(); ++i) {
            if (i > 0u) idx << ",";
            idx << "\"" << llm_t[i].name << "\":\"model.safetensors\"";
        }
        idx << "}}";
        write_text(dir + "/model.safetensors.index.json", idx.str());
    } else {
        llm_t.insert(llm_t.end(), vis_t.begin(), vis_t.end());
        write_safetensors(dir + "/model.safetensors", llm_t);
    }

    be_engine_opts_t opts{};
    opts.struct_size    = sizeof(opts);
    opts.abi_version    = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path     = dir.c_str();
    opts.kv_mode        = BE_KV_BF16;
    opts.max_seq_len    = 256u;
    opts.max_batch_size = 1u;
    opts.use_cuda_graph = 0u;
    opts.use_direct_io  = 0u;
    opts.tp_world_size  = 1u;
    opts.load_vision    = 1u;

    be_engine_t* eng = nullptr;
    be_engine_info_t info{};
    const int32_t rc = be_engine_load(&opts, &eng, &info);
    W19B_CHECK(rc == BE_OK && eng != nullptr, "ViT variant %s failed to load (rc=%d)", tag, rc);
    W19B_CHECK(info.has_vision == VL, "ViT %s expected has_vision=%u, got %u", tag, VL, info.has_vision);

    const uint32_t patch_counts[2] = { 7u, 33u };
    for (uint32_t np : patch_counts) {
        std::vector<float> patches = gen_vec(static_cast<size_t>(np) * VH, -0.8f, 0.8f);
        std::vector<float> got(static_cast<size_t>(np) * VH, 0.0f);
        uint32_t out_dim = 0u;
        double ms = 0.0;
        /* Exact FP32/BF16 parity check (always for np<=16, plus exact_prefill_parity=1 for np>16) */
        be_engine_set_exact_prefill_parity(eng, 1u);
        W19B_CHECK(be_engine_vision_forward(eng, patches.data(), np, got.data(), &out_dim, &ms) == BE_OK,
                   "vision_forward exact failed for %s np=%u", tag, np);
        W19B_CHECK(out_dim == VH, "vision_forward out_dim=%u != %u", out_dim, VH);

        /* Exact FP64 CPU reference */
        std::vector<double> x(patches.size());
        for (size_t i = 0u; i < patches.size(); ++i) x[i] = static_cast<double>(patches[i]);
        std::vector<double> xn, q, k, v, attn, o, g, u, act, dn;
        const double inv_sd = 1.0 / std::sqrt(static_cast<double>(VHD));
        for (uint32_t vl = 0u; vl < VL; ++vl) {
            const auto& R = rv[vl];
            if (R.is_rms) cpu_rmsnorm_fp64(x, R.n1w, xn, np, VH, kVisEps);
            else          cpu_layernorm_fp64(x, R.n1w, R.n1b, xn, np, VH, kVisEps);
            cpu_linear_fp64(xn, R.qw, &R.qb, q, np, VH, VH);
            cpu_linear_fp64(xn, R.kw, &R.kb, k, np, VH, VH);
            cpu_linear_fp64(xn, R.vw, &R.vb, v, np, VH, VH);
            attn.assign(static_cast<size_t>(np) * VH, 0.0);
            for (uint32_t m = 0u; m < np; ++m) {
                for (uint32_t h = 0u; h < VNH; ++h) {
                    const double* qp = q.data() + (static_cast<size_t>(m) * VNH + h) * VHD;
                    std::vector<double> sc(np);
                    double mx = -1e300;
                    for (uint32_t t = 0u; t < np; ++t) {
                        const double* kp = k.data() + (static_cast<size_t>(t) * VNH + h) * VHD;
                        double d = 0.0;
                        for (uint32_t j = 0u; j < VHD; ++j) d += qp[j] * kp[j];
                        sc[t] = d * inv_sd;
                        mx = std::max(mx, sc[t]);
                    }
                    double sum = 0.0;
                    for (uint32_t t = 0u; t < np; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                    double* ap = attn.data() + (static_cast<size_t>(m) * VNH + h) * VHD;
                    for (uint32_t t = 0u; t < np; ++t) {
                        const double w = sc[t] / sum;
                        const double* vp = v.data() + (static_cast<size_t>(t) * VNH + h) * VHD;
                        for (uint32_t j = 0u; j < VHD; ++j) ap[j] += w * vp[j];
                    }
                }
            }
            cpu_linear_fp64(attn, R.pw, &R.pb, o, np, VH, VH);
            for (size_t i = 0u; i < x.size(); ++i) x[i] += o[i];

            if (R.is_rms) cpu_rmsnorm_fp64(x, R.n2w, xn, np, VH, kVisEps);
            else          cpu_layernorm_fp64(x, R.n2w, R.n2b, xn, np, VH, kVisEps);
            if (R.is_swiglu) {
                cpu_linear_fp64(xn, R.fc1w, nullptr, g, np, VI, VH);
                cpu_linear_fp64(xn, R.upw,  nullptr, u, np, VI, VH);
                act.resize(static_cast<size_t>(np) * VI);
                for (size_t i = 0u; i < act.size(); ++i) act[i] = (g[i] / (1.0 + std::exp(-g[i]))) * u[i];
                cpu_linear_fp64(act, R.fc2w, nullptr, dn, np, VH, VI);
            } else {
                cpu_linear_fp64(xn, R.fc1w, &R.fc1b, g, np, VI, VH);
                act.resize(static_cast<size_t>(np) * VI);
                const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
                for (size_t i = 0u; i < act.size(); ++i) act[i] = 0.5 * g[i] * (1.0 + std::erf(g[i] * inv_sqrt2));
                cpu_linear_fp64(act, R.fc2w, &R.fc2b, dn, np, VH, VI);
            }
            for (size_t i = 0u; i < x.size(); ++i) x[i] += dn[i];
        }

        const ErrStats st = compare_f32_fp64(got.data(), x.data(), x.size());
        std::printf("  %-22s np=%2u [exact] (H=%3u I=%3u nh=%u): nan=%u max_abs=%.3e rmse_rel=%.3e cos=%.6f\n",
                    tag, np, VH, VI, VNH, st.nan_cnt, st.max_abs, st.rmse_rel, st.cos_sim);
        W19B_CHECK(st.nan_cnt == 0u, "NaN in ViT %s np=%u", tag, np);
        W19B_CHECK(st.rmse_rel < 5e-4 && st.cos_sim > 0.99999,
                   "ViT %s exact np=%u mismatch: rmse_rel=%.4e cos=%.6f", tag, np, st.rmse_rel, st.cos_sim);

        if (np > 16u) {
            be_engine_set_exact_prefill_parity(eng, 0u);
            std::vector<float> got_fp8(static_cast<size_t>(np) * VH, 0.0f);
            W19B_CHECK(be_engine_vision_forward(eng, patches.data(), np, got_fp8.data(), &out_dim, &ms) == BE_OK,
                       "vision_forward fp8 failed for %s np=%u", tag, np);
            const ErrStats st_fp8 = compare_f32_fp64(got_fp8.data(), x.data(), x.size());
            std::printf("  %-22s np=%2u [fp8tc] (H=%3u I=%3u nh=%u): nan=%u max_abs=%.3e rmse_rel=%.3e cos=%.6f\n",
                        tag, np, VH, VI, VNH, st_fp8.nan_cnt, st_fp8.max_abs, st_fp8.rmse_rel, st_fp8.cos_sim);
            W19B_CHECK(st_fp8.nan_cnt == 0u && st_fp8.cos_sim > 0.990,
                       "ViT %s fp8tc np=%u mismatch: rmse_rel=%.4e cos=%.6f", tag, np, st_fp8.rmse_rel, st_fp8.cos_sim);
        }
    }
    be_engine_free(eng);
}

static void test_suite2_universal_vit(const std::string& root) {
    std::printf("\n=== Suite 2: Universal ViT Loader (`visual.blocks.*` / `model.visual.blocks.*`) ===\n");
    run_vit_variant_test(root, "vit_qwen25_rms_swiglu", VIT_QWEN25_SWIGLU_RMS,
                         "visual.blocks.", /*left_out_shard=*/true, 128u, 256u, 4u, 2u);
    run_vit_variant_test(root, "vit_qwen3_ln_linfc",    VIT_QWEN3_LINFC_LN,
                         "model.visual.blocks.", /*left_out_shard=*/false, 96u, 192u, 3u, 2u);
    run_vit_variant_test(root, "vit_sep_qkv_fc_ln",     VIT_SEP_QKV_FC_LN,
                         "visual.blocks.", /*left_out_shard=*/false, 64u, 128u, 1u, 2u);
    std::printf("  [PASS] Suite 2 Universal Vision Tower (All 3 Variants + Left-Out Shard)\n");
}

/* ============================================================================
 * Suite 3: Kimi-K3.1 Q8 & Q6 Prefill Tiled Dequant-BF16 + cuBLASLt GEMM + Bench
 * ============================================================================ */

struct LtGemmRunner {
    cublasLtHandle_t handle = nullptr;
    void*            d_ws   = nullptr;
    static constexpr size_t kWsBytes = 4ULL << 20;

    LtGemmRunner() {
        W19B_CHECK(cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
        W19B_CUDA(cudaMalloc(&d_ws, kWsBytes));
    }
    ~LtGemmRunner() {
        if (d_ws) cudaFree(d_ws);
        if (handle) cublasLtDestroy(handle);
    }

    bool matmul_bf16_tile(const __nv_bfloat16* d_w, const __nv_bfloat16* d_x,
                          float* d_y, uint32_t M, uint32_t N_full,
                          uint32_t n0, uint32_t nc, uint32_t K, cudaStream_t stream) {
        cublasLtMatmulDesc_t opDesc = nullptr;
        cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
        cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
        cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
        cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, nc, K);
        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M,  K);
        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F,  nc, M, N_full);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_cap = kWsBytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap));
        cublasLtMatmulHeuristicResult_t hr{};
        int ret_cnt = 0;
        const bool ok_h = (cublasLtMatmulAlgoGetHeuristic(handle, opDesc, aDesc, bDesc, cDesc, cDesc,
                                                         pref, 1, &hr, &ret_cnt) == CUBLAS_STATUS_SUCCESS && ret_cnt > 0);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = ok_h
            ? cublasLtMatmul(handle, opDesc, &alpha, d_w, aDesc, d_x, bDesc, &beta,
                             d_y + n0, cDesc, d_y + n0, cDesc, &hr.algo, d_ws, kWsBytes, stream)
            : CUBLAS_STATUS_NOT_SUPPORTED;
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(aDesc);
        cublasLtMatrixLayoutDestroy(bDesc);
        cublasLtMatrixLayoutDestroy(cDesc);
        cublasLtMatmulDescDestroy(opDesc);
        return (st == CUBLAS_STATUS_SUCCESS);
    }
};

static uint32_t choose_l2_n_tile(uint32_t N, uint32_t K, size_t w_cap_elems) {
    uint32_t max_rows = static_cast<uint32_t>(w_cap_elems / K);
    if (max_rows >= 16u) max_rows &= ~15u;
    if (N <= max_rows && static_cast<size_t>(N) * K <= (10ULL << 20)) return N;
    uint32_t l2_rows = static_cast<uint32_t>((8ULL << 20) / K);
    if (l2_rows >= 64u) l2_rows &= ~63u;
    else if (l2_rows >= 16u) l2_rows &= ~15u;
    l2_rows = std::clamp<uint32_t>(l2_rows, 16u, 2048u);
    return std::min(l2_rows, max_rows);
}

static void run_q8_tc_prefill(LtGemmRunner& lt,
                              const int8_t* d_w, const __half* d_s,
                              const float* d_x, float* d_y,
                              __nv_bfloat16* d_bf16_x, __nv_bfloat16* d_bf16_w, size_t w_cap_elems,
                              uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    k_k31_f32_to_bf16_rows<<<M, 256, 0, stream>>>(d_x, d_bf16_x, M, M, K);
    const uint32_t n_tile = choose_l2_n_tile(N, K, w_cap_elems);
    for (uint32_t n0 = 0u; n0 < N; n0 += n_tile) {
        const uint32_t nc = std::min(n_tile, N - n0);
        k_k31_q8_dequant_bf16<<<k31_q8_dequant_grid(nc, K), 256, 0, stream>>>(
            d_w, d_s, d_bf16_w, n0, nc, K, 0u);
        const bool ok = lt.matmul_bf16_tile(d_bf16_w, d_bf16_x, d_y, M, N, n0, nc, K, stream);
        W19B_CHECK(ok, "Q8 cuBLASLt matmul failed for M=%u N=%u n0=%u nc=%u K=%u", M, N, n0, nc, K);
    }
}

static void run_q6_tc_prefill(LtGemmRunner& lt,
                              const uint8_t* d_p, const __half* d_s, const __half* d_b,
                              const float* d_x, float* d_y,
                              __nv_bfloat16* d_bf16_x, __nv_bfloat16* d_bf16_w, size_t w_cap_elems,
                              uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    k_k31_f32_to_bf16_rows<<<M, 256, 0, stream>>>(d_x, d_bf16_x, M, M, K);
    const uint32_t n_tile = choose_l2_n_tile(N, K, w_cap_elems);
    for (uint32_t n0 = 0u; n0 < N; n0 += n_tile) {
        const uint32_t nc = std::min(n_tile, N - n0);
        k_k31_q6_dequant_bf16<<<k31_q6_dequant_grid(nc, K), 128, 0, stream>>>(
            d_p, d_s, d_b, d_bf16_w, n0, nc, K, 0u);
        const bool ok = lt.matmul_bf16_tile(d_bf16_w, d_bf16_x, d_y, M, N, n0, nc, K, stream);
        W19B_CHECK(ok, "Q6 cuBLASLt matmul failed for M=%u N=%u n0=%u nc=%u K=%u", M, N, n0, nc, K);
    }
}

template <typename Fn>
static double bench_median_ms(cudaStream_t stream, int warmup, int probes, Fn fn) {
    for (int i = 0; i < warmup; ++i) fn();
    W19B_CUDA(cudaStreamSynchronize(stream));
    std::vector<double> times(probes);
    cudaEvent_t ev0{}, ev1{};
    W19B_CUDA(cudaEventCreate(&ev0));
    W19B_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < probes; ++i) {
        W19B_CUDA(cudaEventRecord(ev0, stream));
        fn();
        W19B_CUDA(cudaEventRecord(ev1, stream));
        W19B_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        W19B_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        times[i] = static_cast<double>(ms);
    }
    W19B_CUDA(cudaEventDestroy(ev0));
    W19B_CUDA(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[probes / 2];
}

static void verify_kimi_shape(LtGemmRunner& lt, cudaStream_t stream, const char* label,
                              uint32_t N, uint32_t K, bool run_bench) {
    std::printf("\n  --- Kimi-K3.1 Q8 & Q6 Parity%s: %s (N=%u, K=%u) ---\n",
                run_bench ? " + GB10 Bench" : "", label, N, K);
    constexpr uint32_t kMaxM = 2048u;
    Rng rng(0x19B30000ULL ^ (static_cast<uint64_t>(N) << 16u) ^ K);

    /* Generate Q8 weights */
    std::vector<int8_t>   hq8_w(static_cast<size_t>(N) * K);
    std::vector<uint16_t> hq8_s(N);
    for (uint32_t r = 0u; r < N; ++r) {
        hq8_s[r] = f32_to_fp16(rng.f32(0.004f, 0.025f));
        for (uint32_t c = 0u; c < K; ++c) {
            hq8_w[static_cast<size_t>(r) * K + c] = static_cast<int8_t>(static_cast<int32_t>(rng.u32() % 255u) - 127);
        }
    }

    /* Generate Q6 packed weights (group-64, 3 bytes per 4 weights) */
    W19B_CHECK((K & 63u) == 0u, "Q6 requires K %% 64 == 0");
    const uint32_t n_grp     = K >> 6u;
    const uint32_t row_bytes = (K * 3u) >> 2u;
    std::vector<uint8_t>  hq6_p(static_cast<size_t>(N) * row_bytes, 0u);
    std::vector<uint16_t> hq6_s(static_cast<size_t>(N) * n_grp);
    std::vector<uint16_t> hq6_b(static_cast<size_t>(N) * n_grp);
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const float sc = rng.f32(0.005f, 0.03f);
            hq6_s[static_cast<size_t>(r) * n_grp + g] = f32_to_fp16(sc);
            hq6_b[static_cast<size_t>(r) * n_grp + g] = f32_to_fp16(-31.5f * sc + rng.f32(-0.02f, 0.02f));
        }
        uint8_t* pr = hq6_p.data() + static_cast<size_t>(r) * row_bytes;
        for (uint32_t q = 0u; q < (K >> 2u); ++q) {
            const uint32_t q0 = rng.u32() & 0x3Fu;
            const uint32_t q1 = rng.u32() & 0x3Fu;
            const uint32_t q2 = rng.u32() & 0x3Fu;
            const uint32_t q3 = rng.u32() & 0x3Fu;
            pr[q * 3u + 0u] = static_cast<uint8_t>(q0 | ((q1 & 0x03u) << 6u));
            pr[q * 3u + 1u] = static_cast<uint8_t>(((q1 >> 2u) & 0x0Fu) | ((q2 & 0x0Fu) << 4u));
            pr[q * 3u + 2u] = static_cast<uint8_t>(((q2 >> 4u) & 0x03u) | (q3 << 2u));
        }
    }

    /* Generate input X [kMaxM, K] */
    std::vector<float> hx(static_cast<size_t>(kMaxM) * K);
    for (size_t i = 0u; i < hx.size(); ++i) hx[i] = rng.f32(-1.0f, 1.0f);

    /* Allocate GPU buffers */
    int8_t* d_q8_w = nullptr;
    __half *d_q8_s = nullptr, *d_q6_s = nullptr, *d_q6_b = nullptr;
    uint8_t* d_q6_p = nullptr;
    float *d_x = nullptr, *d_y_gemv = nullptr, *d_y_tc = nullptr;
    __nv_bfloat16 *d_bf16_x = nullptr, *d_bf16_w = nullptr;
    const size_t w_cap_elems = std::min<size_t>(static_cast<size_t>(N) * K, 16ULL << 20);

    W19B_CUDA(cudaMalloc(&d_q8_w, hq8_w.size()));
    W19B_CUDA(cudaMalloc(&d_q8_s, hq8_s.size() * 2u));
    W19B_CUDA(cudaMalloc(&d_q6_p, hq6_p.size()));
    W19B_CUDA(cudaMalloc(&d_q6_s, hq6_s.size() * 2u));
    W19B_CUDA(cudaMalloc(&d_q6_b, hq6_b.size() * 2u));
    W19B_CUDA(cudaMalloc(&d_x, hx.size() * 4u));
    W19B_CUDA(cudaMalloc(&d_y_gemv, static_cast<size_t>(kMaxM) * N * 4u));
    W19B_CUDA(cudaMalloc(&d_y_tc,   static_cast<size_t>(kMaxM) * N * 4u));
    W19B_CUDA(cudaMalloc(&d_bf16_x, static_cast<size_t>(kMaxM) * K * 2u));
    W19B_CUDA(cudaMalloc(&d_bf16_w, w_cap_elems * 2u));

    W19B_CUDA(cudaMemcpy(d_q8_w, hq8_w.data(), hq8_w.size(), cudaMemcpyHostToDevice));
    W19B_CUDA(cudaMemcpy(d_q8_s, hq8_s.data(), hq8_s.size() * 2u, cudaMemcpyHostToDevice));
    W19B_CUDA(cudaMemcpy(d_q6_p, hq6_p.data(), hq6_p.size(), cudaMemcpyHostToDevice));
    W19B_CUDA(cudaMemcpy(d_q6_s, hq6_s.data(), hq6_s.size() * 2u, cudaMemcpyHostToDevice));
    W19B_CUDA(cudaMemcpy(d_q6_b, hq6_b.data(), hq6_b.size() * 2u, cudaMemcpyHostToDevice));
    W19B_CUDA(cudaMemcpy(d_x,    hx.data(),    hx.size() * 4u, cudaMemcpyHostToDevice));

    /* CPU FP64 exact reference for rows {0, 3, 6, 15, 136, 511, 2047} */
    auto ref_q8_row = [&](uint32_t m, std::vector<double>& out) {
        out.resize(N);
        const float* xr = hx.data() + static_cast<size_t>(m) * K;
        for (uint32_t r = 0u; r < N; ++r) {
            const double sc = static_cast<double>(fp16_to_f32(hq8_s[r]));
            const int8_t* wr = hq8_w.data() + static_cast<size_t>(r) * K;
            double acc = 0.0;
            for (uint32_t c = 0u; c < K; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(xr[c]);
            out[r] = acc * sc;
        }
    };
    auto ref_q6_row = [&](uint32_t m, std::vector<double>& out) {
        out.resize(N);
        const float* xr = hx.data() + static_cast<size_t>(m) * K;
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* pr = hq6_p.data() + static_cast<size_t>(r) * row_bytes;
            const uint16_t* sr = hq6_s.data() + static_cast<size_t>(r) * n_grp;
            const uint16_t* br = hq6_b.data() + static_cast<size_t>(r) * n_grp;
            double acc = 0.0;
            for (uint32_t q = 0u; q < (K >> 2u); ++q) {
                const uint32_t g = q >> 4u;
                const double sc = static_cast<double>(fp16_to_f32(sr[g]));
                const double bi = static_cast<double>(fp16_to_f32(br[g]));
                const uint32_t b0 = pr[q * 3u + 0u];
                const uint32_t b1 = pr[q * 3u + 1u];
                const uint32_t b2 = pr[q * 3u + 2u];
                const double q0 = static_cast<double>(b0 & 0x3Fu);
                const double q1 = static_cast<double>(((b0 >> 6u) & 0x03u) | ((b1 & 0x0Fu) << 2u));
                const double q2 = static_cast<double>(((b1 >> 4u) & 0x0Fu) | ((b2 & 0x03u) << 4u));
                const double q3 = static_cast<double>((b2 >> 2u) & 0x3Fu);
                acc += (q0 * sc + bi) * static_cast<double>(xr[q * 4u + 0u]);
                acc += (q1 * sc + bi) * static_cast<double>(xr[q * 4u + 1u]);
                acc += (q2 * sc + bi) * static_cast<double>(xr[q * 4u + 2u]);
                acc += (q3 * sc + bi) * static_cast<double>(xr[q * 4u + 3u]);
            }
            out[r] = acc;
        }
    };

    /* 1. Law-7 0-ULP Check (M=1 vs M=7) + FP64 Parity for Q8 & Q6 GEMV */
    {
        std::vector<float> y1(N), y7(7u * N);
        std::vector<double> r0;
        /* Q8 */
        k_k31_q8_gemv<<<dim3((N + 3u) / 4u, 1u), 128, 0, stream>>>(d_q8_w, d_q8_s, d_x, d_y_gemv, 1u, N, K);
        W19B_CUDA(cudaMemcpyAsync(y1.data(), d_y_gemv, N * 4u, cudaMemcpyDeviceToHost, stream));
        k_k31_q8_gemv<<<dim3((N + 3u) / 4u, 7u), 128, 0, stream>>>(d_q8_w, d_q8_s, d_x, d_y_gemv, 7u, N, K);
        W19B_CUDA(cudaMemcpyAsync(y7.data(), d_y_gemv, 7u * N * 4u, cudaMemcpyDeviceToHost, stream));
        W19B_CUDA(cudaStreamSynchronize(stream));
        uint32_t ulp_diff = 0u;
        for (uint32_t r = 0u; r < N; ++r) if (f32_bits(y1[r]) != f32_bits(y7[r])) ++ulp_diff;
        ref_q8_row(0u, r0);
        const ErrStats st8 = compare_f32_fp64(y1.data(), r0.data(), N);
        std::printf("  Q8 GEMV M=1 vs FP64: nan=%u rmse_rel=%.3e max_abs=%.3e | Law-7 M=1==M=7 diff=%u\n",
                    st8.nan_cnt, st8.rmse_rel, st8.max_abs, ulp_diff);
        W19B_CHECK(st8.nan_cnt == 0u && st8.rmse_rel < 1e-5 && ulp_diff == 0u, "Q8 GEMV parity/Law-7 failed");

        /* Q6 */
        k_k31_q6_gemv<<<dim3((N + 3u) / 4u, 1u), 128, 0, stream>>>(d_q6_p, d_q6_s, d_q6_b, d_x, d_y_gemv, 1u, N, K);
        W19B_CUDA(cudaMemcpyAsync(y1.data(), d_y_gemv, N * 4u, cudaMemcpyDeviceToHost, stream));
        k_k31_q6_gemv<<<dim3((N + 3u) / 4u, 7u), 128, 0, stream>>>(d_q6_p, d_q6_s, d_q6_b, d_x, d_y_gemv, 7u, N, K);
        W19B_CUDA(cudaMemcpyAsync(y7.data(), d_y_gemv, 7u * N * 4u, cudaMemcpyDeviceToHost, stream));
        W19B_CUDA(cudaStreamSynchronize(stream));
        ulp_diff = 0u;
        for (uint32_t r = 0u; r < N; ++r) if (f32_bits(y1[r]) != f32_bits(y7[r])) ++ulp_diff;
        ref_q6_row(0u, r0);
        const ErrStats st6 = compare_f32_fp64(y1.data(), r0.data(), N);
        std::printf("  Q6 GEMV M=1 vs FP64: nan=%u rmse_rel=%.3e max_abs=%.3e | Law-7 M=1==M=7 diff=%u\n",
                    st6.nan_cnt, st6.rmse_rel, st6.max_abs, ulp_diff);
        W19B_CHECK(st6.nan_cnt == 0u && st6.rmse_rel < 1e-5 && ulp_diff == 0u, "Q6 GEMV parity/Law-7 failed");
    }

    /* 2. Prefill M in {16, 137, 512, 2048}: Tiled Dequant-BF16 + cuBLASLt TC vs GEMV & FP64 */
    const uint32_t ms[4] = { 16u, 137u, 512u, 2048u };
    for (uint32_t M : ms) {
        std::vector<float> yg(static_cast<size_t>(M) * N), yt(static_cast<size_t>(M) * N);
        std::vector<double> r_last;

        /* Q8 */
        k_k31_q8_gemv<<<dim3((N + 3u) / 4u, M), 128, 0, stream>>>(d_q8_w, d_q8_s, d_x, d_y_gemv, M, N, K);
        run_q8_tc_prefill(lt, d_q8_w, d_q8_s, d_x, d_y_tc, d_bf16_x, d_bf16_w, w_cap_elems, M, N, K, stream);
        W19B_CUDA(cudaMemcpyAsync(yg.data(), d_y_gemv, yg.size() * 4u, cudaMemcpyDeviceToHost, stream));
        W19B_CUDA(cudaMemcpyAsync(yt.data(), d_y_tc,   yt.size() * 4u, cudaMemcpyDeviceToHost, stream));
        W19B_CUDA(cudaStreamSynchronize(stream));
        std::vector<double> yg_d(yg.begin(), yg.end());
        const ErrStats st8_vs_g = compare_f32_fp64(yt.data(), yg_d.data(), yt.size());
        ref_q8_row(M - 1u, r_last);
        const ErrStats st8_vs_f = compare_f32_fp64(yt.data() + static_cast<size_t>(M - 1u) * N, r_last.data(), N);
        std::printf("  Q8 TC M=%4u: vs_GEMV rmse=%.3e cos=%.6f | last_row vs_FP64 rmse=%.3e nan=%u\n",
                    M, st8_vs_g.rmse_rel, st8_vs_g.cos_sim, st8_vs_f.rmse_rel, st8_vs_g.nan_cnt);
        W19B_CHECK(st8_vs_g.nan_cnt == 0u && st8_vs_g.rmse_rel < 5e-3 && st8_vs_f.rmse_rel < 5e-3,
                   "Q8 TC parity failed M=%u", M);

        /* Q6 */
        k_k31_q6_gemv<<<dim3((N + 3u) / 4u, M), 128, 0, stream>>>(d_q6_p, d_q6_s, d_q6_b, d_x, d_y_gemv, M, N, K);
        run_q6_tc_prefill(lt, d_q6_p, d_q6_s, d_q6_b, d_x, d_y_tc, d_bf16_x, d_bf16_w, w_cap_elems, M, N, K, stream);
        W19B_CUDA(cudaMemcpyAsync(yg.data(), d_y_gemv, yg.size() * 4u, cudaMemcpyDeviceToHost, stream));
        W19B_CUDA(cudaMemcpyAsync(yt.data(), d_y_tc,   yt.size() * 4u, cudaMemcpyDeviceToHost, stream));
        W19B_CUDA(cudaStreamSynchronize(stream));
        yg_d.assign(yg.begin(), yg.end());
        const ErrStats st6_vs_g = compare_f32_fp64(yt.data(), yg_d.data(), yt.size());
        ref_q6_row(M - 1u, r_last);
        const ErrStats st6_vs_f = compare_f32_fp64(yt.data() + static_cast<size_t>(M - 1u) * N, r_last.data(), N);
        std::printf("  Q6 TC M=%4u: vs_GEMV rmse=%.3e cos=%.6f | last_row vs_FP64 rmse=%.3e nan=%u\n",
                    M, st6_vs_g.rmse_rel, st6_vs_g.cos_sim, st6_vs_f.rmse_rel, st6_vs_g.nan_cnt);
        W19B_CHECK(st6_vs_g.nan_cnt == 0u && st6_vs_g.rmse_rel < 5e-3 && st6_vs_f.rmse_rel < 5e-3,
                   "Q6 TC parity failed M=%u", M);
    }

    /* 3. GB10 Before/After Benchmark (median of 5 probes after 3 warmups) */
    if (run_bench) {
        const double q8_bytes = static_cast<double>(N) * K + static_cast<double>(N) * 2.0 + static_cast<double>(K + N) * 4.0;
        const double q6_bytes = static_cast<double>(N) * row_bytes + static_cast<double>(N) * n_grp * 4.0 + static_cast<double>(K + N) * 4.0;
        const double q8_m1_ms = bench_median_ms(stream, 3, 7, [&]() {
            k_k31_q8_gemv<<<dim3((N + 3u) / 4u, 1u), 128, 0, stream>>>(d_q8_w, d_q8_s, d_x, d_y_gemv, 1u, N, K);
        });
        const double q6_m1_ms = bench_median_ms(stream, 3, 7, [&]() {
            k_k31_q6_gemv<<<dim3((N + 3u) / 4u, 1u), 128, 0, stream>>>(d_q6_p, d_q6_s, d_q6_b, d_x, d_y_gemv, 1u, N, K);
        });
        std::printf("  [BENCH M=1 Decode] Q8: %.3f ms (%.1f GB/s) | Q6 LDG128NA: %.3f ms (%.1f GB/s)\n",
                    q8_m1_ms, (q8_bytes / 1e9) / (q8_m1_ms * 1e-3),
                    q6_m1_ms, (q6_bytes / 1e9) / (q6_m1_ms * 1e-3));

        for (uint32_t M : { 16u, 137u, 512u, 2048u }) {
            const double flops = 2.0 * static_cast<double>(M) * N * K;
            const double q8_base_ms = bench_median_ms(stream, 3, 5, [&]() {
                k_k31_q8_gemv<<<dim3((N + 3u) / 4u, M), 128, 0, stream>>>(d_q8_w, d_q8_s, d_x, d_y_gemv, M, N, K);
            });
            const double q8_tc_ms = bench_median_ms(stream, 3, 5, [&]() {
                run_q8_tc_prefill(lt, d_q8_w, d_q8_s, d_x, d_y_tc, d_bf16_x, d_bf16_w, w_cap_elems, M, N, K, stream);
            });
            const double q6_base_ms = bench_median_ms(stream, 3, 5, [&]() {
                k_k31_q6_gemv<<<dim3((N + 3u) / 4u, M), 128, 0, stream>>>(d_q6_p, d_q6_s, d_q6_b, d_x, d_y_gemv, M, N, K);
            });
            const double q6_tc_ms = bench_median_ms(stream, 3, 5, [&]() {
                run_q6_tc_prefill(lt, d_q6_p, d_q6_s, d_q6_b, d_x, d_y_tc, d_bf16_x, d_bf16_w, w_cap_elems, M, N, K, stream);
            });
            std::printf("  [BENCH M=%4u] Q8 GEMV=%.3f ms -> TC=%.3f ms (%.2fx, %.2f TF/s) | "
                        "Q6 GEMV=%.3f ms -> TC=%.3f ms (%.2fx, %.2f TF/s)\n",
                        M, q8_base_ms, q8_tc_ms, q8_base_ms / q8_tc_ms, (flops / 1e12) / (q8_tc_ms * 1e-3),
                        q6_base_ms, q6_tc_ms, q6_base_ms / q6_tc_ms, (flops / 1e12) / (q6_tc_ms * 1e-3));
        }
    }

    cudaFree(d_q8_w); cudaFree(d_q8_s);
    cudaFree(d_q6_p); cudaFree(d_q6_s); cudaFree(d_q6_b);
    cudaFree(d_x); cudaFree(d_y_gemv); cudaFree(d_y_tc);
    cudaFree(d_bf16_x); cudaFree(d_bf16_w);
}

static void test_suite3_kimi31_prefill() {
    std::printf("\n=== Suite 3: Kimi-K3.1 Q8 & Q6 Prefill TC GEMM + LDG128NA GEMV Parity & GB10 Bench ===\n");
    LtGemmRunner lt;
    cudaStream_t stream = nullptr;
    W19B_CUDA(cudaStreamCreate(&stream));

    verify_kimi_shape(lt, stream, "OddUnaligned", 137u,  320u,  false);
    verify_kimi_shape(lt, stream, "KimiLatent",   3584u, 3072u, true);
    verify_kimi_shape(lt, stream, "KimiHidden",   7168u, 7168u, true);

    W19B_CUDA(cudaStreamDestroy(stream));
    std::printf("  [PASS] Suite 3 Kimi-K3.1 Q8 & Q6 Prefill GEMM Parity & Speedup\n");
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    W19B_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave 19B Spark Test Suite on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    const std::string root = "/tmp/be_w19b_test_" + std::to_string(static_cast<long>(getpid()));
    mkdir(root.c_str(), 0755);

    test_suite1_jangh2_rank3(root);
    test_suite2_universal_vit(root);
    test_suite3_kimi31_prefill();

    rm_rf_tmp(root);
    std::printf("\nALL WAVE 19B SUITES PASSED 100%%!\n");
    return 0;
}
