/*
 * spark_diffusion.cu — Native Multi-Quant Omnimodal Diffusion Engine (CUDA / GB10 & Blackwell).
 *
 * Implements clean-room native C++17 / CUDA / cuBLASLt pipelines for:
 *   1. FLUX.2-Klein-4B Image Generation (`txt2img`) & Reference-Conditioned Image Editing (`edit`)
 *      - 27-layer Qwen3 Text Encoder (`[9, 18, 27]` layer taps -> `[L_txt, 7680]`)
 *      - 5 Double-Stream + 20 Single-Stream Parallel MMDiT Blocks (`dim=3072, heads=24, hd=128`)
 *      - 4D Complex RoPE (`axes=(32,32,32,32), theta=2000`, `T=10` reference image conditioning)
 *      - Full `AutoencoderKLFlux2` 2D VAE Encoder (for `edit`) & Decoder (`OHWI`/`OIHW` + 4-bit/BF16 mid-attn)
 *      - Native execution across MFLUX-Q4 (4-bit gs=64), MFLUX-Q8 (8-bit gs=64),
 *        TorchAO FP8 E4M3, TorchAO INT8, and BF16/F32
 *   2. Wan 2.1 T2V 1.3B Multi-Frame Video Generation (`txt2vid`)
 *      - Native 24-layer UMT5-XXL FP8 Text Encoder (`d_model=4096, 64 heads, 32-bucket relative bias`)
 *      - 30-block `WanTransformer3DModel` (`dim=1536, heads=12, hd=128, ffn=8960`, 3D RoPE `(44,42,42)`)
 *      - Full `WanVAE3D` 3D Causal Video VAE (`OITWH` causal 3D convs + frame-0-preserving `upsample3d`)
 *      - Native execution across BF16, FP8 E4M3, Symmetric INT8 (W8A16), and MFLUX-Q4 (4-bit gs=64)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include "be_quant_math.cuh"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

/* ============================================================================
 * 1. Portable Deterministic SplitMix64 + Box-Muller RNG & Host Conversion
 * ============================================================================ */
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed ? seed : 42ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_u01() {
        return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    void fill_randn(float* dst, size_t n) {
        for (size_t i = 0; i < n; i += 2) {
            double u1 = next_u01();
            double u2 = next_u01();
            double r = std::sqrt(-2.0 * std::log(u1));
            double th = 6.28318530717958647692 * u2;
            dst[i] = static_cast<float>(r * std::cos(th));
            if (i + 1 < n) dst[i + 1] = static_cast<float>(r * std::sin(th));
        }
    }
};

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float host_fp16_to_f32(uint16_t h) {
    __half hv;
    std::memcpy(&hv, &h, 2);
    return __half2float(hv);
}

static inline float host_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    float out = 0.0f;
    if (e == 0u) {
        if (m == 0u) {
            std::memcpy(&out, &s, 4);
            return out;
        }
        uint32_t one = s | 0x3F800000u;
        std::memcpy(&out, &one, 4);
        return out * (static_cast<float>(m) * (1.0f / 512.0f));
    }
    if (e == 15u && m == 7u) return 0.0f;
    uint32_t f = s | ((e + 120u) << 23) | (m << 20);
    std::memcpy(&out, &f, 4);
    return out;
}

static inline uint8_t host_f32_to_fp8_e4m3(float v) {
    if (!std::isfinite(v) || v == 0.0f) return 0u;
    uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    float a = std::min(std::fabs(v), 448.0f);
    if (a < (1.0f / 512.0f)) return sign;
    if (a < (1.0f / 64.0f)) {
        int m = static_cast<int>(std::lround(a * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | (1u << 3));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int exp2 = 0;
    float frac = std::frexp(a, &exp2); /* a = frac * 2^exp2, frac in [0.5, 1) */
    int e = exp2 - 1 + 7;
    int m = static_cast<int>(std::lround((frac * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; ++e; }
    if (e <= 0) return sign;
    if (e > 15 || (e == 15 && m >= 7)) return static_cast<uint8_t>(sign | (15u << 3) | 6u);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(m));
}

static float host_elem_to_f32(const uint8_t* raw, const std::string& dt, size_t i) {
    if (dt == "F32") {
        float v = 0.0f;
        std::memcpy(&v, raw + i * 4, 4);
        return v;
    }
    if (dt == "BF16") {
        uint16_t b = 0;
        std::memcpy(&b, raw + i * 2, 2);
        return host_bf16_to_f32(b);
    }
    if (dt == "F16") {
        uint16_t h = 0;
        std::memcpy(&h, raw + i * 2, 2);
        return host_fp16_to_f32(h);
    }
    if (dt == "F8_E4M3") return host_fp8_e4m3_to_f32(raw[i]);
    if (dt == "I8") return static_cast<float>(reinterpret_cast<const int8_t*>(raw)[i]);
    return 0.0f;
}

/* ============================================================================
 * 2. Minimal Safetensors JSON Reader & Multi-Shard File Store
 * ============================================================================ */
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
    const JVal* get(const std::string& k) const {
        if (kind != Obj) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& d = "") const {
        const JVal* v = get(k);
        return (v && v->kind == Str) ? v->str : d;
    }
};

struct JsonParser {
    const char* s;
    size_t len;
    size_t pos = 0;
    void ws() { while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos; }
    bool pstr(std::string& o) {
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        o.clear();
        while (pos < len && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < len) {
                ++pos;
                char c = s[pos++];
                if (c == 'n') o.push_back('\n');
                else if (c == 't') o.push_back('\t');
                else if (c == 'r') o.push_back('\r');
                else o.push_back(c);
            } else {
                o.push_back(s[pos++]);
            }
        }
        if (pos >= len) return false;
        ++pos;
        return true;
    }
    bool pval(JVal& v) {
        ws();
        if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') { v.kind = JVal::Str; return pstr(v.str); }
        if (c == '{') {
            v.kind = JVal::Obj;
            ++pos;
            ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                ws();
                std::string k;
                if (!pstr(k)) return false;
                ws();
                if (pos >= len || s[pos] != ':') return false;
                ++pos;
                JVal ch;
                if (!pval(ch)) return false;
                v.obj[std::move(k)] = std::move(ch);
                ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.kind = JVal::Arr;
            ++pos;
            ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JVal ch;
                if (!pval(ch)) return false;
                v.arr.push_back(std::move(ch));
                ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) { v.kind = JVal::Bool; v.b = true; pos += 4; return true; }
        if (c == 'f' && pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) { v.kind = JVal::Bool; v.b = false; pos += 5; return true; }
        if (c == 'n' && pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0) { v.kind = JVal::Null; pos += 4; return true; }
        char* ep = nullptr;
        v.num = std::strtod(s + pos, &ep);
        if (ep == s + pos) return false;
        v.kind = JVal::Num;
        pos = static_cast<size_t>(ep - s);
        return true;
    }
};

struct TensorEntry {
    std::string file;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off = 0;
    uint64_t len = 0;
};

struct SafetensorStore {
    std::unordered_map<std::string, TensorEntry> map;
    mutable std::unordered_map<std::string, int> fds;

    ~SafetensorStore() {
        for (auto& kv : fds) {
            if (kv.second >= 0) {
#if defined(__linux__)
                (void)posix_fadvise(kv.second, 0, 0, POSIX_FADV_DONTNEED);
#endif
                close(kv.second);
            }
        }
    }

    bool index_file(const std::string& fp) {
        FILE* f = std::fopen(fp.c_str(), "rb");
        if (!f) return false;
        uint64_t hlen = 0;
        if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (128ULL << 20)) { std::fclose(f); return false; }
        std::string htxt(hlen, '\0');
        if (std::fread(htxt.data(), 1, hlen, f) != hlen) { std::fclose(f); return false; }
        std::fclose(f);
        JVal hdr;
        JsonParser jp{ htxt.data(), htxt.size(), 0 };
        if (!jp.pval(hdr) || hdr.kind != JVal::Obj) return false;
        uint64_t base = 8ULL + hlen;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
            TensorEntry te;
            te.file = fp;
            te.dtype = kv.second.get_str("dtype");
            if (const JVal* sh = kv.second.get("shape")) {
                for (const auto& x : sh->arr) te.shape.push_back(static_cast<uint64_t>(std::llround(x.num)));
            }
            if (const JVal* ofs = kv.second.get("data_offsets")) {
                if (ofs->arr.size() == 2) {
                    uint64_t s0 = static_cast<uint64_t>(std::llround(ofs->arr[0].num));
                    uint64_t s1 = static_cast<uint64_t>(std::llround(ofs->arr[1].num));
                    te.off = base + s0;
                    te.len = s1 - s0;
                }
            }
            map[kv.first] = std::move(te);
        }
        return true;
    }

    bool index_path(const std::string& path) {
        struct stat st{};
        if (stat(path.c_str(), &st) != 0) return false;
        if (S_ISREG(st.st_mode)) return index_file(path);
        if (!S_ISDIR(st.st_mode)) return false;
        std::vector<std::string> files;
        DIR* d = opendir(path.c_str());
        if (!d) return false;
        while (struct dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(path + "/" + n);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) return false;
        for (const auto& fp : files) if (!index_file(fp)) return false;
        return true;
    }

    bool has(const std::string& k) const { return map.find(k) != map.end(); }
    const TensorEntry* get(const std::string& k) const {
        auto it = map.find(k);
        return (it == map.end()) ? nullptr : &it->second;
    }

    bool read_raw(const TensorEntry& te, std::vector<uint8_t>& out) const {
        out.resize(te.len);
        if (te.len == 0) return true;
        auto it = fds.find(te.file);
        if (it == fds.end()) {
            int fd = open(te.file.c_str(), O_RDONLY);
            if (fd < 0) return false;
            it = fds.emplace(te.file, fd).first;
        }
        int fd = it->second;
        size_t done = 0;
        while (done < te.len) {
            ssize_t n = pread(fd, out.data() + done, te.len - done, static_cast<off_t>(te.off + done));
            if (n <= 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }
};

/* ============================================================================
 * 3. CUDA Kernels for Multi-Quant Dequant, GEMV/GEMM, Norms, RoPE, SDPA & Conv
 * ============================================================================ */
static __device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

static __device__ __forceinline__ float dev_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    if (e == 0u) return (m == 0u) ? __uint_as_float(s) : (__uint_as_float(s | 0x3F800000u) * (static_cast<float>(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

static __device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float dev_gelu_tanh(float x) {
    float inner = fminf(fmaxf(0.7978845608f * (x + 0.044715f * x * x * x), -15.0f), 15.0f);
    return 0.5f * x * (1.0f + tanhf(inner));
}

enum WeightKind : uint32_t {
    WK_NONE   = 0,
    WK_BF16   = 1, /* uint16_t [N, K] */
    WK_F32    = 2, /* float    [N, K] */
    WK_AFFINE = 3, /* uint32_t [N, wpr], BF16 scales [N, K/gs], BF16 biases [N, K/gs] (4b/8b) */
    WK_FP8    = 4, /* uint8_t  [N, K] + float row_scale [N] */
    WK_INT8   = 5, /* int8_t   [N, K] + float row_scale [N] */
};

static __global__ __launch_bounds__(256, 4) void k_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

static __global__ __launch_bounds__(256, 4) void k_dequant_to_bf16(
    uint32_t kind, const void* __restrict__ w, const void* __restrict__ s, const void* __restrict__ b,
    __nv_bfloat16* __restrict__ dst, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    uint32_t r = static_cast<uint32_t>(idx / K);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(r) * K);
    float v = 0.0f;
    if (kind == WK_BF16) {
        dst[idx] = reinterpret_cast<const __nv_bfloat16*>(w)[idx];
        return;
    } else if (kind == WK_F32) {
        v = reinterpret_cast<const float*>(w)[idx];
    } else if (kind == WK_FP8) {
        float sc = s ? reinterpret_cast<const float*>(s)[r] : 1.0f;
        v = dev_fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w)[idx]) * sc;
    } else if (kind == WK_INT8) {
        float sc = s ? reinterpret_cast<const float*>(s)[r] : 1.0f;
        v = static_cast<float>(reinterpret_cast<const int8_t*>(w)[idx]) * sc;
    } else if (kind == WK_AFFINE) {
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(w) + static_cast<size_t>(r) * wpr;
        uint32_t gpr = K / gs;
        uint32_t g = c / gs;
        uint32_t bit = c * bits;
        uint32_t word = wr[bit >> 5u] >> (bit & 31u);
        uint32_t q = word & ((1u << bits) - 1u);
        float sc = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(s)[static_cast<size_t>(r) * gpr + g]);
        float bi = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(b)[static_cast<size_t>(r) * gpr + g]);
        v = fmaf(static_cast<float>(q), sc, bi);
    }
    dst[idx] = __float2bfloat16_rn(v);
}

/* Warp-reduced multi-row GEMM fallback (M < 4 or unaligned N/K) directly from any WeightKind */
static __global__ __launch_bounds__(256, 4) void k_diff_qgemm_direct(
    uint32_t kind, const void* __restrict__ w, const void* __restrict__ s, const void* __restrict__ b,
    const float* __restrict__ bias, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const float* xm = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    if (kind == WK_BF16) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w) + static_cast<size_t>(row) * K;
        for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(dev_bf16_to_f32(wr[c]), xm[c], acc);
    } else if (kind == WK_F32) {
        const float* wr = reinterpret_cast<const float*>(w) + static_cast<size_t>(row) * K;
        for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(wr[c], xm[c], acc);
    } else if (kind == WK_FP8) {
        const uint8_t* wr = reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(row) * K;
        float sc = s ? reinterpret_cast<const float*>(s)[row] : 1.0f;
        for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(dev_fp8_e4m3_to_f32(wr[c]) * sc, xm[c], acc);
    } else if (kind == WK_INT8) {
        const int8_t* wr = reinterpret_cast<const int8_t*>(w) + static_cast<size_t>(row) * K;
        float sc = s ? reinterpret_cast<const float*>(s)[row] : 1.0f;
        for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(static_cast<float>(wr[c]) * sc, xm[c], acc);
    } else if (kind == WK_AFFINE) {
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(w) + static_cast<size_t>(row) * wpr;
        uint32_t gpr = K / gs;
        const uint16_t* sr = reinterpret_cast<const uint16_t*>(s) + static_cast<size_t>(row) * gpr;
        const uint16_t* br = reinterpret_cast<const uint16_t*>(b) + static_cast<size_t>(row) * gpr;
        uint32_t mask = (1u << bits) - 1u;
        for (uint32_t c = lane; c < K; c += 32u) {
            uint32_t bit = c * bits;
            uint32_t q = (wr[bit >> 5u] >> (bit & 31u)) & mask;
            uint32_t g = c / gs;
            acc = fmaf(fmaf(static_cast<float>(q), dev_bf16_to_f32(sr[g]), dev_bf16_to_f32(br[g])), xm[c], acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = acc + (bias ? bias[row] : 0.0f);
}

static __global__ __launch_bounds__(256, 4) void k_add_bias_rows(
    float* __restrict__ y, const float* __restrict__ bias, uint32_t M, uint32_t N)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (idx < tot) y[idx] += bias[idx % N];
}

static __global__ __launch_bounds__(256, 4) void k_embed_lookup(
    uint32_t kind, const void* __restrict__ w, const void* __restrict__ s, const void* __restrict__ b,
    const int32_t* __restrict__ ids, float* __restrict__ out,
    uint32_t M, uint32_t H, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (c >= H || m >= M) return;
    size_t tok = static_cast<size_t>(ids[m]);
    float v = 0.0f;
    if (kind == WK_BF16) {
        v = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[tok * H + c]);
    } else if (kind == WK_F32) {
        v = reinterpret_cast<const float*>(w)[tok * H + c];
    } else if (kind == WK_AFFINE) {
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(w) + tok * wpr;
        uint32_t gpr = H / gs, g = c / gs, bit = c * bits;
        uint32_t q = (wr[bit >> 5u] >> (bit & 31u)) & ((1u << bits) - 1u);
        float sc = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(s)[tok * gpr + g]);
        float bi = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(b)[tok * gpr + g]);
        v = fmaf(static_cast<float>(q), sc, bi);
    }
    out[static_cast<size_t>(m) * H + c] = v;
}

static __global__ __launch_bounds__(256, 4) void k_rmsnorm_rows(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    uint32_t M, uint32_t H, float eps)
{
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ float sm[8];
    const float* xr = x + static_cast<size_t>(row) * H;
    float* yr = out + static_cast<size_t>(row) * H;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) { float v = xr[i]; ss = fmaf(v, v, ss); }
    uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8u) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (uint32_t i = threadIdx.x; i < H; i += 256u) yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}

static __global__ __launch_bounds__(32, 16) void k_head_rmsnorm(
    float* __restrict__ x, const float* __restrict__ w, uint32_t M, uint32_t nh, uint32_t hd, float eps)
{
    uint32_t h = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    if (h >= nh || m >= M) return;
    float* xp = x + (static_cast<size_t>(m) * nh + h) * hd;
    float ss = 0.0f;
    for (uint32_t d = lane; d < hd; d += 32u) { float v = xp[d]; ss = fmaf(v, v, ss); }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, ss, 0) / static_cast<float>(hd) + eps);
    for (uint32_t d = lane; d < hd; d += 32u) xp[d] *= inv * w[d];
}

/* LayerNorm with optional affine (w, b) OR AdaLN modulation (1 + mod_scale) * ln + mod_shift */
static __global__ __launch_bounds__(256, 4) void k_layernorm_mod(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    const float* __restrict__ mod_scale, const float* __restrict__ mod_shift,
    float* __restrict__ out, uint32_t M, uint32_t H, float eps)
{
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ float sm_sum[8], sm_sq[8];
    const float* xr = x + static_cast<size_t>(row) * H;
    float* yr = out + static_cast<size_t>(row) * H;
    float s1 = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) s1 += xr[i];
    uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    for (int off = 16; off > 0; off >>= 1) s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
    if (lane == 0) sm_sum[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8u) ? sm_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm_sum[0] = v / static_cast<float>(H);
    }
    __syncthreads();
    float mean = sm_sum[0];
    float s2 = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) { float d = xr[i] - mean; s2 = fmaf(d, d, s2); }
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
    if (lane == 0) sm_sq[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8u) ? sm_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm_sq[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv = sm_sq[0];
    for (uint32_t i = threadIdx.x; i < H; i += 256u) {
        float n = (xr[i] - mean) * inv;
        if (w) n = n * w[i] + (b ? b[i] : 0.0f);
        if (mod_scale) n = n * (1.0f + mod_scale[i]) + mod_shift[i];
        yr[i] = n;
    }
}

/* NeoX split-half RoPE for Qwen3 text encoder (with right-padding valid_len clamping!) */
static __global__ __launch_bounds__(64, 8) void k_qwen3_rope(
    float* __restrict__ x, uint32_t M, uint32_t valid_len, uint32_t nh, uint32_t hd, float theta)
{
    uint32_t h = blockIdx.x, m = blockIdx.y;
    if (h >= nh || m >= M) return;
    uint32_t half_d = hd >> 1u;
    uint32_t pos = (m < valid_len) ? m : (valid_len > 0 ? valid_len - 1u : 0u);
    float* xp = x + (static_cast<size_t>(m) * nh + h) * hd;
    for (uint32_t p = threadIdx.x; p < half_d; p += 64u) {
        float ang = static_cast<float>(pos) * powf(theta, -static_cast<float>(2u * p) / static_cast<float>(hd));
        float s = 0.0f, c = 1.0f;
        bloodengine::cuda_math::be_sincosf_zerostack(ang, &s, &c);
        float x0 = xp[p], x1 = xp[p + half_d];
        xp[p] = x0 * c - x1 * s;
        xp[p + half_d] = x0 * s + x1 * c;
    }
}

/* Adjacent-pair (2*p, 2*p+1) precomputed [S, hd/2] cos/sin RoPE for FLUX.2 4D & Wan 3D */
static __global__ __launch_bounds__(64, 8) void k_apply_rope_pairs(
    float* __restrict__ x, const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    uint32_t S, uint32_t nh, uint32_t hd)
{
    uint32_t h = blockIdx.x, s = blockIdx.y;
    if (h >= nh || s >= S) return;
    uint32_t pairs = hd >> 1u;
    float* xp = x + (static_cast<size_t>(s) * nh + h) * hd;
    const float* cp = cos_tab + static_cast<size_t>(s) * pairs;
    const float* sp = sin_tab + static_cast<size_t>(s) * pairs;
    for (uint32_t p = threadIdx.x; p < pairs; p += 64u) {
        float c = cp[p], sn = sp[p];
        float x0 = xp[2u * p], x1 = xp[2u * p + 1u];
        xp[2u * p]     = x0 * c - x1 * sn;
        xp[2u * p + 1u] = x0 * sn + x1 * c;
    }
}

/* Online-softmax Multi-Head / GQA SDPA (supports bidirectional, right-padded causal, cross-attn, and T5 rel-bias!) */
static __global__ __launch_bounds__(32, 8) void k_sdpa_general(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ rel_bias, /* optional [Sq, Sk, qh] */
    float* __restrict__ O, uint32_t Sq, uint32_t Sk, uint32_t valid_k,
    uint32_t qh, uint32_t kvh, uint32_t hd, float scale, uint32_t causal_mode)
{
    uint32_t h = blockIdx.x, q = blockIdx.y, lane = threadIdx.x;
    if (h >= qh || q >= Sq) return;
    uint32_t kh = (h * kvh) / qh;
    const float* qp = Q + (static_cast<size_t>(q) * qh + h) * hd;
    float* op = O + (static_cast<size_t>(q) * qh + h) * hd;

    uint32_t k_lim = Sk;
    if (causal_mode == 1u) {
        uint32_t vmax = (valid_k > 0u) ? (valid_k - 1u) : 0u;
        k_lim = ((q < vmax) ? q : vmax) + 1u;
        if (k_lim > Sk) k_lim = Sk;
    } else if (valid_k > 0u && valid_k < Sk) {
        k_lim = valid_k;
    }

    float qv[16];
    uint32_t n_per = (hd + 31u) >> 5u;
    for (uint32_t j = 0; j < n_per; ++j) {
        uint32_t d = lane + j * 32u;
        qv[j] = (d < hd) ? qp[d] : 0.0f;
    }
    float acc[16];
    for (uint32_t j = 0; j < n_per; ++j) acc[j] = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    for (uint32_t k = 0; k < k_lim; ++k) {
        const float* kp = K + (static_cast<size_t>(k) * kvh + kh) * hd;
        float dot = 0.0f;
        for (uint32_t j = 0; j < n_per; ++j) {
            uint32_t d = lane + j * 32u;
            if (d < hd) dot = fmaf(qv[j], kp[d], dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
        if (rel_bias) score += rel_bias[(static_cast<size_t>(q) * Sk + k) * qh + h];
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        const float* vp = V + (static_cast<size_t>(k) * kvh + kh) * hd;
        for (uint32_t j = 0; j < n_per; ++j) {
            uint32_t d = lane + j * 32u;
            if (d < hd) acc[j] = acc[j] * alpha + p * vp[d];
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint32_t j = 0; j < n_per; ++j) {
        uint32_t d = lane + j * 32u;
        if (d < hd) op[d] = acc[j] * inv_l;
    }
}

/* Single-head self-attention over [S, C] for the VAE middle blocks. One block per query row: CUDA allows
 * 65535 blocks in y, and a 2048x2048 image has S = 65536, so longer inputs take more than one launch. */
static void run_vae_sdpa(const float* d_q, const float* d_k, const float* d_v, float* d_o, uint32_t S, uint32_t C) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    for (uint32_t q = 0; q < S; q += 65535u) {
        const uint32_t n = std::min(S - q, 65535u);
        const size_t off = static_cast<size_t>(q) * C;
        k_sdpa_general<<<dim3(1u, n), 32u>>>(d_q + off, d_k, d_v, nullptr, d_o + off, n, S, S, 1u, 1u, C, scale, 0u);
    }
}

/* Chunked DiT helpers capping gridDim.y <= 65535 for 2048x2048+ image gen/edit and 720p+ 3D video. */
static void run_head_rmsnorm(float* d_x, const float* d_w, uint32_t M, uint32_t nh, uint32_t hd, float eps) {
    const size_t row_el = static_cast<size_t>(nh) * hd;
    for (uint32_t m0 = 0; m0 < M; m0 += 65535u) {
        const uint32_t n = std::min(M - m0, 65535u);
        k_head_rmsnorm<<<dim3(nh, n), 32u>>>(d_x + static_cast<size_t>(m0) * row_el, d_w, n, nh, hd, eps);
    }
}
static void run_rope_pairs(float* d_x, const float* d_cos, const float* d_sin, uint32_t S, uint32_t nh, uint32_t hd) {
    const size_t row_el = static_cast<size_t>(nh) * hd;
    const size_t pairs = hd >> 1u;
    for (uint32_t s0 = 0; s0 < S; s0 += 65535u) {
        const uint32_t n = std::min(S - s0, 65535u);
        k_apply_rope_pairs<<<dim3(nh, n), 64u>>>(
            d_x + static_cast<size_t>(s0) * row_el,
            d_cos + static_cast<size_t>(s0) * pairs,
            d_sin + static_cast<size_t>(s0) * pairs, n, nh, hd);
    }
}
static void run_sdpa_general(
    const float* d_q, const float* d_k, const float* d_v, float* d_o,
    uint32_t Sq, uint32_t Sk, uint32_t valid_k, uint32_t qh, uint32_t kvh, uint32_t hd, float scale, uint32_t causal)
{
    const size_t q_row_el = static_cast<size_t>(qh) * hd;
    for (uint32_t q0 = 0; q0 < Sq; q0 += 65535u) {
        const uint32_t n = std::min(Sq - q0, 65535u);
        k_sdpa_general<<<dim3(qh, n), 32u>>>(
            d_q + static_cast<size_t>(q0) * q_row_el, d_k, d_v, nullptr,
            d_o + static_cast<size_t>(q0) * q_row_el, n, Sk, valid_k, qh, kvh, hd, scale, causal);
    }
}

/* Elementwise ops: SwiGLU, GeGLU, Flux2SwiGLU (split [M, 2*I]), gated residual add, Unary act */
static __global__ __launch_bounds__(256, 4) void k_elem_act_pair(
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out,
    size_t n, uint32_t kind /* 0=silu, 1=gelu_tanh */)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = ((kind == 1u) ? dev_gelu_tanh(g) : dev_silu(g)) * up[i];
    }
}

static __global__ __launch_bounds__(256, 4) void k_flux2_swiglu_split(
    const float* __restrict__ x2, float* __restrict__ out, uint32_t M, uint32_t I)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * I) return;
    uint32_t m = static_cast<uint32_t>(idx / I);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * I);
    const float* row = x2 + static_cast<size_t>(m) * (2u * I);
    out[idx] = dev_silu(row[c]) * row[I + c];
}

static __global__ __launch_bounds__(256, 4) void k_unary_act(
    float* __restrict__ x, size_t n, uint32_t kind /* 0=silu, 1=gelu_tanh */)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (kind == 1u) ? dev_gelu_tanh(x[i]) : dev_silu(x[i]);
}

static __global__ __launch_bounds__(256, 4) void k_residual_gated(
    float* __restrict__ x, const float* __restrict__ delta, const float* __restrict__ gate,
    uint32_t M, uint32_t H)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * H) return;
    uint32_t c = static_cast<uint32_t>(idx % H);
    x[idx] += delta[idx] * (gate ? gate[c] : 1.0f);
}

static __global__ __launch_bounds__(256, 4) void k_slice_cols(
    const float* __restrict__ src, float* __restrict__ dst,
    uint32_t M, uint32_t src_stride, uint32_t col_off, uint32_t dst_cols)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * dst_cols) return;
    uint32_t m = static_cast<uint32_t>(idx / dst_cols);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * dst_cols);
    dst[idx] = src[static_cast<size_t>(m) * src_stride + col_off + c];
}

static __global__ __launch_bounds__(256, 4) void k_concat_cols(
    const float* __restrict__ a, uint32_t ca, const float* __restrict__ b, uint32_t cb,
    float* __restrict__ dst, uint32_t M)
{
    uint32_t tot_c = ca + cb;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * tot_c) return;
    uint32_t m = static_cast<uint32_t>(idx / tot_c);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * tot_c);
    dst[idx] = (c < ca) ? a[static_cast<size_t>(m) * ca + c]
                        : b[static_cast<size_t>(m) * cb + (c - ca)];
}

/* 2D GroupNorm (num_groups=32) on [C, H*W] with optional fused SiLU */
static __global__ __launch_bounds__(256, 4) void k_groupnorm_2d(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, uint32_t C, uint32_t HW, uint32_t groups, float eps, uint32_t apply_silu)
{
    uint32_t g = blockIdx.x;
    if (g >= groups) return;
    __shared__ float sm1[8], sm2[8];
    uint32_t cpg = C / groups;
    size_t off = static_cast<size_t>(g) * cpg * HW;
    size_t cnt = static_cast<size_t>(cpg) * HW;
    float s1 = 0.0f;
    for (size_t i = threadIdx.x; i < cnt; i += 256u) s1 += x[off + i];
    uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    for (int o = 16; o > 0; o >>= 1) s1 += __shfl_down_sync(0xFFFFFFFFu, s1, o);
    if (lane == 0) sm1[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8u) ? sm1[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) sm1[0] = v / static_cast<float>(cnt);
    }
    __syncthreads();
    float mean = sm1[0], s2 = 0.0f;
    for (size_t i = threadIdx.x; i < cnt; i += 256u) { float d = x[off + i] - mean; s2 = fmaf(d, d, s2); }
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_down_sync(0xFFFFFFFFu, s2, o);
    if (lane == 0) sm2[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8u) ? sm2[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) sm2[0] = rsqrtf(v / static_cast<float>(cnt) + eps);
    }
    __syncthreads();
    float inv = sm2[0];
    for (size_t i = threadIdx.x; i < cnt; i += 256u) {
        uint32_t c = g * cpg + static_cast<uint32_t>(i / HW);
        float v = (x[off + i] - mean) * inv * w[c] + b[c];
        y[off + i] = apply_silu ? dev_silu(v) : v;
    }
}

/* WanRMS_norm over channel dim C on [C, S] (where S = T*H*W or H*W) + optional SiLU */
static __global__ __launch_bounds__(256, 4) void k_wan_rmsnorm_cs(
    const float* __restrict__ x, const float* __restrict__ gamma, float* __restrict__ y,
    uint32_t C, size_t S, uint32_t apply_silu)
{
    size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= S) return;
    float ss = 0.0f;
    for (uint32_t c = 0; c < C; ++c) {
        float v = x[static_cast<size_t>(c) * S + s];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(fmaxf(ss, 1e-24f) / static_cast<float>(C));
    for (uint32_t c = 0; c < C; ++c) {
        float v = x[static_cast<size_t>(c) * S + s] * inv * gamma[c];
        y[static_cast<size_t>(c) * S + s] = apply_silu ? dev_silu(v) : v;
    }
}

/* Chunked im2col for 2D Conv (supports pad_l/pad_t/stride for both symmetric pad=1 & Downsample2D pad=(0,1,0,1) stride=2!) */
static __global__ __launch_bounds__(256, 4) void k_im2col_2d_chunk(
    const float* __restrict__ img, float* __restrict__ col,
    uint32_t C_in, uint32_t H, uint32_t W, uint32_t kH, uint32_t kW,
    int32_t pad_t, int32_t pad_l, uint32_t stride, uint32_t out_W,
    uint32_t m_start, uint32_t m_cnt)
{
    uint32_t K = C_in * kH * kW;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(m_cnt) * K) return;
    uint32_t m_loc = static_cast<uint32_t>(idx / K);
    uint32_t k = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * K);
    uint32_t m = m_start + m_loc;
    uint32_t oy = m / out_W, ox = m % out_W;
    uint32_t kw = k % kW, tmp = k / kW;
    uint32_t kh = tmp % kH, ci = tmp / kH;
    int32_t iy = static_cast<int32_t>(oy * stride + kh) - pad_t;
    int32_t ix = static_cast<int32_t>(ox * stride + kw) - pad_l;
    float v = 0.0f;
    if (iy >= 0 && iy < static_cast<int32_t>(H) && ix >= 0 && ix < static_cast<int32_t>(W)) {
        v = img[(static_cast<size_t>(ci) * H + static_cast<uint32_t>(iy)) * W + static_cast<uint32_t>(ix)];
    }
    col[idx] = v;
}

/* Chunked im2col for 3D Causal Conv on [C_in, T, H, W] (causal temporal pad = kT - 1 zeros at t < t_min!) */
static __global__ __launch_bounds__(256, 4) void k_im2col_causal3d_chunk(
    const float* __restrict__ vol, float* __restrict__ col,
    uint32_t C_in, uint32_t T, uint32_t H, uint32_t W,
    uint32_t kT, uint32_t kH, uint32_t kW, int32_t pad_h, int32_t pad_w,
    uint32_t t_min, /* 0 for normal causal conv, 1 for WanResample time_conv on frames[1..T-1] */
    uint32_t m_start, uint32_t m_cnt)
{
    uint32_t K = C_in * kT * kH * kW;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(m_cnt) * K) return;
    uint32_t m_loc = static_cast<uint32_t>(idx / K);
    uint32_t k = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * K);
    uint32_t m = m_start + m_loc;
    uint32_t HW = H * W;
    uint32_t ot = t_min + (m / HW), rem = m % HW;
    uint32_t oy = rem / W, ox = rem % W;

    uint32_t kw = k % kW, t1 = k / kW;
    uint32_t kh = t1 % kH, t2 = t1 / kH;
    uint32_t kt = t2 % kT, ci = t2 / kT;

    int32_t it = static_cast<int32_t>(ot) - static_cast<int32_t>(kT - 1u) + static_cast<int32_t>(kt);
    int32_t iy = static_cast<int32_t>(oy) + static_cast<int32_t>(kh) - pad_h;
    int32_t ix = static_cast<int32_t>(ox) + static_cast<int32_t>(kw) - pad_w;
    float v = 0.0f;
    if (it >= static_cast<int32_t>(t_min) && it < static_cast<int32_t>(T) &&
        iy >= 0 && iy < static_cast<int32_t>(H) && ix >= 0 && ix < static_cast<int32_t>(W)) {
        v = vol[((static_cast<size_t>(ci) * T + static_cast<uint32_t>(it)) * H + static_cast<uint32_t>(iy)) * W + static_cast<uint32_t>(ix)];
    }
    col[idx] = v;
}

/* Scatter GEMM tile [m_cnt, C_out] into [C_out, M_tot] at column offset m_start */
static __global__ __launch_bounds__(256, 4) void k_scatter_mc_to_cm(
    const float* __restrict__ src, float* __restrict__ dst,
    uint32_t C_out, uint32_t M_tot, uint32_t m_start, uint32_t m_cnt)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(m_cnt) * C_out) return;
    uint32_t m_loc = static_cast<uint32_t>(idx / C_out);
    uint32_t co = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * C_out);
    dst[static_cast<size_t>(co) * M_tot + (m_start + m_loc)] = src[idx];
}

static __global__ __launch_bounds__(256, 4) void k_transpose_2d(
    const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(R) * C) return;
    uint32_t r = static_cast<uint32_t>(idx / C), c = static_cast<uint32_t>(idx % C);
    dst[static_cast<size_t>(c) * R + r] = src[idx];
}

static __global__ __launch_bounds__(256, 4) void k_upsample_nearest2x(
    const float* __restrict__ src, float* __restrict__ dst, uint32_t B_C, uint32_t H, uint32_t W)
{
    uint32_t H2 = H * 2u, W2 = W * 2u;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(B_C) * H2 * W2) return;
    uint32_t ox = static_cast<uint32_t>(idx % W2);
    size_t t = idx / W2;
    uint32_t oy = static_cast<uint32_t>(t % H2);
    uint32_t bc = static_cast<uint32_t>(t / H2);
    dst[idx] = src[(static_cast<size_t>(bc) * H + (oy >> 1u)) * W + (ox >> 1u)];
}

/* ============================================================================
 * 4. Unified DiffLinear + cuBLASLt Tensor Core Context
 * ============================================================================ */
struct DiffLinear {
    WeightKind kind = WK_NONE;
    uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0;
    void* d_w = nullptr;
    void* d_s = nullptr;
    void* d_b = nullptr;
    float* d_bias = nullptr;
    size_t bytes = 0;

    void free_gpu() {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        if (d_b) cudaFree(d_b);
        if (d_bias) cudaFree(d_bias);
        d_w = d_s = d_b = nullptr;
        d_bias = nullptr;
        kind = WK_NONE;
    }
};

struct DiffGpuCtx {
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32ULL << 20;
    __nv_bfloat16* d_w_bf16 = nullptr;
    size_t w_bf16_cap = 0;
    __nv_bfloat16* d_x_bf16 = nullptr;
    size_t x_bf16_cap = 0;
    float* d_im2col = nullptr;
    size_t im2col_cap = 0;
    float* d_conv_tile = nullptr;
    size_t conv_tile_cap = 0;

    void init() {
        cublasLtCreate(&lt);
        cudaMalloc(&lt_ws, lt_ws_bytes);
    }
    ~DiffGpuCtx() {
        if (d_w_bf16) cudaFree(d_w_bf16);
        if (d_x_bf16) cudaFree(d_x_bf16);
        if (d_im2col) cudaFree(d_im2col);
        if (d_conv_tile) cudaFree(d_conv_tile);
        if (lt_ws) cudaFree(lt_ws);
        if (lt) cublasLtDestroy(lt);
    }
    void ensure_w(size_t elems) {
        if (elems > w_bf16_cap) {
            if (d_w_bf16) cudaFree(d_w_bf16);
            w_bf16_cap = std::max(elems, static_cast<size_t>(27648ULL * 3072ULL));
            cudaMalloc(&d_w_bf16, w_bf16_cap * sizeof(__nv_bfloat16));
        }
    }
    void ensure_x(size_t elems) {
        if (elems > x_bf16_cap) {
            if (d_x_bf16) cudaFree(d_x_bf16);
            x_bf16_cap = std::max(elems, static_cast<size_t>(4096ULL * 12288ULL));
            cudaMalloc(&d_x_bf16, x_bf16_cap * sizeof(__nv_bfloat16));
        }
    }
    void ensure_im2col(size_t elems) {
        if (elems > im2col_cap) {
            if (d_im2col) cudaFree(d_im2col);
            im2col_cap = std::max(elems, static_cast<size_t>(4096ULL * 4608ULL));
            cudaMalloc(&d_im2col, im2col_cap * sizeof(float));
        }
    }
    void ensure_conv_tile(size_t elems) {
        if (elems > conv_tile_cap) {
            if (d_conv_tile) cudaFree(d_conv_tile);
            conv_tile_cap = std::max(elems, static_cast<size_t>(4096ULL * 1024ULL));
            cudaMalloc(&d_conv_tile, conv_tile_cap * sizeof(float));
        }
    }

    void linear(const DiffLinear& w, const float* d_x, float* d_y, uint32_t M) {
        if (M == 0 || w.N == 0 || w.K == 0) return;
        if (M >= 4u && ((w.K & 7u) == 0u) && ((w.N & 3u) == 0u)) {
            size_t wn = static_cast<size_t>(w.N) * w.K;
            size_t xn = static_cast<size_t>(M) * w.K;
            ensure_w(wn);
            ensure_x(xn);
            const __nv_bfloat16* w_ptr = nullptr;
            if (w.kind == WK_BF16) {
                w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.d_w);
            } else {
                k_dequant_to_bf16<<<static_cast<uint32_t>((wn + 255u) / 256u), 256u>>>(
                    w.kind, w.d_w, w.d_s, w.d_b, d_w_bf16, w.N, w.K, w.bits, w.gs, w.wpr);
                w_ptr = d_w_bf16;
            }
            k_f32_to_bf16<<<static_cast<uint32_t>((xn + 255u) / 256u), 256u>>>(d_x, d_x_bf16, xn);

            cublasLtMatmulDesc_t op = nullptr;
            cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
            cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
            cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
            cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, w.K, w.N, w.K);
            cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, w.K, M,   w.K);
            cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F,  w.N, M,   w.N);

            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
            cublasLtMatmulHeuristicResult_t heur{};
            int ret_cnt = 0;
            cublasLtMatmulAlgoGetHeuristic(lt, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &ret_cnt);
            float alpha = 1.0f, beta = 0.0f;
            if (ret_cnt > 0) {
                cublasLtMatmul(lt, op, &alpha, w_ptr, a_desc, d_x_bf16, b_desc, &beta, d_y, c_desc, d_y, c_desc, &heur.algo, lt_ws, lt_ws_bytes, 0);
            } else {
                dim3 grid((w.N + 7u) / 8u, M);
                k_diff_qgemm_direct<<<grid, 256u>>>(w.kind, w.d_w, w.d_s, w.d_b, nullptr, d_x, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
            }
            cublasLtMatmulPreferenceDestroy(pref);
            cublasLtMatrixLayoutDestroy(a_desc);
            cublasLtMatrixLayoutDestroy(b_desc);
            cublasLtMatrixLayoutDestroy(c_desc);
            cublasLtMatmulDescDestroy(op);
            if (w.d_bias) {
                size_t yn = static_cast<size_t>(M) * w.N;
                k_add_bias_rows<<<static_cast<uint32_t>((yn + 255u) / 256u), 256u>>>(d_y, w.d_bias, M, w.N);
            }
        } else {
            dim3 grid((w.N + 7u) / 8u, M);
            k_diff_qgemm_direct<<<grid, 256u>>>(w.kind, w.d_w, w.d_s, w.d_b, w.d_bias, d_x, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
        }
    }
};

static bool load_vec_f32_gpu(const SafetensorStore& st, const std::string& name, float** out_d, size_t& tot_bytes, uint32_t* out_n = nullptr) {
    const TensorEntry* te = st.get(name);
    if (!te) { *out_d = nullptr; return false; }
    std::vector<uint8_t> raw;
    if (!st.read_raw(*te, raw)) return false;
    size_t n = 1;
    for (auto d : te->shape) n *= static_cast<size_t>(d);
    std::vector<float> f32(n);
    for (size_t i = 0; i < n; ++i) f32[i] = host_elem_to_f32(raw.data(), te->dtype, i);
    cudaMalloc(out_d, n * sizeof(float));
    cudaMemcpy(*out_d, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    tot_bytes += n * sizeof(float);
    if (out_n) *out_n = static_cast<uint32_t>(n);
    return true;
}

static bool load_diff_linear(
    const SafetensorStore& st, const std::string& prefix, uint32_t N, uint32_t K,
    DiffLinear& out, size_t& tot_bytes, const std::string& requant = "none", bool allow_bias = true)
{
    out.N = N;
    out.K = K;
    if (allow_bias && st.has(prefix + ".bias")) {
        load_vec_f32_gpu(st, prefix + ".bias", &out.d_bias, tot_bytes);
    }

    /* 1. MFLUX / MLX Affine (.weight U32 + .scales + .biases) */
    if (st.has(prefix + ".scales") && st.has(prefix + ".biases") && st.has(prefix + ".weight")) {
        const TensorEntry* tw = st.get(prefix + ".weight");
        const TensorEntry* ts = st.get(prefix + ".scales");
        const TensorEntry* tb = st.get(prefix + ".biases");
        if (!tw || !ts || !tb || tw->dtype != "U32") return false;
        uint32_t wpr = static_cast<uint32_t>(tw->shape.back());
        uint32_t gpr = static_cast<uint32_t>(ts->shape.back());
        out.kind = WK_AFFINE;
        out.wpr = wpr;
        out.bits = (wpr * 32u) / K;
        out.gs = K / gpr;
        std::vector<uint8_t> rw, rs, rb;
        if (!st.read_raw(*tw, rw) || !st.read_raw(*ts, rs) || !st.read_raw(*tb, rb)) return false;
        std::vector<uint16_t> s_bf16(static_cast<size_t>(N) * gpr), b_bf16(static_cast<size_t>(N) * gpr);
        for (size_t i = 0; i < s_bf16.size(); ++i) {
            s_bf16[i] = (ts->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rs.data())[i]
                                              : host_f32_to_bf16(host_elem_to_f32(rs.data(), ts->dtype, i));
            b_bf16[i] = (tb->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rb.data())[i]
                                              : host_f32_to_bf16(host_elem_to_f32(rb.data(), tb->dtype, i));
        }
        cudaMalloc(&out.d_w, rw.size());
        cudaMemcpy(out.d_w, rw.data(), rw.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, s_bf16.size() * 2);
        cudaMemcpy(out.d_s, s_bf16.data(), s_bf16.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_b, b_bf16.size() * 2);
        cudaMemcpy(out.d_b, b_bf16.data(), b_bf16.size() * 2, cudaMemcpyHostToDevice);
        out.bytes = rw.size() + s_bf16.size() * 4;
        tot_bytes += out.bytes;
        return true;
    }

    /* 2. TorchAO _weight_qdata + _weight_scale (F8_E4M3 or I8) */
    if (st.has(prefix + "._weight_qdata") && st.has(prefix + "._weight_scale")) {
        const TensorEntry* tq = st.get(prefix + "._weight_qdata");
        const TensorEntry* ts = st.get(prefix + "._weight_scale");
        std::vector<uint8_t> rq, rs;
        if (!tq || !ts || !st.read_raw(*tq, rq) || !st.read_raw(*ts, rs)) return false;
        size_t sc_cnt = 1;
        for (auto d : ts->shape) sc_cnt *= static_cast<size_t>(d);
        std::vector<float> row_sc(N, 1.0f);
        for (uint32_t r = 0; r < N; ++r) {
            row_sc[r] = host_elem_to_f32(rs.data(), ts->dtype, (sc_cnt == 1) ? 0 : r);
        }
        out.kind = (tq->dtype == "F8_E4M3") ? WK_FP8 : WK_INT8;
        cudaMalloc(&out.d_w, rq.size());
        cudaMemcpy(out.d_w, rq.data(), rq.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, N * sizeof(float));
        cudaMemcpy(out.d_s, row_sc.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        out.bytes = rq.size() + N * sizeof(float);
        tot_bytes += out.bytes;
        return true;
    }

    /* 3. Standard .weight (F8_E4M3, I8, BF16, F16, F32) + optional on-load requant (int8, fp8, mflux8, mflux4) */
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw) return false;
    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw)) return false;

    if (tw->dtype == "F8_E4M3" && requant == "none") {
        out.kind = WK_FP8;
        std::vector<float> row_sc(N, 1.0f);
        if (const TensorEntry* ts = st.get(prefix + ".scale_weight")) {
            std::vector<uint8_t> rs;
            if (st.read_raw(*ts, rs)) {
                size_t cnt = 1;
                for (auto d : ts->shape) cnt *= static_cast<size_t>(d);
                for (uint32_t r = 0; r < N; ++r) row_sc[r] = host_elem_to_f32(rs.data(), ts->dtype, (cnt == 1) ? 0 : r);
            }
        }
        cudaMalloc(&out.d_w, rw.size());
        cudaMemcpy(out.d_w, rw.data(), rw.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, N * sizeof(float));
        cudaMemcpy(out.d_s, row_sc.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        out.bytes = rw.size() + N * sizeof(float);
        tot_bytes += out.bytes;
        return true;
    }

    if (requant != "none" && K >= 64u && (K % 64u) == 0u) {
        size_t tot = static_cast<size_t>(N) * K;
        std::vector<float> wf(tot);
        for (size_t i = 0; i < tot; ++i) wf[i] = host_elem_to_f32(rw.data(), tw->dtype, i);
        if (requant == "int8") {
            std::vector<int8_t> qi(tot);
            std::vector<float> sc(N);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                float amax = 0.0f;
                for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
                float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                float inv = 1.0f / s;
                sc[r] = s;
                int8_t* dst = qi.data() + static_cast<size_t>(r) * K;
                for (uint32_t c = 0; c < K; ++c) {
                    int q = static_cast<int>(std::lround(row[c] * inv));
                    dst[c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                }
            }
            out.kind = WK_INT8;
            cudaMalloc(&out.d_w, qi.size());
            cudaMemcpy(out.d_w, qi.data(), qi.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_s, sc.size() * 4);
            cudaMemcpy(out.d_s, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
            out.bytes = qi.size() + sc.size() * 4;
            tot_bytes += out.bytes;
            return true;
        }
        if (requant == "fp8") {
            std::vector<uint8_t> qf(tot);
            std::vector<float> sc(N);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                float amax = 0.0f;
                for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
                float s = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                float inv = 1.0f / s;
                sc[r] = s;
                uint8_t* dst = qf.data() + static_cast<size_t>(r) * K;
                for (uint32_t c = 0; c < K; ++c) dst[c] = host_f32_to_fp8_e4m3(row[c] * inv);
            }
            out.kind = WK_FP8;
            cudaMalloc(&out.d_w, qf.size());
            cudaMemcpy(out.d_w, qf.data(), qf.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_s, sc.size() * 4);
            cudaMemcpy(out.d_s, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
            out.bytes = qf.size() + sc.size() * 4;
            tot_bytes += out.bytes;
            return true;
        }
        if (requant == "mflux4" || requant == "mflux8") {
            uint32_t bits = (requant == "mflux4") ? 4u : 8u;
            uint32_t gs = 64u, gpr = K / gs, wpr = (K * bits) / 32u;
            float qmax = static_cast<float>((1u << bits) - 1u);
            std::vector<uint32_t> qw(static_cast<size_t>(N) * wpr, 0u);
            std::vector<uint16_t> qs(static_cast<size_t>(N) * gpr), qb(static_cast<size_t>(N) * gpr);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                uint32_t* drow = qw.data() + static_cast<size_t>(r) * wpr;
                for (uint32_t g = 0; g < gpr; ++g) {
                    float vmin = row[g * gs], vmax = vmin;
                    for (uint32_t j = 1; j < gs; ++j) {
                        float v = row[g * gs + j];
                        vmin = std::min(vmin, v);
                        vmax = std::max(vmax, v);
                    }
                    float sc = (vmax > vmin) ? ((vmax - vmin) / qmax) : 0.0f;
                    uint16_t sc_bf = host_f32_to_bf16(sc), bi_bf = host_f32_to_bf16(vmin);
                    float sc_r = host_bf16_to_f32(sc_bf), bi_r = host_bf16_to_f32(bi_bf);
                    qs[static_cast<size_t>(r) * gpr + g] = sc_bf;
                    qb[static_cast<size_t>(r) * gpr + g] = bi_bf;
                    for (uint32_t j = 0; j < gs; ++j) {
                        uint32_t c = g * gs + j;
                        uint32_t q = (sc_r > 0.0f)
                            ? static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(qmax), static_cast<int>(std::lround((row[c] - bi_r) / sc_r)))))
                            : 0u;
                        uint32_t bit = c * bits;
                        drow[bit >> 5u] |= (q << (bit & 31u));
                    }
                }
            }
            out.kind = WK_AFFINE;
            out.bits = bits;
            out.gs = gs;
            out.wpr = wpr;
            cudaMalloc(&out.d_w, qw.size() * 4);
            cudaMemcpy(out.d_w, qw.data(), qw.size() * 4, cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_s, qs.size() * 2);
            cudaMemcpy(out.d_s, qs.data(), qs.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_b, qb.size() * 2);
            cudaMemcpy(out.d_b, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice);
            out.bytes = qw.size() * 4 + qs.size() * 4;
            tot_bytes += out.bytes;
            return true;
        }
    }

    if (tw->dtype == "BF16") {
        out.kind = WK_BF16;
        cudaMalloc(&out.d_w, rw.size());
        cudaMemcpy(out.d_w, rw.data(), rw.size(), cudaMemcpyHostToDevice);
        out.bytes = rw.size();
        tot_bytes += out.bytes;
        return true;
    }
    if (tw->dtype == "F32") {
        out.kind = WK_F32;
        cudaMalloc(&out.d_w, rw.size());
        cudaMemcpy(out.d_w, rw.data(), rw.size(), cudaMemcpyHostToDevice);
        out.bytes = rw.size();
        tot_bytes += out.bytes;
        return true;
    }
    /* F16 or F8_E4M3 with requant=="none" fallback -> BF16 */
    size_t tot = static_cast<size_t>(N) * K;
    std::vector<uint16_t> bf(tot);
    for (size_t i = 0; i < tot; ++i) bf[i] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, i));
    out.kind = WK_BF16;
    cudaMalloc(&out.d_w, bf.size() * 2);
    cudaMemcpy(out.d_w, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice);
    out.bytes = bf.size() * 2;
    tot_bytes += out.bytes;
    return true;
}

static bool load_diff_linear_alias(
    const SafetensorStore& st, const std::string& p1, const std::string& p2,
    uint32_t N, uint32_t K, DiffLinear& out, size_t& tot_bytes, const std::string& requant = "none")
{
    if (load_diff_linear(st, p1, N, K, out, tot_bytes, requant)) return true;
    return load_diff_linear(st, p2, N, K, out, tot_bytes, requant);
}

/* ============================================================================
 * 5. Conv2d (Auto OHWI / OIHW) & CausalConv3d (OITWH) via Chunked im2col + GEMM
 * ============================================================================ */
struct DiffConv2d {
    uint32_t C_in = 0, C_out = 0, kH = 1, kW = 1;
    DiffLinear lin; /* [C_out, C_in * kH * kW] in canonical OIHW order */
};

static bool load_conv2d(const SafetensorStore& st, const std::string& prefix, DiffConv2d& out, size_t& tot_bytes) {
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw || tw->shape.size() != 4) return false;
    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw)) return false;
    out.C_out = static_cast<uint32_t>(tw->shape[0]);
    /* Detect mflux OHWI [C_out, kH, kW, C_in] vs Diffusers/Wan OIHW [C_out, C_in, kH, kW] */
    bool is_ohwi = (tw->shape[1] == tw->shape[2]) && (tw->shape[1] == 1 || tw->shape[1] == 3) &&
                   !(tw->shape[2] == tw->shape[3] && (tw->shape[2] == 1 || tw->shape[2] == 3) && tw->shape[1] > 3);
    if (tw->shape[1] == 3 && tw->shape[2] == 3 && tw->shape[3] == 3) {
        /* encoder.conv_in [128, 3, 3, 3] is symmetric only if OHWI vs OIHW: check decoder.conv_in in same store! */
        if (const TensorEntry* td = st.get("decoder.conv_in.weight")) {
            is_ohwi = (td->shape.size() == 4 && td->shape[1] == 3 && td->shape[2] == 3);
        }
    }
    if (is_ohwi) {
        out.kH = static_cast<uint32_t>(tw->shape[1]);
        out.kW = static_cast<uint32_t>(tw->shape[2]);
        out.C_in = static_cast<uint32_t>(tw->shape[3]);
    } else {
        out.C_in = static_cast<uint32_t>(tw->shape[1]);
        out.kH = static_cast<uint32_t>(tw->shape[2]);
        out.kW = static_cast<uint32_t>(tw->shape[3]);
    }
    uint32_t K = out.C_in * out.kH * out.kW;
    std::vector<uint16_t> bf(static_cast<size_t>(out.C_out) * K);
    for (uint32_t co = 0; co < out.C_out; ++co) {
        for (uint32_t ci = 0; ci < out.C_in; ++ci) {
            for (uint32_t kh = 0; kh < out.kH; ++kh) {
                for (uint32_t kw = 0; kw < out.kW; ++kw) {
                    size_t src_i = is_ohwi
                        ? (((static_cast<size_t>(co) * out.kH + kh) * out.kW + kw) * out.C_in + ci)
                        : (((static_cast<size_t>(co) * out.C_in + ci) * out.kH + kh) * out.kW + kw);
                    size_t dst_i = ((static_cast<size_t>(co) * out.C_in + ci) * out.kH + kh) * out.kW + kw;
                    bf[dst_i] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, src_i));
                }
            }
        }
    }
    out.lin.kind = WK_BF16;
    out.lin.N = out.C_out;
    out.lin.K = K;
    cudaMalloc(&out.lin.d_w, bf.size() * 2);
    cudaMemcpy(out.lin.d_w, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice);
    tot_bytes += bf.size() * 2;
    if (st.has(prefix + ".bias")) load_vec_f32_gpu(st, prefix + ".bias", &out.lin.d_bias, tot_bytes);
    return true;
}

static void run_conv2d(
    DiffGpuCtx& ctx, const DiffConv2d& cv, const float* d_in, float* d_out,
    uint32_t H, uint32_t W, int32_t pad_t, int32_t pad_b, int32_t pad_l, int32_t pad_r, uint32_t stride)
{
    uint32_t out_H = static_cast<uint32_t>((static_cast<int32_t>(H) + pad_t + pad_b - static_cast<int32_t>(cv.kH)) / static_cast<int32_t>(stride) + 1);
    uint32_t out_W = static_cast<uint32_t>((static_cast<int32_t>(W) + pad_l + pad_r - static_cast<int32_t>(cv.kW)) / static_cast<int32_t>(stride) + 1);
    uint32_t M_tot = out_H * out_W;
    uint32_t K = cv.lin.K;
    const uint32_t TILE_M = 4096u;
    ctx.ensure_im2col(static_cast<size_t>( std::min(M_tot, TILE_M) ) * K);
    ctx.ensure_conv_tile(static_cast<size_t>( std::min(M_tot, TILE_M) ) * cv.C_out);
    for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
        uint32_t mc = std::min(TILE_M, M_tot - m0);
        size_t ik = static_cast<size_t>(mc) * K;
        k_im2col_2d_chunk<<<static_cast<uint32_t>((ik + 255u) / 256u), 256u>>>(
            d_in, ctx.d_im2col, cv.C_in, H, W, cv.kH, cv.kW, pad_t, pad_l, stride, out_W, m0, mc);
        ctx.linear(cv.lin, ctx.d_im2col, ctx.d_conv_tile, mc);
        size_t ok = static_cast<size_t>(mc) * cv.C_out;
        k_scatter_mc_to_cm<<<static_cast<uint32_t>((ok + 255u) / 256u), 256u>>>(
            ctx.d_conv_tile, d_out, cv.C_out, M_tot, m0, mc);
    }
}

struct DiffConv3d {
    uint32_t C_in = 0, C_out = 0, kT = 1, kH = 1, kW = 1;
    DiffLinear lin; /* [C_out, C_in * kT * kH * kW] in OITWH order */
};

static bool load_conv3d(const SafetensorStore& st, const std::string& prefix, DiffConv3d& out, size_t& tot_bytes) {
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw || tw->shape.size() != 5) return false;
    out.C_out = static_cast<uint32_t>(tw->shape[0]);
    out.C_in  = static_cast<uint32_t>(tw->shape[1]);
    out.kT    = static_cast<uint32_t>(tw->shape[2]);
    out.kH    = static_cast<uint32_t>(tw->shape[3]);
    out.kW    = static_cast<uint32_t>(tw->shape[4]);
    return load_diff_linear(st, prefix, out.C_out, out.C_in * out.kT * out.kH * out.kW, out.lin, tot_bytes);
}

static void run_causal_conv3d(
    DiffGpuCtx& ctx, const DiffConv3d& cv, const float* d_in, float* d_out,
    uint32_t T, uint32_t H, uint32_t W, int32_t pad_h, int32_t pad_w, uint32_t t_min = 0u)
{
    if (T <= t_min) return;
    uint32_t T_out = T - t_min;
    uint32_t M_tot = T_out * H * W;
    uint32_t K = cv.lin.K;
    const uint32_t TILE_M = 4096u;
    ctx.ensure_im2col(static_cast<size_t>(std::min(M_tot, TILE_M)) * K);
    ctx.ensure_conv_tile(static_cast<size_t>(std::min(M_tot, TILE_M)) * cv.C_out);
    for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
        uint32_t mc = std::min(TILE_M, M_tot - m0);
        size_t ik = static_cast<size_t>(mc) * K;
        k_im2col_causal3d_chunk<<<static_cast<uint32_t>((ik + 255u) / 256u), 256u>>>(
            d_in, ctx.d_im2col, cv.C_in, T, H, W, cv.kT, cv.kH, cv.kW, pad_h, pad_w, t_min, m0, mc);
        ctx.linear(cv.lin, ctx.d_im2col, ctx.d_conv_tile, mc);
        size_t ok = static_cast<size_t>(mc) * cv.C_out;
        k_scatter_mc_to_cm<<<static_cast<uint32_t>((ok + 255u) / 256u), 256u>>>(
            ctx.d_conv_tile, d_out, cv.C_out, M_tot, m0, mc);
    }
}

/* ============================================================================
 * 6. Sinusoidal Timestep & Multi-Axis Complex RoPE Helpers
 * ============================================================================ */
static void host_timestep_sinusoidal_256(float t_scaled, float* out256) {
    const int half = 128;
    const double log_max = std::log(10000.0);
    for (int i = 0; i < half; ++i) {
        double freq = std::exp(-log_max * static_cast<double>(i) / static_cast<double>(half));
        double ang = static_cast<double>(t_scaled) * freq;
        /* flip_sin_to_cos=True -> [cos(0..127), sin(0..127)] */
        out256[i]        = static_cast<float>(std::cos(ang));
        out256[half + i] = static_cast<float>(std::sin(ang));
    }
}

static void host_build_nd_rope(
    const std::vector<std::vector<float>>& coords, /* [S][n_axes] */
    const std::vector<uint32_t>& axes_dim,
    double theta,
    std::vector<float>& cos_out,
    std::vector<float>& sin_out)
{
    uint32_t S = static_cast<uint32_t>(coords.size());
    uint32_t tot_pairs = 0;
    for (auto d : axes_dim) tot_pairs += (d >> 1u);
    cos_out.resize(static_cast<size_t>(S) * tot_pairs);
    sin_out.resize(static_cast<size_t>(S) * tot_pairs);
    for (uint32_t s = 0; s < S; ++s) {
        uint32_t off = 0;
        for (size_t a = 0; a < axes_dim.size(); ++a) {
            uint32_t da = axes_dim[a], pairs = da >> 1u;
            double pos = static_cast<double>(coords[s][a]);
            for (uint32_t p = 0; p < pairs; ++p) {
                double freq = 1.0 / std::pow(theta, static_cast<double>(2u * p) / static_cast<double>(da));
                double ang = pos * freq;
                cos_out[static_cast<size_t>(s) * tot_pairs + off + p] = static_cast<float>(std::cos(ang));
                sin_out[static_cast<size_t>(s) * tot_pairs + off + p] = static_cast<float>(std::sin(ang));
            }
            off += pairs;
        }
    }
}

static float compute_flux2_empirical_mu(uint32_t image_seq_len, uint32_t num_steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333;
    const double a2 = 0.00016927,     b2 = 0.45666666;
    if (image_seq_len > 4300u) return static_cast<float>(a2 * image_seq_len + b2);
    double m_200 = a2 * image_seq_len + b2;
    double m_10  = a1 * image_seq_len + b1;
    double a = (m_200 - m_10) / 190.0;
    double b = m_200 - 200.0 * a;
    return static_cast<float>(a * num_steps + b);
}

/* ============================================================================
 * 7. Pipeline 1: FLUX.2-Klein-4B (Qwen3 Text Encoder + MMDiT + AutoencoderKLFlux2)
 * ============================================================================ */
static bool run_qwen3_flux2_text_encoder(
    DiffGpuCtx& ctx, const std::string& te_path, const std::vector<int32_t>& valid_ids,
    uint32_t L_txt, int32_t pad_id, float* d_prompt_embeds_7680, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(te_path)) return false;
    std::string mp = st.has("model.embed_tokens.weight") ? "model." : "";
    const uint32_t V = 151936, H = 2560, I = 9728, QH = 32, KVH = 8, HD = 128;
    size_t te_bytes = 0;

    DiffLinear emb;
    if (!load_diff_linear(st, mp + "embed_tokens", V, H, emb, te_bytes, "none", false)) return false;

    std::vector<int32_t> padded(L_txt, pad_id);
    uint32_t n_val = std::min<uint32_t>(L_txt, static_cast<uint32_t>(valid_ids.size()));
    for (uint32_t i = 0; i < n_val; ++i) padded[i] = valid_ids[i];

    int32_t* d_ids = nullptr;
    float *d_x = nullptr, *d_n = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_att = nullptr, *d_o = nullptr, *d_g = nullptr, *d_u = nullptr;
    cudaMalloc(&d_ids, L_txt * sizeof(int32_t));
    cudaMemcpy(d_ids, padded.data(), L_txt * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMalloc(&d_x,   static_cast<size_t>(L_txt) * H * 4);
    cudaMalloc(&d_n,   static_cast<size_t>(L_txt) * H * 4);
    cudaMalloc(&d_q,   static_cast<size_t>(L_txt) * QH * HD * 4);
    cudaMalloc(&d_k,   static_cast<size_t>(L_txt) * KVH * HD * 4);
    cudaMalloc(&d_v,   static_cast<size_t>(L_txt) * KVH * HD * 4);
    cudaMalloc(&d_att, static_cast<size_t>(L_txt) * QH * HD * 4);
    cudaMalloc(&d_o,   static_cast<size_t>(L_txt) * H * 4);
    cudaMalloc(&d_g,   static_cast<size_t>(L_txt) * I * 4);
    cudaMalloc(&d_u,   static_cast<size_t>(L_txt) * I * 4);

    dim3 egrid((H + 255u) / 256u, L_txt);
    k_embed_lookup<<<egrid, 256u>>>(emb.kind, emb.d_w, emb.d_s, emb.d_b, d_ids, d_x, L_txt, H, emb.bits, emb.gs, emb.wpr);
    emb.free_gpu();

    /* Stream layers 0..26 (1-indexed hidden_states[9], [18], [27] -> after layer 8, 17, 26) */
    for (uint32_t li = 0; li < 27u; ++li) {
        std::string lp = mp + "layers." + std::to_string(li);
        float *in_nw = nullptr, *post_nw = nullptr, *q_nw = nullptr, *k_nw = nullptr;
        load_vec_f32_gpu(st, lp + ".input_layernorm.weight", &in_nw, te_bytes);
        load_vec_f32_gpu(st, lp + ".post_attention_layernorm.weight", &post_nw, te_bytes);
        load_vec_f32_gpu(st, lp + ".self_attn.q_norm.weight", &q_nw, te_bytes);
        load_vec_f32_gpu(st, lp + ".self_attn.k_norm.weight", &k_nw, te_bytes);
        DiffLinear q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
        load_diff_linear(st, lp + ".self_attn.q_proj", QH * HD, H, q_proj, te_bytes);
        load_diff_linear(st, lp + ".self_attn.k_proj", KVH * HD, H, k_proj, te_bytes);
        load_diff_linear(st, lp + ".self_attn.v_proj", KVH * HD, H, v_proj, te_bytes);
        load_diff_linear(st, lp + ".self_attn.o_proj", H, QH * HD, o_proj, te_bytes);
        load_diff_linear(st, lp + ".mlp.gate_proj", I, H, gate_proj, te_bytes);
        load_diff_linear(st, lp + ".mlp.up_proj",   I, H, up_proj, te_bytes);
        load_diff_linear(st, lp + ".mlp.down_proj", H, I, down_proj, te_bytes);

        k_rmsnorm_rows<<<L_txt, 256u>>>(d_x, in_nw, d_n, L_txt, H, 1e-6f);
        ctx.linear(q_proj, d_n, d_q, L_txt);
        ctx.linear(k_proj, d_n, d_k, L_txt);
        ctx.linear(v_proj, d_n, d_v, L_txt);
        k_head_rmsnorm<<<dim3(QH, L_txt), 32u>>>(d_q, q_nw, L_txt, QH, HD, 1e-6f);
        k_head_rmsnorm<<<dim3(KVH, L_txt), 32u>>>(d_k, k_nw, L_txt, KVH, HD, 1e-6f);
        k_qwen3_rope<<<dim3(QH, L_txt), 64u>>>(d_q, L_txt, n_val, QH, HD, 1000000.0f);
        k_qwen3_rope<<<dim3(KVH, L_txt), 64u>>>(d_k, L_txt, n_val, KVH, HD, 1000000.0f);
        k_sdpa_general<<<dim3(QH, L_txt), 32u>>>(d_q, d_k, d_v, nullptr, d_att, L_txt, L_txt, n_val, QH, KVH, HD, 1.0f / std::sqrt(128.0f), 1u);
        ctx.linear(o_proj, d_att, d_o, L_txt);
        k_residual_gated<<<(L_txt * H + 255u) / 256u, 256u>>>(d_x, d_o, nullptr, L_txt, H);

        k_rmsnorm_rows<<<L_txt, 256u>>>(d_x, post_nw, d_n, L_txt, H, 1e-6f);
        ctx.linear(gate_proj, d_n, d_g, L_txt);
        ctx.linear(up_proj,   d_n, d_u, L_txt);
        k_elem_act_pair<<<(L_txt * I + 255u) / 256u, 256u>>>(d_g, d_u, d_g, static_cast<size_t>(L_txt) * I, 0u);
        ctx.linear(down_proj, d_g, d_o, L_txt);
        k_residual_gated<<<(L_txt * H + 255u) / 256u, 256u>>>(d_x, d_o, nullptr, L_txt, H);

        if (li == 8u || li == 17u || li == 26u) {
            uint32_t slot = (li == 8u) ? 0u : ((li == 17u) ? 1u : 2u);
            /* Copy [L_txt, 2560] into d_prompt_embeds_7680[:, slot*2560 : (slot+1)*2560] */
            std::vector<float> h_tap(static_cast<size_t>(L_txt) * H);
            cudaMemcpy(h_tap.data(), d_x, h_tap.size() * 4, cudaMemcpyDeviceToHost);
            for (uint32_t m = 0; m < L_txt; ++m) {
                cudaMemcpy(d_prompt_embeds_7680 + static_cast<size_t>(m) * (3u * H) + slot * H,
                           h_tap.data() + static_cast<size_t>(m) * H, H * 4, cudaMemcpyHostToDevice);
            }
        }

        cudaFree(in_nw); cudaFree(post_nw); cudaFree(q_nw); cudaFree(k_nw);
        q_proj.free_gpu(); k_proj.free_gpu(); v_proj.free_gpu(); o_proj.free_gpu();
        gate_proj.free_gpu(); up_proj.free_gpu(); down_proj.free_gpu();
    }

    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_n); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_att); cudaFree(d_o); cudaFree(d_g); cudaFree(d_u);
    cudaDeviceSynchronize();
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

struct Flux2ResBlock {
    uint32_t c_in = 0, c_out = 0;
    float *n1_w = nullptr, *n1_b = nullptr, *n2_w = nullptr, *n2_b = nullptr;
    DiffConv2d c1, c2, sc;
    bool has_sc = false;
};

static bool load_flux2_resblock(const SafetensorStore& st, const std::string& p, Flux2ResBlock& rb, size_t& tb) {
    if (!load_conv2d(st, p + ".conv1", rb.c1, tb) || !load_conv2d(st, p + ".conv2", rb.c2, tb)) return false;
    rb.c_in = rb.c1.C_in;
    rb.c_out = rb.c2.C_out;
    load_vec_f32_gpu(st, p + ".norm1.weight", &rb.n1_w, tb);
    load_vec_f32_gpu(st, p + ".norm1.bias",   &rb.n1_b, tb);
    load_vec_f32_gpu(st, p + ".norm2.weight", &rb.n2_w, tb);
    load_vec_f32_gpu(st, p + ".norm2.bias",   &rb.n2_b, tb);
    if (st.has(p + ".conv_shortcut.weight")) {
        rb.has_sc = load_conv2d(st, p + ".conv_shortcut", rb.sc, tb);
    }
    return true;
}

static void run_flux2_resblock(DiffGpuCtx& ctx, const Flux2ResBlock& rb, const float* d_x, float* d_y, float* d_t1, float* d_t2, uint32_t H, uint32_t W) {
    uint32_t HW = H * W;
    k_groupnorm_2d<<<32u, 256u>>>(d_x, rb.n1_w, rb.n1_b, d_t1, rb.c_in, HW, 32u, 1e-6f, 1u);
    run_conv2d(ctx, rb.c1, d_t1, d_t2, H, W, 1, 1, 1, 1, 1u);
    k_groupnorm_2d<<<32u, 256u>>>(d_t2, rb.n2_w, rb.n2_b, d_t1, rb.c_out, HW, 32u, 1e-6f, 1u);
    run_conv2d(ctx, rb.c2, d_t1, d_t2, H, W, 1, 1, 1, 1, 1u);
    if (rb.has_sc) {
        run_conv2d(ctx, rb.sc, d_x, d_y, H, W, 0, 0, 0, 0, 1u);
    } else {
        cudaMemcpy(d_y, d_x, static_cast<size_t>(rb.c_out) * HW * 4, cudaMemcpyDeviceToDevice);
    }
    k_residual_gated<<<(static_cast<size_t>(rb.c_out) * HW + 255u) / 256u, 256u>>>(d_y, d_t2, nullptr, rb.c_out, HW);
}

static void run_flux2_vae_mid_attn(DiffGpuCtx& ctx, const SafetensorStore& st, const std::string& p, float* d_x, uint32_t H, uint32_t W, size_t& tb) {
    const uint32_t C = 512u, S = H * W;
    float *gn_w = nullptr, *gn_b = nullptr;
    load_vec_f32_gpu(st, p + ".group_norm.weight", &gn_w, tb);
    load_vec_f32_gpu(st, p + ".group_norm.bias",   &gn_b, tb);
    DiffLinear to_q, to_k, to_v, to_out;
    load_diff_linear(st, p + ".to_q", C, C, to_q, tb);
    load_diff_linear(st, p + ".to_k", C, C, to_k, tb);
    load_diff_linear(st, p + ".to_v", C, C, to_v, tb);
    load_diff_linear_alias(st, p + ".to_out", p + ".to_out.0", C, C, to_out, tb);

    float *d_gn = nullptr, *d_sc = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_a = nullptr;
    cudaMalloc(&d_gn, static_cast<size_t>(C) * S * 4);
    cudaMalloc(&d_sc, static_cast<size_t>(S) * C * 4);
    cudaMalloc(&d_q,  static_cast<size_t>(S) * C * 4);
    cudaMalloc(&d_k,  static_cast<size_t>(S) * C * 4);
    cudaMalloc(&d_v,  static_cast<size_t>(S) * C * 4);
    cudaMalloc(&d_a,  static_cast<size_t>(S) * C * 4);

    k_groupnorm_2d<<<32u, 256u>>>(d_x, gn_w, gn_b, d_gn, C, S, 32u, 1e-6f, 0u);
    k_transpose_2d<<<(static_cast<size_t>(C) * S + 255u) / 256u, 256u>>>(d_gn, d_sc, C, S); /* [S, C] */
    ctx.linear(to_q, d_sc, d_q, S);
    ctx.linear(to_k, d_sc, d_k, S);
    ctx.linear(to_v, d_sc, d_v, S);
    run_vae_sdpa(d_q, d_k, d_v, d_a, S, C);
    ctx.linear(to_out, d_a, d_sc, S);
    k_transpose_2d<<<(static_cast<size_t>(S) * C + 255u) / 256u, 256u>>>(d_sc, d_gn, S, C); /* [C, S] */
    k_residual_gated<<<(static_cast<size_t>(C) * S + 255u) / 256u, 256u>>>(d_x, d_gn, nullptr, C, S);

    cudaFree(gn_w); cudaFree(gn_b);
    to_q.free_gpu(); to_k.free_gpu(); to_v.free_gpu(); to_out.free_gpu();
    cudaFree(d_gn); cudaFree(d_sc); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a);
}

/* Encode [H_img, W_img, 3] RGB in [0, 1] -> normalized patchified latents [Hp*Wp, 128] */
static bool run_flux2_vae_encode(
    DiffGpuCtx& ctx, const std::string& vae_path, const std::vector<float>& rgb_hwc,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_lat_n128, double& enc_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(vae_path)) return false;
    size_t tb = 0;

    std::vector<float> chw(3ULL * H_img * W_img);
    for (uint32_t y = 0; y < H_img; ++y) {
        for (uint32_t x = 0; x < W_img; ++x) {
            for (uint32_t c = 0; c < 3u; ++c) {
                chw[(static_cast<size_t>(c) * H_img + y) * W_img + x] = rgb_hwc[(static_cast<size_t>(y) * W_img + x) * 3u + c] * 2.0f - 1.0f;
            }
        }
    }
    size_t max_act = static_cast<size_t>(512) * H_img * W_img;
    float *d_a = nullptr, *d_b = nullptr, *d_t1 = nullptr, *d_t2 = nullptr;
    cudaMalloc(&d_a,  max_act * 4);
    cudaMalloc(&d_b,  max_act * 4);
    cudaMalloc(&d_t1, max_act * 4);
    cudaMalloc(&d_t2, max_act * 4);
    cudaMemcpy(d_a, chw.data(), chw.size() * 4, cudaMemcpyHostToDevice);

    DiffConv2d conv_in;
    load_conv2d(st, "encoder.conv_in", conv_in, tb);
    uint32_t h = H_img, w = W_img;
    run_conv2d(ctx, conv_in, d_a, d_b, h, w, 1, 1, 1, 1, 1u);
    std::swap(d_a, d_b);

    for (uint32_t bi = 0; bi < 4u; ++bi) {
        for (uint32_t ri = 0; ri < 2u; ++ri) {
            Flux2ResBlock rb;
            load_flux2_resblock(st, "encoder.down_blocks." + std::to_string(bi) + ".resnets." + std::to_string(ri), rb, tb);
            run_flux2_resblock(ctx, rb, d_a, d_b, d_t1, d_t2, h, w);
            std::swap(d_a, d_b);
        }
        std::string dsp = "encoder.down_blocks." + std::to_string(bi) + ".downsamplers.0.conv";
        if (st.has(dsp + ".weight")) {
            DiffConv2d ds;
            load_conv2d(st, dsp, ds, tb);
            /* Diffusers Downsample2D padding=0 uses asymmetric pad=(left=0, right=1, top=0, bottom=1), stride=2 */
            run_conv2d(ctx, ds, d_a, d_b, h, w, 0, 1, 0, 1, 2u);
            h /= 2u; w /= 2u;
            std::swap(d_a, d_b);
        }
    }
    {
        Flux2ResBlock rb0, rb1;
        load_flux2_resblock(st, "encoder.mid_block.resnets.0", rb0, tb);
        run_flux2_resblock(ctx, rb0, d_a, d_b, d_t1, d_t2, h, w);
        std::swap(d_a, d_b);
        run_flux2_vae_mid_attn(ctx, st, "encoder.mid_block.attentions.0", d_a, h, w, tb);
        load_flux2_resblock(st, "encoder.mid_block.resnets.1", rb1, tb);
        run_flux2_resblock(ctx, rb1, d_a, d_b, d_t1, d_t2, h, w);
        std::swap(d_a, d_b);
    }
    float *cn_w = nullptr, *cn_b = nullptr;
    load_vec_f32_gpu(st, "encoder.conv_norm_out.weight", &cn_w, tb);
    load_vec_f32_gpu(st, "encoder.conv_norm_out.bias",   &cn_b, tb);
    k_groupnorm_2d<<<32u, 256u>>>(d_a, cn_w, cn_b, d_b, 512u, h * w, 32u, 1e-6f, 1u);
    DiffConv2d conv_out, q_conv;
    load_conv2d(st, "encoder.conv_out", conv_out, tb);
    load_conv2d(st, "quant_conv", q_conv, tb);
    run_conv2d(ctx, conv_out, d_b, d_a, h, w, 1, 1, 1, 1, 1u);
    run_conv2d(ctx, q_conv,   d_a, d_b, h, w, 0, 0, 0, 0, 1u); /* [64, H/8, W/8] -> first 32 channels = posterior mean */

    std::vector<float> z32(32ULL * h * w);
    cudaMemcpy(z32.data(), d_b, z32.size() * 4, cudaMemcpyDeviceToHost);

    float *d_bn_m = nullptr, *d_bn_v = nullptr;
    load_vec_f32_gpu(st, "bn.running_mean", &d_bn_m, tb);
    load_vec_f32_gpu(st, "bn.running_var",  &d_bn_v, tb);
    std::vector<float> bn_m(128, 0.0f), bn_v(128, 1.0f);
    if (d_bn_m) { cudaMemcpy(bn_m.data(), d_bn_m, 128 * 4, cudaMemcpyDeviceToHost); cudaFree(d_bn_m); }
    if (d_bn_v) { cudaMemcpy(bn_v.data(), d_bn_v, 128 * 4, cudaMemcpyDeviceToHost); cudaFree(d_bn_v); }

    uint32_t Hp = h / 2u, Wp = w / 2u;
    out_lat_n128.resize(static_cast<size_t>(Hp * Wp) * 128u);
    for (uint32_t py = 0; py < Hp; ++py) {
        for (uint32_t px = 0; px < Wp; ++px) {
            float* dst = out_lat_n128.data() + static_cast<size_t>(py * Wp + px) * 128u;
            for (uint32_t c = 0; c < 32u; ++c) {
                for (uint32_t dy = 0; dy < 2u; ++dy) {
                    for (uint32_t dx = 0; dx < 2u; ++dx) {
                        uint32_t c128 = c * 4u + dy * 2u + dx;
                        float val = z32[(static_cast<size_t>(c) * h + (py * 2u + dy)) * w + (px * 2u + dx)];
                        dst[c128] = (val - bn_m[c128]) / std::sqrt(bn_v[c128] + 1e-4f);
                    }
                }
            }
        }
    }

    cudaFree(cn_w); cudaFree(cn_b);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_t1); cudaFree(d_t2);
    cudaDeviceSynchronize();
    enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

/* Decode normalized patchified latents [Hp*Wp, 128] -> [H_img, W_img, 3] RGB in [0, 1] */
static bool run_flux2_vae_decode(
    DiffGpuCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_n128,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_rgb_hwc, double& dec_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(vae_path)) return false;
    size_t tb = 0;

    float *d_bn_m = nullptr, *d_bn_v = nullptr;
    load_vec_f32_gpu(st, "bn.running_mean", &d_bn_m, tb);
    load_vec_f32_gpu(st, "bn.running_var",  &d_bn_v, tb);
    std::vector<float> bn_m(128, 0.0f), bn_v(128, 1.0f);
    if (d_bn_m) { cudaMemcpy(bn_m.data(), d_bn_m, 128 * 4, cudaMemcpyDeviceToHost); cudaFree(d_bn_m); }
    if (d_bn_v) { cudaMemcpy(bn_v.data(), d_bn_v, 128 * 4, cudaMemcpyDeviceToHost); cudaFree(d_bn_v); }

    uint32_t h = H_img / 8u, w = W_img / 8u;
    uint32_t Hp = h / 2u, Wp = w / 2u;
    std::vector<float> z32(32ULL * h * w);
    for (uint32_t py = 0; py < Hp; ++py) {
        for (uint32_t px = 0; px < Wp; ++px) {
            const float* src = lat_n128.data() + static_cast<size_t>(py * Wp + px) * 128u;
            for (uint32_t c = 0; c < 32u; ++c) {
                for (uint32_t dy = 0; dy < 2u; ++dy) {
                    for (uint32_t dx = 0; dx < 2u; ++dx) {
                        uint32_t c128 = c * 4u + dy * 2u + dx;
                        float val = src[c128] * std::sqrt(bn_v[c128] + 1e-4f) + bn_m[c128];
                        z32[(static_cast<size_t>(c) * h + (py * 2u + dy)) * w + (px * 2u + dx)] = val;
                    }
                }
            }
        }
    }

    size_t max_act = static_cast<size_t>(512) * H_img * W_img;
    float *d_a = nullptr, *d_b = nullptr, *d_t1 = nullptr, *d_t2 = nullptr;
    cudaMalloc(&d_a,  max_act * 4);
    cudaMalloc(&d_b,  max_act * 4);
    cudaMalloc(&d_t1, max_act * 4);
    cudaMalloc(&d_t2, max_act * 4);
    cudaMemcpy(d_a, z32.data(), z32.size() * 4, cudaMemcpyHostToDevice);

    DiffConv2d pq_conv, conv_in;
    load_conv2d(st, "post_quant_conv", pq_conv, tb);
    load_conv2d(st, "decoder.conv_in", conv_in, tb);
    run_conv2d(ctx, pq_conv, d_a, d_b, h, w, 0, 0, 0, 0, 1u);
    run_conv2d(ctx, conv_in, d_b, d_a, h, w, 1, 1, 1, 1, 1u);

    {
        Flux2ResBlock rb0, rb1;
        load_flux2_resblock(st, "decoder.mid_block.resnets.0", rb0, tb);
        run_flux2_resblock(ctx, rb0, d_a, d_b, d_t1, d_t2, h, w);
        std::swap(d_a, d_b);
        run_flux2_vae_mid_attn(ctx, st, "decoder.mid_block.attentions.0", d_a, h, w, tb);
        load_flux2_resblock(st, "decoder.mid_block.resnets.1", rb1, tb);
        run_flux2_resblock(ctx, rb1, d_a, d_b, d_t1, d_t2, h, w);
        std::swap(d_a, d_b);
    }

    for (uint32_t bi = 0; bi < 4u; ++bi) {
        for (uint32_t ri = 0; ri < 3u; ++ri) {
            Flux2ResBlock rb;
            load_flux2_resblock(st, "decoder.up_blocks." + std::to_string(bi) + ".resnets." + std::to_string(ri), rb, tb);
            run_flux2_resblock(ctx, rb, d_a, d_b, d_t1, d_t2, h, w);
            std::swap(d_a, d_b);
        }
        std::string usp = "decoder.up_blocks." + std::to_string(bi) + ".upsamplers.0.conv";
        if (st.has(usp + ".weight")) {
            DiffConv2d us;
            load_conv2d(st, usp, us, tb);
            size_t tot_up = static_cast<size_t>(us.C_in) * (h * 2u) * (w * 2u);
            k_upsample_nearest2x<<<static_cast<uint32_t>((tot_up + 255u) / 256u), 256u>>>(d_a, d_b, us.C_in, h, w);
            h *= 2u; w *= 2u;
            run_conv2d(ctx, us, d_b, d_a, h, w, 1, 1, 1, 1, 1u);
        }
    }

    float *cn_w = nullptr, *cn_b = nullptr;
    load_vec_f32_gpu(st, "decoder.conv_norm_out.weight", &cn_w, tb);
    load_vec_f32_gpu(st, "decoder.conv_norm_out.bias",   &cn_b, tb);
    k_groupnorm_2d<<<32u, 256u>>>(d_a, cn_w, cn_b, d_b, 128u, h * w, 32u, 1e-6f, 1u);
    DiffConv2d conv_out;
    load_conv2d(st, "decoder.conv_out", conv_out, tb);
    run_conv2d(ctx, conv_out, d_b, d_a, h, w, 1, 1, 1, 1, 1u);

    std::vector<float> chw(3ULL * h * w);
    cudaMemcpy(chw.data(), d_a, chw.size() * 4, cudaMemcpyDeviceToHost);
    out_rgb_hwc.resize(static_cast<size_t>(h * w) * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            for (uint32_t c = 0; c < 3u; ++c) {
                float v = chw[(static_cast<size_t>(c) * h + y) * w + x] * 0.5f + 0.5f;
                out_rgb_hwc[(static_cast<size_t>(y) * w + x) * 3u + c] = std::max(0.0f, std::min(1.0f, v));
            }
        }
    }
    cudaFree(cn_w); cudaFree(cn_b);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_t1); cudaFree(d_t2);
    cudaDeviceSynchronize();
    dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

struct Flux2DoubleBlock {
    DiffLinear to_q, to_k, to_v, to_out;
    DiffLinear add_q, add_k, add_v, to_add_out;
    float *nq = nullptr, *nk = nullptr, *naq = nullptr, *nak = nullptr;
    DiffLinear ff_in, ff_out, ffc_in, ffc_out;
};

struct Flux2SingleBlock {
    DiffLinear qkv_mlp, to_out;
    float *nq = nullptr, *nk = nullptr;
};

static const char* weight_kind_str(WeightKind k, uint32_t bits) {
    if (k == WK_AFFINE) return (bits == 4u) ? "MFLUX-Q4" : "MFLUX-Q8";
    if (k == WK_FP8)    return "FP8_E4M3";
    if (k == WK_INT8)   return "INT8_W8A16";
    if (k == WK_BF16)   return "BF16";
    return "F32";
}

/* Read a raw [H_ref, W_ref, 3] float image and keep its top left [H_img, W_img] part (see fit_image_size). */
static bool read_ref_image(const std::string& path, uint32_t H_ref, uint32_t W_ref, uint32_t H_img, uint32_t W_img,
                           std::vector<float>& rgb) {
    const size_t row = static_cast<size_t>(W_ref) * 3u, keep = static_cast<size_t>(W_img) * 3u;
    std::vector<float> in(row * H_ref);
    FILE* f = std::fopen(path.c_str(), "rb");
    const bool whole = f && std::fread(in.data(), sizeof(float), in.size(), f) == in.size() && std::fgetc(f) == EOF;
    if (f) std::fclose(f);
    if (!whole) {
        std::fprintf(stderr, "Reference image %s is not a raw float RGB file of %ux%u\n", path.c_str(), W_ref, H_ref);
        return false;
    }
    rgb.resize(keep * H_img);
    for (uint32_t y = 0; y < H_img; ++y) std::copy_n(in.data() + y * row, keep, rgb.data() + y * keep);
    return true;
}

static int run_flux2_pipeline(
    DiffGpuCtx& ctx, const std::string& mode, const std::string& dit_path,
    const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, uint64_t seed, const std::string& requant,
    const std::string& ref_in, uint32_t H_ref, uint32_t W_ref, const std::string& out_path)
{
    const uint32_t D = 3072u, NH = 24u, HD = 128u, MLP = 9216u;
    const uint32_t Hp = H_img / 16u, Wp = W_img / 16u, N_tgt = Hp * Wp;
    bool is_edit = (mode == "edit");

    /* 1. Optional Reference Image Encode (for --mode edit) */
    std::vector<float> ref_rgb(static_cast<size_t>(H_img * W_img) * 3u, 0.0f);
    std::vector<float> ref_lat_n128;
    double vae_enc_ms = 0.0;
    if (is_edit) {
        if (!ref_in.empty() && ref_in != "circle") {
            if (!read_ref_image(ref_in, H_ref, W_ref, H_img, W_img, ref_rgb)) return 2;
        } else {
            /* Deterministic crisp cyan disk on dark navy background for edit delta verification */
            float cy = H_img * 0.5f, cx = W_img * 0.5f, rad = std::min(H_img, W_img) * 0.28f;
            for (uint32_t y = 0; y < H_img; ++y) {
                for (uint32_t x = 0; x < W_img; ++x) {
                    float dy = static_cast<float>(y) - cy, dx = static_cast<float>(x) - cx;
                    bool in_c = (dx * dx + dy * dy) <= (rad * rad);
                    float* p = ref_rgb.data() + (static_cast<size_t>(y) * W_img + x) * 3u;
                    p[0] = in_c ? 0.10f : 0.06f;
                    p[1] = in_c ? 0.85f : 0.08f;
                    p[2] = in_c ? 0.92f : 0.20f;
                }
            }
        }
        if (!run_flux2_vae_encode(ctx, vae_path, ref_rgb, H_img, W_img, ref_lat_n128, vae_enc_ms)) {
            std::fprintf(stderr, "FLUX.2 VAE encode failed\n");
            return 1;
        }
    }

    /* 2. Qwen3 Text Encoder ([9, 18, 27] -> [L_txt, 7680]) */
    float* d_txt_7680 = nullptr;
    cudaMalloc(&d_txt_7680, static_cast<size_t>(L_txt) * 7680u * 4);
    double te_ms = 0.0;
    if (!run_qwen3_flux2_text_encoder(ctx, te_path, tok_ids, L_txt, 151643, d_txt_7680, te_ms)) {
        std::fprintf(stderr, "FLUX.2 Qwen3 text encoder failed\n");
        return 1;
    }

    /* 3. Load Flux2Transformer2DModel */
    auto tl0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(dit_path)) { std::fprintf(stderr, "Cannot open FLUX.2 DiT %s\n", dit_path.c_str()); return 1; }
    size_t dit_bytes = 0;

    DiffLinear x_emb, ctx_emb, t_lin1, t_lin2, mod_img, mod_txt, mod_sng, norm_out_lin, proj_out;
    load_diff_linear(st, "x_embedder", D, 128u, x_emb, dit_bytes, requant);
    load_diff_linear(st, "context_embedder", D, 7680u, ctx_emb, dit_bytes, requant);
    load_diff_linear_alias(st, "time_guidance_embed.linear_1", "time_guidance_embed.timestep_embedder.linear_1", D, 256u, t_lin1, dit_bytes, requant);
    load_diff_linear_alias(st, "time_guidance_embed.linear_2", "time_guidance_embed.timestep_embedder.linear_2", D, D, t_lin2, dit_bytes, requant);
    load_diff_linear(st, "double_stream_modulation_img.linear", 6u * D, D, mod_img, dit_bytes, requant);
    load_diff_linear(st, "double_stream_modulation_txt.linear", 6u * D, D, mod_txt, dit_bytes, requant);
    load_diff_linear(st, "single_stream_modulation.linear",     3u * D, D, mod_sng, dit_bytes, requant);
    load_diff_linear(st, "norm_out.linear", 2u * D, D, norm_out_lin, dit_bytes, requant);
    load_diff_linear(st, "proj_out", 128u, D, proj_out, dit_bytes, requant);

    std::vector<Flux2DoubleBlock> dbl(5);
    for (uint32_t i = 0; i < 5u; ++i) {
        std::string bp = "transformer_blocks." + std::to_string(i);
        load_diff_linear(st, bp + ".attn.to_q", D, D, dbl[i].to_q, dit_bytes, requant);
        load_diff_linear(st, bp + ".attn.to_k", D, D, dbl[i].to_k, dit_bytes, requant);
        load_diff_linear(st, bp + ".attn.to_v", D, D, dbl[i].to_v, dit_bytes, requant);
        load_diff_linear_alias(st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D, dbl[i].to_out, dit_bytes, requant);
        load_diff_linear(st, bp + ".attn.add_q_proj", D, D, dbl[i].add_q, dit_bytes, requant);
        load_diff_linear(st, bp + ".attn.add_k_proj", D, D, dbl[i].add_k, dit_bytes, requant);
        load_diff_linear(st, bp + ".attn.add_v_proj", D, D, dbl[i].add_v, dit_bytes, requant);
        load_diff_linear(st, bp + ".attn.to_add_out", D, D, dbl[i].to_add_out, dit_bytes, requant);
        load_vec_f32_gpu(st, bp + ".attn.norm_q.weight", &dbl[i].nq, dit_bytes);
        load_vec_f32_gpu(st, bp + ".attn.norm_k.weight", &dbl[i].nk, dit_bytes);
        load_vec_f32_gpu(st, bp + ".attn.norm_added_q.weight", &dbl[i].naq, dit_bytes);
        load_vec_f32_gpu(st, bp + ".attn.norm_added_k.weight", &dbl[i].nak, dit_bytes);
        load_diff_linear(st, bp + ".ff.linear_in",  2u * MLP, D, dbl[i].ff_in, dit_bytes, requant);
        load_diff_linear(st, bp + ".ff.linear_out", D, MLP, dbl[i].ff_out, dit_bytes, requant);
        load_diff_linear(st, bp + ".ff_context.linear_in",  2u * MLP, D, dbl[i].ffc_in, dit_bytes, requant);
        load_diff_linear(st, bp + ".ff_context.linear_out", D, MLP, dbl[i].ffc_out, dit_bytes, requant);
    }
    std::vector<Flux2SingleBlock> sng(20);
    for (uint32_t i = 0; i < 20u; ++i) {
        std::string bp = "single_transformer_blocks." + std::to_string(i);
        load_diff_linear(st, bp + ".attn.to_qkv_mlp_proj", 3u * D + 2u * MLP, D, sng[i].qkv_mlp, dit_bytes, requant);
        load_diff_linear_alias(st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D + MLP, sng[i].to_out, dit_bytes, requant);
        load_vec_f32_gpu(st, bp + ".attn.norm_q.weight", &sng[i].nq, dit_bytes);
        load_vec_f32_gpu(st, bp + ".attn.norm_k.weight", &sng[i].nk, dit_bytes);
    }
    double dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    const char* qlabel = weight_kind_str(sng[0].qkv_mlp.kind, sng[0].qkv_mlp.bits);

    /* 4. Build 4D RoPE [txt(L_txt) + tgt_img(N_tgt) (+ ref_img(N_tgt) at T=10)] */
    uint32_t N_img = is_edit ? (2u * N_tgt) : N_tgt;
    uint32_t S_tot = L_txt + N_img;
    std::vector<std::vector<float>> coords(S_tot, std::vector<float>(4, 0.0f));
    for (uint32_t l = 0; l < L_txt; ++l) coords[l] = { 0.0f, 0.0f, 0.0f, static_cast<float>(l) };
    for (uint32_t y = 0; y < Hp; ++y) {
        for (uint32_t x = 0; x < Wp; ++x) {
            coords[L_txt + y * Wp + x] = { 0.0f, static_cast<float>(y), static_cast<float>(x), 0.0f };
            if (is_edit) {
                coords[L_txt + N_tgt + y * Wp + x] = { 10.0f, static_cast<float>(y), static_cast<float>(x), 0.0f };
            }
        }
    }
    std::vector<float> h_cos, h_sin;
    host_build_nd_rope(coords, { 32u, 32u, 32u, 32u }, 2000.0, h_cos, h_sin);
    float *d_cos = nullptr, *d_sin = nullptr;
    cudaMalloc(&d_cos, h_cos.size() * 4); cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_sin, h_sin.size() * 4); cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice);

    /* 5. Initial Noise Latents + Shifted Euler Flow Schedule */
    DetRng rng(seed);
    std::vector<float> lat(static_cast<size_t>(N_tgt) * 128u);
    rng.fill_randn(lat.data(), lat.size());

    float mu = compute_flux2_empirical_mu(N_tgt, steps);
    std::vector<float> sigmas(steps + 1);
    for (uint32_t i = 0; i < steps; ++i) {
        float raw_s = 1.0f - static_cast<float>(i) * (1.0f - 1.0f / static_cast<float>(steps)) / static_cast<float>(std::max(1u, steps - 1u));
        if (steps == 1u) raw_s = 1.0f;
        float em = std::exp(mu);
        sigmas[i] = em / (em + std::pow(1.0f / raw_s - 1.0f, 1.0f));
    }
    sigmas[steps] = 0.0f;

    /* Scratch buffers for DiT step */
    float *d_lat_in = nullptr, *d_img = nullptr, *d_txt = nullptr, *d_all = nullptr, *d_norm_img = nullptr, *d_norm_txt = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_att = nullptr, *d_proj = nullptr;
    float *d_ff2 = nullptr, *d_ff1 = nullptr, *d_sng_proj = nullptr, *d_cat = nullptr;
    float *d_t256 = nullptr, *d_temb = nullptr, *d_tsilu = nullptr, *d_mi = nullptr, *d_mt = nullptr, *d_ms = nullptr, *d_mo = nullptr, *d_vout = nullptr;
    cudaMalloc(&d_lat_in,   static_cast<size_t>(N_img) * 128u * 4);
    cudaMalloc(&d_img,      static_cast<size_t>(N_img) * D * 4);
    cudaMalloc(&d_txt,      static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_all,      static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_norm_img, static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_norm_txt, static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_q,        static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_k,        static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_v,        static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_att,      static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_proj,     static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_ff2,      static_cast<size_t>(S_tot) * (2u * MLP) * 4);
    cudaMalloc(&d_ff1,      static_cast<size_t>(S_tot) * MLP * 4);
    cudaMalloc(&d_sng_proj, static_cast<size_t>(S_tot) * (3u * D + 2u * MLP) * 4);
    cudaMalloc(&d_cat,      static_cast<size_t>(S_tot) * (D + MLP) * 4);
    cudaMalloc(&d_t256, 256 * 4);
    cudaMalloc(&d_temb, D * 4);
    cudaMalloc(&d_tsilu, D * 4);
    cudaMalloc(&d_mi, 6u * D * 4);
    cudaMalloc(&d_mt, 6u * D * 4);
    cudaMalloc(&d_ms, 3u * D * 4);
    cudaMalloc(&d_mo, 2u * D * 4);
    cudaMalloc(&d_vout, static_cast<size_t>(N_tgt) * 128u * 4);

    if (is_edit) {
        cudaMemcpy(d_lat_in + static_cast<size_t>(N_tgt) * 128u, ref_lat_n128.data(), ref_lat_n128.size() * 4, cudaMemcpyHostToDevice);
    }

    auto td0 = std::chrono::steady_clock::now();
    std::vector<float> v_pred(static_cast<size_t>(N_tgt) * 128u);
    for (uint32_t st_i = 0; st_i < steps; ++st_i) {
        float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
        float h_t256[256];
        host_timestep_sinusoidal_256(sig * 1000.0f, h_t256);
        cudaMemcpy(d_t256, h_t256, 256 * 4, cudaMemcpyHostToDevice);
        ctx.linear(t_lin1, d_t256, d_temb, 1u);
        k_unary_act<<<(D + 255u) / 256u, 256u>>>(d_temb, D, 0u);
        ctx.linear(t_lin2, d_temb, d_tsilu, 1u);
        cudaMemcpy(d_temb, d_tsilu, D * 4, cudaMemcpyDeviceToDevice);
        k_unary_act<<<(D + 255u) / 256u, 256u>>>(d_tsilu, D, 0u);

        ctx.linear(mod_img, d_tsilu, d_mi, 1u);
        ctx.linear(mod_txt, d_tsilu, d_mt, 1u);
        ctx.linear(mod_sng, d_tsilu, d_ms, 1u);
        ctx.linear(norm_out_lin, d_tsilu, d_mo, 1u);

        cudaMemcpy(d_lat_in, lat.data(), lat.size() * 4, cudaMemcpyHostToDevice);
        ctx.linear(x_emb,   d_lat_in,   d_img, N_img);
        ctx.linear(ctx_emb, d_txt_7680, d_txt, L_txt);

        /* 5 Double-Stream Blocks (txt first [0..L_txt-1], img second [L_txt..S_tot-1]) */
        for (uint32_t bi = 0; bi < 5u; ++bi) {
            const auto& b = dbl[bi];
            k_layernorm_mod<<<N_img, 256u>>>(d_img, nullptr, nullptr, d_mi + D, d_mi + 0, d_norm_img, N_img, D, 1e-6f);
            k_layernorm_mod<<<L_txt, 256u>>>(d_txt, nullptr, nullptr, d_mt + D, d_mt + 0, d_norm_txt, L_txt, D, 1e-6f);

            ctx.linear(b.add_q, d_norm_txt, d_q, L_txt);
            ctx.linear(b.add_k, d_norm_txt, d_k, L_txt);
            ctx.linear(b.add_v, d_norm_txt, d_v, L_txt);
            k_head_rmsnorm<<<dim3(NH, L_txt), 32u>>>(d_q, b.naq, L_txt, NH, HD, 1e-6f);
            k_head_rmsnorm<<<dim3(NH, L_txt), 32u>>>(d_k, b.nak, L_txt, NH, HD, 1e-6f);

            float *d_qi = d_q + static_cast<size_t>(L_txt) * D;
            float *d_ki = d_k + static_cast<size_t>(L_txt) * D;
            float *d_vi = d_v + static_cast<size_t>(L_txt) * D;
            ctx.linear(b.to_q, d_norm_img, d_qi, N_img);
            ctx.linear(b.to_k, d_norm_img, d_ki, N_img);
            ctx.linear(b.to_v, d_norm_img, d_vi, N_img);
            run_head_rmsnorm(d_qi, b.nq, N_img, NH, HD, 1e-6f);
            run_head_rmsnorm(d_ki, b.nk, N_img, NH, HD, 1e-6f);

            run_rope_pairs(d_q, d_cos, d_sin, S_tot, NH, HD);
            run_rope_pairs(d_k, d_cos, d_sin, S_tot, NH, HD);
            run_sdpa_general(d_q, d_k, d_v, d_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);

            ctx.linear(b.to_add_out, d_att, d_proj, L_txt);
            k_residual_gated<<<(L_txt * D + 255u) / 256u, 256u>>>(d_txt, d_proj, d_mt + 2u * D, L_txt, D);

            ctx.linear(b.to_out, d_att + static_cast<size_t>(L_txt) * D, d_proj, N_img);
            k_residual_gated<<<(N_img * D + 255u) / 256u, 256u>>>(d_img, d_proj, d_mi + 2u * D, N_img, D);

            k_layernorm_mod<<<N_img, 256u>>>(d_img, nullptr, nullptr, d_mi + 4u * D, d_mi + 3u * D, d_norm_img, N_img, D, 1e-6f);
            ctx.linear(b.ff_in, d_norm_img, d_ff2, N_img);
            k_flux2_swiglu_split<<<(N_img * MLP + 255u) / 256u, 256u>>>(d_ff2, d_ff1, N_img, MLP);
            ctx.linear(b.ff_out, d_ff1, d_proj, N_img);
            k_residual_gated<<<(N_img * D + 255u) / 256u, 256u>>>(d_img, d_proj, d_mi + 5u * D, N_img, D);

            k_layernorm_mod<<<L_txt, 256u>>>(d_txt, nullptr, nullptr, d_mt + 4u * D, d_mt + 3u * D, d_norm_txt, L_txt, D, 1e-6f);
            ctx.linear(b.ffc_in, d_norm_txt, d_ff2, L_txt);
            k_flux2_swiglu_split<<<(L_txt * MLP + 255u) / 256u, 256u>>>(d_ff2, d_ff1, L_txt, MLP);
            ctx.linear(b.ffc_out, d_ff1, d_proj, L_txt);
            k_residual_gated<<<(L_txt * D + 255u) / 256u, 256u>>>(d_txt, d_proj, d_mt + 5u * D, L_txt, D);
        }

        /* Concatenate [txt, img] -> d_all [S_tot, D] for 20 Single-Stream Blocks */
        cudaMemcpy(d_all, d_txt, static_cast<size_t>(L_txt) * D * 4, cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_all + static_cast<size_t>(L_txt) * D, d_img, static_cast<size_t>(N_img) * D * 4, cudaMemcpyDeviceToDevice);

        const uint32_t SNG_STRIDE = 3u * D + 2u * MLP;
        for (uint32_t bi = 0; bi < 20u; ++bi) {
            const auto& b = sng[bi];
            k_layernorm_mod<<<S_tot, 256u>>>(d_all, nullptr, nullptr, d_ms + D, d_ms + 0, d_norm_img, S_tot, D, 1e-6f);
            ctx.linear(b.qkv_mlp, d_norm_img, d_sng_proj, S_tot);
            k_slice_cols<<<(S_tot * D + 255u) / 256u, 256u>>>(d_sng_proj, d_q, S_tot, SNG_STRIDE, 0u, D);
            k_slice_cols<<<(S_tot * D + 255u) / 256u, 256u>>>(d_sng_proj, d_k, S_tot, SNG_STRIDE, D, D);
            k_slice_cols<<<(S_tot * D + 255u) / 256u, 256u>>>(d_sng_proj, d_v, S_tot, SNG_STRIDE, 2u * D, D);
            k_slice_cols<<<(S_tot * 2u * MLP + 255u) / 256u, 256u>>>(d_sng_proj, d_ff2, S_tot, SNG_STRIDE, 3u * D, 2u * MLP);

            run_head_rmsnorm(d_q, b.nq, S_tot, NH, HD, 1e-6f);
            run_head_rmsnorm(d_k, b.nk, S_tot, NH, HD, 1e-6f);
            run_rope_pairs(d_q, d_cos, d_sin, S_tot, NH, HD);
            run_rope_pairs(d_k, d_cos, d_sin, S_tot, NH, HD);
            run_sdpa_general(d_q, d_k, d_v, d_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);
            k_flux2_swiglu_split<<<(S_tot * MLP + 255u) / 256u, 256u>>>(d_ff2, d_ff1, S_tot, MLP);

            k_concat_cols<<<(S_tot * (D + MLP) + 255u) / 256u, 256u>>>(d_att, D, d_ff1, MLP, d_cat, S_tot);
            ctx.linear(b.to_out, d_cat, d_proj, S_tot);
            k_residual_gated<<<(S_tot * D + 255u) / 256u, 256u>>>(d_all, d_proj, d_ms + 2u * D, S_tot, D);
        }

        /* AdaLayerNormContinuous: chunk(norm_out.linear(silu(temb)), 2) -> (scale, shift)! */
        const float* d_tgt_out = d_all + static_cast<size_t>(L_txt) * D;
        k_layernorm_mod<<<N_tgt, 256u>>>(d_tgt_out, nullptr, nullptr, d_mo + 0, d_mo + D, d_norm_img, N_tgt, D, 1e-6f);
        ctx.linear(proj_out, d_norm_img, d_vout, N_tgt);
        cudaMemcpy(v_pred.data(), d_vout, v_pred.size() * 4, cudaMemcpyDeviceToHost);

        float dt = sig_nxt - sig;
        for (size_t i = 0; i < lat.size(); ++i) lat[i] += dt * v_pred[i];
    }
    cudaDeviceSynchronize();
    double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

    /* Free DiT GPU memory before VAE decode */
    x_emb.free_gpu(); ctx_emb.free_gpu(); t_lin1.free_gpu(); t_lin2.free_gpu();
    mod_img.free_gpu(); mod_txt.free_gpu(); mod_sng.free_gpu(); norm_out_lin.free_gpu(); proj_out.free_gpu();
    for (auto& b : dbl) {
        b.to_q.free_gpu(); b.to_k.free_gpu(); b.to_v.free_gpu(); b.to_out.free_gpu();
        b.add_q.free_gpu(); b.add_k.free_gpu(); b.add_v.free_gpu(); b.to_add_out.free_gpu();
        b.ff_in.free_gpu(); b.ff_out.free_gpu(); b.ffc_in.free_gpu(); b.ffc_out.free_gpu();
        cudaFree(b.nq); cudaFree(b.nk); cudaFree(b.naq); cudaFree(b.nak);
    }
    for (auto& b : sng) { b.qkv_mlp.free_gpu(); b.to_out.free_gpu(); cudaFree(b.nq); cudaFree(b.nk); }
    cudaFree(d_txt_7680); cudaFree(d_cos); cudaFree(d_sin);
    cudaFree(d_lat_in); cudaFree(d_img); cudaFree(d_txt); cudaFree(d_all); cudaFree(d_norm_img); cudaFree(d_norm_txt);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_att); cudaFree(d_proj);
    cudaFree(d_ff2); cudaFree(d_ff1); cudaFree(d_sng_proj); cudaFree(d_cat);
    cudaFree(d_t256); cudaFree(d_temb); cudaFree(d_tsilu); cudaFree(d_mi); cudaFree(d_mt); cudaFree(d_ms); cudaFree(d_mo); cudaFree(d_vout);

    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_flux2_vae_decode(ctx, vae_path, lat, H_img, W_img, out_rgb, vae_dec_ms)) {
        std::fprintf(stderr, "FLUX.2 VAE decode failed\n");
        return 1;
    }

    /* Compute finite/mean/std/edit-delta statistics & write output */
    double sum = 0.0, sq = 0.0, edit_l1 = 0.0;
    size_t finite_cnt = 0;
    for (size_t i = 0; i < out_rgb.size(); ++i) {
        float v = out_rgb[i];
        if (std::isfinite(v)) ++finite_cnt;
        sum += v;
        sq += static_cast<double>(v) * v;
        if (is_edit) edit_l1 += std::fabs(v - ref_rgb[i]);
    }
    double mean = sum / static_cast<double>(out_rgb.size());
    double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(out_rgb.size()) - mean * mean));
    double edit_mae = is_edit ? (edit_l1 / static_cast<double>(out_rgb.size())) : 0.0;

    if (!out_path.empty()) {
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (f) { std::fwrite(out_rgb.data(), 4, out_rgb.size(), f); std::fclose(f); }
    }

    std::printf("DIFF_RESULT engine=CUDA pipeline=flux2 mode=%s quant=%s res=%ux%u steps=%u wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae_enc_ms=%.1f vae_dec_ms=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f edit_mae=%.4f\n",
                mode.c_str(), qlabel, W_img, H_img, steps, static_cast<double>(dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_enc_ms, vae_dec_ms,
                finite_cnt, out_rgb.size(), mean, stdv, edit_mae);
    return (finite_cnt == out_rgb.size() && stdv > 0.01) ? 0 : 2;
}

/* ============================================================================
 * 8. Pipeline 2: Wan 2.1 T2V 1.3B (UMT5-XXL FP8 + WanDiT + WanVAE3D)
 * ============================================================================ */
static uint32_t t5_rel_bucket_bidir(int32_t rel_pos) {
    uint32_t num_buckets = 16u; /* 32 // 2 */
    uint32_t ret = (rel_pos > 0) ? num_buckets : 0u;
    uint32_t rp = static_cast<uint32_t>(std::abs(rel_pos));
    uint32_t max_exact = 8u; /* 16 // 2 */
    if (rp < max_exact) return ret + rp;
    double lr = std::log(static_cast<double>(rp) / static_cast<double>(max_exact)) /
                std::log(128.0 / static_cast<double>(max_exact)) * static_cast<double>(num_buckets - max_exact);
    uint32_t b = max_exact + static_cast<uint32_t>(lr);
    if (b >= num_buckets) b = num_buckets - 1u;
    return ret + b;
}

static bool run_umt5_xxl_encoder(
    DiffGpuCtx& ctx, const std::string& t5_path, const std::vector<int32_t>& valid_ids,
    uint32_t L_txt, float* d_ctx_4096, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    cudaMemset(d_ctx_4096, 0, static_cast<size_t>(L_txt) * 4096u * 4);
    if (t5_path.empty()) {
        /* Deterministic structured prompt embedding fallback if --text-encoder omitted */
        DetRng crng(1337ULL + (valid_ids.empty() ? 0ULL : static_cast<uint64_t>(valid_ids[0])));
        uint32_t nv = std::min<uint32_t>(L_txt, std::max<uint32_t>(8u, static_cast<uint32_t>(valid_ids.size())));
        std::vector<float> h(static_cast<size_t>(nv) * 4096u);
        crng.fill_randn(h.data(), h.size());
        for (auto& v : h) v *= 0.15f;
        cudaMemcpy(d_ctx_4096, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        te_ms = 0.1;
        return true;
    }
    SafetensorStore st;
    if (!st.index_path(t5_path)) return false;
    const uint32_t V = 256384u, H = 4096u, NH = 64u, HD = 64u, FF = 10240u;
    uint32_t S = std::min<uint32_t>(L_txt, std::max<uint32_t>(1u, static_cast<uint32_t>(valid_ids.size())));
    size_t tb = 0;

    /* Read only the S needed rows of token_embedding.weight [256384, 4096] directly from disk! */
    const TensorEntry* te_emb = st.get("token_embedding.weight");
    if (!te_emb) te_emb = st.get("shared.weight");
    if (!te_emb) return false;
    std::vector<float> h_x(static_cast<size_t>(S) * H, 0.0f);
    {
        int fd = open(te_emb->file.c_str(), O_RDONLY);
        if (fd < 0) return false;
        size_t elem_sz = (te_emb->dtype == "F32") ? 4u : 2u;
        std::vector<uint8_t> row_raw(H * elem_sz);
        for (uint32_t m = 0; m < S; ++m) {
            uint32_t id = static_cast<uint32_t>(std::max(0, std::min<int32_t>(static_cast<int32_t>(V - 1u), valid_ids[m])));
            uint64_t roff = te_emb->off + static_cast<uint64_t>(id) * H * elem_sz;
            if (pread(fd, row_raw.data(), row_raw.size(), static_cast<off_t>(roff)) != static_cast<ssize_t>(row_raw.size())) {
                close(fd); return false;
            }
            for (uint32_t c = 0; c < H; ++c) h_x[static_cast<size_t>(m) * H + c] = host_elem_to_f32(row_raw.data(), te_emb->dtype, c);
        }
        close(fd);
    }

    float *d_x = nullptr, *d_n = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_att = nullptr;
    float *d_o = nullptr, *d_g = nullptr, *d_u = nullptr, *d_rb = nullptr;
    cudaMalloc(&d_x,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_n,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_q,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_k,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_v,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_att, static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_o,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_g,   static_cast<size_t>(S) * FF * 4);
    cudaMalloc(&d_u,   static_cast<size_t>(S) * FF * 4);
    cudaMalloc(&d_rb,  static_cast<size_t>(S) * S * NH * 4);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice);

    for (uint32_t li = 0; li < 24u; ++li) {
        std::string bp = "blocks." + std::to_string(li);
        float *n1 = nullptr, *n2 = nullptr, *pe = nullptr;
        load_vec_f32_gpu(st, bp + ".norm1.weight", &n1, tb);
        load_vec_f32_gpu(st, bp + ".norm2.weight", &n2, tb);
        load_vec_f32_gpu(st, bp + ".pos_embedding.embedding.weight", &pe, tb);
        if (pe) {
            std::vector<float> h_pe(32u * NH), h_rb(static_cast<size_t>(S) * S * NH);
            cudaMemcpy(h_pe.data(), pe, 32u * NH * 4, cudaMemcpyDeviceToHost);
            for (uint32_t q = 0; q < S; ++q) {
                for (uint32_t k = 0; k < S; ++k) {
                    uint32_t bkt = t5_rel_bucket_bidir(static_cast<int32_t>(k) - static_cast<int32_t>(q));
                    std::memcpy(&h_rb[(static_cast<size_t>(q) * S + k) * NH], &h_pe[bkt * NH], NH * 4);
                }
            }
            cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * 4, cudaMemcpyHostToDevice);
        }

        DiffLinear q_l, k_l, v_l, o_l, g_l, u_l, d_l;
        load_diff_linear(st, bp + ".attn.q", H, H, q_l, tb);
        load_diff_linear(st, bp + ".attn.k", H, H, k_l, tb);
        load_diff_linear(st, bp + ".attn.v", H, H, v_l, tb);
        load_diff_linear(st, bp + ".attn.o", H, H, o_l, tb);
        load_diff_linear(st, bp + ".ffn.gate.0", FF, H, g_l, tb);
        load_diff_linear(st, bp + ".ffn.fc1",    FF, H, u_l, tb);
        load_diff_linear(st, bp + ".ffn.fc2",    H, FF, d_l, tb);

        k_rmsnorm_rows<<<S, 256u>>>(d_x, n1, d_n, S, H, 1e-6f);
        ctx.linear(q_l, d_n, d_q, S);
        ctx.linear(k_l, d_n, d_k, S);
        ctx.linear(v_l, d_n, d_v, S);
        /* Note: UMT5 scaling = 1.0f! */
        k_sdpa_general<<<dim3(NH, S), 32u>>>(d_q, d_k, d_v, d_rb, d_att, S, S, S, NH, NH, HD, 1.0f, 0u);
        ctx.linear(o_l, d_att, d_o, S);
        k_residual_gated<<<(S * H + 255u) / 256u, 256u>>>(d_x, d_o, nullptr, S, H);

        k_rmsnorm_rows<<<S, 256u>>>(d_x, n2, d_n, S, H, 1e-6f);
        ctx.linear(g_l, d_n, d_g, S);
        ctx.linear(u_l, d_n, d_u, S);
        k_elem_act_pair<<<(S * FF + 255u) / 256u, 256u>>>(d_g, d_u, d_g, static_cast<size_t>(S) * FF, 1u);
        ctx.linear(d_l, d_g, d_o, S);
        k_residual_gated<<<(S * H + 255u) / 256u, 256u>>>(d_x, d_o, nullptr, S, H);

        cudaFree(n1); cudaFree(n2); if (pe) cudaFree(pe);
        q_l.free_gpu(); k_l.free_gpu(); v_l.free_gpu(); o_l.free_gpu();
        g_l.free_gpu(); u_l.free_gpu(); d_l.free_gpu();
    }
    float* fn = nullptr;
    load_vec_f32_gpu(st, "norm.weight", &fn, tb);
    k_rmsnorm_rows<<<S, 256u>>>(d_x, fn, d_ctx_4096, S, H, 1e-6f); /* rows S..L_txt-1 stay 0.0f per WanPipeline! */
    if (fn) cudaFree(fn);
    cudaFree(d_x); cudaFree(d_n); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_att);
    cudaFree(d_o); cudaFree(d_g); cudaFree(d_u); cudaFree(d_rb);
    cudaDeviceSynchronize();
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

static void run_wan_resblock3d(
    DiffGpuCtx& ctx, const SafetensorStore& st, const std::string& p,
    const float* d_x, float* d_y, float* d_t1, float* d_t2,
    uint32_t& C_cur, uint32_t T, uint32_t H, uint32_t W, size_t& tb)
{
    DiffConv3d c1, c2, sc;
    load_conv3d(st, p + ".residual.2", c1, tb);
    load_conv3d(st, p + ".residual.6", c2, tb);
    float *g1 = nullptr, *g2 = nullptr;
    load_vec_f32_gpu(st, p + ".residual.0.gamma", &g1, tb);
    load_vec_f32_gpu(st, p + ".residual.3.gamma", &g2, tb);
    size_t S = static_cast<size_t>(T) * H * W;

    k_wan_rmsnorm_cs<<<static_cast<uint32_t>((S + 255u) / 256u), 256u>>>(d_x, g1, d_t1, c1.C_in, S, 1u);
    run_causal_conv3d(ctx, c1, d_t1, d_t2, T, H, W, 1, 1, 0u);
    k_wan_rmsnorm_cs<<<static_cast<uint32_t>((S + 255u) / 256u), 256u>>>(d_t2, g2, d_t1, c2.C_in, S, 1u);
    run_causal_conv3d(ctx, c2, d_t1, d_t2, T, H, W, 1, 1, 0u);

    if (st.has(p + ".shortcut.weight")) {
        load_conv3d(st, p + ".shortcut", sc, tb);
        run_causal_conv3d(ctx, sc, d_x, d_y, T, H, W, 0, 0, 0u);
        sc.lin.free_gpu();
    } else {
        cudaMemcpy(d_y, d_x, static_cast<size_t>(c2.C_out) * S * 4, cudaMemcpyDeviceToDevice);
    }
    k_residual_gated<<<static_cast<uint32_t>((static_cast<size_t>(c2.C_out) * S + 255u) / 256u), 256u>>>(
        d_y, d_t2, nullptr, c2.C_out, static_cast<uint32_t>(S));
    C_cur = c2.C_out;
    cudaFree(g1); cudaFree(g2);
    c1.lin.free_gpu(); c2.lin.free_gpu();
}

static bool run_wan_vae3d_decode(
    DiffGpuCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_cthw,
    uint32_t T_lat, uint32_t H_lat, uint32_t W_lat, std::vector<float>& out_vid_thwc, double& vae_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(vae_path)) return false;
    size_t tb = 0;

    static const float kWanMean[16] = {
        -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
         0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f
    };
    static const float kWanStd[16] = {
        2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
        3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f
    };
    uint32_t T = T_lat, H = H_lat, W = W_lat;
    std::vector<float> z_unnorm(lat_cthw.size());
    size_t THW0 = static_cast<size_t>(T) * H * W;
    for (uint32_t c = 0; c < 16u; ++c) {
        for (size_t i = 0; i < THW0; ++i) {
            z_unnorm[c * THW0 + i] = lat_cthw[c * THW0 + i] * kWanStd[c] + kWanMean[c];
        }
    }

    uint32_t T_max = 1u + 4u * (T_lat - 1u);
    uint32_t H_max = H_lat * 8u, W_max = W_lat * 8u;
    size_t max_el = static_cast<size_t>(384u) * T_max * (H_lat * 4u) * (W_lat * 4u);
    max_el = std::max(max_el, static_cast<size_t>(192u) * T_max * H_max * W_max);
    float *d_a = nullptr, *d_b = nullptr, *d_t1 = nullptr, *d_t2 = nullptr;
    cudaMalloc(&d_a,  max_el * 4);
    cudaMalloc(&d_b,  max_el * 4);
    cudaMalloc(&d_t1, max_el * 4);
    cudaMalloc(&d_t2, max_el * 4);
    cudaMemcpy(d_a, z_unnorm.data(), z_unnorm.size() * 4, cudaMemcpyHostToDevice);

    DiffConv3d conv2, dec_conv1;
    load_conv3d(st, "conv2", conv2, tb);
    load_conv3d(st, "decoder.conv1", dec_conv1, tb);
    run_causal_conv3d(ctx, conv2, d_a, d_b, T, H, W, 0, 0, 0u);
    run_causal_conv3d(ctx, dec_conv1, d_b, d_a, T, H, W, 1, 1, 0u);
    conv2.lin.free_gpu(); dec_conv1.lin.free_gpu();
    uint32_t C = 384u;

    /* Middle block 0, 1 (spatial per-frame self-attention), 2 */
    run_wan_resblock3d(ctx, st, "decoder.middle.0", d_a, d_b, d_t1, d_t2, C, T, H, W, tb);
    std::swap(d_a, d_b);
    {
        float* mg = nullptr;
        load_vec_f32_gpu(st, "decoder.middle.1.norm.gamma", &mg, tb);
        DiffConv2d qkv_c, proj_c;
        load_conv2d(st, "decoder.middle.1.to_qkv", qkv_c, tb);
        load_conv2d(st, "decoder.middle.1.proj",   proj_c, tb);
        uint32_t HW = H * W;
        std::vector<float> h_vol(static_cast<size_t>(C) * T * HW);
        cudaMemcpy(h_vol.data(), d_a, h_vol.size() * 4, cudaMemcpyDeviceToHost);
        float *d_fr = nullptr, *d_fn = nullptr, *d_qkv = nullptr, *d_qkv_t = nullptr, *d_att = nullptr;
        cudaMalloc(&d_fr,    static_cast<size_t>(C) * HW * 4);
        cudaMalloc(&d_fn,    static_cast<size_t>(C) * HW * 4);
        cudaMalloc(&d_qkv,   static_cast<size_t>(3u * C) * HW * 4);
        cudaMalloc(&d_qkv_t, static_cast<size_t>(HW) * (3u * C) * 4);
        cudaMalloc(&d_att,   static_cast<size_t>(HW) * C * 4);
        std::vector<float> h_fr(static_cast<size_t>(C) * HW);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < C; ++c) {
                std::memcpy(&h_fr[static_cast<size_t>(c) * HW], &h_vol[(static_cast<size_t>(c) * T + t) * HW], HW * 4);
            }
            cudaMemcpy(d_fr, h_fr.data(), h_fr.size() * 4, cudaMemcpyHostToDevice);
            k_wan_rmsnorm_cs<<<(HW + 255u) / 256u, 256u>>>(d_fr, mg, d_fn, C, HW, 0u);
            run_conv2d(ctx, qkv_c, d_fn, d_qkv, H, W, 0, 0, 0, 0, 1u); /* [3*C, HW] */
            k_transpose_2d<<<(3u * C * HW + 255u) / 256u, 256u>>>(d_qkv, d_qkv_t, 3u * C, HW); /* [HW, 3*C] */
            float *d_q = d_qkv, *d_k = d_qkv + static_cast<size_t>(HW) * C, *d_v = d_qkv + static_cast<size_t>(HW) * 2u * C;
            k_slice_cols<<<(HW * C + 255u) / 256u, 256u>>>(d_qkv_t, d_q, HW, 3u * C, 0u, C);
            k_slice_cols<<<(HW * C + 255u) / 256u, 256u>>>(d_qkv_t, d_k, HW, 3u * C, C, C);
            k_slice_cols<<<(HW * C + 255u) / 256u, 256u>>>(d_qkv_t, d_v, HW, 3u * C, 2u * C, C);
            run_vae_sdpa(d_q, d_k, d_v, d_att, HW, C);
            k_transpose_2d<<<(HW * C + 255u) / 256u, 256u>>>(d_att, d_fn, HW, C); /* [C, HW] */
            run_conv2d(ctx, proj_c, d_fn, d_q, H, W, 0, 0, 0, 0, 1u);
            k_residual_gated<<<(C * HW + 255u) / 256u, 256u>>>(d_fr, d_q, nullptr, C, HW);
            cudaMemcpy(h_fr.data(), d_fr, h_fr.size() * 4, cudaMemcpyDeviceToHost);
            for (uint32_t c = 0; c < C; ++c) {
                std::memcpy(&h_vol[(static_cast<size_t>(c) * T + t) * HW], &h_fr[static_cast<size_t>(c) * HW], HW * 4);
            }
        }
        cudaMemcpy(d_a, h_vol.data(), h_vol.size() * 4, cudaMemcpyHostToDevice);
        cudaFree(mg); qkv_c.lin.free_gpu(); proj_c.lin.free_gpu();
        cudaFree(d_fr); cudaFree(d_fn); cudaFree(d_qkv); cudaFree(d_qkv_t); cudaFree(d_att);
    }
    run_wan_resblock3d(ctx, st, "decoder.middle.2", d_a, d_b, d_t1, d_t2, C, T, H, W, tb);
    std::swap(d_a, d_b);

    /* decoder.upsamples.0..14 */
    for (uint32_t ui = 0; ui < 15u; ++ui) {
        std::string up = "decoder.upsamples." + std::to_string(ui);
        if (st.has(up + ".residual.2.weight")) {
            run_wan_resblock3d(ctx, st, up, d_a, d_b, d_t1, d_t2, C, T, H, W, tb);
            std::swap(d_a, d_b);
        } else if (st.has(up + ".resample.1.weight")) {
            /* upsample3d (if time_conv exists) or upsample2d */
            uint32_t HW = H * W;
            if (st.has(up + ".time_conv.weight") && T > 1u) {
                DiffConv3d tc;
                load_conv3d(st, up + ".time_conv", tc, tb);
                /* Exact chunked AutoencoderKLWan equivalence: frame 0 bypasses time_conv; frames 1..T-1 causal-pad from t_min=1! */
                uint32_t T_rest = T - 1u;
                run_causal_conv3d(ctx, tc, d_a, d_t1, T, H, W, 0, 0, 1u); /* d_t1: [2*C, T_rest, H, W] */
                tc.lin.free_gpu();
                uint32_t T_new = 1u + 2u * T_rest;
                std::vector<float> h_in(static_cast<size_t>(C) * T * HW);
                std::vector<float> h_tc(static_cast<size_t>(2u * C) * T_rest * HW);
                std::vector<float> h_out(static_cast<size_t>(C) * T_new * HW);
                cudaMemcpy(h_in.data(), d_a,  h_in.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_tc.data(), d_t1, h_tc.size() * 4, cudaMemcpyDeviceToHost);
                for (uint32_t c = 0; c < C; ++c) {
                    std::memcpy(&h_out[static_cast<size_t>(c) * T_new * HW], &h_in[static_cast<size_t>(c) * T * HW], HW * 4);
                    for (uint32_t tr = 0; tr < T_rest; ++tr) {
                        std::memcpy(&h_out[(static_cast<size_t>(c) * T_new + 1u + 2u * tr) * HW],
                                    &h_tc[(static_cast<size_t>(c) * T_rest + tr) * HW], HW * 4);
                        std::memcpy(&h_out[(static_cast<size_t>(c) * T_new + 2u + 2u * tr) * HW],
                                    &h_tc[(static_cast<size_t>(C + c) * T_rest + tr) * HW], HW * 4);
                    }
                }
                T = T_new;
                cudaMemcpy(d_a, h_out.data(), h_out.size() * 4, cudaMemcpyHostToDevice);
            }
            /* Spatial 2x nearest upsample + resample.1 Conv2d per frame t in 0..T-1 */
            DiffConv2d rs2d;
            load_conv2d(st, up + ".resample.1", rs2d, tb);
            uint32_t H2 = H * 2u, W2 = W * 2u, HW2 = H2 * W2;
            uint32_t C_out = rs2d.C_out;
            std::vector<float> h_in(static_cast<size_t>(C) * T * H * W);
            std::vector<float> h_out(static_cast<size_t>(C_out) * T * HW2);
            cudaMemcpy(h_in.data(), d_a, h_in.size() * 4, cudaMemcpyDeviceToHost);
            std::vector<float> h_ft(static_cast<size_t>(C) * H * W), h_fo(static_cast<size_t>(C_out) * HW2);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t c = 0; c < C; ++c) {
                    std::memcpy(&h_ft[static_cast<size_t>(c) * H * W], &h_in[(static_cast<size_t>(c) * T + t) * H * W], H * W * 4);
                }
                cudaMemcpy(d_t1, h_ft.data(), h_ft.size() * 4, cudaMemcpyHostToDevice);
                size_t up_n = static_cast<size_t>(C) * HW2;
                k_upsample_nearest2x<<<static_cast<uint32_t>((up_n + 255u) / 256u), 256u>>>(d_t1, d_t2, C, H, W);
                run_conv2d(ctx, rs2d, d_t2, d_t1, H2, W2, 1, 1, 1, 1, 1u);
                cudaMemcpy(h_fo.data(), d_t1, h_fo.size() * 4, cudaMemcpyDeviceToHost);
                for (uint32_t c = 0; c < C_out; ++c) {
                    std::memcpy(&h_out[(static_cast<size_t>(c) * T + t) * HW2], &h_fo[static_cast<size_t>(c) * HW2], HW2 * 4);
                }
            }
            rs2d.lin.free_gpu();
            C = C_out; H = H2; W = W2;
            cudaMemcpy(d_a, h_out.data(), h_out.size() * 4, cudaMemcpyHostToDevice);
        }
    }

    float* hg = nullptr;
    load_vec_f32_gpu(st, "decoder.head.0.gamma", &hg, tb);
    size_t S_fin = static_cast<size_t>(T) * H * W;
    k_wan_rmsnorm_cs<<<static_cast<uint32_t>((S_fin + 255u) / 256u), 256u>>>(d_a, hg, d_b, C, S_fin, 1u);
    DiffConv3d head_c;
    load_conv3d(st, "decoder.head.2", head_c, tb);
    run_causal_conv3d(ctx, head_c, d_b, d_a, T, H, W, 1, 1, 0u);
    cudaFree(hg); head_c.lin.free_gpu();

    std::vector<float> cthw(3ULL * S_fin);
    cudaMemcpy(cthw.data(), d_a, cthw.size() * 4, cudaMemcpyDeviceToHost);
    out_vid_thwc.resize(S_fin * 3u);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                size_t si = (static_cast<size_t>(t) * H + y) * W + x;
                for (uint32_t c = 0; c < 3u; ++c) {
                    float v = std::max(-1.0f, std::min(1.0f, cthw[c * S_fin + si])) * 0.5f + 0.5f;
                    out_vid_thwc[si * 3u + c] = v;
                }
            }
        }
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_t1); cudaFree(d_t2);
    cudaDeviceSynchronize();
    vae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

struct WanBlock {
    DiffLinear sq, sk, sv, so;
    float *snq = nullptr, *snk = nullptr;
    float *n3_w = nullptr, *n3_b = nullptr;
    DiffLinear cq, ck, cv, co;
    float *cnq = nullptr, *cnk = nullptr;
    DiffLinear ffn0, ffn2;
    float* mod = nullptr; /* [6, 1536] */
};

static int run_wan_pipeline(
    DiffGpuCtx& ctx, const std::string& dit_path, const std::string& t5_path,
    const std::string& vae_path, const std::vector<int32_t>& tok_ids, uint32_t L_txt,
    uint32_t num_frames, uint32_t H_vid, uint32_t W_vid, uint32_t steps, float flow_shift,
    uint64_t seed, const std::string& requant, const std::string& out_path)
{
    const uint32_t D = 1536u, NH = 12u, HD = 128u, FFN = 8960u;
    const uint32_t T_lat = (num_frames > 1u) ? ((num_frames - 1u) / 4u + 1u) : 1u;
    const uint32_t H_lat = H_vid / 8u, W_lat = W_vid / 8u;
    const uint32_t Hp = H_lat / 2u, Wp = W_lat / 2u, N_vid = T_lat * Hp * Wp;

    /* 1. UMT5-XXL FP8 Text Encoder -> [L_txt, 4096] */
    float* d_txt_4096 = nullptr;
    cudaMalloc(&d_txt_4096, static_cast<size_t>(L_txt) * 4096u * 4);
    double te_ms = 0.0;
    if (!run_umt5_xxl_encoder(ctx, t5_path, tok_ids, L_txt, d_txt_4096, te_ms)) {
        std::fprintf(stderr, "UMT5 encoder failed\n");
        return 1;
    }

    /* 2. Load WanTransformer3DModel (30 blocks) */
    auto tl0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(dit_path)) { std::fprintf(stderr, "Cannot open Wan DiT %s\n", dit_path.c_str()); return 1; }
    size_t dit_bytes = 0;

    DiffLinear patch_emb, t_emb0, t_emb2, t_proj1, txt_emb0, txt_emb2, head_lin;
    float* head_mod = nullptr;
    load_diff_linear(st, "patch_embedding", D, 64u, patch_emb, dit_bytes, "none");
    load_diff_linear(st, "time_embedding.0", D, 256u, t_emb0, dit_bytes, "none");
    load_diff_linear(st, "time_embedding.2", D, D,    t_emb2, dit_bytes, "none");
    load_diff_linear(st, "time_projection.1", 6u * D, D, t_proj1, dit_bytes, "none");
    load_diff_linear(st, "text_embedding.0", D, 4096u, txt_emb0, dit_bytes, requant);
    load_diff_linear(st, "text_embedding.2", D, D,     txt_emb2, dit_bytes, requant);
    load_diff_linear(st, "head.head", 64u, D, head_lin, dit_bytes, "none");
    load_vec_f32_gpu(st, "head.modulation", &head_mod, dit_bytes);

    std::vector<WanBlock> blks(30);
    for (uint32_t i = 0; i < 30u; ++i) {
        std::string bp = "blocks." + std::to_string(i);
        load_diff_linear(st, bp + ".self_attn.q", D, D, blks[i].sq, dit_bytes, requant);
        load_diff_linear(st, bp + ".self_attn.k", D, D, blks[i].sk, dit_bytes, requant);
        load_diff_linear(st, bp + ".self_attn.v", D, D, blks[i].sv, dit_bytes, requant);
        load_diff_linear(st, bp + ".self_attn.o", D, D, blks[i].so, dit_bytes, requant);
        load_vec_f32_gpu(st, bp + ".self_attn.norm_q.weight", &blks[i].snq, dit_bytes);
        load_vec_f32_gpu(st, bp + ".self_attn.norm_k.weight", &blks[i].snk, dit_bytes);
        load_vec_f32_gpu(st, bp + ".norm3.weight", &blks[i].n3_w, dit_bytes);
        load_vec_f32_gpu(st, bp + ".norm3.bias",   &blks[i].n3_b, dit_bytes);
        load_diff_linear(st, bp + ".cross_attn.q", D, D, blks[i].cq, dit_bytes, requant);
        load_diff_linear(st, bp + ".cross_attn.k", D, D, blks[i].ck, dit_bytes, requant);
        load_diff_linear(st, bp + ".cross_attn.v", D, D, blks[i].cv, dit_bytes, requant);
        load_diff_linear(st, bp + ".cross_attn.o", D, D, blks[i].co, dit_bytes, requant);
        load_vec_f32_gpu(st, bp + ".cross_attn.norm_q.weight", &blks[i].cnq, dit_bytes);
        load_vec_f32_gpu(st, bp + ".cross_attn.norm_k.weight", &blks[i].cnk, dit_bytes);
        load_diff_linear(st, bp + ".ffn.0", FFN, D, blks[i].ffn0, dit_bytes, requant);
        load_diff_linear(st, bp + ".ffn.2", D, FFN, blks[i].ffn2, dit_bytes, requant);
        load_vec_f32_gpu(st, bp + ".modulation", &blks[i].mod, dit_bytes);
    }
    double dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    const char* qlabel = weight_kind_str(blks[0].ffn0.kind, blks[0].ffn0.bits);

    /* 3. Build 3D RoPE [N_vid, 64 pairs] (axes=(44, 42, 42), theta=10000.0) */
    std::vector<std::vector<float>> coords(N_vid, std::vector<float>(3, 0.0f));
    for (uint32_t t = 0; t < T_lat; ++t) {
        for (uint32_t y = 0; y < Hp; ++y) {
            for (uint32_t x = 0; x < Wp; ++x) {
                coords[(t * Hp + y) * Wp + x] = { static_cast<float>(t), static_cast<float>(y), static_cast<float>(x) };
            }
        }
    }
    std::vector<float> h_cos, h_sin;
    host_build_nd_rope(coords, { 44u, 42u, 42u }, 10000.0, h_cos, h_sin);
    float *d_cos = nullptr, *d_sin = nullptr;
    cudaMalloc(&d_cos, h_cos.size() * 4); cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_sin, h_sin.size() * 4); cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice);

    /* Pre-project text conditioning ctx = text_embedding.2(gelu_tanh(text_embedding.0(txt_4096))) */
    float *d_ctx = nullptr, *d_ctx_tmp = nullptr;
    cudaMalloc(&d_ctx,     static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_ctx_tmp, static_cast<size_t>(L_txt) * D * 4);
    ctx.linear(txt_emb0, d_txt_4096, d_ctx_tmp, L_txt);
    k_unary_act<<<(L_txt * D + 255u) / 256u, 256u>>>(d_ctx_tmp, static_cast<size_t>(L_txt) * D, 1u);
    ctx.linear(txt_emb2, d_ctx_tmp, d_ctx, L_txt);
    cudaFree(d_ctx_tmp); cudaFree(d_txt_4096);

    /* 4. Initial Video Latents [16, T_lat, H_lat, W_lat] + FlowMatchEulerDiscreteScheduler (shift=flow_shift) */
    DetRng rng(seed);
    std::vector<float> lat_cthw(16ULL * T_lat * H_lat * W_lat);
    rng.fill_randn(lat_cthw.data(), lat_cthw.size());

    std::vector<float> sigmas(steps + 1);
    for (uint32_t i = 0; i < steps; ++i) {
        float raw = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        sigmas[i] = (flow_shift * raw) / (1.0f + (flow_shift - 1.0f) * raw);
    }
    sigmas[steps] = 0.0f;

    float *d_p64 = nullptr, *d_x = nullptr, *d_n = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_ck = nullptr, *d_cv = nullptr, *d_att = nullptr, *d_o = nullptr, *d_ff = nullptr;
    float *d_t256 = nullptr, *d_temb = nullptr, *d_tsilu = nullptr, *d_tproj = nullptr, *d_bmod = nullptr, *d_hmod = nullptr, *d_out64 = nullptr;
    cudaMalloc(&d_p64,   static_cast<size_t>(N_vid) * 64u * 4);
    cudaMalloc(&d_x,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_n,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_q,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_k,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_v,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_ck,    static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_cv,    static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_att,   static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_o,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_ff,    static_cast<size_t>(N_vid) * FFN * 4);
    cudaMalloc(&d_t256,  256 * 4);
    cudaMalloc(&d_temb,  D * 4);
    cudaMalloc(&d_tsilu, D * 4);
    cudaMalloc(&d_tproj, 6u * D * 4);
    cudaMalloc(&d_bmod,  6u * D * 4);
    cudaMalloc(&d_hmod,  2u * D * 4);
    cudaMalloc(&d_out64, static_cast<size_t>(N_vid) * 64u * 4);

    auto td0 = std::chrono::steady_clock::now();
    std::vector<float> h_p64(static_cast<size_t>(N_vid) * 64u), h_out64(static_cast<size_t>(N_vid) * 64u);
    for (uint32_t st_i = 0; st_i < steps; ++st_i) {
        float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
        /* Patchify [16, T_lat, H_lat, W_lat] -> [N_vid, 64] matching Conv3d [1536, 16, 1, 2, 2] (c outer, dh, dw inner) */
        for (uint32_t t = 0; t < T_lat; ++t) {
            for (uint32_t py = 0; py < Hp; ++py) {
                for (uint32_t px = 0; px < Wp; ++px) {
                    float* dst = h_p64.data() + static_cast<size_t>((t * Hp + py) * Wp + px) * 64u;
                    for (uint32_t c = 0; c < 16u; ++c) {
                        for (uint32_t dy = 0; dy < 2u; ++dy) {
                            for (uint32_t dx = 0; dx < 2u; ++dx) {
                                dst[c * 4u + dy * 2u + dx] = lat_cthw[((static_cast<size_t>(c) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)];
                            }
                        }
                    }
                }
            }
        }
        cudaMemcpy(d_p64, h_p64.data(), h_p64.size() * 4, cudaMemcpyHostToDevice);
        ctx.linear(patch_emb, d_p64, d_x, N_vid);

        float h_t256[256];
        host_timestep_sinusoidal_256(sig * 1000.0f, h_t256);
        cudaMemcpy(d_t256, h_t256, 256 * 4, cudaMemcpyHostToDevice);
        ctx.linear(t_emb0, d_t256, d_tsilu, 1u);
        k_unary_act<<<(D + 255u) / 256u, 256u>>>(d_tsilu, D, 0u);
        ctx.linear(t_emb2, d_tsilu, d_temb, 1u);
        cudaMemcpy(d_tsilu, d_temb, D * 4, cudaMemcpyDeviceToDevice);
        k_unary_act<<<(D + 255u) / 256u, 256u>>>(d_tsilu, D, 0u);
        ctx.linear(t_proj1, d_tsilu, d_tproj, 1u);

        for (uint32_t bi = 0; bi < 30u; ++bi) {
            const auto& b = blks[bi];
            cudaMemcpy(d_bmod, b.mod, 6u * D * 4, cudaMemcpyDeviceToDevice);
            k_residual_gated<<<(6u * D + 255u) / 256u, 256u>>>(d_bmod, d_tproj, nullptr, 6u, D);

            /* 1. Self-Attention (full-row RMSNorm(1536, 1e-6) + 3D RoPE) */
            k_layernorm_mod<<<N_vid, 256u>>>(d_x, nullptr, nullptr, d_bmod + D, d_bmod + 0, d_n, N_vid, D, 1e-6f);
            ctx.linear(b.sq, d_n, d_q, N_vid);
            ctx.linear(b.sk, d_n, d_k, N_vid);
            ctx.linear(b.sv, d_n, d_v, N_vid);
            k_rmsnorm_rows<<<N_vid, 256u>>>(d_q, b.snq, d_q, N_vid, D, 1e-6f);
            k_rmsnorm_rows<<<N_vid, 256u>>>(d_k, b.snk, d_k, N_vid, D, 1e-6f);
            run_rope_pairs(d_q, d_cos, d_sin, N_vid, NH, HD);
            run_rope_pairs(d_k, d_cos, d_sin, N_vid, NH, HD);
            run_sdpa_general(d_q, d_k, d_v, d_att, N_vid, N_vid, N_vid, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);
            ctx.linear(b.so, d_att, d_o, N_vid);
            k_residual_gated<<<(N_vid * D + 255u) / 256u, 256u>>>(d_x, d_o, d_bmod + 2u * D, N_vid, D);

            /* 2. Cross-Attention (affine norm3 + full-row RMSNorm on q & k) */
            k_layernorm_mod<<<N_vid, 256u>>>(d_x, b.n3_w, b.n3_b, nullptr, nullptr, d_n, N_vid, D, 1e-6f);
            ctx.linear(b.cq, d_n,   d_q,  N_vid);
            ctx.linear(b.ck, d_ctx, d_ck, L_txt);
            ctx.linear(b.cv, d_ctx, d_cv, L_txt);
            k_rmsnorm_rows<<<N_vid, 256u>>>(d_q,  b.cnq, d_q,  N_vid, D, 1e-6f);
            k_rmsnorm_rows<<<L_txt, 256u>>>(d_ck, b.cnk, d_ck, L_txt, D, 1e-6f);
            run_sdpa_general(d_q, d_ck, d_cv, d_att, N_vid, L_txt, L_txt, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);
            ctx.linear(b.co, d_att, d_o, N_vid);
            k_residual_gated<<<(N_vid * D + 255u) / 256u, 256u>>>(d_x, d_o, nullptr, N_vid, D);

            /* 3. FFN (gelu_tanh) */
            k_layernorm_mod<<<N_vid, 256u>>>(d_x, nullptr, nullptr, d_bmod + 4u * D, d_bmod + 3u * D, d_n, N_vid, D, 1e-6f);
            ctx.linear(b.ffn0, d_n, d_ff, N_vid);
            k_unary_act<<<(N_vid * FFN + 255u) / 256u, 256u>>>(d_ff, static_cast<size_t>(N_vid) * FFN, 1u);
            ctx.linear(b.ffn2, d_ff, d_o, N_vid);
            k_residual_gated<<<(N_vid * D + 255u) / 256u, 256u>>>(d_x, d_o, d_bmod + 5u * D, N_vid, D);
        }

        /* Head: (shift, scale) = head.modulation [2, D] + temb */
        cudaMemcpy(d_hmod, head_mod,     D * 4, cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_hmod + D, head_mod + D, D * 4, cudaMemcpyDeviceToDevice);
        k_residual_gated<<<(D + 255u) / 256u, 256u>>>(d_hmod,     d_temb, nullptr, 1u, D);
        k_residual_gated<<<(D + 255u) / 256u, 256u>>>(d_hmod + D, d_temb, nullptr, 1u, D);
        k_layernorm_mod<<<N_vid, 256u>>>(d_x, nullptr, nullptr, d_hmod + D, d_hmod + 0, d_n, N_vid, D, 1e-6f);
        ctx.linear(head_lin, d_n, d_out64, N_vid);
        cudaMemcpy(h_out64.data(), d_out64, h_out64.size() * 4, cudaMemcpyDeviceToHost);

        /* Unpatchify [N_vid, 64] where 64 = (p_t=1, p_h=2, p_w=2, C=16) -> ((dy*2 + dx)*16 + c)! */
        float dt = sig_nxt - sig;
        for (uint32_t t = 0; t < T_lat; ++t) {
            for (uint32_t py = 0; py < Hp; ++py) {
                for (uint32_t px = 0; px < Wp; ++px) {
                    const float* src = h_out64.data() + static_cast<size_t>((t * Hp + py) * Wp + px) * 64u;
                    for (uint32_t dy = 0; dy < 2u; ++dy) {
                        for (uint32_t dx = 0; dx < 2u; ++dx) {
                            for (uint32_t c = 0; c < 16u; ++c) {
                                float v = src[(dy * 2u + dx) * 16u + c];
                                lat_cthw[((static_cast<size_t>(c) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)] += dt * v;
                            }
                        }
                    }
                }
            }
        }
    }
    cudaDeviceSynchronize();
    double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

    /* Free DiT weights before 3D Video VAE decode */
    patch_emb.free_gpu(); t_emb0.free_gpu(); t_emb2.free_gpu(); t_proj1.free_gpu();
    txt_emb0.free_gpu(); txt_emb2.free_gpu(); head_lin.free_gpu(); cudaFree(head_mod);
    for (auto& b : blks) {
        b.sq.free_gpu(); b.sk.free_gpu(); b.sv.free_gpu(); b.so.free_gpu();
        b.cq.free_gpu(); b.ck.free_gpu(); b.cv.free_gpu(); b.co.free_gpu();
        b.ffn0.free_gpu(); b.ffn2.free_gpu();
        cudaFree(b.snq); cudaFree(b.snk); cudaFree(b.n3_w); cudaFree(b.n3_b);
        cudaFree(b.cnq); cudaFree(b.cnk); cudaFree(b.mod);
    }
    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_ctx);
    cudaFree(d_p64); cudaFree(d_x); cudaFree(d_n); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_ck); cudaFree(d_cv); cudaFree(d_att); cudaFree(d_o); cudaFree(d_ff);
    cudaFree(d_t256); cudaFree(d_temb); cudaFree(d_tsilu); cudaFree(d_tproj); cudaFree(d_bmod); cudaFree(d_hmod); cudaFree(d_out64);

    std::vector<float> vid_thwc;
    double vae_ms = 0.0;
    if (!run_wan_vae3d_decode(ctx, vae_path, lat_cthw, T_lat, H_lat, W_lat, vid_thwc, vae_ms)) {
        std::fprintf(stderr, "Wan 3D VAE decode failed\n");
        return 1;
    }

    uint32_t F_out = 1u + 4u * (T_lat - 1u);
    size_t f_pix = static_cast<size_t>(H_vid) * W_vid * 3u;
    double sum = 0.0, sq = 0.0;
    size_t finite_cnt = 0;
    for (float v : vid_thwc) {
        if (std::isfinite(v)) ++finite_cnt;
        sum += v;
        sq += static_cast<double>(v) * v;
    }
    double mean = sum / static_cast<double>(vid_thwc.size());
    double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(vid_thwc.size()) - mean * mean));

    /* Compute frame-to-frame temporal correlation & motion MAE */
    double temporal_corr = 1.0, motion_mae = 0.0;
    if (F_out > 1u) {
        double corr_acc = 0.0;
        for (uint32_t f = 0; f + 1u < F_out; ++f) {
            const float* a = vid_thwc.data() + f * f_pix;
            const float* b = vid_thwc.data() + (f + 1u) * f_pix;
            double ma = 0.0, mb = 0.0;
            for (size_t i = 0; i < f_pix; ++i) { ma += a[i]; mb += b[i]; }
            ma /= static_cast<double>(f_pix); mb /= static_cast<double>(f_pix);
            double num = 0.0, da = 0.0, db = 0.0;
            for (size_t i = 0; i < f_pix; ++i) {
                double xa = a[i] - ma, xb = b[i] - mb;
                num += xa * xb; da += xa * xa; db += xb * xb;
            }
            corr_acc += (da > 1e-12 && db > 1e-12) ? (num / std::sqrt(da * db)) : 0.0;
        }
        temporal_corr = corr_acc / static_cast<double>(F_out - 1u);
        const float* f0 = vid_thwc.data();
        const float* fl = vid_thwc.data() + (F_out - 1u) * f_pix;
        for (size_t i = 0; i < f_pix; ++i) motion_mae += std::fabs(fl[i] - f0[i]);
        motion_mae /= static_cast<double>(f_pix);
    }

    if (!out_path.empty()) {
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (f) { std::fwrite(vid_thwc.data(), 4, vid_thwc.size(), f); std::fclose(f); }
    }

    std::printf("DIFF_RESULT engine=CUDA pipeline=wan2.1 mode=txt2vid quant=%s video=%ux%ux%u steps=%u wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae3d_ms=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f temp_corr=%.4f motion_mae=%.4f\n",
                qlabel, F_out, W_vid, H_vid, steps, static_cast<double>(dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_ms,
                finite_cnt, vid_thwc.size(), mean, stdv, temporal_corr, motion_mae);
    return (finite_cnt == vid_thwc.size() && stdv > 0.01) ? 0 : 2;
}

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t c = s.find(',', p);
        std::string tok = (c == std::string::npos) ? s.substr(p) : s.substr(p, c - p);
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::atoi(tok.c_str())));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return out;
}

/* The VAE halves the size three times and the transformer takes 2x2 patches, so both sides must be multiples
 * of 16. Round down (1080 -> 1072), or the last latent row and column would never be written. */
static bool fit_image_size(uint32_t& height, uint32_t& width) {
    const uint32_t h = height & ~15u, w = width & ~15u;
    if (h == 0u || w == 0u) {
        std::fprintf(stderr, "Image size %ux%u is too small: both sides must be at least 16\n", width, height);
        return false;
    }
    if (h != height || w != width) {
        std::fprintf(stderr, "Image size %ux%u rounded down to %ux%u (multiples of 16)\n", width, height, w, h);
    }
    height = h;
    width = w;
    return true;
}

} /* namespace */

int main(int argc, char** argv) {
    std::string pipeline = "flux2", mode = "txt2img", dit_path, te_path, vae_path;
    std::string ids_str, requant = "none", ref_in, out_path;
    uint32_t txt_len = 0, height = 0, width = 0, frames = 5, steps = 4;
    float shift = 3.0f;
    uint64_t seed = 42ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--pipeline") pipeline = nxt();
        else if (a == "--mode") mode = nxt();
        else if (a == "--transformer") dit_path = nxt();
        else if (a == "--text-encoder") te_path = nxt();
        else if (a == "--vae") vae_path = nxt();
        else if (a == "--tokens") ids_str = nxt();
        else if (a == "--txt-len") txt_len = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--height") height = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--width") width = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--frames") frames = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--steps") steps = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--shift") shift = static_cast<float>(std::atof(nxt()));
        else if (a == "--seed") seed = static_cast<uint64_t>(std::strtoull(nxt(), nullptr, 10));
        else if (a == "--requant") requant = nxt();
        else if (a == "--ref-in") ref_in = nxt();
        else if (a == "--out") out_path = nxt();
    }

    if (dit_path.empty() || vae_path.empty()) {
        std::fprintf(stderr, "Usage: be_diffusion_cli --pipeline <flux2|wan> --mode <txt2img|edit|txt2vid> --transformer <path> [--text-encoder <path>] --vae <path> [--tokens <csv>] [--requant <none|int8|fp8|mflux8|mflux4>]\n");
        return 2;
    }

    DiffGpuCtx ctx;
    ctx.init();
    std::vector<int32_t> ids = parse_csv_ids(ids_str);

    if (pipeline == "flux2") {
        if (txt_len == 0u) txt_len = 64u;
        if (height == 0u)  height = 256u;
        if (width == 0u)   width = 256u;
        const uint32_t ref_h = height, ref_w = width; /* the reference image has the size that was asked for */
        if (!fit_image_size(height, width)) return 2;
        if (ids.empty()) {
            /* Default ChatML Qwen3 prompt: "<|im_start|>user\nA glowing golden sun over mountain peaks<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" */
            ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 };
        }
        return run_flux2_pipeline(ctx, mode, dit_path, te_path, vae_path, ids, txt_len, height, width, steps, seed, requant, ref_in, ref_h, ref_w, out_path);
    } else if (pipeline == "wan") {
        if (txt_len == 0u) txt_len = 128u;
        if (height == 0u)  height = 128u;
        if (width == 0u)   width = 128u;
        if (!fit_image_size(height, width)) return 2;
        if (ids.empty()) {
            ids = { 295, 14625, 1134, 4888, 259, 262, 5773, 47004, 281, 41580, 1 };
        }
        return run_wan_pipeline(ctx, dit_path, te_path, vae_path, ids, txt_len, frames, height, width, steps, shift, seed, requant, out_path);
    }
    std::fprintf(stderr, "Unknown --pipeline %s\n", pipeline.c_str());
    return 2;
}
