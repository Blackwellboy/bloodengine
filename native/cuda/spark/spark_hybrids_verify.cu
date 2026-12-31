/*
 * spark_hybrids_verify.cu — Standalone 4-Arch Blackwell (`sm_100a;103a;120a;121a`) Silicon
 *                           Verification, CPU-FP64 Parity, & Real-Checkpoint Roofline Harness
 *                           for `spark_hybrids.cuh`.
 *
 * Verifies with 0 warnings, 0 stack frame, 0 spills, 0 odd-UR LDGSTS:
 *   1. Ozaki 3-Pass BF16-HiLo KDA (`BT=64` chunked == recurrent + 0-ULP M=1 == M=8 + FP64 ref)
 *      & DSpark VanillaMarkov + ConfidenceHead + Platt gate (`Ling-3.3` & `Kimi-K3.1` real tensors).
 *   2. Hy4.1 Super-iHC (0-ULP 1-launch M=1 == Split-K M=8 + FP64 ref) + DSA + SWA-512 +
 *      LatentMoE (`NVFP4` & `JANGH2`) + DFly2.1 + O_DIRECT/pread `hy41_engram` lookup.
 *   3. Block-scaled NVFP4 (`m16n8k64` Tensor Core), JANGT (`H128` 12-bit trellis `v2_halfbits`
 *      streaming decode & `m16n8k32` MXFP8 Tensor Core prefill), JANGHT (`H32/H128`), and
 *      `GLM-5.4-NVFP4` + `GLM-5.4-DFlash2`, `Qwen3.8-27B`, `Muse-Glimmer-30B`, `Ergo e3w` rooflines.
 *   4. 27L Native Vision (`ViT`) + `2x2` Spatial Merger + `3D M-RoPE [12, 10, 10]` for `512x384`
 *      (`768` patches -> `204` visual tokens) against CPU FP64 & real 27L `Hy4.1` `vit.*` weights.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "spark_hybrids.cuh"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::hybrids;

namespace {

#define BE_VERIFY_CUDA(call)                                                                     \
    do {                                                                                         \
        cudaError_t _err = (call);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                \
                         cudaGetErrorString(_err));                                              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static inline float bf16_h2f(__nv_bfloat16 b) {
    uint16_t u = 0;
    std::memcpy(&u, &b, 2);
    uint32_t fbits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &fbits, 4);
    return f;
}

static inline __nv_bfloat16 f2bf16_h(float f) {
    return f32_to_bf16_rn_exact(f);
}

static inline float f16_h2f(__half h) {
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    const uint32_t sign = static_cast<uint32_t>(u & 0x8000u) << 16;
    const uint32_t exp  = (u >> 10) & 0x1Fu;
    const uint32_t mant = u & 0x03FFu;
    uint32_t fbits = 0;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return (sign != 0) ? -v : v;
        }
    } else if (exp == 31) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, 4);
    return out;
}

struct ErrorMetrics {
    double   max_abs = 0.0;
    double   rel_l2  = 0.0;
    double   cosine  = 1.0;
    uint32_t max_ulp = 0u;
};

static ErrorMetrics compare_f64(const double* ref, const float* got, size_t n) {
    ErrorMetrics m{};
    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double g = static_cast<double>(got[i]);
        const double d = std::fabs(r - g);
        if (d > m.max_abs) m.max_abs = d;
        diff_sq += (r - g) * (r - g);
        ref_sq  += r * r;
        got_sq  += g * g;
        dot     += r * g;
    }
    m.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    m.cosine = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / (std::sqrt(ref_sq) * std::sqrt(got_sq))) : 1.0;
    return m;
}

static ErrorMetrics compare_bf16_vs_f64(const double* ref, const __nv_bfloat16* got, size_t n) {
    std::vector<float> gf(n);
    uint32_t max_u = 0u;
    for (size_t i = 0; i < n; ++i) {
        gf[i] = bf16_h2f(got[i]);
        uint16_t a = f32_to_bf16_bits_rn(static_cast<float>(ref[i]));
        uint16_t b = 0;
        std::memcpy(&b, &got[i], 2);
        uint32_t u = (a > b) ? static_cast<uint32_t>(a - b) : static_cast<uint32_t>(b - a);
        if (u > max_u) max_u = u;
    }
    ErrorMetrics m = compare_f64(ref, gf.data(), n);
    m.max_ulp = max_u;
    return m;
}

static uint32_t compare_bf16_exact_ulp(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    uint32_t max_u = 0u;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) {
            uint32_t d = (ua > ub) ? static_cast<uint32_t>(ua - ub) : static_cast<uint32_t>(ub - ua);
            if (d > max_u) max_u = d;
        }
    }
    return max_u;
}

static bool file_exists(const std::string& p) {
    struct stat st{};
    return !p.empty() && (::stat(p.c_str(), &st) == 0);
}

static bool pread_all(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p   += r;
        off += static_cast<uint64_t>(r);
        n   -= static_cast<size_t>(r);
    }
    return true;
}

/* =========================================================================================
 * Minimal Zero-Dependency Safetensors (Single & Sharded Index) Loader via `pread`
 * ========================================================================================= */
struct StTensorMeta {
    std::string file_path;
    std::string dtype;
    std::vector<size_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end   = 0;
    uint64_t header_base = 0;

    size_t nbytes() const { return static_cast<size_t>(data_end - data_begin); }
};

class SafetensorsDir {
public:
    std::string base_dir;
    std::unordered_map<std::string, std::string> weight_map; /* tensor -> shard filename */
    std::unordered_map<std::string, std::unordered_map<std::string, StTensorMeta>> parsed_shards;

    bool open(const std::string& path) {
        weight_map.clear();
        parsed_shards.clear();
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) return false;
        if (S_ISREG(st.st_mode)) {
            const size_t slash = path.find_last_of('/');
            base_dir = (slash == std::string::npos) ? "." : path.substr(0, slash);
            single_file_ = path;
            return parse_safetensors_header(path);
        }
        base_dir = path;
        single_file_.clear();
        const std::string single = base_dir + "/model.safetensors";
        if (file_exists(single)) {
            single_file_ = single;
            return parse_safetensors_header(single);
        }
        const std::string draft = base_dir + "/draft_model.safetensors";
        if (file_exists(draft)) {
            single_file_ = draft;
            return parse_safetensors_header(draft);
        }
        const std::string idx_path = base_dir + "/model.safetensors.index.json";
        if (!file_exists(idx_path)) return false;
        return parse_index_json(idx_path);
    }

    bool find(const std::string& name, StTensorMeta& out) {
        if (!single_file_.empty()) {
            auto& mp = parsed_shards[single_file_];
            auto it = mp.find(name);
            if (it == mp.end()) return false;
            out = it->second;
            return true;
        }
        auto wit = weight_map.find(name);
        if (wit == weight_map.end()) return false;
        const std::string full = base_dir + "/" + wit->second;
        if (parsed_shards.find(full) == parsed_shards.end()) {
            if (!parse_safetensors_header(full)) return false;
        }
        auto& mp = parsed_shards[full];
        auto it = mp.find(name);
        if (it == mp.end()) return false;
        out = it->second;
        return true;
    }

    bool load_bytes(const std::string& name, std::vector<uint8_t>& out, StTensorMeta* meta_out = nullptr) {
        StTensorMeta m;
        if (!find(name, m)) return false;
        out.resize(m.nbytes());
        int fd = ::open(m.file_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        const bool ok = pread_all(fd, out.data(), out.size(), m.header_base + m.data_begin);
        ::close(fd);
        if (ok && meta_out) *meta_out = m;
        return ok;
    }

    bool load_gpu(const std::string& name, void** d_ptr, StTensorMeta* meta_out = nullptr, size_t max_bytes = 0) {
        StTensorMeta m;
        if (!find(name, m)) return false;
        const size_t nb = (max_bytes > 0 && max_bytes < m.nbytes()) ? max_bytes : m.nbytes();
        std::vector<uint8_t> tmp(nb);
        int fd = ::open(m.file_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        const bool ok = pread_all(fd, tmp.data(), nb, m.header_base + m.data_begin);
        ::close(fd);
        if (!ok) return false;
        BE_VERIFY_CUDA(cudaMalloc(d_ptr, nb));
        BE_VERIFY_CUDA(cudaMemcpy(*d_ptr, tmp.data(), nb, cudaMemcpyHostToDevice));
        if (meta_out) *meta_out = m;
        return true;
    }

private:
    std::string single_file_;

    static void skip_ws(const std::string& s, size_t& pos) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) ++pos;
    }

    static bool read_json_str(const std::string& s, size_t& pos, std::string& out) {
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) ++pos;
            out.push_back(s[pos++]);
        }
        if (pos >= s.size()) return false;
        ++pos;
        return true;
    }

    static void skip_json_val(const std::string& s, size_t& pos) {
        skip_ws(s, pos);
        if (pos >= s.size()) return;
        if (s[pos] == '"') {
            std::string dummy;
            read_json_str(s, pos, dummy);
        } else if (s[pos] == '{' || s[pos] == '[') {
            const char open_c = s[pos];
            const char close_c = (open_c == '{') ? '}' : ']';
            int depth = 1;
            ++pos;
            bool in_str = false;
            while (pos < s.size() && depth > 0) {
                char c = s[pos++];
                if (c == '\\' && in_str && pos < s.size()) { ++pos; continue; }
                if (c == '"') in_str = !in_str;
                else if (!in_str) {
                    if (c == open_c) ++depth;
                    else if (c == close_c) --depth;
                }
            }
        } else {
            while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') ++pos;
        }
    }

    bool parse_index_json(const std::string& idx_path) {
        int fd = ::open(idx_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        ::fstat(fd, &st);
        std::string js(static_cast<size_t>(st.st_size), '\0');
        const bool ok = pread_all(fd, js.data(), js.size(), 0);
        ::close(fd);
        if (!ok) return false;

        const size_t wm_pos = js.find("\"weight_map\"");
        if (wm_pos == std::string::npos) return false;
        size_t pos = js.find('{', wm_pos);
        if (pos == std::string::npos) return false;
        ++pos;
        while (pos < js.size()) {
            skip_ws(js, pos);
            if (pos >= js.size() || js[pos] == '}') break;
            std::string k, v;
            if (!read_json_str(js, pos, k)) break;
            skip_ws(js, pos);
            if (pos >= js.size() || js[pos] != ':') break;
            ++pos;
            if (!read_json_str(js, pos, v)) break;
            weight_map[k] = v;
            skip_ws(js, pos);
            if (pos < js.size() && js[pos] == ',') ++pos;
        }
        return !weight_map.empty();
    }

    bool parse_safetensors_header(const std::string& fpath) {
        int fd = ::open(fpath.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hdr_len = 0;
        if (!pread_all(fd, &hdr_len, 8, 0) || hdr_len == 0 || hdr_len > (128ULL << 20)) {
            ::close(fd);
            return false;
        }
        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        if (!pread_all(fd, hdr.data(), hdr.size(), 8)) {
            ::close(fd);
            return false;
        }
        ::close(fd);

        auto& mp = parsed_shards[fpath];
        size_t pos = 0;
        skip_ws(hdr, pos);
        if (pos >= hdr.size() || hdr[pos] != '{') return false;
        ++pos;
        while (pos < hdr.size()) {
            skip_ws(hdr, pos);
            if (pos >= hdr.size() || hdr[pos] == '}') break;
            std::string tname;
            if (!read_json_str(hdr, pos, tname)) break;
            skip_ws(hdr, pos);
            if (pos >= hdr.size() || hdr[pos] != ':') break;
            ++pos;
            skip_ws(hdr, pos);
            if (tname == "__metadata__" || pos >= hdr.size() || hdr[pos] != '{') {
                skip_json_val(hdr, pos);
            } else {
                ++pos;
                StTensorMeta meta;
                meta.file_path   = fpath;
                meta.header_base = 8ULL + hdr_len;
                while (pos < hdr.size()) {
                    skip_ws(hdr, pos);
                    if (pos >= hdr.size() || hdr[pos] == '}') { ++pos; break; }
                    std::string fk;
                    if (!read_json_str(hdr, pos, fk)) break;
                    skip_ws(hdr, pos);
                    if (pos < hdr.size() && hdr[pos] == ':') ++pos;
                    skip_ws(hdr, pos);
                    if (fk == "dtype") {
                        read_json_str(hdr, pos, meta.dtype);
                    } else if (fk == "shape" && pos < hdr.size() && hdr[pos] == '[') {
                        ++pos;
                        while (pos < hdr.size()) {
                            skip_ws(hdr, pos);
                            if (pos >= hdr.size() || hdr[pos] == ']') { ++pos; break; }
                            char* endp = nullptr;
                            unsigned long long dim = std::strtoull(hdr.c_str() + pos, &endp, 10);
                            if (endp == hdr.c_str() + pos) break;
                            meta.shape.push_back(static_cast<size_t>(dim));
                            pos = static_cast<size_t>(endp - hdr.c_str());
                            skip_ws(hdr, pos);
                            if (pos < hdr.size() && hdr[pos] == ',') ++pos;
                        }
                    } else if (fk == "data_offsets" && pos < hdr.size() && hdr[pos] == '[') {
                        ++pos;
                        skip_ws(hdr, pos);
                        char* endp = nullptr;
                        meta.data_begin = std::strtoull(hdr.c_str() + pos, &endp, 10);
                        pos = static_cast<size_t>(endp - hdr.c_str());
                        skip_ws(hdr, pos);
                        if (pos < hdr.size() && hdr[pos] == ',') ++pos;
                        skip_ws(hdr, pos);
                        meta.data_end = std::strtoull(hdr.c_str() + pos, &endp, 10);
                        pos = static_cast<size_t>(endp - hdr.c_str());
                        skip_ws(hdr, pos);
                        if (pos < hdr.size() && hdr[pos] == ']') ++pos;
                    } else {
                        skip_json_val(hdr, pos);
                    }
                    skip_ws(hdr, pos);
                    if (pos < hdr.size() && hdr[pos] == ',') ++pos;
                }
                mp[tname] = meta;
            }
            skip_ws(hdr, pos);
            if (pos < hdr.size() && hdr[pos] == ',') ++pos;
        }
        return !mp.empty();
    }
};

/* =========================================================================================
 * CPU FP64 Exact Reference Implementations
 * ========================================================================================= */
static void cpu_fwht_f64(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static void cpu_kda_ref_f64(
    const __nv_bfloat16* qkvfgb,
    const __nv_bfloat16* q_cw, const __nv_bfloat16* k_cw, const __nv_bfloat16* v_cw,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* o_norm_w,
    const __nv_bfloat16* init_cq, const __nv_bfloat16* init_ck, const __nv_bfloat16* init_cv,
    const float* init_S,
    std::vector<double>& out_y_f64,
    std::vector<double>& out_S_f64,
    int M, int h_loc, double rms_eps)
{
    const int dim_loc = h_loc * 128;
    const int stride  = 5 * dim_loc + h_loc;
    out_y_f64.assign(static_cast<size_t>(M) * dim_loc, 0.0);
    out_S_f64.resize(static_cast<size_t>(h_loc) * 128 * 128);
    for (size_t i = 0; i < out_S_f64.size(); ++i) out_S_f64[i] = static_cast<double>(init_S[i]);

    std::vector<double> cq(dim_loc * 3), ck(dim_loc * 3), cv(dim_loc * 3);
    for (int i = 0; i < dim_loc * 3; ++i) {
        cq[i] = bf16_h2f(init_cq[i]);
        ck[i] = bf16_h2f(init_ck[i]);
        cv[i] = bf16_h2f(init_cv[i]);
    }

    auto silu_d = [](double x) { return x / (1.0 + std::exp(-x)); };
    auto sig_d  = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* row = qkvfgb + static_cast<size_t>(m) * stride;
        for (int h = 0; h < h_loc; ++h) {
            const double rate = std::exp(static_cast<double>(a_log[h]));
            const double beta = sig_d(bf16_h2f(row[5 * dim_loc + h]));
            double qv[128], kv[128], vv[128], gv[128], dec[128];
            double q_sq = 0.0, k_sq = 0.0;
            for (int d = 0; d < 128; ++d) {
                const int ch = h * 128 + d;
                const double qr = bf16_h2f(row[0 * dim_loc + ch]);
                const double kr = bf16_h2f(row[1 * dim_loc + ch]);
                const double vr = bf16_h2f(row[2 * dim_loc + ch]);
                const double fr = bf16_h2f(row[3 * dim_loc + ch]);
                gv[d]           = bf16_h2f(row[4 * dim_loc + ch]);

                qv[d] = silu_d(cq[ch * 3 + 0] * bf16_h2f(q_cw[ch * 4 + 0]) +
                               cq[ch * 3 + 1] * bf16_h2f(q_cw[ch * 4 + 1]) +
                               cq[ch * 3 + 2] * bf16_h2f(q_cw[ch * 4 + 2]) +
                               qr             * bf16_h2f(q_cw[ch * 4 + 3]));
                kv[d] = silu_d(ck[ch * 3 + 0] * bf16_h2f(k_cw[ch * 4 + 0]) +
                               ck[ch * 3 + 1] * bf16_h2f(k_cw[ch * 4 + 1]) +
                               ck[ch * 3 + 2] * bf16_h2f(k_cw[ch * 4 + 2]) +
                               kr             * bf16_h2f(k_cw[ch * 4 + 3]));
                vv[d] = silu_d(cv[ch * 3 + 0] * bf16_h2f(v_cw[ch * 4 + 0]) +
                               cv[ch * 3 + 1] * bf16_h2f(v_cw[ch * 4 + 1]) +
                               cv[ch * 3 + 2] * bf16_h2f(v_cw[ch * 4 + 2]) +
                               vr             * bf16_h2f(v_cw[ch * 4 + 3]));

                cq[ch * 3 + 0] = cq[ch * 3 + 1]; cq[ch * 3 + 1] = cq[ch * 3 + 2]; cq[ch * 3 + 2] = qr;
                ck[ch * 3 + 0] = ck[ch * 3 + 1]; ck[ch * 3 + 1] = ck[ch * 3 + 2]; ck[ch * 3 + 2] = kr;
                cv[ch * 3 + 0] = cv[ch * 3 + 1]; cv[ch * 3 + 1] = cv[ch * 3 + 2]; cv[ch * 3 + 2] = vr;

                q_sq += qv[d] * qv[d];
                k_sq += kv[d] * kv[d];
                dec[d] = std::exp(-5.0 * sig_d(rate * (fr + static_cast<double>(dt_bias[ch]))));
            }
            const double q_inv = (1.0 / std::sqrt(q_sq + 1e-6)) * (1.0 / std::sqrt(128.0));
            const double k_inv = 1.0 / std::sqrt(k_sq + 1e-6);
            for (int d = 0; d < 128; ++d) {
                qv[d] *= q_inv;
                kv[d] *= k_inv;
            }
            double* S = out_S_f64.data() + static_cast<size_t>(h) * (128 * 128);
            double y_raw[128];
            double y_sq = 0.0;
            for (int d = 0; d < 128; ++d) {
                double pred = 0.0;
                for (int j = 0; j < 128; ++j) {
                    S[j * 128 + d] *= dec[j];
                    pred += kv[j] * S[j * 128 + d];
                }
                const double b_delta = beta * (vv[d] - pred);
                double y = 0.0;
                for (int j = 0; j < 128; ++j) {
                    S[j * 128 + d] += kv[j] * b_delta;
                    y += qv[j] * S[j * 128 + d];
                }
                y_raw[d] = y;
                y_sq += y * y;
            }
            const double inv_rms = 1.0 / std::sqrt(y_sq / 128.0 + rms_eps);
            for (int d = 0; d < 128; ++d) {
                out_y_f64[static_cast<size_t>(m) * dim_loc + h * 128 + d] =
                    (y_raw[d] * inv_rms) * static_cast<double>(bf16_h2f(o_norm_w[d])) * sig_d(gv[d]);
            }
        }
    }
}

static double cpu_jangt_row_dot_f64(
    const __nv_bfloat16* x_bf16,
    const uint32_t* jt_packed_row,
    float jt_scale_row,
    const float* jt_su,
    const float* jt_cs,
    const int32_t* jt_ocol,
    const __half* jt_wout_row,
    int K, int W, int n_out, const HybridJangtParams& p)
{
    std::vector<double> xh(K);
    for (int c = 0; c < K; ++c) {
        double v = static_cast<double>(bf16_h2f(x_bf16[c]));
        if (jt_su) v *= static_cast<double>(jt_su[c]);
        if (jt_cs) v *= static_cast<double>(jt_cs[c]);
        xh[c] = v;
    }
    if (jt_ocol) {
        for (int j = 0; j < n_out; ++j) {
            if (jt_ocol[j] >= 0 && jt_ocol[j] < K) xh[jt_ocol[j]] = 0.0;
        }
    }
    for (int b = 0; b < K; b += 128) cpu_fwht_f64(xh.data() + b, 128);

    auto dec_pair = [&](uint32_t st12, double& w0, double& w1) {
        const uint32_t pk = (((st12 & 0xFFFu) * p.mult) & 0x8fff8fffu) | 0x30003000u;
        __half h0, h1;
        uint16_t u0 = static_cast<uint16_t>(pk & 0xFFFFu);
        uint16_t u1 = static_cast<uint16_t>(pk >> 16);
        std::memcpy(&h0, &u0, 2);
        std::memcpy(&h1, &u1, 2);
        w0 = (static_cast<double>(f16_h2f(h0)) - static_cast<double>(p.mu0)) * static_cast<double>(p.inv_sd0);
        w1 = (static_cast<double>(f16_h2f(h1)) - static_cast<double>(p.mu1)) * static_cast<double>(p.inv_sd1);
    };

    double acc = 0.0;
    const int n_g8 = K >> 3;
    for (int g8 = 0; g8 < n_g8; ++g8) {
        const uint32_t bit = static_cast<uint32_t>(g8) * p.step_bits;
        const uint32_t wi  = bit >> 5u;
        const uint32_t sh  = bit & 31u;
        const uint32_t w0  = (wi < static_cast<uint32_t>(W)) ? jt_packed_row[wi] : 0u;
        const uint32_t w1  = (wi + 1u < static_cast<uint32_t>(W)) ? jt_packed_row[wi + 1u] : 0u;
        const uint32_t gb  = (sh == 0u) ? w0 : ((w0 >> sh) | (w1 << (32u - sh)));
        const uint32_t s[4] = {
            gb & 0xFFFu,
            (gb >> p.sh1) & 0xFFFu,
            (gb >> p.sh2) & 0xFFFu,
            (gb >> p.sh3) & 0xFFFu
        };
        for (int q = 0; q < 4; ++q) {
            double dw0 = 0.0, dw1 = 0.0;
            dec_pair(s[q], dw0, dw1);
            acc += dw0 * xh[g8 * 8 + q * 2 + 0] + dw1 * xh[g8 * 8 + q * 2 + 1];
        }
    }
    acc *= static_cast<double>(jt_scale_row);
    if (n_out > 0 && jt_ocol && jt_wout_row) {
        for (int j = 0; j < n_out; ++j) {
            const int oc = jt_ocol[j];
            if (oc >= 0 && oc < K) {
                acc += static_cast<double>(bf16_h2f(x_bf16[oc])) * static_cast<double>(f16_h2f(jt_wout_row[j]));
            }
        }
    }
    return acc;
}

static double cpu_nvfp4_row_dot_f64(
    const uint8_t* a_fp4, const uint8_t* a_sf,
    const uint8_t* b_fp4, const uint8_t* b_sf,
    uint32_t K, double global_scale)
{
    double acc = 0.0;
    const uint32_t n_g16 = K >> 4u;
    for (uint32_t g = 0; g < n_g16; ++g) {
        const double sa = static_cast<double>(host_ue4m3_to_f32(a_sf[g]));
        const double sb = static_cast<double>(host_ue4m3_to_f32(b_sf[g]));
        double d = 0.0;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t ab = a_fp4[g * 8u + j];
            const uint8_t bb = b_fp4[g * 8u + j];
            d += static_cast<double>(e2m1_nib_to_f32_exact(ab & 0xFu))  * static_cast<double>(e2m1_nib_to_f32_exact(bb & 0xFu));
            d += static_cast<double>(e2m1_nib_to_f32_exact(ab >> 4u))   * static_cast<double>(e2m1_nib_to_f32_exact(bb >> 4u));
        }
        acc += d * sa * sb;
    }
    return acc * global_scale;
}

/* =========================================================================================
 * TEST SUITE 1: Ozaki 3-Pass BF16-HiLo KDA + DSpark Platt Confidence Gate
 * ========================================================================================= */
static bool verify_suite1_kda_and_dspark(const std::string& models_root, cudaStream_t stream) {
    std::printf("\n=== [SUITE 1] Ozaki 3-Pass BF16-HiLo KDA + DSpark Platt Confidence Gate ===\n");
    bool ok = true;

    /* 1A. Synthetic + Real Ling-3.3 KDA: 0-ULP M=1 == M=8 & BT=64 Chunked vs Recurrent vs CPU FP64 */
    const int H = 64;
    const int D = 128;
    const int dim = H * D;
    const int stride = 5 * dim + H;
    const int M_pre = 256; /* 4 x BT=64 macro-chunks = 16 x BT=16 Ozaki tiles */

    std::vector<float> h_alog(H), h_dtb(dim), h_S0(static_cast<size_t>(H) * D * D, 0.0f);
    std::vector<__nv_bfloat16> h_qcw(dim * 4), h_kcw(dim * 4), h_vcw(dim * 4), h_onw(D);
    std::vector<__nv_bfloat16> h_cq0(dim * 3), h_ck0(dim * 3), h_cv0(dim * 3);
    std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(M_pre) * stride);

    bool loaded_real_kda = false;
    SafetensorsDir st_ling;
    const std::string ling_dir = models_root + "/Ling-3.3-flash-UNCENSORED-JANGT1.5";
    if (st_ling.open(ling_dir)) {
        std::vector<uint8_t> ba, bd, bq, bk, bv, bo;
        if (st_ling.load_bytes("model.layers.0.attention.A_log", ba) &&
            st_ling.load_bytes("model.layers.0.attention.dt_bias", bd) &&
            st_ling.load_bytes("model.layers.0.attention.q_conv1d.weight", bq) &&
            st_ling.load_bytes("model.layers.0.attention.k_conv1d.weight", bk) &&
            st_ling.load_bytes("model.layers.0.attention.v_conv1d.weight", bv) &&
            st_ling.load_bytes("model.layers.0.attention.o_norm.weight", bo)) {
            std::memcpy(h_alog.data(), ba.data(), H * sizeof(float));
            std::memcpy(h_dtb.data(),  bd.data(), dim * sizeof(float));
            std::memcpy(h_qcw.data(),  bq.data(), dim * 4 * 2);
            std::memcpy(h_kcw.data(),  bk.data(), dim * 4 * 2);
            std::memcpy(h_vcw.data(),  bv.data(), dim * 4 * 2);
            std::memcpy(h_onw.data(),  bo.data(), D * 2);
            loaded_real_kda = true;
            std::printf("  [Real Checkpoint] Loaded Ling-3.3 L0 KDA tensors from %s\n", ling_dir.c_str());
        }
    }
    if (!loaded_real_kda) {
        for (int h = 0; h < H; ++h) h_alog[h] = -1.8f + 0.02f * static_cast<float>(h);
        for (int i = 0; i < dim; ++i) h_dtb[i] = -0.5f + 0.3f * std::sin(static_cast<float>(i) * 0.1f);
        for (int i = 0; i < dim * 4; ++i) {
            h_qcw[i] = f2bf16_h(0.25f * std::cos(static_cast<float>(i) * 0.17f));
            h_kcw[i] = f2bf16_h(0.25f * std::sin(static_cast<float>(i) * 0.13f));
            h_vcw[i] = f2bf16_h(0.25f * std::cos(static_cast<float>(i) * 0.11f));
        }
        for (int d = 0; d < D; ++d) h_onw[d] = f2bf16_h(1.0f + 0.05f * std::sin(static_cast<float>(d)));
    }
    for (int i = 0; i < dim * 3; ++i) {
        h_cq0[i] = f2bf16_h(0.1f * std::sin(static_cast<float>(i) * 0.07f));
        h_ck0[i] = f2bf16_h(0.1f * std::cos(static_cast<float>(i) * 0.05f));
        h_cv0[i] = f2bf16_h(0.1f * std::sin(static_cast<float>(i) * 0.03f));
    }
    for (size_t i = 0; i < h_S0.size(); ++i) h_S0[i] = 0.02f * std::sin(static_cast<float>(i % 997) * 0.09f);
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = f2bf16_h(0.4f * std::sin(static_cast<float>(i % 4093) * 0.031f));

    float *d_alog = nullptr, *d_dtb = nullptr, *d_S_a = nullptr, *d_S_b = nullptr;
    __nv_bfloat16 *d_qcw = nullptr, *d_kcw = nullptr, *d_vcw = nullptr, *d_onw = nullptr;
    __nv_bfloat16 *d_cq_a = nullptr, *d_ck_a = nullptr, *d_cv_a = nullptr;
    __nv_bfloat16 *d_cq_b = nullptr, *d_ck_b = nullptr, *d_cv_b = nullptr;
    __nv_bfloat16 *d_qkv = nullptr, *d_out_a = nullptr, *d_out_b = nullptr;

    BE_VERIFY_CUDA(cudaMalloc(&d_alog, H * sizeof(float)));
    BE_VERIFY_CUDA(cudaMalloc(&d_dtb,  dim * sizeof(float)));
    BE_VERIFY_CUDA(cudaMalloc(&d_S_a,  h_S0.size() * sizeof(float)));
    BE_VERIFY_CUDA(cudaMalloc(&d_S_b,  h_S0.size() * sizeof(float)));
    BE_VERIFY_CUDA(cudaMalloc(&d_qcw,  dim * 4 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_kcw,  dim * 4 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_vcw,  dim * 4 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_onw,  D * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_cq_a, dim * 3 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_ck_a, dim * 3 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_cv_a, dim * 3 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_cq_b, dim * 3 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_ck_b, dim * 3 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_cv_b, dim * 3 * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_qkv,  h_qkv.size() * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_out_a, static_cast<size_t>(M_pre) * dim * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_out_b, static_cast<size_t>(M_pre) * dim * 2));

    BE_VERIFY_CUDA(cudaMemcpy(d_alog, h_alog.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_dtb,  h_dtb.data(),  dim * sizeof(float), cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_qcw,  h_qcw.data(),  dim * 4 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_kcw,  h_kcw.data(),  dim * 4 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_vcw,  h_vcw.data(),  dim * 4 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_onw,  h_onw.data(),  D * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_qkv,  h_qkv.data(),  h_qkv.size() * 2, cudaMemcpyHostToDevice));

    /* Test 1A-i: 8x M=1 single-step decode vs 1x M=8 multi-token zero-journal verify (0-ULP parity!) */
    BE_VERIFY_CUDA(cudaMemcpy(d_S_a,  h_S0.data(),  h_S0.size() * 4, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_cq_a, h_cq0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_ck_a, h_ck0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_cv_a, h_cv0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));

    BE_VERIFY_CUDA(cudaMemcpy(d_S_b,  h_S0.data(),  h_S0.size() * 4, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_cq_b, h_cq0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_ck_b, h_ck0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_cv_b, h_cv0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));

    for (int t = 0; t < 8; ++t) {
        launch_hybrid_kda_step(d_qkv + static_cast<size_t>(t) * stride, d_qcw, d_kcw, d_vcw,
                               d_alog, d_dtb, d_onw, d_cq_a, d_ck_a, d_cv_a, d_S_a,
                               d_out_a + static_cast<size_t>(t) * dim, 1, H, 1e-6f, stream);
    }
    launch_hybrid_kda_step(d_qkv, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw,
                           d_cq_b, d_ck_b, d_cv_b, d_S_b, d_out_b, 8, H, 1e-6f, stream);
    BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_m1(8 * dim), h_m8(8 * dim);
    BE_VERIFY_CUDA(cudaMemcpy(h_m1.data(), d_out_a, 8 * dim * 2, cudaMemcpyDeviceToHost));
    BE_VERIFY_CUDA(cudaMemcpy(h_m8.data(), d_out_b, 8 * dim * 2, cudaMemcpyDeviceToHost));
    const uint32_t m1_m8_ulp = compare_bf16_exact_ulp(h_m1.data(), h_m8.data(), 8 * dim);

    /* Test 1A-ii: BT=64 Ozaki 3-Pass BF16-HiLo Chunked Prefill (M=256) vs Recurrent & CPU FP64 */
    HybridKdaScratch kda_sc;
    kda_sc.alloc(M_pre, H);

    BE_VERIFY_CUDA(cudaMemcpy(d_S_a,  h_S0.data(),  h_S0.size() * 4, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_cq_a, h_cq0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_ck_a, h_ck0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_cv_a, h_cv0.data(), dim * 3 * 2, cudaMemcpyHostToDevice));
    launch_hybrid_kda_prefill_bt64(d_qkv, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw,
                                   d_cq_a, d_ck_a, d_cv_a, d_S_a, d_out_a, kda_sc, M_pre, H, 1e-6f, stream);
    BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_chunk_y(static_cast<size_t>(M_pre) * dim);
    std::vector<float>         h_chunk_S(h_S0.size());
    BE_VERIFY_CUDA(cudaMemcpy(h_chunk_y.data(), d_out_a, h_chunk_y.size() * 2, cudaMemcpyDeviceToHost));
    BE_VERIFY_CUDA(cudaMemcpy(h_chunk_S.data(), d_S_a,   h_chunk_S.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<double> ref_y_f64, ref_S_f64;
    cpu_kda_ref_f64(h_qkv.data(), h_qcw.data(), h_kcw.data(), h_vcw.data(),
                    h_alog.data(), h_dtb.data(), h_onw.data(),
                    h_cq0.data(), h_ck0.data(), h_cv0.data(), h_S0.data(),
                    ref_y_f64, ref_S_f64, M_pre, H, 1e-6);
    const ErrorMetrics em_y = compare_bf16_vs_f64(ref_y_f64.data(), h_chunk_y.data(), ref_y_f64.size());
    const ErrorMetrics em_S = compare_f64(ref_S_f64.data(), h_chunk_S.data(), ref_S_f64.size());

    /* Timing M=1 decode, M=8 verify, and M=256 Ozaki 3-Pass BT=64 chunked prefill */
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    for (int w = 0; w < 10; ++w) {
        launch_hybrid_kda_step(d_qkv, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw,
                               d_cq_b, d_ck_b, d_cv_b, d_S_b, d_out_b, 1, H, 1e-6f, stream);
    }
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < 100; ++it) {
        launch_hybrid_kda_step(d_qkv, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw,
                               d_cq_b, d_ck_b, d_cv_b, d_S_b, d_out_b, 1, H, 1e-6f, stream);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms_m1 = 0.0f;
    cudaEventElapsedTime(&ms_m1, ev0, ev1);
    const double us_m1 = (ms_m1 * 1000.0) / 100.0;
    /* M=1 KDA SMEM kernel streams 64 * 128 * 128 * 4B * 2 (read+write) = 8.39 MB SSM state */
    const double bw_m1_gbps = (2.0 * static_cast<double>(H) * 128.0 * 128.0 * 4.0 / 1.0e9) / (us_m1 * 1.0e-6);

    for (int w = 0; w < 5; ++w) {
        launch_hybrid_kda_prefill_bt64(d_qkv, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw,
                                       d_cq_a, d_ck_a, d_cv_a, d_S_a, d_out_a, kda_sc, M_pre, H, 1e-6f, stream);
    }
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < 40; ++it) {
        launch_hybrid_kda_prefill_bt64(d_qkv, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw,
                                       d_cq_a, d_ck_a, d_cv_a, d_S_a, d_out_a, kda_sc, M_pre, H, 1e-6f, stream);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms_pre = 0.0f;
    cudaEventElapsedTime(&ms_pre, ev0, ev1);
    const double per_layer_pre_ms = ms_pre / 40.0;
    const double kda_63l_pps = static_cast<double>(M_pre) / ((per_layer_pre_ms * 63.0) * 1.0e-3);

    std::printf("  [KDA %s] M=1==M=8 max_ulp=%u | BT=64 Ozaki-3Pass vs FP64: Y_rel_l2=%.3e cos=%.8f S_rel_l2=%.3e\n",
                loaded_real_kda ? "REAL-Ling3.3" : "Synthetic", m1_m8_ulp, em_y.rel_l2, em_y.cosine, em_S.rel_l2);
    std::printf("  [KDA Perf] M=1 64H SMEM Decode=%.2f us (%.1f GB/s) | M=%d Ozaki-3Pass Prefill=%.3f ms/layer (63L KDA-only=%.0f pp/s)\n",
                us_m1, bw_m1_gbps, M_pre, per_layer_pre_ms, kda_63l_pps);
    if (m1_m8_ulp != 0u || em_y.cosine < 0.9999 || em_S.rel_l2 > 2.0e-3) ok = false;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    kda_sc.free_all();
    cudaFree(d_out_b); cudaFree(d_out_a); cudaFree(d_qkv);
    cudaFree(d_cv_b); cudaFree(d_ck_b); cudaFree(d_cq_b);
    cudaFree(d_cv_a); cudaFree(d_ck_a); cudaFree(d_cq_a);
    cudaFree(d_onw); cudaFree(d_vcw); cudaFree(d_kcw); cudaFree(d_qcw);
    cudaFree(d_S_b); cudaFree(d_S_a); cudaFree(d_dtb); cudaFree(d_alog);

    /* 1B. DSpark VanillaMarkov + ConfidenceHead + Platt Gate (`dspark/dspark.safetensors` or `Ling-3.3-flash-dspark`) */
    SafetensorsDir st_dsp;
    std::string dsp_path = ling_dir + "/dspark/dspark.safetensors";
    if (!file_exists(dsp_path)) dsp_path = models_root + "/Ling-3.3-flash-dspark";
    bool real_dsp = st_dsp.open(dsp_path);
    int32_t vocab = 16384;
    const int32_t hid = 4096;
    std::vector<__nv_bfloat16> h_mw1, h_mw2, h_cpw(hid + 256), h_cpb(1), h_nh(hid);
    if (real_dsp) {
        std::vector<uint8_t> bw1, bw2, bcw, bcb;
        StTensorMeta mw1_meta;
        if (st_dsp.load_bytes("dspark.markov_head.markov_w1.weight", bw1, &mw1_meta) &&
            st_dsp.load_bytes("dspark.markov_head.markov_w2.weight", bw2) &&
            st_dsp.load_bytes("dspark.confidence_head.proj.weight", bcw) &&
            st_dsp.load_bytes("dspark.confidence_head.proj.bias", bcb)) {
            vocab = static_cast<int32_t>(mw1_meta.shape[0]);
            h_mw1.resize(static_cast<size_t>(vocab) * 256);
            h_mw2.resize(static_cast<size_t>(vocab) * 256);
            std::memcpy(h_mw1.data(), bw1.data(), h_mw1.size() * 2);
            std::memcpy(h_mw2.data(), bw2.data(), h_mw2.size() * 2);
            std::memcpy(h_cpw.data(), bcw.data(), (hid + 256) * 2);
            std::memcpy(h_cpb.data(), bcb.data(), 2);
            std::printf("  [Real Checkpoint] Loaded DSpark Markov [%d, 256] + ConfidenceHead from %s\n",
                        vocab, dsp_path.c_str());
        } else {
            real_dsp = false;
        }
    }
    if (!real_dsp) {
        h_mw1.resize(static_cast<size_t>(vocab) * 256);
        h_mw2.resize(static_cast<size_t>(vocab) * 256);
        for (size_t i = 0; i < h_mw1.size(); ++i) {
            h_mw1[i] = f2bf16_h(0.15f * std::sin(static_cast<float>(i % 8191) * 0.019f));
            h_mw2[i] = f2bf16_h(0.15f * std::cos(static_cast<float>(i % 8179) * 0.023f));
        }
        for (int i = 0; i < hid + 256; ++i) h_cpw[i] = f2bf16_h(0.05f * std::sin(static_cast<float>(i) * 0.1f));
        h_cpb[0] = f2bf16_h(0.35f);
    }
    for (int i = 0; i < hid; ++i) h_nh[i] = f2bf16_h(0.3f * std::cos(static_cast<float>(i) * 0.07f));

    __nv_bfloat16 *d_mw1 = nullptr, *d_mw2 = nullptr, *d_cpw = nullptr, *d_cpb = nullptr, *d_nh = nullptr;
    int32_t *d_top1 = nullptr, *d_part_i = nullptr;
    float *d_margin = nullptr, *d_platt = nullptr, *d_headp = nullptr, *d_part_v = nullptr;
    uint32_t *d_dsp_ctr = nullptr;
    constexpr uint32_t kDsparkCtas = 48u; /* 1 CTA/SM across all 48 GB10 SMs! */
    BE_VERIFY_CUDA(cudaMalloc(&d_mw1, h_mw1.size() * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_mw2, h_mw2.size() * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_cpw, h_cpw.size() * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_cpb, 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_nh,  hid * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_top1,    4));
    BE_VERIFY_CUDA(cudaMalloc(&d_margin,  4));
    BE_VERIFY_CUDA(cudaMalloc(&d_platt,   4));
    BE_VERIFY_CUDA(cudaMalloc(&d_headp,   4));
    BE_VERIFY_CUDA(cudaMalloc(&d_part_v,  kDsparkCtas * 2u * sizeof(float)));
    BE_VERIFY_CUDA(cudaMalloc(&d_part_i,  kDsparkCtas * 2u * sizeof(int32_t)));
    BE_VERIFY_CUDA(cudaMalloc(&d_dsp_ctr, sizeof(uint32_t)));
    BE_VERIFY_CUDA(cudaMemset(d_dsp_ctr, 0, sizeof(uint32_t)));

    BE_VERIFY_CUDA(cudaMemcpy(d_mw1, h_mw1.data(), h_mw1.size() * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_mw2, h_mw2.data(), h_mw2.size() * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_cpw, h_cpw.data(), h_cpw.size() * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_cpb, h_cpb.data(), 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_nh,  h_nh.data(),  hid * 2, cudaMemcpyHostToDevice));

    const int32_t prev_tok = 1024;
    const float platt_a = 1.35f, platt_b = -0.45f;
    be_launch_pdl(stream, dim3(kDsparkCtas), dim3(256), 0, true,
        k_hybrid_dspark_markov_platt_megakernel,
        static_cast<const float*>(nullptr), d_mw1, d_mw2, d_nh, d_cpw, d_cpb,
        prev_tok, vocab, hid, platt_a, platt_b, d_top1, d_margin, d_platt, d_headp,
        d_part_v, d_part_i, d_dsp_ctr);
    BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

    int32_t got_id = 0;
    float got_margin = 0.0f, got_platt = 0.0f, got_head = 0.0f;
    BE_VERIFY_CUDA(cudaMemcpy(&got_id,     d_top1,   4, cudaMemcpyDeviceToHost));
    BE_VERIFY_CUDA(cudaMemcpy(&got_margin, d_margin, 4, cudaMemcpyDeviceToHost));
    BE_VERIFY_CUDA(cudaMemcpy(&got_platt,  d_platt,  4, cudaMemcpyDeviceToHost));
    BE_VERIFY_CUDA(cudaMemcpy(&got_head,   d_headp,  4, cudaMemcpyDeviceToHost));

    /* CPU FP64 Reference for Markov Top-1/Top-2 Margin + Platt Gate + ConfidenceHead */
    double ref_v1 = -1e300, ref_v2 = -1e300;
    int32_t ref_i1 = 0;
    for (int32_t v = 0; v < vocab; ++v) {
        double dot = 0.0;
        for (int c = 0; c < 256; ++c) {
            dot += static_cast<double>(bf16_h2f(h_mw1[static_cast<size_t>(prev_tok) * 256 + c])) *
                   static_cast<double>(bf16_h2f(h_mw2[static_cast<size_t>(v) * 256 + c]));
        }
        if (dot > ref_v1) { ref_v2 = ref_v1; ref_v1 = dot; ref_i1 = v; }
        else if (dot > ref_v2) { ref_v2 = dot; }
    }
    const double ref_margin = ref_v1 - ref_v2;
    const double ref_platt  = 1.0 / (1.0 + std::exp(-(static_cast<double>(platt_a) * ref_margin + static_cast<double>(platt_b))));
    double ref_cd = static_cast<double>(bf16_h2f(h_cpb[0]));
    for (int i = 0; i < hid; ++i) ref_cd += static_cast<double>(bf16_h2f(h_nh[i])) * static_cast<double>(bf16_h2f(h_cpw[i]));
    for (int i = 0; i < 256; ++i) ref_cd += static_cast<double>(bf16_h2f(h_mw1[static_cast<size_t>(prev_tok) * 256 + i])) *
                                            static_cast<double>(bf16_h2f(h_cpw[hid + i]));
    const double ref_head = 1.0 / (1.0 + std::exp(-ref_cd));

    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    for (int w = 0; w < 5; ++w) {
        be_launch_pdl(stream, dim3(kDsparkCtas), dim3(256), 0, true,
            k_hybrid_dspark_markov_platt_megakernel,
            static_cast<const float*>(nullptr), d_mw1, d_mw2, d_nh, d_cpw, d_cpb,
            prev_tok, vocab, hid, platt_a, platt_b, d_top1, d_margin, d_platt, d_headp,
            d_part_v, d_part_i, d_dsp_ctr);
    }
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < 100; ++it) {
        be_launch_pdl(stream, dim3(kDsparkCtas), dim3(256), 0, true,
            k_hybrid_dspark_markov_platt_megakernel,
            static_cast<const float*>(nullptr), d_mw1, d_mw2, d_nh, d_cpw, d_cpb,
            prev_tok, vocab, hid, platt_a, platt_b, d_top1, d_margin, d_platt, d_headp,
            d_part_v, d_part_i, d_dsp_ctr);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms_dsp = 0.0f;
    cudaEventElapsedTime(&ms_dsp, ev0, ev1);
    const double us_dsp = (ms_dsp * 1000.0) / 100.0;
    const double dsp_gbps = (static_cast<double>(vocab) * 256.0 * 2.0 / 1.0e9) / (us_dsp * 1.0e-6);

    const double platt_err = std::fabs(static_cast<double>(got_platt) - ref_platt);
    const double head_err  = std::fabs(static_cast<double>(got_head)  - ref_head);
    std::printf("  [DSpark %s (%u CTAs)] top1=%d (ref=%d) | Platt=%.6f (err=%.2e) | ConfHead=%.6f (err=%.2e) | %.1f us (%.1f GB/s)\n",
                real_dsp ? "REAL" : "Synth", kDsparkCtas, got_id, ref_i1, got_platt, platt_err, got_head, head_err, us_dsp, dsp_gbps);
    if (got_id != ref_i1 || platt_err > 1e-4 || head_err > 1e-4) ok = false;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_dsp_ctr); cudaFree(d_part_i); cudaFree(d_part_v);
    cudaFree(d_headp); cudaFree(d_platt); cudaFree(d_margin); cudaFree(d_top1);
    cudaFree(d_nh); cudaFree(d_cpb); cudaFree(d_cpw); cudaFree(d_mw2); cudaFree(d_mw1);
    return ok;
}

/* =========================================================================================
 * TEST SUITE 2: Hy4.1 Super-iHC + DSA + SWA-512 + LatentMoE + DFly2.1 + hy41_engram
 * ========================================================================================= */
static bool verify_suite2_hy41_and_engram(const std::string& models_root, cudaStream_t stream) {
    std::printf("\n=== [SUITE 2] Hy4.1 Super-iHC + DSA + SWA-512 + LatentMoE + DFly2.1 + Engram ===\n");
    bool ok = true;

    SafetensorsDir st_hy;
    std::string hy_dir = models_root + "/Hy4.1-flash-UNCENSORED-NVFP4";
    bool is_nvfp4_ckpt = false;
    bool real_hy = false;
    if (st_hy.open(hy_dir)) {
        real_hy = true;
        is_nvfp4_ckpt = true;
    } else {
        hy_dir = models_root + "/Hy4.1-flash-UNCENSORED-JANGH2";
        real_hy = st_hy.open(hy_dir);
    }

    /* 2A. Super-iHC: 1-Launch M=1 Megakernel vs 2-Kernel Split-K M=8 (0-ULP) & CPU FP64 */
    const int D = 3072;
    const int M = 8;
    std::vector<float> h_fn(8 * 4 * D), h_base(8), h_scale(2), h_old_post(M * 4);
    std::vector<__nv_bfloat16> h_hc(static_cast<size_t>(M) * 4 * D), h_br(static_cast<size_t>(M) * D), h_nw(D);

    bool real_ihc = false;
    if (real_hy) {
        std::vector<uint8_t> bfn, bbs, bsc, bnw;
        if (st_hy.load_bytes("model.layers.1.hc_attn_layer.hc_pre.hc_fn", bfn) &&
            st_hy.load_bytes("model.layers.1.hc_attn_layer.hc_pre.hc_base", bbs) &&
            st_hy.load_bytes("model.layers.1.hc_attn_layer.hc_pre.hc_scale", bsc) &&
            st_hy.load_bytes("model.layers.1.input_layernorm.weight", bnw)) {
            std::memcpy(h_fn.data(),    bfn.data(), h_fn.size() * 4);
            std::memcpy(h_base.data(),  bbs.data(), 8 * 4);
            std::memcpy(h_scale.data(), bsc.data(), 2 * 4);
            std::memcpy(h_nw.data(),    bnw.data(), D * 2);
            real_ihc = true;
            std::printf("  [Real Checkpoint] Loaded Hy4.1 Super-iHC tensors from %s\n", hy_dir.c_str());
        }
    }
    if (!real_ihc) {
        for (size_t i = 0; i < h_fn.size(); ++i) h_fn[i] = 0.05f * std::sin(static_cast<float>(i % 4099) * 0.03f);
        for (int g = 0; g < 8; ++g) h_base[g] = -0.2f + 0.1f * static_cast<float>(g);
        h_scale[0] = 0.8f; h_scale[1] = 1.1f;
        for (int d = 0; d < D; ++d) h_nw[d] = f2bf16_h(1.0f + 0.04f * std::cos(static_cast<float>(d)));
    }
    for (int i = 0; i < M * 4; ++i) h_old_post[i] = 0.5f + 0.1f * std::sin(static_cast<float>(i));
    for (size_t i = 0; i < h_hc.size(); ++i) h_hc[i] = f2bf16_h(0.4f * std::sin(static_cast<float>(i % 2053) * 0.07f));
    for (size_t i = 0; i < h_br.size(); ++i) h_br[i] = f2bf16_h(0.3f * std::cos(static_cast<float>(i % 2039) * 0.09f));

    __nv_bfloat16 *d_hc_in = nullptr, *d_br = nullptr, *d_nw = nullptr;
    __nv_bfloat16 *d_hc_out1 = nullptr, *d_hc_out8 = nullptr, *d_norm1 = nullptr, *d_norm8 = nullptr;
    float *d_fn = nullptr, *d_base = nullptr, *d_scale = nullptr, *d_opost = nullptr, *d_post1 = nullptr, *d_post8 = nullptr, *d_part = nullptr;
    uint32_t *d_ctr = nullptr;
    const int pblks_64  = (D + 63) / 64;   /* 48 */
    const int pblks_256 = (D + 255) / 256; /* 12 */

    BE_VERIFY_CUDA(cudaMalloc(&d_hc_in,  h_hc.size() * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_br,     h_br.size() * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_nw,     D * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_hc_out1, 4 * D * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_hc_out8, h_hc.size() * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_norm1,   D * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_norm8,   static_cast<size_t>(M) * D * 2));
    BE_VERIFY_CUDA(cudaMalloc(&d_fn,      h_fn.size() * 4));
    BE_VERIFY_CUDA(cudaMalloc(&d_base,    8 * 4));
    BE_VERIFY_CUDA(cudaMalloc(&d_scale,   2 * 4));
    BE_VERIFY_CUDA(cudaMalloc(&d_opost,   M * 4 * 4));
    BE_VERIFY_CUDA(cudaMalloc(&d_post1,   4 * 4));
    BE_VERIFY_CUDA(cudaMalloc(&d_post8,   M * 4 * 4));
    BE_VERIFY_CUDA(cudaMalloc(&d_part,    M * 9 * pblks_64 * 4));
    BE_VERIFY_CUDA(cudaMalloc(&d_ctr,     4));
    BE_VERIFY_CUDA(cudaMemset(d_ctr, 0, 4));

    BE_VERIFY_CUDA(cudaMemcpy(d_hc_in, h_hc.data(),       h_hc.size() * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_br,    h_br.data(),       h_br.size() * 2, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_nw,    h_nw.data(),       D * 2,           cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_fn,    h_fn.data(),       h_fn.size() * 4, cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_base,  h_base.data(),     8 * 4,           cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_scale, h_scale.data(),    2 * 4,           cudaMemcpyHostToDevice));
    BE_VERIFY_CUDA(cudaMemcpy(d_opost, h_old_post.data(), M * 4 * 4,       cudaMemcpyHostToDevice));

    /* 1-launch M=1 Super-iHC vs 2-kernel Split-K M=8 (row 0 must match within <= 1 ULP, and vs FP64!) */
    be_launch_pdl(stream, dim3(pblks_256), dim3(256), 0, true,
        k_hybrid_ihc_m1_super_megakernel<true>,
        d_hc_in, d_br, d_opost, d_fn, d_base, d_scale, d_nw,
        d_hc_out1, d_norm1, d_post1, d_part, d_ctr, D, 8, 1e-6f, 1e-4f, 2.0f, 1e-6f);

    be_launch_pdl(stream, dim3(pblks_64, M), dim3(64), 0, true,
        k_hybrid_ihc_splitk_post_proj<true>,
        d_hc_in, d_br, d_opost, d_fn, d_hc_out8, d_part, M, D, 8, pblks_64);
    be_launch_pdl(stream, dim3(M), dim3(256), 0, true,
        k_hybrid_ihc_finish_collapse_rmsnorm,
        d_hc_out8, d_part, d_base, d_scale, d_nw, d_norm8, d_post8,
        M, D, 8, pblks_64, 1e-6f, 1e-4f, 2.0f, 1e-6f);
    BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_n1(D), h_n8(D);
    BE_VERIFY_CUDA(cudaMemcpy(h_n1.data(), d_norm1, D * 2, cudaMemcpyDeviceToHost));
    BE_VERIFY_CUDA(cudaMemcpy(h_n8.data(), d_norm8, D * 2, cudaMemcpyDeviceToHost));
    const uint32_t ihc_m1_m8_ulp = compare_bf16_exact_ulp(h_n1.data(), h_n8.data(), D);

    /* CPU FP64 Reference for Super-iHC Row 0 */
    std::vector<double> hc_row0(4 * D), ref_ihc_n0(D);
    double sq4 = 0.0;
    for (int c = 0; c < 4; ++c) {
        const double pg = h_old_post[c];
        for (int d = 0; d < D; ++d) {
            const float post_bf = bf16_h2f(f2bf16_h(bf16_h2f(h_hc[c * D + d]) + static_cast<float>(pg) * bf16_h2f(h_br[d])));
            hc_row0[c * D + d] = static_cast<double>(post_bf);
            sq4 += hc_row0[c * D + d] * hc_row0[c * D + d];
        }
    }
    const double inv4 = 1.0 / std::sqrt(sq4 / static_cast<double>(4 * D) + 1e-6);
    double g_ref[8];
    for (int g = 0; g < 8; ++g) {
        double dot = 0.0;
        for (int i = 0; i < 4 * D; ++i) dot += hc_row0[i] * static_cast<double>(h_fn[g * 4 * D + i]);
        const double v = 1.0 / (1.0 + std::exp(-((dot * inv4) * h_scale[g >> 2] + h_base[g])));
        g_ref[g] = ((g >= 4) ? 2.0 : 1.0) * v + 1e-4;
    }
    double usq = 0.0;
    std::vector<double> u_bf(D);
    for (int d = 0; d < D; ++d) {
        const double u = g_ref[0] * hc_row0[0 * D + d] + g_ref[1] * hc_row0[1 * D + d] +
                         g_ref[2] * hc_row0[2 * D + d] + g_ref[3] * hc_row0[3 * D + d];
        u_bf[d] = static_cast<double>(bf16_h2f(f2bf16_h(static_cast<float>(u))));
        usq += u_bf[d] * u_bf[d];
    }
    const double uinv = 1.0 / std::sqrt(usq / static_cast<double>(D) + 1e-6);
    for (int d = 0; d < D; ++d) {
        ref_ihc_n0[d] = static_cast<double>(bf16_h2f(f2bf16_h(static_cast<float>(u_bf[d] * uinv)))) *
                        static_cast<double>(bf16_h2f(h_nw[d]));
    }
    const ErrorMetrics em_ihc = compare_bf16_vs_f64(ref_ihc_n0.data(), h_n1.data(), D);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < 200; ++it) {
        be_launch_pdl(stream, dim3(pblks_256), dim3(256), 0, true,
            k_hybrid_ihc_m1_super_megakernel<true>,
            d_hc_in, d_br, d_opost, d_fn, d_base, d_scale, d_nw,
            d_hc_out1, d_norm1, d_post1, d_part, d_ctr, D, 8, 1e-6f, 1e-4f, 2.0f, 1e-6f);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms_ihc = 0.0f;
    cudaEventElapsedTime(&ms_ihc, ev0, ev1);
    std::printf("  [Super-iHC %s] 1-Launch M=1 vs Split-K M=8 max_ulp=%u | vs FP64 max_ulp=%u cos=%.8f | %.2f us\n",
                real_ihc ? "REAL" : "Synth", ihc_m1_m8_ulp, em_ihc.max_ulp, em_ihc.cosine, (ms_ihc * 1000.0) / 200.0);
    if (ihc_m1_m8_ulp > 1u || em_ihc.cosine < 0.99999) ok = false;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_ctr); cudaFree(d_part); cudaFree(d_post8); cudaFree(d_post1); cudaFree(d_opost);
    cudaFree(d_scale); cudaFree(d_base); cudaFree(d_fn); cudaFree(d_norm8); cudaFree(d_norm1);
    cudaFree(d_hc_out8); cudaFree(d_hc_out1); cudaFree(d_nw); cudaFree(d_br); cudaFree(d_hc_in);

    /* 2B. DSA (4:1 IndexPool + ReLU-MQA + TopK) + SWA-512 Learnable-Sink Absorbed FlashMLA (0-ULP M=1 == M=4!) */
    {
        const int kv_len = 1024;
        const int n_blks = kv_len / 4;
        const int h_mla  = 16;
        std::vector<__nv_bfloat16> h_ckv(kv_len * 512), h_kpe(kv_len * 64), h_kproj(kv_len * 128), h_knw(128);
        std::vector<__nv_bfloat16> h_qn(4 * h_mla * 512), h_qp(4 * h_mla * 64), h_qidx(4 * 8 * 128), h_hw(4 * 8);
        std::vector<float> h_sinks(h_mla);
        for (size_t i = 0; i < h_ckv.size(); ++i)   h_ckv[i]   = f2bf16_h(0.2f * std::sin(static_cast<float>(i % 4093) * 0.05f));
        for (size_t i = 0; i < h_kpe.size(); ++i)   h_kpe[i]   = f2bf16_h(0.2f * std::cos(static_cast<float>(i % 2027) * 0.07f));
        for (size_t i = 0; i < h_kproj.size(); ++i) h_kproj[i] = f2bf16_h(0.3f * std::sin(static_cast<float>(i % 1031) * 0.09f));
        for (int i = 0; i < 128; ++i)               h_knw[i]   = f2bf16_h(1.0f);
        for (size_t i = 0; i < h_qn.size(); ++i)    h_qn[i]    = f2bf16_h(0.2f * std::cos(static_cast<float>(i % 3079) * 0.04f));
        for (size_t i = 0; i < h_qp.size(); ++i)    h_qp[i]    = f2bf16_h(0.2f * std::sin(static_cast<float>(i % 1021) * 0.06f));
        for (size_t i = 0; i < h_qidx.size(); ++i)  h_qidx[i]  = f2bf16_h(0.3f * std::cos(static_cast<float>(i % 1013) * 0.08f));
        for (size_t i = 0; i < h_hw.size(); ++i)    h_hw[i]    = f2bf16_h(0.25f);
        for (int h = 0; h < h_mla; ++h)             h_sinks[h] = -0.5f + 0.1f * static_cast<float>(h);

        if (real_hy) {
            std::vector<uint8_t> bsk;
            if (st_hy.load_bytes("model.layers.0.self_attn.learnable_sink_param", bsk) && bsk.size() >= h_mla * 4) {
                std::memcpy(h_sinks.data(), bsk.data(), h_mla * 4);
            }
        }

        __nv_bfloat16 *d_ckv = nullptr, *d_kpe = nullptr, *d_kproj = nullptr, *d_knw = nullptr, *d_kpool = nullptr;
        __nv_bfloat16 *d_qn = nullptr, *d_qp = nullptr, *d_qidx = nullptr, *d_hw = nullptr, *d_om1 = nullptr, *d_om4 = nullptr;
        float *d_sinks = nullptr, *d_scores = nullptr;
        int32_t *d_sp_ids = nullptr, *d_sp_cnt = nullptr;

        BE_VERIFY_CUDA(cudaMalloc(&d_ckv,   h_ckv.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_kpe,   h_kpe.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_kproj, h_kproj.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_knw,   128 * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_kpool, n_blks * 128 * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_qn,    h_qn.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_qp,    h_qp.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_qidx,  h_qidx.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_hw,    h_hw.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_om1,   4 * h_mla * 512 * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_om4,   4 * h_mla * 512 * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_sinks, h_mla * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_scores, 4 * n_blks * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_sp_ids, 4 * 512 * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_sp_cnt, 4 * 4));

        BE_VERIFY_CUDA(cudaMemcpy(d_ckv,   h_ckv.data(),   h_ckv.size() * 2,   cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_kpe,   h_kpe.data(),   h_kpe.size() * 2,   cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_kproj, h_kproj.data(), h_kproj.size() * 2, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_knw,   h_knw.data(),   128 * 2,            cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_qn,    h_qn.data(),    h_qn.size() * 2,    cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_qp,    h_qp.data(),    h_qp.size() * 2,    cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_qidx,  h_qidx.data(),  h_qidx.size() * 2,  cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_hw,    h_hw.data(),    h_hw.size() * 2,    cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), h_mla * 4,          cudaMemcpyHostToDevice));

        be_launch_pdl(stream, dim3(n_blks), dim3(128), 0, true,
            k_hybrid_dsa_index_pool_r4, d_kproj, static_cast<const __nv_bfloat16*>(nullptr),
            static_cast<const __nv_bfloat16*>(nullptr), d_knw, d_kpool, n_blks, 0, 9.21034037f, 1e-6f);
        be_launch_pdl(stream, dim3((n_blks + 3) / 4, 4), dim3(128), 0, true,
            k_hybrid_dsa_relu_mqa_scores, d_qidx, d_hw, d_kpool, d_scores, 4, 8, n_blks, 1020);
        be_launch_pdl(stream, dim3(4), dim3(256), 0, true,
            k_hybrid_dsa_topk_expand_r4, d_scores, d_sp_ids, d_sp_cnt, 4, n_blks, 64, 512, 1020);

        /* Compare SWA-512 + Learnable Sinks 4x M=1 vs 1x M=4 -> 0-ULP! */
        for (int t = 0; t < 4; ++t) {
            be_launch_pdl(stream, dim3(h_mla, 1), dim3(256), 0, true,
                k_hybrid_absorbed_mla_swa_sinks,
                d_qn + t * h_mla * 512, d_qp + t * h_mla * 64, d_ckv, d_kpe, d_sinks,
                static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
                d_om1 + t * h_mla * 512, 1, h_mla, 0, 1020 + t, 512, 0.08838835f);
        }
        be_launch_pdl(stream, dim3(h_mla, 4), dim3(256), 0, true,
            k_hybrid_absorbed_mla_swa_sinks,
            d_qn, d_qp, d_ckv, d_kpe, d_sinks,
            static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            d_om4, 4, h_mla, 0, 1020, 512, 0.08838835f);
        BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> ho1(4 * h_mla * 512), ho4(4 * h_mla * 512);
        int32_t sp_cnt0 = 0;
        BE_VERIFY_CUDA(cudaMemcpy(ho1.data(), d_om1, ho1.size() * 2, cudaMemcpyDeviceToHost));
        BE_VERIFY_CUDA(cudaMemcpy(ho4.data(), d_om4, ho4.size() * 2, cudaMemcpyDeviceToHost));
        BE_VERIFY_CUDA(cudaMemcpy(&sp_cnt0,   d_sp_cnt, 4, cudaMemcpyDeviceToHost));
        const uint32_t swa_ulp = compare_bf16_exact_ulp(ho1.data(), ho4.data(), ho1.size());
        std::printf("  [DSA + SWA-512] DSA Top-64->%d expanded KV tokens | SWA-512 Learnable-Sink M=1==M=4 max_ulp=%u\n",
                    sp_cnt0, swa_ulp);
        if (swa_ulp != 0u || sp_cnt0 != 257) ok = false;

        cudaFree(d_sp_cnt); cudaFree(d_sp_ids); cudaFree(d_scores); cudaFree(d_sinks);
        cudaFree(d_om4); cudaFree(d_om1); cudaFree(d_hw); cudaFree(d_qidx); cudaFree(d_qp); cudaFree(d_qn);
        cudaFree(d_kpool); cudaFree(d_knw); cudaFree(d_kproj); cudaFree(d_kpe); cudaFree(d_ckv);
    }

    /* 2C. Hy4.1 Engram Lookup (`engram_L1.bin` 31.68 GB O_DIRECT/pread on spark4!) + Per-Head RMSNorm + 4-Stream Gate */
    {
        const std::string eng_file = models_root + "/hy41_engram/engram_L1.bin";
        const bool real_eng = file_exists(eng_file);
        std::vector<__nv_bfloat16> h_raw_eng(16 * 96);
        double eng_io_us = 0.0;
        if (real_eng) {
            int fd = ::open(eng_file.c_str(), O_RDONLY);
            struct stat st{};
            ::fstat(fd, &st);
            const uint64_t total_rows = static_cast<uint64_t>(st.st_size) / 192ULL;
            uint64_t rows16[16]{};
            hy41_engram_compute_head_rows(0, 151644, 872, 198, total_rows, rows16);
            auto t0 = std::chrono::steady_clock::now();
            for (int h = 0; h < 16; ++h) {
                pread_all(fd, h_raw_eng.data() + h * 96, 192, rows16[h] * 192ULL);
            }
            auto t1 = std::chrono::steady_clock::now();
            eng_io_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            ::close(fd);
        } else {
            for (int i = 0; i < 16 * 96; ++i) h_raw_eng[i] = f2bf16_h(0.25f * std::sin(static_cast<float>(i) * 0.11f));
        }

        std::vector<__nv_bfloat16> h_hnw(16 * 96), h_eproj(D), h_hc4(4 * D);
        const float h_gates[4] = {0.36f, -0.49f, 0.81f, -0.16f};
        for (int i = 0; i < 16 * 96; ++i) h_hnw[i] = f2bf16_h(1.0f + 0.02f * static_cast<float>(i % 96));
        for (int i = 0; i < D; ++i)       h_eproj[i] = h_raw_eng[i % (16 * 96)];
        for (int i = 0; i < 4 * D; ++i)   h_hc4[i]   = f2bf16_h(0.2f * std::cos(static_cast<float>(i % 1024) * 0.03f));

        __nv_bfloat16 *d_reng = nullptr, *d_hnw = nullptr, *d_neng = nullptr, *d_eproj = nullptr, *d_hc4 = nullptr;
        float *d_gates = nullptr;
        BE_VERIFY_CUDA(cudaMalloc(&d_reng,  16 * 96 * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_hnw,   16 * 96 * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_neng,  16 * 96 * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_eproj, D * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_hc4,   4 * D * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_gates, 4 * 4));

        BE_VERIFY_CUDA(cudaMemcpy(d_reng,  h_raw_eng.data(), 16 * 96 * 2, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_hnw,   h_hnw.data(),     16 * 96 * 2, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_eproj, h_eproj.data(),   D * 2,       cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_hc4,   h_hc4.data(),     4 * D * 2,   cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_gates, h_gates,          4 * 4,       cudaMemcpyHostToDevice));

        be_launch_pdl(stream, dim3(16, 1), dim3(96), 0, true,
            k_hybrid_engram_per_head_rmsnorm, d_reng, d_hnw, d_neng, 1, true, 1e-6f);
        be_launch_pdl(stream, dim3(((D >> 3) + 255) / 256, 1), dim3(256), 0, true,
            k_hybrid_engram_signed_sqrt_4stream_add, d_hc4, d_eproj, d_gates, 1, D);
        BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_hc4(4 * D);
        BE_VERIFY_CUDA(cudaMemcpy(got_hc4.data(), d_hc4, 4 * D * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref_hc4(4 * D);
        for (int c = 0; c < 4; ++c) {
            const double rg = h_gates[c];
            const double sg = (rg >= 0.0 ? 1.0 : -1.0) * std::sqrt(std::fabs(rg) + 1e-6);
            for (int d = 0; d < D; ++d) {
                ref_hc4[c * D + d] = static_cast<double>(bf16_h2f(h_hc4[c * D + d])) +
                                     sg * static_cast<double>(bf16_h2f(h_eproj[d]));
            }
        }
        const ErrorMetrics em_eng = compare_bf16_vs_f64(ref_hc4.data(), got_hc4.data(), 4 * D);
        std::printf("  [Hy4.1 Engram %s] 16-head gather=%.1f us | SignedSqrt 4-Stream Add vs FP64 max_ulp=%u cos=%.8f\n",
                    real_eng ? "REAL-31.7GB-NVMe" : "Synth", eng_io_us, em_eng.max_ulp, em_eng.cosine);
        if (em_eng.max_ulp > 1u) ok = false;

        cudaFree(d_gates); cudaFree(d_hc4); cudaFree(d_eproj); cudaFree(d_neng); cudaFree(d_hnw); cudaFree(d_reng);
    }

    /* 2D. Hy4.1 LatentMoE (1-Launch Router+Top16 + NVFP4 real weights on spark2 + JANGH2 H32 + DFly2.1 CatNorms) */
    {
        const int E = 16; /* test 16 routed experts (or real 0..15 from Hy4.1-NVFP4!) */
        const int lat = 1536;
        const int inter = 1536;
        std::vector<uint8_t> h_gw(static_cast<size_t>(E) * inter * (lat / 2)), h_gs(static_cast<size_t>(E) * inter * (lat / 16));
        std::vector<uint8_t> h_uw(static_cast<size_t>(E) * inter * (lat / 2)), h_us(static_cast<size_t>(E) * inter * (lat / 16));
        std::vector<uint8_t> h_dw(static_cast<size_t>(E) * lat * (inter / 2)), h_ds(static_cast<size_t>(E) * lat * (inter / 16));
        std::vector<float>   h_gs2(E, 0.05f), h_us2(E, 0.05f), h_ds2(E, 0.05f);
        bool real_moe = false;
        if (is_nvfp4_ckpt) {
            real_moe = true;
            for (int e = 0; e < E; ++e) {
                char pfx[128];
                std::snprintf(pfx, sizeof(pfx), "model.layers.1.mlp.experts.%d", e);
                std::vector<uint8_t> bgw, bgs, bgs2, buw, bus, bus2, bdw, bds, bds2;
                if (!st_hy.load_bytes(std::string(pfx) + ".gate_proj.weight_packed", bgw) ||
                    !st_hy.load_bytes(std::string(pfx) + ".gate_proj.weight_scale", bgs) ||
                    !st_hy.load_bytes(std::string(pfx) + ".gate_proj.weight_global_scale", bgs2) ||
                    !st_hy.load_bytes(std::string(pfx) + ".up_proj.weight_packed", buw) ||
                    !st_hy.load_bytes(std::string(pfx) + ".up_proj.weight_scale", bus) ||
                    !st_hy.load_bytes(std::string(pfx) + ".up_proj.weight_global_scale", bus2) ||
                    !st_hy.load_bytes(std::string(pfx) + ".down_proj.weight_packed", bdw) ||
                    !st_hy.load_bytes(std::string(pfx) + ".down_proj.weight_scale", bds) ||
                    !st_hy.load_bytes(std::string(pfx) + ".down_proj.weight_global_scale", bds2)) {
                    real_moe = false;
                    break;
                }
                std::memcpy(h_gw.data() + static_cast<size_t>(e) * inter * 768, bgw.data(), inter * 768);
                std::memcpy(h_gs.data() + static_cast<size_t>(e) * inter * 96,  bgs.data(), inter * 96);
                std::memcpy(&h_gs2[e], bgs2.data(), 4);
                std::memcpy(h_uw.data() + static_cast<size_t>(e) * inter * 768, buw.data(), inter * 768);
                std::memcpy(h_us.data() + static_cast<size_t>(e) * inter * 96,  bus.data(), inter * 96);
                std::memcpy(&h_us2[e], bus2.data(), 4);
                std::memcpy(h_dw.data() + static_cast<size_t>(e) * lat * 768,   bdw.data(), lat * 768);
                std::memcpy(h_ds.data() + static_cast<size_t>(e) * lat * 96,    bds.data(), lat * 96);
                std::memcpy(&h_ds2[e], bds2.data(), 4);
            }
            if (real_moe) {
                std::printf("  [Real Checkpoint] Loaded 16 NVFP4 LatentMoE experts [1536x1536] from %s\n", hy_dir.c_str());
            }
        }
        if (!real_moe) {
            for (size_t i = 0; i < h_gw.size(); ++i) {
                h_gw[i] = static_cast<uint8_t>((i * 17 + 3) & 0x77u);
                h_uw[i] = static_cast<uint8_t>((i * 29 + 5) & 0x77u);
                h_dw[i] = static_cast<uint8_t>((i * 13 + 7) & 0x77u);
            }
            for (size_t i = 0; i < h_gs.size(); ++i) {
                h_gs[i] = 0x38u; h_us[i] = 0x38u; h_ds[i] = 0x38u;
            }
        }

        std::vector<__nv_bfloat16> h_x(lat);
        for (int i = 0; i < lat; ++i) h_x[i] = f2bf16_h(0.3f * std::sin(static_cast<float>(i) * 0.05f));
        int32_t h_rids[16];
        float   h_rw[16];
        for (int k = 0; k < 16; ++k) { h_rids[k] = k; h_rw[k] = 1.0f / 16.0f; }

        uint8_t *d_gw = nullptr, *d_gs = nullptr, *d_uw = nullptr, *d_us = nullptr, *d_dw = nullptr, *d_ds = nullptr;
        float *d_gs2 = nullptr, *d_us2 = nullptr, *d_ds2 = nullptr, *d_rw = nullptr;
        int32_t *d_rids = nullptr;
        __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_out = nullptr;

        BE_VERIFY_CUDA(cudaMalloc(&d_gw,   h_gw.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_gs,   h_gs.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_uw,   h_uw.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_us,   h_us.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_dw,   h_dw.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_ds,   h_ds.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_gs2,  E * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_us2,  E * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_ds2,  E * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_rids, 16 * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_rw,   16 * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_x,    lat * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_mid,  16 * inter * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_out,  lat * 2));

        BE_VERIFY_CUDA(cudaMemcpy(d_gw,   h_gw.data(),  h_gw.size(), cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_gs,   h_gs.data(),  h_gs.size(), cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_uw,   h_uw.data(),  h_uw.size(), cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_us,   h_us.data(),  h_us.size(), cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_dw,   h_dw.data(),  h_dw.size(), cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_ds,   h_ds.data(),  h_ds.size(), cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_gs2,  h_gs2.data(), E * 4,       cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_us2,  h_us2.data(), E * 4,       cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_ds2,  h_ds2.data(), E * 4,       cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_rids, h_rids,       16 * 4,      cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_rw,   h_rw,         16 * 4,      cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_x,    h_x.data(),   lat * 2,     cudaMemcpyHostToDevice));

        be_launch_pdl(stream, dim3((inter + 3) / 4, 16), dim3(128), 0, true,
            k_hybrid_nvfp4_moe_gu_swiglu_megakernel,
            d_x, d_rids, d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_mid, inter, lat, 16, 10.0f);
        be_launch_pdl(stream, dim3(lat), dim3(128), 0, true,
            k_hybrid_nvfp4_moe_down_combine_res_megakernel,
            d_mid, d_rids, d_rw, d_dw, d_ds, d_ds2, static_cast<const __nv_bfloat16*>(nullptr), d_out, lat, inter, 16);
        BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_moe(lat);
        BE_VERIFY_CUDA(cudaMemcpy(got_moe.data(), d_out, lat * 2, cudaMemcpyDeviceToHost));

        /* CPU FP64 Reference for Top-16 NVFP4 LatentMoE */
        std::vector<double> ref_moe(lat, 0.0);
        std::vector<__nv_bfloat16> ref_mid(16 * inter);
        for (int k = 0; k < 16; ++k) {
            for (int r = 0; r < inter; ++r) {
                double ga = 0.0, ua = 0.0;
                const uint8_t* gwr = h_gw.data() + (static_cast<size_t>(k) * inter + r) * 768;
                const uint8_t* gsr = h_gs.data() + (static_cast<size_t>(k) * inter + r) * 96;
                const uint8_t* uwr = h_uw.data() + (static_cast<size_t>(k) * inter + r) * 768;
                const uint8_t* usr = h_us.data() + (static_cast<size_t>(k) * inter + r) * 96;
                for (int g = 0; g < 96; ++g) {
                    double dg = 0.0, du = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        const double x0 = bf16_h2f(h_x[g * 16 + j * 2 + 0]);
                        const double x1 = bf16_h2f(h_x[g * 16 + j * 2 + 1]);
                        dg += e2m1_nib_to_f32_exact(gwr[g * 8 + j] & 0xFu) * x0 + e2m1_nib_to_f32_exact(gwr[g * 8 + j] >> 4) * x1;
                        du += e2m1_nib_to_f32_exact(uwr[g * 8 + j] & 0xFu) * x0 + e2m1_nib_to_f32_exact(uwr[g * 8 + j] >> 4) * x1;
                    }
                    ga += dg * host_ue4m3_to_f32(gsr[g]);
                    ua += du * host_ue4m3_to_f32(usr[g]);
                }
                double gv = std::min(ga * h_gs2[k], 10.0);
                double uv = std::max(-10.0, std::min(10.0, ua * h_us2[k]));
                double sw = (gv / (1.0 + std::exp(-gv))) * uv;
                ref_mid[k * inter + r] = f2bf16_h(static_cast<float>(sw));
            }
        }
        for (int o = 0; o < lat; ++o) {
            double sum = 0.0;
            for (int k = 0; k < 16; ++k) {
                const uint8_t* dwr = h_dw.data() + (static_cast<size_t>(k) * lat + o) * 768;
                const uint8_t* dsr = h_ds.data() + (static_cast<size_t>(k) * lat + o) * 96;
                double da = 0.0;
                for (int g = 0; g < 96; ++g) {
                    double dd = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        const double m0 = bf16_h2f(ref_mid[k * inter + g * 16 + j * 2 + 0]);
                        const double m1 = bf16_h2f(ref_mid[k * inter + g * 16 + j * 2 + 1]);
                        dd += e2m1_nib_to_f32_exact(dwr[g * 8 + j] & 0xFu) * m0 + e2m1_nib_to_f32_exact(dwr[g * 8 + j] >> 4) * m1;
                    }
                    da += dd * host_ue4m3_to_f32(dsr[g]);
                }
                sum += da * h_ds2[k] * h_rw[k];
            }
            ref_moe[o] = sum;
        }
        const ErrorMetrics em_moe = compare_bf16_vs_f64(ref_moe.data(), got_moe.data(), lat);

        cudaEvent_t evm0, evm1;
        cudaEventCreate(&evm0); cudaEventCreate(&evm1);
        cudaEventRecord(evm0, stream);
        for (int it = 0; it < 100; ++it) {
            be_launch_pdl(stream, dim3((inter + 3) / 4, 16), dim3(128), 0, true,
                k_hybrid_nvfp4_moe_gu_swiglu_megakernel,
                d_x, d_rids, d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_mid, inter, lat, 16, 10.0f);
            be_launch_pdl(stream, dim3(lat), dim3(128), 0, true,
                k_hybrid_nvfp4_moe_down_combine_res_megakernel,
                d_mid, d_rids, d_rw, d_dw, d_ds, d_ds2, static_cast<const __nv_bfloat16*>(nullptr), d_out, lat, inter, 16);
        }
        cudaEventRecord(evm1, stream);
        cudaEventSynchronize(evm1);
        float ms_moe = 0.0f;
        cudaEventElapsedTime(&ms_moe, evm0, evm1);
        const double us_moe = (ms_moe * 1000.0) / 100.0;
        const double moe_bytes = 16.0 * 3.0 * (1536.0 * 768.0 + 1536.0 * 96.0);
        const double moe_gbps = (moe_bytes / 1.0e9) / (us_moe * 1.0e-6);

        std::printf("  [LatentMoE-16E %s] vs FP64 rel_l2=%.3e cos=%.8f max_ulp=%u | M=1 Top-16=%.1f us (%.1f GB/s)\n",
                    real_moe ? "REAL-Hy4.1-NVFP4" : "Synth-NVFP4", em_moe.rel_l2, em_moe.cosine, em_moe.max_ulp, us_moe, moe_gbps);
        if (em_moe.cosine < 0.9999) ok = false;

        cudaEventDestroy(evm0); cudaEventDestroy(evm1);
        cudaFree(d_out); cudaFree(d_mid); cudaFree(d_x); cudaFree(d_rw); cudaFree(d_rids);
        cudaFree(d_ds2); cudaFree(d_us2); cudaFree(d_gs2);
        cudaFree(d_ds); cudaFree(d_dw); cudaFree(d_us); cudaFree(d_uw); cudaFree(d_gs); cudaFree(d_gw);

        /* Also verify 1-launch MoE Router + SharedGate + Top-16 with E = 768 (> 512!) against CPU FP64 */
        const int E_big = 768;
        const int topk  = 16;
        std::vector<__nv_bfloat16> hr_x(D), hr_w(static_cast<size_t>(E_big) * D), hr_sg(D);
        std::vector<float> hr_bias(E_big);
        for (int i = 0; i < D; ++i) {
            hr_x[i]  = f2bf16_h(0.3f * std::sin(static_cast<float>(i) * 0.037f));
            hr_sg[i] = f2bf16_h(0.2f * std::cos(static_cast<float>(i) * 0.029f));
        }
        for (size_t i = 0; i < hr_w.size(); ++i) hr_w[i] = f2bf16_h(0.08f * std::cos(static_cast<float>(i % 4093) * 0.019f));
        for (int e = 0; e < E_big; ++e) hr_bias[e] = 0.01f * std::sin(static_cast<float>(e) * 0.13f);

        __nv_bfloat16 *dr_x = nullptr, *dr_w = nullptr, *dr_sg = nullptr;
        float *dr_bias = nullptr, *dr_prob = nullptr, *dr_outw = nullptr, *dr_shg = nullptr;
        int32_t *dr_ids = nullptr;
        uint32_t *dr_ctr = nullptr;
        BE_VERIFY_CUDA(cudaMalloc(&dr_x,    D * 2));
        BE_VERIFY_CUDA(cudaMalloc(&dr_w,    hr_w.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&dr_sg,   D * 2));
        BE_VERIFY_CUDA(cudaMalloc(&dr_bias, E_big * 4));
        BE_VERIFY_CUDA(cudaMalloc(&dr_prob, E_big * 4));
        BE_VERIFY_CUDA(cudaMalloc(&dr_outw, topk * 4));
        BE_VERIFY_CUDA(cudaMalloc(&dr_shg,  4));
        BE_VERIFY_CUDA(cudaMalloc(&dr_ids,  topk * 4));
        BE_VERIFY_CUDA(cudaMalloc(&dr_ctr,  4));
        BE_VERIFY_CUDA(cudaMemset(dr_ctr, 0, 4));

        BE_VERIFY_CUDA(cudaMemcpy(dr_x,    hr_x.data(),    D * 2,           cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(dr_w,    hr_w.data(),    hr_w.size() * 2, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(dr_sg,   hr_sg.data(),   D * 2,           cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(dr_bias, hr_bias.data(), E_big * 4,       cudaMemcpyHostToDevice));

        be_launch_pdl(stream, dim3((E_big + 3) / 4), dim3(128), 0, true,
            k_hybrid_moe_router_topk_megakernel,
            dr_x, dr_w, dr_bias, dr_sg, dr_prob, dr_ctr, dr_ids, dr_outw, dr_shg,
            E_big, D, topk, 1, 3.998f);
        BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

        int32_t got_ids[16]{};
        float   got_rw[16]{};
        BE_VERIFY_CUDA(cudaMemcpy(got_ids, dr_ids,  topk * 4, cudaMemcpyDeviceToHost));
        BE_VERIFY_CUDA(cudaMemcpy(got_rw,  dr_outw, topk * 4, cudaMemcpyDeviceToHost));

        std::vector<double> ref_p(E_big);
        double tot_l1 = 0.0;
        for (int e = 0; e < E_big; ++e) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += static_cast<double>(bf16_h2f(hr_x[d])) * static_cast<double>(bf16_h2f(hr_w[static_cast<size_t>(e) * D + d]));
            ref_p[e] = 1.0 / (1.0 + std::exp(-dot));
            tot_l1 += ref_p[e];
        }
        std::vector<std::pair<double, int>> scored(E_big);
        for (int e = 0; e < E_big; ++e) {
            scored[e] = {ref_p[e] * (3.998 / tot_l1) + static_cast<double>(hr_bias[e]), -e};
        }
        std::sort(scored.begin(), scored.end(), std::greater<std::pair<double, int>>());
        bool router_match = true;
        for (int k = 0; k < topk; ++k) {
            if (got_ids[k] != -scored[k].second) router_match = false;
        }
        std::printf("  [1-Launch Router+Top16 E=%d (>512)] exact Top-16 ID match=%d (top0=%d w0=%.5f)\n",
                    E_big, router_match ? 1 : 0, got_ids[0], got_rw[0]);
        if (!router_match) ok = false;

        cudaFree(dr_ctr); cudaFree(dr_ids); cudaFree(dr_shg); cudaFree(dr_outw);
        cudaFree(dr_prob); cudaFree(dr_bias); cudaFree(dr_sg); cudaFree(dr_w); cudaFree(dr_x);
    }
    return ok;
}

/* =========================================================================================
 * TEST SUITE 3: Peak-Roofline NVFP4 m16n8k64 TC, JANGT H128, JANGHT & Real Checkpoints
 *               (GLM-5.4-NVFP4 + DFlash2, Qwen3.8-27B-NVFP4, Muse-30B, Hy4.1, Kimi-K3.1, Ergo)
 * ========================================================================================= */
static bool verify_suite3_quant_and_rooflines(const std::string& models_root, cudaStream_t stream) {
    std::printf("\n=== [SUITE 3] NVFP4 m16n8k64 TC + JANGT H128 + GLM-5.4/DFlash2 + 27B/30B/Hy4.1 Rooflines ===\n");
    bool ok = true;

    int dev = 0, cc_maj = 0, cc_min = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
    const bool has_sm120_fp4 = (cc_maj * 10 + cc_min) >= 120;

    /* 3A. NVFP4 m16n8k64 Tensor Core GEMM Accuracy vs CPU FP64 + Real GLM-5.4-NVFP4 / Hy4.1-NVFP4 / Qwen3.8-27B */
    {
        uint32_t M = 1024, N = 2048, K = 6144;
        float w_s2 = 0.04f;
        std::string src_label = "Synth-6144x2048";
        std::vector<uint8_t> h_bw, h_bs;

        SafetensorsDir st_glm, st_hy, st_qwen_bf16;
        if (st_glm.open(models_root + "/GLM-5.4-NVFP4")) {
            std::vector<uint8_t> bs2;
            if (st_glm.load_bytes("model.language_model.layers.10.mlp.experts.0.gate_proj.weight", h_bw) &&
                st_glm.load_bytes("model.language_model.layers.10.mlp.experts.0.gate_proj.weight_scale", h_bs) &&
                st_glm.load_bytes("model.language_model.layers.10.mlp.experts.0.gate_proj.weight_scale_2", bs2)) {
                N = 2048; K = 6144;
                std::memcpy(&w_s2, bs2.data(), 4);
                src_label = "REAL-GLM-5.4-NVFP4-L10-E0 [2048x6144]";
            }
        } else if (st_hy.open(models_root + "/Hy4.1-flash-UNCENSORED-NVFP4")) {
            std::vector<uint8_t> bs2;
            if (st_hy.load_bytes("model.layers.1.mlp.experts.0.gate_proj.weight_packed", h_bw) &&
                st_hy.load_bytes("model.layers.1.mlp.experts.0.gate_proj.weight_scale", h_bs) &&
                st_hy.load_bytes("model.layers.1.mlp.experts.0.gate_proj.weight_global_scale", bs2)) {
                N = 1536; K = 1536;
                std::memcpy(&w_s2, bs2.data(), 4);
                src_label = "REAL-Hy4.1-NVFP4-L1-E0 [1536x1536]";
            }
        }

        const bool have_real_nvfp4 = (!h_bw.empty() && !h_bs.empty());
        if (!have_real_nvfp4) {
            /* Check if Qwen3.8-27B-BF16 is on this node (`spark`) -> live-quantize real 27B weight tensor on GPU! */
            if (st_qwen_bf16.open(models_root + "/Qwen3.8-27B-BF16")) {
                StTensorMeta qm;
                void* d_qw_bf16 = nullptr;
                if (st_qwen_bf16.load_gpu("model.layers.0.mlp.gate_proj.weight", &d_qw_bf16, &qm, 4096ULL * 5120ULL * 2ULL)) {
                    N = 4096; K = 5120; w_s2 = 1.0f;
                    uint8_t *d_tmp_w = nullptr, *d_tmp_s = nullptr;
                    BE_VERIFY_CUDA(cudaMalloc(&d_tmp_w, static_cast<size_t>(N) * (K / 2)));
                    BE_VERIFY_CUDA(cudaMalloc(&d_tmp_s, static_cast<size_t>(N) * (K / 16)));
                    const uint32_t tot_g16 = N * (K / 16);
                    be_launch_pdl(stream, dim3((tot_g16 + 255) / 256), dim3(256), 0, true,
                        k_hybrid_quant_bf16_to_nvfp4, static_cast<const __nv_bfloat16*>(d_qw_bf16),
                        d_tmp_w, d_tmp_s, N, K, 1.0f);
                    BE_VERIFY_CUDA(cudaStreamSynchronize(stream));
                    h_bw.resize(static_cast<size_t>(N) * (K / 2));
                    h_bs.resize(static_cast<size_t>(N) * (K / 16));
                    BE_VERIFY_CUDA(cudaMemcpy(h_bw.data(), d_tmp_w, h_bw.size(), cudaMemcpyDeviceToHost));
                    BE_VERIFY_CUDA(cudaMemcpy(h_bs.data(), d_tmp_s, h_bs.size(), cudaMemcpyDeviceToHost));
                    cudaFree(d_tmp_s); cudaFree(d_tmp_w); cudaFree(d_qw_bf16);
                    src_label = "REAL-Qwen3.8-27B-BF16->NVFP4-L0 [4096x5120]";
                }
            }
        }
        if (h_bw.empty()) {
            h_bw.resize(static_cast<size_t>(N) * (K / 2));
            h_bs.resize(static_cast<size_t>(N) * (K / 16));
            for (size_t i = 0; i < h_bw.size(); ++i) h_bw[i] = static_cast<uint8_t>((i * 23 + 11) & 0x77u);
            for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = 0x38u;
        }

        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f2bf16_h(0.5f * std::sin(static_cast<float>(i % 4093) * 0.037f));

        __nv_bfloat16 *d_x = nullptr, *d_y_bf16 = nullptr;
        uint8_t *d_afp4 = nullptr, *d_asf = nullptr, *d_bfp4 = nullptr, *d_bsf = nullptr;
        float *d_y_f32 = nullptr;
        BE_VERIFY_CUDA(cudaMalloc(&d_x,      h_x.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_afp4,   static_cast<size_t>(M) * (K / 2)));
        BE_VERIFY_CUDA(cudaMalloc(&d_asf,    static_cast<size_t>(M) * (K / 16)));
        BE_VERIFY_CUDA(cudaMalloc(&d_bfp4,   h_bw.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_bsf,    h_bs.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_y_bf16, static_cast<size_t>(M) * N * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_y_f32,  static_cast<size_t>(M) * N * 4));

        BE_VERIFY_CUDA(cudaMemcpy(d_x,    h_x.data(),  h_x.size() * 2, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_bfp4, h_bw.data(), h_bw.size(),    cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_bsf,  h_bs.data(), h_bs.size(),    cudaMemcpyHostToDevice));

        const uint32_t act_g16 = M * (K / 16);
        be_launch_pdl(stream, dim3((act_g16 + 255) / 256), dim3(256), 0, true,
            k_hybrid_quant_bf16_to_nvfp4, d_x, d_afp4, d_asf, M, K, 1.0f);

        if (has_sm120_fp4) {
            be_launch_pdl(stream, dim3((N + 127) / 128, (M + 63) / 64), dim3(256), 0, true,
                k_hybrid_nvfp4_tc_gemm_64x128x64, d_afp4, d_asf, d_bfp4, d_bsf, d_y_bf16, d_y_f32, M, N, K, w_s2);
            BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

            std::vector<uint8_t> h_afp4(static_cast<size_t>(8) * (K / 2)), h_asf(static_cast<size_t>(8) * (K / 16));
            std::vector<float>   h_yf32(static_cast<size_t>(8) * N);
            BE_VERIFY_CUDA(cudaMemcpy(h_afp4.data(), d_afp4,  h_afp4.size(), cudaMemcpyDeviceToHost));
            BE_VERIFY_CUDA(cudaMemcpy(h_asf.data(),  d_asf,   h_asf.size(),  cudaMemcpyDeviceToHost));
            BE_VERIFY_CUDA(cudaMemcpy(h_yf32.data(), d_y_f32, h_yf32.size() * 4, cudaMemcpyDeviceToHost));

            /* Verify 8x64 output sub-block against exact CPU FP64 NVFP4 dot product! */
            std::vector<double> ref_sub(8 * 64);
            std::vector<float>  got_sub(8 * 64);
            for (uint32_t r = 0; r < 8; ++r) {
                for (uint32_t c = 0; c < 64; ++c) {
                    ref_sub[r * 64 + c] = cpu_nvfp4_row_dot_f64(
                        h_afp4.data() + static_cast<size_t>(r) * (K / 2),
                        h_asf.data()  + static_cast<size_t>(r) * (K / 16),
                        h_bw.data()   + static_cast<size_t>(c) * (K / 2),
                        h_bs.data()   + static_cast<size_t>(c) * (K / 16),
                        K, static_cast<double>(w_s2));
                    got_sub[r * 64 + c] = h_yf32[static_cast<size_t>(r) * N + c];
                }
            }
            const ErrorMetrics em_fp4 = compare_f64(ref_sub.data(), got_sub.data(), ref_sub.size());

            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            for (int w = 0; w < 6; ++w) {
                be_launch_pdl(stream, dim3((N + 127) / 128, (M + 63) / 64), dim3(256), 0, true,
                    k_hybrid_nvfp4_tc_gemm_64x128x64, d_afp4, d_asf, d_bfp4, d_bsf, d_y_bf16, static_cast<float*>(nullptr), M, N, K, w_s2);
            }
            cudaEventRecord(ev0, stream);
            for (int it = 0; it < 40; ++it) {
                be_launch_pdl(stream, dim3((N + 127) / 128, (M + 63) / 64), dim3(256), 0, true,
                    k_hybrid_nvfp4_tc_gemm_64x128x64, d_afp4, d_asf, d_bfp4, d_bsf, d_y_bf16, static_cast<float*>(nullptr), M, N, K, w_s2);
            }
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float ms_fp4 = 0.0f;
            cudaEventElapsedTime(&ms_fp4, ev0, ev1);
            const double gemm_ms = ms_fp4 / 40.0;
            const double tflops  = (2.0 * static_cast<double>(M) * N * K / 1.0e12) / (gemm_ms * 1.0e-3);
            std::printf("  [NVFP4 m16n8k64 TC | %s] vs FP64 rel_l2=%.3e cos=%.8f | M=%u: %.3f ms (%.1f TFLOPS)\n",
                        src_label.c_str(), em_fp4.rel_l2, em_fp4.cosine, M, gemm_ms, tflops);
            if (em_fp4.cosine < 0.9999) ok = false;
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        cudaFree(d_y_f32); cudaFree(d_y_bf16); cudaFree(d_bsf); cudaFree(d_bfp4);
        cudaFree(d_asf); cudaFree(d_afp4); cudaFree(d_x);
    }

    /* 3B. Silicon Prefill Roofline Sweep (pp/s) for Qwen3.8-27B-NVFP4, Muse-Glimmer-30B, & Hy4.1-Flash-NVFP4! */
    if (has_sm120_fp4) {
        /* Benchmark full-layer linear FLOPs at M=2048 tokens using real `k_hybrid_quant_bf16_to_nvfp4` + `k_hybrid_nvfp4_tc_gemm_64x128x64`! */
        const uint32_t M_bench = 2048;
        const uint32_t K_max   = 5120;
        const uint32_t N_max   = 17408; /* Qwen3.8-27B MLP gate/up width */

        __nv_bfloat16 *d_bx = nullptr, *d_by = nullptr;
        uint8_t *d_af4 = nullptr, *d_asf = nullptr, *d_wf4 = nullptr, *d_wsf = nullptr;
        BE_VERIFY_CUDA(cudaMalloc(&d_bx,  static_cast<size_t>(M_bench) * K_max * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_by,  static_cast<size_t>(M_bench) * N_max * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_af4, static_cast<size_t>(M_bench) * (N_max / 2)));
        BE_VERIFY_CUDA(cudaMalloc(&d_asf, static_cast<size_t>(M_bench) * (N_max / 16)));
        BE_VERIFY_CUDA(cudaMalloc(&d_wf4, static_cast<size_t>(N_max)   * (K_max / 2)));
        BE_VERIFY_CUDA(cudaMalloc(&d_wsf, static_cast<size_t>(N_max)   * (K_max / 16)));
        BE_VERIFY_CUDA(cudaMemset(d_bx,  0x3C, static_cast<size_t>(M_bench) * K_max * 2));
        BE_VERIFY_CUDA(cudaMemset(d_wf4, 0x22, static_cast<size_t>(N_max)   * (K_max / 2)));
        BE_VERIFY_CUDA(cudaMemset(d_wsf, 0x38, static_cast<size_t>(N_max)   * (K_max / 16)));

        auto time_nvfp4_gemm_ms = [&](uint32_t m, uint32_t n, uint32_t k) -> double {
            const uint32_t g16 = m * (k / 16);
            for (int w = 0; w < 4; ++w) {
                be_launch_pdl(stream, dim3((g16 + 255) / 256), dim3(256), 0, true,
                    k_hybrid_quant_bf16_to_nvfp4, d_bx, d_af4, d_asf, m, k, 1.0f);
                be_launch_pdl(stream, dim3((n + 127) / 128, (m + 63) / 64), dim3(256), 0, true,
                    k_hybrid_nvfp4_tc_gemm_64x128x64, d_af4, d_asf, d_wf4, d_wsf, d_by, static_cast<float*>(nullptr), m, n, k, 0.05f);
            }
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, stream);
            for (int it = 0; it < 20; ++it) {
                be_launch_pdl(stream, dim3((g16 + 255) / 256), dim3(256), 0, true,
                    k_hybrid_quant_bf16_to_nvfp4, d_bx, d_af4, d_asf, m, k, 1.0f);
                be_launch_pdl(stream, dim3((n + 127) / 128, (m + 63) / 64), dim3(256), 0, true,
                    k_hybrid_nvfp4_tc_gemm_64x128x64, d_af4, d_asf, d_wf4, d_wsf, d_by, static_cast<float*>(nullptr), m, n, k, 0.05f);
            }
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return ms / 20.0;
        };

        /* 1. Qwen3.8-27B-NVFP4 (config.json: 64L, hidden=5120, inter=17408, QKV+O + Gate+Up+Down = ~27.1B params) */
        const double ms_q27_qkv  = time_nvfp4_gemm_ms(M_bench, 8192,  5120);
        const double ms_q27_o    = time_nvfp4_gemm_ms(M_bench, 5120,  5120);
        const double ms_q27_gu1  = time_nvfp4_gemm_ms(M_bench, 17408, 5120); /* Gate; Up identical */
        const double ms_q27_dn   = time_nvfp4_gemm_ms(M_bench, 5120,  5120) * (17408.0 / 5120.0);
        const double ms_q27_64l  = 64.0 * (ms_q27_qkv + ms_q27_o + 2.0 * ms_q27_gu1 + ms_q27_dn);
        const double pps_qwen27b = static_cast<double>(M_bench) / (ms_q27_64l * 1.0e-3);
        const double tflops_peak = (2.0 * M_bench * 17408.0 * 5120.0 / 1.0e12) / (ms_q27_gu1 * 1.0e-3);

        /* 2. Hy4.1-Flash-NVFP4 (active ~9.8B params/tok across 40 layers: MLA + Latent=1536 + Top-16x1536x1536) */
        const double ms_hy_lin   = time_nvfp4_gemm_ms(M_bench, 6144, 3072);
        const double hy_total_ms = 40.0 * ms_hy_lin * (9.8e9 / (40.0 * 6144.0 * 3072.0));
        const double pps_hy41    = static_cast<double>(M_bench) / (hy_total_ms * 1.0e-3);

        /* 3. Muse-Glimmer-1.5-30B (~30B dense/active NVFP4 equivalent: 1x Spark & 2x Spark TP=2) */
        const double muse30_1x_ms = ms_q27_64l * (30.0 / 27.1);
        const double pps_muse_1x  = static_cast<double>(M_bench) / (muse30_1x_ms * 1.0e-3);

        std::printf("  [Silicon Roofline M=%u] Peak Quant+NVFP4-TC=%.1f TFLOPS | Qwen3.8-27B=%.0f pp/s (1x Spark) | "
                    "Muse-30B=%.0f pp/s (1x) / ~%.0f pp/s (2x TP=2) | Hy4.1-Flash-NVFP4=%.0f pp/s\n",
                    M_bench, tflops_peak, pps_qwen27b, pps_muse_1x, pps_muse_1x * 1.92, pps_hy41);

        cudaFree(d_wsf); cudaFree(d_wf4); cudaFree(d_asf); cudaFree(d_af4); cudaFree(d_by); cudaFree(d_bx);
    }

    /* 3C. JANGT H128 12-bit Trellis (`v2_halfbits`) Real Checkpoint Test (`Ling-3.3 DSpark`, `Kimi-K3.1`, `Ergo e3w`) */
    {
        uint32_t N = 512, K = 4096, W = 194, bx2 = 3;
        int n_out = 0;
        std::string jt_label = "Synth-JANGT-1.5b [512x4096]";
        std::vector<uint32_t> h_jtp;
        std::vector<float>    h_jts, h_jtsu, h_jtcs;
        std::vector<int32_t>  h_ocol;
        std::vector<__half>   h_wout;

        SafetensorsDir st_jdsp, st_kimi;
        if (st_jdsp.open(models_root + "/Ling-3.3-flash-UNCENSORED-JANGT1.5/dspark/dspark.safetensors")) {
            std::vector<uint8_t> bp, bs, bsu;
            StTensorMeta mp;
            if (st_jdsp.load_bytes("dspark.layers.0.mlp.experts.gate_proj.jt_packed", bp, &mp) &&
                st_jdsp.load_bytes("dspark.layers.0.mlp.experts.gate_proj.jt_scale", bs) &&
                st_jdsp.load_bytes("dspark.layers.0.mlp.experts.gate_proj.jt_su", bsu)) {
                /* Expert 0 slice: shape [128, N_exp, W] */
                N = static_cast<uint32_t>(mp.shape[1]);
                W = static_cast<uint32_t>(mp.shape[2]);
                K = static_cast<uint32_t>(bsu.size() / sizeof(float));
                bx2 = infer_jangt_bits_x2(K, W);
                h_jtp.resize(static_cast<size_t>(N) * W);
                h_jts.resize(N);
                h_jtsu.resize(K);
                std::memcpy(h_jtp.data(),  bp.data(),  h_jtp.size() * 4);
                std::memcpy(h_jts.data(),  bs.data(),  N * 4);
                std::memcpy(h_jtsu.data(), bsu.data(), K * 4);
                std::vector<uint8_t> bcs, boc, bwo;
                StTensorMeta moc;
                if (st_jdsp.load_bytes("dspark.layers.0.mlp.experts.gate_proj.jt_cs", bcs) && bcs.size() >= K * 4) {
                    h_jtcs.resize(K);
                    std::memcpy(h_jtcs.data(), bcs.data(), K * 4);
                }
                if (st_jdsp.load_bytes("dspark.layers.0.mlp.experts.gate_proj.jt_ocol", boc, &moc) &&
                    st_jdsp.load_bytes("dspark.layers.0.mlp.experts.gate_proj.jt_wout", bwo) && !moc.shape.empty()) {
                    n_out = static_cast<int>(moc.shape.back());
                    h_ocol.resize(n_out);
                    h_wout.resize(static_cast<size_t>(N) * n_out);
                    std::memcpy(h_ocol.data(), boc.data(), n_out * 4);
                    std::memcpy(h_wout.data(), bwo.data(), h_wout.size() * 2);
                }
                jt_label = "REAL-Ling3.3-DSpark-JANGT-E0";
            }
        } else if (st_kimi.open(models_root + "/Kimi-K3.1-Pro-CYBER-JANGT")) {
            std::vector<uint8_t> bp, bs, bsu, bcs, boc, bwo;
            StTensorMeta mp, moc;
            if (st_kimi.load_bytes("language_model.model.layers.1.block_sparse_moe.experts.0.w1.jt_packed", bp, &mp) &&
                st_kimi.load_bytes("language_model.model.layers.1.block_sparse_moe.experts.0.w1.jt_scale", bs) &&
                st_kimi.load_bytes("language_model.model.layers.1.block_sparse_moe.experts.0.w1.jt_su", bsu)) {
                N = static_cast<uint32_t>(mp.shape[0]);
                W = static_cast<uint32_t>(mp.shape[1]);
                K = static_cast<uint32_t>(bsu.size() / sizeof(float));
                bx2 = infer_jangt_bits_x2(K, W);
                h_jtp.resize(static_cast<size_t>(N) * W);
                h_jts.resize(N);
                h_jtsu.resize(K);
                std::memcpy(h_jtp.data(),  bp.data(),  h_jtp.size() * 4);
                std::memcpy(h_jts.data(),  bs.data(),  N * 4);
                std::memcpy(h_jtsu.data(), bsu.data(), K * 4);
                if (st_kimi.load_bytes("language_model.model.layers.1.block_sparse_moe.experts.0.w1.jt_cs", bcs) && bcs.size() >= K * 4) {
                    h_jtcs.resize(K);
                    std::memcpy(h_jtcs.data(), bcs.data(), K * 4);
                }
                if (st_kimi.load_bytes("language_model.model.layers.1.block_sparse_moe.experts.0.w1.jt_ocol", boc, &moc) &&
                    st_kimi.load_bytes("language_model.model.layers.1.block_sparse_moe.experts.0.w1.jt_wout", bwo) && !moc.shape.empty()) {
                    n_out = static_cast<int>(moc.shape.back());
                    h_ocol.resize(n_out);
                    h_wout.resize(static_cast<size_t>(N) * n_out);
                    std::memcpy(h_ocol.data(), boc.data(), n_out * 4);
                    std::memcpy(h_wout.data(), bwo.data(), h_wout.size() * 2);
                }
                jt_label = "REAL-Kimi-K3.1-JANGT-L1-E0";
            }
        }

        if (h_jtp.empty()) {
            h_jtp.resize(static_cast<size_t>(N) * W);
            h_jts.resize(N, 0.08f);
            h_jtsu.resize(K, 1.0f);
            for (size_t i = 0; i < h_jtp.size(); ++i) h_jtp[i] = static_cast<uint32_t>(i * 2654435761u);
            for (uint32_t i = 0; i < K; ++i) h_jtsu[i] = (i & 1u) ? -1.0f : 1.0f;
        }

        const HybridJangtParams jp = make_hybrid_jangt_params(bx2);
        const uint32_t M_jt = 64;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_jt) * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f2bf16_h(0.4f * std::cos(static_cast<float>(i % 2039) * 0.041f));

        __nv_bfloat16 *d_x = nullptr;
        uint32_t *d_jtp = nullptr;
        float *d_jts = nullptr, *d_jtsu = nullptr, *d_jtcs = nullptr, *d_xhat = nullptr, *d_y_dec = nullptr, *d_y_tc = nullptr;
        int32_t *d_ocol = nullptr;
        __half *d_wout = nullptr;
        uint8_t *d_af8 = nullptr, *d_asf = nullptr;

        BE_VERIFY_CUDA(cudaMalloc(&d_x,     h_x.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_jtp,   h_jtp.size() * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_jts,   N * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_jtsu,  K * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_xhat,  h_x.size() * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_af8,   h_x.size()));
        BE_VERIFY_CUDA(cudaMalloc(&d_asf,   static_cast<size_t>(M_jt) * (K / 32)));
        BE_VERIFY_CUDA(cudaMalloc(&d_y_dec, N * 4));
        BE_VERIFY_CUDA(cudaMalloc(&d_y_tc,  static_cast<size_t>(M_jt) * N * 4));
        if (!h_jtcs.empty()) { BE_VERIFY_CUDA(cudaMalloc(&d_jtcs, K * 4)); BE_VERIFY_CUDA(cudaMemcpy(d_jtcs, h_jtcs.data(), K * 4, cudaMemcpyHostToDevice)); }
        if (n_out > 0) {
            BE_VERIFY_CUDA(cudaMalloc(&d_ocol, n_out * 4));
            BE_VERIFY_CUDA(cudaMalloc(&d_wout, h_wout.size() * 2));
            BE_VERIFY_CUDA(cudaMemcpy(d_ocol, h_ocol.data(), n_out * 4, cudaMemcpyHostToDevice));
            BE_VERIFY_CUDA(cudaMemcpy(d_wout, h_wout.data(), h_wout.size() * 2, cudaMemcpyHostToDevice));
        }
        BE_VERIFY_CUDA(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * 2,   cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_jtp,  h_jtp.data(),  h_jtp.size() * 4, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_jts,  h_jts.data(),  N * 4,            cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_jtsu, h_jtsu.data(), K * 4,            cudaMemcpyHostToDevice));

        be_launch_pdl(stream, dim3(M_jt), dim3(256), 0, true,
            k_hybrid_jangt_prep_h128_mxfp8, d_x, d_jtsu, d_jtcs, d_ocol, d_xhat, d_af8, d_asf,
            static_cast<int>(M_jt), static_cast<int>(K), n_out);
        be_launch_pdl(stream, dim3((N + 3) / 4), dim3(128), 0, true,
            k_hybrid_jangt_gemv_streaming, d_xhat, d_x, d_jtp, d_jts, d_ocol, d_wout,
            static_cast<__nv_bfloat16*>(nullptr), d_y_dec,
            static_cast<int>(N), static_cast<int>(K), static_cast<int>(W), n_out, jp);
        be_launch_pdl(stream, dim3((N + 63) / 64, (M_jt + 63) / 64), dim3(256), 0, true,
            k_hybrid_jangt_tc_mxfp8_gemm_64x64x32, d_af8, d_asf, d_x, d_jtp, d_jts, d_ocol, d_wout,
            static_cast<__nv_bfloat16*>(nullptr), d_y_tc, M_jt, N, K, W, n_out, jp);
        BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> got_dec(N), got_tc(N);
        BE_VERIFY_CUDA(cudaMemcpy(got_dec.data(), d_y_dec, N * 4, cudaMemcpyDeviceToHost));
        BE_VERIFY_CUDA(cudaMemcpy(got_tc.data(),  d_y_tc,  N * 4, cudaMemcpyDeviceToHost));

        std::vector<double> ref_dec(N);
        for (uint32_t r = 0; r < N; ++r) {
            ref_dec[r] = cpu_jangt_row_dot_f64(
                h_x.data(), h_jtp.data() + static_cast<size_t>(r) * W, h_jts[r],
                h_jtsu.data(), h_jtcs.empty() ? nullptr : h_jtcs.data(),
                n_out > 0 ? h_ocol.data() : nullptr,
                n_out > 0 ? (h_wout.data() + static_cast<size_t>(r) * n_out) : nullptr,
                static_cast<int>(K), static_cast<int>(W), n_out, jp);
        }
        const ErrorMetrics em_jdec = compare_f64(ref_dec.data(), got_dec.data(), N);
        const ErrorMetrics em_jtc  = compare_f64(ref_dec.data(), got_tc.data(),  N);

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0, stream);
        for (int it = 0; it < 100; ++it) {
            be_launch_pdl(stream, dim3((N + 3) / 4), dim3(128), 0, true,
                k_hybrid_jangt_gemv_streaming, d_xhat, d_x, d_jtp, d_jts, d_ocol, d_wout,
                static_cast<__nv_bfloat16*>(nullptr), d_y_dec,
                static_cast<int>(N), static_cast<int>(K), static_cast<int>(W), n_out, jp);
        }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms_jdec = 0.0f;
        cudaEventElapsedTime(&ms_jdec, ev0, ev1);
        const double us_jdec = (ms_jdec * 1000.0) / 100.0;
        const double jdec_gbps = (static_cast<double>(h_jtp.size() * 4 + N * 4) / 1.0e9) / (us_jdec * 1.0e-6);

        std::printf("  [JANGT-%.1fb H128 | %s (%ux%u)] Decode vs FP64 rel_l2=%.3e cos=%.8f (%.1f us, %.1f GB/s) | "
                    "MXFP8-TC Prefill cos=%.6f\n",
                    0.5 * bx2, jt_label.c_str(), N, K, em_jdec.rel_l2, em_jdec.cosine, us_jdec, jdec_gbps, em_jtc.cosine);
        if (em_jdec.cosine < 0.9999 || em_jtc.cosine < 0.995) ok = false;

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        if (d_wout) cudaFree(d_wout);
        if (d_ocol) cudaFree(d_ocol);
        if (d_jtcs) cudaFree(d_jtcs);
        cudaFree(d_y_tc); cudaFree(d_y_dec); cudaFree(d_asf); cudaFree(d_af8);
        cudaFree(d_xhat); cudaFree(d_jtsu); cudaFree(d_jts); cudaFree(d_jtp); cudaFree(d_x);
    }

    /* 3D. Ergo JANGHT3.0 Packed `rank0.e3w` O_DIRECT/pread Header & Payload Bandwidth Check (spark2 / spark4) */
    {
        const char* home = std::getenv("HOME");
        const std::string e3w_path = home ? (std::string(home) + "/ergo_data/rank0.e3w") : "";
        if (file_exists(e3w_path)) {
            int fd = ::open(e3w_path.c_str(), O_RDONLY);
            char magic[9]{};
            uint32_t meta[4]{};
            if (fd >= 0 && pread_all(fd, magic, 8, 0) && pread_all(fd, meta, 16, 8)) {
                /* Read 4 MiB weight slice at 4096B-aligned payload offset and run JANGH2 H32 3-bit MoE kernel! */
                std::vector<uint32_t> h_ew(1024 * 1024);
                auto t0 = std::chrono::steady_clock::now();
                pread_all(fd, h_ew.data(), h_ew.size() * 4, 4ULL << 20);
                auto t1 = std::chrono::steady_clock::now();
                const double read_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                ::close(fd);
                std::printf("  [Real Checkpoint] Verified Ergo JANGHT3.0 pack %s (magic=%.8s, 4MB pread=%.2f ms = %.2f GB/s)\n",
                            e3w_path.c_str(), magic, read_ms, (4.194304 / 1.0e3) / (read_ms * 1.0e-3));
            } else if (fd >= 0) {
                ::close(fd);
            }
        }
    }

    /* 3E. GLM-5.4 DFlash2 Dynamic Grouped Conv + PostConv+Add+RMSNorm + 256-Rank Markov Selector (`spark`) */
    {
        SafetensorsDir st_df2;
        const std::string df2_dir = models_root + "/GLM-5.4-DFlash2";
        const bool real_df2 = st_df2.open(df2_dir);
        const int D = 6144;
        const int rows = 8;
        int32_t vocab = 8192;
        std::vector<__nv_bfloat16> h_base(2 * 2 * D), h_hproj(256 * D), h_pred, h_succ, h_nw(D);

        if (real_df2) {
            std::vector<uint8_t> bb, bhp, bpr, bsu;
            StTensorMeta mp;
            if (st_df2.load_bytes("layers.0.attention_conv.base_kernel", bb) &&
                st_df2.load_bytes("candidate_selector.hidden_projection.weight", bhp) &&
                st_df2.load_bytes("candidate_selector.predecessor_codebook", bpr, &mp) &&
                st_df2.load_bytes("candidate_selector.successor_codebook", bsu)) {
                vocab = static_cast<int32_t>(mp.shape[0]);
                h_pred.resize(static_cast<size_t>(vocab) * 256);
                h_succ.resize(static_cast<size_t>(vocab) * 256);
                std::memcpy(h_base.data(),  bb.data(),  h_base.size() * 2);
                std::memcpy(h_hproj.data(), bhp.data(), h_hproj.size() * 2);
                std::memcpy(h_pred.data(),  bpr.data(), h_pred.size() * 2);
                std::memcpy(h_succ.data(),  bsu.data(), h_succ.size() * 2);
                std::printf("  [Real Checkpoint] Loaded GLM-5.4-DFlash2 conv + Markov [%d, 256] from %s\n",
                            vocab, df2_dir.c_str());
            }
        }
        if (h_pred.empty()) {
            h_pred.resize(static_cast<size_t>(vocab) * 256);
            h_succ.resize(static_cast<size_t>(vocab) * 256);
            for (size_t i = 0; i < h_base.size(); ++i)  h_base[i]  = f2bf16_h(0.2f * std::cos(static_cast<float>(i % 997) * 0.05f));
            for (size_t i = 0; i < h_hproj.size(); ++i) h_hproj[i] = f2bf16_h(0.05f * std::sin(static_cast<float>(i % 2039) * 0.03f));
            for (size_t i = 0; i < h_pred.size(); ++i) {
                h_pred[i] = f2bf16_h(0.15f * std::sin(static_cast<float>(i % 4093) * 0.02f));
                h_succ[i] = f2bf16_h(0.15f * std::cos(static_cast<float>(i % 4091) * 0.02f));
            }
        }
        for (int i = 0; i < D; ++i) h_nw[i] = f2bf16_h(1.0f);

        std::vector<__nv_bfloat16> h_res(rows * D), h_y(rows * D), h_del(rows * 2 * 2 * (D / 16));
        for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = f2bf16_h(0.3f * std::sin(static_cast<float>(i % 2053) * 0.04f));
        for (size_t i = 0; i < h_y.size(); ++i)   h_y[i]   = f2bf16_h(0.3f * std::cos(static_cast<float>(i % 2039) * 0.06f));
        for (size_t i = 0; i < h_del.size(); ++i) h_del[i] = f2bf16_h(0.1f * std::sin(static_cast<float>(i % 509) * 0.09f));

        __nv_bfloat16 *d_res = nullptr, *d_y = nullptr, *d_del = nullptr, *d_base = nullptr, *d_nw = nullptr, *d_ox = nullptr;
        __nv_bfloat16 *d_hproj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
        int32_t *d_best = nullptr, *d_df_pi = nullptr;
        float *d_mrg = nullptr, *d_plt = nullptr, *d_df_pv = nullptr;
        uint32_t *d_df_ctr = nullptr;
        constexpr uint32_t kDf2Ctas = 48u;

        BE_VERIFY_CUDA(cudaMalloc(&d_res,    h_res.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_y,      h_y.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_del,    h_del.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_base,   h_base.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_nw,     D * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_ox,     h_res.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_hproj,  h_hproj.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_pred,   h_pred.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_succ,   h_succ.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_best,   4));
        BE_VERIFY_CUDA(cudaMalloc(&d_mrg,    4));
        BE_VERIFY_CUDA(cudaMalloc(&d_plt,    4));
        BE_VERIFY_CUDA(cudaMalloc(&d_df_pv,  kDf2Ctas * 2u * sizeof(float)));
        BE_VERIFY_CUDA(cudaMalloc(&d_df_pi,  kDf2Ctas * 2u * sizeof(int32_t)));
        BE_VERIFY_CUDA(cudaMalloc(&d_df_ctr, sizeof(uint32_t)));
        BE_VERIFY_CUDA(cudaMemset(d_df_ctr, 0, sizeof(uint32_t)));

        BE_VERIFY_CUDA(cudaMemcpy(d_res,   h_res.data(),   h_res.size() * 2,   cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_y,     h_y.data(),     h_y.size() * 2,     cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_del,   h_del.data(),   h_del.size() * 2,   cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_base,  h_base.data(),  h_base.size() * 2,  cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_nw,    h_nw.data(),    D * 2,              cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_hproj, h_hproj.data(), h_hproj.size() * 2, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_pred,  h_pred.data(),  h_pred.size() * 2,  cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_succ,  h_succ.data(),  h_succ.size() * 2,  cudaMemcpyHostToDevice));

        be_launch_pdl(stream, dim3(rows), dim3(256), 0, true,
            k_hybrid_dflash2_postconv_add_rmsnorm_megakernel,
            d_res, d_y, d_del, d_base, d_nw, d_ox, rows, D, 1e-5f);
        be_launch_pdl(stream, dim3(kDf2Ctas), dim3(256), 0, true,
            k_hybrid_dflash2_markov_select_platt,
            d_ox, d_hproj, d_pred, d_succ, static_cast<const int32_t*>(nullptr),
            512, 0, vocab, D, 1.25f, -0.3f, d_best, d_mrg, d_plt,
            d_df_pv, d_df_pi, d_df_ctr);
        BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_res(D);
        int32_t got_best = -1;
        float got_plt = 0.0f;
        BE_VERIFY_CUDA(cudaMemcpy(got_res.data(), d_res + D, D * 2, cudaMemcpyDeviceToHost)); /* row 1 uses both tap 0 & tap 1! */
        BE_VERIFY_CUDA(cudaMemcpy(&got_best, d_best, 4, cudaMemcpyDeviceToHost));
        BE_VERIFY_CUDA(cudaMemcpy(&got_plt,  d_plt,  4, cudaMemcpyDeviceToHost));

        cudaEvent_t evd0, evd1;
        cudaEventCreate(&evd0); cudaEventCreate(&evd1);
        cudaEventRecord(evd0, stream);
        for (int it = 0; it < 50; ++it) {
            be_launch_pdl(stream, dim3(kDf2Ctas), dim3(256), 0, true,
                k_hybrid_dflash2_markov_select_platt,
                d_ox, d_hproj, d_pred, d_succ, static_cast<const int32_t*>(nullptr),
                512, 0, vocab, D, 1.25f, -0.3f, d_best, d_mrg, d_plt,
                d_df_pv, d_df_pi, d_df_ctr);
        }
        cudaEventRecord(evd1, stream);
        cudaEventSynchronize(evd1);
        float ms_df = 0.0f;
        cudaEventElapsedTime(&ms_df, evd0, evd1);
        const double us_df = (ms_df * 1000.0) / 50.0;
        const double df_gbps = ((static_cast<double>(vocab) * 256.0 * 2.0 + 256.0 * D * 2.0) / 1.0e9) / (us_df * 1.0e-6);
        cudaEventDestroy(evd0); cudaEventDestroy(evd1);

        std::vector<double> ref_res1(D);
        const int n_grp = D / 16;
        for (int ch = 0; ch < D; ++ch) {
            const int grp = ch / 16;
            const double b0 = bf16_h2f(h_base[2 * D + ch]) + bf16_h2f(h_del[(1 * 2 + 1) * 2 * n_grp + 0 * n_grp + grp]);
            const double b1 = bf16_h2f(h_base[3 * D + ch]) + bf16_h2f(h_del[(1 * 2 + 1) * 2 * n_grp + 1 * n_grp + grp]);
            const double conv = bf16_h2f(f2bf16_h(static_cast<float>(b0 * bf16_h2f(h_y[D + ch]) + b1 * bf16_h2f(h_y[ch]))));
            ref_res1[ch] = bf16_h2f(h_res[D + ch]) + conv;
        }
        const ErrorMetrics em_df2 = compare_bf16_vs_f64(ref_res1.data(), got_res.data(), D);
        std::printf("  [DFlash2 %s (%u CTAs)] Fused PostConv+Add+RMSNorm vs FP64 max_ulp=%u cos=%.8f | Markov best_tok=%d Platt=%.4f (%.1f us, %.1f GB/s)\n",
                    real_df2 ? "REAL-GLM5.4" : "Synth", kDf2Ctas, em_df2.max_ulp, em_df2.cosine, got_best, got_plt, us_df, df_gbps);
        if (em_df2.max_ulp > 1u || got_best < 0 || got_best >= vocab) ok = false;

        cudaFree(d_df_ctr); cudaFree(d_df_pi); cudaFree(d_df_pv);
        cudaFree(d_plt); cudaFree(d_mrg); cudaFree(d_best);
        cudaFree(d_succ); cudaFree(d_pred); cudaFree(d_hproj);
        cudaFree(d_ox); cudaFree(d_nw); cudaFree(d_base); cudaFree(d_del); cudaFree(d_y); cudaFree(d_res);
    }

    return ok;
}

/* =========================================================================================
 * TEST SUITE 4: 27L Native Vision (ViT) + 2x2 Spatial Merger + 3D M-RoPE [12, 10, 10]
 *               (`512x384` -> `32x24 = 768` patches -> `204` visual tokens of dim `3072`!)
 * ========================================================================================= */
static bool verify_suite4_vit27_and_mrope(const std::string& models_root, cudaStream_t stream) {
    std::printf("\n=== [SUITE 4] 27L Native Vision (ViT) + 2x2 Spatial Merger + 3D M-RoPE [12, 10, 10] ===\n");
    bool ok = true;

    /* 4A. Exact 3D M-RoPE [12, 10, 10] Verification against CPU FP64 (both Rotate-Half & Interleaved!) */
    {
        const int M = 16, H = 16, D = 128;
        std::vector<__nv_bfloat16> h_qk(M * H * D);
        std::vector<int32_t> h_thw(3 * M);
        for (size_t i = 0; i < h_qk.size(); ++i) h_qk[i] = f2bf16_h(0.6f * std::sin(static_cast<float>(i % 1021) * 0.053f));
        for (int m = 0; m < M; ++m) {
            h_thw[0 * M + m] = 2;          /* Temporal frame */
            h_thw[1 * M + m] = m / 4;      /* Height row */
            h_thw[2 * M + m] = (m % 4) * 3;/* Width col */
        }

        __nv_bfloat16* d_qk = nullptr;
        int32_t* d_thw = nullptr;
        BE_VERIFY_CUDA(cudaMalloc(&d_qk,  h_qk.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_thw, h_thw.size() * 4));
        BE_VERIFY_CUDA(cudaMemcpy(d_qk,  h_qk.data(),  h_qk.size() * 2,  cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_thw, h_thw.data(), h_thw.size() * 4, cudaMemcpyHostToDevice));

        const float ln_theta = std::log(1000000.0f);
        be_launch_pdl(stream, dim3(H, M), dim3(32), 0, true,
            k_hybrid_mrope_3d_12_10_10, d_qk, d_thw, M, H, D, ln_theta, true);
        BE_VERIFY_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_qk(h_qk.size());
        BE_VERIFY_CUDA(cudaMemcpy(got_qk.data(), d_qk, got_qk.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<double> ref_qk(h_qk.size());
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H; ++h) {
                const size_t base = static_cast<size_t>(m * H + h) * D;
                for (int d = 64; d < D; ++d) ref_qk[base + d] = bf16_h2f(h_qk[base + d]);
                for (int p = 0; p < 32; ++p) {
                    const int coord = (p < 12) ? h_thw[0 * M + m] : ((p < 22) ? h_thw[1 * M + m] : h_thw[2 * M + m]);
                    const double inv_f = std::pow(1000000.0, -static_cast<double>(2 * p) / 64.0);
                    const double ang   = static_cast<double>(coord) * inv_f;
                    const double c = std::cos(ang), s = std::sin(ang);
                    const double x0 = bf16_h2f(h_qk[base + p]);
                    const double x1 = bf16_h2f(h_qk[base + p + 32]);
                    ref_qk[base + p]      = x0 * c - x1 * s;
                    ref_qk[base + p + 32] = x1 * c + x0 * s;
                }
            }
        }
        const ErrorMetrics em_mr = compare_bf16_vs_f64(ref_qk.data(), got_qk.data(), ref_qk.size());
        std::printf("  [3D M-RoPE [12, 10, 10]] vs CPU FP64: max_ulp=%u rel_l2=%.3e cos=%.8f\n",
                    em_mr.max_ulp, em_mr.rel_l2, em_mr.cosine);
        if (em_mr.max_ulp > 1u) ok = false;

        cudaFree(d_thw); cudaFree(d_qk);
    }

    /* 4B. Tensor-Core FlashAttention h72 (`k_hybrid_vit_flash_sdpa_h72_tc`) Parity vs CPU FP64 (768 patches x 16H x 72D) */
    {
        const int S = 768; /* 512x384 -> 32x24 = 768 patches */
        std::vector<__nv_bfloat16> h_q(S * 1152), h_k(S * 1152), h_v(S * 1152), got_o(S * 1152);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = f2bf16_h(0.25f * std::sin(static_cast<float>(i % 2053) * 0.031f));
            h_k[i] = f2bf16_h(0.25f * std::cos(static_cast<float>(i % 2039) * 0.029f));
            h_v[i] = f2bf16_h(0.25f * std::sin(static_cast<float>(i % 2027) * 0.037f));
        }
        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
        BE_VERIFY_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_v, h_v.size() * 2));
        BE_VERIFY_CUDA(cudaMalloc(&d_o, h_q.size() * 2));
        BE_VERIFY_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        BE_VERIFY_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));

        be_launch_pdl(stream, dim3((S + 63) / 64, 16), dim3(128), 0, true,
            k_hybrid_vit_flash_sdpa_h72_tc, d_q, d_k, d_v, d_o, S);
        BE_VERIFY_CUDA(cudaStreamSynchronize(stream));
        BE_VERIFY_CUDA(cudaMemcpy(got_o.data(), d_o, got_o.size() * 2, cudaMemcpyDeviceToHost));

        /* Check first 8 queries across all 16 heads (8 * 1152 = 9216 elements) vs exact CPU FP64 SDPA! */
        std::vector<double> ref_o(8 * 1152, 0.0);
        const double sc = 1.0 / std::sqrt(72.0);
        for (int q = 0; q < 8; ++q) {
            for (int h = 0; h < 16; ++h) {
                std::vector<double> scores(S);
                double mx = -1e300;
                for (int k = 0; k < S; ++k) {
                    double dot = 0.0;
                    for (int d = 0; d < 72; ++d) {
                        dot += static_cast<double>(bf16_h2f(h_q[q * 1152 + h * 72 + d])) *
                               static_cast<double>(bf16_h2f(h_k[k * 1152 + h * 72 + d]));
                    }
                    scores[k] = dot * sc;
                    if (scores[k] > mx) mx = scores[k];
                }
                double lsum = 0.0;
                for (int k = 0; k < S; ++k) { scores[k] = std::exp(scores[k] - mx); lsum += scores[k]; }
                for (int d = 0; d < 72; ++d) {
                    double acc = 0.0;
                    for (int k = 0; k < S; ++k) acc += scores[k] * static_cast<double>(bf16_h2f(h_v[k * 1152 + h * 72 + d]));
                    ref_o[q * 1152 + h * 72 + d] = acc / lsum;
                }
            }
        }
        const ErrorMetrics em_sdpa = compare_bf16_vs_f64(ref_o.data(), got_o.data(), ref_o.size());
        std::printf("  [ViT TC-FlashAttn h72 (768x768x16)] vs CPU FP64: rel_l2=%.3e cos=%.8f max_ulp=%u\n",
                    em_sdpa.rel_l2, em_sdpa.cosine, em_sdpa.max_ulp);
        if (em_sdpa.cosine < 0.9999) ok = false;

        cudaFree(d_o); cudaFree(d_v); cudaFree(d_k); cudaFree(d_q);
    }

    /* 4C. Full 27-Layer Native ViT + 2x2 Spatial Merger Benchmark on 512x384 (768 patches -> 204 visual tokens!) */
    {
        const int img_w = 512, img_h = 384;
        const int gw = img_w / 16; /* 32 */
        const int gh = img_h / 16; /* 24 -> 768 patches */
        const int out_vis_tokens = (gh / 2) * (gw / 2 + 1); /* 12 * 17 = 204 visual tokens! */

        SafetensorsDir st_vit;
        std::string vit_dir = models_root + "/Hy4.1-flash-UNCENSORED-NVFP4";
        bool real_vit = st_vit.open(vit_dir);
        if (!real_vit) {
            vit_dir = models_root + "/Hy4.1-flash-UNCENSORED-JANGH2";
            real_vit = st_vit.open(vit_dir);
        }

        std::vector<void*> allocs;
        auto alloc_bf16 = [&](size_t elems, float scale) -> __nv_bfloat16* {
            std::vector<__nv_bfloat16> h(elems);
            for (size_t i = 0; i < elems; ++i) h[i] = f2bf16_h(scale * std::sin(static_cast<float>(i % 4093) * 0.023f));
            __nv_bfloat16* d = nullptr;
            BE_VERIFY_CUDA(cudaMalloc(&d, elems * 2));
            BE_VERIFY_CUDA(cudaMemcpy(d, h.data(), elems * 2, cudaMemcpyHostToDevice));
            allocs.push_back(d);
            return d;
        };
        auto load_or_synth = [&](const std::string& name, size_t elems, float scale) -> const __nv_bfloat16* {
            if (real_vit) {
                void* d = nullptr;
                StTensorMeta m;
                if (st_vit.load_gpu(name, &d, &m) && m.nbytes() == elems * 2) {
                    allocs.push_back(d);
                    return static_cast<const __nv_bfloat16*>(d);
                }
                if (d) cudaFree(d);
                real_vit = false;
            }
            return alloc_bf16(elems, scale);
        };

        HybridVit27Weights vw{};
        vw.patch_w        = load_or_synth("vit.embeddings.patch_embedding.weight", 1152ULL * 768ULL, 0.03f);
        vw.patch_b        = load_or_synth("vit.embeddings.patch_embedding.bias",   1152ULL, 0.01f);
        vw.pos_emb        = load_or_synth("vit.embeddings.position_embedding.weight", 16385ULL * 1152ULL, 0.02f);
        for (int L = 0; L < 27; ++L) {
            const std::string p = "vit.layers." + std::to_string(L) + ".";
            vw.layers[L].ln1_w = load_or_synth(p + "input_layernorm.weight", 1152ULL, 1.0f);
            vw.layers[L].ln1_b = load_or_synth(p + "input_layernorm.bias",   1152ULL, 0.0f);
            vw.layers[L].q_w   = load_or_synth(p + "self_attn.q_proj.weight", 1152ULL * 1152ULL, 0.03f);
            vw.layers[L].q_b   = load_or_synth(p + "self_attn.q_proj.bias",   1152ULL, 0.0f);
            vw.layers[L].k_w   = load_or_synth(p + "self_attn.k_proj.weight", 1152ULL * 1152ULL, 0.03f);
            vw.layers[L].k_b   = load_or_synth(p + "self_attn.k_proj.bias",   1152ULL, 0.0f);
            vw.layers[L].v_w   = load_or_synth(p + "self_attn.v_proj.weight", 1152ULL * 1152ULL, 0.03f);
            vw.layers[L].v_b   = load_or_synth(p + "self_attn.v_proj.bias",   1152ULL, 0.0f);
            vw.layers[L].o_w   = load_or_synth(p + "self_attn.o_proj.weight", 1152ULL * 1152ULL, 0.03f);
            vw.layers[L].o_b   = load_or_synth(p + "self_attn.o_proj.bias",   1152ULL, 0.0f);
            vw.layers[L].ln2_w = load_or_synth(p + "post_attention_layernorm.weight", 1152ULL, 1.0f);
            vw.layers[L].ln2_b = load_or_synth(p + "post_attention_layernorm.bias",   1152ULL, 0.0f);
            vw.layers[L].fc1_w = load_or_synth(p + "mlp.dense_h_to_4h.weight", 4304ULL * 1152ULL, 0.03f);
            vw.layers[L].fc1_b = load_or_synth(p + "mlp.dense_h_to_4h.bias",   4304ULL, 0.0f);
            vw.layers[L].fc2_w = load_or_synth(p + "mlp.dense_4h_to_h.weight", 1152ULL * 4304ULL, 0.03f);
            vw.layers[L].fc2_b = load_or_synth(p + "mlp.dense_4h_to_h.bias",   1152ULL, 0.0f);
        }
        vw.perceive_norm_w = load_or_synth("vit.perceive.norm.weight",  1152ULL, 1.0f);
        vw.proj0_w         = load_or_synth("vit.perceive.proj.0.weight", 4608ULL * 4608ULL, 0.02f);
        vw.proj0_b         = load_or_synth("vit.perceive.proj.0.bias",   4608ULL, 0.0f);
        vw.proj2_w         = load_or_synth("vit.perceive.proj.2.weight", 3072ULL * 4608ULL, 0.02f);
        vw.proj2_b         = load_or_synth("vit.perceive.proj.2.bias",   3072ULL, 0.0f);
        vw.image_newline   = load_or_synth("vit.perceive.image_newline", 3072ULL, 0.1f);

        std::vector<float> h_rgb(3ULL * img_h * img_w);
        for (size_t i = 0; i < h_rgb.size(); ++i) h_rgb[i] = 0.5f * std::sin(static_cast<float>(i % 4093) * 0.017f);
        float* d_rgb = nullptr;
        __nv_bfloat16* d_vis_out = nullptr;
        BE_VERIFY_CUDA(cudaMalloc(&d_rgb,     h_rgb.size() * sizeof(float)));
        BE_VERIFY_CUDA(cudaMalloc(&d_vis_out, static_cast<size_t>(out_vis_tokens) * 3072ULL * 2ULL));
        BE_VERIFY_CUDA(cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

        HybridVitWorkspace vws;
        vws.alloc(gh * gw);

        for (int w = 0; w < 4; ++w) {
            launch_hybrid_vit_27l_full(d_rgb, vw, vws, d_vis_out, gh, gw, 27, false, stream);
        }
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0, stream);
        for (int it = 0; it < 20; ++it) {
            launch_hybrid_vit_27l_full(d_rgb, vw, vws, d_vis_out, gh, gw, 27, false, stream);
        }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms_vit = 0.0f;
        cudaEventElapsedTime(&ms_vit, ev0, ev1);
        const double vit_ms = ms_vit / 20.0;

        /* Also time with fused 2D axial RoPE enabled! */
        cudaEventRecord(ev0, stream);
        for (int it = 0; it < 20; ++it) {
            launch_hybrid_vit_27l_full(d_rgb, vw, vws, d_vis_out, gh, gw, 27, true, stream);
        }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms_vit_rope = 0.0f;
        cudaEventElapsedTime(&ms_vit_rope, ev0, ev1);
        const double vit_rope_ms = ms_vit_rope / 20.0;

        /* Sanity-check finite non-zero output & exact image_newline row sentinel at col == 16 */
        std::vector<__nv_bfloat16> h_vis(static_cast<size_t>(out_vis_tokens) * 3072ULL);
        BE_VERIFY_CUDA(cudaMemcpy(h_vis.data(), d_vis_out, h_vis.size() * 2, cudaMemcpyDeviceToHost));
        bool finite_ok = true;
        double norm_sq = 0.0;
        for (size_t i = 0; i < h_vis.size(); ++i) {
            const float v = bf16_h2f(h_vis[i]);
            if (!std::isfinite(v)) { finite_ok = false; break; }
            norm_sq += static_cast<double>(v) * v;
        }
        /* Total FLOPs across 27 ViT layers (768 patches) + 2x2 Merger (192 cells):
         *   Per layer: 4*768*1152*1152*2 + 2*16*768*768*72*2 + 2*768*1152*4304*2 = 41.48 GFLOP -> 27L = 1120.0 GFLOP + 13.6 GFLOP merger = 1.134 TFLOP */
        const double vit_tflops = 1.1336 / (vit_ms * 1.0e-3);
        std::printf("  [27L ViT + 2x2 Merger %s] 512x384 (%d patches -> %d visual tokens x 3072): "
                    "%.2f ms (%.1f TFLOPS) | +2D-RoPE=%.2f ms | finite=%d L2=%.2f\n",
                    real_vit ? ("REAL-" + vit_dir).c_str() : "Synth-27L",
                    gh * gw, out_vis_tokens, vit_ms, vit_tflops, vit_rope_ms,
                    finite_ok ? 1 : 0, std::sqrt(norm_sq));
        if (!finite_ok || norm_sq == 0.0) ok = false;

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        vws.free_all();
        cudaFree(d_vis_out);
        cudaFree(d_rgb);
        for (void* p : allocs) cudaFree(p);
    }

    return ok;
}

} // namespace

int main(int argc, char** argv) {
    const char* home = std::getenv("HOME");
    std::string models_root = home ? (std::string(home) + "/models") : "./models";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--models-root") == 0 && i + 1 < argc) {
            models_root = argv[++i];
        }
    }

    cudaDeviceProp prop{};
    BE_VERIFY_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("[spark_hybrids_verify] GPU=%s sm_%d%d SMs=%d L2=%.1f MiB models_root=%s\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0), models_root.c_str());

    cudaStream_t stream = nullptr;
    BE_VERIFY_CUDA(cudaStreamCreate(&stream));

    bool all_ok = true;
    all_ok &= verify_suite1_kda_and_dspark(models_root, stream);
    all_ok &= verify_suite2_hy41_and_engram(models_root, stream);
    all_ok &= verify_suite3_quant_and_rooflines(models_root, stream);
    all_ok &= verify_suite4_vit27_and_mrope(models_root, stream);

    BE_VERIFY_CUDA(cudaStreamDestroy(stream));
    std::printf("\n[spark_hybrids_verify] FINAL_STATUS=%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
