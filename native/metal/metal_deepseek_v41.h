#pragma once
/* ============================================================================
 * metal_deepseek_v41.h — DeepSeek-V4.1-Flash-1214 Extreme Apple Silicon Suite
 *                        (M5 Metal 4.0 NAX + M1-M4 Metal 3.2 GOLD)
 *
 * Self-contained production header for `bloodengine` covering:
 *   1. `BeDS41Config` & `BeJangTq2Config` (`jang_config.json` v2 parser for
 *      per-layer `expert_widths[layer].{gu, dn}` mixing `jt1/1.5/2/2.5/3` and
 *      `jh2/jh4`, YaRN 1M & `compress_rope_theta=160000` tables, cross-layer
 *      KV sharing `[2,8,14,20]` and index source map `[2,8,14,20,24,28,32,36]`)
 *   2. JANGHT / `jangtq2` v2 MoE Extreme Kernels:
 *      - M5 NAX grouped prefill (`be_m5_ds41_jangtq2_moe_nax_b2..b6`, `jh2`, `jh4`, `cb2`)
 *      - Metal 3.2 GOLD `simdgroup_half8x8` grouped prefill (`be_m3_ds41_jangtq2_moe_h8x8`)
 *      - 2-Launch fused decode/verify megakernels (`M=1` & `M=2..8`):
 *        * Launch 1 (`be_ds41_jangtq2_moe_pair_swiglu_m1/m8`): inline H128/H32
 *          rotation + fused gate/up + clamped SwiGLU (`limit=10.0`)
 *        * Launch 2 (`be_ds41_jangtq2_moe_down_combine_m1/m8`): fused down +
 *          router-weighted accumulation across `top_k=6` routes (0 atomics)
 *   3. NVFP4 (`gs=16, E4M3+FP32`) & MXFP4 (`gs=32, UE8M0`) 384E MoE Kernels:
 *      - Branchless register E2M1 unpack into M5 NAX `bm64` (`5.0 KiB` TG, GOLD)
 *        and Metal 3.2 `h8x8` (`7.6 KiB` TG, GOLD) grouped prefill
 *      - Fused `pair_swiglu(limit=10.0)` & `down_combine` `M=1` & `M=2..8`
 *   4. DeepSeek-V4.1 Architecture Megakernels:
 *      - Router (`be_ds41_router_sqrtsoftplus_noaux_tc`)
 *      - 2-Launch Ping-Pong Sinkhorn-20 4-Stream mHC (`be_ds41_hc_up_mix` +
 *        `be_ds41_hc_down_sinkhorn`, `0-ULP` `M=1 == M=2..16`)
 *      - Ratio-2 KV Compression (`be_ds41_compress_kv_r2`), DSA 32h x 128
 *        Sparse Indexer (`be_ds41_dsa_index_nax` + `be_m3_ds41_dsa_index_h8x8`),
 *        Candidate-2048 Block Thinning & Top-512 Selection (`be_ds41_dsa_topk_512`)
 *      - Fused `d512` Sparse+SWA-128 Attention (`be_ds41_attend_nax`,
 *        `be_ds41_attend_split_decode`, `be_ds41_attend_split_merge`,
 *        `be_m3_ds41_attend_h8x8`, `be_ds41_o_group_proj`)
 *      - Engram 4-Stream Gate (`be_ds41_engram_gate`) + Async 512 B-Aligned
 *        `F_NOCACHE` L1->L14 Overlapped SSD Runtime (`BeDS41EngramRuntime`)
 *        with bit-identical `--engram vram` switch
 *      - Configless Standalone `dspark/dspark.safetensors` Helper
 *        (`BeDS41DSparkHelper`) with BF16-Fused Markov + 2-Bit Proxy-Rescore
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../include/be_metal_aot.h"

/* ============================================================================
 * PART 0: Exact DeepSeek-V4.1-Flash-1214 & JANGHT/jangtq2 v2 Specification
 * ============================================================================ */

enum BeDS41ExpertCodec : uint32_t {
    BE_DS41_CODEC_NONE  = 0u,
    BE_DS41_CODEC_JT1   = 2u,   /* bits_x2 = 2 (1.0 bpw trellis, H128) */
    BE_DS41_CODEC_JT1_5 = 3u,   /* bits_x2 = 3 (1.5 bpw trellis, H128) */
    BE_DS41_CODEC_JT2   = 4u,   /* bits_x2 = 4 (2.0 bpw trellis, H128) */
    BE_DS41_CODEC_JT2_5 = 5u,   /* bits_x2 = 5 (2.5 bpw trellis, H128) */
    BE_DS41_CODEC_JT3   = 6u,   /* bits_x2 = 6 (3.0 bpw trellis, H128) */
    BE_DS41_CODEC_JH2   = 12u,  /* 2-bit odd-cubic v2 JANGH, H32       */
    BE_DS41_CODEC_JH3   = 13u,  /* 3-bit odd-cubic v2 JANGH, H32       */
    BE_DS41_CODEC_JH4   = 14u,  /* 4-bit odd-cubic v2 JANGH, H32       */
    BE_DS41_CODEC_CB2   = 16u,  /* 2-bit 4-entry codebook jangtq2      */
    BE_DS41_CODEC_NVFP4 = 20u,  /* E2M1 gs=16, FP8 E4M3 + FP32 scale   */
    BE_DS41_CODEC_MXFP4 = 21u,  /* E2M1 gs=32, UE8M0 scale             */
    BE_DS41_CODEC_FP8   = 22u   /* FP8 E4M3FN                          */
};

struct BeDS41LayerWidth {
    BeDS41ExpertCodec gu = BE_DS41_CODEC_JT1;
    BeDS41ExpertCodec dn = BE_DS41_CODEC_JT1_5;
};

static inline uint32_t be_ds41_jangt_mult(uint32_t bits_x2) {
    switch (bits_x2) {
        case 2u: return 590428815u;
        case 3u: return 2124823417u;
        case 4u:
        case 5u: return 636231159u;
        case 6u: return 668265263u;
        default: return 636231159u;
    }
}

static inline void be_ds41_jangt_stats(uint32_t bits_x2,
                                       float &mean0, float &mean1,
                                       float &inv_std0, float &inv_std1) {
    auto f32_from_bits = [](uint32_t u) -> float {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    uint32_t m0 = 0u, m1 = 0u, s0 = 0u, s1 = 0u;
    switch (bits_x2) {
        case 2u:
            m0 = 975997952u;  m1 = 973625856u;
            s0 = 1066498029u; s1 = 1066470590u;
            break;
        case 3u:
            m0 = 3104522240u; m1 = 972209152u;
            s0 = 1066498020u; s1 = 1066437080u;
            break;
        case 4u:
        case 5u:
            m0 = 3137594880u; m1 = 3158043328u;
            s0 = 1066498050u; s1 = 1066506414u;
            break;
        case 6u:
        default:
            m0 = 3089367040u; m1 = 983143936u;
            s0 = 1066498020u; s1 = 1066489146u;
            break;
    }
    mean0 = f32_from_bits(m0);
    mean1 = f32_from_bits(m1);
    inv_std0 = f32_from_bits(s0);
    inv_std1 = f32_from_bits(s1);
}

static inline uint32_t be_ds41_jangt_state_offset(uint32_t t, uint32_t bits_x2) {
    return t * bits_x2 - ((bits_x2 & 1u) ? (t & 1u) : 0u);
}

static inline uint32_t be_ds41_jangt_words_per_row(uint32_t K, uint32_t bits_x2) {
    if (K == 0u || (K % 128u) != 0u || bits_x2 < 2u || bits_x2 > 6u) return 0u;
    uint32_t last_off = be_ds41_jangt_state_offset((K / 2u) - 1u, bits_x2);
    return ((last_off + 12u + 31u) / 32u) + 1u;
}

static inline uint32_t be_ds41_jangh_words_per_row(uint32_t K, uint32_t bits) {
    if (K == 0u || (K % 32u) != 0u) return 0u;
    return (K / 32u) * bits;
}

static inline void be_ds41_jangh_odd_cubic_levels(uint32_t bits, float *out_levels) {
    double a = 0.0, b = 0.0;
    if (bits == 2u) { a = 0.8929999999999999; b = 0.05065; }
    else if (bits == 3u) { a = 0.47124999999999995; b = 0.011599999999999997; }
    else if (bits == 4u) { a = 0.2405; b = 0.002100000000000002; }
    else if (bits == 6u) { a = 0.10413533834586466; b = 0.0; }
    else { a = 0.030780075187969925; b = 0.0; }
    uint32_t count = 1u << bits;
    double half_c = 0.5 * double(count - 1u);
    for (uint32_t i = 0u; i < count; ++i) {
        double u = double(i) - half_c;
        out_levels[i] = float(u * (a + b * u * u));
    }
}

struct BeDS41Config {
    uint32_t num_hidden_layers = 40u;
    uint32_t hidden_size = 5120u;
    uint32_t moe_intermediate_size = 2304u;
    uint32_t n_routed_experts = 384u;
    uint32_t n_shared_experts = 1u;
    uint32_t num_experts_per_tok = 6u;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.5f;
    float swiglu_limit = 10.0f;
    float rms_norm_eps = 1e-20f;
    uint32_t vocab_size = 129280u;

    /* Attention & MLA / DSA */
    uint32_t num_attention_heads = 64u;
    uint32_t num_key_value_heads = 1u;
    uint32_t head_dim = 512u;
    uint32_t qk_rope_head_dim = 64u;
    uint32_t q_lora_rank = 1280u;
    uint32_t o_lora_rank = 1024u;
    uint32_t o_groups = 8u;
    uint32_t sliding_window = 128u;
    double rope_theta = 10000.0;
    double compress_rope_theta = 160000.0;
    std::array<uint32_t, 40> compress_ratios{};
    std::vector<uint32_t> kv_source_layer_ids = {2u, 8u, 14u, 20u};
    std::vector<uint32_t> index_source_layer_ids = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    uint32_t index_n_heads = 32u;
    uint32_t index_head_dim = 128u;
    uint32_t index_topk = 512u;
    uint32_t candidate_source_layer_id = 20u;
    uint32_t candidate_topk_blocks = 2048u;
    uint32_t candidate_block_size = 8u;

    /* 1M YaRN RoPE */
    double yarn_factor = 16.0;
    uint32_t yarn_orig_max_pos = 65536u;
    double yarn_beta_fast = 32.0;
    double yarn_beta_slow = 1.0;

    /* Manifold Hyper-Connections */
    uint32_t hc_mult = 4u;
    uint32_t hc_sinkhorn_iters = 20u;
    float hc_eps = 1e-6f;

    /* Engram */
    std::vector<uint32_t> engram_layer_ids = {1u, 14u};
    uint32_t engram_max_ngram_size = 4u;
    uint32_t engram_n_heads = 8u;
    uint32_t engram_head_dim = 256u;
    uint32_t engram_pad_token_id = 2u;
    uint32_t engram_compressed_vocab_size = 99092u;

    /* DSpark Sidecar */
    uint32_t dspark_block_size = 5u;
    uint32_t dspark_noise_token_id = 128799u;
    uint32_t dspark_n_routed_experts = 128u;
    uint32_t dspark_num_experts_per_tok = 3u;
    uint32_t dspark_markov_rank = 256u;
    std::vector<uint32_t> dspark_target_layer_ids = {37u, 38u, 39u};

    BeDS41Config() {
        compress_ratios.fill(1u);
        compress_ratios[0] = 0u;
        compress_ratios[1] = 0u;
        for (uint32_t l = 2u; l < 20u; ++l) compress_ratios[l] = 2u;
        for (uint32_t l = 20u; l < 40u; ++l) compress_ratios[l] = 1u;
    }

    int kv_source_for_layer(uint32_t layer) const {
        if (layer < num_hidden_layers && compress_ratios[layer] == 0u) return -1;
        int best = -1;
        for (uint32_t src : kv_source_layer_ids) {
            if (src <= layer) best = int(src);
        }
        return best;
    }

    int index_source_for_layer(uint32_t layer) const {
        if (layer < num_hidden_layers && compress_ratios[layer] == 0u) return -1;
        int best = -1;
        for (uint32_t src : index_source_layer_ids) {
            if (src <= layer) best = int(src);
        }
        return best;
    }

    bool uses_candidate_pruning(uint32_t layer) const {
        return layer > candidate_source_layer_id &&
               index_source_for_layer(layer) == int(layer);
    }

    std::vector<float> build_std_inv_freq() const {
        const uint32_t half_d = qk_rope_head_dim / 2u;
        std::vector<float> inv(half_d, 0.0f);
        for (uint32_t i = 0u; i < half_d; ++i) {
            inv[i] = float(std::pow(rope_theta, -2.0 * double(i) / double(qk_rope_head_dim)));
        }
        return inv;
    }

    std::vector<float> build_yarn_inv_freq() const {
        const uint32_t half_d = qk_rope_head_dim / 2u;
        std::vector<float> inv(half_d, 0.0f);
        const double ytheta = (compress_rope_theta > 1.0) ? compress_rope_theta : rope_theta;
        auto find_correction_dim = [&](double num_rot) -> double {
            return (double(qk_rope_head_dim) *
                    std::log(double(yarn_orig_max_pos) / (num_rot * 2.0 * M_PI))) /
                   (2.0 * std::log(ytheta));
        };
        double low = std::floor(find_correction_dim(yarn_beta_fast));
        double high = std::ceil(find_correction_dim(yarn_beta_slow));
        low = std::max(low, 0.0);
        high = std::min(high, double(half_d - 1u));
        if (low == high) high += 0.001;
        for (uint32_t i = 0u; i < half_d; ++i) {
            double base_inv = std::pow(ytheta, -2.0 * double(i) / double(qk_rope_head_dim));
            double extra_inv = base_inv / yarn_factor;
            double linear = (double(i) - low) / (high - low);
            double ramp = std::clamp(linear, 0.0, 1.0);
            double smooth = 1.0 - ramp;
            inv[i] = float(extra_inv * (1.0 - smooth) + base_inv * smooth);
        }
        return inv;
    }

    std::vector<float> build_compress_inv_freq() const {
        const uint32_t half_d = qk_rope_head_dim / 2u;
        std::vector<float> inv(half_d, 0.0f);
        for (uint32_t i = 0u; i < half_d; ++i) {
            inv[i] = float(std::pow(compress_rope_theta,
                                    -2.0 * double(i) / double(qk_rope_head_dim)));
        }
        return inv;
    }
};

/* Minimal zero-dependency `jang_config.json` parser for `format == "jangtq2"` v2 */
struct BeJangTq2Config {
    std::string format;
    std::string format_name;
    int format_version = 0;
    double bpw = 0.0;
    std::unordered_map<uint32_t, BeDS41LayerWidth> expert_widths;

    static BeDS41ExpertCodec parse_width_token(const std::string &tok) {
        std::string s;
        s.reserve(tok.size());
        for (char c : tok) {
            if (!std::isspace(static_cast<unsigned char>(c)) && c != '"') {
                s.push_back(char(std::tolower(static_cast<unsigned char>(c))));
            }
        }
        if (s == "jt1" || s == "1" || s == "1.0") return BE_DS41_CODEC_JT1;
        if (s == "jt1.5" || s == "1.5") return BE_DS41_CODEC_JT1_5;
        if (s == "jt2" || s == "2" || s == "2.0") return BE_DS41_CODEC_JT2;
        if (s == "jt2.5" || s == "2.5") return BE_DS41_CODEC_JT2_5;
        if (s == "jt3" || s == "3" || s == "3.0") return BE_DS41_CODEC_JT3;
        if (s == "jh2" || s == "jangh2" || s == "jangtq2:2" || s == "jangtq2-2") return BE_DS41_CODEC_JH2;
        if (s == "jh3" || s == "jangh3" || s == "jangtq2:3" || s == "jangtq2-3") return BE_DS41_CODEC_JH3;
        if (s == "jh4" || s == "jangh4" || s == "jangtq2:4" || s == "jangtq2-4") return BE_DS41_CODEC_JH4;
        if (s == "cb2" || s == "tq2") return BE_DS41_CODEC_CB2;
        if (s == "nvfp4") return BE_DS41_CODEC_NVFP4;
        if (s == "mxfp4") return BE_DS41_CODEC_MXFP4;
        return BE_DS41_CODEC_NONE;
    }

    static bool extract_json_string(const std::string &src, const std::string &key,
                                    size_t from, size_t to, std::string &out) {
        std::string needle = "\"" + key + "\"";
        size_t pos = src.find(needle, from);
        if (pos == std::string::npos || pos >= to) return false;
        pos = src.find(':', pos + needle.size());
        if (pos == std::string::npos || pos >= to) return false;
        ++pos;
        while (pos < to && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
        if (pos >= to || src[pos] != '"') return false;
        size_t end = src.find('"', pos + 1);
        if (end == std::string::npos || end > to) return false;
        out = src.substr(pos + 1, end - pos - 1);
        return true;
    }

    static bool extract_json_token(const std::string &src, const std::string &key,
                                   size_t from, size_t to, std::string &out) {
        std::string needle = "\"" + key + "\"";
        size_t pos = src.find(needle, from);
        if (pos == std::string::npos || pos >= to) return false;
        pos = src.find(':', pos + needle.size());
        if (pos == std::string::npos || pos >= to) return false;
        ++pos;
        while (pos < to && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
        if (pos >= to) return false;
        if (src[pos] == '"') {
            size_t end = src.find('"', pos + 1);
            if (end == std::string::npos || end > to) return false;
            out = src.substr(pos + 1, end - pos - 1);
            return true;
        }
        size_t end = pos;
        while (end < to && src[end] != ',' && src[end] != '}' && src[end] != ']' &&
               !std::isspace(static_cast<unsigned char>(src[end]))) {
            ++end;
        }
        out = src.substr(pos, end - pos);
        return !out.empty();
    }

    static size_t find_matching_brace(const std::string &src, size_t open_pos) {
        if (open_pos >= src.size() || src[open_pos] != '{') return std::string::npos;
        int depth = 0;
        bool in_str = false;
        for (size_t i = open_pos; i < src.size(); ++i) {
            char c = src[i];
            if (c == '"' && (i == 0 || src[i - 1] != '\\')) in_str = !in_str;
            if (in_str) continue;
            if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) return i;
            }
        }
        return std::string::npos;
    }

    bool parse_json(const std::string &json_text) {
        format.clear();
        format_name.clear();
        format_version = 0;
        bpw = 0.0;
        expert_widths.clear();

        size_t scope_lo = 0u, scope_hi = json_text.size();
        size_t jc_key = json_text.find("\"jang_config\"");
        if (jc_key != std::string::npos) {
            size_t ob = json_text.find('{', jc_key);
            size_t cb = find_matching_brace(json_text, ob);
            if (ob != std::string::npos && cb != std::string::npos) {
                scope_lo = ob;
                scope_hi = cb + 1;
            }
        }

        extract_json_string(json_text, "format", scope_lo, scope_hi, format);
        extract_json_string(json_text, "format_name", scope_lo, scope_hi, format_name);
        std::string tok;
        if (extract_json_token(json_text, "format_version", scope_lo, scope_hi, tok)) {
            format_version = std::atoi(tok.c_str());
        }
        if (extract_json_token(json_text, "bpw", scope_lo, scope_hi, tok)) {
            bpw = std::atof(tok.c_str());
        }
        if (format != "jangtq2") return false;

        size_t ew_key = json_text.find("\"expert_widths\"", scope_lo);
        if (ew_key != std::string::npos && ew_key < scope_hi) {
            size_t ew_ob = json_text.find('{', ew_key);
            size_t ew_cb = find_matching_brace(json_text, ew_ob);
            if (ew_ob != std::string::npos && ew_cb != std::string::npos && ew_cb <= scope_hi) {
                size_t p = ew_ob + 1;
                while (p < ew_cb) {
                    size_t q0 = json_text.find('"', p);
                    if (q0 == std::string::npos || q0 >= ew_cb) break;
                    size_t q1 = json_text.find('"', q0 + 1);
                    if (q1 == std::string::npos || q1 >= ew_cb) break;
                    std::string layer_str = json_text.substr(q0 + 1, q1 - q0 - 1);
                    size_t lob = json_text.find('{', q1);
                    size_t lcb = find_matching_brace(json_text, lob);
                    if (lob == std::string::npos || lcb == std::string::npos || lcb > ew_cb) break;
                    bool is_digits = !layer_str.empty();
                    for (char c : layer_str) {
                        if (!std::isdigit(static_cast<unsigned char>(c))) is_digits = false;
                    }
                    if (is_digits) {
                        uint32_t layer_id = uint32_t(std::strtoul(layer_str.c_str(), nullptr, 10));
                        BeDS41LayerWidth lw;
                        std::string gu_tok, dn_tok;
                        if (extract_json_token(json_text, "gu", lob, lcb + 1, gu_tok)) {
                            BeDS41ExpertCodec c = parse_width_token(gu_tok);
                            if (c != BE_DS41_CODEC_NONE) lw.gu = c;
                        }
                        if (extract_json_token(json_text, "dn", lob, lcb + 1, dn_tok)) {
                            BeDS41ExpertCodec c = parse_width_token(dn_tok);
                            if (c != BE_DS41_CODEC_NONE) lw.dn = c;
                        }
                        expert_widths[layer_id] = lw;
                    }
                    p = lcb + 1;
                }
            }
        }
        return true;
    }

    bool load_file(const std::string &path) {
        std::ifstream ifs(path);
        if (!ifs.is_open()) return false;
        std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
        return parse_json(content);
    }

    BeDS41LayerWidth width_for_layer(uint32_t layer) const {
        auto it = expert_widths.find(layer);
        if (it != expert_widths.end()) return it->second;
        return BeDS41LayerWidth{};
    }
};

/* ============================================================================
 * PART 1: Metal 3.2 GOLD Shader Suite (M1-M5 Compatible, <= 8 KiB TG, 0 BC, 0 Spill)
 * ============================================================================ */

static const char *kMetalDS41M3MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

/* ---- Exact Precision & Quantization Helpers ---- */

inline float ds41_log1p(float x) {
    float y = 1.0f + x;
    return (y == 1.0f) ? x : (x * (metal::precise::log(y) / (y - 1.0f)));
}

inline float ds41_sqrtsoftplus(float x) {
    return metal::precise::sqrt(max(x, 0.0f) + ds41_log1p(metal::precise::exp(-fabs(x))));
}

inline float ds41_sigmoid_precise(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float ds41_clamped_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return (g * ds41_sigmoid_precise(g)) * u;
}

inline float ds41_half_step_scale(float step_amax) {
    if (!isfinite(step_amax) || step_amax == 0.0f ||
        (step_amax <= 32768.0f && step_amax >= 6.103515625e-5f)) {
        return 1.0f;
    }
    uint bits = as_type<uint>(step_amax);
    int exp_unbiased = int((bits >> 23u) & 0xFFu) - 126;
    if ((bits & 0x7F800000u) == 0u) {
        uint nb = as_type<uint>(step_amax * 16777216.0f);
        exp_unbiased = int((nb >> 23u) & 0xFFu) - 150;
    }
    int shift = clamp(exp_unbiased - 10, -50, 110);
    return as_type<float>(uint(shift + 127) << 23u);
}

/* Exact IEEE-754 RNE f32->bf16 rounding without uniform bfloat(const) AGX G17S hazard */
inline float ds41_round_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return as_type<float>(u & 0xFFFF0000u);
}

/* Branchless register-only FP4 E2M1 -> half4 (0 LUT, 0 branches) */
inline half4 ds41_e2m1x4_to_half4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}

/* Branchless FP8 E4M3FN -> float (exact across subnormals + normals, NaN -> 0) */
inline float ds41_fp8_e4m3(uint8_t b) {
    uint v = uint(b) & 0x7Fu;
    if (v == 0x7Fu) return 0.0f;
    ushort h = ushort(((uint(b) & 0x80u) << 8u) | (v << 7u));
    return float(as_type<half>(h) * half(256.0h));
}

/* Exact UE8M0 -> float (including subnormal s=0 -> 2^-127, 255 -> 0) */
inline float ds41_ue8m0(uint8_t s) {
    if (s == 255u) return 0.0f;
    return as_type<float>((s == 0u) ? 0x00400000u : (uint(s) << 23u));
}

/* Exact JANGT 12-bit trellis state decode -> raw half2 */
inline half2 ds41_jangt_raw_code(uint state, uint mult) {
    return as_type<half2>((((state & 4095u) * mult) & 0x8fff8fffu) | 0x30003000u);
}

inline half2 ds41_jangt_norm_code(uint state, uint mult, half2 inv_std_h, half2 neg_mu_isd_h) {
    half2 raw_h = ds41_jangt_raw_code(state, mult);
    return fma(raw_h, inv_std_h, neg_mu_isd_h);
}

/* Exact JANGH odd-cubic v2 branchless register decode (0 LUT memory reads) */
inline float ds41_jangh2_level(uint q) {
    float u = float(q & 3u) - 1.5f;
    return u * fma(0.05065f, u * u, 0.8929999999999999f);
}

inline float ds41_jangh4_level(uint q) {
    float u = float(q & 15u) - 7.5f;
    return u * fma(0.002100000000000002f, u * u, 0.2405f);
}

/* In-register normalized Sylvester Walsh-Hadamard H128 (32 lanes x 4 floats) */
inline void ds41_fwht128_fp32(thread float &v0, thread float &v1,
                              thread float &v2, thread float &v3, ushort lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
    #pragma clang loop unroll(full)
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        bool hi = (lane & mask) != 0u;
        float p0 = simd_shuffle_xor(v0, mask);
        float p1 = simd_shuffle_xor(v1, mask);
        float p2 = simd_shuffle_xor(v2, mask);
        float p3 = simd_shuffle_xor(v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    v0 *= INV_SQRT_128; v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128; v3 *= INV_SQRT_128;
}

/* In-register normalized Sylvester Walsh-Hadamard H32 (32 lanes x 1 float) */
inline float ds41_fwht32_fp32(float v, ushort lane) {
    #pragma clang loop unroll(full)
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        float peer = simd_shuffle_xor(v, mask);
        v = (lane & mask) ? (peer - v) : (v + peer);
    }
    return v * 0.1767766952966369f;
}

/* Zero-dynamic-shuffle sorted segment scheduler (by-value return -> 0 B stack alloca!) */
struct Ds41TileInfo { int row; int expert; short tgp_bm; bool ok; };

template <int BM>
inline Ds41TileInfo ds41_schedule_row_tile(
    const device int *offsets, int experts, int routes, int tile, uint lane)
{
    int tiles_before = 0;
    for (int e = 0; e < experts; e += 32) {
        int g = e + int(lane);
        int start = routes, end = routes;
        if (g < experts) {
            start = offsets[g];
            end = (g + 1 < experts) ? offsets[g + 1] : routes;
        }
        int cnt = max(0, end - start);
        int n_tiles = (cnt + BM - 1) / BM;
        int tiles_through = tiles_before + simd_prefix_inclusive_sum(n_tiles);
        int owner = int(simd_sum(int(tiles_through <= tile)));
        if (owner < 32) {
            int expert = e + owner;
            if (expert >= experts) return Ds41TileInfo{0, 0, 0, false};
            int g_start = offsets[expert];
            int g_end = (expert + 1 < experts) ? offsets[expert + 1] : routes;
            int g_before = simd_sum(int(lane) == owner ? (tiles_through - n_tiles) : 0);
            int row = g_start + (tile - g_before) * BM;
            short tgp_bm = short(min(BM, g_end - row));
            return Ds41TileInfo{row, expert, tgp_bm, tgp_bm > 0};
        }
        tiles_before += simd_sum(n_tiles);
    }
    return Ds41TileInfo{0, 0, 0, false};
}

/* ============================================================================
 * 1. JANGHT / jangtq2 v2 Rotation + Metal 3.2 GOLD MoE Prefill + Fused Decode
 * ============================================================================ */

struct Ds41JangRotP {
    uint K; uint routes; uint in_rows; uint div;
    uint experts; uint outliers; uint has_cs; uint use_h32;
    uint use_perm; uint use_expert_id; uint pad0; uint pad1;
};

/* 1a. H128 (su * cs + zero ocol + FWHT128) or H32 (FWHT32) row rotation */
kernel void be_ds41_jangtq2_rot_h128(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device int *perm [[buffer(4)]],
    const device int *sorted_ids [[buffer(5)]],
    device float *x_rot [[buffer(6)]],
    constant Ds41JangRotP &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    if (row >= p.routes) return;
    uint src_row = row;
    if (p.use_perm != 0u) {
        int pr = perm[row];
        src_row = (pr >= 0) ? (uint(pr) / max(p.div, 1u)) : 0u;
    }
    uint expert = (p.use_expert_id != 0u) ? uint(max(0, sorted_ids[row])) : 0u;
    const device float *xr = x + ulong(min(src_row, p.in_rows - 1u)) * p.K;
    device float *dst = x_rot + ulong(row) * p.K;

    if (p.use_h32 != 0u) {
        uint nblk = p.K >> 5u;
        for (uint b = uint(sg); b < nblk; b += 4u) {
            uint col = b * 32u + uint(lane);
            dst[col] = ds41_fwht32_fp32(xr[col], lane);
        }
        return;
    }

    threadgroup int tg_oc[32];
    uint n_out = min(p.outliers, 32u);
    uint tid = uint(sg) * 32u + uint(lane);
    if (tid < n_out) {
        tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nblk = p.K >> 7u;
    const device float *cs_e = cs + ulong(expert) * p.K;
    for (uint b = uint(sg); b < nblk; b += 4u) {
        uint base = b * 128u + uint(lane) * 4u;
        float s0 = su[base + 0u], s1 = su[base + 1u], s2 = su[base + 2u], s3 = su[base + 3u];
        if (p.has_cs != 0u) {
            s0 *= cs_e[base + 0u]; s1 *= cs_e[base + 1u];
            s2 *= cs_e[base + 2u]; s3 *= cs_e[base + 3u];
        }
        float v0 = xr[base + 0u] * s0;
        float v1 = xr[base + 1u] * s1;
        float v2 = xr[base + 2u] * s2;
        float v3 = xr[base + 3u] * s3;
        for (uint o = 0u; o < p.outliers; ++o) {
            int c = (o < 32u) ? tg_oc[o] : ocol[ulong(expert) * p.outliers + o];
            if (c >= 0 && (uint(c) >> 7u) == b) {
                if (uint(c) == base + 0u) v0 = 0.0f;
                if (uint(c) == base + 1u) v1 = 0.0f;
                if (uint(c) == base + 2u) v2 = 0.0f;
                if (uint(c) == base + 3u) v3 = 0.0f;
            }
        }
        ds41_fwht128_fp32(v0, v1, v2, v3, lane);
        dst[base + 0u] = v0; dst[base + 1u] = v1;
        dst[base + 2u] = v2; dst[base + 3u] = v3;
    }
}

struct Ds41JangMoeP {
    uint N; uint K; uint words; uint experts;
    uint routes; uint codec; uint mult; uint outliers;
    float mean0; float mean1; float inv_std0; float inv_std1;
    uint has_outliers; uint in_div; float swiglu_limit; uint use_in_perm;
};

/* Helper: decode 16 columns of one row (JANGT b2..b6, JANGH jh2/jh4, or CB2) into 4B-aligned threadgroup half* */
inline void ds41_decode_16cols_half(
    const device uint *row_ptr, uint step_idx, uint win, uint codec, uint mult,
    half2 inv_std_h, half2 neg_mu_isd_h, const device float *codebook,
    threadgroup half *out_p)
{
    threadgroup uint *out_u = reinterpret_cast<threadgroup uint *>(out_p);
    if (codec >= 2u && codec <= 6u) {
        uint u0 = 0u, u1 = 0u;
        if (codec == 2u) {
            uint w0 = row_ptr[step_idx];
            uint w1 = (win != 0u) ? row_ptr[step_idx + 1u] : 0u;
            u0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
            #define DS_JT2_PAIR(SH) as_type<uint>(ds41_jangt_norm_code(u0 >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT2_PAIR(0u);  out_u[1] = DS_JT2_PAIR(2u);
            out_u[2] = DS_JT2_PAIR(4u);  out_u[3] = DS_JT2_PAIR(6u);
            out_u[4] = DS_JT2_PAIR(8u);  out_u[5] = DS_JT2_PAIR(10u);
            out_u[6] = DS_JT2_PAIR(12u); out_u[7] = DS_JT2_PAIR(14u);
            #undef DS_JT2_PAIR
        } else if (codec == 3u) {
            uint bit0 = 48u * step_idx + 24u * win;
            uint word0 = bit0 >> 5u, rem = bit0 & 31u;
            uint w0 = row_ptr[word0];
            uint w1 = (rem != 0u) ? row_ptr[word0 + 1u] : 0u;
            u0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << (32u - rem)));
            #define DS_JT3_PAIR(SH) as_type<uint>(ds41_jangt_norm_code(u0 >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT3_PAIR(0u);  out_u[1] = DS_JT3_PAIR(2u);
            out_u[2] = DS_JT3_PAIR(6u);  out_u[3] = DS_JT3_PAIR(8u);
            out_u[4] = DS_JT3_PAIR(12u); out_u[5] = DS_JT3_PAIR(14u);
            out_u[6] = DS_JT3_PAIR(18u); out_u[7] = DS_JT3_PAIR(20u);
            #undef DS_JT3_PAIR
        } else if (codec == 4u) {
            const device uint *rp = row_ptr + (step_idx << 1u) + win;
            uint w0 = rp[0], w1 = rp[1];
            u0 = w0;
            u1 = (w0 >> 24u) | (w1 << 8u);
            #define DS_JT4_PAIR(U, SH) as_type<uint>(ds41_jangt_norm_code((U) >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT4_PAIR(u0, 0u);  out_u[1] = DS_JT4_PAIR(u0, 4u);
            out_u[2] = DS_JT4_PAIR(u0, 8u);  out_u[3] = DS_JT4_PAIR(u0, 12u);
            out_u[4] = DS_JT4_PAIR(u0, 16u); out_u[5] = DS_JT4_PAIR(u0, 20u);
            out_u[6] = DS_JT4_PAIR(u1, 0u);  out_u[7] = DS_JT4_PAIR(u1, 4u);
            #undef DS_JT4_PAIR
        } else if (codec == 5u) {
            uint bit0 = 80u * step_idx + 40u * win;
            uint word0 = bit0 >> 5u, rem = bit0 & 31u;
            uint w0 = row_ptr[word0], w1 = row_ptr[word0 + 1u];
            uint w2 = (rem > 16u) ? row_ptr[word0 + 2u] : 0u;
            uint lsh = (32u - rem) & 31u;
            uint v0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << lsh));
            uint v1 = (rem == 0u) ? w1 : ((rem > 16u) ? ((w1 >> rem) | (w2 << lsh)) : (w1 >> rem));
            u1 = (v0 >> 24u) | (v1 << 8u);
            #define DS_JT5_PAIR(U, SH) as_type<uint>(ds41_jangt_norm_code((U) >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT5_PAIR(v0, 0u);  out_u[1] = DS_JT5_PAIR(v0, 4u);
            out_u[2] = DS_JT5_PAIR(v0, 10u); out_u[3] = DS_JT5_PAIR(v0, 14u);
            out_u[4] = DS_JT5_PAIR(v0, 20u); out_u[5] = DS_JT5_PAIR(u1, 0u);
            out_u[6] = DS_JT5_PAIR(u1, 6u);  out_u[7] = DS_JT5_PAIR(u1, 10u);
            #undef DS_JT5_PAIR
        } else {
            const device uint *rp = row_ptr + 3u * step_idx + win;
            uint w0 = rp[0], w1 = rp[1], w2 = (win != 0u) ? rp[2] : 0u;
            uint v0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
            uint v1 = (win == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
            u1 = (v0 >> 24u) | (v1 << 8u);
            #define DS_JT6_PAIR(U, SH) as_type<uint>(ds41_jangt_norm_code((U) >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT6_PAIR(v0, 0u);  out_u[1] = DS_JT6_PAIR(v0, 6u);
            out_u[2] = DS_JT6_PAIR(v0, 12u); out_u[3] = DS_JT6_PAIR(v0, 18u);
            out_u[4] = DS_JT6_PAIR(u1, 0u);  out_u[5] = DS_JT6_PAIR(u1, 6u);
            out_u[6] = DS_JT6_PAIR(u1, 12u); out_u[7] = DS_JT6_PAIR(u1, 18u);
            #undef DS_JT6_PAIR
        }
        return;
    }
    threadgroup half2 *out_h2 = reinterpret_cast<threadgroup half2 *>(out_p);
    if (codec == 12u) {
        uint w = row_ptr[step_idx * 2u + win];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            out_h2[k] = half2(half(ds41_jangh2_level(w >> (4u * k))),
                              half(ds41_jangh2_level(w >> (4u * k + 2u))));
        }
    } else if (codec == 14u) {
        uint w0 = row_ptr[step_idx * 4u + win * 2u + 0u];
        uint w1 = row_ptr[step_idx * 4u + win * 2u + 1u];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            out_h2[k]      = half2(half(ds41_jangh4_level(w0 >> (8u * k))),
                                   half(ds41_jangh4_level(w0 >> (8u * k + 4u))));
            out_h2[4u + k] = half2(half(ds41_jangh4_level(w1 >> (8u * k))),
                                   half(ds41_jangh4_level(w1 >> (8u * k + 4u))));
        }
    } else {
        uint w = row_ptr[step_idx * 2u + win];
        half c0 = half(codebook[0]), c1 = half(codebook[1]);
        half c2 = half(codebook[2]), c3 = half(codebook[3]);
        #define DS_CB2(Q) (((Q) & 2u) ? (((Q) & 1u) ? c3 : c2) : (((Q) & 1u) ? c1 : c0))
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            out_h2[k] = half2(DS_CB2(w >> (4u * k)), DS_CB2(w >> (4u * k + 2u)));
        }
        #undef DS_CB2
    }
}

/* 1b. Metal 3.2 GOLD `simdgroup_half8x8` Grouped MoE Prefill for JANGHT / jangtq2 v2
 *     BM=32, BN=64, BK=32, 4 SGs (128 threads, WM=2, WN=2):
 *     Ws[64][34] (4,352 B, 1-way 0 BC!) + Xs[32][40] (2,560 B, 1-way 0 BC!) + row_scale[32] (128 B) = 7,040 B (GOLD!). */
kernel void be_m3_ds41_jangtq2_moe_h8x8(
    const device float *x_rot [[buffer(0)]],
    const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]],
    const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]],
    const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]],
    const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]],
    const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]],
    constant Ds41JangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int W_PAD = 34;
    constexpr int X_PAD = 40;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41TileInfo ti = ds41_schedule_row_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    alignas(16) threadgroup half Ws[BN][W_PAD]; /* 4,352 B (1-way 0 BC!) */
    alignas(16) threadgroup half Xs[BM][X_PAD]; /* 2,560 B (1-way 0 BC!) */
    threadgroup float row_scale[BM];            /*   128 B -> 7,040 B (GOLD!) */

    const uint tid = uint(sg) * 32u + uint(lane);
    /* 1-way bank-free mapping: each SG writes 32 distinct rows at 1 window (stride 68 B = 17 banks, gcd(17,32)=1!) */
    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_win = uint(sg) & 1u;
    /* 1-way bank-free X load: 8 rows/SG, 4 interleaved lanes/row (stride 80 B = 20 banks + lane4 -> 1-way!) */
    const uint x_row_local = tid >> 2u;
    const uint x_lane4 = tid & 3u;
    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const device uint *w_exp = packed + ulong(expert) * ulong(p.N) * ulong(p.words);
    const uint w_gn = y_col + w_row_local;
    const device uint *w_rp = (w_gn < p.N) ? (w_exp + ulong(w_gn) * ulong(p.words)) : w_exp;

    const uint wm = uint(sg) >> 1u;
    const uint wn = uint(sg) & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint k_base = st * uint(BK);
        float2 x0(0.0f), x1(0.0f), x2(0.0f), x3(0.0f);
        if (int(x_row_local) < int(tgp_bm)) {
            const device float *xp = x_rot + ulong(y_row + int(x_row_local)) * ulong(p.K) + k_base + x_lane4 * 2u;
            x0 = *(const device float2 *)(xp + 0u);
            x1 = *(const device float2 *)(xp + 8u);
            x2 = *(const device float2 *)(xp + 16u);
            x3 = *(const device float2 *)(xp + 24u);
        }
        float am = max(max(max(fabs(x0.x), fabs(x0.y)), max(fabs(x1.x), fabs(x1.y))),
                       max(max(fabs(x2.x), fabs(x2.y)), max(fabs(x3.x), fabs(x3.y))));
        am = max(am, simd_shuffle_xor(am, ushort(1)));
        am = max(am, simd_shuffle_xor(am, ushort(2)));
        float sc_step = ds41_half_step_scale(am);
        float inv_s = (sc_step == 1.0f) ? 1.0f : (1.0f / sc_step);
        if (x_lane4 == 0u) row_scale[x_row_local] = sc_step;
        *(threadgroup half2 *)(&Xs[x_row_local][0u  + x_lane4 * 2u]) = half2(x0 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][8u  + x_lane4 * 2u]) = half2(x1 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][16u + x_lane4 * 2u]) = half2(x2 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][24u + x_lane4 * 2u]) = half2(x3 * inv_s);

        threadgroup half *wp_dst = &Ws[w_row_local][w_win * 16u];
        if (w_gn < p.N) {
            ds41_decode_16cols_half(w_rp, st, w_win, p.codec, p.mult, inv_std_h, neg_mu_isd_h, codebook, wp_dst);
        } else {
            threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(wp_dst);
            #pragma clang loop unroll(full)
            for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_tg_scale = false;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            if (row_scale[r] != 1.0f) any_tg_scale = true;
        }
        if (!any_tg_scale) {
            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &Xs[wm * 16u + 0u][ks], X_PAD);
                simdgroup_load(a1, &Xs[wm * 16u + 8u][ks], X_PAD);
                simdgroup_load(b0, &Ws[wn * 32u + 0u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, &Ws[wn * 32u + 8u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b2, &Ws[wn * 32u + 16u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b3, &Ws[wn * 32u + 24u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }
        } else {
            /* Exact per-row dynamic half-step scaling via Ws scratch (0 extra TG, 0 alloca) */
            simdgroup_float8x8 t00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &Xs[wm * 16u + 0u][ks], X_PAD);
                simdgroup_load(a1, &Xs[wm * 16u + 8u][ks], X_PAD);
                simdgroup_load(b0, &Ws[wn * 32u + 0u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, &Ws[wn * 32u + 8u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b2, &Ws[wn * 32u + 16u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b3, &Ws[wn * 32u + 24u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(t00, a0, b0, t00);
                simdgroup_multiply_accumulate(t01, a0, b1, t01);
                simdgroup_multiply_accumulate(t02, a0, b2, t02);
                simdgroup_multiply_accumulate(t03, a0, b3, t03);
                simdgroup_multiply_accumulate(t10, a1, b0, t10);
                simdgroup_multiply_accumulate(t11, a1, b1, t11);
                simdgroup_multiply_accumulate(t12, a1, b2, t12);
                simdgroup_multiply_accumulate(t13, a1, b3, t13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *sc_buf = reinterpret_cast<threadgroup float *>(&Ws[0][0]) + uint(sg) * 128u;
            #define DS_M3_SCALE_ACC(ACC, TMP, RBASE) do { \
                simdgroup_store((ACC), sc_buf, 8u); \
                simdgroup_store((TMP), sc_buf + 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                uint i0 = uint(lane), i1 = uint(lane) + 32u; \
                sc_buf[i0] = fma(sc_buf[64u + i0], row_scale[(RBASE) + (i0 >> 3u)], sc_buf[i0]); \
                sc_buf[i1] = fma(sc_buf[64u + i1], row_scale[(RBASE) + (i1 >> 3u)], sc_buf[i1]); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                simdgroup_load((ACC), sc_buf, 8u); \
            } while (0)
            DS_M3_SCALE_ACC(acc00, t00, wm * 16u + 0u);
            DS_M3_SCALE_ACC(acc01, t01, wm * 16u + 0u);
            DS_M3_SCALE_ACC(acc02, t02, wm * 16u + 0u);
            DS_M3_SCALE_ACC(acc03, t03, wm * 16u + 0u);
            DS_M3_SCALE_ACC(acc10, t10, wm * 16u + 8u);
            DS_M3_SCALE_ACC(acc11, t11, wm * 16u + 8u);
            DS_M3_SCALE_ACC(acc12, t12, wm * 16u + 8u);
            DS_M3_SCALE_ACC(acc13, t13, wm * 16u + 8u);
            #undef DS_M3_SCALE_ACC
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Epilogue: alias Ws[64][34] (4,352 B >= 4,096 B) as stage[4][256] floats (1024 B/SG) */
    threadgroup float *stage = reinterpret_cast<threadgroup float *>(&Ws[0][0]);
    threadgroup float *sg_st = stage + uint(sg) * 256u;

    const bool use_f32_scale = (p.codec >= 2u && p.codec <= 6u);
    const device float *sc32_e = scales_f32 + ulong(expert) * ulong(p.N);
    const device half *sc16_e = scales_f16 + ulong(expert) * ulong(p.N);
    const device int *oc_e = ocol + ulong(expert) * ulong(p.outliers);

    #pragma clang loop unroll(full)
    for (uint nh = 0u; nh < 2u; ++nh) {
        if (nh == 0u) {
            simdgroup_store(acc00, sg_st + 0u * 16u + 0u, 16u);
            simdgroup_store(acc01, sg_st + 0u * 16u + 8u, 16u);
            simdgroup_store(acc10, sg_st + 8u * 16u + 0u, 16u);
            simdgroup_store(acc11, sg_st + 8u * 16u + 8u, 16u);
        } else {
            simdgroup_store(acc02, sg_st + 0u * 16u + 0u, 16u);
            simdgroup_store(acc03, sg_st + 0u * 16u + 8u, 16u);
            simdgroup_store(acc12, sg_st + 8u * 16u + 0u, 16u);
            simdgroup_store(acc13, sg_st + 8u * 16u + 8u, 16u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = uint(lane); idx < 256u; idx += 32u) {
            uint lr = idx >> 4u;
            uint lc = idx & 15u;
            uint r_abs = uint(y_row) + wm * 16u + lr;
            uint c_abs = y_col + wn * 32u + nh * 16u + lc;
            if (int(wm * 16u + lr) < int(tgp_bm) && c_abs < p.N) {
                float sc = use_f32_scale ? sc32_e[c_abs] : float(sc16_e[c_abs]);
                float val = sg_st[idx] * sc;
                if (p.has_outliers != 0u && p.outliers > 0u) {
                    uint src_r = (p.use_in_perm != 0u)
                        ? (uint(in_perm[r_abs]) / max(p.in_div, 1u))
                        : r_abs;
                    const device half *wo = wout + (ulong(expert) * ulong(p.N) + c_abs) * ulong(p.outliers);
                    for (uint o = 0u; o < p.outliers; ++o) {
                        int col = oc_e[o];
                        if (col >= 0 && uint(col) < p.K) {
                            val = fma(x_orig[ulong(src_r) * p.K + uint(col)], float(wo[o]), val);
                        }
                    }
                }
                out[ulong(r_abs) * ulong(p.N) + c_abs] = val;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Helper: fast 32-bit 16-col dot against register float4 (x0..x3) for JANGT b2..b6, JANGH jh2/jh4, or CB2 */
inline float ds41_dot16_jang_reg(
    const device uint *wr, uint first_col, uint words, uint codec, uint mult,
    half2 inv_std_h, half2 neg_mu_isd_h, float4 cb,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    if (codec == 3u) {
        /* jt1.5 (bits_x2 = 3): 24 bits/window */
        uint bit0 = (first_col >> 1u) * 3u;
        uint widx = bit0 >> 5u, rem = bit0 & 31u;
        uint w0 = wr[widx];
        uint w1 = (rem != 0u && widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << (32u - rem)));
        #define DS_J3(SH, A, B) do { \
            half2 wn = ds41_jangt_norm_code(metal::extract_bits(u0, (SH), 12u), mult, inv_std_h, neg_mu_isd_h); \
            acc = fma((A), float(wn.x), fma((B), float(wn.y), acc)); \
        } while (0)
        float acc = 0.0f;
        DS_J3(0u,  x0.x, x0.y); DS_J3(2u,  x0.z, x0.w);
        DS_J3(6u,  x1.x, x1.y); DS_J3(8u,  x1.z, x1.w);
        DS_J3(12u, x2.x, x2.y); DS_J3(14u, x2.z, x2.w);
        DS_J3(18u, x3.x, x3.y); DS_J3(20u, x3.z, x3.w);
        #undef DS_J3
        return acc;
    }
    if (codec == 4u) {
        /* jt2 (bits_x2 = 4): 32 bits/window (exact word aligned!) */
        uint widx = first_col >> 4u;
        uint w0 = wr[widx];
        uint w1 = (widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u1 = (w0 >> 24u) | (w1 << 8u);
        #define DS_J4(U, SH, A, B) do { \
            half2 wn = ds41_jangt_norm_code(metal::extract_bits((U), (SH), 12u), mult, inv_std_h, neg_mu_isd_h); \
            acc = fma((A), float(wn.x), fma((B), float(wn.y), acc)); \
        } while (0)
        float acc = 0.0f;
        DS_J4(w0, 0u,  x0.x, x0.y); DS_J4(w0, 4u,  x0.z, x0.w);
        DS_J4(w0, 8u,  x1.x, x1.y); DS_J4(w0, 12u, x1.z, x1.w);
        DS_J4(w0, 16u, x2.x, x2.y); DS_J4(w0, 20u, x2.z, x2.w);
        DS_J4(u1, 0u,  x3.x, x3.y); DS_J4(u1, 4u,  x3.z, x3.w);
        #undef DS_J4
        return acc;
    }
    if (codec == 2u) {
        /* jt1 (bits_x2 = 2): 16 bits/window */
        uint widx = first_col >> 5u;
        uint win = (first_col >> 4u) & 1u;
        uint w0 = wr[widx];
        uint w1 = (win != 0u && widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
        #define DS_J2(SH, A, B) do { \
            half2 wn = ds41_jangt_norm_code(metal::extract_bits(u0, (SH), 12u), mult, inv_std_h, neg_mu_isd_h); \
            acc = fma((A), float(wn.x), fma((B), float(wn.y), acc)); \
        } while (0)
        float acc = 0.0f;
        DS_J2(0u,  x0.x, x0.y); DS_J2(2u,  x0.z, x0.w);
        DS_J2(4u,  x1.x, x1.y); DS_J2(6u,  x1.z, x1.w);
        DS_J2(8u,  x2.x, x2.y); DS_J2(10u, x2.z, x2.w);
        DS_J2(12u, x3.x, x3.y); DS_J2(14u, x3.z, x3.w);
        #undef DS_J2
        return acc;
    }
    if (codec == 5u || codec == 6u) {
        uint bit0 = (first_col >> 1u) * codec;
        uint word0 = bit0 >> 5u, sh0 = bit0 & 31u;
        uint w0 = wr[word0];
        uint w1 = (word0 + 1u < words) ? wr[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? wr[word0 + 2u] : 0u;
        uint lsh = (32u - sh0) & 31u;
        uint v0 = (sh0 == 0u) ? w0 : ((w0 >> sh0) | (w1 << lsh));
        uint v1 = (sh0 == 0u) ? w1 : ((w1 >> sh0) | (w2 << lsh));
        uint u1 = (v0 >> 24u) | (v1 << 8u);
        float acc = 0.0f;
        #define DS_J56(U, SH, A, B) do { \
            half2 wn = ds41_jangt_norm_code(metal::extract_bits((U), (SH), 12u), mult, inv_std_h, neg_mu_isd_h); \
            acc = fma((A), float(wn.x), fma((B), float(wn.y), acc)); \
        } while (0)
        if (codec == 5u) {
            DS_J56(v0, 0u,  x0.x, x0.y); DS_J56(v0, 4u,  x0.z, x0.w);
            DS_J56(v0, 10u, x1.x, x1.y); DS_J56(v0, 14u, x1.z, x1.w);
            DS_J56(v0, 20u, x2.x, x2.y); DS_J56(u1, 0u,  x2.z, x2.w);
            DS_J56(u1, 6u,  x3.x, x3.y); DS_J56(u1, 10u, x3.z, x3.w);
        } else {
            DS_J56(v0, 0u,  x0.x, x0.y); DS_J56(v0, 6u,  x0.z, x0.w);
            DS_J56(v0, 12u, x1.x, x1.y); DS_J56(v0, 18u, x1.z, x1.w);
            DS_J56(u1, 0u,  x2.x, x2.y); DS_J56(u1, 6u,  x2.z, x2.w);
            DS_J56(u1, 12u, x3.x, x3.y); DS_J56(u1, 18u, x3.z, x3.w);
        }
        #undef DS_J56
        return acc;
    }
    if (codec == 12u) {
        uint w = wr[first_col >> 4u];
        float acc = 0.0f;
        acc = fma(x0.x, ds41_jangh2_level(w >> 0u),  fma(x0.y, ds41_jangh2_level(w >> 2u),  fma(x0.z, ds41_jangh2_level(w >> 4u),  fma(x0.w, ds41_jangh2_level(w >> 6u),  acc))));
        acc = fma(x1.x, ds41_jangh2_level(w >> 8u),  fma(x1.y, ds41_jangh2_level(w >> 10u), fma(x1.z, ds41_jangh2_level(w >> 12u), fma(x1.w, ds41_jangh2_level(w >> 14u), acc))));
        acc = fma(x2.x, ds41_jangh2_level(w >> 16u), fma(x2.y, ds41_jangh2_level(w >> 18u), fma(x2.z, ds41_jangh2_level(w >> 20u), fma(x2.w, ds41_jangh2_level(w >> 22u), acc))));
        acc = fma(x3.x, ds41_jangh2_level(w >> 24u), fma(x3.y, ds41_jangh2_level(w >> 26u), fma(x3.z, ds41_jangh2_level(w >> 28u), fma(x3.w, ds41_jangh2_level(w >> 30u), acc))));
        return acc;
    }
    if (codec == 14u) {
        uint2 w01 = *(const device uint2 *)(wr + (first_col >> 3u));
        float acc = 0.0f;
        acc = fma(x0.x, ds41_jangh4_level(w01.x >> 0u),  fma(x0.y, ds41_jangh4_level(w01.x >> 4u),  fma(x0.z, ds41_jangh4_level(w01.x >> 8u),  fma(x0.w, ds41_jangh4_level(w01.x >> 12u), acc))));
        acc = fma(x1.x, ds41_jangh4_level(w01.x >> 16u), fma(x1.y, ds41_jangh4_level(w01.x >> 20u), fma(x1.z, ds41_jangh4_level(w01.x >> 24u), fma(x1.w, ds41_jangh4_level(w01.x >> 28u), acc))));
        acc = fma(x2.x, ds41_jangh4_level(w01.y >> 0u),  fma(x2.y, ds41_jangh4_level(w01.y >> 4u),  fma(x2.z, ds41_jangh4_level(w01.y >> 8u),  fma(x2.w, ds41_jangh4_level(w01.y >> 12u), acc))));
        acc = fma(x3.x, ds41_jangh4_level(w01.y >> 16u), fma(x3.y, ds41_jangh4_level(w01.y >> 20u), fma(x3.z, ds41_jangh4_level(w01.y >> 24u), fma(x3.w, ds41_jangh4_level(w01.y >> 28u), acc))));
        return acc;
    }
    uint w = wr[first_col >> 4u];
    #define DS_CB2R(Q) (((Q) & 2u) ? (((Q) & 1u) ? cb.w : cb.z) : (((Q) & 1u) ? cb.y : cb.x))
    float acc = 0.0f;
    acc = fma(x0.x, DS_CB2R(w >> 0u),  fma(x0.y, DS_CB2R(w >> 2u),  fma(x0.z, DS_CB2R(w >> 4u),  fma(x0.w, DS_CB2R(w >> 6u),  acc))));
    acc = fma(x1.x, DS_CB2R(w >> 8u),  fma(x1.y, DS_CB2R(w >> 10u), fma(x1.z, DS_CB2R(w >> 12u), fma(x1.w, DS_CB2R(w >> 14u), acc))));
    acc = fma(x2.x, DS_CB2R(w >> 16u), fma(x2.y, DS_CB2R(w >> 18u), fma(x2.z, DS_CB2R(w >> 20u), fma(x2.w, DS_CB2R(w >> 22u), acc))));
    acc = fma(x3.x, DS_CB2R(w >> 24u), fma(x3.y, DS_CB2R(w >> 26u), fma(x3.z, DS_CB2R(w >> 28u), fma(x3.w, DS_CB2R(w >> 30u), acc))));
    #undef DS_CB2R
    return acc;
}

struct Ds41JangDecP {
    uint M; uint N; uint K; uint words;
    uint experts; uint topk; uint codec; uint mult;
    uint outliers; uint has_cs; uint has_outliers; uint use_h32;
    float mean0; float mean1; float inv_std0; float inv_std1;
    float swiglu_limit; uint pad0; uint pad1; uint pad2;
};

/* 1c. Launch 1 Fused M=1 JANGHT/jangtq2 Gate+Up+ClampedSwiGLU(10.0) Decode Megakernel
 *     16 output rows/TG (4 rows/SG): H128/H32 rotation computed ONCE per 512 cols and reused
 *     across 32 dot products (4 Gate + 4 Up rows per SG from registers!), TG = 2,240 B (GOLD!).
 *     Grid: [ceil_div(N, 16), topk, 1], Group: [128, 1, 1]. */
kernel void be_ds41_jangtq2_moe_pair_swiglu_m1(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint *w_gate [[buffer(4)]],
    const device float *sc_gate_f32 [[buffer(5)]],
    const device half *sc_gate_f16 [[buffer(6)]],
    const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]],
    const device float *sc_up_f32 [[buffer(9)]],
    const device half *sc_up_f16 [[buffer(10)]],
    const device half *wo_up [[buffer(11)]],
    const device float *cb_gate [[buffer(12)]],
    const device float *cb_up [[buffer(13)]],
    const device int *route_ids [[buffer(14)]],
    device float *inter_out [[buffer(15)]],
    constant Ds41JangDecP &p [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + uint(sg) * 4u;
    uint slot = tgid.y;
    if (slot >= p.topk) return;
    int e_id = route_ids[slot];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            for (uint r = 0u; r < 4u; ++r)
                if (n0 + r < p.N) inter_out[ulong(slot) * p.N + n0 + r] = NAN;
        }
        return;
    }
    uint expert = uint(e_id);

    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);
    if (p.has_outliers != 0u && tid < n_out) {
        tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong exp_base = ulong(expert) * ulong(p.N);
    const ulong ri0 = exp_base + min(n0 + 0u, p.N - 1u);
    const ulong ri1 = exp_base + min(n0 + 1u, p.N - 1u);
    const ulong ri2 = exp_base + min(n0 + 2u, p.N - 1u);
    const ulong ri3 = exp_base + min(n0 + 3u, p.N - 1u);
    const device uint *wg0 = w_gate + ri0 * ulong(p.words), *wu0 = w_up + ri0 * ulong(p.words);
    const device uint *wg1 = w_gate + ri1 * ulong(p.words), *wu1 = w_up + ri1 * ulong(p.words);
    const device uint *wg2 = w_gate + ri2 * ulong(p.words), *wu2 = w_up + ri2 * ulong(p.words);
    const device uint *wg3 = w_gate + ri3 * ulong(p.words), *wu3 = w_up + ri3 * ulong(p.words);
    const device float *cs_e = cs + ulong(expert) * p.K;
    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbg = (p.codec == 16u) ? *(const device float4 *)(cb_gate) : float4(0.0f);
    const float4 cbu = (p.codec == 16u) ? *(const device float4 *)(cb_up)   : float4(0.0f);

    float4 ag(0.0f), au(0.0f);

    for (uint block = 0u; block < p.K; block += 512u) {
        uint sg_base = block + uint(sg) * 128u;
        if (sg_base < p.K) {
            if (p.use_h32 != 0u) {
                #pragma clang loop unroll(full)
                for (uint sb = 0u; sb < 4u; ++sb) {
                    uint col = sg_base + sb * 32u + uint(lane);
                    xrot_blk[uint(sg) * 4u + sb][lane] =
                        (col < p.K) ? ds41_fwht32_fp32(x[col], lane) : 0.0f;
                }
            } else {
                uint col4 = sg_base + uint(lane) * 4u;
                float4 sv = *(const device float4 *)(su + col4);
                if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                float4 vv = *(const device float4 *)(x + col4) * sv;
                float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                if (p.has_outliers != 0u) {
                    uint b_id = sg_base >> 7u;
                    for (uint o = 0u; o < n_out; ++o) {
                        int c = tg_oc[o];
                        if (c >= 0 && (uint(c) >> 7u) == b_id) {
                            if (uint(c) == col4 + 0u) v0 = 0.0f;
                            if (uint(c) == col4 + 1u) v1 = 0.0f;
                            if (uint(c) == col4 + 2u) v2 = 0.0f;
                            if (uint(c) == col4 + 3u) v3 = 0.0f;
                        }
                    }
                }
                ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                uint xc = (uint(lane) & 7u) * 4u;
                xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint first = block + uint(lane) * 16u;
        if (n0 < p.N && first < p.K) {
            const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
            float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
            float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
            ag.x += ds41_dot16_jang_reg(wg0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
            au.x += ds41_dot16_jang_reg(wu0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            if (n0 + 1u < p.N) {
                ag.y += ds41_dot16_jang_reg(wg1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.y += ds41_dot16_jang_reg(wu1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
            if (n0 + 2u < p.N) {
                ag.z += ds41_dot16_jang_reg(wg2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.z += ds41_dot16_jang_reg(wu2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
            if (n0 + 3u < p.N) {
                ag.w += ds41_dot16_jang_reg(wg3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.w += ds41_dot16_jang_reg(wu3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n0 >= p.N) return;
    bool f32_sc = (p.codec >= 2u && p.codec <= 6u);
    #define DS_J_EMIT(R, AGV, AUV, RI) do { \
        if (n0 + (R) < p.N) { \
            float dg = simd_sum((AGV)); \
            float du = simd_sum((AUV)); \
            float eg = 0.0f, eu = 0.0f; \
            if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                if (c >= 0 && uint(c) < p.K) { \
                    float xv = x[uint(c)]; \
                    eg = xv * float(wo_gate[(RI) * ulong(p.outliers) + lane]); \
                    eu = xv * float(wo_up[(RI) * ulong(p.outliers) + lane]); \
                } \
            } \
            eg = simd_sum(eg); eu = simd_sum(eu); \
            if (lane == 0u) { \
                float sg_v = f32_sc ? sc_gate_f32[(RI)] : float(sc_gate_f16[(RI)]); \
                float su_v = f32_sc ? sc_up_f32[(RI)]   : float(sc_up_f16[(RI)]); \
                inter_out[ulong(slot) * p.N + n0 + (R)] = ds41_clamped_swiglu(fma(dg, sg_v, eg), fma(du, su_v, eu), p.swiglu_limit); \
            } \
        } \
    } while (0)
    DS_J_EMIT(0u, ag.x, au.x, ri0);
    DS_J_EMIT(1u, ag.y, au.y, ri1);
    DS_J_EMIT(2u, ag.z, au.z, ri2);
    DS_J_EMIT(3u, ag.w, au.w, ri3);
    #undef DS_J_EMIT
}

/* 1d. Launch 1 Fused M=2..8 JANGHT/jangtq2 Gate+Up+ClampedSwiGLU(10.0) Decode/Verify
 *     Grid: [ceil_div(N, 16), topk, 1], Group: [128, 1, 1], TG = 2,240 B (GOLD!). */
kernel void be_ds41_jangtq2_moe_pair_swiglu_m8(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint *w_gate [[buffer(4)]],
    const device float *sc_gate_f32 [[buffer(5)]],
    const device half *sc_gate_f16 [[buffer(6)]],
    const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]],
    const device float *sc_up_f32 [[buffer(9)]],
    const device half *sc_up_f16 [[buffer(10)]],
    const device half *wo_up [[buffer(11)]],
    const device float *cb_gate [[buffer(12)]],
    const device float *cb_up [[buffer(13)]],
    const device int *route_ids [[buffer(14)]],
    device float *inter_out [[buffer(15)]],
    constant Ds41JangDecP &p [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + uint(sg) * 4u;
    uint slot = tgid.y;
    uint M = min(p.M, 8u);
    if (slot >= p.topk || M == 0u) return;

    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbg = (p.codec == 16u) ? *(const device float4 *)(cb_gate) : float4(0.0f);
    const float4 cbu = (p.codec == 16u) ? *(const device float4 *)(cb_up)   : float4(0.0f);
    const bool f32_sc = (p.codec >= 2u && p.codec <= 6u);

    for (uint m = 0u; m < M; ++m) {
        int e_id = route_ids[m * p.topk + slot];
        if (e_id < 0 || uint(e_id) >= p.experts) {
            if (lane == 0u) {
                for (uint r = 0u; r < 4u; ++r)
                    if (n0 + r < p.N) inter_out[ulong(m * p.topk + slot) * p.N + n0 + r] = NAN;
            }
            continue;
        }
        uint expert = uint(e_id);
        uint tid = uint(sg) * 32u + uint(lane);
        uint n_out = min(p.outliers, 32u);
        if (p.has_outliers != 0u && tid < n_out) {
            tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float *xm = x + ulong(m) * p.K;
        const device float *cs_e = cs + ulong(expert) * p.K;
        const ulong exp_base = ulong(expert) * ulong(p.N);
        const ulong ri0 = exp_base + min(n0 + 0u, p.N - 1u);
        const ulong ri1 = exp_base + min(n0 + 1u, p.N - 1u);
        const ulong ri2 = exp_base + min(n0 + 2u, p.N - 1u);
        const ulong ri3 = exp_base + min(n0 + 3u, p.N - 1u);
        const device uint *wg0 = w_gate + ri0 * ulong(p.words), *wu0 = w_up + ri0 * ulong(p.words);
        const device uint *wg1 = w_gate + ri1 * ulong(p.words), *wu1 = w_up + ri1 * ulong(p.words);
        const device uint *wg2 = w_gate + ri2 * ulong(p.words), *wu2 = w_up + ri2 * ulong(p.words);
        const device uint *wg3 = w_gate + ri3 * ulong(p.words), *wu3 = w_up + ri3 * ulong(p.words);

        float4 ag(0.0f), au(0.0f);
        for (uint block = 0u; block < p.K; block += 512u) {
            uint sg_base = block + uint(sg) * 128u;
            if (sg_base < p.K) {
                if (p.use_h32 != 0u) {
                    #pragma clang loop unroll(full)
                    for (uint sb = 0u; sb < 4u; ++sb) {
                        uint col = sg_base + sb * 32u + uint(lane);
                        xrot_blk[uint(sg) * 4u + sb][lane] =
                            (col < p.K) ? ds41_fwht32_fp32(xm[col], lane) : 0.0f;
                    }
                } else {
                    uint col4 = sg_base + uint(lane) * 4u;
                    float4 sv = *(const device float4 *)(su + col4);
                    if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                    float4 vv = *(const device float4 *)(xm + col4) * sv;
                    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                    if (p.has_outliers != 0u) {
                        uint b_id = sg_base >> 7u;
                        for (uint o = 0u; o < n_out; ++o) {
                            int c = tg_oc[o];
                            if (c >= 0 && (uint(c) >> 7u) == b_id) {
                                if (uint(c) == col4 + 0u) v0 = 0.0f;
                                if (uint(c) == col4 + 1u) v1 = 0.0f;
                                if (uint(c) == col4 + 2u) v2 = 0.0f;
                                if (uint(c) == col4 + 3u) v3 = 0.0f;
                            }
                        }
                    }
                    ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                    uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                    uint xc = (uint(lane) & 7u) * 4u;
                    xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                    xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint first = block + uint(lane) * 16u;
            if (n0 < p.N && first < p.K) {
                const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
                float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
                float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
                ag.x += ds41_dot16_jang_reg(wg0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.x += ds41_dot16_jang_reg(wu0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
                if (n0 + 1u < p.N) {
                    ag.y += ds41_dot16_jang_reg(wg1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                    au.y += ds41_dot16_jang_reg(wu1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
                }
                if (n0 + 2u < p.N) {
                    ag.z += ds41_dot16_jang_reg(wg2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                    au.z += ds41_dot16_jang_reg(wu2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
                }
                if (n0 + 3u < p.N) {
                    ag.w += ds41_dot16_jang_reg(wg3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                    au.w += ds41_dot16_jang_reg(wu3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < p.N) {
            #define DS_J_EMIT8(R, AGV, AUV, RI) do { \
                if (n0 + (R) < p.N) { \
                    float dg = simd_sum((AGV)); \
                    float du = simd_sum((AUV)); \
                    float eg = 0.0f, eu = 0.0f; \
                    if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                        int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                        if (c >= 0 && uint(c) < p.K) { \
                            float xv = xm[uint(c)]; \
                            eg = xv * float(wo_gate[(RI) * ulong(p.outliers) + lane]); \
                            eu = xv * float(wo_up[(RI) * ulong(p.outliers) + lane]); \
                        } \
                    } \
                    eg = simd_sum(eg); eu = simd_sum(eu); \
                    if (lane == 0u) { \
                        float sg_v = f32_sc ? sc_gate_f32[(RI)] : float(sc_gate_f16[(RI)]); \
                        float su_v = f32_sc ? sc_up_f32[(RI)]   : float(sc_up_f16[(RI)]); \
                        inter_out[ulong(m * p.topk + slot) * p.N + n0 + (R)] = ds41_clamped_swiglu(fma(dg, sg_v, eg), fma(du, su_v, eu), p.swiglu_limit); \
                    } \
                } \
            } while (0)
            DS_J_EMIT8(0u, ag.x, au.x, ri0);
            DS_J_EMIT8(1u, ag.y, au.y, ri1);
            DS_J_EMIT8(2u, ag.z, au.z, ri2);
            DS_J_EMIT8(3u, ag.w, au.w, ri3);
            #undef DS_J_EMIT8
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 1e. Launch 2 Fused M=1 JANGHT/jangtq2 Down + Router-Weighted Combine (16 rows/TG, 0 atomics!)
 *     Grid: [ceil_div(H, 16), 1, 1], Group: [128, 1, 1], TG = 2,240 B (GOLD!). */
kernel void be_ds41_jangtq2_moe_down_combine_m1(
    const device float *inter [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint *w_down [[buffer(4)]],
    const device float *sc_f32 [[buffer(5)]],
    const device half *sc_f16 [[buffer(6)]],
    const device half *wo_down [[buffer(7)]],
    const device float *cb_down [[buffer(8)]],
    const device int *route_ids [[buffer(9)]],
    const device float *route_weights [[buffer(10)]],
    device float *out [[buffer(11)]],
    constant Ds41JangDecP &p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid * 16u + uint(sg) * 4u;
    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbd = (p.codec == 16u) ? *(const device float4 *)(cb_down) : float4(0.0f);
    const bool f32_sc = (p.codec >= 2u && p.codec <= 6u);
    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);

    float4 total(0.0f);
    for (uint slot = 0u; slot < p.topk; ++slot) {
        int e_id = route_ids[slot];
        if (e_id < 0 || uint(e_id) >= p.experts) { total = float4(NAN); continue; }
        uint expert = uint(e_id);
        float rw = route_weights[slot];
        if (p.has_outliers != 0u && tid < n_out) {
            tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float *xs = inter + ulong(slot) * p.K;
        const device float *cs_e = cs + ulong(expert) * p.K;
        const ulong exp_base = ulong(expert) * ulong(p.N);
        const ulong ri0 = exp_base + min(n0 + 0u, p.N - 1u);
        const ulong ri1 = exp_base + min(n0 + 1u, p.N - 1u);
        const ulong ri2 = exp_base + min(n0 + 2u, p.N - 1u);
        const ulong ri3 = exp_base + min(n0 + 3u, p.N - 1u);
        const device uint *wd0 = w_down + ri0 * ulong(p.words);
        const device uint *wd1 = w_down + ri1 * ulong(p.words);
        const device uint *wd2 = w_down + ri2 * ulong(p.words);
        const device uint *wd3 = w_down + ri3 * ulong(p.words);

        float4 acc(0.0f);
        for (uint block = 0u; block < p.K; block += 512u) {
            uint sg_base = block + uint(sg) * 128u;
            if (sg_base < p.K) {
                if (p.use_h32 != 0u) {
                    #pragma clang loop unroll(full)
                    for (uint sb = 0u; sb < 4u; ++sb) {
                        uint col = sg_base + sb * 32u + uint(lane);
                        xrot_blk[uint(sg) * 4u + sb][lane] =
                            (col < p.K) ? ds41_fwht32_fp32(xs[col], lane) : 0.0f;
                    }
                } else {
                    uint col4 = sg_base + uint(lane) * 4u;
                    float4 sv = *(const device float4 *)(su + col4);
                    if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                    float4 vv = *(const device float4 *)(xs + col4) * sv;
                    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                    if (p.has_outliers != 0u) {
                        uint b_id = sg_base >> 7u;
                        for (uint o = 0u; o < n_out; ++o) {
                            int c = tg_oc[o];
                            if (c >= 0 && (uint(c) >> 7u) == b_id) {
                                if (uint(c) == col4 + 0u) v0 = 0.0f;
                                if (uint(c) == col4 + 1u) v1 = 0.0f;
                                if (uint(c) == col4 + 2u) v2 = 0.0f;
                                if (uint(c) == col4 + 3u) v3 = 0.0f;
                            }
                        }
                    }
                    ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                    uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                    uint xc = (uint(lane) & 7u) * 4u;
                    xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                    xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint first = block + uint(lane) * 16u;
            if (n0 < p.N && first < p.K) {
                const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
                float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
                float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
                acc.x += ds41_dot16_jang_reg(wd0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 1u < p.N) acc.y += ds41_dot16_jang_reg(wd1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 2u < p.N) acc.z += ds41_dot16_jang_reg(wd2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 3u < p.N) acc.w += ds41_dot16_jang_reg(wd3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < p.N) {
            #define DS_J_DN(R, AV, RI, TOT) do { \
                if (n0 + (R) < p.N) { \
                    float dsum = simd_sum((AV)); \
                    float ex = 0.0f; \
                    if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                        int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                        if (c >= 0 && uint(c) < p.K) ex = xs[uint(c)] * float(wo_down[(RI) * ulong(p.outliers) + lane]); \
                    } \
                    ex = simd_sum(ex); \
                    if (lane == 0u) { \
                        float sc = f32_sc ? sc_f32[(RI)] : float(sc_f16[(RI)]); \
                        (TOT) = fma(rw, fma(dsum, sc, ex), (TOT)); \
                    } \
                } \
            } while (0)
            DS_J_DN(0u, acc.x, ri0, total.x);
            DS_J_DN(1u, acc.y, ri1, total.y);
            DS_J_DN(2u, acc.z, ri2, total.z);
            DS_J_DN(3u, acc.w, ri3, total.w);
            #undef DS_J_DN
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        if (n0 + 0u < p.N) out[n0 + 0u] = total.x;
        if (n0 + 1u < p.N) out[n0 + 1u] = total.y;
        if (n0 + 2u < p.N) out[n0 + 2u] = total.z;
        if (n0 + 3u < p.N) out[n0 + 3u] = total.w;
    }
}

/* 1f. Launch 2 Fused M=2..8 JANGHT/jangtq2 Down + Weighted Combine (16 rows/TG, 0 atomics!)
 *     Grid: [ceil_div(H, 16), M, 1], Group: [128, 1, 1], TG = 2,240 B (GOLD!). */
kernel void be_ds41_jangtq2_moe_down_combine_m8(
    const device float *inter [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint *w_down [[buffer(4)]],
    const device float *sc_f32 [[buffer(5)]],
    const device half *sc_f16 [[buffer(6)]],
    const device half *wo_down [[buffer(7)]],
    const device float *cb_down [[buffer(8)]],
    const device int *route_ids [[buffer(9)]],
    const device float *route_weights [[buffer(10)]],
    device float *out [[buffer(11)]],
    constant Ds41JangDecP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + uint(sg) * 4u;
    uint m = tgid.y;
    if (m >= p.M) return;
    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbd = (p.codec == 16u) ? *(const device float4 *)(cb_down) : float4(0.0f);
    const bool f32_sc = (p.codec >= 2u && p.codec <= 6u);
    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);

    float4 total(0.0f);
    for (uint slot = 0u; slot < p.topk; ++slot) {
        uint route = m * p.topk + slot;
        int e_id = route_ids[route];
        if (e_id < 0 || uint(e_id) >= p.experts) { total = float4(NAN); continue; }
        uint expert = uint(e_id);
        float rw = route_weights[route];
        if (p.has_outliers != 0u && tid < n_out) {
            tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float *xs = inter + ulong(route) * p.K;
        const device float *cs_e = cs + ulong(expert) * p.K;
        const ulong exp_base = ulong(expert) * ulong(p.N);
        const ulong ri0 = exp_base + min(n0 + 0u, p.N - 1u);
        const ulong ri1 = exp_base + min(n0 + 1u, p.N - 1u);
        const ulong ri2 = exp_base + min(n0 + 2u, p.N - 1u);
        const ulong ri3 = exp_base + min(n0 + 3u, p.N - 1u);
        const device uint *wd0 = w_down + ri0 * ulong(p.words);
        const device uint *wd1 = w_down + ri1 * ulong(p.words);
        const device uint *wd2 = w_down + ri2 * ulong(p.words);
        const device uint *wd3 = w_down + ri3 * ulong(p.words);

        float4 acc(0.0f);
        for (uint block = 0u; block < p.K; block += 512u) {
            uint sg_base = block + uint(sg) * 128u;
            if (sg_base < p.K) {
                if (p.use_h32 != 0u) {
                    #pragma clang loop unroll(full)
                    for (uint sb = 0u; sb < 4u; ++sb) {
                        uint col = sg_base + sb * 32u + uint(lane);
                        xrot_blk[uint(sg) * 4u + sb][lane] =
                            (col < p.K) ? ds41_fwht32_fp32(xs[col], lane) : 0.0f;
                    }
                } else {
                    uint col4 = sg_base + uint(lane) * 4u;
                    float4 sv = *(const device float4 *)(su + col4);
                    if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                    float4 vv = *(const device float4 *)(xs + col4) * sv;
                    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                    if (p.has_outliers != 0u) {
                        uint b_id = sg_base >> 7u;
                        for (uint o = 0u; o < n_out; ++o) {
                            int c = tg_oc[o];
                            if (c >= 0 && (uint(c) >> 7u) == b_id) {
                                if (uint(c) == col4 + 0u) v0 = 0.0f;
                                if (uint(c) == col4 + 1u) v1 = 0.0f;
                                if (uint(c) == col4 + 2u) v2 = 0.0f;
                                if (uint(c) == col4 + 3u) v3 = 0.0f;
                            }
                        }
                    }
                    ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                    uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                    uint xc = (uint(lane) & 7u) * 4u;
                    xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                    xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint first = block + uint(lane) * 16u;
            if (n0 < p.N && first < p.K) {
                const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
                float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
                float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
                acc.x += ds41_dot16_jang_reg(wd0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 1u < p.N) acc.y += ds41_dot16_jang_reg(wd1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 2u < p.N) acc.z += ds41_dot16_jang_reg(wd2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 3u < p.N) acc.w += ds41_dot16_jang_reg(wd3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < p.N) {
            #define DS_J_DN8(R, AV, RI, TOT) do { \
                if (n0 + (R) < p.N) { \
                    float dsum = simd_sum((AV)); \
                    float ex = 0.0f; \
                    if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                        int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                        if (c >= 0 && uint(c) < p.K) ex = xs[uint(c)] * float(wo_down[(RI) * ulong(p.outliers) + lane]); \
                    } \
                    ex = simd_sum(ex); \
                    if (lane == 0u) { \
                        float sc = f32_sc ? sc_f32[(RI)] : float(sc_f16[(RI)]); \
                        (TOT) = fma(rw, fma(dsum, sc, ex), (TOT)); \
                    } \
                } \
            } while (0)
            DS_J_DN8(0u, acc.x, ri0, total.x);
            DS_J_DN8(1u, acc.y, ri1, total.y);
            DS_J_DN8(2u, acc.z, ri2, total.z);
            DS_J_DN8(3u, acc.w, ri3, total.w);
            #undef DS_J_DN8
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        ulong base = ulong(m) * p.N;
        if (n0 + 0u < p.N) out[base + n0 + 0u] = total.x;
        if (n0 + 1u < p.N) out[base + n0 + 1u] = total.y;
        if (n0 + 2u < p.N) out[base + n0 + 2u] = total.z;
        if (n0 + 3u < p.N) out[base + n0 + 3u] = total.w;
    }
}

/* ============================================================================
 * 2. NVFP4 (gs=16, E4M3+FP32) & MXFP4 (gs=32, UE8M0) 384E MoE Metal 3.2 Kernels
 * ============================================================================ */

struct Ds41Fp4MoeP {
    uint M; uint N; uint K; uint experts;
    uint routes; uint topk; uint is_nvfp4; float swiglu_limit;
};

/* 2a. Metal 3.2 GOLD `simdgroup_half8x8` NVFP4/MXFP4 Grouped MoE Prefill
 *     BM=32, BN=64, BK=32, 4 SGs -> Ws[64][34] (4,352 B) + Xs[32][40] (2,560 B) = 6,912 B (GOLD, 0 BC!) */
kernel void be_m3_ds41_fp4_moe_h8x8(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_packed [[buffer(1)]],
    const device uint8_t *w_scales [[buffer(2)]],
    const device float *w_global_scale [[buffer(3)]],
    const device int *offsets [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Ds41Fp4MoeP &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int W_PAD = 34;
    constexpr int X_PAD = 40;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41TileInfo ti = ds41_schedule_row_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    alignas(16) threadgroup half Ws[BN][W_PAD]; /* 4,352 B (1-way 0 BC!) */
    alignas(16) threadgroup half Xs[BM][X_PAD]; /* 2,560 B (1-way 0 BC!) -> 6,912 B (GOLD!) */

    const uint tid = uint(sg) * 32u + uint(lane);
    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane); /* 32 distinct rows/SG -> 1-way! */
    const uint w_half = uint(sg) & 1u;                           /* 0..1 (16 cols each) */
    const uint x_row_local = tid >> 2u;                          /* 0..31 */
    const uint x_lane4 = tid & 3u;
    const uint w_words = p.K >> 3u;
    const uint s_cols = (p.is_nvfp4 != 0u) ? (p.K >> 4u) : (p.K >> 5u);
    const uint w_gn = y_col + w_row_local;
    const device uint *w_rp = w_packed + (ulong(expert) * p.N + min(w_gn, p.N - 1u)) * w_words;
    const device uint8_t *s_rp = w_scales + (ulong(expert) * p.N + min(w_gn, p.N - 1u)) * s_cols;
    const float g_sc = (p.is_nvfp4 != 0u) ? w_global_scale[expert] : 1.0f;

    const uint wm = uint(sg) >> 1u;
    const uint wn = uint(sg) & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint k_base = st * uint(BK);
        half2 h0(0.0h), h1(0.0h), h2(0.0h), h3(0.0h);
        if (int(x_row_local) < int(tgp_bm)) {
            const device bfloat *xp = x + ulong(y_row + int(x_row_local)) * ulong(p.K) + k_base + x_lane4 * 2u;
            h0 = half2(half(float(xp[0])),  half(float(xp[1])));
            h1 = half2(half(float(xp[8])),  half(float(xp[9])));
            h2 = half2(half(float(xp[16])), half(float(xp[17])));
            h3 = half2(half(float(xp[24])), half(float(xp[25])));
        }
        *(threadgroup half2 *)(&Xs[x_row_local][0u  + x_lane4 * 2u]) = h0;
        *(threadgroup half2 *)(&Xs[x_row_local][8u  + x_lane4 * 2u]) = h1;
        *(threadgroup half2 *)(&Xs[x_row_local][16u + x_lane4 * 2u]) = h2;
        *(threadgroup half2 *)(&Xs[x_row_local][24u + x_lane4 * 2u]) = h3;

        threadgroup half2 *wp_h2 = reinterpret_cast<threadgroup half2 *>(&Ws[w_row_local][w_half * 16u]);
        if (w_gn < p.N) {
            uint2 q01 = *(const device uint2 *)(w_rp + st * 4u + w_half * 2u);
            uint q0 = q01.x, q1 = q01.y;
            float sc = (p.is_nvfp4 != 0u)
                ? ds41_fp8_e4m3(s_rp[st * 2u + w_half])
                : ds41_ue8m0(s_rp[st]);
            half4 hsc = half4(half(sc));
            half4 d0 = ds41_e2m1x4_to_half4(q0) * hsc;
            half4 d1 = ds41_e2m1x4_to_half4(q0 >> 16u) * hsc;
            half4 d2 = ds41_e2m1x4_to_half4(q1) * hsc;
            half4 d3 = ds41_e2m1x4_to_half4(q1 >> 16u) * hsc;
            wp_h2[0] = d0.xy; wp_h2[1] = d0.zw;
            wp_h2[2] = d1.xy; wp_h2[3] = d1.zw;
            wp_h2[4] = d2.xy; wp_h2[5] = d2.zw;
            wp_h2[6] = d3.xy; wp_h2[7] = d3.zw;
        } else {
            #pragma clang loop unroll(full)
            for (uint z = 0u; z < 8u; ++z) wp_h2[z] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &Xs[wm * 16u + 0u][ks], X_PAD);
            simdgroup_load(a1, &Xs[wm * 16u + 8u][ks], X_PAD);
            simdgroup_load(b0, &Ws[wn * 32u + 0u][ks], W_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, &Ws[wn * 32u + 8u][ks], W_PAD, ulong2(0, 0), true);
            simdgroup_load(b2, &Ws[wn * 32u + 16u][ks], W_PAD, ulong2(0, 0), true);
            simdgroup_load(b3, &Ws[wn * 32u + 24u][ks], W_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *stage = reinterpret_cast<threadgroup float *>(&Ws[0][0]);
    threadgroup float *sg_st = stage + uint(sg) * 256u;
    #pragma clang loop unroll(full)
    for (uint nh = 0u; nh < 2u; ++nh) {
        if (nh == 0u) {
            simdgroup_store(acc00, sg_st + 0u * 16u + 0u, 16u);
            simdgroup_store(acc01, sg_st + 0u * 16u + 8u, 16u);
            simdgroup_store(acc10, sg_st + 8u * 16u + 0u, 16u);
            simdgroup_store(acc11, sg_st + 8u * 16u + 8u, 16u);
        } else {
            simdgroup_store(acc02, sg_st + 0u * 16u + 0u, 16u);
            simdgroup_store(acc03, sg_st + 0u * 16u + 8u, 16u);
            simdgroup_store(acc12, sg_st + 8u * 16u + 0u, 16u);
            simdgroup_store(acc13, sg_st + 8u * 16u + 8u, 16u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = uint(lane); idx < 256u; idx += 32u) {
            uint lr = idx >> 4u, lc = idx & 15u;
            uint r_abs = uint(y_row) + wm * 16u + lr;
            uint c_abs = y_col + wn * 32u + nh * 16u + lc;
            if (int(wm * 16u + lr) < int(tgp_bm) && c_abs < p.N) {
                out[ulong(r_abs) * ulong(p.N) + c_abs] = sg_st[idx] * g_sc;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Helper: 32-nibble FP4 dot against 8x float4 registers (0 TG SRAM, 0 barriers, 0 BC!) */
inline float ds41_fp4_dot32_reg(
    uint4 q, uint8_t s0_b, uint8_t s1_b, bool is_nvfp4,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float4 x4, float4 x5, float4 x6, float4 x7)
{
    float sc0 = is_nvfp4 ? ds41_fp8_e4m3(s0_b) : ds41_ue8m0(s0_b);
    float sc1 = is_nvfp4 ? ds41_fp8_e4m3(s1_b) : sc0;
    float d0 = 0.0f, d1 = 0.0f;
    #define DS_FP4_R(WORD, XA, XB, ACC) do { \
        float4 wlo = float4(ds41_e2m1x4_to_half4((WORD))); \
        float4 whi = float4(ds41_e2m1x4_to_half4((WORD) >> 16u)); \
        (ACC) = fma((XA).x, wlo.x, fma((XA).y, wlo.y, fma((XA).z, wlo.z, fma((XA).w, wlo.w, (ACC))))); \
        (ACC) = fma((XB).x, whi.x, fma((XB).y, whi.y, fma((XB).z, whi.z, fma((XB).w, whi.w, (ACC))))); \
    } while (0)
    DS_FP4_R(q.x, x0, x1, d0);
    DS_FP4_R(q.y, x2, x3, d0);
    DS_FP4_R(q.z, x4, x5, d1);
    DS_FP4_R(q.w, x6, x7, d1);
    #undef DS_FP4_R
    return fma(d0, sc0, d1 * sc1);
}

/* 2b. Fused M=1 NVFP4/MXFP4 Gate+Up+ClampedSwiGLU(10.0) Decode Megakernel (0 B TG, 0 barriers, >=85% HBM BW!)
 *     2 rows/SG (8 rows/TG): x (<=20 KiB, L1-resident!) loaded once into float4 regs & reused across 4 dots!
 *     Grid: [ceil_div(N, 8), topk, 1], Group: [128, 1, 1], TG = 0 B (GOLD!). */
kernel void be_ds41_fp4_moe_pair_swiglu_m1(
    const device float *x [[buffer(0)]],
    const device uint *w_gate [[buffer(1)]],
    const device uint8_t *s_gate [[buffer(2)]],
    const device float *gs_gate [[buffer(3)]],
    const device uint *w_up [[buffer(4)]],
    const device uint8_t *s_up [[buffer(5)]],
    const device float *gs_up [[buffer(6)]],
    const device int *route_ids [[buffer(7)]],
    device float *inter_out [[buffer(8)]],
    constant Ds41Fp4MoeP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + uint(sg) * 2u;
    uint slot = tgid.y;
    if (slot >= p.topk || n0 >= p.N) return;
    int e_id = route_ids[slot];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            inter_out[ulong(slot) * p.N + n0] = NAN;
            if (n0 + 1u < p.N) inter_out[ulong(slot) * p.N + n0 + 1u] = NAN;
        }
        return;
    }
    uint expert = uint(e_id);
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;
    const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
    const ulong ri1 = ulong(expert) * ulong(p.N) + min(n0 + 1u, p.N - 1u);
    const device uint4 *wg0 = (const device uint4 *)(w_gate + ri0 * (p.K >> 3u));
    const device uint4 *wg1 = (const device uint4 *)(w_gate + ri1 * (p.K >> 3u));
    const device uint4 *wu0 = (const device uint4 *)(w_up + ri0 * (p.K >> 3u));
    const device uint4 *wu1 = (const device uint4 *)(w_up + ri1 * (p.K >> 3u));
    const device uint8_t *sg0 = s_gate + ri0 * s_cols, *sg1 = s_gate + ri1 * s_cols;
    const device uint8_t *su0 = s_up + ri0 * s_cols,   *su1 = s_up + ri1 * s_cols;
    const device float4 *x4 = (const device float4 *)x;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
        const device float4 *xp = x4 + blk32 * 8u;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
        uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
        ag0 += ds41_fp4_dot32_reg(wg0[blk32], sg0[s_i0], sg0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        au0 += ds41_fp4_dot32_reg(wu0[blk32], su0[s_i0], su0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        if (has_r1) {
            ag1 += ds41_fp4_dot32_reg(wg1[blk32], sg1[s_i0], sg1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            au1 += ds41_fp4_dot32_reg(wu1[blk32], su1[s_i0], su1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
    }

    float gsc = is_nv ? gs_gate[expert] : 1.0f;
    float usc = is_nv ? gs_up[expert] : 1.0f;
    float dg0 = simd_sum(ag0) * gsc, du0 = simd_sum(au0) * usc;
    float dg1 = simd_sum(ag1) * gsc, du1 = simd_sum(au1) * usc;
    if (lane == 0u) {
        inter_out[ulong(slot) * p.N + n0] = ds41_clamped_swiglu(dg0, du0, p.swiglu_limit);
        if (has_r1) inter_out[ulong(slot) * p.N + n0 + 1u] = ds41_clamped_swiglu(dg1, du1, p.swiglu_limit);
    }
}

/* 2c. Fused M=2..8 NVFP4/MXFP4 Gate+Up+ClampedSwiGLU(10.0) Decode/Verify (0 B TG, 0 barriers!)
 *     Grid: [ceil_div(N, 8), topk, M], Group: [128, 1, 1], TG = 0 B (GOLD!). */
kernel void be_ds41_fp4_moe_pair_swiglu_m8(
    const device float *x [[buffer(0)]],
    const device uint *w_gate [[buffer(1)]],
    const device uint8_t *s_gate [[buffer(2)]],
    const device float *gs_gate [[buffer(3)]],
    const device uint *w_up [[buffer(4)]],
    const device uint8_t *s_up [[buffer(5)]],
    const device float *gs_up [[buffer(6)]],
    const device int *route_ids [[buffer(7)]],
    device float *inter_out [[buffer(8)]],
    constant Ds41Fp4MoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + uint(sg) * 2u;
    uint slot = tgid.y;
    uint m = tgid.z;
    if (slot >= p.topk || m >= p.M || n0 >= p.N) return;
    uint route = m * p.topk + slot;
    int e_id = route_ids[route];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            inter_out[ulong(route) * p.N + n0] = NAN;
            if (n0 + 1u < p.N) inter_out[ulong(route) * p.N + n0 + 1u] = NAN;
        }
        return;
    }
    uint expert = uint(e_id);
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;
    const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
    const ulong ri1 = ulong(expert) * ulong(p.N) + min(n0 + 1u, p.N - 1u);
    const device uint4 *wg0 = (const device uint4 *)(w_gate + ri0 * (p.K >> 3u));
    const device uint4 *wg1 = (const device uint4 *)(w_gate + ri1 * (p.K >> 3u));
    const device uint4 *wu0 = (const device uint4 *)(w_up + ri0 * (p.K >> 3u));
    const device uint4 *wu1 = (const device uint4 *)(w_up + ri1 * (p.K >> 3u));
    const device uint8_t *sg0 = s_gate + ri0 * s_cols, *sg1 = s_gate + ri1 * s_cols;
    const device uint8_t *su0 = s_up + ri0 * s_cols,   *su1 = s_up + ri1 * s_cols;
    const device float4 *x4 = (const device float4 *)(x + ulong(m) * p.K);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
        const device float4 *xp = x4 + blk32 * 8u;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
        uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
        ag0 += ds41_fp4_dot32_reg(wg0[blk32], sg0[s_i0], sg0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        au0 += ds41_fp4_dot32_reg(wu0[blk32], su0[s_i0], su0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        if (has_r1) {
            ag1 += ds41_fp4_dot32_reg(wg1[blk32], sg1[s_i0], sg1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            au1 += ds41_fp4_dot32_reg(wu1[blk32], su1[s_i0], su1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
    }

    float gsc = is_nv ? gs_gate[expert] : 1.0f;
    float usc = is_nv ? gs_up[expert] : 1.0f;
    float dg0 = simd_sum(ag0) * gsc, du0 = simd_sum(au0) * usc;
    float dg1 = simd_sum(ag1) * gsc, du1 = simd_sum(au1) * usc;
    if (lane == 0u) {
        inter_out[ulong(route) * p.N + n0] = ds41_clamped_swiglu(dg0, du0, p.swiglu_limit);
        if (has_r1) inter_out[ulong(route) * p.N + n0 + 1u] = ds41_clamped_swiglu(dg1, du1, p.swiglu_limit);
    }
}

/* 2d. Fused M=1 NVFP4/MXFP4 Down + Router-Weighted Combine (0 B TG, 0 barriers, 0 atomics!)
 *     2 rows/SG (8 rows/TG): Grid: [ceil_div(H, 8), 1, 1], Group: [128, 1, 1], TG = 0 B (GOLD!). */
kernel void be_ds41_fp4_moe_down_combine_m1(
    const device float *inter [[buffer(0)]],
    const device uint *w_down [[buffer(1)]],
    const device uint8_t *s_down [[buffer(2)]],
    const device float *gs_down [[buffer(3)]],
    const device int *route_ids [[buffer(4)]],
    const device float *route_weights [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Ds41Fp4MoeP &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid * 8u + uint(sg) * 2u;
    if (n0 >= p.N) return;
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;

    float total0 = 0.0f, total1 = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        int e_id = route_ids[slot];
        if (e_id < 0 || uint(e_id) >= p.experts) { total0 = NAN; total1 = NAN; continue; }
        uint expert = uint(e_id);
        float rw = route_weights[slot];
        const device float4 *x4 = (const device float4 *)(inter + ulong(slot) * p.K);
        const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
        const ulong ri1 = ulong(expert) * ulong(p.N) + min(n0 + 1u, p.N - 1u);
        const device uint4 *wd0 = (const device uint4 *)(w_down + ri0 * (p.K >> 3u));
        const device uint4 *wd1 = (const device uint4 *)(w_down + ri1 * (p.K >> 3u));
        const device uint8_t *sd0 = s_down + ri0 * s_cols, *sd1 = s_down + ri1 * s_cols;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
            const device float4 *xp = x4 + blk32 * 8u;
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
            uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
            acc0 += ds41_fp4_dot32_reg(wd0[blk32], sd0[s_i0], sd0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            if (has_r1) acc1 += ds41_fp4_dot32_reg(wd1[blk32], sd1[s_i0], sd1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        float dsc = is_nv ? gs_down[expert] : 1.0f;
        float d0 = simd_sum(acc0) * dsc;
        float d1 = simd_sum(acc1) * dsc;
        if (lane == 0u) {
            total0 = fma(rw, d0, total0);
            total1 = fma(rw, d1, total1);
        }
    }
    if (lane == 0u) {
        out[n0] = total0;
        if (has_r1) out[n0 + 1u] = total1;
    }
}

/* 2e. Fused M=2..8 NVFP4/MXFP4 Down + Weighted Combine (0 B TG, 0 barriers, 0 atomics!)
 *     Grid: [ceil_div(H, 8), M, 1], Group: [128, 1, 1], TG = 0 B (GOLD!). */
kernel void be_ds41_fp4_moe_down_combine_m8(
    const device float *inter [[buffer(0)]],
    const device uint *w_down [[buffer(1)]],
    const device uint8_t *s_down [[buffer(2)]],
    const device float *gs_down [[buffer(3)]],
    const device int *route_ids [[buffer(4)]],
    const device float *route_weights [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Ds41Fp4MoeP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + uint(sg) * 2u;
    uint m = tgid.y;
    if (m >= p.M || n0 >= p.N) return;
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;

    float total0 = 0.0f, total1 = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        uint route = m * p.topk + slot;
        int e_id = route_ids[route];
        if (e_id < 0 || uint(e_id) >= p.experts) { total0 = NAN; total1 = NAN; continue; }
        uint expert = uint(e_id);
        float rw = route_weights[route];
        const device float4 *x4 = (const device float4 *)(inter + ulong(route) * p.K);
        const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
        const ulong ri1 = ulong(expert) * ulong(p.N) + min(n0 + 1u, p.N - 1u);
        const device uint4 *wd0 = (const device uint4 *)(w_down + ri0 * (p.K >> 3u));
        const device uint4 *wd1 = (const device uint4 *)(w_down + ri1 * (p.K >> 3u));
        const device uint8_t *sd0 = s_down + ri0 * s_cols, *sd1 = s_down + ri1 * s_cols;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
            const device float4 *xp = x4 + blk32 * 8u;
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
            uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
            acc0 += ds41_fp4_dot32_reg(wd0[blk32], sd0[s_i0], sd0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            if (has_r1) acc1 += ds41_fp4_dot32_reg(wd1[blk32], sd1[s_i0], sd1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        float dsc = is_nv ? gs_down[expert] : 1.0f;
        float d0 = simd_sum(acc0) * dsc;
        float d1 = simd_sum(acc1) * dsc;
        if (lane == 0u) {
            total0 = fma(rw, d0, total0);
            total1 = fma(rw, d1, total1);
        }
    }
    if (lane == 0u) {
        ulong base = ulong(m) * p.N;
        out[base + n0] = total0;
        if (has_r1) out[base + n0 + 1u] = total1;
    }
}

/* ============================================================================
 * 3. DS4.1 Architecture Megakernels (Router, 2-Launch Sinkhorn-20 mHC,
 *    Ratio-2 KV Compress, DSA Sparse Indexer/TopK, d512 Attention, Engram, DSpark)
 * ============================================================================ */

/* 3a. Exact SqrtSoftplus + noaux_tc Top-6 Router in 1 Threadgroup (TG = 4,360 B, GOLD!) */
struct Ds41RouterP {
    uint rows; uint experts; uint topk; uint norm_topk; float scale;
};

kernel void be_ds41_router_sqrtsoftplus_noaux_tc(
    const device float *logits [[buffer(0)]],
    const device float *bias [[buffer(1)]],
    device int *ids [[buffer(2)]],
    device float *weights [[buffer(3)]],
    constant Ds41RouterP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float values[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup float scores[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup float maxima[8];
    threadgroup uint indices[8];
    threadgroup float selected[16];
    threadgroup int chosen[16];
    threadgroup uint choice_tg;
    threadgroup atomic_uint bad_tg;

    if (tid == 0u) atomic_store_explicit(&bad_tg, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = uint(tid); e < p.experts; e += 256u) {
        float x = logits[ulong(row) * p.experts + e];
        float b = bias[e];
        if (!isfinite(x) || !isfinite(b)) {
            atomic_store_explicit(&bad_tg, 1u, memory_order_relaxed);
        }
        float v = ds41_sqrtsoftplus(x);
        values[e >> 5u][e & 31u] = v;
        scores[e >> 5u][e & 31u] = v + b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.topk; ++k) {
        float best = -INFINITY;
        uint which = 0xffffffffu;
        for (uint e = uint(tid); e < p.experts; e += 256u) {
            float s = scores[e >> 5u][e & 31u];
            if (s > best || (s == best && e < which)) {
                best = s;
                which = e;
            }
        }
        float m = simd_max(best);
        uint id = simd_min((best == m) ? which : 0xffffffffu);
        if (lane == 0u) {
            maxima[sg] = m;
            indices[sg] = id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float b = (lane < 8u) ? maxima[lane] : -INFINITY;
            uint i = (lane < 8u) ? indices[lane] : 0xffffffffu;
            float gm = simd_max(b);
            uint gid = simd_min((b == gm) ? i : 0xffffffffu);
            if (lane == 0u) {
                choice_tg = gid;
                chosen[k] = (gid < p.experts) ? int(gid) : -1;
                selected[k] = (gid < p.experts) ? values[gid >> 5u][gid & 31u] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && choice_tg < p.experts) scores[choice_tg >> 5u][choice_tg & 31u] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float den = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) den += selected[k];
        bool ok = (atomic_load_explicit(&bad_tg, memory_order_relaxed) == 0u);
        float dscale = (p.norm_topk != 0u && p.topk > 1u) ? (den + 1e-20f) : 1.0f;
        for (uint k = 0u; k < p.topk; ++k) {
            ids[ulong(row) * p.topk + k] = ok ? chosen[k] : -1;
            weights[ulong(row) * p.topk + k] = ok ? ((selected[k] / dscale) * p.scale) : NAN;
        }
    }
}

/* 3b. 2-Launch Ping-Pong Sinkhorn-20 4-Stream mHC (0-ULP M=1 == M=2..16, GOLD!) */
struct Ds41HcMixP { uint rows; uint dim; uint expand; uint groups; };
struct Ds41HcSinkP { uint rows; uint dim; uint groups; uint iters; float norm_eps; float hc_eps; };

/* Launch 1: Optional 4-stream expand + collapse + fn/RMS partial reductions (TG = 1,888 B, GOLD!) */
kernel void be_ds41_hc_up_mix(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *branch [[buffer(1)]],
    const device float *post [[buffer(2)]],
    const device float *comb [[buffer(3)]],
    device bfloat *xout [[buffer(4)]],
    const device float *pre_in [[buffer(5)]],
    const device float *fn [[buffer(6)]],
    device bfloat *collapsed [[buffer(7)]],
    device float *partial [[buffer(8)]],
    constant Ds41HcMixP &p [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    constexpr int HC = 4;
    constexpr int MIX = 24;
    constexpr int NV = 26;
    threadgroup float xs[HC * 64];     /* 1,024 B */
    threadgroup float red[8][27];      /*   864 B (padded 27 -> 0 BC!) => 1,888 B (GOLD!) */

    uint g = gid.x, row = gid.y;
    if (row >= p.rows || g >= p.groups) return;
    uint h = uint(tid) >> 6u;
    uint jj = uint(tid) & 63u;
    uint j = g * 64u + jj;
    uint d = p.dim;
    ulong at = (ulong(row) * HC + h) * d + j;

    float v = 0.0f;
    if (p.expand != 0u) {
        float a = 0.0f;
        #pragma clang loop unroll(full)
        for (int r = 0; r < HC; ++r) {
            a = fma(comb[(ulong(row) * HC + uint(r)) * HC + h],
                    float(x[(ulong(row) * HC + uint(r)) * d + j]), a);
        }
        a += post[ulong(row) * HC + h] * float(branch[ulong(row) * d + j]);
        bfloat o = bfloat(a);
        xout[at] = o;
        v = float(o);
    } else {
        v = float(x[at]);
    }
    xs[h * 64u + jj] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c2 = 0.0f;
    if (tid < 64u) {
        float c = 0.0f;
        #pragma clang loop unroll(full)
        for (int r = 0; r < HC; ++r) {
            c += xs[uint(r) * 64u + jj] * pre_in[ulong(row) * HC + uint(r)];
        }
        bfloat cb = bfloat(c);
        collapsed[ulong(row) * d + j] = cb;
        float cf = float(cb);
        c2 = cf * cf;
    }

    const device float *f = fn + ulong(h) * d + j;
    ulong width = ulong(HC) * d;
    for (int m = 0; m < MIX; m += 4) {
        float s0 = simd_sum(v * f[ulong(m + 0) * width]);
        float s1 = simd_sum(v * f[ulong(m + 1) * width]);
        float s2 = simd_sum(v * f[ulong(m + 2) * width]);
        float s3 = simd_sum(v * f[ulong(m + 3) * width]);
        if (lane == 0u) {
            red[sg][m + 0] = s0; red[sg][m + 1] = s1;
            red[sg][m + 2] = s2; red[sg][m + 3] = s3;
        }
    }
    {
        float s_sq = simd_sum(v * v);
        float s_c2 = simd_sum(c2);
        if (lane == 0u) {
            red[sg][MIX] = s_sq;
            red[sg][MIX + 1] = s_c2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(NV)) {
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) s += red[k][tid];
        partial[(ulong(row) * p.groups + g) * NV + uint(tid)] = s;
    }
}

/* Launch 2: Exact partial sum + 20-iter Sinkhorn-Knopp (hc_eps=1e-6) + RMSNorm (eps=1e-20)
 *           TG = 108 B (GOLD!), 0-ULP M=1 == M=2..16! */
kernel void be_ds41_hc_down_sinkhorn(
    const device float *partial [[buffer(0)]],
    const device float *scale [[buffer(1)]],
    const device float *base [[buffer(2)]],
    device float *mixes [[buffer(3)]],
    device float *pre [[buffer(4)]],
    device float *post [[buffer(5)]],
    device float *comb [[buffer(6)]],
    const device bfloat *collapsed [[buffer(7)]],
    const device bfloat *rms_weight [[buffer(8)]],
    device bfloat *normed_out [[buffer(9)]],
    constant Ds41HcSinkP &p [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort nt [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]])
{
    #pragma clang fp contract(off)
    if (row >= p.rows) return;
    constexpr uint HC = 4u, MIX = 24u, NV = 26u;
    threadgroup float tot[NV + 1u]; /* 108 B (GOLD!) */

    for (uint m = uint(sg); m < NV; m += uint(nsg)) {
        float s = 0.0f;
        for (uint g = uint(lane); g < p.groups; g += 32u) {
            s += partial[(ulong(row) * p.groups + g) * NV + m];
        }
        s = simd_sum(s);
        if (lane == 0u) tot[m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        uint width = HC * p.dim;
        float rs = metal::precise::rsqrt(tot[MIX] * (1.0f / float(width)) + p.norm_eps);
        float eps = p.hc_eps;
        if (tid < MIX) mixes[ulong(row) * MIX + uint(tid)] = tot[tid] * rs;
        if (tid < HC) {
            float mv = tot[tid] * rs;
            pre[ulong(row) * HC + uint(tid)] =
                1.0f / (1.0f + metal::precise::exp(-(mv * scale[0] + base[tid]))) + eps;
        } else if (tid < 2u * HC) {
            uint k = uint(tid) - HC;
            float mv = tot[HC + k] * rs;
            post[ulong(row) * HC + k] =
                2.0f / (1.0f + metal::precise::exp(-(mv * scale[1] + base[HC + k])));
        }
        uint q = uint(tid) & 15u;
        float mv = tot[2u * HC + q] * rs;
        float c = mv * scale[2] + base[2u * HC + q];
        float mx = c;
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        float e = metal::precise::exp(c - mx);
        float den = e;
        den += simd_shuffle_xor(den, ushort(1));
        den += simd_shuffle_xor(den, ushort(2));
        c = e / den + eps;
        for (uint it = 0u; it < p.iters; ++it) {
            if (it > 0u) {
                float sr = c;
                sr += simd_shuffle_xor(sr, ushort(1));
                sr += simd_shuffle_xor(sr, ushort(2));
                c /= (sr + eps);
            }
            float sc = c;
            sc += simd_shuffle_xor(sc, ushort(4));
            sc += simd_shuffle_xor(sc, ushort(8));
            c /= (sc + eps);
        }
        if (tid < 16u) comb[ulong(row) * 16u + uint(tid)] = c;
        if (tid == 0u) tot[NV] = metal::precise::rsqrt(tot[MIX + 1u] / float(p.dim) + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = tot[NV];
    for (uint j = uint(tid); j < p.dim; j += uint(nt)) {
        bfloat n = bfloat(float(collapsed[ulong(row) * p.dim + j]) * inv);
        normed_out[ulong(row) * p.dim + j] = bfloat(float(rms_weight[j]) * float(n));
    }
}

/* 3c. Ratio-2 Causal Token KV Compression + Optional Compress RoPE (theta=160000) (0 B TG, GOLD!) */
struct Ds41CompressP {
    uint rows; uint dim; uint ratio; uint rotary;
    uint apply_rope; uint start_group; uint pad0; uint pad1;
};

kernel void be_ds41_compress_kv_r2(
    const device float *kv [[buffer(0)]],
    const device float *score [[buffer(1)]],
    const device float *inv_freq_comp [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant Ds41CompressP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    #pragma clang fp contract(off)
    uint g = gid.y;
    uint pair = gid.x;
    uint n_groups = p.rows / max(p.ratio, 1u);
    uint half_d = p.dim >> 1u;
    if (g >= n_groups || pair >= half_d) return;

    uint j0 = pair * 2u;
    uint j1 = j0 + 1u;
    float y0 = 0.0f, y1 = 0.0f;

    if (p.ratio == 2u) {
        ulong r0 = ulong(g * 2u) * p.dim;
        ulong r1 = r0 + p.dim;
        float s0a = score[r0 + j0], s1a = score[r1 + j0];
        float ma = max(s0a, s1a);
        float w0a = metal::precise::exp(s0a - ma);
        float w1a = metal::precise::exp(s1a - ma);
        float da = w0a + w1a;
        y0 = kv[r0 + j0] * (w0a / da) + kv[r1 + j0] * (w1a / da);

        float s0b = score[r0 + j1], s1b = score[r1 + j1];
        float mb = max(s0b, s1b);
        float w0b = metal::precise::exp(s0b - mb);
        float w1b = metal::precise::exp(s1b - mb);
        float db = w0b + w1b;
        y1 = kv[r0 + j1] * (w0b / db) + kv[r1 + j1] * (w1b / db);
    } else {
        float ma = -INFINITY, mb = -INFINITY;
        for (uint t = 0u; t < p.ratio; ++t) {
            ulong base = ulong(g * p.ratio + t) * p.dim;
            ma = max(ma, score[base + j0]);
            mb = max(mb, score[base + j1]);
        }
        float da = 0.0f, db = 0.0f;
        for (uint t = 0u; t < p.ratio; ++t) {
            ulong base = ulong(g * p.ratio + t) * p.dim;
            da += metal::precise::exp(score[base + j0] - ma);
            db += metal::precise::exp(score[base + j1] - mb);
        }
        for (uint t = 0u; t < p.ratio; ++t) {
            ulong base = ulong(g * p.ratio + t) * p.dim;
            y0 += kv[base + j0] * (metal::precise::exp(score[base + j0] - ma) / da);
            y1 += kv[base + j1] * (metal::precise::exp(score[base + j1] - mb) / db);
        }
    }

    if (p.apply_rope != 0u && j0 >= (p.dim - p.rotary)) {
        uint k_pair = (j0 - (p.dim - p.rotary)) >> 1u;
        float angle = float(p.start_group + g) * inv_freq_comp[k_pair];
        float cs = metal::precise::cos(angle);
        float sn = metal::precise::sin(angle);
        float a = float(bfloat(y0)), b = float(bfloat(y1));
        out[ulong(g) * p.dim + j0] = bfloat(a * cs - b * sn);
        out[ulong(g) * p.dim + j1] = bfloat(a * sn + b * cs);
    } else {
        out[ulong(g) * p.dim + j0] = bfloat(y0);
        out[ulong(g) * p.dim + j1] = bfloat(y1);
    }
}

/* 3d. DSA Candidate-2048 Block Scoring + Top-512 Bitonic Tile Sort + Merge (GOLD!) */
struct Ds41SelectP {
    uint rows; uint keys; uint topk; uint start;
    uint ratio; uint block; uint mask_blocks; uint candidates;
};

inline uint ds41_score_order(float x) {
    uint bits = as_type<uint>(x);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline bool ds41_before(int a, int b, const device float *scores) {
    if (a == -2 || b == -2) return (a == -2 && b != -2);
    if (a < 0 || b < 0) return (a >= 0 && b < 0);
    uint av = ds41_score_order(scores[a]);
    uint bv = ds41_score_order(scores[b]);
    return (av > bv) || (av == bv && a < b);
}

kernel void be_ds41_dsa_candidate_scores(
    const device float *scores [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Ds41SelectP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint blocks = (p.keys + p.block - 1u) / p.block;
    if (gid.x >= blocks || gid.y >= p.rows) return;
    uint visible = (p.start + gid.y + 1u) / max(p.ratio, 1u);
    float value = -INFINITY;
    bool bad = false;
    uint k_end = min((gid.x + 1u) * p.block, p.keys);
    for (uint k = gid.x * p.block; k < k_end; ++k) {
        float v = scores[ulong(gid.y) * p.keys + k];
        bad = bad || !isfinite(v);
        if (k < visible) value = max(value, v);
    }
    if (visible > 0u && gid.x == (visible - 1u) / p.block) value = INFINITY;
    out[ulong(gid.y) * blocks + gid.x] = bad ? NAN : value;
}

kernel void be_ds41_dsa_candidate_mask(
    const device int *ids [[buffer(0)]],
    device int *mask [[buffer(1)]],
    constant uint4 &p [[buffer(2)]], /* (rows, blocks, topk_blocks, 0) */
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.y || gid.y >= p.x) return;
    const device int *sel = ids + ulong(gid.y) * p.z;
    int val = 0;
    for (uint j = 0u; j < p.z; ++j) {
        int id = sel[j];
        if (id == -2) { val = -2; break; }
        if (id == int(gid.x)) val = 1;
    }
    mask[ulong(gid.y) * p.y + gid.x] = val;
}

/* Top-512 (or Top-2048 candidate blocks) Bitonic Tile Sort: TG = 4,096 B (GOLD!) */
kernel void be_ds41_dsa_topk_512(
    const device float *scores [[buffer(0)]],
    const device int *mask [[buffer(1)]],
    device int *out [[buffer(2)]],
    constant Ds41SelectP &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup int ids[1024]; /* 4,096 B (GOLD!) */
    const device float *s = scores + ulong(g.y) * p.keys;
    uint visible = (p.start + g.y + 1u) / max(p.ratio, 1u);
    if (p.candidates != 0u) visible = (visible + p.block - 1u) / p.block;

    for (uint j = tid; j < 1024u; j += 256u) {
        uint k = g.x * 1024u + j;
        int id = -1;
        if (k < p.keys) {
            float v = s[k];
            bool m_bad = (p.mask_blocks != 0u) && (mask[ulong(g.y) * p.mask_blocks + k / p.block] < 0);
            bool m_ok  = (p.mask_blocks == 0u) || (mask[ulong(g.y) * p.mask_blocks + k / p.block] > 0);
            if (isnan(v) || (p.candidates == 0u && !isfinite(v)) || m_bad) id = -2;
            else if (k < visible && m_ok) id = int(k);
        }
        ids[j] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 2u; size <= 1024u; size <<= 1u) {
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (uint j = tid; j < 1024u; j += 256u) {
                uint k = j ^ stride;
                if (k > j) {
                    int a = ids[j], b = ids[k];
                    bool sw = ((j & size) != 0u) ? ds41_before(a, b, s) : ds41_before(b, a, s);
                    if (sw) { ids[j] = b; ids[k] = a; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint width = min(p.topk, 1024u);
    uint tiles = (p.keys + 1023u) >> 10u;
    for (uint j = tid; j < width; j += 256u) {
        out[(ulong(g.y) * tiles + g.x) * width + j] = ids[j];
    }
}

struct Ds41MergeP { uint rows; uint keys; uint lists; uint width; uint keep; };

kernel void be_ds41_dsa_select_merge(
    const device float *scores [[buffer(0)]],
    const device int *input [[buffer(1)]],
    device int *out [[buffer(2)]],
    constant Ds41MergeP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint lists = (p.lists + 1u) >> 1u;
    uint list = gid.x / p.keep;
    uint r = gid.x % p.keep;
    if (list >= lists || gid.y >= p.rows) return;
    const device int *a = input + (ulong(gid.y) * p.lists + list * 2u) * p.width;
    const device int *b = a + p.width;
    uint bn = (list * 2u + 1u < p.lists) ? p.width : 0u;
    const device float *s = scores + ulong(gid.y) * p.keys;

    uint lo = (r > bn) ? (r - bn) : 0u;
    uint hi = min(r, p.width);
    while (lo < hi) {
        uint m = (lo + hi) >> 1u;
        uint j = r - m;
        if (j > 0u && m < p.width && ds41_before(a[m], b[j - 1u], s)) lo = m + 1u;
        else hi = m;
    }
    uint ai = lo, bi = r - lo;
    int v = (ai < p.width) ? a[ai] : -1;
    if (bi < bn && (ai >= p.width || ds41_before(b[bi], v, s))) v = b[bi];
    out[(ulong(gid.y) * lists + list) * p.keep + r] = v;
}

/* 3e. Metal 3.2 GOLD DSA 32h x 128 Sparse Indexer (Full Dense OR Candidate-2048 Thinned!)
 *     Union: Qs[32*40] (2,560 B) + Ks[64*40] (5,120 B) = 7,680 B aliased with prod[32*32] (4,096 B)
 *     + slot_key[64] (256 B) + flags (8 B) = 7,944 B (<= 8,192 B = GOLD!) */
struct Ds41IndexP {
    uint rows; uint heads; uint dim; uint keys;
    float scale; uint use_cand; uint cand_blocks_per_row; uint block_size;
};

union alignas(16) Ds41IndexM3Union {
    struct {
        half Qs[32 * 40];  /* 2,560 B */
        half Ks[64 * 40];  /* 5,120 B -> 7,680 B */
    } qk;
    float prod[32 * 32];   /* 4,096 B (2 passes for 64 keys) */
};

kernel void be_m3_ds41_dsa_index_h8x8(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_dense [[buffer(1)]],
    const device bfloat *weights [[buffer(2)]],
    const device int *cand_blocks [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Ds41IndexP &p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint token = gid.y;
    const uint total_slots = (p.use_cand != 0u) ? (p.cand_blocks_per_row * p.block_size) : p.keys;
    const uint ck0 = gid.x * 64u;
    if (token >= p.rows || ck0 >= total_slots) return;

    threadgroup Ds41IndexM3Union sm;
    threadgroup int slot_key[64];
    threadgroup atomic_uint any_act;
    threadgroup atomic_uint row_bad;

    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid == 0u) {
        atomic_store_explicit(&any_act, 0u, memory_order_relaxed);
        atomic_store_explicit(&row_bad, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint ck = ck0 + tid;
        int sk = -1;
        if (ck < total_slots) {
            if (p.use_cand != 0u) {
                uint cb = ck / p.block_size;
                uint off = ck - cb * p.block_size;
                int blk = cand_blocks[ulong(token) * p.cand_blocks_per_row + cb];
                if (blk == -2) { sk = -2; atomic_store_explicit(&row_bad, 1u, memory_order_relaxed); }
                else if (blk >= 0) {
                    ulong ki = ulong(uint(blk)) * p.block_size + off;
                    if (ki < p.keys) { sk = int(ki); atomic_store_explicit(&any_act, 1u, memory_order_relaxed); }
                }
            } else {
                sk = int(ck);
                atomic_store_explicit(&any_act, 1u, memory_order_relaxed);
            }
        }
        slot_key[tid] = sk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&row_bad, memory_order_relaxed) != 0u) {
        if (tid == 0u && p.keys > 0u) out[ulong(token) * p.keys] = NAN;
        return;
    }
    if (atomic_load_explicit(&any_act, memory_order_relaxed) == 0u) return;

    const uint sg_m = uint(sg) >> 1u; /* 0..1 (16 heads each) */
    const uint sg_n = uint(sg) & 1u;  /* 0..1 (32 keys each)  */
    const uint r32 = tid >> 2u;
    const uint c8 = (tid & 3u) * 8u;
    const int k_idx0 = slot_key[r32];
    const int k_idx1 = slot_key[r32 + 32u];
    const float bf_scale = ds41_round_bf16_rne(p.scale);
    const device bfloat *q_row = q + ulong(token) * p.heads * p.dim;
    const device bfloat *w_row = weights + ulong(token) * p.heads;

    float sum_k = 0.0f;
    for (uint base = 0u; base < p.heads; base += 32u) {
        uint h_lim = min(32u, p.heads - base);
        simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0u; k < p.dim; k += 32u) {
            half4 q0(0.0h), q1(0.0h), k0a(0.0h), k0b(0.0h), k1a(0.0h), k1b(0.0h);
            if (r32 < h_lim) {
                const device bfloat *qp = q_row + ulong(base + r32) * p.dim + k + c8;
                q0 = half4(half(float(qp[0])), half(float(qp[1])), half(float(qp[2])), half(float(qp[3])));
                q1 = half4(half(float(qp[4])), half(float(qp[5])), half(float(qp[6])), half(float(qp[7])));
            }
            *(threadgroup half4 *)(sm.qk.Qs + r32 * 40u + c8 + 0u) = q0;
            *(threadgroup half4 *)(sm.qk.Qs + r32 * 40u + c8 + 4u) = q1;

            if (k_idx0 >= 0) {
                const device bfloat *kp = k_dense + ulong(k_idx0) * p.dim + k + c8;
                k0a = half4(half(float(kp[0])), half(float(kp[1])), half(float(kp[2])), half(float(kp[3])));
                k0b = half4(half(float(kp[4])), half(float(kp[5])), half(float(kp[6])), half(float(kp[7])));
            }
            *(threadgroup half4 *)(sm.qk.Ks + r32 * 40u + c8 + 0u) = k0a;
            *(threadgroup half4 *)(sm.qk.Ks + r32 * 40u + c8 + 4u) = k0b;

            if (k_idx1 >= 0) {
                const device bfloat *kp = k_dense + ulong(k_idx1) * p.dim + k + c8;
                k1a = half4(half(float(kp[0])), half(float(kp[1])), half(float(kp[2])), half(float(kp[3])));
                k1b = half4(half(float(kp[4])), half(float(kp[5])), half(float(kp[6])), half(float(kp[7])));
            }
            *(threadgroup half4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8 + 0u) = k1a;
            *(threadgroup half4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8 + 4u) = k1b;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, sm.qk.Qs + (sg_m * 16u + 0u) * 40u + ks, 40u);
                simdgroup_load(a1, sm.qk.Qs + (sg_m * 16u + 8u) * 40u + ks, 40u);
                simdgroup_load(b0, sm.qk.Ks + (sg_n * 32u + 0u) * 40u + ks, 40u, ulong2(0, 0), true);
                simdgroup_load(b1, sm.qk.Ks + (sg_n * 32u + 8u) * 40u + ks, 40u, ulong2(0, 0), true);
                simdgroup_load(b2, sm.qk.Ks + (sg_n * 32u + 16u) * 40u + ks, 40u, ulong2(0, 0), true);
                simdgroup_load(b3, sm.qk.Ks + (sg_n * 32u + 24u) * 40u + ks, 40u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c02, a0, b2, c02);
                simdgroup_multiply_accumulate(c03, a0, b3, c03);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c12, a1, b2, c12);
                simdgroup_multiply_accumulate(c13, a1, b3, c13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2 passes over prod[32 * 32] (keys 0..31 then keys 32..63) */
        for (uint kp = 0u; kp < 2u; ++kp) {
            if (sg_n == kp) {
                simdgroup_store(c00, sm.prod + (sg_m * 16u + 0u) * 32u + 0u, 32u);
                simdgroup_store(c01, sm.prod + (sg_m * 16u + 0u) * 32u + 8u, 32u);
                simdgroup_store(c02, sm.prod + (sg_m * 16u + 0u) * 32u + 16u, 32u);
                simdgroup_store(c03, sm.prod + (sg_m * 16u + 0u) * 32u + 24u, 32u);
                simdgroup_store(c10, sm.prod + (sg_m * 16u + 8u) * 32u + 0u, 32u);
                simdgroup_store(c11, sm.prod + (sg_m * 16u + 8u) * 32u + 8u, 32u);
                simdgroup_store(c12, sm.prod + (sg_m * 16u + 8u) * 32u + 16u, 32u);
                simdgroup_store(c13, sm.prod + (sg_m * 16u + 8u) * 32u + 24u, 32u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_m == 0u && sg_n == kp) {
                for (uint h = 0u; h < h_lim; ++h) {
                    float dot = float(bfloat(sm.prod[h * 32u + uint(lane)]));
                    float w = float(bfloat(float(w_row[base + h]) * bf_scale));
                    float v = (isfinite(dot) && isfinite(w)) ? float(bfloat(max(dot, 0.0f) * w)) : NAN;
                    sum_k += v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_m == 0u) {
        int key = slot_key[sg_n * 32u + uint(lane)];
        if (key >= 0) out[ulong(token) * p.keys + uint(key)] = float(bfloat(sum_k));
    }
}

/* 3f. Split-KV Decode Attention (Q=64, KV=1, D=512): 8 heads/TG sharing 4-key TG cache
 *     ks[4][514] (4,112 B, 1-way interleaved bfloat2 -> 0 BC!) + k_state[4] (4 B) = 4,116 B (GOLD!) */
struct Ds41SplitAttnP {
    uint rows; uint heads; uint dim; uint raw_rows;
    uint window; uint picks; uint pool_rows; float scale;
    uint slots; uint blocks; uint window_blocks; uint pool_stride;
    uint first; uint ratio; uint topk; uint pool_is_bf16;
};

struct Ds41Vec16 { float4 a, b, c, d; };

inline Ds41Vec16 ds41_v16_zero() {
    return Ds41Vec16{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
}

inline float ds41_v16_dot(Ds41Vec16 q, Ds41Vec16 k) {
    #pragma clang fp contract(off)
    float s = 0.0f;
    s = fma(q.a.x, k.a.x, fma(q.a.y, k.a.y, fma(q.a.z, k.a.z, fma(q.a.w, k.a.w, s))));
    s = fma(q.b.x, k.b.x, fma(q.b.y, k.b.y, fma(q.b.z, k.b.z, fma(q.b.w, k.b.w, s))));
    s = fma(q.c.x, k.c.x, fma(q.c.y, k.c.y, fma(q.c.z, k.c.z, fma(q.c.w, k.c.w, s))));
    s = fma(q.d.x, k.d.x, fma(q.d.y, k.d.y, fma(q.d.z, k.d.z, fma(q.d.w, k.d.w, s))));
    return s;
}

inline void ds41_v16_scale(thread Ds41Vec16 &acc, float a) {
    acc.a *= a; acc.b *= a; acc.c *= a; acc.d *= a;
}

inline void ds41_v16_fma(thread Ds41Vec16 &acc, float w, Ds41Vec16 k) {
    #pragma clang fp contract(off)
    acc.a = fma(float4(w), k.a, acc.a);
    acc.b = fma(float4(w), k.b, acc.b);
    acc.c = fma(float4(w), k.c, acc.c);
    acc.d = fma(float4(w), k.d, acc.d);
}

/* 1-way bank-free interleaved bfloat2 load: lane l reads (s*64 + l*2, s*64 + l*2 + 1) for s=0..7 */
inline Ds41Vec16 ds41_load_tg_striped(const threadgroup bfloat *kp, uint lane2) {
    bfloat2 k0 = *(const threadgroup bfloat2 *)(kp + 0u   + lane2);
    bfloat2 k1 = *(const threadgroup bfloat2 *)(kp + 64u  + lane2);
    bfloat2 k2 = *(const threadgroup bfloat2 *)(kp + 128u + lane2);
    bfloat2 k3 = *(const threadgroup bfloat2 *)(kp + 192u + lane2);
    bfloat2 k4 = *(const threadgroup bfloat2 *)(kp + 256u + lane2);
    bfloat2 k5 = *(const threadgroup bfloat2 *)(kp + 320u + lane2);
    bfloat2 k6 = *(const threadgroup bfloat2 *)(kp + 384u + lane2);
    bfloat2 k7 = *(const threadgroup bfloat2 *)(kp + 448u + lane2);
    return Ds41Vec16{
        float4(float(k0.x), float(k0.y), float(k1.x), float(k1.y)),
        float4(float(k2.x), float(k2.y), float(k3.x), float(k3.y)),
        float4(float(k4.x), float(k4.y), float(k5.x), float(k5.y)),
        float4(float(k6.x), float(k6.y), float(k7.x), float(k7.y))
    };
}

inline Ds41Vec16 ds41_load_q_striped(const device bfloat *rq, uint lane2) {
    return Ds41Vec16{
        float4(float(rq[0u   + lane2]), float(rq[1u   + lane2]), float(rq[64u  + lane2]), float(rq[65u  + lane2])),
        float4(float(rq[128u + lane2]), float(rq[129u + lane2]), float(rq[192u + lane2]), float(rq[193u + lane2])),
        float4(float(rq[256u + lane2]), float(rq[257u + lane2]), float(rq[320u + lane2]), float(rq[321u + lane2])),
        float4(float(rq[384u + lane2]), float(rq[385u + lane2]), float(rq[448u + lane2]), float(rq[449u + lane2]))
    };
}

kernel void be_ds41_attend_split_decode(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *raw [[buffer(1)]],
    const device uint *codes [[buffer(2)]],
    const device bfloat *sc [[buffer(3)]],
    const device bfloat *bi [[buffer(4)]],
    const device int *wi [[buffer(5)]],
    const device int *ci [[buffer(6)]],
    device float2 *stats [[buffer(7)]],
    device float *numer [[buffer(8)]],
    constant Ds41SplitAttnP &p [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    alignas(16) threadgroup bfloat ks[4][514]; /* 4,112 B (1-way 0 BC, GOLD!) */
    threadgroup uchar k_state[4];

    const uint block = gid.x;
    const uint h = gid.y * 8u + uint(sg);
    const uint row = gid.z;
    const uint tid = uint(sg) * 32u + uint(lane);
    const bool head_active = (h < p.heads);

    const bool pool_block = (block >= p.window_blocks);
    const uint width = (p.ratio > 0u) ? min(p.topk, (p.first + row + 1u) / p.ratio) : 0u;
    uint first = 0u, last = 0u;
    if (pool_block) {
        uint b = block - p.window_blocks;
        first = p.window + b * p.slots;
        last = p.window + min(min((b + 1u) * p.slots, p.picks), width);
    } else {
        first = block * p.slots;
        last = min(first + p.slots, p.window);
    }

    const uint lane2 = uint(lane) * 2u;
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    const float scale2 = p.scale * LOG2E;

    Ds41Vec16 qv = ds41_v16_zero();
    if (head_active) {
        qv = ds41_load_q_striped(q + (ulong(row) * p.heads + h) * 512ul, lane2);
    }

    Ds41Vec16 acc = ds41_v16_zero();
    float m = -INFINITY, l = 0.0f;
    bool poisoned = false;

    /* 256 threads load 4 keys x 512 dims: 2 SGs/key, each lane writes 4 x bfloat2 (1-way!) */
    const uint lr = tid >> 6u;               /* 0..3 key */
    const uint sub_base = ((tid >> 5u) & 1u) * 256u + lane2;

    for (uint t0 = first; t0 < last; t0 += 4u) {
        uint t = t0 + lr;
        uchar st = 0u;
        uint ix_u = 0u;
        if (t < last) {
            int ix = pool_block ? ci[ulong(row) * p.pool_stride + (t - p.window)]
                                : wi[ulong(row) * p.window + t];
            if (ix == -1) st = 0u;
            else if (ix < 0 || uint(ix) >= (pool_block ? p.pool_rows : p.raw_rows)) st = 2u;
            else { st = 1u; ix_u = uint(ix); }
        }
        if ((tid & 63u) == 0u) k_state[lr] = st;
        if (st == 1u) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                uint col = sub_base + s * 64u;
                if (!pool_block || p.pool_is_bf16 != 0u) {
                    const device bfloat *src = (!pool_block ? raw : ((const device bfloat *)codes)) + ulong(ix_u) * 512ul + col;
                    *(threadgroup bfloat2 *)(&ks[lr][col]) = bfloat2(src[0], src[1]);
                } else {
                    uint g_idx = ix_u * 8u + (col >> 6u);
                    float sv = float(sc[g_idx]), bv = float(bi[g_idx]);
                    uint w = codes[ulong(ix_u) * 64ul + (col >> 3u)];
                    uint sh = (col & 7u) * 4u;
                    *(threadgroup bfloat2 *)(&ks[lr][col]) = bfloat2(
                        bfloat(fma(sv, float((w >> sh) & 15u), bv)),
                        bfloat(fma(sv, float((w >> (sh + 4u)) & 15u), bv)));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (head_active) {
            uint cn = min(4u, last - t0);
            Ds41Vec16 kv0 = ds41_v16_zero(), kv1 = ds41_v16_zero(), kv2 = ds41_v16_zero(), kv3 = ds41_v16_zero();
            float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
            #define DS_EVAL_K(IDX, KV, SV) do { \
                if ((IDX) < cn) { \
                    uchar kst = k_state[(IDX)]; \
                    if (kst == 2u) poisoned = true; \
                    else if (kst == 1u) { \
                        (KV) = ds41_load_tg_striped(&ks[(IDX)][0], lane2); \
                        float dt = simd_sum(ds41_v16_dot(qv, (KV))) * scale2; \
                        if (!isfinite(dt)) poisoned = true; \
                        else (SV) = dt; \
                    } \
                } \
            } while (0)
            DS_EVAL_K(0u, kv0, s0);
            DS_EVAL_K(1u, kv1, s1);
            DS_EVAL_K(2u, kv2, s2);
            DS_EVAL_K(3u, kv3, s3);
            #undef DS_EVAL_K
            float cm = max(max(s0, s1), max(s2, s3));
            if (cm > -INFINITY) {
                if (cm > m) {
                    if (m != -INFINITY) {
                        float a = metal::fast::exp2(m - cm);
                        l *= a;
                        ds41_v16_scale(acc, a);
                    }
                    m = cm;
                }
                if (s0 > -INFINITY) { float w = metal::fast::exp2(s0 - m); l += w; ds41_v16_fma(acc, w, kv0); }
                if (s1 > -INFINITY) { float w = metal::fast::exp2(s1 - m); l += w; ds41_v16_fma(acc, w, kv1); }
                if (s2 > -INFINITY) { float w = metal::fast::exp2(s2 - m); l += w; ds41_v16_fma(acc, w, kv2); }
                if (s3 > -INFINITY) { float w = metal::fast::exp2(s3 - m); l += w; ds41_v16_fma(acc, w, kv3); }
            }
        }
        if (t0 + 4u < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!head_active) return;
    ulong o = (ulong(row) * p.heads + h) * p.blocks + block;
    if (lane == 0u) {
        float m_e = (m == -INFINITY) ? -INFINITY : (m * LN2);
        stats[o] = poisoned ? float2(NAN) : float2(m_e, l);
    }
    device float *np = numer + o * 512ul;
    float2 nan2(NAN);
    *(device float2 *)(np + 0u   + lane2) = poisoned ? nan2 : acc.a.xy;
    *(device float2 *)(np + 64u  + lane2) = poisoned ? nan2 : acc.a.zw;
    *(device float2 *)(np + 128u + lane2) = poisoned ? nan2 : acc.b.xy;
    *(device float2 *)(np + 192u + lane2) = poisoned ? nan2 : acc.b.zw;
    *(device float2 *)(np + 256u + lane2) = poisoned ? nan2 : acc.c.xy;
    *(device float2 *)(np + 320u + lane2) = poisoned ? nan2 : acc.c.zw;
    *(device float2 *)(np + 384u + lane2) = poisoned ? nan2 : acc.d.xy;
    *(device float2 *)(np + 448u + lane2) = poisoned ? nan2 : acc.d.zw;
}

struct Ds41SplitMergeP { uint rope; uint rotary; };

/* 3g. Split-KV Online Softmax Merge + Sink Fold + Inverse RoPE BF16 Store (256 threads x 2 dims = 512, TG = 1,120 B, GOLD!) */
kernel void be_ds41_attend_split_merge(
    const device float2 *stats [[buffer(0)]],
    const device float *numer [[buffer(1)]],
    const device float *sink [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant Ds41SplitAttnP &p [[buffer(4)]],
    const device int *pos [[buffer(5)]],
    const device float *inv [[buffer(6)]],
    device bfloat *out_bf16 [[buffer(7)]],
    constant Ds41SplitMergeP &r [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float w_tg[256];
    threadgroup float red_mx[8];
    threadgroup uint red_bad[8];
    threadgroup float red_den[8];

    uint row = gid.x, h = gid.y;
    uint d0 = uint(tid) * 2u;
    ulong base = (ulong(row) * p.heads + h) * p.blocks;
    float sk = sink[h];

    float v0 = 0.0f, v1 = 0.0f;
    if (p.blocks <= 256u) {
        float2 my_s = float2(-INFINITY, 0.0f);
        bool my_bad = false;
        float my_mx = -INFINITY;
        if (uint(tid) < p.blocks) {
            my_s = stats[base + uint(tid)];
            my_bad = isnan(my_s.y);
            if (my_s.y > 0.0f) my_mx = my_s.x;
        }
        float sg_mx = simd_max(my_mx);
        uint sg_bad = simd_any(my_bad) ? 1u : 0u;
        if (lane == 0u && sg < 8u) { red_mx[sg] = sg_mx; red_bad[sg] = sg_bad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mx = sk;
        uint bad_u = isfinite(sk) ? 0u : 1u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) { mx = max(mx, red_mx[i]); bad_u |= red_bad[i]; }
        float my_lw = 0.0f;
        if (uint(tid) < p.blocks) {
            if (my_s.y > 0.0f) {
                float w = metal::precise::exp(my_s.x - mx);
                w_tg[tid] = w;
                my_lw = my_s.y * w;
            } else {
                w_tg[tid] = -1.0f;
            }
        }
        float sg_den = simd_sum(my_lw);
        if (lane == 0u && sg < 8u) red_den[sg] = sg_den;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float den = metal::precise::exp(sk - mx);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) den += red_den[i];

        float acc0 = 0.0f, acc1 = 0.0f;
        const device float *np = numer + base * 512ul + d0;
        for (uint b = 0u; b < p.blocks; ++b) {
            float w = w_tg[b];
            if (w >= 0.0f) {
                float2 nv = *(const device float2 *)(np + ulong(b) * 512ul);
                acc0 = fma(nv.x, w, acc0);
                acc1 = fma(nv.y, w, acc1);
            }
        }
        v0 = (bad_u != 0u) ? NAN : (acc0 / den);
        v1 = (bad_u != 0u) ? NAN : (acc1 / den);
    } else {
        float mx = sk;
        bool bad = !isfinite(sk);
        for (uint b = 0u; b < p.blocks; ++b) {
            float2 s = stats[base + b];
            bad = bad || isnan(s.y);
            if (s.y > 0.0f) mx = max(mx, s.x);
        }
        float den = metal::precise::exp(sk - mx), acc0 = 0.0f, acc1 = 0.0f;
        const device float *np = numer + base * 512ul + d0;
        for (uint b = 0u; b < p.blocks; ++b) {
            float2 s = stats[base + b];
            if (!(s.y > 0.0f)) continue;
            float w = metal::precise::exp(s.x - mx);
            den = fma(s.y, w, den);
            float2 nv = *(const device float2 *)(np + ulong(b) * 512ul);
            acc0 = fma(nv.x, w, acc0);
            acc1 = fma(nv.y, w, acc1);
        }
        v0 = bad ? NAN : (acc0 / den);
        v1 = bad ? NAN : (acc1 / den);
    }

    ulong out_idx = (ulong(row) * p.heads + h) * 512ul + d0;
    if ((r.rope & 2u) == 0u) *(device float2 *)(out_f32 + out_idx) = float2(v0, v1);
    if ((r.rope & 1u) != 0u) {
        uint first = 512u - r.rotary;
        float y0 = v0, y1 = v1;
        if (r.rotary > 0u && d0 >= first) {
            uint k_pair = (d0 - first) >> 1u;
            float angle = float(pos[row]) * inv[k_pair];
            float c = metal::precise::cos(angle);
            float sn = -metal::precise::sin(angle);
            y0 = v0 * c - v1 * sn;
            y1 = v0 * sn + v1 * c;
        }
        *(device bfloat2 *)(out_bf16 + out_idx) = bfloat2(bfloat(y0), bfloat(y1));
    }
}

/* 3h. Metal 3.2 GOLD `d512` Fused Sparse + SWA-128 Attention (TG = 4,116 B, 0 BC, GOLD!) */
struct Ds41AttendP {
    uint rows; uint heads; uint raw_rows; uint window;
    uint picks; uint pool_rows; uint rotary; uint write_f32;
    float scale; uint pool_is_bf16; uint pad0; uint pad1;
};

kernel void be_m3_ds41_attend_h8x8(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *raw [[buffer(1)]],
    const device uint *codes [[buffer(2)]],
    const device bfloat *sc [[buffer(3)]],
    const device bfloat *bi [[buffer(4)]],
    const device int *wi [[buffer(5)]],
    const device int *ci [[buffer(6)]],
    const device float *sink [[buffer(7)]],
    const device int *pos [[buffer(8)]],
    const device float *inv [[buffer(9)]],
    device float *out_f32 [[buffer(10)]],
    device bfloat *out_bf16 [[buffer(11)]],
    constant Ds41AttendP &p [[buffer(12)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    uint row = gid.x;
    uint h = gid.y * 8u + uint(sg);
    uint tid = uint(sg) * 32u + uint(lane);
    if (row >= p.rows) return;
    const bool head_active = (h < p.heads);

    alignas(16) threadgroup bfloat ks[4][514]; /* 4,112 B (1-way 0 BC, GOLD!) */
    threadgroup uchar k_state[4];

    const uint lane2 = uint(lane) * 2u;
    Ds41Vec16 qv = ds41_v16_zero();
    if (head_active) {
        qv = ds41_load_q_striped(q + (ulong(row) * p.heads + h) * 512ul, lane2);
    }

    Ds41Vec16 acc = ds41_v16_zero();
    float m = head_active ? sink[h] : 0.0f;
    float den = 1.0f;
    bool invalid = head_active ? !isfinite(m) : false;

    const uint total_k = p.window + p.picks;
    const uint lr = tid >> 6u;
    const uint sub_base = ((tid >> 5u) & 1u) * 256u + lane2;

    for (uint t0 = 0u; t0 < total_k; t0 += 4u) {
        uint t = t0 + lr;
        uchar st = 0u;
        uint ix_u = 0u;
        bool is_pool = (t >= p.window);
        if (t < total_k) {
            int ix = is_pool ? ci[ulong(row) * p.picks + (t - p.window)]
                             : wi[ulong(row) * p.window + t];
            if (ix == -1) st = 0u;
            else if (ix < 0 || uint(ix) >= (is_pool ? p.pool_rows : p.raw_rows)) st = 2u;
            else { st = 1u; ix_u = uint(ix); }
        }
        if ((tid & 63u) == 0u) k_state[lr] = st;
        if (st == 1u) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                uint col = sub_base + s * 64u;
                if (!is_pool || p.pool_is_bf16 != 0u) {
                    const device bfloat *src = (!is_pool ? raw : ((const device bfloat *)codes)) + ulong(ix_u) * 512ul + col;
                    *(threadgroup bfloat2 *)(&ks[lr][col]) = bfloat2(src[0], src[1]);
                } else {
                    uint g_idx = ix_u * 8u + (col >> 6u);
                    float sv = float(sc[g_idx]), bv = float(bi[g_idx]);
                    uint w = codes[ulong(ix_u) * 64ul + (col >> 3u)];
                    uint sh = (col & 7u) * 4u;
                    *(threadgroup bfloat2 *)(&ks[lr][col]) = bfloat2(
                        bfloat(fma(sv, float((w >> sh) & 15u), bv)),
                        bfloat(fma(sv, float((w >> (sh + 4u)) & 15u), bv)));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (head_active) {
            uint cn = min(4u, total_k - t0);
            for (uint c = 0u; c < cn; ++c) {
                uchar kst = k_state[c];
                if (kst == 0u) continue;
                if (kst == 2u) { invalid = true; continue; }
                Ds41Vec16 kv = ds41_load_tg_striped(&ks[c][0], lane2);
                float dot = simd_sum(ds41_v16_dot(qv, kv)) * p.scale;
                if (!isfinite(dot)) { invalid = true; continue; }
                float nm = max(m, dot);
                float a = metal::precise::exp(m - nm);
                float w = metal::precise::exp(dot - nm);
                den = fma(den, a, w);
                ds41_v16_scale(acc, a);
                ds41_v16_fma(acc, w, kv);
                m = nm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!head_active) return;
    ulong base = (ulong(row) * p.heads + h) * 512ul;
    float inv_den = invalid ? NAN : (1.0f / den);
    float4 o0 = invalid ? float4(NAN) : (acc.a * inv_den);
    float4 o1 = invalid ? float4(NAN) : (acc.b * inv_den);
    float4 o2 = invalid ? float4(NAN) : (acc.c * inv_den);
    float4 o3 = invalid ? float4(NAN) : (acc.d * inv_den);
    if (p.write_f32 != 0u) {
        *(device float2 *)(out_f32 + base + 0u   + lane2) = o0.xy;
        *(device float2 *)(out_f32 + base + 64u  + lane2) = o0.zw;
        *(device float2 *)(out_f32 + base + 128u + lane2) = o1.xy;
        *(device float2 *)(out_f32 + base + 192u + lane2) = o1.zw;
        *(device float2 *)(out_f32 + base + 256u + lane2) = o2.xy;
        *(device float2 *)(out_f32 + base + 320u + lane2) = o2.zw;
        *(device float2 *)(out_f32 + base + 384u + lane2) = o3.xy;
        *(device float2 *)(out_f32 + base + 448u + lane2) = o3.zw;
    }
    *(device bfloat2 *)(out_bf16 + base + 0u   + lane2) = bfloat2(o0.xy);
    *(device bfloat2 *)(out_bf16 + base + 64u  + lane2) = bfloat2(o0.zw);
    *(device bfloat2 *)(out_bf16 + base + 128u + lane2) = bfloat2(o1.xy);
    *(device bfloat2 *)(out_bf16 + base + 192u + lane2) = bfloat2(o1.zw);
    *(device bfloat2 *)(out_bf16 + base + 256u + lane2) = bfloat2(o2.xy);
    *(device bfloat2 *)(out_bf16 + base + 320u + lane2) = bfloat2(o2.zw);
    *(device bfloat2 *)(out_bf16 + base + 384u + lane2) = bfloat2(o3.xy);
    /* Inverse RoPE on trailing `rotary <= 64` dims (segment 7 = cols 448..511: exact RoPE pair in o3.zw!) */
    uint c7 = 448u + lane2;
    uint rope_start = 512u - p.rotary;
    if (p.rotary > 0u && c7 >= rope_start) {
        float ang = float(pos[row]) * inv[(c7 - rope_start) >> 1u];
        float cs = metal::precise::cos(ang), sn = -metal::precise::sin(ang);
        float2 rv(o3.z * cs - o3.w * sn, o3.z * sn + o3.w * cs);
        *(device bfloat2 *)(out_bf16 + base + c7) = bfloat2(rv);
    } else {
        *(device bfloat2 *)(out_bf16 + base + c7) = bfloat2(o3.zw);
    }
}

/* 3i. Grouped Output LoRA Projection (`o_groups=8, o_lora_rank=1024`, 0 B TG, GOLD!) */
struct Ds41OGroupP { uint rows; uint o_groups; uint o_lora_rank; uint group_in; };

kernel void be_ds41_o_group_proj(
    const device bfloat *x [[buffer(0)]],      /* [rows, o_groups * group_in] */
    const device bfloat *wo_a [[buffer(1)]],   /* [o_groups, o_lora_rank, group_in] */
    device bfloat *out [[buffer(2)]],          /* [rows, o_groups * o_lora_rank] */
    constant Ds41OGroupP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint r_out = tgid.x * 4u + uint(sg);
    uint grp = tgid.y;
    uint row = tgid.z;
    if (row >= p.rows || grp >= p.o_groups || r_out >= p.o_lora_rank) return;
    const device bfloat *xr = x + (ulong(row) * p.o_groups + grp) * p.group_in;
    const device bfloat *wr = wo_a + (ulong(grp) * p.o_lora_rank + r_out) * p.group_in;
    float acc = 0.0f;
    for (uint j = uint(lane) * 4u; j < p.group_in; j += 128u) {
        acc = fma(float(xr[j + 0u]), float(wr[j + 0u]), acc);
        acc = fma(float(xr[j + 1u]), float(wr[j + 1u]), acc);
        acc = fma(float(xr[j + 2u]), float(wr[j + 2u]), acc);
        acc = fma(float(xr[j + 3u]), float(wr[j + 3u]), acc);
    }
    float s = simd_sum(acc);
    if (lane == 0u) out[(ulong(row) * p.o_groups + grp) * p.o_lora_rank + r_out] = bfloat(s);
}

/* 3j. Engram 4-Stream RMS-Normalized Signed-Sqrt Sigmoid Gate (TG = 384 B, GOLD!) */
struct Ds41EngramP { uint rows; uint dim; uint hc; float eps; float inv_dim; float inv_sqrt_dim; };

kernel void be_ds41_engram_gate(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *kv [[buffer(1)]],
    const device bfloat *qw [[buffer(2)]],
    const device bfloat *kw [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant Ds41EngramP &p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 nt_v [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]])
{
    #pragma clang fp contract(off)
    uint row = gid.x, h = gid.y;
    if (row >= p.rows || h >= p.hc) return;
    uint nt = nt_v.x;
    threadgroup float a_tg[32], b_tg[32], c_tg[32]; /* 384 B (GOLD!) */

    float dot = 0.0f, sx = 0.0f, sk = 0.0f;
    for (uint base = lid * 4u; base < p.dim; base += nt * 4u) {
        uint lim = min(4u, p.dim - base);
        for (uint q = 0u; q < lim; ++q) {
            uint j = base + q;
            float v = float(x[(ulong(row) * p.hc + h) * p.dim + j]);
            float k = float(kv[(ulong(row) * (p.hc + 1u) + h) * p.dim + j]);
            float w = float(qw[ulong(h) * p.dim + j]) * float(kw[ulong(h) * p.dim + j]);
            dot += (v * w) * k;
            sx += v * v;
            sk += k * k;
        }
    }
    auto tg_sum = [&](float val, threadgroup float *buf) -> float {
        float s = simd_sum(val);
        if (lane == 0u) buf[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < nsg) ? buf[lane] : 0.0f);
            if (lane == 0u) buf[0] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return buf[0];
    };
    dot = tg_sum(dot, a_tg);
    sx = tg_sum(sx, b_tg);
    sk = tg_sum(sk, c_tg);

    float rstd = metal::precise::rsqrt(sx * p.inv_dim + p.eps) *
                 metal::precise::rsqrt(sk * p.inv_dim + p.eps);
    dot = (dot * rstd) * p.inv_sqrt_dim;
    float root = (dot == 0.0f) ? 0.0f : copysign(metal::precise::sqrt(max(fabs(dot), 1e-6f)), dot);
    float gate = ds41_sigmoid_precise(root);

    ulong xbase = (ulong(row) * p.hc + h) * p.dim;
    ulong vbase = (ulong(row) * (p.hc + 1u) + p.hc) * p.dim;
    for (uint j = lid; j < p.dim; j += nt) {
        out[xbase + j] = bfloat(float(x[xbase + j]) + gate * float(kv[vbase + j]));
    }
}

/* 3j2. GPU-Direct Engram Gather+Dequant (MXFP8/MXFP4/BF16, VRAM or SSD-staged -> 0-bit-diff! 0 B TG GOLD!) */
struct Ds41EngramGatherP {
    uint num_lookups; uint head_dim; uint codec; uint table_rows;
    uint use_row_ids; uint pad0; uint pad1; uint pad2;
};

kernel void be_ds41_engram_gather_dequant(
    const device uint8_t *weights [[buffer(0)]],
    const device uint8_t *scales [[buffer(1)]],
    const device uint *row_ids [[buffer(2)]],
    device bfloat *out_bf16 [[buffer(3)]],
    constant Ds41EngramGatherP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint li = gid.y;
    if (li >= p.num_lookups || d >= p.head_dim) return;
    uint rid = (p.use_row_ids != 0u) ? (row_ids[li] % max(p.table_rows, 1u)) : li;
    if (p.codec == 2u) {
        const device bfloat *wb = reinterpret_cast<const device bfloat *>(weights);
        out_bf16[ulong(li) * p.head_dim + d] = wb[ulong(rid) * p.head_dim + d];
        return;
    }
    uint g = d >> 5u;
    float sc = ds41_ue8m0(scales[ulong(rid) * (p.head_dim >> 5u) + g]);
    if (p.codec == 0u) {
        float wv = ds41_fp8_e4m3(weights[ulong(rid) * p.head_dim + d]);
        out_bf16[ulong(li) * p.head_dim + d] = bfloat(wv * sc);
    } else {
        uint8_t byte_v = weights[ulong(rid) * (p.head_dim >> 1u) + (d >> 1u)];
        uint nib = ((d & 1u) == 0u) ? (uint(byte_v) & 0x0Fu) : ((uint(byte_v) >> 4u) & 0x0Fu);
        ushort h = ushort(((nib & 8u) << 12u) | ((nib & 7u) << 9u));
        float wv = float(as_type<half>(h) * half(16384.0h));
        out_bf16[ulong(li) * p.head_dim + d] = bfloat(wv * sc);
    }
}

/* 3k. DSpark BF16-Fused Markov Head + 2-Bit Proxy Logits + Exact 5-Step Rescore (GOLD!) */
struct Ds41MarkovP { uint vocab; uint rank; uint mode; uint per_block; };

inline float ds41_simd_sum8(float v) {
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

inline bool ds41_better_cand(float a, int ai, float b, int bi) {
    return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
}

kernel void be_ds41_dspark_markov_bf16(
    const device bfloat *logits_bf [[buffer(0)]],
    const device bfloat *x_bf [[buffer(1)]],
    const device bfloat *w_bf [[buffer(2)]],
    device float *out_vals [[buffer(3)]],
    device int *out_ids [[buffer(4)]],
    constant Ds41MarkovP &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint grid_x [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float sx[8][33];    /* 1,056 B (1-way 0 BC!) */
    threadgroup float sh_val[64];   /*   256 B */
    threadgroup int sh_id[64];      /*   256 B */
    threadgroup uint sh_any[8];     /*    32 B -> 1,600 B (GOLD!) */

    const bool use_smem = (p.rank <= 256u);
    if (use_smem) {
        if (uint(tid) < p.rank) sx[uint(tid) >> 5u][uint(tid) & 31u] = float(x_bf[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sub_id = uint(tid) >> 3u;
    const uint sub_lane = uint(tid) & 7u;

    if (p.mode == 0u) {
        uint v = tg * 32u + sub_id;
        float dot = 0.0f;
        if (v < p.vocab) {
            const device bfloat *wr = w_bf + ulong(v) * p.rank;
            for (uint j = sub_lane; j < p.rank; j += 8u) {
                float xv = use_smem ? sx[j >> 5u][j & 31u] : float(x_bf[j]);
                dot = fma(xv, float(wr[j]), dot);
            }
        }
        float bias = ds41_simd_sum8(dot);
        if (v < p.vocab && sub_lane == 0u) out_vals[v] = float(logits_bf[v]) + bias;
        return;
    }

    float b0_val = -INFINITY, b1_val = -INFINITY;
    int b0_id = -1, b1_id = -1;
    bool has_nan = false;

    uint step = grid_x * 32u;
    for (uint v_base = tg * 32u; v_base < p.vocab; v_base += step) {
        uint v = v_base + sub_id;
        float dot = 0.0f;
        if (v < p.vocab) {
            const device bfloat *wr = w_bf + ulong(v) * p.rank;
            for (uint j = sub_lane; j < p.rank; j += 8u) {
                float xv = use_smem ? sx[j >> 5u][j & 31u] : float(x_bf[j]);
                dot = fma(xv, float(wr[j]), dot);
            }
        }
        float bias = ds41_simd_sum8(dot);
        if (v < p.vocab && sub_lane == 0u) {
            float sc = float(logits_bf[v]) + bias;
            if (isnan(sc)) has_nan = true;
            else if (ds41_better_cand(sc, int(v), b0_val, b0_id)) {
                b1_val = b0_val; b1_id = b0_id;
                b0_val = sc; b0_id = int(v);
            } else if (p.mode == 2u && ds41_better_cand(sc, int(v), b1_val, b1_id)) {
                b1_val = sc; b1_id = int(v);
            }
        }
    }

    uint sg_nan = simd_any(has_nan) ? 1u : 0u;
    if (lane == 0u) sh_any[sg] = sg_nan;
    if (sub_lane == 0u) {
        sh_val[sub_id] = b0_val; sh_id[sub_id] = b0_id;
        if (p.mode == 2u) { sh_val[32u + sub_id] = b1_val; sh_id[32u + sub_id] = b1_id; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool any_nan = false;
    for (uint s = 0u; s < 8u; ++s) any_nan = any_nan || (sh_any[s] != 0u);

    if (p.mode == 1u) {
        if (sg == 0u) {
            float bv = sh_val[lane];
            int bi = sh_id[lane];
            #define DS_M_ARGMAX(OFF) { \
                float ov = simd_shuffle_xor(bv, ushort(OFF)); \
                int oi = simd_shuffle_xor(bi, ushort(OFF)); \
                if (ds41_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; } \
            }
            DS_M_ARGMAX(16); DS_M_ARGMAX(8); DS_M_ARGMAX(4); DS_M_ARGMAX(2); DS_M_ARGMAX(1);
            #undef DS_M_ARGMAX
            if (lane == 0u) { out_vals[tg] = bv; out_ids[tg] = any_nan ? -2 : bi; }
        }
        return;
    }

    if (sg == 0u) {
        uint out_base = tg * p.per_block;
        for (uint k = 0u; k < p.per_block; ++k) {
            float bv = sh_val[lane];
            int bi = sh_id[lane];
            uint bslot = uint(lane);
            if (ds41_better_cand(sh_val[uint(lane) + 32u], sh_id[uint(lane) + 32u], bv, bi)) {
                bv = sh_val[uint(lane) + 32u]; bi = sh_id[uint(lane) + 32u]; bslot = uint(lane) + 32u;
            }
            #define DS_M_ARGMAX_S(OFF) { \
                float ov = simd_shuffle_xor(bv, ushort(OFF)); \
                int oi = simd_shuffle_xor(bi, ushort(OFF)); \
                uint os = simd_shuffle_xor(bslot, ushort(OFF)); \
                if (ds41_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; bslot = os; } \
            }
            DS_M_ARGMAX_S(16); DS_M_ARGMAX_S(8); DS_M_ARGMAX_S(4); DS_M_ARGMAX_S(2); DS_M_ARGMAX_S(1);
            #undef DS_M_ARGMAX_S
            if (lane == 0u) {
                out_vals[out_base + k] = bv;
                out_ids[out_base + k] = any_nan ? -2 : bi;
                if (bi >= 0) { sh_id[bslot] = -1; sh_val[bslot] = -INFINITY; }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Ds41Proxy2P {
    uint vocab; uint K; uint rows; uint group_size;
    uint words; uint groups; uint pad0; uint pad1;
};

/* 2-Bit Affine Proxy LM Head Logits (0 B TG, GOLD!) */
kernel void be_ds41_dspark_proxy2_logits(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_proxy [[buffer(1)]],
    const device uint *sb_proxy [[buffer(2)]],
    device bfloat *logits_bf [[buffer(3)]],
    constant Ds41Proxy2P &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint v = tg * 8u + uint(sg);
    if (v >= p.vocab) return;
    const device uint *wp = w_proxy + ulong(v) * p.words;
    const device uint *sbp = sb_proxy + ulong(v) * p.groups;
    bool gs128 = (p.group_size == 128u);
    uint words_per_g = gs128 ? 8u : 4u;
    uint groups_per_step = gs128 ? 4u : 8u;
    uint gg = gs128 ? (uint(lane) >> 3u) : (uint(lane) >> 2u);
    uint w_in_g = gs128 ? (uint(lane) & 7u) : (uint(lane) & 3u);

    for (uint r = 0u; r < p.rows; ++r) {
        float acc = 0.0f;
        const device bfloat *xr = x + ulong(r) * p.K;
        for (uint g0 = 0u; g0 < p.groups; g0 += groups_per_step) {
            uint g = g0 + gg;
            if (g < p.groups) {
                uint wi = g * words_per_g + w_in_g;
                uint pk = wp[wi];
                float2 sb = float2(as_type<half2>(sbp[g]));
                uint eb = wi * 16u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float wv = fma(sb.x, float((pk >> (2u * j)) & 3u), sb.y);
                    acc = fma(wv, float(xr[eb + j]), acc);
                }
            }
        }
        float s = simd_sum(acc);
        if (lane == 0u) logits_bf[ulong(r) * p.vocab + v] = bfloat(s);
    }
}

struct Ds41RescoreP {
    uint rows; uint vocab; uint hidden; uint rank;
    uint anchor; uint shortlist_k; float conf_bias; uint pad0;
};

/* Exact BF16 Shortlist Rescore + Rank-256 Markov + Confidence Walk (5/5 0-ULP exact! TG = 1,024 B, GOLD!) */
kernel void be_ds41_dspark_proxy_rescore(
    const device bfloat *hidden [[buffer(0)]],      /* [rows, hidden] */
    const device bfloat *lm_head [[buffer(1)]],     /* [vocab, hidden] */
    const device int *shortlist [[buffer(2)]],      /* [rows, shortlist_k] (<= 32) */
    const device bfloat *markov_w1 [[buffer(3)]],   /* [vocab, rank] */
    const device bfloat *markov_w2 [[buffer(4)]],   /* [vocab, rank] */
    const device float *conf_proj [[buffer(5)]],    /* [hidden + rank] */
    device int *out_tokens [[buffer(6)]],           /* [rows] */
    device float *out_conf [[buffer(7)]],           /* [rows] */
    constant Ds41RescoreP &p [[buffer(8)]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float sx[256]; /* 1,024 B (GOLD!) */
    uint prev = p.anchor;
    bool valid = true;

    for (uint row = 0u; row < p.rows; ++row) {
        const device bfloat *hr = hidden + ulong(row) * p.hidden;
        for (uint j = uint(lane); j < min(p.rank, 256u); j += 32u) {
            sx[j] = float(markov_w1[ulong(prev) * p.rank + j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        int cand = (uint(lane) < p.shortlist_k) ? shortlist[row * p.shortlist_k + lane] : -1;
        float score = -INFINITY;
        bool bad = false;
        if (valid && uint(lane) < p.shortlist_k) {
            if (cand < 0 || uint(cand) >= p.vocab) {
                bad = true;
            } else {
                const device bfloat *lh = lm_head + ulong(cand) * p.hidden;
                float logit = 0.0f;
                for (uint j = 0u; j < p.hidden; ++j) {
                    logit = logit + float(hr[j]) * float(lh[j]);
                }
                float base_l = float(bfloat(logit));
                const device bfloat *w2 = markov_w2 + ulong(cand) * p.rank;
                float mdot = 0.0f;
                for (uint r = 0u; r < p.rank; ++r) {
                    float w1v = (r < 256u) ? sx[r] : float(markov_w1[ulong(prev) * p.rank + r]);
                    mdot = mdot + w1v * float(w2[r]);
                }
                score = base_l + mdot;
                bad = !isfinite(score);
            }
        }
        if (lane == 0u && valid) {
            float cs = 0.0f;
            for (uint j = 0u; j < p.hidden; ++j) cs = cs + float(hr[j]) * conf_proj[j];
            for (uint r = 0u; r < p.rank; ++r) {
                float w1v = (r < 256u) ? sx[r] : float(markov_w1[ulong(prev) * p.rank + r]);
                cs = cs + w1v * conf_proj[p.hidden + r];
            }
            float z = p.conf_bias + cs;
            bad = bad || !isfinite(z);
            out_conf[row] = z;
        }
        valid = valid && !simd_any(bad);
        float best = simd_max(score);
        uint chosen = simd_min((uint(lane) < p.shortlist_k && score == best) ? uint(cand) : 0xffffffffu);
        if (lane == 0u) out_tokens[row] = valid ? int(chosen) : -1;
        prev = valid ? chosen : p.anchor;
    }
}

/* ============================================================================
 * 3l. Wave 21A Glue Kernels for Full 40-Layer DS4.1 Forward Pass (ALL GOLD, 0 BC)
 * ============================================================================ */

kernel void be_ds41_init_h4_f32(
    const device float *emb_f32 [[buffer(0)]],
    device bfloat *h4_bf16 [[buffer(1)]],
    device float *pre_init [[buffer(2)]],
    constant uint2 &md [[buffer(3)]], /* (M, D) */
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= md.y || m >= md.x) return;
    bfloat v = bfloat(emb_f32[ulong(m) * md.y + d]);
    ulong base = ulong(m) * 4ul * md.y + d;
    h4_bf16[base + 0ul * md.y] = v;
    h4_bf16[base + 1ul * md.y] = v;
    h4_bf16[base + 2ul * md.y] = v;
    h4_bf16[base + 3ul * md.y] = v;
    if (d < 4u) pre_init[ulong(m) * 4ul + d] = 0.25f;
}

kernel void be_ds41_f32_to_bf16(
    const device float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = bfloat(src[gid]);
}

kernel void be_ds41_bf16_to_f32(
    const device bfloat *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = float(src[gid]);
}

struct Ds41RmsP { uint rows; uint dim; float eps; uint out_f32; };

kernel void be_ds41_rmsnorm_bf16(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *w [[buffer(1)]],
    device bfloat *out_bf16 [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant Ds41RmsP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float sm[8];
    const device bfloat *xr = x + ulong(row) * p.dim;
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) { float v = float(xr[i]); sq = fma(v, v, sq); }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = metal::precise::rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device bfloat *ob = out_bf16 + ulong(row) * p.dim;
    device float *of = out_f32 + ulong(row) * p.dim;
    for (uint i = tid; i < p.dim; i += 256u) {
        bfloat nb = bfloat(float(xr[i]) * inv);
        bfloat y = bfloat(float(w[i]) * float(nb));
        ob[i] = y;
        if (p.out_f32 != 0u) of[i] = float(y);
    }
}

struct Ds41RopeTailP { uint rows; uint heads; uint dim; uint rotary; uint start_pos; uint inverse; uint pad0; uint pad1; };

kernel void be_ds41_rope_tail64_bf16(
    device bfloat *x [[buffer(0)]],
    const device float *inv_freq [[buffer(1)]],
    constant Ds41RopeTailP &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint pair = gid.x, h = gid.y, m = gid.z;
    if (pair >= (p.rotary >> 1u) || h >= p.heads || m >= p.rows) return;
    uint col = (p.dim - p.rotary) + pair * 2u;
    ulong idx = (ulong(m) * p.heads + h) * p.dim + col;
    float a = float(x[idx]), b = float(x[idx + 1ul]);
    float ang = float(p.start_pos + m) * inv_freq[pair];
    float cs = metal::precise::cos(ang);
    float sn = (p.inverse != 0u) ? (-metal::precise::sin(ang)) : metal::precise::sin(ang);
    x[idx]       = bfloat(a * cs - b * sn);
    x[idx + 1ul] = bfloat(a * sn + b * cs);
}

kernel void be_ds41_hc_post_expand_only(
    const device bfloat *x_in [[buffer(0)]],
    const device bfloat *branch [[buffer(1)]],
    const device float *post [[buffer(2)]],
    const device float *comb [[buffer(3)]],
    device bfloat *x_out [[buffer(4)]],
    constant uint2 &md [[buffer(5)]], /* (M, D) */
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= md.y || m >= md.x) return;
    float bv = float(branch[ulong(m) * md.y + d]);
    float x0 = float(x_in[(ulong(m) * 4ul + 0ul) * md.y + d]);
    float x1 = float(x_in[(ulong(m) * 4ul + 1ul) * md.y + d]);
    float x2 = float(x_in[(ulong(m) * 4ul + 2ul) * md.y + d]);
    float x3 = float(x_in[(ulong(m) * 4ul + 3ul) * md.y + d]);
    const device float *cm = comb + ulong(m) * 16ul;
    const device float *pm = post + ulong(m) * 4ul;
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h) {
        float a = fma(cm[0u * 4u + h], x0, fma(cm[1u * 4u + h], x1, fma(cm[2u * 4u + h], x2, cm[3u * 4u + h] * x3)));
        x_out[(ulong(m) * 4ul + h) * md.y + d] = bfloat(fma(pm[h], bv, a));
    }
}

kernel void be_ds41_hc_final_collapse_norm(
    const device bfloat *h4 [[buffer(0)]],
    const device float *pre [[buffer(1)]],
    const device bfloat *norm_w [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    device bfloat *out_bf16 [[buffer(4)]],
    constant Ds41RmsP &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float sm[8];
    const device float *pr = pre + ulong(row) * 4ul;
    float p0 = pr[0], p1 = pr[1], p2 = pr[2], p3 = pr[3];
    ulong hb = ulong(row) * 4ul * p.dim;
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float c = float(h4[hb + 0ul * p.dim + i]) * p0 + float(h4[hb + 1ul * p.dim + i]) * p1
                + float(h4[hb + 2ul * p.dim + i]) * p2 + float(h4[hb + 3ul * p.dim + i]) * p3;
        float cb = float(bfloat(c));
        sq = fma(cb, cb, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = metal::precise::rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        float c = float(h4[hb + 0ul * p.dim + i]) * p0 + float(h4[hb + 1ul * p.dim + i]) * p1
                + float(h4[hb + 2ul * p.dim + i]) * p2 + float(h4[hb + 3ul * p.dim + i]) * p3;
        bfloat nb = bfloat(float(bfloat(c)) * inv);
        bfloat y = bfloat(float(norm_w[i]) * float(nb));
        out_f32[ulong(row) * p.dim + i] = float(y);
        if (p.out_f32 != 0u) out_bf16[ulong(row) * p.dim + i] = y;
    }
}

/* Ratio-2 / Ratio-1 KV Compressor + comp_norm + idx_wk + idx_k_norm + YaRN RoPE (TG = 2,592 B, GOLD!) */
struct Ds41CompFinP {
    uint ratio; uint comp_start; uint has_carry; uint n_out;
    uint do_ik; float rms_eps; uint pad0; uint pad1;
};

kernel void be_ds41_kv_compress_finalize(
    const device bfloat *ckv_in [[buffer(0)]],
    const device bfloat *cgate_in [[buffer(1)]],
    const device float *carry_ckv [[buffer(2)]],
    const device float *carry_cgate [[buffer(3)]],
    const device bfloat *comp_norm [[buffer(4)]],
    const device bfloat *idx_wk [[buffer(5)]],
    const device bfloat *idx_k_norm [[buffer(6)]],
    const device float *yarn_inv [[buffer(7)]],
    device bfloat *kv_pool_bf16 [[buffer(8)]],
    device bfloat *ik_pool_bf16 [[buffer(9)]],
    constant Ds41CompFinP &p [[buffer(10)]],
    uint o [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (o >= p.n_out) return;
    threadgroup float s_kv[512]; /* 2,048 B */
    threadgroup float s_ik[128]; /*   512 B */
    threadgroup float s_w[8];    /*    32 B -> 2,592 B (GOLD!) */

    float sq = 0.0f;
    for (uint d = tid; d < 512u; d += 256u) {
        float pooled = 0.0f;
        if (p.ratio == 2u) {
            float ka, sa, kb, sb;
            if (p.has_carry != 0u && o == 0u) {
                ka = float(bfloat(carry_ckv[d])); sa = float(bfloat(carry_cgate[d]));
                kb = float(ckv_in[d]); sb = float(cgate_in[d]);
            } else {
                uint ma = (p.has_carry != 0u) ? (2u * o - 1u) : (2u * o);
                uint mb = ma + 1u;
                ka = float(ckv_in[ulong(ma) * 512ul + d]); sa = float(cgate_in[ulong(ma) * 512ul + d]);
                kb = float(ckv_in[ulong(mb) * 512ul + d]); sb = float(cgate_in[ulong(mb) * 512ul + d]);
            }
            float mx = max(sa, sb);
            float ea = metal::precise::exp(sa - mx), eb = metal::precise::exp(sb - mx);
            pooled = float(bfloat((ka * ea + kb * eb) / (ea + eb)));
        } else {
            pooled = float(ckv_in[ulong(o) * 512ul + d]);
        }
        s_kv[d] = pooled;
        sq = fma(pooled, pooled, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) s_w[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_w[lane] : 0.0f);
        if (lane == 0u) s_w[0] = metal::precise::rsqrt(tot / 512.0f + p.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_kv = s_w[0];
    for (uint d = tid; d < 512u; d += 256u) {
        s_kv[d] = float(bfloat(s_kv[d] * inv_kv * float(comp_norm[d])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.do_ik != 0u) {
        for (uint h = sg; h < 128u; h += 8u) {
            const device bfloat *wr = idx_wk + ulong(h) * 512ul;
            float acc = 0.0f;
            for (uint d = lane; d < 512u; d += 32u) acc = fma(s_kv[d], float(wr[d]), acc);
            acc = simd_sum(acc);
            if (lane == 0u) s_ik[h] = float(bfloat(acc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sq_ik = (tid < 128u) ? (s_ik[tid] * s_ik[tid]) : 0.0f;
        sq_ik = simd_sum(sq_ik);
        if (lane == 0u) s_w[sg] = sq_ik;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? s_w[lane] : 0.0f);
            if (lane == 0u) s_w[0] = metal::precise::rsqrt(tot / 128.0f + p.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) s_ik[tid] = float(bfloat(s_ik[tid] * s_w[0] * float(idx_k_norm[tid])));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u) {
        float rope_pos = float((p.comp_start + o) * p.ratio);
        float ang = rope_pos * yarn_inv[tid];
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        uint jk = 448u + tid * 2u;
        float a = s_kv[jk], b = s_kv[jk + 1u];
        s_kv[jk] = a * cs - b * sn; s_kv[jk + 1u] = a * sn + b * cs;
        if (p.do_ik != 0u) {
            uint ji = 64u + tid * 2u;
            float ia = s_ik[ji], ib = s_ik[ji + 1u];
            s_ik[ji] = ia * cs - ib * sn; s_ik[ji + 1u] = ia * sn + ib * cs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong dst_o = ulong(p.comp_start + o);
    for (uint d = tid; d < 512u; d += 256u) kv_pool_bf16[dst_o * 512ul + d] = bfloat(s_kv[d]);
    if (p.do_ik != 0u && tid < 128u) ik_pool_bf16[dst_o * 128ul + tid] = bfloat(s_ik[tid]);
}

kernel void be_ds41_swiglu_clamp10_f32(
    const device float *g [[buffer(0)]],
    const device float *u [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant float &lim [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) out[gid] = ds41_clamped_swiglu(g[gid], u[gid], lim);
}

kernel void be_ds41_add_f32_to_bf16(
    const device float *a [[buffer(0)]],
    const device float *b [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) out[gid] = bfloat(a[gid] + b[gid]);
}

/* MXFP8 Grouped wo_a (o_groups=8, o_lora=1024, group_in=4096, 0 B TG, GOLD!) */
kernel void be_ds41_mxfp8_o_group_proj(
    const device bfloat *x [[buffer(0)]],
    const device uint8_t *wo_a_w [[buffer(1)]],
    const device uint8_t *wo_a_s [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant Ds41OGroupP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint r_out = tgid.x * 4u + uint(sg);
    uint grp = tgid.y;
    uint row = tgid.z;
    if (row >= p.rows || grp >= p.o_groups || r_out >= p.o_lora_rank) return;
    const device bfloat *xr = x + (ulong(row) * p.o_groups + grp) * p.group_in;
    ulong w_row = ulong(grp) * p.o_lora_rank + r_out;
    const device uint8_t *wr = wo_a_w + w_row * p.group_in;
    const device uint8_t *sr = wo_a_s + w_row * (p.group_in >> 5u);
    float acc = 0.0f;
    uint n_blk32 = p.group_in >> 5u;
    for (uint b = uint(lane); b < n_blk32; b += 32u) {
        float sc = ds41_ue8m0(sr[b]);
        uint base = b << 5u;
        float ba = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 32u; j += 4u) {
            uint col = base + j;
            ba = fma(float(xr[col + 0u]), ds41_fp8_e4m3(wr[col + 0u]),
                 fma(float(xr[col + 1u]), ds41_fp8_e4m3(wr[col + 1u]),
                 fma(float(xr[col + 2u]), ds41_fp8_e4m3(wr[col + 2u]),
                 fma(float(xr[col + 3u]), ds41_fp8_e4m3(wr[col + 3u]), ba))));
        }
        acc = fma(ba, sc, acc);
    }
    float s = simd_sum(acc);
    if (lane == 0u) out_f32[(ulong(row) * p.o_groups + grp) * p.o_lora_rank + r_out] = s;
}

/* Capture 4-stream mean tap into 128-slot circular ring for DSpark (0 B TG, GOLD!) */
kernel void be_ds41_capture_mean_tap(
    const device bfloat *h4 [[buffer(0)]],
    device bfloat *taps_ring [[buffer(1)]], /* [128, 3, D] */
    constant uint4 &p [[buffer(2)]],        /* (M, D, start_pos, tap_idx) */
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.y || m >= p.x) return;
    if (m + 128u < p.x) return; /* only the newest 128 rows: older ones share their slot */
    ulong hb = ulong(m) * 4ul * p.y + d;
    float mean = 0.25f * (float(h4[hb + 0ul * p.y]) + float(h4[hb + 1ul * p.y])
                        + float(h4[hb + 2ul * p.y]) + float(h4[hb + 3ul * p.y]));
    uint slot = (p.z + m) & 127u;
    taps_ring[(ulong(slot) * 3ul + p.w) * p.y + d] = bfloat(mean);
}

/* Grouped MoE Prefill Helpers: gather sorted routes + scatter weighted down (0 B TG, GOLD!) */
kernel void be_ds41_moe_prefill_scatter_add(
    const device float *sorted_dn [[buffer(0)]], /* [routes, D] */
    const device int *sorted_route [[buffer(1)]],/* [routes] -> original m*topk+slot */
    const device float *route_w [[buffer(2)]],   /* [routes] */
    const device float *shared_f32 [[buffer(3)]],/* [M, D] */
    device bfloat *out_bf16 [[buffer(4)]],       /* [M, D] */
    constant uint4 &p [[buffer(5)]],             /* (M, D, topk, has_shared) */
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.y || m >= p.x) return;
    /* inverse map stored in sorted_route[m * topk + slot] = sorted_pos */
    float acc = (p.w != 0u) ? shared_f32[ulong(m) * p.y + d] : 0.0f;
    for (uint s = 0u; s < p.z; ++s) {
        uint r = m * p.z + s;
        int sp = sorted_route[r];
        if (sp >= 0) acc = fma(route_w[r], sorted_dn[ulong(sp) * p.y + d], acc);
    }
    out_bf16[ulong(m) * p.y + d] = bfloat(acc);
}

kernel void be_ds41_moe_prefill_gather_bf16(
    const device float *x_in [[buffer(0)]],       /* [M, K] */
    const device int *sorted_route [[buffer(1)]], /* [routes] -> original route m*topk+slot */
    device bfloat *x_sorted [[buffer(2)]],        /* [routes, K] */
    constant uint4 &p [[buffer(3)]],              /* (routes, K, topk, unused) */
    uint2 gid [[thread_position_in_grid]])
{
    uint k = gid.x, r = gid.y;
    if (k >= p.y || r >= p.x) return;
    x_sorted[ulong(r) * p.y + k] = bfloat(x_in[ulong(uint(sorted_route[r]) / p.z) * p.y + k]);
}
)MSL";

/* ============================================================================
 * PART 2: Metal 4.0 NAX Extreme Roofline Shader Suite (Apple10 M5, GOLD!)
 *   - ALL kernels <= 8,192 B TG SRAM (GOLD 4 TGs/core), 0 B alloca, 0 BC, MaxT=1024
 *   - ZERO DRAM weight materialization; direct register/TG decode into NAX tiles
 * ============================================================================ */

static const char *kMetalDS41NaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

/* M5 NAX 16x16 Fragment Coordinate Mapping (zero get_multidimensional_index -> 0 B alloca!) */
inline short2 ds41_nax_frag_coord(uint lane) {
    short qid = short(lane >> 2u);
    short fm  = (qid & 4) | short((lane >> 1u) & 3u);
    short fn  = ((qid & 2) | short(lane & 1u)) * 4;
    return short2(fn, fm);
}

inline float ds41_nax_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float ds41_nax_clamped_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return (g * ds41_nax_sigmoid(g)) * u;
}

inline float ds41_nax_half_step_scale(float step_amax) {
    if (!isfinite(step_amax) || step_amax == 0.0f ||
        (step_amax <= 32768.0f && step_amax >= 6.103515625e-5f)) {
        return 1.0f;
    }
    uint bits = as_type<uint>(step_amax);
    int exp_unbiased = int((bits >> 23u) & 0xFFu) - 126;
    if ((bits & 0x7F800000u) == 0u) {
        uint nb = as_type<uint>(step_amax * 16777216.0f);
        exp_unbiased = int((nb >> 23u) & 0xFFu) - 150;
    }
    int shift = clamp(exp_unbiased - 10, -50, 110);
    return as_type<float>(uint(shift + 127) << 23u);
}

inline float ds41_nax_round_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return as_type<float>(u & 0xFFFF0000u);
}

inline half4 ds41_nax_e2m1x4_to_half4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}

inline float ds41_nax_fp8_e4m3(uint8_t b) {
    uint v = uint(b) & 0x7Fu;
    if (v == 0x7Fu) return 0.0f;
    ushort h = ushort(((uint(b) & 0x80u) << 8u) | (v << 7u));
    return float(as_type<half>(h) * half(256.0h));
}

inline float ds41_nax_ue8m0(uint8_t s) {
    if (s == 255u) return 0.0f;
    return as_type<float>((s == 0u) ? 0x00400000u : (uint(s) << 23u));
}

inline float ds41_nax_jangh2_level(uint q) {
    float u = float(q & 3u) - 1.5f;
    return u * fma(0.05065f, u * u, 0.8929999999999999f);
}

inline float ds41_nax_jangh4_level(uint q) {
    float u = float(q & 15u) - 7.5f;
    return u * fma(0.002100000000000002f, u * u, 0.2405f);
}

template <uint SH>
inline uint ds41_nax_jt_pair_u32(uint u, uint mult, half2 inv_std_h, half2 neg_mu_isd_h) {
    uint state = (SH == 0u) ? (u & 4095u) : metal::extract_bits(u, SH, 12u);
    half2 raw_h = as_type<half2>(((state * mult) & 0x8fff8fffu) | 0x30003000u);
    return as_type<uint>(fma(raw_h, inv_std_h, neg_mu_isd_h));
}

struct Ds41NaxTileInfo { int row; int expert; short tgp_bm; bool ok; };

template <int BM>
inline Ds41NaxTileInfo ds41_nax_schedule_tile(
    const device int *offsets, int experts, int routes, int tile, uint lane)
{
    int tiles_before = 0;
    for (int e = 0; e < experts; e += 32) {
        int g = e + int(lane);
        int start = routes, end = routes;
        if (g < experts) {
            start = offsets[g];
            end = (g + 1 < experts) ? offsets[g + 1] : routes;
        }
        int cnt = max(0, end - start);
        int n_tiles = (cnt + BM - 1) / BM;
        int tiles_through = tiles_before + simd_prefix_inclusive_sum(n_tiles);
        int owner = int(simd_sum(int(tiles_through <= tile)));
        if (owner < 32) {
            int expert = e + owner;
            if (expert >= experts) return Ds41NaxTileInfo{0, 0, 0, false};
            int g_start = offsets[expert];
            int g_end = (expert + 1 < experts) ? offsets[expert + 1] : routes;
            int g_before = simd_sum(int(lane) == owner ? (tiles_through - n_tiles) : 0);
            int row = g_start + (tile - g_before) * BM;
            short tgp_bm = short(min(BM, g_end - row));
            return Ds41NaxTileInfo{row, expert, tgp_bm, tgp_bm > 0};
        }
        tiles_before += simd_sum(n_tiles);
    }
    return Ds41NaxTileInfo{0, 0, 0, false};
}

/* ============================================================================
 * 1. M5 NAX JANGHT / jangtq2 v2 Grouped MoE Prefill (b2..b6, jh2, jh4, cb2)
 *    BM=32, BN=64, BK=32, 4 SGs (WM=2, WN=2):
 *    Ws[64][34] (4,352 B, 1-way 0 BC!) + Xs[32][40] (2,560 B, 1-way 0 BC!) + row_scale[32] (128 B) = 7,040 B (GOLD!)
 * ============================================================================ */

struct Ds41NaxJangMoeP {
    uint N; uint K; uint words; uint experts;
    uint routes; uint codec; uint mult; uint outliers;
    float mean0; float mean1; float inv_std0; float inv_std1;
    uint has_outliers; uint in_div; float swiglu_limit; uint use_in_perm;
};

template <uint CODEC>
inline void ds41_nax_decode_16cols_half(
    const device uint *rp, uint st, uint win, uint mult,
    half2 inv_std_h, half2 neg_mu_isd_h, half4 cb_h,
    threadgroup half *out_p)
{
    threadgroup uint *out_u = reinterpret_cast<threadgroup uint *>(out_p);
    if constexpr (CODEC == 2u) {
        uint w0 = rp[st];
        uint w1 = (win != 0u) ? rp[st + 1u] : 0u;
        uint u0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
        out_u[0] = ds41_nax_jt_pair_u32<0u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[1] = ds41_nax_jt_pair_u32<2u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[2] = ds41_nax_jt_pair_u32<4u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[3] = ds41_nax_jt_pair_u32<6u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[4] = ds41_nax_jt_pair_u32<8u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[5] = ds41_nax_jt_pair_u32<10u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[6] = ds41_nax_jt_pair_u32<12u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[7] = ds41_nax_jt_pair_u32<14u>(u0, mult, inv_std_h, neg_mu_isd_h);
    } else if constexpr (CODEC == 3u) {
        uint bit0 = 48u * st + 24u * win;
        uint word0 = bit0 >> 5u, rem = bit0 & 31u;
        uint w0 = rp[word0], w1 = (rem != 0u) ? rp[word0 + 1u] : 0u;
        uint u0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << (32u - rem)));
        out_u[0] = ds41_nax_jt_pair_u32<0u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[1] = ds41_nax_jt_pair_u32<2u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[2] = ds41_nax_jt_pair_u32<6u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[3] = ds41_nax_jt_pair_u32<8u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[4] = ds41_nax_jt_pair_u32<12u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[5] = ds41_nax_jt_pair_u32<14u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[6] = ds41_nax_jt_pair_u32<18u>(u0, mult, inv_std_h, neg_mu_isd_h);
        out_u[7] = ds41_nax_jt_pair_u32<20u>(u0, mult, inv_std_h, neg_mu_isd_h);
    } else if constexpr (CODEC == 4u) {
        const device uint *p0 = rp + (st << 1u) + win;
        uint w0 = p0[0], w1 = p0[1];
        uint u1 = (w0 >> 24u) | (w1 << 8u);
        out_u[0] = ds41_nax_jt_pair_u32<0u>(w0, mult, inv_std_h, neg_mu_isd_h);
        out_u[1] = ds41_nax_jt_pair_u32<4u>(w0, mult, inv_std_h, neg_mu_isd_h);
        out_u[2] = ds41_nax_jt_pair_u32<8u>(w0, mult, inv_std_h, neg_mu_isd_h);
        out_u[3] = ds41_nax_jt_pair_u32<12u>(w0, mult, inv_std_h, neg_mu_isd_h);
        out_u[4] = ds41_nax_jt_pair_u32<16u>(w0, mult, inv_std_h, neg_mu_isd_h);
        out_u[5] = ds41_nax_jt_pair_u32<20u>(w0, mult, inv_std_h, neg_mu_isd_h);
        out_u[6] = ds41_nax_jt_pair_u32<0u>(u1, mult, inv_std_h, neg_mu_isd_h);
        out_u[7] = ds41_nax_jt_pair_u32<4u>(u1, mult, inv_std_h, neg_mu_isd_h);
    } else if constexpr (CODEC == 5u) {
        uint bit0 = 80u * st + 40u * win;
        uint word0 = bit0 >> 5u, rem = bit0 & 31u;
        uint w0 = rp[word0], w1 = rp[word0 + 1u];
        uint w2 = (rem > 16u) ? rp[word0 + 2u] : 0u;
        uint lsh = (32u - rem) & 31u;
        uint v0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << lsh));
        uint v1 = (rem == 0u) ? w1 : ((rem > 16u) ? ((w1 >> rem) | (w2 << lsh)) : (w1 >> rem));
        uint u1 = (v0 >> 24u) | (v1 << 8u);
        out_u[0] = ds41_nax_jt_pair_u32<0u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[1] = ds41_nax_jt_pair_u32<4u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[2] = ds41_nax_jt_pair_u32<10u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[3] = ds41_nax_jt_pair_u32<14u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[4] = ds41_nax_jt_pair_u32<20u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[5] = ds41_nax_jt_pair_u32<0u>(u1, mult, inv_std_h, neg_mu_isd_h);
        out_u[6] = ds41_nax_jt_pair_u32<6u>(u1, mult, inv_std_h, neg_mu_isd_h);
        out_u[7] = ds41_nax_jt_pair_u32<10u>(u1, mult, inv_std_h, neg_mu_isd_h);
    } else if constexpr (CODEC == 6u) {
        const device uint *p0 = rp + 3u * st + win;
        uint w0 = p0[0], w1 = p0[1], w2 = (win != 0u) ? p0[2] : 0u;
        uint v0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
        uint v1 = (win == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
        uint u1 = (v0 >> 24u) | (v1 << 8u);
        out_u[0] = ds41_nax_jt_pair_u32<0u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[1] = ds41_nax_jt_pair_u32<6u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[2] = ds41_nax_jt_pair_u32<12u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[3] = ds41_nax_jt_pair_u32<18u>(v0, mult, inv_std_h, neg_mu_isd_h);
        out_u[4] = ds41_nax_jt_pair_u32<0u>(u1, mult, inv_std_h, neg_mu_isd_h);
        out_u[5] = ds41_nax_jt_pair_u32<6u>(u1, mult, inv_std_h, neg_mu_isd_h);
        out_u[6] = ds41_nax_jt_pair_u32<12u>(u1, mult, inv_std_h, neg_mu_isd_h);
        out_u[7] = ds41_nax_jt_pair_u32<18u>(u1, mult, inv_std_h, neg_mu_isd_h);
    } else if constexpr (CODEC == 12u) {
        threadgroup half2 *out_h2 = reinterpret_cast<threadgroup half2 *>(out_p);
        uint w = rp[st * 2u + win];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            out_h2[k] = half2(half(ds41_nax_jangh2_level(w >> (4u * k))),
                              half(ds41_nax_jangh2_level(w >> (4u * k + 2u))));
        }
    } else if constexpr (CODEC == 14u) {
        threadgroup half2 *out_h2 = reinterpret_cast<threadgroup half2 *>(out_p);
        uint w0 = rp[st * 4u + win * 2u + 0u];
        uint w1 = rp[st * 4u + win * 2u + 1u];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            out_h2[k]      = half2(half(ds41_nax_jangh4_level(w0 >> (8u * k))),
                                   half(ds41_nax_jangh4_level(w0 >> (8u * k + 4u))));
            out_h2[4u + k] = half2(half(ds41_nax_jangh4_level(w1 >> (8u * k))),
                                   half(ds41_nax_jangh4_level(w1 >> (8u * k + 4u))));
        }
    } else {
        threadgroup half2 *out_h2 = reinterpret_cast<threadgroup half2 *>(out_p);
        uint w = rp[st * 2u + win];
        #define DS_NAX_CB2(Q) (((Q) & 2u) ? (((Q) & 1u) ? cb_h.w : cb_h.z) : (((Q) & 1u) ? cb_h.y : cb_h.x))
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            out_h2[k] = half2(DS_NAX_CB2(w >> (4u * k)), DS_NAX_CB2(w >> (4u * k + 2u)));
        }
        #undef DS_NAX_CB2
    }
}

template <uint CODEC>
inline void ds41_jangtq2_nax_core(
    const device float *x_rot,
    const device uint *packed,
    const device float *scales_f32,
    const device half *scales_f16,
    const device float *codebook,
    const device int *offsets,
    const device float *x_orig,
    const device int *ocol,
    const device half *wout,
    const device int *in_perm,
    device float *out,
    constant Ds41NaxJangMoeP &p,
    threadgroup half (*Ws)[34],
    threadgroup half (*Xs)[40],
    threadgroup float *row_scale,
    uint3 tgid,
    ushort sg,
    ushort lane)
{
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int W_PAD = 34;
    constexpr int X_PAD = 40;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    const uint tid = uint(sg) * 32u + uint(lane);
    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane); /* 32 distinct rows/SG -> 1-way! */
    const uint w_win = uint(sg) & 1u;
    const uint x_row_local = tid >> 2u;
    const uint x_lane4 = tid & 3u;
    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    float cb_scale = 1.0f;
    half4 cb_h(0.0h);
    if constexpr (CODEC == 16u) {
        float f0 = codebook[0], f1 = codebook[1], f2 = codebook[2], f3 = codebook[3];
        float cmax = max(max(fabs(f0), fabs(f1)), max(fabs(f2), fabs(f3)));
        if (isfinite(cmax) && cmax > 0.0f && (cmax > 16384.0f || cmax < 0.0625f)) {
            cb_scale = cmax;
            float inv = 1.0f / cmax;
            cb_h = half4(half(f0 * inv), half(f1 * inv), half(f2 * inv), half(f3 * inv));
        } else {
            cb_h = half4(half(f0), half(f1), half(f2), half(f3));
        }
    }

    const device uint *w_exp = packed + ulong(expert) * ulong(p.N) * ulong(p.words);
    const uint w_gn = y_col + w_row_local;
    const device uint *w_rp = (w_gn < p.N) ? (w_exp + ulong(w_gn) * ulong(p.words)) : w_exp;

    const uint wm = uint(sg) >> 1u; /* 0..1 (16 rows/SG) */
    const uint wn = uint(sg) & 1u;  /* 0..1 (32 cols/SG) */
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y);
    const uint fn = uint(sc.x);

    constexpr auto desc_acc = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, metal::execution_simdgroup> op_acc;
    matmul2d<desc_mul, metal::execution_simdgroup> op_mul;

    using a_ext = extents<int, 32, 16>;
    using b_ext = extents<int, 32, 32>;
    using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;

    auto ct_acc = op_acc.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    auto ct_tmp = op_mul.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) ct_acc[i] = 0.0f;

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint k_base = st * uint(BK);
        float2 x0(0.0f), x1(0.0f), x2(0.0f), x3(0.0f);
        if (int(x_row_local) < int(tgp_bm)) {
            const device float *xp = x_rot + ulong(y_row + int(x_row_local)) * ulong(p.K) + k_base + x_lane4 * 2u;
            x0 = *(const device float2 *)(xp + 0u);
            x1 = *(const device float2 *)(xp + 8u);
            x2 = *(const device float2 *)(xp + 16u);
            x3 = *(const device float2 *)(xp + 24u);
        }
        float am = max(max(max(fabs(x0.x), fabs(x0.y)), max(fabs(x1.x), fabs(x1.y))),
                       max(max(fabs(x2.x), fabs(x2.y)), max(fabs(x3.x), fabs(x3.y))));
        am = max(am, simd_shuffle_xor(am, ushort(1)));
        am = max(am, simd_shuffle_xor(am, ushort(2)));
        float sc_step = ds41_nax_half_step_scale(am);
        float inv_s = (sc_step == 1.0f) ? 1.0f : (1.0f / sc_step);
        if (x_lane4 == 0u) row_scale[x_row_local] = sc_step;
        *(threadgroup half2 *)(&Xs[x_row_local][0u  + x_lane4 * 2u]) = half2(x0 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][8u  + x_lane4 * 2u]) = half2(x1 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][16u + x_lane4 * 2u]) = half2(x2 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][24u + x_lane4 * 2u]) = half2(x3 * inv_s);

        threadgroup half *wp_dst = &Ws[w_row_local][w_win * 16u];
        if (w_gn < p.N) {
            ds41_nax_decode_16cols_half<CODEC>(w_rp, st, w_win, p.mult, inv_std_h, neg_mu_isd_h, cb_h, wp_dst);
        } else {
            threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(wp_dst);
            #pragma clang loop unroll(full)
            for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a_ten tA(&Xs[wm * 16u][0], a_ext(), array<int, 2>{1, X_PAD});
        b_ten tB(&Ws[wn * 32u][0], b_ext(), array<int, 2>{1, W_PAD});

        float rs0 = row_scale[wm * 16u + fm];
        float rs1 = row_scale[wm * 16u + fm + 8u];
        bool any_scaled = simd_any(rs0 != 1.0f || rs1 != 1.0f);
        if (!any_scaled) {
            op_acc.run(tA, tB, ct_acc);
        } else {
            op_mul.run(tA, tB, ct_tmp);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                ct_acc[c]       = fma(ct_tmp[c],       rs0, ct_acc[c]);
                ct_acc[4u + c]  = fma(ct_tmp[4u + c],  rs1, ct_acc[4u + c]);
                ct_acc[8u + c]  = fma(ct_tmp[8u + c],  rs0, ct_acc[8u + c]);
                ct_acc[12u + c] = fma(ct_tmp[12u + c], rs1, ct_acc[12u + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rm0 = uint(y_row) + wm * 16u + fm;
    const uint rm1 = rm0 + 8u;
    const bool vr0 = (int(wm * 16u + fm) < int(tgp_bm));
    const bool vr1 = (int(wm * 16u + fm + 8u) < int(tgp_bm));
    const device float *sc32_e = scales_f32 + ulong(expert) * ulong(p.N);
    const device half *sc16_e = scales_f16 + ulong(expert) * ulong(p.N);
    const device int *oc_e = ocol + ulong(expert) * ulong(p.outliers);

    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 2u; ++nt) {
        uint cn_base = y_col + wn * 32u + nt * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn_base + c;
            if (gn < p.N) {
                float sc_w = (CODEC >= 2u && CODEC <= 6u) ? sc32_e[gn] : (float(sc16_e[gn]) * cb_scale);
                float v0 = ct_acc[nt * 8u + c] * sc_w;
                float v1 = ct_acc[nt * 8u + 4u + c] * sc_w;
                if (p.has_outliers != 0u && p.outliers > 0u) {
                    const device half *wo = wout + (ulong(expert) * ulong(p.N) + gn) * ulong(p.outliers);
                    uint sr0 = vr0 ? ((p.use_in_perm != 0u) ? (uint(in_perm[rm0]) / max(p.in_div, 1u)) : rm0) : 0u;
                    uint sr1 = vr1 ? ((p.use_in_perm != 0u) ? (uint(in_perm[rm1]) / max(p.in_div, 1u)) : rm1) : 0u;
                    for (uint o = 0u; o < p.outliers; ++o) {
                        int col = oc_e[o];
                        if (col >= 0 && uint(col) < p.K) {
                            float wv = float(wo[o]);
                            if (vr0) v0 = fma(x_orig[ulong(sr0) * p.K + uint(col)], wv, v0);
                            if (vr1) v1 = fma(x_orig[ulong(sr1) * p.K + uint(col)], wv, v1);
                        }
                    }
                }
                if (vr0) out[ulong(rm0) * ulong(p.N) + gn] = v0;
                if (vr1) out[ulong(rm1) * ulong(p.N) + gn] = v1;
            }
        }
    }
}

kernel void be_m5_ds41_jangtq2_moe_nax_b2(
    const device float *x_rot [[buffer(0)]], const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]], const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]], const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]], const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]], constant Ds41NaxJangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half Ws[64][34];
    alignas(16) threadgroup half Xs[32][40];
    threadgroup float row_scale[32];
    ds41_jangtq2_nax_core<2u>(x_rot, packed, scales_f32, scales_f16, codebook, offsets, x_orig, ocol, wout, in_perm, out, p, Ws, Xs, row_scale, tgid, sg, lane);
}

kernel void be_m5_ds41_jangtq2_moe_nax_b3(
    const device float *x_rot [[buffer(0)]], const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]], const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]], const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]], const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]], constant Ds41NaxJangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half Ws[64][34];
    alignas(16) threadgroup half Xs[32][40];
    threadgroup float row_scale[32];
    ds41_jangtq2_nax_core<3u>(x_rot, packed, scales_f32, scales_f16, codebook, offsets, x_orig, ocol, wout, in_perm, out, p, Ws, Xs, row_scale, tgid, sg, lane);
}

kernel void be_m5_ds41_jangtq2_moe_nax_b4(
    const device float *x_rot [[buffer(0)]], const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]], const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]], const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]], const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]], constant Ds41NaxJangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half Ws[64][34];
    alignas(16) threadgroup half Xs[32][40];
    threadgroup float row_scale[32];
    ds41_jangtq2_nax_core<4u>(x_rot, packed, scales_f32, scales_f16, codebook, offsets, x_orig, ocol, wout, in_perm, out, p, Ws, Xs, row_scale, tgid, sg, lane);
}

kernel void be_m5_ds41_jangtq2_moe_nax_b5(
    const device float *x_rot [[buffer(0)]], const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]], const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]], const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]], const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]], constant Ds41NaxJangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half Ws[64][34];
    alignas(16) threadgroup half Xs[32][40];
    threadgroup float row_scale[32];
    ds41_jangtq2_nax_core<5u>(x_rot, packed, scales_f32, scales_f16, codebook, offsets, x_orig, ocol, wout, in_perm, out, p, Ws, Xs, row_scale, tgid, sg, lane);
}

kernel void be_m5_ds41_jangtq2_moe_nax_b6(
    const device float *x_rot [[buffer(0)]], const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]], const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]], const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]], const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]], constant Ds41NaxJangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half Ws[64][34];
    alignas(16) threadgroup half Xs[32][40];
    threadgroup float row_scale[32];
    ds41_jangtq2_nax_core<6u>(x_rot, packed, scales_f32, scales_f16, codebook, offsets, x_orig, ocol, wout, in_perm, out, p, Ws, Xs, row_scale, tgid, sg, lane);
}

kernel void be_m5_ds41_jangtq2_moe_nax_jh2(
    const device float *x_rot [[buffer(0)]], const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]], const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]], const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]], const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]], constant Ds41NaxJangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half Ws[64][34];
    alignas(16) threadgroup half Xs[32][40];
    threadgroup float row_scale[32];
    ds41_jangtq2_nax_core<12u>(x_rot, packed, scales_f32, scales_f16, codebook, offsets, x_orig, ocol, wout, in_perm, out, p, Ws, Xs, row_scale, tgid, sg, lane);
}

kernel void be_m5_ds41_jangtq2_moe_nax_jh4(
    const device float *x_rot [[buffer(0)]], const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]], const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]], const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]], const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]], constant Ds41NaxJangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half Ws[64][34];
    alignas(16) threadgroup half Xs[32][40];
    threadgroup float row_scale[32];
    ds41_jangtq2_nax_core<14u>(x_rot, packed, scales_f32, scales_f16, codebook, offsets, x_orig, ocol, wout, in_perm, out, p, Ws, Xs, row_scale, tgid, sg, lane);
}

kernel void be_m5_ds41_jangtq2_moe_nax_cb2(
    const device float *x_rot [[buffer(0)]], const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]], const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]], const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]], const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]], constant Ds41NaxJangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half Ws[64][34];
    alignas(16) threadgroup half Xs[32][40];
    threadgroup float row_scale[32];
    ds41_jangtq2_nax_core<16u>(x_rot, packed, scales_f32, scales_f16, codebook, offsets, x_orig, ocol, wout, in_perm, out, p, Ws, Xs, row_scale, tgid, sg, lane);
}

/* ============================================================================
 * 2. M5 NAX NVFP4 (gs=16, E4M3+FP32) & MXFP4 (gs=32, UE8M0) BM=64 Grouped MoE
 *    4.25 KiB TG SRAM (Ws[64][34] bfloat = 4,352 B -> GOLD 4 TGs/core, 0 BC, 0 spills!)
 * ============================================================================ */

struct Ds41NaxFp4MoeP {
    uint M; uint N; uint K; uint experts;
    uint routes; uint topk; uint is_nvfp4; float swiglu_limit;
};

template <bool IS_NVFP4>
inline void ds41_nax_fp4_moe_bm64_core(
    const device bfloat *x,
    const device uint *w_packed,
    const device uint8_t *w_scales,
    const device float *w_global_scale,
    const device int *offsets,
    device float *out,
    constant Ds41NaxFp4MoeP &p,
    threadgroup bfloat (*Ws)[34],
    uint3 tgid,
    ushort sg,
    ushort lane)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane); /* 32 distinct rows/SG -> 1-way! */
    const uint w_half = uint(sg) & 1u;
    const uint w_words = p.K >> 3u;
    const uint s_cols = IS_NVFP4 ? (p.K >> 4u) : (p.K >> 5u);
    const uint w_gn = y_col + w_row_local;
    const device uint *w_rp = w_packed + (ulong(expert) * p.N + min(w_gn, p.N - 1u)) * w_words;
    const device uint8_t *s_rp = w_scales + (ulong(expert) * p.N + min(w_gn, p.N - 1u)) * s_cols;
    const float g_sc = IS_NVFP4 ? w_global_scale[expert] : 1.0f;

    const uint sm = uint(sg) * 16u;
    const bool sg_active = (int(sm) < int(tgp_bm));
    const uint sg_rows = sg_active ? uint(min(16, int(tgp_bm) - int(sm))) : 0u;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct_c = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        threadgroup bfloat2 *wp_b2 = reinterpret_cast<threadgroup bfloat2 *>(&Ws[w_row_local][w_half * 16u]);
        if (w_gn < p.N) {
            uint2 q01 = *(const device uint2 *)(w_rp + st * 4u + w_half * 2u);
            uint q0 = q01.x, q1 = q01.y;
            float sc_f = IS_NVFP4 ? ds41_nax_fp8_e4m3(s_rp[st * 2u + w_half]) : ds41_nax_ue8m0(s_rp[st]);
            float4 s4(sc_f);
            float4 d0 = float4(ds41_nax_e2m1x4_to_half4(q0)) * s4;
            float4 d1 = float4(ds41_nax_e2m1x4_to_half4(q0 >> 16u)) * s4;
            float4 d2 = float4(ds41_nax_e2m1x4_to_half4(q1)) * s4;
            float4 d3 = float4(ds41_nax_e2m1x4_to_half4(q1 >> 16u)) * s4;
            wp_b2[0] = bfloat2(d0.xy); wp_b2[1] = bfloat2(d0.zw);
            wp_b2[2] = bfloat2(d1.xy); wp_b2[3] = bfloat2(d1.zw);
            wp_b2[4] = bfloat2(d2.xy); wp_b2[5] = bfloat2(d2.zw);
            wp_b2[6] = bfloat2(d3.xy); wp_b2[7] = bfloat2(d3.zw);
        } else {
            #pragma clang loop unroll(full)
            for (uint z = 0u; z < 8u; ++z) wp_b2[z] = as_type<bfloat2>(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            uint gk = st * uint(BK);
            a_ten tA(const_cast<device bfloat *>(x + ulong(y_row + int(sm)) * ulong(p.K) + gk),
                     a_ext(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
            b_ten tB(&Ws[0][0], b_ext(), array<int, 2>{1, W_PAD});
            op.run(tA, tB, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    const uint rm0 = uint(y_row) + sm + fm;
    const uint rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows);
    const bool vr1 = (fm + 8u < sg_rows);

    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        uint cn_base = y_col + nt * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn_base + c;
            if (gn < p.N) {
                if (vr0) out[ulong(rm0) * ulong(p.N) + gn] = ct_c[nt * 8u + c] * g_sc;
                if (vr1) out[ulong(rm1) * ulong(p.N) + gn] = ct_c[nt * 8u + 4u + c] * g_sc;
            }
        }
    }
}

kernel void be_m5_ds41_nvfp4_moe_nax_bm64(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_packed [[buffer(1)]],
    const device uint8_t *w_scales [[buffer(2)]],
    const device float *w_global_scale [[buffer(3)]],
    const device int *offsets [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Ds41NaxFp4MoeP &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup bfloat Ws[64][34]; /* 4,352 B (1-way 0 BC, GOLD!) */
    ds41_nax_fp4_moe_bm64_core<true>(x, w_packed, w_scales, w_global_scale, offsets, out, p, Ws, tgid, sg, lane);
}

kernel void be_m5_ds41_mxfp4_moe_nax_bm64(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_packed [[buffer(1)]],
    const device uint8_t *w_scales [[buffer(2)]],
    const device float *w_global_scale [[buffer(3)]],
    const device int *offsets [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Ds41NaxFp4MoeP &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup bfloat Ws[64][34]; /* 4,352 B (1-way 0 BC, GOLD!) */
    ds41_nax_fp4_moe_bm64_core<false>(x, w_packed, w_scales, w_global_scale, offsets, out, p, Ws, tgid, sg, lane);
}

/* Fused Gate + Up + Clamped SwiGLU(10.0) M5 NAX BM=64 (NVFP4 & MXFP4, 4.25 KiB TG, 0 BC, <=32 B desc GOLD!) */
kernel void be_m5_ds41_fp4_moe_gu_nax_bm64(
    const device bfloat *x [[buffer(0)]],
    const device uint *wg_packed [[buffer(1)]],
    const device uint8_t *sg_scales [[buffer(2)]],
    const device float *gs_gate [[buffer(3)]],
    const device uint *wu_packed [[buffer(4)]],
    const device uint8_t *su_scales [[buffer(5)]],
    const device float *gs_up [[buffer(6)]],
    const device int *offsets [[buffer(7)]],
    device bfloat *out [[buffer(8)]],
    constant Ds41NaxFp4MoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    alignas(16) threadgroup bfloat Ws[BN][W_PAD]; /* 4,352 B (1-way 0 BC, GOLD!) */

    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_words = p.K >> 3u;
    const uint s_cols = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    const uint w_gn = y_col + w_row_local;
    const ulong row_idx = ulong(expert) * p.N + min(w_gn, p.N - 1u);
    const device uint *wg_rp = wg_packed + row_idx * w_words;
    const device uint *wu_rp = wu_packed + row_idx * w_words;
    const device uint8_t *sg_rp = sg_scales + row_idx * s_cols;
    const device uint8_t *su_rp = su_scales + row_idx * s_cols;
    const float g_sc = is_nv ? gs_gate[expert] : 1.0f;
    const float u_sc = is_nv ? gs_up[expert] : 1.0f;

    const uint sm = uint(sg) * 16u;
    const bool sg_active = (int(sm) < int(tgp_bm));
    const uint sg_rows = sg_active ? uint(min(16, int(tgp_bm) - int(sm))) : 0u;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct_step = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    float4 g0(0.0f), g1(0.0f), g2(0.0f), g3(0.0f), g4(0.0f), g5(0.0f), g6(0.0f), g7(0.0f);
    float4 u0(0.0f), u1(0.0f), u2(0.0f), u3(0.0f), u4(0.0f), u5(0.0f), u6(0.0f), u7(0.0f);

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint gk = st * uint(BK);
        #pragma clang loop unroll_count(1)
        for (uint pass = 0u; pass < 2u; ++pass) {
            threadgroup bfloat2 *wp_b2 = reinterpret_cast<threadgroup bfloat2 *>(&Ws[w_row_local][w_half * 16u]);
            if (w_gn < p.N) {
                const device uint *wr = (pass == 0u) ? wg_rp : wu_rp;
                const device uint8_t *sr = (pass == 0u) ? sg_rp : su_rp;
                uint2 q01 = *(const device uint2 *)(wr + st * 4u + w_half * 2u);
                uint q0 = q01.x, q1 = q01.y;
                float sc_f = is_nv ? ds41_nax_fp8_e4m3(sr[st * 2u + w_half]) : ds41_nax_ue8m0(sr[st]);
                float4 s4(sc_f);
                float4 d0 = float4(ds41_nax_e2m1x4_to_half4(q0)) * s4;
                float4 d1 = float4(ds41_nax_e2m1x4_to_half4(q0 >> 16u)) * s4;
                float4 d2 = float4(ds41_nax_e2m1x4_to_half4(q1)) * s4;
                float4 d3 = float4(ds41_nax_e2m1x4_to_half4(q1 >> 16u)) * s4;
                wp_b2[0] = bfloat2(d0.xy); wp_b2[1] = bfloat2(d0.zw);
                wp_b2[2] = bfloat2(d1.xy); wp_b2[3] = bfloat2(d1.zw);
                wp_b2[4] = bfloat2(d2.xy); wp_b2[5] = bfloat2(d2.zw);
                wp_b2[6] = bfloat2(d3.xy); wp_b2[7] = bfloat2(d3.zw);
            } else {
                #pragma clang loop unroll(full)
                for (uint z = 0u; z < 8u; ++z) wp_b2[z] = as_type<bfloat2>(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                a_ten tA(const_cast<device bfloat *>(x + ulong(y_row + int(sm)) * ulong(p.K) + gk),
                         a_ext(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
                b_ten tB(&Ws[0][0], b_ext(), array<int, 2>{1, W_PAD});
                op.run(tA, tB, ct_step);
                float4 c0(ct_step[0],  ct_step[1],  ct_step[2],  ct_step[3]);
                float4 c1(ct_step[4],  ct_step[5],  ct_step[6],  ct_step[7]);
                float4 c2(ct_step[8],  ct_step[9],  ct_step[10], ct_step[11]);
                float4 c3(ct_step[12], ct_step[13], ct_step[14], ct_step[15]);
                float4 c4(ct_step[16], ct_step[17], ct_step[18], ct_step[19]);
                float4 c5(ct_step[20], ct_step[21], ct_step[22], ct_step[23]);
                float4 c6(ct_step[24], ct_step[25], ct_step[26], ct_step[27]);
                float4 c7(ct_step[28], ct_step[29], ct_step[30], ct_step[31]);
                if (pass == 0u) {
                    g0 += c0; g1 += c1; g2 += c2; g3 += c3;
                    g4 += c4; g5 += c5; g6 += c6; g7 += c7;
                } else {
                    u0 += c0; u1 += c1; u2 += c2; u3 += c3;
                    u4 += c4; u5 += c5; u6 += c6; u7 += c7;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!sg_active) return;
    const uint rm0 = uint(y_row) + sm + fm;
    const uint rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows);
    const bool vr1 = (fm + 8u < sg_rows);

    #define DS_FP4_GU_STORE(NT, G0, G1, U0, U1) do { \
        uint cn_base = y_col + (NT) * 16u + fn; \
        if (vr0) { \
            if (cn_base + 0u < p.N) out[ulong(rm0) * p.N + cn_base + 0u] = bfloat(ds41_nax_clamped_swiglu((G0).x * g_sc, (U0).x * u_sc, p.swiglu_limit)); \
            if (cn_base + 1u < p.N) out[ulong(rm0) * p.N + cn_base + 1u] = bfloat(ds41_nax_clamped_swiglu((G0).y * g_sc, (U0).y * u_sc, p.swiglu_limit)); \
            if (cn_base + 2u < p.N) out[ulong(rm0) * p.N + cn_base + 2u] = bfloat(ds41_nax_clamped_swiglu((G0).z * g_sc, (U0).z * u_sc, p.swiglu_limit)); \
            if (cn_base + 3u < p.N) out[ulong(rm0) * p.N + cn_base + 3u] = bfloat(ds41_nax_clamped_swiglu((G0).w * g_sc, (U0).w * u_sc, p.swiglu_limit)); \
        } \
        if (vr1) { \
            if (cn_base + 0u < p.N) out[ulong(rm1) * p.N + cn_base + 0u] = bfloat(ds41_nax_clamped_swiglu((G1).x * g_sc, (U1).x * u_sc, p.swiglu_limit)); \
            if (cn_base + 1u < p.N) out[ulong(rm1) * p.N + cn_base + 1u] = bfloat(ds41_nax_clamped_swiglu((G1).y * g_sc, (U1).y * u_sc, p.swiglu_limit)); \
            if (cn_base + 2u < p.N) out[ulong(rm1) * p.N + cn_base + 2u] = bfloat(ds41_nax_clamped_swiglu((G1).z * g_sc, (U1).z * u_sc, p.swiglu_limit)); \
            if (cn_base + 3u < p.N) out[ulong(rm1) * p.N + cn_base + 3u] = bfloat(ds41_nax_clamped_swiglu((G1).w * g_sc, (U1).w * u_sc, p.swiglu_limit)); \
        } \
    } while (0)
    DS_FP4_GU_STORE(0u, g0, g1, u0, u1);
    DS_FP4_GU_STORE(1u, g2, g3, u2, u3);
    DS_FP4_GU_STORE(2u, g4, g5, u4, u5);
    DS_FP4_GU_STORE(3u, g6, g7, u6, u7);
    #undef DS_FP4_GU_STORE
}

/* ============================================================================
 * 3. M5 NAX DSA 32h x 128 Sparse Indexer (Full Dense OR Candidate-2048 Thinned!)
 *    Union: Qs[32*40] + Ks[64*40] (7,680 B) aliased with prod[32*32] (4,096 B)
 *    + slot_key[64] (256 B) + flags (8 B) = 7,944 B (GOLD!)
 * ============================================================================ */

struct Ds41NaxIndexP {
    uint rows; uint heads; uint dim; uint keys;
    float scale; uint use_cand; uint cand_blocks_per_row; uint block_size;
};

union alignas(16) Ds41IndexNaxUnion {
    struct {
        bfloat Qs[32 * 40]; /* 2,560 B */
        bfloat Ks[64 * 40]; /* 5,120 B -> 7,680 B */
    } qk;
    float prod[32 * 32];    /* 4,096 B */
};

kernel void be_ds41_dsa_index_nax(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_dense [[buffer(1)]],
    const device bfloat *weights [[buffer(2)]],
    const device int *cand_blocks [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Ds41NaxIndexP &p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint token = gid.y;
    const uint total_slots = (p.use_cand != 0u) ? (p.cand_blocks_per_row * p.block_size) : p.keys;
    const uint ck0 = gid.x * 64u;
    if (token >= p.rows || ck0 >= total_slots) return;

    threadgroup Ds41IndexNaxUnion sm;
    threadgroup int slot_key[64];
    threadgroup atomic_uint any_act;
    threadgroup atomic_uint row_bad;

    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid == 0u) {
        atomic_store_explicit(&any_act, 0u, memory_order_relaxed);
        atomic_store_explicit(&row_bad, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint ck = ck0 + tid;
        int sk = -1;
        if (ck < total_slots) {
            if (p.use_cand != 0u) {
                uint cb = ck / p.block_size;
                uint off = ck - cb * p.block_size;
                int blk = cand_blocks[ulong(token) * p.cand_blocks_per_row + cb];
                if (blk == -2) { sk = -2; atomic_store_explicit(&row_bad, 1u, memory_order_relaxed); }
                else if (blk >= 0) {
                    ulong ki = ulong(uint(blk)) * p.block_size + off;
                    if (ki < p.keys) { sk = int(ki); atomic_store_explicit(&any_act, 1u, memory_order_relaxed); }
                }
            } else {
                sk = int(ck);
                atomic_store_explicit(&any_act, 1u, memory_order_relaxed);
            }
        }
        slot_key[tid] = sk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&row_bad, memory_order_relaxed) != 0u) {
        if (tid == 0u && p.keys > 0u) out[ulong(token) * p.keys] = NAN;
        return;
    }
    if (atomic_load_explicit(&any_act, memory_order_relaxed) == 0u) return;

    const uint sg_m = uint(sg) >> 1u; /* 0..1 (16 heads each) */
    const uint sg_n = uint(sg) & 1u;  /* 0..1 (32 keys each)  */
    const uint r32 = tid >> 2u;
    const uint c8 = (tid & 3u) * 8u;
    const int k_idx0 = slot_key[r32];
    const int k_idx1 = slot_key[r32 + 32u];
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const float bf_scale = ds41_nax_round_bf16_rne(p.scale);
    const device bfloat *q_row = q + ulong(token) * p.heads * p.dim;
    const device bfloat *w_row = weights + ulong(token) * p.heads;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using q_ext = extents<int, 32, 16>;
    using k_ext = extents<int, 32, 32>;
    using q_ten = tensor<threadgroup bfloat, q_ext, tensor_inline>;
    using k_ten = tensor<threadgroup bfloat, k_ext, tensor_inline>;

    float sum_k = 0.0f;
    for (uint base = 0u; base < p.heads; base += 32u) {
        uint h_lim = min(32u, p.heads - base);
        auto ct = op.template get_destination_cooperative_tensor<q_ten, k_ten, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

        for (uint k = 0u; k < p.dim; k += 32u) {
            if (r32 < h_lim) {
                const device bfloat *qp = q_row + ulong(base + r32) * p.dim + k + c8;
                *(threadgroup bfloat4 *)(sm.qk.Qs + r32 * 40u + c8 + 0u) = bfloat4(qp[0], qp[1], qp[2], qp[3]);
                *(threadgroup bfloat4 *)(sm.qk.Qs + r32 * 40u + c8 + 4u) = bfloat4(qp[4], qp[5], qp[6], qp[7]);
            } else {
                *(threadgroup uint4 *)(sm.qk.Qs + r32 * 40u + c8) = uint4(0u);
            }
            if (k_idx0 >= 0) {
                const device bfloat *kp = k_dense + ulong(k_idx0) * p.dim + k + c8;
                *(threadgroup bfloat4 *)(sm.qk.Ks + r32 * 40u + c8 + 0u) = bfloat4(kp[0], kp[1], kp[2], kp[3]);
                *(threadgroup bfloat4 *)(sm.qk.Ks + r32 * 40u + c8 + 4u) = bfloat4(kp[4], kp[5], kp[6], kp[7]);
            } else {
                *(threadgroup uint4 *)(sm.qk.Ks + r32 * 40u + c8) = uint4(0u);
            }
            if (k_idx1 >= 0) {
                const device bfloat *kp = k_dense + ulong(k_idx1) * p.dim + k + c8;
                *(threadgroup bfloat4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8 + 0u) = bfloat4(kp[0], kp[1], kp[2], kp[3]);
                *(threadgroup bfloat4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8 + 4u) = bfloat4(kp[4], kp[5], kp[6], kp[7]);
            } else {
                *(threadgroup uint4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            q_ten tQ(sm.qk.Qs + sg_m * 16u * 40u, q_ext(), array<int, 2>{1, 40});
            k_ten tK(sm.qk.Ks + sg_n * 32u * 40u, k_ext(), array<int, 2>{1, 40});
            op.run(tQ, tK, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint h0 = sg_m * 16u + uint(sc.y);
        const uint h1 = h0 + 8u;
        const bool h0_ok = (base + h0 < p.heads);
        const bool h1_ok = (base + h1 < p.heads);
        const float w0 = h0_ok ? float(bfloat(float(w_row[base + h0]) * bf_scale)) : 0.0f;
        const float w1 = h1_ok ? float(bfloat(float(w_row[base + h1]) * bf_scale)) : 0.0f;
        const bool w0_ok = isfinite(w0), w1_ok = isfinite(w1);

        auto eval_p = [](float raw_dot, float wv, bool wok, bool hok) -> float {
            if (!hok) return 0.0f;
            float d = float(bfloat(raw_dot));
            return (isfinite(d) && wok) ? float(bfloat(max(d, 0.0f) * wv)) : NAN;
        };

        for (uint kp = 0u; kp < 2u; ++kp) {
            if (sg_n == kp) {
                uint j0 = uint(sc.x), j1 = j0 + 16u;
                *(threadgroup float4 *)(sm.prod + h0 * 32u + j0) = float4(
                    eval_p(ct[0], w0, w0_ok, h0_ok), eval_p(ct[1], w0, w0_ok, h0_ok),
                    eval_p(ct[2], w0, w0_ok, h0_ok), eval_p(ct[3], w0, w0_ok, h0_ok));
                *(threadgroup float4 *)(sm.prod + h1 * 32u + j0) = float4(
                    eval_p(ct[4], w1, w1_ok, h1_ok), eval_p(ct[5], w1, w1_ok, h1_ok),
                    eval_p(ct[6], w1, w1_ok, h1_ok), eval_p(ct[7], w1, w1_ok, h1_ok));
                *(threadgroup float4 *)(sm.prod + h0 * 32u + j1) = float4(
                    eval_p(ct[8], w0, w0_ok, h0_ok), eval_p(ct[9], w0, w0_ok, h0_ok),
                    eval_p(ct[10], w0, w0_ok, h0_ok), eval_p(ct[11], w0, w0_ok, h0_ok));
                *(threadgroup float4 *)(sm.prod + h1 * 32u + j1) = float4(
                    eval_p(ct[12], w1, w1_ok, h1_ok), eval_p(ct[13], w1, w1_ok, h1_ok),
                    eval_p(ct[14], w1, w1_ok, h1_ok), eval_p(ct[15], w1, w1_ok, h1_ok));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_m == 0u && sg_n == kp) {
                for (uint h = 0u; h < h_lim; ++h) sum_k += sm.prod[h * 32u + uint(lane)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_m == 0u) {
        int key = slot_key[sg_n * 32u + uint(lane)];
        if (key >= 0) out[ulong(token) * p.keys + uint(key)] = float(bfloat(sum_k));
    }
}

/* ============================================================================
 * 4. M5 NAX `d512` Fused Sparse Top-512 + SWA-128 Attention (GOLD 4.83 KiB TG!)
 *    Grid: [rows, ceil_div(heads, 16), 1], Group: [128, 1, 1] (4 SGs = 4 d_groups x 128 dims)
 *    Union: {Q_sub[4][16][16] (2,048 B) + K_sub[4][16][16] (2,048 B)} / s_xchg[4][16][16] (4,096 B)
 *    + P_tg[16][16] (512 B) + metadata (336 B) = 4,944 B total (GOLD, <=36 B desc, 0 BC!)
 * ============================================================================ */

struct Ds41NaxAttendP {
    uint rows; uint heads; uint raw_rows; uint window;
    uint picks; uint pool_rows; uint rotary; uint write_f32;
    float scale; uint pool_is_bf16; uint pad0; uint pad1;
};

union alignas(16) Ds41AttnNaxWork {
    struct {
        bfloat Q_sub[4][16][16]; /* 2,048 B */
        bfloat K_sub[4][16][16]; /* 2,048 B -> 4,096 B */
    } qk;
    float s_xchg[4][16][16];     /* 4,096 B */
};

kernel void be_ds41_attend_nax(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *raw [[buffer(1)]],
    const device uint *codes [[buffer(2)]],
    const device bfloat *sc [[buffer(3)]],
    const device bfloat *bi [[buffer(4)]],
    const device int *wi [[buffer(5)]],
    const device int *ci [[buffer(6)]],
    const device float *sink [[buffer(7)]],
    const device int *pos [[buffer(8)]],
    const device float *inv [[buffer(9)]],
    device float *out_f32 [[buffer(10)]],
    device bfloat *out_bf16 [[buffer(11)]],
    constant Ds41NaxAttendP &p [[buffer(12)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    const uint h_base = gid.y * 16u;
    if (row >= p.rows || h_base >= p.heads) return;
    const uint valid_h = min(16u, p.heads - h_base);
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint d_group = uint(sg); /* 0..3 (128 dims each) */
    const uint col0 = d_group * 128u;

    threadgroup Ds41AttnNaxWork work;
    alignas(16) threadgroup bfloat P_tg[16][16]; /* 512 B */
    threadgroup float factor_tg[16];             /*  64 B */
    threadgroup float den_tg[16];                /*  64 B */
    threadgroup uint head_bad_tg[16];            /*  64 B */
    threadgroup uint slot_state[16];             /*  64 B */
    threadgroup uint slot_ix[16];                /*  64 B */
    threadgroup atomic_uint rescale_tg;          /*   4 B */
    threadgroup atomic_uint row_bad_tg;          /*   4 B -> 4,944 B total (GOLD!) */

    if (tid == 0u) atomic_store_explicit(&row_bad_tg, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    const float scale2 = p.scale * LOG2E;
    const short2 fc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(fc.y), fn = uint(fc.x);

    constexpr auto d_qk = matmul2d_descriptor(
        16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_pv = matmul2d_descriptor(
        16, 16, 16, false, false, true, matmul2d_descriptor::mode::multiply);
    matmul2d<d_qk, metal::execution_simdgroup> op_qk;
    matmul2d<d_pv, metal::execution_simdgroup> op_pv;

    using t16_ext = extents<int, 16, 16>;
    using t16_ten = tensor<threadgroup bfloat, t16_ext, tensor_inline>;

    /* 8 sub-tiles x 16 cols = 128 cols/SG, 2 float4s per sub-tile (pure registers, 0 alloca!) */
    float4 oa0(0.0f), ob0(0.0f), oa1(0.0f), ob1(0.0f), oa2(0.0f), ob2(0.0f), oa3(0.0f), ob3(0.0f);
    float4 oa4(0.0f), ob4(0.0f), oa5(0.0f), ob5(0.0f), oa6(0.0f), ob6(0.0f), oa7(0.0f), ob7(0.0f);

    const uint sm_head = d_group * 4u + (uint(lane) >> 3u);
    const uint sm_k0 = (uint(lane) & 7u) * 2u;
    const bool sm_head_valid = (h_base + sm_head) < p.heads;
    float max_score = -INFINITY, sum_score = 0.0f;
    uint head_poison = 0u, any_valid_seen = 0u;

    const device int *wrow = wi + ulong(row) * p.window;
    const device int *crow = ci + ulong(row) * p.picks;
    const uint n_win = (p.window + 15u) >> 4u;
    const uint n_pool = (p.picks + 15u) >> 4u;
    const uint n_blocks = n_win + n_pool;

    /* 1-way bank-free 16x16 load per SG: 4 rows x 8 bfloat2 lanes = 32 distinct banks! */
    const uint lr_off = uint(lane) >> 3u;     /* 0..3 */
    const uint lc2 = (uint(lane) & 7u) * 2u;  /* 0..14 step 2 */

    for (uint kb = 0u; kb < n_blocks; ++kb) {
        bool is_win = (kb < n_win);
        if (tid < 16u) {
            uint st = 0u, ix_u = 0u;
            if (is_win) {
                uint c = kb * 16u + tid;
                if (c < p.window) {
                    int ix = wrow[c];
                    if (ix == -1) st = 0u;
                    else if (ix < 0 || uint(ix) >= p.raw_rows) st = 2u;
                    else { st = 1u; ix_u = uint(ix); }
                }
            } else {
                uint i = (kb - n_win) * 16u + tid;
                if (i < p.picks) {
                    int ix = crow[i];
                    if (ix == -1) st = 0u;
                    else if (ix < 0 || uint(ix) >= p.pool_rows) st = 2u;
                    else { st = 1u; ix_u = uint(ix); }
                }
            }
            slot_state[tid] = st;
            slot_ix[tid] = ix_u;
            if (st == 2u) atomic_store_explicit(&row_bad_tg, 1u, memory_order_relaxed);
        }
        if (tid == 0u) atomic_store_explicit(&rescale_tg, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) any_valid = any_valid || (slot_state[r] == 1u);
        if (!any_valid) { threadgroup_barrier(mem_flags::mem_threadgroup); continue; }
        any_valid_seen = 1u;

        auto cc = op_qk.template get_destination_cooperative_tensor<t16_ten, t16_ten, float>();
        auto pv_c = op_pv.template get_destination_cooperative_tensor<t16_ten, t16_ten, float>();

        /* Unified 2-phase (0=QK, 1=PV) sharing ONE tA and ONE tB -> <=36 B MPP descriptor (GOLD!) */
        #pragma clang loop unroll_count(1)
        for (uint phase = 0u; phase < 2u; ++phase) {
            if (phase == 0u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < cc.get_capacity(); ++i) cc[i] = 0.0f;
            } else {
                /* Phase 2: 4-way parallel online softmax + O rescale */
                if (sm_head_valid) {
                    uint st0 = slot_state[sm_k0], st1 = slot_state[sm_k0 + 1u];
                    float dot0 = (work.s_xchg[0][sm_head][sm_k0] + work.s_xchg[1][sm_head][sm_k0]) +
                                 (work.s_xchg[2][sm_head][sm_k0] + work.s_xchg[3][sm_head][sm_k0]);
                    float dot1 = (work.s_xchg[0][sm_head][sm_k0 + 1u] + work.s_xchg[1][sm_head][sm_k0 + 1u]) +
                                 (work.s_xchg[2][sm_head][sm_k0 + 1u] + work.s_xchg[3][sm_head][sm_k0 + 1u]);
                    float v0 = (st0 == 1u) ? (dot0 * scale2) : -INFINITY;
                    float v1 = (st1 == 1u) ? (dot1 * scale2) : -INFINITY;
                    if (st0 == 1u && !isfinite(v0)) { head_poison = 1u; v0 = -INFINITY; }
                    if (st1 == 1u && !isfinite(v1)) { head_poison = 1u; v1 = -INFINITY; }

                    float m = max(v0, v1);
                    m = max(m, simd_shuffle_xor(m, ushort(1)));
                    m = max(m, simd_shuffle_xor(m, ushort(2)));
                    m = max(m, simd_shuffle_xor(m, ushort(4)));

                    float new_max = max(max_score, m);
                    float factor = 1.0f;
                    bool need_rescale = false;
                    if (sum_score == 0.0f || new_max == -INFINITY) {
                        factor = 0.0f;
                    } else if (new_max > max_score) {
                        factor = metal::fast::exp2(max_score - new_max);
                        need_rescale = true;
                    }
                    max_score = new_max;
                    sum_score *= factor;

                    float p0 = (v0 == -INFINITY) ? 0.0f : metal::fast::exp2(v0 - new_max);
                    float p1 = (v1 == -INFINITY) ? 0.0f : metal::fast::exp2(v1 - new_max);
                    P_tg[sm_head][sm_k0] = bfloat(p0);
                    P_tg[sm_head][sm_k0 + 1u] = bfloat(p1);

                    float rsum = p0 + p1;
                    rsum += simd_shuffle_xor(rsum, ushort(1));
                    rsum += simd_shuffle_xor(rsum, ushort(2));
                    rsum += simd_shuffle_xor(rsum, ushort(4));
                    sum_score += rsum;

                    if ((lane & 7u) == 0u) factor_tg[sm_head] = factor;
                    if (simd_any(need_rescale) && lane == 0u) {
                        atomic_store_explicit(&rescale_tg, 1u, memory_order_relaxed);
                    }
                } else {
                    P_tg[sm_head][sm_k0] = as_type<bfloat>(ushort(0u));
                    P_tg[sm_head][sm_k0 + 1u] = as_type<bfloat>(ushort(0u));
                    if ((lane & 7u) == 0u) factor_tg[sm_head] = 1.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (atomic_load_explicit(&rescale_tg, memory_order_relaxed) != 0u) {
                    float f0 = factor_tg[fm], f1 = factor_tg[fm + 8u];
                    oa0 *= f0; ob0 *= f1; oa1 *= f0; ob1 *= f1;
                    oa2 *= f0; ob2 *= f1; oa3 *= f0; ob3 *= f1;
                    oa4 *= f0; ob4 *= f1; oa5 *= f0; ob5 *= f1;
                    oa6 *= f0; ob6 *= f1; oa7 *= f0; ob7 *= f1;
                }
            }

            threadgroup bfloat *pA = (phase == 0u) ? &work.qk.Q_sub[d_group][0][0] : &P_tg[0][0];
            t16_ten tA(pA, t16_ext());
            t16_ten tB(&work.qk.K_sub[d_group][0][0], t16_ext());

            #pragma clang loop unroll_count(1)
            for (uint sub = 0u; sub < 8u; ++sub) {
                uint col_base = col0 + sub * 16u + lc2;
                #pragma clang loop unroll(full)
                for (uint rr = 0u; rr < 16u; rr += 4u) {
                    uint r_k = rr + lr_off;
                    if (phase == 0u) {
                        threadgroup bfloat2 *dq = reinterpret_cast<threadgroup bfloat2 *>(&work.qk.Q_sub[d_group][r_k][lc2]);
                        if (r_k < valid_h) {
                            const device bfloat *sq = q + (ulong(row) * p.heads + (h_base + r_k)) * 512ul + col_base;
                            *dq = bfloat2(sq[0], sq[1]);
                        } else {
                            *dq = as_type<bfloat2>(0u);
                        }
                    }
                    uint st_k = slot_state[r_k];
                    threadgroup bfloat2 *dk = reinterpret_cast<threadgroup bfloat2 *>(&work.qk.K_sub[d_group][r_k][lc2]);
                    if (st_k == 1u) {
                        uint ix_k = slot_ix[r_k];
                        if (is_win || p.pool_is_bf16 != 0u) {
                            const device bfloat *sk_p = (is_win ? raw : ((const device bfloat *)codes)) + ulong(ix_k) * 512ul + col_base;
                            *dk = bfloat2(sk_p[0], sk_p[1]);
                        } else {
                            uint g_idx_k = ix_k * 8u + (col_base >> 6u);
                            float sv_k = float(sc[g_idx_k]), bv_k = float(bi[g_idx_k]);
                            uint w_k = codes[ulong(ix_k) * 64ul + (col_base >> 3u)];
                            uint sh_k = (col_base & 7u) * 4u;
                            float2 dv_k(fma(sv_k, float((w_k >> sh_k) & 15u), bv_k),
                                        fma(sv_k, float((w_k >> (sh_k + 4u)) & 15u), bv_k));
                            *dk = bfloat2(dv_k);
                        }
                    } else {
                        *dk = as_type<bfloat2>(0u);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (phase == 0u) {
                    op_qk.run(tA, tB, cc);
                } else {
                    op_pv.run(tA, tB, pv_c);
                    float4 pa(pv_c[0], pv_c[1], pv_c[2], pv_c[3]);
                    float4 pb(pv_c[4], pv_c[5], pv_c[6], pv_c[7]);
                    if (sub == 0u)      { oa0 += pa; ob0 += pb; }
                    else if (sub == 1u) { oa1 += pa; ob1 += pb; }
                    else if (sub == 2u) { oa2 += pa; ob2 += pb; }
                    else if (sub == 3u) { oa3 += pa; ob3 += pb; }
                    else if (sub == 4u) { oa4 += pa; ob4 += pb; }
                    else if (sub == 5u) { oa5 += pa; ob5 += pb; }
                    else if (sub == 6u) { oa6 += pa; ob6 += pb; }
                    else                { oa7 += pa; ob7 += pb; }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (phase == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup float4 *)(&work.s_xchg[d_group][fm][fn])      = float4(cc[0], cc[1], cc[2], cc[3]);
                *(threadgroup float4 *)(&work.s_xchg[d_group][fm + 8u][fn]) = float4(cc[4], cc[5], cc[6], cc[7]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    /* Phase 4: Sink fold + divide + inverse RoPE on trailing `rotary <= 64` dims */
    const uint row_bad = atomic_load_explicit(&row_bad_tg, memory_order_relaxed);
    head_poison |= simd_shuffle_xor(head_poison, ushort(1));
    head_poison |= simd_shuffle_xor(head_poison, ushort(2));
    head_poison |= simd_shuffle_xor(head_poison, ushort(4));
    if ((lane & 7u) == 0u) {
        if (sm_head_valid) {
            float sk = sink[h_base + sm_head];
            bool force_bad = (row_bad != 0u) || (any_valid_seen != 0u && head_poison != 0u);
            bool bad_h = force_bad || isnan(sk) || (sk == INFINITY);
            float alpha_fin = 0.0f, den_fin = 1.0f;
            if (!bad_h) {
                if (max_score == -INFINITY && sum_score == 0.0f) {
                    if (sk == -INFINITY) bad_h = true;
                } else {
                    float m_e = (max_score == -INFINITY) ? -INFINITY : (max_score * LN2);
                    float mf = max(m_e, sk);
                    alpha_fin = (max_score == -INFINITY) ? 0.0f : metal::precise::exp(m_e - mf);
                    float sw = (sk == -INFINITY) ? 0.0f : metal::precise::exp(sk - mf);
                    den_fin = fma(sum_score, alpha_fin, sw);
                    if (!(den_fin > 0.0f) || !isfinite(den_fin)) bad_h = true;
                }
            }
            factor_tg[sm_head] = alpha_fin;
            den_tg[sm_head] = den_fin;
            head_bad_tg[sm_head] = bad_h ? 1u : 0u;
        } else {
            factor_tg[sm_head] = 0.0f;
            den_tg[sm_head] = 1.0f;
            head_bad_tg[sm_head] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s0 = (head_bad_tg[fm] != 0u) ? NAN : (factor_tg[fm] / den_tg[fm]);
    float s1 = (head_bad_tg[fm + 8u] != 0u) ? NAN : (factor_tg[fm + 8u] / den_tg[fm + 8u]);
    const uint rope_start = 512u - p.rotary;
    const float pos_f = float(pos[row]);

    #pragma clang loop unroll_count(1)
    for (uint sub_idx = 0u; sub_idx < 8u; ++sub_idx) {
        float4 va = ((sub_idx == 0u) ? oa0 : ((sub_idx == 1u) ? oa1 : ((sub_idx == 2u) ? oa2 :
                    ((sub_idx == 3u) ? oa3 : ((sub_idx == 4u) ? oa4 : ((sub_idx == 5u) ? oa5 :
                    ((sub_idx == 6u) ? oa6 : oa7))))))) * s0;
        float4 vb = ((sub_idx == 0u) ? ob0 : ((sub_idx == 1u) ? ob1 : ((sub_idx == 2u) ? ob2 :
                    ((sub_idx == 3u) ? ob3 : ((sub_idx == 4u) ? ob4 : ((sub_idx == 5u) ? ob5 :
                    ((sub_idx == 6u) ? ob6 : ob7))))))) * s1;
        uint c_base = col0 + sub_idx * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint pair = 0u; pair < 2u; ++pair) {
            uint c0 = c_base + pair * 2u;
            float a0 = (pair == 0u) ? va.x : va.z;
            float a1 = (pair == 0u) ? va.y : va.w;
            float b0 = (pair == 0u) ? vb.x : vb.z;
            float b1 = (pair == 0u) ? vb.y : vb.w;
            if (fm < valid_h) {
                ulong off = (ulong(row) * p.heads + (h_base + fm)) * 512ul + c0;
                if (p.write_f32 != 0u) { out_f32[off] = a0; out_f32[off + 1ul] = a1; }
                if (p.rotary > 0u && c0 >= rope_start) {
                    float ang = pos_f * inv[(c0 - rope_start) >> 1u];
                    float cs = metal::precise::cos(ang), sn = -metal::precise::sin(ang);
                    out_bf16[off] = bfloat(a0 * cs - a1 * sn);
                    out_bf16[off + 1ul] = bfloat(a0 * sn + a1 * cs);
                } else {
                    out_bf16[off] = bfloat(a0);
                    out_bf16[off + 1ul] = bfloat(a1);
                }
            }
            if (fm + 8u < valid_h) {
                ulong off = (ulong(row) * p.heads + (h_base + fm + 8u)) * 512ul + c0;
                if (p.write_f32 != 0u) { out_f32[off] = b0; out_f32[off + 1ul] = b1; }
                if (p.rotary > 0u && c0 >= rope_start) {
                    float ang = pos_f * inv[(c0 - rope_start) >> 1u];
                    float cs = metal::precise::cos(ang), sn = -metal::precise::sin(ang);
                    out_bf16[off] = bfloat(b0 * cs - b1 * sn);
                    out_bf16[off + 1ul] = bfloat(b0 * sn + b1 * cs);
                } else {
                    out_bf16[off] = bfloat(b0);
                    out_bf16[off + 1ul] = bfloat(b1);
                }
            }
        }
    }
}
)MSL";

/* ============================================================================
 * PART 3: C++ / Obj-C++ Host Runtimes
 *   - `BeDS41SafeTensorsIndex` (header-only SafeTensors parser)
 *   - `BeDS41EngramRuntime` (512 B-aligned `F_NOCACHE` 8-thread async SSD + VRAM switch)
 *   - `BeDS41DSparkHelper` (configless standalone `dspark/dspark.safetensors` + 2-bit proxy)
 *   - `BeMetalDS41` (Metal 3.2 + Metal 4.0 NAX pipelines & dispatchers)
 * ============================================================================ */

struct BeDS41TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t file_offset = 0; /* absolute byte offset in file (8 + header_len + lo) */
    uint64_t byte_length = 0;
};

struct BeDS41SafeTensorsIndex {
    std::string file_path;
    uint64_t data_start = 0;
    std::unordered_map<std::string, BeDS41TensorInfo> tensors;

    bool open(const std::string &path) {
        file_path = path;
        tensors.clear();
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t header_len = 0;
        ssize_t n = ::pread(fd, &header_len, 8, 0);
        if (n != 8 || header_len == 0 || header_len > (256ULL << 20)) {
            ::close(fd);
            return false;
        }
        std::string hdr(size_t(header_len), '\0');
        ssize_t nr = ::pread(fd, &hdr[0], size_t(header_len), 8);
        ::close(fd);
        if (nr != ssize_t(header_len)) return false;
        data_start = 8ULL + header_len;
        return parse_header(hdr);
    }

    bool parse_header(const std::string &hdr) {
        size_t p = 0;
        while (p < hdr.size()) {
            size_t q0 = hdr.find('"', p);
            if (q0 == std::string::npos) break;
            size_t q1 = hdr.find('"', q0 + 1);
            if (q1 == std::string::npos) break;
            std::string key = hdr.substr(q0 + 1, q1 - q0 - 1);
            size_t ob = hdr.find('{', q1);
            if (ob == std::string::npos) break;
            size_t cb = BeJangTq2Config::find_matching_brace(hdr, ob);
            if (cb == std::string::npos) break;
            if (key != "__metadata__") {
                BeDS41TensorInfo info;
                info.name = key;
                BeJangTq2Config::extract_json_string(hdr, "dtype", ob, cb + 1, info.dtype);
                /* Parse shape array */
                size_t sk = hdr.find("\"shape\"", ob);
                if (sk != std::string::npos && sk < cb) {
                    size_t sb = hdr.find('[', sk);
                    size_t se = hdr.find(']', sb);
                    if (sb != std::string::npos && se != std::string::npos && se < cb) {
                        size_t cur = sb + 1;
                        while (cur < se) {
                            while (cur < se && !std::isdigit(static_cast<unsigned char>(hdr[cur]))) ++cur;
                            if (cur >= se) break;
                            char *endp = nullptr;
                            uint64_t dim = std::strtoull(hdr.c_str() + cur, &endp, 10);
                            info.shape.push_back(dim);
                            cur = size_t(endp - hdr.c_str());
                        }
                    }
                }
                /* Parse data_offsets [lo, hi] */
                size_t dk = hdr.find("\"data_offsets\"", ob);
                if (dk != std::string::npos && dk < cb) {
                    size_t db = hdr.find('[', dk);
                    size_t de = hdr.find(']', db);
                    if (db != std::string::npos && de != std::string::npos && de < cb) {
                        uint64_t lo = 0, hi = 0;
                        if (std::sscanf(hdr.c_str() + db + 1, "%llu , %llu", &lo, &hi) == 2 && hi >= lo) {
                            info.file_offset = data_start + lo;
                            info.byte_length = hi - lo;
                        }
                    }
                }
                tensors[key] = std::move(info);
            }
            p = cb + 1;
        }
        return !tensors.empty();
    }

    const BeDS41TensorInfo *find(const std::string &name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    bool has_prefix(const std::string &prefix) const {
        for (const auto &kv : tensors) {
            if (kv.first.compare(0, prefix.size(), prefix) == 0) return true;
        }
        return false;
    }
};

/* ---- Bit-Exact FP8/FP4/BF16 Host Decoders (shared between SSD & VRAM Engram!) ---- */

static inline uint16_t be_ds41_f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16u) | 0x0040u);
    uint32_t rounded = u + 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(rounded >> 16u);
}

static inline float be_ds41_bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float be_ds41_host_fp8_e4m3(uint8_t b) {
    uint32_t s = (uint32_t(b) & 0x80u) << 24u;
    uint32_t e = (uint32_t(b) >> 3u) & 0x0Fu;
    uint32_t m = uint32_t(b) & 0x07u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) {
        float sign = (s != 0u) ? -1.0f : 1.0f;
        return sign * (float(m) * (1.0f / 512.0f));
    }
    uint32_t bits = s | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float be_ds41_host_ue8m0(uint8_t s) {
    if (s == 255u) return 0.0f;
    uint32_t bits = (s == 0u) ? 0x00400000u : (uint32_t(s) << 23u);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float be_ds41_host_e2m1(uint8_t nib) {
    static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kE2M1[nib & 7u];
    return (nib & 8u) ? -v : v;
}

/* ============================================================================
 * Async 512 B-Aligned F_NOCACHE L1->L14 Overlapped SSD Engram + VRAM Switch
 * ============================================================================ */

enum class BeDS41EngramMode : uint8_t {
    SSD_NOCACHE = 0, /* 512-byte sector-aligned F_NOCACHE pread + 8-thread async pool */
    VRAM        = 1, /* In-memory/GPU resident tables (0 disk I/O, bit-identical!)    */
    RAM_TIER    = 2  /* Dynamic --engram-ram-gb tiered hot-row cache + SSD fallback   */
};

enum class BeDS41EngramTableCodec : uint8_t {
    MXFP8 = 0, /* F8_E4M3 [N, D] + F8_E8M0 [N, D/32] */
    MXFP4 = 1, /* U8 [N, D/2]    + F8_E8M0 [N, D/32] */
    BF16  = 2  /* BF16 [N, D]                        */
};

class BeDS41EngramRuntime {
public:
    static constexpr size_t kSectorAlign = 512;
    static constexpr size_t kNumWorkers = 8;

    struct LayerTable {
        uint32_t layer_id = 0;
        uint64_t num_rows = 0;
        uint32_t head_dim = 256;
        BeDS41EngramTableCodec codec = BeDS41EngramTableCodec::MXFP8;
        int fd = -1;
        uint64_t weight_off = 0;
        uint64_t scale_off = 0;
        uint32_t weight_row_bytes = 256;
        uint32_t scale_row_bytes = 8;
        /* Resident VRAM/RAM mirror when mode == VRAM, or bounded prefix cache when mode == RAM_TIER */
        uint64_t cached_rows = 0;
        std::vector<uint8_t> weight_ram;
        std::vector<uint8_t> scale_ram;
        /* Hash layout */
        std::vector<int64_t> primes;
        std::vector<int64_t> offsets;
        std::array<int64_t, 4> multipliers{};
    };

    BeDS41EngramRuntime() = default;
    ~BeDS41EngramRuntime() { shutdown(); }

    BeDS41EngramRuntime(const BeDS41EngramRuntime &) = delete;
    BeDS41EngramRuntime &operator=(const BeDS41EngramRuntime &) = delete;

    static bool is_prime_i64(int64_t n) {
        if (n < 2) return false;
        if ((n & 1) == 0) return n == 2;
        for (int64_t d = 3; d * d <= n; d += 2) {
            if (n % d == 0) return false;
        }
        return true;
    }

    static bool pread_sector_aligned_512(int fd, uint64_t offset, size_t len, uint8_t *dst) {
        if (fd < 0 || len == 0) return false;
        uint64_t aligned_off = offset & ~uint64_t(kSectorAlign - 1u);
        uint64_t aligned_end = (offset + len + kSectorAlign - 1u) & ~uint64_t(kSectorAlign - 1u);
        size_t aligned_len = size_t(aligned_end - aligned_off);
        void *slab = nullptr;
        if (::posix_memalign(&slab, kSectorAlign, aligned_len) != 0 || !slab) return false;
        size_t total = 0;
        while (total < aligned_len) {
            ssize_t r = ::pread(fd, static_cast<uint8_t *>(slab) + total,
                                aligned_len - total, off_t(aligned_off + total));
            if (r == 0) break; /* EOF before 512B tail padding */
            if (r < 0) {
                if (errno == EINTR) continue;
                std::free(slab);
                return false;
            }
            total += size_t(r);
        }
        const size_t need = size_t(offset - aligned_off) + len;
        if (total < need) {
            std::free(slab);
            return false;
        }
        std::memcpy(dst, static_cast<const uint8_t *>(slab) + size_t(offset - aligned_off), len);
        std::free(slab);
        return true;
    }

    static void decode_row_bf16(BeDS41EngramTableCodec codec, uint32_t dim,
                                const uint8_t *w_row, const uint8_t *s_row,
                                uint16_t *out_bf16) {
        if (codec == BeDS41EngramTableCodec::BF16) {
            std::memcpy(out_bf16, w_row, size_t(dim) * 2u);
            return;
        }
        if (codec == BeDS41EngramTableCodec::MXFP8) {
            for (uint32_t g = 0u; g < dim / 32u; ++g) {
                float sc = be_ds41_host_ue8m0(s_row[g]);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    uint32_t idx = g * 32u + j;
                    float v = be_ds41_host_fp8_e4m3(w_row[idx]) * sc;
                    out_bf16[idx] = be_ds41_f32_to_bf16_rne(v);
                }
            }
            return;
        }
        /* MXFP4 */
        for (uint32_t g = 0u; g < dim / 32u; ++g) {
            float sc = be_ds41_host_ue8m0(s_row[g]);
            for (uint32_t j = 0u; j < 16u; ++j) {
                uint8_t byte_v = w_row[g * 16u + j];
                float v0 = be_ds41_host_e2m1(byte_v & 0x0Fu) * sc;
                float v1 = be_ds41_host_e2m1((byte_v >> 4u) & 0x0Fu) * sc;
                out_bf16[g * 32u + j * 2u + 0u] = be_ds41_f32_to_bf16_rne(v0);
                out_bf16[g * 32u + j * 2u + 1u] = be_ds41_f32_to_bf16_rne(v1);
            }
        }
    }

    bool init(const std::string &safetensors_path,
              const std::vector<uint32_t> &layer_ids,
              uint32_t n_heads,
              uint32_t head_dim,
              uint32_t pad_token_id,
              const std::vector<int64_t> &token_map,
              int64_t vocab_bucket_base,
              BeDS41EngramMode mode,
              uint64_t ram_tier_budget_bytes = 0) {
        shutdown();
        mode_ = mode;
        n_heads_ = n_heads;
        head_dim_ = head_dim;
        token_map_ = token_map;
        pad_id_ = (pad_token_id < token_map_.size()) ? token_map_[pad_token_id] : int64_t(pad_token_id);
        uint64_t per_layer_budget = (!layer_ids.empty()) ? (ram_tier_budget_bytes / layer_ids.size()) : 0;

        BeDS41SafeTensorsIndex st;
        if (!st.open(safetensors_path)) return false;

        static constexpr int64_t kDS41Mult[2][4] = {
            {76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL},
            {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL}
        };

        std::unordered_map<int64_t, bool> seen_primes;
        for (size_t li = 0; li < layer_ids.size(); ++li) {
            uint32_t layer = layer_ids[li];
            std::string wname = "layers." + std::to_string(layer) + ".engram.embed.weight";
            std::string sname = "layers." + std::to_string(layer) + ".engram.embed.scale";
            const BeDS41TensorInfo *wt = st.find(wname);
            if (!wt || wt->shape.size() != 2) return false;
            const BeDS41TensorInfo *sct = st.find(sname);

            LayerTable tbl;
            tbl.layer_id = layer;
            tbl.num_rows = wt->shape[0];
            tbl.head_dim = head_dim;
            tbl.weight_off = wt->file_offset;
            if (wt->dtype == "BF16") {
                tbl.codec = BeDS41EngramTableCodec::BF16;
                tbl.weight_row_bytes = head_dim * 2u;
                tbl.scale_row_bytes = 0u;
            } else if (wt->dtype == "U8" && sct) {
                tbl.codec = BeDS41EngramTableCodec::MXFP4;
                tbl.weight_row_bytes = head_dim / 2u;
                tbl.scale_off = sct->file_offset;
                tbl.scale_row_bytes = head_dim / 32u;
            } else if (sct) {
                tbl.codec = BeDS41EngramTableCodec::MXFP8;
                tbl.weight_row_bytes = head_dim;
                tbl.scale_off = sct->file_offset;
                tbl.scale_row_bytes = head_dim / 32u;
            } else {
                return false;
            }

            /* Allocate distinct prime buckets covering 3 n-gram orders x n_heads */
            int64_t acc_off = 0;
            for (uint32_t ord = 0u; ord < 3u; ++ord) {
                int64_t cur = vocab_bucket_base - 1;
                for (uint32_t h = 0u; h < n_heads; ++h) {
                    ++cur;
                    while (!is_prime_i64(cur) || seen_primes.count(cur)) ++cur;
                    seen_primes[cur] = true;
                    tbl.primes.push_back(cur);
                    tbl.offsets.push_back(acc_off);
                    acc_off += cur;
                }
            }
            for (int k = 0; k < 4; ++k) {
                tbl.multipliers[size_t(k)] = kDS41Mult[li & 1u][k];
            }

            int fd = ::open(safetensors_path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            if (mode_ == BeDS41EngramMode::SSD_NOCACHE) {
                ::fcntl(fd, F_NOCACHE, 1);
                tbl.fd = fd;
                tbl.cached_rows = 0;
            } else if (mode_ == BeDS41EngramMode::RAM_TIER) {
                ::fcntl(fd, F_NOCACHE, 1);
                tbl.fd = fd;
                uint64_t row_total = uint64_t(tbl.weight_row_bytes) + uint64_t(tbl.scale_row_bytes);
                uint64_t max_rows = (row_total > 0) ? std::min<uint64_t>(tbl.num_rows, per_layer_budget / row_total) : 0;
                tbl.cached_rows = max_rows;
                if (max_rows > 0) {
                    tbl.weight_ram.resize(size_t(max_rows) * tbl.weight_row_bytes);
                    if (!pread_sector_aligned_512(fd, tbl.weight_off, tbl.weight_ram.size(), tbl.weight_ram.data())) {
                        ::close(fd);
                        return false;
                    }
                    if (tbl.scale_row_bytes > 0u) {
                        tbl.scale_ram.resize(size_t(max_rows) * tbl.scale_row_bytes);
                        if (!pread_sector_aligned_512(fd, tbl.scale_off, tbl.scale_ram.size(), tbl.scale_ram.data())) {
                            ::close(fd);
                            return false;
                        }
                    }
                }
            } else {
                /* VRAM mode: load table bytes once and close fd */
                tbl.cached_rows = tbl.num_rows;
                tbl.weight_ram.resize(size_t(tbl.num_rows) * tbl.weight_row_bytes);
                if (!pread_sector_aligned_512(fd, tbl.weight_off, tbl.weight_ram.size(), tbl.weight_ram.data())) {
                    ::close(fd);
                    return false;
                }
                if (tbl.scale_row_bytes > 0u) {
                    tbl.scale_ram.resize(size_t(tbl.num_rows) * tbl.scale_row_bytes);
                    if (!pread_sector_aligned_512(fd, tbl.scale_off, tbl.scale_ram.size(), tbl.scale_ram.data())) {
                        ::close(fd);
                        return false;
                    }
                }
                ::close(fd);
                tbl.fd = -1;
            }
            layer_order_.push_back(layer);
            tables_[layer] = std::move(tbl);
        }

        if (mode_ == BeDS41EngramMode::SSD_NOCACHE || mode_ == BeDS41EngramMode::RAM_TIER) {
            stop_workers_ = false;
            workers_.reserve(kNumWorkers);
            for (size_t w = 0; w < kNumWorkers; ++w) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        }
        return true;
    }

    /* Multi-file `engram/` directory loader (reads exact `engram_aux.safetensors` + per-layer shards!) */
    bool init_from_dir(const std::string &engram_dir,
                       const std::vector<uint32_t> &layer_ids,
                       uint32_t n_heads,
                       uint32_t head_dim,
                       BeDS41EngramMode mode,
                       uint64_t ram_tier_budget_bytes = 0) {
        shutdown();
        mode_ = mode;
        n_heads_ = n_heads;
        head_dim_ = head_dim;

        /* 1. Read exact engram_aux.safetensors */
        std::string aux_path = engram_dir + "/engram_aux.safetensors";
        BeDS41SafeTensorsIndex aux_st;
        if (!aux_st.open(aux_path)) return false;
        int aux_fd = ::open(aux_path.c_str(), O_RDONLY);
        if (aux_fd < 0) return false;
        auto read_aux_i64 = [&](const char *name, std::vector<int64_t> &out) -> bool {
            const BeDS41TensorInfo *ti = aux_st.find(name);
            if (!ti || ti->byte_length == 0) return false;
            if (ti->dtype == "I64") {
                out.resize(size_t(ti->byte_length / 8u));
                return pread_sector_aligned_512(aux_fd, ti->file_offset, size_t(ti->byte_length),
                                                reinterpret_cast<uint8_t *>(out.data()));
            }
            if (ti->dtype == "I32") {
                std::vector<int32_t> tmp(size_t(ti->byte_length / 4u));
                if (!pread_sector_aligned_512(aux_fd, ti->file_offset, size_t(ti->byte_length),
                                              reinterpret_cast<uint8_t *>(tmp.data()))) return false;
                out.resize(tmp.size());
                for (size_t i = 0; i < tmp.size(); ++i) out[i] = int64_t(tmp[i]);
                return true;
            }
            return false;
        };
        std::vector<int64_t> aux_mult, aux_primes, aux_offsets, aux_pad;
        bool ok_aux = read_aux_i64("token_map", token_map_) &&
                      read_aux_i64("multipliers", aux_mult) &&
                      read_aux_i64("primes", aux_primes) &&
                      read_aux_i64("offsets", aux_offsets);
        if (read_aux_i64("pad_id", aux_pad) && !aux_pad.empty()) pad_id_ = aux_pad[0];
        else pad_id_ = (2u < token_map_.size()) ? token_map_[2u] : 2LL;
        ::close(aux_fd);
        if (!ok_aux || token_map_.empty()) return false;

        /* 2. Scan engram directory safetensors for layers.{lid}.engram.embed.{weight,scale} */
        std::vector<std::string> st_files;
        DIR *dir = ::opendir(engram_dir.c_str());
        if (!dir) return false;
        while (struct dirent *ent = ::readdir(dir)) {
            std::string fn = ent->d_name;
            if (fn.size() > 12u && fn.substr(fn.size() - 12u) == ".safetensors" && fn != "engram_aux.safetensors") {
                st_files.push_back(engram_dir + "/" + fn);
            }
        }
        ::closedir(dir);
        std::sort(st_files.begin(), st_files.end());

        std::vector<BeDS41SafeTensorsIndex> shard_idxs(st_files.size());
        for (size_t i = 0; i < st_files.size(); ++i) shard_idxs[i].open(st_files[i]);

        uint64_t per_layer_budget = (!layer_ids.empty()) ? (ram_tier_budget_bytes / layer_ids.size()) : 0;
        const size_t nh3 = size_t(3u * n_heads);
        for (size_t li = 0; li < layer_ids.size(); ++li) {
            uint32_t layer = layer_ids[li];
            std::string wname = "layers." + std::to_string(layer) + ".engram.embed.weight";
            std::string sname = "layers." + std::to_string(layer) + ".engram.embed.scale";
            const BeDS41TensorInfo *wt = nullptr;
            const BeDS41TensorInfo *sct = nullptr;
            std::string wfile;
            for (size_t fi = 0; fi < shard_idxs.size(); ++fi) {
                if (const BeDS41TensorInfo *t = shard_idxs[fi].find(wname)) {
                    wt = t;
                    sct = shard_idxs[fi].find(sname);
                    wfile = st_files[fi];
                    break;
                }
            }
            if (!wt || wt->shape.size() != 2) return false;

            LayerTable tbl;
            tbl.layer_id = layer;
            tbl.num_rows = wt->shape[0];
            tbl.head_dim = head_dim;
            tbl.weight_off = wt->file_offset;
            if (wt->dtype == "BF16") {
                tbl.codec = BeDS41EngramTableCodec::BF16;
                tbl.weight_row_bytes = head_dim * 2u;
                tbl.scale_row_bytes = 0u;
            } else if (wt->dtype == "U8" && sct) {
                tbl.codec = BeDS41EngramTableCodec::MXFP4;
                tbl.weight_row_bytes = head_dim / 2u;
                tbl.scale_off = sct->file_offset;
                tbl.scale_row_bytes = head_dim / 32u;
            } else if (sct) {
                tbl.codec = BeDS41EngramTableCodec::MXFP8;
                tbl.weight_row_bytes = head_dim;
                tbl.scale_off = sct->file_offset;
                tbl.scale_row_bytes = head_dim / 32u;
            } else {
                return false;
            }
            if (aux_mult.size() >= (li + 1u) * 4u) {
                for (size_t k = 0; k < 4u; ++k) tbl.multipliers[k] = aux_mult[li * 4u + k];
            }
            if (aux_primes.size() >= (li + 1u) * nh3 && aux_offsets.size() >= (li + 1u) * nh3) {
                tbl.primes.assign(aux_primes.begin() + li * nh3, aux_primes.begin() + (li + 1u) * nh3);
                tbl.offsets.assign(aux_offsets.begin() + li * nh3, aux_offsets.begin() + (li + 1u) * nh3);
            } else {
                return false;
            }

            int fd = ::open(wfile.c_str(), O_RDONLY);
            if (fd < 0) return false;
            if (mode_ == BeDS41EngramMode::SSD_NOCACHE) {
                ::fcntl(fd, F_NOCACHE, 1);
                tbl.fd = fd;
                tbl.cached_rows = 0;
            } else if (mode_ == BeDS41EngramMode::RAM_TIER) {
                ::fcntl(fd, F_NOCACHE, 1);
                tbl.fd = fd;
                uint64_t row_total = uint64_t(tbl.weight_row_bytes) + uint64_t(tbl.scale_row_bytes);
                uint64_t max_rows = (row_total > 0) ? std::min<uint64_t>(tbl.num_rows, per_layer_budget / row_total) : 0;
                tbl.cached_rows = max_rows;
                if (max_rows > 0) {
                    tbl.weight_ram.resize(size_t(max_rows) * tbl.weight_row_bytes);
                    if (!pread_sector_aligned_512(fd, tbl.weight_off, tbl.weight_ram.size(), tbl.weight_ram.data())) { ::close(fd); return false; }
                    if (tbl.scale_row_bytes > 0u) {
                        tbl.scale_ram.resize(size_t(max_rows) * tbl.scale_row_bytes);
                        if (!pread_sector_aligned_512(fd, tbl.scale_off, tbl.scale_ram.size(), tbl.scale_ram.data())) { ::close(fd); return false; }
                    }
                }
            } else {
                tbl.cached_rows = tbl.num_rows;
                tbl.weight_ram.resize(size_t(tbl.num_rows) * tbl.weight_row_bytes);
                if (!pread_sector_aligned_512(fd, tbl.weight_off, tbl.weight_ram.size(), tbl.weight_ram.data())) { ::close(fd); return false; }
                if (tbl.scale_row_bytes > 0u) {
                    tbl.scale_ram.resize(size_t(tbl.num_rows) * tbl.scale_row_bytes);
                    if (!pread_sector_aligned_512(fd, tbl.scale_off, tbl.scale_ram.size(), tbl.scale_ram.data())) { ::close(fd); return false; }
                }
                ::close(fd);
                tbl.fd = -1;
            }
            layer_order_.push_back(layer);
            tables_[layer] = std::move(tbl);
        }

        if (mode_ == BeDS41EngramMode::SSD_NOCACHE || mode_ == BeDS41EngramMode::RAM_TIER) {
            stop_workers_ = false;
            workers_.reserve(kNumWorkers);
            for (size_t w = 0; w < kNumWorkers; ++w) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        }
        return !tables_.empty();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_workers_ = true;
        }
        q_cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        for (auto &kv : tables_) {
            if (kv.second.fd >= 0) {
                ::close(kv.second.fd);
                kv.second.fd = -1;
            }
        }
        tables_.clear();
        layer_order_.clear();
        history_mirror_.clear();
        pending_.clear();
    }

    void reset_history() { history_mirror_.clear(); }

    /* Hash `tokens` at `start_pos` using host-mirrored compressed history (0 GPU sync!) */
    std::vector<uint64_t> hash_layer_rows(uint32_t layer_id,
                                          const std::vector<int32_t> &tokens,
                                          size_t start_pos) const {
        auto it = tables_.find(layer_id);
        if (it == tables_.end()) return {};
        const LayerTable &tbl = it->second;
        const size_t n_tok = tokens.size();
        const size_t prev_len = std::min(start_pos, size_t(3));
        std::vector<int64_t> hist;
        hist.reserve(prev_len + n_tok);
        for (size_t i = 0; i < prev_len; ++i) {
            size_t pos = start_pos - prev_len + i;
            int64_t v = (pos < history_mirror_.size()) ? history_mirror_[pos] : pad_id_;
            hist.push_back(v);
        }
        for (int32_t tid : tokens) {
            int64_t cid = (tid >= 0 && size_t(tid) < token_map_.size()) ? token_map_[size_t(tid)] : pad_id_;
            hist.push_back(cid);
        }

        std::vector<uint64_t> rows;
        rows.reserve(n_tok * 3u * n_heads_);
        for (size_t t = 0; t < n_tok; ++t) {
            int64_t toks[4] = {pad_id_, pad_id_, pad_id_, pad_id_};
            bool blocked = false;
            for (size_t shift = 0; shift < 4; ++shift) {
                if (start_pos + t < shift) blocked = true;
                int64_t src = (prev_len + t >= shift) ? hist[prev_len + t - shift] : pad_id_;
                if (src == -1) blocked = true;
                if (!blocked) toks[shift] = src;
            }
            int64_t hval = int64_t(uint64_t(toks[0]) * uint64_t(tbl.multipliers[0]));
            for (size_t shift = 1; shift < 4; ++shift) {
                hval ^= int64_t(uint64_t(toks[shift]) * uint64_t(tbl.multipliers[shift]));
                for (uint32_t h = 0u; h < n_heads_; ++h) {
                    size_t col = (shift - 1) * n_heads_ + h;
                    int64_t p = tbl.primes[col];
                    int64_t r = hval % p;
                    if (r < 0) r += p;
                    uint64_t rid = uint64_t(r + tbl.offsets[col]);
                    if (tbl.num_rows > 0) rid %= tbl.num_rows;
                    rows.push_back(rid);
                }
            }
        }
        return rows;
    }

    void commit_tokens(const std::vector<int32_t> &tokens, size_t start_pos) {
        if (history_mirror_.size() < start_pos) history_mirror_.resize(start_pos, pad_id_);
        history_mirror_.resize(start_pos);
        for (int32_t tid : tokens) {
            int64_t cid = (tid >= 0 && size_t(tid) < token_map_.size()) ? token_map_[size_t(tid)] : pad_id_;
            history_mirror_.push_back(cid);
        }
    }

    /* Launch async prefetch for ALL Engram layers (L1 + L14) upfront so L14 overlaps L2..L13! */
    void begin_prefetch_all(const std::vector<int32_t> &tokens, size_t start_pos) {
        pending_.clear();
        for (uint32_t layer : layer_order_) {
            std::vector<uint64_t> row_ids = hash_layer_rows(layer, tokens, start_pos);
            begin_prefetch_rows(layer, std::move(row_ids));
        }
    }

    void begin_prefetch_rows(uint32_t layer_id, std::vector<uint64_t> row_ids) {
        auto it = tables_.find(layer_id);
        if (it == tables_.end()) return;
        const LayerTable *tbl = &it->second;
        auto out = std::make_shared<std::vector<uint16_t>>(row_ids.size() * tbl->head_dim, 0u);
        if (mode_ == BeDS41EngramMode::VRAM) {
            for (size_t i = 0; i < row_ids.size(); ++i) {
                uint64_t rid = row_ids[i] % tbl->num_rows;
                const uint8_t *wp = tbl->weight_ram.data() + rid * tbl->weight_row_bytes;
                const uint8_t *sp = (tbl->scale_row_bytes > 0u)
                    ? (tbl->scale_ram.data() + rid * tbl->scale_row_bytes) : nullptr;
                decode_row_bf16(tbl->codec, tbl->head_dim, wp, sp,
                                out->data() + i * tbl->head_dim);
            }
            std::promise<std::shared_ptr<std::vector<uint16_t>>> pr;
            pr.set_value(out);
            pending_[layer_id] = pr.get_future();
            return;
        }

        /* SSD_NOCACHE mode: fan out row reads across the 8-thread async worker pool */
        auto pr = std::make_shared<std::promise<std::shared_ptr<std::vector<uint16_t>>>>();
        pending_[layer_id] = pr->get_future();
        const size_t n_rows = row_ids.size();
        if (n_rows == 0) {
            pr->set_value(out);
            return;
        }
        auto rids = std::make_shared<std::vector<uint64_t>>(std::move(row_ids));
        const size_t chunks = std::min(kNumWorkers, n_rows);
        auto rem = std::make_shared<std::atomic<size_t>>(chunks);
        for (size_t c = 0; c < chunks; ++c) {
            size_t lo = (n_rows * c) / chunks;
            size_t hi = (n_rows * (c + 1)) / chunks;
            enqueue_task([tbl, rids, out, lo, hi, rem, pr]() {
                std::vector<uint8_t> wbuf(tbl->weight_row_bytes);
                std::vector<uint8_t> sbuf(std::max<uint32_t>(tbl->scale_row_bytes, 1u));
                for (size_t i = lo; i < hi; ++i) {
                    uint64_t rid = (*rids)[i] % tbl->num_rows;
                    if (rid < tbl->cached_rows) {
                        const uint8_t *wp = tbl->weight_ram.data() + rid * tbl->weight_row_bytes;
                        const uint8_t *sp = (tbl->scale_row_bytes > 0u)
                            ? (tbl->scale_ram.data() + rid * tbl->scale_row_bytes) : nullptr;
                        decode_row_bf16(tbl->codec, tbl->head_dim, wp, sp,
                                        out->data() + i * tbl->head_dim);
                    } else {
                        pread_sector_aligned_512(tbl->fd,
                                                 tbl->weight_off + rid * tbl->weight_row_bytes,
                                                 tbl->weight_row_bytes, wbuf.data());
                        if (tbl->scale_row_bytes > 0u) {
                            pread_sector_aligned_512(tbl->fd,
                                                     tbl->scale_off + rid * tbl->scale_row_bytes,
                                                     tbl->scale_row_bytes, sbuf.data());
                        }
                        decode_row_bf16(tbl->codec, tbl->head_dim, wbuf.data(), sbuf.data(),
                                        out->data() + i * tbl->head_dim);
                    }
                }
                if (rem->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    pr->set_value(out);
                }
            });
        }
    }

    std::shared_ptr<std::vector<uint16_t>> wait_layer(uint32_t layer_id) {
        auto it = pending_.find(layer_id);
        if (it == pending_.end()) return nullptr;
        auto res = it->second.get();
        pending_.erase(it);
        return res;
    }

    BeDS41EngramMode mode() const { return mode_; }
    size_t history_size() const { return history_mirror_.size(); }
    const LayerTable *table(uint32_t layer_id) const {
        auto it = tables_.find(layer_id);
        return (it == tables_.end()) ? nullptr : &it->second;
    }

private:
    void enqueue_task(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            tasks_.push(std::move(fn));
        }
        q_cv_.notify_one();
    }

    void worker_loop() {
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [this]() { return stop_workers_ || !tasks_.empty(); });
                if (stop_workers_ && tasks_.empty()) return;
                job = std::move(tasks_.front());
                tasks_.pop();
            }
            job();
        }
    }

    BeDS41EngramMode mode_ = BeDS41EngramMode::SSD_NOCACHE;
    uint32_t n_heads_ = 8u;
    uint32_t head_dim_ = 256u;
    int64_t pad_id_ = 2;
    std::vector<int64_t> token_map_;
    std::vector<int64_t> history_mirror_;
    std::vector<uint32_t> layer_order_;
    std::unordered_map<uint32_t, LayerTable> tables_;
    std::unordered_map<uint32_t, std::future<std::shared_ptr<std::vector<uint16_t>>>> pending_;

    std::vector<std::thread> workers_;
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::queue<std::function<void()>> tasks_;
    bool stop_workers_ = false;
};

/* ============================================================================
 * Configless Standalone `dspark/dspark.safetensors` + 2-Bit Proxy Helper
 * ============================================================================ */

struct BeDS41DSparkHelper {
    uint32_t block_size = 5u;
    uint32_t n_routed_experts = 128u;
    uint32_t num_experts_per_tok = 3u;
    uint32_t markov_rank = 256u;
    std::vector<uint32_t> target_layer_ids = {37u, 38u, 39u};
    std::string sidecar_path;
    BeDS41SafeTensorsIndex index;
    bool loaded = false;

    /* Detects standalone `dspark/dspark.safetensors` WITHOUT requiring `dspark/config.json` */
    bool open_configless(const std::string &model_dir, const BeDS41Config &cfg) {
        block_size = cfg.dspark_block_size;
        n_routed_experts = cfg.dspark_n_routed_experts;
        num_experts_per_tok = cfg.dspark_num_experts_per_tok;
        markov_rank = cfg.dspark_markov_rank;
        target_layer_ids = cfg.dspark_target_layer_ids;
        loaded = false;

        const std::string candidates[4] = {
            model_dir + "/dspark/dspark.safetensors",
            model_dir + "/dspark/mtp.safetensors",
            model_dir + "/dspark.safetensors",
            model_dir + "/model.safetensors"
        };
        for (const std::string &cand : candidates) {
            struct stat st_buf{};
            if (::stat(cand.c_str(), &st_buf) == 0 && S_ISREG(st_buf.st_mode)) {
                if (index.open(cand) && index.has_prefix("mtp.")) {
                    sidecar_path = cand;
                    loaded = true;
                    return true;
                }
            }
        }
        return false;
    }

    /* Quantize BF16 LM-head [vocab, K] -> 2-bit affine proxy (gs=64 or 128) for shortlist generation */
    static void build_proxy2_from_bf16(const uint16_t *lm_head_bf16,
                                       uint32_t vocab, uint32_t K, uint32_t group_size,
                                       std::vector<uint32_t> &w_proxy,
                                       std::vector<uint32_t> &sb_proxy) {
        const uint32_t words_per_row = K / 16u;
        const uint32_t groups_per_row = K / group_size;
        w_proxy.assign(size_t(vocab) * words_per_row, 0u);
        sb_proxy.assign(size_t(vocab) * groups_per_row, 0u);
        auto f32_to_f16_bits = [](float x) -> uint16_t {
            __fp16 h = __fp16(x);
            uint16_t u = 0;
            std::memcpy(&u, &h, 2);
            return u;
        };
        for (uint32_t v = 0u; v < vocab; ++v) {
            const uint16_t *row = lm_head_bf16 + size_t(v) * K;
            for (uint32_t g = 0u; g < groups_per_row; ++g) {
                float lo = 1e30f, hi = -1e30f;
                for (uint32_t j = 0u; j < group_size; ++j) {
                    float val = be_ds41_bf16_to_f32(row[g * group_size + j]);
                    lo = std::min(lo, val);
                    hi = std::max(hi, val);
                }
                float sc = std::max((hi - lo) / 3.0f, 1e-7f);
                uint16_t sh = f32_to_f16_bits(sc);
                uint16_t bh = f32_to_f16_bits(lo);
                sb_proxy[size_t(v) * groups_per_row + g] = uint32_t(sh) | (uint32_t(bh) << 16u);
                float inv = 1.0f / sc;
                uint32_t w_per_g = group_size / 16u;
                for (uint32_t wi = 0u; wi < w_per_g; ++wi) {
                    uint32_t packed = 0u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        float val = be_ds41_bf16_to_f32(row[g * group_size + wi * 16u + j]);
                        int q = int(std::lrintf((val - lo) * inv));
                        q = std::clamp(q, 0, 3);
                        packed |= (uint32_t(q) << (2u * j));
                    }
                    w_proxy[size_t(v) * words_per_row + g * w_per_g + wi] = packed;
                }
            }
        }
    }
};

/* ============================================================================
 * Host Param Structs (ABI-matched 1:1 with MSL structs)
 * ============================================================================ */

struct BeDS41JangRotP {
    uint32_t K, routes, in_rows, div;
    uint32_t experts, outliers, has_cs, use_h32;
    uint32_t use_perm, use_expert_id, pad0, pad1;
};

struct BeDS41JangMoeP {
    uint32_t N, K, words, experts;
    uint32_t routes, codec, mult, outliers;
    float mean0, mean1, inv_std0, inv_std1;
    uint32_t has_outliers, in_div; float swiglu_limit; uint32_t use_in_perm;
};

struct BeDS41JangDecP {
    uint32_t M, N, K, words;
    uint32_t experts, topk, codec, mult;
    uint32_t outliers, has_cs, has_outliers, use_h32;
    float mean0, mean1, inv_std0, inv_std1;
    float swiglu_limit; uint32_t pad0, pad1, pad2;
};

struct BeDS41Fp4MoeP {
    uint32_t M, N, K, experts;
    uint32_t routes, topk, is_nvfp4; float swiglu_limit;
};

struct BeDS41RouterP {
    uint32_t rows, experts, topk, norm_topk; float scale;
};

struct BeDS41HcMixP { uint32_t rows, dim, expand, groups; };
struct BeDS41HcSinkP { uint32_t rows, dim, groups, iters; float norm_eps, hc_eps; };
struct BeDS41CompressP { uint32_t rows, dim, ratio, rotary, apply_rope, start_group, pad0, pad1; };
struct BeDS41SelectP { uint32_t rows, keys, topk, start, ratio, block, mask_blocks, candidates; };
struct BeDS41MergeP { uint32_t rows, keys, lists, width, keep; };
struct BeDS41IndexP { uint32_t rows, heads, dim, keys; float scale; uint32_t use_cand, cand_blocks_per_row, block_size; };
struct BeDS41SplitAttnP {
    uint32_t rows, heads, dim, raw_rows;
    uint32_t window, picks, pool_rows; float scale;
    uint32_t slots, blocks, window_blocks, pool_stride;
    uint32_t first, ratio, topk, pool_is_bf16;
};
struct BeDS41SplitMergeP { uint32_t rope, rotary; };
struct BeDS41AttendP {
    uint32_t rows, heads, raw_rows, window;
    uint32_t picks, pool_rows, rotary, write_f32;
    float scale; uint32_t pool_is_bf16, pad0, pad1;
};
struct BeDS41OGroupP { uint32_t rows, o_groups, o_lora_rank, group_in; };
struct BeDS41EngramP { uint32_t rows, dim, hc; float eps, inv_dim, inv_sqrt_dim; };
struct BeDS41EngramGatherP { uint32_t num_lookups, head_dim, codec, table_rows, use_row_ids, pad0, pad1, pad2; };
struct BeDS41MarkovP { uint32_t vocab, rank, mode, per_block; };
struct BeDS41Proxy2P { uint32_t vocab, K, rows, group_size, words, groups, pad0, pad1; };
struct BeDS41RescoreP { uint32_t rows, vocab, hidden, rank, anchor, shortlist_k; float conf_bias; uint32_t pad0; };

/* ============================================================================
 * `BeMetalDS41` — Complete Metal 4.0 NAX + Metal 3.2 GOLD Pipeline & Dispatcher
 * ============================================================================ */

struct BeMetalDS41 {
    id<MTLDevice> dev = nil;
    bool has_m5_nax = false;
    BeDS41Config cfg;
    BeJangTq2Config jangtq2_cfg;

    /* Metal 3.2 GOLD pipelines */
    id<MTLComputePipelineState> p_jang_rot = nil;
    id<MTLComputePipelineState> p_m3_jang_moe = nil;
    id<MTLComputePipelineState> p_jang_pair_m1 = nil;
    id<MTLComputePipelineState> p_jang_pair_m8 = nil;
    id<MTLComputePipelineState> p_jang_down_m1 = nil;
    id<MTLComputePipelineState> p_jang_down_m8 = nil;

    id<MTLComputePipelineState> p_m3_fp4_moe = nil;
    id<MTLComputePipelineState> p_fp4_pair_m1 = nil;
    id<MTLComputePipelineState> p_fp4_pair_m8 = nil;
    id<MTLComputePipelineState> p_fp4_down_m1 = nil;
    id<MTLComputePipelineState> p_fp4_down_m8 = nil;

    id<MTLComputePipelineState> p_router = nil;
    id<MTLComputePipelineState> p_hc_up_mix = nil;
    id<MTLComputePipelineState> p_hc_down_sinkhorn = nil;
    id<MTLComputePipelineState> p_compress_kv_r2 = nil;
    id<MTLComputePipelineState> p_dsa_cand_scores = nil;
    id<MTLComputePipelineState> p_dsa_cand_mask = nil;
    id<MTLComputePipelineState> p_dsa_topk_512 = nil;
    id<MTLComputePipelineState> p_dsa_select_merge = nil;
    id<MTLComputePipelineState> p_m3_dsa_index = nil;
    id<MTLComputePipelineState> p_attend_split_dec = nil;
    id<MTLComputePipelineState> p_attend_split_mrg = nil;
    id<MTLComputePipelineState> p_m3_attend = nil;
    id<MTLComputePipelineState> p_o_group_proj = nil;
    id<MTLComputePipelineState> p_engram_gate = nil;
    id<MTLComputePipelineState> p_engram_gather_dequant = nil;
    id<MTLComputePipelineState> p_dspark_markov_bf16 = nil;
    id<MTLComputePipelineState> p_dspark_proxy2 = nil;
    id<MTLComputePipelineState> p_dspark_rescore = nil;
    id<MTLComputePipelineState> p_init_h4_f32 = nil;
    id<MTLComputePipelineState> p_f32_to_bf16 = nil;
    id<MTLComputePipelineState> p_bf16_to_f32 = nil;
    id<MTLComputePipelineState> p_rmsnorm_bf16 = nil;
    id<MTLComputePipelineState> p_rope_tail64 = nil;
    id<MTLComputePipelineState> p_hc_post_expand = nil;
    id<MTLComputePipelineState> p_hc_final_col = nil;
    id<MTLComputePipelineState> p_kv_comp_fin = nil;
    id<MTLComputePipelineState> p_swiglu_clamp10 = nil;
    id<MTLComputePipelineState> p_add_f32_bf16 = nil;
    id<MTLComputePipelineState> p_mxfp8_o_grp = nil;
    id<MTLComputePipelineState> p_capture_tap = nil;
    id<MTLComputePipelineState> p_moe_pf_scatter = nil;
    id<MTLComputePipelineState> p_moe_pf_gather = nil;

    /* Metal 4.0 NAX pipelines (Apple10 M5) */
    id<MTLComputePipelineState> p_nax_jang_b2 = nil;
    id<MTLComputePipelineState> p_nax_jang_b3 = nil;
    id<MTLComputePipelineState> p_nax_jang_b4 = nil;
    id<MTLComputePipelineState> p_nax_jang_b5 = nil;
    id<MTLComputePipelineState> p_nax_jang_b6 = nil;
    id<MTLComputePipelineState> p_nax_jang_jh2 = nil;
    id<MTLComputePipelineState> p_nax_jang_jh4 = nil;
    id<MTLComputePipelineState> p_nax_jang_cb2 = nil;
    id<MTLComputePipelineState> p_nax_nvfp4_bm64 = nil;
    id<MTLComputePipelineState> p_nax_mxfp4_bm64 = nil;
    id<MTLComputePipelineState> p_nax_fp4_gu_bm64 = nil;
    id<MTLComputePipelineState> p_nax_dsa_index = nil;
    id<MTLComputePipelineState> p_nax_attend = nil;

    static bool detect_m5_nax(id<MTLDevice> device) {
        if (be_metal_emulate_no_nax()) return false;
        if (!device) return false;
        const char *name = [[device name] UTF8String];
        if (name && std::strstr(name, "M5")) return true;
        char hw[128] = {0};
        size_t sz = sizeof(hw) - 1;
        if (::sysctlbyname("hw.model", hw, &sz, nullptr, 0) == 0) {
            const char *q = hw;
            while (*q && !(*q >= '0' && *q <= '9')) ++q;
            if (*q) {
                int gen = std::atoi(q);
                if (gen >= 17) return true;
            }
        }
        return false;
    }

    template <typename AotCacheT = void>
    bool init(id<MTLDevice> device, AotCacheT *aot_cache = nullptr) {
        dev = device;
        if (!dev) return false;

        /* 1. Compile Metal 3.2 GOLD library */
        NSError *err = nil;
        id<MTLLibrary> lib3 = nil;
        if constexpr (!std::is_void_v<AotCacheT>) {
            if (aot_cache) {
                lib3 = aot_cache->load_library("deepseek_v41", kMetalDS41M3MSL, false, false, true, nullptr, &err);
            }
        }
        if (!lib3) {
            MTLCompileOptions *opt3 = [MTLCompileOptions new];
            opt3.languageVersion = MTLLanguageVersion3_2;
            lib3 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDS41M3MSL]
                                     options:opt3 error:&err];
        }
        if (!lib3) {
            fprintf(stderr, "[BeMetalDS41] Metal 3.2 compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        auto mk_pso = [&](id<MTLLibrary> lib, const char *unit_name, const char *fn_name, bool is_nax) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> ps = aot_cache->get_pso(unit_name, lib, fn_name, is_nax);
                    if (ps) return ps;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
            if (!fn) {
                fprintf(stderr, "[BeMetalDS41] Missing function: %s\n", fn_name);
                return nil;
            }
            NSError *pe = nil;
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!ps && pe) {
                fprintf(stderr, "[BeMetalDS41] PSO error (%s): %s\n", fn_name,
                        [[pe localizedDescription] UTF8String]);
            }
            return ps;
        };

        p_jang_rot       = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_rot_h128", false);
        p_m3_jang_moe    = mk_pso(lib3, "deepseek_v41", "be_m3_ds41_jangtq2_moe_h8x8", false);
        p_jang_pair_m1   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_moe_pair_swiglu_m1", false);
        p_jang_pair_m8   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_moe_pair_swiglu_m8", false);
        p_jang_down_m1   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_moe_down_combine_m1", false);
        p_jang_down_m8   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_moe_down_combine_m8", false);

        p_m3_fp4_moe     = mk_pso(lib3, "deepseek_v41", "be_m3_ds41_fp4_moe_h8x8", false);
        p_fp4_pair_m1    = mk_pso(lib3, "deepseek_v41", "be_ds41_fp4_moe_pair_swiglu_m1", false);
        p_fp4_pair_m8    = mk_pso(lib3, "deepseek_v41", "be_ds41_fp4_moe_pair_swiglu_m8", false);
        p_fp4_down_m1    = mk_pso(lib3, "deepseek_v41", "be_ds41_fp4_moe_down_combine_m1", false);
        p_fp4_down_m8    = mk_pso(lib3, "deepseek_v41", "be_ds41_fp4_moe_down_combine_m8", false);

        p_router         = mk_pso(lib3, "deepseek_v41", "be_ds41_router_sqrtsoftplus_noaux_tc", false);
        p_hc_up_mix      = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_up_mix", false);
        p_hc_down_sinkhorn = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_down_sinkhorn", false);
        p_compress_kv_r2 = mk_pso(lib3, "deepseek_v41", "be_ds41_compress_kv_r2", false);
        p_dsa_cand_scores = mk_pso(lib3, "deepseek_v41", "be_ds41_dsa_candidate_scores", false);
        p_dsa_cand_mask  = mk_pso(lib3, "deepseek_v41", "be_ds41_dsa_candidate_mask", false);
        p_dsa_topk_512   = mk_pso(lib3, "deepseek_v41", "be_ds41_dsa_topk_512", false);
        p_dsa_select_merge = mk_pso(lib3, "deepseek_v41", "be_ds41_dsa_select_merge", false);
        p_m3_dsa_index   = mk_pso(lib3, "deepseek_v41", "be_m3_ds41_dsa_index_h8x8", false);
        p_attend_split_dec = mk_pso(lib3, "deepseek_v41", "be_ds41_attend_split_decode", false);
        p_attend_split_mrg = mk_pso(lib3, "deepseek_v41", "be_ds41_attend_split_merge", false);
        p_m3_attend      = mk_pso(lib3, "deepseek_v41", "be_m3_ds41_attend_h8x8", false);
        p_o_group_proj   = mk_pso(lib3, "deepseek_v41", "be_ds41_o_group_proj", false);
        p_engram_gate    = mk_pso(lib3, "deepseek_v41", "be_ds41_engram_gate", false);
        p_engram_gather_dequant = mk_pso(lib3, "deepseek_v41", "be_ds41_engram_gather_dequant", false);
        p_dspark_markov_bf16 = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_markov_bf16", false);
        p_dspark_proxy2  = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_proxy2_logits", false);
        p_dspark_rescore = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_proxy_rescore", false);
        p_init_h4_f32    = mk_pso(lib3, "deepseek_v41", "be_ds41_init_h4_f32", false);
        p_f32_to_bf16    = mk_pso(lib3, "deepseek_v41", "be_ds41_f32_to_bf16", false);
        p_bf16_to_f32    = mk_pso(lib3, "deepseek_v41", "be_ds41_bf16_to_f32", false);
        p_rmsnorm_bf16   = mk_pso(lib3, "deepseek_v41", "be_ds41_rmsnorm_bf16", false);
        p_rope_tail64    = mk_pso(lib3, "deepseek_v41", "be_ds41_rope_tail64_bf16", false);
        p_hc_post_expand = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_post_expand_only", false);
        p_hc_final_col   = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_final_collapse_norm", false);
        p_kv_comp_fin    = mk_pso(lib3, "deepseek_v41", "be_ds41_kv_compress_finalize", false);
        p_swiglu_clamp10 = mk_pso(lib3, "deepseek_v41", "be_ds41_swiglu_clamp10_f32", false);
        p_add_f32_bf16   = mk_pso(lib3, "deepseek_v41", "be_ds41_add_f32_to_bf16", false);
        p_mxfp8_o_grp    = mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_o_group_proj", false);
        p_capture_tap    = mk_pso(lib3, "deepseek_v41", "be_ds41_capture_mean_tap", false);
        p_moe_pf_scatter = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_prefill_scatter_add", false);
        p_moe_pf_gather  = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_prefill_gather_bf16", false);

        /* 2. Compile Metal 4.0 NAX library on Apple10 M5 (unless BE_EMULATE_NO_NAX=1) */
        has_m5_nax = detect_m5_nax(dev);
        if (has_m5_nax) {
            NSError *e4 = nil;
            id<MTLLibrary> lib4 = nil;
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    lib4 = aot_cache->load_library("deepseek_v41", kMetalDS41NaxMSL, true, false, true, nullptr, &e4);
                }
            }
            if (!lib4) {
                MTLCompileOptions *opt4 = [MTLCompileOptions new];
                opt4.languageVersion = (MTLLanguageVersion)0x40000;
                lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDS41NaxMSL]
                                         options:opt4 error:&e4];
            }
            if (!lib4) {
                fprintf(stderr, "[BeMetalDS41] Metal 4.0 NAX compile error: %s\n",
                        e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                has_m5_nax = false;
            } else {
                p_nax_jang_b2     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jangtq2_moe_nax_b2", true);
                p_nax_jang_b3     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jangtq2_moe_nax_b3", true);
                p_nax_jang_b4     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jangtq2_moe_nax_b4", true);
                p_nax_jang_b5     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jangtq2_moe_nax_b5", true);
                p_nax_jang_b6     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jangtq2_moe_nax_b6", true);
                p_nax_jang_jh2    = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jangtq2_moe_nax_jh2", true);
                p_nax_jang_jh4    = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jangtq2_moe_nax_jh4", true);
                p_nax_jang_cb2    = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jangtq2_moe_nax_cb2", true);
                p_nax_nvfp4_bm64  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_nvfp4_moe_nax_bm64", true);
                p_nax_mxfp4_bm64  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp4_moe_nax_bm64", true);
                p_nax_fp4_gu_bm64 = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_fp4_moe_gu_nax_bm64", true);
                p_nax_dsa_index   = mk_pso(lib4, "deepseek_v41", "be_ds41_dsa_index_nax", true);
                p_nax_attend      = mk_pso(lib4, "deepseek_v41", "be_ds41_attend_nax", true);
            }
        }
        return (p_m3_jang_moe != nil && p_router != nil && p_hc_up_mix != nil && p_hc_down_sinkhorn != nil);
    }

    id<MTLComputePipelineState> jangtq2_nax_pso(BeDS41ExpertCodec codec) const {
        if (!has_m5_nax) return nil;
        switch (codec) {
            case BE_DS41_CODEC_JT1:   return p_nax_jang_b2;
            case BE_DS41_CODEC_JT1_5: return p_nax_jang_b3;
            case BE_DS41_CODEC_JT2:   return p_nax_jang_b4;
            case BE_DS41_CODEC_JT2_5: return p_nax_jang_b5;
            case BE_DS41_CODEC_JT3:   return p_nax_jang_b6;
            case BE_DS41_CODEC_JH2:   return p_nax_jang_jh2;
            case BE_DS41_CODEC_JH4:   return p_nax_jang_jh4;
            case BE_DS41_CODEC_CB2:   return p_nax_jang_cb2;
            default:                  return nil;
        }
    }

    /* ---- Clean Production Dispatch Helpers ---- */

    void encode_router(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> logits, id<MTLBuffer> bias,
                       id<MTLBuffer> out_ids, id<MTLBuffer> out_weights,
                       uint32_t rows, uint32_t experts = 384u, uint32_t topk = 6u,
                       bool norm_topk = true, float scale = 1.5f) const {
        BeDS41RouterP p{rows, experts, topk, norm_topk ? 1u : 0u, scale};
        [enc setComputePipelineState:p_router];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:bias offset:0 atIndex:1];
        [enc setBuffer:out_ids offset:0 atIndex:2];
        [enc setBuffer:out_weights offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_hc_boundary(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> x_in, id<MTLBuffer> branch_in,
                            id<MTLBuffer> post_in, id<MTLBuffer> comb_in,
                            id<MTLBuffer> x_out, id<MTLBuffer> pre_in,
                            id<MTLBuffer> fn_w, id<MTLBuffer> collapsed,
                            id<MTLBuffer> partial, id<MTLBuffer> scale,
                            id<MTLBuffer> base, id<MTLBuffer> mixes_out,
                            id<MTLBuffer> pre_out, id<MTLBuffer> post_out,
                            id<MTLBuffer> comb_out, id<MTLBuffer> rms_w,
                            id<MTLBuffer> normed_out,
                            uint32_t rows, uint32_t dim, bool do_expand,
                            uint32_t sinkhorn_iters = 20u,
                            float rms_eps = 1e-20f, float hc_eps = 1e-6f) const {
        uint32_t groups = dim / 64u;
        BeDS41HcMixP pm{rows, dim, do_expand ? 1u : 0u, groups};
        [enc setComputePipelineState:p_hc_up_mix];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:branch_in offset:0 atIndex:1];
        [enc setBuffer:post_in offset:0 atIndex:2];
        [enc setBuffer:comb_in offset:0 atIndex:3];
        [enc setBuffer:x_out offset:0 atIndex:4];
        [enc setBuffer:pre_in offset:0 atIndex:5];
        [enc setBuffer:fn_w offset:0 atIndex:6];
        [enc setBuffer:collapsed offset:0 atIndex:7];
        [enc setBuffer:partial offset:0 atIndex:8];
        [enc setBytes:&pm length:sizeof(pm) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(groups, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        BeDS41HcSinkP ps{rows, dim, groups, sinkhorn_iters, rms_eps, hc_eps};
        [enc setComputePipelineState:p_hc_down_sinkhorn];
        [enc setBuffer:partial offset:0 atIndex:0];
        [enc setBuffer:scale offset:0 atIndex:1];
        [enc setBuffer:base offset:0 atIndex:2];
        [enc setBuffer:mixes_out offset:0 atIndex:3];
        [enc setBuffer:pre_out offset:0 atIndex:4];
        [enc setBuffer:post_out offset:0 atIndex:5];
        [enc setBuffer:comb_out offset:0 atIndex:6];
        [enc setBuffer:collapsed offset:0 atIndex:7];
        [enc setBuffer:rms_w offset:0 atIndex:8];
        [enc setBuffer:normed_out offset:0 atIndex:9];
        [enc setBytes:&ps length:sizeof(ps) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_jangtq2_moe_prefill(id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> x_rot, id<MTLBuffer> packed,
                                    id<MTLBuffer> scales_f32, id<MTLBuffer> scales_f16,
                                    id<MTLBuffer> codebook, id<MTLBuffer> offsets,
                                    id<MTLBuffer> x_orig, id<MTLBuffer> ocol,
                                    id<MTLBuffer> wout, id<MTLBuffer> in_perm,
                                    id<MTLBuffer> out, const BeDS41JangMoeP &p,
                                    uint32_t total_m_tiles, bool force_m3 = false) const {
        id<MTLComputePipelineState> pso = (!force_m3) ? jangtq2_nax_pso(BeDS41ExpertCodec(p.codec)) : nil;
        if (!pso) pso = p_m3_jang_moe;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_rot offset:0 atIndex:0];
        [enc setBuffer:packed offset:0 atIndex:1];
        [enc setBuffer:scales_f32 offset:0 atIndex:2];
        [enc setBuffer:scales_f16 offset:0 atIndex:3];
        [enc setBuffer:codebook offset:0 atIndex:4];
        [enc setBuffer:offsets offset:0 atIndex:5];
        [enc setBuffer:x_orig offset:0 atIndex:6];
        [enc setBuffer:ocol offset:0 atIndex:7];
        [enc setBuffer:wout offset:0 atIndex:8];
        [enc setBuffer:in_perm offset:0 atIndex:9];
        [enc setBuffer:out offset:0 atIndex:10];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 63u) / 64u, total_m_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_fp4_moe_prefill(id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> x_bf16, id<MTLBuffer> w_packed,
                                id<MTLBuffer> w_scales, id<MTLBuffer> w_global_scale,
                                id<MTLBuffer> offsets, id<MTLBuffer> out,
                                const BeDS41Fp4MoeP &p, uint32_t total_m_tiles,
                                bool force_m3 = false) const {
        bool use_nax = has_m5_nax && !force_m3;
        id<MTLComputePipelineState> pso = use_nax
            ? (p.is_nvfp4 ? p_nax_nvfp4_bm64 : p_nax_mxfp4_bm64)
            : p_m3_fp4_moe;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_bf16 offset:0 atIndex:0];
        [enc setBuffer:w_packed offset:0 atIndex:1];
        [enc setBuffer:w_scales offset:0 atIndex:2];
        [enc setBuffer:w_global_scale offset:0 atIndex:3];
        [enc setBuffer:offsets offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 63u) / 64u, total_m_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_dsa_index(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> q_bf16, id<MTLBuffer> k_bf16,
                          id<MTLBuffer> weights_bf16, id<MTLBuffer> cand_blocks,
                          id<MTLBuffer> out_scores, const BeDS41IndexP &p,
                          bool force_m3 = false) const {
        id<MTLComputePipelineState> pso = (has_m5_nax && !force_m3 && p_nax_dsa_index)
            ? p_nax_dsa_index : p_m3_dsa_index;
        uint32_t total_slots = (p.use_cand != 0u) ? (p.cand_blocks_per_row * p.block_size) : p.keys;
        [enc setComputePipelineState:pso];
        [enc setBuffer:q_bf16 offset:0 atIndex:0];
        [enc setBuffer:k_bf16 offset:0 atIndex:1];
        [enc setBuffer:weights_bf16 offset:0 atIndex:2];
        [enc setBuffer:cand_blocks offset:0 atIndex:3];
        [enc setBuffer:out_scores offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((total_slots + 63u) / 64u, p.rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_attend(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> q, id<MTLBuffer> raw_kv,
                       id<MTLBuffer> pool_codes, id<MTLBuffer> pool_sc, id<MTLBuffer> pool_bi,
                       id<MTLBuffer> wi, id<MTLBuffer> ci, id<MTLBuffer> sink,
                       id<MTLBuffer> pos, id<MTLBuffer> inv_freq,
                       id<MTLBuffer> out_f32, id<MTLBuffer> out_bf16,
                       const BeDS41AttendP &p, bool force_m3 = false) const {
        bool use_nax = has_m5_nax && !force_m3 && (p_nax_attend != nil);
        [enc setComputePipelineState:(use_nax ? p_nax_attend : p_m3_attend)];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:raw_kv offset:0 atIndex:1];
        [enc setBuffer:pool_codes offset:0 atIndex:2];
        [enc setBuffer:pool_sc offset:0 atIndex:3];
        [enc setBuffer:pool_bi offset:0 atIndex:4];
        [enc setBuffer:wi offset:0 atIndex:5];
        [enc setBuffer:ci offset:0 atIndex:6];
        [enc setBuffer:sink offset:0 atIndex:7];
        [enc setBuffer:pos offset:0 atIndex:8];
        [enc setBuffer:inv_freq offset:0 atIndex:9];
        [enc setBuffer:out_f32 offset:0 atIndex:10];
        [enc setBuffer:out_bf16 offset:0 atIndex:11];
        [enc setBytes:&p length:sizeof(p) atIndex:12];
        if (use_nax) {
            [enc dispatchThreadgroups:MTLSizeMake(p.rows, (p.heads + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(p.rows, (p.heads + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_attend_split_decode(id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> q, id<MTLBuffer> raw_kv,
                                    id<MTLBuffer> pool_codes, id<MTLBuffer> pool_sc, id<MTLBuffer> pool_bi,
                                    id<MTLBuffer> wi, id<MTLBuffer> ci,
                                    id<MTLBuffer> stats, id<MTLBuffer> numer,
                                    id<MTLBuffer> sink, id<MTLBuffer> pos, id<MTLBuffer> inv_freq,
                                    id<MTLBuffer> out_f32, id<MTLBuffer> out_bf16,
                                    const BeDS41SplitAttnP &p, const BeDS41SplitMergeP &m) const {
        [enc setComputePipelineState:p_attend_split_dec];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:raw_kv offset:0 atIndex:1];
        [enc setBuffer:pool_codes offset:0 atIndex:2];
        [enc setBuffer:pool_sc offset:0 atIndex:3];
        [enc setBuffer:pool_bi offset:0 atIndex:4];
        [enc setBuffer:wi offset:0 atIndex:5];
        [enc setBuffer:ci offset:0 atIndex:6];
        [enc setBuffer:stats offset:0 atIndex:7];
        [enc setBuffer:numer offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(p.blocks, (p.heads + 7u) / 8u, p.rows)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_attend_split_mrg];
        [enc setBuffer:stats offset:0 atIndex:0];
        [enc setBuffer:numer offset:0 atIndex:1];
        [enc setBuffer:sink offset:0 atIndex:2];
        [enc setBuffer:out_f32 offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBuffer:pos offset:0 atIndex:5];
        [enc setBuffer:inv_freq offset:0 atIndex:6];
        [enc setBuffer:out_bf16 offset:0 atIndex:7];
        [enc setBytes:&m length:sizeof(m) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(p.rows, p.heads, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_engram_gather_dequant(id<MTLComputeCommandEncoder> enc,
                                      id<MTLBuffer> weights, id<MTLBuffer> scales,
                                      id<MTLBuffer> row_ids, id<MTLBuffer> out_bf16,
                                      const BeDS41EngramGatherP &p) const {
        [enc setComputePipelineState:p_engram_gather_dequant];
        [enc setBuffer:weights offset:0 atIndex:0];
        [enc setBuffer:scales offset:0 atIndex:1];
        [enc setBuffer:row_ids offset:0 atIndex:2];
        [enc setBuffer:out_bf16 offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(p.head_dim, p.num_lookups, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(p.head_dim, 256u), 1, 1)];
    }
};
