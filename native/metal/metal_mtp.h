#pragma once

/*
 * BloodEngine Native Metal Multi-Token Prediction (MTP) Speculative Engine
 * ========================================================================
 * Clean-room Metal 3 / Metal 4 GPU-chained recursive MTP drafter supporting:
 *   1) Expanded-stream mHC MTP (Qwen4: per-stream grouped RMSNorm over [hc, H],
 *      fc_hidden(h_n[s]) + fc_embedding(e_n), full-attention MoE mtp.layers.0,
 *      mtp.hyper_connection_mixer collapse, recursive u1 chaining)
 *   2) Classic dense/MoE MTP (Qwen3.5 / DeepSeek / MiMo: pre_fc_norm_embedding +
 *      pre_fc_norm_hidden + concat [H, 2*H] fc + mtp.layers.0 + mtp.norm)
 *   3) Single-Command-Buffer GPU-Chained Recursive Drafting (0 CPU-GPU syncs across
 *      all K recursive draft steps!) + 32K Active-Vocab Indexed LM Head (~0.10 ms/step)
 *   4) Rule-0 Adaptive Depth Controller (ladder {1,2,3,4,5}, D3 cold-start,
 *      AR-safety valve, verbatim prompt-lookup ring) + strict 0-ULP verify parity
 */

#include <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>
#include "../include/be_metal_aot.h"

static const char* kMetalMtpMSL = R"(
#include <metal_stdlib>
using namespace metal;

inline float mtp_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }

struct MtpRmsGrpP { uint M; uint H; uint hc; float eps; uint uo; };
kernel void be_m_mtp_rms_grouped(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MtpRmsGrpP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint s = tgid.x, m = tgid.y;
    if (s >= p.hc || m >= p.M) return;
    threadgroup float sm[8];
    ulong xbase = (ulong(m) * p.hc + s) * p.H;
    ulong wbase = ulong(s) * p.H;
    device const float *xr = x + xbase;
    device const float *wr = w + wbase;
    device float *yr = y + xbase;
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float v = xr[d];
        ss = fma(v, v, ss);
    }
    float sg_s = simd_sum(ss);
    if (lane == 0u) sm[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint d = tid; d < p.H; d += 256u) {
        float wv = (p.uo != 0u) ? (1.0f + wr[d]) : wr[d];
        yr[d] = xr[d] * inv * wv;
    }
}

struct MtpAddBcastP { uint M; uint H; uint hc; };
kernel void be_m_mtp_add_bcast(
    device const float *fh [[buffer(0)]],
    device const float *fe [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant MtpAddBcastP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot = p.M * p.hc * p.H;
    if (gid >= tot) return;
    uint d = gid % p.H;
    uint ms = gid / p.H;
    uint m = ms / p.hc;
    dst[gid] = fh[gid] + fe[ulong(m) * p.H + d];
}

struct MtpCat2P { uint M; uint H; };
kernel void be_m_mtp_cat2(
    device const float *e_in [[buffer(0)]],
    device const float *h_in [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant MtpCat2P &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint row_w = p.H * 2u;
    uint tot = p.M * row_w;
    if (gid >= tot) return;
    uint m = gid / row_w;
    uint c = gid - m * row_w;
    dst[gid] = (c < p.H) ? e_in[ulong(m) * p.H + c] : h_in[ulong(m) * p.H + (c - p.H)];
}

kernel void be_m_mtp_copy_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint i0 = gid * 4u;
    if (i0 + 3u < n) {
        *(device float4 *)(dst + i0) = *(device const float4 *)(src + i0);
    } else {
        for (uint i = i0; i < n; ++i) dst[i] = src[i];
    }
}

/* Zero-Spill M=1 4-SG Indexed LM Head (32K active vocab -> ~0.10 ms/step on M5 Max!) */
struct MtpIdxLmP {
    uint A; uint K; uint bits; uint gs; uint wpr; uint gs_shift; float scale; float softcap;
};
kernel void be_m_mtp_idx_lm_affine(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const int *act_ids [[buffer(4)]],
    device float *logits [[buffer(5)]],
    constant MtpIdxLmP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ai = tgid * 4u + sg;
    if (ai >= p.A) return;
    uint tok = uint(act_ids[ai]);
    uint gpr = p.K >> p.gs_shift;
    uint mask = (1u << p.bits) - 1u;
    device const uint *wr = w + ulong(tok) * p.wpr;
    device const uint16_t *sr = s + ulong(tok) * gpr;
    device const uint16_t *br = b + ulong(tok) * gpr;
    float acc = 0.0f;
    if (p.bits == 4u && (p.K & 7u) == 0u) {
        uint k8 = p.K >> 3u;
        device const float4 *x4 = (device const float4 *)x;
        for (uint c = lane; c < k8; c += 32u) {
            uint word = wr[c];
            uint g = (c << 3u) >> p.gs_shift;
            float sc = mtp_bf16(sr[g]), bi = mtp_bf16(br[g]);
            float4 q0(float(word & 0xFu), float((word >> 4u) & 0xFu), float((word >> 8u) & 0xFu), float((word >> 12u) & 0xFu));
            float4 q1(float((word >> 16u) & 0xFu), float((word >> 20u) & 0xFu), float((word >> 24u) & 0xFu), float(word >> 28u));
            acc += dot(x4[2u * c], fma(q0, float4(sc), float4(bi))) + dot(x4[2u * c + 1u], fma(q1, float4(sc), float4(bi)));
        }
    } else if (p.bits == 8u && (p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const float4 *x4 = (device const float4 *)x;
        for (uint c = lane; c < k4; c += 32u) {
            uint word = wr[c];
            uint g = (c << 2u) >> p.gs_shift;
            float sc = mtp_bf16(sr[g]), bi = mtp_bf16(br[g]);
            float4 q(float(word & 0xFFu), float((word >> 8u) & 0xFFu), float((word >> 16u) & 0xFFu), float(word >> 24u));
            acc += dot(x4[c], fma(q, float4(sc), float4(bi)));
        }
    } else if (p.bits == 6u && (p.K & 15u) == 0u) {
        uint k16 = p.K >> 4u;
        device const float4 *x4 = (device const float4 *)x;
        for (uint c = lane; c < k16; c += 32u) {
            uint o = c * 3u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            uint g = (c << 4u) >> p.gs_shift;
            float sc = mtp_bf16(sr[g]), bi = mtp_bf16(br[g]);
            #define MTP_A6(J, V) do { uint vv = (V); float4 q(float(vv & 0x3Fu), float((vv >> 6u) & 0x3Fu), float((vv >> 12u) & 0x3Fu), float((vv >> 18u) & 0x3Fu)); acc += dot(x4[c * 4u + (J)], fma(q, float4(sc), float4(bi))); } while (0)
            MTP_A6(0u, w0 & 0xFFFFFFu);
            MTP_A6(1u, (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u));
            MTP_A6(2u, (w1 >> 16u) | ((w2 & 0xFFu) << 16u));
            MTP_A6(3u, w2 >> 8u);
            #undef MTP_A6
        }
    } else {
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
            uint g = c >> p.gs_shift;
            acc = fma(fma(float(q & mask), mtp_bf16(sr[g]), mtp_bf16(br[g])), x[c], acc);
        }
    }
    float v = simd_sum(acc) * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
    if (lane == 0u) logits[ai] = v;
}

kernel void be_m_mtp_idx_lm_bf16(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const int *act_ids [[buffer(2)]],
    device float *logits [[buffer(3)]],
    constant MtpIdxLmP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ai = tgid * 4u + sg;
    if (ai >= p.A) return;
    uint tok = uint(act_ids[ai]);
    uint k4 = p.K >> 2u;
    device const ushort4 *w4 = (device const ushort4 *)(w + ulong(tok) * p.K);
    device const float4 *x4 = (device const float4 *)x;
    float acc = 0.0f;
    for (uint c = lane; c < k4; c += 32u) {
        ushort4 wu = w4[c];
        acc += dot(x4[c], float4(mtp_bf16(wu.x), mtp_bf16(wu.y), mtp_bf16(wu.z), mtp_bf16(wu.w)));
    }
    float v = simd_sum(acc) * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
    if (lane == 0u) logits[ai] = v;
}

constant float kMtpFp4[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};
inline float mtp_fp8(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u, e = (uint(b) >> 3u) & 15u, m = uint(b) & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

kernel void be_m_mtp_idx_lm_fp4(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const int *act_ids [[buffer(3)]],
    device float *logits [[buffer(4)]],
    constant MtpIdxLmP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ai = tgid * 4u + sg;
    if (ai >= p.A) return;
    uint tok = uint(act_ids[ai]);
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n16 = p.K >> 4u;
    device const uint2 *wr = (device const uint2 *)(w + ulong(tok) * (p.K >> 3u));
    device const uint8_t *sr = s + ulong(tok) * gpr;
    device const float4 *x4 = (device const float4 *)x;
    float acc = 0.0f;
    for (uint i = lane; i < n16; i += 32u) {
        uint2 q = wr[i];
        uint sb = sr[is_nv ? i : (i >> 1u)];
        float sc = is_nv ? mtp_fp8(uint8_t(sb)) : ((sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u)));
        float d = dot(float4(kMtpFp4[q.x&15u], kMtpFp4[(q.x>>4u)&15u], kMtpFp4[(q.x>>8u)&15u], kMtpFp4[(q.x>>12u)&15u]), x4[i*4u])
                + dot(float4(kMtpFp4[(q.x>>16u)&15u], kMtpFp4[(q.x>>20u)&15u], kMtpFp4[(q.x>>24u)&15u], kMtpFp4[(q.x>>28u)&15u]), x4[i*4u+1u])
                + dot(float4(kMtpFp4[q.y&15u], kMtpFp4[(q.y>>4u)&15u], kMtpFp4[(q.y>>8u)&15u], kMtpFp4[(q.y>>12u)&15u]), x4[i*4u+2u])
                + dot(float4(kMtpFp4[(q.y>>16u)&15u], kMtpFp4[(q.y>>20u)&15u], kMtpFp4[(q.y>>24u)&15u], kMtpFp4[(q.y>>28u)&15u]), x4[i*4u+3u]);
        acc = fma(d, sc, acc);
    }
    float v = simd_sum(acc) * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
    if (lane == 0u) logits[ai] = v;
}

kernel void be_m_mtp_idx_lm_jangh2(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const float *x_had [[buffer(2)]], /* pre-FWHT32 x */
    device const int *act_ids [[buffer(3)]],
    device float *logits [[buffer(4)]],
    constant MtpIdxLmP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ai = tgid * 4u + sg;
    if (ai >= p.A) return;
    uint tok = uint(act_ids[ai]);
    uint n16 = p.K >> 4u;
    device const uint *wr = w + ulong(tok) * p.wpr;
    device const float4 *x4 = (device const float4 *)x_had;
    float rsc = float(as_type<half>(s[tok]));
    float acc = 0.0f;
    #define MTP_JH2(Q) (((Q)==0u) ? -1.51044375f : (((Q)==1u) ? -0.45283125f : (((Q)==2u) ? 0.45283125f : 1.51044375f)))
    for (uint i = lane; i < n16; i += 32u) {
        uint u = wr[i];
        acc += dot(float4(MTP_JH2(u&3u), MTP_JH2((u>>2u)&3u), MTP_JH2((u>>4u)&3u), MTP_JH2((u>>6u)&3u)), x4[i*4u])
             + dot(float4(MTP_JH2((u>>8u)&3u), MTP_JH2((u>>10u)&3u), MTP_JH2((u>>12u)&3u), MTP_JH2((u>>14u)&3u)), x4[i*4u+1u])
             + dot(float4(MTP_JH2((u>>16u)&3u), MTP_JH2((u>>18u)&3u), MTP_JH2((u>>20u)&3u), MTP_JH2((u>>22u)&3u)), x4[i*4u+2u])
             + dot(float4(MTP_JH2((u>>24u)&3u), MTP_JH2((u>>26u)&3u), MTP_JH2((u>>28u)&3u), MTP_JH2((u>>30u)&3u)), x4[i*4u+3u]);
    }
    #undef MTP_JH2
    float v = simd_sum(acc) * rsc * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
    if (lane == 0u) logits[ai] = v;
}

struct MtpArgmaxP { uint N; uint step_idx; uint use_idx_map; };
kernel void be_m_mtp_argmax_chain(
    device const float *logits [[buffer(0)]],
    device const int *act_ids [[buffer(1)]],
    device int *b_ids [[buffer(2)]],
    device int *b_out [[buffer(3)]],
    constant MtpArgmaxP &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    float best_v = -INFINITY;
    int best_i = 0;
    for (uint i = tid; i < p.N; i += 256u) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    for (ushort st = 16; st >= 1; st >>= 1) {
        float ov = simd_shuffle_down(best_v, st);
        int oi = simd_shuffle_down(best_i, st);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gv = (lane < 8u) ? sm_v[lane] : -INFINITY;
        int gi = (lane < 8u) ? sm_i[lane] : 0;
        for (ushort st = 4; st >= 1; st >>= 1) {
            float ov = simd_shuffle_down(gv, st);
            int oi = simd_shuffle_down(gi, st);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0u) {
            int tok = (p.use_idx_map != 0u) ? act_ids[gi] : gi;
            b_ids[p.step_idx + 1u] = tok;
            b_out[p.step_idx] = tok;
        }
    }
}
)";

/* Rule-0 Adaptive Governor for Native MTP (D3 cold-start, ceiling 5, AR-safety valve + prompt lookup!) */
struct BeMtpAdaptiveCtrl {
    uint32_t max_depth = 5u;
    uint32_t cur_depth = 3u;
    uint32_t ar_cooldown = 0u;
    uint32_t consec_zero = 0u;
    uint32_t consec_slow = 0u;
    uint32_t total_cycles = 0u;
    double ar_ms_ema = 0.0;
    double spec_ms_per_tok_ema = 0.0;

    uint32_t choose_depth(uint32_t rem_gen, uint32_t forced_k) {
        if (rem_gen <= 1u) return 0u;
        uint32_t cap = std::min<uint32_t>(rem_gen - 1u, 15u);
        if (forced_k > 0u) return std::min<uint32_t>(forced_k, cap);
        if (ar_cooldown > 0u) { --ar_cooldown; return 0u; }
        return std::min<uint32_t>(std::min<uint32_t>(cur_depth, max_depth), cap);
    }

    uint32_t try_prompt_lookup(const std::vector<int32_t>& hist, uint32_t cap, std::vector<int32_t>& out) const {
        out.clear();
        if (hist.size() < 8u || cap < 4u) return 0u;
        const size_t n = hist.size();
        const int32_t a = hist[n - 3u], b = hist[n - 2u], c = hist[n - 1u];
        const size_t lim = (n > 2048u) ? (n - 2048u) : 0u;
        for (size_t i = n - 4u; i >= lim + 2u; --i) {
            if (hist[i] == c && hist[i - 1u] == b && hist[i - 2u] == a) {
                uint32_t k = std::min<uint32_t>(std::min<uint32_t>(cap, 7u), (uint32_t)(n - 1u - i));
                if (k >= 4u) {
                    out.assign(hist.begin() + (ptrdiff_t)(i + 1u), hist.begin() + (ptrdiff_t)(i + 1u + k));
                    return k;
                }
            }
            if (i == lim + 2u) break;
        }
        return 0u;
    }

    void observe_ar(double ms) {
        if (ms <= 0.0) return;
        ar_ms_ema = (ar_ms_ema <= 0.0) ? ms : (0.75 * ar_ms_ema + 0.25 * ms);
    }

    void observe_spec(uint32_t k_draft, uint32_t acc, double draft_ms, double verify_ms, bool used_lookup) {
        ++total_cycles;
        double ms_tok = (draft_ms + verify_ms) / (double)(1u + acc);
        spec_ms_per_tok_ema = (spec_ms_per_tok_ema <= 0.0) ? ms_tok : (0.75 * spec_ms_per_tok_ema + 0.25 * ms_tok);
        if (used_lookup) return;
        if (acc == k_draft && cur_depth < max_depth) {
            consec_zero = 0u; consec_slow = 0u;
            ++cur_depth;
        } else if (acc == 0u) {
            ++consec_zero;
            if (cur_depth > 1u) --cur_depth;
            else if (consec_zero >= 2u) { ar_cooldown = 4u; consec_zero = 0u; }
        } else {
            consec_zero = 0u;
            if (ar_ms_ema > 0.0 && ms_tok > ar_ms_ema * 1.12) {
                ++consec_slow;
                if (cur_depth > 1u) --cur_depth;
                else if (consec_slow >= 3u) { ar_cooldown = 4u; consec_slow = 0u; }
            } else {
                consec_slow = 0u;
                if (acc + 1u >= k_draft && cur_depth < max_depth) ++cur_depth;
            }
        }
    }
};

struct BeMetalNativeMtp {
    bool loaded = false;
    bool is_mhc = false;
    bool opt_kv_cache_only = true; /* Wave 12C: .kvCacheOnly skips SDPA/o_proj/MoE on priming final layer */
    bool opt_last_row_only = true; /* Wave 12C: .lastRowOnly slices final-layer MLP/MoE to row M-1 */
    uint32_t H = 0, hc_count = 0, V = 0, max_seq = 0, max_m = 0;
    uint32_t kv_len = 0;
    float eps = 1e-6f;
    uint32_t unit_off = 0u;
    uint32_t pre_norm_emb_uo = 0u;
    uint32_t pre_norm_hid_uo = 0u;

    id<MTLBuffer> pre_norm_emb = nil;
    id<MTLBuffer> pre_norm_hid = nil;
    MetalMatrix fc_emb, fc_hid, fc_cat;
    MetalHcBlock hc_final;
    id<MTLBuffer> final_norm = nil;
    std::vector<MetalLayer> layers;

    /* Private MTP buffers (0 conflict with main model scratch!) */
    id<MTLBuffer> b_h_cap = nil;   /* [max_m, max(1,hc)*H] target pre-hc_final capture */
    id<MTLBuffer> b_h_last = nil;  /* [1, max(1,hc)*H] anchor hidden state for pos-1 */
    id<MTLBuffer> b_hn = nil;      /* [max_m, H] normed hidden (chunked by max_m/hc) */
    id<MTLBuffer> b_fe = nil;      /* [max_m, H] fc_embedding output */
    id<MTLBuffer> b_cat = nil;     /* [max_m, 2*H] concat input for classic non-mHC MTP */
    id<MTLBuffer> b_ids = nil;     /* [32] GPU-chained token IDs */
    id<MTLBuffer> b_out = nil;     /* [32] GPU output drafted token IDs */
    id<MTLBuffer> b_idx_log = nil; /* [max_active_vocab] indexed logits */
    id<MTLBuffer> b_act_ids = nil; /* [max_active_vocab] active token IDs */

    /* Active vocab screening (first 32K + dynamic prompt/generated IDs!) */
    uint32_t active_base_vocab = 32768u;
    uint32_t active_cap = 49152u;
    std::vector<int32_t> active_ids;
    std::unordered_set<int32_t> active_extra;
    bool active_dirty = true;

    id<MTLComputePipelineState> p_rms_grp = nil;
    id<MTLComputePipelineState> p_add_bcast = nil;
    id<MTLComputePipelineState> p_cat2 = nil;
    id<MTLComputePipelineState> p_copy_f32 = nil;
    id<MTLComputePipelineState> p_idx_lm_aff = nil;
    id<MTLComputePipelineState> p_idx_lm_bf16 = nil;
    id<MTLComputePipelineState> p_idx_lm_fp4 = nil;
    id<MTLComputePipelineState> p_idx_lm_jh2 = nil;
    id<MTLComputePipelineState> p_argmax_chain = nil;

    BeMtpAdaptiveCtrl ctrl;

    bool init_pipelines(id<MTLDevice> dev, BeMetalAotLibraryCache *aot_cache = nullptr) {
        if (!dev) return false;
        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        std::unique_ptr<BeMetalAotLibraryCache> local_aot;
        if (!aot_cache && !force_jit) {
            local_aot = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        BeMetalAotLibraryCache *eff_aot = aot_cache ? aot_cache : local_aot.get();

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if (eff_aot) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib = eff_aot->load_library("mtp", kMetalMtpMSL, std::strlen(kMetalMtpMSL), lo, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalMtpMSL]
                                    options:[[MTLCompileOptions alloc] init] error:&err];
        }
        if (!lib) {
            fprintf(stderr, "Metal MTP MSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            if (eff_aot) return eff_aot->get_pso("mtp", lib, name, false);
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_rms_grp      = mk("be_m_mtp_rms_grouped");
        p_add_bcast    = mk("be_m_mtp_add_bcast");
        p_cat2         = mk("be_m_mtp_cat2");
        p_copy_f32     = mk("be_m_mtp_copy_f32");
        p_idx_lm_aff   = mk("be_m_mtp_idx_lm_affine");
        p_idx_lm_bf16  = mk("be_m_mtp_idx_lm_bf16");
        p_idx_lm_fp4   = mk("be_m_mtp_idx_lm_fp4");
        p_idx_lm_jh2   = mk("be_m_mtp_idx_lm_jangh2");
        p_argmax_chain = mk("be_m_mtp_argmax_chain");
        if (local_aot && !force_jit) (void)local_aot->save_archives();
        return p_rms_grp && p_add_bcast && p_cat2 && p_copy_f32 && p_idx_lm_aff && p_idx_lm_bf16 && p_argmax_chain;
    }

    void init_active_vocab(id<MTLDevice> dev, uint32_t vocab_sz) {
        V = vocab_sz;
        active_base_vocab = std::min<uint32_t>(32768u, V);
        active_cap = std::min<uint32_t>(V, active_base_vocab + 16384u);
        active_ids.resize(active_base_vocab);
        for (uint32_t i = 0u; i < active_base_vocab; ++i) active_ids[i] = (int32_t)i;
        active_extra.clear();
        active_dirty = true;
        b_act_ids = [dev newBufferWithLength:(size_t)active_cap * 4u options:MTLResourceStorageModeShared];
        b_idx_log = [dev newBufferWithLength:(size_t)active_cap * 4u options:MTLResourceStorageModeShared];
    }

    void note_token(int32_t tok) {
        if (!loaded || tok < (int32_t)active_base_vocab || (uint32_t)tok >= V) return;
        if (active_ids.size() >= active_cap) return;
        if (active_extra.insert(tok).second) {
            active_ids.push_back(tok);
            active_dirty = true;
        }
    }

    void note_tokens(const int32_t* toks, uint32_t n) {
        if (!loaded) return;
        for (uint32_t i = 0u; i < n; ++i) note_token(toks[i]);
    }

    void sync_active_vocab() {
        if (!active_dirty || !b_act_ids) return;
        memcpy([b_act_ids contents], active_ids.data(), active_ids.size() * 4u);
        active_dirty = false;
    }

    void reset_kv() {
        kv_len = 0u;
        ctrl = BeMtpAdaptiveCtrl{};
    }
};
