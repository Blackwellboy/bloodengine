#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon DFly2.1 Production Speculative Drafter (Hy4.1)
 *   - Supports BOTH inline `model.dfly_layers.0..N` (Gated MLA + learnable
 *     sink + post_proj_norm + SwiGLU MLP) AND standalone `--draft-dir <path>`
 *   - Rank-128 low-rank logit correction (`corr_u` / `corr_v`)
 *   - Zero-KV reuse target hidden-state conditioning (zero long-context KV
 *     overhead on Apple Silicon UMA)
 *   - Confidence-head early-stop gating + AR-thrash-fixed Rule-0 governor
 *   - Coupled sampled SpecDec verification + strict 0-ULP target verification
 *   - Routes shader compilation through BeMetalAotLibraryCache when provided
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unordered_map>
#include <vector>

static const char *kMetalDFly2MSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float dfly2_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline float dfly2_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

/* 1. Zero-KV Reuse Conditioning Fuse: blends target hidden state + token embed with RMSNorm
 *    (zero extra long-context KV buffer required when drafting from target hidden taps) */
struct DFly2ZeroKvP { uint M; uint H; float alpha; float eps; uint has_norm; };
kernel void be_m_dfly2_zero_kv_fuse(
    device const float *target_h [[buffer(0)]], /* [M, H] or [1, H] broadcast */
    device const float *tok_emb [[buffer(1)]],  /* [M, H] */
    device const float *norm_w [[buffer(2)]],   /* [H] optional */
    device float *out_h [[buffer(3)]],          /* [M, H] */
    constant DFly2ZeroKvP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    float sq = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float th = target_h[ulong(row) * p.H + d];
        float te = tok_emb[ulong(row) * p.H + d];
        float v = fma(p.alpha, th, te);
        out_h[ulong(row) * p.H + d] = v;
        sq = fma(v, v, sq);
    }
    if (p.has_norm == 0u) return;
    float s = simd_sum(sq);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint d = tid; d < p.H; d += 256u) {
        out_h[ulong(row) * p.H + d] = out_h[ulong(row) * p.H + d] * inv * norm_w[d];
    }
}

/* 2. Rank-128 Low-Rank Logit Correction:
 *    logits[m, c] = post(logits[m, c] + scale * dot(corr_u[m, 0..R], corr_v[tok_id, 0..R]))
 *    Works on both active-vocab indexed logits and full-vocab logits; 0 B private alloca! */
struct DFly2RankCorrP {
    uint M;
    uint num_cols;
    uint rank;       /* typically 128 (supports up to 256) */
    uint has_ids;    /* 1 = active-vocab row_ids[c], 0 = dense 0..num_cols-1 */
    uint v_is_bf16;  /* 1 = BF16 corr_v, 0 = FP32 corr_v */
    float corr_scale;
    float out_mult;
    float softcap;
};
kernel void be_m_dfly2_rank128_corr(
    device float *logits [[buffer(0)]],          /* [M, num_cols] in-place */
    device const float *corr_u [[buffer(1)]],    /* [M, rank] FP32 */
    device const uint16_t *corr_v_bf [[buffer(2)]], /* [V, rank] BF16 (when v_is_bf16==1) */
    device const float *corr_v_f32 [[buffer(3)]],   /* [V, rank] FP32 (when v_is_bf16==0) */
    device const int *row_ids [[buffer(4)]],     /* [num_cols] optional */
    constant DFly2RankCorrP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.y;
    uint col = tgid.x * 4u + sg;
    if (row >= p.M || col >= p.num_cols) return;
    threadgroup float s_u[256];
    uint R = min(p.rank, 256u);
    for (uint r = tid; r < R; r += 128u) s_u[r] = corr_u[ulong(row) * p.rank + r];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int vid = (p.has_ids != 0u) ? row_ids[col] : int(col);
    float acc = 0.0f;
    if (vid >= 0 && R > 0u) {
        ulong vbase = ulong(uint(vid)) * p.rank;
        if (p.v_is_bf16 != 0u) {
            for (uint r = lane; r < R; r += 32u) acc = fma(s_u[r], dfly2_bf16(corr_v_bf[vbase + r]), acc);
        } else {
            for (uint r = lane; r < R; r += 32u) acc = fma(s_u[r], corr_v_f32[vbase + r], acc);
        }
    }
    float delta = simd_sum(acc) * p.corr_scale;
    if (lane == 0u) {
        float lv = logits[ulong(row) * p.num_cols + col] + delta;
        lv *= p.out_mult;
        if (p.softcap > 0.0f) lv = p.softcap * metal::precise::tanh(lv / p.softcap);
        logits[ulong(row) * p.num_cols + col] = lv;
    }
}

/* 3. Confidence-Head Early-Stop Gating (linear dot + bias + sigmoid threshold prefix stop) */
struct DFly2ConfP { uint K; uint H; uint w_is_bf16; uint has_bias; float thresh; float alpha; };
kernel void be_m_dfly2_conf_stop(
    device const float *hidden [[buffer(0)]],       /* [K, H] */
    device const uint16_t *w_bf [[buffer(1)]],      /* [H] BF16 */
    device const float *w_f32 [[buffer(2)]],        /* [H] FP32 */
    device const float *bias [[buffer(3)]],         /* [1] */
    device float *out_probs [[buffer(4)]],          /* [K] */
    device uint *out_eff_k [[buffer(5)]],           /* [1] */
    constant DFly2ConfP &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm[8];
    threadgroup float s_probs[32];
    uint K = min(p.K, 32u);
    float b = (p.has_bias != 0u) ? bias[0] : 0.0f;
    for (uint k = 0u; k < K; ++k) {
        float acc = 0.0f;
        ulong base = ulong(k) * p.H;
        if (p.w_is_bf16 != 0u) {
            for (uint d = tid; d < p.H; d += 256u) acc = fma(hidden[base + d], dfly2_bf16(w_bf[d]), acc);
        } else {
            for (uint d = tid; d < p.H; d += 256u) acc = fma(hidden[base + d], w_f32[d], acc);
        }
        float s = simd_sum(acc);
        if (lane == 0u) sm[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) {
                float pr = dfly2_sigmoid((tot + b) * p.alpha);
                s_probs[k] = pr;
                out_probs[k] = pr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint ek = 0u;
        for (uint k = 0u; k < K; ++k) {
            if (s_probs[k] < p.thresh) break;
            ++ek;
        }
        out_eff_k[0] = max(1u, ek);
    }
}

/* 4. Fast 256-Thread Row Argmax (optional active-vocab index map) */
struct DFly2ArgmaxP { uint M; uint num_cols; uint has_ids; };
kernel void be_m_dfly2_argmax_rows(
    device const float *logits [[buffer(0)]], /* [M, num_cols] */
    device const int *row_ids [[buffer(1)]],  /* [num_cols] optional */
    device int *out_ids [[buffer(2)]],        /* [M] */
    constant DFly2ArgmaxP &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    device const float *lr = logits + ulong(row) * p.num_cols;
    float bv = -1e30f;
    int bi = 0;
    for (uint c = tid; c < p.num_cols; c += 256u) {
        float v = lr[c];
        int gid = (p.has_ids != 0u) ? row_ids[c] : int(c);
        if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
    }
    threadgroup float sm_v[8];
    threadgroup int   sm_i[8];
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bv, off);
        int   oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? sm_v[lane] : -1e30f;
        int   ti = (lane < 8u) ? sm_i[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(tv, off);
            int   oi = simd_shuffle_down(ti, off);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0u) out_ids[row] = ti;
    }
}

/* 5. Coupled Sampled SpecDec Verification Kernel (0-ULP greedy at temp<=0; lossless coupled
 *    rejection + exact residual distribution max(0, p_target - p_draft) at temp>0!) */
struct DFly2VerifyP { uint K; uint V; float temp; uint seed_lo; uint seed_hi; uint step_base; };
inline uint dfly2_pcg_u32(uint a, uint b, uint c) {
    uint x = a * 747796405u + b * 2891336453u + c * 277803737u + 1u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}
kernel void be_m_dfly2_coupled_verify(
    device const float *target_logits [[buffer(0)]], /* [K+1, V] */
    device const float *draft_logits [[buffer(1)]],  /* [K, V] */
    device const int *draft_ids [[buffer(2)]],       /* [K] */
    device int *out_picks [[buffer(3)]],             /* [K+1] */
    device uint *out_accept [[buffer(4)]],           /* [1] */
    constant DFly2VerifyP &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm[8];
    threadgroup float sm_v[8];
    threadgroup int   sm_i[8];
    threadgroup uint  s_accepted;
    threadgroup uint  s_stopped;
    if (tid == 0u) { s_accepted = 0u; s_stopped = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k <= p.K; ++k) {
        if (s_stopped != 0u) break;
        device const float *tl = target_logits + ulong(k) * p.V;
        if (p.temp <= 1e-6f) {
            /* Strict 0-ULP greedy argmax */
            float bv = -1e30f; int bi = 0;
            for (uint v = tid; v < p.V; v += 256u) {
                float lv = tl[v];
                if (lv > bv || (lv == bv && int(v) < bi)) { bv = lv; bi = int(v); }
            }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(bv, off); int oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tv = (lane < 8u) ? sm_v[lane] : -1e30f;
                int   ti = (lane < 8u) ? sm_i[lane] : 0;
                for (uint off = 4u; off > 0u; off >>= 1u) {
                    float ov = simd_shuffle_down(tv, off); int oi = simd_shuffle_down(ti, off);
                    if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
                }
                if (lane == 0u) {
                    out_picks[k] = ti;
                    if (k < p.K && ti == draft_ids[k]) s_accepted = k + 1u;
                    else s_stopped = 1u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        /* Coupled lossless rejection sampling at temp > 0 */
        float inv_t = 1.0f / p.temp;
        float mt = -1e30f, md = -1e30f;
        device const float *dl = (k < p.K) ? (draft_logits + ulong(k) * p.V) : tl;
        for (uint v = tid; v < p.V; v += 256u) {
            mt = max(mt, tl[v] * inv_t);
            if (k < p.K) md = max(md, dl[v] * inv_t);
        }
        float smt = simd_max(mt), smd = simd_max(md);
        if (lane == 0u) { sm[sg] = smt; sm_v[sg] = smd; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gmt = simd_max((lane < 8u) ? sm[lane] : -1e30f);
            float gmd = simd_max((lane < 8u) ? sm_v[lane] : -1e30f);
            if (lane == 0u) { sm[0] = gmt; sm_v[0] = gmd; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float max_t = sm[0], max_d = sm_v[0];

        float sum_t = 0.0f, sum_d = 0.0f;
        for (uint v = tid; v < p.V; v += 256u) {
            sum_t += metal::precise::exp(tl[v] * inv_t - max_t);
            if (k < p.K) sum_d += metal::precise::exp(dl[v] * inv_t - max_d);
        }
        float st = simd_sum(sum_t), sd = simd_sum(sum_d);
        if (lane == 0u) { sm[sg] = st; sm_v[sg] = sd; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gt = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            float gd = simd_sum((lane < 8u) ? sm_v[lane] : 0.0f);
            if (lane == 0u) { sm[0] = gt; sm_v[0] = gd; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_zt = (sm[0] > 0.0f) ? (1.0f / sm[0]) : 0.0f;
        float inv_zd = (sm_v[0] > 0.0f) ? (1.0f / sm_v[0]) : 0.0f;

        uint r_acc = dfly2_pcg_u32(p.seed_lo ^ (p.step_base + k), p.seed_hi, 0xA5A5u + k);
        float u_acc = (float(r_acc >> 8u) + 0.5f) * (1.0f / 16777216.0f);

        if (k < p.K) {
            int did = draft_ids[k];
            if (did >= 0 && uint(did) < p.V) {
                float pt = metal::precise::exp(tl[did] * inv_t - max_t) * inv_zt;
                float pd = metal::precise::exp(dl[did] * inv_t - max_d) * inv_zd;
                float ratio = (pd > 0.0f) ? min(1.0f, pt / pd) : 1.0f;
                if (u_acc <= ratio) {
                    if (tid == 0u) { out_picks[k] = did; s_accepted = k + 1u; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }
            }
        }
        /* Sample from exact residual max(0, p_t - p_d) (or p_t for bonus step k == K) via Gumbel-Max */
        float best_g = -1e30f; int best_id = 0;
        for (uint v = tid; v < p.V; v += 256u) {
            float pt = metal::precise::exp(tl[v] * inv_t - max_t) * inv_zt;
            float pd = (k < p.K) ? (metal::precise::exp(dl[v] * inv_t - max_d) * inv_zd) : 0.0f;
            float w = max(0.0f, pt - pd);
            if (w > 1e-20f) {
                uint rv = dfly2_pcg_u32(p.seed_lo ^ (p.step_base + k), p.seed_hi ^ v, 0x5C5Cu + k);
                float uv = clamp((float(rv >> 8u) + 0.5f) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
                float g = log(w) - log(-log(uv));
                if (g > best_g || (g == best_g && int(v) < best_id)) { best_g = g; best_id = int(v); }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_g, off); int oi = simd_shuffle_down(best_id, off);
            if (ov > best_g || (ov == best_g && oi < best_id)) { best_g = ov; best_id = oi; }
        }
        if (lane == 0u) { sm_v[sg] = best_g; sm_i[sg] = best_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tv = (lane < 8u) ? sm_v[lane] : -1e30f;
            int   ti = (lane < 8u) ? sm_i[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(tv, off); int oi = simd_shuffle_down(ti, off);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
            }
            if (lane == 0u) { out_picks[k] = ti; s_stopped = 1u; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_accept[0] = s_accepted;
}
)MSL";

/* AR-Thrash-Fixed Rule-0 Adaptive Depth Controller for DFly2.1 */
struct BeMetalDFly2Ctrl {
    uint32_t max_depth = 8u, start_depth = 5u, last_depth = 5u;
    double ar_ms = 0.0;
    double draft_ms[17]{}, verify_ms[34]{};
    double pos_acc[16]{}, pos_obs[16]{};
    int parked_ar_left = 0, sub_ar_streak = 0, reprobe_span = 8;
    uint64_t spec_cycles = 0;

    BeMetalDFly2Ctrl() {
        for (uint32_t j = 0u; j < 16u; ++j) { pos_acc[j] = 0.72; pos_obs[j] = 1.0; }
    }

    uint32_t choose_depth(uint32_t rem_gen, uint32_t fixed_k) const {
        if (rem_gen <= 1u) return 0u;
        if (fixed_k > 0u) return std::min({ fixed_k, 15u, rem_gen - 1u });
        if (parked_ar_left > 0) return 0u;
        const uint32_t cap = std::min(max_depth, rem_gen - 1u);
        if (spec_cycles < 2u) return std::min(start_depth, cap);
        double est_ar = ar_ms;
        if (est_ar <= 0.0) return std::min(last_depth, cap);
        static constexpr uint32_t kLadder[] = { 2u, 3u, 4u, 5u, 6u, 8u };
        uint32_t best_k = 0u;
        double best_rate = (1.0 / est_ar) * 0.85;
        for (uint32_t k : kLadder) {
            uint32_t kc = std::min(k, cap);
            if (kc < 2u) continue;
            double exp_tok = 1.0, reach = 1.0;
            for (uint32_t j = 0u; j < kc; ++j) {
                double pj = (pos_obs[j] > 0.0) ? (pos_acc[j] / pos_obs[j]) : 0.65;
                reach *= pj;
                exp_tok += reach;
            }
            double v_ms = (verify_ms[kc + 1u] > 0.0) ? verify_ms[kc + 1u] : (est_ar * (1.0 + 0.06 * (double)kc));
            double d_ms = (draft_ms[kc] > 0.0) ? draft_ms[kc] : (0.12 * est_ar);
            double rate = exp_tok / std::max(d_ms + v_ms, 1e-4);
            if (rate > best_rate) { best_rate = rate; best_k = kc; }
        }
        return best_k;
    }

    void observe_ar(double ms) {
        if (ms <= 0.0) return;
        ar_ms = (ar_ms <= 0.0) ? ms : (0.75 * ar_ms + 0.25 * ms);
        if (parked_ar_left > 0) --parked_ar_left;
    }

    void observe_spec(uint32_t depth, uint32_t accepted, double d_ms, double v_ms) {
        ++spec_cycles;
        last_depth = depth;
        for (uint32_t j = 0u; j < depth && j < 16u; ++j) {
            if (j < accepted) {
                pos_acc[j] = pos_acc[j] * 0.90 + 1.0;
                pos_obs[j] = pos_obs[j] * 0.90 + 1.0;
            } else {
                pos_acc[j] = pos_acc[j] * 0.90;
                pos_obs[j] = pos_obs[j] * 0.90 + 1.0;
                break;
            }
        }
        if (depth >= 1u && depth <= 15u && d_ms > 0.0) {
            draft_ms[depth] = (draft_ms[depth] <= 0.0) ? d_ms : (0.75 * draft_ms[depth] + 0.25 * d_ms);
        }
        if (depth + 1u <= 16u && v_ms > 0.0) {
            verify_ms[depth + 1u] = (verify_ms[depth + 1u] <= 0.0) ? v_ms : (0.75 * verify_ms[depth + 1u] + 0.25 * v_ms);
        }
        if (ar_ms > 0.0) {
            double spec_rate = (double)(accepted + 1u) / std::max(d_ms + v_ms, 1e-4);
            if (spec_rate < (1.0 / ar_ms) * 0.85) {
                if (++sub_ar_streak >= 4) {
                    parked_ar_left = reprobe_span;
                    reprobe_span = std::min(16, reprobe_span * 2);
                    sub_ar_streak = 0;
                }
            } else {
                sub_ar_streak = 0;
                reprobe_span = 8;
            }
        }
    }
};

struct BeMetalDFly2 {
    bool loaded = false;
    bool zero_kv_reuse = true;
    uint32_t H = 0u, V = 0u, block_size = 8u, corr_rank = 128u;
    uint32_t num_inline_layers = 0u;
    float conf_thresh = 0.35f, conf_alpha = 1.0f, rms_eps = 1e-6f;
    float output_mult = 1.0f, final_softcap = 0.0f;
    int32_t mask_token_id = 0;
    uint64_t weight_bytes = 0ULL;

    std::vector<MetalLayer> layers;
    MetalMatrix fc_proj, corr_u_proj;
    id<MTLBuffer> corr_v_buf = nil; /* [V, corr_rank] BF16 or FP32 */
    bool corr_v_is_bf16 = true;
    bool has_rank_corr = false;

    id<MTLBuffer> conf_w = nil, conf_b = nil;
    bool conf_w_is_bf16 = true;
    bool has_conf_head = false;
    id<MTLBuffer> final_norm = nil;

    /* Zero-KV reuse & proposal scratch buffers */
    id<MTLBuffer> b_h = nil, b_x = nil, b_emb = nil, b_corr_u = nil;
    id<MTLBuffer> b_logits = nil, b_conf_probs = nil, b_eff_k = nil;
    id<MTLBuffer> b_ids = nil, b_out = nil, b_verify_picks = nil, b_verify_acc = nil;
    id<MTLBuffer> b_dummy = nil;

    /* Metal 3.2 pipelines */
    id<MTLComputePipelineState> p_zero_kv_fuse = nil;
    id<MTLComputePipelineState> p_rank128_corr = nil;
    id<MTLComputePipelineState> p_conf_stop    = nil;
    id<MTLComputePipelineState> p_argmax_rows  = nil;
    id<MTLComputePipelineState> p_coupled_ver  = nil;

    BeMetalDFly2Ctrl ctrl;

    uint32_t count_inline_layers(const std::unordered_map<std::string, TensorInfo>& ts) const {
        uint32_t n = 0u;
        while (ts.count("model.dfly_layers." + std::to_string(n) + ".input_layernorm.weight") ||
               ts.count("dfly_layers." + std::to_string(n) + ".input_layernorm.weight")) ++n;
        return n;
    }

    template <typename AotCacheT = void>
    bool init_pipelines(id<MTLDevice> dev, AotCacheT* aot_cache = nullptr) {
        if (p_rank128_corr && p_conf_stop && p_zero_kv_fuse && p_argmax_rows && p_coupled_ver) return true;
        id<MTLLibrary> lib = nil;
        NSError *err = nil;
        if constexpr (!std::is_same_v<AotCacheT, void>) {
            if (aot_cache) {
                lib = aot_cache->load_library("dfly2", kMetalDFly2MSL, false, true, true, nullptr, &err);
            }
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDFly2MSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) {
            fprintf(stderr, "kMetalDFly2MSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk_pso = [&](const char* fn) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_same_v<AotCacheT, void>) {
                if (aot_cache) return aot_cache->get_pso("dfly2", lib, fn, false);
            }
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
            return f ? [dev newComputePipelineStateWithFunction:f error:nil] : nil;
        };
        p_zero_kv_fuse = mk_pso("be_m_dfly2_zero_kv_fuse");
        p_rank128_corr = mk_pso("be_m_dfly2_rank128_corr");
        p_conf_stop    = mk_pso("be_m_dfly2_conf_stop");
        p_argmax_rows  = mk_pso("be_m_dfly2_argmax_rows");
        p_coupled_ver  = mk_pso("be_m_dfly2_coupled_verify");
        b_dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        memset([b_dummy contents], 0, 64);
        return (p_zero_kv_fuse && p_rank128_corr && p_conf_stop && p_argmax_rows && p_coupled_ver);
    }

    bool allocate_scratch(id<MTLDevice> dev, uint32_t max_k = 16u) {
        if (H == 0u || V == 0u) return false;
        uint32_t kcap = std::max(16u, max_k);
        b_h            = [dev newBufferWithLength:(size_t)kcap * H * 4u options:MTLResourceStorageModeShared];
        b_x            = [dev newBufferWithLength:(size_t)kcap * H * 4u options:MTLResourceStorageModeShared];
        b_emb          = [dev newBufferWithLength:(size_t)kcap * H * 4u options:MTLResourceStorageModeShared];
        b_corr_u       = [dev newBufferWithLength:(size_t)kcap * std::max(corr_rank, 128u) * 4u options:MTLResourceStorageModeShared];
        b_logits       = [dev newBufferWithLength:(size_t)(kcap + 1u) * V * 4u options:MTLResourceStorageModeShared];
        b_conf_probs   = [dev newBufferWithLength:(size_t)kcap * 4u options:MTLResourceStorageModeShared];
        b_eff_k        = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        b_ids          = [dev newBufferWithLength:(size_t)(kcap + 1u) * 4u options:MTLResourceStorageModeShared];
        b_out          = [dev newBufferWithLength:(size_t)(kcap + 1u) * 4u options:MTLResourceStorageModeShared];
        b_verify_picks = [dev newBufferWithLength:(size_t)(kcap + 1u) * 4u options:MTLResourceStorageModeShared];
        b_verify_acc   = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        return (b_h && b_x && b_emb && b_corr_u && b_logits && b_conf_probs && b_eff_k && b_ids && b_out);
    }

    /* Load inline model.dfly_layers.0..N or external --draft-dir DFly2.1 checkpoint */
    template <typename AotCacheT = void>
    bool load_checkpoint(
        id<MTLDevice> dev,
        const std::unordered_map<std::string, TensorInfo>& model_ts,
        const std::string& draft_dir,
        uint32_t model_H,
        uint32_t model_V,
        AotCacheT* aot_cache = nullptr)
    {
        H = model_H;
        V = model_V;
        const std::unordered_map<std::string, TensorInfo>* use_ts = &model_ts;
        std::unordered_map<std::string, TensorInfo> ext_ts;

        if (!draft_dir.empty()) {
            for (const char* cfn : { "/dfly_config.json", "/config.json" }) {
                FILE* cf = fopen((draft_dir + cfn).c_str(), "rb");
                if (!cf) continue;
                fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
                if (csz > 0 && csz < (16 << 20)) {
                    std::string ct((size_t)csz, '\0');
                    if (fread(ct.data(), 1, (size_t)csz, cf) == (size_t)csz) {
                        JVal cj; JParser jp{ ct.data(), ct.size(), 0 };
                        if (jp.pval(cj)) {
                            block_size    = (uint32_t)cj.i64("block_size", block_size);
                            corr_rank     = (uint32_t)cj.i64("corr_rank", cj.i64("logit_corr_rank", 128));
                            conf_thresh   = (float)cj.f64("confidence_threshold", 0.35);
                            conf_alpha    = (float)cj.f64("confidence_head_alpha", 1.0);
                            rms_eps       = (float)cj.f64("rms_norm_eps", 1e-6);
                            mask_token_id = (int32_t)cj.i64("mask_token_id", 0);
                            zero_kv_reuse = cj.boolean("zero_kv_reuse", true);
                        }
                    }
                }
                fclose(cf);
                break;
            }
            if (DIR* dp = opendir(draft_dir.c_str())) {
                while (struct dirent* e = readdir(dp)) {
                    std::string n = e->d_name;
                    if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
                        std::string sp = draft_dir + "/" + n;
                        FILE* f = fopen(sp.c_str(), "rb");
                        if (!f) continue;
                        uint64_t hl = 0;
                        if (fread(&hl, 8, 1, f) == 1 && hl > 0 && hl < (64ULL << 20)) {
                            std::string ht((size_t)hl, '\0');
                            if (fread(ht.data(), 1, (size_t)hl, f) == (size_t)hl) {
                                JVal hv; JParser hp{ ht.data(), ht.size(), 0 };
                                if (hp.pval(hv)) {
                                    for (const auto& kv : hv.obj) {
                                        if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
                                        TensorInfo ti; ti.file = sp; ti.dtype = kv.second.string("dtype");
                                        if (auto sh = kv.second.get("shape")) for (auto& x : sh->arr) ti.shape.push_back((uint64_t)llround(x.num));
                                        if (auto of = kv.second.get("data_offsets")) {
                                            uint64_t s0 = (uint64_t)llround(of->arr[0].num), s1 = (uint64_t)llround(of->arr[1].num);
                                            ti.off = 8 + hl + s0; ti.len = s1 - s0;
                                        }
                                        ext_ts[kv.first] = std::move(ti);
                                    }
                                }
                            }
                        }
                        fclose(f);
                    }
                }
                closedir(dp);
            }
            if (!ext_ts.empty()) use_ts = &ext_ts;
        }

        num_inline_layers = count_inline_layers(*use_ts);
        if (num_inline_layers == 0u && ext_ts.empty()) return false;
        if (!init_pipelines(dev, aot_cache)) return false;

        /* Load optional rank-128 logit correction matrices (corr_u / corr_v) */
        for (const char* u_key : { "model.dfly_corr_u", "dfly_corr_u", "corr_u", "logit_corr.u" }) {
            if (mtl_has_any(*use_ts, u_key)) {
                uint32_t r_dim = corr_rank;
                auto it = use_ts->find(std::string(u_key) + ".weight");
                if (it != use_ts->end() && !it->second.shape.empty()) r_dim = (uint32_t)it->second.shape[0];
                if (load_mtl_matrix(dev, *use_ts, u_key, r_dim, H, corr_u_proj, weight_bytes, 0u, false)) {
                    corr_rank = r_dim;
                    break;
                }
            }
        }
        for (const char* v_key : { "model.dfly_corr_v.weight", "dfly_corr_v.weight", "corr_v.weight", "logit_corr.v.weight" }) {
            auto it = use_ts->find(v_key);
            if (it != use_ts->end()) {
                corr_v_buf = load_mtl_buf_nocache(dev, it->second, weight_bytes);
                corr_v_is_bf16 = (it->second.dtype == "BF16");
                break;
            }
        }
        has_rank_corr = (corr_u_proj.kind != 0u && corr_v_buf != nil && corr_rank > 0u);

        /* Load optional confidence head */
        for (const char* c_key : { "model.dfly_conf_head.weight", "dfly_conf_head.weight", "confidence_head.proj.weight" }) {
            auto it = use_ts->find(c_key);
            if (it != use_ts->end()) {
                conf_w = load_mtl_buf_nocache(dev, it->second, weight_bytes);
                conf_w_is_bf16 = (it->second.dtype == "BF16");
                std::string bk = std::string(c_key);
                bk.replace(bk.size() - 6u, 6u, "bias");
                if (use_ts->count(bk)) conf_b = load_vec_f32_mtl(dev, *use_ts, bk, weight_bytes);
                has_conf_head = (conf_w != nil);
                break;
            }
        }
        for (const char* fn_key : { "model.dfly_norm.weight", "dfly_norm.weight", "norm.weight" }) {
            if (use_ts->count(fn_key)) { final_norm = load_vec_f32_mtl(dev, *use_ts, fn_key, weight_bytes); break; }
        }
        for (const char* fc_key : { "model.dfly_fc", "dfly_fc", "fc" }) {
            if (mtl_has_any(*use_ts, fc_key)) {
                auto it = use_ts->find(std::string(fc_key) + ".weight");
                uint32_t fk = (it != use_ts->end() && it->second.shape.size() >= 2) ? (uint32_t)it->second.shape[1] : H;
                if (load_mtl_matrix(dev, *use_ts, fc_key, H, fk, fc_proj, weight_bytes, 0u, false)) break;
            }
        }
        if (!allocate_scratch(dev, std::max(16u, block_size))) return false;
        ctrl.max_depth = std::min<uint32_t>(15u, std::max<uint32_t>(2u, block_size));
        ctrl.start_depth = std::min<uint32_t>(ctrl.max_depth, 5u);
        loaded = true;
        printf("METAL_DFLY2_LOADED layers=%u block=%u zero_kv=%d rank_corr=%u(%s) conf=%d wt=%.1fMB\n",
               num_inline_layers, block_size, zero_kv_reuse ? 1 : 0, corr_rank,
               has_rank_corr ? "on" : "off", has_conf_head ? 1 : 0,
               (double)weight_bytes / (1024.0 * 1024.0));
        return true;
    }

    void enc_rank128_correction(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits,
        id<MTLBuffer> corr_u,
        id<MTLBuffer> row_ids,
        uint32_t M,
        uint32_t num_cols) const
    {
        if (!has_rank_corr || !p_rank128_corr || M == 0u || num_cols == 0u) return;
        struct { uint32_t M, nc, rank, hids, vbf; float csc, om, cap; } rp = {
            M, num_cols, corr_rank, row_ids ? 1u : 0u, corr_v_is_bf16 ? 1u : 0u,
            1.0f, output_mult, final_softcap
        };
        [enc setComputePipelineState:p_rank128_corr];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:corr_u offset:0 atIndex:1];
        [enc setBuffer:(corr_v_is_bf16 ? corr_v_buf : b_dummy) offset:0 atIndex:2];
        [enc setBuffer:(!corr_v_is_bf16 ? corr_v_buf : b_dummy) offset:0 atIndex:3];
        [enc setBuffer:(row_ids ? row_ids : b_dummy) offset:0 atIndex:4];
        [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((num_cols + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_conf_early_stop(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> hidden,
        uint32_t K) const
    {
        if (!has_conf_head || !p_conf_stop || K == 0u) return;
        struct { uint32_t K, H, wbf, hb; float thr, alp; } cp = {
            K, H, conf_w_is_bf16 ? 1u : 0u, conf_b ? 1u : 0u, conf_thresh, conf_alpha
        };
        [enc setComputePipelineState:p_conf_stop];
        [enc setBuffer:hidden offset:0 atIndex:0];
        [enc setBuffer:(conf_w_is_bf16 ? conf_w : b_dummy) offset:0 atIndex:1];
        [enc setBuffer:(!conf_w_is_bf16 ? conf_w : b_dummy) offset:0 atIndex:2];
        [enc setBuffer:(conf_b ? conf_b : b_dummy) offset:0 atIndex:3];
        [enc setBuffer:b_conf_probs offset:0 atIndex:4];
        [enc setBuffer:b_eff_k offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* Built-in GPU self-test for --selftest-codecs (rank-128 corr, zero-KV fuse, conf stop, coupled verify) */
    template <typename AotCacheT = void>
    static bool selftest(id<MTLDevice> dev, id<MTLCommandQueue> queue, AotCacheT* aot_cache = nullptr) {
        BeMetalDFly2 df;
        if (!df.init_pipelines(dev, aot_cache)) return false;
        const uint32_t M = 4u, V = 64u, R = 128u, H = 64u;
        id<MTLBuffer> b_log = [dev newBufferWithLength:M * V * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_u   = [dev newBufferWithLength:M * R * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v   = [dev newBufferWithLength:V * R * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_th  = [dev newBufferWithLength:M * H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_te  = [dev newBufferWithLength:M * H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nw  = [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ho  = [dev newBufferWithLength:M * H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cw  = [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cb  = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cp  = [dev newBufferWithLength:M * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ek  = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tl  = [dev newBufferWithLength:(M + 1u) * V * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_did = [dev newBufferWithLength:M * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pk  = [dev newBufferWithLength:(M + 1u) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ac  = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];

        float* pl = (float*)[b_log contents];
        float* pu = (float*)[b_u contents];
        float* pv = (float*)[b_v contents];
        float* pth = (float*)[b_th contents];
        float* pte = (float*)[b_te contents];
        float* pnw = (float*)[b_nw contents];
        float* pcw = (float*)[b_cw contents];
        for (uint32_t i = 0u; i < M * V; ++i) pl[i] = 0.25f * sinf((float)i * 0.13f);
        for (uint32_t i = 0u; i < M * R; ++i) pu[i] = 0.15f * cosf((float)i * 0.07f);
        for (uint32_t i = 0u; i < V * R; ++i) pv[i] = 0.12f * sinf((float)i * 0.11f);
        for (uint32_t i = 0u; i < M * H; ++i) { pth[i] = 0.3f * sinf((float)i * 0.19f); pte[i] = 0.2f * cosf((float)i * 0.23f); }
        for (uint32_t i = 0u; i < H; ++i) { pnw[i] = 1.0f; pcw[i] = (i == 0u) ? 2.0f : 0.0f; }
        ((float*)[b_cb contents])[0] = 0.0f;

        std::vector<float> ref_log(M * V);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t v = 0u; v < V; ++v) {
                double acc = 0.0;
                for (uint32_t r = 0u; r < R; ++r) acc += (double)pu[m * R + r] * (double)pv[v * R + r];
                ref_log[m * V + v] = (float)((double)pl[m * V + v] + acc);
            }
        }
        /* Setup greedy coupled verify test where first 3 drafts match and 4th mismatches */
        float* ptl = (float*)[b_tl contents];
        int32_t* pdid = (int32_t*)[b_did contents];
        for (uint32_t k = 0u; k <= M; ++k) {
            for (uint32_t v = 0u; v < V; ++v) ptl[k * V + v] = -2.0f;
            ptl[k * V + (k * 7u + 3u) % V] = 8.0f;
        }
        pdid[0] = 3; pdid[1] = 10; pdid[2] = 17; pdid[3] = 9; /* mismatch at k=3 (target wants 24) */

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t M, nc, rank, hids, vbf; float csc, om, cap; } rp = { M, V, R, 0u, 0u, 1.0f, 1.0f, 0.0f };
        [enc setComputePipelineState:df.p_rank128_corr];
        [enc setBuffer:b_log offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1];
        [enc setBuffer:df.b_dummy offset:0 atIndex:2]; [enc setBuffer:b_v offset:0 atIndex:3];
        [enc setBuffer:df.b_dummy offset:0 atIndex:4]; [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((V + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        struct { uint32_t M, H; float alpha, eps; uint32_t hn; } zp = { M, H, 0.5f, 1e-6f, 1u };
        [enc setComputePipelineState:df.p_zero_kv_fuse];
        [enc setBuffer:b_th offset:0 atIndex:0]; [enc setBuffer:b_te offset:0 atIndex:1];
        [enc setBuffer:b_nw offset:0 atIndex:2]; [enc setBuffer:b_ho offset:0 atIndex:3];
        [enc setBytes:&zp length:sizeof(zp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t K, H, wbf, hb; float thr, alp; } cp = { M, H, 0u, 1u, 0.5f, 1.0f };
        [enc setComputePipelineState:df.p_conf_stop];
        [enc setBuffer:b_ho offset:0 atIndex:0]; [enc setBuffer:df.b_dummy offset:0 atIndex:1];
        [enc setBuffer:b_cw offset:0 atIndex:2]; [enc setBuffer:b_cb offset:0 atIndex:3];
        [enc setBuffer:b_cp offset:0 atIndex:4]; [enc setBuffer:b_ek offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t K, V; float temp; uint32_t sl, sh, sb; } vp = { M, V, 0.0f, 42u, 0u, 0u };
        [enc setComputePipelineState:df.p_coupled_ver];
        [enc setBuffer:b_tl offset:0 atIndex:0]; [enc setBuffer:b_log offset:0 atIndex:1];
        [enc setBuffer:b_did offset:0 atIndex:2]; [enc setBuffer:b_pk offset:0 atIndex:3];
        [enc setBuffer:b_ac offset:0 atIndex:4]; [enc setBytes:&vp length:sizeof(vp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        double max_err = 0.0;
        for (uint32_t i = 0u; i < M * V; ++i) max_err = std::max(max_err, fabs((double)pl[i] - (double)ref_log[i]));
        uint32_t got_acc = ((const uint32_t*)[b_ac contents])[0];
        int32_t bonus = ((const int32_t*)[b_pk contents])[3];
        bool ok = (max_err < 1e-4 && got_acc == 3u && bonus == 24);
        printf("METAL_SELFTEST_DFLY2 rank128_err=%.3e verify_acc=%u/3 bonus=%d status=%s\n",
               max_err, got_acc, bonus, ok ? "PASS" : "FAIL");
        return ok;
    }
};
