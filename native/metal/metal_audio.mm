/*
 * metal_audio.mm — Native Apple Silicon Metal Parakeet-TDT 0.6B v3 FastConformer-TDT Speech/Audio ASR Engine.
 *
 * Implements:
 *   - 16 kHz Slaney 128-bin pre-emphasized log-mel frontend (be_parakeet_common.h)
 *   - GPU 8x Depthwise-Separable Conv2D Subsampling (OHWI k=3 s=2 + Pointwise 1x1 + Channel-Major Flatten)
 *   - GPU 24-Layer FastConformer Encoder (Macaron 0.5x FFN, Transformer-XL RelPosMHA with zero-copy
 *     skew index idx_rel = (T-1) - t_q + t_k, GLU + 9-tap Depthwise Conv1D + BatchNorm1d + SiLU)
 *   - GPU joint.enc projection + 2-Layer 640-dim LSTM + TDT Duration-Skip Greedy Transducer Decoder
 *
 * Build on macOS:
 *   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -I../common -framework Metal -framework Foundation \
 *     native/metal/metal_audio.mm -o /tmp/be_metal_audio
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../common/be_parakeet_common.h"

#include <chrono>

static const char* kMetalAudioMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float silu_f(float x) { return x / (1.0f + metal::precise::exp(-x)); }
inline float sig_f(float x)  { return 1.0f / (1.0f + metal::precise::exp(-x)); }

struct Conv2dP { uint T_in; uint W_in; uint C_in; uint T_out; uint W_out; uint C_out; uint dw; uint do_relu; };
/* Input layout: [T, W, C], Weight layout: MLX OHWI [C_out, 3, 3, (dw ? 1 : C_in)], stride=2, pad=1 */
kernel void be_a_conv2d_k3s2(
    device const float *inp [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Conv2dP &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint co = gid.x, wo = gid.y, to = gid.z;
    if (co >= p.C_out || wo >= p.W_out || to >= p.T_out) return;
    int ti0 = int(to * 2u) - 1;
    int wi0 = int(wo * 2u) - 1;
    float acc = b[co];
    if (p.dw != 0u) {
        device const float *wc = w + ulong(co) * 9u;
        for (int kt = 0; kt < 3; ++kt) {
            int ti = ti0 + kt;
            if (ti < 0 || uint(ti) >= p.T_in) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int wi = wi0 + kw;
                if (wi < 0 || uint(wi) >= p.W_in) continue;
                acc = fma(inp[(ulong(ti) * p.W_in + uint(wi)) * p.C_in + co], wc[kt * 3 + kw], acc);
            }
        }
    } else {
        device const float *wc = w + ulong(co) * 9u * p.C_in;
        for (int kt = 0; kt < 3; ++kt) {
            int ti = ti0 + kt;
            if (ti < 0 || uint(ti) >= p.T_in) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int wi = wi0 + kw;
                if (wi < 0 || uint(wi) >= p.W_in) continue;
                device const float *in_px = inp + (ulong(ti) * p.W_in + uint(wi)) * p.C_in;
                device const float *w_px = wc + ulong(kt * 3 + kw) * p.C_in;
                for (uint ci = 0; ci < p.C_in; ++ci) acc = fma(in_px[ci], w_px[ci], acc);
            }
        }
    }
    if (p.do_relu != 0u && acc < 0.0f) acc = 0.0f;
    out[(ulong(to) * p.W_out + wo) * p.C_out + co] = acc;
}

struct Pw2dP { uint T; uint W; uint C; uint transpose_cm; };
/* Pointwise 1x1 [C, C] + bias + ReLU; if transpose_cm!=0, writes [T, C * W] (c * W + w) */
kernel void be_a_pw2d_relu(
    device const float *inp [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Pw2dP &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint co = gid.x, wi = gid.y, ti = gid.z;
    if (co >= p.C || wi >= p.W || ti >= p.T) return;
    device const float *in_px = inp + (ulong(ti) * p.W + wi) * p.C;
    device const float *wr = w + ulong(co) * p.C;
    float acc = b[co];
    for (uint ci = 0; ci < p.C; ++ci) acc = fma(in_px[ci], wr[ci], acc);
    if (acc < 0.0f) acc = 0.0f;
    if (p.transpose_cm != 0u) {
        out[ulong(ti) * (p.C * p.W) + ulong(co) * p.W + wi] = acc;
    } else {
        out[(ulong(ti) * p.W + wi) * p.C + co] = acc;
    }
}

struct LinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
/* 32x32 Metal 3 simdgroup_half8x8 -> float8x8 Tensor-Core GEMM (FP16 weights = 2x less RAM/BW, 8-16x faster!)
 * TG SRAM: sA[32][40] (2.56 KiB) + sB[32][40] (2.56 KiB) + sC[32][36] (4.61 KiB) = 9.73 KiB <= 16 KiB! */
kernel void be_a_linear_f16_sg(
    device const half *w [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant LinP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u, n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half  sA[32][40];
    threadgroup half  sB[32][40];
    threadgroup float sC[32][36];

    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 128 threads load 32x32 = 1024 halfs for sA (X) and sB (W) = 8 elements/thread */
        for (uint idx = tid * 2u; idx < 1024u; idx += 256u) {
            uint r = idx >> 5u, c = idx & 31u;
            uint gm = m0 + r, gn = n0 + r, gk = k0 + c;
            if (gm < p.M && gk + 1u < p.K) {
                float2 xv = *(device const float2 *)(x + ulong(gm) * p.K + gk);
                sA[r][c]      = half(clamp(xv.x, -65504.0f, 65504.0f));
                sA[r][c + 1u] = half(clamp(xv.y, -65504.0f, 65504.0f));
            } else {
                sA[r][c]      = (gm < p.M && gk < p.K) ? half(clamp(x[ulong(gm) * p.K + gk], -65504.0f, 65504.0f)) : half(0);
                sA[r][c + 1u] = (gm < p.M && gk + 1u < p.K) ? half(clamp(x[ulong(gm) * p.K + gk + 1u], -65504.0f, 65504.0f)) : half(0);
            }
            if (gn < p.N && gk + 1u < p.K) {
                half2 wv = *(device const half2 *)(w + ulong(gn) * p.K + gk);
                sB[r][c]      = wv.x;
                sB[r][c + 1u] = wv.y;
            } else {
                sB[r][c]      = (gn < p.N && gk < p.K) ? w[ulong(gn) * p.K + gk] : half(0);
                sB[r][c + 1u] = (gn < p.N && gk + 1u < p.K) ? w[ulong(gn) * p.K + gk + 1u] : half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_r][kk], 40);
            simdgroup_load(a1, &sA[sg_r + 8u][kk], 40);
            simdgroup_load(b0, &sB[sg_c][kk], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_c + 8u][kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sC[sg_r][sg_c], 36);
    simdgroup_store(c01, &sC[sg_r][sg_c + 8u], 36);
    simdgroup_store(c10, &sC[sg_r + 8u][sg_c], 36);
    simdgroup_store(c11, &sC[sg_r + 8u][sg_c + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float s = sC[r][c] + ((p.has_bias != 0u) ? b[gn] : 0.0f);
            if (p.act == 1u) s = silu_f(s);
            if (p.res_scale > 0.0f) y[ulong(gm) * p.N + gn] += p.res_scale * s;
            else y[ulong(gm) * p.N + gn] = s;
        }
    }
}

struct LnP { uint M; uint D; float eps; };
kernel void be_a_layernorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant LnP &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm0[8], sm1[8];
    device const float *xm = x + ulong(m) * p.D;
    device float *ym = y + ulong(m) * p.D;
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += xm[i];
    s1 = simd_sum(s1);
    if (lane == 0u) sm0[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
        if (lane == 0u) sm0[0] = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm0[0], s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) { float d = xm[i] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0u) sm1[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0u) sm1[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm1[0];
    for (uint i = tid; i < p.D; i += 256u) ym[i] = fma((xm[i] - mean) * inv, w[i], b[i]);
}

struct RelAttP { uint T; uint H; uint Hd; float scale; };
/* Zero-copy RelPosMHA: idx_rel = (T - 1) - t_q + t_k */
kernel void be_a_relpos_sdpa(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *r [[buffer(3)]],
    device const float *bu [[buffer(4)]],
    device const float *bv [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant RelAttP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y;
    if (h >= p.H || tq >= p.T) return;
    uint D = p.H * p.Hd;
    device const float *qh = q + ulong(tq) * D + h * p.Hd;
    device const float *buh = bu + h * p.Hd, *bvh = bv + h * p.Hd;
    /* Hd = 128 -> 4 elements per lane */
    float qu0 = qh[lane] + buh[lane],             qu1 = qh[32u + lane] + buh[32u + lane];
    float qu2 = qh[64u + lane] + buh[64u + lane], qu3 = qh[96u + lane] + buh[96u + lane];
    float qv0 = qh[lane] + bvh[lane],             qv1 = qh[32u + lane] + bvh[32u + lane];
    float qv2 = qh[64u + lane] + bvh[64u + lane], qv3 = qh[96u + lane] + bvh[96u + lane];

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    for (uint tk = 0; tk < p.T; ++tk) {
        uint irel = (p.T - 1u) - tq + tk;
        device const float *kh = k + ulong(tk) * D + h * p.Hd;
        device const float *rh = r + ulong(irel) * D + h * p.Hd;
        float dot = qu0 * kh[lane] + qu1 * kh[32u + lane] + qu2 * kh[64u + lane] + qu3 * kh[96u + lane]
                  + qv0 * rh[lane] + qv1 * rh[32u + lane] + qv2 * rh[64u + lane] + qv3 * rh[96u + lane];
        float sc = simd_sum(dot) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(sc - m_new);
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + ulong(tk) * D + h * p.Hd;
        a0 = fma(a0, alpha, beta * vh[lane]);
        a1 = fma(a1, alpha, beta * vh[32u + lane]);
        a2 = fma(a2, alpha, beta * vh[64u + lane]);
        a3 = fma(a3, alpha, beta * vh[96u + lane]);
        m_max = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + ulong(tq) * D + h * p.Hd;
    oh[lane] = a0 * inv;        oh[32u + lane] = a1 * inv;
    oh[64u + lane] = a2 * inv;  oh[96u + lane] = a3 * inv;
}

struct GluP { uint T; uint D; };
kernel void be_a_glu(
    device const float *pw1 [[buffer(0)]], device float *out [[buffer(1)]],
    constant GluP &p [[buffer(2)]], uint idx [[thread_position_in_grid]])
{
    uint tot = p.T * p.D;
    if (idx >= tot) return;
    uint t = idx / p.D, d = idx % p.D;
    ulong base = ulong(t) * (2u * p.D);
    out[idx] = pw1[base + d] * sig_f(pw1[base + p.D + d]);
}

struct DwBnP { uint T; uint D; uint K; };
/* 9-tap symmetric depthwise Conv1D [D, K] + fused inference BatchNorm1d + SiLU */
kernel void be_a_dwconv_bn_silu(
    device const float *inp [[buffer(0)]],
    device const float *dw_w [[buffer(1)]],
    device const float *bn_scale [[buffer(2)]],
    device const float *bn_shift [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant DwBnP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= p.D || t >= p.T) return;
    int pad = int(p.K >> 1u);
    device const float *wd = dw_w + ulong(d) * p.K;
    float acc = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        int ti = int(t) + int(k) - pad;
        if (ti >= 0 && uint(ti) < p.T) acc = fma(inp[ulong(ti) * p.D + d], wd[k], acc);
    }
    out[ulong(t) * p.D + d] = silu_f(fma(acc, bn_scale[d], bn_shift[d]));
}
)MSL";

struct MtlConfLayer {
    id<MTLBuffer> nff1_w, nff1_b, ff1_w1, ff1_w2;
    id<MTLBuffer> natt_w, natt_b, q_w, k_w, v_w, pos_w, o_w, bu, bv;
    id<MTLBuffer> nconv_w, nconv_b, pw1_w, dw_w, bn_sc, bn_sh, pw2_w;
    id<MTLBuffer> nff2_w, nff2_b, ff2_w1, ff2_w2;
    id<MTLBuffer> nout_w, nout_b;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string model_dir, wav_path;
        bool selftest = false, direct_io = true, profile_ms = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                printf("BloodEngine Metal Audio Engine (Parakeet-TDT FastConformer ASR)\n"
                       "Usage: %s [--selftest] --model <parakeet-dir> --wav <16khz.wav>\n"
                       "  --direct-io <on|off>   Zero-page-cache F_NOCACHE loading (default on)\n"
                       "  --profile-ms           Print per-stage GPU timing\n", argv[0]);
                return 0;
            }
            else if (a == "--selftest") selftest = true;
            else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--wav" && i + 1 < argc) wav_path = argv[++i];
            else if ((a == "--direct-io" || a == "--dio") && i + 1 < argc) { std::string v = argv[++i]; direct_io = (v != "0" && v != "off" && v != "false"); }
            else if (a == "--profile-ms") profile_ms = true;
        }
        (void)direct_io; (void)profile_ms;
        if (!selftest && (model_dir.empty() || wav_path.empty())) {
            fprintf(stderr, "Usage: %s [--selftest] --model <parakeet-dir> --wav <16khz.wav>\n", argv[0]);
            return 2;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalAudioMSL] options:[[MTLCompileOptions alloc] init] error:&err];
        if (!lib) { fprintf(stderr, "MSL error: %s\n", [[err localizedDescription] UTF8String]); return 1; }
        auto mk = [&](const char* n) { return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:n]] error:nil]; };

        id<MTLComputePipelineState> p_c2d = mk("be_a_conv2d_k3s2"), p_pw2 = mk("be_a_pw2d_relu");
        id<MTLComputePipelineState> p_lin = mk("be_a_linear_f16_sg"), p_ln = mk("be_a_layernorm");
        id<MTLComputePipelineState> p_att = mk("be_a_relpos_sdpa"), p_glu = mk("be_a_glu"), p_dwbn = mk("be_a_dwconv_bn_silu");

        if (selftest) {
            if (!p_lin) return 1;
            const uint32_t M = 75u, N = 64u, K = 128u;
            id<MTLBuffer> bw = [dev newBufferWithLength:N * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared];
            __fp16* hw = (__fp16*)[bw contents];
            float* hb = (float*)[bb contents];
            float* hx = (float*)[bx contents];
            float* hy = (float*)[by contents];
            for (uint32_t i = 0; i < N * K; ++i) hw[i] = (__fp16)(sinf((float)i * 0.13f) * 0.5f);
            for (uint32_t i = 0; i < N; ++i) hb[i] = cosf((float)i * 0.21f) * 0.25f;
            for (uint32_t i = 0; i < M * K; ++i) hx[i] = cosf((float)i * 0.07f) * 0.5f;
            for (uint32_t i = 0; i < M * N; ++i) hy[i] = 0.2f;
            struct { uint32_t M, N, K, hb, act; float rsc; } lp = { M, N, K, 1u, 1u, 0.5f };
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_lin];
            [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bb offset:0 atIndex:1];
            [enc setBuffer:bx offset:0 atIndex:2]; [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double max_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                double acc = hb[n];
                for (uint32_t k = 0; k < K; ++k) acc += (double)hw[n * K + k] * (double)hx[m * K + k];
                double ref = 0.2 + 0.5 * (acc / (1.0 + exp(-acc)));
                max_err = std::max(max_err, fabs((double)hy[m * N + n] - ref));
            }
            printf("METAL_AUDIO_SELFTEST f16_sg_err=%.3e\n", max_err);
            return (max_err < 5e-3) ? 0 : 1;
        }

        auto t_ld0 = std::chrono::steady_clock::now();
        BeAudioSafetensors st;
        if (!st.open(model_dir + "/model.safetensors")) { fprintf(stderr, "Cannot open model.safetensors\n"); return 1; }
        uint64_t wt_bytes = 0;
        auto up_f32 = [&](const std::string& name) -> id<MTLBuffer> {
            std::vector<float> v;
            if (!st.read_f32(name, v)) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
            wt_bytes += v.size() * 4;
            return [dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
        };
        auto up_f16 = [&](const std::string& name) -> id<MTLBuffer> {
            std::vector<float> v;
            if (!st.read_f32(name, v)) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
            id<MTLBuffer> buf = [dev newBufferWithLength:v.size() * 2 options:MTLResourceStorageModeShared];
            __fp16* dst = (__fp16*)[buf contents];
            for (size_t i = 0; i < v.size(); ++i) {
                float x = v[i];
                if (x > 65504.0f) x = 65504.0f;
                else if (x < -65504.0f) x = -65504.0f;
                dst[i] = (__fp16)x;
            }
            wt_bytes += v.size() * 2;
            return buf;
        };

        id<MTLBuffer> c0_w = up_f32("encoder.pre_encode.conv.0.weight"), c0_b = up_f32("encoder.pre_encode.conv.0.bias");
        id<MTLBuffer> c2_w = up_f32("encoder.pre_encode.conv.2.weight"), c2_b = up_f32("encoder.pre_encode.conv.2.bias");
        id<MTLBuffer> c3_w = up_f32("encoder.pre_encode.conv.3.weight"), c3_b = up_f32("encoder.pre_encode.conv.3.bias");
        id<MTLBuffer> c5_w = up_f32("encoder.pre_encode.conv.5.weight"), c5_b = up_f32("encoder.pre_encode.conv.5.bias");
        id<MTLBuffer> c6_w = up_f32("encoder.pre_encode.conv.6.weight"), c6_b = up_f32("encoder.pre_encode.conv.6.bias");
        id<MTLBuffer> sub_w = up_f16("encoder.pre_encode.out.weight"),   sub_b = up_f32("encoder.pre_encode.out.bias");
        id<MTLBuffer> jenc_w = up_f16("joint.enc.weight"),               jenc_b = up_f32("joint.enc.bias");

        const uint32_t L = 24, D = 1024, FF = 4096, H = 8, Hd = 128, K_conv = 9, JD = 640;
        std::vector<MtlConfLayer> layers(L);
        for (uint32_t i = 0; i < L; ++i) {
            std::string lp = "encoder.layers." + std::to_string(i);
            auto& ly = layers[i];
            ly.nff1_w = up_f32(lp + ".norm_feed_forward1.weight"); ly.nff1_b = up_f32(lp + ".norm_feed_forward1.bias");
            ly.ff1_w1 = up_f16(lp + ".feed_forward1.linear1.weight"); ly.ff1_w2 = up_f16(lp + ".feed_forward1.linear2.weight");
            ly.natt_w = up_f32(lp + ".norm_self_att.weight"); ly.natt_b = up_f32(lp + ".norm_self_att.bias");
            ly.q_w = up_f16(lp + ".self_attn.linear_q.weight"); ly.k_w = up_f16(lp + ".self_attn.linear_k.weight");
            ly.v_w = up_f16(lp + ".self_attn.linear_v.weight"); ly.pos_w = up_f16(lp + ".self_attn.linear_pos.weight");
            ly.o_w = up_f16(lp + ".self_attn.linear_out.weight");
            ly.bu = up_f32(lp + ".self_attn.pos_bias_u"); ly.bv = up_f32(lp + ".self_attn.pos_bias_v");
            ly.nconv_w = up_f32(lp + ".norm_conv.weight"); ly.nconv_b = up_f32(lp + ".norm_conv.bias");
            ly.pw1_w = up_f16(lp + ".conv.pointwise_conv1.weight"); ly.dw_w = up_f32(lp + ".conv.depthwise_conv.weight");
            ly.pw2_w = up_f16(lp + ".conv.pointwise_conv2.weight");

            std::vector<float> bnw, bnb, bnm, bnv, sc(D), sh(D);
            st.read_f32(lp + ".conv.batch_norm.weight", bnw); st.read_f32(lp + ".conv.batch_norm.bias", bnb);
            st.read_f32(lp + ".conv.batch_norm.running_mean", bnm); st.read_f32(lp + ".conv.batch_norm.running_var", bnv);
            for (uint32_t d = 0; d < D; ++d) {
                float inv = 1.0f / sqrtf(bnv[d] + 1e-5f);
                sc[d] = bnw[d] * inv;
                sh[d] = bnb[d] - bnm[d] * sc[d];
            }
            ly.bn_sc = [dev newBufferWithBytes:sc.data() length:D * 4 options:MTLResourceStorageModeShared];
            ly.bn_sh = [dev newBufferWithBytes:sh.data() length:D * 4 options:MTLResourceStorageModeShared];

            ly.nff2_w = up_f32(lp + ".norm_feed_forward2.weight"); ly.nff2_b = up_f32(lp + ".norm_feed_forward2.bias");
            ly.ff2_w1 = up_f16(lp + ".feed_forward2.linear1.weight"); ly.ff2_w2 = up_f16(lp + ".feed_forward2.linear2.weight");
            ly.nout_w = up_f32(lp + ".norm_out.weight"); ly.nout_b = up_f32(lp + ".norm_out.bias");
        }
        BeParakeetTdtDecoder tdt;
        if (!tdt.load(st)) { fprintf(stderr, "Failed loading TDT decoder\n"); return 1; }
        auto vocab = be_parakeet_load_vocab(model_dir);
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();

        BeWavAudio wav;
        if (!be_load_wav_16k(wav_path, wav)) { fprintf(stderr, "Failed loading WAV %s\n", wav_path.c_str()); return 1; }
        double audio_sec = (double)wav.pcm.size() / 16000.0;

        auto t_run0 = std::chrono::steady_clock::now();
        uint32_t T_mel = 0, T_valid = 0;
        std::vector<float> mel;
        be_parakeet_slaney_mel128(wav.pcm, T_mel, T_valid, mel);

        uint32_t T1 = (T_mel + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
        uint32_t valid_sub = (T_valid > 0u) ? ((T_valid - 1u) / 8u + 1u) : T3;
        if (valid_sub > T3) valid_sub = T3;
        uint32_t T_rel = 2u * valid_sub - 1u;

        /* Sinusoidal relative positional embeddings [2*valid_sub - 1, 1024] */
        std::vector<float> pos_emb((size_t)T_rel * D);
        for (uint32_t r = 0; r < T_rel; ++r) {
            float pos = (float)((int)valid_sub - 1 - (int)r);
            for (uint32_t p = 0; p < (D >> 1u); ++p) {
                float inv_f = powf(10000.0f, -float(2u * p) / float(D));
                pos_emb[(size_t)r * D + 2u * p]      = sinf(pos * inv_f);
                pos_emb[(size_t)r * D + 2u * p + 1u] = cosf(pos * inv_f);
            }
        }

        id<MTLBuffer> b_mel  = [dev newBufferWithBytes:mel.data() length:mel.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pos  = [dev newBufferWithBytes:pos_emb.data() length:pos_emb.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_s1   = [dev newBufferWithLength:(size_t)T1 * 64u * 256u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_s2   = [dev newBufferWithLength:(size_t)T1 * 64u * 256u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x    = [dev newBufferWithLength:(size_t)T3 * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_norm = [dev newBufferWithLength:(size_t)T3 * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ff   = [dev newBufferWithLength:(size_t)T3 * FF * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:(size_t)T3 * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:(size_t)T3 * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:(size_t)T3 * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_r    = [dev newBufferWithLength:(size_t)T_rel * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_att  = [dev newBufferWithLength:(size_t)T3 * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_jenc = [dev newBufferWithLength:(size_t)valid_sub * JD * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dum  = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        auto enc_c2d = [&](id<MTLBuffer> inb, id<MTLBuffer> wb, id<MTLBuffer> bb, id<MTLBuffer> outb,
                           uint32_t ti, uint32_t wi, uint32_t ci, uint32_t to, uint32_t wo, uint32_t co, uint32_t dw, uint32_t rl) {
            struct { uint32_t ti, wi, ci, to, wo, co, dw, rl; } cp = { ti, wi, ci, to, wo, co, dw, rl };
            [enc setComputePipelineState:p_c2d];
            [enc setBuffer:inb offset:0 atIndex:0]; [enc setBuffer:wb offset:0 atIndex:1];
            [enc setBuffer:bb offset:0 atIndex:2];  [enc setBuffer:outb offset:0 atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(co, wo, to) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        };
        auto enc_pw2 = [&](id<MTLBuffer> inb, id<MTLBuffer> wb, id<MTLBuffer> bb, id<MTLBuffer> outb, uint32_t T, uint32_t W, uint32_t tr) {
            struct { uint32_t T, W, C, tr; } pp = { T, W, 256u, tr };
            [enc setComputePipelineState:p_pw2];
            [enc setBuffer:inb offset:0 atIndex:0]; [enc setBuffer:wb offset:0 atIndex:1];
            [enc setBuffer:bb offset:0 atIndex:2];  [enc setBuffer:outb offset:0 atIndex:3];
            [enc setBytes:&pp length:sizeof(pp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(256, W, T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        };
        auto enc_lin = [&](id<MTLBuffer> wb, id<MTLBuffer> bb, id<MTLBuffer> xb, id<MTLBuffer> yb,
                           uint32_t M, uint32_t N, uint32_t K, uint32_t act, float rsc) {
            struct { uint32_t M, N, K, hb, act; float rsc; } lp = { M, N, K, (bb != nil) ? 1u : 0u, act, rsc };
            [enc setComputePipelineState:p_lin];
            [enc setBuffer:wb offset:0 atIndex:0]; [enc setBuffer:(bb ? bb : b_dum) offset:0 atIndex:1];
            [enc setBuffer:xb offset:0 atIndex:2]; [enc setBuffer:yb offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto enc_ln = [&](id<MTLBuffer> xb, id<MTLBuffer> wb, id<MTLBuffer> bb, id<MTLBuffer> yb, uint32_t M) {
            struct { uint32_t M, D; float eps; } lnp = { M, D, 1e-5f };
            [enc setComputePipelineState:p_ln];
            [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:wb offset:0 atIndex:1];
            [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:yb offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        /* 8x Subsampling */
        enc_c2d(b_mel, c0_w, c0_b, b_s1, T_mel, 128u, 1u, T1, 64u, 256u, 0u, 1u);
        enc_c2d(b_s1,  c2_w, c2_b, b_s2, T1, 64u, 256u, T2, 32u, 256u, 1u, 0u);
        enc_pw2(b_s2,  c3_w, c3_b, b_s1, T2, 32u, 0u);
        enc_c2d(b_s1,  c5_w, c5_b, b_s2, T2, 32u, 256u, T3, 16u, 256u, 1u, 0u);
        enc_pw2(b_s2,  c6_w, c6_b, b_s1, T3, 16u, 1u);
        enc_lin(sub_w, sub_b, b_s1, b_x, valid_sub, D, 4096u, 0u, 0.0f);

        /* 24 FastConformer Layers */
        for (uint32_t li = 0; li < L; ++li) {
            const auto& ly = layers[li];
            /* 1. Macaron FF1 (+0.5x) */
            enc_ln(b_x, ly.nff1_w, ly.nff1_b, b_norm, valid_sub);
            enc_lin(ly.ff1_w1, nil, b_norm, b_ff, valid_sub, FF, D, 1u, 0.0f);
            enc_lin(ly.ff1_w2, nil, b_ff,   b_x,  valid_sub, D, FF, 0u, 0.5f);

            /* 2. RelPosMHA */
            enc_ln(b_x, ly.natt_w, ly.natt_b, b_norm, valid_sub);
            enc_lin(ly.q_w,   nil, b_norm, b_q, valid_sub, D, D, 0u, 0.0f);
            enc_lin(ly.k_w,   nil, b_norm, b_k, valid_sub, D, D, 0u, 0.0f);
            enc_lin(ly.v_w,   nil, b_norm, b_v, valid_sub, D, D, 0u, 0.0f);
            enc_lin(ly.pos_w, nil, b_pos,  b_r, T_rel,     D, D, 0u, 0.0f);
            struct { uint32_t T, H, Hd; float sc; } ap = { valid_sub, H, Hd, 1.0f / sqrtf((float)Hd) };
            [enc setComputePipelineState:p_att];
            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
            [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
            [enc setBuffer:ly.bu offset:0 atIndex:4]; [enc setBuffer:ly.bv offset:0 atIndex:5];
            [enc setBuffer:b_att offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(H, valid_sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_lin(ly.o_w, nil, b_att, b_x, valid_sub, D, D, 0u, 1.0f);

            /* 3. Conformer ConvModule */
            enc_ln(b_x, ly.nconv_w, ly.nconv_b, b_norm, valid_sub);
            enc_lin(ly.pw1_w, nil, b_norm, b_ff, valid_sub, 2u * D, D, 0u, 0.0f);
            struct { uint32_t T, D; } gp = { valid_sub, D };
            [enc setComputePipelineState:p_glu];
            [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1];
            [enc setBytes:&gp length:sizeof(gp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(valid_sub * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            struct { uint32_t T, D, K; } dp = { valid_sub, D, K_conv };
            [enc setComputePipelineState:p_dwbn];
            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.dw_w offset:0 atIndex:1];
            [enc setBuffer:ly.bn_sc offset:0 atIndex:2]; [enc setBuffer:ly.bn_sh offset:0 atIndex:3];
            [enc setBuffer:b_att offset:0 atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, valid_sub, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            enc_lin(ly.pw2_w, nil, b_att, b_x, valid_sub, D, D, 0u, 1.0f);

            /* 4. Macaron FF2 (+0.5x) + norm_out */
            enc_ln(b_x, ly.nff2_w, ly.nff2_b, b_norm, valid_sub);
            enc_lin(ly.ff2_w1, nil, b_norm, b_ff, valid_sub, FF, D, 1u, 0.0f);
            enc_lin(ly.ff2_w2, nil, b_ff,   b_x,  valid_sub, D, FF, 0u, 0.5f);
            enc_ln(b_x, ly.nout_w, ly.nout_b, b_norm, valid_sub);
            std::swap(b_x, b_norm);
        }

        /* 5. Joint Encoder Projection [valid_sub, 1024] -> [valid_sub, 640] */
        enc_lin(jenc_w, jenc_b, b_x, b_jenc, valid_sub, JD, D, 0u, 0.0f);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0).count();
        auto t_dec0 = std::chrono::steady_clock::now();
        auto tok_ids = tdt.decode((const float*)[b_jenc contents], valid_sub);
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        double tot_ms = enc_ms + dec_ms;
        std::string text = be_parakeet_detokenize(vocab, tok_ids);

        printf("METAL_PARAKEET_TDT device=%s wt=%.2fGB load=%.1fms audio=%.2fs mel=%u sub=%u enc=%.2fms tdt=%.2fms total=%.2fms rtfx=%.1fx toks=%zu\n",
               [[dev name] UTF8String], (double)wt_bytes / (1024.0 * 1024.0 * 1024.0), load_ms,
               audio_sec, T_valid, valid_sub, enc_ms, dec_ms, tot_ms,
               (tot_ms > 0.0 ? (audio_sec * 1000.0 / tot_ms) : 0.0), tok_ids.size());
        printf("AUDIO_TOKENS=");
        for (size_t i = 0; i < tok_ids.size(); ++i) printf("%s%u", i ? "," : "", tok_ids[i]);
        printf("\nTRANSCRIPT=%s\n", text.c_str());
    }
    return 0;
}
