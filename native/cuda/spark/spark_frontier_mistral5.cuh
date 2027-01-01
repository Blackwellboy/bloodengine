/*
 * spark_frontier_mistral5.cuh — Native GB10 Runtime (`Mistral5Runtime`) for Mistral-5
 *                               (`Mistral-5-Nano-95B-A7B` & `Mistral-5-Flash-422B-A24B`,
 *                                `nemochonk` / Megatron `params.json` & HF/MLX `config.json`).
 *
 * Included directly inside spark_engine.cu after spark_frontier_common.cuh.
 *
 * Capabilities:
 *   - Dual Config Loader: Megatron `params.json` + HF/MLX `config.json` (`nemochonk` / `mistral5`)
 *   - `hybrid_layer_pattern` grammar (`M-M-M*EMEMEM*EMEMEMEM*...`) — single-sublayer & paired
 *   - 3-Stream Wide Residual (`wide_residual: num_residuals=3`) fused 1-kernel read+RMSNorm &
 *     retention-discounted multi-stream write (`k_m5_wide_res_read_norm_pdl` / `write_pdl`)
 *   - `M` Linear Attention (GDN/KDA): separate `q_conv1d`/`k_conv1d`/`v_conv1d`, `wq`/`wk`/`wv`,
 *     `w_beta`/`w_decay`, `decay.A_log`/`decay.dt_bias`, `wo_gate`/`o_norm`/`wo`;
 *     Law-7 0-ULP strict-PDL decode (`M=1..16`) + 2-phase Ozaki-3P TC WY-64 prefill (`M>=17`)
 *   - `*` Full Sparse Attention (`NoPE`, `n_kv_heads=1` MQA, `HD=256`, FP8 KV cache + FP8 DSA
 *     indexer `topk=2048` with `dsa.sharing` `"off"` / `"full"`, 8-head SMEM KV sharing)
 *   - `-` Dense MLP (`SwiGLU`) & `E` Latent MoE (`512E`, `top_k=10`, `NORMALIZED_SIGMOID + bias`,
 *     `routed_scale=3.16`, `expert_latent_dim` + `expert_latent_rms_norm` + `1` shared expert)
 *   - Multi-Quant Native Roofline (ZERO CPU Dequant):
 *     * Native 3D/per-expert `MXFP4` (`PackMxfp4RoutedExperts` & MLX 4-bit MXFP4),
 *       `FP8_UE8M0` `[1, 32]`, `NVFP4`, MLX/JANG `Affine` (`2/3/4/6/8-bit`), `JANGH2`, `JANGT`,
 *       `BF16`, `EXL3`, `GGUF`
 *   - Multi-Spark `1x / 2x / 3x / 4x` TP/EP sharding (replicating `n_kv_heads=1`)
 *   - Dynamic-Pos CUDA Graph capture (`M=1..16`) & Native `depth=3` MoE-MTP (`0-ULP` AR parity)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_mistral5.cuh"
#include "spark_frontier_common.cuh"

namespace bloodengine::spark::mistral5_rt {

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::mistral5;
using namespace bloodengine::spark::moe3d;

enum M5NodeKind : uint32_t {
    M5_NODE_LINEAR_ATTN = 0u, /* 'M': GDN / KDA linear attention */
    M5_NODE_SPARSE_ATTN = 1u, /* '*': NoPE MQA + FP8 DSA indexer */
    M5_NODE_DENSE_MLP   = 2u, /* '-': Dense SwiGLU MLP */
    M5_NODE_LATENT_MOE  = 3u, /* 'E': Latent MoE + shared expert */
};

enum M5ExpertFormat : uint32_t {
    M5_EXP_NONE   = 0u,
    M5_EXP_MXFP4  = 1u,
    M5_EXP_BF16   = 2u,
    M5_EXP_MOE3D  = 3u, /* MOE3D_MXFP8 / NVFP4 / AFFINE / JANGH2 / JANGT */
    M5_EXP_PEREXP = 4u, /* Per-expert BeMatrix fallback (EXL3 / GGUF / mixed) */
};

/* Balanced aligned sharding helper for 1x / 2x / 3x / 4x Sparks. */
static inline void m5_split_range(
    uint32_t total, uint32_t rank, uint32_t ws, uint32_t align,
    uint32_t& out_start, uint32_t& out_count)
{
    if (ws <= 1u || total == 0u) {
        out_start = 0u;
        out_count = total;
        return;
    }
    if (align == 0u) align = 1u;
    const uint32_t units = total / align;
    if (units == 0u) {
        out_start = (rank == 0u) ? 0u : total;
        out_count = (rank == 0u) ? total : 0u;
        return;
    }
    const uint32_t base = units / ws;
    const uint32_t rem  = units % ws;
    const uint32_t u0   = rank * base + std::min(rank, rem);
    const uint32_t uc   = base + ((rank < rem) ? 1u : 0u);
    out_start = u0 * align;
    out_count = (rank + 1u == ws) ? (total - out_start) : (uc * align);
}

static inline uint32_t m5_pick_align(uint32_t total, uint32_t ws) {
    if (ws <= 1u) return 1u;
    if ((total % 128u) == 0u && (total / 128u) >= ws) return 128u;
    if ((total % 64u)  == 0u && (total / 64u)  >= ws) return 64u;
    if ((total % 32u)  == 0u && (total / 32u)  >= ws) return 32u;
    return 1u;
}

static inline bool m5_has_prefix(const TensorStore& ts, const std::string& p) {
    return has_any_matrix(ts, p) ||
           ts.has(p + ".weight_scale_inv") ||
           ts.has(p + ".qscale_weight") ||
           ts.has(p + ".weight_scale");
}

static inline std::string m5_find_prefix(const TensorStore& ts, const std::vector<std::string>& cands) {
    for (const auto& c : cands) {
        if (!c.empty() && m5_has_prefix(ts, c)) return c;
    }
    return std::string();
}

static inline std::string m5_find_vec(const TensorStore& ts, const std::vector<std::string>& cands) {
    for (const auto& c : cands) {
        if (!c.empty() && ts.has(c)) return c;
    }
    return std::string();
}

/* Load arbitrary [r_start..r_start+r_count, c_start..c_start+c_count] matrix across ALL quants,
 * including native Megatron FP8_E4M3 + UE8M0 [1, 32] (.weight_scale_inv / .qscale_weight / .scales)! */
static inline bool m5_load_matrix_slice(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t full_N, uint32_t full_K,
    uint32_t r_start, uint32_t r_count,
    uint32_t c_start, uint32_t c_count,
    uint32_t weight_mode,
    BeMatrix& out,
    uint64_t& tot_bytes,
    bool allow_bias = true)
{
    if (prefix.empty() || r_count == 0u || c_count == 0u) return false;

    /* Fast path: Native Megatron / OCP FP8_E4M3 + UE8M0 [1, 32] block-scaled weights */
    const TensorEntry* pw = ts.get(prefix + ".weight");
    const std::string sname = ts.has(prefix + ".weight_scale_inv") ? (prefix + ".weight_scale_inv")
                            : (ts.has(prefix + ".qscale_weight")   ? (prefix + ".qscale_weight")
                            : (ts.has(prefix + ".weight_scale")    ? (prefix + ".weight_scale")
                            : (ts.has(prefix + ".scales")          ? (prefix + ".scales") : "")));
    const TensorEntry* ps = sname.empty() ? nullptr : ts.get(sname);
    if (pw && ps && !ts.has(prefix + ".biases") &&
        (pw->dtype == "F8_E4M3" || pw->dtype == "U8") &&
        (ps->dtype == "U8" || ps->dtype == "F8_E8M0") &&
        pw->shape.size() == 2 && ps->shape.size() == 2 &&
        pw->shape[0] >= static_cast<uint64_t>(r_start) + r_count &&
        pw->shape[1] == full_K &&
        ps->shape[0] >= static_cast<uint64_t>(r_start) + r_count &&
        ps->shape[1] * 32ULL == full_K &&
        (c_start % 32u) == 0u && (c_count % 32u) == 0u)
    {
        const uint32_t full_g = full_K >> 5u;
        const uint32_t loc_g  = c_count >> 5u;
        const uint32_t g_off  = c_start >> 5u;
        std::vector<uint8_t> hw(static_cast<size_t>(r_count) * c_count);
        std::vector<uint8_t> hs(static_cast<size_t>(r_count) * loc_g);

        if (c_start == 0u && c_count == full_K) {
            ts.read_named(prefix + ".weight", static_cast<uint64_t>(r_start) * full_K, hw.data(), hw.size());
            ts.read_named(sname, static_cast<uint64_t>(r_start) * full_g, hs.data(), hs.size());
        } else {
            std::vector<uint8_t> rw(static_cast<size_t>(r_count) * full_K);
            std::vector<uint8_t> rs(static_cast<size_t>(r_count) * full_g);
            ts.read_named(prefix + ".weight", static_cast<uint64_t>(r_start) * full_K, rw.data(), rw.size());
            ts.read_named(sname, static_cast<uint64_t>(r_start) * full_g, rs.data(), rs.size());
            for (uint32_t r = 0u; r < r_count; ++r) {
                memcpy(hw.data() + static_cast<size_t>(r) * c_count, rw.data() + static_cast<size_t>(r) * full_K + c_start, c_count);
                memcpy(hs.data() + static_cast<size_t>(r) * loc_g,   rs.data() + static_cast<size_t>(r) * full_g + g_off, loc_g);
            }
        }
        out.kind = MAT_MXFP8;
        out.N = r_count;
        out.K = c_count;
        out.gs = 32u;
        if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess || cudaMalloc(&out.d_s, hs.size()) != cudaSuccess) {
            out.free_gpu();
            return false;
        }
        cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
        out.bytes = hw.size() + hs.size();
        tot_bytes += out.bytes;
        if (allow_bias && ts.has(prefix + ".bias")) {
            load_vec_f32(ts, prefix + ".bias", &out.d_bias, nullptr, &tot_bytes, r_start, r_count);
        }
        (void)full_N;
        return true;
    }

    return load_matrix(ts, prefix, r_count, full_K, 0u, 0u, 1u, weight_mode, out, tot_bytes,
                       allow_bias, r_start, {}, c_start, c_count);
}

/* Load 3D stacked MXFP4 projection [E, N_full, K/2] U8 or [E, N_full, K/8] U32 + UE8M0 [E, N_full, K/32] U8 */
static inline bool m5_load_mxfp4_3d_proj(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full,
    M5MoeMxfp4Proj& out,
    uint64_t& tot_bytes)
{
    out = M5MoeMxfp4Proj{};
    if (prefix.empty() || e_count == 0u || r_count == 0u || (k_full & 31u) != 0u) return false;

    const std::string wname = ts.has(prefix + ".weight_packed") ? (prefix + ".weight_packed")
                            : (ts.has(prefix + ".weight")       ? (prefix + ".weight") : "");
    const std::string sname = ts.has(prefix + ".weight_scale")     ? (prefix + ".weight_scale")
                            : (ts.has(prefix + ".weight_scale_inv")? (prefix + ".weight_scale_inv")
                            : (ts.has(prefix + ".scales")          ? (prefix + ".scales") : ""));
    if (wname.empty() || sname.empty() || ts.has(prefix + ".biases")) return false;

    const TensorEntry* pw = ts.get(wname);
    const TensorEntry* ps = ts.get(sname);
    if (!pw || !ps || pw->shape.size() != 3 || ps->shape.size() != 3) return false;
    if (ps->dtype != "U8" && ps->dtype != "F8_E8M0") return false;
    const bool is_u8_packed  = (pw->dtype == "U8"  && pw->shape[2] * 2ULL == k_full);
    const bool is_u32_packed = (pw->dtype == "U32" && pw->shape[2] * 8ULL == k_full);
    if (!is_u8_packed && !is_u32_packed) return false;
    if (ps->shape[2] * 32ULL != k_full) return false;
    if (pw->shape[0] < static_cast<uint64_t>(e_start) + e_count ||
        pw->shape[1] < static_cast<uint64_t>(r_start) + r_count ||
        ps->shape[0] < static_cast<uint64_t>(e_start) + e_count ||
        ps->shape[1] < static_cast<uint64_t>(r_start) + r_count) return false;

    const uint32_t row_w_bytes = k_full >> 1u;
    const uint32_t row_s_bytes = k_full >> 5u;
    const uint32_t wpr_u32     = k_full >> 3u;
    std::vector<uint32_t> hw(static_cast<size_t>(e_count) * r_count * wpr_u32);
    std::vector<uint8_t>  hs(static_cast<size_t>(e_count) * r_count * row_s_bytes);

    if (r_start == 0u && r_count == n_full && pw->shape[1] == n_full) {
        ts.read_named(wname, static_cast<uint64_t>(e_start) * n_full * row_w_bytes, hw.data(), hw.size() * 4ULL);
        ts.read_named(sname, static_cast<uint64_t>(e_start) * n_full * row_s_bytes, hs.data(), hs.size());
    } else {
        const uint64_t disk_n = pw->shape[1];
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const uint64_t eg = static_cast<uint64_t>(e_start + ei);
            ts.read_named(wname, (eg * disk_n + r_start) * row_w_bytes,
                          hw.data() + static_cast<size_t>(ei) * r_count * wpr_u32,
                          static_cast<size_t>(r_count) * row_w_bytes);
            ts.read_named(sname, (eg * disk_n + r_start) * row_s_bytes,
                          hs.data() + static_cast<size_t>(ei) * r_count * row_s_bytes,
                          static_cast<size_t>(r_count) * row_s_bytes);
        }
    }

    uint32_t* d_w = nullptr;
    uint8_t*  d_s = nullptr;
    if (cudaMalloc(&d_w, hw.size() * 4ULL) != cudaSuccess ||
        cudaMalloc(&d_s, hs.size()) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        return false;
    }
    cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(),        cudaMemcpyHostToDevice);
    tot_bytes += hw.size() * 4ULL + hs.size();

    out.E = e_count;
    out.N = r_count;
    out.K = k_full;
    out.row_offset = 0u;
    out.stride_n   = r_count;
    out.d_w = d_w;
    out.d_s = d_s;
    return true;
}

/* Pack per-expert MXFP4 (`experts.{e}.{proj}.{weight/weight_packed, scales/weight_scale}`) into 3D M5MoeMxfp4Proj */
static inline bool m5_load_mxfp4_per_expert(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    M5MoeMxfp4Proj& out,
    uint64_t& tot_bytes)
{
    out = M5MoeMxfp4Proj{};
    if (e_count == 0u || (k_full & 31u) != 0u) return false;
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const std::string wtail = ts.has(p0 + ".weight_packed") ? ".weight_packed" : ".weight";
    const std::string stail = ts.has(p0 + ".weight_scale")  ? ".weight_scale"
                            : (ts.has(p0 + ".scales")       ? ".scales" : "");
    if (stail.empty() || !ts.has(p0 + wtail) || ts.has(p0 + ".biases")) return false;
    const TensorEntry* pw0 = ts.get(p0 + wtail);
    const TensorEntry* ps0 = ts.get(p0 + stail);
    if (!pw0 || !ps0 || pw0->shape.size() != 2 || ps0->shape.size() != 2) return false;
    if (ps0->dtype != "U8" && ps0->dtype != "F8_E8M0") return false;
    const bool is_u8  = (pw0->dtype == "U8"  && pw0->shape[1] * 2ULL == k_full);
    const bool is_u32 = (pw0->dtype == "U32" && pw0->shape[1] * 8ULL == k_full);
    if ((!is_u8 && !is_u32) || ps0->shape[1] * 32ULL != k_full || pw0->shape[0] != n_full) return false;

    const uint32_t row_w_bytes = k_full >> 1u;
    const uint32_t row_s_bytes = k_full >> 5u;
    const uint32_t wpr_u32     = k_full >> 3u;
    std::vector<uint32_t> hw(static_cast<size_t>(e_count) * n_full * wpr_u32);
    std::vector<uint8_t>  hs(static_cast<size_t>(e_count) * n_full * row_s_bytes);

    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* pw = ts.get(ep + wtail);
        const TensorEntry* ps = ts.get(ep + stail);
        if (!pw || !ps) return false;
        return frontier_dio_read_entry(dio, use_dio, pw, 0u,
                   hw.data() + static_cast<size_t>(ei) * n_full * wpr_u32, static_cast<size_t>(n_full) * row_w_bytes) &&
               frontier_dio_read_entry(dio, use_dio, ps, 0u,
                   hs.data() + static_cast<size_t>(ei) * n_full * row_s_bytes, static_cast<size_t>(n_full) * row_s_bytes);
    });
    if (!ok) return false;

    uint32_t* d_w = nullptr;
    uint8_t*  d_s = nullptr;
    if (cudaMalloc(&d_w, hw.size() * 4ULL) != cudaSuccess || cudaMalloc(&d_s, hs.size()) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        return false;
    }
    cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(),        cudaMemcpyHostToDevice);
    tot_bytes += hw.size() * 4ULL + hs.size();

    out.E = e_count;
    out.N = n_full;
    out.K = k_full;
    out.row_offset = 0u;
    out.stride_n   = n_full;
    out.d_w = d_w;
    out.d_s = d_s;
    return true;
}

/* Load 3D stacked or per-expert BF16/F16/F32 MoE weights into contiguous M5MoeBf16Proj [E, N, K] BF16 */
static inline bool m5_load_bf16_3d_proj(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full,
    M5MoeBf16Proj& out,
    uint64_t& tot_bytes)
{
    out = M5MoeBf16Proj{};
    const TensorEntry* pw = ts.get(prefix + ".weight");
    if (!pw || pw->shape.size() != 3) return false;
    if (pw->dtype != "BF16" && pw->dtype != "F16" && pw->dtype != "F32") return false;
    if (pw->shape[0] < static_cast<uint64_t>(e_start) + e_count ||
        pw->shape[1] < static_cast<uint64_t>(r_start) + r_count ||
        pw->shape[2] != k_full) return false;

    const size_t elem_b = (pw->dtype == "F32") ? 4u : 2u;
    std::vector<uint16_t> hbf(static_cast<size_t>(e_count) * r_count * k_full);
    const uint64_t disk_n = pw->shape[1];
    std::vector<uint8_t> raw(static_cast<size_t>(r_count) * k_full * elem_b);
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const uint64_t off = (static_cast<uint64_t>(e_start + ei) * disk_n + r_start) * k_full * elem_b;
        ts.read_named(prefix + ".weight", off, raw.data(), raw.size());
        uint16_t* dst = hbf.data() + static_cast<size_t>(ei) * r_count * k_full;
        if (pw->dtype == "BF16") {
            memcpy(dst, raw.data(), static_cast<size_t>(r_count) * k_full * 2ULL);
        } else {
            const size_t cnt = static_cast<size_t>(r_count) * k_full;
            for (size_t i = 0u; i < cnt; ++i) dst[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), pw->dtype, i));
        }
    }

    __nv_bfloat16* d_w = nullptr;
    if (cudaMalloc(&d_w, hbf.size() * 2ULL) != cudaSuccess) return false;
    cudaMemcpy(d_w, hbf.data(), hbf.size() * 2ULL, cudaMemcpyHostToDevice);
    tot_bytes += hbf.size() * 2ULL;

    out.E = e_count; out.N = r_count; out.K = k_full;
    out.row_offset = 0u; out.stride_n = r_count;
    out.d_w = d_w;
    (void)n_full;
    return true;
}

static inline bool m5_load_bf16_per_expert(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    M5MoeBf16Proj& out,
    uint64_t& tot_bytes)
{
    out = M5MoeBf16Proj{};
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name + ".weight";
    const TensorEntry* pw0 = ts.get(p0);
    if (!pw0 || pw0->shape.size() != 2 || pw0->shape[0] != n_full || pw0->shape[1] != k_full) return false;
    if (pw0->dtype != "BF16" && pw0->dtype != "F16" && pw0->dtype != "F32") return false;
    if (ts.has(experts_prefix + "." + std::to_string(e_start) + "." + proj_name + ".scales") ||
        ts.has(experts_prefix + "." + std::to_string(e_start) + "." + proj_name + ".weight_scale")) return false;

    const size_t elem_b = (pw0->dtype == "F32") ? 4u : 2u;
    std::vector<uint16_t> hbf(static_cast<size_t>(e_count) * n_full * k_full);
    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        const std::string wname = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name + ".weight";
        const TensorEntry* pw = ts.get(wname);
        if (!pw) return false;
        uint16_t* dst = hbf.data() + static_cast<size_t>(ei) * n_full * k_full;
        if (pw->dtype == "BF16") {
            return frontier_dio_read_entry(dio, use_dio, pw, 0u, dst, static_cast<size_t>(n_full) * k_full * 2ULL);
        }
        std::vector<uint8_t> raw(static_cast<size_t>(n_full) * k_full * elem_b);
        if (!frontier_dio_read_entry(dio, use_dio, pw, 0u, raw.data(), raw.size())) return false;
        const size_t cnt = static_cast<size_t>(n_full) * k_full;
        for (size_t i = 0u; i < cnt; ++i) dst[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), pw->dtype, i));
        return true;
    });
    if (!ok) return false;

    __nv_bfloat16* d_w = nullptr;
    if (cudaMalloc(&d_w, hbf.size() * 2ULL) != cudaSuccess) return false;
    cudaMemcpy(d_w, hbf.data(), hbf.size() * 2ULL, cudaMemcpyHostToDevice);
    tot_bytes += hbf.size() * 2ULL;

    out.E = e_count; out.N = n_full; out.K = k_full;
    out.row_offset = 0u; out.stride_n = n_full;
    out.d_w = d_w;
    return true;
}

/* Load 3D stacked or per-expert FP8_UE8M0 (`MOE3D_MXFP8`) into Moe3DProj */
static inline bool m5_load_mxfp8_3d_proj(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    Moe3DProj& out,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    if ((k_full & 31u) != 0u) return false;
    const TensorEntry* pw = ts.get(prefix + ".weight");
    const std::string sname = ts.has(prefix + ".weight_scale_inv") ? (prefix + ".weight_scale_inv")
                            : (ts.has(prefix + ".weight_scale")    ? (prefix + ".weight_scale")
                            : (ts.has(prefix + ".scales")          ? (prefix + ".scales") : ""));
    const TensorEntry* ps = sname.empty() ? nullptr : ts.get(sname);
    if (!pw || !ps || pw->shape.size() != 3 || ps->shape.size() != 3) return false;
    if ((pw->dtype != "F8_E4M3" && pw->dtype != "U8") || (ps->dtype != "U8" && ps->dtype != "F8_E8M0")) return false;
    if (pw->shape[2] != k_full || ps->shape[2] * 32ULL != k_full) return false;
    if (pw->shape[0] < static_cast<uint64_t>(e_start) + e_count || pw->shape[1] < n_full) return false;

    const uint32_t gpr = k_full >> 5u;
    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * n_full * k_full);
    std::vector<uint8_t> hs(static_cast<size_t>(e_count) * n_full * gpr);
    ts.read_named(prefix + ".weight", static_cast<uint64_t>(e_start) * n_full * k_full, hw.data(), hw.size());
    ts.read_named(sname, static_cast<uint64_t>(e_start) * n_full * gpr, hs.data(), hs.size());

    void *d_w = nullptr, *d_s = nullptr;
    if (cudaMalloc(&d_w, hw.size()) != cudaSuccess || cudaMalloc(&d_s, hs.size()) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        return false;
    }
    cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
    tot_bytes += hw.size() + hs.size();

    out.kind = MOE3D_MXFP8;
    out.E = e_count; out.N = n_full; out.K = k_full;
    out.bits = 8u; out.gs = 32u; out.wpr = k_full;
    out.d_w = d_w; out.d_s = d_s; out.row_offset = 0u; out.stride_n = n_full;
    return true;
}

/* Pack per-expert MLX/JANG Affine (`experts.{e}.{proj}.{weight,scales,biases}`) into 3D MOE3D_AFFINE */
static inline bool m5_load_affine_per_expert(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    Moe3DProj& out,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    if (!ts.has(p0 + ".weight") || !ts.has(p0 + ".scales") || !ts.has(p0 + ".biases")) return false;
    const TensorEntry* pw0 = ts.get(p0 + ".weight");
    const TensorEntry* ps0 = ts.get(p0 + ".scales");
    const TensorEntry* pb0 = ts.get(p0 + ".biases");
    if (!pw0 || !ps0 || !pb0 || pw0->dtype != "U32" || pw0->shape.size() != 2 || ps0->shape.size() != 2) return false;
    if (pw0->shape[0] != n_full || ps0->shape[0] != n_full) return false;

    const uint32_t wpr  = static_cast<uint32_t>(pw0->shape[1]);
    const uint32_t gpr  = static_cast<uint32_t>(ps0->shape[1]);
    if (wpr == 0u || gpr == 0u || (k_full % gpr) != 0u) return false;
    const uint32_t bits = (wpr * 32u) / k_full;
    const uint32_t gs   = k_full / gpr;
    if (bits == 0u || bits > 8u) return false;
    const size_t se = (ps0->dtype == "F32") ? 4u : 2u;
    const size_t be = (pb0->dtype == "F32") ? 4u : 2u;

    std::vector<uint32_t> hw(static_cast<size_t>(e_count) * n_full * wpr);
    std::vector<uint16_t> hs(static_cast<size_t>(e_count) * n_full * gpr);
    std::vector<uint16_t> hb(static_cast<size_t>(e_count) * n_full * gpr);

    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* pw = ts.get(ep + ".weight");
        const TensorEntry* ps = ts.get(ep + ".scales");
        const TensorEntry* pb = ts.get(ep + ".biases");
        if (!pw || !ps || !pb) return false;
        if (!frontier_dio_read_entry(dio, use_dio, pw, 0u,
                hw.data() + static_cast<size_t>(ei) * n_full * wpr, static_cast<size_t>(n_full) * wpr * 4ULL)) return false;
        uint16_t* ds = hs.data() + static_cast<size_t>(ei) * n_full * gpr;
        uint16_t* db = hb.data() + static_cast<size_t>(ei) * n_full * gpr;
        if (ps->dtype == "BF16" && pb->dtype == "BF16") {
            return frontier_dio_read_entry(dio, use_dio, ps, 0u, ds, static_cast<size_t>(n_full) * gpr * 2ULL) &&
                   frontier_dio_read_entry(dio, use_dio, pb, 0u, db, static_cast<size_t>(n_full) * gpr * 2ULL);
        }
        std::vector<uint8_t> rs(static_cast<size_t>(n_full) * gpr * se);
        std::vector<uint8_t> rb(static_cast<size_t>(n_full) * gpr * be);
        if (!frontier_dio_read_entry(dio, use_dio, ps, 0u, rs.data(), rs.size()) ||
            !frontier_dio_read_entry(dio, use_dio, pb, 0u, rb.data(), rb.size())) return false;
        const size_t cnt = static_cast<size_t>(n_full) * gpr;
        for (size_t i = 0u; i < cnt; ++i) {
            ds[i] = host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, i));
            db[i] = host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, i));
        }
        return true;
    });
    if (!ok) return false;

    void *d_w = nullptr, *d_s = nullptr, *d_b = nullptr;
    if (cudaMalloc(&d_w, hw.size() * 4ULL) != cudaSuccess ||
        cudaMalloc(&d_s, hs.size() * 2ULL) != cudaSuccess ||
        cudaMalloc(&d_b, hb.size() * 2ULL) != cudaSuccess) {
        if (d_w) cudaFree(d_w); if (d_s) cudaFree(d_s); if (d_b) cudaFree(d_b);
        return false;
    }
    cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
    tot_bytes += hw.size() * 4ULL + hs.size() * 2ULL + hb.size() * 2ULL;

    out.kind = MOE3D_AFFINE;
    out.E = e_count; out.N = n_full; out.K = k_full;
    out.bits = bits; out.gs = gs; out.wpr = wpr;
    out.d_w = d_w; out.d_s = d_s; out.d_b = d_b;
    out.row_offset = 0u; out.stride_n = n_full;
    return true;
}

} // namespace bloodengine::spark::mistral5_rt

/* ============================================================================
 * Mistral5Runtime — Complete Frontier Runtime for Mistral-5 (Nano 95B & Flash 422B)
 * ============================================================================ */
struct Mistral5Runtime {
    using NodeKind     = bloodengine::spark::mistral5_rt::M5NodeKind;
    using ExpertFormat = bloodengine::spark::mistral5_rt::M5ExpertFormat;

    struct WideResConn {
        float* d_read_logit      = nullptr; /* [S] */
        float* d_write_logit     = nullptr; /* [S] */
        float* d_retention_logit = nullptr; /* [S] */

        void free_gpu() {
            if (d_read_logit)      { cudaFree(d_read_logit);      d_read_logit = nullptr; }
            if (d_write_logit)     { cudaFree(d_write_logit);     d_write_logit = nullptr; }
            if (d_retention_logit) { cudaFree(d_retention_logit); d_retention_logit = nullptr; }
        }
    };

    struct Node {
        NodeKind kind = bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN;
        uint32_t layer_idx = 0u;
        bool     use_plain_residual = false; /* Single-stream residual (e.g. mtp_layers.0) */
        WideResConn conn{};
        float* d_norm = nullptr; /* [dim] */

        /* Paired Shortcut MoE capture (captured from pre-mixer state BEFORE mixer writes!) */
        bool   has_shortcut_capture  = false;
        float* d_shortcut_read_logit = nullptr; /* [S] nullable when plain residual */
        float* d_shortcut_pre_norm   = nullptr; /* [dim] */

        /* 'M': Linear Attention (Gated DeltaProduct / GDN / KDA) */
        BeMatrix lin_wq, lin_wk, lin_wv, lin_w_beta, lin_w_decay, lin_wo_gate, lin_wo;
        float* d_q_conv_w = nullptr; float* d_k_conv_w = nullptr; float* d_v_conv_w = nullptr;
        float* d_q_conv_b = nullptr; float* d_k_conv_b = nullptr; float* d_v_conv_b = nullptr;
        float* d_a_log    = nullptr; float* d_dt_bias  = nullptr; float* d_o_norm   = nullptr;
        float* d_q_conv_st = nullptr; float* d_k_conv_st = nullptr; float* d_v_conv_st = nullptr;
        float* d_ssm_st    = nullptr; /* [lin_hv_loc, lin_dk, lin_dv] */
        float* d_snap_qc   = nullptr; float* d_snap_kc   = nullptr; float* d_snap_vc   = nullptr;
        float* d_snap_ssm  = nullptr;
        uint32_t lin_hk_loc = 0u, lin_hv_loc = 0u, lin_dk = 0u, lin_dv = 0u, lin_conv_k = 4u;
        uint32_t lin_num_householder = 1u;
        float    lin_decay_lower_bound = 0.0f;
        bool lin_decay_per_channel = false;
        bool lin_o_norm_per_head   = false;
        bool lin_norm_before_gate  = true;
        bool lin_gate_sigmoid      = false;
        bool lin_needs_allreduce   = false;

        /* '*': Full Sparse Attention (NoPE, MQA n_kv_heads=1, HD=256, FP8/BF16 KV + FP8 DSA Indexer) */
        BeMatrix attn_wq, attn_wk, attn_wv, attn_wo;
        float* d_q_norm = nullptr; float* d_k_norm = nullptr;
        uint8_t*       d_k_fp8  = nullptr; float* d_k_sc = nullptr;
        uint8_t*       d_v_fp8  = nullptr; float* d_v_sc = nullptr;
        __nv_bfloat16* d_k_bf16 = nullptr; __nv_bfloat16* d_v_bf16 = nullptr;
        bool attn_needs_allreduce = false;

        /* DSA Indexer weights & FP8 key cache */
        bool     has_indexer = false;
        float*   d_idx_q_in_norm   = nullptr;
        float*   d_idx_q_in_norm_b = nullptr;
        float*   d_idx_k_norm_w    = nullptr;
        float*   d_idx_k_norm_b    = nullptr;
        float    idx_norm_eps      = 1e-6f;
        float    idx_weights_scale = 1.0f;
        BeMatrix idx_wq_b, idx_wk, idx_weights_proj;
        uint8_t* d_idx_k_fp8 = nullptr;
        float*   d_idx_k_sc  = nullptr;

        /* '-': Dense MLP (SwiGLU or non-gated clamped squared ReLU) */
        BeMatrix mlp_gate, mlp_up, mlp_down;
        bool mlp_is_relu2        = false;
        bool mlp_needs_allreduce = false;

        /* 'E': Latent MoE (Shortcut or Sequential, SwiGLU or clamped squared ReLU) */
        BeMatrix moe_router;
        float*   d_lb_bias       = nullptr; /* [E] */
        BeMatrix latent_down_proj, latent_up_proj;
        float*   d_latent_norm   = nullptr; /* [L_lat] */
        bool     has_latent              = false;
        bool     latent_norm_post_expert = false; /* true: routed_expert_norm AFTER experts, BEFORE up_proj */
        bool     uses_shortcut_in        = false; /* true: router & down_proj consume pre-mixer d_shortcut_in */
        bool     exp_is_relu2            = false; /* true: non-gated 2-matrix w1 -> clamped_relu2 -> w2 */
        uint32_t lat_col_off     = 0u;
        uint32_t lat_col_loc     = 0u;
        bool     lat_up_sharded  = false;

        ExpertFormat exp_fmt = bloodengine::spark::mistral5_rt::M5_EXP_NONE;
        bool exp_shared_gu = false;
        bloodengine::spark::mistral5::M5MoeMxfp4Proj mxfp4_gate{}, mxfp4_up{}, mxfp4_down{};
        bloodengine::spark::mistral5::M5MoeBf16Proj  bf16_gate{},  bf16_up{},  bf16_down{};
        bloodengine::spark::moe3d::Moe3DProj         moe3d_gate{}, moe3d_up{}, moe3d_down{};
        std::vector<BeMatrix> exp_gate, exp_up, exp_down;

        /* Shared expert (`shortcut_moe_pos1`) */
        bool     has_shared_expert  = false;
        bool     sh_is_relu2        = false;
        BeMatrix sh_gate, sh_up, sh_down;
        bool     sh_needs_allreduce = false;

        void free_gpu() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            conn.free_gpu();
            cf(d_norm);
            cf(d_shortcut_read_logit); cf(d_shortcut_pre_norm);
            lin_wq.free_gpu(); lin_wk.free_gpu(); lin_wv.free_gpu();
            lin_w_beta.free_gpu(); lin_w_decay.free_gpu(); lin_wo_gate.free_gpu(); lin_wo.free_gpu();
            cf(d_q_conv_w); cf(d_k_conv_w); cf(d_v_conv_w);
            cf(d_q_conv_b); cf(d_k_conv_b); cf(d_v_conv_b);
            cf(d_a_log); cf(d_dt_bias); cf(d_o_norm);
            cf(d_q_conv_st); cf(d_k_conv_st); cf(d_v_conv_st); cf(d_ssm_st);
            cf(d_snap_qc); cf(d_snap_kc); cf(d_snap_vc); cf(d_snap_ssm);

            attn_wq.free_gpu(); attn_wk.free_gpu(); attn_wv.free_gpu(); attn_wo.free_gpu();
            cf(d_q_norm); cf(d_k_norm);
            cf(d_k_fp8); cf(d_k_sc); cf(d_v_fp8); cf(d_v_sc); cf(d_k_bf16); cf(d_v_bf16);
            cf(d_idx_q_in_norm); cf(d_idx_q_in_norm_b); cf(d_idx_k_norm_w); cf(d_idx_k_norm_b);
            idx_wq_b.free_gpu(); idx_wk.free_gpu(); idx_weights_proj.free_gpu();
            cf(d_idx_k_fp8); cf(d_idx_k_sc);

            mlp_gate.free_gpu(); mlp_up.free_gpu(); mlp_down.free_gpu();
            moe_router.free_gpu(); cf(d_lb_bias);
            latent_down_proj.free_gpu(); latent_up_proj.free_gpu(); cf(d_latent_norm);

            if (exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_MXFP4) {
                if (mxfp4_gate.d_w) cudaFree(const_cast<uint32_t*>(mxfp4_gate.d_w));
                if (mxfp4_gate.d_s) cudaFree(const_cast<uint8_t*>(mxfp4_gate.d_s));
                if (!exp_shared_gu && !exp_is_relu2) {
                    if (mxfp4_up.d_w) cudaFree(const_cast<uint32_t*>(mxfp4_up.d_w));
                    if (mxfp4_up.d_s) cudaFree(const_cast<uint8_t*>(mxfp4_up.d_s));
                }
                if (mxfp4_down.d_w) cudaFree(const_cast<uint32_t*>(mxfp4_down.d_w));
                if (mxfp4_down.d_s) cudaFree(const_cast<uint8_t*>(mxfp4_down.d_s));
            } else if (exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_BF16) {
                if (bf16_gate.d_w) cudaFree(const_cast<__nv_bfloat16*>(bf16_gate.d_w));
                if (!exp_shared_gu && !exp_is_relu2 && bf16_up.d_w) cudaFree(const_cast<__nv_bfloat16*>(bf16_up.d_w));
                if (bf16_down.d_w) cudaFree(const_cast<__nv_bfloat16*>(bf16_down.d_w));
            } else if (exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_MOE3D) {
                moe3d_gate.free_gpu();
                if (!exp_shared_gu) moe3d_up.free_gpu();
                moe3d_down.free_gpu();
            } else {
                for (auto& m : exp_gate) m.free_gpu();
                for (auto& m : exp_up)   m.free_gpu();
                for (auto& m : exp_down) m.free_gpu();
            }
            exp_gate.clear(); exp_up.clear(); exp_down.clear();
            sh_gate.free_gpu(); sh_up.free_gpu(); sh_down.free_gpu();
        }
    };

    /* Native depth=3 MoE-MTP Head Stage */
    struct MtpStage {
        bool     loaded = false;
        bool     use_plain_residual = false;
        float*   d_enorm = nullptr;
        float*   d_hnorm = nullptr;
        BeMatrix eh_proj; /* [dim, 2*dim] */
        Node     attn_node{};
        bool     has_attn = false;
        Node     ffn_node{};
        bool     has_ffn = false;
        float*   d_out_norm = nullptr;

        void free_gpu() {
            if (d_enorm)    { cudaFree(d_enorm);    d_enorm = nullptr; }
            if (d_hnorm)    { cudaFree(d_hnorm);    d_hnorm = nullptr; }
            if (d_out_norm) { cudaFree(d_out_norm); d_out_norm = nullptr; }
            eh_proj.free_gpu();
            attn_node.free_gpu();
            ffn_node.free_gpu();
            loaded = has_attn = has_ffn = use_plain_residual = false;
        }
    };

    bool     loaded = false;
    uint32_t dim = 3072u, n_layers = 0u, hidden_dim = 12288u;
    uint32_t n_heads = 16u, n_kv_heads = 1u, head_dim = 256u;
    uint32_t vocab_size = 262144u, max_seq = 4096u;
    uint32_t num_residuals = 3u;
    uint32_t wide_res_read_mode  = bloodengine::spark::mistral5::M5_WR_READ_SOFTMAX;
    uint32_t wide_res_write_mode = bloodengine::spark::mistral5::M5_WR_WRITE_SOFTMAX;
    uint32_t wide_res_init_mode  = 0u;
    float    wide_res_max_forget = 0.0f;
    float    rms_eps = 1e-5f;

    /* FFN activation & GDP defaults from params.json */
    bool     ffn_is_squared_relu     = false;
    float    relu2_clamp_scale       = 0.0f;
    uint32_t cfg_gdp_num_householder = 1u;
    uint32_t cfg_gdp_qk_heads        = 0u;
    uint32_t cfg_gdp_v_heads         = 0u;
    uint32_t cfg_gdp_qk_dim          = 0u;
    uint32_t cfg_gdp_v_dim           = 0u;
    bool     cfg_gdp_norm_before_gate = true;
    float    cfg_gdp_decay_lower_bound = 0.0f;

    /* DSA config */
    uint32_t dsa_topk     = 2048u;
    uint32_t dsa_n_heads  = 4u;
    uint32_t dsa_head_dim = 128u;
    float    dsa_norm_eps = 1e-5f;
    bool     dsa_nope     = true;
    bool     dsa_sharing_full = false;
    bool     use_bf16_kv  = false;

    /* Latent MoE config */
    uint32_t moe_num_experts   = 512u;
    uint32_t moe_top_k         = 10u;
    uint32_t moe_exp_hidden    = 4096u;
    uint32_t moe_latent_dim    = 768u;
    uint32_t moe_shared_hidden = 4096u;
    uint32_t moe_num_shared    = 1u;
    float    moe_routed_scale  = 3.16f;
    bool     moe_bias_on_logits = false;
    bool     shortcut_moe_pos1 = true;

    /* TP/EP sharding descriptors (1x / 2x / 3x / 4x Sparks) */
    uint32_t tp_rank = 0u, tp_ws = 1u;
    uint32_t q_head_start = 0u, q_heads_loc = 16u;
    uint32_t ep_start = 0u, ep_count = 512u;
    uint32_t mlp_start = 0u, mlp_loc = 12288u;
    uint32_t sh_start = 0u, sh_loc = 4096u;

    /* Model nodes & final output wide-residual connection */
    std::vector<Node> nodes;
    WideResConn output_conn{};

    /* Native depth=3 MoE-MTP (per-step stages OR repeated single physical layer `mtp_layers.0`) */
    uint32_t mtp_depth = 0u;
    bool     mtp_repeated_layer = false;
    bool     mtp_bf16_kv = false;
    float    mtp_dsa_norm_eps = 1e-6f;
    std::vector<MtpStage> mtp_stages;
    float*   d_last_h       = nullptr; /* [dim] cached last trunk hidden state */
    bool     has_last_h     = false;
    uint32_t last_h_pos     = 0u;
    float*   d_mtp_emb      = nullptr; /* [mtp_buf_m_cap, dim] */
    float*   d_mtp_cat      = nullptr; /* [mtp_buf_m_cap, 2*dim] */
    float*   d_mtp_h        = nullptr; /* [mtp_buf_m_cap, dim] */
    float*   d_mtp_R        = nullptr; /* [num_residuals * dim] */
    int32_t* d_mtp_tok      = nullptr; /* [16] */
    float*   d_mtp_sync_h   = nullptr; /* [4, dim] */
    uint32_t mtp_buf_m_cap  = 0u;
    float*   d_mtp_hist_h   = nullptr; /* [mtp_hist_cap, dim] lazy trunk norm history for MTP KV sync */
    int32_t* d_mtp_hist_ids = nullptr; /* [mtp_hist_cap] */
    uint32_t mtp_hist_cap   = 0u;
    uint32_t mtp_hist_len   = 0u;
    uint32_t mtp_kv_pos     = 0u;
    bool     spec_snap_ready = false;

    /* Runtime scratch buffers (zero per-step cudaMalloc after warmup / graph prealloc!) */
    uint32_t scratch_m_cap  = 0u;
    float*   d_R            = nullptr; /* [M, num_residuals, dim] */
    float*   d_x_mix        = nullptr; /* [M, dim] */
    float*   d_shortcut_in  = nullptr; /* [M, dim] pre-mixer shortcut MoE input */
    float*   d_sub_out      = nullptr; /* [M, dim] */
    float*   d_sh_out       = nullptr; /* [M, dim] */
    float*   d_lin_q        = nullptr; /* [M, max_lin_q] */
    float*   d_lin_k        = nullptr; /* [M, max_lin_k] */
    float*   d_lin_v        = nullptr; /* [M, max_lin_v] */
    float*   d_lin_qkv      = nullptr; /* [M, max_lin_q + max_lin_k + max_lin_v] */
    float*   d_lin_beta     = nullptr; /* [M, max_lin_b] */
    float*   d_lin_decay    = nullptr; /* [M, max_lin_dec] */
    float*   d_lin_gate     = nullptr; /* [M, max_lin_o] */
    float*   d_lin_y        = nullptr; /* [M, max_lin_o] */
    float*   d_attn_q       = nullptr; /* [M, q_heads_loc * head_dim] */
    float*   d_attn_k       = nullptr; /* [M, n_kv_heads * head_dim] */
    float*   d_attn_v       = nullptr; /* [M, n_kv_heads * head_dim] */
    float*   d_attn_o       = nullptr; /* [M, q_heads_loc * head_dim] */
    float*   d_attn_partial = nullptr; /* [16, q_heads_loc, 8, 2 + head_dim] */
    float*   d_idx_q_in     = nullptr; /* [M, dim] */
    float*   d_idx_q        = nullptr; /* [M, dsa_n_heads * dsa_head_dim] */
    float*   d_idx_k        = nullptr; /* [M, dsa_head_dim] */
    float*   d_idx_w        = nullptr; /* [M, dsa_n_heads] */
    float*   d_idx_scores   = nullptr; /* [M, idx_score_stride] */
    int32_t* d_idx_topk     = nullptr; /* [M, dsa_topk] */
    size_t   idx_scores_cap = 0u;
    size_t   idx_topk_cap   = 0u;

    float*   d_lat_in       = nullptr; /* [M, moe_latent_dim] */
    float*   d_lat_norm     = nullptr; /* [M, moe_latent_dim] */
    float*   d_lat_out      = nullptr; /* [M, moe_latent_dim] */
    float*   d_lat_slice    = nullptr; /* [M, moe_latent_dim] */
    uint32_t max_lin_q = 0u, max_lin_k = 0u, max_lin_v = 0u, max_lin_b = 0u, max_lin_dec = 0u, max_lin_o = 0u;

    /* Shared WY-64 TC prefill scratch + MoE scratches */
    bloodengine::spark::hybrids::SparkGdnWy64Scratch wy64_sc{};
    bloodengine::spark::mistral5::M5MoeScratch       m5_moe_sc{};
    bloodengine::spark::moe3d::Moe3DScratch          moe3d_sc{};
    size_t cap_m3_rg = 0u, cap_m3_ru = 0u, cap_m3_act = 0u, cap_m3_ar = 0u, cap_m3_ut = 0u, cap_m3_ids = 0u;

    /* Dynamic-Pos CUDA Graphs for M=1..16 (lg: 0=no-logits, 1=full-logits, 2=cert-head, 3=verify-snap) */
    static constexpr uint32_t kMaxGraphM    = 16u;
    static constexpr uint32_t kMaxSpecSlots = 4u;
    int32_t*        d_graph_pos = nullptr; /* [1] */
    int32_t*        h_pos_pin   = nullptr; /* [1] */
    cudaGraph_t     graphs[kMaxGraphM + 1u][4]{};
    cudaGraphExec_t graph_execs[kMaxGraphM + 1u][4]{};
    uint64_t        graph_launches[kMaxGraphM + 1u][4]{};
    const int32_t*  graph_ids_ptr[kMaxGraphM + 1u][4]{};
    uint32_t        graph_hits[kMaxGraphM + 1u][4]{};
    bool            graph_ready[kMaxGraphM + 1u][4]{};
    bool            graph_eligible = false;
    uint32_t        graph_scratch_rows = kMaxGraphM;

    bool has_native_spec() const { return loaded && mtp_depth > 0u && !mtp_stages.empty(); }

    void destroy_graphs() {
        for (uint32_t m = 0u; m <= kMaxGraphM; ++m) {
            for (uint32_t lg = 0u; lg < 4u; ++lg) {
                if (graph_ready[m][lg]) {
                    cudaGraphExecDestroy(graph_execs[m][lg]);
                    cudaGraphDestroy(graphs[m][lg]);
                }
                graph_ready[m][lg]    = false;
                graph_hits[m][lg]     = 0u;
                graph_launches[m][lg] = 0u;
                graph_ids_ptr[m][lg]  = nullptr;
            }
        }
    }

    bool ensure_scratch(uint32_t M) {
        const uint32_t m_need = (M <= 16u) ? 16u : ((M + 15u) & ~15u);
        auto realloc_f = [](float*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            if (elems == 0u) return true;
            return cudaMalloc(&p, elems * sizeof(float)) == cudaSuccess;
        };
        if (m_need > scratch_m_cap) {
            destroy_graphs();
            bool ok = true;
            ok = ok && realloc_f(d_R,           static_cast<size_t>(m_need) * num_residuals * dim);
            ok = ok && realloc_f(d_x_mix,       static_cast<size_t>(m_need) * dim);
            ok = ok && realloc_f(d_shortcut_in, static_cast<size_t>(m_need) * dim);
            ok = ok && realloc_f(d_sub_out,     static_cast<size_t>(m_need) * dim);
            ok = ok && realloc_f(d_sh_out,      static_cast<size_t>(m_need) * dim);
            if (max_lin_q > 0u || max_lin_v > 0u) {
                ok = ok && realloc_f(d_lin_q,     static_cast<size_t>(m_need) * std::max(max_lin_q, 1u));
                ok = ok && realloc_f(d_lin_k,     static_cast<size_t>(m_need) * std::max(max_lin_k, 1u));
                ok = ok && realloc_f(d_lin_v,     static_cast<size_t>(m_need) * std::max(max_lin_v, 1u));
                ok = ok && realloc_f(d_lin_qkv,   static_cast<size_t>(m_need) * (max_lin_q + max_lin_k + max_lin_v));
                ok = ok && realloc_f(d_lin_beta,  static_cast<size_t>(m_need) * std::max(max_lin_b, 1u));
                ok = ok && realloc_f(d_lin_decay, static_cast<size_t>(m_need) * std::max(max_lin_dec, 1u));
                ok = ok && realloc_f(d_lin_gate,  static_cast<size_t>(m_need) * std::max(max_lin_o, 1u));
                ok = ok && realloc_f(d_lin_y,     static_cast<size_t>(m_need) * std::max(max_lin_o, 1u));
            }
            ok = ok && realloc_f(d_attn_q, static_cast<size_t>(m_need) * q_heads_loc * head_dim);
            ok = ok && realloc_f(d_attn_k, static_cast<size_t>(m_need) * n_kv_heads * head_dim);
            ok = ok && realloc_f(d_attn_v, static_cast<size_t>(m_need) * n_kv_heads * head_dim);
            ok = ok && realloc_f(d_attn_o, static_cast<size_t>(m_need) * q_heads_loc * head_dim);
            if (!d_attn_partial) {
                ok = ok && realloc_f(d_attn_partial, 16ULL * q_heads_loc * 8ULL * (2u + head_dim));
            }
            ok = ok && realloc_f(d_idx_q_in, static_cast<size_t>(m_need) * dim);
            ok = ok && realloc_f(d_idx_q,    static_cast<size_t>(m_need) * dsa_n_heads * dsa_head_dim);
            ok = ok && realloc_f(d_idx_k,    static_cast<size_t>(m_need) * dsa_head_dim);
            ok = ok && realloc_f(d_idx_w,    static_cast<size_t>(m_need) * dsa_n_heads);
            if (moe_latent_dim > 0u) {
                ok = ok && realloc_f(d_lat_in,    static_cast<size_t>(m_need) * moe_latent_dim);
                ok = ok && realloc_f(d_lat_norm,  static_cast<size_t>(m_need) * moe_latent_dim);
                ok = ok && realloc_f(d_lat_out,   static_cast<size_t>(m_need) * moe_latent_dim);
                ok = ok && realloc_f(d_lat_slice, static_cast<size_t>(m_need) * moe_latent_dim);
            }
            if (!ok) return false;
            scratch_m_cap = m_need;
        }
        return true;
    }

    bool ensure_dsa_buffers(uint32_t M, uint32_t score_stride) {
        const size_t need_sc = static_cast<size_t>(M) * score_stride;
        if (need_sc > idx_scores_cap) {
            destroy_graphs();
            if (d_idx_scores) { cudaFree(d_idx_scores); d_idx_scores = nullptr; }
            if (cudaMalloc(&d_idx_scores, need_sc * sizeof(float)) != cudaSuccess) return false;
            idx_scores_cap = need_sc;
        }
        const size_t need_tk = static_cast<size_t>(M) * dsa_topk;
        if (need_tk > idx_topk_cap) {
            destroy_graphs();
            if (d_idx_topk) { cudaFree(d_idx_topk); d_idx_topk = nullptr; }
            if (cudaMalloc(&d_idx_topk, need_tk * sizeof(int32_t)) != cudaSuccess) return false;
            idx_topk_cap = need_tk;
        }
        return true;
    }

    bool load_wide_conn(const TensorStore& ts, const std::vector<std::string>& bases, WideResConn& c, uint64_t& tot_bytes) {
        for (const auto& b : bases) {
            if (ts.has(b + ".reader.read_logit") || ts.has(b + ".writer.write_logit") ||
                ts.has(b + ".read_logit") || ts.has(b + ".write_logit")) {
                const std::string rl = ts.has(b + ".reader.read_logit") ? (b + ".reader.read_logit") : (b + ".read_logit");
                const std::string wl = ts.has(b + ".writer.write_logit") ? (b + ".writer.write_logit") : (b + ".write_logit");
                const std::string dl = ts.has(b + ".writer.discount.retention_logit") ? (b + ".writer.discount.retention_logit")
                                     : (ts.has(b + ".discount.retention_logit") ? (b + ".discount.retention_logit")
                                     : (b + ".retention_logit"));
                if (ts.has(rl)) load_vec_f32(ts, rl, &c.d_read_logit, nullptr, &tot_bytes);
                if (ts.has(wl)) load_vec_f32(ts, wl, &c.d_write_logit, nullptr, &tot_bytes);
                if (ts.has(dl)) load_vec_f32(ts, dl, &c.d_retention_logit, nullptr, &tot_bytes);
                return true;
            }
        }
        return false;
    }

    bool ensure_mtp_buffers(uint32_t M) {
        if (M <= mtp_buf_m_cap) return true;
        const uint32_t m_need = std::max<uint32_t>(M, 16u);
        auto realloc_f = [](float*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            return cudaMalloc(&p, elems * sizeof(float)) == cudaSuccess;
        };
        if (!realloc_f(d_mtp_emb, static_cast<size_t>(m_need) * dim) ||
            !realloc_f(d_mtp_cat, static_cast<size_t>(m_need) * 2u * dim) ||
            !realloc_f(d_mtp_h,   static_cast<size_t>(m_need) * dim)) {
            return false;
        }
        mtp_buf_m_cap = m_need;
        return true;
    }

    bool load_single_node(
        be_engine* e, const TensorStore& ts,
        const std::string& lp, uint32_t layer_idx, NodeKind kind,
        Node& N, uint64_t& tot_bytes, uint64_t& kv_tot,
        bool plain_residual = false, bool force_bf16_kv = false, float override_dsa_eps = 0.0f)
    {
        using namespace bloodengine::spark::mistral5_rt;
        N.kind = kind;
        N.layer_idx = layer_idx;
        N.use_plain_residual = plain_residual;
        const uint32_t wmode = e->opts.weight_mode;

        if (kind == M5_NODE_LINEAR_ATTN || kind == M5_NODE_SPARSE_ATTN) {
            if (!plain_residual) {
                load_wide_conn(ts, { lp + ".attention_connection", lp + ".attn_connection", lp + ".mixer_connection", lp + ".connection" }, N.conn, tot_bytes);
            }
            const std::string nm = m5_find_vec(ts, {
                lp + ".attention_norm.weight", lp + ".input_layernorm.weight",
                lp + ".norm.weight", lp + ".mixer_norm.weight"
            });
            if (!nm.empty()) load_vec_f32(ts, nm, &N.d_norm, nullptr, &tot_bytes, 0u, 0u, dim);
            /* Paired shortcut MoE capture (`shortcut_moe_reader` + `shortcut_moe_pre_norm`) */
            if (ts.has(lp + ".shortcut_moe_pre_norm.weight")) {
                load_vec_f32(ts, lp + ".shortcut_moe_pre_norm.weight", &N.d_shortcut_pre_norm, nullptr, &tot_bytes, 0u, 0u, dim);
                if (!plain_residual && ts.has(lp + ".shortcut_moe_reader.read_logit")) {
                    load_vec_f32(ts, lp + ".shortcut_moe_reader.read_logit", &N.d_shortcut_read_logit, nullptr, &tot_bytes);
                }
                N.has_shortcut_capture = true;
            }
        } else {
            if (!plain_residual) {
                load_wide_conn(ts, { lp + ".ffn_connection", lp + ".moe_connection", lp + ".mlp_connection", lp + ".connection" }, N.conn, tot_bytes);
            }
            const std::string nm = m5_find_vec(ts, {
                lp + ".ffn_norm.weight", lp + ".post_attention_layernorm.weight",
                lp + ".moe_norm.weight", lp + ".input_layernorm.weight", lp + ".norm.weight"
            });
            if (!nm.empty()) load_vec_f32(ts, nm, &N.d_norm, nullptr, &tot_bytes, 0u, 0u, dim);
        }

        if (kind == M5_NODE_LINEAR_ATTN) {
            const std::string ap = m5_find_prefix(ts, { lp + ".attention.wq", lp + ".linear_attn.wq", lp + ".linear_attn.q_proj", lp + ".self_attn.wq", lp + ".self_attn.q_proj" });
            if (ap.empty()) return false;
            const std::string abase = ap.substr(0, ap.rfind('.'));
            const std::string p_wq = m5_find_prefix(ts, { abase + ".wq", abase + ".q_proj" });
            const std::string p_wk = m5_find_prefix(ts, { abase + ".wk", abase + ".k_proj" });
            const std::string p_wv = m5_find_prefix(ts, { abase + ".wv", abase + ".v_proj" });
            const std::string p_wb = m5_find_prefix(ts, { abase + ".w_beta", abase + ".b_proj", abase + ".beta_proj" });
            const std::string p_wd = m5_find_prefix(ts, { abase + ".w_decay", abase + ".a_proj", abase + ".decay_proj" });
            const std::string p_wg = m5_find_prefix(ts, { abase + ".wo_gate", abase + ".g_proj", abase + ".o_gate_proj" });
            const std::string p_wo = m5_find_prefix(ts, { abase + ".wo", abase + ".o_proj", abase + ".out_proj" });
            if (p_wq.empty() || p_wk.empty() || p_wv.empty() || p_wb.empty() || p_wd.empty() || p_wo.empty()) return false;

            /* Infer exact (H_k, D_k, H_v, D_v, H_r=num_householder, decay_per_channel, conv_k) from tensor shapes! */
            auto get_rows = [&](const std::string& p) -> uint32_t {
                const TensorEntry* te = ts.get(p + ".weight");
                if (!te) te = ts.get(p + ".weight_packed");
                if (!te) te = ts.get(p + ".tq2_packed");
                if (!te) te = ts.get(p + ".jt_packed");
                return (te && !te->shape.empty()) ? static_cast<uint32_t>(te->shape[0]) : 0u;
            };
            const uint32_t full_q_dim = get_rows(p_wq);
            const uint32_t full_k_dim = get_rows(p_wk);
            const uint32_t full_v_dim = get_rows(p_wv);
            const uint32_t full_b_dim = get_rows(p_wb);
            const uint32_t full_dec   = get_rows(p_wd);
            if (full_q_dim == 0u || full_k_dim == 0u || full_v_dim == 0u || full_b_dim == 0u) return false;

            uint32_t h_r = (full_k_dim >= full_q_dim && (full_k_dim % full_q_dim) == 0u)
                         ? (full_k_dim / full_q_dim) : cfg_gdp_num_householder;
            if (h_r == 0u) h_r = 1u;
            if ((full_b_dim % h_r) != 0u || (full_v_dim % h_r) != 0u) return false;

            const uint32_t full_hv    = full_b_dim / h_r;
            const uint32_t full_o_dim = full_v_dim / h_r;
            if (full_hv == 0u || (full_o_dim % full_hv) != 0u) return false;
            const uint32_t dv = full_o_dim / full_hv;
            uint32_t full_hk = (cfg_gdp_qk_heads > 0u && (full_q_dim % cfg_gdp_qk_heads) == 0u)
                             ? cfg_gdp_qk_heads : ((dv > 0u && (full_q_dim % dv) == 0u && (full_hv % (full_q_dim / dv)) == 0u)
                                                   ? (full_q_dim / dv) : full_hv);
            if (full_hk == 0u || (full_hv % full_hk) != 0u || (full_q_dim % full_hk) != 0u) {
                full_hk = full_hv;
            }
            const uint32_t dk = full_q_dim / full_hk;
            if (dk == 0u || full_k_dim != full_hk * h_r * dk || full_v_dim != full_hv * h_r * dv) return false;
            const bool dec_per_ch = (h_r == 1u) && (full_dec == full_hv * dk);

            /* TP shard across heads (head-major [H, H_r, D] slices cleanly!) */
            const uint32_t gqa_ratio = full_hv / full_hk;
            uint32_t hk_s = 0u, hk_c = full_hk;
            uint32_t hv_s = 0u, hv_c = full_hv;
            bool sharded = false;
            if (tp_ws > 1u && full_hk >= tp_ws) {
                m5_split_range(full_hk, tp_rank, tp_ws, 1u, hk_s, hk_c);
                hv_s = hk_s * gqa_ratio;
                hv_c = hk_c * gqa_ratio;
                sharded = true;
            }
            N.lin_hk_loc            = hk_c;
            N.lin_hv_loc            = hv_c;
            N.lin_dk                = dk;
            N.lin_dv                = dv;
            N.lin_num_householder   = h_r;
            N.lin_decay_lower_bound = cfg_gdp_decay_lower_bound;
            N.lin_decay_per_channel = dec_per_ch;
            N.lin_norm_before_gate  = cfg_gdp_norm_before_gate;
            N.lin_needs_allreduce   = sharded;

            const uint32_t q_r0 = hk_s * dk,       q_rc = hk_c * dk;
            const uint32_t k_r0 = hk_s * h_r * dk, k_rc = hk_c * h_r * dk;
            const uint32_t v_r0 = hv_s * h_r * dv, v_rc = hv_c * h_r * dv;
            const uint32_t b_r0 = hv_s * h_r,      b_rc = hv_c * h_r;
            const uint32_t o_r0 = hv_s * dv,       o_rc = hv_c * dv;
            const uint32_t d_r0 = dec_per_ch ? (hv_s * dk) : hv_s;
            const uint32_t d_rc = dec_per_ch ? (hv_c * dk) : hv_c;

            if (!m5_load_matrix_slice(ts, p_wq, full_q_dim, dim, q_r0, q_rc, 0u, dim, wmode, N.lin_wq, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wk, full_k_dim, dim, k_r0, k_rc, 0u, dim, wmode, N.lin_wk, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wv, full_v_dim, dim, v_r0, v_rc, 0u, dim, wmode, N.lin_wv, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wb, full_b_dim, dim, b_r0, b_rc, 0u, dim, wmode, N.lin_w_beta, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wd, full_dec,   dim, d_r0, d_rc, 0u, dim, wmode, N.lin_w_decay, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wo, dim, full_o_dim, 0u, dim, o_r0, o_rc, wmode, N.lin_wo, tot_bytes, tp_rank == 0u)) {
                return false;
            }
            if (!p_wg.empty()) {
                if (!m5_load_matrix_slice(ts, p_wg, full_o_dim, dim, o_r0, o_rc, 0u, dim, wmode, N.lin_wo_gate, tot_bytes)) return false;
            }

            /* Conv1d weights (`q_conv1d`, `k_conv1d`, `v_conv1d`) */
            auto load_conv = [&](const std::string& wn, const std::string& bn, uint32_t r0, uint32_t rc, float*& d_w, float*& d_b) {
                const TensorEntry* te = ts.get(wn);
                if (!te) return;
                uint32_t ck = (!te->shape.empty()) ? static_cast<uint32_t>(te->shape.back()) : 4u;
                if (ck >= 1u && ck <= bloodengine::spark::mistral5::kM5MaxConvK) N.lin_conv_k = ck;
                load_vec_f32(ts, wn, &d_w, nullptr, &tot_bytes, r0 * N.lin_conv_k, rc * N.lin_conv_k);
                if (ts.has(bn)) load_vec_f32(ts, bn, &d_b, nullptr, &tot_bytes, r0, rc);
            };
            load_conv(abase + ".q_conv1d.weight", abase + ".q_conv1d.bias", q_r0, q_rc, N.d_q_conv_w, N.d_q_conv_b);
            load_conv(abase + ".k_conv1d.weight", abase + ".k_conv1d.bias", k_r0, k_rc, N.d_k_conv_w, N.d_k_conv_b);
            load_conv(abase + ".v_conv1d.weight", abase + ".v_conv1d.bias", v_r0, v_rc, N.d_v_conv_w, N.d_v_conv_b);

            /* Decay params (`decay.A_log`, `decay.dt_bias`) & `o_norm` */
            const std::string alog_n = m5_find_vec(ts, { abase + ".decay.A_log", abase + ".A_log" });
            const std::string dtb_n  = m5_find_vec(ts, { abase + ".decay.dt_bias", abase + ".dt_bias" });
            const std::string on_n   = m5_find_vec(ts, { abase + ".o_norm.weight", abase + ".norm.weight" });
            if (!alog_n.empty()) {
                load_vec_f32(ts, alog_n, &N.d_a_log, nullptr, &tot_bytes, hv_s, hv_c);
            } else {
                std::vector<float> z(hv_c, 0.0f);
                cudaMalloc(&N.d_a_log, hv_c * sizeof(float));
                cudaMemcpy(N.d_a_log, z.data(), hv_c * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += hv_c * sizeof(float);
            }
            if (!dtb_n.empty()) {
                load_vec_f32(ts, dtb_n, &N.d_dt_bias, nullptr, &tot_bytes, d_r0, d_rc);
            } else {
                std::vector<float> z(d_rc, 0.0f);
                cudaMalloc(&N.d_dt_bias, d_rc * sizeof(float));
                cudaMemcpy(N.d_dt_bias, z.data(), d_rc * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += d_rc * sizeof(float);
            }
            if (!on_n.empty()) {
                uint32_t olen = 0u;
                const TensorEntry* ote = ts.get(on_n);
                uint64_t oelems = 1u;
                if (ote) for (auto s : ote->shape) oelems *= s;
                if (oelems == full_o_dim) {
                    N.lin_o_norm_per_head = true;
                    load_vec_f32(ts, on_n, &N.d_o_norm, &olen, &tot_bytes, o_r0, o_rc);
                } else {
                    N.lin_o_norm_per_head = false;
                    load_vec_f32(ts, on_n, &N.d_o_norm, &olen, &tot_bytes);
                }
            }

            /* Allocate Conv1d & SSM recurrent state */
            const uint32_t km1 = (N.lin_conv_k > 1u) ? (N.lin_conv_k - 1u) : 1u;
            const size_t q_cb = static_cast<size_t>(q_rc) * km1 * sizeof(float);
            const size_t k_cb = static_cast<size_t>(k_rc) * km1 * sizeof(float);
            const size_t v_cb = static_cast<size_t>(v_rc) * km1 * sizeof(float);
            const size_t sb   = static_cast<size_t>(hv_c) * dk * dv * sizeof(float);
            if (cudaMalloc(&N.d_q_conv_st, q_cb) != cudaSuccess ||
                cudaMalloc(&N.d_k_conv_st, k_cb) != cudaSuccess ||
                cudaMalloc(&N.d_v_conv_st, v_cb) != cudaSuccess ||
                cudaMalloc(&N.d_ssm_st,    sb)   != cudaSuccess) return false;
            cudaMemset(N.d_q_conv_st, 0, q_cb);
            cudaMemset(N.d_k_conv_st, 0, k_cb);
            cudaMemset(N.d_v_conv_st, 0, v_cb);
            cudaMemset(N.d_ssm_st,    0, sb);
            kv_tot += q_cb + k_cb + v_cb + sb;

            max_lin_q   = std::max(max_lin_q,   q_rc);
            max_lin_k   = std::max(max_lin_k,   k_rc);
            max_lin_v   = std::max(max_lin_v,   v_rc);
            max_lin_b   = std::max(max_lin_b,   b_rc);
            max_lin_dec = std::max(max_lin_dec, d_rc);
            max_lin_o   = std::max(max_lin_o,   o_rc);
            return true;
        }

        if (kind == M5_NODE_SPARSE_ATTN) {
            const std::string p_wq = m5_find_prefix(ts, { lp + ".attention.wq", lp + ".self_attn.q_proj", lp + ".self_attn.wq" });
            const std::string p_wk = m5_find_prefix(ts, { lp + ".attention.wk", lp + ".self_attn.k_proj", lp + ".self_attn.wk" });
            const std::string p_wv = m5_find_prefix(ts, { lp + ".attention.wv", lp + ".self_attn.v_proj", lp + ".self_attn.wv" });
            const std::string p_wo = m5_find_prefix(ts, { lp + ".attention.wo", lp + ".self_attn.o_proj", lp + ".self_attn.wo" });
            if (p_wq.empty() || p_wk.empty() || p_wv.empty() || p_wo.empty()) return false;
            const std::string abase = p_wq.substr(0, p_wq.rfind('.'));

            const uint32_t q_full  = n_heads * head_dim;
            const uint32_t kv_full = n_kv_heads * head_dim;
            const uint32_t q_r0    = q_head_start * head_dim;
            const uint32_t q_rc    = q_heads_loc  * head_dim;

            /* n_kv_heads=1 replicated across all TP ranks; Q heads & O columns sharded cleanly! */
            if (!m5_load_matrix_slice(ts, p_wq, q_full,  dim, q_r0, q_rc, 0u, dim, wmode, N.attn_wq, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wk, kv_full, dim, 0u, kv_full, 0u, dim, wmode, N.attn_wk, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wv, kv_full, dim, 0u, kv_full, 0u, dim, wmode, N.attn_wv, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wo, dim, q_full,  0u, dim, q_r0, q_rc, wmode, N.attn_wo, tot_bytes, tp_rank == 0u)) {
                return false;
            }
            N.attn_needs_allreduce = (tp_ws > 1u);

            const std::string qn = m5_find_vec(ts, { abase + ".q_norm.weight" });
            const std::string kn = m5_find_vec(ts, { abase + ".k_norm.weight" });
            if (!qn.empty()) load_vec_f32(ts, qn, &N.d_q_norm, nullptr, &tot_bytes);
            if (!kn.empty()) load_vec_f32(ts, kn, &N.d_k_norm, nullptr, &tot_bytes);

            /* Allocate FP8 E4M3 g32 KV cache (or BF16 KV cache if requested / MTP fp8_kv_cache=false) */
            const uint32_t n_grp = (head_dim + 31u) >> 5u;
            if (use_bf16_kv || force_bf16_kv) {
                const size_t kb = static_cast<size_t>(max_seq) * n_kv_heads * head_dim * sizeof(__nv_bfloat16);
                if (cudaMalloc(&N.d_k_bf16, kb) != cudaSuccess || cudaMalloc(&N.d_v_bf16, kb) != cudaSuccess) return false;
                kv_tot += kb * 2ULL;
            } else {
                const size_t kb = static_cast<size_t>(max_seq) * n_kv_heads * head_dim;
                const size_t sb = static_cast<size_t>(max_seq) * n_kv_heads * n_grp * sizeof(float);
                if (cudaMalloc(&N.d_k_fp8, kb) != cudaSuccess || cudaMalloc(&N.d_k_sc, sb) != cudaSuccess ||
                    cudaMalloc(&N.d_v_fp8, kb) != cudaSuccess || cudaMalloc(&N.d_v_sc, sb) != cudaSuccess) return false;
                kv_tot += (kb + sb) * 2ULL;
            }

            /* Optional FP8 DSA Indexer (`indexer.{q_input_norm, k_norm, wq_b, wk, weights_proj}`) */
            const std::string ix = abase + ".indexer";
            const std::string ix_wq = m5_find_prefix(ts, { ix + ".wq_b", ix + ".wq" });
            const std::string ix_wk = m5_find_prefix(ts, { ix + ".wk" });
            const std::string ix_wp = m5_find_prefix(ts, { ix + ".weights_proj" });
            if (!ix_wq.empty() && !ix_wk.empty() && !ix_wp.empty()) {
                if (!m5_load_matrix_slice(ts, ix_wq, dsa_n_heads * dsa_head_dim, dim, 0u, dsa_n_heads * dsa_head_dim, 0u, dim, wmode, N.idx_wq_b, tot_bytes) ||
                    !m5_load_matrix_slice(ts, ix_wk, dsa_head_dim, dim, 0u, dsa_head_dim, 0u, dim, wmode, N.idx_wk, tot_bytes) ||
                    !m5_load_matrix_slice(ts, ix_wp, dsa_n_heads, dim, 0u, dsa_n_heads, 0u, dim, wmode, N.idx_weights_proj, tot_bytes)) {
                    return false;
                }
                if (ts.has(ix + ".q_input_norm.weight")) load_vec_f32(ts, ix + ".q_input_norm.weight", &N.d_idx_q_in_norm,   nullptr, &tot_bytes);
                if (ts.has(ix + ".q_input_norm.bias"))   load_vec_f32(ts, ix + ".q_input_norm.bias",   &N.d_idx_q_in_norm_b, nullptr, &tot_bytes);
                if (ts.has(ix + ".k_norm.weight"))       load_vec_f32(ts, ix + ".k_norm.weight",       &N.d_idx_k_norm_w,    nullptr, &tot_bytes);
                if (ts.has(ix + ".k_norm.bias"))         load_vec_f32(ts, ix + ".k_norm.bias",         &N.d_idx_k_norm_b,    nullptr, &tot_bytes);
                N.idx_norm_eps = (override_dsa_eps > 0.0f) ? override_dsa_eps : dsa_norm_eps;
                N.idx_weights_scale = (N.d_idx_q_in_norm_b != nullptr)
                                    ? (1.0f / sqrtf(static_cast<float>(dsa_head_dim * dsa_n_heads)))
                                    : 1.0f;
                const size_t ikb = static_cast<size_t>(max_seq) * dsa_head_dim;
                const size_t isb = static_cast<size_t>(max_seq) * sizeof(float);
                if (cudaMalloc(&N.d_idx_k_fp8, ikb) != cudaSuccess || cudaMalloc(&N.d_idx_k_sc, isb) != cudaSuccess) return false;
                kv_tot += ikb + isb;
                N.has_indexer = true;
            }
            return true;
        }

        if (kind == M5_NODE_DENSE_MLP) {
            const std::string p_g = m5_find_prefix(ts, { lp + ".ffn.ffn.w1", lp + ".feed_forward.w1", lp + ".mlp.gate_proj", lp + ".feed_forward.gate_proj" });
            const std::string p_u = m5_find_prefix(ts, { lp + ".ffn.ffn.w3", lp + ".feed_forward.w3", lp + ".mlp.up_proj",   lp + ".feed_forward.up_proj" });
            const std::string p_d = m5_find_prefix(ts, { lp + ".ffn.ffn.w2", lp + ".feed_forward.w2", lp + ".mlp.down_proj", lp + ".feed_forward.down_proj" });
            if (p_d.empty()) return false;
            if (!p_g.empty() && !p_u.empty()) {
                N.mlp_is_relu2 = false;
                if (!m5_load_matrix_slice(ts, p_g, hidden_dim, dim, mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_gate, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_u, hidden_dim, dim, mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_up, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_d, dim, hidden_dim, 0u, dim, mlp_start, mlp_loc, wmode, N.mlp_down, tot_bytes, tp_rank == 0u)) {
                    return false;
                }
            } else if (!p_g.empty() && p_u.empty()) {
                /* Non-gated 2-matrix clamped squared ReLU dense FFN (`w1 -> clamped_relu2 -> w2`) */
                N.mlp_is_relu2 = true;
                if (!m5_load_matrix_slice(ts, p_g, hidden_dim, dim, mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_gate, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_d, dim, hidden_dim, 0u, dim, mlp_start, mlp_loc, wmode, N.mlp_down, tot_bytes, tp_rank == 0u)) {
                    return false;
                }
            } else {
                const std::string p_gu = m5_find_prefix(ts, { lp + ".feed_forward.w13", lp + ".mlp.gate_up_proj" });
                if (p_gu.empty()) return false;
                N.mlp_is_relu2 = false;
                if (!m5_load_matrix_slice(ts, p_gu, 2u * hidden_dim, dim, mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_gate, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_gu, 2u * hidden_dim, dim, hidden_dim + mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_up, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_d, dim, hidden_dim, 0u, dim, mlp_start, mlp_loc, wmode, N.mlp_down, tot_bytes, tp_rank == 0u)) {
                    return false;
                }
            }
            N.mlp_needs_allreduce = (tp_ws > 1u);
            return true;
        }

        /* M5_NODE_LATENT_MOE ('E') */
        {
            const std::string p_r = m5_find_prefix(ts, {
                lp + ".gate", lp + ".feed_forward.gate", lp + ".feed_forward.router",
                lp + ".mlp.gate", lp + ".mlp.router", lp + ".moe.gate"
            });
            if (p_r.empty()) return false;
            const std::string fbase = p_r.substr(0, p_r.rfind('.'));
            if (!m5_load_matrix_slice(ts, p_r, moe_num_experts, dim, 0u, moe_num_experts, 0u, dim, 0u, N.moe_router, tot_bytes)) return false;

            const std::string lb = m5_find_vec(ts, {
                fbase + ".router_biases",
                fbase + ".load_balancing_bias", fbase + ".gate.load_balancing_bias",
                fbase + ".router.load_balancing_bias", fbase + ".gate.e_score_correction_bias",
                fbase + ".e_score_correction_bias"
            });
            if (!lb.empty()) load_vec_f32(ts, lb, &N.d_lb_bias, nullptr, &tot_bytes, 0u, 0u, moe_num_experts);

            /* Latent down-proj + latent RMSNorm (post-expert `routed_expert_norm` OR pre-expert legacy) + latent up-proj */
            uint32_t exp_in_dim = dim;
            const std::string p_ld = m5_find_prefix(ts, {
                fbase + ".routed_expert_down_proj", fbase + ".latent_down_proj", fbase + ".expert_latent_down_proj"
            });
            const std::string p_lu = m5_find_prefix(ts, {
                fbase + ".routed_expert_up_proj", fbase + ".latent_up_proj", fbase + ".expert_latent_up_proj"
            });
            if (moe_latent_dim > 0u && !p_ld.empty() && !p_lu.empty()) {
                N.has_latent = true;
                exp_in_dim   = moe_latent_dim;
                if (!m5_load_matrix_slice(ts, p_ld, moe_latent_dim, dim, 0u, moe_latent_dim, 0u, dim, wmode, N.latent_down_proj, tot_bytes)) return false;
                if (ts.has(fbase + ".routed_expert_norm.weight")) {
                    load_vec_f32(ts, fbase + ".routed_expert_norm.weight", &N.d_latent_norm, nullptr, &tot_bytes, 0u, 0u, moe_latent_dim);
                    N.latent_norm_post_expert = true;
                } else {
                    const std::string ln = m5_find_vec(ts, {
                        fbase + ".expert_latent_rms_norm.weight", fbase + ".latent_rms_norm.weight"
                    });
                    if (!ln.empty()) load_vec_f32(ts, ln, &N.d_latent_norm, nullptr, &tot_bytes, 0u, 0u, moe_latent_dim);
                    N.latent_norm_post_expert = false;
                }

                /* Column-shard latent_up_proj across TP ranks if aligned, else replicate! */
                const uint32_t l_align = m5_pick_align(moe_latent_dim, tp_ws);
                if (tp_ws > 1u && l_align >= 32u) {
                    m5_split_range(moe_latent_dim, tp_rank, tp_ws, l_align, N.lat_col_off, N.lat_col_loc);
                    N.lat_up_sharded = true;
                } else {
                    N.lat_col_off = 0u;
                    N.lat_col_loc = moe_latent_dim;
                    N.lat_up_sharded = false;
                }
                if (!m5_load_matrix_slice(ts, p_lu, dim, moe_latent_dim, 0u, dim, N.lat_col_off, N.lat_col_loc,
                                          wmode, N.latent_up_proj, tot_bytes, tp_rank == 0u)) return false;
            }

            /* Routed experts: try every supported native format in zero-CPU-dequant roofline priority order! */
            const std::string e_base = ts.has(fbase + ".switch_mlp.gate_proj.weight") ? (fbase + ".switch_mlp")
                                     : (fbase + ".experts");
            const std::string s3_gu = m5_find_prefix(ts, { e_base + ".w13", e_base + ".gate_up_proj" });
            const std::string s3_g  = m5_find_prefix(ts, { e_base + ".w1",  e_base + ".gate_proj", e_base + ".fc1" });
            const std::string s3_u  = m5_find_prefix(ts, { e_base + ".w3",  e_base + ".up_proj" });
            const std::string s3_d  = m5_find_prefix(ts, { e_base + ".w2",  e_base + ".down_proj", e_base + ".fc2" });

            bool loaded_exp = false;

            /* 1. Stacked 3D MXFP4 (gated w13 / w1+w3 OR non-gated 2-matrix w1+w2) */
            if (!loaded_exp && !s3_d.empty() && (!s3_gu.empty() || !s3_g.empty())) {
                if (!s3_gu.empty()) {
                    if (m5_load_mxfp4_3d_proj(ts, s3_gu, ep_start, ep_count, 2u * moe_exp_hidden, 0u, 2u * moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes) &&
                        m5_load_mxfp4_3d_proj(ts, s3_d,  ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, N.mxfp4_down, tot_bytes)) {
                        N.mxfp4_gate.N = moe_exp_hidden;
                        N.mxfp4_gate.row_offset = 0u;
                        N.mxfp4_gate.stride_n = 2u * moe_exp_hidden;
                        N.mxfp4_up = N.mxfp4_gate;
                        N.mxfp4_up.row_offset = moe_exp_hidden;
                        N.exp_shared_gu = true;
                        N.exp_is_relu2  = false;
                        N.exp_fmt = M5_EXP_MXFP4;
                        loaded_exp = true;
                    }
                } else if (!s3_u.empty()) {
                    if (m5_load_mxfp4_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes) &&
                        m5_load_mxfp4_3d_proj(ts, s3_u, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.mxfp4_up,   tot_bytes) &&
                        m5_load_mxfp4_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim,     0u, exp_in_dim,     moe_exp_hidden, N.mxfp4_down, tot_bytes)) {
                        N.exp_is_relu2 = false;
                        N.exp_fmt = M5_EXP_MXFP4;
                        loaded_exp = true;
                    }
                } else {
                    if (m5_load_mxfp4_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes) &&
                        m5_load_mxfp4_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim,     0u, exp_in_dim,     moe_exp_hidden, N.mxfp4_down, tot_bytes)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_MXFP4;
                        loaded_exp = true;
                    }
                }
            }

            /* 2. Stacked 3D FP8_UE8M0 (`MOE3D_MXFP8`) */
            if (!loaded_exp && !s3_d.empty() && !s3_g.empty() && !s3_u.empty()) {
                if (m5_load_mxfp8_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                    m5_load_mxfp8_3d_proj(ts, s3_u, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                    m5_load_mxfp8_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_MOE3D;
                    loaded_exp = true;
                }
            }

            /* 3. Stacked 3D JANGT / JANGH2 / Affine (`spark_frontier_common.cuh`) */
            if (!loaded_exp && !s3_d.empty() && (!s3_gu.empty() || (!s3_g.empty() && !s3_u.empty()))) {
                if (!s3_gu.empty()) {
                    if (load_moe3d_fused_gu(ts, s3_gu, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim,
                                            N.moe3d_gate, N.moe3d_up, N.exp_shared_gu, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, 0u, moe_exp_hidden,
                                                N.moe3d_down, tot_bytes)) {
                        N.exp_fmt = M5_EXP_MOE3D;
                        loaded_exp = true;
                    }
                } else {
                    if (load_moe3d_stacked_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, 0u, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, s3_u, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, 0u, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                        load_moe3d_stacked_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, 0u, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                        N.exp_fmt = M5_EXP_MOE3D;
                        loaded_exp = true;
                    }
                }
            }

            /* 4. Stacked 3D BF16 / F16 / F32 (gated or non-gated) */
            if (!loaded_exp && !s3_d.empty() && (!s3_gu.empty() || !s3_g.empty())) {
                if (!s3_gu.empty()) {
                    if (m5_load_bf16_3d_proj(ts, s3_gu, ep_start, ep_count, 2u * moe_exp_hidden, 0u, 2u * moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                        m5_load_bf16_3d_proj(ts, s3_d,  ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                        N.bf16_gate.N = moe_exp_hidden;
                        N.bf16_gate.row_offset = 0u;
                        N.bf16_gate.stride_n = 2u * moe_exp_hidden;
                        N.bf16_up = N.bf16_gate;
                        N.bf16_up.row_offset = moe_exp_hidden;
                        N.exp_shared_gu = true;
                        N.exp_is_relu2  = false;
                        N.exp_fmt = M5_EXP_BF16;
                        loaded_exp = true;
                    }
                } else if (!s3_u.empty()) {
                    if (m5_load_bf16_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                        m5_load_bf16_3d_proj(ts, s3_u, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.bf16_up,   tot_bytes) &&
                        m5_load_bf16_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                        N.exp_is_relu2 = false;
                        N.exp_fmt = M5_EXP_BF16;
                        loaded_exp = true;
                    }
                } else {
                    if (m5_load_bf16_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                        m5_load_bf16_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_BF16;
                        loaded_exp = true;
                    }
                }
            }

            /* 5. Per-expert (`experts.{e}.{w1/gate_proj, [w3/up_proj], w2/down_proj}`) across MXFP4 / NVFP4 / Affine / BF16 / EXL3 / GGUF */
            if (!loaded_exp) {
                const std::string p0_base = fbase + ".experts." + std::to_string(ep_start);
                const std::string gn = m5_has_prefix(ts, p0_base + ".w1") ? "w1" : "gate_proj";
                const std::string un = m5_has_prefix(ts, p0_base + ".w3") ? "w3" : "up_proj";
                const std::string dn = m5_has_prefix(ts, p0_base + ".w2") ? "w2" : "down_proj";
                const bool has_up_exp = m5_has_prefix(ts, p0_base + "." + un);
                const std::string ex_pref = fbase + ".experts";

                if (!has_up_exp) {
                    /* Official NemoChonk non-gated 2-matrix per-expert MXFP4 / BF16 (`w1` + `w2`)! */
                    if (m5_load_mxfp4_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes) &&
                        m5_load_mxfp4_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.mxfp4_down, tot_bytes)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_MXFP4;
                        loaded_exp = true;
                    } else if (m5_load_bf16_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                               m5_load_bf16_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_BF16;
                        loaded_exp = true;
                    } else if (m5_has_prefix(ts, p0_base + "." + gn) && m5_has_prefix(ts, p0_base + "." + dn)) {
                        N.exp_gate.resize(ep_count);
                        N.exp_down.resize(ep_count);
                        loaded_exp = true;
                        for (uint32_t ei = 0u; ei < ep_count; ++ei) {
                            const std::string ep = ex_pref + "." + std::to_string(ep_start + ei);
                            if (!m5_load_matrix_slice(ts, ep + "." + gn, moe_exp_hidden, exp_in_dim, 0u, moe_exp_hidden, 0u, exp_in_dim, wmode, N.exp_gate[ei], tot_bytes, false) ||
                                !m5_load_matrix_slice(ts, ep + "." + dn, exp_in_dim, moe_exp_hidden, 0u, exp_in_dim, 0u, moe_exp_hidden, wmode, N.exp_down[ei], tot_bytes, false)) {
                                loaded_exp = false;
                                break;
                            }
                        }
                        if (loaded_exp) {
                            N.exp_is_relu2 = true;
                            N.exp_fmt = M5_EXP_PEREXP;
                        }
                    }
                } else if (m5_load_mxfp4_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes) &&
                           m5_load_mxfp4_per_expert(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.mxfp4_up,   tot_bytes) &&
                           m5_load_mxfp4_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.mxfp4_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_MXFP4;
                    loaded_exp = true;
                } else if (load_moe3d_nvfp4_experts(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, 0u, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                           load_moe3d_nvfp4_experts(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, 0u, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                           load_moe3d_nvfp4_experts(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, 0u, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_MOE3D;
                    loaded_exp = true;
                } else if (m5_load_affine_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                           m5_load_affine_per_expert(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                           m5_load_affine_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_MOE3D;
                    loaded_exp = true;
                } else if (m5_load_bf16_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                           m5_load_bf16_per_expert(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.bf16_up,   tot_bytes) &&
                           m5_load_bf16_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_BF16;
                    loaded_exp = true;
                } else if (m5_has_prefix(ts, p0_base + "." + gn) && m5_has_prefix(ts, p0_base + "." + un) && m5_has_prefix(ts, p0_base + "." + dn)) {
                    N.exp_gate.resize(ep_count);
                    N.exp_up.resize(ep_count);
                    N.exp_down.resize(ep_count);
                    loaded_exp = true;
                    for (uint32_t ei = 0u; ei < ep_count; ++ei) {
                        const std::string ep = ex_pref + "." + std::to_string(ep_start + ei);
                        if (!m5_load_matrix_slice(ts, ep + "." + gn, moe_exp_hidden, exp_in_dim, 0u, moe_exp_hidden, 0u, exp_in_dim, wmode, N.exp_gate[ei], tot_bytes, false) ||
                            !m5_load_matrix_slice(ts, ep + "." + un, moe_exp_hidden, exp_in_dim, 0u, moe_exp_hidden, 0u, exp_in_dim, wmode, N.exp_up[ei],   tot_bytes, false) ||
                            !m5_load_matrix_slice(ts, ep + "." + dn, exp_in_dim, moe_exp_hidden, 0u, exp_in_dim, 0u, moe_exp_hidden, wmode, N.exp_down[ei], tot_bytes, false)) {
                            loaded_exp = false;
                            break;
                        }
                    }
                    if (loaded_exp) N.exp_fmt = M5_EXP_PEREXP;
                }
            }
            if (!loaded_exp) return false;

            /* Optional shared expert (`shortcut_moe_pos1`, gated SwiGLU OR non-gated 2-matrix clamped_relu2) */
            const std::string p_sg = m5_find_prefix(ts, { fbase + ".shared_experts.w1", fbase + ".shared_expert.w1", fbase + ".shared_experts.gate_proj", fbase + ".shared_expert.gate_proj" });
            const std::string p_su = m5_find_prefix(ts, { fbase + ".shared_experts.w3", fbase + ".shared_expert.w3", fbase + ".shared_experts.up_proj",   fbase + ".shared_expert.up_proj" });
            const std::string p_sd = m5_find_prefix(ts, { fbase + ".shared_experts.w2", fbase + ".shared_expert.w2", fbase + ".shared_experts.down_proj", fbase + ".shared_expert.down_proj" });
            if (!p_sg.empty() && !p_sd.empty()) {
                if (!p_su.empty()) {
                    N.sh_is_relu2 = false;
                    if (!m5_load_matrix_slice(ts, p_sg, moe_shared_hidden, dim, sh_start, sh_loc, 0u, dim, wmode, N.sh_gate, tot_bytes) ||
                        !m5_load_matrix_slice(ts, p_su, moe_shared_hidden, dim, sh_start, sh_loc, 0u, dim, wmode, N.sh_up,   tot_bytes) ||
                        !m5_load_matrix_slice(ts, p_sd, dim, moe_shared_hidden, 0u, dim, sh_start, sh_loc, wmode, N.sh_down, tot_bytes, tp_rank == 0u)) {
                        return false;
                    }
                } else {
                    N.sh_is_relu2 = true;
                    if (!m5_load_matrix_slice(ts, p_sg, moe_shared_hidden, dim, sh_start, sh_loc, 0u, dim, wmode, N.sh_gate, tot_bytes) ||
                        !m5_load_matrix_slice(ts, p_sd, dim, moe_shared_hidden, 0u, dim, sh_start, sh_loc, wmode, N.sh_down, tot_bytes, tp_rank == 0u)) {
                        return false;
                    }
                }
                N.has_shared_expert  = true;
                N.sh_needs_allreduce = (tp_ws > 1u);
            }
            return true;
        }
    }

    bool load(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpath,
        bool is_params_json,
        uint64_t& tot_bytes,
        uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::mistral5_rt;
        if (!e || !cfg) return false;
        (void)mpath; (void)is_params_json;

        /* 1. Parse dual schema (`params.json` Megatron + `config.json` HF/MLX `nemochonk`) */
        dim        = static_cast<uint32_t>(cfg->get_i64("dim", cfg->get_i64("hidden_size", 3072)));
        hidden_dim = static_cast<uint32_t>(cfg->get_i64("hidden_dim", cfg->get_i64("intermediate_size", 12288)));
        n_heads    = static_cast<uint32_t>(cfg->get_i64("n_heads", cfg->get_i64("num_attention_heads", 16)));
        n_kv_heads = static_cast<uint32_t>(cfg->get_i64("n_kv_heads", cfg->get_i64("num_key_value_heads", 1)));
        head_dim   = static_cast<uint32_t>(cfg->get_i64("head_dim", 256));
        vocab_size = static_cast<uint32_t>(cfg->get_i64("vocab_size", 262144));
        rms_eps    = static_cast<float>(cfg->get_f64("norm_eps", cfg->get_f64("rms_norm_eps", 1e-5)));
        const bool tie_emb = cfg->get_bool("tied_embeddings",
            cfg->get_bool("tie_word_embeddings", root_cfg.get_bool("tie_word_embeddings", false)));

        /* Non-gated clamped squared ReLU config */
        const std::string ffn_type_s = cfg->get_str("ffn_type", "");
        ffn_is_squared_relu = (ffn_type_s == "squared_relu");
        relu2_clamp_scale   = static_cast<float>(cfg->get_f64("squared_relu_tanh_clamp_scale",
                                  cfg->get_f64("activation_clamp_value", ffn_is_squared_relu ? 16.0 : 0.0)));

        /* GDP (`gdp`) config */
        cfg_gdp_num_householder   = 1u;
        cfg_gdp_qk_heads          = 0u;
        cfg_gdp_v_heads           = 0u;
        cfg_gdp_qk_dim            = 0u;
        cfg_gdp_v_dim             = 0u;
        cfg_gdp_norm_before_gate  = true;
        cfg_gdp_decay_lower_bound = 0.0f;
        if (const JVal* gdp_cfg = cfg->get("gdp"); gdp_cfg && gdp_cfg->kind == JVal::JObj) {
            cfg_gdp_num_householder = static_cast<uint32_t>(gdp_cfg->get_i64("num_householder", 1));
            cfg_gdp_qk_heads        = static_cast<uint32_t>(gdp_cfg->get_i64("n_qk_heads", 0));
            cfg_gdp_v_heads         = static_cast<uint32_t>(gdp_cfg->get_i64("n_v_heads", 0));
            cfg_gdp_qk_dim          = static_cast<uint32_t>(gdp_cfg->get_i64("qk_head_dim", 0));
            cfg_gdp_v_dim           = static_cast<uint32_t>(gdp_cfg->get_i64("v_head_dim", 0));
            if (gdp_cfg->get_str("output_gate", "") == "mamba2") {
                cfg_gdp_norm_before_gate = false;
            }
            if (const JVal* dec_cfg = gdp_cfg->get("decay"); dec_cfg && dec_cfg->kind == JVal::JObj) {
                const JVal* lb = dec_cfg->get("lower_bound");
                if (lb && lb->kind == JVal::JNum) {
                    cfg_gdp_decay_lower_bound = static_cast<float>(lb->num);
                }
            }
        }

        /* Parse hybrid_layer_pattern (string or array of strings) */
        std::string pattern;
        if (const JVal* hp = cfg->get("hybrid_layer_pattern")) {
            if (hp->kind == JVal::JStr) {
                pattern = hp->str;
            } else if (hp->kind == JVal::JArr) {
                for (const auto& item : hp->arr) {
                    if (item.kind == JVal::JStr && !item.str.empty()) pattern.push_back(item.str[0]);
                }
            }
        }
        n_layers = static_cast<uint32_t>(cfg->get_i64("n_layers", cfg->get_i64("num_hidden_layers", static_cast<int64_t>(pattern.size()))));
        if (pattern.empty() && n_layers > 0u) {
            pattern.assign(n_layers, '*');
        }
        if (dim == 0u || n_layers == 0u || n_heads == 0u || n_kv_heads == 0u || head_dim == 0u || vocab_size == 0u) return false;

        /* Wide Residual (`residual.wide_residual` or `wide_residual`) */
        const JVal* wr_cfg = cfg->get("wide_residual");
        if (!wr_cfg) {
            if (const JVal* res = cfg->get("residual")) wr_cfg = res->get("wide_residual");
        }
        const bool official_wr_schema =
            ts.has("wide_residual_readout.read_logit") ||
            (wr_cfg && wr_cfg->kind == JVal::JObj && (wr_cfg->has("retention") || wr_cfg->has("write_init_scale")));
        if (wr_cfg && wr_cfg->kind == JVal::JObj) {
            num_residuals = static_cast<uint32_t>(wr_cfg->get_i64("num_residuals", 3));
            if (official_wr_schema) {
                wide_res_read_mode  = M5_WR_READ_SIGMOID;
                wide_res_write_mode = M5_WR_WRITE_SIGMOID_2X;
                wide_res_init_mode  = 0u; /* wide_embedding=false -> replicate x_emb to all S streams */
                const JVal* ret_cfg = wr_cfg->get("retention");
                wide_res_max_forget = static_cast<float>((ret_cfg && ret_cfg->kind == JVal::JObj)
                                                         ? ret_cfg->get_f64("max_forget", 0.1) : 0.1);
            } else {
                wide_res_read_mode = (wr_cfg->get_str("read_mode", "softmax") == "sigmoid")
                                   ? M5_WR_READ_SIGMOID : M5_WR_READ_SOFTMAX;
                const std::string wm = wr_cfg->get_str("write_mode", "softmax");
                if (wm == "sigmoid") wide_res_write_mode = M5_WR_WRITE_SIGMOID;
                else if (wm == "sigmoid_2x") wide_res_write_mode = M5_WR_WRITE_SIGMOID_2X;
                else wide_res_write_mode = M5_WR_WRITE_SOFTMAX;
                wide_res_init_mode  = (wr_cfg->get_str("init_mode", "replicate") == "stream0") ? 1u : 0u;
                wide_res_max_forget = static_cast<float>(wr_cfg->get_f64("max_forget", 0.0));
            }
        } else {
            num_residuals       = 3u;
            wide_res_read_mode  = official_wr_schema ? M5_WR_READ_SIGMOID    : M5_WR_READ_SOFTMAX;
            wide_res_write_mode = official_wr_schema ? M5_WR_WRITE_SIGMOID_2X : M5_WR_WRITE_SOFTMAX;
            wide_res_init_mode  = 0u;
            wide_res_max_forget = official_wr_schema ? 0.1f : 0.0f;
        }
        if (num_residuals == 0u || num_residuals > kM5MaxStreams) num_residuals = 3u;

        /* DSA config */
        const JVal* dsa_cfg = cfg->get("dsa");
        if (dsa_cfg && dsa_cfg->kind == JVal::JObj) {
            dsa_topk         = static_cast<uint32_t>(dsa_cfg->get_i64("topk", dsa_cfg->get_i64("index_topk", 2048)));
            dsa_n_heads      = static_cast<uint32_t>(dsa_cfg->get_i64("n_heads", dsa_cfg->get_i64("index_n_heads", (dim <= 4096u) ? 4 : 8)));
            dsa_head_dim     = static_cast<uint32_t>(dsa_cfg->get_i64("head_dim", dsa_cfg->get_i64("index_head_dim", 128)));
            dsa_norm_eps     = static_cast<float>(dsa_cfg->get_f64("norm_eps", static_cast<double>(rms_eps)));
            dsa_nope         = dsa_cfg->get_bool("nope", dsa_cfg->get_bool("match_nope", true));
            const std::string sh_str = dsa_cfg->get_str("sharing", "off");
            dsa_sharing_full = (sh_str == "full" || sh_str.find("shared") != std::string::npos);
        } else {
            dsa_topk         = static_cast<uint32_t>(cfg->get_i64("dsa_topk", cfg->get_i64("index_topk", 2048)));
            dsa_n_heads      = static_cast<uint32_t>(cfg->get_i64("dsa_n_heads", (dim <= 4096u) ? 4 : 8));
            dsa_head_dim     = static_cast<uint32_t>(cfg->get_i64("dsa_head_dim", 128));
            dsa_norm_eps     = rms_eps;
            dsa_nope         = cfg->get_bool("dsa_nope", true);
            dsa_sharing_full = (cfg->get_str("dsa_sharing", "off") == "full");
        }
        use_bf16_kv = (e->opts.kv_mode == BE_KV_BF16);

        /* Latent MoE config */
        const JVal* moe_cfg = cfg->get("moe");
        auto get_moe_i64 = [&](const char* k1, const char* k2, int64_t def) -> int64_t {
            if (moe_cfg && moe_cfg->kind == JVal::JObj) {
                if (moe_cfg->has(k1)) return moe_cfg->get_i64(k1, def);
                if (k2 && moe_cfg->has(k2)) return moe_cfg->get_i64(k2, def);
            }
            if (cfg->has(k1)) return cfg->get_i64(k1, def);
            if (k2 && cfg->has(k2)) return cfg->get_i64(k2, def);
            return def;
        };
        auto get_moe_f64 = [&](const char* k1, const char* k2, double def) -> double {
            if (moe_cfg && moe_cfg->kind == JVal::JObj) {
                if (moe_cfg->has(k1)) return moe_cfg->get_f64(k1, def);
                if (k2 && moe_cfg->has(k2)) return moe_cfg->get_f64(k2, def);
            }
            if (cfg->has(k1)) return cfg->get_f64(k1, def);
            if (k2 && cfg->has(k2)) return cfg->get_f64(k2, def);
            return def;
        };
        moe_num_experts    = static_cast<uint32_t>(get_moe_i64("num_experts", "n_routed_experts", 512));
        moe_top_k          = static_cast<uint32_t>(get_moe_i64("top_k", "num_experts_per_tok", 10));
        moe_exp_hidden     = static_cast<uint32_t>(get_moe_i64("expert_hidden_dim", "moe_intermediate_size", 4096));
        moe_latent_dim     = static_cast<uint32_t>(get_moe_i64("expert_latent_dim", "moe_latent_dim", 0));
        moe_num_shared     = static_cast<uint32_t>(get_moe_i64("num_shared_experts", "n_shared_experts", 1));
        moe_shared_hidden  = static_cast<uint32_t>(get_moe_i64("shared_expert_hidden_dim", "shared_expert_intermediate_size", static_cast<int64_t>(moe_exp_hidden)));
        moe_routed_scale   = static_cast<float>(get_moe_f64("routed_scale", "routed_scaling_factor", 3.16));
        shortcut_moe_pos1  = (moe_cfg && moe_cfg->kind == JVal::JObj)
                           ? moe_cfg->get_bool("shortcut_moe_pos1", true)
                           : cfg->get_bool("shortcut_moe_pos1", true);
        const std::string rbs = (moe_cfg && moe_cfg->kind == JVal::JObj)
                              ? moe_cfg->get_str("router_bias_space", "score")
                              : cfg->get_str("router_bias_space", "score");
        moe_bias_on_logits = (rbs == "logit");

        /* MTP config */
        const JVal* mtp_cfg = cfg->get("mtp");
        uint32_t cfg_mtp_depth = 0u;
        mtp_bf16_kv      = use_bf16_kv;
        mtp_dsa_norm_eps = dsa_norm_eps;
        if (mtp_cfg && mtp_cfg->kind == JVal::JObj) {
            cfg_mtp_depth = static_cast<uint32_t>(mtp_cfg->get_i64("depth", mtp_cfg->get_i64("num_nextn_predict_layers", 3)));
            if (const JVal* mdsa = mtp_cfg->get("dsa"); mdsa && mdsa->kind == JVal::JObj) {
                mtp_dsa_norm_eps = static_cast<float>(mdsa->get_f64("norm_eps", static_cast<double>(dsa_norm_eps)));
                if (mdsa->has("fp8_kv_cache") && !mdsa->get_bool("fp8_kv_cache", true)) {
                    mtp_bf16_kv = true;
                }
            }
        } else {
            cfg_mtp_depth = static_cast<uint32_t>(cfg->get_i64("mtp_depth", cfg->get_i64("num_nextn_predict_layers", 0)));
        }

        /* 2. Populate be_engine info & Multi-Spark 1x/2x/3x/4x TP/EP sharding plan */
        tp_rank = e->opts.tp_rank;
        tp_ws   = std::max<uint32_t>(e->opts.tp_world_size, 1u);
        max_seq = e->opts.max_seq_len;

        m5_split_range(n_heads, tp_rank, tp_ws, 1u, q_head_start, q_heads_loc);
        m5_split_range(moe_num_experts, tp_rank, tp_ws, 1u, ep_start, ep_count);
        m5_split_range(hidden_dim, tp_rank, tp_ws, m5_pick_align(hidden_dim, tp_ws), mlp_start, mlp_loc);
        m5_split_range(moe_shared_hidden, tp_rank, tp_ws, m5_pick_align(moe_shared_hidden, tp_ws), sh_start, sh_loc);

        e->info.num_layers        = n_layers;
        e->info.hidden_size       = dim;
        e->info.intermediate_size = hidden_dim;
        e->info.num_q_heads       = n_heads;
        e->info.num_kv_heads      = n_kv_heads;
        e->info.head_dim          = head_dim;
        e->info.vocab_size        = vocab_size;
        e->info.num_experts       = moe_num_experts;
        e->info.top_k             = moe_top_k;
        e->q_heads_loc            = q_heads_loc;
        e->kv_heads_loc           = n_kv_heads;
        e->inter_loc              = std::max(mlp_loc, std::max(sh_loc, moe_exp_hidden));
        e->rms_eps                = rms_eps;
        e->tie_embeddings         = tie_emb;
        e->eos_ids                = read_eos_ids(root_cfg, vocab_size);
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "mistral5");

        /* 3. Load Embeddings, Final Norm, and LM Head (supporting Megatron & HF/MLX naming) */
        const std::string p_emb = m5_find_prefix(ts, { "tok_embeddings", "model.embed_tokens", "language_model.model.embed_tokens" });
        const std::string p_fn  = m5_find_vec(ts, { "norm.weight", "model.norm.weight", "language_model.model.norm.weight" });
        const std::string p_lm  = m5_find_prefix(ts, { "output", "lm_head", "language_model.lm_head" });
        if (p_emb.empty() || p_fn.empty()) return false;

        if (!m5_load_matrix_slice(ts, p_emb, vocab_size, dim, 0u, vocab_size, 0u, dim, 0u, e->embed_tokens, tot_bytes, false)) return false;
        if (!load_vec_f32(ts, p_fn, &e->d_final_norm, nullptr, &tot_bytes, 0u, 0u, dim)) return false;
        load_wide_conn(ts, { "wide_residual_readout", "output_connection", "model.output_connection", "final_connection" }, output_conn, tot_bytes);

        if (!tie_emb && !p_lm.empty()) {
            const bool can_b16 = (tp_ws > 1u) && ((vocab_size % (16u * tp_ws)) == 0u);
            if (can_b16) {
                if (!load_matrix(ts, p_lm, vocab_size, dim, 3u, tp_rank, tp_ws, 0u, e->lm_head, tot_bytes, false)) return false;
                e->lm_head_sharded_b16 = true;
            } else {
                if (!m5_load_matrix_slice(ts, p_lm, vocab_size, dim, 0u, vocab_size, 0u, dim, 0u, e->lm_head, tot_bytes, false)) return false;
                e->lm_head_sharded_b16 = false;
            }
        } else {
            e->tie_embeddings = true;
        }

        /* 4. Load Hybrid Layer Pattern Nodes (`M`, `*`, `-`, `E`) — supports BOTH paired Megatron indices
         *    (where `E` at pattern index `pi` lives under `layers.{pi - 1}`) AND per-pattern-index indices! */
        auto layer_exists = [&](const std::string& s) -> bool {
            return ts.has(s + ".attention_norm.weight") || ts.has(s + ".ffn_norm.weight") ||
                   ts.has(s + ".input_layernorm.weight") || ts.has(s + ".post_attention_layernorm.weight") ||
                   m5_has_prefix(ts, s + ".attention.wq") || m5_has_prefix(ts, s + ".ffn.ffn.w1") ||
                   m5_has_prefix(ts, s + ".feed_forward.w1") || m5_has_prefix(ts, s + ".gate") ||
                   m5_has_prefix(ts, s + ".feed_forward.gate") || m5_has_prefix(ts, s + ".mlp.gate") ||
                   m5_has_prefix(ts, s + ".self_attn.q_proj") || m5_has_prefix(ts, s + ".mlp.gate_proj");
        };
        auto detect_lp = [&](uint32_t li) -> std::string {
            const std::string s1 = "layers." + std::to_string(li);
            const std::string s2 = "model.layers." + std::to_string(li);
            const std::string s3 = "language_model.model.layers." + std::to_string(li);
            for (const auto& s : { s1, s2, s3 }) {
                if (layer_exists(s)) return s;
            }
            return std::string();
        };

        auto char_to_kind = [](char ch) -> NodeKind {
            if (ch == 'M' || ch == 'm') return M5_NODE_LINEAR_ATTN;
            if (ch == '*')              return M5_NODE_SPARSE_ATTN;
            if (ch == 'E' || ch == 'e') return M5_NODE_LATENT_MOE;
            return M5_NODE_DENSE_MLP;
        };

        const bool paired_pattern = (pattern.size() == static_cast<size_t>(n_layers) * 2u);
        nodes.clear();
        nodes.reserve(pattern.size());

        for (size_t pi = 0u; pi < pattern.size(); ++pi) {
            const NodeKind kind = char_to_kind(pattern[pi]);
            uint32_t li = paired_pattern ? static_cast<uint32_t>(pi >> 1u) : static_cast<uint32_t>(pi);
            std::string lp = detect_lp(li);
            /* Official Megatron paired checkpoint: `E` at pattern index `pi` lives under `layers.{pi - 1}`! */
            if (kind == M5_NODE_LATENT_MOE && lp.empty() && pi > 0u) {
                li = static_cast<uint32_t>(pi - 1u);
                lp = detect_lp(li);
            }
            if (lp.empty()) lp = "layers." + std::to_string(li);

            const bool prev_captured = (kind == M5_NODE_LATENT_MOE && !nodes.empty() && nodes.back().has_shortcut_capture);
            nodes.emplace_back();
            if (!load_single_node(e, ts, lp, li, kind, nodes.back(), tot_bytes, kv_tot)) {
                free_gpu();
                return false;
            }
            if (prev_captured) {
                nodes.back().uses_shortcut_in = true;
            }
        }

        /* 5. Load Optional Native depth=3 MoE-MTP Heads:
         *    (A) Official repeated physical layer `mtp_layers.0.*` + `mtp_norm_e`/`mtp_norm_h`/`mtp_linear`/`mtp_norm`
         *    (B) Legacy per-step stages `mtp.layers.{0..2}` / `mtp.{0..2}` / `model.mtp.{0..2}` */
        mtp_depth = 0u;
        mtp_repeated_layer = false;
        if (cfg_mtp_depth > 0u) {
            if (ts.has("mtp_layers.0.attention_norm.weight") && m5_has_prefix(ts, "mtp_linear")) {
                MtpStage st{};
                st.use_plain_residual = true;
                if (ts.has("mtp_norm_e.weight")) load_vec_f32(ts, "mtp_norm_e.weight", &st.d_enorm,    nullptr, &tot_bytes, 0u, 0u, dim);
                if (ts.has("mtp_norm_h.weight")) load_vec_f32(ts, "mtp_norm_h.weight", &st.d_hnorm,    nullptr, &tot_bytes, 0u, 0u, dim);
                if (ts.has("mtp_norm.weight"))   load_vec_f32(ts, "mtp_norm.weight",   &st.d_out_norm, nullptr, &tot_bytes, 0u, 0u, dim);
                if (m5_load_matrix_slice(ts, "mtp_linear", dim, 2u * dim, 0u, dim, 0u, 2u * dim, e->opts.weight_mode, st.eh_proj, tot_bytes)) {
                    const std::string mp = "mtp_layers.0";
                    if (m5_has_prefix(ts, mp + ".attention.wq")) {
                        st.has_attn = load_single_node(e, ts, mp, 0u, M5_NODE_SPARSE_ATTN, st.attn_node, tot_bytes, kv_tot,
                                                       true, mtp_bf16_kv, mtp_dsa_norm_eps);
                    }
                    if (m5_has_prefix(ts, mp + ".gate") || m5_has_prefix(ts, mp + ".feed_forward.gate")) {
                        st.has_ffn = load_single_node(e, ts, mp, 0u, M5_NODE_LATENT_MOE, st.ffn_node, tot_bytes, kv_tot, true);
                        if (st.has_ffn && st.has_attn && st.attn_node.has_shortcut_capture) {
                            st.ffn_node.uses_shortcut_in = true;
                        }
                    } else if (m5_has_prefix(ts, mp + ".ffn.ffn.w1") || m5_has_prefix(ts, mp + ".feed_forward.w1")) {
                        st.has_ffn = load_single_node(e, ts, mp, 0u, M5_NODE_DENSE_MLP, st.ffn_node, tot_bytes, kv_tot, true);
                    }
                    if (st.has_attn && st.has_ffn) {
                        st.loaded = true;
                        mtp_stages.push_back(std::move(st));
                        mtp_repeated_layer = true;
                        mtp_depth = std::min<uint32_t>(cfg_mtp_depth, 3u);
                    } else {
                        st.free_gpu();
                    }
                } else {
                    st.free_gpu();
                }
            } else {
                for (uint32_t d = 0u; d < std::min<uint32_t>(cfg_mtp_depth, 3u); ++d) {
                    const std::string mp = [&]() -> std::string {
                        for (const std::string& cand : {
                            "mtp.layers." + std::to_string(d),
                            "mtp." + std::to_string(d),
                            "model.mtp." + std::to_string(d),
                            "model.mtp.layers." + std::to_string(d)
                        }) {
                            if (m5_has_prefix(ts, cand + ".eh_proj") || ts.has(cand + ".enorm.weight") ||
                                ts.has(cand + ".attention_norm.weight") || ts.has(cand + ".input_layernorm.weight")) {
                                return cand;
                            }
                        }
                        return std::string();
                    }();
                    if (mp.empty()) break;

                    MtpStage st{};
                    const std::string en = m5_find_vec(ts, { mp + ".enorm.weight", mp + ".embed_norm.weight" });
                    const std::string hn = m5_find_vec(ts, { mp + ".hnorm.weight", mp + ".hidden_norm.weight" });
                    if (!en.empty()) load_vec_f32(ts, en, &st.d_enorm, nullptr, &tot_bytes, 0u, 0u, dim);
                    if (!hn.empty()) load_vec_f32(ts, hn, &st.d_hnorm, nullptr, &tot_bytes, 0u, 0u, dim);
                    const std::string eh = m5_find_prefix(ts, { mp + ".eh_proj", mp + ".proj" });
                    if (!eh.empty()) {
                        if (!m5_load_matrix_slice(ts, eh, dim, 2u * dim, 0u, dim, 0u, 2u * dim, e->opts.weight_mode, st.eh_proj, tot_bytes)) {
                            st.free_gpu();
                            break;
                        }
                    }
                    if (m5_has_prefix(ts, mp + ".attention.wq") || m5_has_prefix(ts, mp + ".self_attn.q_proj")) {
                        st.has_attn = load_single_node(e, ts, mp, d, M5_NODE_SPARSE_ATTN, st.attn_node, tot_bytes, kv_tot);
                    }
                    if (m5_has_prefix(ts, mp + ".feed_forward.gate") || m5_has_prefix(ts, mp + ".mlp.gate")) {
                        st.has_ffn = load_single_node(e, ts, mp, d, M5_NODE_LATENT_MOE, st.ffn_node, tot_bytes, kv_tot);
                    } else if (m5_has_prefix(ts, mp + ".feed_forward.w1") || m5_has_prefix(ts, mp + ".mlp.gate_proj")) {
                        st.has_ffn = load_single_node(e, ts, mp, d, M5_NODE_DENSE_MLP, st.ffn_node, tot_bytes, kv_tot);
                    }
                    const std::string on = m5_find_vec(ts, { mp + ".final_norm.weight", mp + ".norm.weight" });
                    if (!on.empty()) load_vec_f32(ts, on, &st.d_out_norm, nullptr, &tot_bytes, 0u, 0u, dim);
                    st.loaded = true;
                    mtp_stages.push_back(std::move(st));
                    ++mtp_depth;
                }
            }
            if (mtp_depth > 0u) {
                cudaMalloc(&d_last_h,     static_cast<size_t>(dim) * sizeof(float));
                cudaMalloc(&d_mtp_R,      static_cast<size_t>(num_residuals) * dim * sizeof(float));
                cudaMalloc(&d_mtp_tok,    16ULL * sizeof(int32_t));
                cudaMalloc(&d_mtp_sync_h, 4ULL * static_cast<size_t>(dim) * sizeof(float));
                if (!ensure_mtp_buffers(16u)) {
                    free_gpu();
                    return false;
                }
                if (mtp_repeated_layer) {
                    mtp_hist_cap = std::min<uint32_t>(max_seq, 16384u);
                    if (cudaMalloc(&d_mtp_hist_h,   static_cast<size_t>(mtp_hist_cap) * dim * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&d_mtp_hist_ids, static_cast<size_t>(mtp_hist_cap) * sizeof(int32_t)) != cudaSuccess) {
                        if (d_mtp_hist_h)   { cudaFree(d_mtp_hist_h);   d_mtp_hist_h = nullptr; }
                        if (d_mtp_hist_ids) { cudaFree(d_mtp_hist_ids); d_mtp_hist_ids = nullptr; }
                        mtp_hist_cap = 0u;
                    }
                }
            }
        }

        /* 6. Graph staging & scratch preallocation */
        if (cudaMalloc(&d_graph_pos, sizeof(int32_t)) != cudaSuccess ||
            cudaHostAlloc(&h_pos_pin, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            free_gpu();
            return false;
        }
        if (!ensure_scratch(16u)) {
            free_gpu();
            return false;
        }
        graph_eligible = (tp_ws == 1u); /* Graph capture active on single-Spark; multi-Spark uses dynamic stream */

        /* Quantization summary */
        bool dense_is_bf16 = false;
        for (const auto& nd : nodes) {
            if (nd.kind == M5_NODE_LINEAR_ATTN && nd.lin_wq.kind == MAT_BF16) { dense_is_bf16 = true; break; }
            if (nd.kind == M5_NODE_SPARSE_ATTN && nd.attn_wq.kind == MAT_BF16) { dense_is_bf16 = true; break; }
        }
        const char* qsum = "BF16";
        for (const auto& nd : nodes) {
            if (nd.kind == M5_NODE_LATENT_MOE) {
                if (nd.exp_fmt == M5_EXP_MXFP4) { qsum = dense_is_bf16 ? "MXFP4+BF16" : "MXFP4+FP8_UE8M0"; break; }
                if (nd.exp_fmt == M5_EXP_MOE3D) {
                    if (nd.moe3d_gate.kind == MOE3D_MXFP8)  { qsum = "FP8_UE8M0"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_NVFP4)  { qsum = "NVFP4"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_AFFINE) { qsum = "MLX-Affine"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_JANGH2) { qsum = "JANGH2"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_JANGT)  { qsum = "JANGT"; break; }
                }
            }
        }
        snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "%s", qsum);
        loaded = true;
        return true;
    }

    void embed_rows(be_engine* e, const int32_t* d_ids, uint32_t M, float* d_out) {
        const uint32_t H = dim;
        const bool pdl = frontier_pdl_enabled();
        if (e->embed_tokens.kind == MAT_MXFP8) {
            bloodengine::spark::mistral5::m5_pdl_launch(
                e->stream, dim3((H + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                bloodengine::spark::mistral5::k_m5_embed_mxfp8_pdl,
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_out, M, H, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
            k_eng_embed_affine<<<dim3((H + 255u) >> 8u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
            k_eng_embed_fp4_micro<<<dim3((H + 255u) >> 8u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
        } else {
            uint32_t et = (e->embed_tokens.kind == MAT_F32) ? 0u : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
            k_eng_embed_dense<<<dim3((H + 255u) >> 8u, M), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, d_ids, d_out, M, H, et, e->embed_scale);
        }
        e->cur_launches++;
    }

    bool run_node(
        be_engine* e, Node& N, float* d_R_cur,
        uint32_t M, uint32_t start_pos, const int32_t* d_start_pos,
        bool graph_mode, bool& shared_topk_valid, bool record_verify_slots = false)
    {
        using namespace bloodengine::spark::mistral5;
        using namespace bloodengine::spark::mistral5_rt;
        const bool pdl = frontier_pdl_enabled();

        /* 0. Paired Shortcut MoE pre-mixer capture (`shortcut_moe_pos1`):
         *    Captures `RMSNorm(shortcut_reader(R_pre), shortcut_moe_pre_norm)` BEFORE mixer writes! */
        if (N.has_shortcut_capture && d_shortcut_in != nullptr) {
            if (N.use_plain_residual) {
                m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                    k_m5_rmsnorm_rows_pdl, d_R_cur, N.d_shortcut_pre_norm, d_shortcut_in, M, dim, rms_eps);
            } else {
                m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                    k_m5_wide_res_read_norm_pdl,
                    d_R_cur, N.d_shortcut_read_logit, N.d_shortcut_pre_norm,
                    d_shortcut_in, static_cast<float*>(nullptr),
                    M, num_residuals, dim, rms_eps, wide_res_read_mode);
            }
            e->cur_launches++;
        }

        /* 1. Pre-Norm (Fused 3-stream Wide-Residual Read-Mix + RMSNorm OR plain single-stream RMSNorm) */
        const bool need_mix = (!N.use_plain_residual) && (N.kind == M5_NODE_SPARSE_ATTN) &&
                              N.has_indexer && (N.d_idx_q_in_norm != nullptr) && (N.d_idx_q_in_norm_b == nullptr);
        if (N.use_plain_residual) {
            m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_m5_rmsnorm_rows_pdl, d_R_cur, N.d_norm, e->d_norm, M, dim, rms_eps);
        } else {
            m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_m5_wide_res_read_norm_pdl,
                d_R_cur, N.conn.d_read_logit, N.d_norm, e->d_norm, need_mix ? d_x_mix : static_cast<float*>(nullptr),
                M, num_residuals, dim, rms_eps, wide_res_read_mode);
        }
        e->cur_launches++;

        if (N.kind == M5_NODE_LINEAR_ATTN) {
            const uint32_t h_r   = N.lin_num_householder;
            const uint32_t q_dim = N.lin_hk_loc * N.lin_dk;
            const uint32_t k_dim = N.lin_hk_loc * h_r * N.lin_dk;
            const uint32_t v_dim = N.lin_hv_loc * h_r * N.lin_dv;

            run_linear(e, N.lin_wq,      e->d_norm, d_lin_q,     M, true);
            run_linear(e, N.lin_wk,      e->d_norm, d_lin_k,     M, true);
            run_linear(e, N.lin_wv,      e->d_norm, d_lin_v,     M, true);
            run_linear(e, N.lin_w_beta,  e->d_norm, d_lin_beta,  M, true);
            run_linear(e, N.lin_w_decay, e->d_norm, d_lin_decay, M, true);
            if (N.lin_wo_gate.kind != MAT_NONE) {
                run_linear(e, N.lin_wo_gate, e->d_norm, d_lin_gate, M, true);
            }

            /* Separate q_conv1d, k_conv1d, v_conv1d + SiLU -> packed d_lin_qkv */
            const uint32_t tot_c = q_dim + k_dim + v_dim;
            float* sl_qc  = (record_verify_slots && M <= kMaxSpecSlots) ? N.d_snap_qc  : nullptr;
            float* sl_kc  = (record_verify_slots && M <= kMaxSpecSlots) ? N.d_snap_kc  : nullptr;
            float* sl_vc  = (record_verify_slots && M <= kMaxSpecSlots) ? N.d_snap_vc  : nullptr;
            float* sl_ssm = (record_verify_slots && M <= kMaxSpecSlots) ? N.d_snap_ssm : nullptr;
            if (h_r > 1u) {
                m5_pdl_launch(e->stream, dim3((tot_c + 255u) >> 8u), dim3(256u), 0u, pdl,
                    k_m5_conv1d_gdp_qkv_silu_pdl,
                    d_lin_q, d_lin_k, d_lin_v,
                    N.d_q_conv_w, N.d_k_conv_w, N.d_v_conv_w,
                    N.d_q_conv_b, N.d_k_conv_b, N.d_v_conv_b,
                    N.d_q_conv_st, N.d_k_conv_st, N.d_v_conv_st,
                    d_lin_qkv, M, q_dim, k_dim, v_dim, N.lin_conv_k, 1u,
                    sl_qc, sl_kc, sl_vc);
                e->cur_launches++;

                /* Exact Gated DeltaProduct (num_householder = H_r) recurrence (Law-7 0-ULP for ALL M!) */
                m5_pdl_launch(e->stream, dim3((N.lin_dv + 31u) >> 5u, N.lin_hv_loc), dim3(128u), 0u, pdl,
                    k_m5_gdp_decode_step_pdl,
                    d_lin_qkv, d_lin_decay, d_lin_beta, N.d_a_log, N.d_dt_bias,
                    N.d_ssm_st, d_lin_y, M, N.lin_hk_loc, N.lin_hv_loc, N.lin_dk, N.lin_dv,
                    h_r, N.lin_decay_lower_bound, sl_ssm);
                m5_pdl_launch(e->stream, dim3(M, N.lin_hv_loc), dim3(128u), 0u, pdl,
                    k_m5_gdn_post_norm_gate_pdl,
                    d_lin_y, (N.lin_wo_gate.kind != MAT_NONE) ? d_lin_gate : static_cast<const float*>(nullptr),
                    N.d_o_norm, d_lin_y, M, N.lin_hv_loc, N.lin_dv, rms_eps,
                    N.lin_gate_sigmoid ? 1u : 0u, N.lin_o_norm_per_head ? 1u : 0u,
                    N.lin_norm_before_gate ? 1u : 0u);
                e->cur_launches += 2u;
            } else {
                m5_pdl_launch(e->stream, dim3((tot_c + 255u) >> 8u), dim3(256u), 0u, pdl,
                    k_m5_conv1d_qkv_silu_pdl,
                    d_lin_q, d_lin_k, d_lin_v,
                    N.d_q_conv_w, N.d_k_conv_w, N.d_v_conv_w,
                    N.d_q_conv_b, N.d_k_conv_b, N.d_v_conv_b,
                    N.d_q_conv_st, N.d_k_conv_st, N.d_v_conv_st,
                    d_lin_qkv, M, q_dim, v_dim, N.lin_conv_k, 1u,
                    sl_qc, sl_kc, sl_vc);
                e->cur_launches++;

                /* M >= 17: 2-phase Ozaki-3P TC WY-64 prefill when eligible; M <= 16: Law-7 0-ULP strict-PDL decode! */
                const bool use_wy64_tc = (!graph_mode) && (!e->exact_prefill_parity) && (!record_verify_slots) && (M >= 17u) &&
                                         (!N.lin_decay_per_channel) && (!N.lin_o_norm_per_head) &&
                                         N.lin_norm_before_gate && (N.lin_dk <= 128u) && (N.lin_dv <= 128u);
                if (use_wy64_tc) {
                    if (bloodengine::spark::hybrids::launch_spark_gdn_wy64_prefill(
                            d_lin_qkv,
                            (N.lin_wo_gate.kind != MAT_NONE) ? d_lin_gate : static_cast<const float*>(nullptr),
                            d_lin_decay, d_lin_beta, N.d_a_log, N.d_dt_bias, N.d_o_norm,
                            N.d_ssm_st, d_lin_y, wy64_sc,
                            M, N.lin_hk_loc, N.lin_hv_loc, N.lin_dk, N.lin_dv,
                            rms_eps, N.lin_gate_sigmoid ? 1u : 0u, e->stream, pdl) != cudaSuccess) {
                        return false;
                    }
                    e->cur_launches += 3u;
                } else {
                    m5_pdl_launch(e->stream, dim3((N.lin_dv + 31u) >> 5u, N.lin_hv_loc), dim3(128u), 0u, pdl,
                        k_m5_gdn_decode_step_pdl,
                        d_lin_qkv, d_lin_decay, d_lin_beta, N.d_a_log, N.d_dt_bias,
                        N.d_ssm_st, d_lin_y, M, N.lin_hk_loc, N.lin_hv_loc, N.lin_dk, N.lin_dv,
                        N.lin_decay_per_channel ? 1u : 0u, sl_ssm);
                    m5_pdl_launch(e->stream, dim3(M, N.lin_hv_loc), dim3(128u), 0u, pdl,
                        k_m5_gdn_post_norm_gate_pdl,
                        d_lin_y, (N.lin_wo_gate.kind != MAT_NONE) ? d_lin_gate : static_cast<const float*>(nullptr),
                        N.d_o_norm, d_lin_y, M, N.lin_hv_loc, N.lin_dv, rms_eps,
                        N.lin_gate_sigmoid ? 1u : 0u, N.lin_o_norm_per_head ? 1u : 0u,
                        N.lin_norm_before_gate ? 1u : 0u);
                    e->cur_launches += 2u;
                }
            }

            run_linear(e, N.lin_wo, d_lin_y, d_sub_out, M, true);
            if (N.lin_needs_allreduce && !frontier_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_lin_o")) return false;
        } else if (N.kind == M5_NODE_SPARSE_ATTN) {
            run_linear(e, N.attn_wq, e->d_norm, d_attn_q, M, true);
            run_linear(e, N.attn_wk, e->d_norm, d_attn_k, M, true);
            run_linear(e, N.attn_wv, e->d_norm, d_attn_v, M, true);

            if (N.d_q_norm) {
                m5_pdl_launch(e->stream, dim3(q_heads_loc, M), dim3(256u), 0u, pdl,
                    k_m5_head_rmsnorm_pdl, d_attn_q, N.d_q_norm, M, q_heads_loc, head_dim, rms_eps);
                e->cur_launches++;
            }
            if (N.d_k_norm) {
                m5_pdl_launch(e->stream, dim3(n_kv_heads, M), dim3(256u), 0u, pdl,
                    k_m5_head_rmsnorm_pdl, d_attn_k, N.d_k_norm, M, n_kv_heads, head_dim, rms_eps);
                e->cur_launches++;
            }

            /* Write FP8 E4M3 g32 (or BF16) KV cache */
            const uint32_t n_grp = (head_dim + 31u) >> 5u;
            m5_pdl_launch(e->stream, dim3(n_kv_heads * n_grp, M), dim3(32u), 0u, pdl,
                k_m5_kv_write_fp8_pdl,
                d_attn_k, d_attn_v,
                N.d_k_fp8, N.d_k_sc, N.d_v_fp8, N.d_v_sc, N.d_k_bf16, N.d_v_bf16,
                M, n_kv_heads, head_dim, start_pos, max_seq, d_start_pos);
            e->cur_launches++;

            /* FP8 DSA Indexer: every layer with its own indexer weights runs its own indexer;
             * layers without indexer weights reuse previous layer's `d_idx_topk` when sharing is enabled! */
            const int32_t* active_topk = nullptr;
            if (N.has_indexer) {
                const float* q_in_src = e->d_norm;
                if (N.d_idx_q_in_norm_b != nullptr) {
                    /* Official NemoChonk LayerNorm(e->d_norm, q_input_norm.{weight,bias}, dsa.norm_eps) */
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_layernorm_rows_pdl, e->d_norm, N.d_idx_q_in_norm, N.d_idx_q_in_norm_b,
                        d_idx_q_in, M, dim, N.idx_norm_eps);
                    e->cur_launches++;
                    q_in_src = d_idx_q_in;
                } else if (N.d_idx_q_in_norm != nullptr) {
                    /* Legacy RMSNorm(d_x_mix) */
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_rmsnorm_rows_pdl, need_mix ? d_x_mix : e->d_norm, N.d_idx_q_in_norm, d_idx_q_in, M, dim, N.idx_norm_eps);
                    e->cur_launches++;
                    q_in_src = d_idx_q_in;
                }
                const float* wp_src = (N.d_idx_q_in_norm_b != nullptr) ? e->d_norm : q_in_src;
                run_linear(e, N.idx_wq_b,         q_in_src,  d_idx_q, M, true);
                run_linear(e, N.idx_wk,           e->d_norm, d_idx_k, M, true);
                run_linear(e, N.idx_weights_proj, wp_src,    d_idx_w, M, true);

                m5_pdl_launch(e->stream, dim3(M), dim3(128u), 0u, pdl,
                    k_m5_dsa_k_norm_write_fp8_pdl,
                    d_idx_k, N.d_idx_k_norm_w, N.d_idx_k_norm_b, N.d_idx_k_fp8, N.d_idx_k_sc,
                    M, dsa_head_dim, start_pos, max_seq, N.idx_norm_eps, d_start_pos);
                e->cur_launches++;

                const uint32_t score_stride = graph_mode ? max_seq : std::min<uint32_t>(start_pos + M, max_seq);
                if (graph_mode || (start_pos + M > dsa_topk)) {
                    if (!graph_mode && !ensure_dsa_buffers(M, score_stride)) return false;
                    if (d_idx_scores && d_idx_topk) {
                        m5_pdl_launch(e->stream, dim3((score_stride + 3u) >> 2u, M), dim3(128u), 0u, pdl,
                            k_m5_dsa_score_fp8_pdl,
                            d_idx_q, d_idx_w, N.d_idx_k_fp8, N.d_idx_k_sc, d_idx_scores,
                            M, dsa_n_heads, dsa_head_dim, start_pos, score_stride, d_start_pos, N.idx_weights_scale);
                        m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                            k_m5_dsa_radix_topk_pdl,
                            d_idx_scores, d_idx_topk, M, start_pos, score_stride, dsa_topk, 0u, d_start_pos);
                        e->cur_launches += 2u;
                        active_topk = d_idx_topk;
                        shared_topk_valid = true;
                    }
                }
            } else if (dsa_sharing_full && shared_topk_valid && d_idx_topk && (graph_mode || start_pos + M > dsa_topk)) {
                active_topk = d_idx_topk;
            }

            /* 8-Head-Sharing NoPE MQA Sparse/Dense Attention (consistent S=8 for M<=16 Law-7 0-ULP!) */
            const uint32_t num_splits = (M <= 16u) ? 8u : 1u;
            const uint32_t g_sz = q_heads_loc / n_kv_heads;
            const uint32_t c_per_kv = (g_sz + 7u) >> 3u;
            const float attn_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
            m5_pdl_launch(e->stream, dim3(num_splits, n_kv_heads * c_per_kv, M), dim3(256u), 0u, pdl,
                k_m5_mqa_sparse_attn_split_pdl,
                d_attn_q, N.d_k_fp8, N.d_k_sc, N.d_v_fp8, N.d_v_sc, N.d_k_bf16, N.d_v_bf16,
                active_topk,
                (num_splits > 1u) ? d_attn_partial : static_cast<float*>(nullptr),
                (num_splits == 1u) ? d_attn_o : static_cast<float*>(nullptr),
                M, q_heads_loc, n_kv_heads, head_dim, start_pos, dsa_topk, num_splits, attn_scale, d_start_pos);
            e->cur_launches++;
            if (num_splits > 1u) {
                m5_pdl_launch(e->stream, dim3(q_heads_loc, M), dim3(256u), 0u, pdl,
                    k_m5_mqa_split_reduce_pdl,
                    d_attn_partial, d_attn_o, M, q_heads_loc, head_dim, num_splits);
                e->cur_launches++;
            }

            run_linear(e, N.attn_wo, d_attn_o, d_sub_out, M, true);
            if (N.attn_needs_allreduce && !frontier_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_attn_o")) return false;
        } else if (N.kind == M5_NODE_DENSE_MLP) {
            run_linear(e, N.mlp_gate, e->d_norm, e->d_gate, M, true);
            const size_t n_act = static_cast<size_t>(M) * mlp_loc;
            if (N.mlp_is_relu2) {
                const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
                m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_act + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                    k_m5_clamped_relu2_pdl, e->d_gate, e->d_act, n_act, relu2_clamp_scale, inv_c);
                e->cur_launches++;
            } else {
                run_linear(e, N.mlp_up, e->d_norm, e->d_up, M, true);
                m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_act + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                    k_m5_swiglu_pdl, e->d_gate, e->d_up, e->d_act, n_act);
                e->cur_launches++;
            }
            run_linear(e, N.mlp_down, e->d_act, d_sub_out, M, true);
            if (N.mlp_needs_allreduce && !frontier_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_mlp_d")) return false;
        } else {
            /* M5_NODE_LATENT_MOE ('E') — supports BOTH shortcut_moe_pos1 (routed from pre-mixer d_shortcut_in,
             * shared from post-mixer e->d_norm) AND sequential MoE! */
            const uint32_t exp_dim   = N.has_latent ? moe_latent_dim : dim;
            const float* routed_src  = (N.uses_shortcut_in && d_shortcut_in != nullptr) ? d_shortcut_in : e->d_norm;
            const float* exp_in      = routed_src;
            float*       exp_out     = N.has_latent ? d_lat_out : d_sub_out;

            if (N.has_latent) {
                run_linear(e, N.latent_down_proj, routed_src, d_lat_in, M, true);
                if (N.d_latent_norm && !N.latent_norm_post_expert) {
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_rmsnorm_rows_pdl, d_lat_in, N.d_latent_norm, d_lat_norm, M, moe_latent_dim, rms_eps);
                    e->cur_launches++;
                    exp_in = d_lat_norm;
                } else {
                    exp_in = d_lat_in;
                }
            }

            if (N.exp_fmt != M5_EXP_MOE3D) {
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                if (!graph_mode && need_lg > e->moe_grp_logits_cap) {
                    destroy_graphs();
                    if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                    cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float));
                    e->moe_grp_logits_cap = need_lg;
                }
                run_linear(e, N.moe_router, routed_src, e->d_moe_grp_logits, M, true);
            }

            if (N.exp_fmt == M5_EXP_MXFP4) {
                uint32_t ml = 0u;
                const cudaError_t me = N.exp_is_relu2
                    ? launch_m5_moe_mxfp4_relu2_forward(
                          N.mxfp4_gate, N.mxfp4_down,
                          exp_in, e->d_moe_grp_logits, N.d_lb_bias, exp_out, m5_moe_sc,
                          M, moe_num_experts, moe_top_k, moe_routed_scale,
                          relu2_clamp_scale, moe_bias_on_logits ? 1u : 0u,
                          ep_start, ep_start + ep_count, false, pdl, e->stream, &ml)
                    : launch_m5_moe_mxfp4_forward(
                          N.mxfp4_gate, N.mxfp4_up, N.mxfp4_down,
                          exp_in, e->d_moe_grp_logits, N.d_lb_bias, exp_out, m5_moe_sc,
                          M, moe_num_experts, moe_top_k, moe_routed_scale,
                          ep_start, ep_start + ep_count, false, pdl, e->stream, &ml);
                if (me != cudaSuccess) return false;
                e->cur_launches += ml;
            } else if (N.exp_fmt == M5_EXP_BF16) {
                uint32_t ml = 0u;
                const cudaError_t me = N.exp_is_relu2
                    ? launch_m5_moe_bf16_relu2_forward(
                          N.bf16_gate, N.bf16_down,
                          exp_in, e->d_moe_grp_logits, N.d_lb_bias, exp_out, m5_moe_sc,
                          M, moe_num_experts, moe_top_k, moe_routed_scale,
                          relu2_clamp_scale, moe_bias_on_logits ? 1u : 0u,
                          ep_start, ep_start + ep_count, false, pdl, e->stream, &ml)
                    : launch_m5_moe_bf16_forward(
                          N.bf16_gate, N.bf16_up, N.bf16_down,
                          exp_in, e->d_moe_grp_logits, N.d_lb_bias, exp_out, m5_moe_sc,
                          M, moe_num_experts, moe_top_k, moe_routed_scale,
                          ep_start, ep_start + ep_count, false, pdl, e->stream, &ml);
                if (me != cudaSuccess) return false;
                e->cur_launches += ml;
            } else if (N.exp_fmt == M5_EXP_MOE3D) {
                run_moe3d_forward(
                    e, N.moe_router, N.d_lb_bias, N.moe3d_gate, N.moe3d_up, N.moe3d_down,
                    exp_in, routed_src, exp_out,
                    moe3d_sc, cap_m3_rg, cap_m3_ru, cap_m3_act, cap_m3_ar, cap_m3_ut, cap_m3_ids,
                    M, moe_num_experts, moe_top_k,
                    bloodengine::spark::moe3d::ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, moe_routed_scale,
                    bloodengine::spark::moe3d::ACT_SWIGLU, 0.0f, ep_start, ep_start + ep_count);
            } else {
                /* Per-expert EXL3 / GGUF / BeMatrix universal fallback */
                if (!m5_moe_sc.ensure(M, moe_top_k, moe_exp_hidden, exp_dim, ep_count)) return false;
                m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                    k_m5_moe_router_norm_sigmoid_pdl,
                    e->d_moe_grp_logits, N.d_lb_bias, m5_moe_sc.d_top_ids, m5_moe_sc.d_top_w,
                    M, moe_num_experts, moe_top_k, moe_routed_scale, moe_bias_on_logits ? 1u : 0u);
                e->cur_launches++;
                std::vector<int32_t> h_ids(static_cast<size_t>(M) * moe_top_k);
                cudaStreamSynchronize(e->stream);
                cudaMemcpy(h_ids.data(), m5_moe_sc.d_top_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
                cudaMemsetAsync(m5_moe_sc.d_down_slots, 0, static_cast<size_t>(M) * moe_top_k * exp_dim * sizeof(float), e->stream);
                const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* xm = exp_in + static_cast<size_t>(m) * exp_dim;
                    for (uint32_t k = 0u; k < moe_top_k; ++k) {
                        const uint32_t sl = m * moe_top_k + k;
                        const int32_t eid = h_ids[sl];
                        if (eid < static_cast<int32_t>(ep_start) || eid >= static_cast<int32_t>(ep_start + ep_count)) continue;
                        const uint32_t le = static_cast<uint32_t>(eid) - ep_start;
                        run_linear(e, N.exp_gate[le], xm, e->d_gate, 1u, false);
                        if (N.exp_is_relu2) {
                            m5_pdl_launch(e->stream, dim3((moe_exp_hidden + 255u) >> 8u), dim3(256u), 0u, pdl,
                                k_m5_clamped_relu2_pdl, e->d_gate, e->d_act, moe_exp_hidden, relu2_clamp_scale, inv_c);
                        } else {
                            run_linear(e, N.exp_up[le], xm, e->d_up, 1u, false);
                            m5_pdl_launch(e->stream, dim3((moe_exp_hidden + 255u) >> 8u), dim3(256u), 0u, pdl,
                                k_m5_swiglu_pdl, e->d_gate, e->d_up, e->d_act, moe_exp_hidden);
                        }
                        run_linear(e, N.exp_down[le], e->d_act, m5_moe_sc.d_down_slots + static_cast<size_t>(sl) * exp_dim, 1u, false);
                    }
                }
                m5_pdl_launch(e->stream, dim3((exp_dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                    k_m5_moe_weighted_reduce_pdl,
                    m5_moe_sc.d_down_slots, m5_moe_sc.d_top_ids, m5_moe_sc.d_top_w, exp_out,
                    M, moe_top_k, exp_dim, ep_start, ep_start + ep_count);
                e->cur_launches++;
            }

            if (N.has_latent) {
                /* EP AllReduce in compact latent space [M, L_lat] (4x smaller RoCEv2 payload!) */
                if (tp_ws > 1u && !frontier_allreduce_f32(e, d_lat_out, static_cast<size_t>(M) * moe_latent_dim, "m5_moe_ep")) return false;
                const float* lu_src = d_lat_out;
                /* Official NemoChonk: `routed_expert_norm` runs AFTER routed experts, BEFORE `routed_expert_up_proj`! */
                if (N.d_latent_norm && N.latent_norm_post_expert) {
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_rmsnorm_rows_pdl, d_lat_out, N.d_latent_norm, d_lat_norm, M, moe_latent_dim, rms_eps);
                    e->cur_launches++;
                    lu_src = d_lat_norm;
                }
                const float* lu_in = lu_src;
                if (N.lat_up_sharded) {
                    m5_pdl_launch(e->stream, dim3((N.lat_col_loc + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                        k_m5_slice_cols_pdl, lu_src, d_lat_slice, M, moe_latent_dim, N.lat_col_off, N.lat_col_loc);
                    e->cur_launches++;
                    lu_in = d_lat_slice;
                }
                run_linear(e, N.latent_up_proj, lu_in, d_sub_out, M, true);
                if (N.lat_up_sharded && !N.has_shared_expert) {
                    if (!frontier_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_lat_up")) return false;
                }
            } else if (tp_ws > 1u && !N.has_shared_expert) {
                if (!frontier_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_moe_ep")) return false;
            }

            /* Shared expert (`shortcut_moe_pos1`): runs on POST-mixer `e->d_norm` and adds to routed output! */
            if (N.has_shared_expert) {
                run_linear(e, N.sh_gate, e->d_norm, e->d_gate, M, true);
                const size_t n_sa = static_cast<size_t>(M) * sh_loc;
                if (N.sh_is_relu2) {
                    const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_sa + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_clamped_relu2_pdl, e->d_gate, e->d_act, n_sa, relu2_clamp_scale, inv_c);
                    e->cur_launches++;
                } else {
                    run_linear(e, N.sh_up, e->d_norm, e->d_up, M, true);
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_sa + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_swiglu_pdl, e->d_gate, e->d_up, e->d_act, n_sa);
                    e->cur_launches++;
                }
                run_linear(e, N.sh_down, e->d_act, d_sh_out, M, true);
                if (tp_ws > 1u && N.has_latent && !N.lat_up_sharded) {
                    if (!frontier_allreduce_f32(e, d_sh_out, static_cast<size_t>(M) * dim, "m5_sh_ar")) return false;
                    const size_t n_md = static_cast<size_t>(M) * dim;
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_add_inplace_pdl, d_sub_out, d_sh_out, n_md);
                    e->cur_launches++;
                } else {
                    const size_t n_md = static_cast<size_t>(M) * dim;
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_add_inplace_pdl, d_sub_out, d_sh_out, n_md);
                    e->cur_launches++;
                    if (tp_ws > 1u && (N.lat_up_sharded || N.sh_needs_allreduce)) {
                        if (!frontier_allreduce_f32(e, d_sub_out, n_md, "m5_moe_tot")) return false;
                    }
                }
            }
        }

        /* 2. Residual Write (Fused 3-stream Retention-Discounted Write OR plain single-stream add) */
        if (N.use_plain_residual) {
            const size_t n_md = static_cast<size_t>(M) * dim;
            m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                k_m5_add_inplace_pdl, d_R_cur, d_sub_out, n_md);
        } else {
            m5_pdl_launch(e->stream, dim3((dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                k_m5_wide_res_write_pdl,
                d_R_cur, d_sub_out, N.conn.d_write_logit, N.conn.d_retention_logit,
                M, num_residuals, dim, wide_res_write_mode, wide_res_max_forget);
        }
        e->cur_launches++;
        return true;
    }

    bool forward_rows_body(
        be_engine* e, const int32_t* d_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos,
        bool compute_logits, bool graph_mode, bool record_verify_slots = false)
    {
        using namespace bloodengine::spark::mistral5;
        const bool pdl = frontier_pdl_enabled();
        if (!graph_mode && !ensure_scratch(M)) return false;

        embed_rows(e, d_ids, M, e->d_x);
        m5_pdl_launch(e->stream, dim3((dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
            k_m5_wide_res_init_pdl, e->d_x, d_R, M, num_residuals, dim, wide_res_init_mode);
        e->cur_launches++;

        bool shared_topk_valid = false;
        for (auto& nd : nodes) {
            if (!run_node(e, nd, d_R, M, start_pos, d_start_pos, graph_mode, shared_topk_valid, record_verify_slots)) return false;
        }

        /* Final Wide-Residual Collapse -> e->d_x (pre-norm) & Final RMSNorm -> e->d_norm */
        m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_m5_wide_res_read_norm_pdl,
            d_R, output_conn.d_read_logit, e->d_final_norm, e->d_norm, e->d_x,
            M, num_residuals, dim, rms_eps, wide_res_read_mode);
        e->cur_launches++;

        /* Cache final token's hidden state for Native MTP-3 drafting:
         * Megatron MTP (`norm_strategy="megatron"`, `target_activation_layers="-1"`) consumes
         * PRE-`norm.weight` `e->d_x` directly into `mtp_norm_h`! */
        if (mtp_depth > 0u && d_last_h != nullptr) {
            const float* h_src = e->d_x;
            cudaMemcpyAsync(d_last_h, h_src + static_cast<size_t>(M - 1u) * dim,
                            static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            has_last_h = true;
            if (!d_start_pos) last_h_pos = start_pos + M - 1u;

            /* Record prefill trunk hidden states lazily (tiny D2D copy, 0 extra FLOPs if spec OFF!) */
            if (mtp_repeated_layer && !graph_mode && !e->prof_in_verify && !d_start_pos &&
                d_mtp_hist_h != nullptr && d_mtp_hist_ids != nullptr &&
                start_pos + M <= mtp_hist_cap) {
                cudaMemcpyAsync(d_mtp_hist_h + static_cast<size_t>(start_pos) * dim, e->d_x,
                                static_cast<size_t>(M) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(d_mtp_hist_ids + start_pos, d_ids,
                                static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);
                if (start_pos + M > mtp_hist_len) mtp_hist_len = start_pos + M;
            }
        }

        if (compute_logits) {
            run_lm_head_argmax(e, e->d_norm + static_cast<size_t>(M - 1u) * dim, 1u);
        }
        return !e->roce_fault;
    }

    bool prealloc_graph_scratch(be_engine* e) {
        if (!ensure_scratch(kMaxGraphM)) return false;
        if (!ensure_dsa_buffers(kMaxGraphM, max_seq)) return false;
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(kMaxGraphM, e->alloc_m_rows)) * moe_num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            destroy_graphs();
            if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
            if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) return false;
            e->moe_grp_logits_cap = need_lg;
        }
        const uint32_t exp_dim = (moe_latent_dim > 0u) ? moe_latent_dim : dim;
        if (!m5_moe_sc.ensure(kMaxGraphM, moe_top_k, moe_exp_hidden, exp_dim, ep_count)) return false;
        for (const auto& nd : nodes) {
            if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_LATENT_MOE &&
                nd.exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_MOE3D) {
                using namespace bloodengine::spark::moe3d;
                const bool rg = (nd.moe3d_gate.kind == MOE3D_JANGT || nd.moe3d_gate.kind == MOE3D_JANGH2);
                const bool ru = (nd.moe3d_up.kind   == MOE3D_JANGT || nd.moe3d_up.kind   == MOE3D_JANGH2);
                const bool ar = (nd.moe3d_down.kind == MOE3D_JANGT || nd.moe3d_down.kind == MOE3D_JANGH2);
                const bool ut = (nd.moe3d_gate.kind != nd.moe3d_up.kind);
                frontier_ensure_moe3d_scratch(e, moe3d_sc, cap_m3_rg, cap_m3_ru, cap_m3_act, cap_m3_ar, cap_m3_ut, cap_m3_ids,
                                              kMaxGraphM, moe_top_k, exp_dim, moe_exp_hidden, rg, ru, ar, ut);
                bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(moe3d_sc, kMaxGraphM, moe_top_k, exp_dim, moe_exp_hidden, exp_dim);
                break;
            }
        }
        return true;
    }

    bool forward_rows(
        be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits,
        bool record_verify_slots = false)
    {
        (void)h_ids;
        if (!loaded || !e || M == 0u) return false;
        if (!d_start_pos && (start_pos >= max_seq || M > max_seq - start_pos)) return false;
        if (M > graph_scratch_rows) {
            destroy_graphs();
            if (e->graph_ready) {
                cudaGraphExecDestroy(e->decode_exec);
                cudaGraphDestroy(e->decode_graph);
                e->graph_ready = false;
            }
            graph_scratch_rows = M;
        }

        /* Check if any MoE layer uses per-expert host sync fallback (not graph-safe) */
        bool has_perexp = false;
        for (const auto& nd : nodes) {
            if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_LATENT_MOE &&
                nd.exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_PEREXP) {
                has_perexp = true;
                break;
            }
        }

        const bool use_graph = graph_eligible && !has_perexp && (e->opts.use_cuda_graph != 0) &&
                               !e->prof_enabled && (d_start_pos == nullptr) &&
                               (M >= 1u && M <= kMaxGraphM) &&
                               (d_graph_pos != nullptr) && (h_pos_pin != nullptr);

        if (use_graph) {
            const uint32_t lg = record_verify_slots ? 3u : (!compute_logits ? 0u : (e->cert_head_ready ? 2u : 1u));
            if (graph_ready[M][lg] && graph_ids_ptr[M][lg] != d_ids) {
                cudaGraphExecDestroy(graph_execs[M][lg]);
                cudaGraphDestroy(graphs[M][lg]);
                graph_ready[M][lg]    = false;
                graph_hits[M][lg]     = 0u;
                graph_ids_ptr[M][lg]  = nullptr;
            }
            auto record_mtp_hist = [&]() {
                if (mtp_repeated_layer && !e->prof_in_verify && mtp_kv_pos == 0u &&
                    d_mtp_hist_h != nullptr && d_mtp_hist_ids != nullptr &&
                    start_pos + M <= mtp_hist_cap) {
                    cudaMemcpyAsync(d_mtp_hist_h + static_cast<size_t>(start_pos) * dim, e->d_x,
                                    static_cast<size_t>(M) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                    cudaMemcpyAsync(d_mtp_hist_ids + start_pos, d_ids,
                                    static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);
                    if (start_pos + M > mtp_hist_len) mtp_hist_len = start_pos + M;
                }
            };
            if (!graph_ready[M][lg] && graph_hits[M][lg] < 1u) {
                if (!prealloc_graph_scratch(e)) {
                    return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, record_verify_slots);
                }
                *h_pos_pin = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                const bool ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, record_verify_slots);
                if (ok) {
                    ++graph_hits[M][lg];
                    if (mtp_depth > 0u) { has_last_h = true; last_h_pos = start_pos + M - 1u; record_mtp_hist(); }
                }
                return ok;
            }
            if (!graph_ready[M][lg]) {
                if (!prealloc_graph_scratch(e)) {
                    return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, record_verify_slots);
                }
                *h_pos_pin = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool cap_ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, record_verify_slots);
                    cudaGraph_t g{};
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && cap_ok && g != nullptr) {
                        cudaGraphExec_t ge{};
                        if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) {
                            graphs[M][lg]         = g;
                            graph_execs[M][lg]    = ge;
                            graph_launches[M][lg] = e->cur_launches - l0;
                            graph_ids_ptr[M][lg]  = d_ids;
                            graph_ready[M][lg]    = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                if (graph_ready[M][lg]) {
                    cudaGraphLaunch(graph_execs[M][lg], e->stream);
                    e->cur_launches += graph_launches[M][lg];
                    if (mtp_depth > 0u) { has_last_h = true; last_h_pos = start_pos + M - 1u; record_mtp_hist(); }
                    return !e->roce_fault;
                }
                return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, record_verify_slots);
            }

            *h_pos_pin = static_cast<int32_t>(start_pos);
            cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaGraphLaunch(graph_execs[M][lg], e->stream);
            e->cur_launches += graph_launches[M][lg];
            if (mtp_depth > 0u) { has_last_h = true; last_h_pos = start_pos + M - 1u; record_mtp_hist(); }
            return !e->roce_fault;
        }

        return forward_rows_body(e, d_ids, M, start_pos, d_start_pos, compute_logits, false, record_verify_slots);
    }

    /* Native depth=3 MoE-MTP Zero-Replay Per-Slot Recurrent Rollback & Generation (Strict 0-ULP AR Parity!) */
    bool prepare_spec_rollback(be_engine*) {
        if (spec_snap_ready) return true;
        for (auto& nd : nodes) {
            if (nd.kind != bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN) continue;
            const uint32_t km1 = (nd.lin_conv_k > 1u) ? (nd.lin_conv_k - 1u) : 1u;
            const uint32_t h_r = nd.lin_num_householder;
            const size_t q_cb = static_cast<size_t>(nd.lin_hk_loc) * nd.lin_dk * km1 * sizeof(float);
            const size_t k_cb = static_cast<size_t>(nd.lin_hk_loc) * h_r * nd.lin_dk * km1 * sizeof(float);
            const size_t v_cb = static_cast<size_t>(nd.lin_hv_loc) * h_r * nd.lin_dv * km1 * sizeof(float);
            const size_t sb   = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_dk * nd.lin_dv * sizeof(float);
            if ((!nd.d_snap_qc  && cudaMalloc(&nd.d_snap_qc,  q_cb * kMaxSpecSlots) != cudaSuccess) ||
                (!nd.d_snap_kc  && cudaMalloc(&nd.d_snap_kc,  k_cb * kMaxSpecSlots) != cudaSuccess) ||
                (!nd.d_snap_vc  && cudaMalloc(&nd.d_snap_vc,  v_cb * kMaxSpecSlots) != cudaSuccess) ||
                (!nd.d_snap_ssm && cudaMalloc(&nd.d_snap_ssm, sb   * kMaxSpecSlots) != cudaSuccess)) {
                return false;
            }
        }
        spec_snap_ready = true;
        return true;
    }

    bool restore_recurrent_state_slot(be_engine* e, uint32_t slot) {
        if (!spec_snap_ready || slot >= kMaxSpecSlots) return false;
        for (auto& nd : nodes) {
            if (nd.kind != bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN) continue;
            const uint32_t km1 = (nd.lin_conv_k > 1u) ? (nd.lin_conv_k - 1u) : 1u;
            const uint32_t h_r = nd.lin_num_householder;
            const size_t q_elems = static_cast<size_t>(nd.lin_hk_loc) * nd.lin_dk * km1;
            const size_t k_elems = static_cast<size_t>(nd.lin_hk_loc) * h_r * nd.lin_dk * km1;
            const size_t v_elems = static_cast<size_t>(nd.lin_hv_loc) * h_r * nd.lin_dv * km1;
            const size_t s_elems = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_dk * nd.lin_dv;
            cudaMemcpyAsync(nd.d_q_conv_st, nd.d_snap_qc  + static_cast<size_t>(slot) * q_elems, q_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            cudaMemcpyAsync(nd.d_k_conv_st, nd.d_snap_kc  + static_cast<size_t>(slot) * k_elems, k_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            cudaMemcpyAsync(nd.d_v_conv_st, nd.d_snap_vc  + static_cast<size_t>(slot) * v_elems, v_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            cudaMemcpyAsync(nd.d_ssm_st,    nd.d_snap_ssm + static_cast<size_t>(slot) * s_elems, s_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        }
        return true;
    }

    /* Run one batched forward pass through an MTP stage (M >= 1 tokens at MTP KV pos `mtp_pos`).
     * Writes UN-NORMALIZED pre-`mtp_norm` output to `d_h_out` (chained across d=0..2),
     * and applies final `mtp_norm` into `e->d_norm` for `lm_head`! */
    bool run_mtp_stage_batch(
        be_engine* e, MtpStage& st,
        const int32_t* d_ids, const float* d_h_in,
        uint32_t M, uint32_t mtp_pos, float* d_h_out, bool compute_norm_out = true)
    {
        using namespace bloodengine::spark::mistral5;
        if (!st.loaded || M == 0u || mtp_pos + M > max_seq) return false;
        const bool pdl = frontier_pdl_enabled();
        if (!ensure_scratch(M) || !ensure_mtp_buffers(M)) return false;

        embed_rows(e, d_ids, M, d_mtp_emb);
        m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_m5_concat_eh_norm_pdl, d_mtp_emb, d_h_in, st.d_enorm, st.d_hnorm, d_mtp_cat, M, dim, rms_eps);
        e->cur_launches++;
        if (st.eh_proj.kind != MAT_NONE) {
            run_linear(e, st.eh_proj, d_mtp_cat, d_h_out, M, true);
        } else {
            if (d_h_out != d_h_in) {
                cudaMemcpyAsync(d_h_out, d_h_in, static_cast<size_t>(M) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            }
            const size_t n_md = static_cast<size_t>(M) * dim;
            m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                k_m5_add_inplace_pdl, d_h_out, d_mtp_emb, n_md);
            e->cur_launches++;
        }

        bool sh_valid = false;
        if (st.use_plain_residual) {
            if (st.has_attn && !run_node(e, st.attn_node, d_h_out, M, mtp_pos, nullptr, false, sh_valid)) return false;
            if (st.has_ffn  && !run_node(e, st.ffn_node,  d_h_out, M, mtp_pos, nullptr, false, sh_valid)) return false;
            if (compute_norm_out) {
                const float* fnorm = st.d_out_norm ? st.d_out_norm : e->d_final_norm;
                m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                    k_m5_rmsnorm_rows_pdl, d_h_out, fnorm, e->d_norm, M, dim, rms_eps);
                e->cur_launches++;
            }
        } else {
            /* Legacy 3-stream MTP stage (M == 1) */
            m5_pdl_launch(e->stream, dim3((dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                k_m5_wide_res_init_pdl, d_h_out, d_mtp_R, M, num_residuals, dim, wide_res_init_mode);
            e->cur_launches++;
            if (st.has_attn && !run_node(e, st.attn_node, d_mtp_R, M, mtp_pos, nullptr, false, sh_valid)) return false;
            if (st.has_ffn  && !run_node(e, st.ffn_node,  d_mtp_R, M, mtp_pos, nullptr, false, sh_valid)) return false;
            const float* fnorm = st.d_out_norm ? st.d_out_norm : e->d_final_norm;
            m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_m5_wide_res_read_norm_pdl,
                d_mtp_R, nullptr, fnorm, e->d_norm, d_h_out, M, num_residuals, dim, rms_eps, wide_res_read_mode);
            e->cur_launches++;
        }
        return !e->roce_fault;
    }

    /* Propose up to `depth` (<= 3) draft tokens using Native MoE-MTP stages */
    bool mtp_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t max_k, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        if (!has_native_spec() || !has_last_h || max_k == 0u) return false;
        const uint32_t K = std::min<uint32_t>(max_k, mtp_depth);

        /* Lazy catch-up sync of `mtp_layers.0` KV cache for prompt tokens [mtp_kv_pos .. pos - 2] */
        if (mtp_repeated_layer && pos >= 2u && mtp_kv_pos + 1u < pos &&
            d_mtp_hist_h != nullptr && d_mtp_hist_ids != nullptr && mtp_hist_len >= pos) {
            const uint32_t max_chunk = std::min<uint32_t>(e->max_m, 256u);
            while (mtp_kv_pos + 1u < pos) {
                const uint32_t chunk = std::min<uint32_t>((pos - 1u) - mtp_kv_pos, max_chunk);
                if (!run_mtp_stage_batch(
                        e, mtp_stages[0],
                        d_mtp_hist_ids + mtp_kv_pos + 1u,
                        d_mtp_hist_h   + static_cast<size_t>(mtp_kv_pos) * dim,
                        chunk, mtp_kv_pos, d_mtp_h, false)) {
                    return false;
                }
                mtp_kv_pos += chunk;
            }
        }

        cudaMemcpyAsync(d_mtp_h, d_last_h, static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        int32_t cur_tok = anchor_tok;
        const uint32_t base_mtp_pos = (mtp_repeated_layer && pos > 0u) ? (pos - 1u) : pos;

        for (uint32_t d = 0u; d < K; ++d) {
            const uint32_t kv_p = base_mtp_pos + d;
            if (kv_p >= max_seq) break;
            auto& st = mtp_repeated_layer ? mtp_stages[0] : mtp_stages[d];
            if (!st.loaded) break;

            cudaMemcpyAsync(d_mtp_tok, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            if (!run_mtp_stage_batch(e, st, d_mtp_tok, d_mtp_h, 1u, kv_p, d_mtp_h, true)) return false;

            run_lm_head_argmax(e, e->d_norm, 1u);
            if (e->roce_fault) return false;
            int32_t next_draft = 0;
            cudaMemcpyAsync(&next_draft, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
            out_draft.push_back(next_draft);
            cur_tok = next_draft;
        }
        return !out_draft.empty();
    }

    /* Full Native depth=3 MoE-MTP speculative step with ZERO-REPLAY O(1) rollback & strict 0-ULP AR parity! */
    bool generate_mtp_spec(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        uint32_t max_emit,
        int32_t eos_token_id,
        int32_t out_toks[4],
        uint32_t& out_count,
        uint32_t& out_drafted,
        uint32_t& out_accepted)
    {
        out_count = out_drafted = out_accepted = 0u;
        if (!loaded || !e || max_emit == 0u) return false;
        const uint32_t ctx_rem = (pos + 1u < max_seq) ? (max_seq - 1u - pos) : 0u;
        const uint32_t req_k = (e->opts.draft_k > 0u) ? std::min<uint32_t>(e->opts.draft_k, mtp_depth) : mtp_depth;
        const uint32_t K = (has_native_spec() && has_last_h && max_emit > 1u && ctx_rem > 1u)
                         ? std::min<uint32_t>(req_k, std::min(max_emit, ctx_rem) - 1u) : 0u;

        std::vector<int32_t> draft;
        if (K == 0u || !prepare_spec_rollback(e) || !mtp_propose(e, anchor_tok, pos, K, draft) || draft.empty()) {
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
            if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, true)) return false;
            if (cudaMemcpyAsync(&out_toks[0], e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
            out_count = 1u;
            return !e->roce_fault;
        }

        const uint32_t kd = static_cast<uint32_t>(draft.size());
        const uint32_t W  = kd + 1u;
        out_drafted = kd;
        int32_t verify_ids[4] = { anchor_tok, 0, 0, 0 };
        for (uint32_t j = 0u; j < kd; ++j) verify_ids[j + 1u] = draft[j];

        if (cudaMemcpyAsync(e->d_tok_in, verify_ids, W * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
        e->prof_in_verify = true;
        if (!forward_rows(e, e->d_tok_in, verify_ids, W, pos, nullptr, false, true)) {
            e->prof_in_verify = false;
            return false;
        }
        run_lm_head_argmax(e, e->d_norm, W);
        e->prof_in_verify = false;
        if (e->roce_fault) return false;

        int32_t preds[4] = { 0, 0, 0, 0 };
        if (cudaMemcpyAsync(preds, e->d_argmax, W * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;

        uint32_t acc = 0u;
        for (uint32_t j = 0u; j <= kd; ++j) {
            const int32_t p = preds[j];
            if (out_count < max_emit) out_toks[out_count++] = p;
            if (j < kd && p == draft[j]) {
                ++acc;
                if (e->is_eos(p, eos_token_id)) break;
            } else {
                break;
            }
        }
        out_accepted = acc;

        /* Zero-Replay O(1) Recurrent Rollback: restore exact post-token `acc` snapshot (~0.1 ms, 0 trunk replay, 0-ULP)! */
        if (acc < kd) {
            if (!restore_recurrent_state_slot(e, acc)) return false;
            cudaMemcpyAsync(d_last_h, e->d_x + static_cast<size_t>(acc) * dim,
                            static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            last_h_pos = pos + acc;
        }

        /* Keep repeated MTP KV cache synced with exact pre-norm trunk hidden states for accepted drafts [pos .. pos + acc - 1]!
         * (Slot pos - 1 was already populated with exact (anchor_tok, trunk_h[pos - 1]) during draft step d=0.) */
        if (mtp_repeated_layer && !mtp_stages.empty()) {
            if (acc > 0u && d_mtp_sync_h != nullptr && d_mtp_tok != nullptr && pos + acc <= max_seq) {
                cudaMemcpyAsync(d_mtp_sync_h, e->d_x,
                                static_cast<size_t>(acc) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(d_mtp_tok, &verify_ids[1],
                                static_cast<size_t>(acc) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                if (!run_mtp_stage_batch(e, mtp_stages[0], d_mtp_tok, d_mtp_sync_h, acc, pos, d_mtp_h, false)) return false;
            }
            mtp_kv_pos = pos + acc;
        }
        return !e->roce_fault;
    }

    void reset_state(be_engine* e) {
        if (!loaded || !e) return;
        for (auto& nd : nodes) {
            if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN) {
                const uint32_t km1 = (nd.lin_conv_k > 1u) ? (nd.lin_conv_k - 1u) : 1u;
                const uint32_t h_r = nd.lin_num_householder;
                const size_t q_cb = static_cast<size_t>(nd.lin_hk_loc) * nd.lin_dk * km1 * sizeof(float);
                const size_t k_cb = static_cast<size_t>(nd.lin_hk_loc) * h_r * nd.lin_dk * km1 * sizeof(float);
                const size_t v_cb = static_cast<size_t>(nd.lin_hv_loc) * h_r * nd.lin_dv * km1 * sizeof(float);
                const size_t sb   = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_dk * nd.lin_dv * sizeof(float);
                if (nd.d_q_conv_st) cudaMemsetAsync(nd.d_q_conv_st, 0, q_cb, e->stream);
                if (nd.d_k_conv_st) cudaMemsetAsync(nd.d_k_conv_st, 0, k_cb, e->stream);
                if (nd.d_v_conv_st) cudaMemsetAsync(nd.d_v_conv_st, 0, v_cb, e->stream);
                if (nd.d_ssm_st)    cudaMemsetAsync(nd.d_ssm_st,    0, sb,   e->stream);
            }
        }
        has_last_h   = false;
        last_h_pos   = 0u;
        mtp_hist_len = 0u;
        mtp_kv_pos   = 0u;
    }

    void free_gpu() {
        destroy_graphs();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (auto& nd : nodes) nd.free_gpu();
        nodes.clear();
        output_conn.free_gpu();
        for (auto& st : mtp_stages) st.free_gpu();
        mtp_stages.clear();
        cf(d_last_h); cf(d_mtp_emb); cf(d_mtp_cat); cf(d_mtp_h); cf(d_mtp_R); cf(d_mtp_tok);
        cf(d_mtp_sync_h); cf(d_mtp_hist_h); cf(d_mtp_hist_ids);
        cf(d_R); cf(d_x_mix); cf(d_shortcut_in); cf(d_sub_out); cf(d_sh_out);
        cf(d_lin_q); cf(d_lin_k); cf(d_lin_v); cf(d_lin_qkv);
        cf(d_lin_beta); cf(d_lin_decay); cf(d_lin_gate); cf(d_lin_y);
        cf(d_attn_q); cf(d_attn_k); cf(d_attn_v); cf(d_attn_o); cf(d_attn_partial);
        cf(d_idx_q_in); cf(d_idx_q); cf(d_idx_k); cf(d_idx_w); cf(d_idx_scores); cf(d_idx_topk);
        cf(d_lat_in); cf(d_lat_norm); cf(d_lat_out); cf(d_lat_slice);
        cf(d_graph_pos);
        if (h_pos_pin) { cudaFreeHost(h_pos_pin); h_pos_pin = nullptr; }
        wy64_sc.free_all();
        m5_moe_sc.free_all();
        frontier_free_moe3d_scratch(moe3d_sc);
        scratch_m_cap = 0u;
        mtp_buf_m_cap = mtp_hist_cap = mtp_hist_len = mtp_kv_pos = 0u;
        idx_scores_cap = idx_topk_cap = 0u;
        loaded = false;
        spec_snap_ready = false;
        has_last_h = false;
    }
};
