/*
 * spark_frontier_hy41.cuh — Complete Hy4.1-Flash (`hy_v4_flash`) Runtime for NVIDIA DGX Spark
 *                           (1x / 2x / 4x Switchless ConnectX-7 RoCEv2 Ring, sm_121a).
 *
 * Included directly inside `spark_engine.cu` after `spark_frontier_common.cuh`.
 *
 * Architecture & Format Coverage (L=42, D=3072, V=120832, eps=1e-5f):
 *   - All Quantized & Dense Checkpoint Formats:
 *       1. `JANGH2`  (fused 3D `experts.{gate_up_proj,down_proj}.{tq2_packed,tq2_scales}`,
 *                     Affine `routed_expert_{down,up}_proj` & MLA/DFly2.1 weights)
 *       2. `JANG_4M` (fused 3D `experts.{gate_up_proj,down_proj}.{weight,scales,biases}`)
 *       3. `NVFP4`   (per-expert `experts.{0..511}.{gate_proj,up_proj,down_proj}.
 *                     {weight_packed,weight_scale,weight_global_scale}` packed into `MOE3D_NVFP4`)
 *       4. Plus `JANGT` / per-expert Affine / `BF16` / `FP8` fallback codecs
 *   - 4-Stream Super-iHC (`k_hy41_ihc_super_fused` across consecutive sublayers, broken right
 *     before Engram layers `{1, 11, 21, 31}`, and `k_hy41_ihc_super_fused_head` at L41)
 *   - Absorbed Gated Sandwich MLA (`TP=1/2/4` head-sharded):
 *       * `12 DSA` layers `{0,1,5,9,13,17,21,25,29,33,37,41}` (`32H`, `theta=1e7`, Compressed
 *         4:1 Indexer + Top-2048 sparse selection for `pos >= 2048`)
 *       * `30 SWA-512` layers (`64H`, `theta=1e4`, compact ring latent cache `<= 12 MiB` FP8)
 *       * Load-time GPU dequant + split/transpose of `kv_b_proj` -> dense BF16 `W_UK [H_loc,512,192]`
 *         and `W_UV [H_loc,256,512]`
 *   - L0 Dense `13824` (`post_fc2_norm`) & L1..41 `512E Top-16 LatentMoE` (`routed_expert_down_proj`,
 *     TP-sharded `inter_loc = 1536/ws` 3D experts with clamped SwiGLU 10.0, `routed_expert_up_proj`,
 *     `shared_experts`, fused ONE single `frontier_allreduce_f32 [M, 3072]`, `combine_output_norm`)
 *   - Real `119 GiB` NVMe O_DIRECT / VRAM `Engram` (`L = 1, 11, 21, 31`: `engram_L*.bin` from
 *     `opts.engram_dir`, `<mpath>/../hy41_engram`, `<mpath>/engram`, or embedded safetensors)
 *   - Native Inline Zero-KV `DFly2.1` Drafter (`model.dfly_layers.*`, 5 MLA+MLP layers reusing
 *     target DSA KV/topk `{25,29,33,37,41}` + `mtp_fusion` `fuse012` + `logit_correction` +
 *     `confidence_head`, 0-ULP greedy parity)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_hy41.cuh"
#include "spark_frontier_common.cuh"

namespace bloodengine::spark::hy41_rt {

/* Zero-spill F16 -> BF16 converter for load-time `kv_b_proj` / indexer materialization */
__global__ __launch_bounds__(256, 4) void k_hy41_f16_to_bf16(
    const __half* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
}

/* Split & transpose local rank's dense BF16 `kv_b_proj [H_loc * 448, 512]` into:
 *   - `w_uk [H_loc, 512, 192]`: `W_UK[h, r, d]  = kv_b[h * 448 + d, r]`
 *   - `w_uv [H_loc, 256, 512]`: `W_UV[h, dv, r] = kv_b[h * 448 + 192 + dv, r]` */
__global__ __launch_bounds__(256, 4) void k_hy41_split_kv_b_to_uk_uv(
    const __nv_bfloat16* __restrict__ kv_b, /* [H_loc * 448, 512] */
    __nv_bfloat16*       __restrict__ w_uk, /* [H_loc, 512, 192] */
    __nv_bfloat16*       __restrict__ w_uv, /* [H_loc, 256, 512] */
    uint32_t H_loc)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(H_loc) * 448ULL * 512ULL;
    if (idx >= tot) return;
    const uint32_t r   = static_cast<uint32_t>(idx & 511ULL);
    const size_t   hr  = idx >> 9u;
    const uint32_t h   = static_cast<uint32_t>(hr / 448ULL);
    const uint32_t row = static_cast<uint32_t>(hr - static_cast<size_t>(h) * 448ULL);
    const __nv_bfloat16 v = kv_b[idx];
    if (row < 192u) {
        w_uk[(static_cast<size_t>(h) * 512ULL + r) * 192ULL + row] = v;
    } else {
        w_uv[(static_cast<size_t>(h) * 256ULL + (row - 192u)) * 512ULL + r] = v;
    }
}

/* Scatter `[M, D]` into stream `c` (`0..3`) of `[M, 4, D]` (used for multi-row Engram keys) */
__global__ __launch_bounds__(256, 4) void k_hy41_scatter_stream_c(
    const float* __restrict__ src,         /* [M, D] */
    float*       __restrict__ dst_4stream, /* [M, 4, D] */
    uint32_t M, uint32_t D, uint32_t c)
{
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    if ((D & 3u) == 0u) {
        const uint32_t d4   = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t dim4 = D >> 2u;
        if (d4 < dim4) {
            const float4 v = reinterpret_cast<const float4*>(src)[static_cast<size_t>(m) * dim4 + d4];
            reinterpret_cast<float4*>(dst_4stream)[(static_cast<size_t>(m) * 4u + c) * dim4 + d4] = v;
        }
    } else {
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d < D) {
            dst_4stream[(static_cast<size_t>(m) * 4u + c) * D + d] = src[static_cast<size_t>(m) * D + d];
        }
    }
}

/* Numerically stable in-place SiLU for 2-layer DFly2.1 `logit_correction` MLP */
__global__ __launch_bounds__(256, 4) void k_hy41_silu_inplace(float* __restrict__ x, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        float sig;
        if (v >= 0.0f) {
            sig = 1.0f / (1.0f + expf(-v));
        } else {
            const float e = expf(v);
            sig = e / (1.0f + e);
        }
        x[i] = v * sig;
    }
}

} // namespace bloodengine::spark::hy41_rt

/* ============================================================================
 * Global-Scope `Hy41Runtime` (matches forward declaration in `spark_engine.cu`)
 * ============================================================================ */
struct Hy41Runtime {
    using Hy41EngramTail        = bloodengine::spark::hy41::Hy41EngramTail;
    using Hy41EngramShardReader = bloodengine::spark::hy41::Hy41EngramShardReader;
    using Moe3DProj             = bloodengine::spark::moe3d::Moe3DProj;
    using Moe3DScratch          = bloodengine::spark::moe3d::Moe3DScratch;

    /* Core geometry */
    uint32_t num_layers   = bloodengine::spark::hy41::kNumLayers;  /* 42 */
    uint32_t hidden_size  = bloodengine::spark::hy41::kHidden;     /* 3072 */
    uint32_t vocab_size   = bloodengine::spark::hy41::kVocab;      /* 120832 */
    uint32_t dense_inter  = bloodengine::spark::hy41::kDenseInter; /* 13824 */
    uint32_t num_experts  = bloodengine::spark::hy41::kNumExperts; /* 512 */
    uint32_t top_k        = bloodengine::spark::hy41::kTopK;       /* 16 */
    uint32_t latent_dim   = bloodengine::spark::hy41::kLatentDim;  /* 1536 */
    uint32_t moe_inter    = bloodengine::spark::hy41::kMoeInter;   /* 1536 */
    uint32_t shared_inter = bloodengine::spark::hy41::kSharedInter;/* 1536 */
    uint32_t max_seq      = 2048u;
    uint32_t kv_mode      = bloodengine::spark::hy41::kKvModeFp8G32;
    uint32_t swa_ring_cap = 0u; /* 0 = linear (when max_seq <= 2560); else 2560 (<= 49.8 MiB FP8 for 30 SWA layers!) */
    bool     use_fp8_ukuv = true; /* FP8-g32 W_UK/W_UV (1.88x less DRAM; BE_HY41_BF16_UKUV=1 forces BF16) */
    uint32_t tp_rank      = 0u;
    uint32_t tp_ws        = 1u;
    uint32_t max_h_loc    = 64u;
    float    rms_eps      = bloodengine::spark::hy41::kRmsEps;
    float    routed_scale = bloodengine::spark::hy41::kRoutedScale;
    float    clamp_limit  = bloodengine::spark::hy41::kSwigluLimit;

    /* Precomputed trailing-64 RoPE inv_freq tables [32] */
    float* d_inv_freq_dsa = nullptr; /* theta = 1e7 */
    float* d_inv_freq_swa = nullptr; /* theta = 1e4 */

    /* Final `hc_head` 4-gate collapse weights */
    float* d_hc_head_fn    = nullptr; /* [4, 4*D] */
    float* d_hc_head_base  = nullptr; /* [4] */
    float* d_hc_head_scale = nullptr; /* [1] */

    /* Per-layer structure (L = 0..41) */
    struct Layer {
        bool     is_dsa           = false;
        bool     is_moe           = false;
        bool     moe_shared_gu    = false;
        bool     has_indexer      = false;
        int      engram_slot      = -1; /* 0..3 for L={1,11,21,31}, else -1 */
        int      dfly_target_slot = -1; /* 0..4 for L={25,29,33,37,41}, else -1 */
        uint32_t h_full           = 64u;
        uint32_t h_loc            = 64u;
        uint32_t dense_inter_loc  = 0u;
        uint32_t sh_inter_loc     = 0u;
        uint32_t kv_row_cap       = 0u;
        uint32_t kv_ring_cap      = 0u;
        uint32_t max_groups       = 0u;
        float    rope_theta       = bloodengine::spark::hy41::kRopeThetaSwa;

        /* Super-iHC weights & pre-norms */
        float* d_hc_attn_fn    = nullptr; /* [8, 4*D] */
        float* d_hc_attn_base  = nullptr; /* [8] */
        float* d_hc_attn_scale = nullptr; /* [2] */
        float* d_in_norm       = nullptr; /* [D] */

        float* d_hc_mlp_fn     = nullptr; /* [8, 4*D] */
        float* d_hc_mlp_base   = nullptr; /* [8] */
        float* d_hc_mlp_scale  = nullptr; /* [2] */
        float* d_post_attn_norm = nullptr;/* [D] */

        /* Absorbed Gated Sandwich MLA weights */
        BeMatrix q_a_proj;
        float*   d_q_a_norm       = nullptr; /* [1024] */
        BeMatrix q_b_proj;
        BeMatrix kv_a_proj;
        float*   d_kv_a_norm      = nullptr; /* [512] */
        __nv_bfloat16* d_w_uk_bf16 = nullptr;/* [H_loc, 512, 192] */
        __nv_bfloat16* d_w_uv_bf16 = nullptr;/* [H_loc, 256, 512] */
        uint8_t*       d_w_uk_fp8  = nullptr;/* [H_loc, 512, 192] E4M3 */
        __nv_bfloat16* d_w_uk_sc   = nullptr;/* [H_loc, 512, 6] BF16 */
        uint8_t*       d_w_uv_fp8  = nullptr;/* [H_loc, 256, 512] E4M3 */
        __nv_bfloat16* d_w_uv_sc   = nullptr;/* [H_loc, 256, 16] BF16 */
        BeMatrix linear_gate;
        float*   d_sinks          = nullptr; /* [H_loc] */
        BeMatrix o_proj;
        float*   d_post_proj_norm = nullptr; /* [D] */

        /* Compact 512 + 64 Latent KV Cache */
        void*  d_ckv_cache = nullptr;
        float* d_ckv_scale = nullptr;
        void*  d_kpe_cache = nullptr;
        float* d_kpe_scale = nullptr;

        /* DSA Compressed Indexer (12 DSA layers only) */
        BeMatrix ix_q_proj;                  /* [2048, 1024] */
        BeMatrix ix_w_proj;                  /* [16, 3072] */
        BeMatrix ix_tok_k_proj;              /* [128, 3072] */
        float*   d_ix_tok_k_norm = nullptr;  /* [128] */
        float*   d_ix_w_kv       = nullptr;  /* [128, 128] F32 */
        float*   d_ix_w_kg       = nullptr;  /* [128, 128] F32 */
        float*   d_ix_key_norm   = nullptr;  /* [128] */
        float*   d_ix_intra_ape  = nullptr;  /* [4, 128] */
        float*   d_k_tok_cache   = nullptr;  /* [max_seq, 128] F32 */
        float*   d_k_grp_cache   = nullptr;  /* [max_groups, 128] F32 */

        /* L0 Dense MLP */
        BeMatrix gate_proj, up_proj, down_proj;

        /* L1..41 512E Top-16 LatentMoE + Shared Experts */
        BeMatrix moe_router;                 /* [512, 3072] */
        float*   d_router_bias   = nullptr;  /* [512] */
        BeMatrix lat_down_proj;              /* [1536, 3072] */
        BeMatrix lat_up_proj;                /* [3072, 1536] */
        Moe3DProj moe_gate, moe_up, moe_down;
        BeMatrix sh_gate, sh_up, sh_down;

        /* Post-MLP Sandwich Norm (`post_fc2_norm` on L0, `combine_output_norm` on L1..41) */
        float* d_post_mlp_norm = nullptr;    /* [D] */
    };
    std::vector<Layer> layers;

    /* Real 119 GiB NVMe / VRAM Engram (`L = 1, 11, 21, 31`) */
    struct EngramSlot {
        bool     active        = false;
        uint32_t layer_id      = 0u;
        int64_t  primes[16]{};
        Hy41EngramShardReader reader;
        float*   d_head_norms  = nullptr; /* [16, 96] */
        BeMatrix value_proj;              /* [3072, 1536] */
        BeMatrix key_projs[4];            /* 4 x [3072, 1536] */
        float*   d_norm_key    = nullptr; /* [4, 3072] */
        float*   d_norm_query  = nullptr; /* [4, 3072] */
        float*   d_pre_gamma   = nullptr; /* [3072] */
        float*   d_hc_scales   = nullptr; /* [4, 3072] */
    };
    EngramSlot           engram[4];
    bool                 any_engram_active = false;
    std::vector<int32_t> engram_lookup;     /* [120832] compressed token map */
    std::vector<int32_t> eng_tok_history;   /* exact rollback-safe token history */

    /* Native Inline Zero-KV DFly2.1 Drafter (`model.dfly_layers.*`) */
    struct DflyLayer {
        uint32_t inter_loc = 0u;
        float*   d_in_norm        = nullptr;
        float*   d_post_attn_norm = nullptr;
        BeMatrix q_a_proj;
        float*   d_q_a_norm       = nullptr;
        BeMatrix q_b_proj;
        BeMatrix kv_a_proj;
        float*   d_kv_a_norm      = nullptr;
        __nv_bfloat16* d_w_uk_bf16 = nullptr;
        __nv_bfloat16* d_w_uv_bf16 = nullptr;
        uint8_t*       d_w_uk_fp8  = nullptr;
        __nv_bfloat16* d_w_uk_sc   = nullptr;
        uint8_t*       d_w_uv_fp8  = nullptr;
        __nv_bfloat16* d_w_uv_sc   = nullptr;
        BeMatrix linear_gate;
        float*   d_sinks          = nullptr;
        BeMatrix o_proj;
        float*   d_post_proj_norm = nullptr;
        BeMatrix gate_proj, up_proj, down_proj;
        float*   d_post_mlp_norm  = nullptr;
    };
    struct DflyState {
        bool     loaded        = false;
        bool     has_fusion    = false;
        bool     fuse012       = false;
        bool     has_lc        = false;
        bool     lc_is_swiglu  = false;
        bool     lc_has_vocab  = false;
        bool     has_conf      = false;
        uint32_t num_layers    = 0u;
        uint32_t h_loc         = 32u;
        uint32_t lc_rank       = bloodengine::spark::hy41::kDflyLcRank;
        uint32_t lc_inter      = bloodengine::spark::hy41::kDflyLcInter;
        uint32_t conf_lc_rank  = 0u;
        int32_t  mask_token_id = bloodengine::spark::hy41::kDflyMaskTokId;
        float    conf_thresh   = 0.55f; /* trained DFly2.1 confidence_head early exit (BE_DFLY_CONF_THRESH=0 disables) */
        float    cum_stop      = 0.38f; /* TP=1 MoE-bandwidth-aware cumulative survival stop (BE_DFLY_CUM_STOP=0 disables) */
        bool     enable_sam    = true;  /* zero-cost suffix-match fast-path for long verbatim spans (BE_DFLY_SAM=0 disables) */
        uint32_t sam_min_match = 10u;
        uint32_t prev_prop_pos = UINT32_MAX;
        bool     prev_prop_sam = false;
        uint32_t target_layers[5] = {25u, 29u, 33u, 37u, 41u};

        /* `mtp_fusion` */
        float*   d_enorm  = nullptr;
        float*   d_hnorm  = nullptr;
        BeMatrix eh_proj;
        float*   d_gate0  = nullptr;
        float*   d_gate1  = nullptr;
        float*   d_gate2  = nullptr;

        /* 5 MLA+MLP layers & final norm */
        std::vector<DflyLayer> layers;
        float*   d_final_norm = nullptr;

        /* `logit_correction` */
        float*   d_lc_hnorm      = nullptr; /* [D] */
        float*   d_lc_enorm      = nullptr; /* [D] */
        BeMatrix lc_gate_proj;              /* SwiGLU: [lc_inter, 2*D] or 2-layer fc1 [lc_inter, 2*D] */
        BeMatrix lc_up_proj;                /* SwiGLU: [lc_inter, 2*D] */
        uint8_t*       d_lc_gate_fp8 = nullptr; /* FP8-g32 quantized lc_gate_proj (2x less DRAM!) */
        __nv_bfloat16* d_lc_gate_sc  = nullptr;
        uint8_t*       d_lc_up_fp8   = nullptr; /* FP8-g32 quantized lc_up_proj (2x less DRAM!) */
        __nv_bfloat16* d_lc_up_sc    = nullptr;
        uint8_t*       d_lm_fp8      = nullptr; /* FP8-g32 draft-only LM head copy (1.88x less DRAM, 0-ULP target verify!) */
        __nv_bfloat16* d_lm_sc       = nullptr;
        uint32_t       lm_fp8_n      = 0u;
        BeMatrix lc_down_proj;              /* [lc_rank, lc_inter] (or direct [lc_rank, 2*D]) */
        BeMatrix lc_out_proj;               /* either [V_loc, lc_rank] (lc_has_vocab) or [D, lc_rank] */
        float*   d_lc_slot_scale = nullptr; /* [>= 7] nullable */
        float*   d_lc_out_row_l2 = nullptr; /* [v_loc] F32 precomputed row L2 norms for Cauchy-Schwarz pruning */

        /* `confidence_head` */
        float*   d_conf_w = nullptr;        /* [D + conf_lc_rank] */
        float*   d_conf_b = nullptr;        /* [1] nullable */

        /* Saved target DSA sparse topk_tokens for `{25,29,33,37,41}` (up to 16 verify rows) */
        int32_t* d_last_topk[5]{};          /* each [16, 2048] */
        uint32_t last_topk_start_pos[5]{};
        uint32_t last_topk_rows[5]{};

        /* Fixed compact GPU scratch for W <= 8 draft block & shared KV (max 2056 rows) */
        int32_t*       d_ids             = nullptr; /* [8] */
        int32_t*       d_prev_id         = nullptr; /* [1] */
        float*         d_h               = nullptr; /* [8, D] */
        float*         d_h_norm          = nullptr; /* [8, D] */
        float*         d_xnorm           = nullptr; /* [8, D] */
        float*         d_branch          = nullptr; /* [8, D] */
        float*         d_cat             = nullptr; /* [8, 2*D] */
        float*         d_eh              = nullptr; /* [3, D] */
        float*         d_prev_emb        = nullptr; /* [D] */
        float*         d_q_a             = nullptr; /* [8, 1024] */
        float*         d_q_b             = nullptr; /* [8, h_loc*256] */
        float*         d_q_abs           = nullptr; /* [8, h_loc*512] */
        float*         d_q_pe            = nullptr; /* [8, h_loc*64] */
        float*         d_kv_a            = nullptr; /* [8, 576] */
        float*         d_blk_ckv_f32     = nullptr; /* [8, 512] */
        float*         d_blk_kpe_f32     = nullptr; /* [8, 64] */
        __nv_bfloat16* d_blk_ckv_scratch = nullptr; /* [8, 512] ring scratch */
        __nv_bfloat16* d_blk_kpe_scratch = nullptr; /* [8, 64]  ring scratch */
        void*          d_shared_ckv      = nullptr; /* [2056, 512] */
        float*         d_shared_ckv_sc   = nullptr; /* [2056, 16] */
        void*          d_shared_kpe      = nullptr; /* [2056, 64] */
        float*         d_shared_kpe_sc   = nullptr; /* [2056, 2] */
        int32_t*       d_attn_ids        = nullptr; /* [8, 2056] */
        float*         d_out_lat         = nullptr; /* [8, h_loc*512] */
        float*         d_attn_gate       = nullptr; /* [8, h_loc*256] */
        float*         d_attn_out        = nullptr; /* [8, h_loc*256] */
        float*         d_mlp_gate        = nullptr; /* [8, max_inter_loc] */
        float*         d_mlp_up          = nullptr; /* [8, max_inter_loc] */
        float*         d_mlp_act         = nullptr; /* [8, max_inter_loc] */
        float*         d_lc_mid          = nullptr; /* [lc_inter] */
        float*         d_lc_mid2         = nullptr; /* [lc_inter] */
        float*         d_lc_feat         = nullptr; /* [lc_rank] */
        float*         d_lc_delta_h      = nullptr; /* [D] */
        float*         d_lc_h_normed     = nullptr; /* [7, D] */
        float*         d_lc_h_gate       = nullptr; /* [7, lc_inter] */
        float*         d_lc_h_up         = nullptr; /* [7, lc_inter] */
        float*         d_prev_emb_n      = nullptr; /* [D] */
        float*         d_lc_bound        = nullptr; /* [4] */
        float*         d_lc_cta_val      = nullptr; /* [256] */
        int32_t*       d_lc_cta_idx      = nullptr; /* [256] */
        int32_t*       d_draft_out       = nullptr; /* [8] */
        int32_t*       h_draft_out_pin   = nullptr; /* pinned [8] */
        float*         h_conf_pin        = nullptr; /* pinned [8] */
        float*         d_conf_p          = nullptr; /* [7] */
        uint32_t       max_inter_loc     = 0u;
    };
    DflyState dfly;

    /* Target post-`model.norm.weight` hidden state cache for DFly2.1 `fuse012` (rollback-safe!) */
    float*   d_last_h_post_norm   = nullptr; /* [D] */
    float*   d_verify_h_post_norm = nullptr; /* [16, D] */
    uint32_t last_fwd_start_pos   = 0u;
    uint32_t last_fwd_M           = 0u;
    uint32_t last_h_pos           = UINT32_MAX;

    /* Dynamic M_pad-aligned runtime scratch buffers */
    uint32_t scratch_m_cap   = 0u;
    uint32_t work_a_stride   = 0u;
    uint32_t work_b_stride   = 0u;
    float*   d_H             = nullptr; /* [M_pad, 4, D] */
    float*   d_post_a        = nullptr; /* [M_pad, 4] */
    float*   d_post_b        = nullptr; /* [M_pad, 4] */
    float*   d_xnorm         = nullptr; /* [M_pad, D] */
    float*   d_branch        = nullptr; /* [M_pad, D] */
    float*   d_q_a           = nullptr; /* [M_pad, 1024] */
    float*   d_kv_a          = nullptr; /* [M_pad, 576] */
    float*   d_q_pe          = nullptr; /* [M_pad, max_h_loc*64] */
    float*   d_attn_buf0     = nullptr; /* [M_pad, max_h_loc*256] (q_b -> attn_out / l0_act) */
    float*   d_attn_buf1     = nullptr; /* [M_pad, max_h_loc*256] (attn_gate) */
    float*   d_work_a        = nullptr; /* [M_pad, work_a_stride] (q_abs / l0_gate / lat / eng_val) */
    float*   d_work_b        = nullptr; /* [M_pad, work_b_stride] (out_lat / l0_up / sh_mlp / eng_keys) */
    float*   d_mla_split     = nullptr; /* [16, max_h_loc, 16, 516] Multi-CTA Split-KV scratch */
    uint32_t mla_fp8_cap     = 0u;      /* lazy packed FP8 KV rows for m16n8k32 FlashMLA prefill */
    uint8_t* d_mla_fp8_kv    = nullptr; /* [mla_fp8_cap, 576] E4M3 */
    float2*  d_mla_fp8_sc    = nullptr; /* [mla_fp8_cap] (nope_sc, rope_sc) */

    /* Lazily allocated DSA sparse scratch (only allocated when context >= 2048) */
    uint32_t dsa_m_cap        = 0u;
    uint32_t dsa_score_stride = 0u;
    float*   d_q_ix           = nullptr; /* [M_pad, 2048] */
    float*   d_w_ix           = nullptr; /* [M_pad, 16] */
    int32_t* d_topk_toks      = nullptr; /* [M_pad, 2048] */
    float*   d_dsa_scores     = nullptr; /* [M_pad, dsa_score_stride] when g_total > 511 */

    /* Engram dynamic staging buffers + 4-thread cross-layer async io_uring prefetch pool */
    bloodengine::spark::hy41::Hy41EngramAsyncPool engram_pool;
    uint32_t       eng_m_cap         = 0u;
    uint32_t*      d_eng_rows        = nullptr; /* [M, 16] */
    uint8_t*       d_eng_mask        = nullptr; /* [M] */
    __nv_bfloat16* d_eng_bf16        = nullptr; /* [M, 16*96] */
    std::vector<uint32_t> h_eng_rows[4];
    std::vector<uint8_t>  h_eng_mask;
    uint16_t*      h_eng_bf16_pin[4]{}; /* pinned host staging [M, 1536] per Engram slot */
    std::vector<int32_t>  h_ids_fallback;

    /* 3D MoE scratch (owned and freed via `frontier_free_moe3d_scratch`) */
    Moe3DScratch moe_sc{};
    size_t cap_rg = 0, cap_ru = 0, cap_act = 0, cap_ar = 0, cap_ut = 0, cap_ids = 0;

    Hy41Runtime() = default;
    ~Hy41Runtime() { free_gpu(); }
    Hy41Runtime(const Hy41Runtime&) = delete;
    Hy41Runtime& operator=(const Hy41Runtime&) = delete;

    /* -------- Private Helpers -------- */

    static bool load_vec_f32_any(
        const TensorStore& ts,
        const std::vector<std::string>& names,
        float** out_d,
        uint32_t* out_len,
        uint64_t* tot_bytes,
        uint32_t start = 0u,
        uint32_t count = 0u)
    {
        for (const auto& n : names) {
            if (ts.has(n)) {
                return load_vec_f32(ts, n, out_d, out_len, tot_bytes, start, count);
            }
        }
        *out_d = nullptr;
        return false;
    }

    static bool load_vec_f32_broadcast(
        const TensorStore& ts,
        const std::vector<std::string>& names,
        uint32_t target_len,
        float** out_d,
        uint64_t& tot_bytes)
    {
        for (const auto& n : names) {
            const TensorEntry* te = ts.get(n);
            if (!te) continue;
            std::vector<uint8_t> raw;
            if (!ts.read_tensor_host(n, raw)) continue;
            uint64_t ne = 1ULL;
            for (auto d : te->shape) ne *= d;
            std::vector<float> f32(target_len, 1.0f);
            if (ne == 1ULL) {
                const float v = host_elem_to_f32(raw.data(), te->dtype, 0);
                std::fill(f32.begin(), f32.end(), v);
            } else if (ne >= target_len) {
                for (uint32_t i = 0u; i < target_len; ++i) {
                    f32[i] = host_elem_to_f32(raw.data(), te->dtype, i);
                }
            } else {
                continue;
            }
            cudaMalloc(out_d, static_cast<size_t>(target_len) * sizeof(float));
            cudaMemcpy(*out_d, f32.data(), static_cast<size_t>(target_len) * sizeof(float), cudaMemcpyHostToDevice);
            tot_bytes += static_cast<size_t>(target_len) * sizeof(float);
            return true;
        }
        *out_d = nullptr;
        return false;
    }

    /* Load `[gates, width]` hc_fn into F32 GPU buffer (auto-transposes if checkpoint stores `[width, gates]`). */
    static bool load_hc_fn_f32(
        const TensorStore& ts,
        const std::vector<std::string>& names,
        uint32_t gates,
        uint32_t width,
        float** out_d,
        uint64_t& tot_bytes)
    {
        for (const auto& n : names) {
            const TensorEntry* te = ts.get(n);
            if (!te) continue;
            if (te->shape.size() == 2 && te->shape[0] == width && te->shape[1] == gates) {
                std::vector<uint8_t> raw;
                if (!ts.read_tensor_host(n, raw)) return false;
                std::vector<float> dst(static_cast<size_t>(gates) * width);
                for (uint32_t k = 0u; k < width; ++k) {
                    for (uint32_t g = 0u; g < gates; ++g) {
                        dst[static_cast<size_t>(g) * width + k] =
                            host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(k) * gates + g);
                    }
                }
                cudaMalloc(out_d, dst.size() * sizeof(float));
                cudaMemcpy(*out_d, dst.data(), dst.size() * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += dst.size() * sizeof(float);
                return true;
            }
            return load_vec_f32(ts, n, out_d, nullptr, &tot_bytes);
        }
        *out_d = nullptr;
        return false;
    }

    /* Dequantize any loaded `BeMatrix [N, K]` into a dense GPU BF16 buffer `d_dst_bf16 [N, K]`. */
    static bool dequant_matrix_to_bf16_gpu(
        const BeMatrix& m,
        __nv_bfloat16* d_dst_bf16,
        cudaStream_t stream)
    {
        const size_t tot_elems = static_cast<size_t>(m.N) * m.K;
        if (tot_elems == 0ULL || !d_dst_bf16) return false;
        switch (m.kind) {
            case MAT_BF16:
                cudaMemcpyAsync(d_dst_bf16, m.d_w, tot_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
                return true;
            case MAT_F32:
                k_eng_f32_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const float*>(m.d_w), d_dst_bf16, tot_elems);
                return true;
            case MAT_F16:
                bloodengine::spark::hy41_rt::k_hy41_f16_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const __half*>(m.d_w), d_dst_bf16, tot_elems);
                return true;
            case MAT_BF12: {
                const size_t tot_g = static_cast<size_t>(m.N) * (m.K >> 3u);
                k_eng_dequant_bf12_to_bf16<<<static_cast<unsigned>((tot_g + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w), d_dst_bf16, m.N, m.K);
                return true;
            }
            case MAT_JANG_AFFINE: {
                const bool vec8 = (m.bits == 4u || m.bits == 2u || m.bits == 8u) &&
                                  ((m.K & 7u) == 0u) && ((m.gs & 7u) == 0u);
                const size_t tot = vec8 ? (static_cast<size_t>(m.N) * (m.K >> 3u)) : tot_elems;
                k_eng_dequant_affine_to_bf16<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_b),
                    d_dst_bf16, m.N, m.K, m.bits, m.gs, m.wpr);
                return true;
            }
            case MAT_FP4_MICRO:
                k_eng_dequant_fp4_micro_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const uint8_t*>(m.d_s),
                    d_dst_bf16, m.N, m.K, m.bits, m.global_mult);
                return true;
            case MAT_JANGH2: {
                const size_t tot = (m.bits == 2u && (m.K & 7u) == 0u)
                    ? (static_cast<size_t>(m.N) * (m.K >> 3u)) : tot_elems;
                k_eng_dequant_jangh_to_bf16<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const __half*>(m.d_s),
                    d_dst_bf16, m.N, m.K, m.bits, m.wpr);
                if (m.had_block == 32u && (m.K & 31u) == 0u) {
                    /* Un-rotate H32 right-basis: W_orig = W_had @ H32 (H32 is symmetric orthogonal) */
                    float *d_f0 = nullptr, *d_f1 = nullptr;
                    if (cudaMalloc(&d_f0, tot_elems * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&d_f1, tot_elems * sizeof(float)) != cudaSuccess) {
                        if (d_f0) cudaFree(d_f0);
                        if (d_f1) cudaFree(d_f1);
                        return false;
                    }
                    const unsigned blk = static_cast<unsigned>((tot_elems + 255ULL) / 256ULL);
                    k_eng_bf16_to_f32<<<blk, 256, 0, stream>>>(d_dst_bf16, d_f0, tot_elems);
                    k_eng_fwht32_rows<<<dim3(m.K >> 5u, m.N), 32, 0, stream>>>(d_f0, d_f1, m.N, m.K);
                    k_eng_f32_to_bf16<<<blk, 256, 0, stream>>>(d_f1, d_dst_bf16, tot_elems);
                    cudaStreamSynchronize(stream);
                    cudaFree(d_f0);
                    cudaFree(d_f1);
                }
                return true;
            }
            case MAT_MXFP8:
                k_eng_dequant_mxfp8_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(m.d_w),
                    reinterpret_cast<const uint8_t*>(m.d_s),
                    d_dst_bf16, m.N, m.K);
                return true;
            case MAT_BLOCK_FP8:
                k_eng_dequant_block_fp8_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(m.d_w),
                    reinterpret_cast<const float*>(m.d_s),
                    d_dst_bf16, m.N, m.K, m.bits, m.gs, 0u);
                return true;
            case MAT_NF4:
                k_eng_dequant_nf4_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                    reinterpret_cast<const float*>(m.d_b),
                    d_dst_bf16, m.N, m.K, m.gs);
                return true;
            default:
                return false;
        }
    }

    /* Load local `kv_b_proj [H_full * 448, 512]` (any codec!), dequantize to BF16, split & transpose
     * into `W_UK [H_loc, 512, 192]` and `W_UV [H_loc, 256, 512]` (FP8-g32 when `quant_fp8_g32`, else BF16). */
    static bool load_kv_b_to_uk_uv(
        const TensorStore& ts,
        const std::string& prefix,
        uint32_t h_full,
        uint32_t tp_rank_in,
        uint32_t tp_ws_in,
        bool quant_fp8_g32,
        __nv_bfloat16** out_w_uk,
        __nv_bfloat16** out_w_uv,
        uint8_t** out_uk_fp8,
        __nv_bfloat16** out_uk_sc,
        uint8_t** out_uv_fp8,
        __nv_bfloat16** out_uv_sc,
        uint64_t& tot_bytes,
        cudaStream_t stream)
    {
        namespace hy = bloodengine::spark::hy41;
        *out_w_uk = nullptr; *out_w_uv = nullptr;
        *out_uk_fp8 = nullptr; *out_uk_sc = nullptr;
        *out_uv_fp8 = nullptr; *out_uv_sc = nullptr;

        const uint32_t h_loc = h_full / tp_ws_in;
        BeMatrix tmp{};
        uint64_t tmp_bytes = 0ULL;
        if (!load_matrix(ts, prefix, h_full * 448u, 512u, 1u, tp_rank_in, tp_ws_in, 0u, tmp, tmp_bytes, false)) {
            return false;
        }
        const size_t kvb_elems = static_cast<size_t>(h_loc) * 448ULL * 512ULL;
        const size_t uk_elems  = static_cast<size_t>(h_loc) * 512ULL * 192ULL;
        const size_t uv_elems  = static_cast<size_t>(h_loc) * 256ULL * 512ULL;
        const size_t uk_bytes  = uk_elems * sizeof(__nv_bfloat16);
        const size_t uv_bytes  = uv_elems * sizeof(__nv_bfloat16);

        __nv_bfloat16* d_kvb_bf16 = nullptr;
        bool own_kvb = false;
        if (tmp.kind == MAT_BF16) {
            d_kvb_bf16 = reinterpret_cast<__nv_bfloat16*>(tmp.d_w);
        } else {
            if (cudaMalloc(&d_kvb_bf16, kvb_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
                tmp.free_gpu();
                return false;
            }
            own_kvb = true;
            if (!dequant_matrix_to_bf16_gpu(tmp, d_kvb_bf16, stream)) {
                cudaFree(d_kvb_bf16);
                tmp.free_gpu();
                return false;
            }
        }

        __nv_bfloat16* d_uk_bf16 = nullptr;
        __nv_bfloat16* d_uv_bf16 = nullptr;
        if (cudaMalloc(&d_uk_bf16, uk_bytes) != cudaSuccess ||
            cudaMalloc(&d_uv_bf16, uv_bytes) != cudaSuccess) {
            if (d_uk_bf16) cudaFree(d_uk_bf16);
            if (d_uv_bf16) cudaFree(d_uv_bf16);
            if (own_kvb) cudaFree(d_kvb_bf16);
            tmp.free_gpu();
            return false;
        }

        bloodengine::spark::hy41_rt::k_hy41_split_kv_b_to_uk_uv<<<
            static_cast<unsigned>((kvb_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_kvb_bf16, d_uk_bf16, d_uv_bf16, h_loc);

        if (quant_fp8_g32) {
            const size_t uk_sc_b = (uk_elems >> 5u) * sizeof(__nv_bfloat16);
            const size_t uv_sc_b = (uv_elems >> 5u) * sizeof(__nv_bfloat16);
            if (cudaMalloc(out_uk_fp8, uk_elems) != cudaSuccess ||
                cudaMalloc(out_uk_sc,  uk_sc_b)  != cudaSuccess ||
                cudaMalloc(out_uv_fp8, uv_elems) != cudaSuccess ||
                cudaMalloc(out_uv_sc,  uv_sc_b)  != cudaSuccess) {
                if (*out_uk_fp8) { cudaFree(*out_uk_fp8); *out_uk_fp8 = nullptr; }
                if (*out_uk_sc)  { cudaFree(*out_uk_sc);  *out_uk_sc  = nullptr; }
                if (*out_uv_fp8) { cudaFree(*out_uv_fp8); *out_uv_fp8 = nullptr; }
                if (*out_uv_sc)  { cudaFree(*out_uv_sc);  *out_uv_sc  = nullptr; }
                cudaStreamSynchronize(stream);
                cudaFree(d_uk_bf16); cudaFree(d_uv_bf16);
                if (own_kvb) cudaFree(d_kvb_bf16);
                tmp.free_gpu();
                return false;
            }
            hy::launch_hy41_quant_bf16_to_fp8_g32(d_uk_bf16, *out_uk_fp8, *out_uk_sc, uk_elems, stream);
            hy::launch_hy41_quant_bf16_to_fp8_g32(d_uv_bf16, *out_uv_fp8, *out_uv_sc, uv_elems, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_uk_bf16);
            cudaFree(d_uv_bf16);
            tot_bytes += uk_elems + uk_sc_b + uv_elems + uv_sc_b;
        } else {
            cudaStreamSynchronize(stream);
            *out_w_uk = d_uk_bf16;
            *out_w_uv = d_uv_bf16;
            tot_bytes += uk_bytes + uv_bytes;
        }

        if (own_kvb) cudaFree(d_kvb_bf16);
        tmp.free_gpu();
        return true;
    }

    /* Load a small `[N, K]` matrix (e.g. DSA indexer `128x128`) as dense F32 on GPU (supports any codec). */
    static bool load_small_matrix_f32(
        const TensorStore& ts,
        const std::string& prefix,
        uint32_t N,
        uint32_t K,
        float** out_f32,
        uint64_t& tot_bytes,
        cudaStream_t stream)
    {
        BeMatrix tmp{};
        uint64_t tmp_bytes = 0ULL;
        if (!load_matrix(ts, prefix, N, K, 0u, 0u, 1u, 0u, tmp, tmp_bytes, false)) {
            return false;
        }
        const size_t elems = static_cast<size_t>(N) * K;
        if (cudaMalloc(out_f32, elems * sizeof(float)) != cudaSuccess) {
            tmp.free_gpu();
            return false;
        }
        if (tmp.kind == MAT_F32) {
            cudaMemcpyAsync(*out_f32, tmp.d_w, elems * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        } else {
            __nv_bfloat16* d_bf = nullptr;
            bool own_bf = false;
            if (tmp.kind == MAT_BF16) {
                d_bf = reinterpret_cast<__nv_bfloat16*>(tmp.d_w);
            } else {
                if (cudaMalloc(&d_bf, elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    cudaFree(*out_f32); *out_f32 = nullptr; tmp.free_gpu();
                    return false;
                }
                own_bf = true;
                if (!dequant_matrix_to_bf16_gpu(tmp, d_bf, stream)) {
                    cudaFree(d_bf); cudaFree(*out_f32); *out_f32 = nullptr; tmp.free_gpu();
                    return false;
                }
            }
            k_eng_bf16_to_f32<<<static_cast<unsigned>((elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_bf, *out_f32, elems);
            cudaStreamSynchronize(stream);
            if (own_bf) cudaFree(d_bf);
        }
        cudaStreamSynchronize(stream);
        tmp.free_gpu();
        tot_bytes += elems * sizeof(float);
        return true;
    }

    /* Optional fallback: pack per-expert Affine `experts.{0..E-1}.{proj}.{weight,scales,biases}` into `MOE3D_AFFINE`. */
    static bool load_moe3d_per_expert_affine(
        const TensorStore& ts,
        const std::string& experts_prefix,
        const std::string& proj_name,
        uint32_t e_count,
        uint32_t n_full, uint32_t r_start, uint32_t r_count,
        uint32_t k_full, uint32_t c_start, uint32_t c_count,
        Moe3DProj& out,
        uint64_t& tot_bytes)
    {
        out = Moe3DProj{};
        const std::string p0 = experts_prefix + ".0." + proj_name;
        const TensorEntry* pw0 = ts.get(p0 + ".weight");
        const TensorEntry* ps0 = ts.get(p0 + ".scales");
        const TensorEntry* pb0 = ts.get(p0 + ".biases");
        if (!pw0 || !ps0 || !pb0 || pw0->dtype != "U32" || pw0->shape.size() != 2) return false;
        const uint32_t full_w = static_cast<uint32_t>(pw0->shape[1]);
        const uint32_t full_g = static_cast<uint32_t>(ps0->shape[1]);
        const uint32_t bits   = (full_w * 32u) / k_full;
        const uint32_t gs     = k_full / full_g;
        if ((c_start % gs) != 0u || (c_count % gs) != 0u ||
            ((c_start * bits) % 32u) != 0u || ((c_count * bits) % 32u) != 0u) return false;
        const uint32_t w_loc = (c_count * bits) / 32u, w_off = (c_start * bits) / 32u;
        const uint32_t g_loc = c_count / gs, g_off = c_start / gs;

        std::vector<uint32_t> hw(static_cast<size_t>(e_count) * r_count * w_loc);
        std::vector<uint16_t> hs(static_cast<size_t>(e_count) * r_count * g_loc);
        std::vector<uint16_t> hb(static_cast<size_t>(e_count) * r_count * g_loc);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = experts_prefix + "." + std::to_string(ei) + "." + proj_name;
            const TensorEntry* ps = ts.get(ep + ".scales");
            const TensorEntry* pb = ts.get(ep + ".biases");
            if (!ps || !pb) return false;
            const size_t se = (ps->dtype == "F32") ? 4u : 2u;
            const size_t be = (pb->dtype == "F32") ? 4u : 2u;
            std::vector<uint8_t> rs(static_cast<size_t>(g_loc) * se), rb(static_cast<size_t>(g_loc) * be);
            for (uint32_t r = 0u; r < r_count; ++r) {
                const uint64_t sr = static_cast<uint64_t>(r_start + r);
                ts.read_named(ep + ".weight", (sr * full_w + w_off) * 4ULL,
                              hw.data() + (static_cast<size_t>(ei) * r_count + r) * w_loc,
                              static_cast<size_t>(w_loc) * 4ULL);
                ts.read_named(ep + ".scales", (sr * full_g + g_off) * se, rs.data(), rs.size());
                ts.read_named(ep + ".biases", (sr * full_g + g_off) * be, rb.data(), rb.size());
                uint16_t* ds = hs.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc;
                uint16_t* db = hb.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc;
                for (uint32_t g = 0u; g < g_loc; ++g) {
                    ds[g] = (ps->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rs.data())[g]
                                                  : host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, g));
                    db[g] = (pb->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rb.data())[g]
                                                  : host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, g));
                }
            }
        }
        void *d_w = nullptr, *d_s = nullptr, *d_b = nullptr;
        cudaMalloc(&d_w, hw.size() * 4ULL); cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_s, hs.size() * 2ULL); cudaMemcpy(d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_b, hb.size() * 2ULL); cudaMemcpy(d_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += hw.size() * 4ULL + hs.size() * 2ULL + hb.size() * 2ULL;

        out.kind = bloodengine::spark::moe3d::MOE3D_AFFINE;
        out.E = e_count; out.N = r_count; out.K = c_count;
        out.bits = bits; out.gs = gs; out.wpr = w_loc;
        out.d_w = d_w; out.d_s = d_s; out.d_b = d_b;
        out.row_offset = 0u; out.stride_n = r_count;
        (void)n_full;
        return true;
    }

    static void embed_lookup(be_engine* e, const int32_t* d_ids, float* d_out, uint32_t M) {
        const uint32_t H = e->info.hidden_size;
        if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
            k_eng_embed_affine<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.gs,
                e->embed_tokens.wpr, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
            k_eng_embed_fp4_micro<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_GGUF_Q4_0 || e->embed_tokens.kind == MAT_GGUF_Q8_0) {
            k_eng_embed_dense<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, d_ids, d_out, M, H, 0u, e->embed_scale);
        } else {
            const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                              : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
            k_eng_embed_dense<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, d_ids, d_out, M, H, dt, e->embed_scale);
        }
        e->cur_launches++;
        if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u &&
            (H % e->embed_tokens.had_block) == 0u) {
            k_eng_prism_fwht_rows<<<dim3(H / e->embed_tokens.had_block, M), 256, 0, e->stream>>>(
                d_out, e->embed_tokens.d_signs, d_out, M, H, e->embed_tokens.had_block, 1u);
            e->cur_launches++;
        }
    }

    static bool file_is_reg(const std::string& p) {
        struct stat st{};
        return (::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode));
    }

    bool ensure_scratch(uint32_t M) {
        const uint32_t M_pad = (M + 15u) & ~15u;
        if (M_pad <= scratch_m_cap) return true;
        if (d_H)         cudaFree(d_H);
        if (d_post_a)    cudaFree(d_post_a);
        if (d_post_b)    cudaFree(d_post_b);
        if (d_xnorm)     cudaFree(d_xnorm);
        if (d_branch)    cudaFree(d_branch);
        if (d_q_a)       cudaFree(d_q_a);
        if (d_kv_a)      cudaFree(d_kv_a);
        if (d_q_pe)      cudaFree(d_q_pe);
        if (d_attn_buf0) cudaFree(d_attn_buf0);
        if (d_attn_buf1) cudaFree(d_attn_buf1);
        if (d_work_a)    cudaFree(d_work_a);
        if (d_work_b)    cudaFree(d_work_b);

        const uint32_t D = hidden_size;
        work_a_stride = std::max<uint32_t>(
            std::max<uint32_t>(max_h_loc * 512u, 2u * latent_dim),
            std::max<uint32_t>(16384u, bloodengine::spark::hy41::kEngramDim + 2u * D));
        work_b_stride = std::max<uint32_t>(
            std::max<uint32_t>(max_h_loc * 512u, 3u * shared_inter + D),
            std::max<uint32_t>(16384u, 4u * D));
        const uint32_t attn_dim = std::max<uint32_t>(max_h_loc * 256u, (dense_inter + tp_ws - 1u) / tp_ws);

        cudaMalloc(&d_H,         static_cast<size_t>(M_pad) * 4ULL * D * sizeof(float));
        cudaMalloc(&d_post_a,    static_cast<size_t>(M_pad) * 4ULL * sizeof(float));
        cudaMalloc(&d_post_b,    static_cast<size_t>(M_pad) * 4ULL * sizeof(float));
        cudaMalloc(&d_xnorm,     static_cast<size_t>(M_pad) * D * sizeof(float));
        cudaMalloc(&d_branch,    static_cast<size_t>(M_pad) * D * sizeof(float));
        cudaMalloc(&d_q_a,       static_cast<size_t>(M_pad) * bloodengine::spark::hy41::kQLoraRank * sizeof(float));
        cudaMalloc(&d_kv_a,      static_cast<size_t>(M_pad) * bloodengine::spark::hy41::kKvADim * sizeof(float));
        cudaMalloc(&d_q_pe,      static_cast<size_t>(M_pad) * max_h_loc * bloodengine::spark::hy41::kQkRopeDim * sizeof(float));
        cudaMalloc(&d_attn_buf0, static_cast<size_t>(M_pad) * attn_dim * sizeof(float));
        cudaMalloc(&d_attn_buf1, static_cast<size_t>(M_pad) * max_h_loc * bloodengine::spark::hy41::kVHeadDim * sizeof(float));
        cudaMalloc(&d_work_a,    static_cast<size_t>(M_pad) * work_a_stride * sizeof(float));
        cudaMalloc(&d_work_b,    static_cast<size_t>(M_pad) * work_b_stride * sizeof(float));
        scratch_m_cap = M_pad;
        return (d_H && d_work_a && d_work_b && d_attn_buf0 && d_attn_buf1);
    }

    void ensure_mla_fp8_scratch(uint32_t kv_rows) {
        if (kv_rows <= mla_fp8_cap) return;
        const uint32_t cap = (kv_rows + 255u) & ~255u;
        if (d_mla_fp8_kv) cudaFree(d_mla_fp8_kv);
        if (d_mla_fp8_sc) cudaFree(d_mla_fp8_sc);
        cudaMalloc(&d_mla_fp8_kv, static_cast<size_t>(cap) * 576ULL * sizeof(uint8_t));
        cudaMalloc(&d_mla_fp8_sc, static_cast<size_t>(cap) * sizeof(float2));
        mla_fp8_cap = (d_mla_fp8_kv && d_mla_fp8_sc) ? cap : 0u;
    }

    void ensure_dsa_scratch(uint32_t M, uint32_t g_total) {
        const uint32_t M_pad = (M + 15u) & ~15u;
        const bool m_grew = (M_pad > dsa_m_cap);
        if (m_grew) {
            if (d_q_ix)      cudaFree(d_q_ix);
            if (d_w_ix)      cudaFree(d_w_ix);
            if (d_topk_toks) cudaFree(d_topk_toks);
            cudaMalloc(&d_q_ix,      static_cast<size_t>(M_pad) * 2048ULL * sizeof(float));
            cudaMalloc(&d_w_ix,      static_cast<size_t>(M_pad) * 16ULL   * sizeof(float));
            cudaMalloc(&d_topk_toks, static_cast<size_t>(M_pad) * bloodengine::spark::hy41::kIdxTopK * sizeof(int32_t));
            dsa_m_cap = M_pad;
        }
        /* Allocate d_dsa_scores whenever g_total > 511 so TC (`scores_tc`) & multi-CTA (`scores_vec`) fire! */
        if (g_total > bloodengine::spark::hy41::kIdxHistTopK &&
            (!d_dsa_scores || m_grew || g_total > dsa_score_stride)) {
            if (d_dsa_scores) cudaFree(d_dsa_scores);
            dsa_score_stride = std::max<uint32_t>(g_total, dsa_score_stride);
            cudaMalloc(&d_dsa_scores, static_cast<size_t>(dsa_m_cap) * dsa_score_stride * sizeof(float));
        }
    }

    void ensure_engram_scratch(uint32_t M) {
        if (M <= eng_m_cap) return;
        if (d_eng_rows) cudaFree(d_eng_rows);
        if (d_eng_mask) cudaFree(d_eng_mask);
        if (d_eng_bf16) cudaFree(d_eng_bf16);
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (h_eng_bf16_pin[s]) { cudaFreeHost(h_eng_bf16_pin[s]); h_eng_bf16_pin[s] = nullptr; }
        }
        cudaMalloc(&d_eng_rows, static_cast<size_t>(M) * bloodengine::spark::hy41::kEngramHeads * sizeof(uint32_t));
        cudaMalloc(&d_eng_mask, static_cast<size_t>(M) * sizeof(uint8_t));
        cudaMalloc(&d_eng_bf16, static_cast<size_t>(M) * bloodengine::spark::hy41::kEngramDim * sizeof(__nv_bfloat16));
        for (uint32_t s = 0u; s < 4u; ++s) {
            h_eng_rows[s].resize(static_cast<size_t>(M) * bloodengine::spark::hy41::kEngramHeads);
            cudaHostAlloc(&h_eng_bf16_pin[s],
                          static_cast<size_t>(M) * bloodengine::spark::hy41::kEngramDim * sizeof(uint16_t),
                          cudaHostAllocDefault);
        }
        h_eng_mask.resize(M);
        eng_m_cap = M;
    }

    bool alloc_dfly_scratch() {
        const uint32_t D = hidden_size;
        const uint32_t W_max = bloodengine::spark::hy41::kDflyBlockSize; /* 8 */
        const uint32_t ctx_cap = bloodengine::spark::hy41::kIdxTopK + W_max; /* 2056 */
        const uint32_t hloc = dfly.h_loc;
        const uint32_t iloc = std::max<uint32_t>(dfly.max_inter_loc, 1u);

        cudaMalloc(&dfly.d_ids,             W_max * sizeof(int32_t));
        cudaMalloc(&dfly.d_prev_id,         sizeof(int32_t));
        cudaMalloc(&dfly.d_h,               static_cast<size_t>(W_max) * D * sizeof(float));
        cudaMalloc(&dfly.d_h_norm,          static_cast<size_t>(W_max) * D * sizeof(float));
        cudaMalloc(&dfly.d_xnorm,           static_cast<size_t>(W_max) * D * sizeof(float));
        cudaMalloc(&dfly.d_branch,          static_cast<size_t>(W_max) * D * sizeof(float));
        cudaMalloc(&dfly.d_cat,             static_cast<size_t>(W_max) * 2ULL * D * sizeof(float));
        cudaMalloc(&dfly.d_eh,              3ULL * D * sizeof(float));
        cudaMalloc(&dfly.d_prev_emb,        static_cast<size_t>(D) * sizeof(float));
        cudaMalloc(&dfly.d_q_a,             static_cast<size_t>(W_max) * 1024ULL * sizeof(float));
        cudaMalloc(&dfly.d_q_b,             static_cast<size_t>(W_max) * hloc * 256ULL * sizeof(float));
        cudaMalloc(&dfly.d_q_abs,           static_cast<size_t>(W_max) * hloc * 512ULL * sizeof(float));
        cudaMalloc(&dfly.d_q_pe,            static_cast<size_t>(W_max) * hloc * 64ULL * sizeof(float));
        cudaMalloc(&dfly.d_kv_a,            static_cast<size_t>(W_max) * 576ULL * sizeof(float));
        cudaMalloc(&dfly.d_blk_ckv_f32,     static_cast<size_t>(W_max) * 512ULL * sizeof(float));
        cudaMalloc(&dfly.d_blk_kpe_f32,     static_cast<size_t>(W_max) * 64ULL * sizeof(float));
        cudaMalloc(&dfly.d_blk_ckv_scratch, static_cast<size_t>(W_max) * 512ULL * sizeof(__nv_bfloat16));
        cudaMalloc(&dfly.d_blk_kpe_scratch, static_cast<size_t>(W_max) * 64ULL * sizeof(__nv_bfloat16));
        if (kv_mode == bloodengine::spark::hy41::kKvModeFp8G32) {
            cudaMalloc(&dfly.d_shared_ckv,    static_cast<size_t>(ctx_cap) * 512ULL);
            cudaMalloc(&dfly.d_shared_ckv_sc, static_cast<size_t>(ctx_cap) * 16ULL * sizeof(float));
            cudaMalloc(&dfly.d_shared_kpe,    static_cast<size_t>(ctx_cap) * 64ULL);
            cudaMalloc(&dfly.d_shared_kpe_sc, static_cast<size_t>(ctx_cap) * 2ULL * sizeof(float));
        } else {
            cudaMalloc(&dfly.d_shared_ckv, static_cast<size_t>(ctx_cap) * 512ULL * sizeof(__nv_bfloat16));
            cudaMalloc(&dfly.d_shared_kpe, static_cast<size_t>(ctx_cap) * 64ULL * sizeof(__nv_bfloat16));
        }
        cudaMalloc(&dfly.d_attn_ids,   static_cast<size_t>(W_max) * ctx_cap * sizeof(int32_t));
        cudaMalloc(&dfly.d_out_lat,    static_cast<size_t>(W_max) * hloc * 512ULL * sizeof(float));
        cudaMalloc(&dfly.d_attn_gate,  static_cast<size_t>(W_max) * hloc * 256ULL * sizeof(float));
        cudaMalloc(&dfly.d_attn_out,   static_cast<size_t>(W_max) * hloc * 256ULL * sizeof(float));
        cudaMalloc(&dfly.d_mlp_gate,   static_cast<size_t>(W_max) * iloc * sizeof(float));
        cudaMalloc(&dfly.d_mlp_up,     static_cast<size_t>(W_max) * iloc * sizeof(float));
        cudaMalloc(&dfly.d_mlp_act,    static_cast<size_t>(W_max) * iloc * sizeof(float));
        cudaMalloc(&dfly.d_lc_mid,     static_cast<size_t>(std::max<uint32_t>(dfly.lc_inter, 1u)) * sizeof(float));
        cudaMalloc(&dfly.d_lc_mid2,    static_cast<size_t>(std::max<uint32_t>(dfly.lc_inter, 1u)) * sizeof(float));
        cudaMalloc(&dfly.d_lc_feat,    static_cast<size_t>(std::max<uint32_t>(dfly.lc_rank, 1u)) * sizeof(float));
        cudaMalloc(&dfly.d_lc_delta_h, static_cast<size_t>(D) * sizeof(float));
        cudaMalloc(&dfly.d_lc_h_normed,static_cast<size_t>(bloodengine::spark::hy41::kDflyMaxDraft) * D * sizeof(float));
        cudaMalloc(&dfly.d_lc_h_gate,  static_cast<size_t>(bloodengine::spark::hy41::kDflyMaxDraft) * std::max<uint32_t>(dfly.lc_inter, 1u) * sizeof(float));
        cudaMalloc(&dfly.d_lc_h_up,    static_cast<size_t>(bloodengine::spark::hy41::kDflyMaxDraft) * std::max<uint32_t>(dfly.lc_inter, 1u) * sizeof(float));
        cudaMalloc(&dfly.d_prev_emb_n, static_cast<size_t>(D) * sizeof(float));
        cudaMalloc(&dfly.d_lc_bound,   4ULL * sizeof(float));
        cudaMalloc(&dfly.d_lc_cta_val, 256ULL * sizeof(float));
        cudaMalloc(&dfly.d_lc_cta_idx, 256ULL * sizeof(int32_t));
        cudaMalloc(&dfly.d_draft_out,  W_max * sizeof(int32_t));
        cudaHostAlloc(&dfly.h_draft_out_pin, W_max * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&dfly.h_conf_pin,      W_max * sizeof(float),   cudaHostAllocDefault);
        cudaMalloc(&dfly.d_conf_p,     bloodengine::spark::hy41::kDflyMaxDraft * sizeof(float));
        for (uint32_t s = 0u; s < 5u; ++s) {
            cudaMalloc(&dfly.d_last_topk[s], 16ULL * bloodengine::spark::hy41::kIdxTopK * sizeof(int32_t));
        }
        return (dfly.d_h != nullptr && dfly.d_shared_ckv != nullptr && dfly.d_attn_ids != nullptr);
    }

    /* ============================================================================
     * 1. Public `load(...)` — Full Multi-Format Hy4.1-Flash + Engram + DFly2.1 Loader
     * ============================================================================ */
    bool load(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpath,
        bool is_gguf,
        uint64_t& tot_bytes,
        uint64_t& kv_tot)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e) return false;
        const JVal* c = cfg ? cfg : &root_cfg;

        tp_rank = e->opts.tp_rank;
        tp_ws   = std::max<uint32_t>(1u, e->opts.tp_world_size);
        max_seq = e->opts.max_seq_len ? e->opts.max_seq_len : 2048u;
        kv_mode = (e->opts.kv_mode == BE_KV_BF16) ? hy::kKvModeBf16 : hy::kKvModeFp8G32;

        num_layers   = static_cast<uint32_t>(c->get_i64("num_hidden_layers", hy::kNumLayers));
        hidden_size  = static_cast<uint32_t>(c->get_i64("hidden_size", hy::kHidden));
        vocab_size   = static_cast<uint32_t>(c->get_i64("vocab_size", hy::kVocab));
        dense_inter  = static_cast<uint32_t>(c->get_i64("intermediate_size", hy::kDenseInter));
        num_experts  = static_cast<uint32_t>(c->get_i64("n_routed_experts",
                                             c->get_i64("num_experts",
                                             c->get_i64("num_local_experts", hy::kNumExperts))));
        top_k        = static_cast<uint32_t>(c->get_i64("num_experts_per_tok", hy::kTopK));
        latent_dim   = static_cast<uint32_t>(c->get_i64("moe_latent_size",
                                             c->get_i64("latent_dim", hy::kLatentDim)));
        moe_inter    = static_cast<uint32_t>(c->get_i64("moe_intermediate_size", hy::kMoeInter));
        shared_inter = static_cast<uint32_t>(c->get_i64("shared_expert_intermediate_size", hy::kSharedInter));
        rms_eps      = static_cast<float>(c->get_f64("rms_norm_eps", hy::kRmsEps));
        routed_scale = static_cast<float>(c->get_f64("routed_scaling_factor", hy::kRoutedScale));
        clamp_limit  = static_cast<float>(c->get_f64("swiglu_limit", hy::kSwigluLimit));

        /* Validate TP head divisibility (DSA=32H, SWA=64H, MoE inter=1536 -> TP=1, 2, 4) */
        if ((hy::kDsaHeads % tp_ws) != 0u || (hy::kSwaHeads % tp_ws) != 0u ||
            (dense_inter % tp_ws) != 0u || (moe_inter % tp_ws) != 0u) {
            fprintf(stderr, "[Hy41] Invalid TP world size %u (must divide DSA=32H, SWA=64H, inter=%u, moe=%u)\n",
                    tp_ws, dense_inter, moe_inter);
            return false;
        }

        /* Populate engine metadata so scratch & LM-head allocation in spark_engine.cu match Hy4.1 */
        e->info.num_layers        = num_layers;
        e->info.hidden_size       = hidden_size;
        e->info.intermediate_size = dense_inter;
        e->info.num_q_heads       = hy::kSwaHeads;
        e->info.num_kv_heads      = hy::kSwaHeads;
        e->info.head_dim          = hy::kQkHeadDim;
        e->info.vocab_size        = vocab_size;
        e->info.num_experts       = num_experts;
        e->info.top_k             = top_k;
        e->q_heads_loc            = hy::kSwaHeads / tp_ws;
        e->kv_heads_loc           = hy::kSwaHeads / tp_ws;
        e->inter_loc              = dense_inter / tp_ws;
        e->rms_eps                = rms_eps;
        e->post_norm_eps          = rms_eps;
        e->tie_embeddings         = c->get_bool("tie_word_embeddings", false);
        e->can_graph_decode       = false;
        max_h_loc                 = hy::kSwaHeads / tp_ws;

        if (e->eos_ids.empty()) {
            std::string gtxt;
            JVal gcfg;
            if (read_file_text(mpath + "/generation_config.json", gtxt) && parse_json(gtxt, gcfg)) {
                e->eos_ids = read_eos_ids(gcfg, vocab_size);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*c, vocab_size);
            if (e->eos_ids.empty() && c != &root_cfg) e->eos_ids = read_eos_ids(root_cfg, vocab_size);
            if (e->eos_ids.empty()) e->eos_ids.push_back(hy::kEosTokId);
        }

        /* Resolve weight name prefix (`model.` vs `language_model.model.` vs `model.language_model.`) */
        std::string mpref = "model.";
        std::string hpref = "";
        if (has_any_matrix(ts, "language_model.model.embed_tokens")) {
            mpref = "language_model.model.";
            hpref = has_any_matrix(ts, "language_model.lm_head") ? "language_model." : "";
        } else if (has_any_matrix(ts, "model.language_model.embed_tokens")) {
            mpref = "model.language_model.";
            hpref = has_any_matrix(ts, "lm_head") ? "" : "model.language_model.";
        }
        ts.find_left_out_files(mpref);

        const uint32_t wmode = is_gguf ? 0u : e->opts.weight_mode;

        /* Load global embed_tokens, final norm, lm_head if not already loaded by caller */
        if (e->embed_tokens.kind == MAT_NONE) {
            if (!load_matrix(ts, mpref + "embed_tokens", vocab_size, hidden_size, 0u, 0u, 1u, 0u,
                             e->embed_tokens, tot_bytes, false)) {
                fprintf(stderr, "[Hy41] Failed to load %sembed_tokens\n", mpref.c_str());
                return false;
            }
        }
        if (!e->d_final_norm) {
            if (!load_vec_f32_any(ts, {mpref + "norm.weight", mpref + "norm"}, &e->d_final_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[Hy41] Failed to load %snorm.weight\n", mpref.c_str());
                return false;
            }
        }
        if (!e->tie_embeddings && e->lm_head.kind == MAT_NONE && has_any_matrix(ts, hpref + "lm_head")) {
            const bool shard_lm = (tp_ws > 1u) && ((vocab_size % (16u * tp_ws)) == 0u) &&
                                  !ts.has(hpref + "lm_head.trellis");
            e->lm_head_sharded_b16 = shard_lm;
            if (!load_matrix(ts, hpref + "lm_head", vocab_size, hidden_size,
                             shard_lm ? 3u : 0u, shard_lm ? tp_rank : 0u, shard_lm ? tp_ws : 1u,
                             0u, e->lm_head, tot_bytes, false)) {
                fprintf(stderr, "[Hy41] Failed to load %slm_head\n", hpref.c_str());
                return false;
            }
        } else if (e->lm_head.kind == MAT_NONE) {
            e->tie_embeddings = true;
        }

        /* Load final `model.hc_head.{hc_head_fn, hc_head_base, hc_head_scale}` */
        if (!load_hc_fn_f32(ts, {mpref + "hc_head.hc_head_fn", mpref + "hc_head.hc_head_fn.weight",
                                 mpref + "hc_head.hc_fn"}, 4u, 4u * hidden_size, &d_hc_head_fn, tot_bytes) ||
            !load_vec_f32_any(ts, {mpref + "hc_head.hc_head_base", mpref + "hc_head.hc_base"},
                              &d_hc_head_base, nullptr, &tot_bytes) ||
            !load_vec_f32_any(ts, {mpref + "hc_head.hc_head_scale", mpref + "hc_head.hc_scale"},
                              &d_hc_head_scale, nullptr, &tot_bytes)) {
            fprintf(stderr, "[Hy41] Failed to load %shc_head.*\n", mpref.c_str());
            return false;
        }

        /* Upload exact FP64-derived trailing-64 RoPE inv_freq tables for DSA (1e7) and SWA (1e4) */
        {
            float h_inv_dsa[32], h_inv_swa[32];
            hy::hy41_build_inv_freq(hy::kRopeThetaDsa, h_inv_dsa);
            hy::hy41_build_inv_freq(hy::kRopeThetaSwa, h_inv_swa);
            cudaMalloc(&d_inv_freq_dsa, 32u * sizeof(float));
            cudaMalloc(&d_inv_freq_swa, 32u * sizeof(float));
            cudaMemcpy(d_inv_freq_dsa, h_inv_dsa, 32u * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_inv_freq_swa, h_inv_swa, 32u * sizeof(float), cudaMemcpyHostToDevice);
            tot_bytes += 64u * sizeof(float);
        }

        /* SWA ring capacity: linear when max_seq <= 2560, else 2560 (= 512 window + 2048 slack -> zero sub-chunking up to M=2048!) */
        swa_ring_cap = (max_seq > 2560u) ? 2560u : 0u;
        const char* env_bf16_uk = std::getenv("BE_HY41_BF16_UKUV");
        use_fp8_ukuv = !(env_bf16_uk && env_bf16_uk[0] == '1');
        cudaMalloc(&d_mla_split, 16ULL * static_cast<size_t>(max_h_loc) * 16ULL * hy::kHy41SplitKStride * sizeof(float));

        /* Load all 42 layers */
        layers.clear();
        layers.resize(num_layers);
        bloodengine::spark::moe3d::Moe3DKind detected_moe_kind = bloodengine::spark::moe3d::MOE3D_NONE;

        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];
            const std::string lp = mpref + "layers." + std::to_string(li);
            const std::string ap = lp + ".self_attn";
            const std::string mp = lp + ".mlp";

            const bool has_ix_q = has_any_matrix(ts, ap + ".compressed_indexer.query_projection");
            L.is_dsa           = hy::is_dsa_layer(li) || has_ix_q;
            L.h_full           = L.is_dsa ? hy::kDsaHeads : hy::kSwaHeads;
            if (const TensorEntry* sk = ts.get(ap + ".learnable_sink_param")) {
                if (!sk->shape.empty() && (sk->shape[0] == 32ULL || sk->shape[0] == 64ULL)) {
                    L.h_full = static_cast<uint32_t>(sk->shape[0]);
                }
            }
            L.h_loc            = L.h_full / tp_ws;
            L.rope_theta       = L.is_dsa ? hy::kRopeThetaDsa : hy::kRopeThetaSwa;
            L.engram_slot      = hy::engram_slot_of_layer(li);
            L.dfly_target_slot = -1;
            for (uint32_t s = 0u; s < hy::kDflyNumLayers; ++s) {
                if (li == hy::kDflyTargetLayers[s]) { L.dfly_target_slot = static_cast<int>(s); break; }
            }

            /* Super-iHC weights & pre-layer RMSNorms */
            if (!load_hc_fn_f32(ts, {lp + ".hc_attn_layer.hc_pre.hc_fn", lp + ".hc_attn_layer.hc_pre.hc_fn.weight"},
                                8u, 4u * hidden_size, &L.d_hc_attn_fn, tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_layer.hc_pre.hc_base"}, &L.d_hc_attn_base, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_layer.hc_pre.hc_scale"}, &L.d_hc_attn_scale, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".input_layernorm.weight"}, &L.d_in_norm, nullptr, &tot_bytes) ||
                !load_hc_fn_f32(ts, {lp + ".hc_mlp_layer.hc_pre.hc_fn", lp + ".hc_mlp_layer.hc_pre.hc_fn.weight"},
                                8u, 4u * hidden_size, &L.d_hc_mlp_fn, tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_mlp_layer.hc_pre.hc_base"}, &L.d_hc_mlp_base, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_mlp_layer.hc_pre.hc_scale"}, &L.d_hc_mlp_scale, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".post_attention_layernorm.weight"}, &L.d_post_attn_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[Hy41] Failed loading Super-iHC / norms on layer %u\n", li);
                return false;
            }

            /* Absorbed Gated Sandwich MLA weights */
            if (!load_matrix(ts, ap + ".q_a_proj", hy::kQLoraRank, hidden_size, 0u, 0u, 1u, wmode, L.q_a_proj, tot_bytes) ||
                !load_vec_f32_any(ts, {ap + ".q_a_layernorm.weight"}, &L.d_q_a_norm, nullptr, &tot_bytes) ||
                !load_matrix(ts, ap + ".q_b_proj", L.h_full * hy::kQkHeadDim, hy::kQLoraRank, 1u, tp_rank, tp_ws, wmode, L.q_b_proj, tot_bytes) ||
                !load_matrix(ts, ap + ".kv_a_proj_with_mqa", hy::kKvADim, hidden_size, 0u, 0u, 1u, wmode, L.kv_a_proj, tot_bytes) ||
                !load_vec_f32_any(ts, {ap + ".kv_a_layernorm.weight"}, &L.d_kv_a_norm, nullptr, &tot_bytes) ||
                !load_kv_b_to_uk_uv(ts, ap + ".kv_b_proj", L.h_full, tp_rank, tp_ws, use_fp8_ukuv,
                                    &L.d_w_uk_bf16, &L.d_w_uv_bf16, &L.d_w_uk_fp8, &L.d_w_uk_sc,
                                    &L.d_w_uv_fp8, &L.d_w_uv_sc, tot_bytes, e->stream) ||
                !load_matrix(ts, ap + ".linear_gate", L.h_full * hy::kVHeadDim, hidden_size, 1u, tp_rank, tp_ws, wmode, L.linear_gate, tot_bytes) ||
                !load_matrix(ts, ap + ".o_proj", hidden_size, L.h_full * hy::kVHeadDim, 2u, tp_rank, tp_ws, wmode, L.o_proj, tot_bytes)) {
                fprintf(stderr, "[Hy41] Failed loading MLA projections on layer %u\n", li);
                return false;
            }
            (void)load_vec_f32(ts, ap + ".learnable_sink_param", &L.d_sinks, nullptr, &tot_bytes,
                               tp_rank * L.h_loc, L.h_loc);
            (void)load_vec_f32_any(ts, {ap + ".post_proj_norm.weight", lp + ".post_proj_norm.weight"},
                                   &L.d_post_proj_norm, nullptr, &tot_bytes);

            /* Allocate compact 512 + 64 latent KV cache */
            L.kv_ring_cap = L.is_dsa ? 0u : swa_ring_cap;
            L.kv_row_cap  = (L.kv_ring_cap > 0u) ? L.kv_ring_cap : max_seq;
            if (kv_mode == hy::kKvModeFp8G32) {
                const size_t ckv_b = static_cast<size_t>(L.kv_row_cap) * hy::kKvLoraRank;
                const size_t csc_b = static_cast<size_t>(L.kv_row_cap) * 16ULL * sizeof(float);
                const size_t kpe_b = static_cast<size_t>(L.kv_row_cap) * hy::kQkRopeDim;
                const size_t ksc_b = static_cast<size_t>(L.kv_row_cap) * 2ULL * sizeof(float);
                cudaMalloc(&L.d_ckv_cache, ckv_b); cudaMemset(L.d_ckv_cache, 0, ckv_b);
                cudaMalloc(&L.d_ckv_scale, csc_b); cudaMemset(L.d_ckv_scale, 0, csc_b);
                cudaMalloc(&L.d_kpe_cache, kpe_b); cudaMemset(L.d_kpe_cache, 0, kpe_b);
                cudaMalloc(&L.d_kpe_scale, ksc_b); cudaMemset(L.d_kpe_scale, 0, ksc_b);
                kv_tot += ckv_b + csc_b + kpe_b + ksc_b;
            } else {
                const size_t ckv_b = static_cast<size_t>(L.kv_row_cap) * hy::kKvLoraRank * sizeof(__nv_bfloat16);
                const size_t kpe_b = static_cast<size_t>(L.kv_row_cap) * hy::kQkRopeDim  * sizeof(__nv_bfloat16);
                cudaMalloc(&L.d_ckv_cache, ckv_b); cudaMemset(L.d_ckv_cache, 0, ckv_b);
                cudaMalloc(&L.d_kpe_cache, kpe_b); cudaMemset(L.d_kpe_cache, 0, kpe_b);
                kv_tot += ckv_b + kpe_b;
            }

            /* DSA Compressed Indexer (12 DSA layers) */
            if (L.is_dsa && has_ix_q) {
                const std::string ixp = ap + ".compressed_indexer";
                if (load_matrix(ts, ixp + ".query_projection", 2048u, hy::kQLoraRank, 0u, 0u, 1u, wmode, L.ix_q_proj, tot_bytes) &&
                    load_matrix(ts, ixp + ".head_weight_projection", hy::kIdxHeads, hidden_size, 0u, 0u, 1u, wmode, L.ix_w_proj, tot_bytes) &&
                    load_matrix(ts, ixp + ".token_key_projection", hy::kIdxHeadDim, hidden_size, 0u, 0u, 1u, wmode, L.ix_tok_k_proj, tot_bytes) &&
                    load_vec_f32_any(ts, {ixp + ".token_key_norm.weight", ixp + ".token_key_norm"}, &L.d_ix_tok_k_norm, nullptr, &tot_bytes) &&
                    load_small_matrix_f32(ts, ixp + ".key_value_projection", hy::kIdxHeadDim, hy::kIdxHeadDim, &L.d_ix_w_kv, tot_bytes, e->stream) &&
                    load_small_matrix_f32(ts, ixp + ".key_gate_projection", hy::kIdxHeadDim, hy::kIdxHeadDim, &L.d_ix_w_kg, tot_bytes, e->stream) &&
                    load_vec_f32_any(ts, {ixp + ".key_norm.weight", ixp + ".key_norm"}, &L.d_ix_key_norm, nullptr, &tot_bytes) &&
                    load_vec_f32_any(ts, {ixp + ".intra_group_ape", ixp + ".intra_group_ape.weight"}, &L.d_ix_intra_ape, nullptr, &tot_bytes)) {
                    L.has_indexer = true;
                    L.max_groups  = (max_seq + 3u) / 4u + 1u;
                    const size_t ktok_b = static_cast<size_t>(max_seq + 16u) * hy::kIdxHeadDim * sizeof(float);
                    const size_t kgrp_b = static_cast<size_t>(L.max_groups) * hy::kIdxHeadDim * sizeof(float);
                    cudaMalloc(&L.d_k_tok_cache, ktok_b); cudaMemset(L.d_k_tok_cache, 0, ktok_b);
                    cudaMalloc(&L.d_k_grp_cache, kgrp_b); cudaMemset(L.d_k_grp_cache, 0, kgrp_b);
                    kv_tot += ktok_b + kgrp_b;
                } else {
                    fprintf(stderr, "[Hy41] Warning: incomplete DSA compressed_indexer on layer %u; falling back to dense DSA\n", li);
                }
            }

            /* MLP: Dense L0 (`13824`) vs L1..41 `512E Top-16 LatentMoE` */
            const bool is_moe_layer = (li > 0u) && (has_any_matrix(ts, mp + ".gate") ||
                                                    has_any_matrix(ts, mp + ".routed_expert_down_proj"));
            L.is_moe = is_moe_layer;
            if (!is_moe_layer) {
                L.dense_inter_loc = dense_inter / tp_ws;
                if (has_any_matrix(ts, mp + ".gate_up_proj")) {
                    if (!load_matrix(ts, mp + ".gate_up_proj", dense_inter, hidden_size, 1u, tp_rank, tp_ws, wmode, L.gate_proj, tot_bytes, false, 0u) ||
                        !load_matrix(ts, mp + ".gate_up_proj", dense_inter, hidden_size, 1u, tp_rank, tp_ws, wmode, L.up_proj,   tot_bytes, false, dense_inter)) {
                        fprintf(stderr, "[Hy41] Failed loading fused gate_up_proj on L%u\n", li);
                        return false;
                    }
                } else {
                    if (!load_matrix(ts, mp + ".gate_proj", dense_inter, hidden_size, 1u, tp_rank, tp_ws, wmode, L.gate_proj, tot_bytes, false) ||
                        !load_matrix(ts, mp + ".up_proj",   dense_inter, hidden_size, 1u, tp_rank, tp_ws, wmode, L.up_proj,   tot_bytes, false)) {
                        fprintf(stderr, "[Hy41] Failed loading gate/up_proj on L%u\n", li);
                        return false;
                    }
                }
                if (!load_matrix(ts, mp + ".down_proj", hidden_size, dense_inter, 2u, tp_rank, tp_ws, wmode, L.down_proj, tot_bytes, false)) {
                    fprintf(stderr, "[Hy41] Failed loading down_proj on L%u\n", li);
                    return false;
                }
                (void)load_vec_f32_any(ts, {mp + ".post_fc2_norm.weight", lp + ".post_fc2_norm.weight"},
                                       &L.d_post_mlp_norm, nullptr, &tot_bytes);
            } else {
                const uint32_t inter_loc = moe_inter / tp_ws;
                const uint32_t r_start   = tp_rank * inter_loc;

                if (!load_matrix(ts, mp + ".gate", num_experts, hidden_size, 0u, 0u, 1u, 0u, L.moe_router, tot_bytes, false) ||
                    !load_matrix(ts, mp + ".routed_expert_down_proj", latent_dim, hidden_size, 0u, 0u, 1u, wmode, L.lat_down_proj, tot_bytes, false) ||
                    !load_matrix(ts, mp + ".routed_expert_up_proj", hidden_size, latent_dim, 0u, 0u, 1u, wmode, L.lat_up_proj, tot_bytes, false)) {
                    fprintf(stderr, "[Hy41] Failed loading LatentMoE router/latent projections on L%u\n", li);
                    return false;
                }
                (void)load_vec_f32_any(ts, {mp + ".gate.e_score_correction_bias", mp + ".e_score_correction_bias"},
                                       &L.d_router_bias, nullptr, &tot_bytes);

                /* Load 512E routed experts across JANGH2 / JANG_4M / NVFP4 / separate-3D / per-expert-Affine */
                bool loaded_exps = false;
                const std::string ep_base = mp + ".experts";
                if (ts.has(ep_base + ".gate_up_proj.tq2_packed") ||
                    ts.has(ep_base + ".gate_up_proj.weight") ||
                    ts.has(ep_base + ".gate_up_proj.jt_packed")) {
                    /* Format 1 (JANGH2) & Format 2 (JANG_4M): fused 3D gate_up_proj + 3D down_proj */
                    loaded_exps =
                        load_moe3d_fused_gu(ts, ep_base + ".gate_up_proj", 0u, num_experts,
                                            moe_inter, r_start, inter_loc, latent_dim,
                                            L.moe_gate, L.moe_up, L.moe_shared_gu, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, ep_base + ".down_proj", 0u, num_experts,
                                                latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                L.moe_down, tot_bytes);
                } else if (ts.has(ep_base + ".gate_proj.tq2_packed") ||
                           ts.has(ep_base + ".gate_proj.weight") ||
                           ts.has(ep_base + ".gate_proj.jt_packed")) {
                    /* Separate 3D gate_proj / up_proj / down_proj */
                    loaded_exps =
                        load_moe3d_stacked_proj(ts, ep_base + ".gate_proj", 0u, num_experts,
                                                moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                L.moe_gate, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, ep_base + ".up_proj", 0u, num_experts,
                                                moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                L.moe_up, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, ep_base + ".down_proj", 0u, num_experts,
                                                latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                L.moe_down, tot_bytes);
                } else if (ts.has(ep_base + ".0.gate_proj.weight_packed")) {
                    /* Format 3 (NVFP4): per-expert experts.{0..511}.{gate,up,down}_proj.{weight_packed,weight_scale,weight_global_scale} */
                    loaded_exps =
                        load_moe3d_nvfp4_experts(ts, ep_base, "gate_proj", 0u, num_experts,
                                                 moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                 L.moe_gate, tot_bytes) &&
                        load_moe3d_nvfp4_experts(ts, ep_base, "up_proj", 0u, num_experts,
                                                 moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                 L.moe_up, tot_bytes) &&
                        load_moe3d_nvfp4_experts(ts, ep_base, "down_proj", 0u, num_experts,
                                                 latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                 L.moe_down, tot_bytes);
                } else if (ts.has(ep_base + ".0.gate_proj.weight") && ts.has(ep_base + ".0.gate_proj.scales")) {
                    /* Fallback: per-expert Affine packed into contiguous 3D MOE3D_AFFINE */
                    loaded_exps =
                        load_moe3d_per_expert_affine(ts, ep_base, "gate_proj", num_experts,
                                                     moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                     L.moe_gate, tot_bytes) &&
                        load_moe3d_per_expert_affine(ts, ep_base, "up_proj", num_experts,
                                                     moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                     L.moe_up, tot_bytes) &&
                        load_moe3d_per_expert_affine(ts, ep_base, "down_proj", num_experts,
                                                     latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                     L.moe_down, tot_bytes);
                }
                if (!loaded_exps) {
                    fprintf(stderr, "[Hy41] Failed loading 512E routed experts on L%u\n", li);
                    return false;
                }
                if (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_NONE) {
                    detected_moe_kind = L.moe_gate.kind;
                }

                /* Shared Experts */
                const std::string sep = (has_any_matrix(ts, mp + ".shared_experts.gate_proj") ||
                                         has_any_matrix(ts, mp + ".shared_experts.gate_up_proj"))
                                            ? (mp + ".shared_experts")
                                            : (mp + ".shared_expert");
                uint32_t sh_full = shared_inter;
                if (const TensorEntry* sg = ts.get(sep + ".gate_proj.weight")) {
                    if (sg->shape.size() == 2 && sg->shape[0] > 0) sh_full = static_cast<uint32_t>(sg->shape[0]);
                } else if (const TensorEntry* sg = ts.get(sep + ".gate_proj.weight_packed")) {
                    if (sg->shape.size() == 2 && sg->shape[0] > 0) sh_full = static_cast<uint32_t>(sg->shape[0]);
                } else if (const TensorEntry* sg = ts.get(sep + ".gate_proj.tq2_packed")) {
                    if (sg->shape.size() == 2 && sg->shape[0] > 0) sh_full = static_cast<uint32_t>(sg->shape[0]);
                } else if (const TensorEntry* sg = ts.get(sep + ".gate_up_proj.weight")) {
                    if (sg->shape.size() == 2 && sg->shape[0] > 0) sh_full = static_cast<uint32_t>(sg->shape[0] / 2ULL);
                }
                if (sh_full > shared_inter) shared_inter = sh_full;
                if (has_any_matrix(ts, sep + ".gate_up_proj")) {
                    L.sh_inter_loc = sh_full / tp_ws;
                    if (!load_matrix(ts, sep + ".gate_up_proj", sh_full, hidden_size, 1u, tp_rank, tp_ws, wmode, L.sh_gate, tot_bytes, false, 0u) ||
                        !load_matrix(ts, sep + ".gate_up_proj", sh_full, hidden_size, 1u, tp_rank, tp_ws, wmode, L.sh_up,   tot_bytes, false, sh_full) ||
                        !load_matrix(ts, sep + ".down_proj", hidden_size, sh_full, 2u, tp_rank, tp_ws, wmode, L.sh_down, tot_bytes, false)) {
                        fprintf(stderr, "[Hy41] Failed loading fused shared_experts on L%u\n", li);
                        return false;
                    }
                } else if (has_any_matrix(ts, sep + ".gate_proj")) {
                    L.sh_inter_loc = sh_full / tp_ws;
                    if (!load_matrix(ts, sep + ".gate_proj", sh_full, hidden_size, 1u, tp_rank, tp_ws, wmode, L.sh_gate, tot_bytes, false) ||
                        !load_matrix(ts, sep + ".up_proj",   sh_full, hidden_size, 1u, tp_rank, tp_ws, wmode, L.sh_up,   tot_bytes, false) ||
                        !load_matrix(ts, sep + ".down_proj", hidden_size, sh_full, 2u, tp_rank, tp_ws, wmode, L.sh_down, tot_bytes, false)) {
                        fprintf(stderr, "[Hy41] Failed loading shared_experts on L%u\n", li);
                        return false;
                    }
                }
                (void)load_vec_f32_any(ts, {mp + ".combine_output_norm.weight", lp + ".combine_output_norm.weight"},
                                       &L.d_post_mlp_norm, nullptr, &tot_bytes);
            }
        }

        /* Summarize detected quant format */
        switch (detected_moe_kind) {
            case bloodengine::spark::moe3d::MOE3D_JANGH2:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 JANGH2 (H32 3D MoE)");
                break;
            case bloodengine::spark::moe3d::MOE3D_AFFINE:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 JANG_4M (Affine 3D MoE)");
                break;
            case bloodengine::spark::moe3d::MOE3D_NVFP4:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 NVFP4 (E2M1 3D MoE)");
                break;
            case bloodengine::spark::moe3d::MOE3D_JANGT:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 JANGT (H128 3D MoE)");
                break;
            default:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1-Flash");
                break;
        }

        /* Load Real 119 GiB NVMe / VRAM Engram (`L = 1, 11, 21, 31`) */
        load_engram(e, ts, c, root_cfg, mpath, mpref, wmode, tot_bytes);

        /* Load Native Inline Zero-KV `DFly2.1` Drafter (`model.dfly_layers.*`) */
        load_dfly(e, ts, c, root_cfg, mpref, wmode, tot_bytes);

        /* Allocate target post-norm hidden cache for DFly2.1 `fuse012` */
        cudaMalloc(&d_last_h_post_norm, static_cast<size_t>(hidden_size) * sizeof(float));
        cudaMalloc(&d_verify_h_post_norm, 16ULL * static_cast<size_t>(hidden_size) * sizeof(float));
        cudaMemset(d_last_h_post_norm, 0, static_cast<size_t>(hidden_size) * sizeof(float));
        cudaMemset(d_verify_h_post_norm, 0, 16ULL * static_cast<size_t>(hidden_size) * sizeof(float));

        /* Pre-allocate initial scratch for decode/verify (prefill grows lazily if needed) */
        if (!ensure_scratch(std::min<uint32_t>(e->max_m ? e->max_m : 64u, 256u))) return false;

#ifdef BE_HAS_CUBLASLT
        /* Precompute per-row FP8 E4M3 scales for all Affine matrices (zero Pass-1 scan in Cold Prefill!) */
        {
            using bloodengine::spark::prefill::SparkFp8PrefillEngine;
            auto pc = [&](BeMatrix& m) { SparkFp8PrefillEngine::precompute_affine_sw(m, e->stream); };
            for (auto& L : layers) {
                pc(L.q_a_proj); pc(L.q_b_proj); pc(L.kv_a_proj); pc(L.linear_gate); pc(L.o_proj);
                pc(L.ix_q_proj); pc(L.ix_w_proj); pc(L.ix_tok_k_proj);
                pc(L.gate_proj); pc(L.up_proj); pc(L.down_proj);
                pc(L.moe_router); pc(L.lat_down_proj); pc(L.lat_up_proj);
                pc(L.sh_gate); pc(L.sh_up); pc(L.sh_down);
            }
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (!engram[s].active) continue;
                pc(engram[s].value_proj);
                for (uint32_t ci = 0u; ci < 4u; ++ci) pc(engram[s].key_projs[ci]);
            }
            if (dfly.loaded) {
                pc(dfly.eh_proj);
                for (auto& DL : dfly.layers) {
                    pc(DL.q_a_proj); pc(DL.q_b_proj); pc(DL.kv_a_proj); pc(DL.linear_gate); pc(DL.o_proj);
                    pc(DL.gate_proj); pc(DL.up_proj); pc(DL.down_proj);
                }
                pc(dfly.lc_gate_proj); pc(dfly.lc_up_proj); pc(dfly.lc_down_proj); pc(dfly.lc_out_proj);
            }
            cudaStreamSynchronize(e->stream);
        }
#endif
        return true;
    }

    /* -------- Engram Loader (`L = 1, 11, 21, 31`) -------- */
    void load_engram(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpath,
        const std::string& mpref,
        uint32_t wmode,
        uint64_t& tot_bytes)
    {
        namespace hy = bloodengine::spark::hy41;
        any_engram_active = false;

        const char* env_mode = std::getenv("BE_ENGRAM");
        if (!env_mode) env_mode = std::getenv("BE_ENGRAM_MODE");
        const char* env_vram = std::getenv("BE_ENGRAM_VRAM");
        const bool opt_off = (e->opts.engram_dir &&
                              (std::strcmp(e->opts.engram_dir, "off") == 0 ||
                               std::strcmp(e->opts.engram_dir, "none") == 0 ||
                               std::strcmp(e->opts.engram_dir, "0") == 0)) ||
                             (env_mode && (std::strcmp(env_mode, "off") == 0 || std::strcmp(env_mode, "0") == 0));
        if (opt_off) {
            if (tp_rank == 0u) fprintf(stderr, "[Hy41] Engram explicitly disabled (--engram off).\n");
            return;
        }
        const bool want_vram = (env_vram && env_vram[0] == '1') ||
                               (env_mode && std::strcmp(env_mode, "vram") == 0);

        /* Parse `engram_layer_head_vocab_sizes` ("2","12","22","32") from cfg or root_cfg */
        const JVal* vh_map = cfg ? cfg->get("engram_layer_head_vocab_sizes") : nullptr;
        if (!vh_map || vh_map->kind != JVal::JObj) vh_map = root_cfg.get("engram_layer_head_vocab_sizes");

        auto parse_16_primes = [](const JVal* arr, int64_t out[16]) -> bool {
            if (!arr || arr->kind != JVal::JArr) return false;
            uint32_t idx = 0u;
            for (const auto& el : arr->arr) {
                if (el.kind == JVal::JNum && idx < 16u) {
                    out[idx++] = static_cast<int64_t>(llround(el.num));
                } else if (el.kind == JVal::JArr) {
                    for (const auto& sub : el.arr) {
                        if (sub.kind == JVal::JNum && idx < 16u) {
                            out[idx++] = static_cast<int64_t>(llround(sub.num));
                        }
                    }
                }
            }
            return idx == 16u;
        };

        /* Load `lookup_table [120832]` */
        std::string lt_name;
        const std::vector<std::string> lt_cands = {
            mpref + "layers.1.engram_layer.lookup_table",
            mpref + "layers.1.engram_layer.tokenizer.lookup_table",
            mpref + "engram_lookup_table",
            mpref + "engram.lookup_table",
        };
        for (const auto& cand : lt_cands) {
            if (ts.has(cand)) { lt_name = cand; break; }
        }
        if (lt_name.empty()) {
            for (const auto& kv : ts.map) {
                if (kv.first.size() >= 13u &&
                    kv.first.compare(kv.first.size() - 13u, 13u, ".lookup_table") == 0) {
                    lt_name = kv.first;
                    break;
                }
            }
        }
        if (!lt_name.empty()) {
            const TensorEntry* lte = ts.get(lt_name);
            std::vector<uint8_t> raw;
            if (lte && ts.read_tensor_host(lt_name, raw)) {
                uint64_t ne = 1ULL;
                for (auto d : lte->shape) ne *= d;
                engram_lookup.resize(static_cast<size_t>(ne));
                if (lte->dtype == "I64") {
                    const int64_t* p = reinterpret_cast<const int64_t*>(raw.data());
                    for (size_t i = 0; i < engram_lookup.size(); ++i) engram_lookup[i] = static_cast<int32_t>(p[i]);
                } else if (lte->dtype == "I32" || lte->dtype == "U32") {
                    std::memcpy(engram_lookup.data(), raw.data(), engram_lookup.size() * sizeof(int32_t));
                } else {
                    for (size_t i = 0; i < engram_lookup.size(); ++i) {
                        engram_lookup[i] = static_cast<int32_t>(llround(host_elem_to_f32(raw.data(), lte->dtype, i)));
                    }
                }
            }
        }

        /* Build candidate shard directories: opts.engram_dir, <mpath>/../hy41_engram, <mpath>/engram, <mpath>/hy41_engram */
        std::vector<std::string> cand_dirs;
        if (e->opts.engram_dir && e->opts.engram_dir[0] && std::strcmp(e->opts.engram_dir, "auto") != 0) {
            cand_dirs.push_back(e->opts.engram_dir);
        }
        {
            std::string trimmed = mpath;
            while (trimmed.size() > 1u && trimmed.back() == '/') trimmed.pop_back();
            const size_t slash = trimmed.rfind('/');
            if (slash != std::string::npos && slash > 0u) {
                cand_dirs.push_back(trimmed.substr(0, slash) + "/hy41_engram");
            }
            cand_dirs.push_back(trimmed + "/../hy41_engram");
            cand_dirs.push_back(trimmed + "/engram");
            cand_dirs.push_back(trimmed + "/hy41_engram");
        }

        uint32_t loaded_slots = 0u;
        uint32_t vram_slots   = 0u;
        for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
            const uint32_t lid = hy::kEngramLayerIds[s];
            if (lid >= num_layers) continue;
            const std::string ep = mpref + "layers." + std::to_string(lid) + ".engram_layer";
            EngramSlot& ES = engram[s];
            ES.layer_id = lid;

            auto cleanup_slot = [&]() {
                ES.reader.close();
                ES.value_proj.free_gpu();
                for (uint32_t ci = 0u; ci < 4u; ++ci) ES.key_projs[ci].free_gpu();
                if (ES.d_head_norms) { cudaFree(ES.d_head_norms); ES.d_head_norms = nullptr; }
                if (ES.d_norm_key)   { cudaFree(ES.d_norm_key);   ES.d_norm_key   = nullptr; }
                if (ES.d_norm_query) { cudaFree(ES.d_norm_query); ES.d_norm_query = nullptr; }
                if (ES.d_hc_scales)  { cudaFree(ES.d_hc_scales);  ES.d_hc_scales  = nullptr; }
                if (ES.d_pre_gamma)  { cudaFree(ES.d_pre_gamma);  ES.d_pre_gamma  = nullptr; }
            };

            /* Open shard file: external `engram_L{lid}.bin` OR embedded safetensors embedding weight */
            bool opened = false;
            for (const auto& dir : cand_dirs) {
                const std::string fp = dir + "/engram_L" + std::to_string(lid) + ".bin";
                if (file_is_reg(fp) && ES.reader.open(fp)) {
                    opened = true;
                    break;
                }
            }
            if (!opened) {
                const std::string emb_t = ep + ".multi_head_embedding.embedding.weight";
                if (const TensorEntry* ete = ts.get(emb_t)) {
                    if (ES.reader.open(ete->file, emb_t.c_str())) {
                        opened = true;
                    }
                }
            }
            if (!opened) continue;

            /* Resolve 16 head primes for this layer */
            bool have_primes = false;
            if (vh_map) {
                const JVal* arr = vh_map->get(std::to_string(lid + 1u));
                if (!arr) arr = vh_map->get(std::to_string(lid));
                have_primes = parse_16_primes(arr, ES.primes);
            }
            if (!have_primes) {
                const uint64_t per_h = std::max<uint64_t>(1ULL, ES.reader.total_rows / hy::kEngramHeads);
                for (uint32_t h = 0u; h < hy::kEngramHeads; ++h) ES.primes[h] = static_cast<int64_t>(per_h);
            }

            /* Load per-layer Engram projection & norm weights */
            if (!load_matrix(ts, ep + ".value_proj", hidden_size, hy::kEngramDim, 0u, 0u, 1u, wmode, ES.value_proj, tot_bytes, true)) {
                cleanup_slot();
                continue;
            }
            bool keys_ok = true;
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                if (!load_matrix(ts, ep + ".key_projs." + std::to_string(ci), hidden_size, hy::kEngramDim,
                                 0u, 0u, 1u, wmode, ES.key_projs[ci], tot_bytes, true)) {
                    keys_ok = false;
                    break;
                }
            }
            if (!keys_ok) { cleanup_slot(); continue; }

            /* Pack `lookup_per_head_norms.{0..15}` -> contiguous `[16, 96]` F32 */
            std::vector<float> h_hnorm(hy::kEngramDim, 1.0f);
            bool hn_ok = true;
            if (ts.has(ep + ".lookup_per_head_norms.weight")) {
                std::vector<uint8_t> raw;
                const TensorEntry* te = ts.get(ep + ".lookup_per_head_norms.weight");
                if (te && ts.read_tensor_host(ep + ".lookup_per_head_norms.weight", raw)) {
                    for (uint32_t i = 0u; i < hy::kEngramDim; ++i) h_hnorm[i] = host_elem_to_f32(raw.data(), te->dtype, i);
                } else hn_ok = false;
            } else {
                for (uint32_t h = 0u; h < hy::kEngramHeads; ++h) {
                    const std::string wn = ts.has(ep + ".lookup_per_head_norms." + std::to_string(h) + ".weight")
                        ? (ep + ".lookup_per_head_norms." + std::to_string(h) + ".weight")
                        : (ep + ".lookup_per_head_norms." + std::to_string(h));
                    const TensorEntry* te = ts.get(wn);
                    std::vector<uint8_t> raw;
                    if (!te || !ts.read_tensor_host(wn, raw)) { hn_ok = false; break; }
                    for (uint32_t d = 0u; d < hy::kEngramHeadDim; ++d) {
                        h_hnorm[h * hy::kEngramHeadDim + d] = host_elem_to_f32(raw.data(), te->dtype, d);
                    }
                }
            }
            if (!hn_ok) { cleanup_slot(); continue; }
            cudaMalloc(&ES.d_head_norms, hy::kEngramDim * sizeof(float));
            cudaMemcpy(ES.d_head_norms, h_hnorm.data(), hy::kEngramDim * sizeof(float), cudaMemcpyHostToDevice);
            tot_bytes += hy::kEngramDim * sizeof(float);

            /* Pack `norm_key.{0..3}`, `norm_query.{0..3}`, `unified_per_hc_scales.{0..3}`, `unified_pre_gamma` */
            auto load_4stream_vec = [&](const std::string& base, float** out_ptr) -> bool {
                std::vector<float> buf(4ULL * hidden_size, 0.0f);
                if (ts.has(base) || ts.has(base + ".weight")) {
                    const std::string tn = ts.has(base) ? base : (base + ".weight");
                    const TensorEntry* te = ts.get(tn);
                    std::vector<uint8_t> raw;
                    if (!te || !ts.read_tensor_host(tn, raw)) return false;
                    uint64_t ne = 1ULL; for (auto d : te->shape) ne *= d;
                    if (ne == 4ULL * hidden_size) {
                        for (size_t i = 0; i < buf.size(); ++i) buf[i] = host_elem_to_f32(raw.data(), te->dtype, i);
                    } else if (ne == 4ULL) {
                        for (uint32_t ci = 0u; ci < 4u; ++ci) {
                            const float v = host_elem_to_f32(raw.data(), te->dtype, ci);
                            std::fill(buf.begin() + static_cast<size_t>(ci) * hidden_size,
                                      buf.begin() + static_cast<size_t>(ci + 1u) * hidden_size, v);
                        }
                    } else return false;
                } else {
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        const std::string c0 = base + "." + std::to_string(ci) + ".weight";
                        const std::string c1 = base + "." + std::to_string(ci);
                        const std::string tn = ts.has(c0) ? c0 : c1;
                        const TensorEntry* te = ts.get(tn);
                        std::vector<uint8_t> raw;
                        if (!te || !ts.read_tensor_host(tn, raw)) return false;
                        uint64_t ne = 1ULL; for (auto d : te->shape) ne *= d;
                        if (ne == 1ULL) {
                            const float v = host_elem_to_f32(raw.data(), te->dtype, 0);
                            std::fill(buf.begin() + static_cast<size_t>(ci) * hidden_size,
                                      buf.begin() + static_cast<size_t>(ci + 1u) * hidden_size, v);
                        } else if (ne >= hidden_size) {
                            for (uint32_t d = 0u; d < hidden_size; ++d) {
                                buf[static_cast<size_t>(ci) * hidden_size + d] = host_elem_to_f32(raw.data(), te->dtype, d);
                            }
                        } else return false;
                    }
                }
                cudaMalloc(out_ptr, buf.size() * sizeof(float));
                cudaMemcpy(*out_ptr, buf.data(), buf.size() * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += buf.size() * sizeof(float);
                return true;
            };

            if (!load_4stream_vec(ep + ".norm_key", &ES.d_norm_key) ||
                !load_4stream_vec(ep + ".norm_query", &ES.d_norm_query) ||
                !load_4stream_vec(ep + ".unified_per_hc_scales", &ES.d_hc_scales) ||
                !load_vec_f32_any(ts, {ep + ".unified_pre_gamma", ep + ".unified_pre_gamma.weight"},
                                  &ES.d_pre_gamma, nullptr, &tot_bytes)) {
                cleanup_slot();
                continue;
            }

            if (want_vram) {
                if (ES.reader.load_to_vram(e->stream)) {
                    ++vram_slots;
                    tot_bytes += ES.reader.data_bytes;
                } else if (tp_rank == 0u) {
                    fprintf(stderr, "[Hy41] Warning: VRAM preload failed for Engram L%u (%.2f GiB), streaming via O_DIRECT NVMe\n",
                            lid, static_cast<double>(ES.reader.data_bytes) / (1024.0 * 1024.0 * 1024.0));
                }
            }

            ES.active = true;
            any_engram_active = true;
            ++loaded_slots;
        }

        if (tp_rank == 0u) {
            if (loaded_slots == 0u) {
                fprintf(stderr, "[Hy41] Warning: Engram shards (engram_L{1,11,21,31}.bin) not found; running without Engram.\n");
            } else {
                fprintf(stderr, "[Hy41] Loaded %u/4 Engram shards (%s, lookup_vocab=%zu)\n",
                        loaded_slots, vram_slots == loaded_slots ? "VRAM-resident" : "NVMe O_DIRECT",
                        engram_lookup.size());
            }
        }
    }

    /* -------- Native Inline Zero-KV `DFly2.1` Drafter Loader -------- */
    void load_dfly(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpref,
        uint32_t wmode,
        uint64_t& tot_bytes)
    {
        namespace hy = bloodengine::spark::hy41;
        dfly.loaded = false;
        const char* env_off = std::getenv("BE_NO_DFLY");
        if (env_off && env_off[0] == '1') return;

        std::string dl_pfx;
        for (const std::string& cand : {mpref + "dfly_layers.", std::string("dfly_layers."), mpref + "dfly.layers."}) {
            if (ts.has(cand + "0.input_layernorm.weight")) { dl_pfx = cand; break; }
        }
        if (dl_pfx.empty()) return;

        uint32_t n_df = 0u;
        while (n_df < hy::kDflyNumLayers &&
               ts.has(dl_pfx + std::to_string(n_df) + ".input_layernorm.weight")) {
            ++n_df;
        }
        if (n_df == 0u) return;

        dfly.num_layers = n_df;
        dfly.h_loc      = hy::kDflyHeads / tp_ws;
        if (cfg && cfg->has("dfly_mask_token_id")) {
            dfly.mask_token_id = static_cast<int32_t>(cfg->get_i64("dfly_mask_token_id", hy::kDflyMaskTokId));
        } else if (root_cfg.has("dfly_mask_token_id")) {
            dfly.mask_token_id = static_cast<int32_t>(root_cfg.get_i64("dfly_mask_token_id", hy::kDflyMaskTokId));
        }
        dfly.cum_stop   = (tp_ws == 1u) ? 0.38f : 0.30f;
        dfly.enable_sam = true;
        if (const char* ct = std::getenv("BE_DFLY_CONF_THRESH")) {
            const float v = std::strtof(ct, nullptr);
            if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) dfly.conf_thresh = v;
        }
        if (const char* cs = std::getenv("BE_DFLY_CUM_STOP")) {
            const float v = std::strtof(cs, nullptr);
            if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) dfly.cum_stop = v;
        }
        if (const char* sm = std::getenv("BE_DFLY_SAM")) {
            dfly.enable_sam = (std::atoi(sm) != 0);
        }

        /* 1. `mtp_fusion` (`enorm`, `hnorm`, `eh_proj [D, 2*D]`, `gate0..2`) */
        std::string fp;
        for (const std::string& cand : {dl_pfx + "mtp_fusion", mpref + "mtp_fusion", mpref + "dfly_mtp_fusion",
                                        mpref + "dfly.mtp_fusion", mpref + "dfly_fusion",
                                        mpref + "dfly_layers.mtp_fusion"}) {
            if (has_any_matrix(ts, cand + ".eh_proj") || has_any_matrix(ts, cand + ".proj") ||
                has_any_matrix(ts, cand + ".fc")) {
                fp = cand;
                break;
            }
        }
        if (!fp.empty()) {
            const std::string epn = has_any_matrix(ts, fp + ".eh_proj") ? (fp + ".eh_proj")
                                  : (has_any_matrix(ts, fp + ".proj") ? (fp + ".proj") : (fp + ".fc"));
            if (load_vec_f32_any(ts, {fp + ".enorm.weight", fp + ".embed_norm.weight", fp + ".enorm"},
                                 &dfly.d_enorm, nullptr, &tot_bytes) &&
                load_vec_f32_any(ts, {fp + ".hnorm.weight", fp + ".hidden_norm.weight", fp + ".hnorm"},
                                 &dfly.d_hnorm, nullptr, &tot_bytes) &&
                load_matrix(ts, epn, hidden_size, 2u * hidden_size, 0u, 0u, 1u, wmode, dfly.eh_proj, tot_bytes, true)) {
                dfly.has_fusion = true;
                (void)load_vec_f32_broadcast(ts, {fp + ".gate0", fp + ".gate0.weight", fp + ".gates.0",
                                                  fp + ".alpha_0", fp + ".gate"}, hidden_size, &dfly.d_gate0, tot_bytes);
                if (!dfly.d_gate0) {
                    std::vector<float> ones(hidden_size, 1.0f);
                    cudaMalloc(&dfly.d_gate0, hidden_size * sizeof(float));
                    cudaMemcpy(dfly.d_gate0, ones.data(), hidden_size * sizeof(float), cudaMemcpyHostToDevice);
                    tot_bytes += hidden_size * sizeof(float);
                }
                const bool g1 = load_vec_f32_broadcast(ts, {fp + ".gate1", fp + ".gate1.weight", fp + ".gates.1",
                                                            fp + ".alpha_1"}, hidden_size, &dfly.d_gate1, tot_bytes);
                const bool g2 = load_vec_f32_broadcast(ts, {fp + ".gate2", fp + ".gate2.weight", fp + ".gates.2",
                                                            fp + ".alpha_2"}, hidden_size, &dfly.d_gate2, tot_bytes);
                dfly.fuse012 = (g1 && g2);
            }
        }

        /* 2. 5 DFly2.1 MLA + Dense MLP (`9216`) layers */
        dfly.layers.resize(n_df);
        dfly.max_inter_loc = 0u;
        for (uint32_t dl = 0u; dl < n_df; ++dl) {
            DflyLayer& DL = dfly.layers[dl];
            const std::string dlp = dl_pfx + std::to_string(dl);
            const std::string dap = dlp + ".self_attn";
            const std::string dmp = dlp + ".mlp";

            if (!load_vec_f32_any(ts, {dlp + ".input_layernorm.weight"}, &DL.d_in_norm, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {dlp + ".post_attention_layernorm.weight"}, &DL.d_post_attn_norm, nullptr, &tot_bytes) ||
                !load_matrix(ts, dap + ".q_a_proj", hy::kQLoraRank, hidden_size, 0u, 0u, 1u, wmode, DL.q_a_proj, tot_bytes) ||
                !load_vec_f32_any(ts, {dap + ".q_a_layernorm.weight"}, &DL.d_q_a_norm, nullptr, &tot_bytes) ||
                !load_matrix(ts, dap + ".q_b_proj", hy::kDflyHeads * hy::kQkHeadDim, hy::kQLoraRank, 1u, tp_rank, tp_ws, wmode, DL.q_b_proj, tot_bytes) ||
                !load_matrix(ts, dap + ".kv_a_proj_with_mqa", hy::kKvADim, hidden_size, 0u, 0u, 1u, wmode, DL.kv_a_proj, tot_bytes) ||
                !load_vec_f32_any(ts, {dap + ".kv_a_layernorm.weight"}, &DL.d_kv_a_norm, nullptr, &tot_bytes) ||
                !load_kv_b_to_uk_uv(ts, dap + ".kv_b_proj", hy::kDflyHeads, tp_rank, tp_ws, use_fp8_ukuv,
                                    &DL.d_w_uk_bf16, &DL.d_w_uv_bf16, &DL.d_w_uk_fp8, &DL.d_w_uk_sc,
                                    &DL.d_w_uv_fp8, &DL.d_w_uv_sc, tot_bytes, e->stream) ||
                !load_matrix(ts, dap + ".o_proj", hidden_size, hy::kDflyHeads * hy::kVHeadDim, 2u, tp_rank, tp_ws, wmode, DL.o_proj, tot_bytes)) {
                fprintf(stderr, "[Hy41] Warning: DFly2.1 layer %u MLA load failed; disabling native DFly2.1\n", dl);
                free_dfly();
                return;
            }
            if (has_any_matrix(ts, dap + ".linear_gate")) {
                (void)load_matrix(ts, dap + ".linear_gate", hy::kDflyHeads * hy::kVHeadDim, hidden_size,
                                  1u, tp_rank, tp_ws, wmode, DL.linear_gate, tot_bytes);
            }
            if (ts.has(dap + ".learnable_sink_param")) {
                (void)load_vec_f32(ts, dap + ".learnable_sink_param", &DL.d_sinks, nullptr, &tot_bytes,
                                   tp_rank * dfly.h_loc, dfly.h_loc);
            }
            (void)load_vec_f32_any(ts, {dap + ".post_proj_norm.weight", dlp + ".post_proj_norm.weight"},
                                   &DL.d_post_proj_norm, nullptr, &tot_bytes);

            uint32_t d_inter = hy::kDflyInter;
            if (const TensorEntry* gt = ts.get(dmp + ".gate_proj.weight")) {
                if (gt->shape.size() == 2 && gt->shape[0] > 0) d_inter = static_cast<uint32_t>(gt->shape[0]);
            } else if (const TensorEntry* gt = ts.get(dmp + ".gate_proj.weight_packed")) {
                if (gt->shape.size() == 2 && gt->shape[0] > 0) d_inter = static_cast<uint32_t>(gt->shape[0]);
            } else if (const TensorEntry* gt = ts.get(dmp + ".gate_proj.tq2_packed")) {
                if (gt->shape.size() == 2 && gt->shape[0] > 0) d_inter = static_cast<uint32_t>(gt->shape[0]);
            } else if (const TensorEntry* gt = ts.get(dmp + ".gate_up_proj.weight")) {
                if (gt->shape.size() == 2 && gt->shape[0] > 0) d_inter = static_cast<uint32_t>(gt->shape[0] / 2ULL);
            }
            DL.inter_loc = d_inter / tp_ws;
            dfly.max_inter_loc = std::max(dfly.max_inter_loc, DL.inter_loc);

            bool mlp_ok = false;
            if (has_any_matrix(ts, dmp + ".gate_up_proj")) {
                mlp_ok = load_matrix(ts, dmp + ".gate_up_proj", d_inter, hidden_size, 1u, tp_rank, tp_ws, wmode, DL.gate_proj, tot_bytes, false, 0u) &&
                         load_matrix(ts, dmp + ".gate_up_proj", d_inter, hidden_size, 1u, tp_rank, tp_ws, wmode, DL.up_proj,   tot_bytes, false, d_inter) &&
                         load_matrix(ts, dmp + ".down_proj", hidden_size, d_inter, 2u, tp_rank, tp_ws, wmode, DL.down_proj, tot_bytes, false);
            } else {
                mlp_ok = load_matrix(ts, dmp + ".gate_proj", d_inter, hidden_size, 1u, tp_rank, tp_ws, wmode, DL.gate_proj, tot_bytes, false) &&
                         load_matrix(ts, dmp + ".up_proj",   d_inter, hidden_size, 1u, tp_rank, tp_ws, wmode, DL.up_proj,   tot_bytes, false) &&
                         load_matrix(ts, dmp + ".down_proj", hidden_size, d_inter, 2u, tp_rank, tp_ws, wmode, DL.down_proj, tot_bytes, false);
            }
            if (!mlp_ok) {
                fprintf(stderr, "[Hy41] Warning: DFly2.1 layer %u MLP load failed; disabling native DFly2.1\n", dl);
                free_dfly();
                return;
            }
            (void)load_vec_f32_any(ts, {dmp + ".post_fc2_norm.weight", dlp + ".post_fc2_norm.weight"},
                                   &DL.d_post_mlp_norm, nullptr, &tot_bytes);
        }

        /* 3. DFly2.1 `final_norm` (`model.dfly_layers.final_norm.weight` FIRST — never silently miss!) */
        (void)load_vec_f32_any(ts, {dl_pfx + "final_norm.weight", dl_pfx + "norm.weight",
                                    mpref + "dfly_final_norm.weight", mpref + "dfly_norm.weight",
                                    mpref + "dfly.final_norm.weight", mpref + "dfly.norm.weight",
                                    mpref + "final_norm.weight"},
                               &dfly.d_final_norm, nullptr, &tot_bytes);

        /* 4. Optional `logit_correction` (`hidden_norm`, `embed_norm`, MLP `6144 -> 3072 -> 128`, `vocab_proj`/`out_proj`, `slot_scale`) */
        std::string lcp;
        for (const std::string& cand : {dl_pfx + "logit_correction", mpref + "logit_correction",
                                        mpref + "dfly_logit_correction",
                                        mpref + "dfly.logit_correction", mpref + "dfly_layers.logit_correction"}) {
            if (ts.has(cand + ".hidden_norm.weight") || ts.has(cand + ".h_norm.weight")) {
                lcp = cand;
                break;
            }
        }
        if (!lcp.empty()) {
            const bool norms_ok =
                load_vec_f32_any(ts, {lcp + ".hidden_norm.weight", lcp + ".h_norm.weight"}, &dfly.d_lc_hnorm, nullptr, &tot_bytes) &&
                load_vec_f32_any(ts, {lcp + ".embed_norm.weight",  lcp + ".e_norm.weight"}, &dfly.d_lc_enorm, nullptr, &tot_bytes);
            if (norms_ok) {
                auto probe_rows = [&](const std::string& pfx, uint32_t def_n) -> uint32_t {
                    for (const char* sfx : {".weight", ".weight_packed", ".tq2_packed", ".jt_packed"}) {
                        if (const TensorEntry* te = ts.get(pfx + sfx)) {
                            if (te->shape.size() >= 2 && te->shape[0] > 0) return static_cast<uint32_t>(te->shape[0]);
                        }
                    }
                    return def_n;
                };

                bool body_ok = false;
                if (has_any_matrix(ts, lcp + ".gate_proj") && has_any_matrix(ts, lcp + ".up_proj") &&
                    has_any_matrix(ts, lcp + ".down_proj")) {
                    dfly.lc_inter     = probe_rows(lcp + ".gate_proj", hy::kDflyLcInter);
                    dfly.lc_rank      = probe_rows(lcp + ".down_proj", hy::kDflyLcRank);
                    dfly.lc_is_swiglu = true;
                    body_ok = load_matrix(ts, lcp + ".gate_proj", dfly.lc_inter, 2u * hidden_size, 0u, 0u, 1u, wmode, dfly.lc_gate_proj, tot_bytes) &&
                              load_matrix(ts, lcp + ".up_proj",   dfly.lc_inter, 2u * hidden_size, 0u, 0u, 1u, wmode, dfly.lc_up_proj,   tot_bytes) &&
                              load_matrix(ts, lcp + ".down_proj", dfly.lc_rank,  dfly.lc_inter,    0u, 0u, 1u, wmode, dfly.lc_down_proj, tot_bytes);
                } else {
                    std::string p1, p2;
                    for (const char* c1 : {".fc1", ".in_proj", ".proj1", ".w1", ".mlp.0"}) {
                        if (has_any_matrix(ts, lcp + c1)) { p1 = lcp + c1; break; }
                    }
                    for (const char* c2 : {".fc2", ".feat_proj", ".bottleneck", ".proj2", ".w2", ".mlp.2", ".down_proj"}) {
                        if (has_any_matrix(ts, lcp + c2)) { p2 = lcp + c2; break; }
                    }
                    if (!p1.empty() && !p2.empty()) {
                        dfly.lc_inter     = probe_rows(p1, hy::kDflyLcInter);
                        dfly.lc_rank      = probe_rows(p2, hy::kDflyLcRank);
                        dfly.lc_is_swiglu = false;
                        body_ok = load_matrix(ts, p1, dfly.lc_inter, 2u * hidden_size, 0u, 0u, 1u, wmode, dfly.lc_gate_proj, tot_bytes) &&
                                  load_matrix(ts, p2, dfly.lc_rank,  dfly.lc_inter,    0u, 0u, 1u, wmode, dfly.lc_down_proj, tot_bytes);
                    }
                }

                if (body_ok) {
                    /* Output head: direct vocab projection `[V, lc_rank]` OR hidden delta `[D, lc_rank]` */
                    std::string pout;
                    for (const char* co : {".vocab_proj", ".lm_proj", ".out_proj", ".head", ".delta_lm_head", ".hidden_proj"}) {
                        if (has_any_matrix(ts, lcp + co)) {
                            pout = lcp + co;
                            break;
                        }
                    }
                    if (pout.empty() && !dfly.lc_is_swiglu && has_any_matrix(ts, lcp + ".up_proj")) {
                        pout = lcp + ".up_proj";
                    }
                    if (!pout.empty()) {
                        const uint32_t out_n = probe_rows(pout, vocab_size);
                        if (out_n == vocab_size) {
                            const bool shard_v = e->lm_head_sharded_b16 && (tp_ws > 1u);
                            dfly.lc_has_vocab = true;
                            dfly.has_lc = load_matrix(ts, pout, vocab_size, dfly.lc_rank,
                                                      shard_v ? 3u : 0u, shard_v ? tp_rank : 0u, shard_v ? tp_ws : 1u,
                                                      0u, dfly.lc_out_proj, tot_bytes, false);
                        } else if (out_n == hidden_size) {
                            dfly.lc_has_vocab = false;
                            dfly.has_lc = load_matrix(ts, pout, hidden_size, dfly.lc_rank,
                                                      0u, 0u, 1u, 0u, dfly.lc_out_proj, tot_bytes, false);
                        }
                    }
                }
                if (dfly.has_lc) {
                    (void)load_vec_f32_any(ts, {lcp + ".slot_scale", lcp + ".slot_scales",
                                                lcp + ".scale", lcp + ".alpha"},
                                           &dfly.d_lc_slot_scale, nullptr, &tot_bytes);
                    if (dfly.lc_has_vocab && dfly.lc_out_proj.kind == MAT_BF16 && dfly.lc_rank <= 512u) {
                        const uint32_t vn = dfly.lc_out_proj.N;
                        if (cudaMalloc(&dfly.d_lc_out_row_l2, static_cast<size_t>(vn) * sizeof(float)) == cudaSuccess) {
                            hy::launch_hy41_bf16_row_l2(
                                reinterpret_cast<const __nv_bfloat16*>(dfly.lc_out_proj.d_w),
                                dfly.d_lc_out_row_l2, vn, dfly.lc_rank, e->stream);
                            cudaStreamSynchronize(e->stream);
                            tot_bytes += static_cast<size_t>(vn) * sizeof(float);
                        }
                    }
                    /* Quantize BF16 lc_gate_proj & lc_up_proj -> FP8-g32 (2x less DRAM & saves ~35 MiB VRAM!) */
                    if (dfly.lc_is_swiglu && dfly.lc_has_vocab &&
                        dfly.lc_gate_proj.kind == MAT_BF16 && dfly.lc_up_proj.kind == MAT_BF16 &&
                        !dfly.lc_gate_proj.d_bias && !dfly.lc_up_proj.d_bias &&
                        ((hidden_size & 31u) == 0u) && dfly.d_lc_out_row_l2 != nullptr) {
                        const size_t elems = static_cast<size_t>(dfly.lc_inter) * 2ULL * hidden_size;
                        const size_t sc_b  = (elems >> 5u) * sizeof(__nv_bfloat16);
                        if (cudaMalloc(&dfly.d_lc_gate_fp8, elems) == cudaSuccess &&
                            cudaMalloc(&dfly.d_lc_gate_sc,  sc_b)  == cudaSuccess &&
                            cudaMalloc(&dfly.d_lc_up_fp8,   elems) == cudaSuccess &&
                            cudaMalloc(&dfly.d_lc_up_sc,    sc_b)  == cudaSuccess) {
                            hy::launch_hy41_quant_bf16_to_fp8_g32(
                                reinterpret_cast<const __nv_bfloat16*>(dfly.lc_gate_proj.d_w),
                                dfly.d_lc_gate_fp8, dfly.d_lc_gate_sc, elems, e->stream);
                            hy::launch_hy41_quant_bf16_to_fp8_g32(
                                reinterpret_cast<const __nv_bfloat16*>(dfly.lc_up_proj.d_w),
                                dfly.d_lc_up_fp8, dfly.d_lc_up_sc, elems, e->stream);
                            cudaStreamSynchronize(e->stream);
                            dfly.lc_gate_proj.free_gpu();
                            dfly.lc_up_proj.free_gpu();
                        } else {
                            if (dfly.d_lc_gate_fp8) { cudaFree(dfly.d_lc_gate_fp8); dfly.d_lc_gate_fp8 = nullptr; }
                            if (dfly.d_lc_gate_sc)  { cudaFree(dfly.d_lc_gate_sc);  dfly.d_lc_gate_sc  = nullptr; }
                            if (dfly.d_lc_up_fp8)   { cudaFree(dfly.d_lc_up_fp8);   dfly.d_lc_up_fp8   = nullptr; }
                            if (dfly.d_lc_up_sc)    { cudaFree(dfly.d_lc_up_sc);    dfly.d_lc_up_sc    = nullptr; }
                        }
                    }
                }
            }
        }

        /* 4b. Draft-only FP8-g32 LM Head copy for BF16 lm_head (1.88x less DRAM; target verify stays BF16 0-ULP!) */
        {
            const char* bf_lm_env = std::getenv("BE_DFLY_BF16_LM");
            const bool want_fp8_lm = !(bf_lm_env && bf_lm_env[0] == '1');
            const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
            if (want_fp8_lm && head.kind == MAT_BF16 && !head.d_bias && head.d_w != nullptr &&
                head.K == hidden_size && ((hidden_size & 511u) == 0u) && head.N > 0u) {
                const size_t elems = static_cast<size_t>(head.N) * head.K;
                const size_t sc_b  = (elems >> 5u) * sizeof(__nv_bfloat16);
                if (cudaMalloc(&dfly.d_lm_fp8, elems) == cudaSuccess &&
                    cudaMalloc(&dfly.d_lm_sc,  sc_b)  == cudaSuccess) {
                    hy::launch_hy41_quant_bf16_to_fp8_g32(
                        reinterpret_cast<const __nv_bfloat16*>(head.d_w),
                        dfly.d_lm_fp8, dfly.d_lm_sc, elems, e->stream);
                    cudaStreamSynchronize(e->stream);
                    dfly.lm_fp8_n = head.N;
                    tot_bytes += elems + sc_b;
                } else {
                    if (dfly.d_lm_fp8) { cudaFree(dfly.d_lm_fp8); dfly.d_lm_fp8 = nullptr; }
                    if (dfly.d_lm_sc)  { cudaFree(dfly.d_lm_sc);  dfly.d_lm_sc  = nullptr; }
                }
            }
        }

        /* 5. Optional `confidence_head` (`model.dfly_layers.confidence_head.*` FIRST!) */
        for (const std::string& cp : {dl_pfx + "confidence_head",
                                      mpref + "confidence_head", mpref + "dfly_confidence_head",
                                      mpref + "dfly.confidence_head", lcp.empty() ? std::string() : (lcp + ".confidence_head")}) {
            if (cp.empty()) continue;
            uint32_t cw_len = 0u;
            if (load_vec_f32_any(ts, {cp + ".proj.weight", cp + ".linear.weight", cp + ".weight"},
                                 &dfly.d_conf_w, &cw_len, &tot_bytes)) {
                if (cw_len == hidden_size + dfly.lc_rank && dfly.has_lc) {
                    dfly.conf_lc_rank = dfly.lc_rank;
                    dfly.has_conf = true;
                } else if (cw_len == hidden_size) {
                    dfly.conf_lc_rank = 0u;
                    dfly.has_conf = true;
                } else {
                    cudaFree(dfly.d_conf_w);
                    dfly.d_conf_w = nullptr;
                }
                if (dfly.has_conf) {
                    (void)load_vec_f32_any(ts, {cp + ".proj.bias", cp + ".linear.bias", cp + ".bias"},
                                           &dfly.d_conf_b, nullptr, &tot_bytes);
                    break;
                }
            }
        }

        if (!alloc_dfly_scratch()) {
            free_dfly();
            return;
        }
        dfly.loaded = true;
        if (tp_rank == 0u) {
            fprintf(stderr, "[Hy41] Loaded Native DFly2.1 drafter (%u MLA+MLP layers, fuse012=%u, final_norm=%u, logit_corr=%u, lc_prune=%u, conf_head=%u)\n",
                    dfly.num_layers, dfly.fuse012 ? 1u : 0u, dfly.d_final_norm ? 1u : 0u,
                    dfly.has_lc ? 1u : 0u, dfly.d_lc_out_row_l2 ? 1u : 0u, dfly.has_conf ? 1u : 0u);
        }
    }

    /* ============================================================================
     * 2. Public `forward_rows(...)` — Full 42-Layer Hy4.1-Flash Forward Pass
     * ============================================================================ */
    bool forward_rows(
        be_engine* e,
        const int32_t* d_ids,
        const int32_t* h_ids,
        uint32_t M,
        uint32_t start_pos,
        const int32_t* d_start_pos,
        bool compute_logits)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e || M == 0u || layers.empty()) return false;
        if (!ensure_scratch(M)) return false;

        const uint32_t D = hidden_size;
        const uint32_t M_pad = (M + 15u) & ~15u;

        /* Resolve concrete host position when needed for DSA pooling / Engram indexing */
        uint32_t eff_pos = start_pos;
        if (d_start_pos != nullptr) {
            int32_t tmp_pos = 0;
            cudaMemcpyAsync(&tmp_pos, d_start_pos, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            eff_pos = static_cast<uint32_t>(tmp_pos);
        }

        /* Prepare rollback-safe Engram prev_tail AND launch cross-layer async io_uring prefetch BEFORE Layer 0! */
        const int32_t* eng_ids_host = h_ids;
        Hy41EngramTail eng_prev_tail{};
        bool eng_async_inflight[4] = {false, false, false, false};
        struct EngPoolGuard {
            bloodengine::spark::hy41::Hy41EngramAsyncPool* pool;
            bool* inflight;
            ~EngPoolGuard() {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (inflight[s]) { pool->wait(s); inflight[s] = false; }
                }
            }
        } eng_guard{&engram_pool, eng_async_inflight};

        if (any_engram_active) {
            ensure_engram_scratch(M);
            if (!eng_ids_host) {
                h_ids_fallback.resize(M);
                cudaMemcpyAsync(h_ids_fallback.data(), d_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, e->stream);
                cudaStreamSynchronize(e->stream);
                eng_ids_host = h_ids_fallback.data();
            }
            if (eng_tok_history.size() > eff_pos) {
                eng_tok_history.resize(eff_pos);
            } else if (eng_tok_history.size() < eff_pos) {
                eng_tok_history.resize(eff_pos, hy::kEngramPadId);
            }
            const int32_t t_m2 = (eff_pos >= 2u) ? eng_tok_history[eff_pos - 2u] : hy::kEngramPadId;
            const int32_t t_m1 = (eff_pos >= 1u) ? eng_tok_history[eff_pos - 1u] : hy::kEngramPadId;
            auto compress_id = [&](int32_t tok) -> int64_t {
                if (!engram_lookup.empty() && tok >= 0 && static_cast<uint32_t>(tok) < engram_lookup.size()) {
                    return static_cast<int64_t>(engram_lookup[static_cast<size_t>(tok)]);
                }
                if (!engram_lookup.empty() && static_cast<uint32_t>(hy::kEngramPadId) < engram_lookup.size()) {
                    return static_cast<int64_t>(engram_lookup[static_cast<size_t>(hy::kEngramPadId)]);
                }
                return static_cast<int64_t>(tok);
            };
            eng_prev_tail = Hy41EngramTail{{compress_id(t_m2), compress_id(t_m1)}};
            eng_tok_history.insert(eng_tok_history.end(), eng_ids_host, eng_ids_host + M);

            /* Hash all active Engram slots & submit pipelined io_uring SSD prefetches concurrently behind GPU compute! */
            bool mask_written = false;
            for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                if (!engram[s].active) continue;
                hy::hy41_engram_compute_rows(
                    static_cast<int>(s), eng_ids_host, M,
                    engram_lookup.empty() ? nullptr : engram_lookup.data(),
                    static_cast<uint32_t>(engram_lookup.size()),
                    engram[s].primes, eng_prev_tail,
                    h_eng_rows[s].data(), mask_written ? nullptr : h_eng_mask.data(), nullptr, nullptr);
                mask_written = true;
                if (engram[s].reader.d_vram == nullptr) {
                    engram_pool.submit(s, &engram[s].reader, h_eng_rows[s].data(),
                                       static_cast<size_t>(M) * hy::kEngramHeads, h_eng_bf16_pin[s]);
                    eng_async_inflight[s] = true;
                }
            }
            if (mask_written) {
                cudaMemcpyAsync(d_eng_mask, h_eng_mask.data(), static_cast<size_t>(M), cudaMemcpyHostToDevice, e->stream);
            }
        }

        /* 1. Embedding lookup -> broadcast to 4-stream `d_H [M, 4, D]` */
        e->prof_mark(be_engine::PB_EMBED);
        embed_lookup(e, d_ids, d_xnorm, M);
        hy::launch_hy41_init_4stream(d_xnorm, d_H, M, D, e->stream);
        e->cur_launches++;

        /* Sublayer aliases carved safely out of `d_work_a` & `d_work_b` (zero overlap with `e->d_*`!) */
        float* const d_q_abs       = d_work_a;
        float* const d_out_lat     = d_work_b;
        float* const d_q_b         = d_attn_buf0;
        float* const d_attn_out    = d_attn_buf0;
        float* const d_attn_gate   = d_attn_buf1;
        float* const d_l0_gate     = d_work_a;
        float* const d_l0_up       = d_work_b;
        float* const d_l0_act      = d_attn_buf0;
        float* const d_lat_in      = d_work_a;
        float* const d_lat_out     = d_work_a + static_cast<size_t>(M_pad) * latent_dim;
        float* const d_sh_gate     = d_work_b;
        float* const d_sh_up       = d_work_b + static_cast<size_t>(M_pad) * shared_inter;
        float* const d_sh_act      = d_work_b + static_cast<size_t>(M_pad) * 2ULL * shared_inter;
        float* const d_sh_out      = d_work_b + static_cast<size_t>(M_pad) * 3ULL * shared_inter;
        float* const d_eng_norm    = d_work_a;
        float* const d_eng_val     = d_work_a + static_cast<size_t>(M_pad) * hy::kEngramDim;
        float* const d_eng_key_tmp = d_work_a + static_cast<size_t>(M_pad) * (hy::kEngramDim + D);
        float* const d_eng_keys    = d_work_b;

        float* cur_post  = d_post_a;
        float* next_post = d_post_b;
        bool has_pending_post = false;

        /* 2. Execute all 42 layers */
        for (uint32_t li = 0u; li < num_layers; ++li) {
            const Layer& L = layers[li];

            /* ---- 2A. Optional Engram (`L = 1, 11, 21, 31`) + Super-iHC Pre-Attention Norm ---- */
            const bool run_eng = (L.engram_slot >= 0) && engram[L.engram_slot].active;
            if (run_eng) {
                /* Break Super-iHC fusion right before Engram because Engram mutates 4-stream `d_H`! */
                e->prof_mark(be_engine::PB_NORM_HC);
                if (has_pending_post) {
                    hy::launch_hy41_ihc_post_expand(d_H, d_branch, cur_post, d_H, M, D, e->stream);
                    e->cur_launches++;
                    has_pending_post = false;
                }

                e->prof_mark(be_engine::PB_ENGRAM_PLE);
                const uint32_t eslot = static_cast<uint32_t>(L.engram_slot);
                EngramSlot& ES = engram[eslot];

                if (ES.reader.d_vram != nullptr) {
                    cudaMemcpyAsync(d_eng_rows, h_eng_rows[eslot].data(),
                                    static_cast<size_t>(M) * hy::kEngramHeads * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, e->stream);
                    hy::launch_hy41_engram_vram_gather_norm(
                        ES.reader.d_vram, d_eng_rows, ES.d_head_norms, d_eng_norm,
                        M, ES.reader.total_rows, e->stream);
                    e->cur_launches++;
                } else {
                    if (eng_async_inflight[eslot]) {
                        engram_pool.wait(eslot);
                        eng_async_inflight[eslot] = false;
                    }
                    cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot],
                                    static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                    cudaMemcpyHostToDevice, e->stream);
                    hy::launch_hy41_engram_per_head_norm(d_eng_bf16, ES.d_head_norms, d_eng_norm, M, e->stream);
                    e->cur_launches++;
                }

                /* Shared-Q8 DP4A path for Engram value_proj + 4x key_projs (M <= 16) */
                auto aff_ok_468 = [](const BeMatrix& m) {
                    return dp4a_affine_ok(m) && (m.gs == 64u || m.gs == 128u) &&
                           (m.bits == 4u || m.bits == 6u || m.bits == 8u) && !m.d_bias;
                };
                const bool eng_shared_dp4a = (M <= 16u) && e->d_xq8 && (hy::kEngramDim <= e->xq8_max_k) &&
                    aff_ok_468(ES.value_proj) &&
                    aff_ok_468(ES.key_projs[0]) && aff_ok_468(ES.key_projs[1]) &&
                    aff_ok_468(ES.key_projs[2]) && aff_ok_468(ES.key_projs[3]) &&
                    ES.key_projs[0].gs == ES.value_proj.gs && ES.key_projs[1].gs == ES.value_proj.gs &&
                    ES.key_projs[2].gs == ES.value_proj.gs && ES.key_projs[3].gs == ES.value_proj.gs;
                if (eng_shared_dp4a) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_eng_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, hy::kEngramDim,
                        1e-6f, 0u, 0u, 0u, e->stream, true);
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(ES.value_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(ES.value_proj.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(ES.value_proj.d_b),
                        e->d_xq8, e->d_xsc, e->d_xsum, d_eng_val,
                        M, ES.value_proj.N, ES.value_proj.K, ES.value_proj.bits, ES.value_proj.gs, ES.value_proj.wpr,
                        e->stream, true);
                    e->cur_launches += 2u;
                    if (M == 1u) {
                        bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                            reinterpret_cast<const uint32_t*>(ES.key_projs[0].d_w), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[0].d_s), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[0].d_b), d_eng_keys + 0ULL * D, D, ES.key_projs[0].bits, ES.key_projs[0].wpr,
                            reinterpret_cast<const uint32_t*>(ES.key_projs[1].d_w), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[1].d_s), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[1].d_b), d_eng_keys + 1ULL * D, D, ES.key_projs[1].bits, ES.key_projs[1].wpr,
                            reinterpret_cast<const uint32_t*>(ES.key_projs[2].d_w), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[2].d_s), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[2].d_b), d_eng_keys + 2ULL * D, D, ES.key_projs[2].bits, ES.key_projs[2].wpr,
                            reinterpret_cast<const uint32_t*>(ES.key_projs[3].d_w), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[3].d_s), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[3].d_b), d_eng_keys + 3ULL * D, D, ES.key_projs[3].bits, ES.key_projs[3].wpr,
                            e->d_xq8, e->d_xsc, e->d_xsum, 1u, hy::kEngramDim, ES.value_proj.gs, e->stream, true);
                        e->cur_launches++;
                    } else {
                        for (uint32_t ci = 0u; ci < 4u; ++ci) {
                            const BeMatrix& kp = ES.key_projs[ci];
                            bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                                reinterpret_cast<const uint32_t*>(kp.d_w),
                                reinterpret_cast<const __nv_bfloat16*>(kp.d_s),
                                reinterpret_cast<const __nv_bfloat16*>(kp.d_b),
                                e->d_xq8, e->d_xsc, e->d_xsum, d_eng_key_tmp,
                                M, kp.N, kp.K, kp.bits, kp.gs, kp.wpr, e->stream, true);
                            const uint32_t n_sc = ((D & 3u) == 0u) ? (D >> 2u) : D;
                            bloodengine::spark::hy41_rt::k_hy41_scatter_stream_c<<<
                                dim3((n_sc + 255u) / 256u, M), 256, 0, e->stream>>>(
                                d_eng_key_tmp, d_eng_keys, M, D, ci);
                            e->cur_launches += 2u;
                        }
                    }
                } else {
                    run_linear(e, ES.value_proj, d_eng_norm, d_eng_val, M, true);
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        if (M == 1u) {
                            run_linear(e, ES.key_projs[ci], d_eng_norm, d_eng_keys + static_cast<size_t>(ci) * D, 1u, true);
                        } else {
                            run_linear(e, ES.key_projs[ci], d_eng_norm, d_eng_key_tmp, M, true);
                            const uint32_t n_sc = ((D & 3u) == 0u) ? (D >> 2u) : D;
                            bloodengine::spark::hy41_rt::k_hy41_scatter_stream_c<<<
                                dim3((n_sc + 255u) / 256u, M), 256, 0, e->stream>>>(
                                d_eng_key_tmp, d_eng_keys, M, D, ci);
                            e->cur_launches++;
                        }
                    }
                }
                hy::launch_hy41_engram_gate_add_4stream(
                    d_eng_val, d_eng_keys, d_H,
                    ES.d_pre_gamma, ES.d_norm_key, ES.d_norm_query, ES.d_hc_scales,
                    d_eng_mask, d_H, M, D, e->stream);
                e->cur_launches++;

                e->prof_mark(be_engine::PB_NORM_HC);
                hy::launch_hy41_ihc_pre_norm(
                    d_H, L.d_hc_attn_fn, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm,
                    d_xnorm, cur_post, M, D, e->stream, rms_eps, hy::kHcEps);
                e->cur_launches++;
            } else {
                e->prof_mark(be_engine::PB_NORM_HC);
                if (has_pending_post) {
                    hy::launch_hy41_ihc_super_fused(
                        d_H, d_branch, cur_post,
                        L.d_hc_attn_fn, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm,
                        d_H, d_xnorm, next_post, M, D, e->stream, rms_eps, hy::kHcEps);
                    std::swap(cur_post, next_post);
                    has_pending_post = false;
                } else {
                    hy::launch_hy41_ihc_pre_norm(
                        d_H, L.d_hc_attn_fn, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm,
                        d_xnorm, cur_post, M, D, e->stream, rms_eps, hy::kHcEps);
                }
                e->cur_launches++;
            }

            /* ---- 2B. Absorbed Gated Sandwich MLA (SWA-512 or DSA) ---- */
            e->prof_mark(be_engine::PB_QKV);
            const float* inv_freq  = L.is_dsa ? d_inv_freq_dsa : d_inv_freq_swa;
            const bool need_sparse = L.is_dsa && L.has_indexer && ((eff_pos + M - 1u) >= hy::kIdxTopK);
            const bool do_ix_tok   = L.is_dsa && L.has_indexer && (eff_pos + M <= max_seq);
            float* const ktok_dst  = do_ix_tok ? (L.d_k_tok_cache + static_cast<size_t>(eff_pos) * hy::kIdxHeadDim) : nullptr;
            bool ix_tok_fused      = false;

            auto aff_ok_468 = [](const BeMatrix& m) {
                return dp4a_affine_ok(m) && (m.gs == 64u || m.gs == 128u) &&
                       (m.bits == 4u || m.bits == 6u || m.bits == 8u) && !m.d_bias;
            };
            const bool qkva_fused = (M <= 16u) && e->d_xq8 && (D <= e->xq8_max_k) &&
                aff_ok_468(L.q_a_proj) && aff_ok_468(L.kv_a_proj) && aff_ok_468(L.linear_gate) &&
                L.kv_a_proj.gs == L.q_a_proj.gs && L.linear_gate.gs == L.q_a_proj.gs;

            if (qkva_fused) {
                ix_tok_fused = do_ix_tok && aff_ok_468(L.ix_tok_k_proj) && (L.ix_tok_k_proj.gs == L.q_a_proj.gs);
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_xnorm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, D,
                    1e-6f, 0u, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                    reinterpret_cast<const uint32_t*>(L.q_a_proj.d_w),    reinterpret_cast<const __nv_bfloat16*>(L.q_a_proj.d_s),    reinterpret_cast<const __nv_bfloat16*>(L.q_a_proj.d_b),    d_q_a,       L.q_a_proj.N,    L.q_a_proj.bits,    L.q_a_proj.wpr,
                    reinterpret_cast<const uint32_t*>(L.kv_a_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.kv_a_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.kv_a_proj.d_b),   d_kv_a,      L.kv_a_proj.N,   L.kv_a_proj.bits,   L.kv_a_proj.wpr,
                    reinterpret_cast<const uint32_t*>(L.linear_gate.d_w), reinterpret_cast<const __nv_bfloat16*>(L.linear_gate.d_s), reinterpret_cast<const __nv_bfloat16*>(L.linear_gate.d_b), d_attn_gate, L.linear_gate.N, L.linear_gate.bits, L.linear_gate.wpr,
                    ix_tok_fused ? reinterpret_cast<const uint32_t*>(L.ix_tok_k_proj.d_w) : nullptr,
                    ix_tok_fused ? reinterpret_cast<const __nv_bfloat16*>(L.ix_tok_k_proj.d_s) : nullptr,
                    ix_tok_fused ? reinterpret_cast<const __nv_bfloat16*>(L.ix_tok_k_proj.d_b) : nullptr,
                    ix_tok_fused ? ktok_dst : nullptr,
                    ix_tok_fused ? L.ix_tok_k_proj.N : 0u,
                    ix_tok_fused ? L.ix_tok_k_proj.bits : 8u,
                    ix_tok_fused ? L.ix_tok_k_proj.wpr : 0u,
                    e->d_xq8, e->d_xsc, e->d_xsum, M, D, L.q_a_proj.gs, e->stream, true);
                e->cur_launches += 2u;
            } else {
                run_linear(e, L.q_a_proj, d_xnorm, d_q_a, M, true);
                run_linear(e, L.kv_a_proj, d_xnorm, d_kv_a, M, true);
                run_linear(e, L.linear_gate, d_xnorm, d_attn_gate, M, true);
            }

            if (!need_sparse && M <= 16u && e->d_xq8 && (hy::kQLoraRank <= e->xq8_max_k) &&
                dp4a_affine_ok(L.q_b_proj) && !L.q_b_proj.d_bias) {
                bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                    d_q_a, L.d_q_a_norm, e->d_xq8, e->d_xsc, e->d_xsum,
                    M, hy::kQLoraRank, rms_eps, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                    reinterpret_cast<const uint32_t*>(L.q_b_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(L.q_b_proj.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(L.q_b_proj.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum, d_q_b,
                    M, L.q_b_proj.N, L.q_b_proj.K, L.q_b_proj.bits, L.q_b_proj.gs, L.q_b_proj.wpr,
                    e->stream, true);
                e->cur_launches += 2u;
            } else {
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_q_a, L.d_q_a_norm, d_q_a, M, hy::kQLoraRank, rms_eps, 0u);
                e->cur_launches++;
                run_linear(e, L.q_b_proj, d_q_a, d_q_b, M, true);
            }

            if (L.d_w_uk_fp8 != nullptr) {
                hy::launch_hy41_mla_q_absorb_fp8(
                    d_q_b, L.d_w_uk_fp8, L.d_w_uk_sc, inv_freq, d_q_abs, d_q_pe,
                    M, L.h_loc, hy::kQkHeadDim, eff_pos, nullptr, L.rope_theta, 1u, e->stream);
            } else {
                hy::launch_hy41_mla_q_absorb(
                    d_q_b, L.d_w_uk_bf16, inv_freq, d_q_abs, d_q_pe,
                    M, L.h_loc, hy::kQkHeadDim, eff_pos, nullptr, L.rope_theta, 1u, e->stream);
            }
            e->cur_launches++;

            e->prof_mark(be_engine::PB_ATTN_KV);
            if (!L.is_dsa) {
                /* SWA-512 with compact ring latent cache & causal sub-chunking when M > (ring_cap - 512) */
                const uint32_t step = (L.kv_ring_cap > hy::kSlidingWindow)
                                          ? (L.kv_ring_cap - hy::kSlidingWindow)
                                          : M;
                for (uint32_t m0 = 0u; m0 < M; m0 += step) {
                    const uint32_t mc = std::min<uint32_t>(step, M - m0);
                    const uint32_t cur_p = eff_pos + m0;
                    const uint32_t kb = (cur_p + 1u > hy::kSlidingWindow) ? (cur_p + 1u - hy::kSlidingWindow) : 0u;
                    const uint32_t kv_n = (mc > 16u && cur_p + mc > kb) ? (cur_p + mc - kb) : 0u;
                    if (kv_n > 0u) ensure_mla_fp8_scratch(kv_n);
                    hy::launch_hy41_kv_norm_rope_cache(
                        d_kv_a + static_cast<size_t>(m0) * hy::kKvADim,
                        L.d_kv_a_norm, d_inv_freq_swa,
                        L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                        nullptr, nullptr, mc, hy::kKvADim, cur_p, nullptr,
                        max_seq, L.kv_ring_cap, 0u, kv_mode, hy::kRopeThetaSwa, e->stream, rms_eps);
                    hy::launch_hy41_mla_sdpa_sink(
                        d_q_abs + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank,
                        d_q_pe  + static_cast<size_t>(m0) * L.h_loc * hy::kQkRopeDim,
                        L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                        L.d_sinks, nullptr,
                        d_out_lat + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank,
                        mc, L.h_loc, cur_p, nullptr,
                        max_seq, L.kv_ring_cap, 0u, hy::kSlidingWindow, 0u, 0u,
                        kv_mode, e->stream, hy::kMlaScale, d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                        (kv_n > 0u) ? d_mla_fp8_kv : nullptr, (kv_n > 0u) ? d_mla_fp8_sc : nullptr);
                    e->cur_launches += (mc <= 16u && d_mla_split) ? 3u : ((kv_n > 0u && d_mla_fp8_kv) ? 3u : 2u);
                }
            } else {
                /* DSA Layer: write linear latent cache, pool 4-token groups, run dense (<2048) / sparse (>=2048) */
                hy::launch_hy41_kv_norm_rope_cache(
                    d_kv_a, L.d_kv_a_norm, d_inv_freq_dsa,
                    L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                    nullptr, nullptr, M, hy::kKvADim, eff_pos, nullptr,
                    max_seq, 0u, 0u, kv_mode, hy::kRopeThetaDsa, e->stream, rms_eps);
                e->cur_launches++;

                if (do_ix_tok) {
                    /* Compute & cache `token_key` [M, 128] -> pool all completed 4-token groups */
                    if (!ix_tok_fused) {
                        run_linear(e, L.ix_tok_k_proj, d_xnorm, ktok_dst, M, true);
                    }
                    k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                        ktok_dst, L.d_ix_tok_k_norm, ktok_dst, M, hy::kIdxHeadDim, rms_eps, 0u);
                    e->cur_launches++;

                    const uint32_t g_first = eff_pos >> 2u;
                    const uint32_t g_end   = (eff_pos + M) >> 2u;
                    if (g_end > g_first) {
                        hy::launch_hy41_dsa_pool_group4(
                            L.d_k_tok_cache + static_cast<size_t>(g_first) * 4ULL * hy::kIdxHeadDim,
                            L.d_ix_w_kv, L.d_ix_w_kg, L.d_ix_intra_ape, L.d_ix_key_norm, d_inv_freq_dsa,
                            L.d_k_grp_cache, g_end - g_first, g_first, g_first * 4u,
                            e->stream, hy::kRopeThetaDsa, rms_eps);
                        e->cur_launches++;
                    }
                }

                if (!need_sparse) {
                    if (M > 16u) ensure_mla_fp8_scratch(eff_pos + M);
                    hy::launch_hy41_mla_sdpa_sink(
                        d_q_abs, d_q_pe,
                        L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                        L.d_sinks, nullptr, d_out_lat, M, L.h_loc, eff_pos, nullptr,
                        max_seq, 0u, 0u, 0u, 0u, 0u, kv_mode, e->stream, hy::kMlaScale,
                        d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                        (M > 16u) ? d_mla_fp8_kv : nullptr, (M > 16u) ? d_mla_fp8_sc : nullptr);
                    e->cur_launches += (M <= 16u && d_mla_split) ? 2u : ((M > 16u && d_mla_fp8_kv) ? 2u : 1u);
                } else {
                    const uint32_t m_dense  = (eff_pos < hy::kIdxTopK) ? (hy::kIdxTopK - eff_pos) : 0u;
                    const uint32_t m_sparse = M - m_dense;
                    const uint32_t s_pos    = eff_pos + m_dense;
                    if (m_dense > 0u) {
                        if (m_dense > 16u) ensure_mla_fp8_scratch(eff_pos + m_dense);
                        hy::launch_hy41_mla_sdpa_sink(
                            d_q_abs, d_q_pe,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, nullptr, d_out_lat, m_dense, L.h_loc, eff_pos, nullptr,
                            max_seq, 0u, 0u, 0u, 0u, 0u, kv_mode, e->stream, hy::kMlaScale,
                            d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                            (m_dense > 16u) ? d_mla_fp8_kv : nullptr, (m_dense > 16u) ? d_mla_fp8_sc : nullptr);
                        e->cur_launches += (m_dense <= 16u && d_mla_split) ? 2u : ((m_dense > 16u && d_mla_fp8_kv) ? 2u : 1u);
                    }
                    const uint32_t g_total = (eff_pos + M) >> 2u;
                    ensure_dsa_scratch(m_sparse, g_total);
                    if (m_sparse > 16u) ensure_mla_fp8_scratch(std::min<uint32_t>(eff_pos + M, max_seq));
                    run_linear(e, L.ix_q_proj, d_q_a + static_cast<size_t>(m_dense) * hy::kQLoraRank, d_q_ix, m_sparse, true);
                    hy::launch_hy41_rope_interleaved_tail64(
                        d_q_ix, d_inv_freq_dsa, m_sparse, hy::kIdxHeads, hy::kIdxHeadDim,
                        s_pos, nullptr, hy::kRopeThetaDsa, e->stream);
                    run_linear(e, L.ix_w_proj, d_xnorm + static_cast<size_t>(m_dense) * D, d_w_ix, m_sparse, true);
                    hy::launch_hy41_dsa_score_topk512(
                        d_q_ix, d_w_ix, L.d_k_grp_cache,
                        nullptr, d_topk_toks, (g_total > hy::kIdxHistTopK) ? d_dsa_scores : nullptr,
                        m_sparse, s_pos, nullptr, g_total, dsa_score_stride, e->stream);
                    hy::launch_hy41_mla_sdpa_sink(
                        d_q_abs + static_cast<size_t>(m_dense) * L.h_loc * hy::kKvLoraRank,
                        d_q_pe  + static_cast<size_t>(m_dense) * L.h_loc * hy::kQkRopeDim,
                        L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                        L.d_sinks, d_topk_toks,
                        d_out_lat + static_cast<size_t>(m_dense) * L.h_loc * hy::kKvLoraRank,
                        m_sparse, L.h_loc, s_pos, nullptr,
                        max_seq, 0u, 0u, 0u, hy::kIdxTopK, hy::kIdxTopK, kv_mode, e->stream, hy::kMlaScale,
                        d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                        (m_sparse > 16u) ? d_mla_fp8_kv : nullptr, (m_sparse > 16u) ? d_mla_fp8_sc : nullptr);
                    e->cur_launches += (m_sparse <= 16u && d_mla_split) ? 5u : ((m_sparse > 16u && d_mla_fp8_kv) ? 5u : 4u);

                    /* Save sparse topk_tokens for DFly2.1 target DSA layers `{25,29,33,37,41}` */
                    if (dfly.loaded && L.dfly_target_slot >= 0) {
                        const int slot = L.dfly_target_slot;
                        if (m_sparse <= 16u) {
                            cudaMemcpyAsync(dfly.d_last_topk[slot], d_topk_toks,
                                            static_cast<size_t>(m_sparse) * hy::kIdxTopK * sizeof(int32_t),
                                            cudaMemcpyDeviceToDevice, e->stream);
                            dfly.last_topk_start_pos[slot] = s_pos;
                            dfly.last_topk_rows[slot]      = m_sparse;
                        } else {
                            cudaMemcpyAsync(dfly.d_last_topk[slot],
                                            d_topk_toks + static_cast<size_t>(m_sparse - 1u) * hy::kIdxTopK,
                                            hy::kIdxTopK * sizeof(int32_t),
                                            cudaMemcpyDeviceToDevice, e->stream);
                            dfly.last_topk_start_pos[slot] = s_pos + m_sparse - 1u;
                            dfly.last_topk_rows[slot]      = 1u;
                        }
                    }
                }
            }

            /* V-Unembed + Sigmoid Gate -> `o_proj` -> TP AllReduce -> `post_proj_norm` */
            if (L.d_w_uv_fp8 != nullptr) {
                hy::launch_hy41_mla_v_unembed_gate_fp8(
                    d_out_lat, L.d_w_uv_fp8, L.d_w_uv_sc, d_attn_gate, d_attn_out,
                    M, L.h_loc, L.h_loc * hy::kVHeadDim, e->stream);
            } else {
                hy::launch_hy41_mla_v_unembed_gate(
                    d_out_lat, L.d_w_uv_bf16, d_attn_gate, d_attn_out,
                    M, L.h_loc, L.h_loc * hy::kVHeadDim, e->stream);
            }
            e->cur_launches++;
            run_linear(e, L.o_proj, d_attn_out, d_branch, M, true);
            if (!frontier_allreduce_f32(e, d_branch, static_cast<size_t>(M) * D, "hy41_o_ar")) return false;
            if (L.d_post_proj_norm) {
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_branch, L.d_post_proj_norm, d_branch, M, D, rms_eps, 0u);
                e->cur_launches++;
            }

            /* ---- 2C. Super-iHC Fused Transition (Attn Post-Expand + MLP Pre-Norm) ---- */
            e->prof_mark(be_engine::PB_NORM_HC);
            hy::launch_hy41_ihc_super_fused(
                d_H, d_branch, cur_post,
                L.d_hc_mlp_fn, L.d_hc_mlp_base, L.d_hc_mlp_scale, L.d_post_attn_norm,
                d_H, d_xnorm, next_post, M, D, e->stream, rms_eps, hy::kHcEps);
            std::swap(cur_post, next_post);
            e->cur_launches++;

            /* ---- 2D. MLP (L0 Dense 13824 or L1..41 512E Top-16 LatentMoE) ---- */
            e->prof_mark(be_engine::PB_MOE_MLP);
            auto gu_dp4a_ok = [](const BeMatrix& g, const BeMatrix& u) {
                if (!dp4a_affine_ok(g) || !dp4a_affine_ok(u) || g.d_bias || u.d_bias) return false;
                if (g.gs != u.gs || (g.gs != 64u && g.gs != 128u)) return false;
                return (g.bits == u.bits && (g.bits == 2u || g.bits == 4u || g.bits == 6u || g.bits == 8u)) ||
                       (g.bits == 3u && u.bits == 2u);
            };
            if (!L.is_moe) {
                if (M <= 16u && e->d_xq8 && e->d_act_q8 && (D <= e->xq8_max_k) &&
                    (L.dense_inter_loc <= e->act_q8_max_k) && gu_dp4a_ok(L.gate_proj, L.up_proj)) {
                    const bool dn_dp4a = dp4a_affine_ok(L.down_proj) && !L.down_proj.d_bias;
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_xnorm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, D,
                        1e-6f, 0u, 0u, 0u, e->stream, true);
                    bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                        reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_b),
                        reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_b),
                        e->d_xq8, e->d_xsc, e->d_xsum,
                        dn_dp4a ? nullptr : d_l0_act,
                        dn_dp4a ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                        M, L.dense_inter_loc, D, L.gate_proj.bits, L.up_proj.bits, L.gate_proj.gs,
                        L.gate_proj.wpr, L.up_proj.wpr, 0u, 0.0f, e->stream, true);
                    e->cur_launches += 2u;
                    if (dn_dp4a) {
                        bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                            reinterpret_cast<const uint32_t*>(L.down_proj.d_w),
                            reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_s),
                            reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_b),
                            e->d_act_q8, e->d_act_sc, e->d_act_sum, d_branch,
                            M, L.down_proj.N, L.down_proj.K, L.down_proj.bits, L.down_proj.gs, L.down_proj.wpr,
                            e->stream, true);
                        e->cur_launches++;
                    } else {
                        run_linear(e, L.down_proj, d_l0_act, d_branch, M, true);
                    }
                } else {
                    run_linear(e, L.gate_proj, d_xnorm, d_l0_gate, M, true);
                    run_linear(e, L.up_proj,   d_xnorm, d_l0_up,   M, true);
                    hy::k_hy41_clamped_swiglu<<<dim3((L.dense_inter_loc + 255u) / 256u, M), 256, 0, e->stream>>>(
                        d_l0_gate, d_l0_up, d_l0_act, M, L.dense_inter_loc, 0.0f);
                    e->cur_launches++;
                    run_linear(e, L.down_proj, d_l0_act, d_branch, M, true);
                }
                if (!frontier_allreduce_f32(e, d_branch, static_cast<size_t>(M) * D, "hy41_l0_down_ar")) return false;
            } else {
                /* Shared-Q8 fusion: quantize d_xnorm ONCE for lat_down_proj + shared_experts BEFORE run_moe3d_forward! */
                const bool has_sh = (L.sh_inter_loc > 0u && L.sh_gate.kind != MAT_NONE);
                bool sh_done = false;
                if (M <= 16u && e->d_xq8 && (D <= e->xq8_max_k) &&
                    dp4a_affine_ok(L.lat_down_proj) && !L.lat_down_proj.d_bias) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_xnorm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, D,
                        1e-6f, 0u, 0u, 0u, e->stream, true);
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.lat_down_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(L.lat_down_proj.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(L.lat_down_proj.d_b),
                        e->d_xq8, e->d_xsc, e->d_xsum, d_lat_in,
                        M, L.lat_down_proj.N, L.lat_down_proj.K, L.lat_down_proj.bits, L.lat_down_proj.gs, L.lat_down_proj.wpr,
                        e->stream, true);
                    e->cur_launches += 2u;

                    if (has_sh && e->d_act_q8 && (L.sh_inter_loc <= e->act_q8_max_k) && gu_dp4a_ok(L.sh_gate, L.sh_up)) {
                        const bool sh_dn_dp4a = dp4a_affine_ok(L.sh_down) && !L.sh_down.d_bias;
                        bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                            reinterpret_cast<const uint32_t*>(L.sh_gate.d_w), reinterpret_cast<const __nv_bfloat16*>(L.sh_gate.d_s), reinterpret_cast<const __nv_bfloat16*>(L.sh_gate.d_b),
                            reinterpret_cast<const uint32_t*>(L.sh_up.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.sh_up.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.sh_up.d_b),
                            e->d_xq8, e->d_xsc, e->d_xsum,
                            sh_dn_dp4a ? nullptr : d_sh_act,
                            sh_dn_dp4a ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                            M, L.sh_inter_loc, D, L.sh_gate.bits, L.sh_up.bits, L.sh_gate.gs,
                            L.sh_gate.wpr, L.sh_up.wpr, 0u, 0.0f, e->stream, true);
                        e->cur_launches++;
                        if (sh_dn_dp4a) {
                            bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                                reinterpret_cast<const uint32_t*>(L.sh_down.d_w),
                                reinterpret_cast<const __nv_bfloat16*>(L.sh_down.d_s),
                                reinterpret_cast<const __nv_bfloat16*>(L.sh_down.d_b),
                                e->d_act_q8, e->d_act_sc, e->d_act_sum, d_sh_out,
                                M, L.sh_down.N, L.sh_down.K, L.sh_down.bits, L.sh_down.gs, L.sh_down.wpr,
                                e->stream, true);
                            e->cur_launches++;
                        } else {
                            run_linear(e, L.sh_down, d_sh_act, d_sh_out, M, true);
                        }
                        sh_done = true;
                    }
                } else {
                    run_linear(e, L.lat_down_proj, d_xnorm, d_lat_in, M, true);
                }

                run_moe3d_forward(
                    e, L.moe_router, L.d_router_bias,
                    L.moe_gate, L.moe_up, L.moe_down,
                    d_lat_in, d_xnorm, d_lat_out,
                    moe_sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                    M, num_experts, top_k,
                    bloodengine::spark::moe3d::ROUTE_SIGMOID_BIAS_TOPK, 0u, 0u, routed_scale,
                    bloodengine::spark::moe3d::ACT_PRESILU_CLAMP10, clamp_limit,
                    0u, num_experts);

                /* Linearity fusion: sum_r (z_r @ W_lat_up^T + sh_r) -> ONE SINGLE AllReduce of [M, 3072]! */
                run_linear(e, L.lat_up_proj, d_lat_out, d_branch, M, /*add_bias=*/(tp_rank == 0u));

                if (has_sh) {
                    if (!sh_done) {
                        run_linear(e, L.sh_gate, d_xnorm, d_sh_gate, M, true);
                        run_linear(e, L.sh_up,   d_xnorm, d_sh_up,   M, true);
                        hy::k_hy41_clamped_swiglu<<<dim3((L.sh_inter_loc + 255u) / 256u, M), 256, 0, e->stream>>>(
                            d_sh_gate, d_sh_up, d_sh_act, M, L.sh_inter_loc, 0.0f);
                        e->cur_launches++;
                        run_linear(e, L.sh_down, d_sh_act, d_sh_out, M, true);
                    }
                    const size_t tot_md = static_cast<size_t>(M) * D;
                    k_eng_add_f32<<<static_cast<unsigned>((tot_md + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_branch, d_sh_out, tot_md);
                    e->cur_launches++;
                }

                if (!frontier_allreduce_f32(e, d_branch, static_cast<size_t>(M) * D, "hy41_moe_ar")) return false;
            }
            if (L.d_post_mlp_norm) {
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_branch, L.d_post_mlp_norm, d_branch, M, D, rms_eps, 0u);
                e->cur_launches++;
            }
            has_pending_post = true;
        }

        /* 3. Fused final post_expand + `hc_head` 4-gate collapse + `model.norm.weight` -> `e->d_x [M, D]` */
        e->prof_mark(be_engine::PB_NORM_HC);
        hy::k_hy41_ihc_super_fused_head<<<M, 256, 0, e->stream>>>(
            d_H, d_branch, cur_post,
            d_hc_head_fn, d_hc_head_base, d_hc_head_scale, e->d_final_norm,
            d_H, e->d_x, M, D, rms_eps, hy::kHcEps);
        e->cur_launches++;

        /* Save post-`model.norm.weight` hidden state(s) for DFly2.1 `fuse012` (rollback-safe for M <= 16!) */
        if (M <= 16u) {
            cudaMemcpyAsync(d_verify_h_post_norm, e->d_x,
                            static_cast<size_t>(M) * D * sizeof(float),
                            cudaMemcpyDeviceToDevice, e->stream);
            last_fwd_start_pos = eff_pos;
            last_fwd_M         = M;
        } else {
            last_fwd_M = 0u;
        }
        cudaMemcpyAsync(d_last_h_post_norm, e->d_x + static_cast<size_t>(M - 1u) * D,
                        static_cast<size_t>(D) * sizeof(float),
                        cudaMemcpyDeviceToDevice, e->stream);
        last_h_pos = eff_pos + M - 1u;

        /* 4. Optional LM Head + Argmax on last token */
        if (compute_logits) {
            e->prof_mark(be_engine::PB_LM_HEAD);
            run_lm_head_argmax(e, e->d_x + static_cast<size_t>(M - 1u) * D, 1u);
        }
        e->prof_mark(be_engine::PB_NONE);
        return true;
    }

    /* ============================================================================
     * 3. Public `reset_state`, `free_gpu`, `has_native_spec`, & `dfly_propose`
     * ============================================================================ */
    void reset_state(be_engine* e) {
        namespace hy = bloodengine::spark::hy41;
        eng_tok_history.clear();
        last_fwd_start_pos = 0u;
        last_fwd_M         = 0u;
        last_h_pos         = UINT32_MAX;
        dfly.sam_min_match = 10u;
        dfly.prev_prop_pos = UINT32_MAX;
        dfly.prev_prop_sam = false;
        for (uint32_t s = 0u; s < 5u; ++s) {
            dfly.last_topk_start_pos[s] = 0u;
            dfly.last_topk_rows[s]      = 0u;
        }
        if (!e) return;
        for (auto& L : layers) {
            if (L.d_ckv_cache) {
                const size_t elem_b = (kv_mode == hy::kKvModeFp8G32) ? 1ULL : sizeof(__nv_bfloat16);
                cudaMemsetAsync(L.d_ckv_cache, 0, static_cast<size_t>(L.kv_row_cap) * hy::kKvLoraRank * elem_b, e->stream);
            }
            if (L.d_kpe_cache) {
                const size_t elem_b = (kv_mode == hy::kKvModeFp8G32) ? 1ULL : sizeof(__nv_bfloat16);
                cudaMemsetAsync(L.d_kpe_cache, 0, static_cast<size_t>(L.kv_row_cap) * hy::kQkRopeDim * elem_b, e->stream);
            }
            if (L.d_ckv_scale) cudaMemsetAsync(L.d_ckv_scale, 0, static_cast<size_t>(L.kv_row_cap) * 16ULL * sizeof(float), e->stream);
            if (L.d_kpe_scale) cudaMemsetAsync(L.d_kpe_scale, 0, static_cast<size_t>(L.kv_row_cap) * 2ULL * sizeof(float), e->stream);
            if (L.d_k_tok_cache) cudaMemsetAsync(L.d_k_tok_cache, 0, static_cast<size_t>(max_seq) * hy::kIdxHeadDim * sizeof(float), e->stream);
            if (L.d_k_grp_cache) cudaMemsetAsync(L.d_k_grp_cache, 0, static_cast<size_t>(L.max_groups) * hy::kIdxHeadDim * sizeof(float), e->stream);
        }
        cudaStreamSynchronize(e->stream);
    }

    bool has_native_spec() const { return dfly.loaded; }

    bool dfly_propose(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        uint32_t K,
        std::vector<int32_t>& out_draft)
    {
        namespace hy = bloodengine::spark::hy41;
        out_draft.clear();
        if (!e || !dfly.loaded || K == 0u || pos == 0u || last_h_pos == UINT32_MAX) return false;
        if (pos + 1u >= max_seq) return false;

        const uint32_t eff_K = std::min<uint32_t>(std::min<uint32_t>(K, hy::kDflyMaxDraft), max_seq - pos - 1u);
        if (eff_K == 0u) return false;

        /* 0. Closed-loop adaptive SAM (Suffix Automaton / Exact Longest-Suffix Match) fast-path!
         * Zero GPU kernels (<10 us CPU scan), 100% TP-deterministic over `eng_tok_history[0..pos-1]`! */
        if (dfly.prev_prop_pos != UINT32_MAX && pos > dfly.prev_prop_pos) {
            const uint32_t last_acc = (pos - dfly.prev_prop_pos) - 1u;
            if (dfly.prev_prop_sam) {
                if (last_acc < 4u) dfly.sam_min_match = std::min<uint32_t>(14u, dfly.sam_min_match + 2u);
                else if (last_acc >= 6u) dfly.sam_min_match = 10u;
            }
        }
        if (dfly.enable_sam && pos >= dfly.sam_min_match + 6u && eng_tok_history.size() >= pos) {
            const uint32_t min_m = dfly.sam_min_match;
            const uint32_t scan_lo = (pos > 16384u) ? (pos - 16384u) : min_m;
            uint32_t best_len = 0u;
            uint32_t best_end = 0u;
            /* Reverse scan: prefers the MOST RECENT longest suffix ending with `anchor_tok` */
            for (uint32_t i = pos - 2u; i >= scan_lo; --i) {
                if (eng_tok_history[i] != anchor_tok) {
                    if (i == scan_lo) break;
                    continue;
                }
                uint32_t mlen = 1u;
                while (mlen < 32u && mlen <= i &&
                       eng_tok_history[i - mlen] == eng_tok_history[pos - mlen]) {
                    ++mlen;
                }
                if (mlen >= min_m && mlen > best_len) {
                    best_len = mlen;
                    best_end = i;
                    if (best_len >= 16u) break;
                }
                if (i == scan_lo) break;
            }
            if (best_len >= min_m && best_end + 5u < pos) {
                const uint32_t avail = pos - (best_end + 1u);
                const uint32_t take  = std::min<uint32_t>(eff_K, avail);
                out_draft.resize(take);
                for (uint32_t j = 0u; j < take; ++j) {
                    out_draft[j] = eng_tok_history[best_end + 1u + j];
                }
                dfly.prev_prop_pos = pos;
                dfly.prev_prop_sam = true;
                return true;
            }
        }
        dfly.prev_prop_pos = pos;
        dfly.prev_prop_sam = false;

        /* CRITICAL (`dfly_sample_from_anchor = true`): W == eff_K (<= 7), NOT eff_K + 1!
         * Slot 0 is `anchor_tok` (at `pos`) and predicts `draft[0]` (`pos+1`);
         * Slots 1..W-1 are `MASK` (at `pos+1..pos+W-1`) and predict `draft[1..W-1]`! */
        const uint32_t W = eff_K;
        const uint32_t D = hidden_size;

        /* 1. Upload [anchor_tok, MASK, ..., MASK] (length W) & embed */
        int32_t h_blk[hy::kDflyBlockSize];
        h_blk[0] = anchor_tok;
        for (uint32_t i = 1u; i < W; ++i) h_blk[i] = dfly.mask_token_id;
        cudaMemcpyAsync(dfly.d_ids, h_blk, static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        embed_lookup(e, dfly.d_ids, dfly.d_h, W);

        /* 2. Select exact target post-norm hidden state for `pos - 1` (handles partial verify acceptance!) */
        const float* h_target = d_last_h_post_norm;
        if (last_fwd_M > 0u && last_fwd_M <= 16u &&
            (pos - 1u) >= last_fwd_start_pos && (pos - 1u) < (last_fwd_start_pos + last_fwd_M)) {
            h_target = d_verify_h_post_norm + static_cast<size_t>((pos - 1u) - last_fwd_start_pos) * D;
        }

        /* 3. `mtp_fusion` (`fuse012` or `fuse0`) */
        if (dfly.has_fusion) {
            const uint32_t fuse_rows = dfly.fuse012 ? std::min<uint32_t>(3u, W) : 1u;
            hy::launch_hy41_dfly_fuse_eh(
                dfly.d_h, dfly.d_enorm, h_target, dfly.d_hnorm, dfly.d_cat,
                fuse_rows, D, e->stream, rms_eps, true);
            run_linear(e, dfly.eh_proj, dfly.d_cat, dfly.d_eh, fuse_rows, true);
            hy::launch_hy41_dfly_add_gates(
                dfly.d_h, dfly.d_eh, dfly.d_gate0, dfly.d_gate1, dfly.d_gate2,
                W, D, dfly.fuse012, e->stream);
            e->cur_launches += 2u;
        }

        auto aff_ok_468 = [](const BeMatrix& m) {
            return dp4a_affine_ok(m) && (m.gs == 64u || m.gs == 128u) &&
                   (m.bits == 4u || m.bits == 6u || m.bits == 8u) && !m.d_bias;
        };
        auto gu_dp4a_ok = [](const BeMatrix& g, const BeMatrix& u) {
            if (!dp4a_affine_ok(g) || !dp4a_affine_ok(u) || g.d_bias || u.d_bias) return false;
            if (g.gs != u.gs || (g.gs != 64u && g.gs != 128u)) return false;
            return (g.bits == u.bits && (g.bits == 2u || g.bits == 4u || g.bits == 6u || g.bits == 8u)) ||
                   (g.bits == 3u && u.bits == 2u);
        };

        /* 4. 5 Inline Zero-KV MLA + Dense MLP Layers sharing target DSA KV/topk `{25,29,33,37,41}` */
        const uint32_t ctx_len = std::min<uint32_t>(pos, max_seq);
        for (uint32_t dl = 0u; dl < dfly.num_layers; ++dl) {
            const DflyLayer& DL = dfly.layers[dl];
            const uint32_t   tl = dfly.target_layers[dl];
            if (tl >= num_layers) return false;
            const Layer& TL = layers[tl];

            const bool has_lg = (DL.linear_gate.kind != MAT_NONE);
            const bool dfly_qkva_fused = e->d_xq8 && (D <= e->xq8_max_k) &&
                aff_ok_468(DL.q_a_proj) && aff_ok_468(DL.kv_a_proj) &&
                (DL.kv_a_proj.gs == DL.q_a_proj.gs) &&
                (!has_lg || (aff_ok_468(DL.linear_gate) && DL.linear_gate.gs == DL.q_a_proj.gs));
            const float* gate_ptr = has_lg ? dfly.d_attn_gate : nullptr;

            if (dfly_qkva_fused) {
                bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                    dfly.d_h, DL.d_in_norm, e->d_xq8, e->d_xsc, e->d_xsum,
                    W, D, rms_eps, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                    reinterpret_cast<const uint32_t*>(DL.q_a_proj.d_w),  reinterpret_cast<const __nv_bfloat16*>(DL.q_a_proj.d_s),  reinterpret_cast<const __nv_bfloat16*>(DL.q_a_proj.d_b),  dfly.d_q_a,  DL.q_a_proj.N,  DL.q_a_proj.bits,  DL.q_a_proj.wpr,
                    reinterpret_cast<const uint32_t*>(DL.kv_a_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(DL.kv_a_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(DL.kv_a_proj.d_b), dfly.d_kv_a, DL.kv_a_proj.N, DL.kv_a_proj.bits, DL.kv_a_proj.wpr,
                    has_lg ? reinterpret_cast<const uint32_t*>(DL.linear_gate.d_w) : nullptr,
                    has_lg ? reinterpret_cast<const __nv_bfloat16*>(DL.linear_gate.d_s) : nullptr,
                    has_lg ? reinterpret_cast<const __nv_bfloat16*>(DL.linear_gate.d_b) : nullptr,
                    has_lg ? dfly.d_attn_gate : nullptr,
                    has_lg ? DL.linear_gate.N : 0u,
                    has_lg ? DL.linear_gate.bits : 8u,
                    has_lg ? DL.linear_gate.wpr : 0u,
                    nullptr, nullptr, nullptr, nullptr, 0u, 8u, 0u,
                    e->d_xq8, e->d_xsc, e->d_xsum, W, D, DL.q_a_proj.gs, e->stream, true);
                e->cur_launches += 2u;
            } else {
                k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h, DL.d_in_norm, dfly.d_xnorm, W, D, rms_eps, 0u);
                e->cur_launches++;
                run_linear(e, DL.q_a_proj, dfly.d_xnorm, dfly.d_q_a, W, true);
                run_linear(e, DL.kv_a_proj, dfly.d_xnorm, dfly.d_kv_a, W, true);
                if (has_lg) run_linear(e, DL.linear_gate, dfly.d_xnorm, dfly.d_attn_gate, W, true);
            }

            if (e->d_xq8 && (hy::kQLoraRank <= e->xq8_max_k) && dp4a_affine_ok(DL.q_b_proj) && !DL.q_b_proj.d_bias) {
                bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                    dfly.d_q_a, DL.d_q_a_norm, e->d_xq8, e->d_xsc, e->d_xsum,
                    W, hy::kQLoraRank, rms_eps, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                    reinterpret_cast<const uint32_t*>(DL.q_b_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(DL.q_b_proj.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(DL.q_b_proj.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum, dfly.d_q_b,
                    W, DL.q_b_proj.N, DL.q_b_proj.K, DL.q_b_proj.bits, DL.q_b_proj.gs, DL.q_b_proj.wpr,
                    e->stream, true);
                e->cur_launches += 2u;
            } else {
                k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_q_a, DL.d_q_a_norm, dfly.d_q_a, W, hy::kQLoraRank, rms_eps, 0u);
                e->cur_launches++;
                run_linear(e, DL.q_b_proj, dfly.d_q_a, dfly.d_q_b, W, true);
            }

            if (DL.d_w_uk_fp8 != nullptr) {
                hy::launch_hy41_mla_q_absorb_fp8(
                    dfly.d_q_b, DL.d_w_uk_fp8, DL.d_w_uk_sc, d_inv_freq_dsa, dfly.d_q_abs, dfly.d_q_pe,
                    W, dfly.h_loc, hy::kQkHeadDim, pos, nullptr, hy::kRopeThetaDsa, 1u, e->stream);
            } else {
                hy::launch_hy41_mla_q_absorb(
                    dfly.d_q_b, DL.d_w_uk_bf16, d_inv_freq_dsa, dfly.d_q_abs, dfly.d_q_pe,
                    W, dfly.h_loc, hy::kQkHeadDim, pos, nullptr, hy::kRopeThetaDsa, 1u, e->stream);
            }
            e->cur_launches++;

            hy::launch_hy41_kv_norm_rope_cache(
                dfly.d_kv_a, DL.d_kv_a_norm, d_inv_freq_dsa,
                dfly.d_blk_ckv_scratch, nullptr, dfly.d_blk_kpe_scratch, nullptr,
                dfly.d_blk_ckv_f32, dfly.d_blk_kpe_f32,
                W, hy::kKvADim, pos, nullptr, 8u, 8u, 0u, hy::kKvModeBf16, hy::kRopeThetaDsa, e->stream, rms_eps);
            e->cur_launches++;

            const int32_t* ctx_ids = nullptr;
            uint32_t ctx_k = std::min<uint32_t>(ctx_len, hy::kIdxTopK);
            if (ctx_len > hy::kIdxTopK && dfly.last_topk_rows[dl] > 0u) {
                if ((pos - 1u) >= dfly.last_topk_start_pos[dl] &&
                    (pos - 1u) < (dfly.last_topk_start_pos[dl] + dfly.last_topk_rows[dl])) {
                    ctx_ids = dfly.d_last_topk[dl] +
                              static_cast<size_t>((pos - 1u) - dfly.last_topk_start_pos[dl]) * hy::kIdxTopK;
                } else {
                    ctx_ids = dfly.d_last_topk[dl];
                }
                ctx_k = hy::kIdxTopK;
            }
            const uint32_t tot_kv = ctx_k + W;
            hy::k_hy41_dfly_gather_kv_and_ids<<<tot_kv, 256, 0, e->stream>>>(
                TL.d_ckv_cache, TL.d_ckv_scale, TL.d_kpe_cache, TL.d_kpe_scale,
                ctx_ids, dfly.d_blk_ckv_f32, dfly.d_blk_kpe_f32,
                dfly.d_shared_ckv, dfly.d_shared_ckv_sc, dfly.d_shared_kpe, dfly.d_shared_kpe_sc,
                dfly.d_attn_ids, ctx_len, ctx_k, W, kv_mode);
            hy::launch_hy41_mla_sdpa_sink(
                dfly.d_q_abs, dfly.d_q_pe,
                dfly.d_shared_ckv, dfly.d_shared_ckv_sc, dfly.d_shared_kpe, dfly.d_shared_kpe_sc,
                DL.d_sinks, dfly.d_attn_ids, dfly.d_out_lat,
                W, dfly.h_loc, 0u, nullptr, tot_kv, 0u, 0u, 0u, tot_kv, tot_kv,
                kv_mode, e->stream, hy::kMlaScale, d_mla_split, 16u);
            e->cur_launches += d_mla_split ? 3u : 2u;

            if (DL.d_w_uv_fp8 != nullptr) {
                hy::launch_hy41_mla_v_unembed_gate_fp8(
                    dfly.d_out_lat, DL.d_w_uv_fp8, DL.d_w_uv_sc, gate_ptr, dfly.d_attn_out,
                    W, dfly.h_loc, dfly.h_loc * hy::kVHeadDim, e->stream);
            } else {
                hy::launch_hy41_mla_v_unembed_gate(
                    dfly.d_out_lat, DL.d_w_uv_bf16, gate_ptr, dfly.d_attn_out,
                    W, dfly.h_loc, dfly.h_loc * hy::kVHeadDim, e->stream);
            }
            e->cur_launches++;
            run_linear(e, DL.o_proj, dfly.d_attn_out, dfly.d_branch, W, true);
            if (!frontier_allreduce_f32(e, dfly.d_branch, static_cast<size_t>(W) * D, "hy41_dfly_o_ar")) return false;
            if (DL.d_post_proj_norm) {
                k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_branch, DL.d_post_proj_norm, dfly.d_branch, W, D, rms_eps, 0u);
                e->cur_launches++;
            }
            k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(W) * D + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                dfly.d_h, dfly.d_branch, static_cast<size_t>(W) * D);
            e->cur_launches++;

            /* Dense MLP (Fused RMSNorm+Q8 -> GU+SwiGLU+Q8 -> down_proj when DP4A-eligible!) */
            if (e->d_xq8 && e->d_act_q8 && (D <= e->xq8_max_k) &&
                (DL.inter_loc <= e->act_q8_max_k) && gu_dp4a_ok(DL.gate_proj, DL.up_proj)) {
                const bool dn_dp4a = dp4a_affine_ok(DL.down_proj) && !DL.down_proj.d_bias;
                bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                    dfly.d_h, DL.d_post_attn_norm, e->d_xq8, e->d_xsc, e->d_xsum,
                    W, D, rms_eps, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                    reinterpret_cast<const uint32_t*>(DL.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(DL.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(DL.gate_proj.d_b),
                    reinterpret_cast<const uint32_t*>(DL.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(DL.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(DL.up_proj.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum,
                    dn_dp4a ? nullptr : dfly.d_mlp_act,
                    dn_dp4a ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                    W, DL.inter_loc, D, DL.gate_proj.bits, DL.up_proj.bits, DL.gate_proj.gs,
                    DL.gate_proj.wpr, DL.up_proj.wpr, 0u, 0.0f, e->stream, true);
                e->cur_launches += 2u;
                if (dn_dp4a) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(DL.down_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(DL.down_proj.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(DL.down_proj.d_b),
                        e->d_act_q8, e->d_act_sc, e->d_act_sum, dfly.d_branch,
                        W, DL.down_proj.N, DL.down_proj.K, DL.down_proj.bits, DL.down_proj.gs, DL.down_proj.wpr,
                        e->stream, true);
                    e->cur_launches++;
                } else {
                    run_linear(e, DL.down_proj, dfly.d_mlp_act, dfly.d_branch, W, true);
                }
            } else {
                k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h, DL.d_post_attn_norm, dfly.d_xnorm, W, D, rms_eps, 0u);
                e->cur_launches++;
                run_linear(e, DL.gate_proj, dfly.d_xnorm, dfly.d_mlp_gate, W, true);
                run_linear(e, DL.up_proj,   dfly.d_xnorm, dfly.d_mlp_up,   W, true);
                hy::k_hy41_clamped_swiglu<<<dim3((DL.inter_loc + 255u) / 256u, W), 256, 0, e->stream>>>(
                    dfly.d_mlp_gate, dfly.d_mlp_up, dfly.d_mlp_act, W, DL.inter_loc, 0.0f);
                e->cur_launches++;
                run_linear(e, DL.down_proj, dfly.d_mlp_act, dfly.d_branch, W, true);
            }
            if (!frontier_allreduce_f32(e, dfly.d_branch, static_cast<size_t>(W) * D, "hy41_dfly_down_ar")) return false;
            if (DL.d_post_mlp_norm) {
                k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_branch, DL.d_post_mlp_norm, dfly.d_branch, W, D, rms_eps, 0u);
                e->cur_launches++;
            }
            k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(W) * D + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                dfly.d_h, dfly.d_branch, static_cast<size_t>(W) * D);
            e->cur_launches++;
        }

        /* 5. Final Norm on ALL `W` draft slots `0 .. W-1` (`dfly.d_h`, NOT `dfly.d_h + D`!) -> `dfly.d_h_norm [W, D]` */
        const float* fn_w = dfly.d_final_norm ? dfly.d_final_norm : e->d_final_norm;
        k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(
            dfly.d_h, fn_w, dfly.d_h_norm, W, D, rms_eps, 0u);
        e->cur_launches++;

        /* 6. Fast path (no `logit_correction`): single batched LM head + argmax across all `W` slots */
        if (!dfly.has_lc) {
            run_lm_head_argmax(e, dfly.d_h_norm, W);
            int32_t h_out[hy::kDflyMaxDraft]{};
            float   h_conf[hy::kDflyMaxDraft]{};
            const bool run_conf = dfly.has_conf && (dfly.conf_lc_rank == 0u) && (dfly.conf_thresh > 0.0f);
            if (run_conf) {
                hy::launch_hy41_dfly_confidence_head(
                    dfly.d_h_norm, nullptr, dfly.d_conf_w, dfly.d_conf_b,
                    dfly.d_conf_p, W, D, 0u, e->stream);
                e->cur_launches++;
                cudaMemcpyAsync(h_conf, dfly.d_conf_p, static_cast<size_t>(W) * sizeof(float),
                                cudaMemcpyDeviceToHost, e->stream);
            }
            cudaMemcpyAsync(h_out, e->d_argmax, static_cast<size_t>(W) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            uint32_t take_k = W;
            if (run_conf) {
                float cum_prob = 1.0f;
                for (uint32_t s = 0u; s < W; ++s) {
                    const float p_step = h_conf[s];
                    cum_prob *= p_step;
                    if (s > 0u && (p_step < dfly.conf_thresh || (dfly.cum_stop > 0.0f && cum_prob < dfly.cum_stop))) {
                        take_k = s;
                        break;
                    }
                }
                if (e->roce && tp_ws > 1u) {
                    uint32_t msg[16]{};
                    msg[0] = take_k;
                    if (!check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, msg), "hy41_dfly_conf_sync")) return false;
                    take_k = std::min<uint32_t>(msg[0], W);
                }
            }
            out_draft.assign(h_out, h_out + take_k);
            return !out_draft.empty();
        }

        /* 7. Sequential AR `logit_correction` + optional `confidence_head` over `W` draft slots */
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        const uint32_t v_loc = head.N;
        if (dfly.d_lm_fp8 != nullptr && dfly.lm_fp8_n == v_loc && W <= 8u) {
            hy::launch_hy41_gemv_fp8_g32_m8(
                dfly.d_h_norm, dfly.d_lm_fp8, dfly.d_lm_sc, e->d_logits, W, v_loc, D, e->stream);
            e->cur_launches++;
        } else {
            run_linear(e, head, dfly.d_h_norm, e->d_logits, W, false);
        }

        /* Fast Split H/E + Exact Cauchy-Schwarz Row-L2 Pruned Logit Correction (FP8-g32 or BF16, 1 sync total!) */
        const bool use_fp8_lc = (dfly.d_lc_gate_fp8 != nullptr && dfly.d_lc_up_fp8 != nullptr);
        const bool use_fast_lc = dfly.lc_is_swiglu && dfly.lc_has_vocab &&
            (use_fp8_lc || (dfly.lc_gate_proj.kind == MAT_BF16 && dfly.lc_up_proj.kind == MAT_BF16 &&
                            !dfly.lc_gate_proj.d_bias && !dfly.lc_up_proj.d_bias)) &&
            dfly.lc_out_proj.kind == MAT_BF16 && dfly.d_lc_out_row_l2 != nullptr &&
            dfly.lc_rank <= 512u && ((D & 7u) == 0u);
        if (use_fast_lc) {
            const bool sharded_lm = (e->lm_head_sharded_b16 && e->roce && tp_ws > 1u);
            const bool run_conf   = dfly.has_conf && (dfly.conf_thresh > 0.0f);

            /* Precompute H-half ONCE for all W slots (7x less H-half DRAM!) */
            k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h_norm, dfly.d_lc_hnorm, dfly.d_lc_h_normed, W, D, rms_eps, 0u);
            if (use_fp8_lc) {
                hy::launch_hy41_dfly_lc_h_proj_fp8(
                    dfly.d_lc_h_normed, dfly.d_lc_gate_fp8, dfly.d_lc_gate_sc,
                    dfly.d_lc_up_fp8, dfly.d_lc_up_sc,
                    dfly.d_lc_h_gate, dfly.d_lc_h_up, W, dfly.lc_inter, D, e->stream);
            } else {
                hy::launch_hy41_dfly_lc_h_proj_bf16(
                    dfly.d_lc_h_normed,
                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_gate_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_up_proj.d_w),
                    dfly.d_lc_h_gate, dfly.d_lc_h_up, W, dfly.lc_inter, D, e->stream);
            }
            e->cur_launches += 2u;

            /* Seed GPU prev_id = anchor_tok (from already-uploaded dfly.d_ids[0]) */
            cudaMemcpyAsync(dfly.d_prev_id, dfly.d_ids, sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);

            for (uint32_t s = 0u; s < W; ++s) {
                const float* h_slot = dfly.d_h_norm + static_cast<size_t>(s) * D;
                embed_lookup(e, dfly.d_prev_id, dfly.d_prev_emb, 1u);
                k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(dfly.d_prev_emb, dfly.d_lc_enorm, dfly.d_prev_emb_n, 1u, D, rms_eps, 0u);
                if (use_fp8_lc) {
                    hy::launch_hy41_dfly_lc_e_add_swiglu_fp8(
                        dfly.d_prev_emb_n, dfly.d_lc_gate_fp8, dfly.d_lc_gate_sc,
                        dfly.d_lc_up_fp8, dfly.d_lc_up_sc,
                        dfly.d_lc_h_gate + static_cast<size_t>(s) * dfly.lc_inter,
                        dfly.d_lc_h_up   + static_cast<size_t>(s) * dfly.lc_inter,
                        dfly.d_lc_mid, dfly.lc_inter, D, e->stream);
                } else {
                    hy::launch_hy41_dfly_lc_e_add_swiglu_bf16(
                        dfly.d_prev_emb_n,
                        reinterpret_cast<const __nv_bfloat16*>(dfly.lc_gate_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(dfly.lc_up_proj.d_w),
                        dfly.d_lc_h_gate + static_cast<size_t>(s) * dfly.lc_inter,
                        dfly.d_lc_h_up   + static_cast<size_t>(s) * dfly.lc_inter,
                        dfly.d_lc_mid, dfly.lc_inter, D, e->stream);
                }
                e->cur_launches += 2u;

                run_linear(e, dfly.lc_down_proj, dfly.d_lc_mid, dfly.d_lc_feat, 1u, true);

                float* slot_logits = e->d_logits + static_cast<size_t>(s) * v_loc;
                hy::launch_hy41_dfly_lc_pruned_argmax_bf16(
                    dfly.d_lc_feat,
                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_out_proj.d_w),
                    dfly.d_lc_out_row_l2,
                    slot_logits, dfly.d_lc_slot_scale,
                    dfly.d_lc_bound, dfly.d_lc_cta_val, dfly.d_lc_cta_idx,
                    sharded_lm ? e->d_argmax_pairs : nullptr,
                    sharded_lm ? nullptr : dfly.d_prev_id,
                    sharded_lm ? nullptr : (dfly.d_draft_out + s),
                    v_loc, dfly.lc_rank, s, 1.0f,
                    sharded_lm ? tp_rank : 0u, sharded_lm ? tp_ws : 1u, e->stream);
                e->cur_launches += 3u;

                if (sharded_lm) {
                    if (!check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, 1u, e->stream),
                                       "hy41_dfly_lc_argmax")) return false;
                    hy::k_hy41_dfly_store_pick<<<1, 32, 0, e->stream>>>(e->d_argmax, dfly.d_prev_id, dfly.d_draft_out + s);
                    e->cur_launches += 2u;
                }

                if (run_conf) {
                    hy::launch_hy41_dfly_confidence_head(
                        h_slot, dfly.d_lc_feat, dfly.d_conf_w, dfly.d_conf_b,
                        dfly.d_conf_p + s, 1u, D, dfly.conf_lc_rank, e->stream);
                    e->cur_launches++;
                }
            }

            cudaMemcpyAsync(dfly.h_draft_out_pin, dfly.d_draft_out, static_cast<size_t>(W) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, e->stream);
            if (run_conf) {
                cudaMemcpyAsync(dfly.h_conf_pin, dfly.d_conf_p, static_cast<size_t>(W) * sizeof(float),
                                cudaMemcpyDeviceToHost, e->stream);
            }
            cudaStreamSynchronize(e->stream);

            uint32_t take_k = W;
            if (run_conf) {
                float cum_prob = 1.0f;
                for (uint32_t s = 0u; s < W; ++s) {
                    const float p_step = dfly.h_conf_pin[s];
                    cum_prob *= p_step;
                    if (s > 0u && (p_step < dfly.conf_thresh || (dfly.cum_stop > 0.0f && cum_prob < dfly.cum_stop))) {
                        take_k = s;
                        break;
                    }
                }
                if (e->roce && tp_ws > 1u) {
                    uint32_t msg[16]{};
                    msg[0] = take_k;
                    if (!check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, msg), "hy41_dfly_conf_sync")) return false;
                    take_k = std::min<uint32_t>(msg[0], W);
                }
            }
            out_draft.assign(dfly.h_draft_out_pin, dfly.h_draft_out_pin + take_k);
            return !out_draft.empty();
        }

        /* Generic fallback LC path (non-BF16 or hidden-delta LC) */
        float* const d_delta_logits = e->d_logits + static_cast<size_t>(W) * v_loc;
        out_draft.reserve(W);
        int32_t prev_tok = anchor_tok;
        for (uint32_t s = 0u; s < W; ++s) {
            const float* h_slot = dfly.d_h_norm + static_cast<size_t>(s) * D;
            cudaMemcpyAsync(dfly.d_prev_id, &prev_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            embed_lookup(e, dfly.d_prev_id, dfly.d_prev_emb, 1u);

            hy::launch_hy41_dfly_lc_concat_norm(
                h_slot, dfly.d_lc_hnorm, dfly.d_prev_emb, dfly.d_lc_enorm,
                dfly.d_cat, 1u, D, e->stream, rms_eps);
            e->cur_launches++;

            if (dfly.lc_is_swiglu) {
                run_linear(e, dfly.lc_gate_proj, dfly.d_cat, dfly.d_lc_mid,  1u, true);
                run_linear(e, dfly.lc_up_proj,   dfly.d_cat, dfly.d_lc_mid2, 1u, true);
                hy::k_hy41_clamped_swiglu<<<dim3((dfly.lc_inter + 255u) / 256u, 1u), 256, 0, e->stream>>>(
                    dfly.d_lc_mid, dfly.d_lc_mid2, dfly.d_lc_mid, 1u, dfly.lc_inter, 0.0f);
                e->cur_launches++;
            } else {
                run_linear(e, dfly.lc_gate_proj, dfly.d_cat, dfly.d_lc_mid, 1u, true);
                bloodengine::spark::hy41_rt::k_hy41_silu_inplace<<<
                    (dfly.lc_inter + 255u) / 256u, 256, 0, e->stream>>>(dfly.d_lc_mid, dfly.lc_inter);
                e->cur_launches++;
            }
            run_linear(e, dfly.lc_down_proj, dfly.d_lc_mid, dfly.d_lc_feat, 1u, true);

            if (dfly.lc_has_vocab) {
                run_linear(e, dfly.lc_out_proj, dfly.d_lc_feat, d_delta_logits, 1u, false);
            } else {
                run_linear(e, dfly.lc_out_proj, dfly.d_lc_feat, dfly.d_lc_delta_h, 1u, false);
                run_linear(e, head, dfly.d_lc_delta_h, d_delta_logits, 1u, false);
            }

            float* slot_logits = e->d_logits + static_cast<size_t>(s) * v_loc;
            hy::launch_hy41_dfly_lc_add_scaled_logits(
                slot_logits, d_delta_logits, dfly.d_lc_slot_scale, slot_logits,
                v_loc, s, 1.0f, e->stream);
            e->cur_launches++;

            if (e->lm_head_sharded_b16 && e->roce && tp_ws > 1u) {
                k_eng_argmax_sharded_b16_u64<<<1, 256, 0, e->stream>>>(
                    slot_logits, 1u, v_loc, tp_rank, tp_ws, e->d_argmax_pairs);
                if (!check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, 1u, e->stream),
                                   "hy41_dfly_lc_argmax")) return false;
                e->cur_launches += 2u;
            } else {
                k_eng_argmax_f32<<<1, 256, 0, e->stream>>>(slot_logits, v_loc, e->d_argmax);
                e->cur_launches++;
            }

            if (dfly.has_conf) {
                hy::launch_hy41_dfly_confidence_head(
                    h_slot, dfly.d_lc_feat, dfly.d_conf_w, dfly.d_conf_b,
                    dfly.d_conf_p, 1u, D, dfly.conf_lc_rank, e->stream);
                e->cur_launches++;
            }

            int32_t picked = 0;
            float   conf_p = 1.0f;
            cudaMemcpyAsync(&picked, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            if (dfly.has_conf) {
                cudaMemcpyAsync(&conf_p, dfly.d_conf_p, sizeof(float), cudaMemcpyDeviceToHost, e->stream);
            }
            cudaStreamSynchronize(e->stream);
            out_draft.push_back(picked);
            prev_tok = picked;

            if (dfly.has_conf && dfly.conf_thresh > 0.0f && conf_p < dfly.conf_thresh) {
                uint32_t stop_flag = 1u;
                if (e->roce && tp_ws > 1u) {
                    uint32_t msg[16]{};
                    msg[0] = stop_flag;
                    if (!check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, msg), "hy41_dfly_conf_sync")) return false;
                    stop_flag = msg[0];
                }
                if (stop_flag != 0u) break;
            } else if (dfly.has_conf && dfly.conf_thresh > 0.0f && e->roce && tp_ws > 1u) {
                uint32_t msg[16]{};
                msg[0] = 0u;
                if (!check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, msg), "hy41_dfly_conf_sync")) return false;
                if (msg[0] != 0u) break;
            }
        }
        return !out_draft.empty();
    }

    void free_dfly() {
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(dfly.d_enorm); freep(dfly.d_hnorm);
        dfly.eh_proj.free_gpu();
        freep(dfly.d_gate0); freep(dfly.d_gate1); freep(dfly.d_gate2);
        for (auto& DL : dfly.layers) {
            freep(DL.d_in_norm); freep(DL.d_post_attn_norm);
            DL.q_a_proj.free_gpu(); freep(DL.d_q_a_norm);
            DL.q_b_proj.free_gpu(); DL.kv_a_proj.free_gpu(); freep(DL.d_kv_a_norm);
            freep(DL.d_w_uk_bf16); freep(DL.d_w_uv_bf16);
            freep(DL.d_w_uk_fp8);  freep(DL.d_w_uk_sc);
            freep(DL.d_w_uv_fp8);  freep(DL.d_w_uv_sc);
            DL.linear_gate.free_gpu(); freep(DL.d_sinks);
            DL.o_proj.free_gpu(); freep(DL.d_post_proj_norm);
            DL.gate_proj.free_gpu(); DL.up_proj.free_gpu(); DL.down_proj.free_gpu();
            freep(DL.d_post_mlp_norm);
        }
        dfly.layers.clear();
        freep(dfly.d_final_norm);
        freep(dfly.d_lc_hnorm); freep(dfly.d_lc_enorm);
        dfly.lc_gate_proj.free_gpu(); dfly.lc_up_proj.free_gpu();
        freep(dfly.d_lc_gate_fp8); freep(dfly.d_lc_gate_sc);
        freep(dfly.d_lc_up_fp8);   freep(dfly.d_lc_up_sc);
        freep(dfly.d_lm_fp8);      freep(dfly.d_lm_sc);
        dfly.lm_fp8_n = 0u;
        dfly.lc_down_proj.free_gpu(); dfly.lc_out_proj.free_gpu();
        freep(dfly.d_lc_slot_scale);
        freep(dfly.d_lc_out_row_l2);
        freep(dfly.d_conf_w); freep(dfly.d_conf_b);
        for (uint32_t s = 0u; s < 5u; ++s) {
            freep(dfly.d_last_topk[s]);
            dfly.last_topk_start_pos[s] = 0u;
            dfly.last_topk_rows[s]      = 0u;
        }
        freep(dfly.d_ids); freep(dfly.d_prev_id);
        freep(dfly.d_h); freep(dfly.d_h_norm); freep(dfly.d_xnorm); freep(dfly.d_branch);
        freep(dfly.d_cat); freep(dfly.d_eh); freep(dfly.d_prev_emb);
        freep(dfly.d_q_a); freep(dfly.d_q_b); freep(dfly.d_q_abs); freep(dfly.d_q_pe);
        freep(dfly.d_kv_a); freep(dfly.d_blk_ckv_f32); freep(dfly.d_blk_kpe_f32);
        freep(dfly.d_blk_ckv_scratch); freep(dfly.d_blk_kpe_scratch);
        freep(dfly.d_shared_ckv); freep(dfly.d_shared_ckv_sc);
        freep(dfly.d_shared_kpe); freep(dfly.d_shared_kpe_sc);
        freep(dfly.d_attn_ids); freep(dfly.d_out_lat);
        freep(dfly.d_attn_gate); freep(dfly.d_attn_out);
        freep(dfly.d_mlp_gate); freep(dfly.d_mlp_up); freep(dfly.d_mlp_act);
        freep(dfly.d_lc_mid); freep(dfly.d_lc_mid2); freep(dfly.d_lc_feat);
        freep(dfly.d_lc_delta_h); freep(dfly.d_lc_h_normed);
        freep(dfly.d_lc_h_gate); freep(dfly.d_lc_h_up); freep(dfly.d_prev_emb_n);
        freep(dfly.d_lc_bound); freep(dfly.d_lc_cta_val); freep(dfly.d_lc_cta_idx);
        freep(dfly.d_draft_out);
        if (dfly.h_draft_out_pin) { cudaFreeHost(dfly.h_draft_out_pin); dfly.h_draft_out_pin = nullptr; }
        if (dfly.h_conf_pin)      { cudaFreeHost(dfly.h_conf_pin);      dfly.h_conf_pin      = nullptr; }
        freep(dfly.d_conf_p);
        dfly.loaded = false; dfly.has_fusion = false; dfly.fuse012 = false;
        dfly.has_lc = false; dfly.has_conf = false; dfly.num_layers = 0u;
    }

    void free_gpu() {
        engram_pool.shutdown();
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_inv_freq_dsa); freep(d_inv_freq_swa);
        freep(d_hc_head_fn); freep(d_hc_head_base); freep(d_hc_head_scale);

        for (auto& L : layers) {
            freep(L.d_hc_attn_fn); freep(L.d_hc_attn_base); freep(L.d_hc_attn_scale); freep(L.d_in_norm);
            freep(L.d_hc_mlp_fn);  freep(L.d_hc_mlp_base);  freep(L.d_hc_mlp_scale);  freep(L.d_post_attn_norm);
            L.q_a_proj.free_gpu(); freep(L.d_q_a_norm);
            L.q_b_proj.free_gpu(); L.kv_a_proj.free_gpu(); freep(L.d_kv_a_norm);
            freep(L.d_w_uk_bf16); freep(L.d_w_uv_bf16);
            freep(L.d_w_uk_fp8);  freep(L.d_w_uk_sc);
            freep(L.d_w_uv_fp8);  freep(L.d_w_uv_sc);
            L.linear_gate.free_gpu(); freep(L.d_sinks);
            L.o_proj.free_gpu(); freep(L.d_post_proj_norm);
            freep(L.d_ckv_cache); freep(L.d_ckv_scale); freep(L.d_kpe_cache); freep(L.d_kpe_scale);
            L.ix_q_proj.free_gpu(); L.ix_w_proj.free_gpu(); L.ix_tok_k_proj.free_gpu();
            freep(L.d_ix_tok_k_norm); freep(L.d_ix_w_kv); freep(L.d_ix_w_kg);
            freep(L.d_ix_key_norm); freep(L.d_ix_intra_ape);
            freep(L.d_k_tok_cache); freep(L.d_k_grp_cache);
            L.gate_proj.free_gpu(); L.up_proj.free_gpu(); L.down_proj.free_gpu();
            L.moe_router.free_gpu(); freep(L.d_router_bias);
            L.lat_down_proj.free_gpu(); L.lat_up_proj.free_gpu();
            L.moe_gate.free_gpu();
            if (L.moe_shared_gu) {
                L.moe_up = Moe3DProj{};
            } else {
                L.moe_up.free_gpu();
            }
            L.moe_down.free_gpu();
            L.sh_gate.free_gpu(); L.sh_up.free_gpu(); L.sh_down.free_gpu();
            freep(L.d_post_mlp_norm);
        }
        layers.clear();

        for (uint32_t s = 0u; s < 4u; ++s) {
            EngramSlot& ES = engram[s];
            ES.reader.close();
            freep(ES.d_head_norms);
            ES.value_proj.free_gpu();
            for (uint32_t ci = 0u; ci < 4u; ++ci) ES.key_projs[ci].free_gpu();
            freep(ES.d_norm_key); freep(ES.d_norm_query);
            freep(ES.d_pre_gamma); freep(ES.d_hc_scales);
            ES.active = false;
        }
        any_engram_active = false;
        engram_lookup.clear();
        eng_tok_history.clear();

        free_dfly();

        freep(d_last_h_post_norm); freep(d_verify_h_post_norm);
        freep(d_H); freep(d_post_a); freep(d_post_b); freep(d_xnorm); freep(d_branch);
        freep(d_q_a); freep(d_kv_a); freep(d_q_pe);
        freep(d_attn_buf0); freep(d_attn_buf1); freep(d_work_a); freep(d_work_b);
        freep(d_mla_split);
        freep(d_mla_fp8_kv); freep(d_mla_fp8_sc);
        mla_fp8_cap = 0u;
        scratch_m_cap = 0u;

        freep(d_q_ix); freep(d_w_ix); freep(d_topk_toks); freep(d_dsa_scores);
        dsa_m_cap = 0u; dsa_score_stride = 0u;

        freep(d_eng_rows); freep(d_eng_mask); freep(d_eng_bf16);
        eng_m_cap = 0u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            h_eng_rows[s].clear();
            if (h_eng_bf16_pin[s]) { cudaFreeHost(h_eng_bf16_pin[s]); h_eng_bf16_pin[s] = nullptr; }
        }
        h_eng_mask.clear(); h_ids_fallback.clear();

        frontier_free_moe3d_scratch(moe_sc);
        cap_rg = cap_ru = cap_act = cap_ar = cap_ut = cap_ids = 0u;
        last_fwd_start_pos = 0u; last_fwd_M = 0u; last_h_pos = UINT32_MAX;
    }
};
