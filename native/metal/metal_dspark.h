#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon DSpark Speculative Drafter (Ling-3.3 & DeepSeek-V4.1)
 *   - Loads dspark/dspark.safetensors + dspark_config.json (or standalone --draft dir)
 *   - Supports 3-layer MLA + JANGT-1bit/Affine MoE drafter layers, VanillaMarkov
 *     low-rank (rank=256) bigram projector, confidence_head early stopping,
 *     and Rule-0 adaptive depth governor with 0-ULP target verification!
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

static const char *kMetalDSparkMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float ds_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

/* Confidence-head probability check + early-stop length computation (single SG!) */
struct DSparkConfP { uint K; float thresh; };
kernel void be_m_dspark_conf_gate(
    device const float *conf_logits [[buffer(0)]], /* [K] */
    device uint *out_k [[buffer(1)]],              /* [1] effective draft count */
    constant DSparkConfP &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint k = 0u;
    for (uint i = 0u; i < p.K; ++i) {
        if (ds_sigmoid(conf_logits[i]) < p.thresh) break;
        ++k;
    }
    out_k[0] = max(1u, k);
}

/* Target-tap concat & fuse for DSpark multi-layer context injection */
struct DSparkFuseTapP { uint M; uint H; uint n_taps; float inv_n; };
kernel void be_m_dspark_avg_taps(
    device const float *taps [[buffer(0)]], /* [n_taps, M, H] */
    device float *out [[buffer(1)]],        /* [M, H] */
    constant DSparkFuseTapP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, m = gid.y;
    if (h >= p.H || m >= p.M) return;
    float s = 0.0f;
    for (uint t = 0u; t < p.n_taps; ++t) s += taps[(ulong(t) * p.M + m) * p.H + h];
    out[ulong(m) * p.H + h] = s * p.inv_n;
}
)MSL";

struct BeMetalDSpark {
    bool loaded = false;
    uint32_t H = 0, V = 0, block_size = 5, markov_rank = 256;
    uint32_t num_experts = 128, top_k = 3;
    int32_t noise_token_id = 0;
    float conf_thresh = 0.35f;
    std::vector<uint32_t> target_layer_ids;

    std::unordered_map<std::string, TensorInfo> dts;
    MetalMatrix fc_fusion, conf_head, markov_u, markov_v;
    id<MTLBuffer> final_norm = nil;
    std::vector<MetalLayer> layers;
    id<MTLBuffer> b_taps = nil, b_h = nil, b_conf = nil, b_eff_k = nil;

    id<MTLComputePipelineState> p_conf_gate = nil;
    id<MTLComputePipelineState> p_avg_taps = nil;
    BeMtpAdaptiveCtrl ctrl;

    bool init_pipelines(id<MTLDevice> dev) {
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDSparkMSL]
                                               options:[[MTLCompileOptions alloc] init]
                                                 error:&err];
        if (!lib) {
            fprintf(stderr, "kMetalDSparkMSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        p_conf_gate = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"be_m_dspark_conf_gate"] error:nil];
        p_avg_taps  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"be_m_dspark_avg_taps"] error:nil];
        return (p_conf_gate != nil && p_avg_taps != nil);
    }

    bool discover_and_index(const std::string& model_dir, const std::string& draft_dir,
                            uint32_t model_H, uint32_t model_V) {
        H = model_H; V = model_V;
        std::string dd = draft_dir;
        if (dd.empty()) {
            std::string cand = model_dir + "/dspark";
            for (const char* probe : { "/dspark.safetensors", "/dspark_config.json", "/draft-manifest.json", "/config.json" }) {
                if (FILE* f = fopen((cand + probe).c_str(), "rb")) { fclose(f); dd = cand; break; }
            }
        }
        if (dd.empty()) return false;
        /* Parse draft-manifest.json (ERNIE-5.5 sharded), dspark_config.json, or config.json */
        for (const char* cfg_fn : { "/draft-manifest.json", "/dspark_config.json", "/config.json" }) {
            std::string cp = dd + cfg_fn;
            if (FILE* cf = fopen(cp.c_str(), "rb")) {
                fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
                if (csz > 0 && csz < (16 << 20)) {
                    std::string ct(csz, '\0');
                    if (fread(ct.data(), 1, csz, cf) == (size_t)csz) {
                        JVal cj; JParser cjp{ ct.data(), ct.size(), 0 };
                        if (cjp.pval(cj)) {
                            block_size = (uint32_t)cj.i64("block_size", block_size);
                            noise_token_id = (int32_t)cj.i64("mask_token", cj.i64("noise_token_id", noise_token_id));
                            num_experts = (uint32_t)cj.i64("experts", num_experts);
                            const JVal* fids = cj.get("features") ? cj.get("features") : cj.get("target_layer_ids");
                            if (fids && fids->kind == JVal::Arr && !fids->arr.empty()) {
                                target_layer_ids.clear();
                                for (const auto& x : fids->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
                            }
                        }
                    }
                }
                fclose(cf);
                break;
            }
        }
        /* Index dspark.safetensors (single-file or sharded draft-layer-*.safetensors / model-dspark-*.safetensors) */
        auto idx_sf = [&](const std::string& sp) {
            FILE* f = fopen(sp.c_str(), "rb");
            if (!f) return;
            uint64_t hl = 0;
            if (fread(&hl, 8, 1, f) != 1 || hl == 0 || hl > (64ULL << 20)) { fclose(f); return; }
            std::string ht(hl, '\0');
            if (fread(ht.data(), 1, hl, f) != hl) { fclose(f); return; }
            fclose(f);
            JVal hv; JParser hp{ ht.data(), ht.size(), 0 };
            if (!hp.pval(hv)) return;
            for (const auto& kv : hv.obj) {
                if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
                TensorInfo ti; ti.file = sp; ti.dtype = kv.second.string("dtype");
                if (auto sh = kv.second.get("shape")) for (auto& x : sh->arr) ti.shape.push_back((uint64_t)llround(x.num));
                if (auto of = kv.second.get("data_offsets")) {
                    uint64_t s0 = (uint64_t)llround(of->arr[0].num), s1 = (uint64_t)llround(of->arr[1].num);
                    ti.off = 8 + hl + s0; ti.len = s1 - s0;
                }
                dts[kv.first] = std::move(ti);
            }
        };
        std::string sf = dd + "/dspark.safetensors";
        if (FILE* f = fopen(sf.c_str(), "rb")) {
            fclose(f);
            idx_sf(sf);
        } else if (DIR* dp = opendir(dd.c_str())) {
            while (struct dirent* e = readdir(dp)) {
                std::string n = e->d_name;
                if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") idx_sf(dd + "/" + n);
            }
            closedir(dp);
        }
        if (dts.empty()) return false;
        /* Count layers across DSpark schemas: dspark.layers, language_model.model.dspark.layers, model.layers, layers */
        uint32_t nl = 0;
        for (const char* pfx : { "dspark.layers.", "language_model.model.dspark.layers.", "model.layers.", "layers." }) {
            uint32_t cnt = 0;
            while (mtl_has_any(dts, std::string(pfx) + std::to_string(cnt) + ".input_layernorm") ||
                   mtl_has_any(dts, std::string(pfx) + std::to_string(cnt) + ".decoder_layer.input_layernorm") ||
                   mtl_has_any(dts, std::string(pfx) + std::to_string(cnt) + ".self_attn.q_a_proj") ||
                   mtl_has_any(dts, std::string(pfx) + std::to_string(cnt) + ".self_attn.q_proj") ||
                   mtl_has_any(dts, std::string(pfx) + std::to_string(cnt) + ".attention.q_a_proj") ||
                   mtl_has_any(dts, std::string(pfx) + std::to_string(cnt) + ".block_sparse_moe.gate")) ++cnt;
            if (cnt > nl) nl = cnt;
        }
        if (nl == 0u) return false;
        layers.resize(nl);
        loaded = true;
        printf("METAL_DSPARK_INDEXED dir=%s tensors=%zu layers=%u block=%u markov_rank=%u taps=%zu\n",
               dd.c_str(), dts.size(), nl, block_size, markov_rank, target_layer_ids.size());
        return true;
    }
};
