#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon DFly2.1 Inline Drafter (Hy4.1 Flash)
 *   - Loads inline model.dfly_layers.0..4 (Gated MLA + learnable_sink_param +
 *     post_proj_norm + dense SwiGLU MLP) directly from the target safetensors!
 *   - Zero extra KV cache overhead; single-pass block-parallel draft proposal
 *     with confidence_head + Rule-0 adaptive governor & 0-ULP target verify!
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

struct BeMetalDFly2 {
    bool loaded = false;
    uint32_t H = 0, V = 0, block_size = 8u;
    std::vector<MetalLayer> layers;
    MetalMatrix fc_proj, conf_head;
    id<MTLBuffer> final_norm = nil;
    id<MTLBuffer> b_h = nil, b_ids = nil, b_out = nil;
    BeMtpAdaptiveCtrl ctrl;

    uint32_t count_inline_layers(const std::unordered_map<std::string, TensorInfo>& ts) const {
        uint32_t n = 0u;
        while (ts.count("model.dfly_layers." + std::to_string(n) + ".input_layernorm.weight") ||
               ts.count("dfly_layers." + std::to_string(n) + ".input_layernorm.weight")) ++n;
        return n;
    }
};
