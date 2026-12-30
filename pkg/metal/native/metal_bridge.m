/*
 * metal_bridge.m — Live Apple Silicon Metal 3 / Metal 4 NAX compute backend bridge for BloodEngine.
 *
 * Uses Objective-C ARC + Metal runtime MSL compilation (`newLibraryWithSource`) so BloodEngine
 * runs directly on any Apple Silicon Mac without requiring external offline shader CLI tools.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#if !__has_feature(objc_arc)
#error "metal_bridge.m requires -fobjc-arc"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "metal_bridge.h"

static const char *kBloodEngineCoreMSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct RmsNormParams { uint n; float eps; };\n"
    "kernel void be_rmsnorm_f32(\n"
    "    device const float *x [[buffer(0)]],\n"
    "    device const float *w [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]],\n"
    "    constant RmsNormParams &p [[buffer(3)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint tg_size [[threads_per_threadgroup]])\n"
    "{\n"
    "    threadgroup float partial[32];\n"
    "    float acc = 0.0f;\n"
    "    for (uint i = tid; i < p.n; i += tg_size) {\n"
    "        float v = x[i];\n"
    "        acc += v * v;\n"
    "    }\n"
    "    float sg_sum = simd_sum(acc);\n"
    "    uint sg_id = tid / 32;\n"
    "    uint lane = tid % 32;\n"
    "    if (lane == 0) partial[sg_id] = sg_sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float total = 0.0f;\n"
    "    uint num_sgs = (tg_size + 31) / 32;\n"
    "    if (sg_id == 0) {\n"
    "        float v = (lane < num_sgs) ? partial[lane] : 0.0f;\n"
    "        total = simd_sum(v);\n"
    "        if (lane == 0) partial[0] = rsqrt(total / float(p.n) + p.eps);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float inv_rms = partial[0];\n"
    "    for (uint i = tid; i < p.n; i += tg_size) {\n"
    "        out[i] = x[i] * inv_rms * w[i];\n"
    "    }\n"
    "}\n"
    "\n"
    "struct GemvParams { uint rows; uint cols; };\n"
    "kernel void be_gemv_f32(\n"
    "    device const float *w [[buffer(0)]],\n"
    "    device const float *x [[buffer(1)]],\n"
    "    device float *y [[buffer(2)]],\n"
    "    constant GemvParams &p [[buffer(3)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (row >= p.rows) return;\n"
    "    device const float *wrow = w + size_t(row) * size_t(p.cols);\n"
    "    float acc = 0.0f;\n"
    "    for (uint c = lane; c < p.cols; c += 32) {\n"
    "        acc = fma(wrow[c], x[c], acc);\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (lane == 0) y[row] = sum;\n"
    "}\n"
    "\n"
    "struct SwiGluParams { uint n; };\n"
    "kernel void be_swiglu_f32(\n"
    "    device const float *gate [[buffer(0)]],\n"
    "    device const float *up [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]],\n"
    "    constant SwiGluParams &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid >= p.n) return;\n"
    "    float g = gate[gid];\n"
    "    float silu = g / (1.0f + exp(-g));\n"
    "    out[gid] = silu * up[gid];\n"
    "}\n";

typedef struct MetalSingleton {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_gemv;
    id<MTLComputePipelineState> pso_swiglu;
    int32_t init_status;
} MetalSingleton;

static MetalSingleton *be_metal_ctx(void) {
    static MetalSingleton ctx;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ctx.init_status = BE_ERR_UNAVAILABLE;
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) return;
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) return;

            NSError *err = nil;
            NSString *src = [NSString stringWithUTF8String:kBloodEngineCoreMSL];
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                ctx.init_status = BE_ERR_COMPILE_FAILED;
                return;
            }

            id<MTLFunction> fn_rms = [lib newFunctionWithName:@"be_rmsnorm_f32"];
            id<MTLFunction> fn_gemv = [lib newFunctionWithName:@"be_gemv_f32"];
            id<MTLFunction> fn_swiglu = [lib newFunctionWithName:@"be_swiglu_f32"];
            if (!fn_rms || !fn_gemv || !fn_swiglu) {
                ctx.init_status = BE_ERR_COMPILE_FAILED;
                return;
            }

            id<MTLComputePipelineState> p_rms = [dev newComputePipelineStateWithFunction:fn_rms error:&err];
            id<MTLComputePipelineState> p_gemv = [dev newComputePipelineStateWithFunction:fn_gemv error:&err];
            id<MTLComputePipelineState> p_swiglu = [dev newComputePipelineStateWithFunction:fn_swiglu error:&err];
            if (!p_rms || !p_gemv || !p_swiglu) {
                ctx.init_status = BE_ERR_COMPILE_FAILED;
                return;
            }

            ctx.device = dev;
            ctx.queue = q;
            ctx.library = lib;
            ctx.pso_rmsnorm = p_rms;
            ctx.pso_gemv = p_gemv;
            ctx.pso_swiglu = p_swiglu;
            ctx.init_status = BE_OK;
        }
    });
    return &ctx;
}

static uint32_t parse_apple_gpu_gen(const char *arch, int *ends_with_p) {
    *ends_with_p = 0;
    if (!arch) return 0;
    size_t len = strlen(arch);
    if (len > 0 && (arch[len - 1] == 'p' || arch[len - 1] == 'P')) {
        *ends_with_p = 1;
    }
    const char *g = strstr(arch, "_g");
    if (!g) return 0;
    g += 2;
    uint32_t gen = 0;
    while (*g >= '0' && *g <= '9') {
        gen = gen * 10u + (uint32_t)(*g - '0');
        g++;
    }
    return gen;
}

static double mach_elapsed_us(uint64_t t0, uint64_t t1) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    uint64_t dt = (t1 >= t0) ? (t1 - t0) : 0;
    double ns = (double)dt * (double)tb.numer / (double)tb.denom;
    return ns / 1000.0;
}

int32_t be_metal_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_METAL;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK || !ctx->device) {
            return ctx->init_status;
        }
        id<MTLDevice> dev = ctx->device;
        out_info->available = 1;
        out_info->device_count = 1;
        out_info->unified_memory = dev.hasUnifiedMemory ? 1u : 0u;
        out_info->vram_bytes = (uint64_t)dev.recommendedMaxWorkingSetSize;
        out_info->host_ram_bytes = (uint64_t)[NSProcessInfo processInfo].physicalMemory;

        const char *name_utf8 = dev.name ? dev.name.UTF8String : "Apple GPU";
        size_t nlen = strlen(name_utf8);
        if (nlen > sizeof(out_info->name) - 1) nlen = sizeof(out_info->name) - 1;
        memcpy(out_info->name, name_utf8, nlen);
        out_info->name_len = (uint32_t)nlen;

        const char *arch_utf8 = "applegpu";
        if ([dev respondsToSelector:@selector(architecture)] && dev.architecture && dev.architecture.name) {
            arch_utf8 = dev.architecture.name.UTF8String;
        }
        size_t alen = strlen(arch_utf8);
        if (alen > sizeof(out_info->arch) - 1) alen = sizeof(out_info->arch) - 1;
        memcpy(out_info->arch, arch_utf8, alen);
        out_info->arch_len = (uint32_t)alen;

        int ends_p = 0;
        uint32_t gpu_gen = parse_apple_gpu_gen(arch_utf8, &ends_p);
        NSOperatingSystemVersion os = [NSProcessInfo processInfo].operatingSystemVersion;
        out_info->compute_major = gpu_gen;
        out_info->compute_minor = (uint32_t)os.minorVersion;

        uint32_t min_nax_gen = ends_p ? 18u : 17u;
        int os_ok = (os.majorVersion > 26) || (os.majorVersion == 26 && os.minorVersion >= 2);
        int has_nax = (os_ok && gpu_gen >= min_nax_gen) ? 1 : 0;
        out_info->has_nax = (uint32_t)has_nax;

        uint64_t feats = 0;
        if (dev.hasUnifiedMemory) feats |= BE_FEAT_UNIFIED_MEMORY;
        if ([dev supportsFamily:MTLGPUFamilyApple7]) feats |= BE_FEAT_METAL3_SG_MMA;
        if (has_nax) feats |= BE_FEAT_METAL4_NAX;
        out_info->feature_flags = feats;
    }
    return BE_OK;
}

int32_t be_metal_rmsnorm_f32(
    const float *x,
    size_t x_len,
    const float *weight,
    size_t weight_len,
    float eps,
    float *out,
    size_t out_len,
    be_kernel_probe_t *out_probe)
{
    if (!x || !weight || !out || !out_probe || x_len == 0 || x_len != weight_len || x_len != out_len) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = (uint32_t)x_len;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) {
            out_probe->status = ctx->init_status;
            return ctx->init_status;
        }
        size_t bytes = x_len * sizeof(float);
        id<MTLBuffer> bx = [ctx->device newBufferWithBytes:x length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [ctx->device newBufferWithBytes:weight length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!bx || !bw || !bo) {
            out_probe->status = BE_ERR_ALLOC_FAILED;
            return BE_ERR_ALLOC_FAILED;
        }

        struct { uint32_t n; float eps; } params = { (uint32_t)x_len, eps };
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_rmsnorm];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        NSUInteger tg = 256;
        if (tg > ctx->pso_rmsnorm.maxTotalThreadsPerThreadgroup) {
            tg = ctx->pso_rmsnorm.maxTotalThreadsPerThreadgroup;
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();

        if (cb.status != MTLCommandBufferStatusCompleted) {
            out_probe->status = BE_ERR_DISPATCH_FAILED;
            return BE_ERR_DISPATCH_FAILED;
        }

        const float *gpu_out = (const float *)bo.contents;
        memcpy(out, gpu_out, bytes);

        // CPU FP64 exact reference verification
        double ss = 0.0;
        for (size_t i = 0; i < x_len; i++) {
            double v = (double)x[i];
            ss += v * v;
        }
        double inv_rms = 1.0 / sqrt(ss / (double)x_len + (double)eps);
        double max_err = 0.0;
        for (size_t i = 0; i < x_len; i++) {
            double ref = (double)x[i] * inv_rms * (double)weight[i];
            double err = fabs((double)out[i] - ref);
            if (err > max_err) max_err = err;
        }

        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_gemv_f32(
    const float *w,
    size_t w_len,
    const float *x,
    size_t x_len,
    uint32_t rows,
    uint32_t cols,
    float *y,
    size_t y_len,
    be_kernel_probe_t *out_probe)
{
    if (!w || !x || !y || !out_probe || rows == 0 || cols == 0) {
        return BE_ERR_INVALID_ARG;
    }
    if ((size_t)rows * (size_t)cols != w_len || (size_t)cols != x_len || (size_t)rows != y_len) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = rows;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) {
            out_probe->status = ctx->init_status;
            return ctx->init_status;
        }
        id<MTLBuffer> bw = [ctx->device newBufferWithBytes:w length:w_len * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx = [ctx->device newBufferWithBytes:x length:x_len * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [ctx->device newBufferWithLength:y_len * sizeof(float) options:MTLResourceStorageModeShared];
        if (!bw || !bx || !by) {
            out_probe->status = BE_ERR_ALLOC_FAILED;
            return BE_ERR_ALLOC_FAILED;
        }

        struct { uint32_t rows; uint32_t cols; } params = { rows, cols };
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_gemv];
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();

        if (cb.status != MTLCommandBufferStatusCompleted) {
            out_probe->status = BE_ERR_DISPATCH_FAILED;
            return BE_ERR_DISPATCH_FAILED;
        }

        memcpy(y, by.contents, y_len * sizeof(float));

        double max_err = 0.0;
        for (uint32_t r = 0; r < rows; r++) {
            double acc = 0.0;
            const float *wrow = w + (size_t)r * (size_t)cols;
            for (uint32_t c = 0; c < cols; c++) {
                acc += (double)wrow[c] * (double)x[c];
            }
            double err = fabs((double)y[r] - acc);
            if (err > max_err) max_err = err;
        }

        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_swiglu_f32(
    const float *gate,
    size_t gate_len,
    const float *up,
    size_t up_len,
    float *out,
    size_t out_len,
    be_kernel_probe_t *out_probe)
{
    if (!gate || !up || !out || !out_probe || gate_len == 0 || gate_len != up_len || gate_len != out_len) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = (uint32_t)gate_len;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) {
            out_probe->status = ctx->init_status;
            return ctx->init_status;
        }
        size_t bytes = gate_len * sizeof(float);
        id<MTLBuffer> bg = [ctx->device newBufferWithBytes:gate length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bu = [ctx->device newBufferWithBytes:up length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!bg || !bu || !bo) {
            out_probe->status = BE_ERR_ALLOC_FAILED;
            return BE_ERR_ALLOC_FAILED;
        }

        struct { uint32_t n; } params = { (uint32_t)gate_len };
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_swiglu];
        [enc setBuffer:bg offset:0 atIndex:0];
        [enc setBuffer:bu offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        NSUInteger tg = 256;
        NSUInteger groups = (gate_len + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();

        if (cb.status != MTLCommandBufferStatusCompleted) {
            out_probe->status = BE_ERR_DISPATCH_FAILED;
            return BE_ERR_DISPATCH_FAILED;
        }

        memcpy(out, bo.contents, bytes);

        double max_err = 0.0;
        for (size_t i = 0; i < gate_len; i++) {
            double g = (double)gate[i];
            double ref = (g / (1.0 + exp(-g))) * (double)up[i];
            double err = fabs((double)out[i] - ref);
            if (err > max_err) max_err = err;
        }

        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}
