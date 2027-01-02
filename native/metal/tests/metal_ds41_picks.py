"""The 512 picks of DeepSeek V4.1's sparse attention, compared by id with an exact sort on the CPU.

Takes the buffers and the passes from metal_engine.mm and the kernels from metal_deepseek_v41.h, as they
are, and also checks that no pass writes past its buffer or over the one it reads. Needs a Mac, no model."""
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

METAL = Path(__file__).resolve().parents[1]
if sys.platform != "darwin":
    print("skipped: needs a Mac")
    raise SystemExit(0)

engine = (METAL / "metal_engine.mm").read_text()
header = (METAL / "metal_deepseek_v41.h").read_text()
buffers = "\n".join(re.findall(r"^ *id<MTLBuffer> b_ci\w* *=.*;$", engine, re.M))
start = engine.index("                uint32_t tiles = (pool_rows + 1023u) >> 10u;")
passes = engine[start:engine.index("\n                }\n", start) + len("\n                }\n")]
assert "p_dsa_topk_512" in passes and "p_dsa_select_merge" in passes and "b_ci " in buffers
structs = "\n".join(re.search(rf"^struct {name} .*$", header, re.M)[0] for name in ("BeDS41SelectP", "BeDS41MergeP"))
shaders = header.split('kMetalDS41M3MSL = R"MSL(', 1)[1].split(')MSL"', 1)[0]

PROGRAM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
""" + structs + r"""
static bool in_place;

/* Hands every call on to the real encoder and looks at the buffers of each pass */
@interface Encoder : NSObject { @public id<MTLComputeCommandEncoder> real; id<MTLBuffer> bound[4]; BeDS41MergeP merge; BeDS41SelectP select; bool merging, skip; }
@end
@implementation Encoder
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p { [real setComputePipelineState:p]; }
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { bound[i] = b; [real setBuffer:b offset:o atIndex:i]; }
- (void)setBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    merging = n == sizeof merge;
    if (merging) memcpy(&merge, p, n); else memcpy(&select, p, n);
    [real setBytes:p length:n atIndex:i];
}
- (bool)fits {
    size_t in = merging ? size_t(merge.rows) * merge.lists * merge.width * 4 : 0;
    size_t out = merging ? size_t(merge.rows) * ((merge.lists + 1) / 2) * merge.keep * 4 : size_t(select.rows) * ((select.keys + 1023) / 1024) * select.topk * 4;
    if (out > bound[2].length || (merging && in > bound[1].length)) {
        skip = true; /* it would spoil other memory, so neither it nor the passes after it are run */
        printf("WRONG a pass of %zu bytes in a buffer of %lu\n", out, (unsigned long)bound[2].length);
    }
    in_place |= merging && bound[1] == bound[2];
    return !skip;
}
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)b { if ([self fits]) [real dispatchThreadgroups:a threadsPerThreadgroup:b]; }
- (void)dispatchThreads:(MTLSize)a threadsPerThreadgroup:(MTLSize)b { if ([self fits]) [real dispatchThreads:a threadsPerThreadgroup:b]; }
@end

int main(int, char** argv) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { puts("skipped: no Metal device"); return 0; }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError* err = nil;
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_2;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil] options:options error:&err];
    if (!lib) { puts(err.localizedDescription.UTF8String); return 1; }
    struct { id<MTLComputePipelineState> p_dsa_topk_512, p_dsa_select_merge; } ds41 = {
        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"be_ds41_dsa_topk_512"] error:&err],
        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"be_ds41_dsa_select_merge"] error:&err] };
    struct { id<MTLBuffer> b_dummy; } lin = { [dev newBufferWithLength:64 options:MTLResourceStorageModeShared] };
    const uint32_t idx_topk = 512;
    std::mt19937 rng(5);
    int wrong = 0;
    for (uint32_t pool_rows : {1025u, 2049u, 4097u, 8193u}) for (uint32_t M : {1u, 7u, 137u}) for (uint32_t room : {1u, 8u}) {
        /* A read as long as the buffers allow, and a short one in large buffers. Both end with the whole pool in sight */
        struct { uint32_t ratio; } ly = { room == 1 ? 1u : 2u };
        const uint32_t max_m = M * room, max_pool = pool_rows, start_pos = pool_rows * ly.ratio - M;
        const bool allow_conc = M <= 8;
""" + buffers + r"""
        id<MTLBuffer> b_idx_sc = [dev newBufferWithLength:size_t(M) * pool_rows * 4 options:MTLResourceStorageModeShared];
        float* scores = (float*)b_idx_sc.contents;
        std::normal_distribution<float> normal;
        /* Every second row is coarse: a few hundred different scores, so many ties */
        for (uint32_t m = 0; m < M; ++m) for (uint32_t k = 0; k < pool_rows; ++k) { float v = normal(rng); scores[size_t(m) * pool_rows + k] = m % 2 ? v : std::round(v * 64) / 64 + 0.0f; }
        std::vector<int> want(size_t(M) * idx_topk, -1), ids;
        for (uint32_t m = 0; m < M; ++m) {
            const float* s = scores + size_t(m) * pool_rows;
            ids.resize(std::min(pool_rows, (start_pos + m + 1) / ly.ratio));
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = int(i);
            /* ds41_before: the higher score first, of equal ones the lower id */
            std::sort(ids.begin(), ids.end(), [&](int a, int b) { return double(s[a]) != double(s[b]) ? double(s[a]) > double(s[b]) : a < b; });
            std::copy_n(ids.begin(), std::min<size_t>(idx_topk, ids.size()), want.begin() + size_t(m) * idx_topk);
        }
        uint32_t rows_off = 0, runs_off = 0;
        bool bad = in_place = false;
        for (int run = 0; run < 5; ++run) {
            memset(b_ci.contents, 0xFF, b_ci.length);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            Encoder* enc = [Encoder new];
            enc->real = allow_conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
            auto conc_bar = [](Encoder* e, bool on) { if (on) [e->real memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            auto prof_disp = [](int = 1) {};
""" + passes + r"""
            [enc->real endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { bad = true; puts(cb.error.localizedDescription.UTF8String); }
            if (enc->skip) { bad = true; break; }
            uint32_t off = 0;
            for (uint32_t m = 0; m < M; ++m) off += memcmp((const int*)b_ci.contents + size_t(m) * idx_topk, &want[size_t(m) * idx_topk], idx_topk * 4) != 0;
            rows_off += off; runs_off += off != 0;
        }
        if (in_place) { bad = true; puts("WRONG a merge writes over the lists it reads"); }
        printf("%s pool %u, %u rows, buffers for %u: %u rows with other picks, in %u runs\n", bad || rows_off ? "WRONG" : "ok   ", pool_rows, M, max_m, rows_off, runs_off);
        wrong += bad || rows_off;
    }
    printf("%d wrong\n", wrong);
    return wrong != 0;
} }
"""
with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "shaders.metal").write_text(shaders)
    (tmp / "main.mm").write_text(PROGRAM)
    subprocess.run(["clang++", "-std=c++17", "-O1", "-fobjc-arc", "-w", tmp / "main.mm", "-framework", "Metal", "-framework", "Foundation", "-o", tmp / "main"], check=True)
    raise SystemExit(subprocess.run([tmp / "main", tmp / "shaders.metal"]).returncode)
