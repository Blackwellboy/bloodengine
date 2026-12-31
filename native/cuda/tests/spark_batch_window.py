"""Run Spark's ragged descriptor setup and attention loop with and without a softcap on CPU."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"
engine = (spark / "spark_engine.cu").read_text()
kernels = (spark / "spark_kernels.cuh").read_text()
setup = engine[engine.index("Fp8RaggedBatchDesc bd{};"):engine.index("uint32_t p = seq_lens[b];")]
slots = engine[engine.index("bd.seq_lens[b] ="):engine.index("/* Single-launch const __grid_constant__ ragged")]
kernel = kernels[kernels.index("struct Fp8RaggedBatchDesc"):kernels.index("/* Compact TQ4 (FWHT32")]
source = r'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#define __global__
#define __launch_bounds__(x,y)
#define __grid_constant__
struct { unsigned x, y; } blockIdx, threadIdx;
// The only FP8 values here are 0 and 1. For nonzero scores only lane zero contributes.
float fp8_e4m3_to_f32(uint8_t x) { return x == 0x38 ? 1.f : 0.f; }
float warp_reduce_sum(float x) { return x; }
''' + kernel + r'''
int main() {
    constexpr uint32_t B = 3, HD = 32, max_seq = 4100;
    constexpr float attn_scale = 1;
    float q[B * HD]{}, out[B * HD]{};
    std::vector<uint8_t> k(B * max_seq * HD), v(B * max_seq * HD, 0x38);
    std::vector<float> scales(B * max_seq);
    for (uint32_t i = 0; i < scales.size(); ++i) scales[i] = float(i % max_seq + 1);
    struct { float *d_q, *d_attn; uint32_t q_heads_loc, kv_heads_loc; float attn_softcap; } eng{q, out, 1, 1, 0};
    auto* e = &eng;
    for (uint32_t width : {137u, 5u, 1u, 317u, 1025u, 4097u}) {
        for (bool local : {false, true}) {
            e->attn_softcap = local ? 2 : 0;
            struct {
                uint8_t *d_k_cache, *d_v_cache;
                float *d_k_scale, *d_v_scale;
                bool is_sliding;
                uint32_t window;
            } L{k.data(), v.data(), scales.data(), scales.data(), local, width};
            uint32_t seq_lens[B] = {width, width - 1, width > 1 ? width - 2 : 0};
''' + setup + 'uint32_t p = seq_lens[b];\n' + slots + r'''
            for (unsigned b = 0; b < B; ++b) {
                blockIdx.y = b;
                const unsigned len = seq_lens[b] + 1;
                const unsigned count = local && len > width ? width : len;
                // Uniform attention over the last count values of 1..len.
                const double mean = len - (count - 1) / 2.0;
                for (unsigned lane = 0; lane < HD; ++lane) {
                    threadIdx.x = lane;
                    k_spark_fp8_sdpa_ragged_batch(bd);
                    const float got = out[b * HD + lane];
                    if (!(std::abs(got - mean) <= 1e-6 * mean)) {
                        fprintf(stderr, "length %u window %u got %g expected %g\n", len, width, got, mean);
                        return 1;
                    }
                }
            }
            // Two scores, 0 and 4. Cap before softmax, with values 1 and 2.
            q[0] = 2;
            k[HD] = 0x38;
            bd.seq_lens[0] = 2;
            bd.window_size = 0;
            blockIdx.y = threadIdx.x = 0;
            k_spark_fp8_sdpa_ragged_batch(bd);
            double score = local ? 2 * std::tanh(2.0) : 4;
            double expected = 1 + 1 / (1 + std::exp(-score));
            if (!(std::abs(out[0] - expected) < 1e-6)) return 2;
            q[0] = k[HD] = 0;
        }
    }
}
'''
with TemporaryDirectory() as folder:
    exe = Path(folder) / "batch"
    subprocess.run(["c++", "-std=c++17", "-Werror", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    subprocess.run([exe], check=True)
