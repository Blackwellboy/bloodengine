"""Check that every affine layer sent to an 8-bit input kernel is one that its real launcher takes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard

code = (Path(__file__).resolve().parents[1] / "spark/spark_dp4a_decode.cuh").read_text()


def cut(start, end="\n}\n"):
    at = code.index(start)
    return code[at:code.index(end, at) + len(end)]


# The kernels are left out: a launch that gets past the launcher's checks counts as done.
launchers = r"""
namespace real {
template <int...> static void k_dp4a_affine_fused_gu_swiglu_g64() {}
template <int, int, int, bool> static void k_dp4a_affine_g64() {}
#undef be_launch_pdl
#define be_launch_pdl(...) cudaSuccess
""" + cut("template <int BITS>\ninline cudaError_t launch_dp4a_affine_g64(") \
    + cut("inline cudaError_t launch_dp4a_affine_linear_g64(") \
    + cut("template <int BITS_G, int BITS_U>\ninline cudaError_t launch_dp4a_affine_fused_gu_swiglu_g64(",
          "\n    return cudaErrorInvalidValue;\n}\n") + "}\n"

CHECK = r"""
    float f[1]{};
    int8_t q[1]{};
    unsigned joined = 0;
    for (uint32_t gs : {16u, 32u, 64u, 128u, 256u}) for (uint32_t g = 1; g <= 8; ++g) for (uint32_t u = 1; u <= 8; ++u) {
        CausalLayer L;
        for (BeMatrix* m : {&L.gate_proj, &L.up_proj}) { m->kind = MAT_JANG_AFFINE; m->N = 256; m->K = 256; m->gs = gs; }
        L.gate_proj.bits = g;
        L.up_proj.bits = u;
        for (uint32_t M : {1u, 4u, 8u, 16u}) {
            bool h32 = false;
            if (dp4a_affine_ok(L.gate_proj) &&
                real::launch_dp4a_affine_linear_g64(nullptr, nullptr, nullptr, q, f, f, f, M, 256, 256, g, gs, 64) != cudaSuccess) {
                fprintf(stderr, "linear: %u bits, groups of %u refused\n", g, gs);
                return 3;
            }
            if (!dp4a_mlp_block_mode(L, h32)) continue;
            ++joined;
            if (real::launch_dp4a_affine_fused_gu_swiglu_g64(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, q, f, f, f, nullptr, f, f,
                                                             M, 256, 256, g, u, gs, 64, 64) != cudaSuccess) {
                fprintf(stderr, "gate and up: %u and %u bits, groups of %u refused\n", g, u, gs);
                return 3;
            }
        }
    }
    assert(joined == 7 * 2 * 4);  // seven pairs of bits ((2,2),(3,2),(2,3),(3,3),(4,4),(6,6),(8,8)), groups of 64 and 128, four row counts
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=launchers)
    cfg, weights = dense()
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)
    load(tmp, tmp)
