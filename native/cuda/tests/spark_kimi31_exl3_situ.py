"""Compare routed Kimi expert activations for all weight formats with a double reference."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"
front = (spark / "spark_frontier_kimi31.cuh").read_text()
moe = (spark / "spark_moe_3d.cuh").read_text()
kimi = (spark / "spark_kimi31.cuh").read_text()
math = (spark.parent / "common/be_quant_math.cuh").read_text()
shared = spark / "spark_kimi31_situ.cuh"
situ = shared.read_text() if shared.exists() else kimi


def function(src, name):
    i = src.rindex("\n", 0, src.index("float " + name + "("))
    return src[i:src.index("\n}", i)+2] + "\n"


# Follow the actual activation parameters from Kimi into the gate/up stores.
# Substitute synthetic projection outputs only, before the normal BF16/rotation
# or down-projection steps. No packed weight decoding or GPU is needed.
common = (spark / "spark_frontier_common.cuh").read_text()
calls = re.findall(r"launch_moe3d_forward_m1_16\(\s*L\.moe_gate,.*?\);", front, re.S)
assert len(calls) == 2
packed = re.search(r"run_moe3d_forward\([^;]*L\.moe_gate,.*?\);", front, re.S)[0]
hot = re.search(r"if \(can_tc && me >= (\d+)u\).*?k_k31_situ_glu<<<[^;]*situ_beta, situ_linear_beta\);", front, re.S)
assert hot
assert 'cfg->get_f64("activation_situ_beta", kSituBeta)' in front
assert 'cfg->get_f64("activation_situ_linear_beta", kSituLinearBeta)' in front
param = "act_params" if "class ActParams" in moe else "clamp_limit"
for name in ("launch_moe3d_forward_m1_16", "launch_moe3d_prefill_tc"):
    links = re.findall(name + r"\(([^;]+?)e->stream", common)
    assert links and all("act_kind, " + param in args for args in links)
exl3_launch = re.search(r"err = launch_moe3d_exl3_gu_swiglu\(([^;]+);", moe)
assert exl3_launch and "act_kind, " + param in exl3_launch[1]
assert "if (M <= 16u)" in common[common.index("static void run_moe3d_forward("):]


def body(src, name):
    i = src.index("void " + name + "(")
    return src[src.index("\n{", i):src.index("\n}", i)]


checked = set()


def stores(name):
    # Check every specialization and both paths of the grouped epilogue.
    checked.add(name)
    src = body(moe, name)
    if name.startswith("k_moe3d_"):
        links = re.findall(r"\b" + name + r"(?:<[^>]+>)?,\s*([^;]+);", moe)
        assert links and all("(act_kind), " + param in args for args in links), name
    results = re.findall(r"moe3d_apply_act\([^,]+, [^,]+, ([^)]*)\)", src)
    for helper in ("moe3d_store_gu_act_c", "moe3d_nvfp4_gu_smem_run",
                   "moe3d_mxfp8_gu_smem_run", "moe3d_tc96_gu_epilogue"):
        links = re.findall(helper + r"(?:<\d+>)?\(([^;]+);", src)
        if links:
            assert all("act_kind, " + param in args for args in links), name
            results.append(stores(helper))
    assert results and len(set(results)) == 1, name
    return results[0]


def expression(name, call):
    args = stores("k_moe3d_" + name)
    # Read the call sites even on the old implementation, where they select
    # SwiGLU, and on the EXL3-only fix with a trailing SiTU argument.
    kind, value = re.search(r"(ACT_\w+), (.*?), ep_start", call).groups()
    if args.endswith(", situ"):
        extra = call.partition("e->stream,")[2].partition(");")[0].strip()
        args = args.replace(", situ", ", Moe3DSitu" + (extra or "{}"))
    args = args.replace("act_kind", kind).replace(param, value)
    return "moe3d_apply_act(g, u, " + args + ")"


def native(src, name):
    # Already-correct BF16, ragged and padded ragged paths are controls.
    expr = re.search(r"k31_situ_f32\([^,]+, [^,]+, ([^)]*)\)", body(src, name))[1]
    return "k31_situ_f32(g, u, " + expr + ")"


routes = {}
for fmt in ("jangh2", "jangt", "mxfp8", "nvfp4", "affine_dp4a", "affine_f32"):
    small = expression("gu_coop_" + fmt, packed)
    large = expression("grp_gu_" + fmt.split("_")[0] + "_tc", packed)
    routes[fmt] = f"rows <= 16 ? {small} : {large}"
routes["unfused"] = expression("gu_act_batch", packed)
routes["separate"] = ("rows <= 16 ? " + expression("combine_act_batch", packed)
                      + " : " + expression("combine_act_to_bf16", packed))
for label, call in zip(("exl3_sparse", "exl3_decode"), calls):
    one = expression("gu_coop_exl3_m1", call)
    many = expression("gu_coop_exl3_mb", call)
    routes[label] = f"chunk == 1 ? {one} : {many}"
# A new store in a helper must not silently miss this test.
assert sum(body(moe, name).count("moe3d_apply_act(") for name in checked) == (
    moe.count("moe3d_apply_act(") - moe.count("float moe3d_apply_act(")
    - moe.count("return moe3d_apply_act("))
routes["bf16"] = native(front, "k_k31rt_bf16_moe_gu_situ")
routes["ragged"] = native(kimi, "k_k31_ragged_jangt_w13_situ")
routes["ragged_grp4"] = native(kimi, "k_k31_ragged_jangt_w13_situ_grp4")
routes["ragged_padded"] = native(front, "k_k31rt_situ_invsu_fwht128_bf16_pad")

cpp = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#define __device__
#define __forceinline__ inline
"""
for fn in ("sigmoid_f32", "silu_f32", "gelu_tanh_f32"):
    cpp += function(math, fn)
for fn in ("k31_sigmoid_f32", "k31_situ_f32"):
    cpp += function(situ, fn)
cpp += "namespace bloodengine::spark::kimi31 { using ::k31_situ_f32; }\n"
cpp += moe[moe.index("enum Moe3DActKind"):moe.index("struct Moe3DProj")]
cpp += moe[moe.index("static __device__ __forceinline__ float moe3d_apply_act("):
           moe.index("static __device__ __forceinline__ void moe3d_store_bf16x4(")]
# Run the aligned, large-group device function on the host as well.
cpp += r"""
#define BE_PDL_ENTRY()
#define BE_PDL_TAIL()
struct { unsigned x, y; } blockIdx, threadIdx;
"""
cpp += "\n".join(re.findall(r"inline constexpr float +kSitu(?:Linear)?Beta +.*?;", kimi)) + "\n"
i = kimi.index("void k_k31_situ_glu(")
cpp += kimi[i:kimi.index("\n}", i)+2] + "\n"
cpp += f"constexpr unsigned hot_rows={hot[1]};\n"
cpp += r"""
#include <cstring>
int main() {
    constexpr unsigned max_width=131, max_rows=137;
    float gate[max_rows*max_width], up[max_rows*max_width], act[max_rows*max_width];
    for (unsigned j=0; j<max_rows*max_width; ++j) {
        gate[j]=(int((37*j+7)%137)-68)*0.125f;
        up[j]=(int((53*j+1)%317)-158)*0.375f;
    }
    // The float overload must still match every previous activation bit for bit.
    for (float limit : {0.f, 3.f, 10.f}) for (unsigned j=0; j<max_rows*max_width; ++j) {
        float g=gate[j], u=up[j], s=silu_f32(g);
        float clamped_u=limit>0 ? std::clamp(u, -limit, limit) : u;
        float expected[]={s*u, gelu_tanh_f32(g)*u,
                          silu_f32(limit>0 ? std::min(g,limit) : g)*clamped_u,
                          (limit>0 ? std::min(s,limit) : s)*clamped_u};
        for (unsigned kind=0; kind<4; ++kind) {
            float value=moe3d_apply_act(g, u, kind, limit);
            if (std::memcmp(&value, &expected[kind], sizeof(float))) return 3;
        }
    }
    int failures=0;
    for (auto cfg : {std::pair{4.f,25.f},std::pair{2.5f,7.f},std::pair{4.f,0.f}}) {
        const float situ_beta=cfg.first, situ_linear_beta=cfg.second;
        const float beta=situ_beta, lin_beta=situ_linear_beta;
        const float inv_b=1/beta, inv_lb=lin_beta>0 ? 1/lin_beta : 0;
        const double b=beta, l=lin_beta;
        for (unsigned I : {128u,131u}) for (unsigned rows : {1u,4u,7u,16u,17u,20u,137u}) {
            auto compare = [&](const char* name, auto activate) {
                double worst=0;
                for (unsigned i=0; i<rows; ++i) {
                    double expected=0, got=0;
                    for (unsigned j=0; j<I; ++j) {
                        unsigned p=i*I+j;
                        double g=gate[p], u=up[p];
                        double ref=b*std::tanh(g/b)/(1+std::exp(-g))*(l>0?l*std::tanh(u/l):u);
                        float a=activate(g,u,i,j);
                        if (!std::isfinite(a)) { ++failures; return; }
                        worst=std::max(worst,std::abs(a-ref));
                        // A down projection with fixed weights, identical for all routes.
                        double w=(int(j%7)-3)/256.0;
                        expected+=w*ref;
                        got+=w*a;
                    }
                    worst=std::max(worst,std::abs(got-expected));
                }
                printf("%s rows=%u width=%u beta=%g linear=%g max_abs=%.9g\n",name,rows,I,b,l,worst);
                if (worst>0.0001) ++failures;
            };
"""
for label, expr in routes.items():
    condition = "if (rows<=16) " if label == "exl3_decode" else ""
    chunk = "unsigned chunk=std::min(16u,rows-(i/16)*16);" if "chunk" in expr else ""
    cpp += f"""            {condition}compare("{label}", [&](float g,float u,unsigned i,unsigned) {{
                {chunk}return {expr};
            }});
"""
cpp += r"""
            if (rows>=hot_rows) compare("exl3_aligned", [&](float,float,unsigned i,unsigned j) {
                blockIdx={0,i}; threadIdx={j,0};
                k_k31_situ_glu(gate,up,act,rows,I,b,l);
                return act[i*I+j];
            });
        }
    }
    return failures!=0;
}
"""

with TemporaryDirectory() as tmp:
    exe = Path(tmp) / "situ"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Werror", "-x", "c++", "-", "-o", exe],
                   input=cpp, text=True, check=True)
    subprocess.run([exe], check=True)
