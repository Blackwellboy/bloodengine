"""Run the EXL3 allocation decisions on the CPU, including captured pointer lifetimes."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"


def section(s, first, last):
    i = s.index(first)
    return s[i:s.index(last, i)]


def method(s, name):
    return section(s, "    bool " + name + "(", "\n    }") + "\n    }\n"


cpp = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

constexpr int cudaSuccess = 0, MAT_EXL3 = 3;
struct BeMatrix { int kind=0; unsigned K=0, N=0, exl3_n_pad=0; };
struct Mock {
    std::map<float*,size_t> sizes;
    bool recorded=false, stale=false;
    int cudaMalloc(float** p, size_t bytes) {
        *p = new float[bytes/sizeof(float)];
        sizes[*p] = bytes/sizeof(float);
        return cudaSuccess;
    }
    void cudaFree(float* p) {
        if (recorded) stale=true;
        assert(sizes.erase(p)==1);
        delete[] p;
    }
    void invalidate_graphs() { recorded=false; }
    void destroy_graphs() { recorded=false; }
    ~Mock() { for (auto x:sizes) delete[] x.first; }
};
"""
for model in ("kimi31", "glm54"):
    src = (spark / f"spark_frontier_{model}.cuh").read_text()
    start = src.index("auto grow_f = []", src.index("d_exl3_moe_g"))
    code = section(src[start:], "auto grow_f = []", "        if (tot_loc")
    code += section(src[start:], "grow_f(d_exl3_moe_g", "grow_f(d_exl3_moe_y")
    cpp += "struct " + model + " : Mock {\n"
    cpp += section(src, "size_t   exl3_moe_x_cap", ";") + ";\n"
    cpp += "float *d_exl3_moe_g=nullptr, *d_exl3_moe_u=nullptr;\n"
    cpp += "void group(unsigned max_me, unsigned I_loc) {\n" + code.replace("= []", "= [this]") + r"""
    }
    bool run() {
        for (auto rows:{16u,20u,137u,31u,317u}) {
            group(rows,128);
            if (sizes.at(d_exl3_moe_g)<rows*128 || sizes.at(d_exl3_moe_u)<rows*128) return false;
        }
        return true;
    }
};
"""

for model, grow in (("hy41", "ensure_exl3_small_scratch"), ("ds41", "ensure_exl3_rot_scratch")):
    src = (spark / f"spark_frontier_{model}.cuh").read_text()
    cpp += "struct " + model + " : Mock {\n"
    cpp += method(src, grow).replace("= []", "= [this]")
    reserve = "reserve_exl3_graph_scratch"
    if reserve + "()" in src:
        assert reserve + "()" in src[src.index("    bool load("):]
        cpp += method(src, reserve)
        if model == "ds41":
            frs = section(src, "    void free_runtime_scratch()", "\n    }")
            assert "cf(d_exl3_rot_x)" not in frs and "cf(d_exl3_rot_y)" not in frs, \
                "free_runtime_scratch() must preserve load-time EXL3 graph reservation"
            fgpu_idx = src.rindex("    void free_gpu()")
            fgpu = src[fgpu_idx:src.index("\n    }", fgpu_idx)]
            assert "cudaFree(d_exl3_rot_x)" in fgpu and "cudaFree(d_exl3_rot_y)" in fgpu, \
                "free_gpu() must free d_exl3_rot_x and d_exl3_rot_y"
    else:
        cpp += "bool reserve_exl3_graph_scratch() { return true; }\n"
    if model == "hy41":
        cpp += r"""
    float *d_exl3_xrot=nullptr, *d_exl3_act=nullptr, *d_exl3_yh=nullptr;
    size_t cap_exl3_xrot=0, cap_exl3_act=0, cap_exl3_yh=0;
    struct Layer {
        BeMatrix gate_proj, down_proj, sh_gate, sh_down;
        bool exl3_l0_same_su=true, exl3_sh_same_su=true, exl3_gu_same_su=true;
    };
    std::vector<Layer> layers{2};
    struct { std::vector<Layer> layers{1}; } dfly;
    bool run() {
        assert(reserve_exl3_graph_scratch() && sizes.empty());
        layers[0].gate_proj={MAT_EXL3,256,317,384};
        layers[0].down_proj={MAT_EXL3,384,256,256};
        layers[1].sh_gate={MAT_EXL3,256,513,640};
        dfly.layers[0].gate_proj={MAT_EXL3,512,137,256};
        dfly.layers[0].down_proj={MAT_EXL3,256,512,512};
        assert(reserve_exl3_graph_scratch());
        for (size_t m:{1,4,8,16,1}) {
            assert(ensure_exl3_small_scratch(m*256,m*384,m*256));
            recorded=true;
            assert(ensure_exl3_small_scratch(m*256,m*640,0));
            assert(ensure_exl3_small_scratch(m*512,m*256,m*512));
            if (!recorded || stale) return false;
        }
        assert(ensure_exl3_small_scratch(137*640,137*640,137*640));
        return !recorded && !stale;
    }
};
"""
    else:
        cpp += r"""
    static constexpr unsigned kVerifyMaxRows=16;
    float *d_exl3_rot_x=nullptr, *d_exl3_rot_y=nullptr;
    size_t exl3_rot_x_cap=0, exl3_rot_y_cap=0;
    struct Layer {
        BeMatrix wq_a, wq_b, wkv, wo_b, idx_wq_b, idx_weights_proj, moe_router;
        BeMatrix shared_gate, shared_up, shared_down, comp_wkv, comp_wgate;
        std::vector<BeMatrix> wo_a_grp;
    };
    Layer layers[1], engram_layers[1], kv_pools[1], dsp_layers[1];
    bool run() {
        assert(reserve_exl3_graph_scratch() && sizes.empty());
        auto& l=layers[0];
        l.wq_a={MAT_EXL3,256,128,128};
        l.wkv={MAT_EXL3,256,128,128};
        l.wq_b={MAT_EXL3,128,1025,0};
        l.wo_a_grp.push_back({MAT_EXL3,513,128,128});
        engram_layers[0].wkv={MAT_EXL3,256,5*256,5*256};
        assert(reserve_exl3_graph_scratch());
        for (size_t m:{1,4,8,16,1}) {
            assert(ensure_exl3_rot_scratch(m*256,m*128));
            recorded=true;
            assert(ensure_exl3_rot_scratch(m*128,m*1152));
            assert(ensure_exl3_rot_scratch(m*640,m*1280));
            if (!recorded || stale) return false;
        }
        assert(ensure_exl3_rot_scratch(137*640,137*1280));
        return !recorded && !stale;
    }
};
"""

cpp += """
int main() {
    int errors=0;
"""
for model in ("kimi31", "glm54", "hy41", "ds41"):
    cpp += f'    if (!{model}().run()) {{ puts("{model} scratch mismatch"); ++errors; }}\n'
cpp += "    return errors;\n}\n"
with TemporaryDirectory() as temp:
    binary = Path(temp) / "scratch"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", "-x", "c++", "-", "-o", binary],
                   input=cpp, text=True, check=True)
    subprocess.run([binary], check=True)
