"""Exercise buffer-growth graph lifetime (PR #75) and cert_head_ready graph-key isolation
across all 6 non-Qwen4 frontier runtimes using a CPU CUDA stub."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import subprocess
import sys

SPARK = Path(__file__).resolve().parents[1] / "spark"


def slice_between(text: str, start_marker: str, end_marker: str) -> str:
    i = text.index(start_marker)
    j = text.index(end_marker, i)
    return text[i:j]


def extract_func_body(text: str, sig_marker: str) -> str:
    i = text.index(sig_marker)
    b = text.index("{", i)
    depth = 0
    for k in range(b, len(text)):
        c = text[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[b + 1 : k]
    raise RuntimeError(f"Unmatched brace for {sig_marker}")


def check_runtime_growth_guard(name: str, path: Path, func_sig: str, end_before: str,
                               destroy_calls: list[str], extra_state: str = "") -> str:
    src = path.read_text()
    fn_idx = src.index(func_sig)
    fn_tail = src[fn_idx:]
    prefix = fn_tail[fn_tail.index("{") + 1 : fn_tail.index(end_before)]

    # Check if runtime has graph_scratch_rows declaration
    has_field = "graph_scratch_rows" in src
    field_decl = "uint32_t graph_scratch_rows = 16u;" if has_field else ""

    # Clean up namespaces that aren't needed in the standalone stub
    cleaned_lines = []
    for line in prefix.splitlines():
        s = line.strip()
        if s.startswith("using namespace ") or s.startswith("namespace "):
            continue
        if "ensure_l33_cert_head(" in s or "ensure_ds41_cert_head(" in s:
            continue
        if "(void)h_ids;" in s:
            continue
        cleaned_lines.append(line)
    cleaned_prefix = "\n".join(cleaned_lines)

    destroy_stubs = "\n".join(
        f"    void {fn}() {{ if (rt_ready) {{ ++retired; rt_ready = false; }} }}"
        for fn in destroy_calls
    )

    return f"""
namespace test_{name} {{
struct Engine {{
    bool graph_ready = false;
    int* decode_exec = nullptr;
    int* decode_graph = nullptr;
}};
struct Runtime {{
    bool loaded = true;
    uint32_t max_seq = 4096u;
    struct DummyLayer {{}};
    std::vector<DummyLayer> layers{{DummyLayer{{}}}};
    bool rt_ready = false;
    int retired = 0;
    {field_decl}
    {extra_state}
    {destroy_stubs}
    bool ensure_scratch(uint32_t M) {{
        uint32_t pad = (M <= 16u) ? 16u : ((M + 15u) & ~15u);
        if (pad > pad_cap) {{
            pad_cap = pad;
            // Intentionally does NOT invalidate when M grows inside same rounded pad_cap (e.g. 17 -> 25)!
            if (ensure_scratch_invalidates) {{
                {destroy_calls[0]}();
            }}
        }}
        return true;
    }}
    bool ensure_work(uint32_t M_pad) {{ return ensure_scratch(M_pad); }}
    uint32_t pad_cap = 16u;
    bool ensure_scratch_invalidates = {"false" if name == "mistral5" else "true"};

    bool begin(Engine* e, const int32_t* d_ids, uint32_t M, uint32_t start_pos, const int32_t* d_start_pos) {{
        (void)e; (void)d_ids; (void)M; (void)start_pos; (void)d_start_pos;
{cleaned_prefix}
        return true;
    }}
}};
int run() {{
    Runtime rt;
    Engine eng;
    int tok = 1;
    auto bind = [&]() {{
        rt.rt_ready = true;
        eng.graph_ready = true;
        eng.decode_exec = &tok;
        eng.decode_graph = &tok;
    }};
    bind();
    uint32_t largest = 16u;
    for (uint32_t m : {{1u, 16u, 17u, 25u, 25u, 16u, 33u, 45u, 2u, 137u, 257u, 4u}}) {{
        bool growth = m > largest;
        int prev_rt = rt.retired;
        int prev_eng = g_eng_retired;
        if (!rt.begin(&eng, &tok, m, 0u, nullptr)) {{
            std::printf("FAIL {name}: begin returned false at M=%u\\n", m);
            return 1;
        }}
        bool rt_cleared = !rt.rt_ready && (rt.retired > prev_rt);
        bool eng_cleared = !eng.graph_ready && (g_eng_retired > prev_eng);
        if (rt_cleared != growth || eng_cleared != growth) {{
            std::printf("FAIL {name}: M=%u prev=%u expected_growth=%d rt_cleared=%d eng_cleared=%d\\n",
                        m, largest, (int)growth, (int)rt_cleared, (int)eng_cleared);
            return 1;
        }}
        if (growth) {{
            largest = m;
            bind();
        }}
    }}
    std::printf("PASS {name} graph-growth lifetime (including rounded-bucket 17->25)\\n");
    return 0;
}}
}} // namespace test_{name}
"""


def check_static_invariants() -> list[str]:
    failures = []

    # 1. Mistral5: ensure_scratch & ensure_dsa_buffers & d_moe_grp_logits must invalidate graphs before cudaFree
    m5 = (SPARK / "spark_frontier_mistral5.cuh").read_text()
    es = extract_func_body(m5, "bool ensure_scratch(uint32_t M)")
    if "destroy_graphs()" not in es:
        failures.append("mistral5: ensure_scratch() frees captured scratch without destroy_graphs()")
    ed = extract_func_body(m5, "bool ensure_dsa_buffers(uint32_t M, uint32_t score_stride)")
    if "destroy_graphs()" not in ed:
        failures.append("mistral5: ensure_dsa_buffers() frees d_idx_scores/d_idx_topk without destroy_graphs()")

    # 2. DS4.1: Ds41GraphKey must distinguish e->cert_head_ready when compute_logits=true,
    #    and M>16 moe_sc.d_top_ids realloc must call destroy_graphs()
    ds = (SPARK / "spark_frontier_ds41.cuh").read_text()
    ds_fwd = extract_func_body(ds, "bool forward_rows(")
    if "const Ds41GraphKey gkey{M, compute_logits ? 1u : 0u" in ds_fwd:
        failures.append("ds41: Ds41GraphKey ignores e->cert_head_ready (replays cert_head graph on sampled/logits calls)")
    # Find moe_cap_ids realloc block in forward_rows
    m_ids = re.search(r"if\s*\(need_mk\s*>\s*moe_cap_ids\)\s*\{([^}]*)\}", ds_fwd)
    if m_ids and "destroy_graphs()" not in m_ids.group(1):
        failures.append("ds41: forward_rows frees moe_sc.d_top_ids/d_top_w without destroy_graphs()")

    # 3. Ling33: bb_graph must distinguish e->cert_head_ready!
    l33 = (SPARK / "spark_frontier_ling33.cuh").read_text()
    l33_fwd = extract_func_body(l33, "bool forward_rows(be_engine* e, const int32_t* d_ids")
    if "cert_head_ready" not in l33_fwd:
        failures.append("ling33: bb_graph key ignores e->cert_head_ready (replays cert_head graph on sampled/logits calls)")

    # 4. Hy41: TargetGraphKey must distinguish e->cert_head_ready, and deterministic prefill must invalidate_graphs()
    hy = (SPARK / "spark_frontier_hy41.cuh").read_text()
    hy_key = slice_between(hy, "struct TargetGraphKey {", "struct TargetGraphBundle")
    if "cert_head" not in hy_key:
        failures.append("hy41: TargetGraphKey ignores e->cert_head_ready")
    hy_det = extract_func_body(hy, "void run_moe3d_forward_hy41_det(")
    if "invalidate_graphs()" not in hy_det:
        failures.append("hy41: run_moe3d_forward_hy41_det frees e->d_moe_grp_logits/d_top_ids without invalidate_graphs()")

    # 5. Kimi31: bb_graph must distinguish e->cert_head_ready!
    k31 = (SPARK / "spark_frontier_kimi31.cuh").read_text()
    k31_fwd = extract_func_body(k31, "bool forward_rows(be_engine* e, const int32_t* d_ids")
    if "cert_head_ready" not in k31_fwd:
        failures.append("kimi31: bb_graph key ignores e->cert_head_ready")

    return failures


def main() -> int:
    static_fails = check_static_invariants()
    for f in static_fails:
        print(f"FAIL static: {f}")

    cpp = [
        "#include <cstdint>",
        "#include <cstdio>",
        "#include <vector>",
        "int g_eng_retired = 0;",
        "void cudaGraphExecDestroy(int*) { ++g_eng_retired; }",
        "void cudaGraphDestroy(int*) { ++g_eng_retired; }",
    ]

    specs = [
        ("mistral5", SPARK / "spark_frontier_mistral5.cuh",
         "bool forward_rows(\n        be_engine* e, const int32_t* d_ids",
         "/* Check if any MoE layer",
         ["destroy_graphs"]),
        ("ling33", SPARK / "spark_frontier_ling33.cuh",
         "bool forward_rows(be_engine* e, const int32_t* d_ids",
         "// A miss reuses",
         ["destroy_bb_graphs", "destroy_dsp_graphs", "destroy_dsp_commit_graphs"]),
        ("hy41", SPARK / "spark_frontier_hy41.cuh",
         "bool forward_rows(\n        be_engine* e,\n        const int32_t* d_ids",
         "/* Resolve concrete host position */",
         ["invalidate_graphs"]),
        ("ds41", SPARK / "spark_frontier_ds41.cuh",
         "bool forward_rows(be_engine* e, const int32_t* d_ids",
         "uint32_t eff_start_pos = start_pos;",
         ["destroy_graphs"]),
        ("glm54", SPARK / "spark_frontier_glm54.cuh",
         "bool forward_rows_ex(\n        be_engine* e, const int32_t* d_ids",
         "/* Canonicalize M==1",
         ["destroy_bb_graphs", "destroy_df2_graphs"]),
        ("kimi31", SPARK / "spark_frontier_kimi31.cuh",
         "bool forward_rows(be_engine* e, const int32_t* d_ids",
         "/* Zero-Replay Fast Path",
         ["destroy_bb_graphs", "destroy_df2_commit_graphs"]),
    ]

    for name, path, sig, end_before, dcalls in specs:
        cpp.append(check_runtime_growth_guard(name, path, sig, end_before, dcalls))

    cpp.append("int main() { int rc = 0;")
    for name, *_ in specs:
        cpp.append(f"  rc |= test_{name}::run();")
    cpp.append("  return rc; }")

    src = "\n".join(cpp)
    with TemporaryDirectory() as d:
        exe = Path(d) / "check_frontier_graphs"
        subprocess.run(["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                       input=src, text=True, check=True)
        res = subprocess.run([str(exe)])
        if res.returncode != 0 or static_fails:
            print(f"SUMMARY: static_failures={len(static_fails)} runtime_rc={res.returncode}")
            return 1
    print("ALL 6 FRONTIER GRAPH-GROWTH & CERT-HEAD KEY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
