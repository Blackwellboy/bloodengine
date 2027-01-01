#!/usr/bin/env python3
"""
Host C++17 regression suite for Wave 22 Stego-1.0 / Qwen4:
  1. Rule-0 BeAdaptiveSpecController uncapped ladder, rolling AR calibration & refresh,
     CostPrior zero-ramp prewarm, and vocab-scaled confidence threshold.
  2. PromptLookupRing: empty-prompt gate, 16>8>4-gram verbatim copy, 32K ring wrap,
     and neural-confidence merge guard.
  3. Sibling `*-ple-*.gguf` discovery (`q4_discover_sibling_ple_ggufs`):
     BF16 > F16 > Q8_0 priority, case-insensitive matching, ignoring `*-imatrix*.gguf`,
     `*.part`, `*.tmp`, dotfiles (`._*`), and main model file.
  4. `mtp.mtp_mode` (`"disabled"` vs `"preserved_enabled"`) + standalone `mtp4.safetensors`
     dedup in `spark_frontier_qwen4.cuh`.
  5. `BeYTreePlan` topology validation, ancestor masks, duplicate sibling rejection,
     and 0-ULP greedy + fixed-seed T=0.7 Gumbel-Max tree verification vs Pure AR.
"""

import os
import pathlib
import subprocess
import sys
import tempfile


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
QWEN4_CUH = REPO_ROOT / "native" / "cuda" / "spark" / "spark_qwen4.cuh"
FRONTIER_CUH = REPO_ROOT / "native" / "cuda" / "spark" / "spark_frontier_qwen4.cuh"
MTP_CUH = REPO_ROOT / "native" / "cuda" / "spark" / "spark_mtp_proxy_tree.cuh"


def extract_between(text: str, start_marker: str, end_marker: str) -> str:
    i = text.find(start_marker)
    if i < 0:
        raise RuntimeError(f"start marker not found: {start_marker!r}")
    j = text.find(end_marker, i + len(start_marker))
    if j < 0:
        raise RuntimeError(f"end marker not found: {end_marker!r}")
    return text[i:j]


def build_and_run_host_tests() -> None:
    q4_src = QWEN4_CUH.read_text(encoding="utf-8")
    mtp_src = MTP_CUH.read_text(encoding="utf-8")
    fr_src = FRONTIER_CUH.read_text(encoding="utf-8")

    # Verify static source-level invariants in spark_frontier_qwen4.cuh
    assert "q4_discover_sibling_ple_ggufs" in fr_src, "spark_frontier_qwen4.cuh must call q4_discover_sibling_ple_ggufs"
    assert "q4_parse_mtp_mode" in fr_src, "spark_frontier_qwen4.cuh must call q4_parse_mtp_mode"
    assert "mtp4.safetensors" in fr_src, "spark_frontier_qwen4.cuh must handle standalone mtp4.safetensors"
    assert "launch_q4_fused_router_topk_pdl" in fr_src, "spark_frontier_qwen4.cuh must wire 1-launch fused router"
    assert "prewarm_specdec" in fr_src, "spark_frontier_qwen4.cuh must wire zero-ramp load-time prewarm"
    assert "forward_ytree_verify" in fr_src and "commit_ytree_winning_path" in fr_src, (
        "spark_frontier_qwen4.cuh must wire single-forward Y-Tree verify & in-place commit"
    )

    # Extract host-pure helpers directly from spark_qwen4.cuh (Section 7) and spark_mtp_proxy_tree.cuh
    sec7 = extract_between(
        q4_src,
        "/* ============================================================================\n"
        " * 7. Hardened Sibling PLE Sidecar Discovery",
        "/* ============================================================================\n"
        " * Wave 26C: Blackwell BF16 Tensor-Core Sparse QSA Attention Prefill",
    )
    prompt_and_ctrl = extract_between(
        mtp_src,
        "/* ============================================================================\n"
        " * 2. PromptLookupRing",
        "/* ----------------------------------------------------------------------------\n"
        " * 4A. Tree Split-Half RoPE",
    )

    cpp_code = f"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace bloodengine::spark::mtp {{
struct BeMtpProxy2Head {{
    static float vocab_scaled_conf_thresh(uint32_t vocab_size, float base_thresh = 0.25f) {{
        const double v = static_cast<double>(vocab_size > 32000u ? vocab_size : 32000u);
        const double scale = std::log(32000.0) / std::log(v);
        const double t = static_cast<double>(base_thresh) * scale;
        return static_cast<float>(std::max(0.05, std::min(0.65, t)));
    }}
}};
{prompt_and_ctrl}
}} // namespace bloodengine::spark::mtp

namespace bloodengine::spark::qwen4 {{
{sec7}
}} // namespace bloodengine::spark::qwen4

using namespace bloodengine::spark::mtp;
using namespace bloodengine::spark::qwen4;

static void touch_file(const std::string& p) {{
    std::ofstream ofs(p, std::ios::binary);
    ofs << "gguf";
}}

int main(int argc, char** argv) {{
    assert(argc >= 2);
    const std::string tmpdir = argv[1];

    /* 1. Sibling PLE discovery edge cases */
    const std::string main_gguf = tmpdir + "/Stego-1.0-preview-Q4_K_M.gguf";
    const std::vector<std::string> dir_files = {{
        "Stego-1.0-preview-Q4_K_M.gguf",
        "Stego-1.0-preview-PLE-Q8_0.gguf",
        "Stego-1.0-preview-ple-F16.GGUF",
        "Stego-1.0-preview-ple-BF16.gguf",
        "Stego-1.0-preview-ple-imatrix.gguf",
        "Stego-1.0-preview-imatrix.gguf",
        "Stego-1.0-preview-ple-bf16.gguf.part",
        "Stego-1.0-preview-ple-bf16.gguf.tmp",
        "Stego-1.0-preview-ple-bf16.gguf.incomplete",
        "._Stego-1.0-preview-ple-bf16.gguf",
        ".hidden-ple-bf16.gguf"
    }};
    for (const auto& fn : dir_files) touch_file(tmpdir + "/" + fn);

    auto found = q4_discover_sibling_ple_ggufs(dir_files, tmpdir, main_gguf);
    assert(found.size() == 3u);
    assert(found[0].find("ple-BF16.gguf") != std::string::npos);
    assert(found[1].find("ple-F16.GGUF") != std::string::npos);
    assert(found[2].find("PLE-Q8_0.gguf") != std::string::npos);

    /* 2. mtp.mtp_mode parsing */
    assert(q4_parse_mtp_mode("disabled") == false);
    assert(q4_parse_mtp_mode("DISABLED") == false);
    assert(q4_parse_mtp_mode("off") == false);
    assert(q4_parse_mtp_mode("none") == false);
    assert(q4_parse_mtp_mode("0") == false);
    assert(q4_parse_mtp_mode("preserved_enabled") == true);
    assert(q4_parse_mtp_mode("enabled") == true);
    assert(q4_parse_mtp_mode("") == true);

    /* 3. Rule-0 BeAdaptiveSpecController uncapped ladder + CostPrior + refresh */
    BeAdaptiveSpecController ctrl{{}};
    ctrl.seed_from_config(1u, 1u);
    ctrl.reset_request(248320u);
    for (uint32_t i = 0u; i < 20u; ++i) {{
        auto d = ctrl.choose(512u, true);
        assert(d.use_ar_probe);
        ctrl.observe_ar(12.0);
    }}
    uint32_t max_d_seen = 0u;
    bool saw_refresh = false;
    for (uint32_t s = 0u; s < 120u; ++s) {{
        auto d = ctrl.choose(512u, true);
        if (d.use_ar_probe) {{
            if (s > 10u) saw_refresh = true;
            ctrl.observe_ar(12.0);
            continue;
        }}
        max_d_seen = std::max(max_d_seen, d.draft_depth);
        assert(d.verify_width == 1u + d.draft_depth + d.tree_branches);
        assert(d.verify_width <= 16u);
        ctrl.observe_spec_step(d.draft_depth, d.verify_width, d.draft_depth, false,
                               0.65 * d.draft_depth, 12.0 * (1.0 + 0.015 * (d.verify_width - 1u)));
    }}
    assert(max_d_seen >= 10u);
    assert(saw_refresh);

    /* Zero-ramp CostPrior */
    BeAdaptiveSpecController warm{{}};
    warm.seed_from_config(2u, 1u);
    double vp[17]{{}};
    for (uint32_t w = 2u; w <= 16u; ++w) vp[w] = 10.0 * (1.0 + 0.02 * (w - 1u));
    warm.seed_cost_prior(10.0, 0.7, vp, 16u);
    warm.reset_request(248320u);
    auto d0 = warm.choose(128u, true);
    assert(!d0.use_ar_probe && d0.draft_depth >= 1u);

    /* 4. PromptLookupRing: empty-prompt gate + 32K wrap + neural-confidence merge guard */
    PromptLookupRing ring{{}};
    ring.reset();
    for (int32_t i = 0; i < 64; ++i) ring.push_token(i % 8);
    assert(!ring.enabled());

    std::vector<int32_t> long_p;
    long_p.reserve(34000u);
    for (int32_t i = 0; i < 33000; ++i) long_p.push_back(100000 + i);
    /* Inject a 4-gram and an 8-gram at recent positions within 32K window */
    for (int32_t i = 0; i < 12; ++i) long_p.push_back(500 + i); /* 500..511 */
    for (int32_t i = 0; i < 50; ++i) long_p.push_back(9000 + i);
    for (int32_t i = 0; i < 8; ++i)  long_p.push_back(500 + i); /* tail 500..507 -> expects 508..511 */
    ring.ingest_prompt(long_p.data(), static_cast<uint32_t>(long_p.size()));
    int32_t ext[8]{{}};
    const uint32_t n_ext = ring.propose_extension(ext, 8u);
    assert(n_ext >= 4u && ext[0] == 508 && ext[3] == 511);
    assert(!ring.allow_spine_merge(42, 0.90f, 508));
    assert(ring.allow_spine_merge(42, 0.40f, 508));
    assert(ring.allow_spine_merge(508, 0.95f, 508));

    /* 5. BeYTreePlan topology + duplicate sibling rejection + greedy & fixed-seed sampled verification */
    BeYTreePlan plan{{}};
    const int32_t spine[4] = {{ 10, 20, 30, 40 }};
    const int32_t alt[4]   = {{ 11, 21, 31, 41 }};
    const float   marg[4]  = {{ 2.0f, 0.1f, 0.5f, 3.0f }};
    plan.build_ytree(5, spine, alt, marg, 4u, 2u);
    assert(plan.num_nodes == 7u && plan.validate());
    /* Duplicate sibling under root (10 already exists) MUST be rejected! */
    assert(plan.add_child(0, 10) == -1);
    /* Node 5 should be alt[1]=21 under spine[0] (node 1) because marg[1]=0.1 is smallest! */
    assert(plan.parent[5] == 1 && plan.token_ids[5] == 21);
    assert(plan.ancestor_mask[5] == ((1u << 0u) | (1u << 1u) | (1u << 5u)));

    /* Greedy rescue on branch node 5 */
    int32_t argmax[7] = {{ 10, 21, 99, 99, 99, 77, 99 }};
    auto win_g = verify_ytree_greedy(plan, argmax);
    assert(win_g.accepted_drafts == 2u);
    assert(win_g.won_via_branch == true);
    assert(win_g.win_tail_node == 5u);
    assert(win_g.path_len == 3u && win_g.path_nodes[0] == 0u && win_g.path_nodes[1] == 1u && win_g.path_nodes[2] == 5u);
    assert(win_g.emitted_count == 3u && win_g.emitted_toks[0] == 10 && win_g.emitted_toks[1] == 21 && win_g.emitted_toks[2] == 77);

    /* Fixed-seed sampled Gumbel-Max parity: AR step-by-step == Y-Tree */
    constexpr uint32_t V_SM = 64u;
    std::vector<float> logits(plan.num_nodes * V_SM, -2.0f);
    /* Node 0 favors 10, Node 1 favors 21 (branch!), Node 5 favors 55 */
    logits[0u * V_SM + 10u] = 8.0f;
    logits[1u * V_SM + 21u] = 8.0f;
    logits[5u * V_SM + 55u] = 8.0f;
    const uint64_t seed = 123456789ULL;
    const uint32_t sp0  = 137u;
    auto win_s = verify_ytree_sampled_gumbel(plan, logits.data(), V_SM, sp0, 0.7f, seed);
    const int32_t ar0 = sample_gumbel_max_exact(&logits[0u * V_SM], V_SM, 0.7f, seed, sp0 + 0u);
    const int32_t ar1 = sample_gumbel_max_exact(&logits[1u * V_SM], V_SM, 0.7f, seed, sp0 + 1u);
    const int32_t ar2 = sample_gumbel_max_exact(&logits[5u * V_SM], V_SM, 0.7f, seed, sp0 + 2u);
    assert(ar0 == 10 && ar1 == 21 && ar2 == 55);
    assert(win_s.emitted_count == 3u && win_s.emitted_toks[0] == ar0 &&
           win_s.emitted_toks[1] == ar1 && win_s.emitted_toks[2] == ar2);
    assert(win_s.won_via_branch == true);

    printf("ALL HOST TESTS PASSED: PLE discovery (3/3 BF16>F16>Q8_0), mtp_mode, Rule-0 peak_d=%u, "
           "PromptLookupRing 32K, Y-Tree greedy & T=0.7 sampled 0-ULP!\\n", max_d_seen);
    return 0;
}}
"""

    with tempfile.TemporaryDirectory(prefix="be_w22_host_") as td:
        src_path = pathlib.Path(td) / "test_host.cpp"
        bin_path = pathlib.Path(td) / "test_host"
        ple_dir = pathlib.Path(td) / "ple_case"
        ple_dir.mkdir(parents=True, exist_ok=True)
        src_path.write_text(cpp_code, encoding="utf-8")

        cxx = os.environ.get("CXX", "c++")
        cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)]
        subprocess.run(cmd, check=True)
        res = subprocess.run([str(bin_path), str(ple_dir)], capture_output=True, text=True)
        if res.returncode != 0:
            print("STDOUT:", res.stdout)
            print("STDERR:", res.stderr, file=sys.stderr)
            sys.exit(res.returncode)
        print(res.stdout.strip())


if __name__ == "__main__":
    build_and_run_host_tests()
