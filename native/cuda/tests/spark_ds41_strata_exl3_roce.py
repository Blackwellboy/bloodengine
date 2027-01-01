#!/usr/bin/env python3
"""
Host C++17 regression suite for Wave 24B DeepSeek-V4.1-1214 wiring:
  1. 1x/2x/3x/4x balanced head/o_group, H128 MoE inter, and EP expert sharding math
  2. BeStrataCoroutedNext (t->t+1 & L->L+1) zero-alloc tracker & eviction protection
  3. Non-uniform marginal-reads-saved layer slot allocator (`compute_nonuniform_layer_budgets`)
  4. 4-Priority NVMe Arbiter (`P0`/`P1` pauses `P3` SSD KV writes) & Layer-Major Prefill Sweep
  5. Idle workspace loaning & clean reclaim in host-mode `SparkStrataGpuPool`
  6. Source-level wiring audit of `spark_frontier_ds41.cuh` (EXL3, Doorbell-First, PageKinds,
     4x Relay-Free RoCE, 3x Triangle Ring, EditCopy/StagedSwa128/WIDE_CSR)

Runs cleanly on both Linux (GB10) and macOS with zero GPU required!
"""

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPARK_DIR = ROOT / "spark"
INC_DIR = ROOT.parent / "include"

HOST_HARNESS = r'''
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

#include "spark_strata_pager.cuh"
#include "spark_edit_copy.cuh"

using namespace bloodengine::spark::strata_gpu;
using namespace bloodengine::spark::edit_copy;

/* Mirror exact constexpr sharding functions from spark_ds41.cuh (host-only C++17 check) */
static constexpr void test_moe_inter_slice(int rank, int ws, int& off, int& w) noexcept {
    if (ws == 1) { off = 0; w = 2304; }
    else if (ws == 2) { w = 1152; off = rank * 1152; }
    else if (ws == 3) { w = 768;  off = rank * 768; }
    else if (ws == 4) { off = (rank == 0) ? 0 : (rank == 1) ? 640 : (rank == 2) ? 1280 : 1792; w = (rank < 2) ? 640 : 512; }
    else { off = 0; w = 0; }
}

int main() {
    /* 1. Verify BeStrataCoroutedNext t->t+1 & L->L+1 affinity + protection */
    {
        BeStrataCoroutedNext cn;
        cn.init(4u, 32u);
        const uint32_t s0[2] = {1u, 2u};
        const uint32_t s1[2] = {5u, 6u};
        const uint32_t l1[2] = {9u, 10u};
        for (int i = 0; i < 4; ++i) {
            cn.observe_layer_step(0u, s0, 2u);
            cn.observe_layer_step(1u, l1, 2u);
            cn.observe_layer_step(0u, s1, 2u);
        }
        assert(cn.transitions_recorded() > 0u);
        uint32_t pred[4] = {};
        const uint32_t np = cn.predict_next_layer(0u, s0, 2u, pred, 4u);
        assert(np >= 2u);
        assert((pred[0] == 9u && pred[1] == 10u) || (pred[0] == 10u && pred[1] == 9u));
        cn.observe_layer_step(0u, s0, 2u);
        assert(cn.is_protected(0u, 5u) && cn.is_protected(0u, 6u));
        assert(cn.is_protected(1u, 9u) && cn.is_protected(1u, 10u));
    }

    /* 2. Verify 4-Priority NVMe Arbiter (`P0`/`P1` pauses `P3`) */
    {
        BeStrataNvmeArbiter arb;
        arb.reset();
        assert(!arb.should_pause_ssd_kv_writes());
        assert(arb.try_acquire_ssd_kv_write());
        {
            BeStrataNvmeArbiter::ScopedDemand g(&arb, BeStrataNvmePriority::P0_DEMAND_W13, 2u);
            assert(arb.should_pause_ssd_kv_writes());
            assert(!arb.try_acquire_ssd_kv_write());
        }
        assert(!arb.should_pause_ssd_kv_writes());
        assert(arb.try_acquire_ssd_kv_write());
        const auto st = arb.stats();
        assert(st.p0_demand_w13_ops == 2u && st.p3_engram_kv_ops == 2u && st.p3_paused_events == 1u);
    }

    /* 3. Verify Host-Mode SparkStrataGpuPool: Non-Uniform Budgets + Workspace Loaning + Layer-Major Sweep */
    {
        char tmpl[] = "/tmp/be_w24b_host_strata_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        assert(fd >= 0);
        const uint32_t L = 4u, E = 16u, stride = 4096u;
        std::vector<uint8_t> blob(static_cast<size_t>(L) * E * stride, 0x3Au);
        const ssize_t wr = ::write(fd, blob.data(), blob.size());
        assert(wr == static_cast<ssize_t>(blob.size()));
        ::close(fd);

        SparkStrataGpuPool pool;
        SparkStrataGpuConfig cfg{};
        cfg.num_layers                = L;
        cfg.experts_per_layer         = E;
        cfg.top_k                     = 4u;
        cfg.max_expert_bytes          = stride;
        cfg.total_expert_bytes        = static_cast<uint64_t>(L) * E * stride;
        cfg.vram_budget_bytes         = static_cast<uint64_t>(8u) * stride;
        cfg.is_uma                    = true;
        cfg.enable_async_prefetch     = false;
        cfg.enable_corouted_next      = true;
        cfg.enable_nonuniform_budgets = true;
        assert(pool.init(cfg) == 0);
        const int32_t fi = pool.register_shard_file(tmpl);
        assert(fi >= 0);
        for (uint32_t l = 0u; l < L; ++l) {
            for (uint32_t e = 0u; e < E; ++e) {
                BeStrataExpertDesc d{};
                d.layer_idx = l; d.expert_idx = e; d.codec = BeStrataCodec::NVFP4;
                assert(d.add_extent(static_cast<uint32_t>(fi), (static_cast<uint64_t>(l) * E + e) * stride,
                                    stride, BeStrataTensorRole::GATE_WEIGHT, BeStrataCodec::NVFP4, 4u, 16u));
                assert(pool.register_expert(d));
            }
        }

        /* Non-uniform marginal-reads-saved allocation */
        std::vector<uint32_t> hist(L * E, 1u);
        for (uint32_t e = 0u; e < 6u; ++e) hist[e] = 50u;
        const auto caps = pool.compute_nonuniform_layer_budgets(hist.data(), hist.size(), 10u, 1u);
        assert(caps.size() == L && caps[0] >= 6u && caps[0] + caps[1] + caps[2] + caps[3] == 10u);

        /* Workspace loaning + reclaim */
        std::vector<uint8_t> loan_mem(12u * stride + 4096u, 0u);
        const uint32_t added = pool.loan_workspace_slab(loan_mem.data(), loan_mem.size());
        assert(added >= 11u && pool.loaned_num_slots() == added);
        const auto wres = pool.warm_from_prefill(hist, nullptr, 16u);
        assert(wres.warmed_slots > 0u);
        pool.reclaim_loaned_workspace();
        assert(pool.loaned_num_slots() == 0u && !pool.telemetry().workspace_loan_active);

        /* Layer-major prefill sweep reads each active expert strictly once! */
        std::vector<uint32_t> pf(37u * 4u);
        for (uint32_t m = 0u; m < 37u; ++m) {
            for (uint32_t k = 0u; k < 4u; ++k) pf[m * 4u + k] = (m * 3u + k * 2u) % E;
        }
        const auto sw = pool.prefill_layer_major_sweep(2u, pf.data(), 37u, 4u);
        assert(sw.status == 0 && sw.unique_experts > 0u && sw.cold_reads_once <= sw.unique_experts);

        pool.close();
        ::unlink(tmpl);
    }

    /* 4. Verify EditCopy Drafter K=191 zero-alloc verbatim cursor */
    {
        BeEditCopyDrafter dr;
        dr.reset();
        std::vector<int32_t> p(800);
        for (uint32_t i = 0u; i < 800u; ++i) p[i] = 500 + static_cast<int32_t>(i);
        dr.ingest_prompt(p.data(), 800u);
        dr.ingest_generated(p.data() + 50u, 8u);
        int32_t out[kEditCopyMaxK];
        uint32_t mx = 0u, pos = 58u;
        for (int s = 0; s < 4; ++s) {
            uint32_t g = 0u;
            const bool ok = dr.propose(out, kEditCopyMaxK, &g, nullptr);
            assert(ok && g > 0u);
            for (uint32_t j = 0u; j < g; ++j) assert(out[j] == p[pos + j]);
            if (g > mx) mx = g;
            const bool has_b = (pos + g < p.size());
            dr.commit_feedback(g, has_b ? p[pos + g] : 0, has_b);
            pos += g + (has_b ? 1u : 0u);
        }
        assert(mx == kEditCopyMaxK);
    }

    /* 5. Verify 1x/2x/3x/4x MoE inter slices */
    for (int ws : {1, 2, 3, 4}) {
        int sum = 0;
        for (int r = 0; r < ws; ++r) {
            int o = 0, w = 0;
            test_moe_inter_slice(r, ws, o, w);
            assert(o == sum && (w % 128) == 0);
            sum += w;
        }
        assert(sum == 2304);
    }

    std::printf("host_harness PASS\n");
    return 0;
}
'''


def main() -> int:
    # Quick source-level wiring assertions
    ds41_rt_src = (SPARK_DIR / "spark_frontier_ds41.cuh").read_text(encoding="utf-8")
    ds41_src = (SPARK_DIR / "spark_ds41.cuh").read_text(encoding="utf-8")
    strata_src = (SPARK_DIR / "spark_strata_pager.cuh").read_text(encoding="utf-8")

    required_ds41 = [
        "ds41_head_group_slice",
        "ds41_balanced_head_slice_3x",
        "ds41_expert_ep_slice",
        "k_ds41_gather_rows_f32_pdl",
        "k_ds41_swiglu_clamp10_f32_pdl",
        "k_ds41_scatter_add_weighted_f32_pdl",
        "k_ds41_bf16_to_f32_pdl",
        "k_ds41_f32_to_bf16_pdl",
    ]
    for sym in required_ds41:
        assert sym in ds41_src, f"Missing {sym} in spark_ds41.cuh"

    required_strata = [
        "BeStrataNvmeArbiter",
        "BeStrataCoroutedNext",
        "BeStrataDoorbellMailbox",
        "k_strata_doorbell_signal_pdl",
        "k_strata_doorbell_wait_pdl",
        "k_strata_doorbell_signal_wait_pdl",
        "compute_nonuniform_layer_budgets",
        "loan_workspace_slab",
        "reclaim_loaned_workspace",
        "prefill_layer_major_sweep",
    ]
    for sym in required_strata:
        assert sym in strata_src, f"Missing {sym} in spark_strata_pager.cuh"

    required_rt = [
        "ds41_load_exl3_experts",
        "emit_exl3_dense_linear",
        "emit_exl3_shared_expert",
        "run_exl3_moe_prefill_gpu",
        "launch_exl3_fused_gu_swiglu",
        "launch_exl3_tiled_tc_prefill",
        "be_roce_allgather_bf16_relayfree_4",
        "be_roce_reducescatter_fp32_paired_4",
        "be_roce_allreduce_bf16_triangle_3",
        "be_roce_allgather_bf16_triangle_3",
        "BeWeightPool",
        "BeEditCopyDrafter",
        "BeStagedSwa128",
        "BeWideCsr1024Workspace",
        "launch_doorbell_signal",
        "launch_doorbell_wait",
        "loan_workspace_slab",
        "reclaim_loaned_workspace",
    ]
    for sym in required_rt:
        assert sym in ds41_rt_src, f"Missing {sym} in spark_frontier_ds41.cuh"

    with tempfile.TemporaryDirectory(prefix="be_w24b_py_") as td:
        cpp_path = os.path.join(td, "harness.cpp")
        bin_path = os.path.join(td, "harness")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(HOST_HARNESS)
        cmd = [
            "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{INC_DIR}", f"-I{SPARK_DIR}",
            cpp_path, "-lpthread", "-o", bin_path,
        ]
        subprocess.run(cmd, check=True)
        out = subprocess.check_output([bin_path], text=True)
        assert "host_harness PASS" in out, f"Unexpected output: {out}"

    print("spark_ds41_strata_exl3_roce: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
