# 02 — NVIDIA DGX Spark GB10 (`sm_121a`) 1× / 2× / 4× CUDA Speedup Backlog

## Target Silicon Rooflines (GB10: 48 SMs, 24 MiB L2, 128 GiB LPDDR5X 273 GB/s, 203 TFLOPS FP8 / 386 TFLOPS NVFP4)

| Workload | Target 1× Spark (`TP=1`) | Target 2× Spark (`TP=2`) | Target 4× Spark (`TP=4`) |
|---|---:|---:|---:|
| `Muse-Glimmer-30B` (`JANG_4M` / `JANGH2`) Cold Prefill | **2,000–3,000+ pp/s** | **4,000–5,500+ pp/s** | **8,000+ pp/s** |
| `Muse-Glimmer-30B` (`JANG_4M` / `JANGH2`) AR / `DFlash2` (`0-ULP`) | **15.4–17.5 / 75+ tok/s** | **26.1+ / 118+ tok/s** | **155+ tok/s** |
| `Hy4.1-Flash-Cyber-NVFP4` Cold Prefill (4K–32K) | **2,700–2,900+ pp/s** | **5,400+ pp/s** | **10,000+ pp/s** |
| `Hy4.1-Flash-Cyber-NVFP4` AR / `DFly2.1+SAM` (`0-ULP`) | **22.4+ / 31–57 tok/s** | **38.5+ / 53–120 tok/s** | **70+ / 200+ tok/s** |
| `DeepSeek-V4.1` / `Ling-3.3` / `GLM-5.4` Cold Prefill | **2,500–4,000+ pp/s** | **5,000–8,000+ pp/s** | **16,000+ pp/s** |
| Continuous Batching (`B = 4 / 8 / 16 / 32`) | **50–100+ tok/s** | **88–205+ tok/s** | **440+ tok/s** |
| Exact Prompt Replay TTFT | **`< 0.5 ms`** | **`< 0.5 ms`** | **`< 0.5 ms`** |

---

## Phase 1 — Unify the 4 Islands & Foundation Pipeline (`2×` Baseline Win)

- [ ] **Collapse Disconnected CUDA Islands into One Unified Engine (`be_cuda_engine`):** Wire `native/cuda/blackwell/blackwell_kernels.cuh` megakernels directly into the live Spark engine parameterized by `SkuProfile` (`GB10_48SM_24L2_UMA`, `RTXPRO_188SM_96L2_GDDR7`, `GB300_152SM_128L2_HBM3E`) so `sm_121a`, `sm_120a`, and `sm_103a` share one production forward path.
- [ ] **BF16 Activation Pipeline Everywhere:** Convert `spark_engine.cu` scratch/activation pipeline from FP32 to native `BF16` (keeping FP32 accumulation inside kernels), cutting activation DRAM traffic 2×, eliminating `k_eng_f32_to_bf16_pad`, and feeding `blackwell_kernels.cuh`, MXFP8/NVFP4 Tensor Cores, and fused BF16 RoCE AllReduce directly.
- [ ] **Monolithic 4K-Aligned Weight Arenas + GB10 Fast-Page UMA Decoy Drain + Pinned Host I/O:** Replace 10,000+ `cudaMalloc` calls with 1–2 contiguous `O_DIRECT` parallel arenas (`7–9 GB/s` load), add zero-root buddy-allocator fast-page placement (`+10–11%` decode BW on GB10 UMA), reclaim temporary BF16 weights after runtime MXFP8/INT4-g32 shadow build, and allocate all per-step H2D/D2H buffers with `cudaHostAlloc`.

## Phase 2 — Single-Stream Decode, Verify Megakernels & Certified LM Head (`2×–4×` Decode)

- [ ] **Kill Every Mid-Forward Host Sync (Zero `cudaStreamSynchronize` / D2H in Forward):** Eliminate the generic per-token CPU MoE fallback (`24,576` syncs/chunk on 48L!) with 100% GPU-resident zero-sync `M=1` and `M=2..16` MoE kernels across NVFP4 (1-pass 0%-idle sub-warp), MXFP4 (contiguous warp-burst `247 GB/s`), JANGH2/JANGT (`float4` bank-free SMEM), MXFP8, Affine, and GGUF; fuse shared expert + `shared_expert_gate`.
- [ ] **DP4A / Block-Scaled Quantized GEMV & `BM=16` Small-M TC:** Build runtime Block-32 MXFP8 / INT4-g32 (FP8 scales) shadows for dense BF16 weights; use branchless PRMT + `__dp4a` for `M <= 8` and exact `BM=16` TC (`m16n8k32.s8` / `m16n8k16.bf16`) for `M=9..16`; template `MT ∈ {1,2,4,8,16}` with identical reduction tree (`0-ULP`).
- [ ] **`0-ULP` Certified INT8-g32 / INT4-g32 Shortlist LM Head:** Exact Cauchy-Schwarz upper-bound pruning evaluating full BF16 on only `~2–16` surviving vocab rows (`3×–5×` faster LM head, `-3 to -5 ms/tok`, bit-identical `0-ULP`!); vocab-shard LM head on `TP > 1` with 8B GPU-direct RDMA argmax AllGather.
- [ ] **Vertical Sublayer Megakernels + PDL (`BE_PDL_ENTRY()` + `BE_PDL_TAIL()`):**
  - Fused `ResidualAdd + RMSNorm [+ Dynamic FP8 Quantize]` (`-2` DRAM trips/sublayer).
  - Fused horizontal `QKV` (`split5`) + 1-launch `QK-Norm + precomputed-inv_freq RoPE + FP8/Q8 KV append`.
  - Fused `Gate + Up + SwiGLU [+ FP8 Quantize]` (zero intermediate `gate`/`up`/`mid` buffers).
  - 2-launch ping-pong `mHC` / 1-launch `Super-iHC` + 3-launch collapsed MoE (`router_topk_plan8` -> `gate_up_silu_shared` -> `down_combine_residual`).
- [ ] **8-Warp Balanced Split-KV SDPA + Absorbed MLA + DSA/CSA2 Indexers:** Replace 1-warp scalar `k_eng_sdpa_*` with balanced 8-warp Split-KV SDPA (`HD ∈ {64,128,256}`); implement Absorbed MLA (`[512+64]` latent KV + paged FP4 MLA KV `906 B/tok` for 1M context in `906 MiB`!) and compressed DSA/CSA2 top-512 radix indexers.
- [ ] **Distributed CUDA Graphs (`TP=1/2/4`, `M=1..16`, `B=2..32`):** Parameterize via GPU `GraphStepMeta` (`prev_len`, `rope_pos`, `rope_delta`, indexer bounds); split graphs cleanly only around SSD Engram reads.

## Phase 3 — Cold Prefill Roofline (`5×–15×` Speedup)

- [ ] **Native Blackwell Quantized Tensor Core Prefill (Zero DRAM BF16 Bounce!):**
  - `MXFP8 QMMA.SF` (`m16n8k32.kind::mxf8f6f4.ue8m0`, `BM=256`, `128×4` swizzled scales -> `208 TFLOPS` on GB10).
  - `NVFP4 OMMA.SF` (`m16n8k64.kind::mxf4nvf4.ue4m3` -> `386 TFLOPS` on GB10 via `cuBLASLt 13.11` or double-buffered `cp.async.cg.16` + XOR-swizzled SMEM + `ldmatrix`).
  - Row-Scaled `FP8 E4M3` `cuBLASLt` (`203 TFLOPS`) + 3-slot L2-pinned async `deq_stream` + fused `SwiGLU -> FP8` & `RMSNorm -> FP8` for Affine/JANG/GGUF/EXL3.
  - Hardware 2D TMA (`CUtensorMap` + `mbarrier`) + side-by-side `libcublasLt 13.11` auto-detection (`+12–28.8%` free GEMM speedup) + Rank-0 deterministic `REDUCTION_SCHEME_NONE` autotune consensus.
  - Raise prefill chunks from `512` to `4,096–16,384` tokens with phase-aliased scratch.
- [ ] **100% GPU-Driven Grouped Sorted TC MoE Prefill:** Zero host syncs; `k_nvfp4_moe_tc_256x64` / persistent-SMEM `down` + `red.relaxed.gpu.global.add.v4.f32`, `k_jangt_pf_e4m3_tc`, `k_jang_moe_prefill_tc`.
- [ ] **TC FlashAttention + `2-CTA/SM` FP8 Sparse FlashMLA + L2-Striped 2-Phase TC WY GDN/KDA:** Double-buffered `cp.async` + `ldmatrix` BF16 TC FlashAttention (`GQA-16/8/4`), unabsorbed BF16 TC SWA, `2-CTA/SM` `47.2 KiB` FP8 FlashMLA, L2-striped (`<= 16 MiB` records on GB10) 2-phase `m16n8k16` WY GDN + Ozaki 3-pass `BF16-HiLo` KDA with fused `Conv1D + SiLU` & gated output RMSNorm.
- [ ] **Sequence-Parallel DP-Prefill (`TP=2/4`) + Ulysses-4 / `DCP=4`:** Zero attention AllReduces in prefill; overlap SWA boundary shifts + `976 B/tok` packed NVFP4/FP8 MoE AllGather + MXFP8 ReduceScatter on high-priority `comm_stream_`.

## Phase 4 — Lock-Free RoCEv2 (`TP=2/4`) & Persistent `io_uring` Engram

- [ ] **Production ConnectX-7 RoCEv2 (`TP=2` 400 GbE dual-rail & `TP=4` 800 GbE 2-hop ring):** Wire fixed `be_roce_allreduce_rmsnorm_{bf16,fp8}` directly into `spark_engine.cu` (replacing FP32 AR); add `kDualRailMinBytes = 16384`, idle-backoff `proxy_loop`, concurrent CW+CCW Hop-1 polling, TP=4 relay-first `P=2/4` pipelining, GPU-direct MXFP8 `ReduceScatter`/`AllGather`, 8B RDMA argmax, `64×256B` inline RDMA control mailbox (`~30 µs`), `Tp4Guard` peer watchdog, and `active_mtu=4096` / `packet_seq_err=0` telemetry.
- [ ] **Live Persistent `io_uring` Engram:** Wire `be_engram.h` + persistent `be_dio_ring_t` (`READ_FIXED`, `STATX_DIOALIGN` 512B reads = 8× less read amp!), 64-shard zero-malloc LRU (`6–10 GiB`), `MemAvailable` auto RAM-residency, cross-chunk async prefetch behind preceding layers, and early L1/L14 RoCE scatter.
- [ ] **Clock/Thermal Guard:** Log active SM clocks (catching GB10 `611 MHz` `rtcsync` latch!), GPU temps, and power on every benchmark run.
