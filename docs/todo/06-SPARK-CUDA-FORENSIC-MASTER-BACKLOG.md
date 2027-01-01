# 06 — DGX Spark / CUDA Exhaustive Multi-Week Forensic Backlog (Parity & Beyond)

> **Scope:** Exhaustive, line-by-line engineering roadmap for BloodEngine's CUDA / `1× / 2× / 3× / 4×` NVIDIA DGX Spark (`GB10`, `sm_121a`/`sm_121f`) + Blackwell (`sm_100f`/`sm_103f`/`sm_120f`) stack, synthesized from:
> 1. Full forensic audit of `janght-cuda` `v1.5.0` (**1,030 commits**, **115 optimization waves**, **all 527 PRs `#1..#529`** including 14 open PRs, across all 7 engines: `muse`, `hy41`, `ling33`, `ds41j`, `glm54`, `kimi`, `ergo`).
> 2. Full forensic audit of `trex` CUDA/Strata (**5,015 commits** across both `main` and Waves S51–S54 + Dec 30–31 commits: Strata 3-tier W-TinyLFU/GDSF SSD expert offloading, `LookaheadRouter`, `gpu_resolve`, Prefix Cache Manifest v5 4K-delta chains, O(1) hybrid checkpoint ladder, universal codec kernels).
> 3. Strictly clean-room architectural study (concepts & math only, zero code copied) of `dsv41-serve` / `sparknet` / `dgx-spark-memory-saver` and `ALDRISE V5.8.5–V8.1` / `DSV41 V2/V2.1`.
> 4. Full Blood (`v0.0.28`) zero-alloc, `Arena`, `SoA`, `linear struct`, SIMD, and C ABI v2 control-plane audit across `pkg/cuda_spark/`, `pkg/runtime/`, `pkg/serve/`, and `pkg/cli/`.

---

## 1. Ground-Truth 7-Engine Scorecard (Spark `sm_121a` — Targets to Match & Beat)

| Engine / Family | Reference Benchmark (`1× / 2× / 3× / 4×` Spark) | BloodEngine Spark Baseline (`07516f8` + W11D) | Concrete Gap to Beat |
|---|---|---|---|
| **`muse`** (`Muse-Glimmer-1.5-30B`) | `4× 4M`: AR `31.18`, PF `5,726`, `T=0` DFlash2 `160.2` (`T=1.0: 75.2`); `H2`: AR `37.51`, DFlash2 `158.2` | `4× 4M`: AR **`39.70`**, PF **`5,566–5,900`**, `T=0` DFlash2 **`196.1–339.6`**; `H2`: AR **`55.72`**, DFlash2 **`408.8`** (+ native GGUF & EXL3) | **BE WINS `T=0` CORE**; add `T=1.0` stochastic DFlash2 + Top-2 Tree Fork CTAs + PR `#361/#433/#147/#468` + Blood 4-door HTTP |
| **`hy41`** (`Hy4.1-Flash` NVFP4 / JANGH2) | `2×`: AR `38.65–38.79` (`T=0.9: 36.85`), PF `4,925–5,428`, DFly `53.3/54.6/120.1`, Replay `<0.5 ms`, `B=16: 205.6`, 27L VL `93.14`; `1×`: AR `22.41`, `JANGH2: 24.91` | `2×`: AR `37.59`, PF `4,126–4,826`, DFly `47.5/85.5/95.3`; `1×`: AR **`22.49`**, `JANGH2: 22.54` | Add Waves H3–H5 (XOR-swizzled `BN=64` FP4 MoE, `BN=64` 32H FP8 FlashMLA, `HY41_DFLY_MONO` + Cauchy-Schwarz `lc_out`, `<0.5 ms` replay, `C=1..16` batch, 27L ViT + 3D M-RoPE, 16-wt JANGH `#216`, `#68/#118/#215/#464/#475`) |
| **`ling33`** (`Ling-3.3-Flash` JANGT1.5 / 3.0 / Cyber-NVFP4) | `1× 1.5`: AR `11.96`, PF `1,133`, DSpark `22.5/24.9`, `C=4: 35.5`; `2× 3.0`: AR `19.76`, PF `1,724–1,738`, `C=8: 71.5`, Replay `2.01 ms` | `1× 1.5`: AR `9.44`, PF `468.3`, DSpark `18.18`; **`3×` Open-Chain**: AR **`20.66`**, PF `953`, DSpark **`56.74`** (`98.1%` acc); `Cyber-NVFP4` live `4×` next | Replace FP16 HMMA MoE with 3-bucket MXFP8 `qmma_sf` + fused SwiGLU→FWHT-H32→MXFP8, FP32→BF16 acts, whole-tile `uint4` JANGT/JANGH, Cert-INT4 LM head, uncap `max_k=4`, `C=4/8` 2-bank KDA batching |
| **`ds41j`** (`DeepSeek-V4.1-Flash-1214`) | `1× 1.4`: AR `37.73`, PF `3,963–4,813`, DSpark `52–92.4` (`220` SAM), `B=32: 276.4`; `4×`: AR `65.35`, PF `14.4–20.3K`, `B=32: 435` | `1× 1.4`: AR `21.44` (`22.51` 1-G), PF `1,333`, DSpark `30.8–38.8` (`0-ULP` PASS, live `190 GiB` NVMe Engram) | Add `INT4-g32` dense decode shadows, zero-drift `BM=256` MXFP8 + 2D TMA prefill, Cert/Affine-TC LM head, `2×/4×` TP + `B=32` batch, Y-Tree/SkeletonSam, 32L ViT, `#57/#61/#62/#73/#77` |
| **`glm54`** (`GLM-5.4-NVFP4`, 106 eff L) | `4×`: AR `23.40` (`DCP=4: 20.67`), DFlash2 `44.5–92.3`, PF `1,080–1,243`, `DCP=4` `0.79 GiB` @ 32K, Replay `1.75–2.19 ms`, 24L ViT | Wired & FP64-verified (`30/30` 0-spill, `33/33` PASS) + W11D UMA diet (`-15.7 GiB`) & 8-thread loader | Replace `BM=96` FP16 HMMA with `256×64` NVFP4 W4A4 (`2 CTAs/SM`), fused `sh_down+i32` PIPE-4 MXFP8 AR (`red 83.5→0.1 ms`), `DCP=4` zero-dup KV, Ulysses-4 64H FP8 FlashMLA, INT6-G32 DFlash2 |
| **`kimi`** (`Kimi-K3.1-Pro`, 93L `896E`) | `4×`: AR `15.98`, DFlash2+SAM `23.2–50.1`, `B=4: 66.8`, PF `642 (2K) / 529 (38K) / 350 (1M)`, `DCP=4` 1M KV, Replay `2.39 ms`, `MoonViT-V2` | Wired & FP64-verified (`42/42` 0-spill, `51/51` PASS) + W11D UMA diet & 8-thread loader | **FIX P0 PREFILL CLIFF (`spark_frontier_kimi31.cuh:2923` `chunk_m=16` ungrouped GEMV!)** -> grouped SMEM-staged FP8/NVFP4 TC prefill + `DCP=4` 1M KV + `W8A16-BF16` shadows + Cert-256 LM head + `max_k=8` |
| **`ergo`** (`Ergo-1.1T-JANGHT3.0`) | `4×`: AR `27.2`, DSpark+SAM `32–110.6`, `B=4: 130.2`, PF `2,051 (16K) / 836 (1M)`, 1M KV `8.12 GiB`, `8.6 s` load (`49.2 GB/s`) | Not yet implemented | Clean-room `ErgoRuntime` (ReLU² L0 sparse compaction, 512B INT4-g32 TC, 8/8-warp Global FP8 w/ page bboxes, `K<=24` DSpark, NVFP4 wire collectives) |
| **`Qwen4-35B-A3B` (`1×` Spark Clean-Room Stretch)** | Disaggregated NVFP4 PF + OSAQ asymmetric trellis decode + 4× DSpark-24 PoE SRAM tree + 1M ctx (`39.1 GiB`) | `1×` `JANGHT2.3`: AR `62.3`, MTP `75.6` (`4/4` formats `0-ULP` PASS) | Disaggregated prefill/decode layouts, OSAQ-295 (`K5/K6` gate/up + `K6/K7` down), multi-specialist PoE SRAM tree, phase-adaptive `Top-K`, 1M dense state |

---

## 2. Priority P0 — Critical Correctness, Stability & `2×–260×` Cliffs

### P0-A. Prefix Caching 2.0 (Pure SSD Terminal-Wait 4K-Delta + Optional RAM Tier + SpecDec-on-Hit + Multi-Turn Hygiene)
- [ ] **P0-PC1 — Enable SpecDec on Prefix Hits (`spark_engine.cu:7408`):** Remove the `&& (start_pos == 0u)` kill switch on `use_df2` / `DFly2.1` / `DSpark` / `MTP`; persist & restore drafter KV ring (`df2_kv_len`, SWA ring, target tap tail) alongside backbone KV checkpoints so multi-turn agentic cache hits run at full SpecDec speed instead of dropping back to `1×` AR!
- [ ] **P0-PC2 — Longest-Prefix Partial Match + `4K`-Delta SSD Chains (`spark_engine.cu:7209`, `be_ssd_cache.h`):** Replace exact-only `seq = prompt_len - 1` flat whole-KV rewrites with Manifest v5 **4K-delta incremental chains** (`MAX_DEPTH=64` automatic rebase) saved on every tool-call / terminal-wait boundary, enabling `O(delta)` writes and partial prefix hits whenever a tool output appends tokens.
- [ ] **P0-PC3 — `260.5×` GB10 DtoH Prefault Fix (`MADV_HUGEPAGE + MADV_POPULATE_WRITE`):** Prefault every staging buffer before GPU->Host KV/state copy (`trex` S47C proved unprefaulted GB10 DtoH degrades `23.6 ms -> 6,156.8 ms`!).
- [ ] **P0-PC4 — Zero-RAM-Explosion Pure SSD Cap + Strict Oldest-LRU Eviction:** Enforce `O_DIRECT` + `POSIX_FADV_DONTNEED` (`0.0 MiB` page-cache Δ), 8-reader BLAKE3 `io_uring` restore (`6.10 GB/s`), async `ssd_write_behind` with pending-lease pinning, and O(1) off-lock `.evict.rm` background `EvictReaper` so pure SSD mode NEVER grows RAM past model weight size across 100+ turns.
- [ ] **P0-PC5 — O(1) Hybrid/Recurrent Checkpoint Ladder (`KDA`/`GDN`/`SWA`/`mHC`/`PLE`/`MLA`/`DSA`):** Remove `BE_ERR_UNAVAILABLE` on recurrent layers in `be_engine_save_kv_ssd`; snapshot recurrent state at power-of-2 / `>=16K` stride ladder (`[1,2,4,8,16,32]`, max 16 checkpoints) + `written_len` SWA-aware checkpoints + `< 0.5–2 ms` `PromptReplayAnchor` (`final_norm_h` + `exact_replay_greedy_tok`, never `lim - 1` truncating exact replays).
- [ ] **P0-PC6 — Thinking-Strip Immunity, VL Media Skip & Optional Strict UMA RAM Cache Tier:** Implement `BoundaryMemo` (`VerifiedHashes` + `pre_final_user_boundary` + reasoning salt + inline `<system-reminder>` stability), chronological `media_prefix_digests_for_spans` + `512 MiB` `ItemEmbedCache` (`196 ms -> 0.007 ms`) + `supports_media()` gate, and optional RAM prefix tier (`--ram-cache-mb`, GB10 UMA auto-budget `819 MiB` / `160` checkpoints / `4 GiB` pressure floor / `0` host pinning / `ReadProvenance` + `MemAvailable` sizing `#218/#363`, standalone system-prompt caching `#239`).

### P0-B. Strata 3-Tier SSD Expert Offloading & Streaming + `LookaheadRouter` + `gpu_resolve` (All 10 Quant Codecs!)
- [ ] **P0-ST1 — Wire `BE_EXPERT_OFFLOAD` / `--expert-offload` / `--expert-ram-gb` / `--expert-ssd-dir` / `--expert-lookahead` (`be_infer_cli.cpp:132-135` -> `spark_engine.cu` + `spark_io_uring.c`):** Currently 0% implemented in C++/CUDA!
- [ ] **P0-ST2 — Format-Agnostic Byte-Extent Expert Slabs Across ALL 10 Codecs:** Support GGUF (`Q2_K..Q8_0`, `IQ1..IQ4`), EXL3 (`.trellis`), JANG/Affine (`2..8b`), JANGH/JANGH2, JANGT (incl. ragged L12 V2), NVFP4, MXFP4, MXFP8, Block-FP8, and BF16/BF12 via uniform contiguous byte-extent descriptors.
- [ ] **P0-ST3 — Device-Side `gpu_resolve` (`expert_slots.cuh`) + Zero-Copy GB10 UMA Architecture:**
  - 64-bit residency key `((o>=0)<<53) | (min(uses,16)<<48) | (last_use<<16) | slot`, `DECAY_EVERY=512`, split doorbell `ld.acquire.sys` / `st.release.sys` + `fault_ptr`, `SLOT_DOORBELL_MAX=128`, retained doorbell reads (`+5.5×–9×`).
  - **GB10 UMA Zero-RAM-Explosion Contract:** `ram_bytes = 0` on UMA (single unified `SlotTable`, zero VRAM+RAM duplication!), `O_DIRECT` everywhere (`0.0 MiB` page-cache Δ), 4K-aligned `DEVICEMAP` zero-bounce staging, `BG_FILL_CHUNK_GB10_DECODE = 1` after `100 ms` quiet, `avail - 6 GiB` headroom.
- [ ] **P0-ST4 — Full `W-TinyLFU` + `O(log N)` Lazy-Versioned `GDSF` + `io_uring` `COOP_TASKRUN` (`14.5 GB/s`):** 1% admission window + 4-bit 4-row CMS (`0x7777...` halving, 0-credit speculative fills), `protect_named` + RAII `Lease`, `IORING_SETUP_COOP_TASKRUN` + `REGISTER_BUFFERS`, `32×1 MiB` demand / `16×1 MiB` prefetch QD=2 throttle, `512 KiB`/`8 MiB` read coalescing, plus `LookaheadRouter` / `LatentLookaheadRouter` / `MarkovTransitionTable` / `PrefillSsdAhead`.
  - **Dead-End Guardrails (verified):** Keep GPU-resolve lookahead off (`-16–24%` tok/s overhead) and use plain `Pool::uses` (do NOT fold prefill-fed CMS into GPU `uses_for_device()` -> cuts VRAM misses `-7.2%`).

### P0-C. Unified Engram Disk (`512 B` `io_uring`) + `--engram-in-ram` + Hash Parity Bugfix
- [ ] **P0-EN1 — Fix `engram.blood` vs `be_engram.h` Hash Mismatch:** Reconcile `pkg/runtime/engram.blood:119-140` (`engram_ngram_row`) and `native/include/be_engram.h:90-109` (`be_engram_head_row`) so Blood and C compute bit-identical Engram row IDs; add unit parity test.
- [ ] **P0-EN2 — Upgrade `be_engram.h:315` from Blocking `4096 B` `pread` to `512 B` `STATX_DIOALIGN` `io_uring` + `Placement::Auto` / `--engram-ram-gb`:** Eliminates `6.16×` read amplification, adds O(1) generation-stamped `RowDedup` + `Clock-Pro`/`S3-FIFO` scan-resistant LRU + non-blocking `RWF_NOWAIT`, plus explicit `--engram-in-ram` / `--engram-ram-gb` VRAM gather path (`0.014–0.023 ms`, `5e2afbca1`) and `Hy4.1` Partial-RAM `2-Sub` Graph with rank-sliced scatter.

### P0-D. Critical Kernel, Precision & Stability Cliffs
- [ ] **P0-K1 — Fix `Kimi-K3.1` Catastrophic Prefill Cliff (`spark_frontier_kimi31.cuh:2923-2969`):** Replace `chunk_m=16` ungrouped per-slot GEMV loop for `M > 16` with grouped SMEM-staged FP8/NVFP4 TC prefill + `W8A16-BF16` shadows + Top-256 Certified LM Head + `DCP=4` 1M KV + `max_k=8`.
- [ ] **P0-K2 — Fix `__half2` BOS-Spike Overflow Hazard (`be_quant_math.cuh:349`, `spark_fp8_int8_prefill.cuh:98`, `spark_moe_3d.cuh:13`):** Replace FP16 (`__half2`, overflows `65,504 -> NaN` on BOS/sinks) unpack intermediates with `__nv_bfloat162` / `FP32`.
- [ ] **P0-K3 — Add 2-Second RoCE Peer-Loss TCP Watchdog (`spark_roce.cpp` — `#7/#105/#220`):** Keep `1200 s` asymmetric load-barrier budget ONLY while all peer control TCP sockets stay healthy; run a `TCP_USER_TIMEOUT` + `POLLRDHUP` 2s watcher thread so a crashed peer faults survivors in `< 2 s` instead of hanging! Also add clean-room event-driven `FUTEX_WAIT` proxy parking when idle (`0.0` idle wakeups/sec) and switchless self-routing 50/50 CW+CCW All-to-All for far-rank EP/Engram transfers.
- [ ] **P0-K4 — Close `DS4.1`, `Ling-3.3`, and `GLM-5.4` Core Throughput Cliffs:**
  - `ds41j`: `INT4-g32` dense decode shadows, zero-drift `BM=256` MXFP8 + 2D TMA prefill (replace lossy `use_pf_fp4`), Cert-INT4/INT8 + TC Affine LM Head, `TP=2/4` + `B=32`, `#57/#61/#62/#73/#77`.
  - `ling33`: 3-bucket MXFP8 `qmma_sf` + fused SwiGLU→FWHT-H32→MXFP8, FP32→BF16 activation pipeline, whole-tile `uint4` JANGT/JANGH decode, Cert-INT4 LM head, uncap `max_k=4` (`spark_engine.cu:7928`).
  - `glm54`: `256×64` NVFP4 W4A4 TC MoE (`2 CTAs/SM`, zero bank conflicts), fused `sh_down+i32` PIPE-4 MXFP8 RoCE AR (`red 83.5 -> 0.1 ms`), `DCP=4` zero-dup KV, Ulysses-4 64H FP8 FlashMLA, INT6-G32 DFlash2.

### P0-E. Blood `v0.0.28` Control Plane + Persistent C ABI v2 + 4-Door HTTP/SSE Server
- [ ] **P0-BL1 — Canonical `bloodengine_engine_abi.h` v2 & Persistent `linear struct SparkEngineHandle`:** Delete 4 duplicate ABI headers; replace one-shot `be_spark_run_infer` (`load -> gen -> free`) with persistent step-level FFI (`load_v2`, `prefill_chunk_v2`, `decode_batch_v2`, `spec_propose_v2`, `spec_verify_v2`, `kv_checkpoint_v2`, `expert_bank_sync_v2`, `engram_prefetch_v2`, `vision_encode_v2`, `free_v2`); mark `SparkSys` `shareable extern service`; wire all **29 dropped CLI flags** in `cli/main.blood:885-925` (`--tp`, `--spec`, `--draft-dir`, `--prefix-cache-dir`, `--engram-dir`, `--max-batch`, `--vision`, `--cuda-graph`, `--direct-io`, `--dcp`, `--expert-offload`, `--ram-cache-mb`, etc.).
- [ ] **P0-BL2 — Unlock Unused Blood `v0.0.28` Hot-Path Advantages (`< 1.5 µs/tok` Host Tax):**
  - `provide { std.mem.Arena }` per-request scratch (0 uses currently -> eliminate all per-turn heap churn).
  - `@derive(std.SoA)` on remaining 4 hot tables (`RequestSlot`, `KvPageMeta`, `SsdOldestCacheSlot`, `TreeNode`).
  - `@align(128)` / `CachePadded<T>` on cross-core queues/atomics (0 uses currently).
  - Sealed `linear struct` GPU/DMA/RoCE/`io_uring` handles + `defer keep(buf)` (fix `RestorePinGuard` `@derive(Copy)` in `cache.blood:35`).
  - `std.bytes.find_stop_nibble` (16 B/cycle NEON `tbl`) in `trie.blood:124`, `Bytes.write_spare` in `protocol.blood` (0 temp `str` allocs/SSE frame), `std.SecureMap` for prefix/session maps, `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` CI proof gates.
- [ ] **P0-BL3 — Native 4-Door Blood HTTP/1.1 + SSE Server (`/chat/completions`, `/responses`, `/messages`, `/completions`) + BPE Tokenizer + Full `@Blackwellboy` API Contract:**
  - Port ALL 301 merged `@Blackwellboy` API fixes + **ALL 14 open PR contracts**: `#480` cut-off tool replay, `#482` echo+`logprobs=0`, `#483` `max_output_tokens` order, `#484` cut-off tool `finish_reason`, `#488` JSON repeat-key/blank-line loop, `#495` Responses cancel cache preservation, `#496` replayed text between tool calls, `#501/#504` Responses `sequence_number`, `#507` omit unanswered cut calls, `#510` streamed completion usage, `#527` quoted `</think>` replay, `#528` required-tool room, `#529` nullable/literal string codes, `8996c7a79` speculative multi-row `verify_constrained_draft_row`, and `ThinkLoopGuard`.

---

## 3. Priority P1 — Blackwell Hardware Acceleration, Batching, VL+SpecDec & Long-Context Stress

- [ ] **P1-TC1 — Universal Core Blackwell Prefill/Decode Roofline Kernels:**
  - Dual-2D-TMA `128×128` `MXFP8 QMMA.SF` (`153.5–170.3 TF/s`), `BM=256` 2D TMA `JANGH` (`88.8 TF/s`), generic `aq_nvfp4_w4a4 OMMA.SF` (`139.5 TF/s`), 3-stage `cp.async` `128×128` HMMA (`74.2 TF/s`), exact 3-term split-INT8 EXL3 `igemm_had` (`35.3–44.9 TF/s`), `GGUF MMQ2` `cp.async` (`72.7 TF/s`, `IQ1_M 12.52×`) + `gguf_mmvq_tc16`, `BF16x2` exact F32 router (`3.20×`), `avg_r >= 4` sparse MoE TC gate, LPDDR5X `+512 B` stride pad (`row_bytes % 4096 == 0`), side-by-side `libcublasLt 13.11` (`+12–28.8%` MXFP8 / `+7.5–19.4%` NVFP4).
  - Port Dec 30–31 `trex` CUDA fixes: `f1d3bd489` (JANGT `codebook_moe` 8-row prefetch + 4-row outlier gather), `5c9079c37` (`<=64-reg` wide `wdown` for `top_k > 16`), `af77856d3` (`hc_up_mix_affine b8`), `80ccfc678` (JANGH b2 TC verify align), `3e885112c` (GGUF NVFP4 `.scale`).
- [ ] **P1-HY1 — `Hy4.1` Waves H3–H5 + `JANGH2` `#216`:** XOR-swizzled `BN=64` FP4 MoE + bitonic sort + zero-on-consume `d_out_f32`, `512t BN=64` 32H FP8 FlashMLA, `HY41_DFLY_MONO` + Cauchy-Schwarz `lc_out` (`21×` DRAM) + `K=7` (`#464`) + `T>0` redraw (`#68`) + JSON-FSM (`#118`) + `d_pair_out` 746 MiB reclaim (`#215`) + open-thought EOS (`#475`), 16-wt 3-bit JANGH (`#216`).
- [ ] **P1-CB1 — Frontier Continuous Batching (`B=1..64`) + GPU `T>0`/FSM Sampling + `--prefill-yield`:**
  - Remove `if (B > 1u && e->frontier_kind != 0u) return BE_ERR_UNAVAILABLE;` (`spark_engine.cu:8282`), add `< 110 ms` solo-to-batch handoff, interactive `--prefill-yield` chunk preemption + Late Admission (`L=30`), GPU-resident Philox4x32 Gumbel-Max `T>0` + exact 4-pass IEEE-754 radix `top_k/top_p/min_p` + GPU FSM bitmask (zero `T>0`/FSM cliff!), batched SpecDec (`Hy4.1 C=16`, `Ling33 C=8` 2-bank KDA `#306/#307/#384/#467`, `DS41J B=32`, `Kimi B=4`).
- [ ] **P1-VL1 — Omnimodal VL Zero-SpecDec-Degradation Contract:**
  - Wire Rank-0 Vision Towers (`Hy4.1` 27L + 3D M-RoPE, `DS41J` 32L `#34/#69`, `GLM-5.4` 24L, `Kimi` `MoonViT-V2`, `Ling-3.3` `qwen3_moe_vit`) with persistent workspace (zero per-call `cudaMalloc`/Sync), TC FlashAttention, RoCE broadcast, and **strict verification that VL turns NEVER degrade `DFlash2` / `DFly2.1` / `DSpark` / `MTP` acceptance or speed, and NEVER cause HoL blocking in mixed text+VL batches**.
- [ ] **P1-STRESS1 — Exhaustive Multi-Turn & Long-Context Stress Suite (Every Family × Every Quant):**
  - Automated multi-turn (`10+` turns, `4K -> 8K -> 16K -> 32K -> 64K -> 131K+`, tool-call terminal-wait saves, thinking-strip turns, mixed VL+text turns, odd shapes `137/317/1025/4097`) measuring sustained tok/s, `0-ULP` SpecDec parity, `0.0 MiB` RAM growth in pure SSD mode, and sparse indexer stability past `135K` / `376K`!
- [ ] **P1-ROCE1 — Dedicated `comm_stream_` 2-Stream Overlap + 800 Gbps Bulk RDMA Control Bcast (`tp4_bcast_host_r0`) + Universal Fatbin (`sm_100f;103f;120f;121f`) + `LDG.E.128.NA` SASS Audit.**

---

## 4. Priority P2 — Beyond Parity (Clean-Room Breakthroughs)

- [ ] **P2-BEYOND1 — Disaggregated Same-Device Prefill/Decode Layouts + OSAQ Asymmetric Trellis Quantization:** Pair compute-bound NVFP4/MXFP8 prefill tiles with bandwidth-optimal asymmetric trellis decode weights (`K5/K6` gate/up, `K6/K7` down) + optional 2-bit QAT-LoRA adapter.
- [ ] **P2-BEYOND2 — Multi-Specialist Drafter Pool + SRAM Product-of-Experts (PoE) Tree + Phase-Adaptive MoE `Top-K`:** Combine resident domain-specialist drafters via weighted log-prob PoE directly in GPU SRAM (`<0.5 ms`) with exact verification; dynamically switch higher MoE `Top-K` during `<think>` reasoning -> leaner `Top-K` during final answer emission.
- [ ] **P2-BEYOND3 — Clean-Room `Ergo-1.1T` Runtime + 1M Ultra-Dense Context (`DCP=4` + `.asnap` NVMe Restore) + `Muse` `T=1.0` Stochastic DFlash2 + Top-2 Tree Fork CTAs + Unified 1M Baker `SkeletonSam` (`#227/#238`).**
- [ ] **P2-BEYOND4 — Dense-Layer Streaming (`HOST_READ_MAX=256B`, `9332ac696`), `CUDA-CC1` Bit-Exact CPU+GPU GGUF Split, and `BeFastPageGuard` Incremental-Delta UMA Accounting (`spark_engine.cu:308`).**

---

## 5. Clean-Room `ds41-fast` (`v0.1.0` → `v0.22.1`) Cross-Family, Cross-Quant & Cross-Backend Wave Plan

> **Clean-Room Attestation:** Zero source code copied; all concepts, mathematical invariants, hardware observations, and empirical kill-gates harvested from `v0.1.0` → `v0.22.1` (`2,409` commits) and generalized across **ALL BloodEngine frontier families** (`DS-V4.1`, `Hy4.1`, `Ling-3.3`, `GLM-5.4`, `Kimi-K3.1`, `Qwen3.5/4`, `Muse-Glimmer`, `Ergo`, `Llama/Gemma`), **ALL quantization codecs** (`NVFP4`, `MXFP8`, `FP8-PB`, `JANGT/H2/Affine`, `EXL3`, `GGUF K/IQ`, `BF12/BF16`), and **ALL 3 native backends** (Spark `sm_121a`, Blackwell `sm_103a`/`sm_120a`, Metal `M1–M5`).

### 5.1 Mandatory Empirical Kill-Gates (DO NOT RE-INVENT)
1. **Supersede `SkeletonSam` (`EXTREME-TRAITS.md` update):** Empirically removed in `v0.21.0` (`+1.3%` 2-chat code after removal; only `~1/6` acceptance on real text). Replace with **Byte-Level `ByteEditCopy` + Online Rule Learner + Front-of-Step Neural Bypass + `WideVerify` (`M <= 2,048`)**.
2. **Never use Rank-256 SVD LM head:** Only `30%` Top-512 recall on real text despite synthetic scores. Use **2-stage 4-bit Group-16 Certified Lossless LM Head (`LMHEAD_G16`, `0-ULP`, `3.56×` less DRAM)**.
3. **Never `cudaHostRegister` weights/KV on GB10:** Suffers `3.5×` Tegra L2 bandwidth penalty (`438.6` vs `1,524.4 GB/s`). Always use `cudaMalloc` / CUDA Driver VMM for weights & KV; restrict `cudaHostRegister` strictly to `O_DIRECT` / RDMA staging.
4. **Never GPU-poll RoCE or ring RDMA doorbells inside CUDA Graphs on GB10:** Hard-reset / hang hazard on Tegra UMA coherent fabric. Use segmented graphs (`SegA/B/C`) + lockless A725 host proxy (`ROCE_TD_VERBS` + `wfet`) or explicitly non-graph synchronized collectives.
5. **Never stripe a single RDMA buffer across both rails of a shared ConnectX-7 NIC:** Adds `+12 µs` CQ/doorbell overhead. Use **peer-sharded 1-rail-per-peer** mapping.
6. **Never enable `IBV_ACCESS_RELAXED_ORDERING` on Direct-MR slabs carrying in-band completion flags:** Restrict strictly to TX buffers and CQE-synchronized RX buffers.
7. **Align long-context (`>=16K`) neural draft width to attention tile width (`M <= 8`):** Crossing `M = 8 → 9` splits 8-row attention tiles (`-4.0%` to `-12.9%` at `32K–128K`). Keep Rule-0 adaptive (cost-curve penalized, never hard-capped) and leave `ByteEditCopy + WideVerify` uncapped when verbatim copying triggers.
8. **Never use Z2B/unpack-heavy lossless dense compression on 3–4 node RAM-resident decode:** ALU unpack exceeds DRAM savings at 2,200 MHz (`-1.64%`); enable only on memory-constrained 1–2 node offload (`N >= 4,096`).

### 5.2 Wave 13B — Universal GB10 Hardware + `>2×` Whole-File Rewrite Stack (`P0`)
- [ ] **W13B-1 (`BePageKinds` — GB10 Dual-Rank LPDDR5X Physical Page Sorting):** Zero-root userspace startup probe (`clock64()` cold pair reads with `mul = 511` stride, `32×64` rank-1 SVD + Marchenko-Pastur noise gate + 2-EM bimodal classifier + `TakeCliffWatch` compaction guard) packing all bandwidth-critical decode weights onto a single memory rank (`254–259` vs `234 GB/s` -> **`+3.0–4.8%` free decode across ALL models & ALL quants on `1×/2×/3×/4×` Spark**, `0-ULP`).
- [ ] **W13B-2 (`GB10DisplayCarveout` + Parallel Host Weight Pre-Touch):** Reclaim `+1,968 MiB` per Spark via RM/VMM carveout + parallel host page pre-touch before HtoD staging (`-51%` cluster startup time).
- [ ] **W13B-3 (`ByteEditCopy` + `CopyCompete` + Front-of-Step Neural Bypass + Staged-State Transactions + `WideVerify` `M <= 2,048`):**
  - Blood zero-alloc UTF-8 byte-level copy engine (`let raw: [u8]`, `@derive(std.SoA)` cursors + 6 twins, `±400 B` post-edit realignment, 4-byte fast confidence rebound, 3 online intra-request rule classes capped at 16 KiB/line, editor line-number gutter stripping, JSON-escaped tool-call matching, unified-diff hunks, deferred `catch_up_units` indexing, 20-bucket Bayesian survival calibration).
  - Front-of-step read-only preview (`k_neural = 0` when copy wins; strict `B >= 2` unbroken verbatim anchor `>= 128 B / 160 B`, `twins == 0`, `!open`; water-filling mixed-batch budget; `</think>` cross-phase copy).
  - Family-agnostic **Per-Pass Staged-State Transactions**: SWA rings -> per-pass staging buffer + `O(1)` tail scatter `max(0, e-W)..e`; Recurrent/KDA/GDN/SSM -> per-pass double-buffered snapshot + `O(1)` commit; 2:1 compressed KV -> `O(1)` even-input carry journal.
  - **Wide Linear Verification (`M <= 2,048` on TP4 / `1,024` on TP3):** Reuses unified prefill-class Tensor Core kernels (`0-ULP`), 2-phase compact RDMA control (`<= 74 KiB`), reachability-ordered per-slot numerical fault quarantine. Target: **`>2×` whole-file rewrites & tool-call edits at `T=0` (`0-ULP`)** across ALL model families & ALL quant codecs!
- [ ] **W13B-4 (Certified 2-Stage 4-Bit Group-16 LM Head `LMHEAD_G16` + Shared-Gumbel Zero-Penalty Constrained Decoding):**
  - Upgrade `SparkCertifiedLmHead` with 4-bit Group-16 symmetric non-uniform codebook `{±1, ±3, ±5, ±7, ±9, ±11, ±14, ±18}` (`prmt.b32` unpack, `2,880 B/row` = `3.56×` less DRAM, `4 B/row` RoCE threshold exchange, active `M <= 64`, `0-ULP` exact across BF16/FP8/JANG/GGUF heads).
  - Implement **Shared-Gumbel Fast Path** (`JSON_SCHEMA` overhead `26% -> 1–2%`, `FILTER_SHORTLIST` + `FILTER_PASS_LIST` `+10–28%` on `top_p`/`top_k`/`min_p`, `TVD = 0`, `0-ULP`).
  - Optional Latin/Greek `DRAFT_VOCAB` masking (`-38.5%` drafter LM head, strictly lossless under full target verify).

### 5.3 Wave 13C — `B=1..128` Concurrent Chats + 4-Tier Warm Prefix Cache 2.0 (`P0`)
- [ ] **W13C-1 (Elastic CUDA Driver VMM KV Pool + 4-Level `LowestFreeBitmap` + `GrowPace`):** `cuMemAddressReserve` contiguous VA + dynamic 2,048-page physical slabs (`prompt + 4,096` upfront cushion, 2-grow / 4-shrink distributed consensus, `GrowPace` anti-compaction + `HOLD_MIB=1024`, keeping `20+ GiB` free under 128-chat thinking soak!).
- [ ] **W13C-2 (Partitioned `Active128` CUDA Graph Cache + Single-Graph `LctxQueryGroups` + Atomic-Free `WIDE_CSR` MoE + `IDX_SPLIT`):**
  - Separate hot `M <= 192` partition from dedicated 24-entry large-exec partition pinning `{256, 384, 512}`.
  - Single graph per `M` via device `LctxQueryGroups` + exact 128-bit integer minimax CTA distribution across 96 CTAs.
  - Lock-free 2-stage `[E, ceil(M/64)]` bitmask + `__popcll` `WIDE_CSR` MoE routing (`0-ULP` `Solo == Batch` up to `M = 512` across ALL MoE families & codecs).
  - DP-optimal distributed long-context sparse indexer split (`IDX_SPLIT`, exchanging only 2 KiB/row Top-512 IDs).
  - Pre-draft right-censored survival-prior `(N, b)` planner (`PLAN_BEFORE_DRAFT`, 2% margin, 2-step hysteresis, rotating 16-slot probe, finish-weight boost) + `PREFILL_SRTF` + `EARLY_PUBLISH` + `ultralong_isolation` (`>256K` preemption) + `WAITLIST=64` (slot + temp KV pressure).
- [ ] **W13C-3 (4-Tier Warm Prefix Cache 2.0 + `tool_recall` + `W2_GROUP` Radix Prefill + Boundary-Only SWA):**
  - **Tier 0:** Exact prompt-end (`ckpt 0`) + **`PRE_THINK_CKPT`** at `D - 1` (`2–3×` faster post-thinking follow-ups).
  - **Tier 1 (`kept_end`):** Single-owner terminal SWA / KDA / GDN / MLA state strip (`0 B` capture traffic; `<= 5 MiB` RoCE broadcast on hit -> **flat `70–90 ms` TTFT from `2K` to `128K`**, zero L0–L39 replay!).
  - **Tier 2 (`L20_CKPT`):** Geometric tail-dense frontier checkpoints `{0, 128, 256, 512, 1024, 2048}` skipping encoder/prefix layers on suffix edits.
  - **Tier 3 (`PREFIX_RESUME=2` + `INFLIGHT_SHARE`):** Mid-document cone replay + simultaneous cold burst sharing (`3.0×`).
  - **`tool_recall` Canonical JSON Cache (`pkg/serve/`):** Maps semantically identical reordered tool-call JSON arguments back to the exact original byte/token sequence emitted by the model (**`77.6% → 100.0%` coding-agent cache hit, `-51%` TTFT**) + 64 MiB exact-segment BPE token cache (`TOK_CACHE_MIB=64`).
  - **Cold Prefill:** 2-pass linear stable-radix **`W2_GROUP`** sorting by `(rarest_expert, 2nd_rarest_expert)` (`-4–5%` MoE prefill TTFT), boundary-only SWA halo AllGather (`-93.75%`), `RING4_PAIRED_RS` (`+6.4–8.5%`), `RING4_BF16_AG`, `ROCE_PREFILL_CTRL` (`+11.8%`), `MHC_FIRST` layer-0 mHC cache.
- [ ] **W13C-4 (Strata Offload 2.0 + Async Non-Blocking Vision + Agentic Serving Polish):**
  - Upgrade `be_expert_strata.h` with `corouted-next` eviction, non-uniform Shannon-entropy per-layer caps, 128 KiB MDTS-aligned role-major NVMe blobs + mod-8 IRQ striping, `TP2_WS_LOAN` (`+215–446` experts), zero-copy `ROTATE_SLOTS=8`, `TP1_LAYER_MAJOR` + `JOIN_CHUNKS` + `COPY_COLD` prefill, and `OFFLOAD_READ_AHEAD_TAIL`.
  - Async non-blocking background Vision (`VISION_ASYNC=1` + Tensor-Core ViT MMA `3.55×` + WebP + 256 MiB Vision Feature Cache + lazy offload), UTF-8-safe `thinking_token_budget`, sub-100 ms cancel drain + resend coalescing, `STREAM_PACE` burst smoothing, and `LINK_GUARD` idle heartbeat + 30s timeout alignment.
