# 01 — Apple Silicon Metal Speedup & Megakernel Backlog (M1–M5 Max / M5 Ultra)

## Target Silicon Rooflines

| Silicon | Spec Peak BW | Achievable `BW_eff` | BF16 Compute | INT8 Compute | Target E2E Bench |
|---|---:|---:|---:|---:|---|
| M1–M2 Max / Ultra (`g13`/`g14`, Metal 3) | 400 / 800 GB/s | ~325 / 650 GB/s | FP16 MMA (`BF_MMA=0`) | — | Full Metal 3 prefill + decode across all codecs |
| M4 Pro / Max (`g16`, Metal 3, NO NAX) | 273 / 546 GB/s | ~225 / 450 GB/s | ~28 TFLOPS | — | `Qwen4-35B-A3B` `>= 2,500+ pp/s` (`NO_NAX=1`) |
| M5 Max (`g17s`, 40c, Metal 4 NAX) | 614.4 GB/s | ~504 GB/s | ~55–58 TFLOPS | **~110–116 TOPS** | `30B dense`: **~1.5–2.0k pp/s**; `27B`: **~1.3k+ pp/s**; `Qwen4-35B-A3B`: **4–5k+ pp/s**, **95–130 tok/s AR**, **220–400+ tok/s DFlash2** |
| M5 Ultra (`g17d`, 80c, Metal 4 NAX) | 1,228.8 GB/s | ~1,000–1,035 GB/s | ~116–140 TFLOPS | **~232–280 TOPS** | `Qwen4-35B-A3B`: **10,000+ pp/s**, `>= 1.7–1.9×` decode scaling |

---

## Wave 1 — Sync, Dispatch, Activation Pipeline & Memory Residency

- [ ] **Native BF16/F16 Activation Pipeline:** Replace all FP32 scratch buffers (`b_x`, `b_norm`, `b_q/k/v`, `b_attn`, `b_gate/up/act/down`, `b_hc*`, `b_ple*`) with native `bfloat` (M3–M5) / `half` + dynamic exponent scaling (M1–M2); keep FP32 accumulation strictly in registers.
- [ ] **`CommandBatch` Concurrent Encoder (`MTLDispatchTypeConcurrent`):** Allocate scratch buffers `MTLResourceHazardTrackingModeUntracked` inside packed `MTLHeap`/arenas; track `(buffer_id, byte_range)` hazards on CPU so `Q/K/V`, `Gate/Up`, `SharedExpert || RoutedMoE`, and `gdn_qkv/z/a/b` overlap concurrently across all 40–80 cores with minimal `memoryBarrierWithScope:MTLBarrierScopeBuffers`; use `[queue commandBufferWithUnretainedReferences]`.
- [ ] **3-Slot 1-Token GPU/CPU Overlap Ring (Decode):** GPU-side argmax/sampling writes `tok_out[prev]`, immediately commits `decode_step(slot)` reading `tok_out[prev]` on GPU, then awaits `cb[prev]` on CPU (`-4 to -6 ms/tok` bubble elimination). Flush Layer 0 early + 4-layer async commit waves on prefill.
- [ ] **Watchdog & 16 GB Mac CB Splitting (`split_submit`):** Split long prefills (`S >= 4096`) cleanly to avoid Metal's 2s GPU watchdog and minimize transient footprint.
- [ ] **AOT `.metallib` + Function Constants + `MTLBinaryArchive`:** Precompile `be_metal_base.metallib` (`-std=metal3.2`) and `be_metal_nax.metallib` (`-std=metal4.0`, loaded only when `be_metal_has_nax(dev)`). Specialize `(BITS, GROUP_SIZE, HAS_BIAS, ACT_KIND, ALIGNED_K, GGUF_TYPE)` via `MTLFunctionConstantValues`; cut startup JIT from seconds to `< 20 ms`.
- [ ] **Packed `StorageModeShared` Arenas + Bounded `MTLResidencySet` + Real `phys_footprint` Guard:** Load via coalesced `<= 16 MiB` `pread + F_NOCACHE + F_RDAHEAD=0` (`0.0 MiB` UBC growth, `unaligned_u32 == 0`); enforce `safe_wired_ceiling` (leave unwired on 16 GB Macs when model `> 8.5 GB` so `9.5–10 GB` models never hit `iogpu.wired_limit_mb`); guard eviction via Mach `TASK_VM_INFO.phys_footprint <= 0.90 * physicalMemory` while protecting the active post-tool-call tip.
- [ ] **Dual-Die M5 Ultra Barrier Budget (`~26 µs` UltraFusion rule):** Collapse Qwen4 decode from `~1,400–1,500` dispatches/step to **`< 220–280` dispatches/step** (`<= 5–7` serial barrier stages per layer).
- [ ] **Non-Intrusive `--profile-ms`:** Use `MTLCounterSampleBuffer` or pass-level `GPUEndTime - GPUStartTime` without splitting into hundreds of separate command buffers.

---

## Wave 2 — Regime Router & Universal Zero-DRAM-Staging Quantized Prefill/Verify

- [ ] **Strict `M_crit` Regime Router:**
  - `M == 1`: Metal 3 `qmv_fast` (`2–4 rows/SG`, BF16/F16 acts, `uint4` loads; **zero MPP NAX**).
  - `M == 2..16`: Metal 3 Split-N / direct-indexed multi-row verify (`BN=64/128, SK=1`, `moe_v3`; **zero MPP NAX** to avoid `~60 µs/L` pipeline-switch penalty; bit-exact `0-ULP` with `M=1`).
  - `M >= 32`: Metal 4 NAX (`matmul2d`, `relaxed_precision=true`, verified `get_multidimensional_index()`) on M5+, and Metal 3 `simdgroup_matrix` (`half8x8` + power-of-2 dynamic BF16 scaling on M1/M2; native `bfloat8x8` on M3/M4, `<= 15.4 KiB` SRAM, `ALLOCA_ARRAY=0`) on M1–M4.
- [ ] **Full-K-Amortized `INT8 × INT8 → INT32` M5 NAX (`~95–116 TOPS`):**
  - Fix `be_m5_nax_i8_coop` (`execution_simdgroups<8>` + `relaxed_precision=true`).
  - 1-Pass 4-Outlier KL-Gated Row Quantizer (`<= 16 KiB` TG cache, `ALLOCA_ARRAY=0`, optional fused Bonsai `FWHT(512|1024)`) -> Full-K single `int32 ct_c[32]` accumulator (`BM ∈ {32,64,128}, BN=64, BK=64`, `10.25 KiB` TG SRAM = 3 TGs/core, `1` barrier per 64-K step, zero per-`BK` scalar FP32 rescales!) + 4-outlier exact epilogue rescue.
  - Use register-staged BF16 NAX (`55–58 TF`, zero DRAM dequant buffer) when per-group (`gs=32`) scale variance precludes full-K integer amortization.
- [ ] **All 31 GGUF Codecs Full-Speed Prefill & Vectorized Decode:**
  - Kill 512× HBM reload on prefill: add `M=2..16` verify and `M >= 32` TG-staged NAX (M5) + Metal 3 `simdgroup_matrix` (M1–M4) across all 31 GGUF codecs (`Q4_0/1`, `Q5_0/1`, `Q8_0/1`, `Q2_K..Q8_K`, `IQ1..IQ4`, `TQ1/2`, `MXFP4/NVFP4`, `Q1_0/Q2_0/PQ2_0/PTQ1_0`).
  - Split `be_m_gemv_gguf_ext` via `FC_GGUF_TYPE` function constant; vectorize `uint2`/`uint4` loads + per-subblock scale compute; add GGUF MoE, GDN, ShortConv, and MLA loaders.
- [ ] **Native GPU EXL3 (`1.0..8.0` bpw, `MUL1`/`MCG`/`3INST` + In-Register `FWHT-128`):**
  - Zero CPU BF16 decompression; `0 B` TG SRAM SIMD-shuffle `FWHT-128` + `suh`/`svh` on `M=1..16`, and TG-staged 16×16 trellis NAX/Metal-3 prefill on `M >= 32`.
- [ ] **JANGH / JANGH2 / JANGHT / JANGT / JANGTQ (`MXTQ`) / NVFP4 / MXFP4 / MXFP8 / NF4 / GPTQ / AWQ:**
  - Fuse `FWHT-32` into producer epilogues (`RMSNorm`, `SwiGLU`, `mHC collapse`).
  - Add JANGT & NF4 `M >= 32` NAX + Metal 3 prefill; replace JANGT `O(O)` outlier linear scan with bitmask/scatter.
  - Implement native Metal loaders + kernels for `JANGTQ`/`.tq_packed`, `JANGH .qbits`, and 3D/per-expert MoE across NVFP4/MXFP4/MXFP8/FP8/NF4/GPTQ/AWQ.

---

## Wave 3 — Architecture Super-Megakernels

- [ ] **Expert-Grouped MoE (`SwitchGLU`/`SwitchMLP`) + 2-Launch Shared Expert:**
  - Delete `for (m = 0; m < M; ++m)` serialized prefill loop completely.
  - `~3.8 KiB` GPU counting-sort + tile planner (arbitrary `E`, tail-TG guard `t_row >= tile_offsets[E]`, zero host syncs).
  - `M >= 32`: Grouped Gate+Up+Act NAX/M3 (`<= 16.0 KiB` TG SRAM via `ActSh` union) + Grouped Down NAX/M3 + zero-atomic deterministic Unsort+Combine+SharedGateAdd.
  - `M = 2..16`: Direct-indexed `moe_v3` (`0-ULP` with `M=1`, zero MPP switch).
  - `M = 1`: 2-launch fused Shared Expert (`gate+up+act` -> `down+sigmoid_gate+routed_add`) running concurrently with routed MoE.
- [ ] **2-Launch `Zero-hn` Mega-Fused `mHC` / `Super-iHC` (`<= 10 KiB` TG SRAM):**
  - Collapse 14 dispatches/L to 2 launches/block (`prev_inject + RMSNorm + ubar + down_proj + SiLU` -> `up_proj + sigmoid_mix + collapse [+ INT8 quant]`), eliminating 4 full `[M, 4H]` DRAM trips/block; add DeepSeek-V4.1 Sinkhorn-Knopp mHC & Hy4.1 Super-iHC.
- [ ] **2-Launch `C=32` WY Parallel GDN / KDA / Mamba-2 (`<= 14.4 KiB` TG SRAM, `ALLOCA_ARRAY=0`):**
  - Delete spilling `be_m_gdn_chunked_wy32` & half-rate FP32 `be_m5_gdn_chunk16_nax`.
  - Launch 1 (`gdn_wy_prep_32_nax`, `14.375 KiB`): L2-norm Q/K + `simd_prefix_inclusive_sum` + full-rate FP16/BF16 NAX `K@K^T` & `Q@K^T` + 2×2 block-16 algebraic inverse `M = (I+A)^{-1}`.
  - Launch 2 (`gdn_wy_recur_32_nax`, `14.0 KiB`): 2 barriers/32 tokens, full-rate FP16 NAX MMAs, FP32 `S` in registers, fused RMSNorm+Gate epilogue; exact Metal 3 `half8x8` twin for M1–M4.
  - In-kernel GPU SpecDec checkpoints for O(1) rollback (zero 64 MB CPU `memcpy`, zero replay forward pass).
  - Parallel simdgroup `M=1` `gdn_step` / `kda_step` / `mamba2_step` (kill `col==0` serial loops), batched Conv1D + fused `gdn_qkvzab` horizontal linear.
- [ ] **Attention Megakernels (Q8-KV FlashDecode, Q8-KV FlashAttn, QSA/DSA, Absorbed MLA):**
  - Collapse QKV + QK-Norm + RoPE (NeoX/Interleaved/YaRN/mRoPE) + Q8-KV append into 2 launches.
  - Decode/Verify (`L=1..16`): `0 B` TG SRAM, `0`-barrier, `ALLOCA_ARRAY=0` Split-K Multi-Row Q8-KV FlashDecode sharing `char4` K/V reads across `GQA × L` rows (`HD ∈ {64,96,128,192,256,512}`, SWA, softcap, sinks, attn-gate).
  - Prefill (`S >= 32`): Zero-alloca M5 NAX (`BQ=64, BK=32`, native `bfloat`, causal early-exit, Split-2 `D=256` without 50% `zero_b` waste) + Metal 3 tiled `simdgroup_matrix` twin.
  - Sparse QSA/DSA: short-prompt bypass (`S <= budget`), `0 B` SRAM indexer scorer + radix Top-K + packed-32 single-pass NAX sparse gather (`<= 16 KiB`).
  - Absorbed MLA: compressed `[512+64]` latent KV cache (~85× smaller!), absorbed `W_uk`/`W_uv`, union-aliased `K==V` buffer for DeepSeek-V4.1.
- [ ] **Async NVMe PLE / Engram Prefetch + GPU Gather:**
  - Dedicated background `pread + F_NOCACHE` worker pool coalescing contiguous 4K pages up to 2 MiB overlapped behind layers `0..L_ple-1`; GPU-resident gather (`< 6 µs`) under `--ple-vram` / `--engram-vram`; batched `be_m_ple_gate_scale_batched` + `conv_add` (kill 4-TG serial `M` loop).
- [ ] **Optional CoreML ANE Concurrent Coprocessor (M1–M5 Max only, auto-disabled on M5 Ultra):**
  - Pure MIL `.mlpackage` for concurrent SharedExpert/dense FFN gated on `MLComputePlan` (`ane_ops > 0 && gpu_ops == 0`), cosine `>= 0.999`, `S % 32 == 0`, FP16 `<= 2048` ceiling, and `PIN_SAFETY_TAIL = 8` ring buffer.

---

## Apple Silicon Dead-Ends Graveyard (NEVER RE-TRY)

1. Per-`BK=32/64` scalar FP32 rescaling inside INT8 NAX K-loop (`32.7 TF` ceiling vs `58 TF` BF16 NAX).
2. Mixing custom Metal 4 MPP `matmul2d` inside `S=1..16` layer loops (`~60 µs/L` switch penalty).
3. Hardcoding MPP cooperative-tensor fragment indices without `get_multidimensional_index()`.
4. `ALLOCA_ARRAY > 0` or dynamic-lane `simd_shuffle` (`+4.0 ms/cycle` DRAM stack spill).
5. `TG SRAM > 16.0 KiB` (1 TG/core occupancy cliff) or `execution_simdgroups<16>` on INT8 NAX (`28.71 TOPS` inversion).
6. Multi-kernel Chunk-64 WY GDN with HBM intermediates (`0.88×` slower).
7. 1-launch MoE `Gate+Up+Down` or fused `Rotate+Down` (register collapse).
8. `BM=16` Split-N Affine MoE verify (`0.65×`).
9. Casting all 256 experts' scales when `nTok < 256` (`+6.2 ms/step`) or omitting tail-TG guard `t_row >= tile_offsets[E]`.
10. Standalone ANE backbone (`3.45×` slower), ANE on M5 Ultra, or freeing Obj-C/CFUNCTYPE blocks inside GCD completion handlers (`SIGSEGV 139`).
11. `mmap` weight copies, `F_RDADVISE` on single-file cache restore, or raising `iogpu.wired_limit_mb` inside RAM.
12. Standalone `S=1` RMSNorm replacement (`1.00×`), scalar `S=1` TG activation staging (`~1.00×`), synchronous JANGTQ retile (`1.07–1.12×` slower), or custom dense `D=512` NAX attention (`0.85–0.92×`).
13. Omitting `_fragment_layout` from cache digest or lowering trained MoE `top_k`.

---

## Production M1–M5 Crash-Hardening Invariants (Zero Hot-Path Overhead)

Every Apple Silicon kernel, KV cache, drafter, and chat encoder MUST preserve these invariants without adding per-token overhead:

1. **No Dangling References Across Resizable Containers in `Q8_0` KV Append:** Never return `const T&` into a `std::vector` that may reallocate when materializing non-contiguous `K`/`V` temporaries; always use fixed stack `std::optional<T>` / fixed slots (and Blood's ownership model enforces this at compile time).
2. **Learned Attention Sinks Safe Under Quantized `Q8_0` / `FP8` KV Cache (`GPTOSS`, `MiMo-V2-Flash`):** Never abort/fatal on sink-bearing layers when quantized KV is enabled; either route sink layers to native floating `AttentionSinkKVCache` (accepting BOTH `BF16` and `FP16` on cache restore) or initialize online softmax directly with `m_max = sinks[qh], l_sum = 1.0f` (`0` extra HBM/register cost).
3. **Exact Surviving-Context Counting on Multi-Turn Thinking-Drop (`DeepSeek-V4` / `developer` turns):** Never compute `context_len = rendered.len - new_msgs.len` (goes negative if `developer` messages in `new_msgs` are dropped before the last user turn); count surviving indices `idx < context_count` directly during the single filter pass.
4. **Prompt Token-ID Bounds & Non-Empty Validation Before GPU/DFlash2 Dispatch:** Reject empty prompts and any token ID outside `[0, vocab_size)` once at entry (`< 1 µs` CPU, `0.00%` decode overhead) so GPU embed/drafter kernels never dereference OOB rows.
5. **Zero-Dimension & Validity Pre-Dispatch Guards:** Validate `M > 0 && N > 0 && K > 0` and non-null Metal/CUDA buffers before custom kernel dispatch so malformed/empty tensors fail cleanly instead of faulting the GPU.
