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
- [x] **`CommandBatch` Concurrent Encoder (`MTLDispatchTypeConcurrent`):** Enabled on `M <= 16` decode/verify (`BE_CONC=1` default) with explicit `MTLBarrierScopeBuffers` and `[queue commandBufferWithUnretainedReferences]`, overlapping `Q/K/V`, `SharedExpert || RoutedMoE`, and `gdn_qkv/z/a/b` concurrently across all 40 cores. *(Next: `MTLHeap` untracked arena packing.)*
- [x] **3-Slot 1-Token GPU/CPU Overlap Ring (Decode):** GPU-side argmax writes `b_tok_hist[pos+1]` and commits `step(s)` asynchronously 3-deep (`BE_SYNC_DECODE=0` default) with GPU-side VRAM PLE hashing (`p_ple_vram_hash_m1`), eliminating CPU-GPU decode idle bubbles (`Qwen4-6M` `41.7 -> 103.2 tok/s`, `Qwen4-JANGHT2.3` `42.6 -> 112.6 tok/s`). *(Next: Layer-0 early flush.)*
- [ ] **Watchdog & 16 GB Mac CB Splitting (`split_submit`):** Split long prefills (`S >= 4096`) cleanly to avoid Metal's 2s GPU watchdog and minimize transient footprint.
- [ ] **AOT `.metallib` + Function Constants + `MTLBinaryArchive`:** Precompile `be_metal_base.metallib` (`-std=metal3.2`) and `be_metal_nax.metallib` (`-std=metal4.0`, loaded only when `be_metal_has_nax(dev)`). Specialize `(BITS, GROUP_SIZE, HAS_BIAS, ACT_KIND, ALIGNED_K, GGUF_TYPE)` via `MTLFunctionConstantValues`; cut startup JIT from seconds to `< 20 ms`.
- [ ] **Packed `StorageModeShared` Arenas + Bounded `MTLResidencySet` + Real `phys_footprint` Guard:** Load via coalesced `<= 16 MiB` `pread + F_NOCACHE + F_RDAHEAD=0` (`0.0 MiB` UBC growth, `unaligned_u32 == 0`); enforce `safe_wired_ceiling` (leave unwired on 16 GB Macs when model `> 8.5 GB` so `9.5–10 GB` models never hit `iogpu.wired_limit_mb`); guard eviction via Mach `TASK_VM_INFO.phys_footprint <= 0.90 * physicalMemory` while protecting the active post-tool-call tip.
- [ ] **Dual-Die M5 Ultra Barrier Budget (`~26 µs` UltraFusion rule):** Collapse Qwen4 decode from `~1,400–1,500` dispatches/step to **`< 220–280` dispatches/step** (`<= 5–7` serial barrier stages per layer).
- [ ] **Non-Intrusive `--profile-ms`:** Use `MTLCounterSampleBuffer` or pass-level `GPUEndTime - GPUStartTime` without splitting into hundreds of separate command buffers.

---

## Wave 2 — Regime Router & Universal Zero-DRAM-Staging Quantized Prefill/Verify

- [x] **Strict `M_crit` Regime Router:**
  - `M == 1`: Metal 3 `qmv_fast` (`2–4 rows/SG`, `uint4` loads; **zero MPP NAX**).
  - `M == 2..16`: Metal 3 zero-spill `be_m_qmm_aff16_bm8` + zero-SRAM fused BF16 `mHC` (`be_m_hc_bm8_{down_silu_inj,up_collapse}_bf16`) + deduplicated `be_m_moe_dedup_*` (**zero MPP NAX**; bit-exact `0-ULP` with `M=1` across M5 NAX and M3 `BE_EMULATE_NO_NAX=1`).
  - `M >= 17` / `M >= 64`: Metal 4 NAX (`matmul2d` with direct `a_ten_s`/`a_ten_d`/`a_ten_tg` — **never `ct_a` `int8_t`**) on M5+, and Metal 3 `simdgroup_matrix` (`<= 16 KiB` TG SRAM, `ALLOCA_ARRAY=0`) on M1–M4.
- [x] **Full-K-Amortized `INT8 × INT8 → INT32` M5 NAX (SLC-Tiled `n_tile=1024`, `execution_simdgroups<8>`):**
  - Fixed `be_m5_nax_i8_coop` (`execution_simdgroups<8>`) and wired SLC-tiled Full-K `INT8 × INT8 -> INT32` + fused Gate+Up (`p_nax_i8_fullk_coop` / `p_nax_i8_fullk_fgu_coop`) plus `b_eff` Affine g64 NAX (`Nanbeige4.3-33B` `1,097 tok/s` 2K PF, `Qwen4-6M` **`5,596 tok/s`** 2K PF, `Qwen4-JANGHT2.3` **`4,621 tok/s`** 2K PF).
- [x] **All 31 GGUF Codecs + NF4 + Dense JANGT M5 INT8 NAX Prefill & P0-M6b Closure:**
  - Wired all GGUF (`5..10, 12..16, 19`), NF4 (`18`), and Dense JANGT (`21`) unpackers in `metal_nax_int8.h` into `enc_lin` / `lin_i8_mode` (verified live in `--selftest-codecs` `METAL4_M5_NAX_UNIV_CODECS`: `q4_0`, `q8_0`, `q4_k`, `iq4_nl`, `nf4`), fused bias in universal NAX, auto-expanded `max_seq` for CSV `--ids`, and aligned `metal_bridge.m` NAX gate (`gen >= (ends_p ? 18 : 17)` + `macOS >= 26.2`). *(Next: Metal 3 `simdgroup_matrix` prefill twin for M1–M4 GGUF + GGUF MoE/GDN/MLA loaders.)*
- [ ] **Native GPU EXL3 (`1.0..8.0` bpw, `MUL1`/`MCG`/`3INST` + In-Register `FWHT-128`):**
  - Zero CPU BF16 decompression; `0 B` TG SRAM SIMD-shuffle `FWHT-128` + `suh`/`svh` on `M=1..16`, and TG-staged 16×16 trellis NAX/Metal-3 prefill on `M >= 32`.
- [ ] **JANGH / JANGH2 / JANGHT / JANGT / JANGTQ (`MXTQ`) / NVFP4 / MXFP4 / MXFP8 / NF4 / GPTQ / AWQ:**
  - Fuse `FWHT-32` into producer epilogues (`RMSNorm`, `SwiGLU`, `mHC collapse`).
  - Add JANGT & NF4 `M >= 32` NAX + Metal 3 prefill; replace JANGT `O(O)` outlier linear scan with bitmask/scatter.
  - Implement native Metal loaders + kernels for `JANGTQ`/`.tq_packed`, `JANGH .qbits`, and 3D/per-expert MoE across NVFP4/MXFP4/MXFP8/FP8/NF4/GPTQ/AWQ.

---

## Wave 3 — Architecture Super-Megakernels

- [x] **Expert-Grouped MoE (`SwitchGLU`/`SwitchMLP`), 2-Launch Shared Expert & Zero-Spill `M=2..16` Verify:**
  - Deleted `for (m = 0; m < M; ++m)` serialized prefill loop; GPU counting-sort + tile planner + `BM=16/64` grouped NAX (`<= 16 KiB` TG SRAM, deterministic `a_ten_s`/`a_ten_tg`) + zero-atomic Unsort+Combine+SharedGate.
  - Zero-spill explicit-scalar `be_m_moe_dedup_{gu_aff,dn_aff,gu_jt,dn_jh,gu_jh}` (`rc == 1` fast path, `-25.5%` MoE verify latency) + 0-ULP exact `M=1 == M=2..16` verify parity.
- [x] **3-Launch Zero-SRAM Fused `mHC` (`M=1` & `M=2..16`) + 2-Launch NAX Prefill `mHC`:**
  - `p_mega_hc_prep` + `p_hc_m1_{down,up_col}_{bf16,aff8}` (`M=1`) + `p_hc_bm8_{down,up_col}_bf16` (`M=2..16`, `<=36` regs, zero `b_hc_m` DRAM) + `p_nax_hc_up_col_{bf16,aff8}` (`M>=64`). *(Next: Sinkhorn-Knopp mHC & Hy4.1 Super-iHC.)*
- [x] **2-Launch `C=32` WY Parallel GDN Prefill + Coalesced `M=1` GDN + `0.35 ms` Zero-Re-Forward SpecDec Rollback:**
  - `p_nax_gdn_wy32_{prep,recur}` + `p_gdn_m1_{conv_qk,recur_vrow,ng}` + `replay_rec_fast` (`0.35 ms` GPU state replay for GDN+PLE rollback, zero 64 MB CPU copy, 100% 0-ULP parity across DFlash2 & Native MTP). *(Next: KDA & Mamba-2 WY twin.)*
- [x] **Live Metal `DFlash2` (`metal_dflash2.h`) + Single-CB GPU-Chained Native `MTP` (`metal_mtp.h`):**
  - **DFlash2 (`--spec auto|dflash2`):** Dynamic conv + bigram selector + zero-spill M-tiled 32K indexed LM head (`8.3 KiB`) + Rule-0 adaptive depth (`Qwen4-JANGHT2.3` `135.8 tok/s` code / `127.8–202.6 tok/s` struct, `Qwen4-6M` `111.3–178.5 tok/s`, 100% `diff=-1` parity on M5 NAX & M3-emul).
  - **Native MTP (`--spec mtp` & `--spec auto` fallback):** Expanded-stream `mHC` MTP (per-stream grouped RMSNorm + auto-detected zero-centered `pre_fc_norm_*` + `fc_hidden`/`fc_embedding` + prompt KV priming + single-CB GPU-chained recursive drafting + 32K indexed LM head + Rule-0 adaptive governor) AND classic `cat2` MTP (`100%` `diff=-1` parity on `Qwen4-6M` `100.3 tok/s` & `Qwen4-JANGHT2.3` `108.3 tok/s`, `120.2 tok/s` M3-emul).
- [x] **Split-KV `Q8_0` FlashDecode + M5 NAX FlashAttention (`D=64/128/256`) + Hybrid SSD Prefix Cache (`--replay`):**
  - `p_sdpa_split_{part,merge}` delivers `96.1–106.5 tok/s` at 2K context on `Qwen4-35B` and `23.1 tok/s` on `Nanbeige4.3-33B`; hybrid SSD prefix cache checkpoints full `KV + GDN + ShortConv + PLE` state with `0-diff` `--replay` parity. *(Next: Sparse QSA/DSA indexer & absorbed MLA.)*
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
14. **Apple M5 Metal 4 `get_left_input_cooperative_tensor<int8_t>` (`ct_a`) + dynamic TG `b_tensor` pointers:** Produces non-deterministic `matmul2d` output on M5 silicon (caught on 3-bit JANGH grouped MoE). Always use direct `tensor<device int8_t>` / `tensor<threadgroup int8_t>` (`a_ten_s`/`a_ten_d`/`a_ten_tg`) with `mode::multiply` and single-buffered static TG pointers (`6.1–9.7 KiB <= 16 KiB`, 100% bit-exact deterministic).
15. **Preloading 8× `float4` rows (`64+` FP32 live regs) inside `M=2..16` fused `mHC` up-collapse or `sx8` shared-X tiles:** Triggers register spills + 2× occupancy cliff (`+85 ms` regression); keep `<= 36` live registers with L1-streamed `low_in` and single base pointers.

---

## Production M1–M5 Crash-Hardening Invariants (Zero Hot-Path Overhead)

Every Apple Silicon kernel, KV cache, drafter, and chat encoder MUST preserve these invariants without adding per-token overhead:

1. **No Dangling References Across Resizable Containers in `Q8_0` KV Append:** Never return `const T&` into a `std::vector` that may reallocate when materializing non-contiguous `K`/`V` temporaries; always use fixed stack `std::optional<T>` / fixed slots (and Blood's ownership model enforces this at compile time).
2. **Learned Attention Sinks Safe Under Quantized `Q8_0` / `FP8` KV Cache (`GPTOSS`, `MiMo-V2-Flash`):** Never abort/fatal on sink-bearing layers when quantized KV is enabled; either route sink layers to native floating `AttentionSinkKVCache` (accepting BOTH `BF16` and `FP16` on cache restore) or initialize online softmax directly with `m_max = sinks[qh], l_sum = 1.0f` (`0` extra HBM/register cost).
3. **Exact Surviving-Context Counting on Multi-Turn Thinking-Drop (`DeepSeek-V4` / `developer` turns):** Never compute `context_len = rendered.len - new_msgs.len` (goes negative if `developer` messages in `new_msgs` are dropped before the last user turn); count surviving indices `idx < context_count` directly during the single filter pass.
4. **Prompt Token-ID Bounds & Non-Empty Validation Before GPU/DFlash2 Dispatch:** Reject empty prompts and any token ID outside `[0, vocab_size)` once at entry (`< 1 µs` CPU, `0.00%` decode overhead) so GPU embed/drafter kernels never dereference OOB rows.
5. **Zero-Dimension & Validity Pre-Dispatch Guards:** Validate `M > 0 && N > 0 && K > 0` and non-null Metal/CUDA buffers before custom kernel dispatch so malformed/empty tensors fail cleanly instead of faulting the GPU.
