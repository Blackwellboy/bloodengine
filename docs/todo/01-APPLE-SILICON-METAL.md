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
  - Wired all GGUF (`5..10, 12..16, 19`), NF4 (`18`), and Dense JANGT (`21`) unpackers in `metal_nax_int8.h` into `enc_lin` / `lin_i8_mode` (verified live across `Q4_0`, `Q8_0`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q3_K_M`, `Q2_K`, `IQ4_NL`, `UD-IQ2_XXS`, `UD-IQ3_XXS`, `NF4`, `JANGT`), fused bias in universal NAX, added GGUF 3D MoE (`OLMoE-1B-7B` `6,905.7 tok/s` PF / `342.7 tok/s` AR with `qk_norm_full`), GGUF GDN `v_tiled` (`Qwen3.5-4B-IQ4_NL` `8,060.1 tok/s` PF / `133.9 tok/s` AR), GGUF Gemma-2/3 4-norm + `emb_scale` + GeGLU + SWA/dual-RoPE (`Gemma-3-4B-Q4_K_M` `9,182.6 tok/s` PF / `121.4 tok/s` AR), GGUF `phi3` fused `attn_qkv`/`ffn_up` split (`Phi-4-mini-Q4_K_M` `9,167.2 tok/s` PF / `123.0 tok/s` AR / `185.0 tok/s` SAM), GGUF `granite` 4-multiplier scaling (`Granite-3.3-2B-Q4_K_M` `11,607.6 tok/s` PF / `182.5 tok/s` AR), and `Mistral-7B-Q4_K_M` (`5,049.8 tok/s` PF / `81.9 tok/s` AR).
  - [ ] **`GGUF IQ3_XXS` Fast Path:** Replace slow generic scalar `be_m_gemv_gguf_ext` / `nax_unpack_gguf_ext` on `IQ3_XXS` (`618 PF / 28.6 AR / 34.2 M3`) with dedicated `be_m_gemv_gguf_iq3_xxs_fast` + `be_m5_deq_row_i8` coalesced unpack + Metal 3 `h8x8` twin.
- [x] **Native Compressed GPU `EXL3` (`metal_exl3.h`, `1.0..8.0` bpw, `MUL1`/`MCG`/`3INST` + In-Register `FWHT-128` + Hoisted Zero-Shuffle Window + Metal 3 `h8x8` Prefill):**
  - Eliminated CPU BF16 decompression; replaced 32-shuffle `exl3_extract_state_reg` with hoisted zero-shuffle L1-window (`EXL3_HOIST_WIN` + `exl3_win_state`) + lazy `(FC_BITS2, FC_VARIANT)` specialization (`bits2=2..16 x var=0..2`, `8/8` CPU-ref unit tests PASS `<= 2.0e-5`, `7/7` X-Ray `CLEAN`) + strided Metal 3 `be_m3_qmm_bf16_h8x8_32x64` (`7,936 B <= 8 KiB`) tiled EXL3 prefill.
  - Verified live on `Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw` (`1,197.8 tok/s` 2K PF / **`12.34 tok/s`** AR [`2.79×`] / `10,332.7` 4T RAM `0-ULP` PASS / `B=4 34.36 PASS` / `B=8 45.96` / Metal 3 **`193.9 tok/s` [`4.6×`]**) and `Qwen3.5-4B-exl3-4.00bpw` (`2.86 GB`, **`5,781.6 tok/s`** 2K PF / **`79.25 tok/s`** AR).
- [x] **JANGH / JANGH2 / JANGHT / JANGT / Bonsai Ternary / NVFP4 / MXFP4 / MXFP8 / FP8 E4M3:**
  - Zero-alloca `vec<float, 8>` `BM=64` M5 NAX Grouped MoE (`be_m5_moe_gu_jangh{2,3}_g64_bm64`, `be_m5_moe_dn_jangh3_g64_bm64`, `be_m5_moe_{gu,dn}_mxfp4_bm64`, all `<= 15.6 KiB` TG SRAM, `PSO MaxT=1024`, `0` array spills) slashed `MiniCPM-o-5.5-JANGH2` MoE prefill **`7.32×`** (`1,167.5 -> 159.4 ms`) and 2K PF **`4.24×`** (`1,551.9 -> 6,578.6 tok/s`), and drove 49L 256E `Flint-40B-A2.5B-JANGH2` to **`5,155.6 tok/s`** 2K PF / **`142.0 tok/s`** AR (`859.0` M3) with learned sinks + NoPE + sigmoid routing!
  - Live-verified native `NVFP4` (`Qwen3.5-4B-nvfp4` `7,204.9 tok/s` PF / `158.0 tok/s` AR), `MXFP4` (`Gemma-4-12B` `2,265.1 tok/s` PF / `56.9 tok/s` AR; `Gemma-4-26B-A4B` `106.3 tok/s` AR / `119.0 tok/s` SAM), `FP8 E4M3` block-128 (`Qwen3-4B-FP8` `7,978.7 tok/s` PF / `89.1 tok/s` AR / `101.6 tok/s` SAM), `MXFP8` (`Qwen3-4B-mxfp8` with `be_m_embed_mxfp8` `7,969.6 tok/s` PF / `104.9 tok/s` AR / `1,184.9 tok/s` M3, `48/48` SAM PASS), and `Bonsai-2.5-27B` 2-bit Ternary + `FWHT-1024` (`1,250.3 tok/s` PF / `37.8 tok/s` AR + Native MTP `48/48` PASS).
  - Full `scripts/be_metal_xray.py` local PSO audit: **`355 / 355` kernels PASS (`0` AIR errors, `0` PSO errors, `0` kernels `< 1024` MaxT)**; Clang `-Wall` `0` warnings across `metal_engine.mm`, `metal_diffusion.mm`, and `metal_audio.mm`.
  - [ ] Fuse `FWHT-32` into producer epilogues (`RMSNorm`, `SwiGLU`, `mHC collapse`), replace `JANGT` `O(O)` outlier linear scan with bitmask/scatter, and kill remaining `metal-xray` `ALLOCA > 64 B` spills in `be_m5_moe_gu_jangt_g64_bm64` (`476 B`), `be_m5_hc_up_collapse_aff8` (`320 B`), `be_m5_gdn_wy32_{prep,recur}_nax` (`864–960 B`), and `be_m5_flash_attn_q8_nax_d{64,128}` (`256 B`).
  - [ ] Implement native Metal loaders + kernels for `JANGTQ`/`.tq_packed`, `JANGH .qbits`, and 3D/per-expert MoE across `NVFP4`/`MXFP8`/`FP8`/`NF4`/`GPTQ`/`AWQ`.

---

## Wave 3 — Architecture Super-Megakernels

- [x] **Expert-Grouped MoE (`SwitchGLU`/`SwitchMLP`), 2-Launch Shared Expert & Zero-Spill `M=2..16` Verify:**
  - Deleted `for (m = 0; m < M; ++m)` serialized prefill loop; GPU counting-sort + tile planner + `BM=16/64` grouped NAX (`<= 16 KiB` TG SRAM, deterministic `a_ten_s`/`a_ten_tg`) + zero-atomic Unsort+Combine+SharedGate.
  - Zero-spill explicit-scalar `be_m_moe_dedup_{gu_aff,dn_aff,gu_jt,dn_jh,gu_jh}` (`rc == 1` fast path, `-25.5%` MoE verify latency) + 0-ULP exact `M=1 == M=2..16` verify parity.
- [x] **3-Launch Zero-SRAM Fused `mHC` (`M=1` & `M=2..16`) + 2-Launch NAX Prefill `mHC`:**
  - `p_mega_hc_prep` + `p_hc_m1_{down,up_col}_{bf16,aff8}` (`M=1`) + `p_hc_bm8_{down,up_col}_bf16` (`M=2..16`, `<=36` regs, zero `b_hc_m` DRAM) + `p_nax_hc_up_col_{bf16,aff8}` (`M>=64`). *(Next: Sinkhorn-Knopp mHC & Hy4.1 Super-iHC.)*
- [x] **2-Launch `C=32` WY Parallel GDN Prefill (Exact FP32 Forward-Substitution) + Coalesced `M=1` GDN + `0.35 ms` Zero-Re-Forward SpecDec Rollback:**
  - Replaced ill-conditioned 6-MMA nilpotent matrix powers `(I+B)(I+B^2)(I+B^4)(I+B^8)` in `be_m5_gdn_wy32_prep_nax` (`4,480 B` TG, stride-33 zero bank conflict) and `be_m5_gdn_chunk16_nax` (`4,608 B`, stride-17) + fixed SIMD WAR race in `be_m3_gdn_wy32_prep_sg` (`6,400 B`, `CLEAN`) and loop-carried `sm[2][4]` WAR race in `be_m_gdn_m1_conv_qknorm` + full-FP32 GDN NAX `matmul2d`, eliminating long-context (`M>=1536`) `gdn_st` blowup (`2.809e+29 -> NaN`) and verifying `0` non-finite warnings + `unique_of_6=1` bit-exactness across `Qwen4-35B-JANG_6M` (`4,577.5` cold 2K / `24,805.9` T3 RAM `0-ULP` / `188.4` SAM `64/64 PASS` / `B=4 205.2 PASS` / `B=8 339.4`) and `Qwen3.6-27B-MXFP4-MTP` (`1,398.0` 2K PF / `4T RAM PASS` / `MTP 64/64 PASS`).
  - Fixed `sm0[0]` threadgroup WAR race in `be_m_ple_gate_scale_batched` & `be_m_ple_inject` (`144 B` TG SRAM, `CLEAN`, dedicated `sm_dot[8], sm_out[2]`) -> `6/6` bit-exact determinism on `Qwen4-35B`. *(Next: KDA & Mamba-2 WY twin.)*
- [x] **Live Metal `DFlash2` (`metal_dflash2.h`) + Single-CB GPU-Chained Native `MTP` (`metal_mtp.h`):**
  - **DFlash2 (`--spec auto|dflash2`):** Dynamic conv + bigram selector + zero-spill M-tiled 32K indexed LM head (`8.3 KiB`) + Rule-0 adaptive depth (`Qwen4-JANGHT2.3` `135.8 tok/s` code / `127.8–202.6 tok/s` struct, `Qwen4-6M` `111.3–178.5 tok/s`, 100% `diff=-1` parity on M5 NAX & M3-emul).
  - **Native MTP (`--spec mtp` & `--spec auto` fallback):** Expanded-stream `mHC` MTP (per-stream grouped RMSNorm + auto-detected zero-centered `pre_fc_norm_*` + `fc_hidden`/`fc_embedding` + prompt KV priming + single-CB GPU-chained recursive drafting + 32K indexed LM head + Rule-0 adaptive governor) AND classic `cat2` MTP (`100%` `diff=-1` parity on `Qwen4-6M` `100.3 tok/s` & `Qwen4-JANGHT2.3` `108.3 tok/s`, `120.2 tok/s` M3-emul).
- [x] **Split-KV `Q8_0` FlashDecode + M5 NAX FlashAttention (`D=64/128/256/512`) + Learned Sinks + Absorbed MLA + Multi-Family Architecture Coverage:**
  - `p_sdpa_split_{part,merge}` + zero-TG-SRAM 2-half `HD=512` `fast4sg + splitkv` (`Gemma-4-12B-MXFP4` `947 -> 2,265.1 tok/s` PF `+2.39×`, `8.99 -> 50.85 tok/s` 2K AR `+5.66×`, `Gemma-4-26B-A4B` `106.3 tok/s` AR / `119.0 tok/s` SAM), zero-hot-loop-overhead learned attention sinks (`softmax_offset` / `sinks` across `fast4sg`, `splitkv_merge`, and `nax_fa_d{64,128,256}` — live on `Flint-40B-A2.5B-JANGH2` `5,155.6 tok/s` PF / `142.0 tok/s` AR!), Absorbed MLA (`DeepSeek-V2-Lite-4bit` `7.6 MB` latent KV `42×` savings, `216.2 tok/s` AR, `1,303.6 tok/s` M3, interleaved RoPE fixed), `Ripple-65B-JANGH2` (`463.0 tok/s` PF / `17.7 tok/s` SAM `+61%`), `LFM2.5-24B-A2B-JANGH2` (`186.4 tok/s` AR / `259.6 tok/s` SAM), `Diplodocus` (`k2_horizon` `4,148.1 tok/s` PF / `80.9 tok/s` AR), `MiniCPM5-2B` (`12,606.5 tok/s` GGUF Q8_0 / `12,179.0 tok/s` JANG_8M), and hybrid SSD prefix cache (`KV + GDN + ShortConv + PLE` `0-diff` `--replay`).
  - [x] **Universal M1–M5 Tiled Absorbed FlashMLA (`metal_mla_frontier.h`, `BM=16`, `7,680 B <= 8 KiB`):** Replaced scalar `M>=32` MLA prefill + added `64 B` 1-pass MLA decode & ragged batch (`DeepSeek-V2-Lite` **`4,008 tok/s`** 2K PF [`3.2×`], `162.7 tok/s` AR, `B=4 PASS`, `B=8 526.8 tok/s`).
  - [x] **Wave 10E Multi-Turn RAM/SSD Prefix Cache, Continuous Ragged Batching (`B=1..32`), Native Metal ViT VL, & Omnimodal Diffusion/Video/Audio Live Gates:**
    - **Native Metal ViT (`metal_vit.h`, 5/5 `CLEAN`):** 24/27L Universal M1–M5 ViT + bilinear `pos_embed` + 2D RoPE + `2×2` PatchMerger + GPU scatter + 64-bit `cur_media_hash` prefix-cache isolation (`reel-4b-vl-r6-jang4l`: `ttft 48.38 -> 7.50 ms` [`6.45×`], `same_img_parity=PASS`, `diff_img_isolated=PASS`, `vl_mt_parity=PASS`).
    - **Full 128-Expert Parallel Affine MoE (`Gemma-4-26B-A4B-it-JANG_4M`, `14.73 GB`):** Fixed `switch_mlp` loading + generalized `is_g4_parallel_moe` to Affine `kind=4` + upgraded `be_m_mega_qknorm_rope_kvq8{_ragged}` (`s_vec[512]`, `k_eq_v`, `use_v_norm`, NoPE) + `!batch_parity` guard on `sg32` (`2,196.4` 2K PF / `87.1` AR / `18,720.1` 4T RAM `0-ULP PASS` / `B=4 211.1` [`206.4` `0-ULP PASS`] / `B=8 294.8` / M3 `1,270.9 PF / 102.0 dec`).
    - **`Qwen3DSparkModel` (`openbmb/MiniCPM5-2B-DSpark`):** Added top-level `mask_token_id` parsing + verified `MiniCPM5-2B-MLX` (`12,058.2` 2K PF / `180.0` AR / `80,702.6` 4T RAM `PASS` / **`DSpark 64/64 PASS`** / `B=4 365.9 PASS` / `B=8 748.4` / M3 `2,113.8 PF`).
    - **Live Omnimodal Metal Diffusion & 3D Video (`metal_diffusion.mm`) + Audio (`metal_audio.mm`):** `FLUX.2-klein-4B` `512×512 4-step` (`BF16 1312.6`, `INT8 1293.3`, `FP8 1308.7`, `MFLUX-Q4 1527.0 ms/step`, `786,432/786,432` finite), Diffusers `Wan2.1-T2V-1.3B` `9×128×128` 3D Video (`F32 145.2`, `BF16 140.0`, **`INT8 128.7`**, **`FP8 132.0 ms/step`**, `vae3d 418 ms`, `442,368/442,368` finite, `temp_corr 0.959`), and `Parakeet-TDT-0.6B-v3` (`56.5×` RTFx).
  - [ ] **Surfaced Model-Family Loader Gaps (Remaining Backlog):**
    - **`Inkling-2-Mini` (`inkling2_loop_text`):** Wire 3-pass `loop_config` (`core_start=6, core_end=18, num_passes=3, gate_rank=64`), relative positional attention (`d_rel=16, rel_extent=1024`), `sconv_kernel_size=4`, `n_layers_per_attn_res_block=6`, and `mlp_gate_softcap=4.0 / mlp_up_softcap=25.0`.
    - **`Gemma-4-E2B / E4B` (`gemma4_text` w/ `ple=256, kv_sh=20`):** Wire Gemma-4 per-layer embeddings (`embed_tokens_per_layer` + `per_layer_model_projection` + `per_layer_input_gate` + `per_layer_projection`) and KV-sharing across top 20 layers (`12B` and `26B-A4B` already 100% coherent).
    - **`Raptor-0.7` (`spark2_5`):** Support `model.embedding.*`, fused `self_attn.q_k_v_proj.*`, `headwise_attn_output_gate` (`g_proj` `N=QH`), and `hidden_act=gelu`.
    - **3-Bit JANGH `BeBakerSam` Late-Token Parity (`idx=16..42`):** Bisect `be_m_moe_dedup_dn_jh` `3b` reduction order (`Flint-40B` `diff=19`) so `BeBakerSam` achieves `48/48` `0-ULP` parity everywhere.
- [ ] **Async NVMe PLE / Engram Prefetch + GPU Gather:**
  - Dedicated background `pread + F_NOCACHE` worker pool coalescing contiguous 4K pages up to 2 MiB overlapped behind layers `0..L_ple-1`; GPU-resident gather (`< 6 µs`) under `--ple-vram` / `--engram-vram`; batched `be_m_ple_gate_scale_batched` + `conv_add` (kill 4-TG serial `M` loop).
- [ ] **Optional CoreML ANE Concurrent Coprocessor (M1–M5 Max only, auto-disabled on M5 Ultra):**
  - Pure MIL `.mlpackage` for concurrent SharedExpert/dense FFN gated on `MLComputePlan` (`ane_ops > 0 && gpu_ops == 0`), cosine `>= 0.999`, `S % 32 == 0`, FP16 `<= 2048` ceiling, and `PIN_SAFETY_TAIL = 8` ring buffer.

---

## Wave 4 — Non-Metal-4 / Older Apple Silicon (`M1–M4` / `Apple7–Apple9` / `BE_EMULATE_NO_NAX=1`) Extreme Speedup Roadmap

> **Design Rule:** Older Apple Silicon (`M1`/`M2` `Apple7/8` fixed 32 KiB TG SRAM partitions, `M3`/`M4` `Apple9` Dynamic Caching 64 KiB unified SRAM, NO Metal 4.0 NAX) MUST NOT be second-class fallback paths. Every quant family AND every model family needs a first-class Metal 3 prefill (`simdgroup_half8x8` `32×64` / `simdgroup_float8x8` `16×32`), decode (`qmv_fast` `2–4 rows/SG`), verify (`BM=8/16`), and SpecDec kernel audited by `scripts/be_metal_xray.py` (`0` spills, `0` bank conflicts, `<= 8 KiB` TG SRAM on `Apple7/8` for 4 TGs/core, `<= 16 KiB` max) and CI-verified under `BE_EMULATE_NO_NAX=1`!

### 4A. Core `Apple7/8` (`M1/M2`) vs `Apple9` (`M3/M4`) Architectural Rules

- [ ] **Strict Fixed-Partition `<= 8 KiB` TG SRAM Tier for `Apple7/8` (`M1/M2`):** On `Apple7/8`, TG SRAM `<= 8,192 B` unlocks **4 TGs/core** (`<= 10,922 B` = 3, `<= 16,384 B` = 2, `> 16,384 B` = 1 TG/core cliff!). Follow `be_m3_qmm_gguf_q8_0_h8x8_32x64` (`7,936 B`, `0 B` alloca, `PSO MaxT=1024`, live-verified **`6×` speedup `212 -> 1,232.8 tok/s`**!) across ALL Metal 3 quantized GEMM kernels.
- [ ] **Dual-PSO Cross-Generation Gating via `metal-xray pick` (`Apple7/8` vs `Apple9/10`):** Never apply `#pragma clang loop unroll(disable)` unconditionally (wins `3.0–4.7×` on M1/M2 `384->640` threads/TG while regressing `0.88×` on M4 Pro and `0.38×` on M5 Max!). Compile paired PSOs and dispatch dynamically via `pso.maxTotalThreadsPerThreadgroup` + cached `~/.metal-xray/pick.json`.
- [ ] **`Apple7` (`M1`) `8 KiB` Constant-Cache Cliff Protection:** Never put `> 4 KiB` divergent lookup tables (`BeIqGrids` `33 KiB`, trellis LUTs) in `constant` address space on M1; keep in `device const` L1 or bitwise register math (`0x6400` FP16 magic-bias nibble unpack + `select(h, -h, bool4)`).
- [ ] **FP16 Overflow & Dynamic Scaling Guard (`BF_MMA=0` on `M1/M2`):** `Apple7/8` lacks native `simdgroup_bfloat8x8`; run `simdgroup_half8x8 -> float8x8` with per-row power-of-2 exponent scaling (or `clamp(..., -65504, 65504)` on weights + FP32 accumulation) so BOS/sink outliers (`> 65,504`) and `UE8M0` scales (`2^-127..2^127`) NEVER produce `Inf*0 = NaN`!
- [ ] **Metal 3 Sorted Expert-Grouped MoE Prefill (`BM=32, BN=64` `simdgroup_half8x8`, ZERO NAX):** Replace slow `M=1` / `BM=8` non-NAX MoE loops (`Qwen4-35B` `445 tok/s` M3, `MiniCPM-o-5.5` `421–620 tok/s` M3, `Gemma-4-26B` `489 tok/s` M3) with full sorted tile-planned `simdgroup_half8x8` `32×64` grouped MoE (`<= 8–12 KiB` TG SRAM) across `Affine 2..8b`, `JANGH2/3`, `JANGT 1..3b`, `MXFP4/NVFP4`, and `GGUF MoE` — targeting **`1,500–2,500+ pp/s`** on M4 Max (`NO_NAX`)!
- [ ] **Metal 3 FlashAttention-2 (`simdgroup_half8x8` `D=64/128/256/512`) & Chunked WY GDN/KDA:** Add non-NAX `simdgroup_half8x8` `Q8_0` FlashAttention prefill (eliminating scalar `p_sdpa_fast4sg` `O(S^2)` prefill overhead on M1–M4) + non-NAX `C=16/32` WY GDN/KDA GEMM (`simdgroup_half8x8` `WY` factors).

### 4B. Exhaustive Per-Quant-Type Non-Metal-4 (`M1–M4`) Speedup Checklist

| Quant Family | Current `BE_EMULATE_NO_NAX=1` (`M=512` PF / AR) | Missing / Target Metal 3 (`M1–M4`) Extreme Kernel | Target `M3/M4 Max` Speedup |
|---|---|---|---|
| **`GGUF Q8_0`** (`kind=7`) | **`1,232.8 tok/s`** *(Wave 9F `be_m3_qmm_gguf_q8_0_h8x8_32x64` landed!)* / `72.8–109.3` | Done (`7,936 B` TG, `0 B` alloca); add fused Gate+Up+SwiGLU `h8x8` twin | **`~6×`** *(landed!)* -> `1.3×` more |
| **`GGUF Q4_K / Q6_K / Q4_0`** (`8/10/5`) | **`1,036–1,352 tok/s`** / `84–298` | Upgrade `Q4_K`/`Q6_K` `be_m_gemv_gguf_*` to coalesced `uint4` loads (`4B->16B`), shrink `h8x8` TG SRAM `<= 8 KiB` for `Apple7/8`, add sorted Metal 3 `GGUF MoE` `h8x8` | `+1.4–2.5×` M1–M4 PF & `+20%` AR |
| **`GGUF Q5_K / Q3_K / Q2_K / Q4_1 / Q5_0 / Q5_1`** (`9/15/16/6/13/14`) | `182–261 tok/s` *(falls back to `M=1` GEMV!)* | Add dedicated `be_m3_qmm_gguf_{q5_k,q3_k,q2_k,q4_1,q5_0}_h8x8_32x64` (`<= 8 KiB` TG SRAM, `0 B` alloca) | **`5–7×`** M1–M4 PF (`182 -> 1,100+ tok/s`) |
| **`GGUF IQ4_NL / IQ4_XS / IQ2_XXS / IQ3_XXS / IQ1_S / IQ1_M / TQ1_0 / TQ2_0`** (`12/19`) | `34–463 tok/s` (`IQ3_XXS` `34.2`, `IQ2_XXS` `166.0`, `IQ4_NL` `463.3`) | Dedicated `be_m3_qmm_gguf_{iq4_nl,iq2_xxs,iq3_xxs,iq1_s,tq2_0}_h8x8_32x64` with `device const` L1 `BeIqGrids` (zero `constant` cache cliff on M1) + fast `IQ3_XXS` decode GEMV | **`3–25×`** M1–M4 PF & `3×` `IQ3_XXS` AR |
| **`EXL3`** (`1.0..8.0 bpw`, `kind=23/24`) | `470.5 tok/s` / `77.0` | Compile-time `BITS2={6,7,8,12,16}` zero-SMEM register decode GEMV + `be_m3_qmm_exl3_h8x8_32x64` TG-staged `16×16` trellis `h8x8` prefill + `pick` dual-PSO unroll gate for M1/M2 vs M3/M4 | **`2.5–3×`** M1–M4 PF & `+25%` AR |
| **`NVFP4` (`g16`) & `MXFP4` (`g32`)** (`kind=17`) | `489–682 tok/s` / `51–151` | `be_m3_qmm_fp4_micro_h8x8_32x64` with bitwise register `E2M1` unpack (`0` LUTs, `float` `UE8M0` scale -> `half` safe clamp) + Metal 3 sorted `MXFP4/NVFP4` MoE `h8x8` | **`2–3×`** M1–M4 PF (`489 -> 1,300+ tok/s`) |
| **`MXFP8` (`kind=22`) & `FP8 E4M3` (`kind=11`)** | `693–1,176 tok/s` / `82–96` | `be_m3_qmm_{mxfp8,fp8_blk128}_h8x8_32x64` (`16B` `uint4` coalesced loads, `<= 8 KiB` TG SRAM) + fused Gate+Up+SwiGLU | **`1.8–2.5×`** M1–M4 PF |
| **`JANG` / `MLX` Affine `2..8b` (`g32/64/128`)** (`kind=4`) | `177–2,098 tok/s` / `23–151` | Tune `be_m_qmm_aff_sg32_bm16` (`LiveRegs=1096`, `sW[1024]` bank conflict -> XOR swizzle + `Apple7/8` `pick` dual-PSO), add `be_m3_qmm_aff_fgu_h8x8` fused Gate+Up, & sorted Metal 3 Affine MoE `h8x8` | **`1.8–3.5×`** M1–M4 dense + MoE PF |
| **`JANGH2/3` (`H32`), `JANGT` (`H128`), `JANGHT` (`20/21`), `Bonsai Ternary`** | `86–704 tok/s` / `10–177` | `be_m3_qmm_{jangh,jangt}_h8x8_32x64` (FP32 shifted-lattice acc for `JANGT`!), fused `FWHT-32`/`FWHT-128`/`FWHT-1024` epilogues, & sorted Metal 3 `JANGH`/`JANGT` MoE `h8x8` | **`3–5×`** M1–M4 PF (`421 -> 1,800+ tok/s`) |
| **`NF4` (`18`) / `GPTQ` / `AWQ` / `BF16` (`2`)** | `NF4` `M=1` fallback on M3 | `be_m3_qmm_nf4_h8x8_32x64` + `<= 8 KiB` BF16 `h8x8` GEMM + `F16` dynamic-scale pipeline for M1/M2 (`BF_MMA=0`) | **`4–8×`** M1–M4 `NF4` PF |

### 4C. Exhaustive Per-Model-Family Non-Metal-4 (`M1–M4`) Speedup Checklist

- [ ] **`Qwen3.5` / `Qwen4-35B-A3B` (`GDN` + `QSA` + `4-stream mHC` + `256E MoE` + `PLE`):** Metal 3 sorted `JANGT`/`JANGH`/`Affine` MoE `h8x8` (`445 -> 2,000+ pp/s` M4 Max), non-NAX `C=32` WY GDN `h8x8`, zero-SRAM `mHC` `BM=8/16`, `DFlash2` + Single-CB Native `MTP` (`120–130+ tok/s` already verified under `NO_NAX=1`!), and `PLE` async `F_NOCACHE` prefetch.
- [ ] **`MiniCPM-o-5.5` & `Flint-40B-A2.5B` (`40–49L 256E` `JANGH2`/`Affine` + GDN):** Metal 3 sorted `2b/3b JANGH` & `4b/6b Affine` MoE `h8x8` (`421–620 -> 2,000+ pp/s` M4 Max) + fix GDN `BeBakerSam` `0-ULP` parity.
- [ ] **`Gemma-3` & `Gemma-4` (`4B`/`12B`/`26B-A4B`/`E2B`/`E4B`, `HD=256/512`, `k_eq_v`, `SWA`):** Non-NAX `simdgroup_half8x8` `HD=256/512` FlashAttention-2 prefill + Metal 3 `MXFP4` dense & parallel-MoE `h8x8` (`489 -> 1,500+ pp/s` M4 Max) + `E2B/E4B` PLE & 20-layer KV-sharing.
- [ ] **`Ripple-65B` (`ricursive` 80L Dense `JANGH2`, ValRes, `g_proj`, `clamp=20`, SWA/NoPE):** Metal 3 `JANGH2` `h8x8` `32×64` (`86 -> 300+ pp/s` M4 Max) + fused `g_proj` SDPA gate + `BeBakerSam` (`+61%` verified!).
- [ ] **`LFM2.5-24B-A2B` / `LFM2-8B-A1B` (`ShortConv` + `32/64E` MoE):** Metal 3 sorted `JANGH2`/`Affine`/`GGUF` MoE `h8x8` (`704 -> 2,000+ pp/s` M4 Max) + fused `ShortConv`+norm + `BeBakerSam` (`259.6 tok/s` verified!).
- [ ] **`DeepSeek-V2 / V3 / V4.1` & `Ling-3.2/3.3` & `Hy4.1` (`Absorbed MLA`, `DSA`/`CSA`, `KDA`, `Super-iHC`, `384–512E MoE`, `Engram`):** Metal 3 absorbed-MLA `h8x8` latent attention (`42–85×` KV savings critical on 16–64 GB M1–M4 Macs!), Metal 3 `KDA` WY prefill, Metal 3 `512E` `LatentMoE` `NVFP4`/`JANGT` `h8x8`, and `F_NOCACHE` zero-UBC `Engram` streaming.
- [ ] **`Muse-Glimmer-30B` / `Nanbeige4.3-33B` / `Bonsai-2.5-27B` / `Diplodocus` (`k2_horizon`) / `MiniCPM5-2B` (`DSpark`):** Metal 3 `Affine`/`JANGH2`/`Bonsai Ternary`/`GGUF`/`EXL3` `h8x8` prefill (`155–720 -> 800–2,500+ pp/s` M4 Max), `Qwen3-GQA` `DSpark` drafter support, and Native `MTP` (`classic_cat2`) + `DFlash2` parity under `NO_NAX=1`.
- [ ] **`OLMoE` / `Llama-3` / `Mistral` / `Inkling-2-Mini` / `Raptor-0.7` (`spark2_5`):** Metal 3 `GGUF MoE` `h8x8` (`OLMoE` `833 -> 2,500+ pp/s`), `Mistral`/`Llama-3` `h8x8` `<= 8 KiB` for M1/M2 (`632–1,077 -> 1,500–2,500+ pp/s`), plus `Inkling-2-Mini` 3-pass loop + `Raptor-0.7` loader.
- [ ] **Omnimodal Metal 3 (`FLUX.2` Image/Edit, `Wan 2.1` 3D Video, `Parakeet-TDT` ASR, `ViT`):** Keep `metal_diffusion.mm` (`64×32` `be_diff_qsgemm_f16` + `14.75 KiB` FlashAttention) and `metal_audio.mm` (`32×32` `h8x8`) at `<= 8–15 KiB` TG SRAM with Tiled VAE for 16–32 GB M1–M4 Macs!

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
16. **Nilpotent Matrix-Power Series `(I+B)(I+B^2)(I+B^4)(I+B^8)` for GDN Chunk Inversion (`T_inv = (I - B)^-1`):** Suffers catastrophic cancellation (`B^8` up to `6,435`) when keys are collinear and `beta -> 1`, causing spectral radius `> 1` and exponential `gdn_st` blowup (`2.809e+29 -> NaN`) by `M >= 1536`. Always use exact FP32 barrier-safe triangular forward substitution (`<= 4.6 KiB` TG SRAM, padded stride `33`/`17` for `0` bank conflicts).

---

## Production M1–M5 Crash-Hardening Invariants (Zero Hot-Path Overhead)

Every Apple Silicon kernel, KV cache, drafter, and chat encoder MUST preserve these invariants without adding per-token overhead:

1. **No Dangling References Across Resizable Containers in `Q8_0` KV Append:** Never return `const T&` into a `std::vector` that may reallocate when materializing non-contiguous `K`/`V` temporaries; always use fixed stack `std::optional<T>` / fixed slots (and Blood's ownership model enforces this at compile time).
2. **Learned Attention Sinks Safe Under Quantized `Q8_0` / `FP8` KV Cache (`GPTOSS`, `MiMo-V2-Flash`):** Never abort/fatal on sink-bearing layers when quantized KV is enabled; either route sink layers to native floating `AttentionSinkKVCache` (accepting BOTH `BF16` and `FP16` on cache restore) or initialize online softmax directly with `m_max = sinks[qh], l_sum = 1.0f` (`0` extra HBM/register cost).
3. **Exact Surviving-Context Counting on Multi-Turn Thinking-Drop (`DeepSeek-V4` / `developer` turns):** Never compute `context_len = rendered.len - new_msgs.len` (goes negative if `developer` messages in `new_msgs` are dropped before the last user turn); count surviving indices `idx < context_count` directly during the single filter pass.
4. **Prompt Token-ID Bounds & Non-Empty Validation Before GPU/DFlash2 Dispatch:** Reject empty prompts and any token ID outside `[0, vocab_size)` once at entry (`< 1 µs` CPU, `0.00%` decode overhead) so GPU embed/drafter kernels never dereference OOB rows.
5. **Zero-Dimension & Validity Pre-Dispatch Guards:** Validate `M > 0 && N > 0 && K > 0` and non-null Metal/CUDA buffers before custom kernel dispatch so malformed/empty tensors fail cleanly instead of faulting the GPU.
