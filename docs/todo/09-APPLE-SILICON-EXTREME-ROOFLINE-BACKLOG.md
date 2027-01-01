# 09 — Apple Silicon Extreme Bandwidth, Raw Compute, Lossless Cache & Omnimodal Roofline Backlog

> **Mission:** Saturate hardware memory bandwidth (`>= 85–92%` of LPDDR5X peak) and raw compute (`>= 70–85%` of M5 NAX / M1–M4 `half8x8` peak) across **every model family**, **every quant codec**, **every decoding/prefill/SpecDec regime**, **every lossless RAM/SSD prefix cache & SSD expert lookahead path**, **every image/edit/video/audio/TTS/decision modality**, and **Blood `v0.0.30+` sub-10 ns zero-alloc control plane** — on BOTH M5 Metal 4.0 NAX and M1–M4 Metal 3.2 (`BE_EMULATE_NO_NAX=1`).
>
> This is a living, exhaustive multi-wave tracker. Every item below stays `[ ]` until wired end-to-end, verified for numerical/0-ULP parity on live silicon, and benchmarked with clock-matched before/after measurements.

---

## 1. Physical Silicon Roofline Targets (`@ sub-10ns Blood v0.0.30 Core`)

| Silicon Target | Memory BW Peak | Target AR Decode BW Eff. | Compute Peak (INT8 / FP16) | Target Cold Prefill Eff. | NVMe / Fabric Ceiling |
|---|---:|---:|---:|---:|---|
| **Apple M5 Max (40c, 128 GiB)** | `~614 GB/s` (`48 MB` SLC) | `>= 85–92%` (`520–565 GB/s`) | `~108–116 TOPS` / `~52 TF` | `>= 70–85%` (`35B >= 5K`, `27B >= 1.5K`, `30B >= 2K pp/s`) | `~10+ GB/s` NVMe (`~20+ GB/s` compressed) |
| **Apple M5 Ultra (80c, 256–512 GiB)** | `~1,228 GB/s` (`~26 µs` UF) | `>= 82–90%` (`1.0+ TB/s`) | `~216–232 TOPS` / `~104 TF` | `>= 70–82%` (zero extra intra-layer barriers) | Dual-die + `80 Gbps` TB5 |
| **Apple M4 Max (40c)** | `~546 GB/s` | `>= 85–90%` (`465–490 GB/s`) | Metal 3.2 `half8x8` | `>= 70–80%` (`prefill_chunk=1024`, `0` scalar fallbacks) | `~7–8 GB/s` NVMe |
| **Apple M1/M2/M3 Max & 16 GB Base** | `100–400 GB/s` | `>= 82–88%` (`BF_MMA=0` M1/M2) | Metal 3.2 `half8x8` | `>= 68–78%` + strict `16 GB` Jetsam safety | `3–7 GB/s` NVMe (`0 MB` RAM growth SSD cache) |
| **Blood `v0.0.30+` Control Plane** | L1/L2 resident SoA | `0` allocs / `0` copies | `@budget(0, 0)` + `std.simd` | `< 10 ns/slot` scheduler, `< 5 µs/tok` total host tax | Single-crossing C ABI v2 (`~150 ns`) |

### Verified Blood `v0.0.30` Sub-10ns & Multi-GB/s Baselines (Already Shipped — Guard Against Regressions!)
- [x] `UmaMemoryGuard` ceilings: **`0.79 ns/iter`**
- [x] `Engram` n-gram row hash: **`1.02 ns/iter`**
- [x] `Merkle` 4K SoA O(1) lookup: **`1.45 ns/iter`**
- [x] `SpecTree` SoA winning branch: **`2.69 ns/iter`** (`4.90×` faster)
- [x] `SsdOldestCachePool` O(1) touch: **`4.55 ns/iter`**
- [x] `BatchScheduler` v2 16-slot aligned step: **`9.81 ns/iter`** (`0.61 ns/slot`, `6.12×` faster)
- [x] `is_finite_f32_slab` DiskCache poison guard: **`30.40 ns`** (**`135 GB/s`**)
- [x] `SpecialTokenTrie` 4 KiB / 32 specials: **`61.25 ns`** (**`66.9 GB/s`**)
- [x] Full `sampling_params` v2 pipeline (`min_p`/`top_k`/`DRY`/`XTC`/`TFS`/`typical_p`): **`1.33–3.84 µs`** (`15.9–18.9×` faster)

---

## 2. Per-Quant-Codec Extreme Bandwidth & Compute Saturation (ALL 18+ Codec Families)

Every codec MUST saturate `>= 85%` LPDDR5X bandwidth on `M=1` decode AND eliminate DRAM dequantization round-trips on `M >= 8` / `M >= 32` prefill across BOTH M5 NAX and M1–M4 Metal 3.2:

### 2A. Affine / MLX (`2, 3, 4, 5, 6, 8-bit`, `gs = 32, 64, 128`)
- [ ] Single-pass register-dequant fused NAX `be_m5_qmm_aff_b4_fgu_128x64` (eliminating `b_nax_w` + `b_gate` DRAM round-trips on large dense MLPs like `Muse-Glimmer-30B` & `Qwen3.8-27B`, saving `380–650 ms` per `pp2048`).
- [ ] Extend single-pass register-dequant NAX (`0` DRAM weight materialization) to **all** Affine bit widths (`2, 3, 5, 6, 8-bit`, `gs=32/64/128`), not just `4-bit`.
- [ ] Double-buffered `8-row/TG` vectorized decode GEMV (`QKV` fused + `Gate+Up+SiLU` fused + `LM-Head` fused warp-argmax) targeting `>= 90%` HBM BW across `H = 2048..8192`, `V = 32K..262K`.
- [ ] Metal 3.2 `M1/M2` (`BF_MMA=0`) scaled-FP16 `simdgroup_half8x8` direct-dequant GEMM for all `2..8-bit` Affine weights.
- [ ] Eliminate remaining `be_m_sk_reduce` separate launches on `M = 2..16` `bm16` NAX verify/batch GEMMs via tile-epilogue / `atomic_fetch_add` or grid-saturation bypass.

### 2B. JANG / JANGH / JANGT / JANGHT / JANGTQ (`1.5..8-bit`, Trellis + Hybrid Bitwidths)
- [ ] In-register fused `JANGH2` / `JANGH3` / `JANGHT` decode GEMV & fused Gate+Up+Act (`>= 88%` HBM BW, `0` DRAM unpack scratch).
- [ ] Zero-DRAM-materialization single-pass NAX `128×64` prefill for `JANGH2`/`JANGH3`/`JANGT` (`1.5–3.5 bpw`) and mixed-bitwidth `JANG_2L..8M` layers.
- [ ] Fuse `JANGH` dedup-verify `gu` + `r1_gu` and `dn` + `r1_dn` for `M = 2..16` MoE SpecDec & continuous batching.
- [ ] `JANGTQ` 4-bit Hadamard weight + `TQ4` KV co-execution path with zero extra rotation barriers.

### 2C. EXL3 (`1..8 bpw` MCG-32 Trellis + FWHT-128)
- [x] Build 5 `GOLD` Metal 3.2 kernels in `metal_exl3.h` (`be_m_exl3_fused_fwht_gemv_m1`, `m8`, `fgu_gemv_m1` `2.11×` / `412 GB/s`, `fwht128_batched` `963 GB/s`, `be_m3_exl3_qmm_h8x8_32x64`).
- [ ] Wire all 5 fused Wave 19-EXL3 kernels into `metal_engine.mm` (`Qwen3.8-27B-EXL3` `tg64`: `10.8 -> ~28–32 tok/s`, M3.2 `pp2048`: `101 -> ~450+ pp/s`).
- [ ] Direct-register single-pass M5 NAX EXL3 prefill (`be_m5_exl3_qmm_direct_nax`) eliminating `1,267×` `exl3_deq_row_i8` DRAM writes/reads (`Qwen3.8-27B-EXL3` `pp2048`: `1,476 -> ~2,000+ pp/s`).
- [ ] Native EXL3 grouped-3D MoE prefill & decode kernels (both M5 NAX `bm64` and Metal 3.2 `h8x8` `GOLD`) for EXL3 MoE models (`Qwen3/4-MoE`, `DeepSeek`, `Mixtral`, `GLM`).
- [ ] Support fused `QKV` EXL3 `M=1` GEMV sharing a single input FWHT-128 transform across `W_q`, `W_k`, `W_v`.

### 2D. GGUF (ALL 31 Quant Formats: `Q4_0..Q8_0`, `Q2_K..Q6_K`, `IQ1..IQ4`, `TQ1_0/TQ2_0`, `BF16/F16`)
- [x] Build grouped-3D M5 NAX `bm64` & Metal 3.2 `h8x8` `GOLD` GGUF MoE prefill kernels across all 21 block formats (`60–140×` vs serial).
- [x] Fix `IQ3_XS` `2.14×` weight bloat & `20×` M3.2 / `4.5×` NAX cliff (`2,977 / 12,947 pp/s`).
- [ ] Wire Wave 19-GGUFMoE (`681bd5e`) into `metal_engine.mm` and stop BF16-dequantizing `Q5_K`/`Q6_K` `moe_dn` (`Qwen3.5-35B-Q4_K_M`: `68 -> 5,000+ pp/s`; `Ling-Q4_0`: `313 -> 10,000+ pp/s`; `DSV2-Q4_K_M`: `331 -> 9,000+ pp/s`).
- [ ] Direct-register single-pass M5 NAX dense GGUF prefill (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ3_S`, `Q2_K`, `Q3_K`) eliminating `1,267×` `deq_gguf_row_i8` DRAM round-trips (`Qwen3.5-27B-IQ4_XS`: `1,224 -> 1,700+ pp/s`).
- [ ] Fused `Gate+Up+Act` & fused `QKV` `M=1` decode GEMVs + `M=8..16` NAX `BM16` kernels across **every** K-quant and I-quant (`Q2_K..Q6_K`, `Q4_0/Q8_0`, `IQ1_S/M`, `IQ2_*`, `IQ3_*`, `IQ4_NL/XS`), verifying `>= 85%` HBM BW per codec.
- [ ] Audit zero-bloat direct GPU loading for every remaining `IQ1_S/M`, `IQ2_XXS/XS/S`, `IQ3_XXS`, `TQ1_0`, `TQ2_0` format (verify `loaded_wt <= 1.05×` on-disk bytes!).
- [ ] Bit-sliced SWAR LUT-free `TQ1_0` / `TQ2_0` / `1.58-bit` ternary decode GEMV & `h8x8`/NAX prefill kernels.

### 2E. MXFP4, NVFP4, FP8 (`E4M3`/`E5M2`), MXFP8, INT8, NF4, Bonsai & W8A8-WHT
- [ ] Fix `be_m5_moe_{gu,dn}_mxfp4_bm64` register/TG spill (`Gemma-4-26B-A4B`: `1,446 -> 4,200+ pp/s`, faster than M3!).
- [ ] Single-pass branchless `E2M1 -> half2/int8` MXFP4 & NVFP4 dense NAX prefill (`0` DRAM weight dequant) + fused `QKV` & `Gate+Up` `M=1` decode GEMVs (`>= 88%` HBM BW).
- [ ] Direct `Block-128×128 FP8` & `MXFP8` NAX prefill without intermediate `int8` requantization + coalesced 128-bit `uchar16` FP8 `M=1` decode GEMV (`>= 88%` HBM BW) + `M=8..16` NAX `BM16`.
- [ ] Direct `NF4` / `Bonsai` / `INT4` (`AWQ`/`GPTQ` packed uint32) single-pass NAX & M3.2 `h8x8` prefill + fused `Gate+Up` decode GEMV (`>= 85%` BW).
- [ ] WHT-256 `W8A8` LLM + DiT fused `RMSNorm + FWHT-256 + INT8-Quant` megakernel (zero DRAM write of rotated activations).

---

## 3. Every Model Family & Hybrid Architecture Roofline Backlog (33+ Families)

- [ ] **Qwen4 / Qwen3.5 / Qwen3.8 (`GDN + QSA + mHC + PLE`):**
  - Fix `--ple auto` VRAM-budget check (`metal_engine.mm:10193`, instant `+17%` default `pp2048` & `+10%` AR).
  - Mega-fuse `hc=4` mHC (`down + silu + up + collapse + norm`) into 1 streaming kernel (`-100 ms` AR / `-55 ms` SpecDec!).
  - Batched tree-GDN verify kernel + `QSA` sparse top-k NAX prefill & 8-warp cooperative decode.
- [ ] **Muse Glimmer (`30B` dense `I=19,968`):**
  - Single-pass register-dequant fused NAX `be_m5_qmm_aff_b4_fgu_128x64` + fused `post_norm + residual_add` -> **`>= 2,000–2,250 pp/s`** cold prefill (beating `~2K pp/s` target!).
  - High-acceptance `DFlash2` dense verify (`bm16` fused `fgu` verify -> `>= 2×` AR decode!).
- [ ] **DeepSeek-V3/V4/V4.1 & GLM-4.7-Flash / GLM-5 (`MLA + DSA + mHC + Engram + NextN`):**
  - Replace scalar `be_m_sdpa_q8` at `metal_engine.mm:15753` with `d192`/`d256` NAX FlashAttention & M3.2 `h8x8` (`GLM-4.7-Flash`: `576 -> 4,500+ pp/s`).
  - Enable absorbed `Q8_0`/`FP8` `c_kv` + BF16 `k_pe` across ALL MLA loaders (`glm4_moe_lite`, GGUF `DeepSeek-V2/V3`, Safetensors), shrinking KV `16×` and lifting `GLM-4.7-Flash` AR decode `12.8 -> 95+ tok/s`.
  - Live silicon verification of `DS4.1` Sinkhorn-20 mHC + DSA sparse indexer + `GLM-5` NextN MTP + `DS4.1` Engram SSD/VRAM bit-exact parity.
- [ ] **Gemma-4 (`E2B`, `E4B`, `26B-A4B`, `31B`, `SWA + Global HD=512 + PLE + Vision + Audio`):**
  - Fix `be_m5_moe_{gu,dn}_mxfp4_bm64` (`1,446 -> 4,200+ pp/s`), fuse Gemma-4's 5 unfused per-layer norms/scales (`-39%` `B=16` dispatch tax!), optimize `V=262K` LM head (`-100 ms` per `tg64`).
- [ ] **GPT-OSS (`20B` / `120B`, `MXFP4 MoE + Clamped SwiGLU + Sinks + Harmony`):**
  - Fix MLX `mlp.router` + `mlp.experts.{gate_up,down}_proj` / `switch_mlp` MXFP4 loader + fail-loud `loaded_expert_bytes == 0` guard; verify live `GPT-OSS-20B` prefill, decode, Harmony reasoning/tools & `0-ULP` sinks attention!
- [ ] **Ling-3.3 / Ling-mini-2.0 / Bailing (`GLA/KDA + HCA + MoE`):** Wire GGUF MoE (`313 -> 10,000+ pp/s`) + live silicon verification of `KDA`/`GLA` + `HCA` multi-turn `32K` sustainment.
- [ ] **Kimi-K2 / Kimi-K3.1 (`KDA + MLA + MoE`), Hunyuan / Hy4.1 (`MLA + CLA + MoE + 3D M-RoPE`), MiniCPM-o 5.5 (`GDN + MoE + Vision + Audio + DSpark`), LFM2.5-MoE (`ShortConv + GQA + MoE`), Nemotron-H / Granite-4 / Falcon-H1 / Jamba / Step-3 (`Mamba-2 + GQA + MoE`), Inkling-2 (`LoopCD`), MiniMax-M3 (`MSA`), Raptor, Ergo (`ReLU²`), Cohere Command-R/A (`Parallel Residual`), OLMo-2 (`Post-Norm`), Llama-3/4 (`iRoPE`), Mistral/Devstral/Pixtral, Phi-4:**
  - Live silicon prefill + AR decode + `16K–32K` multi-turn + `B=1..16` batching verification across every single family (with `0` regressions on M3.2 `BE_EMULATE_NO_NAX=1`!).

---

## 4. Extreme Fusion, Sync Collapse, SpecDec (`200–300+ tok/s`) & Older M1–M4 Metal 3.2 Backlog

- [ ] **Megakernel Fusion & Barrier Collapse (Target `< 120` dispatches/tok & `< 150` barriers/tok on 40L MoE!):**
  - Fuse `RMSNorm + QKV-proj` or `RMSNorm + QuantX_i8` (eliminates `b_norm` DRAM write/read!).
  - Fuse `QKV-proj + QK-Norm + 1D/3D RoPE + Q8/FP8/TQ4 KV-Append` into one zero-barrier pipeline.
  - Fuse `O-proj + Residual-Add + Post-Attn RMSNorm` and `FFN-Down + Residual-Add + Next-Layer RMSNorm`.
  - Fuse `Final RMSNorm + 8-row Vectorized LM-Head + Warp Top-1 Argmax` (eliminating `1 MB/tok` full-vocab DRAM write/read on `V=248K–262K`, `+8–18%` AR decode!).
  - Async double/triple-buffered command-buffer overlap ring (zero `[cb waitUntilCompleted]` stalls between consecutive decode steps when streaming!).
- [ ] **6-Lane SpecDec Extreme Speed (`200–300+ tok/s` Prose on `Qwen4-35B` & `MiniCPM-o-5.5`!):**
  - Cut verify step cost from `2.35×` AR -> `<= 1.30×` AR (`23 ms -> ~11–13 ms/step` on `Qwen4-35B` -> **`250–310 tok/s` prose**, **`380+ tok/s` structured**!).
  - Fix dense `bm16` verify on `Qwen3.8-27B` & `Muse-Glimmer-30B` (`dflash2` `1.01× -> >= 2.0×` AR!).
  - Zero-copy SpecDec rollback for GDN/ShortConv/Mamba2/KDA/MLA states (zero CPU `memcpy`!).
  - Non-greedy sampled SpecDec (`temperature > 0, top_p < 1, min_p, DRY`) with mathematically exact rejection sampling (`KL = 0`, `0` distribution bias) + `Y-Tree` parallel multi-branch verification.
  - Wire `.df2kv` drafter prefix persistence across ALL 6 SpecDec lanes + verify `VL + SpecDec` (`DFlash2`/`DSpark`/`DFly2`/`MTP`/`SAM`) `0-ULP` non-interference across multi-image & video turns.
  - Add `Eagle-3` & `LiLiCorr` drafter head support alongside `DFlash2`, `DFly2`, `DSpark`, `MTP`, `SkeletonSam`, and `NGram`.
- [ ] **Older Apple Silicon (`M1 / M2 / M3 / M4`, Metal 3.2 `BE_EMULATE_NO_NAX=1`):**
  - Raise `!has_nax` `BeAdaptivePrefillChunker` to `1024` on `>= 48 GB` hosts with per-4-layer CB flush (`205 -> ~600+ pp/s`, `3×` M3.2 prefill!).
  - Ensure `100%` of dense & MoE quant codecs hit `GOLD` `simdgroup_half8x8` (`0` scalar fallbacks!) and `BF_MMA=0` scaled-FP16 on M1/M2.
  - Verify `16 GB` Mac Jetsam safety (`9.5–10 GB` model under `16 GB` ceiling with Pure-SSD `0 MB` RAM growth).

---

## 5. Extreme Lossless SSD Prefix Caching, RAM Caching & SSD Expert Offload/Lookahead Backlog

### 5A. Lossless Terminal-Wait SSD Prefix Cache & L1 RAM Cache
- [ ] **Higher-Ratio Lossless NEON Compression (`1.65× -> 2.1–2.4×` at `>12 GB/s`):** Pair bijective ARM64 NEON exponent-split with fast SIMD zero-RLE / LZ4-block pass for `BF16` MLA/GDN/SSM states and `INT8`/`FP8` KV slabs (effectively doubling NVMe load speed from `10 GB/s -> 20–24 GB/s` with bit-exact lossless restore!).
- [ ] **True Zero-Stall Async Scatter-Gather I/O:** Overlap `F_NOCACHE=1` 4K-delta block pread with GPU warmup/tokenization; zero-concat scatter-gather reads directly into pinned Metal shared buffers; `tw_save` client wait `< 0.15 ms` across 100% of families.
- [ ] **Seamless L1-RAM (`4K` Ref-Counted Slabs) <-> L2-SSD Tiering:** Promote hot 4K slabs across multi-turn coding sessions, evict leaf-first DAG oldest slabs in `O(1)` (`SsdOldestCachePool` + in-place NVMe slab recycling, zero `unlink`/`open` storms), and enforce strict `0 MB` RAM growth in `--prefix-cache ssd --pure-ssd` mode across `16–32+` turns up to `128K–1M+` context.
- [ ] **Multi-Turn Big-Context Sustainment (`32K -> 128K -> 1M+`):** Keep `T11/T0` decode retention `>= 80%` across GQA, MLA, GDN, ShortConv, SWA+PLE, and KDA (`TQ4`/`FP8`/`Q8_0` KV + dynamic `eff_span` split-KV + `10M` YaRN + `O(1)` checkpoint thinning).

### 5B. Extreme SSD MoE Expert Offload & Lookahead (`ram_bytes = 0` UMA Discipline)
- [ ] **High-Precision Adaptive Lookahead (`26–39% -> >75%` Precision):**
  - Gate prefetch dynamically on `resident_hit_rate` & router-entropy confidence (eliminating `-8.4%` read-amp at 50% offload while pushing 80% offload from `+29.3%` -> `+50%+`!).
  - Implement true `L+1` + `L+2` dual-stage speculative router projection (using `L` residual + top-k expert mean delta to predict `L+2` experts before `L+1` finishes, achieving `2×` NVMe latency hiding!).
- [ ] **Disk-Layout Co-Activation Clustering & Coalesced Batch Pread:** Pack frequently co-activated experts into contiguous NVMe extents (guided by prefill routing histogram) and coalesce adjacent expert misses into single `preadv`/async-worker IOs targeting `>= 95%` raw SSD sequential throughput (`10–14 GB/s`!).
- [ ] **Lossless NEON Compressed SSD Expert Slabs:** Optional on-the-fly NEON bijective decompression for 6-bit/8-bit/BF16 offloaded experts (`1.3–1.6×` less NVMe traffic).
- [ ] **Universal 17-Codec SSD Expert Offload + Engram SSD/VRAM:** Live silicon verification across `GGUF` (`Q4_K_M`, `Q4_0`, `IQ4_XS`), `EXL3`, `JANG`/`JANGH`/`JANGT`, `MXFP4`, `NVFP4`, and `FP8` MoE models, plus zero-sync `Engram` SSD (`mincore`+`pread`) vs `--engram vram` bit-exact parity.

---

## 6. Extreme Image Gen, Image Edit, 3D Video Gen, Audio, Voice & Decision Roofline Backlog

### 6A. Image Generation & Image Editing (`FLUX.1/2/2-klein/3`, `Z-Image`, `Qwen-Image/Edit/2.1`, `Ideogram-4`, `ERNIE-Image`, `FIBO`, `SD3.5/SDXL`, `MFLUX`)
- [ ] **Fused DiT Megakernels (`85 -> 110+ TFLOPS` NAX):** Fuse `AdaLN-Zero (Shift/Scale) + RMSNorm/LayerNorm + Linear-QuantX_i8` and `QKV + QK-Norm + 2D Axial RoPE` in `metal_diffusion.mm` (eliminating intermediate DRAM round-trips every DiT block!).
- [ ] **SageAttention-Style Per-Block Smoothed INT8/FP8 FlashAttention:** Push `1024²` & `2048²` DiT attention `1.6–2.0×` faster at `cos >= 0.9999` (`0 B` TG SRAM NAX + `GOLD` M3.2).
- [ ] **Adaptive Step Caching (`TeaCache` / `TaylorSeer` / `First-Block-Cache`):** Lossless/high-PSNR (`> 32 dB`) residual reuse cutting `FLUX.2` / `Z-Image` / `Qwen-Image` / `Wan` wall time **`1.8–2.5×`**!
- [ ] **Batched Single-Pass CFG Fusion (`B=2` Cond+Uncond):** Co-execute positive and negative CFG streams in one `2×M` NAX GEMM (amortizing weight reads `2×`!).
- [ ] **Pre-Quantized `.be_wht` / `MFLUX` Mmap Cache + Multi-LoRA Zero-Copy Fusion:** Instant `< 200 ms` startup for `--w8a8-wht` & `MFLUX` INT4/INT8/MXFP4 weights; runtime LoRA/LyCORIS/ControlNet/IP-Adapter/Multi-Image-Edit conditioning.
- [ ] **Tiled 2D VAE Megakernel:** Fused `GroupNorm + SiLU + Conv2D` (Winograd `F(2,3)` / im2col NAX) keeping `1024²–2048²` VAE decode `< 1.5 GiB` RAM and `< 250 ms`!

### 6B. 3D Video Generation (`Wan 2.1/2.2` T2V & 36-ch I2V, `LTX-Video/LTX-2`, `HunyuanVideo`, `CogVideoX`)
- [ ] **3D Sparse / Factorized Spatio-Temporal NAX FlashAttention:** `3–4×` faster attention at `81×480×832` & `720p` (`0` OOMs, `0` CLIFFs).
- [ ] **Temporal-Chunked Causal `WanVAE3D` (`F=17..161+` frames in `< 2 GiB` scratch)** + W8A8-WHT/MXFP4 video DiT + TeaCache temporal reuse.
- [ ] **Streamed Text-Encoder Offloading:** Encode UMT5-XXL / Qwen-VL prompt, immediately free TE buffers before allocating DiT + 3D VAE (enabling `Wan 2.1 14B` on `32–64 GB` Macs!).

### 6C. Audio STT, Streaming TTS, Duplex Voice, Omnimodal & Decision Models
- [ ] **Audio STT (`Whisper`, `Parakeet-TDT`, `Moonshine`, `SenseVoice`):** Batched multi-window parallel encoder (`>250× RT`), Silero-style GPU VAD chunking, word-level timestamps, and real-time streaming mic/WebSocket transcription.
- [ ] **Streaming TTS (`Kokoro-82M`, `CosyVoice`, `Orpheus`, `Chatterbox`, `CSM`):** Target **`< 35 ms` TTFA**, GPU-fused iSTFT/vocoder overlap-add, full multi-language G2P (`EN/KO/JA/ZH/ES/FR/DE`), and voice cloning/blending.
- [ ] **Omnimodal Native Preprocessors:** Zero-subprocess native PNG/JPEG/WebP/MP4/WAV/FLAC/PCM decoders & resizers feeding `metal_vit.h` & `metal_audio_tower.h` directly in unified memory.
- [ ] **Decision / Embed / Rerank (`ModernBERT`, `DeBERTa-v3`, `Qwen3-Embed/Rerank`, `BGE-M3`, `AIguard-PII`):** Unpadded varlen FlashAttention (`0%` padding FLOPs -> `>55K tok/s` NAX), ColBERT multi-vector & Matryoshka dims, live silicon proof of Wave 18B M3.2 `GOLD` INT8 + `-50%` VRAM.

---

## 7. Multi-Client Serving, API Honesty (Issue #65), Multi-Mac TB5 Cluster & Release Quality

- [ ] **End-to-End Real-GPU Issue #65 Honesty (`v0.1.0-beta.1` Gate):** Verify EVERY endpoint (`/v1/chat/completions` `logprobs:true`, `/v1/completions` `logprobs`, `/v1/probes/{next-token,choice}`, `/v1/rerank`, `/v1/embeddings`, `/api/embed`, `/api/embeddings`) runs on **real Apple Silicon GPU logits / native runners** when attached and strictly returns HTTP `501`/`503`/`400`/`500` when unattached — zero fake HTTP `200` placeholders.
- [ ] **True Single-Crossing `C=1..64` Ragged Continuous Batching over HTTP/1.1 Keep-Alive + HTTP/2:** End-to-end live `bloodengine serve` scaling (`C=1, 4, 8, 16, 32`) using `be_engine_v2_decode_batch_v2` + `BatchScheduler` v2 (`solo-to-batch handoff`, `0-ULP` aligned prefill cuts, tenant prefix COW, mid-stream cancel, `0` leaks).
- [ ] **3+ Month `osaurus` / `vmlx-swift` / `vmlx` / `trex` Continuous Parity Audit:** Keep closing every chat-template, parser, tokenizer, sampling, multimodal, and API edge case across new model releases.
- [ ] **Blood `v0.0.30+` PGO & Formal Verification:** Ship `BLOOD_CPU=native --opt 3 --lto thin` + PGO profiles and `pkg/verify` finite-state model checking on `BatchScheduler`, `PrefixCachePool`, `SsdOldestCachePool`, and `SsdExpertManager`.
- [ ] **Multi-Mac Thunderbolt 5 (`80–120 Gbps`) Distributed TP=2/3 & Pipeline Parallelism:** Run `235B–671B+` frontier models across `2×–3×` Apple M5 Max (`256–384 GiB` UMA) over direct TB5 links (`be_tb5_allreduce` ring/tree with zero-copy DMA overlap).
