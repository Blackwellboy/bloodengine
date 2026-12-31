# 05 — Omnimodal (Diffusion, Video, VL, Audio), Multi-Turn Caching & Model/Quant Matrix Backlog

## A. Diffusion & 3D Video Extreme Speedups (`metal_diffusion.mm` & `spark_diffusion.cu`)

Target: **`FLUX.2-Klein-4B` `256²` `< 45–60 ms/step`** (from `381 ms/step`), **`FLUX.2` `1024²` `~300–450 ms/step`** (`6–10×` faster, `< 512 MB` VAE scratch vs `8.0 GiB`), and **`Wan 2.1` `81×480×832` in `< 8–12 GB` total RAM** (fixing the `~99 GiB` OOM!).

- [ ] **Kill DRAM Weight Re-Dequantization & Tiny 32×32 GEMM:**
  - Delete `be_diff_dequant_f16` (169.8 MB DRAM write per `qkv_mlp`!) and stop re-dequantizing Conv weights on every 4,096-pixel spatial tile (`metal_diffusion.mm:1373, 1422`).
  - Route DiT linear & Conv layers through zero-DRAM-staging **INT8/BF16 NAX (`BM=64/128, BN=64`)** on M5, **`64×64` Metal 3 `half8x8`/`bfloat8x8`** on M1–M4, and **FP8/NVFP4/BF16 Tensor Cores** on CUDA across BF16, FP8 E4M3, TorchAO INT8, MFLUX-Q8, MFLUX-Q4, JANG/JANGH, NVFP4, and GGUF.
  - Switch diffusion activations from FP32 to native BF16/FP16 (`2×` less HBM traffic).
- [ ] **`0 B` TG SRAM `0`-Barrier NAX Bidirectional & Cross FlashAttention (`15–40×` attn speedup at `1024²` / 81f):**
  - Replace scalar FP32 `be_diff_sdpa` (`metal_diffusion.mm:387-446`) with zero-SRAM zero-barrier NAX FlashAttention (`D ∈ {64,80,96,128,256,512}`, `IMG_NAX_P_SHIFT = 8.0f` preventing FP16 subnormal stalls at `S >= 4096`) + tiled Metal 3 / CUDA TC FlashAttention twins.
- [ ] **Zero Mid-Step Syncs, Disk Reloads & Blit Splits:**
  - Eliminate all 22–hundreds of `waitUntilCompleted` syncs, per-ResBlock disk reloads, and 30 `BlitCommandEncoder` splits (`metal_diffusion.mm:2167, 2781`); encode an entire denoising step in **1 concurrent command buffer** with GPU-side Euler/flow-matching step, patchify/unpatchify, and T5 relative-bias generation.
- [ ] **Vertical DiT Fusions:** Fuse `LayerNorm/RMSNorm + AdaLN Modulate(scale, shift) [+ INT8 quant]`, fused `QKV`, fused `QK-Norm + 3D/4D RoPE`, fused `GatedResidual`, strided single-block projections (kill 4 `slice_cols`/`concat_cols` DRAM copies), and coalesced vectorized `be_diff_wan_rmsnorm_cs`.
- [ ] **Overlapping Tiled 2D & Causal 3D VAE:** Implement overlapping spatial/temporal Tiled VAE with SLC-resident `<= 16 MiB` tiled `im2col` (slashes FLUX.2 `1024²` VAE from `8.0 GiB -> < 512 MB` and Wan `81×480×832` VAE3D from `~99 GiB -> < 2.0 GiB`!).
- [ ] **Production Diffusion Features & Model Breadth:**
  - Dynamic config-driven shapes (unblock **FLUX.2-dev 32B** & **Wan 2.1 14B**).
  - **CFG batching (`B = 2` cond+uncond in 1 GEMM)** with negative prompt & guidance scale.
  - **TeaCache / First-Block Cache** (`<= 128 B` SRAM residual-delta gate, `1.8–2.5×` step reduction).
  - **Load-time LoRA folding** (0 runtime cost).
  - Model roadmap: **Wan 2.2 (MoE DiT)**, **MiniMax-H3 (Image/Video + Turbo)**, **Ideogram**, **FLUX.3**, **Qwen-Image**, **SeedVR2**, **LTX-2**.

## B. Native Vision-Language (`VL`) & Audio ASR (`metal_audio.mm`, `spark_audio.cu`)
- [ ] **Zero-Slowdown Native VL (Metal + CUDA):**
  - Full `27L` 2D-RoPE `ViT` + `2×2` Spatial Merger / `rmsnorm_mlp_adapter` + `3D M-RoPE [12, 10, 10]` (`Qwen4-VL`, `Hy4.1-VL`, `GLM-5.4-VL`, `MiniCPM-o-5.5`), public-domain `stb_image.h` decode, Rank-0 vision encoding spliced into `execute_forward_impl` with `rope_pos`/`rope_delta` in `GraphStepMeta` so post-VL decode runs **full CUDA-graphed / concurrent SpecDec at 0.00% text slowdown**.
- [ ] **Audio ASR (`Parakeet-TDT 0.6B v3` & Omni Audio):**
  - Keep encoder weights in BF16/FP16 (`2.4 GB -> 1.2 GB`, 2× BW); upgrade `be_a_linear_f32` (`M=375` for 30s audio) to NAX / Metal 3 / CUDA TC GEMM (`8–16×` faster encoder); upgrade `be_a_relpos_sdpa` to tiled FlashAttention; fix `be_parakeet_common.h:406` FP16 subnormal flush-to-zero bug; cache Hann window & mel filterbank; hoist `std::vector` scratch out of the per-frame LSTM loop (`531, 556`).

## C. Extreme Multi-Turn Prefix Cache & SSD Expert Offloading
- [ ] **RAM L1 Radix Block Tree + Zero-Copy `ownsCache` Handoff:** Replace single-BOS bucket hashing in `pkg/runtime/cache.blood` with rolling 256/4096-token radix block hashes, recycle evicted slots & token buffers, enforce real `phys_footprint <= 0.90 * physicalMemory` (Mac) / `MemAvailable` (Linux), and hand off live iterator-owned KV at end-of-tool-call with zero GPU copy.
- [ ] **4K-Delta Chain Async SSD L2 + Terminal-Wait Per-Tool Caching (`be_ssd_cache.h`):**
  - Store **4K-token incremental delta slabs** instead of monolithic full-prompt blobs so appending 1 tool result reuses 99% of a 100K-token conversation (`< 500 ms` TTFT).
  - Run `be_ssd_cache_put` (`pwrite` + `ftruncate` + atomic `rename`) on a dedicated **async background I/O thread** (zero terminal-wait stall!), single-copy from GPU shared/pinned buffer, hardware CRC32/XXH3 checksum, file lock, multi-hop ancestor chain promotion on hit, `_fragment_layout` + media-hash + model/TP digest, **clean `N-1` hybrid snapshots** (`GDN`, `KDA`, `Mamba-2`, `ShortConv`, `PLE`), and **GPU NaN/Inf `finite_guard`** before persisting.
- [ ] **Universal SSD MoE Expert Offloading (`--moe-ssd-pct <0..100>`):** Wire fixed `SsdExpertManager` (O(1) GDSF heap + strict pinned budget) with layer `L+1` lookahead prefetch over `F_NOCACHE` / persistent `io_uring`.

## D. Exhaustive Model Family & Quant Validation Matrix (Temp-Download + Mandatory `0 B` Cleanup)
- [ ] **Dense & GQA Families:** `Llama-3.x`, `Nanbeige4.2/4.3`, `Qwen2.5/3/3.8`, `Muse-Glimmer-1.5-30B`, `Gemma-2/3/4` (softcap, 1+w norm, SWA), `Phi-4`, `SmolLM2`, `MiMo-V2.6`, `ZAYA1`.
- [ ] **Sparse MoE & Hybrid Families:** `Qwen4-35B-A3B` (`GDN + QSA + mHC + PLE + MTP + VL`), `Hy4.1-Flash` (`Super-iHC + DSA + SWA-512 + LatentMoE + Engram + DFly2.1 + VL`), `DeepSeek-V4.1` (`Absorbed MLA + Sinkhorn mHC + DSA + Engram + DSpark`), `Ling-3.3` (`63L KDA Ozaki + 9L CSA-MLA + DSpark`), `GLM-5.4` (`NVFP4 + MLA + DFlash2 + VL`), `LFM2/2.5` (`ShortConv + GQA + MoE`), `Granite-4` / `Falcon-H1` (`Mamba-2` selective SSM), `MiniCPM-o-5.5` (omnimodal), `Kimi-K3.1`, `Ergo`, `BGE`/`BERT` bidirectional encoders.
- [ ] **Full Quant Coverage Across BOTH Decode AND Prefill (Metal M5 NAX + M1–M4 M3 + CUDA Spark + Blackwell):**
  - `BF16`, `F16`, `Lossless BF12`, `FP8 E4M3` (row/block-128), `MXFP8` (`UE8M0`), `NVFP4` (`UE4M3`), `MXFP4`, `W8A16`, `NF4`, `GPTQ-Int4` (v1/v2/Marlin), `AWQ-4bit`,
  - `Affine / JANG` (`2/3/4/5/6/8b`, `gs=32/64/128`), `JANGH` / `JANGH2` (`OddCubicV2 H32`), `JANGT` (`12b Trellis H128`), `JANGTQ` (`MXTQ`), `Bonsai` (`1.75b/2b H512/1024`),
  - `EXL3` (`1.0–8.0 bpw`, `MUL1`/`MCG`/`3INST` + `H128` native GPU),
  - **All 31 Native GGUF Codecs** (`Q4_0/1`, `Q5_0/1`, `Q8_0/1`, `Q2_K..Q8_K`, `IQ1_S/M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_NL/XS`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`).
- [ ] **Mandatory Cleanup Invariant:** Every temporary model downloaded for matrix validation uses isolated `/tmp/be_temp_*` + `HF_HOME=/tmp/be_temp_hf_*`, is deleted immediately after verification, and must verify `0 B` leftover via `du -sh` while leaving all pre-existing `~/models/*` 100% untouched.
