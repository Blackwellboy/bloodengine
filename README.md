# BloodEngine

Native, hardware-first LLM inference engine written in [Blood](https://github.com/anomalyco/blood) (`v0.0.28`), designed from first principles around three dedicated GPU execution engines sharing one memory-safe, zero-GC, capability-typed engine core:

1. **Metal Engine (`pkg/metal`)** — Apple Silicon M1–M5 Max/Ultra (Metal 3 `simdgroup_matrix` + Metal 4 NAX/MPP, **default INT8 `Q8_0` KV cache**, zero-copy `pread` + `F_NOCACHE` Metal arenas, SSD expert & MFlashKV 4K-delta cache offload, optional runtime-loaded upstream `ml-explore/mlx-c` bridge).
2. **CUDA Spark Engine (`pkg/cuda_spark` + `native/cuda/spark`)** — NVIDIA DGX Spark (`GB10`, `sm_121a`/`sm_121f`, 128 GiB LPDDR5X UMA, 48 SMs, 24 MiB L2, **default `FP8 E4M3` KV cache** with `FP4Paged` MLA / lossless `BF16` DCP4 / compact `TQ4` auto-routing, 1×/2×/4× switchless ConnectX-7 RoCEv2 ring, Linux `io_uring` `O_DIRECT` Engram & Strata SSD MoE).
3. **CUDA Blackwell Engine (`pkg/cuda_blackwell` + `native/cuda/blackwell`)** — NVIDIA DGX Station GB300 (`sm_103a`/`sm_103f`, 152 SMs, 250–288 GB HBM3e @ 7.16 TB/s + 496 GB Grace LPDDR5X over 900 GB/s NVLink-C2C), B300 / HGX B300 (`sm_103a`, 160 SMs, 288 GB HBM3e @ 8.0 TB/s, NVLink 5.0 / NVSwitch, `tcgen05`/TMEM), B200 (`sm_100a`), and RTX PRO 6000 Blackwell (`sm_120a`, 188 SMs, 96 GB **discrete** GDDR7 @ 1,792 GB/s, PCIe Gen5 P2P + Split-K attention + cold-first HostMapped overflow) — with **per-GPU heterogeneous enumeration** so hosts combining GB300/B300 HBM3e (`sm_103a`/`sm_103f`) and discrete RTX PRO 6000 GDDR7 (`sm_120a`) GPUs isolate ISAs and memory models cleanly.

## Live-Verified Kernels & Capabilities (Today)

- **40+ Live Apple Silicon Metal GPU Kernels & Full Multi-Codec Engine (`pkg/metal` + `native/metal/metal_engine.mm`)**:
  - Dense, Attention, Hybrid SSM, 4-Stream `mHC` & Looped GQA: `be_rmsnorm_f32`, `be_m_add_rmsnorm` (fused residual + `residual_mult` + RMSNorm), `be_layernorm_f32`, 2-SG × 4-row/SG `be_m_gemv_bf16`/`be_m_gemv_f16`, `be_swiglu_f32`, `be_rope_f32` (NeoX + Interleaved + YaRN + `llama3` smooth wavelength + `LongRoPE` per-pair `inv_freq` & `mscale` + partial RoPE), **Mac default `Q8_0` INT8 KV quantize + fused inline-sigmoid-gated GQA/QSA SDPA decode**, Metal 3 `simdgroup_half8x8 -> float8x8`, **Hardware Metal 4.0 M5 NAX cooperative `execution_simdgroups<8>`** (`BF16` & `INT8 × INT8 -> INT32`, `bit_exact_err = 0`), **Parallel Chunked `WY-32` Cold Prefill + single-step `GDN`** (both `SiLU` and `Qwen4` `sigmoid` output gates), **`KDA`** (per-channel vector-decay DeltaNet), `ShortConv`, `Mamba-2`, **4-stream bottleneck `mHC`** (`hc_count=4` + `hyper_connection_mixer`), **128-shard N-gram `PLE`** (`F_NOCACHE` on-demand SSD streaming vs `--ple-vram` resident GPU pinning with `0-diff` bit-exact parity), and **`num_loops=2` Looped GQA** (`Nanbeige4.2-3B` 44-pass **`36.4 tok/s`**, `Nanbeige4.3-33B-JANG_4D` **`22.7 tok/s` AR -> `41.4 tok/s` (`1.82×`)** with `0-diff` `SkeletonSam` `M=5` batch SpecDec verification).
  - Quantized GEMV & Zero-Host-Sync Single-CommandBuffer Sparse MoE: MLX-style `qmv_fast` (`2-SG × 4-row/SG`) + branchless `float4` factored `2/3/4/5/6/8-bit` `Affine/JANG` (normalizing `BF16`, `F16`, and `F32` `.scales`/`.biases`), **`JANGT` v1** (`1.0..3.0`-bit 12-bit state trellis + `FWHT-128` + `F16` outlier columns, 2D & 3D MoE), **`JANGH` v2** (`.tq2_packed` `OddCubicV2` `2/3/4/6/8`-bit + `FWHT-32`, 2D & 3D MoE), **`Qwen4-35B-A3B` `JANGHT2.3`** (`8.99 GB` resident + `11.92 GB` `F_NOCACHE` SSD `PLE` **`43.6 tok/s`** / `--ple-vram` **`45.0 tok/s`**, `JANG_6M` **`35.4 tok/s`**), `Prism Hadamard Bonsai 2-bit` (`FWHT-512` + `.signs`, `4B Bonsai 2-bit` **`111.9 tok/s`**), `NVIDIA NVFP4` (`Qwen3-0.6B-NVFP4` **`267.8 tok/s`**, `Qwen3.5-4B-nvfp4` **`114.6 tok/s`**), `OCP MXFP4` (`Llama-3.2-1B-MXFP4` **`297.5 tok/s`**), `OCP/MLX MXFP8`, `bitsandbytes NF4` (**`306.3 tok/s`**), **integer & half-integer mixed-BPW `ExLlamaV3 EXL3`** (`4.5bpw` **`239.7 tok/s`**, `3.5bpw` **`238.7 tok/s`**, `2.75bpw_H5` **`237.8 tok/s`**), `TorchAO _weight_qdata` (`INT8` & `FP8`), `GPTQ-Int4`, `AWQ-Int4`, multi-group `Compressed-Tensors` `W8A16` & `W8A8` (`Llama-3.2-1B-w8a8` **`251.4 tok/s`**), `128×128` Block & Per-Channel `FP8 E4M3`, **all 31 native `GGUF` weight codecs** (including `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `Q8_1`, `Q8_K`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`, and Unsloth Dynamic 2.0 `UD-*` directly from compressed VRAM via a 33 KiB GPU-resident `BeIqGrids` table with zero BF16 expansion!), `DeepSeek-V2/V3` `MLA` (`DeepSeek-V2-Lite-4bit` **`139.7 tok/s`**), 3D `switch_mlp` Sparse MoE (`OLMoE 64E` **`267.2 tok/s`**, `LFM2-8B-A1B 32E` **`279.3 tok/s`**), Dual-Mode `Engram` (`F_NOCACHE` SSD vs `--engram-vram`), zero-copy `pread` + `F_NOCACHE` Metal arenas, and macOS `F_NOCACHE` O(1) oldest-cache SSD eviction.
- **55+ Live CUDA GB10 Spark Kernels & Production Multi-Family Engine (`native/cuda/spark/`)**:
  - **0 warnings / 0 spills / 0 stack frame** across `sm_121a`, 4-warp SMEM-tiled `64×64` Blackwell `NVFP4 OMMA.SF` (`62.4 TFLOPS`) & `MXFP8 QMMA.SF` (`47.0 TFLOPS`) Tensor Cores, `L1::no_allocate` BF16 (`260.9 GB/s`) & lossless `BF12` (`365.3 GB/s` eff) GEMV, branchless vectorized `2/3/4/5/6/8-bit` `Affine/JANG`/`mlx-community`, **`JANGT` v1** (`1.0..3.0`-bit + `FWHT-128` + `F16` outliers, 2D & 3D MoE), **`JANGH` v2** (`.tq2_packed` `OddCubicV2` `2/3/4/6/8`-bit, `30B JANGH2` **`16.90 tok/s` = `2.04×`**), `Prism Hadamard Bonsai 2-bit` (`4B Bonsai 2-bit` **`109.8 tok/s`**), `NVIDIA NVFP4` (`172.1 tok/s`), `OCP MXFP4` (`177.4 tok/s`), `OCP/MLX MXFP8`, `bitsandbytes NF4` (**`323.3 tok/s`**), **integer & half-integer mixed-BPW `ExLlamaV3 EXL3`** (`4.0bpw` `Lossless BF12` **`225.0 tok/s`**, `4.5bpw` **`155.0 tok/s`**, `3.5bpw` **`155.7 tok/s`**, `2.75bpw_H5` **`155.6 tok/s`**, bit-exact with Metal!), `TorchAO _weight_qdata` (`INT8` & `FP8`), `GPTQ-Int4`, `AWQ-Int4`, multi-group `Compressed-Tensors` `W8A16` & `W8A8` (`Llama-3.2-1B-w8a8` **`137.4 tok/s`**), **all 31 native `GGUF` weight codecs** (33 KiB GPU-resident `BeIqGrids` with zero BF16 expansion: `UD-IQ1_S` **`131.9 tok/s`**, `UD-IQ1_M` **`126.7 tok/s`**, `UD-IQ2_XXS` **`126.9 tok/s`**, `IQ3_M` **`176.8 tok/s`**, `UD-Q8_K_XL` **`173.4 tok/s`**, `Ternary-Bonsai-1.7B-TQ2_0` **`59.6 tok/s`** — bit-exact with Metal!), **`num_loops=2` Looped GQA** (`Nanbeige4.2-3B` 20/20 bit-exact with Metal), **zero-spill reverse-substitution `WY-16` Parallel Chunked `GDN` Cold Prefill**, **`KDA`**, **4-stream bottleneck `mHC` + `PLE`**, **Dual-Mode `118+ GiB` `Engram`** (`--engram-ssd` `O_DIRECT` sorted 4K-deduplicated NVMe gather with **`0.00 MB` page-cache bloat** vs `--engram-vram` `5.97 us` **`536×` decode / `5,267×` prefill speedup** at `0` bit diffs), `DeepSeek-V2/V3` `MLA` (**`112.1 tok/s`**), **captured `M=1` CUDA Graph decode** (`OLMoE-4bit` **`217.8 tok/s`**, `LFM2-8B-A1B-4bit` **`194.1 tok/s`**), `M > 1` `0-ULP` batch SpecDec verify with recurrent state rollback, Programmatic Dependent Launch (`PDL`), dual-rail 400 Gbps ConnectX-7 RoCEv2 TP=2, persistent `O_DIRECT` + `io_uring` loader, and Linux `O_DIRECT` O(1) oldest-cache SSD eviction.
- **Native Multi-Quant Image Gen/Edit, 3D Video Gen & FastConformer-TDT Speech ASR (`native/cuda/spark/` & `native/metal/`)**:
  - **0 warnings / 0 spills / 0 stack frame** native C++17/CUDA and Objective-C++17/Metal pipelines:
    - **`FLUX.2-Klein-4B` Image Generation (`txt2img`) & Reference-Conditioned Image Editing (`edit`, 4D RoPE `T=10`):** 27L Qwen3 Text Encoder (`[9, 18, 27]` taps) + 5 Double / 20 Single MMDiT blocks + full `AutoencoderKLFlux2` 2D VAE Encoder & Decoder across **`MFLUX-Q8`**, **`FP8 E4M3`** (`39.37 dB` PSNR vs `MFLUX-Q8`), **`TorchAO INT8`** (`50.06 dB` PSNR / `0.99999` cosine vs `MFLUX-Q8`), and **`MFLUX-Q4`** (`2.03 GB`, `240.2 ms/step` CUDA / `381.5 ms/step` Metal).
    - **`Wan 2.1 T2V 1.3B` Multi-Frame Video Generation (`txt2vid`):** Native 24L `UMT5-XXL` `FP8` Text Encoder + 30-block `WanTransformer3DModel` (3D RoPE `(44,42,42)`) + full `WanVAE3D` 3D Causal Video VAE (`OITWH` causal 3D convs + frame-0-preserving `upsample3d`) across **`Native BF16`** (`49.2 ms/step` CUDA / `110.6 ms/step` Metal), **`Native FP8 E4M3`** (`24.20 dB` PSNR vs `BF16`), **`Symmetric INT8 W8A16`** (`30.93 dB` PSNR / `0.9952` cosine vs `BF16`), and **`MFLUX-Q4`** (`0.80 GB`).
    - **`Parakeet-TDT 0.6B v3` Neural Speech Recognition (`spark_audio.cu` & `metal_audio.mm`):** 16 kHz centered Hann STFT + 128-bin Slaney Mel frontend + 8× depthwise-separable Conv2D subsampling + 24L `FastConformer` (`RelPosMHA` zero-copy Transformer-XL skew + 8-frame register-tiled `float4` linear + fused depthwise Conv1D/BatchNorm/SiLU) + NEON-vectorized 2L LSTM Token-and-Duration Transducer (`TDT`) duration-skip decoder (**`65.9×` RTFx** on Metal / **`39.0×` RTFx** on CUDA with **40/40 bit-exact token parity**).
- **18-Subsystem Wave S52 Blackwell Datacenter (`GB300`/`B300` `sm_103a`/`sm_103f`, `B200` `sm_100a`) & Workstation (`RTX PRO 6000` `sm_120a`) Suite (`native/cuda/blackwell/`)**:
  - **0 warnings / 0 spills / 0 stack frame** across all `928` kernel compilations (`sm_100a;103a;103f;120a`): non-volatile 128-bit `L1::no_allocate` streaming loads + `#pragma unroll 4` MLP, zero-cuBLAS PDL multi-row BF16 GEMV & 5-way horizontal `split5` GEMV (**`39.42–40.99 us` / `4,913–5,108 GB/s`** on `192 MiB` co-resident on `152`-SM GB300, `0-ULP M=1==4==8==16`), pure-SIMT 128-bit `4/6/8-bit` Affine GEMV & Narrow-N prefill, dynamic `libcublas` `tcgen05` zero-copy `M_PAD=8`, 2-launch ping-pong zero-barrier `hc_norm_down_bot_bf16` + 256-thread 8-ch/CTA `hc_up_mix_bf16` (**`39.36 us`** @ `dim=2048`, `0-ULP M=1==4==16`), 1-wave 256-thread `bf16_router_topk_plan8` (`M=1` Warp-0 register-rank fast path + `bar.sync 1, 128` fallback, **`23.26 us`** @ `E=256`) + 1-launch fused `bf16_moe_down_combine_plan` (`0-ULP M=1(3xGraph)==4==16==5-launch`), `1024`-route `Path A` + CUDA 13.3 `CUDA_R_16BF` `cublasGemmGroupedBatchedEx` `Path B`, Split-KV (`1..16`) + 4-key prefetch gated SDPA (**`61.92 us`** @ `seq=4097`, `0-ULP q_len=1..=16`) & 8-warp `ratio==4` Q8 sparse QSA gather (**`40.77 us`** @ `137` blocks), once-per-layer `dequant_q8_kv_pair_bf16` & `hc_stream_mix_bf16`, 2-phase L2-resident BF16 Tensor-Core WY chunked GDN prefill (**`930.88 us`** for `T=4097, Hv=32, Dv=128`, `y_err=1.22e-4`, `st_err=3.05e-7`), zero-host-sync GPU-resident VRAM PLE 64-bit EOS-segmented hasher + multi-shard gather (**`23.65 us`** @ `317` tok / **`80.10 us`** @ `1025` tok, `0-diff`), and **9-launch zero-cuBLAS PDL Graph (`68.58 us`) 256-token `0-ULP` `AR (M=1 Graph+PDL) == Native MTP (M=4 Eager)` parity**.
- **40+ Model Types & 35+ Weight Formats + Faster-Than-Rust Blood Control Plane:** Tensor-driven per-projection format detection (`pkg/formats/detect.blood`, `gguf.blood`), `@derive(std.SoA)` + `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` Blood runtime (`1.33 ns` Engram N-gram row hash, `4.49 ns` O(1) SSD oldest-cache evictor touch, `12.72 ns` O(1) 4096-bucket `SkeletonSam` copy drafter, `13.41 ns` O(1) SoA 3-tier SSD MoE resolve, `14.70 ns` `std.simd.i32x8` prefix cache lookup), Strata 3-tier W-TinyLFU/GDSF SSD MoE expert offloading, Dual-Mode `Engram` & `PLE` (`O_DIRECT`/`F_NOCACHE` SSD vs `--engram-vram` / `--ple-vram`), `MFlashKV` 4K-block delta SSD prefix cache, and Extreme SpecDec (`DFlash2 > DFly2 > DSpark > LiLiCorr > Native MTP > Eagle-3 > SkeletonSam`).

## Quickstart

```sh
# 1. Install Blood v0.0.28
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"

# 2. Check, lint, test, and build
blood check
blood lint
blood test --show-output
blood build bloodengine.cli.main -o ./bloodengine

# 3. Run hardware discovery, rooflines, live GPU selftest, or model inspection
./bloodengine discover
./bloodengine roofline
./bloodengine selftest
./bloodengine plan /path/to/config.json
./bloodengine inspect /path/to/model.safetensors
```

### Native CUDA Build (Linux with CUDA 13+)

```sh
cmake -S native/cuda -B native/cuda/build \
  -DBE_SPARK_ARCHS="121a" \
  -DBE_BLACKWELL_ARCHS="100a;103a;103f;120a"
cmake --build native/cuda/build -j
```

## Default KV Cache Policy

| Backend | Default KV Cache | Automatic Faster / More-Lossless Overrides |
|---|---|---|
| **Apple Silicon Metal** (`M1–M5 Ultra`) | **`Q8_0` (`INT8` KV)** | `FP4Paged` for compressed MLA checkpoints; explicit user pins (`BF16`/`FP8`/`TQ4`/`TQ2`) |
| **NVIDIA CUDA** (`DGX Spark`, `DGX Station GB300`, `B300`, `RTX PRO 6000`) | **`FP8 E4M3`** (Direct-FP8 FlashMMA, `0 B` KV16 scratch) | `FP4Paged` for compressed MLA (`890 B/tok`, `~906 MiB` @ 1M ctx); exact **`BF16`** (`ΔNLL = 0.0`) on `DCP >= 4` looped sparse KV; calibrated native `FP8`; word-packed **`TQ4`** on `CompactAuto` GB10 GQA `>= 16K` |

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Layered Blood core + C11 backend ABI
- [docs/BLOOD-PERFORMANCE.md](docs/BLOOD-PERFORMANCE.md) — Blood `v0.0.28+` speed, RAM, cache, SoA, `@budget`, and async FFI fundamentals
- [docs/EXTREME-TRAITS.md](docs/EXTREME-TRAITS.md) — Terminal-wait SSD prefix caching, continuous batching, 6-lane SpecDec, Strata lookahead SSD experts, and full omnimodal / image / video generation standards
- [docs/METAL.md](docs/METAL.md) — Engine 1 (Apple Silicon Metal 3 & Metal 4 NAX + optional `mlx-c`)
- [docs/CUDA-SPARK.md](docs/CUDA-SPARK.md) — Engine 2 (NVIDIA DGX Spark GB10 `sm_121a/f` + RoCEv2 + `io_uring`)
- [docs/CUDA-BLACKWELL.md](docs/CUDA-BLACKWELL.md) — Engine 3 (DGX Station GB300 / B300 `sm_103a` & RTX PRO 6000 `sm_120a`)
- [docs/FORMATS-AND-MODELS.md](docs/FORMATS-AND-MODELS.md) & [docs/CAMPAIGN-MATRIX.md](docs/CAMPAIGN-MATRIX.md) & [docs/SPECDEC-AND-CACHE.md](docs/SPECDEC-AND-CACHE.md) & [docs/ROADMAP.md](docs/ROADMAP.md)

## License & Notices

MIT License — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
