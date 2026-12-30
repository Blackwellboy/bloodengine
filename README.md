# BloodEngine

Native, hardware-first LLM inference engine written in [Blood](https://github.com/anomalyco/blood) (`v0.0.28`), designed from first principles around three dedicated GPU execution engines sharing one memory-safe, zero-GC, capability-typed engine core:

1. **Metal Engine (`pkg/metal`)** — Apple Silicon M1–M5 Max/Ultra (Metal 3 `simdgroup_matrix` + Metal 4 NAX/MPP, **default INT8 `Q8_0` KV cache**, zero-copy `pread` + `F_NOCACHE` Metal arenas, SSD expert & MFlashKV 4K-delta cache offload, optional runtime-loaded upstream `ml-explore/mlx-c` bridge).
2. **CUDA Spark Engine (`pkg/cuda_spark` + `native/cuda/spark`)** — NVIDIA DGX Spark (`GB10`, `sm_121a`/`sm_121f`, 128 GiB LPDDR5X UMA, 48 SMs, 24 MiB L2, **default `FP8 E4M3` KV cache** with `FP4Paged` MLA / lossless `BF16` DCP4 / compact `TQ4` auto-routing, 1×/2×/4× switchless ConnectX-7 RoCEv2 ring, Linux `io_uring` `O_DIRECT` Engram & Strata SSD MoE).
3. **CUDA Blackwell Engine (`pkg/cuda_blackwell` + `native/cuda/blackwell`)** — NVIDIA DGX Station GB300 (`sm_103a`, 252–288 GB HBM3e + 496 GB Grace LPDDR5X over 900 GB/s NVLink-C2C), B300 / HGX B300 (`sm_103a`, 288 GB HBM3e @ 8.0 TB/s, NVLink 5.0 / NVSwitch, `tcgen05`/TMEM), B200 (`sm_100a`), and RTX PRO 6000 Blackwell (`sm_120a`, 188 SMs, 96 GB **discrete** GDDR7 @ 1,792 GB/s, PCIe Gen5 P2P + Split-K attention + cold-first HostMapped overflow) — with **per-GPU heterogeneous enumeration** so hosts combining B300 HBM3e (`sm_103a`) and discrete RTX PRO 6000 GDDR7 (`sm_120a`) GPUs isolate ISAs and memory models cleanly.

## Live-Verified Kernels & Capabilities (Today)

- **30+ Live Apple Silicon Metal GPU Kernels & Full Multi-Codec Engine (`pkg/metal` + `native/metal/metal_engine.mm`)**:
  - Dense, Attention & Hybrid SSM: `be_rmsnorm_f32`, `be_m_add_rmsnorm` (fused residual + `residual_mult` + RMSNorm), `be_layernorm_f32`, 2-SG × 4-row/SG `be_m_gemv_bf16`/`be_m_gemv_f16`, `be_swiglu_f32`, `be_rope_f32` (NeoX + Interleaved + YaRN + `llama3` smooth wavelength + `LongRoPE` per-pair `inv_freq` & `mscale` + partial RoPE), **Mac default `Q8_0` INT8 KV quantize + fused inline-sigmoid-gated GQA SDPA decode**, Metal 3 `simdgroup_half8x8 -> float8x8`, **Hardware Metal 4.0 M5 NAX cooperative `execution_simdgroups<8>`** (`BF16` & `INT8 × INT8 -> INT32`, `bit_exact_err = 0`), `GDN`, `ShortConv`, and `Mamba-2`.
  - Quantized GEMV & Zero-Host-Sync Single-CommandBuffer Sparse MoE: MLX-style `qmv_fast` (`2-SG × 4-row/SG`) + branchless `float4` factored `2/3/4/5/6/8-bit` `Affine/JANG` (normalizing `BF16`, `F16`, and `F32` `.scales`/`.biases`), `Prism Hadamard Bonsai 2-bit` (`FWHT-512` + `.signs` + `hadamard.json`, `4B Bonsai 2-bit` **`111.9 tok/s`**), `NVIDIA NVFP4` (Compressed-Tensors & MLX `E2M1 g16`, `Qwen3-0.6B-NVFP4` **`267.8 tok/s`**, `Qwen3.5-4B-nvfp4` **`114.6 tok/s`**), `OCP MXFP4` (Compressed-Tensors & MLX `E2M1 + UE8M0 g32`, `Llama-3.2-1B-MXFP4` **`297.5 tok/s`**), `bitsandbytes NF4` (single & nested double-quant `g64`, **`306.3 tok/s`**), `ExLlamaV3 EXL3` (`MCG`/`MUL1` `H128` 7-stage FWHT trellis, **`278.3 tok/s`**), `TorchAO _weight_qdata` (`INT8` & `FP8`), `GPTQ-Int4`, `AWQ-Int4`, `Compressed-Tensors W8A16` (`.weight_packed` zero-repack), `128×128` Block & Per-Channel `FP8 E4M3`, `JANGH 3-bit H32`, `JANGT 2.5 bpw H128`, **11 native `GGUF` types** (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` + fused `Gate+Up+Act`), `DeepSeek-V2/V3` Multi-Head Latent Attention (`MLA` + `YaRN` RoPE + `64E top-6` + `2 Shared Experts` MoE, `DeepSeek-V2-Lite-4bit` **`139.7 tok/s`**), GPU-resident 3D `switch_mlp` & packed `experts.*` Sparse MoE (`OLMoE 64E top-8` **`267.2 tok/s`**, `LFM2-8B-A1B 32E top-4` **`279.3 tok/s`**), zero-copy `pread` + `F_NOCACHE` Metal arenas, and macOS `F_NOCACHE` O(1) oldest-cache SSD eviction.
- **45+ Live CUDA GB10 Spark Kernels & Production Multi-Family Engine (`native/cuda/spark/`)**:
  - **0 warnings / 0 spills / 0 stack frame** across `sm_121a`, 4-warp SMEM-tiled `64×64` Blackwell `NVFP4 OMMA.SF` & `MXFP8 QMMA.SF` Tensor Cores, `L1::no_allocate` BF16 & lossless `BF12` GEMV, branchless vectorized `2/3/4/5/6/8-bit` `Affine/JANG`/`mlx-community` (`BF16`/`F16`/`F32` scales), `Prism Hadamard Bonsai 2-bit` (`FWHT-512` + `.signs`, `4B Bonsai 2-bit` **`109.8 tok/s`**), `NVIDIA NVFP4` (Compressed-Tensors & MLX `E2M1 g16`, `Qwen3-0.6B-NVFP4` **`172.1 tok/s`**), `OCP MXFP4` (Compressed-Tensors & MLX `E2M1 + UE8M0 g32`, `Qwen3-0.6B-MXFP4` **`177.4 tok/s`**, `Llama-3.2-1B-MXFP4` **`119.8 tok/s`**), `bitsandbytes NF4` (single & nested double-quant, **`323.3 tok/s`**), `ExLlamaV3 EXL3` (`MCG`/`MUL1` `H128` trellis -> `BF16` **`195.3 tok/s`** / `Lossless BF12` **`225.0 tok/s`**, 32/32 bit-exact!), `TorchAO _weight_qdata` (`INT8` & `FP8`), `GPTQ-Int4`, `AWQ-Int4`, `Compressed-Tensors W8A16`, pre-transformed FWHT-32 128B-coalesced `JANGH2` (`30B JANGH2` **`16.90 tok/s` = `2.04×`**), **11 native `GGUF` types** (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), native `128×128` Block & Per-Channel `FP8 E4M3`, `DeepSeek-V2/V3` Multi-Head Latent Attention (`MLA` + `YaRN` RoPE + `64E top-6` + `2 Shared Experts` MoE, `DeepSeek-V2-Lite-4bit` **`112.1 tok/s`**), **captured `M=1` CUDA Graph decode** (`OLMoE-4bit` **`217.8 tok/s`**, `LFM2-8B-A1B-4bit` **`194.1 tok/s`**), fused `Add+RMSNorm`, fused inline-sigmoid-gated `FP8`/`BF16`/`TQ4` SDPA, Programmatic Dependent Launch (`PDL`), dual-rail 400 Gbps ConnectX-7 RoCEv2 TP=2, persistent `O_DIRECT` + `io_uring` loader, and Linux `O_DIRECT` O(1) oldest-cache SSD eviction.
- **Native Multi-Quant Image Generation, Image Editing & 3D Video Generation (`native/cuda/spark/spark_diffusion.cu` & `native/metal/metal_diffusion.mm`)**:
  - **0 warnings / 0 spills / 0 stack frame** native C++17/CUDA (`cuBLASLt` BF16 Tensor Cores) and Objective-C++17/Metal 3 (`simdgroup_half8x8 -> float8x8`) diffusion pipelines:
    - **`FLUX.2-Klein-4B` Image Generation (`txt2img`) & Reference-Conditioned Image Editing (`edit`, 4D RoPE `T=10`):** 27L Qwen3 Text Encoder (`[9, 18, 27]` taps) + 5 Double / 20 Single MMDiT blocks + full `AutoencoderKLFlux2` 2D VAE Encoder & Decoder across **`MFLUX-Q8`**, **`FP8 E4M3`** (`39.37 dB` PSNR vs `MFLUX-Q8`), **`TorchAO INT8`** (`50.06 dB` PSNR / `0.99999` cosine vs `MFLUX-Q8`), and **`MFLUX-Q4`** (`2.03 GB`, `240.2 ms/step` CUDA / `381.5 ms/step` Metal).
    - **`Wan 2.1 T2V 1.3B` Multi-Frame Video Generation (`txt2vid`):** Native 24L `UMT5-XXL` `FP8` Text Encoder + 30-block `WanTransformer3DModel` (3D RoPE `(44,42,42)`) + full `WanVAE3D` 3D Causal Video VAE (`OITWH` causal 3D convs + frame-0-preserving `upsample3d`) across **`Native BF16`** (`49.2 ms/step` CUDA / `110.6 ms/step` Metal), **`Native FP8 E4M3`** (`24.20 dB` PSNR vs `BF16`), **`Symmetric INT8 W8A16`** (`30.93 dB` PSNR / `0.9952` cosine vs `BF16`), and **`MFLUX-Q4`** (`0.80 GB`).
- **11-Subsystem Blackwell Datacenter (`B300`/`GB300` `sm_103a`, `B200` `sm_100a`) & Workstation (`RTX PRO 6000` `sm_120a`) Suite (`native/cuda/blackwell/`)**:
  - **0 warnings / 0 spills / 0 stack frame** across `sm_100a;103a;120a`: dynamic `libcublas` `tcgen05` zero-copy `M_PAD=8` (`0` pad/unpad launches across `M=1..8` + hybrid cuBLAS/PDL CUDA Graph capture), 2-kernel 128-bit streaming BF16 & 4-bit Affine mega-fused bottleneck `mHC` (`rank=256, hc=4` register fast path), **32-register 0-spill** lock-free multi-CTA self-resetting `atom.acq_rel.gpu` Router + Warp-Parallel Top-K + Shared Gate, Zero-Sync `1024`-route (`B=1..128`) `tile_cap=8` BF16 Routed MoE `Path A` + CUDA 13.3 `CUDA_R_16BF`-output fused 2-stage `cublasGemmGroupedBatchedEx` `Path B`, unified 8-warp `256`-key-block `hd=64/128/256` gated QSA/SDPA (`0-ULP q_len=1..=16` & `0-ULP` across the `2048` QSA boundary), 1-launch 5-way horizontal split, load-time `H32`/`H128` Walsh-Hadamard folding, 4-warp `BV=16` chunked GDN prefill, and **256-token `0-ULP` `AR (M=1 Graph+PDL) == Native MTP (M=4)` parity**.
- **40+ Model Types & 20+ Weight Formats:** Tensor-driven detection (`pkg/formats/detect.blood`, `config_loader.blood`), Strata 3-tier W-TinyLFU/GDSF SSD MoE expert offloading, `MFlashKV` 4K-block delta SSD prefix cache, and Extreme SpecDec (`DFlash2 > DFly2 > DSpark > LiLiCorr > Native MTP > Eagle-3 > SkeletonSam`, Rule-0 uncapped adaptive depth, load-time zero-ramp `CostPrior`, dual-drafter hysteresis, `Y-Tree` ancestor masks, `PlanarExactRescore` & `Proxy2BitTop64Rescore` heads).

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
  -DBE_BLACKWELL_ARCHS="100a;103a;120a"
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
- [docs/FORMATS-AND-MODELS.md](docs/FORMATS-AND-MODELS.md) & [docs/SPECDEC-AND-CACHE.md](docs/SPECDEC-AND-CACHE.md) & [docs/ROADMAP.md](docs/ROADMAP.md)

## License & Notices

MIT License — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
