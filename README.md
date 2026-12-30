# BloodEngine

Native, hardware-first LLM inference engine written in [Blood](https://github.com/anomalyco/blood) (`v0.0.28`), designed from first principles around three dedicated GPU execution engines sharing one memory-safe, zero-GC, capability-typed engine core:

1. **Metal Engine (`pkg/metal`)** — Apple Silicon M1–M5 Max/Ultra (Metal 3 `simdgroup_matrix` + Metal 4 NAX/MPP, **default INT8 `Q8_0` KV cache**, zero-copy `pread` + `F_NOCACHE` Metal arenas, SSD expert & MFlashKV 4K-delta cache offload, optional runtime-loaded upstream `ml-explore/mlx-c` bridge).
2. **CUDA Spark Engine (`pkg/cuda_spark` + `native/cuda/spark`)** — NVIDIA DGX Spark (`GB10`, `sm_121a`/`sm_121f`, 128 GiB LPDDR5X UMA, 48 SMs, 24 MiB L2, **default `FP8 E4M3` KV cache** with `FP4Paged` MLA / lossless `BF16` DCP4 / compact `TQ4` auto-routing, 1×/2×/4× switchless ConnectX-7 RoCEv2 ring, Linux `io_uring` `O_DIRECT` Engram & Strata SSD MoE).
3. **CUDA Blackwell Engine (`pkg/cuda_blackwell` + `native/cuda/blackwell`)** — NVIDIA DGX Station GB300 (`sm_103a`, 252–288 GB HBM3e + 496 GB Grace LPDDR5X over 900 GB/s NVLink-C2C), B300 / HGX B300 (`sm_103a`, 288 GB HBM3e @ 8.0 TB/s, NVLink 5.0 / NVSwitch, `tcgen05`/TMEM), B200 (`sm_100a`), and RTX PRO 6000 Blackwell (`sm_120a`, 188 SMs, 96 GB **discrete** GDDR7 @ 1,792 GB/s, PCIe Gen5 P2P + Split-K attention + cold-first HostMapped overflow) — with **per-GPU heterogeneous enumeration** so hosts combining B300 HBM3e (`sm_103a`) and discrete RTX PRO 6000 GDDR7 (`sm_120a`) GPUs isolate ISAs and memory models cleanly.

## Live-Verified Kernels & Capabilities (Today)

- **14 Live Apple Silicon Metal GPU Kernels** verified against CPU FP64 references at unaligned shapes (`137`, `67×137`, `67×256`, `317`, `pos=4097`, `seq_len=137`):
  - Dense & Attention: `be_rmsnorm_f32`, `be_gemv_f32`, `be_swiglu_f32`, `be_rope_f32` (NeoX + Interleaved + YaRN), **Mac default `Q8_0` INT8 KV quantize + zero-dequant GQA SDPA decode**.
  - 8 Quantized GEMV Formats: `Affine 4-bit`, `Affine 6-bit`, `JANGH 3-bit H32` (OddCubicV2), `JANGT 2.5 bpw H128` (12-bit trellis), `OCP MXFP4` (`E2M1+UE8M0`), `NVIDIA NVFP4` (`E2M1+E4M3+FP32`), `GGUF Q4_0`, `EXL3 MUL1 H128`.
  - MoE & Zero-Copy I/O: Softmax & DeepSeek Sigmoid+Bias Top-K routers (`384E top-6`), plus `pread` + `F_NOCACHE` direct disk-to-Metal-arena loading verified via GPU FNV-1a checksum.
- **CUDA Spark & Blackwell Kernel Foundation (`native/cuda/`)**:
  - Shared `be_quant_math.cuh` (`FP8 E4M3` KV, lossless `BF12`, `JANGH H32`, `JANGT H128`, `MXFP4`/`NVFP4` -> F32/BF16, `EXL3 MUL1` `dp4a`, `L1::no_allocate`).
  - `spark_kernels.cuh` + `spark_io_uring.c` (`O_DIRECT` + `io_uring` `COOP_TASKRUN`) + `spark_roce.h` (ConnectX-7 RoCEv2 ring).
  - `blackwell_kernels.cuh` (Split-K FP8 SDPA for 160–188 SMs, `tcgen05` compile-time guard) + `blackwell_comm.h` (NVLink 5 / NVLink-C2C / PCIe Gen5 P2P).
- **40+ Model Types & 16+ Weight Formats:** Tensor-driven detection (`pkg/formats/detect.blood`, `config_loader.blood`), Strata 3-tier W-TinyLFU/GDSF SSD MoE expert offloading, `MFlashKV` 4K-block delta SSD prefix cache, and Extreme SpecDec (`DFlash2 > DFly2 > DSpark > LiLiCorr > Native MTP > Eagle-3 > SkeletonSam`, Rule-0 uncapped adaptive depth, load-time zero-ramp `CostPrior`, dual-drafter hysteresis, `Y-Tree` ancestor masks, `PlanarExactRescore` & `Proxy2BitTop64Rescore` heads).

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
