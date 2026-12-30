# Engine 1: Apple Silicon Metal (`pkg/metal`)

## Target Silicon & Physical Ceilings

| Silicon | GPU Family | Cores | Spec Peak BW | Effective `BW_eff` | Matrix Engine | Critical Limits |
|---|---|---:|---:|---:|---|---|
| M1–M2 Max / Ultra | Apple7 / Apple8 (`g13`/`g14`) | 32–76 | 400–800 GB/s | ~325–650 GB/s | Metal 3 `simdgroup_matrix` | 32 KiB TG SRAM; M1 lacks native BF16 MMA |
| M3–M4 Pro / Max | Apple9 / Apple9+ (`g15`/`g16`) | 20–40 | 273–546 GB/s | ~225–450 GB/s | Metal 3 `simdgroup_matrix` | Dynamic Caching (regs + TG + L1 share pool); NO NAX |
| M5 Base / Pro / Max | Apple10 (`g17*`) | 10–40 | 153–614.4 GB/s | ~125–504 GB/s | Metal 4 NAX/MPP (`g17p` excluded) | `~2x` INT8/UINT2b NAX TOPS vs BF16 |
| M5 Ultra | Apple10 (`g17d`) | 80 | 1,228.8 GB/s | ~1,000 GB/s | Metal 4 NAX/MPP | Dual-die UltraFusion `~26 us` serial dispatch barrier |

## Implemented Today (Live-Verified on Apple M5 Max)

- **Native Objective-C + Metal bridge** (`pkg/metal/native/metal_bridge.m`) compiled directly by Blood's FFI pipeline (`frameworks: ["Metal", "Foundation"]`) with runtime MSL compilation (`newLibraryWithSource`).
- **Optional upstream `ml-explore/mlx-c` bridge** (`pkg/metal/native/mlxc_bridge.c` + `pkg/metal/mlxc.blood`) loading `libmlxc.dylib` dynamically via `dlopen` when installed, with clean standalone fallback.
- **Exact Metal 4 NAX detection:** Enforces `macos >= 26.2 && gpu_gen >= (arch.ends_with("p") ? 18 : 17)` so non-NAX Apple GPUs (M1–M4 and `g17p`) never silently execute invalid NAX dispatches.
- **Mac Default `Q8_0` (`INT8`) KV Cache:** `be_q8_kv_quantize` + zero-dequant `be_q8_sdpa_decode` verified live against CPU FP64 at odd `seq_len = 137` (`GQA 8:2`, `head_dim = 128`).
- **Live GPU compute kernels verified against CPU FP64 at unaligned shapes:**
  - Core ops: `be_rmsnorm_f32`, `be_gemv_f32`, `be_swiglu_f32`, `be_rope_f32` (NeoX + Interleaved + YaRN).
  - 8 Quantized GEMV codecs: `Affine 4-bit`, `Affine 6-bit`, `JANGH 3-bit H32` (OddCubicV2 + in-register SIMD-32 FWHT), `JANGT 2.5 bpw H128` (12-bit trellis + TG FWHT-128), `OCP MXFP4`, `NVIDIA NVFP4`, `GGUF Q4_0`, `EXL3 MUL1 H128`.
  - MoE & Zero-Copy I/O: Softmax & DeepSeek Sigmoid+Bias Top-K routers (`384E top-6`), plus zero-copy `open()` + `fcntl(fd, F_NOCACHE, 1)` + `pread()` directly into an `MTLResourceStorageModeShared` unified Metal buffer verified via GPU FNV-1a checksum.
- **Cross-OS buildability:** Non-macOS hosts link `native/metal_stub.c` cleanly so Linux CI checks and tests the full workspace.

## Full Engine Design Laws (Milestones M1–M5)

### 1. Metal 3 + Metal 4 NAX Dual-Path Discipline
- Every Metal 4 NAX / MPP (`matmul2d`) kernel must ship alongside a verified Metal 3 (`simdgroup_matrix<T, 8, 8>`) path tested under `emulate_no_nax = true`.
- **Never mix custom MPP NAX dispatches inside per-layer small-batch (`S = 1..16`) decode/verify loops:** interleaving Metal 3 and custom MPP pipelines incurs ~60 µs/layer in hardware pipeline-switch overhead. Use pure Metal 3 (`uint2` + `simdgroup_matrix` + `vec<T,4>`) for `S = 1..16` and reserve custom MPP NAX for prefill (`S >= 32`) and single-shot readout heads.
- **Bank-conflict-free TG tiles:** Pad `BK = 64` BF16 tiles to `BK_PAD = 72` (`+8` elements) and keep TG SRAM `<= 16 KiB` where possible for `>= 2` resident TGs/core.
- **Zero dynamic-index register spills & zero dynamic `simd_shuffle`:** Keep per-lane accumulators strictly compile-time unrolled and avoid runtime-indexed `simd_shuffle`.

### 2. Dual-Die UltraFusion Dispatch Collapse
- On M5 Ultra (80 cores, >1,000 GB/s), naive per-op dispatch hits a `~26 µs` cross-die barrier wall. Collapse serial dispatches to `< 200` per cycle via fused QKV+indexer projections, 2-launch fused shared-expert SwiGLU, 4-launch counting-sort MoE, fused mHC mixers, and pre-cast BF16 quant metadata.

### 3. Unified Memory Loader & Zero-Copy Alignment
- Load weights via parallel `pread` + `F_NOCACHE` into packed Metal arenas with `MTLResourceStorageModeShared` and explicit `MTLResidencySet` — avoiding `mmap` page-fault jitter and duplicate copies.
- Flag unaligned `U32`/`I32`/`F32` safetensors offsets (`offset % 4 != 0`) during inspection (`pkg/formats/safetensors.blood`).
- Support tiered SSD routed-expert offloading (`GPU hot set -> Host RAM tier -> NVMe pread F_NOCACHE`) bit-exact with resident weights.

### 4. MFlashKV & Compact KV
- Support `BF16`, `Q8_0`, `FP8 E4M3`, and `FP4`/MLA KV caches with zero-dequant tile reads and 4K-block delta SSD prefix cache restore.
- Split long prefill command buffers cleanly (`~250 ms` ceiling) to stay well clear of macOS GPU watchdog timeouts while maintaining zero-bubble wave pipelining (immediate flush on layer 0 + 4-layer async waves).
