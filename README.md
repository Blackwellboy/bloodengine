# BloodEngine

Native, hardware-first LLM inference engine written in [Blood](https://github.com/anomalyco/blood) (`v0.0.28`), designed from first principles around three dedicated GPU execution engines sharing one memory-safe, zero-GC, capability-typed engine core:

1. **Metal Engine (`pkg/metal`)** — Apple Silicon M1–M5 Max/Ultra (Metal 3 `simdgroup_matrix` + Metal 4 NAX/MPP, unified memory, `pread` + `F_NOCACHE`, SSD expert offload, MFlashKV).
2. **CUDA Spark Engine (`pkg/cuda_spark` + `native/cuda/spark`)** — NVIDIA DGX Spark (`GB10`, `sm_121a`/`sm_121f`, 128 GiB LPDDR5X UMA, 48 SMs, 24 MiB L2, 1×/2×/4× switchless ConnectX-7 RoCEv2 ring, `io_uring` `O_DIRECT` Engram & Strata SSD MoE).
3. **CUDA Blackwell Engine (`pkg/cuda_blackwell` + `native/cuda/blackwell`)** — NVIDIA DGX Station GB300 (`sm_103a`, 252–288 GB HBM3e + 496 GB Grace LPDDR5X over 900 GB/s NVLink-C2C), B300 / HGX B300 (`sm_103a`, 288 GB HBM3e @ 8.0 TB/s, NVLink 5.0 / NVSwitch, `tcgen05`/TMEM), B200 (`sm_100a`), and RTX PRO 6000 Blackwell (`sm_120a`, 188 SMs, 96 GB GDDR7 @ 1,792 GB/s, PCIe Gen5 P2P + cold-first HostMapped overflow).

## Why Blood?

- **Systems speed without GC pauses or lifetime syntax:** Native LLVM compilation with compile-time ownership checks and zero runtime garbage collection.
- **Explicit capability-tracked FFI & effects:** Hardware GPU bridges (`extern service MetalSys`, `SparkSys`, `BlackwellSys`) and filesystem/network boundaries (`std.sys.Fs`, `std.sys.MemFs`) are typed and swappable at compile time.
- **Built-in property testing and fast incremental verification:** Sub-second `blood check`, `blood lint`, and seeded property tests (`std.Tape`) verify unaligned tensor shapes, odd prefix-cache boundaries, and adaptive speculative ladders directly inside the language toolchain.

## Workspace Layout

```text
bloodengine/
├── workspace.blood                  # Blood workspace manifest (toolchain 0.0.28)
├── native/
│   ├── include/bloodengine_abi.h    # Shared clean-room C11 ABI across all 3 backends
│   └── cuda/                        # CMake CUDA build (sm_121a Spark + sm_100a/103a/120a Blackwell)
├── pkg/
│   ├── core/                        # Hardware physics, roofline floors, quant math, arch routing
│   ├── formats/                     # Tensor-driven safetensors/GGUF parsers, alignment & quant resolver
│   ├── runtime/                     # Native per-layer state, prefix cache, Rule-0 SpecDec, continuous batching
│   ├── serve/                       # O(N) SpecialTokenTrie, OpenAI/Responses/Anthropic SSE protocol layer
│   ├── metal/                       # Engine 1: Live Apple Silicon Metal 3/4 Objective-C + MSL backend
│   ├── cuda_spark/                  # Engine 2: DGX Spark GB10 (sm_121a/f) runtime & topology backend
│   ├── cuda_blackwell/              # Engine 3: DGX Station GB300 / B300 / RTX PRO 6000 backend
│   └── cli/                         # `bloodengine` CLI (discover, roofline, selftest, inspect)
└── docs/
    ├── ARCHITECTURE.md              # Layered engine design & invariants
    ├── METAL.md                     # Engine 1 specification (Apple Silicon Metal 3 + Metal 4 NAX)
    ├── CUDA-SPARK.md                # Engine 2 specification (NVIDIA DGX Spark GB10)
    ├── CUDA-BLACKWELL.md            # Engine 3 specification (DGX Station GB300 / B300 / RTX PRO 6000)
    ├── FORMATS-AND-MODELS.md        # 14+ weight formats & architecture family matrix
    ├── SPECDEC-AND-CACHE.md         # Rule-0 adaptive SpecDec (6 lanes + SAM) & prefix caching
    └── ROADMAP.md                   # Phased milestones M0–M5 across core + all 3 engines
```

## Quickstart

### 1. Install Blood (`v0.0.28`)

```sh
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"
blood --version
```

### 2. Check, Lint, Test & Build

```sh
blood check
blood lint
blood test --show-output
blood build bloodengine.cli.main -o ./bloodengine
```

### 3. Run Hardware Discovery, Roofline Pricing & Live GPU Self-Test

```sh
./bloodengine discover
./bloodengine roofline
./bloodengine selftest
./bloodengine inspect /path/to/model.safetensors
```

### 4. Build Native CUDA Backends (Linux with CUDA 13+)

```sh
cmake -S native/cuda -B native/cuda/build \
  -DBE_SPARK_ARCHS="121a" \
  -DBE_BLACKWELL_ARCHS="100a;103a;120a"
cmake --build native/cuda/build -j
```

## Core Engineering Invariants

1. **Tensors are the source of truth:** Per-projection formats (`BF16`, `Affine 2–8b`, `JANG`, `JANGH`, `JANGHT`, `JANGTQ`, `Bonsai 1.75b`, `MXFP4`, `MXFP8`, `NVFP4`, `Block-FP8`, `GGUF`, `EXL3`, `GPTQ/AWQ`) are resolved directly from tensor payloads; `config.json` cross-checks only.
2. **Advisory memory, never refusal walls:** Memory estimates warn and plan cold-first offloading (HostMapped / NVLink-C2C / SSD); they never block loading a model.
3. **Rule-0 adaptive speculative decoding:** Adaptive always owns runtime draft depth and verify width across `DFlash2`, `DFly2`, `DSpark`, `LiLiCorr`, `Native MTP`, `Eagle-3`, and `SkeletonSam`. Bundle metadata may seed starting depth only and may never cap the ladder.
4. **Native per-layer state & exact rollback:** Full KV, sliding-window KV, shared KV, latent MLA + sparse indexer, and recurrent SSM (`GDN`/`KDA`/`Mamba-2`) maintain exact checkpoints with unpadded logical lengths across odd boundaries (`137`, `317`, `1025`, `4097` tokens).
5. **Hardware-first roofline verification:** Every kernel ships with 0 register spills (CUDA) / bounded TG SRAM (Metal), unaligned-shape CPU FP64 parity gates, and cross-chip fallback verification (`Metal 4 NAX` + `Metal 3`).

## License

MIT License — see [LICENSE](LICENSE).
