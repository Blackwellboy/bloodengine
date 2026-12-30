# BloodEngine Architecture

## Layered Design

BloodEngine separates engine semantics (written in safe, capability-typed Blood) from silicon-specific compute and collective transport (isolated behind `extern service` FFI boundaries):

```text
+-----------------------------------------------------------------------------+
|  CLI & Serving Surface (pkg/cli, pkg/serve)                                 |
|  - OpenAI /v1/chat/completions, /v1/responses, /v1/completions              |
|  - Anthropic /v1/messages, O(N) SpecialTokenTrie, JSON Schema FSM, SSE      |
+-----------------------------------------------------------------------------+
|  Runtime Execution Layer (pkg/runtime)                                      |
|  - Native per-layer SeqState (FullKV, SWA, SharedKV, MLA/DSA, GDN/KDA/SSM) |
|  - Prefix Cache (exact replay, odd-boundary partial hit, media/salt keys)   |
|  - Rule-0 Adaptive SpecDec (DFlash2/DFly2/DSpark/LiLiCorr/MTP/Eagle3/SAM)  |
|  - Continuous Batching Scheduler (chunked prefill + concurrent decode)      |
+-----------------------------------------------------------------------------+
|  Tensor-Driven Format & Plan Layer (pkg/formats, pkg/core)                  |
|  - Binary safetensors (alignment audit) & GGUF v2/v3 header parsers         |
|  - Per-module quant resolver (14+ schemes; config.json cross-checks only)   |
|  - Hardware-first silicon profiles, M_crit ridge math, advisory memory plan |
+-------------------+---------------------------+-----------------------------+
| Engine 1: Metal   | Engine 2: CUDA Spark      | Engine 3: CUDA Blackwell    |
| pkg/metal         | pkg/cuda_spark            | pkg/cuda_blackwell          |
| Apple M1–M5 Ultra | NVIDIA DGX Spark GB10     | DGX Station GB300 / B300 /  |
| Metal 3 + 4 NAX   | sm_121a/f + RoCEv2 +      | B200 (sm_103a/100a) +       |
| ObjC + MSL        | io_uring O_DIRECT         | RTX PRO 6000 (sm_120a)      |
+-------------------+---------------------------+-----------------------------+
```

## Core Contracts

### 1. Memory Safety & Capability Boundaries
- Pure Blood packages (`core`, `runtime`, `serve`) declare `caps: []` — they cannot touch the filesystem, network, or raw pointers.
- Format loaders (`formats`) require only `caps: [.Fs]`, making every binary parser testable deterministically under `provide { std.sys.MemFs }`.
- GPU backends isolate all native Objective-C / C / CUDA calls behind explicit `extern service` interfaces (`MetalSys`, `SparkSys`, `BlackwellSys`) using flat `@repr(C)` structs and length-checked slices (`[f32]`, `mut [f32]`) with zero `std.Unsafe` in Blood code.

### 2. Unified C11 Backend ABI
`native/include/bloodengine_abi.h` defines the shared device probe (`be_device_info_t`), feature bitmask (`BE_FEAT_*`), status codes (`be_status_t`), and kernel parity probe (`be_kernel_probe_t`) consumed across all three GPU engines.

### 3. Hardware-First Roofline Pricing
Every step is bounded physically by:

```text
t_step >= max(ActiveBytes / BW_eff,  2 * ActiveParams * Tokens / TFLOPs_eff,  N_serial_dispatches * t_barrier)
```

Using achievable effective bandwidth (`BW_eff`, typically 78–86% of spec pin bandwidth) rather than datasheet peak prevents misdiagnosing already-saturated decode kernels and surfaces dispatch-barrier cliffs (such as dual-die UltraFusion barriers or host launch starvation) immediately.

### 4. Zero Artificial Refusal Guards
`bloodengine.core.evaluate_memory_advisory` computes weight, KV, and scratch footprints strictly to inform placement (VRAM vs HostMapped vs NVLink-C2C vs SSD) and emit warnings when headroom is tight. `blocks_load` is invariant-`false`.
