# Engine 3: NVIDIA DGX Station GB300, B300 & RTX PRO 6000 (`pkg/cuda_blackwell` + `native/cuda/blackwell`)

## Target Silicon Matrix

| Hardware SKU | CUDA Arch | SMs | GPU Memory | GPU BW | Host / Coherent Memory | Interconnect |
|---|---|---:|---|---:|---|---|
| **DGX Station GB300** | `sm_103a` | 160 | `252–288 GB` HBM3e | `7.1–7.4 TB/s` | `496 GB` Grace LPDDR5X (`~396 GB/s`, `748–784 GB` coherent) | `900 GB/s` NVLink-C2C |
| **B300 / HGX B300** | `sm_103a` | 160 | `288 GB` HBM3e / GPU (`2.3 TB` / 8×) | `8.0 TB/s` | `512 GB–2 TB+` DDR5 | NVLink 5.0 (`900 GB/s` bi-dir / `14.4 TB/s` 8-GPU NVSwitch) + CX-8 `800 Gb/s` |
| **B200 / HGX B200** | `sm_100a` | 148 | `192 GB` HBM3e / GPU | `8.0 TB/s` | `512 GB–2 TB+` DDR5 | NVLink 5.0 / NVSwitch |
| **RTX PRO 6000 Blackwell** | `sm_120a` | 188 | `96 GB` GDDR7 / GPU (`384 GB` / 4×) | `1,792 GB/s` | `256 GB–1 TB+` DDR5 | PCIe Gen5 x16 P2P (`~64 GB/s` bi-dir) + NCCL |

## Implemented & Live-Verified Today

- **Dynamic `libcublas` `tcgen05` Engine (`native/cuda/blackwell/blackwell_tcgen05.cuh`):**
  - Lazy `dlopen("libcublas.so.13" / "libcublas.so.12")` with zero build-time `libcublas` link dependency.
  - Enforces exact FP32 accumulation (`CUBLAS_COMPUTE_32F`) with `CUBLAS_PEDANTIC_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`, `CUBLAS_ATOMICS_NOT_ALLOWED`, a `32 MiB` device workspace, and `warmup_for_capture(stream)` outside `cudaStreamBeginCapture` so hybrid top-level CUDA Graphs capture `cublasGemmEx` + custom PDL kernels cleanly.
  - **Zero-Copy `M_PAD=8` (`gemm_bf16_mpad8`):** When `x` and `out` have `alloc_rows = blackwell_mpad8_alloc_rows(rows) = max(rows, 8)` (16-byte aligned), executes `cublasGemmEx(M=8, N, K)` directly in-place with **`0` `pad_rows` and `0` `unpad_rows` launches** across `M = 1..8` (`0-ULP M=1 == M=2..=8`).
  - **Fused 2-Stage `cublasGemmGroupedBatchedEx` MoE Prefill (`moe_bf16_grouped_fused`, `Path B`):** Reusable pinned + device pointer staging reading `route_starts[0..=E]` once, uploading `gate_up` and `down` pointer tables together, and running `GroupedGemm(gate_up)` -> `k_blackwell_bf16_silu_mul_split` -> `GroupedGemm(down)` with **`CUDA_R_16BF` output type** (required by CUDA 13.3 while accumulating in exact `CUBLAS_COMPUTE_32F`).
- **Full B300 / Workstation Blackwell Zero-Spill Kernel Suite (`native/cuda/blackwell/blackwell_kernels.cuh`, `sm_100a;103a;120a`, `0` warnings / `0` spills):**
  1. **Programmatic Dependent Launch (`BE_PDL_ENTRY()` + `be_launch_pdl`):** `griddepcontrol.wait` + `griddepcontrol.launch_dependents` on every hot decode kernel (`sm_90+` / `sm_100a` / `sm_103a` / `sm_120a` / `sm_121a`) overlapping dependent block scheduling with predecessor kernel tails while producing bit-identical results on or off.
  2. **End-to-End 2-Kernel 128-Bit Streaming BF16 & 4-Bit Affine Mega-Fused Bottleneck `mHC`:** `k_blackwell_hc_down_bot_bf16` (8 warps/row fused `[W_down; W_inject]` `L1::no_allocate` GEMV + bottleneck `silu(round_bf16(dot)/hc)`) + `k_blackwell_hc_up_mix_bf16` (4 warps/CTA with register-resident `rank=256, hc=4` fast path issuing 4 stream `uint4` loads back-to-back, zero SMEM, zero barriers) + `k_blackwell_hc_down_bot_affine4` for compressed discrete-GDDR7 runs + stream-residual `k_blackwell_hc_stream_down_bf16` / `up_bf16`.
  3. **Full-SM-Saturating Lock-Free Multi-CTA Fused BF16 Router GEMV + Warp-Parallel Top-K + Shared Gate (`k_blackwell_bf16_router_topk_fast`):** `Grid(experts + has_shared_gate, tokens)` × `128` threads (`4` warps/expert row), `__stcg` logit store + self-resetting `atom.acq_rel.gpu` per-token arrival counter (100% CUDA-Graph replayable without `cudaMemsetAsync`!) + 32-lane warp-parallel Softmax/Sigmoid Top-K (`0` spills, `0-ULP M=1 == M=2..=128`).
  4. **Zero-Sync BF16 Routed MoE `Path A` (`1024` routes, `B = 1..128`, `E <= 2048`):** Single-CTA zero-atomic `tile_cap=8` planner (`k_blackwell_moe_plan8`) + template-specialized `<1,2,3,4,8>` `L1::no_allocate` streaming `k_blackwell_bf16_moe_gate_up_silu_plan` & `k_blackwell_bf16_moe_down_plan` + deterministic fixed-slot `k_blackwell_bf16_moe_combine` (with optional gated shared expert, `0` host syncs, `0-ULP M=1 == M=4 == M=16 == M=128`).
  5. **8-Warp 256-Key-Block Single-Stream & Multi-Lane Batched Gated QSA/SDPA (`hd = 64 / 128 / 256`, `FP8 E4M3` / `Q8_0 INT8` / `BF16` KV):** Shared `bw_sdpa_256key_8warp_core` guarantees **`0-ULP q_len=1 == 2..=16`** AND **`0-ULP` bit-exactness between single-stream decode/verify and multi-lane batched QSA across the `2048` QSA transition boundary**, paired with 1-launch `k_blackwell_batch_rope_kv_write_bf16` (zero-stack RoPE), 1-launch 5-way horizontal projection split (`k_blackwell_split_rows_bf16_g8`), and `Split-K=16` long-context FP8 SDPA.
  6. **Load-Time Lossless Materialization & 4-Warp `BV=16` Chunked GDN Prefill:** In-place orthogonal Walsh-Hadamard `H32` & `H128` folding (`k_blackwell_hadamard_h32/h128_bf16_inplace`), Affine->BF16 GPU dequant, expert `Gate+Up` interleaving, and `k_blackwell_gdn_chunked_bv16` (`0-ULP` aligned with single-token recurrent GDN).
- **Zero-Alloc Blood Dispatch & Sharding Planners (`pkg/cuda_blackwell/blackwell.blood`):**
  - `classify_sku`, `classify_heterogeneous_pool`, `plan_h128_moe_sharding`, `plan_blackwell_placement`, `plan_blackwell_routed_moe`, `plan_blackwell_gdn_dispatch`, and Law-7-enforcing `plan_blackwell_decode_dispatch` (`@budget(max_heap_allocs: 0, max_buffer_copies: 0)` verified).

## Core Blackwell Architectural Laws

### Law 1 — Zero-Copy `M_PAD=8` (`326 -> 0` Pad/Unpad Launches per Token)
On `7.1–8.0 TB/s` HBM3e (`sm_103a`), all `163` `tcgen05` dense GEMMs + `40` BF16 routed MoE layers + `30` GDN layers take `< 3.7 ms/tok` combined, whereas `326` `pad_rows` / `unpad_rows` launches for `M = 1..7` waste `13.5 ms/tok` (`40%` of total decode time!). Pre-sizing decode scratch and `logits` to `alloc_rows = max(rows, 8)` (`blackwell_mpad8_alloc_rows`) eliminates every single pad/unpad launch across `M = 1..8`.

### Law 2 — End-to-End 2-Kernel Streaming Mega-Fused `mHC` (`6.7–8.6×` Faster)
Materialized BF16 `mHC` blocks MUST dispatch `k_blackwell_hc_down_bot_bf16` + `k_blackwell_hc_up_mix_bf16` (with the register-resident `rank=256, hc=4` fast path issuing all 4 stream `uint4` loads back-to-back) — never falling back to legacy low-CTA dense `mHC` kernels (`9.97 ms -> 1.30 ms` across 81 calls). On discrete 96 GB RTX PRO 6000 (`sm_120a`) when weights remain quantized, dispatch `k_blackwell_hc_down_bot_affine4`.

### Law 3 — Unified 8-Warp 256-Key-Block Gated QSA/SDPA (`0-ULP` Across `2048` Boundary)
Single-stream decode/verify (`q_len = 1..=16`) and multi-lane batched QSA MUST share the exact same 8-warp `256`-key-block online LSE merge tree (`bw_sdpa_256key_8warp_core`) so `q_len = 1` is `0-ULP` bit-identical to `q_len = 2..=16` and crosses the `2048` QSA transition boundary with zero arithmetic drift. Reserve `SPLIT_K = 16` (`k_blackwell_fp8_sdpa_splitk`) for long-context single-stream SM saturation (`>= 4K` on 188-SM `sm_120a`, `>= 8K` on `sm_103a`).

### Law 4 — Full-SM-Saturating Lock-Free Router + Zero-Sync `1024`-Route MoE `Path A`
- Fuse router GEMV + shared-expert gate + warp-parallel Top-K into ONE lock-free multi-CTA launch (`k_blackwell_bf16_router_topk_fast`) using a self-resetting `atom.acq_rel.gpu` counter so CUDA Graphs replay indefinitely with zero `cudaMemsetAsync`.
- Extend zero-sync `tile_cap=8` BF16 Routed MoE `Path A` all the way to `1024` routes (`B = 1..128` at `top_k = 8`), reserving `Path B` (`cublasGemmGroupedBatchedEx` with CUDA 13.3 `CUDA_R_16BF` output type) for `routes > 1024` prefill/large batches.

### Law 5 — Programmatic Dependent Launch (`PDL`) & Disjoint Graph Concurrency
Begin every decode kernel with `BE_PDL_ENTRY()` (`griddepcontrol.wait` + `griddepcontrol.launch_dependents`) and launch via `cudaLaunchAttributeProgrammaticStreamSerialization` inside hybrid top-level CUDA Graphs so dependent CTA scheduling overlaps predecessor tails with `0-ULP` identical bits.

### Law 6 — Memory-Model & ISA Isolation (`sm_103a` vs `sm_120a` vs `sm_121a`)
Never run UMA-assuming pointers on discrete 96 GB GDDR7 (`RTX PRO 6000` `sm_120a`), and never emit `tcgen05`/TMEM instructions on `sm_120a`/`sm_121a`. On heterogeneous hosts containing both `B300` (`sm_103a`) and `RTX PRO 6000` (`sm_120a`), isolate TP pools via `classify_heterogeneous_pool` and use cold-first `HostMapped` placement (`plan_blackwell_placement`) instead of refusing loads.

### Law 7 — Strict Graph-Invariant & Row-Invariant `0-ULP AR (M=1) == Native MTP (M=2..=16)`
**Never** gate an `M = 1..=16` custom kernel's arithmetic path on `!is_capturing_cuda_graph`! If `M = 1` AR runs inside a captured CUDA Graph and falls back to `cuBLAS tcgen05` (`16-wide UMMA` reduction tree) while `M = 4` Native MTP runs eagerly through a custom `8-warp FMA` reduction tree (e.g., in `mHC`), the `1-ULP` BF16 rounding difference compounds across 80+ blocks and flips greedy tokens within `< 10` steps. Every `M = 1..=16` operator in `bloodengine` is 100% static-pointer, zero-host-sync, CUDA-Graph + PDL capturable, and executes the **exact same kernel and reduction tree** in both captured AR and eager/captured MTP (`256/256` tokens `0-ULP` verified in `be_blackwell_verify`).
