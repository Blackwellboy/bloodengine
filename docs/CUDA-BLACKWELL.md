# Engine 3: NVIDIA DGX Station GB300, B300 & RTX PRO 6000 (`pkg/cuda_blackwell` + `native/cuda/blackwell`)

## Target Silicon Matrix

| Hardware SKU | CUDA Arch | SMs | GPU Memory | GPU BW | Host / Coherent Memory | Interconnect |
|---|---|---:|---|---:|---|---|
| **DGX Station GB300** | `sm_103a` | 160 | `252–288 GB` HBM3e | `7.1–7.4 TB/s` | `496 GB` Grace LPDDR5X (`~396 GB/s`, `748–784 GB` coherent) | `900 GB/s` NVLink-C2C |
| **B300 / HGX B300** | `sm_103a` | 160 | `288 GB` HBM3e / GPU (`2.3 TB` / 8×) | `8.0 TB/s` | `512 GB–2 TB+` DDR5 | NVLink 5.0 (`900 GB/s` bi-dir / `14.4 TB/s` 8-GPU NVSwitch) + CX-8 `800 Gb/s` |
| **B200 / HGX B200** | `sm_100a` | 148 | `192 GB` HBM3e / GPU | `8.0 TB/s` | `512 GB–2 TB+` DDR5 | NVLink 5.0 / NVSwitch |
| **RTX PRO 6000 Blackwell** | `sm_120a` | 188 | `96 GB` GDDR7 / GPU (`384 GB` / 4×) | `1,792 GB/s` | `256 GB–1 TB+` DDR5 | PCIe Gen5 x16 P2P (`~64 GB/s` bi-dir) + NCCL |

## Implemented Today

- **Runtime-loaded Blackwell Driver bridge (`pkg/cuda_blackwell/native/blackwell_bridge.c`):** Probes `sm_103` (DGX Station GB300 / B300), `sm_100` (B200), and `sm_120` (RTX PRO 6000), inspects multi-GPU peer access (`cuDeviceCanAccessPeer`), identifies `tcgen05` TMEM & NVLink-C2C coherent memory, and delegates compute to `libbloodengine_cuda_blackwell.so`.
- **Blackwell multi-GPU sharding & placement planners in Blood (`pkg/cuda_blackwell/blackwell.blood`):**
  - `classify_sku` distinguishing `DgxStationGb300`, `HgxB300`, `HgxB200`, and `RtxPro6000`.
  - `plan_h128_moe_sharding`: Solves the `TP=4` Hadamard-128 divisibility hazard (e.g., `I = 2304 = 18 * 128` cannot split uniformly into `576` without cutting H128 blocks in half!) via exact uneven H128 blocks (`[640, 640, 512, 512]`) OR `HybridTpAttnEpMoe` (`TP=4` attention/shared + `EP=4` routed MoE with zero extra AllReduce).
  - `plan_blackwell_placement`: Cold-first HostMapped / NVLink-C2C placement planner for tight-VRAM configurations (e.g. `1× RTX PRO` 94.5 GiB or `2× RTX PRO` 98.4 GiB/rank) plus Host-RAM Engram/HiCache pinning on 256+ GiB workstations and DGX Station's 496 GB Grace LPDDR5X.
- **Native CUDA kernel foundation (`native/cuda/blackwell/`):** Multi-arch `sm_100a;sm_103a;sm_120a` (`libbloodengine_cuda_blackwell.so`, **0 warnings / 0 spill stores / 0 spill loads**) with compile-time `has_tcgen05_tmem()` dispatch guard, plus `be_blackwell_verify` live hardware parity harness verifying `0-ULP M=1 == M=16` invariance across `mpad8_zero_copy`, 2-kernel 128-bit streaming BF16 mega-fused `mHC`, single-stream fused FP8 SDPA + sigmoid attention gate + `SPLIT_K=16` LSE reduction, and fused BF16 router + Top-K (`256` experts).

## Full Engine Design Laws (Milestones M1–M5)

### 2. Extreme Single-Stream Decode Discipline (`sm_103a` B300 / GB300 & `sm_120a` RTX PRO 6000)

On `7.1–8.0 TB/s` HBM3e (`sm_103a`) and `1.8 TB/s` GDDR7 (`sm_120a`), raw Tensor Core `tcgen05` / `mma.sync` GEMMs, routed MoE, and recurrent GDN/KDA execute in `< 4 ms/token` total. At that speed, any uneliminated pad/unpad copy, legacy low-CTA fallback, or unfused micro-kernel immediately dominates `70–80%` of wall-clock latency! **Always profile and crush `M=1` single-stream AR waste FIRST** before layering SpecDec or Native MTP on top:

1. **Zero-Copy `M_PAD=8` Decode Scratch & Logits Allocation (`326 -> 0` copies/token):**
   - Always allocate decode activation scratch buffers and `logits` with `alloc_rows = max(rows, 8)` (128-byte aligned).
   - `tcgen05` / `cuBLASLt` `mpad8` GEMMs (`M = 1..8`) read and write directly in-place with **zero `pad_rows` / `unpad_rows` launches** (`M=1..7` pays zero copy tax!).
2. **2-Kernel 128-bit Streaming BF16 Mega-Fused mHC (`0-ULP M=1 == M=2..=16`):**
   - Materialized dense BF16 mHC layers MUST run through the 2-kernel 128-bit vectorized streaming kernels (`k_blackwell_hc_down_bot_bf16` + `k_blackwell_hc_up_mix_bf16`) with full SM saturation — NEVER silently falling back to low-CTA legacy dense mHC kernels (which are `6–14×` slower!).
3. **Single-Stream Fused Q8/FP8 SDPA + Attention Gate (`0-ULP q_len=1 == 2..=16`):**
   - For single-stream & SpecDec verify (`q_len = 1..16`), dispatch the single-stream 16-lane fused Q8/FP8 SDPA + sigmoid attention-gate kernel (`k_blackwell_fused_sdpa_gate`, `~0.1–0.2 ms`) instead of legacy multi-pass Split-K fallbacks (`~3.4 ms`, `>15×` slower) when context fits fast single-pass latency. Reserve `SPLIT_K=16` for true long-context SM saturation.
4. **Fused BF16 Router GEMV + Top-K Softmax/Sigmoid (`2x` fewer router launches):**
   - Fuse the MoE router projection (`H -> E`) and Top-K selection (`Softmax` or `Sigmoid+Bias`) into ONE kernel per layer (`k_blackwell_fused_router_topk_bf16`), cutting router launches in half (`80 -> 40` launches/token on 40-layer MoE models).
5. **Memory-Model Isolation (`sm_103a` HBM3e + NVLink-C2C vs `sm_120a` Discrete GDDR7/PCIe vs `sm_121a` GB10 UMA):**
   - Never run UMA-assuming pointers on `sm_120a` discrete GDDR7, and never run `tcgen05`/TMEM PTX on `sm_120a`/`sm_121a`. Keep heterogeneous `sm_103a` + `sm_120a` GPUs in isolated TP/execution pools via `classify_heterogeneous_pool`.

### 1. Architecture Split: Datacenter `sm_100a`/`sm_103a` vs Workstation `sm_120a`
- **Datacenter Blackwell (`sm_100a` B200, `sm_103a` B300 / DGX Station GB300):**
  - Unlock `tcgen05` 5th-gen Tensor Core instructions + Tensor Memory (TMEM) + 2-CTA MMA clusters + TMA multicast for native `NVFP4` (`13.5–15 PFLOPS` dense on B300), `MXFP4`, `MXFP8`, and `FP8` prefill and large-batch `B = 16..128` serving.
  - On **DGX Station GB300**, exploit the `900 GB/s` coherent NVLink-C2C link to place hot active weights + KV in `252–288 GB` HBM3e (`7.1+ TB/s`) while pinning 200 GB+ Engram tables, cold routed experts, and massive multi-session HiCache prefix pools in the `496 GB` coherent Grace LPDDR5X without PCIe DMA serialization.
  - On **4× / 8× B300**, use NVLink 5.0 / NVSwitch single-process P2P IPC AllReduce/ReduceScatter inside CUDA Graphs (with deterministic rank order for 0-ULP parity), `TP4`/`TP8` + `DCP` + `EP` hybrid parallelism, and Host-RAM HiCache KV offload for 1M-context multi-stream serving.
- **Workstation Blackwell (`sm_120a`, 1× / 2× / 4× RTX PRO 6000):**
  - **Discrete Non-Unified Memory Model (`DiscreteGddr7Pcie`):** Unlike DGX Spark GB10 (UMA) or DGX Station GB300 (coherent NVLink-C2C), RTX PRO 6000 uses discrete 96 GB GDDR7 over PCIe Gen5. Never assume unified pointer access; use explicit `cudaMalloc`, pinned staging (`cudaHostAllocMapped`), and async double-buffered DMA prefetch for overflow slices.
  - **Heterogeneous Nodes (`B300 sm_103a` + `RTX PRO 6000 sm_120a` on one host):** `pkg/cuda_blackwell/blackwell.blood` enumerates every GPU independently (`probe_all_devices()`) and separates `Tcgen05Tmem` (`sm_100a`/`sm_103a`) from `Sm120aWorkstation` (`sm_120a`) via `classify_heterogeneous_pool` so tensor-parallel groups never mix incompatible ISAs or memory models.
  - **188-SM Saturation Rule:** Decode kernels must launch `>= 188–376` CTAs. Apply Split-K (`SPLIT_K = 16`, implemented in `k_blackwell_fp8_sdpa_splitk` + `k_blackwell_fp8_sdpa_reduce`) on `M <= 8` attention decode, finer N-tiling (`1–2 rows/warp`) on narrow-N GEMVs (`wkv`, `wq_a`, `wo_b`), and parallel multi-CTA `mHC` reductions.
  - **Inter-GPU Transport:** Replace RoCEv2 with single-process multi-GPU CUDA PCIe Gen5 P2P IPC kernels (`~3–6 µs` small-payload AllReduce inside CUDA Graphs, with `cudaHostAllocMapped` fallback if ACS blocks P2P) and NCCL for bulk prefill (`> 1 MiB`), plus 2-half Copy-Engine overlapped prefill.
  - **Cold-First VRAM Overflow (Never Refuse):** When a checkpoint slightly exceeds usable 96 GB GDDR7 (`~90–95 GiB`), automatically place lookup-only `embed`, on-demand `Vision` towers, `engram_wkv`, and cold MoE overflow slices in pinned host RAM (`cudaHostAllocMapped`) with double-buffered PCIe Gen5 DMA prefetch, keeping `> 90%` of active weight bytes on 1.8 TB/s GDDR7.
