# BloodEngine Implementation Roadmap

## Milestone M0 — Workspace Foundation & Live FFI Proof (Current)

- [x] Blood `v0.0.28` multi-package workspace (`core`, `formats`, `runtime`, `serve`, `metal`, `cuda_spark`, `cuda_blackwell`, `cli`).
- [x] Unified clean-room C11 backend ABI (`native/include/bloodengine_abi.h`).
- [x] Hardware-first roofline pricing across Apple M1–M5 Ultra, DGX Spark GB10, DGX Station GB300, NVIDIA B300/B200, and RTX PRO 6000 Blackwell.
- [x] Binary safetensors parser (with 4-byte alignment audit), GGUF v2/v3 header parser, and tensor-driven per-module quantization detector.
- [x] Native per-layer state contracts, odd-boundary prefix cache pool, Rule-0 adaptive SpecDec controller, continuous batching scheduler, `O(N)` `SpecialTokenTrie`, and OpenAI/Anthropic SSE protocol layer.
- [x] **Engine 1 (Metal):** Live Objective-C + MSL FFI backend probing Apple Silicon GPU + exact Metal 4 NAX detection, optional runtime-loaded upstream `mlx-c` bridge, zero-copy `pread` + `F_NOCACHE` Metal arena verification, and 14 live GPU kernels verified vs CPU FP64 at unaligned shapes (`rmsnorm`, `gemv`, `swiglu`, `rope`, default `Q8_0` INT8 KV + GQA SDPA, `Affine 4/6b`, `JANGH H32`, `JANGT H128`, `MXFP4`, `NVFP4`, `GGUF Q4_0`, `EXL3 MUL1`, and Softmax/Sigmoid+Bias MoE routers).
- [x] **Engine 2 (CUDA Spark):** Runtime-loaded `libcuda.so.1` GB10 probe, `rtcsync` latch check, `1×/2×/4×` RoCEv2 topology & collective ABI, `io_uring` `O_DIRECT` batch reader (`spark_io_uring.c`), shared `be_quant_math.cuh`, default `FP8 E4M3` KV + SDPA & quant kernels (`sm_121a`).
- [x] **Engine 3 (CUDA Blackwell):** Per-GPU heterogeneous enumeration (`probe_all_devices()` separating `sm_103a` B300/GB300 `tcgen05` HBM3e from discrete `sm_120a` RTX PRO 6000 GDDR7), `TP=4` H128-safe / EP4 sharding planner, cold-first HostMapped / NVLink-C2C placement planner, Split-K FP8 SDPA (`SPLIT_K=16`), and multi-arch `sm_100a;sm_103a;sm_120a` CUDA build.
- [x] **KV Policy, Strata SSD Offload & Extreme SpecDec:** Automatic backend-optimal KV defaults (Mac `Q8_0` INT8 / CUDA `FP8 E4M3` + faster/lossless overrides), W-TinyLFU + GDSF 3-tier SSD MoE offload + MFlashKV 4K-delta hashing, load-time zero-ramp `CostPrior`, dual-drafter hysteresis, `SkeletonSam` copy matcher, `SpecTree` ancestor masks, and `PlanarExactRescore` / `Proxy2BitTop64Rescore` head policies.

## Milestone M1 — Tensor Arenas, Weight Loaders & End-to-End Dense Decoder

- [ ] Parallel `pread` + `F_NOCACHE` Metal arena loader (`pkg/metal`) with `MTLResidencySet`.
- [ ] `O_DIRECT` + `io_uring` aligned weight loader (`pkg/cuda_spark`) with `0.0 MiB` page-cache delta.
- [ ] Cold-first VRAM + `cudaHostAllocMapped` / NVLink-C2C weight loader (`pkg/cuda_blackwell`).
- [ ] Full BPE tokenizer (`tokenizer.json` + SentencePiece) paired with `SpecialTokenTrie`.
- [ ] End-to-end `DecoderGqa` (`Llama`/`Qwen3`) BF16 + Affine-4/8 greedy & sampled generation parity across all 3 engines.

## Milestone M2 — Quantized Kernel Suite & Frontier MoE / Hybrid Architectures

- [ ] **Metal:** Metal 3 `simdgroup_matrix` + Metal 4 NAX/MPP prefill (`BF16`, `int8 x int8`, `uint8 x uint2b`), grouped MoE, `JANG`/`JANGH`/`JANGHT`/`JANGTQ`/`MXFP4`/`MXFP8`/`NVFP4`/`GGUF`, FlashAttention + MLA/QSA + GDN/KDA/Mamba-2 kernels.
- [ ] **CUDA Spark (`sm_121a/f`):** Zero-spill `L1::no_allocate` GEMV + `BF12`, `BM=16, BN=64` TC verify tiles, 3-stage `cp.async` `OMMA.SF`/`QMMA.SF`/`IMMA`/`HMMA`, Direct-FP8 & `TQ2`/`TQ4` FlashMMA, single-pre-snapshot GDN, `io_uring` Engram & Strata SSD MoE.
- [ ] **CUDA Blackwell (`sm_103a`/`sm_100a`/`sm_120a`):** `tcgen05` TMEM NVFP4/MXFP8 kernels for DGX Station GB300 & B300, 188-SM Split-K attention & narrow-N GEMV tuning for RTX PRO 6000, uneven H128 `TP=4` and `EP=4` MoE kernels.

## Milestone M3 — Multi-GPU Collectives & 1M Context

- [ ] **Metal:** Thunderbolt 5 RDMA / JACCL `TP=2/4` collectives and `MFlashKV` 4K-block delta SSD prefix cache.
- [ ] **CUDA Spark:** Auto-paired ConnectX-7 RoCEv2 `TP=2` / switchless 2-hop `TP=4` + `DCP=4` + CUDA Graph capture over RoCEv2 segments.
- [ ] **CUDA Blackwell:** Single-process NVLink 5.0 P2P IPC (B300), coherent NVLink-C2C HBM3e+LPDDR5X tiering (DGX Station GB300), and PCIe Gen5 P2P IPC + NCCL bulk (RTX PRO 6000) with deterministic fixed-order reduction.
- [ ] Full 1,048,576-token paged FP4/FP8/Q8 KV pools with verified NIAH retrieval and odd-boundary 0-ULP prefix cache replay.

## Milestone M4 — Full Rule-0 Adaptive SpecDec & Continuous Batching

- [ ] All 6 SpecDec lanes (`DFlash2`, `DFly2`, `DSpark`, `LiLiCorr`, `Native MTP`, `Eagle-3`) + `SkeletonSam` with 0-ULP greedy & sampled parity.
- [ ] Load-time zero-ramp CUDA Graph / Metal PSO prewarm + `CostPrior` seeding (`arFallback = 0`).
- [ ] Lossless screened target LM head (`Affine 6/8`, `Dense8`) and 2-bit Lloyd-Max exact-rescore proxy draft head.
- [ ] Ragged-KV single-launch continuous batching (`B = 1..64`) + distributed GPU radix `top_k`/`top_p`/`min_p` sampling.

## Milestone M5 — Native HTTP/SSE Server & Multimodal Towers

- [ ] Built-in Blood HTTP/1.1 & HTTP/2 server (`blood pkg add http` + `grammar`) implementing all 4 API doors (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages`), constant-time API key auth, smooth 4 ms SSE pacing, and Prometheus `/metrics`.
- [ ] Native Vision/Audio towers (1214 ViT, MoonViT-V2, Qwen-VL, SigLIP, 3D M-RoPE VL) with VL prefix-cache media skip.
