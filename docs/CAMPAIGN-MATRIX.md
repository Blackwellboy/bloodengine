# BloodEngine Exhaustive Architecture, Quantization & Acceleration Campaign Matrix

This document defines the multi-subsystem execution matrix across all three BloodEngine silicon targets:
1. **Apple Silicon Metal (`pkg/metal` + `native/metal`)** — Metal 3 (`simdgroup_half8x8 -> float8x8`, `<= 16 KiB` TG SRAM) + Apple M5 Metal 4.0 NAX (`INT8 x INT8 -> INT32` & `BF16` cooperative `matmul2d`), default `Q8_0` (`INT8`) KV cache, `pread` + `F_NOCACHE` zero-page-cache arenas & O(1) oldest-cache SSD evictor.
2. **NVIDIA DGX Spark (`pkg/cuda_spark` + `native/cuda/spark`)** — GB10 (`sm_121a`/`sm_121f`), 128 GiB LPDDR5X UMA, default `FP8 E4M3` KV cache (`TQ4` compact long-context & lossless `BF16`), persistent `O_DIRECT` + `io_uring` loader & O(1) oldest-cache SSD evictor, ConnectX-7 RoCEv2 TP=2/4.
3. **NVIDIA Blackwell Datacenter & Workstation (`pkg/cuda_blackwell` + `native/cuda/blackwell`)** — B300/GB300 (`sm_103a`, `tcgen05`/TMEM, HBM3e + Grace LPDDR5X NVLink-C2C), B200 (`sm_100a`), and RTX PRO 6000 Blackwell (`sm_120a`, discrete 96 GB GDDR7).

---

## 1. Why Blood Beats Rust & Python on Inference Control Planes

| Hot-Path Subsystem | Rust / C++ Typical Pattern | Blood `v0.0.28` Structural Advantage | Live `blood bench (-O3)` Latency |
|---|---|---|---|
| **Prefix Cache Lookup** (`PrefixCachePool`) | `Arc<RwLock<HashMap>>` or AoS linear scan touching heap token `Vec` headers | `@derive(std.SoA)` `PrefixMeta.SoA` (packed 64 B) + 256-bucket multi-token O(1) chain + `free_head` reclamation + `std.simd.i32x8` prefix scan + `std.simd.f32x8` poison guard under `@budget(0, 0)` | **`14.70 ns/iter`** lookup / **`104.9 ns/iter`** poison guard (`0` allocs) |
| **Compiled JSON Schema FSM** (`CompiledJsonSchema`) | Heap-allocated AST/NFA backtracking per token | Arena-compiled flat schema rules (`properties`, `required_mask`, `additionalProperties`, live byte-prefix `enum` narrowing, strict RFC-8259 numbers, `ScopedFsmCheckpoint`) under `@budget(0, 0)` | **`79.07 ns/op`** (`0` allocs, `0` copies) |
| **Doob `h`-Transform Choice Prior** (`ChoicePrior`) | Hash map / heap tree walk per step | Permutation-invariant radix trie + two-pass `f64` SIMD log-softmax + `O(V log K)` exact min-heap top-`K` under `@budget(0, 0)` | **`29.66 ns/op`** (`0` allocs, `0` copies) |
| **3-Tier SSD MoE Router** (`SsdExpertManager`) | Per-layer `HashMap<(u32, u32), Slot>` or AoS slot table + LRU mutex | `@derive(std.SoA)` `ExpertSlot.SoA` + direct O(1) `layer * 512 + expert` flat table + pinned-slot `gpu_slot_budget` guard + columnar GDSF eviction | **`13.41 ns/iter`** for top-8 over 256E (`~1.68 ns/expert`) |
| **SSD Oldest-Cache Evictor** (`SsdOldestCachePool`) | Filesystem `readdir()` + `stat()` sort + `unlink()`/`open(O_CREAT)` | 256-bucket intrusive hash + intrusive `head`/`tail` flat `u32` ring + O(1) parent-prefix promotion + in-place NVMe `pwrite` slab recycling | **`4.49 ns/iter`** (`0` allocs, `0` copies) |
| **1M-Token Copy Drafter** (`SkeletonSam`) | O(N) backward token scan or pointer-heavy Suffix Automaton nodes | 4096-bucket `@overflow(wrap)` 3-gram intrusive ring hash (`anchor_heads` + `prev_occ`) + bounded collision probe + caller-reused `propose_copy_into` | **`12.72 ns/iter`** over 16K history (`0` allocs) |
| **Async NVMe Engram DMA** (`EngramPrefetchTicket`) | Runtime `Drop` / ref-counted futures (can leak or stall on SpecDec rollback) | Compile-time `linear struct EngramPrefetchTicket` + `@overflow(wrap)` SplitMix64 N-gram row hash (`engram_ngram_row`) | **`1.33 ns/iter`** (`0` allocs, compile-time linear safety) |

---

## 1B. Live Silicon Cold-Prefill, Megakernel & SASS Hygiene Scorecard

- **Apple Silicon M5 Max (`applegpu_g17s`, Metal 4.0 INT8 NAX + 6-Dispatch Grouped MoE + NAX FlashAttn D=128/256 + NAX Chunk-16 WY GDN + 4-SG FastDecode):**
  - `Qwen4-35B-A3B` (`JANG_6M`, `--ple-vram`): `M=2048` Cold Prefill **`2,499.64 tok/s`** (`753.3 ms` GPU = `2,719 pp/s`), `M=512` **`2,171.58 tok/s`** (**`25.1×`** speedup over `86.64 tok/s` baseline; `gdn_ssm_ms` `454.2 -> 10.5 ms` [`43.2×`], `moe_mlp_ms` `3,304.9 -> 96.3 ms` [`34.3×`], `attn_kv_ms` decode `211.5 -> 26.2 ms` [`8.1×`], dispatches `124,014 -> 1,424` [`87×`]), AR decode **`41.54–44.82 tok/s`**.
  - `Nanbeige4.3-33B` (`JANG_4D`, 33B dense): `M=512` Cold Prefill **`860.13 tok/s`** (**`15.0×`** over `57.44 tok/s` baseline), `M=2048` **`807.44 tok/s`** (`attn_kv_ms` `5,190.5 -> 345.0 ms` [`15.0×`]), AR decode **`21.35–23.17 tok/s`** (`16/16` bit-exact NAX == NO_NAX parity on coherent English).
- **NVIDIA DGX Spark (`GB10`, `sm_121a`, Row-Scaled FP8 `cuBLASLt` + Blackwell TC FlashAttention + Split-KV Decode + Fused `o_proj+Res+RMSNorm` + Ozaki-2Pass ViT + Dual-Rail ConnectX-7 RoCEv2):**
  - **SASS Audit (`scripts/audit_blackwell_sass.py`, WITHOUT `--use_fast_math`):** **`301 / 301` kernels PASS** (`libbloodengine_cuda_spark.so` `227` + `be_audio_cli` `7` + `be_diffusion_cli` `24` + `spark_hybrids_verify` `43`) at **`0` warnings, `0` spills, `0` stack frame, `0` `odd_ur_ldgsts`, `0` `local_mem_ops`**.
  - `Muse-Glimmer-1.5-30B` (`JANGH2` 2-bit, 1× GB10): `M=2048` Cold Prefill **`1,516.4 tok/s` cold / `1,540.0 tok/s` warmed** (`SPEC_PARITY parity=PASS diff=-1`, `17.47 tok/s` `1.22×`).
  - `Muse-Glimmer-1.5-30B` (`JANG_4M` 4-bit, 1× GB10): `M=2048` Cold Prefill **`1,476.6 tok/s` cold / `1,491.9 tok/s` warmed** (`2.62×` over `570 tok/s` baseline, `SPEC_PARITY parity=PASS diff=-1`); **2× GB10 RoCEv2 `TP=2`**: **`1,551.2 tok/s`** (`16/16` bit-exact `rank0 == rank1`).
  - Dual-Rail ConnectX-7 RoCEv2 `TP=2`: `active_mtu=4096`, `inline=512 B`, `pkt_seq_err=0`, `max_ulp_err=0`, `4 KB` AR **`12.79 us`**, `14 KB` `FusedAR+Res+RMSNorm+MXFP8` **`21.50 us`**, `16 MB` bus **`30.08 GB/s`**.
  - Frontier Hybrids (`spark_hybrids_verify`, all 4 suites `FINAL_STATUS=PASS`): Real `Ling-3.3` KDA Ozaki 3-Pass (`0-ULP M=1==M=8`, `21.39 us` decode `392.2 GB/s`, `5,564 pp/s` KDA-only), `DSpark` Markov+Platt (`340.2 us`), Real `Hy4.1` Super-iHC (`9.03 us`, `0-ULP`) & `31.7 GB` NVMe Engram (`19.3 us`), `NVFP4 m16n8k64` TC (`63.4 TFLOPS`, `cos=1.0`), `JANGT-1.0b H128` (`5.8 us`, `cos=1.0`), and `27L Native ViT + 2×2 Merger + 3D M-RoPE` (`27.30 ms`, `41.5 TFLOPS`, Ozaki-2Pass `ViT TC-FlashAttn h72` `cos=0.99999863`).
- **Pure Blood Workspace (`v0.0.28`):** `blood check --all-errors` PASS, `blood lint` **`0` findings**, `blood test --all-reaching` **`124/124` PASS**, `blood selftest` **`22/22` PASS** on live Apple M5 Max, and `be_family_matrix_test` (`-Wall -Wextra -Werror`) **100% PASS** (`29/29` GGUF INT8-NAX lattice + Mamba-2 Granite-4/Falcon-H1/NormBeforeGate).

---

## 2. Exhaustive Quantization & Dynamic Per-Tensor Codec Matrix

Weight formats are resolved **strictly per tensor** from actual tensor headers and shapes (never assuming uniform bits/codecs across a layer or model):

- **Complete GGUF v3 Matrix (All 31 Weight Codecs + Dynamic 2.0 Per-Tensor Mixes):**
  - Dense & Scalar: `F32 (0)`, `F16 (1)`, `BF16 (30)`.
  - Legacy Block-32: `Q4_0 (2)`, `Q4_1 (3)`, `Q5_0 (6)`, `Q5_1 (7)`, `Q8_0 (8)`, `Q8_1 (9)`.
  - K-Quants (Super-block 256): `Q2_K (10)`, `Q3_K (11)`, `Q4_K (12)`, `Q5_K (13)`, `Q6_K (14)`, `Q8_K (15)`.
  - Importance Lattice I-Quants (33 KiB GPU-resident `BeIqGrids` — zero BF16 expansion!): `IQ2_XXS (16)`, `IQ2_XS (17)`, `IQ3_XXS (18)`, `IQ1_S (19)`, `IQ4_NL (20)`, `IQ3_S (21)`, `IQ2_S (22)`, `IQ4_XS (23)`, `IQ1_M (29)`.
  - Ternary, Binary & Microscale GGUF: `TQ1_0 (34)`, `TQ2_0 (35)`, `MXFP4 (39)`, `NVFP4 (40)`, `Q1_0 (41)`, `Q2_0 (42)`, `PQ2_0 (142)`, `PTQ1_0 (143)`.
  - Dynamic Per-Tensor Recipes: `UD-IQ1_M`, `IQ1_MX`, `UD-IQ2_M`, `UD-Q4_K_M`, mixed 3D MoE `ffn_{gate,up,down}_exps.weight`.
- **ExLlamaV3 `EXL3` (Per-Projection Dynamic Mixed-BPW `1.0..8.0 bpw`):**
  - `3INST`, `MCG`, and `MUL1` tail-biting 256-state trellis rings across all integer (`1..8 bpw`) and half-integer (`1.5, 2.5, 3.5 bpw`) bitrates + Sylvester `FWHT-128` + 1D row-trellis embeddings/PLE.
- **`JANG` / `JANGH` / `JANGT` / `JANGHT` / `JANGTQ` (`MXTQ`) Family:**
  - `JANG` / MLX Affine (`2, 3, 4, 5, 6, 8`-bit, groups `32, 64, 128`).
  - `JANGH` v2 (`.tq2_packed` + `.tq2_scales`, `OddCubicV2` `2, 3, 4, 6, 8`-bit + `FWHT-32` / `none`, 2D & 3D MoE).
  - `JANGT` v1 (`.jt_packed` + `.jt_scale` + `.jt_su` + `.jt_ocol` + `.jt_wout` [+ `.jt_cs`], `1.0, 1.5, 2.0, 2.5, 3.0`-bit 12-bit state trellis + original-basis `F16` outlier columns + `FWHT-128`, 2D & 3D MoE).
  - `JANGHT` (`1.4 / 1.5 / 2.3 / 2.4 / 3.0`) per-tensor hybrid (`JANGT` + `JANGH` + `MXFP8` + `Affine` + `Dense`).
  - `Prism Bonsai` (`FWHT-512` / `FWHT-1024` + `.signs` 1.75b / 2b ternary).
- **Block-Scaled Float & Multi-Group `Compressed-Tensors` / `TorchAO` / `bitsandbytes` / `GPTQ` / `AWQ`:**
  - `NVFP4` (`ModelOpt` direct `.weight_scale_2`, `Compressed-Tensors` reciprocal `.weight_global_scale`, MLX `/2688` microscale).
  - `OCP MXFP4` & `OCP / MLX MXFP8` (`UE8M0` block-32).
  - `FP8 E4M3` (`[128, 128]` block, per-channel, per-tensor, `TorchAO ._weight_qdata`).
  - `Compressed-Tensors` multi-group `config_groups` + `ignore` lists (`W8A16`, `W4A16`, `FP8`, `NVFP4`, `BF16` mixed).
  - `bitsandbytes NF4 / FP4` (single & nested double-quant), `GPTQ-Int4`, `AWQ-Int4`, `Lossless BF12`.

---

## 3. Hybrid SSM, Sparse/Windowed Attention, Hyper-Connections & Loop Architectures

| Architecture Family | Model Types | Token Mixers | Residual / Stream Topology | FFN / MoE & Conditional Memory |
|---|---|---|---|---|
| **Qwen4 Hybrid** | `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4_vl` | `GDN` (`30L` linear DeltaNet) + `QSA` (`10L` Quantized Sparse Attention, `indexer_budget=2048` + sigmoid gate) | 4-stream bottleneck `mHC` (`hc_count=4, hc_lowrank=256/320`, `hc_norm` + `down`/`up`/`inject` + final `hyper_connection_mixer`) | `256E` top-8 softmax MoE + sigmoid `shared_expert_gate` + N-gram `PLE` |
| **Ling-3.0 / 3.3 Hybrid** | `bailing_hybrid`, `bailing_moe_v3_vl`, `kimi_linear` | `KDA` (per-channel vector-decay DeltaNet, `kda_lower_bound=-5`) + `CSA` / Absorbed Gated `MLA` | Pre-norm residual | Group-limited (`n_group=8, topk_group=4`) sigmoid + `expert_bias` MoE (`128E`/`512E` top-8, `scale=2.5`) + shared expert |
| **DeepSeek-V4.1** | `deepseek_v2`, `deepseek_v3`, `deepseek_v4_1` | Single-latent `K=V` `MLA` + `CSA2` compressor + `DSA` top-512 indexer + `attn_sink` | 4-stream 20-iter Sinkhorn-Knopp doubly-stochastic `mHC` | `384E` top-6 `sqrt(softplus)` clamped-SwiGLU MoE + `Engram` (`L1, L14`) |
| **Hy4 / Hy4.1-Flash** | `hy_v4_flash`, `hy4` | 12 `DSA` (`index_topk=2048`) + 30 `SWA-512` Gated Sandwich Absorbed `MLA` | 4-stream `Super-iHC` identity hyper-connections | `512E` top-16 `LatentMoE` (`3072 -> 1536 -> 3072`) + `120.85 GiB` `Engram` (`L1, L11, L21, L31`) |
| **Looped GQA & LoopSparse** | `nanbeige` (`num_loops=2`), `glm5_4` | Looped 2-pass GQA (`44` virtual KV slots, per-loop `model.norm`) / `GLM-5.4` `LoopSparse` + Dual-Bank `SWA-128` + `DSA IndexShare` | Weight-tied depth recurrence / `loop_region_gate` | Dense SwiGLU / `256E` top-8 sigmoid MoE |
| **ZAYA1 & LFM2.5** | `zaya`, `lfm2`, `lfm2_moe` | `CCA` (2-stage `time0/time1` QK conv + delayed-V + unit-scale L2 QK-norm) / `ShortConv` + GQA | F32 affine scaled residual (`s_res * h + b_res + s_blk * y`) | Stateful 2-layer `GELU_erf` `(E+1)` MOD router / `32E` top-4 sigmoid+bias MoE |
| **Gemma-3 / Gemma-4** | `gemma3`, `gemma4` | `5:1` `SWA` + Global `K=V` V-RMSNorm unit-scale attention + KV-sharing | `layer_scalar` + `+1` RMSNorm | Parallel Dense + GEGLU MoE (`26B-A4B`) / Pre+Post `PLE` (`E4B`) + `30.0` softcap |

---

## 4. Engram Dual-Mode Residency & Extreme Cold Prefill Acceleration

1. **Engram & PLE Dual-Mode Conditional Memory (`--engram-dir <dir>` + `--engram-ssd` [default] vs `--engram-vram`, and `PLE_SSD` [default] vs `--ple-vram`):**
   - **On-Demand NVMe Streaming (`SsdDirectAsync`, default):** Opens `118–121 GiB` sharded Engram tables and `11.92 GiB` 128-shard `Qwen4` `PLE` N-gram tables with `O_DIRECT` (4K-aligned sorted page-deduplicating `pread` on Linux) or `F_NOCACHE` + `F_RDAHEAD=0` (macOS) with **`0.00 MiB` OS page-cache bloat** and `0` GiB resident VRAM overhead.
   - **Resident Pinning (`--engram-vram` / `--ple-vram`):** Pins Engram or PLE tables directly in GPU VRAM / Unified Memory (`5.97 us` single-kernel decode gather = **`536.2×` faster** than NVMe SSD gather and **`5,267×` faster** on 128-token prefill, with **`0` bit diffs**).
2. **Extreme Cold Prefill Accelerators (`matched_tokens == 0`):**
   - Parallel chunked Wyatt/Delta scan (`WY-32` on Metal, zero-spill reverse-substitution `WY-16` on CUDA, `< 5.4e-7` error vs FP64 and `0-diff` greedy token parity with sequential `GDN`) for `GDN` / `KDA` / `Mamba-2` cold prefill.
   - Native quantized Tensor Core (`OMMA.SF` / `QMMA.SF` / `tcgen05` / `INT8` MMA) & Apple M5 Metal 4 NAX `INT8 x INT8 -> INT32` prefill without full-matrix BF16 weight expansion.
   - Top-`B` block-sparse `QSA`/`DSA` indexer prefill (`O(S * B)` for `S > 2048`) and `8 MiB`-gap coalesced sequential NVMe cold sweeps (`PrefillSsdAhead`).

---

## 5. Six-Lane SpecDec + Omnimodal (Diffusion Image/Edit, 3D Video, Audio ASR, Vision)

- **Speculative Decoding Lanes (`0-ULP` greedy parity & distribution-preserving coupled sampling):**
  - `DFlash2` (dynamic conv + bigram selector + lattice tree + `DynamicDraftHead`), `DFly` / `DFly2.1` (zero-KV sparse MLA + `fuse012` + `logit_correction`), `DSpark` (3-layer absorbed MLA + JANGT-1b MoE + Markov/confidence walk), `Native MTP` (`Qwen4` 4-stream `mHC` MTP, `Ling-3.0` `eh_proj` MTP, `DS-V4.1` multi-stage MTP + `MtpProxy2Head` + `PlanarHead`), `LiLiCorr`, `EAGLE-3`, and O(1) ring-hash `SkeletonSam` (`-0.65` neural confidence guard, `M > 1` batch target verification with recurrent `GDN`/`PLE` state rollback, live-verified **`1.82×` decode speedup (`22.69 -> 41.41 tok/s`, 32/32 `0-diff`)** on 33B `JANG_4D`).
- **Omnimodal Native Runners (CUDA & Metal, `0` warnings / `0` spills / `0` stack frame across `sm_100a;103a;120a;121a`):**
  - **Image Generation & Reference Editing:** `FLUX.2-Klein-4B` (`MFLUX-Q8`, `FP8 E4M3`, `TorchAO INT8`, `MFLUX-Q4`, 4D RoPE `txt2img` & `T=10` `edit`).
  - **3D Video Generation:** `Wan 2.1 T2V 1.3B` (`Native BF16`, `FP8 E4M3`, `INT8 W8A16`, `MFLUX-Q4`, 24L `UMT5-XXL` + 30L `WanDiT` + 3D Causal `WanVAE3D`).
  - **Speech / Audio ASR:** `Parakeet-TDT 0.6B v3` (16 kHz Slaney 128-bin log-mel STFT + 8× depthwise-separable Conv2D subsampling + 24L `FastConformer` RelPosMHA with 8-frame register-tiled `float4` linear + NEON-vectorized 2L LSTM Token-and-Duration Transducer greedy decoder — **`65.9×` RTFx** on Metal and **`39.0×` RTFx** on CUDA with **40/40 bit-exact token parity**).
  - **Vision-Language Prefill:** `Qwen3.5/4-VL` 2D-RoPE ViT + 2×2 Spatial Merger & `1214` / `SigLIP` ViT towers with VL media-hash prefix cache isolation.
