# BloodEngine Extreme Traits & Non-Negotiable Capabilities Contract

Every backend (`pkg/metal`, `pkg/cuda_spark`, `pkg/cuda_blackwell`) and runtime layer (`pkg/core`, `pkg/formats`, `pkg/runtime`, `pkg/serve`) is designed from day one to support **frontier speed, memory density, multimodality, and serving throughput** without compromises or artificial caps.

---

## 1. Extreme SSD Prefix Caching & Terminal-Wait Reuse

- **Per-Tool-Call Terminal-Wait SSD Write:** Never stall token streaming for cache persistence. During agentic tool-call pauses (`terminal-wait`), flush clean `N-1` native KV + recurrent (`GDN`/`KDA`/`Mamba-2`) + speculative proposer-companion snapshots to SSD in the background (`0.08–0.15 ms` terminal wait, `0.0 MiB` OS page-cache bloat via `O_DIRECT` + `io_uring` on Linux and `pread`/`pwrite` + `F_NOCACHE` + `F_RDAHEAD=0` on macOS).
- **O(1) Oldest-Cache SSD Eviction & In-Place Slab Recycling (`SsdOldestCachePool` + `be_ssd_cache.h`):** Enforce bounded NVMe budgets across both macOS and CUDA with an O(1) intrusive doubly-linked LRU (`head = newest`, `tail = oldest`), **85% low-watermark batch eviction** to prevent write-burst thrashing, **prefix-parent age protection** (child hits promote shared parent prefixes in O(1) so cold leaf turns evict first), and **in-place 4K-aligned slab slot reuse** (`pwrite` overwrite at offset 0 instead of `unlink()` + `open(O_CREAT)`, avoiding APFS/ext4 journal storms and minimizing SSD write amplification).
- **MFlashKV 4K-Block Delta Chains:** Content-address 4096-byte KV/state blocks (`fnv1a_64`) so multi-turn agent prefix extensions write and restore ONLY newly appended delta blocks, with atomic writes, checksum validation, and non-finite KV quarantine on numerical faults.
- **Ref-Counted Agentic Cache 2.0 & Thinking-Strip Immunity:** Support copy-on-write (`COW`) in-flight slot sharing, `KvCheckpoint::cut` / `capture_tip`, and exact shared-prefix reuse even when `<think>...</think>` blocks are stripped between agent turns.
- **Sub-2 ms Exact Prompt Replay & Odd-Boundary Partial Hits:** Store lightweight replay tips (`final_norm_h` + drafter state) for `< 0.5–2 ms` exact replay TTFT at 32K+, and guarantee 0-ULP bit-exact partial hits at arbitrary unaligned/odd token counts (`137`, `317`, `1025`, `4097` tokens — never pad logical offsets to page/block multiples!).
- **Per-Agent `keepCacheInRAM` & VL Media Skip:** Pin hot agent sessions in L1 GPU/RAM (`keepCacheInRAM`) when configured, key multimodal entries by `(model_id, cache_salt_hash, media_content_hash, image_grid)`, and skip the entire Vision/Audio encoder on prefix-cache hit (`> 25,000×` media TTFT reduction).

---

## 2. Extreme Continuous Batching (`B = 1..64+`) & Serving Parity

- **True Single-Launch Batched Decode + `ContinuousBatch` CUDA Graphs:** Replace per-slot launch loops with single-launch `const __grid_constant__` ragged-KV batched SDPA, batched QKV/RoPE/scatter, and batched recurrent SSM (`GDN`/`KDA`/`Mamba-2`) with mid-stream solo-to-batch handoff and 0-ULP parity vs solo decode.
- **Batched Speculative Decoding (`B = 1..32`):** Single-pass graphed batched `DSpark`/`DFly2`/`DFlash2` + batched `Y-Tree` + multi-slot knapsack confidence planner.
- **Zero-Overhead Distributed GPU Sampling:** Exact distributed GPU 4-pass 256-bin IEEE-754 radix `top_k -> top_p -> min_p` across `TP=1/2/4/8` with rank-invariant tie-breaking, HF `repetition_penalty`, and OpenAI `presence`/`frequency` penalties at `0%` decode slowdown.
- **4-Door API Parity & Speculative-Safe Structured Output:** `/v1/chat/completions`, stateful `/v1/responses` (`previous_response_id` + `GET`/`DELETE`), `/v1/completions` (`echo` + `logprobs`), and `/v1/messages` (Anthropic + `stop_sequence` + `cache_control`), backed by `O(N)` `SpecialTokenTrie`, `4 ms` smooth SSE pacer, and compiled JSON Schema FSM (256-slot FNV-1a Bitmask LRU, automatic post-`</think>` activation, and speculative-safe rollback so SpecDec runs full speed during both reasoning and JSON emission).

---

## 3. Extreme Speculative Decoding (All 6 Lanes + Dual-Drafter + Tree + SAM)

- **Strict Auto-Detect Priority & Rule-0 Uncapped Adaptive Depth:**
  `DFlash2 > DFly2 > DSpark > LiLiCorr > Native MTP > Eagle-3 > SkeletonSam`
  Bundle hints ONLY seed starting depth and NEVER cap the ladder; only explicit diagnostic pins fix depth.
- **Load-Time Zero-Ramp Prewarm (`arFallback = 0`):** Prewarm AR + drafter + every lane verify rung across greedy and `T > 0` sampled paths with `0 B` persistent KV, seeding `CostPrior` so Request #1 runs at full steady-state speed.
- **Lane-Specific Extreme Mechanisms:**
  - **`DFlash2`:** `DFlash2FastPrefillModel`, exact 0-ULP Top-2 Tree Fork CTAs (`T=0` & `T=1.0`), GPU-only `propose()`, `DynamicDraftHead` (`base + 8K` FIFO ring), load-time Q8 drafter trunk, and dual-drafter `[2.9, 3.3]` hysteresis paired with `Native MTP`.
  - **`DFly2` / `DFly2.1`:** Monolithic 1-shot full-DFly2 CUDA Graph, inline zero-KV DP4A, Cauchy-Schwarz pruned `lc_out`, cumulative survival stopping, and zero-sync `rollback_verify`.
  - **`DSpark`:** Iterative multi-block Platt-calibrated renewal, zero-duplicate `Y-Tree` inside CUDA Graphs, single-pass INT8 TC 2-bit shortlist head, and exact quantized Cauchy-Schwarz `HFD-1214 Lite`.
  - **`Native MTP` / `LiLiCorr` / `Eagle-3`:** Universal 2-bit Lloyd-Max + top-64 exact SMEM rescore draft proxy head (`MtpProxy2Head`, `V >= 65K`), lossless `PlanarHead` target screen (`4+2` Affine-6 / `4+4` Affine-8 / `Dense8` — never lossy `Dense4`), and calibrated lossless drafter penalty alignment on AR drafters (never blind full-strength penalties on shallow parallel `[MASK]` drafters).
  - **`SkeletonSam` + Baker-Renaming Copy Matcher:** Flat `O(1)` 1M-token suffix automaton (`COPY <= 32` 8-gram verbatim tail) protected by `-0.65` neural-confidence guard.

---

## 4. Extreme SSD Expert Offloading, Lookahead & Engram / PLE Streaming

- **3-Tier Strata Placement (`GPU Hot Set <- Host RAM <- NVMe O_DIRECT / F_NOCACHE`):** 100% bit-exact with resident weights and `0.0 MiB` OS page-cache delta.
- **Zero-Host-Sync Device Resolution (`gpu_resolve`, `SLOT_DOORBELL_MAX = 128`):** Keep `[E]` device pointer tables (`IndivDeviceBank`) on GPU so hot/RAM-covered routed experts execute with `0` host decode syncs.
- **W-TinyLFU + GDSF Eviction:** Frequency-decayed + cost/size-weighted priority protects hot experts across cyclic MoE layer sweeps (plain LRU thrashes to 0% hit rate).
- **Extreme Lookahead & Sequential Cold Sweeps:**
  - `LookaheadRouter` / `LatentLookaheadRouter` speculatively predicts and prefetches layer `L+1` experts while layer `L` computes.
  - Switch automatically to contiguous `8 MiB`-gap full-layer sequential sweeps whenever `>= 75%` of a layer's experts are cold on SSD.
  - Double-buffered `PrefillSsdAhead` + verify staging overlap (`routes > top_k && routes <= 128`) without double-staging individual prefill banks under tight RAM.
  - Demand-yielded low-QD (`max_qd = 2`) background tier fill with 2-priority demand preemption over `512 KiB`-coalesced `16 MiB`-span pinned `io_uring` `O_DIRECT` rings.
  - SSD-offload-aware SpecDec verify slope (`0.82 + 0.18 * U(R) / U(1)`) amortizing NVMe reads across speculative tokens.
- **Engram / PLE Conditional Memory:** Multi-ring `io_uring` `O_DIRECT` (`MAX_RINGS=8`, `IORING_REGISTER_BUFFERS`, `COOP_TASKRUN`, `15 s` poll+cancel) with host-mirrored token history for early-L1 + L14 overlap behind L0/L13 MoE, plus automatic Host-RAM / Grace-LPDDR5X pinning (`--engram-ram`) on `>= 256 GiB` workstations and DGX Station GB300.

---

## 5. Full Omnimodal, Vision, Audio, Speech, Image & Video Generation Scope

BloodEngine shares one core engine, memory planner, and kernel layer across ALL modalities:

| Modality | Target Families & Components | Hard Invariants |
|---|---|---|
| **Vision & Timed Video Input (VL)** | 1214 32L ViT (2D axial RoPE) + 3×3 aligner, MoonViT-V2, Qwen2/2.5/3-VL, Gemma-3/4 SigLIP, Pixtral/Mistral3, LFM2/3-VL, RADIO, InternVL, MiniCPM-V resampler, Hy4/Hy4.1 3D M-RoPE video, GLM-4V/OCR, FastViT/LLaVA | `0.00%` text-only slowdown; VL prefix-cache media skip; `image_grid` + patch hash isolation; `--no-vision` graceful downgrade |
| **Omnimodal Audio & Speech (ASR/TTS/Live)** | FastConformer (`LFM3-Audio` / `Parakeet-CTC/TDT`), Whisper, Moonshine, Canary, `Kokoro-82M`, Orpheus, Qwen-Omni, Gemma-4 Audio, Voxtral, MiniCPM-o Audio, MiMo Audio | 100% GPU-resident execution; bidirectional/symmetric-windowed FlashMMA; `--no-audio` graceful downgrade |
| **Image Generation & Editing** | `FLUX.1` (Kontext/Fill + Diffusers/Kohya LoRA), **`FLUX.2-Klein-4B`** (`txt2img` + 4D RoPE `T=10` reference `edit` live across `MFLUX-Q4`, `MFLUX-Q8`, `FP8 E4M3`, `TorchAO INT8`), `Z-Image`, `Bria FIBO`, `Krea 2` | Shared Metal 3 (`simdgroup_half8x8`) / Metal 4 NAX & CUDA `cuBLASLt` Tensor Core DiT + `AutoencoderKLFlux2` (`OHWI`/`OIHW` auto-normalizing) |
| **Video Generation** | **`Wan 2.1 / 2.2`** (`WanVAE3D` causal 3D Conv + frame-0-preserving `upsample3d` + `WanDiT` 3D axial RoPE `(44,42,42)` + 24L `UMT5-XXL` `FP8` live across `BF16`, `FP8 E4M3`, `Symmetric INT8`, `MFLUX-Q4`), `MiniMax-H3` | Chunked `TILE_M=4096` `im2col` + Tensor Core / `simdgroup_half8x8` 2D & 3D causal convs (`<= 48 MiB` scratch, `0` spills) |
| **Embedders, Rerankers & Classifiers** | DeBERTa-v3, BERT, RoBERTa, ModernBERT, Nomic, EmbeddingGemma2, Model2Vec, Qwen3 BIO PII / sequence safety | Bidirectional/softcapped FlashMMA parity `<= 1e-4` vs FP32 reference, including `> 512` tokens |

---

## 6. Default KV Precision & Multi-GPU Hardware Laws

- **KV Defaults:** Apple Silicon Metal = **`Q8_0` (`INT8`)**; NVIDIA CUDA = **`FP8 E4M3`** unless a faster or more lossless option applies (`FP4Paged` compressed MLA, lossless `BF16` `DCP >= 4` looped sparse KV, calibrated native FP8, or `CompactAuto` GB10 `TQ4` `>= 16K`).
- **Heterogeneous Blackwell Safety:** Enumerate every GPU independently (`probe_all_devices()`) so hosts carrying both `sm_103a` B300 HBM3e (`tcgen05` TMEM) and discrete `sm_120a` RTX PRO 6000 GDDR7 never conflate unified vs discrete memory or mix incompatible ISAs in one TP group.
- **Zero-Alloc Blood Host & Zero-Spill GPU:** Enforce `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` on Blood hot loops ([BLOOD-PERFORMANCE.md](BLOOD-PERFORMANCE.md)), `0` register spills / `0` stack frames across CUDA targets, and verified Metal 3 parity for every Metal 4 NAX kernel.
