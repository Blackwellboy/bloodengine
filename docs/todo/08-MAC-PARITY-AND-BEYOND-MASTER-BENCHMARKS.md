# 08 — Apple Silicon Mac Parity-and-Beyond Master Benchmarks, Multi-Turn Stress Gates & Exhaustive Reference Cross-Check

> **Synthesized from cover-to-cover line-by-line reads of 39,772 lines across 5 reference ecosystems (`vmlx`, `mlxstudio`, `vmlx-swift` #535–#961, `osaurus` 595 PRs, `trex` Waves 1–28 + T1–T4 through `20ae9be55`) + `mflux 0.18–0.24`.**
> **Mandate:** Match **AND BEAT** every speed bar below across M5 Max, M5 Ultra, and M1–M4 (`NO_NAX=1`), enforce strict pure-SSD zero-RAM-growth ceilings across 10–50 multi-turn tool calls, prove sustained long-context (`4K → 16K → 64K → 193K+`) throughput, and guarantee zero VL↔SpecDec regression!

---

## 1. Exact Parity-and-Beyond Speed Targets (M5 Max 40c, M5 Ultra 80c & M1–M4 `NO_NAX=1`)

| Model Family & Quant | Target Chip / Mode | Cold Prefill Target (`pp/s`) | AR Decode Target (`tok/s`) | SpecDec Target (`tok/s`) | Reference Source Bar |
|---|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B-JANG_4M`** (SSD PLE) | M5 Max NAX / `NO_NAX` | **`>= 7,100`** (2K) / **`>= 6,350`** (4K) / **`>= 4,070`** (122K) · `NO_NAX`: **`>= 2,400`** (4K) | **`>= 110`** (512) / **`>= 106`** (2K) · `NO_NAX`: **`>= 110`** | DFlash2: **`>= 520`** (4K) / **`>= 305`** (8K) / **`>= 95`** (193K!) · `NO_NAX`: **`>= 407`** | `trex 4eb34d7eb/6761e4c08`, `vmlx-swift #863/#887` |
| **`Qwen4-35B-A3B-JANG_4M`** | M5 Ultra NAX / `NO_NAX` | **`>= 12,000`** (2K) / **`>= 11,350`** (4K) · `NO_NAX`: **`>= 3,520`** | **`>= 147`** (512) / **`>= 136`** (2K) | DFlash2: **`>= 892`** (4K) | `trex 4eb34d7eb/bb0dcb83f` |
| **`Qwen4-35B-A3B-JANGHT3.0`** | M5 Max NAX / `NO_NAX` | **`>= 6,750`** (2K) / **`>= 5,950`** (4K) · `NO_NAX`: **`>= 2,550`** (4K); Load **`<= 3.4s`** | **`>= 106`** · `NO_NAX`: **`>= 99`** | DFlash2: **`>= 465`** code / **`>= 435`** easy_prose (Ultra **`>= 630`**) | `trex 4eb34d7eb`, `vmlx-swift #851/#863/#885` |
| **`Qwen4-35B-A3B-JANGHT2.3`** | M5 Max NAX / `NO_NAX` | **`>= 4,900`** (4K) · `NO_NAX`: **`>= 2,710`** | **`>= 113`** | DFlash2: **`>= 215`** (128K warm `<= 0.55s` TTFT, `<= 13.3 GiB` RAM) | `vmlx-swift #906/#911`, BloodEngine W7 |
| **`Qwen4-35B-A3B-JANG_6M`** | M5 Max NAX / `NO_NAX` | **`>= 5,600`** (2K) / **`>= 4,300`** (8K) · `NO_NAX`: **`>= 2,150`** | **`>= 105`** | DFlash2: **`>= 200+`** (Ultra **`>= 272`**) | `vmlx-swift #886/#887`, BloodEngine W7/W11 |
| **`Qwen4-35B-A3B-Q4_K_M.gguf`** | M5 Ultra NAX / `NO_NAX` | **`>= 4,720`** (4K) · `NO_NAX`: **`>= 3,020`** | **`>= 68`** | GGUF DFlash2 (`gguf_verify16`): **`>= 348`** (`NO_NAX` **`>= 275`**) | `trex bb0dcb83f` |
| **`Raptor-1.0-JANGHT`** (`qwen4_moe` MTP) | M5 Max NAX / 16 GB Emu | **`>= 5,080`** (128 GB) / **`>= 2,730`** (16 GB @ 64K) | **`>= 76`** | Native MTP: **`>= 188`** easy_code / **`>= 212`** easy_prose (`NO_NAX >= 223`) | `vmlx-swift #877/#906/#911` |
| **`DeepSeek-V4.1-Flash-1214-JANGHT1.4`** | M5 Max NAX / `NO_NAX` | **`>= 1,970`** (25K) / **`>= 2,181`** live (`>= 1,155` cold 4K); 1M KV **`<= 910 MiB`** | **`>= 42`** · `NO_NAX`: **`>= 42`** | DSpark: **`>= 113`** (4K) / **`>= 103`** (25K) · VL DSpark **`>= 57`** · `NO_NAX` **`>= 102`** | `vmlx #378/5949ecc98`, `vmlx-swift #879`, `trex 4eb34d7eb` |
| **`DeepSeek-V4.1-Flash-1214-JANGHT3.0`** | M5 Ultra NAX | **`>= 3,580`** (10K) / **`>= 2,785`** (32K); Load **`<= 36.6s`** | **`>= 58`** | DSpark: **`>= 171`** (2K) / **`>= 170`** (4K) | `vmlx-swift #878`, `trex 57e756b88` |
| **`Hy4.1-Flash`** (`JANGH2` / `NVFP4` / `MXFP4`) | M5 Max NAX / `NO_NAX` | `H2`: **`>= 1,480`** (48K); `NVFP4`: **`>= 1,140`** (25K) / **`>= 920`** (56K); Ultra `MXFP4`: **`>= 2,185`** (2K) / **`>= 1,790`** (100K) | `H2`: **`>= 44`**; Ultra `MXFP4`: **`>= 44`** (`NO_NAX >= 43`) | DFly2.1: Max `H2` **`>= 84`** (`NO_NAX >= 77`), Max `NVFP4` **`>= 63`**, Ultra `MXFP4` **`>= 93`** (118 GiB SSD Engram = `0 B` GPU RAM!) | `vmlx-swift #906/#911`, `trex a676fe176` |
| **`Ling-3.3-Flash-JANGT1.5`** | M5 Max NAX / `NO_NAX` | **`>= 730`** (5K–35K sustained) · `NO_NAX`: **`>= 145`** | **`>= 24.5`** | DSpark: **`>= 47.5`** (`NO_NAX >= 56.5`), VL T1 **`>= 67`**, Tool-wait **`>= 62.5`** | `vmlx-swift #911/#912` |
| **`MiniCPM-o 5.5`** (`JANGH2` / `4M` / `6M`) | M5 Max NAX / `NO_NAX` | **`>= 7,075`** (`4M`) / **`>= 6,600`** (`H2`) | **`>= 138`** | DSpark `H2`: easy_code **`>= 441`**, vision **`>= 639`**, video **`>= 205`**, audio **`>= 205`**, agentic+audio **`>= 245`** (`NO_NAX >= 275`), flat **`14 GiB`** | `vmlx-swift #959`, BloodEngine W9 |
| **`Muse-Glimmer-1.5-30B`** (`JANGH2`/`4M`/`6M`/`GGUF`/`EXL3`) | M5 Max / Ultra / `NO_NAX` | Max `H2/4M/6M`: **`>= 1,295`** (8.7K), **`>= 1,546`**; Ultra `H2`: **`>= 3,125`** (4K) / **`>= 1,640`** (103K!); `EXL3`: **`>= 1,500+`** | Max `H2/4M`: **`>= 25`** (Ultra **`>= 57`**) | DFlash2: Max `4M` **`>= 206`**, Ultra `H2` **`>= 226`** prose (`NO_NAX >= 194`), Ultra `6M` **`>= 339`**, 103K **`>= 71`** | `trex eb16524c1/bb0dcb83f`, `vmlx-swift #900/#901` |
| **`Gemma-4-26B-A4B`** (`JANG_4M` / `MXFP4`) | M5 Max NAX / `NO_NAX` | `4M`: **`>= 7,200`** (4K) / **`>= 4,810`** (16K) · `NO_NAX`: **`>= 1,800`** | **`>= 126.5`** (`NO_NAX >= 126`) | `MXFP4`: **`>= 1,420`** NAX / **`>= 1,275`** M3 / **`>= 132`** AR | `trex 897a5cd67`, BloodEngine W11 |
| **`Qwen3.5-4B-EXL3-4.00bpw`** | M5 Max NAX / `NO_NAX` | **`>= 8,150`** (2K NAX) · `NO_NAX`: **`>= 1,530`** | **`>= 79.5`** (`NO_NAX >= 63`) | Native GPU EXL3 INT8 NAX (vs BloodEngine W10 `5,781` -> **`+41%`** needed!) | `trex 57e756b88` |
| **`Bonsai-2.5-27B`** (`1.75b`/`Ternary`) | M5 Max / Ultra / `NO_NAX` | Max **`>= 1,250`**; Ultra **`>= 1,805`** (4K) / **`>= 1,210`** (32K) · `NO_NAX`: **`>= 935`** (Max) | Max **`>= 46`**; Ultra **`>= 49`** | Native MTP: **`>= 53`** Max / **`>= 50`** Ultra (`1.56–1.98×`) | `trex 7d750ef38`, `vmlx-swift #795/#886` |
| **`Ripple-65B`** (`JANGH2` / `JANG_4D`) | M5 Max / Ultra | Max `H2` **`>= 465`**, Ultra `H2` **`>= 1,150`** | Max `H2` **`>= 15.2`**, Ultra **`>= 31`** | DFlash2: Max `4D` **`>= 96.5`**, Max `H2` **`>= 61`**, Ultra `H2` **`>= 76`** | `trex 4bde9137d/80880b94b`, `vmlx #387` |
| **`Inkling-2-Mini`** (`NVFP4`/`JANGHT4.2`/`JANGH2`) | M5 Max / Ultra / `NO_NAX` | Max `NVFP4` **`>= 2,370`**, `H2` **`>= 2,045`** (`NO_NAX >= 1,086`); Ultra `HT4.2` **`>= 4,530`** (172K **`>= 1,595`**!) | Max `H2` **`>= 85`**, Ultra `H2` **`>= 107`** | DSpark/DFlash2: Max **`>= 108`**, Ultra **`>= 196.5`** (230K SSD **`<= 2.43s`**) | `trex 69a2d6144`, `vmlx-swift #784/#804` |
| **`ERNIE-5.5-Flash`** (`MXFP4` / `JANGHT2.4`) | M5 Ultra / Max / `NO_NAX` | Ultra **`>= 2,275`** (2K) / **`>= 1,325`** (100K) / **`>= 905`** (300K!); `NO_NAX` **`>= 805`** | Ultra **`>= 44.8`** | DSpark: Ultra `HT2.4` **`>= 68`**, Max **`>= 38`** | `trex a32a5081a`, `vmlx-swift #799/#804` |
| **`GLM-5.3 / 5.4-Flash-JANGHT2.4`** | M5 Max NAX / `NO_NAX` | **`>= 750`** (512) / **`>= 385`** (32K) / **`>= 360`** (100K) · `NO_NAX`: **`>= 281`** | **`>= 38–61`** | DFlash2: **`>= 96`** (`NO_NAX >= 74`) | `trex ca5dbb910`, `vmlx-swift #912` |
| **`MiniMax-M3.1-Flash-JANGHT1.9`** | M5 Max / Ultra | Max **`>= 645`** (cool) / **`>= 450`** (100K); Ultra **`>= 1,345`** (32K) | Max **`>= 39–58`** (target `<= 28 ms/tok`!) | DSpark: Max **`>= 42–57`**, Ultra **`>= 95.5`** | `vmlx #356`, `trex 7b8e02d56`, `vmlx-swift #717` |
| **`Ergo-1.1T-JANGHT3.0`** (SSD MoE / 512 GB) | M5 Ultra | 512 GB Resident: **`>= 705`**; 256 GB `--experts auto` (`80` slots, `ram=0`): **`>= 23.7`** cold / **`>= 91.2`** warm | Resident **`>= 24`**; Offload **`>= 1.8`** (`0 MiB` swap!) | Resident DSpark **`>= 32.8`** (`899 GB/s` q6 head) | `vmlx #416`, `trex 143dcac75` |
| **`LFM2.5-24B-A2B`** (`JANGH2` / `4M`) | M5 Max NAX / `NO_NAX` | **`>= 3,000`** NAX · `NO_NAX`: **`>= 2,640`** (2K) | **`>= 228`** (`H2`) / **`>= 204`** (`4M`) | SAM **`>= 260`** | `trex da27b9631`, BloodEngine W9 |
| **`MFLUX Diffusion`** (`1024×1024`, M5 Max) | M5 Max NAX / `NO_NAX` | — | — | **`FLUX.1-schnell` 4-step `<= 6.1s`** (`NO_NAX <= 23.5s`); **`Z-Image-Turbo` 8-step `<= 7.8s`** (`<= 2.8s` @ `512²`); **`FLUX-3-Klein` 4-step `<= 1.15s`** (`512²`); **`Qwen-Image-2.1` 8-step `<= 10.2s`**; **`Ideogram-4` 8-step `<= 23.5s`** (`bd=256` NAX!) | `trex dfb90eeec`, `vmlx-swift #869/#897` |

---

## 2. Non-Negotiable Production Stress Gates (Every Model Family × Every Quant)

### Gate A — Pure-SSD Per-Tool-Call Terminal-Wait Zero-RAM-Growth Gate
Across **10–50 multi-turn tool calls** (e.g., `4K → 16K → 32K → 64K → 128K` context) in **pure-SSD mode** (`--ram-cache off`, `--ssd-cache on`):
1. **`Physical footprint` / `RSS` MUST stay flat (`<= model_weights + constant_kv_cap`)** — ZERO monotonic growth per turn!
   - **Mandatory mechanisms:** `HostBytes` (`mmap`/`munmap >= 1 MiB` killing macOS 26 `libmalloc` `Malloc Large (empty)` 16 GiB leak), zero-copy `M3PromptBoundary` (NEVER hold array views of live KV lanes during decode!), `DiskWriterPayloadBudget` global atomic cap, 4K Merkle delta blocks (`blocks/<hex>.safetensors`, `45–94×` smaller writes), **defer delta-chain rebase OFF turn entries** (turn entries ALWAYS stay deltas up to `MAX_CHAIN_HARD=32`; next prefill boundary pays rebase!), `reassembleDirect` 16-tensor batch `F_NOCACHE` `pread` (`1.1×` peak vs `2.0×` concat spike), off-lock `stage_unlink` (`.evict.rm/` + background reaper), `RestorePinGuard` (`linear struct`), `PersistedChainDigest` (zero cold-restart re-read), `O(1)` online-thinned hybrid checkpoints (`<= 16` via `retire()`, drops 550K RAM `85.5% → 46.6%`), `int8_b32` GDN compaction (`3.56×` smaller), SWA `window-1+64` compact persistence + sliding-window SSD deltas, `SSMStateCache` bounded disk hydration, `ToolCallTurnStopTokenModel` (retain closing stop token so SSM/GDN/PLE never needs backward trim), and **publish SSE `[DONE]` BEFORE background SSD write finishes + fence next admission on durable receipt**!
2. **In-RAM Cache Option (`--ram-cache on`):** Zero-copy `Payload::Shared` UMA sharing (`0 B` SSD written on warm hit, `0.35–0.58s` 32K TTFT), two-pass RAM eviction (Pass 1 foreign chains → Pass 2 oldest unpinned while keeping active post-tool tip hot), `TASK_VM_INFO.phys_footprint <= 0.90 * physicalMemory` / `92%` active gate, and truthful `CacheDetail.diskPending` vs `.memory`.
3. **16 GB / 24 GB Mac Tight-Host Safety:** Exact macOS reclaimable RAM `(free + file_backed + purgeable - speculative) * page_size` (NEVER subtract `internal`!), `residency_safe_ceiling = clamp(0.35*ram, 8G, 24G)` (`8.0 GiB` on 16 GB Mac -> unwired `StorageModeShared` `256 MiB` arenas + `split_submit(2 GiB, 2 in-flight)`), `ResidencySet::replace_buffers` (fixes 8–10 GiB wired leak) + 500 ms keep-alive inside 120s window (fixes 2s idle lapse stall), `kv_grow_chunk_for_headroom` (`512`/`2048`/`16384`), `Memory.cacheLimit = 256 MiB` scoped during tight-headroom multi-chunk prefill, `kern.memorystatus_vm_pressure_level >= 2` store veto, and closed-loop `AdaptivePrefillChunker` (`1.60s` NAX / `0.75s` M3 watchdog targets).

### Gate B — Multi-Turn Long-Context Sustained Speed Gate (`4K → 16K → 64K → 193K → 1M`)
- Verify decode `tok/s` and prefill `pp/s` sustain smoothly across `4K`, `16K`, `32K`, `64K`, and `128K+` without cliff drops or watchdog kills across BOTH M5 NAX and `NO_NAX=1` Metal 3:
  - `QSA` / `DSA` / `MSA` / `IndexPool` / `HCA` sparse indexers active past `2,048` tokens (O(budget), never dense `O(N^2)`!).
  - `Tq4` KV cache + Tier-A `sdpa_nax_bdv` (`7.4×` 130K PF) + contiguous `stride=1` `float2` decode + `<= 256` split-K cap (`>16K`, prevents 65K Metal grid overflow to 10M YaRN!).
  - Universal `sdpa_q8_mma` (`<= 12.6 KiB`) & `pad8` verify + fixed-block `Q8_BLOCK=256` `sdpa_q8_flash` (`<= 128` splits).
  - `PrefillLastRowLogitsScope` (`0.5 MB` vs `1.02 GB` final chunk), `10M YaRN` `encode_mrope_with_magnitude` (axis-0 single scaling), `GPU.deviceInfo()` cached once/process (eliminates `200×/step` SkyLight WindowServer IPC!), ref-counted `AppNapGuard` + `.userInitiated` P-core QoS across ALL lanes!
  - Fix shared-KV `MTLSharedEvent` 65,505 exhaustion at 1,636 tokens (`vmlx-swift#715`) & HY4 zero-width `values` Metal resource leak (`479,234 → 158`, `vmlx#412`).

### Gate C — VL + SpecDec Non-Regression Gate (`DFlash2`, `DFly2`, `DSpark`, `Native MTP`, Adaptive)
- **VL MUST NEVER disable, corrupt, or slow down SpecDec!**
  1. Forward EVERY `SpecTarget` method through VL/Omni wrappers (`trex d575b2349`).
  2. Per-image independent prefix cache keys + chronological alternating image/audio `media_prefix_digests_for_spans` (`99.7–100%` hit on 150K 9-turn alternating video/audio/tool, `trex 20ae9be55`) + `ItemEmbedCache` (512 MiB) + `PreparedAudioCache` (256 MiB) + per-cache weakly-bound M-RoPE `ropeDeltas` (`vmlx-swift#797/#801`).
  3. Preserve full prefill chunks in DFlash target path (`vmlx#372`), canonical `PrefillCutSchedule` shared across Solo / Batch / MTP / DFlash2 (`vmlx-swift#868/#915`), `NativeMTPHeadRowStore` + compacted `DFlash2PrefixContext` v2 across SSD restores (`vmlx-swift#729/#865`), request-scoped rollback/media cleanup (`vmlx#401`), and `validateRestoredCacheBoundary` (`vmlx-swift#690`).
  4. **Governors that NEVER falsely stall to AR:** Ratio-of-EMAs (`EMA(step_s)/EMA(emitted)`, `vmlx#347`/`vmlx-swift#668`), copy-token + active-clock accounting (`vmlx#443/#445`), calibration resumes interrupted depth unjudged (`vmlx-swift#593`), first-width warmup skip (`vmlx-swift#657`), long-context bucket no-AR-reprobe (`vmlx-swift#900`), `DSparkPricedWidth` (`vmlx-swift#717`), GPU lossless sampled SpecDec (`Top-128` certified Gumbel-max + GPU penalties for `T > 0`!), and zero-ramp load-time prewarm (skip duplicate warmup `#3702`!).

### Gate D — Universal Extreme Expert Lookahead & SSD Streaming Across ALL Quant Families
- **NEVER use `mmap` for MoE weight streaming** (proven dead-end in `vmlx-swift#632/#637`: hides OS wired/compressed bloat & page-fault timeouts).
- **Use TREX's proven architecture (`bb63db31b`, `143dcac75`, `2cdabee4b`):**
  1. Universal `0..=100%` `--expert-offload-pct` across **ALL 15 quant codecs** (`GGUF` incl. strided fused `ffn_gate_up_exps` + GGML `NVFP4`, `EXL3` uniform stacked promotion, `JANG`, `JANGH`, `JANGT`, `JANGHT`, `JANGTQ`, `NVFP4`, `MXFP4`, `FP8`, `MXFP8`, `NF4`, `Bonsai`).
  2. **`QOS_CLASS_USER_INITIATED`** on ALL macOS NVMe expert I/O & decode prefetch threads (NEVER `UTILITY`, which throttles `F_NOCACHE` `>2×`!).
  3. **Apple Silicon UMA `ram_bytes = 0`** (`3.12×` faster decode on `Ergo-1.1T`, zero duplicate CPU tier!) + `cap_gpu_slots_for_headroom` (`40–56 GiB` reserve on `>= 192 GiB` UMA below macOS `~185 GiB` compressor cliff, `0 MiB` swap!).
  4. **Eager router registration + `L+1`/`L+2` real router lookahead from decode token 0** (`Gemma4`, `Lfm`, `DeepSeek`, `Qwen4`, `Ling`, `Hy4`, `Ergo`, Markov fallback) + coalesced `PrefetchBlobJob` + double-buffered `MetalPrefillAhead` (also accelerating SpecDec verify overflow!) + `W-TinyLFU + GDSF` SoA eviction (`pkg/runtime/ssd_offload.blood`) + symlink-resolved bundle residency (`vmlx-swift#696/#675`).

### Gate E — Engram / PLE Kept on Disk Prefill Speedups & In-RAM Option Speedups
- **Disk-backed (`--engram-ssd` / `--ple-ssd`, default, `0 B` GPU RAM):**
  - Adaptive `mincore` 32-sample warm-mmap probe (0 page faults, `< 0.5 µs` `fstat` guard) + lock-free 32–64-lane `StaticLanding` `F_RDAHEAD=0` `pread` + 4K/16K coalesced elevator-sorted dedup (`1.000×` read amp, `115×` faster warm wait `311 → 2.7 ms`), bounded direct-mapped hot-row cache (`65K–131K` slots), 3-slot `is_unique()` `EngramStage` ring (eliminates multi-chunk overwrite NaN race!), UMA zero-copy GPU row decode, chained `L1→L11→L21→L31→nextChunk` / parallel `L1+L14` async prefetch overlapped with GPU prefill, shared FD per shard (`RLIMIT_NOFILE` raised at open!), exact NumPy `SeedSequence + PCG64 + Lemire` hashing (`Hy4.1`), and all 5 Qwen4 PLE shard prefixes + single-file `ngram_table.bin`.
- **In-RAM / VRAM (`--engram-vram` / `--ple-vram`):** Single unified allocation on Apple Silicon UMA (no CPU/GPU duplication!), GPU-side gather + dequant (`< 6 µs` decode, zero host syncs, unbroken 3-slot async decode ring, `0` bit diffs vs SSD!).

---

## 3. Silicon-Verified Apple Silicon Hardware Traps & Dead-Ends (NEVER VIOLATE!)

1. **M5 Ultra Dual-Die `coherent(device)` Hazard (`vmlx 8da263759`):** Plain `device` pointers + fences across threadgroups pass on M5 Max and produce **NaN 7/7 times on dual-die M5 Ultra**! ALWAYS use `coherent(device)` + release/acquire device barriers on cross-TG atomic merges!
2. **Apple AGX (`g17s`) Uniform-Preamble `bfloat16` Compiler Bug (`trex 6acee4ac2`):** Constant-buffer `float -> bfloat` casts hoisted into uniform preamble mislower as FP16 (`1.702 → 0.4043`, `7.0 → 32768.0`)! Use explicit IEEE RNE bit-rounding helper `expert_round_const<bfloat>(float)`.
3. **macOS 26.2+ NAX False Positive (`vmlx-swift#862`):** M1–M4 software-emulate MPP `matmul2d` on macOS 26.2+ — ALWAYS gate NAX on real `g17+` hardware (fixing `applegpu_g17g` base M5 parser `#650`)!
4. **Short-Circuit `&& simd_shuffle_xor` NaN Bug (`trex 7d750ef38`):** Always use unconditional bitwise `fin_u &= simd_shuffle_xor(fin_u, mask)`.
5. **16 Proven Performance Dead-Ends:**
   - NO `BM=16` NAX verify on low-bit (`1.5–2.5b`) sparse MoE (`1.75×` slower than zero-alloca SIMT).
   - NO INT8 NAX on `Affine gs=64` MoE or sparse buckets `routes/E <= 128` (`-1,000 pp/s`).
   - NO single-buffered 2-barrier `BM=64, BN=128` Affine INT8 NAX (`-25%..-53%` vs 1-barrier `BM=128, BN=64`).
   - NO unscoped `Ws`-staged `b=2..6` NAX verify at `M=1` (`-10%..-21%` AR, `+13.5W` — scope under verify guard + pad `Ws` by `+16/sizeof(T)`).
   - NO `q6MultiRowGateUpSwiGLU` on wide MLPs (`N >= 4096, M >= 5`: `1.5–4.0×` slower on M1–M5!) or intercepting `Metal3LaneQMM` (`-15.2%` on M1–M4!).
   - NO `Non-Causal sdpa_nax_bdv` on `HD=128` DiTs (gate strictly to `HD=256` where it wins `+41.9%`!).
   - NO `DsparkProxy2Readout` on M5 NAX (use on M1–M4 only!).
   - NO `RamTier > 0` on Apple Silicon UMA MoE offload (`3.12×` slower on `Ergo-1.1T`!).
   - NO `QOS_CLASS_UTILITY` on macOS NVMe expert threads (`>2×` slower!).
   - NO `malloc_zone_pressure_relief` for `>= 1 MiB` prefix buffers (no-op on macOS 26 — use `mmap`/`munmap` `HostBytes`!).
   - NO per-layer early submit on prefill (`-2%..-4%` — use on `<= 16` decode/verify only!).
   - NO `bfloat16_t` TG tiles for Bonsai Metal 3 (`-6.4%` sub-word bank conflicts).
   - NO GGUF `IQ4_XS` routed MoE INT8 NAX (`-11.5%` — keep dense `IQ4_XS` INT8 NAX, routed on FP NAX).
   - NO `Tile` / `dsplit` `bd256` `steel_attention_dsplit` (accuracy bug `KL=0.154`).
   - NO `mmap` cold-weight streaming (`vmlx-swift#632/#637`) or memory limit below resident weights (`32 → 6.6 tok/s`).
   - NO missing `_Pragma("clang loop unroll(full)")` in `MultiRowDecodeAttention` (`5×` slower stack spill).


---

## 4. Waves 12–15 Live Apple Silicon M5 Max & Metal 3.2 Verification Scorecard

Verified on Apple M5 Max (40-core GPU, 128 GiB UMA) across both Metal 4.0 NAX and `BE_EMULATE_NO_NAX=1` Metal 3.2 (`583/583` dual-target AOT kernels `0` warnings / `0` errors / `100% MaxT=1024`, `0` `AGX_G17S` hazards, `15/15` Non-M5 Metal 3.2 capability families covered, `211/211` Blood workspace tests PASS, `0` lint findings):

### A. Quantization, Prefill, Decode & FP8 KV Speedups (`Wave 13F` + `Wave 14H-Mac` + `Wave 15A-Core`)
| Model / Codec | Mode | Metric | Baseline | Current (`af92499`) | Speedup / Parity |
|---|---|---|---:|---:|---|
| `Qwen3-4B-IQ4_XS.gguf` | M5 NAX | Prefill / Decode | `582.2` / `27.3 tok/s` | **`5,549.7` / `135.8 tok/s`** | **`9.53×` PF / `4.98×` Dec** |
| `Qwen3-4B-IQ4_XS.gguf` | Metal 3.2 | Prefill / Decode | `32.7` / `27.3 tok/s` | **`1,419.7` / `137.3 tok/s`** | **`43.47×` PF / `5.03×` Dec** (`32/32` exact) |
| `Gemma-4-E2B-it-MXFP4` | M5 NAX | Prefill (`E2M1 -> half2`) | `3,154.1 tok/s` | **`7,300.7 tok/s`** | **`2.31×`** |
| `Qwen3.5-4B-nvfp4` | M5 NAX | Prefill (`E2M1 -> half2`) | `2,203.7 tok/s` | **`3,968.2 tok/s`** | **`1.80×`** |
| `Qwen3-4B-FP8` | M5 NAX | Prefill / Decode | `2,169.3` / `55.2 tok/s` | **`5,404.3` / `93.0 tok/s`** | **`2.49×` PF / `1.68×` Dec** (`0 B` alloca) |
| `Qwen3-4B-FP8` (`32K` `FP8` KV) | M5 NAX | 32K Decode | `18.90 tok/s` | **`32.63 tok/s`** | **`+72.6%`** (`+6.8%` faster than INT8 KV!) |
| `MiniCPM5-2B` + `DSpark` (`4K/8K`) | M5 NAX / M3.2 | Verify4 SDPA (`0 B` TG) | `55.5 / 82.5 / 39.6` | **`59.7 / 92.0 / 55.5 tok/s`** | **`+7.7%` / `+11.5%` NAX / `+40.0%` M3.2** |
| `MiniCPM5-2B` + `DSpark` (Warm SSD) | M5 NAX | `BE_DF2_PREFIX` Decode | `141.6 tok/s` (AR) | **`295.8 tok/s`** (`449.9` Blood CLI) | **`2.09×`**, `64/64` 0-ULP |
| `Qwen4-35B-JANGHT2.3` + `DFlash2` | M5 NAX | Warm SSD TTFT / Decode | `147.7 ms` / `95.2 tok/s` | **`23.5 ms` / `148.6 tok/s`** | **`6.3×` TTFT / `1.56×` Dec**, `64/64` 0-ULP |
| `Qwen3-VL-2B-4bit` (`SAM`) | NAX / M3.2 | SpecDec Parity + VL | `diff=15 FAIL` | **`388.2 / 390.9 tok/s`** | **`64/64` 0-ULP PASS**, `vl_cache_test` PASS |

### B. Pure-SSD Terminal-Wait Caching, Universal SSD MoE Offload & Live `bloodengine serve`
- **16-Turn Pure-SSD Terminal-Wait (`MiniCPM-o-5.5-JANG_6M`, `2K -> 10.4K`, 4K+8K MFlashKV + PR #58 checksum):** `phys_mb -4.3 MB`, `mtl_mb +0.0 MB`, `ram_mb = 0.0`, peak effective prefill **`56,258 tok/s`**, `16/16` 0-ULP parity.
- **Async `BeMFlashKvMacAsync` 4K-Delta Flush (`Raptor-0.6-4B`, `4160` ctx):** Client `tw_save` **`10.53 -> 0.04 ms` (`263×`)**, `delta_med` **`5.54 -> 0.06 ms` (`92×`)**, `phys_mb Δ = +0.0 MB`, `6/6` gates PASS.
- **Universal SSD MoE Offload + Expert-Major Prefill (`Qwen4-35B-JANG_6M`, 50% offload):** SSD reads **`-3.91 GB (-24.3%)`**, GPU compute **`-30.9%`**, `nvme_gbps=17.70`, `qos=USER_INITIATED`, `read_amp=1.0000`, **`32/32` bit-exact** (NAX & Metal 3.2), `6/6` gates PASS.
- **Live 35B MoE `bloodengine serve` (`MiniCPM-o-5.5-JANG_4M`, `libbloodengine_metal.dylib`, `--prefix-cache ssd`):** `16/16` live HTTP/1.1+SSE requests PASS across OpenAI `/v1/chat/completions`, stateful `/v1/responses` (`GET`/`DELETE`), Anthropic `/v1/messages` + `count_tokens`, Ollama `/api/chat` + `/api/ps` + `/api/version`, `/tokenize`/`/detokenize` (UTF-8 CJK/Korean/Emoji), `/metrics`, `/health`; Warm SSD hit TTFT **`455.6 -> 159.4 ms` (`2.86×`)**, **`-11.5 MB` net `phys_footprint`** across `5.30 GB` of `.bkv` slabs.

### C. Zero-CLIFF Diffusion, Video & Omnimodal (`Wave 14J-Diff`, `63/63 CLEAN`, `0 CLIFF`)
- **M5 NAX FlashAttention:** **`3.47×` (`d64`) / `2.83×` (`d128`) / `3.27×` (`d256`)**; **Metal 3.2 FlashAttention:** **`1.62×`** (`15.1 -> 5.2 KB GOLD`); **`95.4 TOPS`** INT8 NAX.
- **`FLUX.2-klein-4B-Q4`:** **`57.6 ms/step` (`256²`) / `143.7 ms/step` (`512²`, `85.5 TF` = `71.8%` roofline, FA `2.0%`, `10.55×` NAX vs M3.2)**.
- **`Z-Image-Turbo-Q4`:** **`82.0 ms/step` (`256²`) / `221.9 ms/step` (`512²`, `83.0 TF` = `69.7%` roofline, FA `1.9%`, `12.61×` NAX vs M3.2)**.
- **`Wan 2.1 T2V 1.3B` (`5×640×384`, 30L):** **`129.2 ms/step` (`INT8_W8A16`, `48.8 TF`, FA `0.9%`) / `163.1 ms/step` (`BF16`, `67.0%` roofline)**, `1.96×` 3D VAE NAX speedup.
- **Omnimodal (`< 1.0 ms` AOT startup):** `Kokoro-82M` **`63.7×` RT**, `moonshine-tiny` **`323.7×` RT** (`25/25` 0-ULP), `whisper-small` **`49.4×` RT** (`1.72×` NAX encoder, `24/24` 0-ULP), `ModernBERT-base` **`39,962 tok/s`** (`2.00×` NAX INT8 vs M3.2 F16), `AIguard-PII-8bit` **`22,175 tok/s`** (`3.27×`).
