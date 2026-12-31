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

## 1B. Live Silicon Cold-Prefill, Megakernel, SpecDec & SASS Hygiene Scorecard

- **Apple Silicon M5 Max (`applegpu_g17s`, Metal 4.0 `SPLIT256` + Full-K SLC-Tiled INT8 NAX + Exact FP32 Forward-Substitution WY-32 GDN + Zero-Alloca `BM=64` Grouped `JANGH2/3`/`MXFP4`/`Affine`/`JANGHT` MoE + Hoisted Zero-Shuffle Native GPU `EXL3` + Universal 31-GGUF/NF4/FP8/MXFP8/NVFP4 NAX + Metal 3 `h8x8` `<= 8 KiB` + Learned Sinks + Zero-TG `HD=512` SDPA + Universal `BM=16` Tiled Absorbed FlashMLA + Native 24/27L Metal ViT + Continuous Ragged Batching `B=1..32` + 4-Turn RAM/SSD Prefix Cache + 6-Lane SpecDec — `355/355` `metal-xray` PSO Audit `0` AIR / `0` PSO Errors / `1024` MaxT):**
  - **Qwen4 & Large Dense/MoE Flagships (`2K` Cold Prefill / AR / SpecDec / Metal 3 `NO_NAX` `512` PF):**
    * `Qwen4-35B-A3B` (`JANG_6M`, `41.24 GB`): `M=2048` Cold PF **`4,577.5–5,596.0 tok/s`**, AR **`96.5–103.2 tok/s`**, 4-Turn RAM Prefix Cache **`24,805.9 tok/s` eff. (`89.8 tok/s` sustained, `0-ULP PASS`)**, `6/6` bit-exact deterministic (`unique_of_6=1`, `0` non-finite), Live `DFlash2` **`111.33–178.54 tok/s`**, `SAM` **`188.42 tok/s` (`64/64 PASS`)**, Native `MTP` **`100.26 tok/s`**, Ragged Batching **`B=4 205.19 tok/s` (`0-ULP PASS`) / `B=8 339.38 tok/s`**.
    * `Qwen3.6-27B-MXFP4-MTP` (64L Dense `MXFP4` + Native MTP + 27L ViT, `14.17 GB`): `M=2048` Cold PF **`1,398.0 tok/s`** (`3.11×`), AR **`32.4 tok/s`**, 4-Turn RAM Prefix Cache **`0-ULP PASS`** (`0` non-finite), Native `MTP` **`35.47 tok/s` (`64/64 PASS`)**, `B=4 36.11 PASS` / `B=8 66.47 tok/s`.
    * `Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw` (52L Dense Native GPU `EXL3` NoPE): `M=2048` Cold PF **`1,197.8 tok/s`**, AR **`12.34 tok/s` (`2.79×`)**, 4-Turn RAM **`10,332.7 tok/s` eff. (`PASS`)**, `B=4 34.36 PASS` / `B=8 45.96`, Metal 3 **`193.9 tok/s` (`4.6×`)**.
    * `Gemma-4-26B-A4B-it-JANG_4M` (30L Parallel Dense + Full 128E Affine MoE, `14.73 GB`): `M=2048` Cold PF **`2,196.4 tok/s`**, AR **`87.07 tok/s`**, 4-Turn RAM **`18,720.1 tok/s` eff. (`0-ULP PASS`)**, `B=4` **`211.06 tok/s` (`206.42` `0-ULP PASS`)** / `B=8` **`294.8 tok/s`**, Metal 3 **`1,270.9 PF / 102.0 dec`**.
    * `Qwen4-35B-A3B` (`JANGHT2.3`): `M=2048` Cold PF **`4,462–4,621 tok/s`**, AR **`108.7–112.6 tok/s`** (`106.5` @ 2K), Live `DFlash2` **`135.80 tok/s` code / `202.59 tok/s` struct**, Native `MTP` **`108.27` / `120.19 tok/s` M3** (`100%` `0-ULP`), M3 `NO_NAX` `445.15 / 106.06 tok/s`.
    * `MiniCPM-o-5.5` (`JANG_4M` / `JANG_6M` / `JANGH2`, 40L 256E + GDN): `2K` Cold PF **`7,072.35` / `6,984.97` / `6,578.64 tok/s`** *(Wave 9F-1b zero-alloca `BM=64` `JANGH3` MoE jumped `JANGH2` **`4.24×`** E2E & **`7.32×`** MoE `1,167 -> 159.4 ms`!)*, AR **`137.18` / `130.43` / `125.51 tok/s`**, M3 `NO_NAX` `620.5 / 421.5 tok/s`.
    * `Flint-40B-A2.5B-JANGH2` (49L 256E `JANGH2/3` MoE + Learned Sinks + NoPE + Sigmoid Router): `2K` Cold PF **`5,155.55 tok/s`** (`397.2 ms`), AR **`141.98 tok/s`** (`107.9` @ 2K), `BeBakerSam` **`190.86 tok/s`**, M3 `NO_NAX` **`858.99 / 120.82 tok/s`**.
    * `Nanbeige4.3-33B` (`JANG_4D`, 33B dense): `2K` Cold PF **`1,197.40 tok/s`** (**`20.8×`** vs `57.44` baseline), AR **`22.22–23.53 tok/s`**, M3 `NO_NAX` `176.99 / 23.53 tok/s`.
    * `Bonsai-2.5-27B-Ternary-JANG` (2b Ternary + `FWHT-1024`, 64L GDN): `2K` Cold PF **`1,250.34 tok/s`** (`+59.7%`), AR **`37.81 tok/s`**, Native `MTP` `classic_cat2` **`48/48` `0-ULP` PASS**, M3 `NO_NAX` `154.58 / 36.65 tok/s`.
    * `Ripple-65B-JANGH2` (`ricursive` 80L Dense, ValRes, `g_proj`, `clamp=20`, SWA/NoPE): `2K` Cold PF **`462.99 tok/s`** (`60.2 TF` eff.), AR **`11.00 tok/s`**, `BeBakerSam` **`17.72 tok/s`** (`+61%`, `32/32` PASS).
  - **Multi-Family & Multi-Quant Live Verified Matrix (All Coherent English + M5 NAX & Metal 3 `BE_EMULATE_NO_NAX=1`):**
    * `Gemma-4-12B-MXFP4` (`HD=512`, `k_eq_v`, `v_norm`): `2K` Cold PF **`2,265.08 tok/s`** (`+2.39×`), AR **`56.87 tok/s`** (`50.85` @ 2K, `+5.66×`), `BeBakerSam` `48/48` PASS, M3 **`489.41 / 50.93 tok/s`**; `Gemma-4-26B-A4B-MXFP4` (128E Parallel MoE): AR **`106.29 tok/s`**, `BeBakerSam` **`119.03 tok/s`** (`48/48` PASS), M3 **`488.75 / 92.96 tok/s`**.
    * `LFM2.5-24B-A2B-JANGH2` (`ShortConv` + 64E MoE): AR **`186.44 tok/s`**, `BeBakerSam` **`259.55 tok/s`** (`48/48` PASS), M3 **`704.47 / 177.19 tok/s`**.
    * `Diplodocus-JANG_6M` (`k2_horizon`): `2K` Cold PF **`4,148.05 tok/s`**, AR **`80.92 tok/s`**, `BeBakerSam` **`85.00 tok/s`** (`48/48` PASS), M3 **`719.89 / 74.47 tok/s`**.
    * `DeepSeek-V2-Lite-4bit` (Universal `BM=16` `7,680 B` Tiled Absorbed FlashMLA `7.6 MB` KV `42×` savings + 64E MoE): `2K` Cold PF **`4,008 tok/s` (`3.2×`)**, AR **`162.7–216.2 tok/s`**, `B=4 PASS` / `B=8 526.8 tok/s`, `BeBakerSam` `48/48` PASS, M3 **`1,303.57 / 142.64 tok/s`**.
    * `MiniCPM5-2B`: `GGUF Q8_0` **`12,606.46 tok/s`** `2K` PF / **`123.64 tok/s`** AR; `JANG_8M` **`12,178.95 tok/s`** / **`179.01 tok/s`** AR; `MLX` + `DSpark` **`12,058.2 tok/s`** `2K` PF / **`180.0 tok/s`** AR / `80,702.6` 4T RAM `PASS` / **`DSpark 64/64 PASS`** / `B=4 365.9 PASS` / `B=8 748.4` / M3 **`2,113.8 PF / 208.0 dec`**.
    * **Native `EXL3`, `NVFP4`, `MXFP8`, `FP8 E4M3`:** `Qwen3.5-4B-exl3-4.00bpw` (`2.86 GB` native GPU trellis) **`5,781.59 tok/s`** `2K` PF / **`79.25 tok/s`** AR (M3 `470.5`); `Qwen3.5-4B-nvfp4` **`7,204.87 tok/s`** / **`157.97 tok/s`** AR (M3 `682.0`); `Qwen3-4B-mxfp8` (`be_m_embed_mxfp8`) **`7,969.55 tok/s`** / **`104.93 tok/s`** AR / **`1,184.94 tok/s`** M3 (`48/48` PASS); `Qwen3-4B-FP8` (Block-128) **`7,978.68 tok/s`** / **`89.10 tok/s`** AR / **`101.58 tok/s`** SAM (`48/48` PASS, M3 `693.2`).
    * **Native `GGUF` Families & Quant Ladder (10 Codecs + GGUF MoE + GGUF GDN):** `Granite-3.3-2B-Q4_K_M` **`11,607.62 tok/s`** `2K` PF / **`182.45 tok/s`** AR (M3 **`1,416.85`**); `Phi-4-mini-Q4_K_M` **`9,167.24 tok/s`** / **`123.02 tok/s`** AR / **`184.95 tok/s`** SAM (`48/48` PASS); `Gemma-3-4B-Q4_K_M` **`9,182.56 tok/s`** / **`121.44 tok/s`** AR (M3 **`1,351.86`**); `Mistral-7B-Q4_K_M` **`5,049.82 tok/s`** / **`81.92 tok/s`** AR (M3 `631.9`); `OLMoE-1B-7B-Q4_K_M` (64E GGUF MoE) **`6,905.71 tok/s`** / **`342.70 tok/s`** AR (M3 `832.8`); `Llama-3.2-3B` `Q4_0` **`10,397.79`** / **`202.53`** AR / **`293.90`** SAM & `Q5_K_M` **`10,451.86`** / **`113.24`** AR; `Qwen3.5-4B-IQ4_NL` (GGUF GDN `v_tiled`) **`8,060.12 tok/s`** / **`133.94 tok/s`** AR; `Qwen3-4B` `Q8_0` **`7,893.59`** (**M3 `1,232.75 tok/s` `+6×`** via `be_m3_qmm_gguf_q8_0_h8x8_32x64`!), `Q6_K` **`7,839.01`** (M3 `1,036.2`), `Q4_K_M` **`7,890.26`** (M3 `1,120.6`), `Q3_K_M` **`7,932.26`**, `Q2_K` **`7,943.13`**, `UD-IQ2_XXS` **`3,587.76`** (`100.63` SAM `48/48` PASS).
  - Omnimodal Metal (`-Wall` `0` warnings, Live Silicon Verified): Native 24/27L Metal ViT (`metal_vit.h`, `reel-4b-vl`: `ttft 48.38 -> 7.50 ms` [`6.45×`], `same_img_parity=PASS`, `diff_img_isolated=PASS`, `vl_mt_parity=PASS`), `FLUX.2-klein-4B` `512×512` 4-step (`BF16 1312.6`, `INT8 1293.3`, `FP8 1308.7`, `MFLUX-Q4 1527.0 ms/step`, `786,432/786,432` finite), `Wan2.1-T2V-1.3B` `9×128×128` 3D Video (`F32 145.2`, `BF16 140.0`, **`INT8 128.7`**, **`FP8 132.0 ms/step`**, `vae3d 418 ms`, `442,368/442,368` finite), and `Parakeet-TDT-0.6B-v3` ASR (`56.5–65.9×` RTFx).
- **NVIDIA DGX Spark (`GB10`, `sm_121a`, Unified `M=1..16` `0-ULP` DP4A + Native Compressed GPU EXL3 + DP4A GGUF + Full-Matrix Row-FP8 `cuBLASLt` + Warp-Uniform Blackwell TC FlashAttention + Live 5L `DFlash2` Drafter + `1× / 2× / 4×` Switchless 200GbE/400GbE/800GbE RoCEv2 Ring + Distributed CUDA Graphs):**
  - **SASS Audit (`cuobjdump -sass`, WITHOUT `--use_fast_math`):** **`503 / 503` kernels PASS** in `libbloodengine_cuda_spark.so` at **`0` warnings, `0` spills, `0` stack frame, `0` `odd_ur_ldgsts`, `0` `local_mem_ops`**, plus **`15 / 15` CPU regression suites PASS** (covering PRs #1–#12: GGUF Q/K rotary unpairing, linear/freq-table RoPE, EOS/EOT/EOM stop tokens, TP=2/4 split-weight sharding across 10 layouts, full byte-level SSD prefix restore & RoCE agreement, RoCE fault propagation, MoE `M>=17` SMEM alignment, Gemma-3 local RoPE, incomplete safetensors index fallback, norm/logit-scale config coverage, and Mistral/Mixtral/GGUF/batch sliding windows).
  - **Triple-Quant `Muse-Glimmer-1.5-30B` Matrix (`1× / 2× / 4×` DGX Spark, 3-probe medians, `24/24`–`64/64` token-for-token identical continuation across JANG + EXL3 + GGUF, `0-ULP` `SPEC_PARITY parity=PASS diff=-1`):**
    * **`JANG_4M` (4b g64 Affine, `19.50 GB` 1× / `10.17 GB` 2× / `5.51 GB` 4×):** `1× / 2× / 4×` AR **`11.94` / `21.57` / `39.25 tok/s`**, Cold PF **`2,268` / `4,131` / `5,900 tok/s`**, Live `DFlash2` **`134.10` / `128.41` / `339.60 tok/s`** (`0-ULP` exact).
    * **`JANGH2` (2b FWHT-32, `11.88 GB` 1×):** `1× / 2× / 4×` AR **`18.88` / `32.60` / `55.72 tok/s`**, Cold PF **`2,282` / `4,098` / `5,914 tok/s`**, Live `DFlash2` **`189.84` / `145.42` / `408.76 tok/s`** (`0-ULP` exact).
    * **`JANG_6M` (6b g64) & `JANG_2D-CRACK` (2/3b):** `6M` `1× / 2× / 4×` AR **`9.29` / `17.14` / `31.21 tok/s`**, `DFlash2` **`114.79` / `106.32` / `307.45 tok/s`**, Cold PF **`2,189` / `4,059 tok/s`**; `2D-CRACK` `1× / 2× / 4×` AR **`17.21` / `29.70` / `49.63 tok/s`**, Cold PF **`2,321` / `4,138 tok/s`**.
    * **`GGUF UD-Q4_K_XL` (`16.40 GB` 1× / `9.45 GB` 2×, DP4A `Q8-g32` + Fused `Q4_K` Gate+Up+SwiGLU + Row-FP8 TC):** `1× / 2×` AR **`13.07` / `24.94 tok/s`** (`1.91×` TP2 scaling, `64/64` bit-exact rank0 == rank1), `1× / 2×` Cold PF **`1,942.3` (`M=2048`) / `3,808.9 tok/s` (`M=4096`, `1.96×` scaling)**, `1×` N-gram SpecDec **`42.78 tok/s`** (`3.27×`, `23/23` `0-ULP` exact).
    * **`EXL3 4.0bpw` (Native Compressed GPU `.trellis` + Zero-SMEM Register-Only `BITS2={6,7,8,12,16}` + Precomputed FP8 `d_fp8_sw`, `15.51 GB` 1× / `9.64 GB` 2×, `18.2×` faster load & `3.35×` less VRAM vs CPU BF16):** `1× / 2×` AR **`11.73` / `19.50 tok/s`** (`64/64` bit-exact rank0 == rank1), `1× / 2×` Cold PF **`1,782.5` (`M=2048`) / `3,587.8 tok/s` (`M=4096`, `2.01×` scaling)**, `1×` N-gram SpecDec **`19.85 tok/s`** (`19/19` `0-ULP` exact).
  - **Multi-Family Native GGUF Upgrades (`1× GB10`):**
    * **`LFM2.5-8B-A1B-Q4_K_M.gguf` (Hybrid ShortConv + 32-Expert MoE, `5.08 GB`):** `1×` AR **`151.21 tok/s`** (single-quant fused `Q4_K` Gate+Up+SwiGLU), `1×` Cold PF `M=2048` **`3,666.2 tok/s`** (`558.6 ms` = **`16.46×` speedup** over `222.7 tok/s` via Expert-Grouped FP8 TC Prefill!), `1×` SpecDec **`155.55 tok/s`** (`20/22` exact).
    * **`Nanbeige4.2-3B-Q4_K_M.gguf` (Looped `num_loops=2` = 44 eff. layers, `3.18 GB` BF16 embed):** `1×` AR **`47.77 tok/s`** (`95.54 tok/s` per 22L pass, `1.58×` over scalar), `1×` Cold PF `M=2048` **`4,736.0 tok/s`** (`9,472 tok/s` per 22L pass).
  - **`4×` Switchless 2-Hop RoCEv2 Ring & Cluster Subsystems:** `4×` RoCE selftest (`16.69 us` 4 KiB, `38.15 GB/s` wire, `0` errors), `4×` Vision broadcast (`14.97 ms`, 4 ranks bit-exact), `4×` continuous batching (`B=4/8/16 = 109.03 / 165.97 / 223.00 tok/s`), `4×` SSD Prefix Cache (`ttft=28.53 ms`, `15.6×`, `parity=PASS`), `118 GiB` Engram NVMe (`0.00 MiB` page cache) vs VRAM (`542.8×` speedup, `0` diffs), plus Frontier Hybrids (`spark_hybrids_verify` `FINAL_STATUS=PASS`: `Ling-3.3` KDA Ozaki 3-Pass, `DSpark`, `Hy4.1` Super-iHC + Engram, `NVFP4`, `JANGT-1.0b`, `27L Native ViT`).
- **NVIDIA Blackwell Workstation & Datacenter (`sm_120a` RTX PRO 6000 & `sm_103a` DGX Station GB300, `40e50b1`):**
  - **`1,223 / 1,223` multi-arch compilations** (`sm_100a;103a;103f;120a`) at `0` warnings, `0 B` stack frame, `0 B` spills; **`20 / 20` `be_blackwell_verify` PASS on BOTH GPUs**:
    * RTX PRO 6000 (`sm_120a`, 96 GiB GDDR7): `192 MiB` `split5` PDL BF16 GEMV **`127.01 us` (`1,585.8 GB/s` = `88.5%` peak GDDR7)**, compact 4-bit Affine LM head `M=4` **`69.38 us` vs `172.22 us` (`2.48×`)**, zero-sync strided MoE **`196.10 us` vs `530.82 us` (`2.71×`)**, hardware **`MXFP8 QMMA.SF` `99.6 TF/s`** & **`NVFP4 OMMA.SF` `144.7 TF/s`**, 9-launch PDL Graph **`38.11 us` (`256/256` `0-ULP` AR == MTP)**.
    * DGX Station GB300 (`sm_103a`, HBM3e): zero-copy `M_PAD=8`, `split5` PDL GEMV **`5,108 GB/s`** co-resident, 2-launch ping-pong `mHC` (`39.36 us`), 1-wave `router_topk_plan8` (`23.26 us`), zero-sync strided MoE (`119.36 us`), Split-KV SDPA (`61.92 us`), Q8 sparse QSA gather (`40.77 us`), 2-phase TC WY GDN (`930.88 us @ T=4097`), zero-sync VRAM PLE (`80.10 us`), 9-launch PDL Graph (`68.58 us`, `256/256` `0-ULP`).
- **Pure Blood Workspace (`v0.0.28`):** `blood check` PASS, `blood lint` **`0` findings**, `blood test --show-output` **`134/134` PASS**, `blood build bloodengine.cli.main` PASS, and `be_family_matrix_test` (`-Wall -Wextra -Werror`) **100% PASS** (`29/29` GGUF INT8-NAX lattice + Mamba-2 Granite-4/Falcon-H1/NormBeforeGate).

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
