# BloodEngine Exhaustive Internal Engineering TODO Backlog

This directory is the canonical, living engineering tracker for `bloodengine` across all three GPU execution engines (Apple Silicon Metal, NVIDIA DGX Spark GB10, NVIDIA Blackwell Datacenter/Workstation), the Blood `v0.0.30+` zero-allocation control plane, SpecDec, multi-turn RAM/SSD caching, and omnimodal (VL, Diffusion, Video, Audio) runtimes.

## Backlog Structure

| File | Scope |
|---|---|
| [00-P0-STABILIZATION.md](./00-P0-STABILIZATION.md) | All verified P0/P1 correctness, silent corruption, ABI, race/deadlock, UAF, and OOB bugs to close first |
| [01-APPLE-SILICON-METAL.md](./01-APPLE-SILICON-METAL.md) | M5 Metal 4.0 NAX (`INT8` `108–116 TOPS`), M1–M4 Metal 3 (`BF_MMA=0`), M5 Ultra (`~26 µs` barrier), 16 GB Mac safety, sync/dispatch collapse, and Apple Silicon megakernels |
| [02-DGX-SPARK-CUDA.md](./02-DGX-SPARK-CUDA.md) | Unified 1×/2×/4× GB10 (`sm_121a`) BF16-pipeline engine, MXFP8/NVFP4/FP8 Tensor Cores (`203–386 TFLOPS`), RoCEv2 TP=2/4 Graphs, DP-Prefill, Certified LM head, `io_uring` Engram |
| [03-BLACKWELL-GB300-RTXPRO.md](./03-BLACKWELL-GB300-RTXPRO.md) | DGX Station GB300 (`sm_103a/f`), B200 (`sm_100a`), RTX PRO 6000 (`sm_120a`), live wiring of Wave S52 PDL megakernels, PCIe Gen5 P2P & NVLink/NVSwitch comms |
| [04-BLOOD-FFI-SERVING-SPECDEC.md](./04-BLOOD-FFI-SERVING-SPECDEC.md) | Versioned C ABI v2 unifying Blood `pkg/` with native GPU libraries, 4-door HTTP/SSE server, BPE tokenizer, compiled JSON Schema FSM, Part 1–4 logprob/Doob hooks, 6-lane SpecDec |
| [05-OMNIMODAL-DIFFUSION-CACHE-MATRIX.md](./05-OMNIMODAL-DIFFUSION-CACHE-MATRIX.md) | Diffusion/Video (`FLUX.2/3`, `Wan 2.1/2.2`, Tiled 2D/3D VAE, `0 B` SRAM NAX FlashAttn, CFG, TeaCache, LoRA), Native VL, Audio ASR, 4K-delta SSD L2 + RAM L1 cache, and Model/Quant Matrix |
| [06-MAC-VMLX-OSAURUS-TREX-MFLUX-PARITY.md](./06-MAC-VMLX-OSAURUS-TREX-MFLUX-PARITY.md) | Exhaustive Mac/Metal/Serving parity checklist against sibling Swift/Python/Rust inference runtimes |
| [06-SPARK-CUDA-FORENSIC-MASTER-BACKLOG.md](./06-SPARK-CUDA-FORENSIC-MASTER-BACKLOG.md) | Complete DGX Spark GB10 CUDA forensic master backlog |
| [07-BLOOD-V028-MAXIMUM-SPEED-BLUEPRINT.md](./07-BLOOD-V028-MAXIMUM-SPEED-BLUEPRINT.md) | Blood zero-alloc SoA/SIMD/@budget control-plane & C ABI v2 maximum-speed blueprint |
| [08-MAC-PARITY-AND-BEYOND-MASTER-BENCHMARKS.md](./08-MAC-PARITY-AND-BEYOND-MASTER-BENCHMARKS.md) | Live Mac M5 NAX & M3.2 master benchmark matrix across families, quants, cache & omnimodal |
| [09-APPLE-SILICON-EXTREME-ROOFLINE-BACKLOG.md](./09-APPLE-SILICON-EXTREME-ROOFLINE-BACKLOG.md) | **Master Extreme Bandwidth (`>=85-92%`), Raw Compute, Lossless SSD Cache/Lookahead, Diffusion/Video/Edit & Blood `v0.0.30+` Roofline Backlog** |

---

## Non-Negotiable Hardware & Verification Invariants

1. **Zero Unwired Claims:** No kernel, codec, or controller counts as complete until wired into the live end-to-end forward/generation path and verified against an FP32/FP64 reference. Never extrapolate unchained microbenchmarks to end-to-end throughput.
2. **Apple Silicon Metal Physics Laws:**
   - `ALLOCA_ARRAY = 0`: Zero dynamically indexed thread-private arrays (`float acc[8]`, `float wv[32]`, `float scores[512]`, `Qreg[8]`, `s_reg[128]`). Use pure SSA register tuples or TG SRAM.
   - `TG SRAM <= 16.0 KiB` (`<= 10.25 KiB` ideal for 3 TGs/core; union-alias non-overlapping K-loop and epilogue buffers).
   - `BK_PAD = BK + 8` on 16-bit tiles (or stride with `gcd(stride, 32) == 1`) for bank-conflict-free TG SRAM loads.
   - `matmul2d_descriptor(..., relaxed_precision = true)` on M5 NAX; verify cooperative-tensor element coordinates via `get_multidimensional_index()`.
   - Gate Metal 4 MPP `matmul2d` strictly to `M >= 32` — **never** mix custom MPP pipelines inside `S = 1..16` decode/verify layer loops (`~60 µs/layer` switch penalty).
   - `BF_MMA = 0` on Apple7/8 (M1/M2): `simdgroup_half8x8 -> float8x8` with power-of-2 dynamic exponent scaling.
   - Exact NAX capability gate: `os_at_least(26, 2) && gpu_gen >= (arch_ends_with('p') ? 18 : 17) && !getenv("BE_EMULATE_NO_NAX")` (excludes `g17p`, handles `g18+`/`g20+`).
   - Zero C++ `[&]` capturing lambdas inside MSL source strings.
3. **NVIDIA Blackwell / Spark CUDA Physics Laws:**
   - `0` compiler warnings, `0 B` stack frame, `0` register spills (`STL`/`LDL`), and `0` odd-UR `LDGSTS` (`desc[UR1/3/5...]`) across `sm_100a;103a;120a;121a` via `scripts/audit_blackwell_sass.py` — **without** global `--use_fast_math`.
   - `BE_PDL_ENTRY()` (`griddepcontrol.wait`) at entry and `BE_PDL_TAIL()` (`griddepcontrol.launch_dependents`) after final writes.
   - Every multi-warp global store participating in CTA arrival counters must call `__threadfence()` **before** `__syncthreads()`.
   - Identical arithmetic & reduction order across `M = 1..16` for strict `0-ULP` AR == SpecDec Verify parity.
4. **Blood Control Plane Laws:**
   - Hot runtime and serving primitives must pass `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`, `blood check --all-errors`, `blood lint` (`0` findings), and `blood test --all-reaching`.

---

## Mandatory 9-Gate Release Verification Matrix

- [ ] **Gate 1 — 0-ULP / FP64 Parity:** Greedy `0-diff` vs FP32/FP64 reference across `M ∈ {1, 2, 7, 16, 32, 64, 512}` (including unaligned `K` & odd sequence lengths `137, 317, 1025, 4097`) + FP64 `Prefill-1024` / `Decode-M1-64` NLL check.
- [ ] **Gate 2 — Non-NAX Metal 3 Gate:** Clean pass + positive speedup under `BE_EMULATE_NO_NAX=1` (M1–M4 compatibility).
- [ ] **Gate 3 — Shader & SASS Hygiene Gate:** Metal (`-Wall -Wextra -Werror`, `ALLOCA_ARRAY=0`, `TG SRAM <= 16 KiB`) + CUDA (`audit_blackwell_sass.py`: `0` warnings, `0` stack, `0` spills, `0` `odd_ur_ldgsts`, `0` `STL`/`LDL`, no `--use_fast_math`).
- [ ] **Gate 4 — Clock-Matched Alternating A/B Gate:** 5 alternating rounds (`A,B,A,B,A`) logging active SM/GPU MHz, power (W), die temperature, and `active_mtu=4096` / `packet_seq_err=0` on RoCEv2.
- [ ] **Gate 5 — Hybrid Long-Context & Multi-Turn Cache Gate:** `32K–128K` NIAH + 5+ tool-call turns on GDN+QSA+PLE, MLA+Engram, and KDA+CSA with `0` NaN/Inf, `0-diff` vs cold prefill, and bounded `phys_footprint`.
- [ ] **Gate 6 — 16 GB Mac Safety Gate:** `9.5–10 GB` model runs under `16 GB` memory ceiling with zero Jetsam kill, zero `iogpu.wired_limit_mb` collapse, and active post-tool-call tip never evicted.
- [ ] **Gate 7 — SpecDec Distribution Gate:** Greedy `0-diff` vs AR AND sampled KL/acceptance parity at `temperature > 0, top_p < 1`; adaptive controller parks & re-probes cleanly on adversarial prompts.
- [ ] **Gate 8 — Diffusion/VAE Memory & Quality Gate:** PSNR/SSIM parity vs BF16 reference at `1024×1024` (FLUX.2) and `81×480×832` (Wan) under bounded Tiled VAE RAM (`< 2 GiB` VAE scratch).
- [ ] **Gate 9 — End-to-End Blood FFI & 4-Door HTTP/SSE Stress Gate:** Concurrent `C = 1/4/8/16`, solo-to-batch handoff, mid-stream disconnects, real JSON Schema FSM, tool calls, streaming reasoning, Part 1–4 probes, and mixed VL+text with `0` leaks.
