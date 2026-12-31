# 03 — NVIDIA Blackwell Datacenter & Workstation (`GB300 / B300 / B200 / RTX PRO 6000`) Backlog

## Target Hardware Profiles

| SKU | Arch | SMs | L2 Cache | Memory & Peak BW | Interconnect |
|---|---|---:|---:|---|---|
| **DGX Station GB300 / B300** | `sm_103a` / `sm_103f` | 152–160 | 128 MiB | 288–512+ GiB HBM3e (**7.16–8.0 TB/s**) | Grace C2C / NVLink |
| **HGX B200** | `sm_100a` | 148 | 128 MiB | 192 GiB HBM3e (**8.0 TB/s**) | NVLink / NVSwitch |
| **RTX PRO 6000 Blackwell** | `sm_120a` | 188 | 96 MiB | **96 GiB GDDR7 (1,792 GB/s)** | PCIe Gen5 x16 BAR1 P2P |

---

## Completed Foundation (`HEAD = 5940e1d` + Wave P0 Fixes)
- [x] `928 / 928` compilations across `sm_103a;103f;100a;120a` at `0` warnings, `0 B` stack frame, `0 B` spills.
- [x] Live GB300 `be_blackwell_verify` **18/18 PASS**:
  - `tcgen05` zero-copy `M_PAD=8` (`0` pad/unpad calls),
  - Non-volatile `ld.global.nc.L1::no_allocate.v4.u32` `split5` GEMV (`5,108 GB/s` co-resident; `6,556+ GB/s` idle target),
  - 2-launch ping-pong `mHC` (`39.36 µs`, `0-ULP`),
  - 1-wave `router_topk_plan8` (`23.26 µs`) + 1-launch `moe_down_combine_plan` (`0-ULP`),
  - Split-KV SDPA (`61.92 µs`) + 8-warp cooperative Q8 sparse QSA gather (`40.77 µs`, `0-ULP`),
  - 2-phase `m16n8k16` TC WY GDN prefill (`930.88 µs @ T=4097`),
  - Zero-sync VRAM PLE (`80.10 µs`),
  - 9-launch zero-cuBLAS PDL Graph `256/256` tokens `0-ULP` AR == MTP (`68.58 µs`).
- [x] Wave P0 Blackwell fixes: per-warp `__threadfence()` before `__syncthreads()`, SMEM OOB guards (`experts`/`routes`/`top_k`/`group_size >= 32`), 6-bit odd-chunk alignment fallback, split `BE_PDL_ENTRY()` wait vs `BE_PDL_TAIL()` launch_dependents, balanced Split-KV partitioning, and removed global `--use_fast_math`.

---

## Remaining Engine 3 Work Items

- [ ] **Wire Wave S52 Megakernels into Unified Live LLM Engine:** Connect `blackwell_kernels.cuh` + `blackwell_tcgen05.cuh` directly into `be_cuda_engine` (eliminating standalone-only verification island) so real checkpoints (BF16, JANGHT, Affine 4/6/8b, NVFP4, MXFP8, GGUF) run live end-to-end on GB300 (`sm_103a`) and RTX PRO 6000 (`sm_120a`).
- [ ] **Eliminate Per-Layer Sync in `blackwell_tcgen05.cuh:282` (`moe_bf16_grouped_fused`):** Remove `cudaStreamSynchronize` inside Path B grouped MoE via GPU-built pointer tables or persistent grouped descriptors.
- [ ] **RTX PRO 6000 (`sm_120a`) Discrete GDDR7 & 96 MiB L2 Tuning:**
  - Separate discrete VRAM vs host-RAM budgets (never assume UMA!).
  - Size L2-striped WY GDN/KDA records to `<= 64 MiB` (exploiting 96 MiB L2 vs GB10's 24 MiB L2).
  - Pinned-RAM + PCIe Gen5 async DMA streaming for SSD/Host-RAM Engram & Strata expert offloading (overlapping H2D copy engine with compute streams).
- [ ] **`blackwell_comm.h` Multi-GPU Interconnects:**
  - **RTX PRO 6000 PCIe Gen5 P2P (`sm_120a`):** Staged BAR1 P2P `AllReduce`, fused `AR + mHC`, and 2-half Copy-Engine overlapped DP-Prefill (`TP=2/4/8`).
  - **HGX B200 / B300 / GB300 NVLink / NVSwitch (`sm_100a`/`sm_103a`):** Native NVLS multicast (`multimem.ld_reduce` / `multimem.st`) fused `AllReduce + Residual + RMSNorm` and sub-microsecond NVLink argmax gather.
- [ ] **B300 / GB300 `tcgen05` Native FP4 & MXFP8 Prefill + Decode:** Extend `blackwell_tcgen05.cuh` with `tcgen05.mma` block-scaled NVFP4 / MXFP8 + `M_PAD=8` zero-copy verify + `0-ULP` Certified Shortlist LM Head for `300+ tok/s` AR and `600–1,000+ tok/s` Native MTP / DFlash2 on idle GB300.
- [ ] **Universal 6-Target Fatbin & SASS Audit:** Enforce `scripts/audit_blackwell_sass.py` (`0` warnings, `0` stack, `0` spills, `0` `odd_ur_ldgsts`, `0` `STL`/`LDL`) across `sm_100a;103a;103f;120a;121a`.
