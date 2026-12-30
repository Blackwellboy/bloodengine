# Speculative Decoding, Native State & Prefix Cache Contracts

## Rule-0 Adaptive Speculative Decoding (`pkg/runtime/specdec.blood`)

1. **Strict Auto-Detect Priority:**
   `DFlash2 > DFly2 > DSpark > LiLiCorr > Native MTP > Eagle-3 > SkeletonSam`
2. **Rule 0 (No Hard Draft Depth Caps):**
   - `AdaptiveSpecController` exclusively governs draft depth and verify width at runtime based on live measured acceptance and verify cycle time relative to the measured AR step rate.
   - Bundle stamps (`recommended_num_drafts`, `block_size`, tuning sidecars) may only seed the starting depth. They may never cap the ladder or force a fixed width.
   - Only an explicit diagnostic override (`pinned_depth`) may fix depth.
3. **Exact Target Verification & Zero-Drift Parity:**
   - Greedy output under every speculative lane must be token-identical (0-ULP) to Pure AR (`--spec off`).
   - Verification kernels must share weight decode across all `R` verify rows (`row_exact`) rather than looping `R` independent AR passes.
   - Feature tap contracts (`TapPoint`) are explicit and checked before execution: `DFlash2` consumes block outputs pre-norm, `DSpark` consumes layer inputs post-lookup, `GLM/Loop` consumes expanded mHC stream means, and `Native MTP`/`Eagle-3` consume final post-norm hidden states.
4. **Zero-Ramp Prewarm:**
   - On proposer load, capture CUDA Graphs / warm Metal PSOs across AR + every lane verify rung and seed the adaptive cost prior with zero persistent KV allocation so Request #1 starts at steady-state speed.
5. **Exact Rollback Across All Native State Kinds:**
   - Logical KV truncation alone is invalid on recurrent or sliding-window architectures.
   - `SeqStatePlan.can_rollback_exact` requires valid recurrent snapshots (`GDN`/`KDA`/`Mamba-2` single-pre-snapshot register replay) and exact sliding-window buffer retention before committing or rolling back speculative branches.

## Default KV Cache Policy (`pkg/runtime/kv_policy.blood`)

- **Apple Silicon Metal (`M1–M5 Ultra`):** Defaults to **`Q8_0` (`INT8` KV)** — `~48%` KV RAM reduction with zero-dequant Q8 attention tiles (verified live via `be_metal_q8_kv_sdpa_verify`), switching automatically to `FP4Paged` for compressed MLA checkpoints or honoring explicit user precision pins.
- **NVIDIA CUDA (`DGX Spark`, `DGX Station GB300`, `B300`, `RTX PRO 6000`):** Defaults to **`FP8 E4M3`** (Direct-FP8 FlashMMA, `0 B` KV16 scratch, `~48%` VRAM reduction) unless a faster or more lossless mode applies:
  - `FP4Paged` for compressed MLA (`890 B/tok`, `~906 MiB` @ 1M tokens)
  - Exact lossless **`BF16`** (`ΔNLL = 0.0`) on `DCP >= 4` looped sparse KV (`<= 256K`)
  - Native checkpoint-calibrated `FP8 E4M3` (`ModelOpt` / `compressed-tensors`)
  - Word-packed **`TQ4`** on `CompactAuto` GB10 GQA `>= 16K`

## Strata-Class 3-Tier SSD Expert Offloading & MFlashKV 4K-Delta Cache (`pkg/runtime/ssd_offload.blood`)

- **3-Tier Expert Placement (`GpuHot <- HostRam <- SsdCold`):** Uses **W-TinyLFU frequency decay + GDSF priority eviction** (never plain LRU, which thrashes cyclic MoE layers), detects `>= 75%` full-layer sequential cold sweeps, and tracks zero-host-sync `gpu_resolve` hits (`<= 128` routes).
- **MFlashKV 4K-Block Delta Prefix Cache:** Content-addresses 4096-byte KV blocks via FNV-1a checksums (`plan_4k_delta_blocks`) so multi-turn agent prefix extensions store/restore only newly appended tail blocks.

## Prefix Caching & Native State (`pkg/runtime/cache.blood`, `pkg/runtime/state.blood`)

- **Unpadded Logical Boundaries:** Restored KV/state logical lengths must match the exact matched token count — never rounded up to a page/block/chunk size. Every test suite validates odd, unaligned boundaries (`137`, `317`, `1025`, `4097` tokens) on partial hits (shared prefix + divergent suffix) as well as exact full replays.
- **Zero-Collision Isolation:** Prefix cache lookups key on `(model_identity, cache_salt_hash, media_content_hash, token_sequence)` so multimodal prompts with identical text and different images or different tenant cache keys never collide.
- **Multi-Tier Storage:**
  - **L1 GPU/UMA RAM:** In-place slot adoption + copy-on-write sharing (`ParkedPrefixPool`) + exact 100% prompt replay (`< 2 ms` TTFT at 32K).
  - **L2 Host RAM (Discrete Blackwell / DGX Station):** High-capacity DDR5 / Grace LPDDR5X HiCache KV pool.
  - **L2/L3 Pure-SSD 4K-Block Delta (`MFlashKV` / `io_uring` `O_DIRECT`):** Atomic writes, checksum verification, zero OS page-cache bloat, and non-finite quarantine on numerical faults.

## 4-Door Serving Parity (`pkg/serve`)

All four API surfaces share one normalized request pipeline, `O(N)` `SpecialTokenTrie` special-token scanner, compiled JSON Schema FSM (auto-activating after `</think>`), and single-pass SSE framing:
- `POST /v1/chat/completions`
- `POST /v1/responses` (stateful `previous_response_id` + `GET`/`DELETE`)
- `POST /v1/completions`
- `POST /v1/messages` (Anthropic Messages + `stop_sequence` + `cache_control`)
