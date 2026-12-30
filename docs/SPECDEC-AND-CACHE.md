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
