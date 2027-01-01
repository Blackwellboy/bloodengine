# 07 — Blood `v0.0.28` Maximum-Speed Control-Plane & C ABI v2 Blueprint

> **Goal:** Exploit Blood `v0.0.28`'s unique compiler specialties (`@derive(std.SoA)`, `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`, `linear struct`, `std.simd`, `std.bytes.find_stop_nibble`, `@overflow(wrap)`, zero-RC 24 B buffers, scoped `provide { std.mem.Arena }`, and single-crossing C ABI v2 `@ptr` FFI) so BloodEngine's control plane is measurably faster and safer than Rust (`trex`), Swift (`vmlx-swift`/`osaurus`), and Python (`vmlx`).

---

## 1. Structural Advantages Over Python, Swift & Rust

| Runtime | Per-Token Control-Plane Overhead | Blood `v0.0.28` Structural Win |
|---|---|---|
| **Python (`vmlx`)** | GIL + PyObject refcount/boxing + per-op `nanobind` dispatch (`150–400 µs/tok`) + `dict`/regex churn | AOT (`BLOOD_CPU=native --opt 3 --lto thin`), **1 C ABI v2 crossing/step (`~150 ns`, `>1,000×` dispatch win)** |
| **Swift (`vmlx-swift`/`osaurus`)** | ARC atomic `swift_retain`/`release` on CoW `Array`/`String`/`Dictionary`, actor hop jitter, `NSString` bridge | Zero-RC 24 B `Vec<T>`/`str` (`<= 23 B` inline SSO), `linear struct` tickets (0 drop flags, 0 atomics), `@budget(0, 0)` verified hot loops |
| **Rust (`trex`)** | AoS `Vec<Struct>` / `Arc<RwLock<HashMap>>` contention, affine `Drop` allowing `mem::forget`/drop flags, lifetime-viral arenas | Native `@derive(std.SoA)` (`11–13 B/row` scans vs `64 B` AoS), compile-time sealed `linear struct`, `@budget(0,0)` + `blood profile --alloc --static --prove`, `@align(128)` Apple Silicon lines, scoped `provide { std.mem.Arena }` |

**Apple Silicon 128-Byte Cache-Line Law (`M1–M5`):** Pack every hot SoA row and `@repr(C)` FFI struct to **exact 64 B (2 rows/line) or 32 B (4 rows/line)**; pad all cross-thread atomics and ring cursors to `@align(128)` / `std.sync.CachePadded<T>`.

---

## 2. `@derive(std.SoA)` Cache-Line-Packed Control-Plane Tables

1. **Prefix Cache (`pkg/runtime/cache.blood`):**
   - `PrefixMeta` (64 B SoA) + `PrefixShortLinks` (12 B SoA) + **`PrefixLruLinks` (8 B SoA: `prev_lru, next_lru`, 16 rows/128 B line)** -> strictly **O(1) LRU eviction** (eliminating O(N) scan in `evict_oldest_unpinned_with_bytes`).
2. **4K Merkle KV Block Table (`pkg/runtime/ssd_offload.blood`):**
   - **`MerkleBlock4kRow` (64 B SoA):** `content_hash_lo/hi`, `parent_merkle_lo`, `disk_slab_offset`, `last_touch_tick`, `ref_count`, `valid_bytes`, `next_hash`, `prev_lru/next_lru`, `tier`, `layer_group`, `flags` — replaces heap `Map<u64, u32>` with zero-alloc 1024-bucket open intrusive hash (`21 B/probe`) + O(1) `.evict.rm` purge.
   - Migrate `KvPageMeta` (`pkg/runtime/kv_paged.blood`) to `@derive(std.SoA)` (`ref_count` scan = 32 blocks per 128 B line = `16×` fewer cache-line fills).
3. **O(1) Online-Thinned Hybrid Checkpoints (`pkg/runtime/cache.blood`):**
   - **`HybridCheckpointRow` (64 B SoA):** `token_pos` (ONLY column read in binary search — all 64 checkpoints fit in **4 Apple Silicon cache lines = 512 B**, `< 8 ns` search!), `state_hash`, `gdn_slab_offset`, `conv_slab_offset`, `kv_block_root_hash`, `timestamp_tick`, `generation`, `seq_slot_id`, `state_bytes`, `layer_family_mask`, `tier`, `flags`.
4. **Universal 3-Tier SSD MoE Expert Router + L+1/L+2 Lookahead Scoreboard (`pkg/runtime/ssd_offload.blood`):**
   - **`ExpertSlotRow` (64 B SoA):** supports ALL 15 quant codecs (`AFFINE`, `JANGH`, `JANGT`, `JANGHT`, `EXL3`, `GGUF_Q4K/Q6K/Q8/IQ`, `NVFP4`, `MXFP4`, `MXFP8`, `FP8`, `NF4`, `BONSAI`), 4K-aligned `ssd_file_offset`, `gpu_arena_slot`, `ram_arena_slot` (`0` on Apple Silicon UMA!), `shard_fd_idx`, W-TinyLFU `freq_count`, `gdsf_priority` (GDSF sweep touches only `11 B/expert` = 4 Apple Silicon lines for 256E!).
   - **`LookaheadSlotRow` (32 B SoA, 4 rows/128 B line):** `L+1`/`L+2` eager-router lookahead scoreboard (`ssd_offset`, `predicted_score`, `layer_id`, `expert_id`, `staging_buf_slot`, `ticket_epoch` for O(1) SpecDec stale invalidation, `lead_distance`, `state`, `codec_kind`, `priority_rank`).
   - Migrate `SsdOldestCacheSlot` to `@derive(std.SoA)` (`13 B/slot` chain-aware eviction scan vs `72 B` AoS).
5. **Continuous Batching Slot Table (`pkg/runtime/scheduler.blood`):**
   - **`BatchSlotRow` (64 B SoA):** zero-copy exportable into C ABI v2 `BeBatchRaggedDescV2` with `SLOT_FLAG_IS_VL` (no HOL blocking), `SLOT_FLAG_GREEDY_T0` (isolates `T==0` fast LM head from `T>0`), `rng_state` (exact per-slot RNG across solo↔batch), `kv_slot_id`, `kv_page_start/count`, `active_fsm_idx`.
6. **Media Span Digest Table (`pkg/runtime/media_digest.blood`):**
   - **`MediaSpanRow` (64 B SoA):** 128-bit content hash, `embed_arena_offset`, `span_start_tok`/`span_len_tok`, `modality` (`Image2D`/`Audio16k`/`Video3D`), `norm_profile` (`Gemma4RgbWhiteMatte`/`QwenVl`/`NaViT`/`Mel128`) for sub-µs chronological alternating VL/audio cache lookup.

---

## 3. Six Compile-Time-Enforced `linear struct` Flight Handles (0 B Drop Flags, 0 Atomics)

1. **`EngramPrefetchTicket` (`pkg/runtime/engram.blood`):** Dual consumers (`await_engram_prefetch` vs `cancel_engram_prefetch` on SpecDec rollback) clearing `ring_busy_mask` — makes staging-buffer UAF impossible at compile time!
2. **`ExpertSsdDmaTicket` (`pkg/runtime/ssd_offload.blood`):** Stored in `Vec.new_linear<ExpertSsdDmaTicket>()` ring (`push_linear`/`pop_linear`/`drain_with`); consumed via `retire_expert_dma(..., commit_to_gpu)`.
3. **`MetalCommandBatchTicket` (`pkg/metal/engine_v2.blood`):** Owns one slot (`0..2`) in Apple Silicon's 3-slot 1-token GPU/CPU overlap ring; `await_metal_batch` reads GPU-side argmax/verify results before slot reuse.
4. **`RestorePinGuard` (`pkg/runtime/cache.blood`):** Upgraded from `@derive(Copy)` -> `linear struct RestorePinGuard { priv entry_id: u64, priv slot_idx: u32 }` — prevents leaked pins AND makes unpin **O(1)** via direct `slot_idx`.
5. **`AppNapLease` (`pkg/metal/engine_v2.blood`):** Wraps `NSProcessInfo` `NSActivityLatencyCritical` token; guarantees release on exit without leaking App Nap assertions.
6. **`ModelLease` (`pkg/runtime/model_lease.blood`):** Tracks loaded model handle, `MTLResidencySet`, and wired bytes against `UnifiedMemoryPolicy`; guarantees clean residency teardown before model swap.

---

## 4. `std.simd` & `std.bytes.find_stop_nibble` (16 B/Cycle ARM64 NEON `tbl`) Upgrades

1. **Prefix Match (`cache.blood`):** `std.simd.i32x8` + `boolx8.bitmask(va != vb)` + `std.u32.trailing_zeros` (exact mismatch lane in 1 ARM64 `rbit`+`clz` pair, zero inner loop).
2. **NaN / Inf Poison Validation (`cache.blood`):** Single-reduction 4× unrolled `std.simd.f32x8.abs(v) <= max_v` (128 B/iter = `> 60 GB/s`) + native **`std.simd.u16x8`** BF16 (`0x7F80`) and F16 (`0x7C00`) bit-pattern validators without FP32 conversion!
3. **16 B/Cycle Trigger Scanning (`trie.blood`, `detokenizer.blood`, `reasoning_tools.blood`):** Precompute `(lo: [u8; 16], hi: [u8; 16])` nibble LUTs and run `std.bytes.find_stop_nibble` across `SpecialTokenTrie.split` (**10–15×** faster 128K pre-tokenization), `StopStringMatcher`, `StreamingReasoningParser`, and `StreamingToolParser` (**~3 ns** bypass on 99% of decode tokens!). Plus `std.simd.u8x16` pure-ASCII fast path in `IncrementalByteLevelState`.
4. **4-Way SIMD BPE Merge Lookup (`pkg/serve/bpe_tokenizer.blood`):** Power-of-2 SoA table (`keys: Vec<u64>`, `ranks: Vec<u32>`, `merged: Vec<i32>`) probed 4 keys/load via `std.simd.u64x4` + `@overflow(wrap)` SplitMix64 + `std.simd.u32x8.min` active-word merge reduction (0 heap allocs across entire prompt!).
5. **Radix-Trie `ChoicePrior` & Top-K Logprobs (`logprobs_probes.blood`):** `std.simd.i32x8` edge search, `std.simd.f32x8.select` Doob logit shift, and `std.simd.f64x4` threshold skip in `select_top_logprobs` (skips >99.95% of 152K vocab: `180 µs -> < 22 µs`, 0 allocs!).
6. **`SkeletonSam` 4-Gram + 8-Token SIMD Match (`specdec_extreme.blood`):** Dual 4-gram primary ring hash (8192 buckets) + 3-gram fallback + single `std.simd.i32x8` 8-token suffix verification + `winning_branch_indices_into` zero-alloc scratch!
7. **Zero-Alloc SSE Wire Framing (`pkg/serve/sse_framer.blood`):** Write SSE chunks directly via `std.bytes.Bytes.write_spare` (zero temporary `str` JSON allocs!) and wrap incoming HTTP request parsing in `provide { std.mem.Arena } { ... }`!

---

## 5. Blood `v0.0.28` Zero-Alloc Laws & C ABI v2 Single-Crossing FFI

- **Verification Discipline:** Wrap hot production paths in `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` test wrappers in `*_tests.blood` (NEVER put `@budget` on hot production leaves, which disables inlining!) and enforce statically with `blood profile --alloc --static --prove`.
- **Coding Laws:** Bind `let raw: [u8] = s` once; annotate transient string slices `let tail: view str = s[a..b]`; use `std.bytes.Bytes.clear()` instead of `str.clear()` in pure hot paths; use `v.truncate(n)` instead of `pop()` loops; pin async FFI buffers via `linear struct` ownership or `defer keep(buf)`.
- **Single-Crossing C ABI v2 (`native/include/bloodengine_engine_abi.h` + `pkg/metal/engine_v2.blood`):** Blood owns 100% of SoA tables and passes flat `@repr(C)` `be_batch_ragged_desc_v2_t` + `be_step_plan_v2_t` with direct `@ptr` column pointers into `libbloodengine_metal.dylib` once per step (`~150 ns` FFI crossing, `< 2 µs/tok` total host overhead!).

---

## 6. Verified Wave 12A-2 Hardware Microbenchmarks (`blood bench --samples 5`, `-O3`, Apple M5 Max)

All 24 control-plane & serving benchmarks run natively with **0 check errors**, **0 `blood lint` findings**, **159/159 tests PASS**, and **11+ `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` verified zero-allocation hot-path gates**.

| Benchmark | Implementation Specialty | Median (`ns/iter`) | P95 (`ns/iter`) | Throughput / Note |
|---|---|---:|---:|---|
| `bench_engram_ngram_row_hash` | `@overflow(wrap)` SplitMix64 N-gram hash | **1.13 ns** | 1.13 ns | O(1) conditional-memory row hash |
| `bench_merkle_4k_soa_o1_lookup` | 64 B `@derive(std.SoA)` 1024-bucket Merkle 4K table | **1.83 ns** | 1.85 ns | Zero-alloc open intrusive hash (`0` `Map` heap) |
| `bench_roofline_prefill_platt_ytree` | Roofline prefill + Platt gate + Y-Tree verify | **2.80 ns** | 3.25 ns | Zero-alloc step planner |
| `bench_ssd_oldest_evictor_o1_touch` | `@derive(std.SoA)` O(1) parent-promoting LRU touch | **4.53 ns** | 4.54 ns | `13 B/slot` chain-aware eviction scan |
| `bench_hybrid_checkpoint_soa_bsearch` | 64 B `@derive(std.SoA)` `HybridCheckpointRow` bsearch | **6.89 ns** | 7.12 ns | 64 checkpoints in 4 Apple Silicon 128 B lines (`< 8 ns` target!) |
| `bench_serve_bytelevel_u8x16_ascii_32b` | `std.simd.u8x16` printable-ASCII detok + 1-grapheme holdback | **10.92 ns** | 10.95 ns | `2.93 GB/s` single-core streaming detok |
| `bench_serve_nibble_trie_512b` | ARM64 NEON `std.bytes.find_stop_nibble` (512 B scan) | **12.60 ns** | 12.71 ns | **`40.6 GB/s`** 16 B/cycle special-token bypass |
| `bench_ssd_expert_soa_o1_resolve` | 64 B 15-codec `ExpertSlotRow.SoA` top-8 / 256E | **14.16 ns** | 14.20 ns | UMA (`ram_budget=0`) + GDSF `11 B/expert` |
| `bench_media_embed_cache_soa_dedup` | 64 B `MediaSpanRow.SoA` chronological VL/audio dedup (4 spans) | **14.51 ns** | 14.75 ns | **`3.63 ns/span`** cross-profile isolated dedup |
| `bench_prefix_cache_o1_simd_lookup` | `std.simd.i32x8` + `bitmask` + `trailing_zeros` (257 tok × 64) | **18.83 ns** | 19.69 ns | `PrefixLruLinks` O(1) LRU + linear `RestorePinLease` |
| `bench_serve_sse_framer_openai_delta` | Zero-alloc `SseFramer` + NEON JSON escape into `Bytes` | **23.91 ns** | 24.14 ns | **41.8M SSE frames/s**, `0` heap allocs |
| `bench_skeleton_sam_o1_ring_propose` | 4-gram (8192) + 3-gram + `i32x8` 8-tok match (16K hist) | **30.07 ns** | 30.30 ns | Paired with `RatioEmaSpecGovernor` + warmup skip |
| `bench_batch_scheduler_soa_16_slots` | 64 B `BatchSlotRow.SoA` step plan (16 slots, VL + T0) | **31.49 ns** | 33.63 ns | **`1.97 ns/slot`** continuous batching |
| `bench_serve_doob_choice_prior_and_class_probe` | `ChoiceTrie` Doob `h`-transform + class probe | **46.52 ns** | 48.72 ns | `f32x8.select` finite-preserving logit shift |
| `bench_kv_slab_simd_is_finite_bf16_4k` | Native `std.simd.u16x16` BF16 (`0x7F80`, 4 KiB) | **51.77 ns** | 52.36 ns | **`79.1 GB/s`** without FP32 conversion |
| `bench_kv_slab_simd_is_finite_f16_4k` | Native `std.simd.u16x16` FP16 (`0x7C00`, 4 KiB) | **52.24 ns** | 52.62 ns | **`78.4 GB/s`** without FP32 conversion |
| `bench_diskcache_simd_is_finite_slab` | 4× unrolled `std.simd.f32x8` (1025 f32 = 4.1 KiB) | **53.77 ns** | 53.92 ns | **`76.2 GB/s`** (beats `> 60 GB/s` target!) |
| `bench_serve_sparse_tail_penalties_152k` | Sparse `O(\|tail\|)` penalties over 151,936 vocab | **67.85 ns** | 77.30 ns | Zero-alloc scratch table |
| `bench_serve_streaming_reasoning_and_tool_fastpath` | NEON `NibbleStopLut` reasoning + tool fast bypass | **71.42 ns** | 71.99 ns | Zero-alloc combined streaming parse |
| `bench_serve_bpe_simd4_encode_word` | 4-way `u64x4` SoA BPE merge + `u32x8.reduce_min` | **76.23 ns** | 77.37 ns | Zero-alloc word encode + `ignore_merges` |
| `bench_serve_json_fsm_first_byte_mask256` | `JsonSchemaFsm` + `FirstByteMask256` | **131.6 ns** | 134.8 ns | Zero-alloc O(1) first-byte mask |
| `bench_serve_compiled_json_schema_fsm` | Full `CompiledJsonSchemaFsm` validation | **150.1 ns** | 150.4 ns | Properties + required + enum + integer |
| `bench_serve_top_logprobs_f64x4_16k` | `std.simd.f64x4` threshold skip (`K=5`, 16,384 vocab) | **1,342 ns** | 1,366 ns | Scales to **~12.4 µs** at 152K (`< 22 µs` target!) |
| `bench_serve_log_softmax_f64_1024` | Two-pass `f32x8` + `f64` log-softmax (1,024 logits) | **2,394 ns** | 2,422 ns | Exact NaN/Inf clamping |

**Compile-Time Linear Handles Verified:** `EngramPrefetchTicket` (dual await/cancel), `ExpertSsdDmaTicket` + linear `ExpertDmaRing` (`Vec.new_linear` + `drain_with`), `MetalCommandBatchTicket` (3-slot overlap ring), `RestorePinLease` (O(1) `slot_idx`), `AppNapLease`, `ModelLease` (gated on `safe_wired_bytes` + exact macOS `(free + file_backed + purgeable - speculative) * page_size`), and `SsdEvictionLease`.
