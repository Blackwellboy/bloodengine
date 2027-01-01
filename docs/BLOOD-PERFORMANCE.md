# Blood Language Performance, RAM & Cache Fundamentals

Blood (`v0.0.30+`) provides structural speed, memory, and CPU-cache advantages for an LLM inference engine when written idiomatically. Follow these rules across all `pkg/` modules and revisit the improvement backlog as Blood evolves.

## 1. Memory Layout & Zero-Allocation Hot Paths

- **Zero-RC, zero-GC buffers:** `buf<T>`/`Vec<T>` and `str` are 24-byte unique-ownership headers (`str` stores `<= 23` bytes inline with zero heap allocation); `Box<T>` is 8 bytes. Hot token loops avoid both GC pauses and ARC retain/release atomic traffic.
- **Enforce zero-alloc hot loops with `@budget`:** Wrap hot token-step, scheduler, KV-lookup, trie-scan, and SSE-emit tests in private `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` test functions (never put `@budget` on hot production leaves, as it disables inlining).
- **Scoped scratch arenas & `v0.0.30` borrow/FFI soundness:** Use `provide { std.mem.Arena } { ... }` for per-request or per-step temporary buffers and FFI `CStr` conversions — O(1) bulk teardown, zero allocator lock contention, and compile-time escape checking (`std.ffi.CStr` is a scope-bound arena handle in `v0.0.29+`, and `v0.0.30` statically rejects rebinding a lent local while an inline slot borrow is live or returning an escaping `view buf<T>`). On non-Windows AArch64 targets, `v0.0.30` requires upstream Clang 18+ or Apple Clang 17+.
- **Borrow first, clone last:** Prefer `v[i]`, `v.get_view(i)`, and `m.get_view(k)` over `Vec.get(i)` / `Map.get(k)` (which clone on hit). Reuse `Vec` and `std.bytes.Bytes` across steps via `.clear()` / `.truncate(0)`.
- **Zero-copy byte slicing on `str`:** Repeated `s.byte(i)` on an owned `str` checks SSO vs heap storage on every iteration. Bind `let raw: [u8] = s` once before the loop and index `raw[i]`.
- **Zero-copy parsing & output:** Parse JSON with `std.json.Cursor` (`Field { key_raw: [u8] }`) and binary headers with `std.bytes.Reader`. Build SSE and wire frames in `std.bytes.Bytes` using `push_bytes(slice)` and `write_spare`, transferring ownership via `into_vec` / `into_str` without copying.
- **Byte-slice map keys & HashDoS safety:** Use `Map<Vec<u8>, V>` + `m.index_of_slice(data[a..b])?` for zero-alloc slice lookups. Use `std.SecureMap` for untrusted keys (HTTP headers, API keys, `prompt_cache_key`).

## 2. CPU Cache Locality, SIMD & Overflow Discipline

- **`@derive(std.SoA)`:** Use Structure-of-Arrays for hot entity tables (batch slots, KV page metadata, GDSF expert tables, prefix entries, speculative trees) so scans stay dense in L1/L2 cache.
- **128-byte atomic alignment:** Pad cross-thread atomics and per-worker counters with `@align(128)` or `std.sync.CachePadded<T>` to prevent false sharing on Apple Silicon (128 B lines) and x86-64/ARM64 servers.
- **Fast/cold split:** Mark tiny hot helpers `@inline` and error/cold-setup paths `@cold` + `@inline(never)` to protect CPU instruction cache.
- **Tight arithmetic loops:** Annotate hash, checksum, bitpack, and trellis loops with `@overflow(wrap)` so release builds emit branchless wrap arithmetic while preserving checked overflow everywhere else.
- **Host SIMD:** Use `std.simd.*.load_slice`/`store_slice`, `std.bytes.validate_utf8`, and `std.bytes.find_stop_nibble*` for host tokenization, UTF-8 validation, FSM bitmask intersection, and SSE escaping.

## 3. Linear Types & Async GPU / DMA FFI Safety

- **Zero resource leaks:** Model GPU buffers, Metal arenas, CUDA streams/graphs, RDMA MRs, `io_uring` rings, KV pages, and file descriptors with `linear struct` + `defer`/`errdefer` so the compiler statically proves release on every return and `?` error path.
- **Pin buffers across async native/GPU calls:** Blood drops owned values immediately after their last Blood use, not at block end. An address held by an async Metal command buffer, CUDA stream, `io_uring` SQE, or RDMA transfer must be pinned via `defer keep(buf)` (where `priv fn keep<T>(_v: T) {}`) or held inside a `linear struct` flight handle until hardware completion.
- **Concurrent FFI workers:** Mark thread-safe GPU/native services `shareable extern service` for use inside `std.tasks.PoolTasks` (`par_for_chunks_mut`, `par_map_dynamic`).

## 4. Build Flags, Profiling & Regression Gates

```sh
# Host-tuned release build (default is apple-m1 on macOS / x86-64-v3 on x86-64 Linux)
BLOOD_CPU=native blood build --opt 3 --lto thin bloodengine.cli.main -o ./bloodengine

# Inspect allocations, live heap, remaining bounds/overflow traps, and disassembly
blood profile bloodengine.cli.main --alloc --heap-live
blood profile bloodengine.cli.main --static --prove
blood profile bloodengine.cli.main --fn SpecialTokenTrie --asm

# Lock instruction/allocation/copy baselines (exits 2 on regression)
blood profile bloodengine.cli.main --save baseline
blood profile bloodengine.cli.main --compare baseline
blood bench --hw --save baseline && blood bench --hw --compare baseline
```

## 5. Blood-Specific Speedup Playbook When Porting From C++ / Rust / Swift / Python

When porting inference engines, schedulers, quantizers, KV managers, and serving layers into Blood, apply these Blood-native transformations rather than transcribing idioms verbatim:

| Legacy Runtime Overhead Eliminated | Blood-Native Speedup Pattern in `bloodengine` |
|---|---|
| **Python GIL / interpreter / pybind11 per-op dispatch (`150–400 us/tok`)** | Compile entire request scheduler, prefix trie, KV page allocator, SpecDec controller, and SSE framer to native machine code via `BLOOD_CPU=native --opt 3 --lto thin`. Cross the C/GPU ABI **once per token/step** with flat POD descriptors instead of per-layer Python/C++ bounces. |
| **Swift ARC `objc_retain`/`objc_release` & existential witness tables** | Model tensor views, KV page slots, RoCEv2 descriptors, and SSD slab metadata as `@derive(Copy)` value structs in flat contiguous `Vec<T>` arenas — **zero atomic reference counts, zero heap indirection**. |
| **Heap-allocated LRU maps / `malloc` churn / GC pauses on hot decode** | Use flat index-based intrusive doubly-linked lists (`SsdOldestCachePool` with `u32` `prev`/`next` links + `SSD_SLOT_NONE` sentinel) and enforce **`@budget(max_heap_allocs: 0, max_buffer_copies: 0)`** in tests for every hot decode, scheduler, SpecDec, and SSD eviction step. |
| **Dynamic vtable dispatch (`virtual` / `dyn Trait`) inside layer loops** | Use exhaustive `match` on compact `@derive(Copy, Eq)` enums (`QuantScheme`, `KvPrecision`, `BackendKind`, `SpecLane`) and `@inline` hot leaves + `@cold` error paths so LLVM devirtualizes and packs hot loops into L1 instruction cache. |
| **Checked integer overflow branches in inner hashing/bitpacking loops** | Annotate FNV-1a 64-bit checksums, radix hashes, and bit-unpack helpers with `@overflow(wrap)` so inner loops compile to branchless instructions while keeping checked overflow on all control logic. |
| **Cross-core false sharing on worker/RDMA/SSD counters** | Isolate multi-thread atomics and queue tails with `@align(128)` (matching Apple Silicon 128-byte cache lines and ARM64/x86-64 spatial prefetchers). |
| **Filesystem metadata storms (`unlink` + `open(O_CREAT)`) on SSD cache eviction** | Pair Blood's O(1) `SsdOldestCachePool` with `native/include/be_ssd_cache.h` in-place 4K-aligned NVMe slab recycling (`pwrite` at offset 0 over `F_NOCACHE` on macOS and `O_DIRECT` + `fadvise(DONTNEED)` on Linux). |

## 6. Living Room-for-Improvement Backlog

- [x] Migrate hot tables (`BatchSlotRow`, `ExpertSlotRow`, `PrefixMeta`, `TreeNode`, `SsdOldestCacheSlot`) to `@derive(std.SoA)` and benchmark with `blood bench`.
- [x] Add `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` test wrappers across every hot decode-step & serving control-plane path (`SpecialTokenTrie`, `BpeMergeTable`, `PrefixCachePool`, `SsdExpertManager`, `SsdOldestCachePool`, `BatchScheduler` v1/v2 `plan_next_step_aligned` + `handoff_solo_to_batch` + `collapse_batch_to_solo`, `AdaptiveSpecController`, `AdaptiveDraftWidthController`, `SkeletonSam`, SoA `SpecTree`, and `sampling_params` v2 `DRY` + `XTC` + `TFS` + `typical_p` + `apply_penalties` + `sample_token_pipeline_seeded`).
- [x] Accelerate `SpecialTokenTrie` with a 256-entry inline L1 root byte-dispatch table (`[u32; 256]`), flat contiguous SoA node/edge arrays, and `NibbleStopLut` (`std.bytes.find_byte{,2,3}` / `std.bytes.find_stop_nibble`) SIMD fast-skipping (`61.25 ns` per 4 KiB = `66.9 GB/s` across 32 special tokens!).
- [ ] Add `pkg/verify` finite-state model checking for `BatchScheduler`, `PrefixCachePool`, `SsdOldestCachePool`, and `SsdExpertManager`.
- [ ] Wrap native Metal/CUDA/RDMA/`io_uring` handles in `linear struct` flight objects.
- [ ] Wire `--pgo generate` / `--pgo use` profiles from representative 32K–1M context serving traces.

## 7. Blood `v0.0.30` Toolchain Advantages & Verified Hot-Path Latency

Upgraded workspace pin from `v0.0.28` -> `v0.0.30` with **zero source-code breaking changes** (`blood lint`: `0` findings, `269/269` tests PASS on macOS, `43` `blood bench -O3` control-plane benchmarks):

- **Compile-time `std.ffi.CStr` arena-escape safety:** `std.ffi.CStr` is now a scope-bound reference handle borrowing its enclosing `std.mem.Arena` (`provide { std.mem.Arena } { ... }`), statically preventing C-string dangling pointers across every Metal and CUDA C ABI v2 FFI crossing.
- **Stricter inline-slot & `view_escapes` ownership verification:** Rebinding a lent local while an inline slot borrow is live or returning/storing a `view buf<T>` derived from a lent local is statically rejected at compile time.
- **Scoped multi-package CLI staging & baked constant layout digests:** `blood check`, `blood test`, and `blood build` stage only the target package's dependency closure, keeping iterative rebuilds fast while binding baked constant digests to nominal type layouts.
- **Per-target native FFI linking (`Ffi.links`) & modern AArch64 toolchain floor:** Non-Windows AArch64 builds enforce Apple Clang 17+ (macOS) / Clang 18+ (Linux arm64) aligned with in-process `libLLVM 18+`.
- **Verified Blood `v0.0.30` (`-O3`) Before/After Control-Plane Benchmarks (Apple Silicon, `@budget(0, 0)` hot paths):**

| Benchmark (`blood bench -O3`) | Before Median (`ns/iter`) | After Median (`ns/iter`) | After p95 (`ns/iter`) | Speedup | Key Blood `v0.0.30` Technique |
|---|---:|---:|---:|---:|---|
| `serve.bench_serve_sampling_min_p_4096` | `25,129` | **`1,328.1`** | `1,403.1` | **18.9×** | `f32x8` max-scan + guard-banded `max + ln(min_p)` (`0` vocab `exp`) |
| `serve.bench_serve_sampling_pipeline_4096` | `60,815` | **`3,835.8`** | `3,852.9` | **15.9×** | Compact L1 Top-K pipeline + `f32x8`/`f64x4` SIMD + `@cold` fallbacks |
| `serve.bench_serve_sampling_top_k_4096` | `24,126` | **`3,279.7`** | `3,305.8` | **7.36×** | `f32x8` max-scan + strict `>` threshold-skip heap + SIMD mask |
| `runtime.bench_batch_scheduler_v2_aligned_16_slots` | `60.00` | **`9.81`** | `9.89` | **6.12×** | `u8x16`/`u16x16`/`u32x8` pure-decode SIMD fast path + lazy compact |
| `serve.bench_serve_sampling_xtc_4096` | `31,812` | **`5,252.2`** | `5,270.9` | **6.06×** | `exp_neg_f64x4` `log_z` + `f32x8` `log_z + ln(threshold)` skip |
| `runtime.bench_batch_scheduler_soa_16_slots` | `48.01` | **`9.78`** | `9.94` | **4.91×** | `u8x16`/`u16x16`/`u32x8` pure-decode SIMD fast path (`0.61 ns/slot`) |
| `runtime.bench_spec_tree_winning_branch` | `13.18` | **`2.69`** | `3.05` | **4.90×** | `@derive(std.SoA)` `TreeNode` + `u64.trailing_zeros` bit extraction |
| `serve.bench_serve_sampling_dry_2048` | `1,896.2` | **`424.3`** | `431.8` | **4.47×** | 4× unrolled `i32x8` (128 B/iter) stack-collected suffix-hit scan |
| `serve.bench_serve_sampling_tfs_4096` | `37,335` | **`17,118`** | `18,136` | **2.18×** | Raw logit-space `f32x8` top-`ws_cap` heap + `exp_neg_f64x4` |
| `serve.bench_serve_sampling_typical_p_4096` | `44,794` | **`21,348`** | `21,772` | **2.10×** | Single-pass fused `log_z` + entropy `H = ln(Z) - sum(w·u)/Z` + band-skip |
| `serve.bench_serve_bpe_simd4_encode_word` | `82.98` | **`45.90`** | `48.06` | **1.81×** | Packed `(rank << 6) \| pos` single-reduction `u32x8` + O(1) linked merge |
| `runtime.bench_diskcache_simd_is_finite_slab` | `54.00` | **`30.40`** | `30.44` | **1.78×** | 4× unrolled branchless `u32x8.max(bits & 0x7F800000)` (`135 GB/s`) |
| `serve.bench_serve_nibble_trie_512b` | `12.84` | **`7.76`** | `8.27` | **1.65×** | Inline `[u32; 256]` root jump + flat SoA trie + `find_byte` (`66 GB/s`) |
| `serve.bench_serve_trie_4kb_32_specials` | `97.59` | **`61.25`** | `62.01` | **1.59×** | Inline `[u32; 256]` root jump + `find_byte2` (`66.9 GB/s`, `< 300 ns`) |
| `serve.bench_serve_bpe_encode_64tok` | `949.0` | **`607.9`** | `620.1` | **1.56×** | Packed `(rank << 6) \| pos` 8-way `u32x8` tree min + single-load table |
| `runtime.bench_batch_scheduler_v2_solo_handoff` | `57.40` | **`39.22`** | `43.13` | **1.46×** | Single-check `compact()` + `admit_spec_no_compact` fast handoff |
| `serve.bench_serve_sampling_split_penalties_152k` | `191.0` | **`142.3`** | `167.3` | **1.34×** | Skip redundant gen zero pass + precomputed `inv_rep` + `@overflow(wrap)` |
| `runtime.bench_adaptive_draft_width_controller` | `15.56` | **`11.63`** | `11.80` | **1.34×** | Hoisted `reply_prior`/`row_step` + `observed_pos_len` zero-div tail |
| `runtime.bench_merkle_4k_soa_o1_lookup` | `1.91` | **`1.45`** | `1.55` | **1.32×** | `@overflow(wrap)` + pre-sliced SoA columns in lookup chain |
| `runtime.bench_prefix_cache_o1_simd_lookup` | `19.28` | **`16.21`** | `16.42` | **1.19×** | Unrolled 8-tok hash + 4× `i32x8` prefix scan + `@cold` short fallback |
| `runtime.bench_ssd_expert_soa_o1_resolve` | `14.09` | **`12.06`** | `12.09` | **1.17×** | Precomputed `inv_size_weight` (`fma` vs `fdiv`) + `@cold` promotion |
| `runtime.bench_kv_slab_simd_is_finite_bf16_4k` | `52.16` | **`45.50`** | `46.44` | **1.15×** | 4× unrolled branchless SWAR-in-NEON `u32x8` (`90 GB/s`) |
| `runtime.bench_kv_slab_simd_is_finite_f16_4k` | `52.17` | **`45.54`** | `46.18` | **1.15×** | 4× unrolled branchless SWAR-in-NEON `u32x8` (`90 GB/s`) |
| `serve.bench_serve_sparse_tail_penalties_152k` | `61.21` | **`53.17`** | `63.49` | **1.15×** | Precomputed `inv_rep` (`fmul` vs `fdiv`) + `@overflow(wrap)` |
| `runtime.bench_hybrid_checkpoint_soa_bsearch` | `5.58` | **`4.88`** | `4.98` | **1.14×** | Pre-sliced `token_pos` column + `@overflow(wrap)` bit-shift mid |
| `runtime.bench_ssd_oldest_evictor_o1_touch` | `4.55` | **`4.55`** | `5.16` | **1.00×** | L1 cache floor (`2` hash lookups + `2` intrusive LRU updates) |
| `runtime.bench_uma_memory_guard_ceilings` | `0.81` | **`0.80`** | `0.80` | **1.01×** | Sub-nanosecond two-regime UMA ceiling guard |
| `runtime.bench_engram_ngram_row_hash` | `1.03` | **`1.03`** | `1.03` | **1.00×** | Branchless `@overflow(wrap)` 3-gram conditional-memory row hash |
