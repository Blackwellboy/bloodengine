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

- Migrate hot tables (`RequestSlot`, `ExpertSlot`, `PrefixEntry`, `TreeNode`, `SsdOldestCacheSlot`) to `@derive(std.SoA)` and benchmark with `blood bench --hw`.
- Add `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` test wrappers across every hot decode-step path (done for `BatchScheduler`, `AdaptiveSpecController`, and `SsdOldestCachePool`; extend to `PrefixCachePool`, `SpecialTokenTrie`, and `SsdExpertManager`).
- Accelerate `SpecialTokenTrie` with a 256-entry root dispatch table + `std.bytes.find_stop_nibble` fast-skipping over non-special bytes.
- Add `pkg/verify` finite-state model checking for `BatchScheduler`, `PrefixCachePool`, `SsdOldestCachePool`, and `SsdExpertManager`.
- Wrap native Metal/CUDA/RDMA/`io_uring` handles in `linear struct` flight objects.
- Wire `--pgo generate` / `--pgo use` profiles from representative 32K–1M context serving traces.

## 7. Blood `v0.0.30` Toolchain Advantages & Verified Hot-Path Latency

Upgraded workspace pin from `v0.0.28` -> `v0.0.30` with **zero source-code breaking changes** (`blood rewrite --to 0.0.30 --from 0.0.28`: `0` files modified, `0` lint findings, `237/237` tests PASS):

- **Compile-time `std.ffi.CStr` arena-escape safety:** `std.ffi.CStr` is now a scope-bound reference handle borrowing its enclosing `std.mem.Arena` (`provide { std.mem.Arena } { ... }`), statically preventing C-string dangling pointers across every Metal and CUDA C ABI v2 FFI crossing.
- **Stricter inline-slot & `view_escapes` ownership verification:** Rebinding a lent local while an inline slot borrow is live or returning/storing a `view buf<T>` derived from a lent local is statically rejected at compile time.
- **Scoped multi-package CLI staging & baked constant layout digests:** `blood check`, `blood test`, and `blood build` stage only the target package's dependency closure, keeping iterative rebuilds fast while binding baked constant digests to nominal type layouts.
- **Per-target native FFI linking (`Ffi.links`) & modern AArch64 toolchain floor:** Non-Windows AArch64 builds enforce Apple Clang 17+ (macOS) / Clang 18+ (Linux arm64) aligned with in-process `libLLVM 18+`.
- **Verified `v0.0.30` (`-O3`) hot-path control-plane latencies (Apple Silicon):**
  - `UmaMemoryGuard` ceilings: `0.79 ns/iter` (down from `1.01 ns`)
  - `Engram` n-gram row hash: `1.02 ns/iter`
  - `Merkle` 4K SoA O(1) lookup: `1.89 ns/iter`
  - `SsdOldestCachePool` O(1) touch: `4.45 ns/iter`
  - `AdaptiveDraftWidthController`: `16.41 ns/iter` (down from `17.98 ns`)
  - `BatchScheduler` SoA 16-slot step: `46.49 ns/iter`
  - `Leaf-first DAG` prefix eviction: `82.37 ns/iter` (down from `91.25 ns`)
