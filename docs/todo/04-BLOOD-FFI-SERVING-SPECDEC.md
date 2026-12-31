# 04 — Blood Control Plane, Single-Source FFI Unification, 4-Door Serving & 6-Lane SpecDec Backlog

## Architectural Goal: Single Source of Truth (Zero Disconnected Islands)

Blood (`v0.0.28`, AOT LLVM `-O3`, `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`, `1.2–132 ns/op` hot paths) owns the **entire control plane** — request scheduling, continuous batching, prefix/SSD cache indexing, SpecDec adaptive control, tokenizer & chat templates, compiled JSON Schema FSM, streaming reasoning/tool parsers, Part 1–4 logprob probes & Doob priors, and the 4-door HTTP/SSE server — while thin linkable native GPU libraries (`libbloodengine_metal.dylib`, `libbloodengine_cuda_spark.so`, `libbloodengine_cuda_blackwell.so`) execute zero-sync tensor batches across one versioned C ABI.

---

## A. Unified Versioned Engine C ABI v2 (`native/include/bloodengine_engine_abi.h`)
- [ ] **Create Canonical `bloodengine_engine_abi.h` v2:** Single header shared by `native/metal/`, `native/cuda/spark/`, `native/cuda/blackwell/`, `pkg/metal/native/`, `pkg/cuda_spark/native/`, and `pkg/cuda_blackwell/native/` (delete duplicate struct mirrors!). Every option/stats struct begins with `uint32_t struct_size; uint32_t abi_version;`.
- [ ] **Refactor Standalone Metal Binaries into Libraries:** Convert `native/metal/metal_engine.mm`, `metal_diffusion.mm`, and `metal_audio.mm` into linkable `libbloodengine_metal` entry points (retaining thin CLI wrappers for standalone benching), removing the 0%-wired island gap.
- [ ] **Wire Blood Runtime Controllers to Native Step/Prefill FFI:**
  - `pkg/runtime/scheduler.blood` (`ContinuousBatchScheduler`: solo SpecDec -> `<110 ms` handoff to `B=2..32` CUDA-graphed/batched decode with non-blocking per-job token pipes & single batched LM head).
  - `pkg/runtime/cache.blood` + `kv_paged.blood` (Paged KV pool + COW `ParkedPrefixPool` + `<0.5 ms` `PromptReplayAnchor` + multi-turn `SavedChat`).
  - `pkg/runtime/specdec.blood` + `specdec_extreme.blood` (Rule-0 adaptive controller + `CostPrior` + `PlattConfidenceGate` + `YTreeTop2Fork` + `SkeletonSam`).
  - `pkg/runtime/ssd_offload.blood` + `engram.blood` (O(1) GDSF SSD expert manager `--moe-ssd-pct` + layer `L+1` lookahead + async Engram/PLE prefetch tickets).
  - `pkg/formats/detect.blood` + header-only `safetensors.blood` / `gguf.blood` (zero full-file `Fs.read` OOM!).

## B. Production 4-Door HTTP/1.1 + SSE Server, Native Tokenizer & Chat Templates
- [ ] **Native BPE / SentencePiece / Tiktoken Tokenizer & Detokenizer:** Wire `pkg/serve/trie.blood` (`O(N)` `SpecialTokenTrie`) + `tokenizer.json` / GGUF vocab loader + incremental UTF-8 streaming detokenizer (zero replacement-char glitches across multi-byte codepoints).
- [ ] **Incremental Chat-Template Renderer:** Render new tool/user turns incrementally without re-templating the full conversation history before prefix-cache lookup.
- [ ] **Live 4-Door HTTP/1.1 + SSE Server:**
  - `POST /v1/chat/completions` (OpenAI chunk-0 `role: "assistant"`, `stream_options.include_usage`, `finish_reason: null` on intermediate deltas, `logprobs`/`top_logprobs`, `logit_bias`, `seed`, `response_format`, `tools`, `parallel_tool_calls`, `reasoning_effort`).
  - `POST/GET/DELETE /v1/responses` (stateful `previous_response_id` with full turn/tool/visible-suffix reconciliation).
  - `POST /v1/messages` (Anthropic Messages API: `thinking` blocks, zero-arg `"" -> "{}"` tool input normalization, event-typed SSE framing).
  - `POST /v1/completions`, `POST /api/chat` (Ollama compat), `GET /health`, `GET /metrics`, and read-only `POST /v1/probes/{next-token,choice}`.
- [ ] **Strict HTTP 400 Parameter Validation (`pkg/serve/sampling_params.blood`):** Enforce finite `temperature`, positive `f64 -> f32` subnormal underflow rejection, `0 < top_p <= 1`, `0 <= min_p <= 1`, `top_k >= -1`, `[-2, 2]` presence/frequency penalties, `repetition_penalty > 0`, `top_logprobs <= 20`, `n == 1`, `max_completion_tokens` precedence, `logit_bias` bounds, and `O(V log K)` exact top-`K` sampling (no high-ID truncation) + GPU radix top-k/top-p/penalties.

## C. 14-Syntax Reasoning, Streaming Tools, Compiled JSON Schema & Part 1–4 Probes
- [ ] **14-Syntax Streaming Reasoning & Tool Parsers (`pkg/serve/reasoning_tools.blood`):**
  - Maintain `O(1)` `scan_cursor` (zero `O(N^2)` rescan on 60 KB tool args), JSON-aware Llama3 `;` splitter, enforced `ReasoningEffort` `token_budget`, tools-inside-reasoning suppression, post-`</think>` stop-sequence holdback, `parallel_tool_calls: false` cap without dropping post-tool visible text, doubled-open-tag recovery, and zero-alloc `feed_bytes_into` fast path.
- [ ] **Real Compiled JSON Schema FSM (`pkg/serve/json_fsm.blood`):**
  - Strict RFC-8259 number/escape/comma transitions (fixed `'.'` mask contradiction in `ExpectValue`).
  - Arena-compiled `SchemaNode` (`properties`, `required_mask`, `additionalProperties: false`, `enum <= 1024`, `anyOf <= 128`, `type`, `items`), `O(1)` 256-bit `FirstByteMask256`, `ws_run <= 16` cap, and complete `ScopedFsmCheckpoint` SpecDec rollback (including `ring`, `ring_len`, `cand_name`) under `@budget(max_heap_allocs: 0)`.
- [ ] **Part 1–4 Logprobs, Probes & Doob `h`-Transform `ChoicePrior` (`pkg/serve/logprobs_probes.blood`):**
  - Exact two-pass `f64` log-softmax (fix `+Inf` handling), 4-door channel-isolated `logprobs`/`top_logprobs`, read-only next-token class mass probes (`ToolCallStart`, `ReasoningStart`, `EndOfTurn`, target sets), permutation-invariant radix-trie multi-token choice scorer, and streaming Doob `h`-transform `ChoicePrior` without a 61 MB `[N*V]` allocation.

## D. Extreme 6-Lane Speculative Decoding (Metal + CUDA Unified)
- [ ] **Auto-Detect Priority Chain:** `DFlash2 > DFly2 / DSpark > LiLiCorr > Native MTP > Eagle-3 > SkeletonSam` (wire `--draft-dir` and `--draft-k` on both Metal and CUDA).
- [ ] **Native Drafter Implementations:**
  - `DFlash2` 5-layer block-diffusion drafter (Muse-Glimmer, GLM-5.4, Qwen4) on both CUDA and Metal (`200–400+ tok/s` on M5 Max, `118–158+ tok/s` on Spark!).
  - `DFly2.1` inline zero-KV INT4-g32 drafter with Cauchy-Schwarz pruned `lc_out` (`Hy4.1`).
  - `DSpark` 3-layer drafter + Platt confidence gate + `Y-Tree` Top-2 fork (`DeepSeek-V4.1`, `Ling-3.3`).
  - `Native MTP` (58-tensor `mtp.*` heads on `Qwen4-35B-A3B` / `DeepSeek`).
  - `O(1)` 4-gram intrusive ring `SkeletonSam` (bounded collision probe counter; delete `O(N)` CPU linear scans!).
- [ ] **Rule-0 Adaptive Controller & Zero-Copy Verify:**
  - Remove hardcoded `depth <= 7 / 15` caps; drive dynamically via `CostPrior` `U(R)` unique-expert verify bandwidth model (`factor = 1.18`, Q4 head `1.12`).
  - Periodic re-probe unparking from `parked_in_ar = true`; shrink/park whenever `spec_tok_s < 0.96 * ar_tok_s` regardless of EMA.
  - Disable `row_exact` outside greedy Native MTP (`+22.8%` win); implement GPU-resident acceptance + lossless coupled sampling (`temperature > 0`) + O(1) GPU KV & recurrent SSM checkpoint rollback (zero 64 MB CPU `memcpy`, zero replay forward pass!).
