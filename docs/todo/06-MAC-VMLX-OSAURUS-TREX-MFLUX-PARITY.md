# 06 — Apple Silicon Mac Exhaustive Parity Backlog (`vmlx` + `vmlx-swift` + `osaurus` + `trex` + `mflux` Nov–Dec 2026 Audit)

> **Scope:** Strictly Apple Silicon Mac (`native/metal/*`, `native/common/*`, `native/include/*`, `pkg/serve/*`, `pkg/runtime/*`, `pkg/metal/*`). Zero CUDA file edits. Every item traces directly to merged PRs/commits from Nov 1 – Dec 31, 2026 across `vmlx`, `vmlx-swift`, `osaurus`, `trex`, `jangq`, `mlx`, and `mflux 0.18–0.23`.

---

## Wave 12A — Blood Serving Control Plane, Tokenizer Streaming Delta, 25+ Parsers, 5-Door Protocol & 16 GB/MFlashKV Runtime (`pkg/serve/*`, `pkg/runtime/*`)

### Tokenizer Streaming Delta & Stop Sequences (`pkg/serve/detokenizer.blood`)
- [x] `IncrementalByteLevelState`: O(1)/token RFC-3629 UTF-8 byte validator, 1-grapheme holdback (not 24-char stall), `U+FFFD` / ZWJ (`0x200D`) / unpaired regional indicator (`0x1F1E6..=0x1F1FF`) / high-surrogate deferral (`osaurus#3610`).
- [x] Generic BPE/SentencePiece prefix-diff streaming detokenizer with 24-char trailing holdback, **`new_len < prev_len` shrink guard** (for `clean_up_tokenization_spaces`), and `is_decoding_boundary` compaction (eliminates `O(N^2)` re-decode).
- [x] Exact vocab presence probe (`id != unk_id && id_to_token(id) == token`, `osaurus#3907`).
- [x] Standalone post-tool `StopStringMatcher` (`stop_first_bytes`, earliest match, **token-cap `max_tokens` flush** `osaurus#3511`, **Harmony `<|end|>` EOS suppression** when `<|channel|>`, `<|message|>`, `<|return|>` exist & `eos_token_ids` omits `<|end|>`, under-declared EOS merge, DSV4 partial EOS text fallback).
- [x] Fail-closed `IncrementalBPEPrefixCache` (delimiter self-verification + 1:1 byte-count anchor parity, `osaurus#3610`).

### Reasoning & Tool-Call Streaming Parsers (`pkg/serve/reasoning_tools.blood`)
- [x] Fix `Gemma4Thought` delimiters (`<|channel>thought\n...<channel|>` + `\u{2B55}thought\n`), `ErnieThink` (`<ernie:think>`), `HunYuanThink` (`<think:opensource>` + `could_grow_into_longer_spelling` prefix holdback!).
- [x] Switch `auto_detect_reasoning_syntax` to **explicit allowlist returning `Option<ReasoningSyntax>`** (explicitly excluding `deepseekocr`, `deepseekvlv2`, `zaya1vl`, `apertus` 1.0 — `osaurus#3746`, `vmlx-swift#875`).
- [x] Add all missing reasoning syntaxes: `MuseGlimmer` (`to=self<|message|>`, `to=user<|message|>`, `<|eom|>`, `consumes_recipient_headers` holding partial `to=<tool><|message|>` — `vmlx-swift#959`, `osaurus#3836/#3956`), `MiniMaxM3` (`<mm:think>`), `InklingChannels` (5-state router), `K2Horizon` (`<ifm|think*>`), `Mistral4` (`[THINK]`), `Apertus1p5` (`<|inner_prefix|>`), `Ergo` (`<ctrl1>..<ctrl2>`), `Ripple`, `MiniCPM5`.
- [x] Support interleaved multi-block reasoning, `strip_stray_tags`, **backtick-quoted `` `</think>` `` streaming lookbehind** (`jangq#126`), literal `<think>` inside `<tool_call>`/`<function name>` protection, `for_prompt` (`last_opener > last_closer`), **EOS provisional-reasoning-summary clearing** (`vmlx#454`), `unclosed_reasoning` propagation (`osaurus#3573`), and exact per-token `reasoning_tokens_emitted`.
- [x] Replace naive `find_from` tag slicing in `StreamingToolParser` with **nesting-aware & quote-aware structural scanner**; fix Qwen & GLM4/Spark2.5 trailing-newline preservation (`vmlx#453`, `vmlx-swift#772`); pass tool schema for **schema-first XML coercion + `argument_order` preservation** (`osaurus#3567/#3568`, `vmlx#425/#427/#449`); **per-call non-finite `NaN`/`Infinity` rejection without dropping valid sibling calls** (`vmlx#455`); `strip_only`, `orphan_strip_tags`, name canonicalization, `outside_open_json_object` guard, and quote-safe JSON repair (`vmlx#446/#447`).
- [x] Add all missing tool syntaxes: `ATEM`, `DSML` & `DSMLv41` (all-or-nothing canonical envelope), `Gemma3`/`Gemma4` (`<|tool_call>call:...<|"|>`), `MiniMaxM3` (`]<]minimax[>[`), `KimiK2`, `Hunyuan`, `Mistral` V7/V11/V13, `Inkling`, `LFM2`, `MiniCPM5`, `ZAYA`, `ERNIE 5.5`, `Ergo` (`<ctrl3..4>`), `Harmony` `to=functions.name code{}`, and Qwen3.6/3.8 doubled-wrapper XML (`unbalanced_fallback="outer"`).

### 5-Door Protocol, API Params & Validation (`pkg/serve/protocol.blood`, `sampling_params.blood`)
- [x] Fix `OpenAiUsage` to emit nested `prompt_tokens_details: { cached_tokens }` & `completion_tokens_details: { reasoning_tokens }` (omitted when 0), add `created`, `system_fingerprint`, `prefix_hash`, chunk-0 vs arg-delta `OpenAiToolCallDeltaItem` (`omit_empty` on `name` & `type`, NEVER empty placeholder `{"name":"","arguments":""}` — `vmlx#434`), `: ping\n\n` keepalive.
- [x] Full **Anthropic `/v1/messages` SSE writer** (`AnthropicUsage.split`, `thinking_delta`/`signature_delta`, `#3842` empty `input_json_delta` fallback, `adaptive -> Auto`, sticky `stop_reason="tool_use"` — `vmlx#428/#432`).
- [x] Full **OpenAI `/v1/responses` SSE writer** (monotonic `sequence_number`, `output_item.added/done`, `reasoning_summary_text.delta`, `function_call_arguments.delta`, `incomplete_details: {reason, recoverable, recovery_action}` — `vmlx#435/#452`).
- [x] **Ollama `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings` NDJSON writers** (nanosecond durations, `truncate=false` 400, legacy `embedding` — `vmlx#433/#440/#441`, `osaurus#3669`).
- [x] **`/v1/embeddings`** (`base64` LE f32 + `dimensions` L2 renorm), **`/v1/rerank`** (strict 400 validation), **4-door typed error envelopes** (`400`/`413 prompt_too_long`/`422 tool_choice`/`499`/`503 empty_tool_task`), **`DeclaredReasoningEffort`** bundle validation, **`ToolChoiceContract` + `#3316` prefix-preserving `ToolChoiceConstraint`**, raw-byte JSON Schema preflight + `strictWire` (`osaurus#3669`), `#3577` image-URL SSRF scheme blocking, `temperature <= 2.0`, `timeout > 0`, `speed ∈ (0, 4.0]`, `context_derived_output_tokens`, and `MiniMax H3` / `Krea` media validators.

### Runtime 16 GB Wired-Limit, MFlashKV & O(1) Checkpoint Policies (`pkg/runtime/*`)
- [x] `<= 25 GiB` unified-memory allocator policy (`kv_growth_max_increment` `512/2048/16384`, `keep_cache_in_ram` `512M/1G`, tight-unwired CB cap `2 GiB / 2 in-flight`, `release_memory_pressure_caches`).
- [x] `chain_id` conversation-chain SSD protection + `derived_conversation_chain_id`, `CanonicalChatCacheBoundaries` (`stable`, `pre_final_user`, `history_ladder`), two-phase `.evict.rm` off-lock eviction plan + 4K `kv_blocks` purge, `PersistedChainDigest` (`MAX_DEPTH=64`), DeepSeek Metal native FP16 KV policy exception (`osaurus#3818`), and `O(1)` online-thinned hybrid checkpoint ladder (`retire()`, `trex 20ae9be55`).

---

## Wave 12B — MFLUX Multi-Family & Multi-Quant (`INT8`/`FP8`/`Block-FP8`/`MXFP4`/`NVFP4`/`NF4`/`Q2..Q8`/`F16`) Metal Diffusion (`native/metal/metal_diffusion.mm`)

- [ ] **Phase 0 Core Speedups & Multi-Quant:**
  - Activate 1-pass / row-INT8 M5 NAX GEMM (`119 TOPS`) across `WK_AFFINE`, `WK_FP8`, `WK_FP8_BLK128`, `WK_MXFP4`, `WK_NVFP4`, `WK_NF4` (replacing 2-pass FP16 58 TFLOPS path -> `1.6–2.0×` faster).
  - Add `HD=256` & `HD=64` M5 NAX FlashAttention (`<= 10 KiB`, `0` alloca, key-valid mask) + `be_diff_rope_half_tab` (`rotate_half`).
  - Fix `U8` + `.weight_scale` FP8 loader bug (`ideogram-4-mflux-8bit`); fix `weight_kind_str` (`MFLUX-Q2..Q8`); add `--requant q2|q3|q4|q5|q6|q8|int8|fp8|mxfp4|nvfp4`; add native `WK_F16`, FP8 Block-128 (`weight_scale_inv`), `WK_MXFP4`, `WK_NVFP4`, `WK_NF4` (BNB), unfused runtime LoRA (`--lora`), and raised-cosine tiled VAE (encode + decode).
- [ ] **Multi-Family MFLUX Models (Live M5 Max + Metal 3 Verified):**
  - Parameterized **FLUX.2** (`klein-4B`, `klein-9B`, `klein-9b-kv` KV-cached edit, `base`, `dev`) + parameterized Qwen3/Mistral/Llama TE.
  - **`Z-Image` / `Z-Image-Turbo`** (S3-DiT + 16-ch `Flux1VAE` + Qwen3-4B 36L tap `[-2]`, CFG=0 contract).
  - **`FLUX.1`** (`schnell`/`dev`/`Kontext` + `T5-XXL` + `CLIP-L` + `Flux1VAE`).
  - **`FLUX.3-Image-Klein`** (5 parallel mode + 28 single + flow-map dual timestep + 4D RoPE + 8-tap Qwen3-4B + `Flux2VAE`).
  - **`Ideogram 4`** (`HD=256` NAX FA + `U8` FP8 fix + 13-tap Qwen3-8B + interleaved MRoPE + `Flux2VAE`).
  - **`Qwen-Image` / `Qwen-Image-Edit`** (60 double blocks + centered 3D RoPE + norm-preserving CFG + Qwen2.5-VL TE + `WanVAE3D` `T=1`).
  - **`ERNIE-Image-Turbo`** (36 single blocks + shared global AdaLN + RMSNorm + GeGLU + `rotate_half` 3D RoPE + Mistral-3B TE + `Flux2VAE`).
  - Parameterized **`Wan 2.1`** (`1.3B`/`14B`) + `TeaCache` + Dual-Batch CFG.

---

## Wave 12C — Core LLM Metal Megakernels, QSA, Tq4/FP8 KV, KDA-WY, Quant Fixes & 16 GB Safety (`native/metal/metal_engine.mm`, `metal_nax_int8.h`, `metal_gguf_fp4.h`, `metal_mla_frontier.h`, `metal_dflash2.h`, `metal_mtp.h`, `be_ssd_cache.h`)

- [ ] **P0 Quant, Arithmetic & Safety Fixes:**
  - Fix FP8 `[128,128]` non-divisible edge-block bug (`metal_engine.mm:5566`, `jangq#99`) + add `F8_E5M2` (`jangq#172`).
  - Extend `JANGT` bitrates (`1.00..4.00 bpw` by `0.25`, `jangq v2.7.0`); load all 5 PLE shard prefixes (`vmlx-swift#874`) + `ngram_embedding.weight_scale` (`vmlx#442`); enforce `K=(wpr*32)/bits`; fix bare `exp()` -> `metal::precise::exp()` in `metal_dflash2.h`; clamp `[-65504, 65504]` on M3 `h8x8`; INT8 NAX group-sum overflow safety (`osaurus-ai/mlx#86`); audit `int32`/`int16` overflows in SDPA/MoE; add `< 1 µs` prompt bounds & `M,N,K>0` dispatch guards + `newBufferWithLength` nil-check/retry (`vmlx-swift#862/#960`).
  - Gate `MTLResidencySet` on `safe_wired_ceiling`, add closed-loop `AdaptivePrefillChunker` (`1.60s` NAX / `0.75s` M3) + `split_submit`, `HostBytes` (`mmap`/`munmap >= 1 MiB`), and `NSProcessInfo` `AppNapGuard`.
- [ ] **Core Metal Megakernels (M5 NAX + M1–M4 Metal 3):**
  - Un-stub `--kv-cache int8|tq4|fp8|bf16`: Native **`Tq4` KV cache** (H32 1-launch inverse `be_m_kv_dequant_tq4_pair` -> Tier-A NAX FA + contiguous `stride=1` `float2` decode w/ `<= 256` split-K cap) + Native **`FP8 E4M3` KV cache**.
  - Head-Dim-Split **`sdpa_nax_bdv`** (`WM=2×WN=2`, `6.25 KiB`, `0 B` alloca) + Metal 3 **`sdpa_q8_mma`** (`simdgroup_half8x8 -> float8x8`, `<= 12.6 KiB`, inline tree-mask) + Fixed-Block 0-ULP **`sdpa_q8_flash`** (`<= 128` splits for 1M ctx, 10M YaRN).
  - **Qwen4 `QSA` Sparse Block Attention (`indexer_budget=2048`)** + Single-Pass Register-Cached **GDN `conv1d+SiLU+QKNorm`** (`0 B` TG, `0` barriers) + In-Kernel GDN `ChunkedNax` Recurrent Checkpoints.
  - **Chunked WY `BT=64` KDA Prefill + Zero-Copy KDA `stateOnly` Rollback + `bailingPostSilu` Clamped SwiGLU**.
  - **3-Bit `JANGHDedupVerify` Parity Fix** (closes `Flint-40B` `BeBakerSam` `diff=19`), **128-Thread Metal 3 `JANGH` `32×64` Inline-H32**, **Zero-`gateY` Cooperative INT8 NAX**, **`EXL3` INT8 NAX**, **`gguf_verify16` (`BM=16` `Q4_K/Q6_K/Q8_0`)**, and **`M=5..16` Q8 Multi-Row Verify**.
  - **GPU Lossless Sampled SpecDec (`Top-128` certified `spec_sample` for `T > 0`) + Wide `[8,16,32]` DFlash2 Lattice Tree + 2-Tier Draft Vocab + Native MTP `.lastRowOnly`/`.kvCacheOnly`**.
  - **MFlashKV 4K-Block Content-Addressed Delta SSD Cache** + SWA `window-1+64` compact persistence + O(1) online-thinned hybrid checkpoints + off-lock `.evict.rm` eviction (`be_ssd_cache.h` & `metal_engine.mm`).

---

## Wave 12D/12E — Frontier Model Families, Omnimodal Towers, Decision `D3.1-nano` & Live FFI + 5-Door HTTP/SSE Server

- [ ] **Frontier LLM & Omnimodal Towers (`native/metal/`):** `Raptor-0.7` (`spark2_5`), `Inkling-2-Mini` (`inkling2_loop_text` + `LoopCD`), `MiniCPM-o 5.5` (Whisper-Medium 24L audio + NaViT raster vision + canvas M-RoPE + `<unk>` scatter + DSpark), `Gemma-4` Vision Tower (RGB8 + white matte + LN `1e-5`), `MiMo-V2-Flash` (virtual softmax sinks), `GLM-5.3/5.4`, `DeepSeek-V4.1` Sinkhorn-Knopp mHC + wired PCG64/Lemire SSD Engram (`mincore` 32-lane `pread`), real `metal_dfly2.h` (`Hy4.1` DFly2.1) & `metal_dspark.h`, `MiniMax-M3.1` per-KV-group MSA, `Ergo` (`ReLU²` MoE), `Mamba-2` (`Granite-4`/`Falcon-H1`/`Nemotron-H`), `JANGTQ`/`.qbits`, 3D MoE `NVFP4`/`Block-FP8`/`MXFP8`, and universal `--expert-offload` SSD MoE %.
- [ ] **System One Decision Models (`metal_decision.mm`):** `D3.1-nano`, `Nemotron 3.5 Decision`, `Clef`/`Clef 2` (`prefix_bidir`, `readout.safetensors`, `D3Box` 128-bin R4 IoU, StateOnce prefix reuse, multi-question packing) + `AIguardPII` (`Qwen3ForTokenClassification`).
- [ ] **Live FFI Bridge + 5-Door HTTP/SSE Server:** Link `libbloodengine_metal.dylib` with `pkg/serve/*` + `pkg/runtime/*`, native BPE/SPM/GGUF tokenizer + `RenderMemo` incremental chat template renderer, and live `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/completions`, `/api/*`, `/v1/embeddings`, `/v1/rerank`, `/v1/probes/*`, `/v1/audio/*`, `/v1/images/*`, `/v1/videos/*` parity suite.
