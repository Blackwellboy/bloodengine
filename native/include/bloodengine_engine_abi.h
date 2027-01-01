/*
 * bloodengine_engine_abi.h — Canonical Single-Crossing C11 Engine ABI v2 for BloodEngine.
 *
 * Exact `@repr(C)` binary counterpart to `pkg/metal/engine_v2.blood` and
 * `pkg/runtime/scheduler.blood` / `pkg/runtime/ssd_offload.blood`:
 *   - Blood owns 100% of `@derive(std.SoA)` control-plane tables (`BatchSlotRow.SoA`,
 *     `ExpertSlotRow.SoA`, `LookaheadSlotRow.SoA`, `MerkleBlock4kRow.SoA`)
 *   - Native GPU engines (Apple Silicon Metal 3 / Metal 4 NAX, CUDA Spark GB10, CUDA Blackwell)
 *     are invoked ONCE per decode/prefill step across a single ~150 ns C ABI v2 crossing.
 *   - Every hot descriptor is exact 64 B (2 per Apple Silicon 128 B cache line) or 32 B
 *     (4 per 128 B line) with zero implicit C struct padding holes.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_ENGINE_ABI_H
#define BLOODENGINE_ENGINE_ABI_H

#include <stddef.h>
#include <stdint.h>

#include "bloodengine_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BLOODENGINE_ABI_V2 2u

/* Continuous-batching slot flags (matches pkg/runtime/scheduler.blood) */
#define BE_SLOT_FLAG_IS_VL          (1u << 0)
#define BE_SLOT_FLAG_GREEDY_T0      (1u << 1)
#define BE_SLOT_FLAG_SPECDEC_ACTIVE (1u << 2)
#define BE_SLOT_FLAG_HAS_FSM        (1u << 3)

/* Step submission flags */
#define BE_STEP_FLAG_OVERLAP_RING   (1u << 0)
#define BE_STEP_FLAG_ENABLE_NAX     (1u << 1)
#define BE_STEP_FLAG_CAPTURE_GRAPH  (1u << 2)
#define BE_STEP_FLAG_RETURN_LOGPROBS (1u << 3)

/* Universal 15-codec quant format IDs (matches pkg/runtime/ssd_offload.blood) */
#define BE_CODEC_AFFINE    0u
#define BE_CODEC_JANGH     1u
#define BE_CODEC_JANGT     2u
#define BE_CODEC_JANGHT    3u
#define BE_CODEC_EXL3      4u
#define BE_CODEC_GGUF_Q4K  5u
#define BE_CODEC_GGUF_Q6K  6u
#define BE_CODEC_GGUF_Q8   7u
#define BE_CODEC_GGUF_IQ   8u
#define BE_CODEC_NVFP4     9u
#define BE_CODEC_MXFP4     10u
#define BE_CODEC_MXFP8     11u
#define BE_CODEC_FP8       12u
#define BE_CODEC_NF4       13u
#define BE_CODEC_BONSAI    14u

/* Opaque native engine handle and linear flight/activity tokens */
typedef struct be_engine_v2_s be_engine_v2_t;
typedef uint64_t be_flight_ticket_v2_t;
typedef uint64_t be_app_nap_token_t;

/*
 * Single-crossing ragged batch descriptor (exact 64 B, zero padding holes).
 * Binary-identical to `bloodengine.metal.BeBatchRaggedDescV2`.
 */
typedef struct be_batch_ragged_desc_v2_t {
    uint32_t abi_version;
    uint32_t active_slots;
    uint32_t prefill_slots;
    uint32_t decode_slots;
    uint32_t total_prefill_tokens;
    uint32_t greedy_t0_slots;
    uint32_t vl_prefill_slots;
    uint32_t flags;
    uint64_t request_ids_ptr;
    uint64_t kv_page_starts_ptr;
    uint64_t kv_page_counts_ptr;
    uint64_t rng_states_ptr;
} be_batch_ragged_desc_v2_t;

/*
 * Single-crossing step execution plan / GPU completion summary (exact 64 B, zero padding holes).
 * Binary-identical to `bloodengine.metal.BeStepPlanV2`.
 */
typedef struct be_step_plan_v2_t {
    uint64_t step_seq;
    double   gpu_elapsed_us;
    uint64_t scratch_bytes_used;
    uint64_t kv_bytes_resident;
    uint32_t ring_slot;
    uint32_t emitted_tokens;
    int32_t  argmax_token_id;
    uint32_t verify_accepted;
    int32_t  status_code;
    uint32_t flags;
    uint32_t reserved0;
    uint32_t reserved1;
} be_step_plan_v2_t;

/*
 * Extended step result envelope carrying output token/logprob buffer addresses and residency
 * telemetry back to Blood's control plane (exact 64 B, zero padding holes).
 */
typedef struct be_step_result_v2_t {
    uint64_t step_seq;
    double   gpu_elapsed_us;
    uint64_t out_tokens_ptr;
    uint64_t out_logprobs_ptr;
    uint64_t resident_kv_bytes;
    int32_t  status_code;
    uint32_t ring_slot;
    uint32_t emitted_count;
    uint32_t specdec_accepted;
    uint32_t active_batch_slots;
    uint32_t flags;
} be_step_result_v2_t;

/*
 * Async SSD -> GPU MoE expert DMA submission descriptor (exact 32 B, 4 per 128 B line).
 * Matches Blood `linear struct ExpertSsdDmaTicket` and `LookaheadSlotRow`.
 */
typedef struct be_expert_dma_desc_v2_t {
    uint64_t ssd_offset;
    uint64_t byte_size;
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t staging_slot;
    uint16_t ticket_epoch_lo;
    uint8_t  codec_kind;
    uint8_t  shard_fd_idx;
} be_expert_dma_desc_v2_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(be_batch_ragged_desc_v2_t) == 64u, "be_batch_ragged_desc_v2_t must be 64 B");
_Static_assert(sizeof(be_step_plan_v2_t) == 64u, "be_step_plan_v2_t must be 64 B");
_Static_assert(sizeof(be_step_result_v2_t) == 64u, "be_step_result_v2_t must be 64 B");
_Static_assert(sizeof(be_expert_dma_desc_v2_t) == 32u, "be_expert_dma_desc_v2_t must be 32 B");
#endif

/* Query compiled native engine ABI version (must equal BLOODENGINE_ABI_V2). */
uint32_t be_engine_v2_abi_version(void);

/* Create and destroy a native v2 engine instance for the selected backend. */
int32_t be_engine_v2_create(
    uint32_t backend_kind,
    const char *model_dir,
    uint32_t max_context,
    uint32_t max_batch,
    be_engine_v2_t **out_engine
);
void be_engine_v2_destroy(be_engine_v2_t *engine);

/*
 * Single-crossing 3-slot GPU/CPU overlap ring submission and await.
 * `be_engine_v2_submit_step` enqueues the entire ragged batch into `ring_slot` (0..2) and returns
 * a monotonic `out_ticket`; `be_engine_v2_await_step` waits on `ticket` and fills `out_plan` / `out_result`.
 */
int32_t be_engine_v2_submit_step(
    be_engine_v2_t *engine,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    be_flight_ticket_v2_t *out_ticket
);

int32_t be_engine_v2_await_step(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result
);

/*
 * Async zero-page-cache (`F_NOCACHE` / `io_uring O_DIRECT`) MoE expert DMA submission & retirement.
 * Passing `commit_to_gpu == 0` cancels a stale SpecDec lookahead transfer without committing weights.
 */
int32_t be_engine_v2_submit_expert_dma(
    be_engine_v2_t *engine,
    const be_expert_dma_desc_v2_t *desc,
    be_flight_ticket_v2_t *out_dma_ticket
);

int32_t be_engine_v2_retire_expert_dma(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t dma_ticket,
    uint32_t commit_to_gpu
);

/*
 * macOS `NSProcessInfo` `NSActivityLatencyCritical` App Nap assertion helpers
 * matching Blood's compile-time `linear struct AppNapLease`.
 */
be_app_nap_token_t be_app_nap_begin_v2(const char *reason_utf8);
void be_app_nap_end_v2(be_app_nap_token_t token);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_ENGINE_ABI_H */
