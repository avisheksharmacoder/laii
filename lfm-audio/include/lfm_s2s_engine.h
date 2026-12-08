#ifndef LFM_S2S_ENGINE_H
#define LFM_S2S_ENGINE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lfm_audio_common.h"
#include "lfm_depth_fsm.h"
#include "lfm_rt_pipeline.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * 1. Text-Backbone Adapter Contract (Plugs in Any Existing LFM2/LFM3 Engine)
 * -------------------------------------------------------------------------- */

typedef struct {
    /** Reset backbone KV and ShortConv caches for a fresh conversation. */
    lfm_status_t (*reset)(void *bb_ctx);

    /** Feed 1 discrete text token ID through the backbone (out_hidden / out_logits nullable). */
    lfm_status_t (*forward_token)(
        void     *bb_ctx,
        uint32_t  token_id,
        float    *out_hidden,
        float    *out_logits);

    /** Feed n_tokens continuous [backbone_dim] embeddings through the backbone. */
    lfm_status_t (*forward_embd)(
        void        *bb_ctx,
        const float *embd,
        uint32_t     n_tokens,
        float       *out_hidden,
        float       *out_logits);
} lfm_backbone_vtbl_t;

typedef struct {
    const lfm_backbone_vtbl_t *vtbl;
    void                      *ctx;             /* Opaque pointer to text engine */
    uint32_t                   backbone_dim;    /* 2048 for LFM3-Audio-2B */
    uint32_t                   text_vocab_size; /* 65536 / 128000 */
} lfm_backbone_adapter_t;

/** Canonical entry point for injecting continuous audio or summed codebook embeddings. */
static inline lfm_status_t lfm3_forward_embd(
    const lfm_backbone_adapter_t *bb,
    const float                  *embd,
    uint32_t                      n_tokens,
    float                        *out_hidden,
    float                        *out_logits) {
    if (!bb || !bb->vtbl || !bb->vtbl->forward_embd || (n_tokens > 0U && !embd)) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (n_tokens == 0U) {
        return LFM_AUDIO_OK;
    }
    return bb->vtbl->forward_embd(bb->ctx, embd, n_tokens, out_hidden, out_logits);
}

/* --------------------------------------------------------------------------
 * 2. Zero-Malloc Top-K / Top-P / Repetition-Penalty Sampler & S2S Engine
 * -------------------------------------------------------------------------- */

typedef struct {
    float    val; /* Logit during Top-K selection, exp weight during Top-P truncation */
    uint32_t id;
} lfm_sample_cand_t;

typedef void (*lfm_s2s_text_cb)(void *user_ctx, uint32_t token_id);
typedef void (*lfm_s2s_audio_cb)(void *user_ctx, const uint16_t codes[LFM3_FSQ_CODEBOOKS], bool is_eos);

typedef struct {
    uint32_t         tok_text_end;         /* Default: LFM3_TOK_TEXT_END (125014) */
    uint32_t         tok_im_end;           /* Default: LFM3_TOK_IM_END (124900) */
    uint16_t         code_audio_end;       /* Default: LFM3_AUDIO_EOS_CODE (2016) */
    float            text_temperature;     /* <= 0.0f for deterministic greedy argmax */
    uint32_t         text_top_k;           /* 0 = disabled; >0 keeps top-K highest logits */
    float            text_top_p;           /* <=0.0f or >=1.0f = disabled; (0,1) nucleus */
    float            repeat_penalty;       /* <=1.0f = disabled; e.g. 1.15f penalizes repeats */
    uint32_t         repeat_last_n;        /* Window size (0 -> 64 when repeat_penalty > 1.0f) */
    float            audio_temperature;    /* <= 0.0f for deterministic greedy MaskGIT */
    uint64_t         rng_seed;             /* Deterministic seed for sampling */
    uint32_t         max_prefill_batch;    /* Max audio tokens per batched lfm3_forward_embd (0 -> 8) */
    uint32_t         backpressure_wait_us; /* Sleep interval in run_turn when ring_codes full (0 -> 1000) */
    lfm_s2s_text_cb  on_text_token;        /* Optional streaming text observer */
    lfm_s2s_audio_cb on_audio_frame;       /* Optional streaming FSQ observer */
    void            *cb_user_ctx;
} lfm_s2s_cfg_t;

typedef struct {
    lfm_fsm_action_t action;
    uint32_t         text_token;
    uint16_t         audio_codes[LFM3_FSQ_CODEBOOKS];
    bool             audio_is_eos;
} lfm_s2s_step_result_t;

typedef struct {
    uint64_t audio_tokens_ingested;
    uint64_t text_tokens_emitted;
    uint64_t audio_frames_emitted;  /* Non-EOS frames pushed to vocoder ring */
    uint64_t backpressure_retries;
} lfm_s2s_stats_t;

typedef struct {
    lfm_s2s_cfg_t           cfg;
    lfm_backbone_adapter_t  bb;
    lfm_rt_pipeline_t      *rt_pipe;
    lfm_depth_ctx_t        *depth;
    lfm_s2s_fsm_t           fsm;
    lfm_s2s_stats_t         stats;
    uint64_t                rng_state;

    /* Arena-owned scratchpads (zero runtime malloc) */
    float                  *cur_hidden;     /* [backbone_dim] */
    float                  *cur_logits;     /* [text_vocab_size] */
    float                  *audio_embd_sum; /* [backbone_dim] */
    float                  *embd_batch;     /* [max_prefill_batch * backbone_dim] */
    float                  *ring_embd_tmp;  /* [LFM3_BACKBONE_DIM] safe slice buf if bb_dim < 2048 */
    lfm_sample_cand_t      *sample_cands;   /* [sample_cand_cap] */
    uint32_t                sample_cand_cap;
    uint32_t               *rep_ring;       /* [rep_ring_cap] recent text token history */
    uint32_t                rep_ring_cap;
    uint32_t                rep_ring_len;
    uint32_t                rep_ring_head;

    /* Turn state & lossless backpressure latch */
    bool                    has_hidden;
    bool                    has_logits;
    bool                    has_pending_audio;
    uint16_t                pending_audio_codes[LFM3_FSQ_CODEBOOKS];
} lfm_s2s_engine_t;

/**
 * Sample one token from logits without heap allocations:
 *   1. Deduplicated repetition penalty over recent_tokens[0..n_recent-1]
 *   2. Greedy argmax when temperature <= 0.0f or top_k == 1
 *   3. O(V log K) min-heap Top-K -> descending heapsort -> softmax -> Top-P nucleus draw.
 */
uint32_t lfm_s2s_sample_logits(
    float             *logits,
    uint32_t           vocab_size,
    float              temperature,
    uint32_t           top_k,
    float              top_p,
    float              repeat_penalty,
    const uint32_t    *recent_tokens,
    uint32_t           n_recent,
    lfm_sample_cand_t *cand_scratch,
    uint32_t           cand_cap,
    uint64_t          *rng_state);

/** Initialize S2S coordinator into caller arena (zero heap allocations after init). */
lfm_status_t lfm_s2s_engine_init(
    lfm_s2s_engine_t             *eng,
    lfm_arena_t                  *arena,
    lfm_rt_pipeline_t            *rt_pipe,
    lfm_depth_ctx_t              *depth,
    const lfm_backbone_adapter_t *bb,
    const lfm_s2s_cfg_t          *cfg);

/** Start a new ASR, TTS, or S2S turn and optionally prefill leading text tokens. */
lfm_status_t lfm_s2s_turn_begin(
    lfm_s2s_engine_t *eng,
    lfm_audio_mode_t  mode,
    const uint32_t   *prompt_tokens,
    uint32_t          n_prompt_tokens);

/** Prefill additional discrete text/control tokens (e.g. <|im_end|><|im_start|>assistant\n). */
lfm_status_t lfm_s2s_prefill_tokens(
    lfm_s2s_engine_t *eng,
    const uint32_t   *tokens,
    uint32_t          n_tokens);

/** Drain up to max_tokens audio embeddings from ring_embd and feed via batched lfm3_forward_embd(). */
lfm_status_t lfm_s2s_ingest_audio(
    lfm_s2s_engine_t *eng,
    uint32_t          max_tokens,
    uint32_t         *out_ingested);

/** Execute one FSM-governed generation step (text sample OR MaskGIT + push to vocoder). */
lfm_status_t lfm_s2s_step(
    lfm_s2s_engine_t      *eng,
    lfm_s2s_step_result_t *out_res);

/** Run generation until LFM_FSM_DONE, max_steps reached, or *cancel_flag becomes true. */
lfm_status_t lfm_s2s_run_turn(
    lfm_s2s_engine_t   *eng,
    uint32_t            max_steps,
    const _Atomic bool *cancel_flag,
    uint32_t           *out_steps);

#ifdef __cplusplus
}
#endif

#endif /* LFM_S2S_ENGINE_H */
