#ifndef LFM_DEPTH_FSM_H
#define LFM_DEPTH_FSM_H

#include "lfm_audio_common.h"
#include "lfm3_ops.h"
#include "lfm_rpack.h"
#include "lfm_threadpool.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical LFM3-Audio-2B Depth Decoder & Special Token Constants */
#define LFM3_DEPTH_DIM          1024U
#define LFM3_DEPTH_LAYERS       3U
#define LFM3_DEPTH_MAX_LAYERS   8U
#define LFM3_CODEBOOK_SIZE      2017U
#define LFM3_AUDIO_EOS_CODE     2016U

#define LFM3_TOK_IM_END         124900U
#define LFM3_TOK_AUDIO_START    125012U
#define LFM3_TOK_TEXT_END       125014U
#define LFM3_TOK_MIXED_START    125015U
#define LFM3_TOK_AUDIO_IN       125031U
#define LFM3_TOK_AUDIO_OUT      125032U

/* --------------------------------------------------------------------------
 * 1. Arena-Resident 3-Layer Bidirectional MaskGIT Depth Decoder (seq = 12)
 * -------------------------------------------------------------------------- */

typedef struct {
    uint32_t d_model;                              /* 1024 */
    uint32_t ffn_dim;                              /* 2816 (SwiGLU intermediate dim) */
    uint32_t backbone_dim;                         /* 2048 */
    uint32_t n_layers;                             /* 3 */
    uint32_t n_heads;                              /* 32 Q heads */
    uint32_t n_kv_heads;                           /* 8 KV heads (GQA) */
    uint32_t head_dim;                             /* d_model / n_heads (32) */
    uint32_t n_codebooks;                          /* 12 */
    uint32_t vocab_per_cb;                         /* 2017 */
    uint32_t end_audio_code;                       /* 2016 */
    float    rms_eps;                              /* 1e-5f */
    float    rope_theta;                           /* 0.0f = off; 1000000.0f for LFM3 depthformer */
    uint8_t  reveal_schedule[LFM3_MASKGIT_PASSES]; /* {4, 4, 4} */
} lfm_depth_cfg_t;

typedef struct {
    float           temperature;        /* <= 0.0f: deterministic greedy argmax */
    uint32_t        top_k;              /* 0 = disabled (e.g., 128 from clip.gen.audio) */
    float           repetition_penalty; /* 1.0f = disabled (e.g., 1.10f) */
    const uint16_t *history_codes;      /* Optional [history_frames * 12] prior frames */
    uint32_t        history_frames;     /* Number of rows in history_codes */
    bool            random_order;       /* false = confidence reveal; true = randperm order */
    bool            flood_eos;          /* true = any cb hitting end_audio_code fills all 12 */
} lfm_depth_sample_cfg_t;

typedef struct {
    const float *attn_norm_w; /* [d_model] */
    const float *wq;          /* [d_model, d_model] */
    const float *wk;          /* [n_kv_heads * head_dim, d_model] */
    const float *wv;          /* [n_kv_heads * head_dim, d_model] */
    const float *wo;          /* [d_model, d_model] */
    const float *q_norm_w;    /* [head_dim] (nullable) */
    const float *k_norm_w;    /* [head_dim] (nullable) */
    const float *attn_gate_w; /* [n_heads, d_model] per-head sigmoid gate (nullable) */

    const float *ffn_norm_w;  /* [d_model] */
    const float *w_gate;      /* [ffn_dim, d_model] */
    const float *w_up;        /* [ffn_dim, d_model] */
    const float *w_down;      /* [d_model, ffn_dim] */
} lfm_depth_layer_weights_t;

/* Explicit FP32 weight views for Tier 1 exact oracles & synthetic verification */
typedef struct {
    const float                     *backbone_proj_w;  /* [d_model, bb] or [12*d_model, bb] */
    const float                     *backbone_proj_b;  /* [d_model] or [12*d_model] (nullable) */
    const float                     *mask_embd;        /* [12, d_model] or [d_model] */
    const float                     *pos_embd;         /* [12, d_model] (nullable) */
    const float                     *depth_cb_embd;    /* [12, vocab_per_cb, d_model] */
    const lfm_depth_layer_weights_t *layers;           /* [n_layers] */
    const float                     *final_norm_w;     /* [d_model] (nullable) */
    const float                     *lm_heads;         /* [12, vocab_per_cb, d_model] (nullable if tied) */
    const float                     *backbone_cb_embd; /* [12, vocab_per_cb, backbone_dim] */
    const float                     *head_norm_w;      /* [12, d_model] per-codebook norm (nullable) */
    bool                             proj_in_per_cb;   /* true => 12*d_model output rows */
    bool                             mask_is_shared;   /* true => single [d_model] mask vector */
} lfm_depth_weights_t;

typedef struct {
    lfm_depth_cfg_t   cfg;
    float            *scratch;     /* Arena-resident scratchpad (zero KV cache) */
    const void       *weights;     /* Arena-owned depth_weights_views_t descriptor */
    lfm_threadpool_t *tp;          /* Optional caller-owned threadpool (NULL = 1T) */
    bool              is_raw_fp32;
} lfm_depth_ctx_t;

/** Initialize depth decoder from explicit FP32 weight arrays (Tier 1 oracles). */
lfm_status_t lfm_depth_init_raw(
    lfm_depth_ctx_t           *ctx,
    lfm_arena_t               *arena,
    const lfm_depth_weights_t *weights,
    const lfm_depth_cfg_t     *cfg);

/** Initialize depth decoder zero-copy from mapped mmproj GGUF (+ optional .rpack). */
lfm_status_t lfm_depth_init(
    lfm_depth_ctx_t       *ctx,
    lfm_arena_t           *arena,
    const lfm_dual_gguf_t *weights,
    const lfm_rpack_t     *sidecar,
    const lfm_depth_cfg_t *cfg);

/** Bind an optional caller-owned threadpool (pass NULL for 1-thread default). */
void lfm_depth_set_threadpool(lfm_depth_ctx_t *ctx, lfm_threadpool_t *tp);

/** Single bidirectional 12-token forward pass (no causal mask, no KV cache). */
lfm_status_t lfm_depth_forward_12(
    lfm_depth_ctx_t *ctx,
    const float     *backbone_h,
    const uint16_t   codes_in[LFM3_FSQ_CODEBOOKS],
    const uint8_t    is_masked[LFM3_FSQ_CODEBOOKS],
    float           *logits_out);

/** Full 3-pass MaskGIT decode ([4, 4, 4] confidence reveal) -> 12 FSQ codes. */
lfm_status_t lfm_depth_decode_frame(
    lfm_depth_ctx_t *ctx,
    const float     *backbone_h,
    float            temperature,
    uint64_t        *rng_state,
    uint16_t         codes_out[LFM3_FSQ_CODEBOOKS]);

/** Extended 3-pass MaskGIT decode with top-k, repetition penalty, randperm order, EOS flood. */
lfm_status_t lfm_depth_decode_frame_ex(
    lfm_depth_ctx_t              *ctx,
    const float                  *backbone_h,
    const lfm_depth_sample_cfg_t *sample_cfg,
    uint64_t                     *rng_state,
    uint16_t                      codes_out[LFM3_FSQ_CODEBOOKS]);

/** Sum 12 codebook embedding rows -> next 2048-d backbone input. */
lfm_status_t lfm_depth_sum_embeddings(
    const lfm_depth_ctx_t *ctx,
    const uint16_t         codes[LFM3_FSQ_CODEBOOKS],
    float                 *embd_out);

/* --------------------------------------------------------------------------
 * 2. Interleaved Modality Scheduler (ASR, TTS, 6-Text / 12-Audio S2S)
 * -------------------------------------------------------------------------- */

typedef enum {
    LFM_MODE_ASR = 0,
    LFM_MODE_TTS = 1,
    LFM_MODE_S2S = 2
} lfm_audio_mode_t;

typedef enum {
    LFM_FSM_EMIT_TEXT  = 0,
    LFM_FSM_EMIT_AUDIO = 1,
    LFM_FSM_DONE       = 2
} lfm_fsm_action_t;

typedef struct {
    lfm_audio_mode_t mode;
    uint32_t         text_burst_len;   /* 6 for LFM3 S2S */
    uint32_t         audio_burst_len;  /* 12 for LFM3 S2S */
    uint32_t         burst_counter;
    bool             in_audio_phase;
    bool             text_ended;
    bool             audio_ended;
    uint32_t         tok_text_end;     /* LFM3_TOK_TEXT_END (125014) */
    uint32_t         tok_im_end;       /* LFM3_TOK_IM_END (124900) */
    uint16_t         code_audio_end;   /* LFM3_AUDIO_EOS_CODE (2016) */
} lfm_s2s_fsm_t;

/** Initialize deterministic ASR / TTS / interleaved S2S turn scheduler. */
lfm_status_t     lfm_fsm_init(lfm_s2s_fsm_t *fsm, lfm_audio_mode_t mode,
                              uint32_t tok_text_end, uint32_t tok_im_end,
                              uint16_t code_audio_end);

/** Query the next required modality action (TEXT, AUDIO, or DONE). */
lfm_fsm_action_t lfm_fsm_next_action(const lfm_s2s_fsm_t *fsm);

/** Advance scheduler state after emitting a backbone text token. */
lfm_status_t     lfm_fsm_on_text_token(lfm_s2s_fsm_t *fsm, uint32_t token_id);

/** Advance scheduler state after emitting a 12-code FSQ audio frame. */
lfm_status_t     lfm_fsm_on_audio_frame(lfm_s2s_fsm_t *fsm,
                                        const uint16_t codes[LFM3_FSQ_CODEBOOKS]);

#ifdef __cplusplus
}
#endif

#endif /* LFM_DEPTH_FSM_H */
