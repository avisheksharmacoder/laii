#ifndef LFM_AUDIO_ENC_H
#define LFM_AUDIO_ENC_H

#include "lfm_audio_common.h"
#include "lfm3_ops.h"
#include "lfm_rpack.h"
#include "lfm_threadpool.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM_AUDIO_ENC_MAX_LAYERS 32U

typedef enum {
    LFM_ENC_LAYER_SHORTCONV = 0,
    LFM_ENC_LAYER_GQA       = 1
} lfm_audio_layer_type_t;

typedef struct lfm_audio_enc_ctx lfm_audio_enc_ctx_t;

typedef struct {
    uint32_t mel_bins;        /* 128 */
    uint32_t conv_channels;   /* 256 (LFM3-Audio-2B) */
    uint32_t enc_dim;         /* 768 */
    uint32_t enc_ffn_dim;     /* SwiGLU intermediate dim (1792 for LFM3-Audio-2B) */
    uint32_t enc_layers;      /* 17 causal LFM2 layers */
    uint32_t enc_n_heads;     /* 8 Q heads per GQA layer */
    uint32_t enc_n_kv_heads;  /* 4 KV heads per GQA layer */
    uint32_t enc_head_dim;    /* 96 (LFM3-Audio-2B) */
    uint32_t enc_conv_k;      /* ShortConv kernel size (3) */
    uint32_t enc_max_seq;     /* Max audio tokens for arena KV capacity (e.g. 512) */
    uint32_t enc_window_size; /* GQA sliding window (32 for LFM3-Audio-2B; 0 -> enc_max_seq) */
    uint32_t proj_hidden_dim; /* 2048 for LFM3-Audio-2B */
    uint32_t proj_out_dim;    /* 2048 (matches LFM3 backbone) */
    float    rms_eps;         /* 1e-5f */
    float    rope_theta;      /* 1000000.0f */
    bool     proj_use_gelu;   /* true -> GELU erf (Lfm3AudioProjector); false -> SiLU */
    uint8_t  layer_types[LFM_AUDIO_ENC_MAX_LAYERS]; /* lfm_audio_layer_type_t */
} lfm_audio_enc_cfg_t;

/* Explicit FP32 weight views for Tier 1 exact oracles & custom pipelines */
typedef struct {
    /* Stage 1: Conv2d(1 -> C, k=3x3, stride=2x2, time pad_left=1, freq pad=1) + SiLU */
    const float *conv_start_w; /* [C, 1, 3, 3] (kt, kf order for init_raw) */
    const float *conv_start_b; /* [C] (nullable) */

    /* Stage 2: Depthwise Conv2d(C -> C, groups=C, k=3x3, stride=2x2) + 1x1 + SiLU */
    const float *conv_mid_w;   /* [C, 3, 3] (kt, kf order for init_raw) */
    const float *conv_mid_b;   /* [C] (nullable) */
    const float *lin_mid_w;    /* [C, C] */
    const float *lin_mid_b;    /* [C] (nullable) */

    /* Stage 3: Depthwise Conv2d(C -> C, groups=C, k=3x3, stride=2x2) + 1x1 + SiLU */
    const float *conv_end_w;   /* [C, 3, 3] (kt, kf order for init_raw) */
    const float *conv_end_b;   /* [C] (nullable) */
    const float *lin_end_w;    /* [C, C] */
    const float *lin_end_b;    /* [C] (nullable) */

    /* Output linear projection: [enc_dim, C * (mel_bins / 8)] */
    const float *lin_out_w;
    const float *lin_out_b;    /* [enc_dim] (nullable) */
} lfm_conv2d_stem_weights_t;

typedef struct {
    const float *op_norm_w;       /* [enc_dim] */

    /* Used when layer_type == LFM_ENC_LAYER_SHORTCONV */
    const float *conv_in_proj_w;  /* [3 * enc_dim, enc_dim] packed [B; C; x] */
    const float *conv_kernel_w;   /* [enc_conv_k, enc_dim] tap-major (lag 0 first) */
    const float *conv_out_proj_w; /* [enc_dim, enc_dim] */

    /* Used when layer_type == LFM_ENC_LAYER_GQA */
    const float *wq;              /* [n_heads * head_dim, enc_dim] */
    const float *wk;              /* [n_kv_heads * head_dim, enc_dim] */
    const float *wv;              /* [n_kv_heads * head_dim, enc_dim] */
    const float *wo;              /* [enc_dim, n_heads * head_dim] */
    const float *q_norm_w;        /* [head_dim] (nullable) */
    const float *k_norm_w;        /* [head_dim] (nullable) */

    /* SwiGLU FFN */
    const float *ffn_norm_w;      /* [enc_dim] */
    const float *w_gate;          /* [ffn_dim, enc_dim] */
    const float *w_up;            /* [ffn_dim, enc_dim] */
    const float *w_down;          /* [enc_dim, ffn_dim] */
} lfm_enc_layer_weights_t;

typedef struct {
    const float *norm_w; /* [enc_dim] (nullable LayerNorm / RMSNorm) */
    const float *norm_b; /* [enc_dim] (non-NULL -> mean-subtracted LayerNorm) */
    const float *w1;     /* [proj_hidden_dim, enc_dim] */
    const float *b1;     /* [proj_hidden_dim] (nullable) */
    const float *w2;     /* [proj_out_dim, proj_hidden_dim] */
    const float *b2;     /* [proj_out_dim] (nullable) */
} lfm_audio_proj_weights_t;

typedef struct {
    lfm_conv2d_stem_weights_t      stem;
    const lfm_enc_layer_weights_t *layers;       /* [enc_layers] */
    const float                   *final_norm_w; /* [enc_dim] (nullable) */
    lfm_audio_proj_weights_t       proj;
} lfm_audio_enc_weights_t;

typedef struct {
    lfm_status_t (*reset)(lfm_audio_enc_ctx_t *ctx);
    lfm_status_t (*push_mel_frames)(
        lfm_audio_enc_ctx_t *ctx,
        const float         *mel_frames,      /* [n_mel_frames * mel_bins] */
        uint32_t             n_mel_frames,
        float               *out_embd,        /* [max_audio_tokens * proj_out_dim] */
        uint32_t             max_audio_tokens,
        uint32_t            *out_n_tokens);
} lfm_audio_enc_vtbl_t;

struct lfm_audio_enc_ctx {
    lfm_audio_enc_cfg_t         cfg;
    const lfm_audio_enc_vtbl_t *vtbl;
    void                       *priv; /* arena-allocated Conv2d lookbacks + 17L causal state */
};

/* Init with explicit FP32 weight descriptors (Tier 1 oracles & custom pipelines) */
lfm_status_t lfm_audio_enc_init_raw(
    lfm_audio_enc_ctx_t           *ctx,
    lfm_arena_t                   *arena,
    const lfm_audio_enc_weights_t *weights,
    const lfm_audio_enc_cfg_t     *cfg);

/* Init from mapped mmproj GGUF + optional .rpack v1/v2 sidecar (zero runtime malloc) */
lfm_status_t lfm_audio_enc_init_lfm3(
    lfm_audio_enc_ctx_t       *ctx,
    lfm_arena_t               *arena,
    const lfm_dual_gguf_t     *weights,
    const lfm_rpack_t         *sidecar,
    const lfm_audio_enc_cfg_t *cfg);

/* Bind explicit threadpool for parallel encoder GEMM/GEMV (NULL = single-threaded) */
lfm_status_t lfm_audio_enc_set_threadpool(
    lfm_audio_enc_ctx_t *ctx,
    lfm_threadpool_t    *tp);

lfm_status_t lfm_audio_enc_reset(lfm_audio_enc_ctx_t *ctx);

/* Sub-stage 1: Causal 3-stage depthwise-separable Conv2d subsampler (8x time downsample) */
lfm_status_t lfm_conv2d_subsample_step(
    lfm_audio_enc_ctx_t *ctx,
    const float         *mel_chunk,      /* [n_frames * mel_bins] */
    uint32_t             n_frames,
    float               *out_feats,      /* [max_out_frames * enc_dim] */
    uint32_t             max_out_frames,
    uint32_t            *out_n_frames);

/* Sub-stage 2: 17-layer causal LFM2 encoder stack (in-order stateful streaming) */
lfm_status_t lfm_audio_enc_layers_step(
    lfm_audio_enc_ctx_t *ctx,
    const float         *in_feats,       /* [n_tokens * enc_dim] */
    uint32_t             n_tokens,
    float               *out_feats       /* [n_tokens * enc_dim] */);

/* Sub-stage 3: LayerNorm/RMSNorm -> Linear1 -> GELU/SiLU -> Linear2 projector */
lfm_status_t lfm_audio_projector_step(
    const lfm_audio_enc_ctx_t *ctx,
    const float               *in_feats, /* [n_tokens * enc_dim] */
    uint32_t                   n_tokens,
    float                     *out_embd  /* [n_tokens * proj_out_dim] */);

/* End-to-end causal streaming encode: 8 mel frames (80 ms) -> 1 projected 2048-d token */
lfm_status_t lfm_audio_enc_push_mel(
    lfm_audio_enc_ctx_t *ctx,
    const float         *mel_frames,
    uint32_t             n_mel_frames,
    float               *out_embd_2048,
    uint32_t             max_tokens,
    uint32_t            *out_n_tokens);

/* Flush trailing 1..7 buffered stem frames at utterance end (emits 0 or 1 token) */
lfm_status_t lfm_audio_enc_flush(
    lfm_audio_enc_ctx_t *ctx,
    float               *out_embd_2048,
    uint32_t             max_out_tokens,
    uint32_t            *out_n_tokens);

#ifdef __cplusplus
}
#endif

#endif /* LFM_AUDIO_ENC_H */
