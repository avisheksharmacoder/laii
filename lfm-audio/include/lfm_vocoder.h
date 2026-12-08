#ifndef LFM_VOCODER_H
#define LFM_VOCODER_H

#include "lfm_audio_common.h"
#include "lfm3_ops.h"
#include "lfm_rpack.h"
#include "lfm_threadpool.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM3_CODEC_FREQ_BINS          641U  /* 1280 / 2 + 1 */
#define LFM3_CODEC_SAMPLES_PER_FRAME  1920U /* 6 hops * 320 samples = 80 ms @ 24 kHz */
#define LFM3_CODEC_MAX_LAYERS         16U
#define LFM_FSQ_MAX_DIMS              8U

/** Codec layer operator type within the 8-layer LiquidCodec backbone. */
typedef enum {
    LFM_CODEC_LAYER_SHORTCONV = 0,
    LFM_CODEC_LAYER_SWA       = 1
} lfm_codec_layer_type_t;

/** Mapping from spectral head output logits (2 * n_bins) to complex spectrum. */
typedef enum {
    LFM_SPEC_HEAD_CARTESIAN             = 0, /* [re_0..640, im_0..640] */
    LFM_SPEC_HEAD_POLAR_EXP             = 1, /* LiquidCodec: [log_mag_0..640, angle_0..640] */
    LFM_SPEC_HEAD_POLAR_EXP_INTERLEAVED = 2  /* [log_mag_0, angle_0, ...] */
} lfm_spec_head_mode_t;

/** Algebraic FSQ level normalization convention. */
typedef enum {
    LFM_FSQ_NORM_FLOOR_HALF = 0, /* (d - floor(L/2)) / floor(L/2) */
    LFM_FSQ_NORM_SYMMETRIC  = 1  /* 2*d / (L - 1) - 1 */
} lfm_fsq_norm_mode_t;

/** Streaming 1280-pt WOLA envelope normalization mode. */
typedef enum {
    LFM_ISTFT_COLA_STEADY_STATE     = 0, /* Precomputed 1 / sum_{m=0..3} w[n + m*320]^2 */
    LFM_ISTFT_COLA_DYNAMIC_ENVELOPE = 1  /* Live 1280-sample sum(win^2) ring (exact startup/flush) */
} lfm_istft_cola_mode_t;

/* --------------------------------------------------------------------------
 * 1. Streaming 1280-Point Mixed-Radix (256x5) ISTFT + COLA Overlap-Add (24 kHz)
 * -------------------------------------------------------------------------- */

/** Arena-allocated state for 1280-pt mixed-radix IRFFT and 320-hop WOLA synthesis. */
typedef struct {
    float                *synth_win;      /* [1280] periodic Hann (or custom) synthesis window */
    float                *win_sq;         /* [1280] precomputed synth_win[n]^2 */
    float                *twiddles_256;   /* Stockham radix-4 256-pt IFFT twiddles */
    float                *twiddles_5;     /* 256x5 coupling twiddle tables */
    float                *ifft_scratch;   /* [5120] 64B-aligned ping-pong workspace */
    float                *ola_ring;       /* [1280] sliding overlap-add numerator */
    float                *ola_den_ring;   /* [1280] sliding live sum(win^2) denominator */
    float                *steady_inv_den; /* [320]  1 / sum_{m=0..3} win[n + m*320]^2 */
    uint32_t              ola_pos;
    lfm_istft_cola_mode_t cola_mode;
    float                 ola_den_floor;
} lfm_istft_1280_t;

/** Initialize 1280-pt mixed-radix IRFFT and WOLA buffers from arena (0 runtime malloc). */
lfm_status_t lfm_istft_1280_init(lfm_istft_1280_t *ctx, lfm_arena_t *arena);

/** Reset overlap-add rings to zero while preserving precomputed twiddles and window. */
void lfm_istft_1280_reset(lfm_istft_1280_t *ctx);

/** Replace the default periodic Hann synthesis window with a custom 1280-pt window. */
lfm_status_t lfm_istft_1280_set_window(
    lfm_istft_1280_t *ctx,
    const float      *window_1280);

/** Configure COLA normalization mode and safe division floor. */
lfm_status_t lfm_istft_1280_set_cola_mode(
    lfm_istft_1280_t     *ctx,
    lfm_istft_cola_mode_t mode,
    float                 den_floor);

/** Raw 1280-pt conjugate-symmetric complex -> real inverse FFT (1/1280 scaled). */
lfm_status_t lfm_irfft_1280(
    lfm_istft_1280_t *ctx,
    const float      *in_re_641,
    const float      *in_im_641,
    float            *out_time_1280);

/** Consume 1 Cartesian complex frame (641 re + 641 im) -> emit 320 normalized PCM samples. */
lfm_status_t lfm_istft_1280_step(
    lfm_istft_1280_t *ctx,
    const float      *in_re_641,
    const float      *in_im_641,
    float            *out_pcm_320);

/** Consume 1 Polar frame (641 log_mag + 641 radians phase) -> emit 320 PCM samples. */
lfm_status_t lfm_istft_1280_step_polar(
    lfm_istft_1280_t *ctx,
    const float      *log_mag_641,
    const float      *phase_641,
    float            *out_pcm_320);

/** Drain the remaining 960 OLA tail samples at utterance end and reset OLA rings. */
lfm_status_t lfm_istft_1280_flush(
    lfm_istft_1280_t *ctx,
    float            *pcm_tail_960);

/* --------------------------------------------------------------------------
 * 2. Algebraic GFSQ & Spectral Head Primitives
 * -------------------------------------------------------------------------- */

/** Decode n_codebooks FSQ integer indices into continuous [-1, 1] coordinates. */
lfm_status_t lfm_fsq_decode_indices(
    const uint16_t     *codes,
    uint32_t            n_codebooks,
    const uint32_t     *levels,
    uint32_t            fsq_dims,
    lfm_fsq_norm_mode_t norm_mode,
    bool                msb_first,
    float              *out_z);

/** Convert 2 * n_bins spectral head logits to Cartesian (out_re, out_im). */
lfm_status_t lfm_spec_head_to_complex(
    const float          *raw_logits,
    uint32_t              n_bins,
    lfm_spec_head_mode_t  mode,
    float                 mag_clamp_max,
    float                *out_re,
    float                *out_im);

/* --------------------------------------------------------------------------
 * 3. LiquidCodec: GFSQ Unpack + 6x Repeat + Batched 8L Causal LFM3 (W=30)
 * -------------------------------------------------------------------------- */

/** Configuration parameters for the LiquidCodec neural vocoder. */
typedef struct {
    uint32_t              n_layers;        /* 8 */
    uint32_t              d_model;         /* codec hidden dim (e.g. 512) */
    uint32_t              ffn_dim;         /* SwiGLU intermediate dim (e.g. 2304) */
    uint32_t              n_heads;         /* Q heads per SWA layer (e.g. 8) */
    uint32_t              n_kv_heads;      /* KV heads per SWA layer (e.g. 2) */
    uint32_t              head_dim;        /* d_model / n_heads (e.g. 64) */
    uint32_t              conv_k;          /* ShortConv kernel size (7) */
    uint32_t              swa_window;      /* 30 (power-of-2 ring cap = 32) */
    uint32_t              n_codebooks;     /* 12 */
    uint32_t              vocab_per_cb;    /* 2016 (valid codes 0..2015) or 2017 (+EOS) */
    uint32_t              upsample_factor; /* 6 (12.5 Hz -> 75 Hz) */
    uint32_t              max_batch_m;     /* max 75 Hz frames per batched GEMM */
    float                 rms_eps;         /* 1e-5f */
    float                 rope_theta;      /* 1000000.0f (<=0 -> model default / GGUF KV) */
    uint8_t               layer_types[LFM3_CODEC_MAX_LAYERS]; /* lfm_codec_layer_type_t */
    lfm_spec_head_mode_t  spec_head_mode;  /* 0=Cartesian, 1=Polar Exp */
    float                 spec_mag_clamp_max;       /* >0 clamp log_mag; <=0 -> 80.0f */
    bool                  use_algebraic_fsq;        /* true: GFSQ -> from_quantizer */
    uint32_t              fsq_dims;                 /* 4 for [8,7,6,6] */
    uint32_t              fsq_levels[LFM_FSQ_MAX_DIMS]; /* {8,7,6,6} */
    lfm_fsq_norm_mode_t   fsq_norm_mode;            /* 0=FLOOR_HALF, 1=SYMMETRIC */
    bool                  fsq_msb_first;            /* false: LSB-first [1,8,56,336] */
    lfm_istft_cola_mode_t istft_cola_mode;          /* 0=STEADY_STATE, 1=DYNAMIC_ENVELOPE */
} lfm_vocoder_cfg_t;

/** Raw FP32 weight pointers for one LiquidCodec transformer/ShortConv block. */
typedef struct {
    const float *op_norm_w;        /* [d_model] */
    const float *attn_post_norm_w; /* [d_model] (nullable sandwich post-norm) */

    /* Used when layer_type == LFM_CODEC_LAYER_SHORTCONV */
    const float *conv_in_proj_w;   /* [3 * d_model, d_model] packed [B; C; x] */
    const float *conv_kernel_w;    /* [conv_k, d_model] tap-major (lag 0 first) */
    const float *conv_out_proj_w;  /* [d_model, d_model] */

    /* Used when layer_type == LFM_CODEC_LAYER_SWA */
    const float *wq;               /* [d_model, d_model] */
    const float *wk;               /* [n_kv_heads * head_dim, d_model] */
    const float *wv;               /* [n_kv_heads * head_dim, d_model] */
    const float *wo;               /* [d_model, d_model] */
    const float *q_norm_w;         /* [head_dim] (nullable) */
    const float *k_norm_w;         /* [head_dim] (nullable) */
    const float *gate_w;           /* [n_heads, d_model] (nullable head sigmoid gate) */

    /* SwiGLU FFN */
    const float *ffn_norm_w;       /* [d_model] */
    const float *w_gate;           /* [ffn_dim, d_model] */
    const float *w_up;             /* [ffn_dim, d_model] */
    const float *w_down;           /* [d_model, ffn_dim] */
    const float *ffn_post_norm_w;  /* [d_model] (nullable sandwich post-norm) */
} lfm_codec_layer_weights_t;

/** Explicit FP32 weight views for Tier 1 exact oracles and custom callers. */
typedef struct {
    const float                     *fsq_cb_embd;           /* [n_cb, vocab_per_cb, d_model] */
    const float                     *quant_codebook;        /* [vocab_per_cb, fsq_dims] (nullable) */
    const float                     *from_quantizer_w;      /* [out_dim, n_cb * fsq_dims] */
    const float                     *from_quantizer_b;      /* [out_dim] (nullable) */
    uint32_t                         from_quantizer_out_dim;/* in_proj dim, d_model, or 6*d_model */
    const float                     *in_proj_w;             /* [d_model, fq_out_dim] (nullable) */
    const float                     *in_proj_b;             /* [d_model] (nullable) */
    const float                     *upsample_pos_embd;     /* [upsample, d_model] (nullable) */
    const lfm_codec_layer_weights_t *layers;                /* [n_layers] */
    const float                     *final_norm_w;          /* [d_model] (nullable) */
    const float                     *spec_head_w;           /* [2 * 641, d_model] */
    const float                     *spec_head_b;           /* [2 * 641] (nullable) */
    const float                     *istft_window;          /* [1280] custom window (nullable) */
} lfm_vocoder_weights_t;

/** Top-level LiquidCodec vocoder runtime context. */
typedef struct {
    lfm_vocoder_cfg_t cfg;
    lfm_istft_1280_t  istft;
    void             *priv;    /* 8L W=30 KV + k=7 ShortConv rings + batched GEMM scratch */
    const void       *weights; /* arena-owned internal weight view table */
    bool              is_raw_fp32;
} lfm_vocoder_ctx_t;

/** Initialize vocoder with explicit FP32 weight arrays inside arena (0 malloc). */
lfm_status_t lfm_vocoder_init_raw(
    lfm_vocoder_ctx_t           *ctx,
    lfm_arena_t                 *arena,
    const lfm_vocoder_weights_t *weights,
    const lfm_vocoder_cfg_t     *cfg);

/** Initialize vocoder from mmap'd GGUF and optional AoSoA .rpack sidecar (0 malloc). */
lfm_status_t lfm_vocoder_init(
    lfm_vocoder_ctx_t       *ctx,
    lfm_arena_t             *arena,
    const lfm_dual_gguf_t   *weights,
    const lfm_rpack_t       *sidecar,
    const lfm_vocoder_cfg_t *cfg);

/** Bind a worker pool (NULL = single-threaded synchronous execution). */
lfm_status_t lfm_vocoder_set_threadpool(
    lfm_vocoder_ctx_t *ctx,
    lfm_threadpool_t  *tp);

/** Reset temporal ShortConv/SWA caches and OLA buffers for a new utterance. */
void lfm_vocoder_reset(lfm_vocoder_ctx_t *ctx);

/** Batched 8-layer causal LFM3 (W=30) step on n_steps 75-Hz latent vectors. */
lfm_status_t lfm_vocoder_backbone_step(
    lfm_vocoder_ctx_t *ctx,
    const float       *in_latents,  /* [n_steps * d_model] */
    uint32_t           n_steps,
    float             *out_hidden   /* [n_steps * d_model] */);

/** End-to-end batched decode: n_frames * 12 FSQ codes -> n_frames * 1920 PCM samples @ 24 kHz. */
lfm_status_t lfm_vocoder_decode_frames(
    lfm_vocoder_ctx_t *ctx,
    const uint16_t    *codes,       /* [n_frames * 12] */
    uint32_t           n_frames,
    float             *out_pcm_24k  /* [n_frames * 1920] */);

#ifdef __cplusplus
}
#endif

#endif /* LFM_VOCODER_H */
