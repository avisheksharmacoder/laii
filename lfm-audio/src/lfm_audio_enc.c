#include "lfm_audio_enc.h"

#include <math.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LFM_ENC_USE_AVX2 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define LFM_ENC_USE_NEON 1
#endif

/* --------------------------------------------------------------------------
 * Fast SIMD & Scalar Math Primitives (Zero Malloc)
 * -------------------------------------------------------------------------- */

static inline float enc_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static inline float enc_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

static inline float enc_dot_f32(const float *a, const float *b, uint32_t n) {
    uint32_t i = 0U;
    float sum = 0.0f;
#if defined(LFM_ENC_USE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8U <= n; i += 8U) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    sum = _mm_cvtss_f32(s1);
#elif defined(LFM_ENC_USE_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4U <= n; i += 4U) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum = vaddvq_f32(acc);
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static void enc_axpy_f32(float *dst, const float *src, float a, uint32_t n) {
    uint32_t i = 0U;
#if defined(LFM_ENC_USE_AVX2)
    __m256 va = _mm256_set1_ps(a);
    for (; i + 8U <= n; i += 8U) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vs, va, vd));
    }
#elif defined(LFM_ENC_USE_NEON)
    float32x4_t va = vdupq_n_f32(a);
    for (; i + 4U <= n; i += 4U) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
    }
#endif
    for (; i < n; i++) dst[i] += src[i] * a;
}

static void enc_add_inplace_f32(float *dst, const float *src, uint32_t n) {
    uint32_t i = 0U;
#if defined(LFM_ENC_USE_AVX2)
    for (; i + 8U <= n; i += 8U) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i),
                                                _mm256_loadu_ps(src + i)));
    }
#elif defined(LFM_ENC_USE_NEON)
    for (; i + 4U <= n; i += 4U) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] += src[i];
}

static void enc_rmsnorm_f32(const float *x, const float *w, uint32_t n, float eps, float *out) {
    float ss      = enc_dot_f32(x, x, n);
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    uint32_t i    = 0U;

    if (w) {
#if defined(LFM_ENC_USE_AVX2)
        __m256 vir = _mm256_set1_ps(inv_rms);
        for (; i + 8U <= n; i += 8U) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vir),
                                                    _mm256_loadu_ps(w + i)));
        }
#elif defined(LFM_ENC_USE_NEON)
        float32x4_t vir = vdupq_n_f32(inv_rms);
        for (; i + 4U <= n; i += 4U) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vir), vld1q_f32(w + i)));
        }
#endif
        for (; i < n; i++) out[i] = x[i] * inv_rms * w[i];
    } else {
#if defined(LFM_ENC_USE_AVX2)
        __m256 vir = _mm256_set1_ps(inv_rms);
        for (; i + 8U <= n; i += 8U) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vir));
        }
#elif defined(LFM_ENC_USE_NEON)
        float32x4_t vir = vdupq_n_f32(inv_rms);
        for (; i + 4U <= n; i += 4U) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vir));
        }
#endif
        for (; i < n; i++) out[i] = x[i] * inv_rms;
    }
}

static void enc_layernorm_f32(const float *x, const float *w, const float *b,
                              uint32_t n, float eps, float *out) {
    double sum = 0.0;
    for (uint32_t i = 0U; i < n; i++) sum += (double)x[i];
    double mean = sum / (double)n;
    double var  = 0.0;
    for (uint32_t i = 0U; i < n; i++) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    double inv = 1.0 / sqrt(var / (double)n + (double)eps);
    for (uint32_t i = 0U; i < n; i++) {
        float normed = (float)(((double)x[i] - mean) * inv);
        out[i] = normed * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
    }
}

/* --------------------------------------------------------------------------
 * Zero-Copy Weight Views & Encoder State
 * -------------------------------------------------------------------------- */

typedef struct {
    const float      *conv_start_w, *conv_start_b;
    const float      *conv_mid_w,   *conv_mid_b;
    const float      *lin_mid_w,    *lin_mid_b;
    const float      *conv_end_w,   *conv_end_b;
    const float      *lin_end_w,    *lin_end_b;
    lfm_tensor_view_t lin_out_w;
    const float      *lin_out_b;
} enc_stem_views_t;

typedef struct {
    const float      *op_norm_w;
    const float      *conv_kernel_w;
    const float      *q_norm_w;
    const float      *k_norm_w;
    const float      *ffn_norm_w;
    lfm_tensor_view_t conv_in_proj_w;
    lfm_tensor_view_t conv_out_proj_w;
    lfm_tensor_view_t wq, wk, wv, wo;
    lfm_tensor_view_t w_gate, w_up, w_down;
} enc_layer_views_t;

typedef struct {
    const float      *norm_w;
    const float      *norm_b;
    lfm_tensor_view_t w1;
    const float      *b1;
    lfm_tensor_view_t w2;
    const float      *b2;
} enc_proj_views_t;

typedef struct {
    enc_stem_views_t  stem;
    enc_layer_views_t layers[LFM_AUDIO_ENC_MAX_LAYERS];
    const float      *final_norm_w;
    enc_proj_views_t  proj;
} enc_weights_views_t;

typedef struct {
    enc_weights_views_t    wv;
    lfm_threadpool_t      *tp;
    bool                   has_stem;
    bool                   has_layers;
    bool                   has_proj;

    uint32_t               f0, f1, f2, f3;
    float                 *s1_prev, *s1_even, *s1_out;
    bool                   s1_has_even;
    float                 *s2_prev, *s2_even, *s2_dw, *s2_out;
    bool                   s2_has_even;
    float                 *s3_prev, *s3_even, *s3_dw, *s3_out;
    bool                   s3_has_even;
    float                 *flush_zero; /* Zero-pad slice of max(f0, C * f1) */
    float                 *buf_stem_tok;

    lfm3_shortconv_state_t conv_states[LFM_AUDIO_ENC_MAX_LAYERS];
    lfm3_swa_kv_t          kv_caches[LFM_AUDIO_ENC_MAX_LAYERS];
    uint32_t               token_pos;

    float                 *buf_cur, *buf_norm, *buf_bcx, *buf_gated;
    float                 *buf_q, *buf_k, *buf_v, *buf_attn, *buf_proj;
    float                 *buf_ffn_gate, *buf_ffn_up, *buf_enc_tok;
    float                 *buf_proj_norm, *buf_proj_hid;
} lfm_enc_priv_t;

static bool enc_view_matches_2d(const lfm_tensor_view_t *v, uint32_t rows, uint32_t cols) {
    return v && v->data && v->ne[0] == cols && v->ne[1] == rows &&
           v->ne[2] == 1U && v->ne[3] == 1U;
}

/* --------------------------------------------------------------------------
 * Stage 1..3 Causal Stride-2 Conv2d Stem Kernels
 * -------------------------------------------------------------------------- */

static void conv2d_stage1_step(const enc_stem_views_t *stem,
                               uint32_t C, uint32_t f1,
                               const float *r0, const float *r1, const float *r2,
                               float *out_cf) {
    for (uint32_t co = 0U; co < C; co++) {
        const float *w = stem->conv_start_w + (size_t)co * 9U;
        const float  b = stem->conv_start_b ? stem->conv_start_b[co] : 0.0f;
        float       *o = out_cf + (size_t)co * (size_t)f1;

        const float w00 = w[0], w01 = w[1], w02 = w[2];
        const float w10 = w[3], w11 = w[4], w12 = w[5];
        const float w20 = w[6], w21 = w[7], w22 = w[8];

        o[0] = enc_silu_f32(b + w01 * r0[0] + w02 * r0[1]
                              + w11 * r1[0] + w12 * r1[1]
                              + w21 * r2[0] + w22 * r2[1]);

        for (uint32_t fo = 1U; fo < f1; fo++) {
            uint32_t fi = fo << 1;
            float acc = b
                + w00 * r0[fi - 1U] + w01 * r0[fi] + w02 * r0[fi + 1U]
                + w10 * r1[fi - 1U] + w11 * r1[fi] + w12 * r1[fi + 1U]
                + w20 * r2[fi - 1U] + w21 * r2[fi] + w22 * r2[fi + 1U];
            o[fo] = enc_silu_f32(acc);
        }
    }
}

static void conv2d_dw_pw_silu_step(uint32_t C, uint32_t f_in, uint32_t f_out,
                                   const float *in_prev, const float *in_even, const float *in_cur,
                                   const float *dw_w, const float *dw_b,
                                   const float *pw_w, const float *pw_b,
                                   float *dw_buf, float *out_cf) {
    for (uint32_t c = 0U; c < C; c++) {
        const float *r0 = in_prev + (size_t)c * (size_t)f_in;
        const float *r1 = in_even + (size_t)c * (size_t)f_in;
        const float *r2 = in_cur  + (size_t)c * (size_t)f_in;
        const float *w  = dw_w    + (size_t)c * 9U;
        const float  b  = dw_b ? dw_b[c] : 0.0f;
        float       *o  = dw_buf  + (size_t)c * (size_t)f_out;

        const float w00 = w[0], w01 = w[1], w02 = w[2];
        const float w10 = w[3], w11 = w[4], w12 = w[5];
        const float w20 = w[6], w21 = w[7], w22 = w[8];

        o[0] = b + w01 * r0[0] + w02 * r0[1]
                 + w11 * r1[0] + w12 * r1[1]
                 + w21 * r2[0] + w22 * r2[1];

        for (uint32_t fo = 1U; fo < f_out; fo++) {
            uint32_t fi = fo << 1;
            o[fo] = b
                  + w00 * r0[fi - 1U] + w01 * r0[fi] + w02 * r0[fi + 1U]
                  + w10 * r1[fi - 1U] + w11 * r1[fi] + w12 * r1[fi + 1U]
                  + w20 * r2[fi - 1U] + w21 * r2[fi] + w22 * r2[fi + 1U];
        }
    }

    for (uint32_t co = 0U; co < C; co++) {
        float       *o    = out_cf + (size_t)co * (size_t)f_out;
        const float *wrow = pw_w   + (size_t)co * (size_t)C;
        const float  bias = pw_b ? pw_b[co] : 0.0f;

        for (uint32_t f = 0U; f < f_out; f++) o[f] = bias;
        for (uint32_t ci = 0U; ci < C; ci++) {
            enc_axpy_f32(o, dw_buf + (size_t)ci * (size_t)f_out, wrow[ci], f_out);
        }
        for (uint32_t f = 0U; f < f_out; f++) o[f] = enc_silu_f32(o[f]);
    }
}

static bool conv2d_push_one_mel_frame(lfm_enc_priv_t *priv, uint32_t C, const float *mel_f0) {
    if (!priv->s1_has_even) {
        memcpy(priv->s1_even, mel_f0, (size_t)priv->f0 * sizeof(float));
        priv->s1_has_even = true;
        return false;
    }

    conv2d_stage1_step(&priv->wv.stem, C, priv->f1,
                       priv->s1_prev, priv->s1_even, mel_f0, priv->s1_out);
    memcpy(priv->s1_prev, mel_f0, (size_t)priv->f0 * sizeof(float));
    priv->s1_has_even = false;

    const size_t s1_bytes = (size_t)C * (size_t)priv->f1 * sizeof(float);
    if (!priv->s2_has_even) {
        memcpy(priv->s2_even, priv->s1_out, s1_bytes);
        priv->s2_has_even = true;
        return false;
    }

    conv2d_dw_pw_silu_step(C, priv->f1, priv->f2,
                           priv->s2_prev, priv->s2_even, priv->s1_out,
                           priv->wv.stem.conv_mid_w, priv->wv.stem.conv_mid_b,
                           priv->wv.stem.lin_mid_w,  priv->wv.stem.lin_mid_b,
                           priv->s2_dw, priv->s2_out);
    memcpy(priv->s2_prev, priv->s1_out, s1_bytes);
    priv->s2_has_even = false;

    const size_t s2_bytes = (size_t)C * (size_t)priv->f2 * sizeof(float);
    if (!priv->s3_has_even) {
        memcpy(priv->s3_even, priv->s2_out, s2_bytes);
        priv->s3_has_even = true;
        return false;
    }

    conv2d_dw_pw_silu_step(C, priv->f2, priv->f3,
                           priv->s3_prev, priv->s3_even, priv->s2_out,
                           priv->wv.stem.conv_end_w, priv->wv.stem.conv_end_b,
                           priv->wv.stem.lin_end_w,  priv->wv.stem.lin_end_b,
                           priv->s3_dw, priv->s3_out);
    memcpy(priv->s3_prev, priv->s2_out, s2_bytes);
    priv->s3_has_even = false;
    return true;
}

static bool conv2d_flush_remaining_stages(lfm_enc_priv_t *priv, uint32_t C) {
    bool has_s1 = false;
    if (priv->s1_has_even) {
        conv2d_stage1_step(&priv->wv.stem, C, priv->f1,
                           priv->s1_prev, priv->s1_even, priv->flush_zero, priv->s1_out);
        has_s1 = true;
    }

    bool has_s2 = false;
    if (has_s1) {
        if (priv->s2_has_even) {
            conv2d_dw_pw_silu_step(C, priv->f1, priv->f2,
                                   priv->s2_prev, priv->s2_even, priv->s1_out,
                                   priv->wv.stem.conv_mid_w, priv->wv.stem.conv_mid_b,
                                   priv->wv.stem.lin_mid_w,  priv->wv.stem.lin_mid_b,
                                   priv->s2_dw, priv->s2_out);
        } else {
            conv2d_dw_pw_silu_step(C, priv->f1, priv->f2,
                                   priv->s2_prev, priv->s1_out, priv->flush_zero,
                                   priv->wv.stem.conv_mid_w, priv->wv.stem.conv_mid_b,
                                   priv->wv.stem.lin_mid_w,  priv->wv.stem.lin_mid_b,
                                   priv->s2_dw, priv->s2_out);
        }
        has_s2 = true;
    } else if (priv->s2_has_even) {
        conv2d_dw_pw_silu_step(C, priv->f1, priv->f2,
                               priv->s2_prev, priv->s2_even, priv->flush_zero,
                               priv->wv.stem.conv_mid_w, priv->wv.stem.conv_mid_b,
                               priv->wv.stem.lin_mid_w,  priv->wv.stem.lin_mid_b,
                               priv->s2_dw, priv->s2_out);
        has_s2 = true;
    }

    bool has_s3 = false;
    if (has_s2) {
        if (priv->s3_has_even) {
            conv2d_dw_pw_silu_step(C, priv->f2, priv->f3,
                                   priv->s3_prev, priv->s3_even, priv->s2_out,
                                   priv->wv.stem.conv_end_w, priv->wv.stem.conv_end_b,
                                   priv->wv.stem.lin_end_w,  priv->wv.stem.lin_end_b,
                                   priv->s3_dw, priv->s3_out);
        } else {
            conv2d_dw_pw_silu_step(C, priv->f2, priv->f3,
                                   priv->s3_prev, priv->s2_out, priv->flush_zero,
                                   priv->wv.stem.conv_end_w, priv->wv.stem.conv_end_b,
                                   priv->wv.stem.lin_end_w,  priv->wv.stem.lin_end_b,
                                   priv->s3_dw, priv->s3_out);
        }
        has_s3 = true;
    } else if (priv->s3_has_even) {
        conv2d_dw_pw_silu_step(C, priv->f2, priv->f3,
                               priv->s3_prev, priv->s3_even, priv->flush_zero,
                               priv->wv.stem.conv_end_w, priv->wv.stem.conv_end_b,
                               priv->wv.stem.lin_end_w,  priv->wv.stem.lin_end_b,
                               priv->s3_dw, priv->s3_out);
        has_s3 = true;
    }

    if (has_s3) {
        memset(priv->s1_prev, 0, (size_t)priv->f0 * sizeof(float));
        memset(priv->s1_even, 0, (size_t)priv->f0 * sizeof(float));
        memset(priv->s2_prev, 0, (size_t)C * (size_t)priv->f1 * sizeof(float));
        memset(priv->s2_even, 0, (size_t)C * (size_t)priv->f1 * sizeof(float));
        memset(priv->s3_prev, 0, (size_t)C * (size_t)priv->f2 * sizeof(float));
        memset(priv->s3_even, 0, (size_t)C * (size_t)priv->f2 * sizeof(float));
        priv->s1_has_even = false;
        priv->s2_has_even = false;
        priv->s3_has_even = false;
    }
    return has_s3;
}

/* Shared final token emitter: s3_out -> lin_out -> 17L layers -> projector */
static lfm_status_t enc_emit_current_stem_token(lfm_audio_enc_ctx_t *ctx, float *dst_tok) {
    lfm_enc_priv_t *priv = (lfm_enc_priv_t *)ctx->priv;
    const lfm_audio_enc_cfg_t *cfg = &ctx->cfg;

    lfm_status_t st = lfm_gemm_f32_weight_mt(priv->tp, &priv->wv.stem.lin_out_w,
                                             priv->wv.stem.lin_out_b, priv->s3_out,
                                             1U, priv->buf_stem_tok);
    if (st != LFM_AUDIO_OK) return st;

    const float *enc_out = priv->buf_stem_tok;
    if (priv->has_layers) {
        st = lfm_audio_enc_layers_step(ctx, priv->buf_stem_tok, 1U, priv->buf_enc_tok);
        if (st != LFM_AUDIO_OK) return st;
        enc_out = priv->buf_enc_tok;
    }

    if (priv->has_proj) {
        return lfm_audio_projector_step(ctx, enc_out, 1U, dst_tok);
    }
    memcpy(dst_tok, enc_out, (size_t)cfg->enc_dim * sizeof(float));
    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * Reset & Vtable Implementation
 * -------------------------------------------------------------------------- */

static lfm_status_t enc_reset_impl(lfm_audio_enc_ctx_t *ctx) {
    if (!ctx || !ctx->priv) return LFM_AUDIO_ERR_INVAL;
    lfm_enc_priv_t *priv = (lfm_enc_priv_t *)ctx->priv;
    const lfm_audio_enc_cfg_t *cfg = &ctx->cfg;

    if (priv->has_stem) {
        const uint32_t C = cfg->conv_channels;
        memset(priv->s1_prev, 0, (size_t)priv->f0 * sizeof(float));
        memset(priv->s1_even, 0, (size_t)priv->f0 * sizeof(float));
        memset(priv->s2_prev, 0, (size_t)C * (size_t)priv->f1 * sizeof(float));
        memset(priv->s2_even, 0, (size_t)C * (size_t)priv->f1 * sizeof(float));
        memset(priv->s3_prev, 0, (size_t)C * (size_t)priv->f2 * sizeof(float));
        memset(priv->s3_even, 0, (size_t)C * (size_t)priv->f2 * sizeof(float));
        priv->s1_has_even = false;
        priv->s2_has_even = false;
        priv->s3_has_even = false;
    }

    if (priv->has_layers) {
        for (uint32_t l = 0U; l < cfg->enc_layers; l++) {
            if (cfg->layer_types[l] == LFM_ENC_LAYER_SHORTCONV) {
                lfm3_shortconv_reset(&priv->conv_states[l]);
            } else {
                lfm3_swa_kv_reset(&priv->kv_caches[l]);
            }
        }
    }

    priv->token_pos = 0U;
    return LFM_AUDIO_OK;
}

static lfm_status_t enc_push_mel_impl(lfm_audio_enc_ctx_t *ctx,
                                      const float         *mel_frames,
                                      uint32_t             n_mel_frames,
                                      float               *out_embd,
                                      uint32_t             max_audio_tokens,
                                      uint32_t            *out_n_tokens) {
    if (!ctx || !ctx->priv || !out_n_tokens) return LFM_AUDIO_ERR_INVAL;
    if ((n_mel_frames > 0U && !mel_frames) || (max_audio_tokens > 0U && !out_embd)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_enc_priv_t *priv = (lfm_enc_priv_t *)ctx->priv;
    const lfm_audio_enc_cfg_t *cfg = &ctx->cfg;
    if (!priv->has_stem) return LFM_AUDIO_ERR_INVAL;

    *out_n_tokens = 0U;
    if (n_mel_frames == 0U) return LFM_AUDIO_OK;

    const uint32_t C        = cfg->conv_channels;
    const uint32_t mel_bins = cfg->mel_bins;
    const uint32_t out_dim  = priv->has_proj ? cfg->proj_out_dim : cfg->enc_dim;
    uint32_t       emitted  = 0U;

    for (uint32_t f = 0U; f < n_mel_frames; f++) {
        bool will_emit = priv->s1_has_even && priv->s2_has_even && priv->s3_has_even;
        if (will_emit && emitted >= max_audio_tokens) {
            *out_n_tokens = emitted;
            return LFM_AUDIO_ERR_FULL;
        }
        if (!conv2d_push_one_mel_frame(priv, C, mel_frames + (size_t)f * (size_t)mel_bins)) {
            continue;
        }
        lfm_status_t st = enc_emit_current_stem_token(ctx, out_embd + (size_t)emitted * (size_t)out_dim);
        if (st != LFM_AUDIO_OK) {
            *out_n_tokens = emitted;
            return st;
        }
        emitted++;
    }

    *out_n_tokens = emitted;
    return LFM_AUDIO_OK;
}

static const lfm_audio_enc_vtbl_t g_lfm3_enc_vtbl = {
    .reset           = enc_reset_impl,
    .push_mel_frames = enc_push_mel_impl
};

/* --------------------------------------------------------------------------
 * Initialization Helpers (Raw FP32 & GGUF / .rpack)
 * -------------------------------------------------------------------------- */

static lfm_status_t enc_init_views(lfm_audio_enc_ctx_t       *ctx,
                                   lfm_arena_t               *arena,
                                   const enc_weights_views_t *wv,
                                   const lfm_audio_enc_cfg_t *cfg) {
    if (!ctx || !arena || !wv || !cfg) return LFM_AUDIO_ERR_INVAL;
    if (cfg->enc_dim == 0U || cfg->enc_layers > LFM_AUDIO_ENC_MAX_LAYERS) {
        return LFM_AUDIO_ERR_INVAL;
    }

    bool has_stem   = (cfg->conv_channels > 0U);
    bool has_layers = (cfg->enc_layers > 0U);
    bool has_proj   = (cfg->proj_hidden_dim > 0U);

    if (has_stem) {
        if (cfg->mel_bins < 8U || (cfg->mel_bins % 8U) != 0U) return LFM_AUDIO_ERR_INVAL;
        const uint32_t flat_dim = cfg->conv_channels * (cfg->mel_bins >> 3);
        const enc_stem_views_t *sw = &wv->stem;
        if (!sw->conv_start_w || !sw->conv_mid_w || !sw->lin_mid_w ||
            !sw->conv_end_w   || !sw->lin_end_w  ||
            !enc_view_matches_2d(&sw->lin_out_w, cfg->enc_dim, flat_dim)) {
            return LFM_AUDIO_ERR_INVAL;
        }
    }

    if (has_layers) {
        if (cfg->enc_ffn_dim == 0U || cfg->enc_max_seq == 0U) return LFM_AUDIO_ERR_INVAL;
        const uint32_t D      = cfg->enc_dim;
        const uint32_t FFN    = cfg->enc_ffn_dim;
        const uint32_t kv_dim = cfg->enc_n_kv_heads * cfg->enc_head_dim;

        for (uint32_t l = 0U; l < cfg->enc_layers; l++) {
            const enc_layer_views_t *lw = &wv->layers[l];
            if (!lw->op_norm_w || !lw->ffn_norm_w ||
                !enc_view_matches_2d(&lw->w_gate, FFN, D) ||
                !enc_view_matches_2d(&lw->w_up,   FFN, D) ||
                !enc_view_matches_2d(&lw->w_down, D, FFN)) {
                return LFM_AUDIO_ERR_INVAL;
            }
            if (cfg->layer_types[l] == LFM_ENC_LAYER_SHORTCONV) {
                if (cfg->enc_conv_k == 0U || cfg->enc_conv_k > 16U || !lw->conv_kernel_w ||
                    !enc_view_matches_2d(&lw->conv_in_proj_w,  3U * D, D) ||
                    !enc_view_matches_2d(&lw->conv_out_proj_w, D,      D)) {
                    return LFM_AUDIO_ERR_INVAL;
                }
            } else if (cfg->layer_types[l] == LFM_ENC_LAYER_GQA) {
                if (cfg->enc_n_heads == 0U || cfg->enc_n_kv_heads == 0U ||
                    (cfg->enc_n_heads % cfg->enc_n_kv_heads) != 0U ||
                    cfg->enc_head_dim == 0U ||
                    cfg->enc_n_heads * cfg->enc_head_dim != D ||
                    !(cfg->rope_theta > 0.0f) ||
                    !enc_view_matches_2d(&lw->wq, D,      D) ||
                    !enc_view_matches_2d(&lw->wk, kv_dim, D) ||
                    !enc_view_matches_2d(&lw->wv, kv_dim, D) ||
                    !enc_view_matches_2d(&lw->wo, D,      D)) {
                    return LFM_AUDIO_ERR_INVAL;
                }
            } else {
                return LFM_AUDIO_ERR_INVAL;
            }
        }
    }

    if (has_proj) {
        if (cfg->proj_out_dim == 0U ||
            !enc_view_matches_2d(&wv->proj.w1, cfg->proj_hidden_dim, cfg->enc_dim) ||
            !enc_view_matches_2d(&wv->proj.w2, cfg->proj_out_dim,    cfg->proj_hidden_dim)) {
            return LFM_AUDIO_ERR_INVAL;
        }
    }

    /* Perform ALL arena allocations before mutating ctx (OOM rollback hygiene) */
    lfm_enc_priv_t *priv = (lfm_enc_priv_t *)lfm_arena_alloc(
        arena, sizeof(lfm_enc_priv_t), LFM_CACHE_LINE);
    if (!priv) return LFM_AUDIO_ERR_NOMEM;
    memset(priv, 0, sizeof(*priv));

    priv->wv         = *wv;
    priv->has_stem   = has_stem;
    priv->has_layers = has_layers;
    priv->has_proj   = has_proj;

    if (has_stem) {
        const uint32_t C = cfg->conv_channels;
        priv->f0 = cfg->mel_bins;
        priv->f1 = priv->f0 >> 1;
        priv->f2 = priv->f1 >> 1;
        priv->f3 = priv->f2 >> 1;

        size_t f0_sz = (size_t)priv->f0;
        size_t s1_sz = (size_t)C * (size_t)priv->f1;
        size_t fz_sz = f0_sz > s1_sz ? f0_sz : s1_sz;

        priv->s1_prev      = (float *)lfm_arena_alloc(arena, f0_sz * sizeof(float), LFM_CACHE_LINE);
        priv->s1_even      = (float *)lfm_arena_alloc(arena, f0_sz * sizeof(float), LFM_CACHE_LINE);
        priv->s1_out       = (float *)lfm_arena_alloc(arena, s1_sz * sizeof(float), LFM_CACHE_LINE);
        priv->s2_prev      = (float *)lfm_arena_alloc(arena, s1_sz * sizeof(float), LFM_CACHE_LINE);
        priv->s2_even      = (float *)lfm_arena_alloc(arena, s1_sz * sizeof(float), LFM_CACHE_LINE);
        priv->s2_dw        = (float *)lfm_arena_alloc(arena, (size_t)C * (size_t)priv->f2 * sizeof(float), LFM_CACHE_LINE);
        priv->s2_out       = (float *)lfm_arena_alloc(arena, (size_t)C * (size_t)priv->f2 * sizeof(float), LFM_CACHE_LINE);
        priv->s3_prev      = (float *)lfm_arena_alloc(arena, (size_t)C * (size_t)priv->f2 * sizeof(float), LFM_CACHE_LINE);
        priv->s3_even      = (float *)lfm_arena_alloc(arena, (size_t)C * (size_t)priv->f2 * sizeof(float), LFM_CACHE_LINE);
        priv->s3_dw        = (float *)lfm_arena_alloc(arena, (size_t)C * (size_t)priv->f3 * sizeof(float), LFM_CACHE_LINE);
        priv->s3_out       = (float *)lfm_arena_alloc(arena, (size_t)C * (size_t)priv->f3 * sizeof(float), LFM_CACHE_LINE);
        priv->flush_zero   = (float *)lfm_arena_alloc(arena, fz_sz * sizeof(float), LFM_CACHE_LINE);
        priv->buf_stem_tok = (float *)lfm_arena_alloc(arena, (size_t)cfg->enc_dim * sizeof(float), LFM_CACHE_LINE);

        if (!priv->s1_prev || !priv->s1_even || !priv->s1_out ||
            !priv->s2_prev || !priv->s2_even || !priv->s2_dw  || !priv->s2_out ||
            !priv->s3_prev || !priv->s3_even || !priv->s3_dw  || !priv->s3_out ||
            !priv->flush_zero || !priv->buf_stem_tok) {
            return LFM_AUDIO_ERR_NOMEM;
        }
        memset(priv->flush_zero, 0, fz_sz * sizeof(float));
    }

    if (has_layers) {
        uint32_t swa_window = (cfg->enc_window_size > 0U && cfg->enc_window_size < cfg->enc_max_seq)
            ? cfg->enc_window_size
            : cfg->enc_max_seq;

        for (uint32_t l = 0U; l < cfg->enc_layers; l++) {
            lfm_status_t st = (cfg->layer_types[l] == LFM_ENC_LAYER_SHORTCONV)
                ? lfm3_shortconv_init(&priv->conv_states[l], arena, cfg->enc_dim, cfg->enc_conv_k)
                : lfm3_swa_kv_init(&priv->kv_caches[l], arena, swa_window,
                                   cfg->enc_n_kv_heads, cfg->enc_head_dim);
            if (st != LFM_AUDIO_OK) return st;
        }

        const size_t d_bytes   = (size_t)cfg->enc_dim * sizeof(float);
        const size_t kv_dim    = (cfg->enc_n_kv_heads > 0U) ? (size_t)cfg->enc_n_kv_heads * cfg->enc_head_dim : 1U;
        const size_t kv_bytes  = kv_dim * sizeof(float);
        const size_t ffn_bytes = (size_t)cfg->enc_ffn_dim * sizeof(float);

        priv->buf_cur      = (float *)lfm_arena_alloc(arena, d_bytes,      LFM_CACHE_LINE);
        priv->buf_norm     = (float *)lfm_arena_alloc(arena, d_bytes,      LFM_CACHE_LINE);
        priv->buf_bcx      = (float *)lfm_arena_alloc(arena, 3U * d_bytes, LFM_CACHE_LINE);
        priv->buf_gated    = (float *)lfm_arena_alloc(arena, d_bytes,      LFM_CACHE_LINE);
        priv->buf_q        = (float *)lfm_arena_alloc(arena, d_bytes,      LFM_CACHE_LINE);
        priv->buf_k        = (float *)lfm_arena_alloc(arena, kv_bytes,     LFM_CACHE_LINE);
        priv->buf_v        = (float *)lfm_arena_alloc(arena, kv_bytes,     LFM_CACHE_LINE);
        priv->buf_attn     = (float *)lfm_arena_alloc(arena, d_bytes,      LFM_CACHE_LINE);
        priv->buf_proj     = (float *)lfm_arena_alloc(arena, d_bytes,      LFM_CACHE_LINE);
        priv->buf_ffn_gate = (float *)lfm_arena_alloc(arena, ffn_bytes,    LFM_CACHE_LINE);
        priv->buf_ffn_up   = (float *)lfm_arena_alloc(arena, ffn_bytes,    LFM_CACHE_LINE);
        priv->buf_enc_tok  = (float *)lfm_arena_alloc(arena, d_bytes,      LFM_CACHE_LINE);

        if (!priv->buf_cur || !priv->buf_norm || !priv->buf_bcx || !priv->buf_gated ||
            !priv->buf_q   || !priv->buf_k    || !priv->buf_v   || !priv->buf_attn  ||
            !priv->buf_proj|| !priv->buf_ffn_gate || !priv->buf_ffn_up || !priv->buf_enc_tok) {
            return LFM_AUDIO_ERR_NOMEM;
        }
    }

    if (has_proj) {
        priv->buf_proj_norm = (float *)lfm_arena_alloc(arena, (size_t)cfg->enc_dim * sizeof(float), LFM_CACHE_LINE);
        priv->buf_proj_hid  = (float *)lfm_arena_alloc(arena, (size_t)cfg->proj_hidden_dim * sizeof(float), LFM_CACHE_LINE);
        if (!priv->buf_proj_norm || !priv->buf_proj_hid) return LFM_AUDIO_ERR_NOMEM;
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->cfg  = *cfg;
    ctx->vtbl = &g_lfm3_enc_vtbl;
    ctx->priv = priv;
    return enc_reset_impl(ctx);
}

lfm_status_t lfm_audio_enc_init_raw(
    lfm_audio_enc_ctx_t           *ctx,
    lfm_arena_t                   *arena,
    const lfm_audio_enc_weights_t *weights,
    const lfm_audio_enc_cfg_t     *cfg) {
    if (!ctx || !arena || !weights || !cfg || cfg->enc_layers > LFM_AUDIO_ENC_MAX_LAYERS) {
        return LFM_AUDIO_ERR_INVAL;
    }

    enc_weights_views_t wv;
    memset(&wv, 0, sizeof(wv));

    if (cfg->conv_channels > 0U) {
        if (cfg->mel_bins < 8U || (cfg->mel_bins % 8U) != 0U) return LFM_AUDIO_ERR_INVAL;
        const uint32_t C        = cfg->conv_channels;
        const uint32_t flat_dim = C * (cfg->mel_bins >> 3);

        wv.stem.conv_start_w = weights->stem.conv_start_w;
        wv.stem.conv_start_b = weights->stem.conv_start_b;
        wv.stem.conv_mid_w   = weights->stem.conv_mid_w;
        wv.stem.conv_mid_b   = weights->stem.conv_mid_b;
        wv.stem.lin_mid_w    = weights->stem.lin_mid_w;
        wv.stem.lin_mid_b    = weights->stem.lin_mid_b;
        wv.stem.conv_end_w   = weights->stem.conv_end_w;
        wv.stem.conv_end_b   = weights->stem.conv_end_b;
        wv.stem.lin_end_w    = weights->stem.lin_end_w;
        wv.stem.lin_end_b    = weights->stem.lin_end_b;
        wv.stem.lin_out_w    = lfm_tensor_wrap_f32(weights->stem.lin_out_w, cfg->enc_dim, flat_dim);
        wv.stem.lin_out_b    = weights->stem.lin_out_b;
    }

    if (cfg->enc_layers > 0U) {
        if (!weights->layers) return LFM_AUDIO_ERR_INVAL;
        const uint32_t D      = cfg->enc_dim;
        const uint32_t FFN    = cfg->enc_ffn_dim;
        const uint32_t kv_dim = cfg->enc_n_kv_heads * cfg->enc_head_dim;

        for (uint32_t l = 0U; l < cfg->enc_layers; l++) {
            const lfm_enc_layer_weights_t *src = &weights->layers[l];
            enc_layer_views_t             *dst = &wv.layers[l];
            dst->op_norm_w  = src->op_norm_w;
            dst->ffn_norm_w = src->ffn_norm_w;
            dst->w_gate     = lfm_tensor_wrap_f32(src->w_gate, FFN, D);
            dst->w_up       = lfm_tensor_wrap_f32(src->w_up,   FFN, D);
            dst->w_down     = lfm_tensor_wrap_f32(src->w_down, D, FFN);

            if (cfg->layer_types[l] == LFM_ENC_LAYER_SHORTCONV) {
                dst->conv_kernel_w   = src->conv_kernel_w;
                dst->conv_in_proj_w  = lfm_tensor_wrap_f32(src->conv_in_proj_w,  3U * D, D);
                dst->conv_out_proj_w = lfm_tensor_wrap_f32(src->conv_out_proj_w, D,      D);
            } else {
                dst->q_norm_w = src->q_norm_w;
                dst->k_norm_w = src->k_norm_w;
                dst->wq       = lfm_tensor_wrap_f32(src->wq, D,      D);
                dst->wk       = lfm_tensor_wrap_f32(src->wk, kv_dim, D);
                dst->wv       = lfm_tensor_wrap_f32(src->wv, kv_dim, D);
                dst->wo       = lfm_tensor_wrap_f32(src->wo, D,      D);
            }
        }
    }

    wv.final_norm_w = weights->final_norm_w;
    if (cfg->proj_hidden_dim > 0U) {
        wv.proj.norm_w = weights->proj.norm_w;
        wv.proj.norm_b = weights->proj.norm_b;
        wv.proj.w1     = lfm_tensor_wrap_f32(weights->proj.w1, cfg->proj_hidden_dim, cfg->enc_dim);
        wv.proj.b1     = weights->proj.b1;
        wv.proj.w2     = lfm_tensor_wrap_f32(weights->proj.w2, cfg->proj_out_dim, cfg->proj_hidden_dim);
        wv.proj.b2     = weights->proj.b2;
    }

    return enc_init_views(ctx, arena, &wv, cfg);
}

/* Transpose [n_filters, 3(kf), 3(kt)] -> [n_filters, 3(kt), 3(kf)] when loaded from PyTorch GGUF */
static const float *enc_conv2d_k3_transpose_spatial_arena(
    const lfm_tensor_view_t *v,
    lfm_arena_t             *arena) {
    if (!v || !arena) return NULL;
    const float *raw = lfm_tensor_to_f32_arena(v, arena);
    if (!raw || (v->numel % 9ULL) != 0ULL) return NULL;
    size_t n_filters = (size_t)(v->numel / 9ULL);
    float *out = (float *)lfm_arena_alloc(arena, n_filters * 9U * sizeof(float), LFM_CACHE_LINE);
    if (!out) return NULL;
    for (size_t f = 0U; f < n_filters; f++) {
        const float *s = raw + f * 9U;
        float       *d = out + f * 9U;
        for (uint32_t kt = 0U; kt < 3U; kt++) {
            for (uint32_t kf = 0U; kf < 3U; kf++) {
                d[kt * 3U + kf] = s[kf * 3U + kt];
            }
        }
    }
    return out;
}

static const float *enc_conv_dw_to_tap_major(
    const lfm_tensor_view_t *dw,
    uint32_t                 d_model,
    uint32_t                 k_size,
    lfm_arena_t             *arena) {
    if (!dw || !arena || k_size == 0U || k_size > 16U ||
        dw->numel != (uint64_t)d_model * (uint64_t)k_size) {
        return NULL;
    }
    const float *src = lfm_tensor_to_f32_arena(dw, arena);
    if (!src) return NULL;
    float *dst = (float *)lfm_arena_alloc(arena, (size_t)k_size * (size_t)d_model * sizeof(float),
                                           LFM_CACHE_LINE);
    if (!dst) return NULL;

    /* GGML conv_dw has ne=[k_size, d_model] oldest-lag-first; ShortConv expects [k_size][d_model] newest-first */
    if (dw->ne[0] == k_size && dw->ne[1] == d_model) {
        for (uint32_t c = 0U; c < d_model; c++) {
            for (uint32_t t = 0U; t < k_size; t++) {
                dst[(size_t)t * d_model + c] = src[(size_t)c * k_size + (k_size - 1U - t)];
            }
        }
    } else {
        for (uint32_t t = 0U; t < k_size; t++) {
            memcpy(dst + (size_t)t * d_model,
                   src + (size_t)(k_size - 1U - t) * d_model,
                   (size_t)d_model * sizeof(float));
        }
    }
    return dst;
}

lfm_status_t lfm_audio_enc_init_lfm3(
    lfm_audio_enc_ctx_t       *ctx,
    lfm_arena_t               *arena,
    const lfm_dual_gguf_t     *weights,
    const lfm_rpack_t         *sidecar,
    const lfm_audio_enc_cfg_t *cfg) {
    if (!ctx || !arena || !weights || !weights->is_open || !weights->mmproj.map_base || !cfg) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (sidecar && !lfm_rpack_matches_gguf(sidecar, &weights->mmproj)) {
        return LFM_AUDIO_ERR_FORMAT;
    }

    lfm_mmproj_index_t idx;
    lfm_status_t st = lfm_mmproj_index_open(&idx, arena, &weights->mmproj);
    if (st != LFM_AUDIO_OK) return st;

    lfm_mmproj_model_meta_t meta;
    (void)lfm_mmproj_extract_model_meta(&idx, &meta);

    lfm_audio_enc_cfg_t rcfg = *cfg;
    if (rcfg.mel_bins == 0U)        rcfg.mel_bins        = meta.enc_n_mels;
    if (rcfg.enc_dim == 0U)         rcfg.enc_dim         = meta.enc_dim;
    if (rcfg.enc_layers == 0U)      rcfg.enc_layers      = meta.enc_layers;
    if (rcfg.enc_window_size == 0U) rcfg.enc_window_size = meta.enc_window_size;
    if (rcfg.enc_max_seq == 0U)     rcfg.enc_max_seq     = 512U;
    if (rcfg.rms_eps <= 0.0f)       rcfg.rms_eps         = meta.enc_rms_eps > 0.0f ? meta.enc_rms_eps : 1e-5f;
    if (rcfg.rope_theta <= 0.0f)    rcfg.rope_theta      = meta.enc_rope_theta > 0.0f ? meta.enc_rope_theta : 1000000.0f;

    if (rcfg.enc_layers > LFM_AUDIO_ENC_MAX_LAYERS) return LFM_AUDIO_ERR_INVAL;

    enc_weights_views_t wv;
    memset(&wv, 0, sizeof(wv));

    /* 1. Causal 3-stage Conv2d stem (a.conv1d.0/2/3/5/6 + a.pre_encode.out or a.conv_stem.*) */
    const char *const s0w[] = { "a.conv1d.0.weight", "a.conv_stem.0.weight", "a.conv_start.weight" };
    const char *const sow[] = { "a.pre_encode.out.weight", "a.conv_stem.out.weight", "a.conv_out.weight" };
    const lfm_tensor_view_t *tv_c0_probe  = lfm_mmproj_find_any(&idx, s0w, 3U);
    const lfm_tensor_view_t *tv_out_probe = lfm_rpack_resolve_any(sidecar, &idx, sow, 3U);
    if (rcfg.conv_channels == 0U && tv_c0_probe && tv_out_probe) {
        rcfg.conv_channels = (tv_c0_probe->ne[3] > 1U) ? tv_c0_probe->ne[3]
                           : ((tv_c0_probe->ne[2] > 1U) ? tv_c0_probe->ne[2] : 256U);
    }

    if (rcfg.conv_channels > 0U) {
        const char *const s0b[] = { "a.conv1d.0.bias",   "a.conv_stem.0.bias",   "a.conv_start.bias" };
        const char *const s1w[] = { "a.conv1d.2.weight", "a.conv_stem.1.weight", "a.conv_mid.weight" };
        const char *const s1b[] = { "a.conv1d.2.bias",   "a.conv_stem.1.bias",   "a.conv_mid.bias" };
        const char *const s2w[] = { "a.conv1d.3.weight", "a.conv_stem.2.weight", "a.lin_mid.weight" };
        const char *const s2b[] = { "a.conv1d.3.bias",   "a.conv_stem.2.bias",   "a.lin_mid.bias" };
        const char *const s3w[] = { "a.conv1d.5.weight", "a.conv_stem.3.weight", "a.conv_end.weight" };
        const char *const s3b[] = { "a.conv1d.5.bias",   "a.conv_stem.3.bias",   "a.conv_end.bias" };
        const char *const s4w[] = { "a.conv1d.6.weight", "a.conv_stem.4.weight", "a.lin_end.weight" };
        const char *const s4b[] = { "a.conv1d.6.bias",   "a.conv_stem.4.bias",   "a.lin_end.bias" };
        const char *const sob[] = { "a.pre_encode.out.bias",   "a.conv_stem.out.bias",   "a.conv_out.bias" };

        const lfm_tensor_view_t *tv_out = tv_out_probe;
        const lfm_tensor_view_t *tv_c0  = tv_c0_probe;
        const lfm_tensor_view_t *tv_c1  = lfm_mmproj_find_any(&idx, s1w, 3U);
        const lfm_tensor_view_t *tv_c3  = lfm_mmproj_find_any(&idx, s3w, 3U);
        if (!tv_out || !tv_c0 || !tv_c1 || !tv_c3) return LFM_AUDIO_ERR_FORMAT;

        bool is_pytorch_conv1d = (lfm_mmproj_find(&idx, "a.conv1d.0.weight") != NULL);
        if (is_pytorch_conv1d) {
            wv.stem.conv_start_w = enc_conv2d_k3_transpose_spatial_arena(tv_c0, arena);
            wv.stem.conv_mid_w   = enc_conv2d_k3_transpose_spatial_arena(tv_c1, arena);
            wv.stem.conv_end_w   = enc_conv2d_k3_transpose_spatial_arena(tv_c3, arena);
        } else {
            wv.stem.conv_start_w = lfm_tensor_to_f32_arena(tv_c0, arena);
            wv.stem.conv_mid_w   = lfm_tensor_to_f32_arena(tv_c1, arena);
            wv.stem.conv_end_w   = lfm_tensor_to_f32_arena(tv_c3, arena);
        }

        wv.stem.conv_start_b = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, s0b, 3U), arena);
        wv.stem.conv_mid_b   = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, s1b, 3U), arena);
        wv.stem.lin_mid_w    = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, s2w, 3U), arena);
        wv.stem.lin_mid_b    = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, s2b, 3U), arena);
        wv.stem.conv_end_b   = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, s3b, 3U), arena);
        wv.stem.lin_end_w    = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, s4w, 3U), arena);
        wv.stem.lin_end_b    = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, s4b, 3U), arena);
        wv.stem.lin_out_w    = *tv_out;
        wv.stem.lin_out_b    = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, sob, 3U), arena);
    }

    /* 2. 17-layer LFM2 encoder (all 2D projections prefer .rpack AoSoA panels) */
    for (uint32_t l = 0U; l < rcfg.enc_layers; l++) {
        enc_layer_views_t *lw = &wv.layers[l];

        const lfm_tensor_view_t *n1 = lfm_mmproj_find_layer(&idx, "a.blk.%u.ln1.weight", l);
        if (!n1) n1 = lfm_mmproj_find_layer(&idx, "a.blk.%u.attn_norm.weight", l);
        const lfm_tensor_view_t *n2 = lfm_mmproj_find_layer(&idx, "a.blk.%u.ln2.weight", l);
        if (!n2) n2 = lfm_mmproj_find_layer(&idx, "a.blk.%u.ffn_norm.weight", l);

        lw->op_norm_w  = lfm_tensor_to_f32_arena(n1, arena);
        lw->ffn_norm_w = lfm_tensor_to_f32_arena(n2, arena);

        const lfm_tensor_view_t *pw1 = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.conv_pw1.weight", l);
        if (pw1) {
            const lfm_tensor_view_t *dw  = lfm_mmproj_find_layer(&idx, "a.blk.%u.conv_dw.weight", l);
            const lfm_tensor_view_t *pw2 = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.conv_pw2.weight", l);
            if (!dw || !pw2) return LFM_AUDIO_ERR_FORMAT;

            if (rcfg.enc_conv_k == 0U) {
                rcfg.enc_conv_k = (dw->ne[0] < dw->ne[1]) ? dw->ne[0] : dw->ne[1];
            }
            rcfg.layer_types[l] = LFM_ENC_LAYER_SHORTCONV;
            lw->conv_in_proj_w  = *pw1;
            lw->conv_kernel_w   = enc_conv_dw_to_tap_major(dw, rcfg.enc_dim, rcfg.enc_conv_k, arena);
            lw->conv_out_proj_w = *pw2;
        } else {
            const lfm_tensor_view_t *wq   = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.attn_q.weight",   l);
            const lfm_tensor_view_t *wk   = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.attn_k.weight",   l);
            const lfm_tensor_view_t *wv_t = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.attn_v.weight",   l);
            const lfm_tensor_view_t *wo   = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.attn_out.weight", l);
            const lfm_tensor_view_t *qn   = lfm_mmproj_find_layer(&idx, "a.blk.%u.attn_q_norm.weight", l);
            const lfm_tensor_view_t *kn   = lfm_mmproj_find_layer(&idx, "a.blk.%u.attn_k_norm.weight", l);
            if (!wq || !wk || !wv_t || !wo) return LFM_AUDIO_ERR_FORMAT;

            if (rcfg.enc_head_dim == 0U) {
                rcfg.enc_head_dim = qn ? qn->ne[0] :
                    (meta.enc_n_heads > 0U ? (rcfg.enc_dim / meta.enc_n_heads) : 96U);
            }
            if (rcfg.enc_n_heads == 0U)    rcfg.enc_n_heads    = rcfg.enc_dim / rcfg.enc_head_dim;
            if (rcfg.enc_n_kv_heads == 0U) rcfg.enc_n_kv_heads = wk->ne[1] / rcfg.enc_head_dim;

            rcfg.layer_types[l] = LFM_ENC_LAYER_GQA;
            lw->wq       = *wq;
            lw->wk       = *wk;
            lw->wv       = *wv_t;
            lw->wo       = *wo;
            lw->q_norm_w = lfm_tensor_to_f32_arena(qn, arena);
            lw->k_norm_w = lfm_tensor_to_f32_arena(kn, arena);
        }

        const lfm_tensor_view_t *fg = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.ffn_gate.weight", l);
        const lfm_tensor_view_t *fu = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.ffn_up.weight",   l);
        const lfm_tensor_view_t *fd = lfm_rpack_resolve_layer(sidecar, &idx, "a.blk.%u.ffn_down.weight", l);
        if (!fg || !fu || !fd) return LFM_AUDIO_ERR_FORMAT;

        if (rcfg.enc_ffn_dim == 0U) rcfg.enc_ffn_dim = fd->ne[0];
        lw->w_gate = *fg;
        lw->w_up   = *fu;
        lw->w_down = *fd;
    }

    /* 3. Final post_ln + 2-layer MLP projector (mm.a.mlp.0 LayerNorm + .1 Linear + GELU + .3 Linear) */
    const char *const fn_a[] = { "a.post_ln.weight", "a.norm.weight" };
    wv.final_norm_w = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, fn_a, 2U), arena);

    const lfm_tensor_view_t *pn_w_view = lfm_mmproj_find(&idx, "mm.a.mlp.0.weight");
    const lfm_tensor_view_t *pn_b_view = lfm_mmproj_find(&idx, "mm.a.mlp.0.bias");
    const lfm_tensor_view_t *tv_p1     = NULL;
    const lfm_tensor_view_t *tv_p1_b   = NULL;

    /* Distinguish real GGUF mm.a.mlp.0 LayerNorm(1D) + .1/.3 Linears vs legacy mm.a.0/.2 Linears */
    if (pn_w_view && pn_w_view->n_dims == 1U) {
        wv.proj.norm_w = lfm_tensor_to_f32_arena(pn_w_view, arena);
        wv.proj.norm_b = lfm_tensor_to_f32_arena(pn_b_view, arena);
        const char *const p1_w[] = { "mm.a.mlp.1.weight", "mm.a.0.weight" };
        const char *const p1_b[] = { "mm.a.mlp.1.bias",   "mm.a.0.bias" };
        tv_p1   = lfm_rpack_resolve_any(sidecar, &idx, p1_w, 2U);
        tv_p1_b = lfm_mmproj_find_any(&idx, p1_b, 2U);
        rcfg.proj_use_gelu = true;
    } else {
        const char *const pn_a[] = { "mm.a.norm.weight", "a.proj.norm.weight" };
        const char *const pnb_a[]= { "mm.a.norm.bias",   "a.proj.norm.bias" };
        const char *const p1_w[] = { "mm.a.0.weight", "mm.a.mlp.0.weight", "mm.a.mlp.1.weight" };
        const char *const p1_b[] = { "mm.a.0.bias",   "mm.a.mlp.0.bias",   "mm.a.mlp.1.bias" };
        wv.proj.norm_w = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, pn_a, 2U), arena);
        wv.proj.norm_b = lfm_tensor_to_f32_arena(lfm_mmproj_find_any(&idx, pnb_a, 2U), arena);
        tv_p1   = lfm_rpack_resolve_any(sidecar, &idx, p1_w, 3U);
        tv_p1_b = lfm_mmproj_find_any(&idx, p1_b, 3U);
    }

    const char *const p2_w[] = { "mm.a.mlp.3.weight", "mm.a.2.weight", "mm.a.mlp.2.weight" };
    const char *const p2_b[] = { "mm.a.mlp.3.bias",   "mm.a.2.bias",   "mm.a.mlp.2.bias" };
    const lfm_tensor_view_t *tv_p2   = lfm_rpack_resolve_any(sidecar, &idx, p2_w, 3U);
    const lfm_tensor_view_t *tv_p2_b = lfm_mmproj_find_any(&idx, p2_b, 3U);

    if (tv_p1 && tv_p2) {
        if (rcfg.proj_hidden_dim == 0U) rcfg.proj_hidden_dim = tv_p1->ne[1];
        if (rcfg.proj_out_dim == 0U)    rcfg.proj_out_dim    = tv_p2->ne[1];
        wv.proj.w1 = *tv_p1;
        wv.proj.b1 = lfm_tensor_to_f32_arena(tv_p1_b, arena);
        wv.proj.w2 = *tv_p2;
        wv.proj.b2 = lfm_tensor_to_f32_arena(tv_p2_b, arena);
    }

    return enc_init_views(ctx, arena, &wv, &rcfg);
}

lfm_status_t lfm_audio_enc_set_threadpool(
    lfm_audio_enc_ctx_t *ctx,
    lfm_threadpool_t    *tp) {
    if (!ctx || !ctx->priv) return LFM_AUDIO_ERR_INVAL;
    ((lfm_enc_priv_t *)ctx->priv)->tp = tp;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_audio_enc_reset(lfm_audio_enc_ctx_t *ctx) {
    if (!ctx || !ctx->vtbl || !ctx->vtbl->reset) return LFM_AUDIO_ERR_INVAL;
    return ctx->vtbl->reset(ctx);
}

/* --------------------------------------------------------------------------
 * Sub-Stage & End-to-End APIs
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_conv2d_subsample_step(
    lfm_audio_enc_ctx_t *ctx,
    const float         *mel_chunk,
    uint32_t             n_frames,
    float               *out_feats,
    uint32_t             max_out_frames,
    uint32_t            *out_n_frames) {
    if (!ctx || !ctx->priv || !out_n_frames) return LFM_AUDIO_ERR_INVAL;
    if ((n_frames > 0U && !mel_chunk) || (max_out_frames > 0U && !out_feats)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_enc_priv_t *priv = (lfm_enc_priv_t *)ctx->priv;
    const lfm_audio_enc_cfg_t *cfg = &ctx->cfg;
    if (!priv->has_stem) return LFM_AUDIO_ERR_INVAL;

    *out_n_frames = 0U;
    if (n_frames == 0U) return LFM_AUDIO_OK;

    const uint32_t C        = cfg->conv_channels;
    const uint32_t mel_bins = cfg->mel_bins;
    const uint32_t enc_dim  = cfg->enc_dim;
    uint32_t       emitted  = 0U;

    for (uint32_t f = 0U; f < n_frames; f++) {
        bool will_emit = priv->s1_has_even && priv->s2_has_even && priv->s3_has_even;
        if (will_emit && emitted >= max_out_frames) {
            *out_n_frames = emitted;
            return LFM_AUDIO_ERR_FULL;
        }
        if (!conv2d_push_one_mel_frame(priv, C, mel_chunk + (size_t)f * (size_t)mel_bins)) {
            continue;
        }
        lfm_status_t st = lfm_gemm_f32_weight_mt(
            priv->tp, &priv->wv.stem.lin_out_w, priv->wv.stem.lin_out_b,
            priv->s3_out, 1U, out_feats + (size_t)emitted * (size_t)enc_dim);
        if (st != LFM_AUDIO_OK) {
            *out_n_frames = emitted;
            return st;
        }
        emitted++;
    }

    *out_n_frames = emitted;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_audio_enc_layers_step(
    lfm_audio_enc_ctx_t *ctx,
    const float         *in_feats,
    uint32_t             n_tokens,
    float               *out_feats) {
    if (!ctx || !ctx->priv || !in_feats || !out_feats) return LFM_AUDIO_ERR_INVAL;
    if (n_tokens == 0U) return LFM_AUDIO_OK;

    lfm_enc_priv_t *priv = (lfm_enc_priv_t *)ctx->priv;
    const lfm_audio_enc_cfg_t *cfg = &ctx->cfg;
    if (!priv->has_layers) return LFM_AUDIO_ERR_INVAL;

    const uint32_t D          = cfg->enc_dim;
    const uint32_t FFN        = cfg->enc_ffn_dim;
    const uint32_t n_heads    = cfg->enc_n_heads;
    const uint32_t n_kv_heads = cfg->enc_n_kv_heads;
    const uint32_t head_dim   = cfg->enc_head_dim;
    const float    eps        = cfg->rms_eps;
    const float    theta      = cfg->rope_theta;
    const float    attn_scale = (head_dim > 0U) ? (1.0f / sqrtf((float)head_dim)) : 1.0f;

    for (uint32_t t = 0U; t < n_tokens; t++) {
        const uint32_t pos = priv->token_pos;
        memcpy(priv->buf_cur, in_feats + (size_t)t * (size_t)D, (size_t)D * sizeof(float));

        for (uint32_t l = 0U; l < cfg->enc_layers; l++) {
            const enc_layer_views_t *lw = &priv->wv.layers[l];
            lfm_status_t st;

            enc_rmsnorm_f32(priv->buf_cur, lw->op_norm_w, D, eps, priv->buf_norm);

            if (cfg->layer_types[l] == LFM_ENC_LAYER_SHORTCONV) {
                st = lfm_gemm_f32_weight_mt(priv->tp, &lw->conv_in_proj_w, NULL,
                                            priv->buf_norm, 1U, priv->buf_bcx);
                if (st != LFM_AUDIO_OK) return st;

                const float *b_in = priv->buf_bcx;
                const float *c_in = priv->buf_bcx + D;
                const float *x_in = priv->buf_bcx + (size_t)2U * (size_t)D;

                st = lfm3_shortconv_step(&priv->conv_states[l], b_in, c_in, x_in,
                                         lw->conv_kernel_w, priv->buf_gated);
                if (st != LFM_AUDIO_OK) return st;

                st = lfm_gemm_f32_weight_mt(priv->tp, &lw->conv_out_proj_w, NULL,
                                            priv->buf_gated, 1U, priv->buf_proj);
                if (st != LFM_AUDIO_OK) return st;
            } else {
                if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->wq, NULL, priv->buf_norm, 1U, priv->buf_q)) != LFM_AUDIO_OK) return st;
                if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->wk, NULL, priv->buf_norm, 1U, priv->buf_k)) != LFM_AUDIO_OK) return st;
                if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->wv, NULL, priv->buf_norm, 1U, priv->buf_v)) != LFM_AUDIO_OK) return st;

                if (lw->q_norm_w) {
                    for (uint32_t h = 0U; h < n_heads; h++) {
                        float *qh = priv->buf_q + (size_t)h * (size_t)head_dim;
                        enc_rmsnorm_f32(qh, lw->q_norm_w, head_dim, eps, qh);
                    }
                }
                if (lw->k_norm_w) {
                    for (uint32_t h = 0U; h < n_kv_heads; h++) {
                        float *kh = priv->buf_k + (size_t)h * (size_t)head_dim;
                        enc_rmsnorm_f32(kh, lw->k_norm_w, head_dim, eps, kh);
                    }
                }

                if ((st = lfm3_rope_apply(priv->buf_q, n_heads,    head_dim, head_dim, pos, theta)) != LFM_AUDIO_OK) return st;
                if ((st = lfm3_rope_apply(priv->buf_k, n_kv_heads, head_dim, head_dim, pos, theta)) != LFM_AUDIO_OK) return st;
                if ((st = lfm3_swa_step(&priv->kv_caches[l], priv->buf_q, priv->buf_k, priv->buf_v,
                                        n_heads, attn_scale, priv->buf_attn)) != LFM_AUDIO_OK) return st;
                if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->wo, NULL, priv->buf_attn, 1U, priv->buf_proj)) != LFM_AUDIO_OK) return st;
            }

            enc_add_inplace_f32(priv->buf_cur, priv->buf_proj, D);

            enc_rmsnorm_f32(priv->buf_cur, lw->ffn_norm_w, D, eps, priv->buf_norm);
            if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->w_gate, NULL, priv->buf_norm, 1U, priv->buf_ffn_gate)) != LFM_AUDIO_OK) return st;
            if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->w_up,   NULL, priv->buf_norm, 1U, priv->buf_ffn_up))   != LFM_AUDIO_OK) return st;

            for (uint32_t i = 0U; i < FFN; i++) {
                priv->buf_ffn_gate[i] = enc_silu_f32(priv->buf_ffn_gate[i]) * priv->buf_ffn_up[i];
            }

            if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->w_down, NULL, priv->buf_ffn_gate, 1U, priv->buf_proj)) != LFM_AUDIO_OK) return st;
            enc_add_inplace_f32(priv->buf_cur, priv->buf_proj, D);
        }

        float *dst = out_feats + (size_t)t * (size_t)D;
        if (priv->wv.final_norm_w) {
            enc_rmsnorm_f32(priv->buf_cur, priv->wv.final_norm_w, D, eps, dst);
        } else {
            memcpy(dst, priv->buf_cur, (size_t)D * sizeof(float));
        }
        priv->token_pos++;
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_audio_projector_step(
    const lfm_audio_enc_ctx_t *ctx,
    const float               *in_feats,
    uint32_t                   n_tokens,
    float                     *out_embd) {
    if (!ctx || !ctx->priv || !in_feats || !out_embd) return LFM_AUDIO_ERR_INVAL;
    if (n_tokens == 0U) return LFM_AUDIO_OK;

    lfm_enc_priv_t *priv = (lfm_enc_priv_t *)ctx->priv;
    if (!priv->has_proj) return LFM_AUDIO_ERR_INVAL;

    const lfm_audio_enc_cfg_t *cfg     = &ctx->cfg;
    const enc_proj_views_t    *pw      = &priv->wv.proj;
    const uint32_t             in_dim  = cfg->enc_dim;
    const uint32_t             hid_dim = cfg->proj_hidden_dim;
    const uint32_t             out_dim = cfg->proj_out_dim;

    for (uint32_t t = 0U; t < n_tokens; t++) {
        const float *x   = in_feats + (size_t)t * (size_t)in_dim;
        const float *src = x;

        if (pw->norm_w) {
            if (pw->norm_b) {
                enc_layernorm_f32(x, pw->norm_w, pw->norm_b, in_dim, cfg->rms_eps, priv->buf_proj_norm);
            } else {
                enc_rmsnorm_f32(x, pw->norm_w, in_dim, cfg->rms_eps, priv->buf_proj_norm);
            }
            src = priv->buf_proj_norm;
        }

        lfm_status_t st = lfm_gemm_f32_weight_mt(priv->tp, &pw->w1, pw->b1, src, 1U, priv->buf_proj_hid);
        if (st != LFM_AUDIO_OK) return st;

        if (cfg->proj_use_gelu) {
            for (uint32_t i = 0U; i < hid_dim; i++) {
                priv->buf_proj_hid[i] = enc_gelu_erf_f32(priv->buf_proj_hid[i]);
            }
        } else {
            for (uint32_t i = 0U; i < hid_dim; i++) {
                priv->buf_proj_hid[i] = enc_silu_f32(priv->buf_proj_hid[i]);
            }
        }

        st = lfm_gemm_f32_weight_mt(priv->tp, &pw->w2, pw->b2, priv->buf_proj_hid,
                                    1U, out_embd + (size_t)t * (size_t)out_dim);
        if (st != LFM_AUDIO_OK) return st;
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_audio_enc_push_mel(
    lfm_audio_enc_ctx_t *ctx,
    const float         *mel_frames,
    uint32_t             n_mel_frames,
    float               *out_embd_2048,
    uint32_t             max_tokens,
    uint32_t            *out_n_tokens) {
    if (!ctx || !ctx->vtbl || !ctx->vtbl->push_mel_frames) return LFM_AUDIO_ERR_INVAL;
    return ctx->vtbl->push_mel_frames(ctx, mel_frames, n_mel_frames,
                                      out_embd_2048, max_tokens, out_n_tokens);
}

lfm_status_t lfm_audio_enc_flush(
    lfm_audio_enc_ctx_t *ctx,
    float               *out_embd_2048,
    uint32_t             max_out_tokens,
    uint32_t            *out_n_tokens) {
    if (!ctx || !ctx->priv || !out_n_tokens) return LFM_AUDIO_ERR_INVAL;
    lfm_enc_priv_t *priv = (lfm_enc_priv_t *)ctx->priv;
    *out_n_tokens = 0U;

    if (!priv->has_stem) return LFM_AUDIO_OK;
    if (!priv->s1_has_even && !priv->s2_has_even && !priv->s3_has_even) {
        return LFM_AUDIO_OK;
    }
    if (max_out_tokens < 1U || !out_embd_2048) {
        return LFM_AUDIO_ERR_FULL;
    }

    if (!conv2d_flush_remaining_stages(priv, ctx->cfg.conv_channels)) {
        return LFM_AUDIO_OK;
    }

    lfm_status_t st = enc_emit_current_stem_token(ctx, out_embd_2048);
    if (st != LFM_AUDIO_OK) return st;

    *out_n_tokens = 1U;
    return LFM_AUDIO_OK;
}
