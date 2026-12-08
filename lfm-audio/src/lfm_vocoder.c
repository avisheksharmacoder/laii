#include "lfm_vocoder.h"
#include "lfm_gguf_mmproj.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LFM_VOC_AVX2 1
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define LFM_VOC_NEON 1
#endif

#define LFM_VOC_PI  3.14159265358979323846
#define LFM_VOC_TAU 6.28318530717958647692

#define TW256_OFF_S1    0U
#define TW256_OFF_S2   96U
#define TW256_OFF_S3  192U
#define TW256_TOTAL   576U

/* ============================================================================
 * SECTION 1: Mixed-Radix (256 x 5) 1280-pt IRFFT & Streaming COLA WOLA
 * ============================================================================ */

static void istft_recompute_steady_cola(lfm_istft_1280_t *istft) {
    const uint32_t hop = LFM3_CODEC_HOP_LEN; /* 320 */
    const float    fl  = (istft->ola_den_floor > 0.0f) ? istft->ola_den_floor : 1e-8f;

    for (uint32_t n = 0U; n < hop; ++n) {
        double sum_w2 = 0.0;
        for (uint32_t m = 0U; m < 4U; ++m) {
            double wval = (double)istft->synth_win[n + m * hop];
            sum_w2 += wval * wval;
        }
        istft->steady_inv_den[n] = (sum_w2 > (double)fl) ? (float)(1.0 / sum_w2) : 0.0f;
    }
}

lfm_status_t lfm_istft_1280_init(lfm_istft_1280_t *ctx, lfm_arena_t *arena) {
    if (!ctx || !arena) return LFM_AUDIO_ERR_INVAL;
    memset(ctx, 0, sizeof(*ctx));

    ctx->synth_win      = (float *)lfm_arena_alloc(arena, LFM3_CODEC_N_FFT * sizeof(float), LFM_CACHE_LINE);
    ctx->win_sq         = (float *)lfm_arena_alloc(arena, LFM3_CODEC_N_FFT * sizeof(float), LFM_CACHE_LINE);
    ctx->twiddles_256   = (float *)lfm_arena_alloc(arena, TW256_TOTAL * sizeof(float), LFM_CACHE_LINE);
    ctx->twiddles_5     = (float *)lfm_arena_alloc(arena, 8U * 256U * sizeof(float), LFM_CACHE_LINE);
    ctx->ifft_scratch   = (float *)lfm_arena_alloc(arena, 5120U * sizeof(float), LFM_CACHE_LINE);
    ctx->ola_ring       = (float *)lfm_arena_alloc(arena, LFM3_CODEC_N_FFT * sizeof(float), LFM_CACHE_LINE);
    ctx->ola_den_ring   = (float *)lfm_arena_alloc(arena, LFM3_CODEC_N_FFT * sizeof(float), LFM_CACHE_LINE);
    ctx->steady_inv_den = (float *)lfm_arena_alloc(arena, LFM3_CODEC_HOP_LEN * sizeof(float), LFM_CACHE_LINE);

    if (!ctx->synth_win || !ctx->win_sq || !ctx->twiddles_256 || !ctx->twiddles_5 ||
        !ctx->ifft_scratch || !ctx->ola_ring || !ctx->ola_den_ring || !ctx->steady_inv_den) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    for (uint32_t n = 0U; n < LFM3_CODEC_N_FFT; ++n) {
        double wval = 0.5 * (1.0 - cos(LFM_VOC_TAU * (double)n / (double)LFM3_CODEC_N_FFT));
        ctx->synth_win[n] = (float)wval;
        ctx->win_sq[n]    = (float)(wval * wval);
    }

    const uint32_t stages_m[3]   = { 4U, 16U, 64U };
    const uint32_t stages_str[3] = { 16U, 16U, 64U };
    const uint32_t stages_off[3] = { TW256_OFF_S1, TW256_OFF_S2, TW256_OFF_S3 };
    for (uint32_t s = 0U; s < 3U; ++s) {
        uint32_t m      = stages_m[s];
        uint32_t stride = stages_str[s];
        float   *base   = ctx->twiddles_256 + stages_off[s];
        for (uint32_t a = 1U; a <= 3U; ++a) {
            float *tw_r = base + (a - 1U) * 2U * stride;
            float *tw_i = tw_r + stride;
            for (uint32_t p = 0U; p < m; ++p) {
                double ang = LFM_VOC_TAU * (double)(p * a) / (double)(4U * m);
                tw_r[p] = (float)cos(ang);
                tw_i[p] = (float)sin(ang);
            }
        }
    }

    for (uint32_t k0 = 1U; k0 <= 4U; ++k0) {
        float *tw_r = ctx->twiddles_5 + (k0 - 1U) * 256U;
        float *tw_i = ctx->twiddles_5 + (4U + k0 - 1U) * 256U;
        for (uint32_t n1 = 0U; n1 < 256U; ++n1) {
            double ang = LFM_VOC_TAU * (double)(n1 * k0) / (double)LFM3_CODEC_N_FFT;
            tw_r[n1] = (float)cos(ang);
            tw_i[n1] = (float)sin(ang);
        }
    }

    ctx->ola_den_floor = 1e-8f;
    ctx->cola_mode     = LFM_ISTFT_COLA_STEADY_STATE;
    istft_recompute_steady_cola(ctx);
    lfm_istft_1280_reset(ctx);
    return LFM_AUDIO_OK;
}

void lfm_istft_1280_reset(lfm_istft_1280_t *ctx) {
    if (!ctx) return;
    if (ctx->ola_ring)     memset(ctx->ola_ring,     0, LFM3_CODEC_N_FFT * sizeof(float));
    if (ctx->ola_den_ring) memset(ctx->ola_den_ring, 0, LFM3_CODEC_N_FFT * sizeof(float));
    ctx->ola_pos = 0U;
}

lfm_status_t lfm_istft_1280_set_window(lfm_istft_1280_t *ctx, const float *window_1280) {
    if (!ctx || !ctx->synth_win || !ctx->win_sq || !ctx->steady_inv_den || !window_1280) {
        return LFM_AUDIO_ERR_INVAL;
    }
    memcpy(ctx->synth_win, window_1280, LFM3_CODEC_N_FFT * sizeof(float));
    for (uint32_t n = 0U; n < LFM3_CODEC_N_FFT; ++n) {
        float wval = window_1280[n];
        ctx->win_sq[n] = wval * wval;
    }
    istft_recompute_steady_cola(ctx);
    lfm_istft_1280_reset(ctx);
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_istft_1280_set_cola_mode(lfm_istft_1280_t     *ctx,
                                          lfm_istft_cola_mode_t mode,
                                          float                 den_floor) {
    if (!ctx || !ctx->steady_inv_den) return LFM_AUDIO_ERR_INVAL;
    if (mode != LFM_ISTFT_COLA_STEADY_STATE && mode != LFM_ISTFT_COLA_DYNAMIC_ENVELOPE) {
        return LFM_AUDIO_ERR_INVAL;
    }
    ctx->cola_mode     = mode;
    ctx->ola_den_floor = (den_floor > 0.0f) ? den_floor : 1e-8f;
    istft_recompute_steady_cola(ctx);
    return LFM_AUDIO_OK;
}

static void irfft_unpack_mod5(const float *in_re_641,
                              const float *in_im_641,
                              float       *dst_re_5x256,
                              float       *dst_im_5x256) {
    dst_re_5x256[0]   = in_re_641[0];
    dst_im_5x256[0]   = 0.0f;
    dst_re_5x256[128] = in_re_641[640];
    dst_im_5x256[128] = 0.0f;

    uint32_t k0 = 1U;
    uint32_t k1 = 0U;
    for (uint32_t k = 1U; k < 640U; ++k) {
        float kr = in_re_641[k];
        float ki = in_im_641[k];
        dst_re_5x256[k0 * 256U + k1] = kr;
        dst_im_5x256[k0 * 256U + k1] = ki;

        uint32_t mk0 = (k0 == 0U) ? 0U : (5U - k0);
        uint32_t mk1 = (k0 == 0U) ? (256U - k1) : (255U - k1);
        dst_re_5x256[mk0 * 256U + mk1] =  kr;
        dst_im_5x256[mk0 * 256U + mk1] = -ki;

        ++k0;
        if (k0 == 5U) {
            k0 = 0U;
            ++k1;
        }
    }
}

static void ifft_256_stockham(const float *tw256,
                              float       *buf0_r,
                              float       *buf0_i,
                              float       *buf1_r,
                              float       *buf1_i) {
    for (uint32_t j = 0U; j < 64U; ++j) {
        float z0r = buf0_r[j],        z0i = buf0_i[j];
        float z1r = buf0_r[64U  + j], z1i = buf0_i[64U  + j];
        float z2r = buf0_r[128U + j], z2i = buf0_i[128U + j];
        float z3r = buf0_r[192U + j], z3i = buf0_i[192U + j];

        float t0r = z0r + z2r, t0i = z0i + z2i;
        float t1r = z0r - z2r, t1i = z0i - z2i;
        float t2r = z1r + z3r, t2i = z1i + z3i;
        float t3r = z1r - z3r, t3i = z1i - z3i;

        uint32_t base = j * 4U;
        buf1_r[base + 0U] = t0r + t2r; buf1_i[base + 0U] = t0i + t2i;
        buf1_r[base + 1U] = t1r - t3i; buf1_i[base + 1U] = t1i + t3r;
        buf1_r[base + 2U] = t0r - t2r; buf1_i[base + 2U] = t0i - t2i;
        buf1_r[base + 3U] = t1r + t3i; buf1_i[base + 3U] = t1i - t3r;
    }

    const uint32_t stages_m[3]   = { 4U, 16U, 64U };
    const uint32_t stages_l[3]   = { 16U, 4U, 1U };
    const uint32_t stages_str[3] = { 16U, 16U, 64U };
    const uint32_t stages_off[3] = { TW256_OFF_S1, TW256_OFF_S2, TW256_OFF_S3 };

    for (uint32_t s = 0U; s < 3U; ++s) {
        const float *in_r  = (s & 1U) ? buf0_r : buf1_r;
        const float *in_i  = (s & 1U) ? buf0_i : buf1_i;
        float       *out_r = (s & 1U) ? buf1_r : buf0_r;
        float       *out_i = (s & 1U) ? buf1_i : buf0_i;

        uint32_t m      = stages_m[s];
        uint32_t L      = stages_l[s];
        uint32_t stride = stages_str[s];
        const float *tw = tw256 + stages_off[s];

        const float *tw1r = tw + 0U * stride, *tw1i = tw1r + stride;
        const float *tw2r = tw + 2U * stride, *tw2i = tw2r + stride;
        const float *tw3r = tw + 4U * stride, *tw3i = tw3r + stride;

        for (uint32_t j = 0U; j < L; ++j) {
            const float *p0r = in_r + j * m,  *p0i = in_i + j * m;
            const float *p1r = p0r  + 64U,    *p1i = p0i  + 64U;
            const float *p2r = p0r  + 128U,   *p2i = p0i  + 128U;
            const float *p3r = p0r  + 192U,   *p3i = p0i  + 192U;

            float *q0r = out_r + j * (4U * m), *q0i = out_i + j * (4U * m);
            float *q1r = q0r   + m,            *q1i = q0i   + m;
            float *q2r = q0r   + 2U * m,       *q2i = q0i   + 2U * m;
            float *q3r = q0r   + 3U * m,       *q3i = q0i   + 3U * m;

            uint32_t p = 0U;
#if defined(LFM_VOC_AVX2)
            for (; p + 8U <= m; p += 8U) {
                __m256 a0r = _mm256_load_ps(p0r + p), a0i = _mm256_load_ps(p0i + p);
                __m256 b1r = _mm256_load_ps(p1r + p), b1i = _mm256_load_ps(p1i + p);
                __m256 b2r = _mm256_load_ps(p2r + p), b2i = _mm256_load_ps(p2i + p);
                __m256 b3r = _mm256_load_ps(p3r + p), b3i = _mm256_load_ps(p3i + p);

                __m256 w1r = _mm256_load_ps(tw1r + p), w1i = _mm256_load_ps(tw1i + p);
                __m256 w2r = _mm256_load_ps(tw2r + p), w2i = _mm256_load_ps(tw2i + p);
                __m256 w3r = _mm256_load_ps(tw3r + p), w3i = _mm256_load_ps(tw3i + p);

                __m256 a1r = _mm256_fmsub_ps(b1r, w1r, _mm256_mul_ps(b1i, w1i));
                __m256 a1i = _mm256_fmadd_ps(b1r, w1i, _mm256_mul_ps(b1i, w1r));
                __m256 a2r = _mm256_fmsub_ps(b2r, w2r, _mm256_mul_ps(b2i, w2i));
                __m256 a2i = _mm256_fmadd_ps(b2r, w2i, _mm256_mul_ps(b2i, w2r));
                __m256 a3r = _mm256_fmsub_ps(b3r, w3r, _mm256_mul_ps(b3i, w3i));
                __m256 a3i = _mm256_fmadd_ps(b3r, w3i, _mm256_mul_ps(b3i, w3r));

                __m256 t0r = _mm256_add_ps(a0r, a2r), t0i = _mm256_add_ps(a0i, a2i);
                __m256 t1r = _mm256_sub_ps(a0r, a2r), t1i = _mm256_sub_ps(a0i, a2i);
                __m256 t2r = _mm256_add_ps(a1r, a3r), t2i = _mm256_add_ps(a1i, a3i);
                __m256 t3r = _mm256_sub_ps(a1r, a3r), t3i = _mm256_sub_ps(a1i, a3i);

                _mm256_storeu_ps(q0r + p, _mm256_add_ps(t0r, t2r));
                _mm256_storeu_ps(q0i + p, _mm256_add_ps(t0i, t2i));
                _mm256_storeu_ps(q1r + p, _mm256_sub_ps(t1r, t3i));
                _mm256_storeu_ps(q1i + p, _mm256_add_ps(t1i, t3r));
                _mm256_storeu_ps(q2r + p, _mm256_sub_ps(t0r, t2r));
                _mm256_storeu_ps(q2i + p, _mm256_sub_ps(t0i, t2i));
                _mm256_storeu_ps(q3r + p, _mm256_add_ps(t1r, t3i));
                _mm256_storeu_ps(q3i + p, _mm256_sub_ps(t1i, t3r));
            }
#elif defined(LFM_VOC_NEON)
            for (; p + 4U <= m; p += 4U) {
                float32x4_t a0r = vld1q_f32(p0r + p), a0i = vld1q_f32(p0i + p);
                float32x4_t b1r = vld1q_f32(p1r + p), b1i = vld1q_f32(p1i + p);
                float32x4_t b2r = vld1q_f32(p2r + p), b2i = vld1q_f32(p2i + p);
                float32x4_t b3r = vld1q_f32(p3r + p), b3i = vld1q_f32(p3i + p);

                float32x4_t w1r = vld1q_f32(tw1r + p), w1i = vld1q_f32(tw1i + p);
                float32x4_t w2r = vld1q_f32(tw2r + p), w2i = vld1q_f32(tw2i + p);
                float32x4_t w3r = vld1q_f32(tw3r + p), w3i = vld1q_f32(tw3i + p);

                float32x4_t a1r = vsubq_f32(vmulq_f32(b1r, w1r), vmulq_f32(b1i, w1i));
                float32x4_t a1i = vaddq_f32(vmulq_f32(b1r, w1i), vmulq_f32(b1i, w1r));
                float32x4_t a2r = vsubq_f32(vmulq_f32(b2r, w2r), vmulq_f32(b2i, w2i));
                float32x4_t a2i = vaddq_f32(vmulq_f32(b2r, w2i), vmulq_f32(b2i, w2r));
                float32x4_t a3r = vsubq_f32(vmulq_f32(b3r, w3r), vmulq_f32(b3i, w3i));
                float32x4_t a3i = vaddq_f32(vmulq_f32(b3r, w3i), vmulq_f32(b3i, w3r));

                float32x4_t t0r = vaddq_f32(a0r, a2r), t0i = vaddq_f32(a0i, a2i);
                float32x4_t t1r = vsubq_f32(a0r, a2r), t1i = vsubq_f32(a0i, a2i);
                float32x4_t t2r = vaddq_f32(a1r, a3r), t2i = vaddq_f32(a1i, a3i);
                float32x4_t t3r = vsubq_f32(a1r, a3r), t3i = vsubq_f32(a1i, a3i);

                vst1q_f32(q0r + p, vaddq_f32(t0r, t2r));
                vst1q_f32(q0i + p, vaddq_f32(t0i, t2i));
                vst1q_f32(q1r + p, vsubq_f32(t1r, t3i));
                vst1q_f32(q1i + p, vaddq_f32(t1i, t3r));
                vst1q_f32(q2r + p, vsubq_f32(t0r, t2r));
                vst1q_f32(q2i + p, vsubq_f32(t0i, t2i));
                vst1q_f32(q3r + p, vaddq_f32(t1r, t3i));
                vst1q_f32(q3i + p, vsubq_f32(t1i, t3r));
            }
#endif
            for (; p < m; ++p) {
                float a0r = p0r[p], a0i = p0i[p];
                float a1r = p1r[p] * tw1r[p] - p1i[p] * tw1i[p];
                float a1i = p1r[p] * tw1i[p] + p1i[p] * tw1r[p];
                float a2r = p2r[p] * tw2r[p] - p2i[p] * tw2i[p];
                float a2i = p2r[p] * tw2i[p] + p2i[p] * tw2r[p];
                float a3r = p3r[p] * tw3r[p] - p3i[p] * tw3i[p];
                float a3i = p3r[p] * tw3i[p] + p3i[p] * tw3r[p];

                float t0r = a0r + a2r, t0i = a0i + a2i;
                float t1r = a0r - a2r, t1i = a0i - a2i;
                float t2r = a1r + a3r, t2i = a1i + a3i;
                float t3r = a1r - a3r, t3i = a1i - a3i;

                q0r[p] = t0r + t2r; q0i[p] = t0i + t2i;
                q1r[p] = t1r - t3i; q1i[p] = t1i + t3r;
                q2r[p] = t0r - t2r; q2i[p] = t0i - t2i;
                q3r[p] = t1r + t3i; q3i[p] = t1i - t3r;
            }
        }
    }
}

static void irfft_combine_5x256_real(const float *tw5,
                                     const float *rows_re,
                                     float       *out_time_1280) {
    const float *rows_im = rows_re + 1280U;
    const float *r0 = rows_re + 0U * 256U;
    const float *r1 = rows_re + 1U * 256U, *i1 = rows_im + 1U * 256U;
    const float *r2 = rows_re + 2U * 256U, *i2 = rows_im + 2U * 256U;
    const float *r3 = rows_re + 3U * 256U, *i3 = rows_im + 3U * 256U;
    const float *r4 = rows_re + 4U * 256U, *i4 = rows_im + 4U * 256U;

    const float *tw1r = tw5 + 0U * 256U, *tw1i = tw5 + 4U * 256U;
    const float *tw2r = tw5 + 1U * 256U, *tw2i = tw5 + 5U * 256U;
    const float *tw3r = tw5 + 2U * 256U, *tw3i = tw5 + 6U * 256U;
    const float *tw4r = tw5 + 3U * 256U, *tw4i = tw5 + 7U * 256U;

    float *y0 = out_time_1280 + 0U * 256U;
    float *y1 = out_time_1280 + 1U * 256U;
    float *y2 = out_time_1280 + 2U * 256U;
    float *y3 = out_time_1280 + 3U * 256U;
    float *y4 = out_time_1280 + 4U * 256U;

    const float c1    =  0.30901699437494742410f;
    const float c2    = -0.80901699437494742410f;
    const float s1    =  0.95105651629515357212f;
    const float s2    =  0.58778525229247312917f;
    const float inv_n =  1.0f / (float)LFM3_CODEC_N_FFT;

    uint32_t n1 = 0U;
#if defined(LFM_VOC_AVX2)
    const __m256 vc1  = _mm256_set1_ps(c1);
    const __m256 vc2  = _mm256_set1_ps(c2);
    const __m256 vs1  = _mm256_set1_ps(s1);
    const __m256 vs2  = _mm256_set1_ps(s2);
    const __m256 vinv = _mm256_set1_ps(inv_n);
    for (; n1 + 8U <= 256U; n1 += 8U) {
        __m256 z0r = _mm256_load_ps(r0 + n1);

        __m256 b1r = _mm256_load_ps(r1 + n1), b1i = _mm256_load_ps(i1 + n1);
        __m256 b2r = _mm256_load_ps(r2 + n1), b2i = _mm256_load_ps(i2 + n1);
        __m256 b3r = _mm256_load_ps(r3 + n1), b3i = _mm256_load_ps(i3 + n1);
        __m256 b4r = _mm256_load_ps(r4 + n1), b4i = _mm256_load_ps(i4 + n1);

        __m256 w1r = _mm256_load_ps(tw1r + n1), w1i = _mm256_load_ps(tw1i + n1);
        __m256 w2r = _mm256_load_ps(tw2r + n1), w2i = _mm256_load_ps(tw2i + n1);
        __m256 w3r = _mm256_load_ps(tw3r + n1), w3i = _mm256_load_ps(tw3i + n1);
        __m256 w4r = _mm256_load_ps(tw4r + n1), w4i = _mm256_load_ps(tw4i + n1);

        __m256 z1r = _mm256_fmsub_ps(b1r, w1r, _mm256_mul_ps(b1i, w1i));
        __m256 z1i = _mm256_fmadd_ps(b1r, w1i, _mm256_mul_ps(b1i, w1r));
        __m256 z2r = _mm256_fmsub_ps(b2r, w2r, _mm256_mul_ps(b2i, w2i));
        __m256 z2i = _mm256_fmadd_ps(b2r, w2i, _mm256_mul_ps(b2i, w2r));
        __m256 z3r = _mm256_fmsub_ps(b3r, w3r, _mm256_mul_ps(b3i, w3i));
        __m256 z3i = _mm256_fmadd_ps(b3r, w3i, _mm256_mul_ps(b3i, w3r));
        __m256 z4r = _mm256_fmsub_ps(b4r, w4r, _mm256_mul_ps(b4i, w4i));
        __m256 z4i = _mm256_fmadd_ps(b4r, w4i, _mm256_mul_ps(b4i, w4r));

        __m256 t1r = _mm256_add_ps(z1r, z4r);
        __m256 t2r = _mm256_add_ps(z2r, z3r);
        __m256 d1i = _mm256_sub_ps(z1i, z4i);
        __m256 d2i = _mm256_sub_ps(z2i, z3i);

        __m256 x0  = _mm256_add_ps(z0r, _mm256_add_ps(t1r, t2r));

        __m256 a14 = _mm256_add_ps(z0r, _mm256_fmadd_ps(t1r, vc1, _mm256_mul_ps(t2r, vc2)));
        __m256 b14 = _mm256_fmadd_ps(d1i, vs1, _mm256_mul_ps(d2i, vs2));
        __m256 x1  = _mm256_sub_ps(a14, b14);
        __m256 x4  = _mm256_add_ps(a14, b14);

        __m256 a23 = _mm256_add_ps(z0r, _mm256_fmadd_ps(t1r, vc2, _mm256_mul_ps(t2r, vc1)));
        __m256 b23 = _mm256_fmsub_ps(d1i, vs2, _mm256_mul_ps(d2i, vs1));
        __m256 x2  = _mm256_sub_ps(a23, b23);
        __m256 x3  = _mm256_add_ps(a23, b23);

        _mm256_storeu_ps(y0 + n1, _mm256_mul_ps(x0, vinv));
        _mm256_storeu_ps(y1 + n1, _mm256_mul_ps(x1, vinv));
        _mm256_storeu_ps(y2 + n1, _mm256_mul_ps(x2, vinv));
        _mm256_storeu_ps(y3 + n1, _mm256_mul_ps(x3, vinv));
        _mm256_storeu_ps(y4 + n1, _mm256_mul_ps(x4, vinv));
    }
#elif defined(LFM_VOC_NEON)
    const float32x4_t vc1  = vdupq_n_f32(c1);
    const float32x4_t vc2  = vdupq_n_f32(c2);
    const float32x4_t vs1  = vdupq_n_f32(s1);
    const float32x4_t vs2  = vdupq_n_f32(s2);
    const float32x4_t vinv = vdupq_n_f32(inv_n);
    for (; n1 + 4U <= 256U; n1 += 4U) {
        float32x4_t z0r = vld1q_f32(r0 + n1);

        float32x4_t b1r = vld1q_f32(r1 + n1), b1i = vld1q_f32(i1 + n1);
        float32x4_t b2r = vld1q_f32(r2 + n1), b2i = vld1q_f32(i2 + n1);
        float32x4_t b3r = vld1q_f32(r3 + n1), b3i = vld1q_f32(i3 + n1);
        float32x4_t b4r = vld1q_f32(r4 + n1), b4i = vld1q_f32(i4 + n1);

        float32x4_t w1r = vld1q_f32(tw1r + n1), w1i = vld1q_f32(tw1i + n1);
        float32x4_t w2r = vld1q_f32(tw2r + n1), w2i = vld1q_f32(tw2i + n1);
        float32x4_t w3r = vld1q_f32(tw3r + n1), w3i = vld1q_f32(tw3i + n1);
        float32x4_t w4r = vld1q_f32(tw4r + n1), w4i = vld1q_f32(tw4i + n1);

        float32x4_t z1r = vsubq_f32(vmulq_f32(b1r, w1r), vmulq_f32(b1i, w1i));
        float32x4_t z1i = vaddq_f32(vmulq_f32(b1r, w1i), vmulq_f32(b1i, w1r));
        float32x4_t z2r = vsubq_f32(vmulq_f32(b2r, w2r), vmulq_f32(b2i, w2i));
        float32x4_t z2i = vaddq_f32(vmulq_f32(b2r, w2i), vmulq_f32(b2i, w2r));
        float32x4_t z3r = vsubq_f32(vmulq_f32(b3r, w3r), vmulq_f32(b3i, w3i));
        float32x4_t z3i = vaddq_f32(vmulq_f32(b3r, w3i), vmulq_f32(b3i, w3r));
        float32x4_t z4r = vsubq_f32(vmulq_f32(b4r, w4r), vmulq_f32(b4i, w4i));
        float32x4_t z4i = vaddq_f32(vmulq_f32(b4r, w4i), vmulq_f32(b4i, w4r));

        float32x4_t t1r = vaddq_f32(z1r, z4r);
        float32x4_t t2r = vaddq_f32(z2r, z3r);
        float32x4_t d1i = vsubq_f32(z1i, z4i);
        float32x4_t d2i = vsubq_f32(z2i, z3i);

        float32x4_t x0  = vaddq_f32(z0r, vaddq_f32(t1r, t2r));

        float32x4_t a14 = vaddq_f32(z0r, vaddq_f32(vmulq_f32(t1r, vc1), vmulq_f32(t2r, vc2)));
        float32x4_t b14 = vaddq_f32(vmulq_f32(d1i, vs1), vmulq_f32(d2i, vs2));
        float32x4_t x1  = vsubq_f32(a14, b14);
        float32x4_t x4  = vaddq_f32(a14, b14);

        float32x4_t a23 = vaddq_f32(z0r, vaddq_f32(vmulq_f32(t1r, vc2), vmulq_f32(t2r, vc1)));
        float32x4_t b23 = vsubq_f32(vmulq_f32(d1i, vs2), vmulq_f32(d2i, vs1));
        float32x4_t x2  = vsubq_f32(a23, b23);
        float32x4_t x3  = vaddq_f32(a23, b23);

        vst1q_f32(y0 + n1, vmulq_f32(x0, vinv));
        vst1q_f32(y1 + n1, vmulq_f32(x1, vinv));
        vst1q_f32(y2 + n1, vmulq_f32(x2, vinv));
        vst1q_f32(y3 + n1, vmulq_f32(x3, vinv));
        vst1q_f32(y4 + n1, vmulq_f32(x4, vinv));
    }
#endif
    for (; n1 < 256U; ++n1) {
        float z0r = r0[n1];
        float z1r = r1[n1] * tw1r[n1] - i1[n1] * tw1i[n1];
        float z1i = r1[n1] * tw1i[n1] + i1[n1] * tw1r[n1];
        float z2r = r2[n1] * tw2r[n1] - i2[n1] * tw2i[n1];
        float z2i = r2[n1] * tw2i[n1] + i2[n1] * tw2r[n1];
        float z3r = r3[n1] * tw3r[n1] - i3[n1] * tw3i[n1];
        float z3i = r3[n1] * tw3i[n1] + i3[n1] * tw3r[n1];
        float z4r = r4[n1] * tw4r[n1] - i4[n1] * tw4i[n1];
        float z4i = r4[n1] * tw4i[n1] + i4[n1] * tw4r[n1];

        float t1r = z1r + z4r, t2r = z2r + z3r;
        float d1i = z1i - z4i, d2i = z2i - z3i;

        float a14 = z0r + t1r * c1 + t2r * c2;
        float b14 = d1i * s1 + d2i * s2;
        float a23 = z0r + t1r * c2 + t2r * c1;
        float b23 = d1i * s2 - d2i * s1;

        y0[n1] = (z0r + t1r + t2r) * inv_n;
        y1[n1] = (a14 - b14) * inv_n;
        y4[n1] = (a14 + b14) * inv_n;
        y2[n1] = (a23 - b23) * inv_n;
        y3[n1] = (a23 + b23) * inv_n;
    }
}

lfm_status_t lfm_irfft_1280(lfm_istft_1280_t *ctx,
                            const float      *in_re_641,
                            const float      *in_im_641,
                            float            *out_time_1280) {
    if (!ctx || !ctx->twiddles_256 || !ctx->twiddles_5 || !ctx->ifft_scratch ||
        !in_re_641 || !in_im_641 || !out_time_1280) {
        return LFM_AUDIO_ERR_INVAL;
    }

    float *buf_a_re = ctx->ifft_scratch;
    float *buf_a_im = ctx->ifft_scratch + 1280U;
    float *buf_b_re = ctx->ifft_scratch + 2560U;
    float *buf_b_im = ctx->ifft_scratch + 3840U;

    irfft_unpack_mod5(in_re_641, in_im_641, buf_a_re, buf_a_im);

    for (uint32_t k0 = 0U; k0 < 5U; ++k0) {
        ifft_256_stockham(ctx->twiddles_256,
                          buf_a_re + k0 * 256U, buf_a_im + k0 * 256U,
                          buf_b_re,             buf_b_im);
    }

    irfft_combine_5x256_real(ctx->twiddles_5, buf_a_re, out_time_1280);
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_istft_1280_step(lfm_istft_1280_t *ctx,
                                 const float      *in_re_641,
                                 const float      *in_im_641,
                                 float            *out_pcm_320) {
    if (!ctx || !ctx->synth_win || !ctx->win_sq || !ctx->ola_ring || !ctx->ola_den_ring ||
        !ctx->steady_inv_den || !ctx->ifft_scratch || !in_re_641 || !in_im_641 || !out_pcm_320) {
        return LFM_AUDIO_ERR_INVAL;
    }

    float *time_buf = ctx->ifft_scratch + 2560U;
    lfm_status_t st = lfm_irfft_1280(ctx, in_re_641, in_im_641, time_buf);
    if (st != LFM_AUDIO_OK) return st;

    const float    *win    = ctx->synth_win;
    const float    *win_sq = ctx->win_sq;
    float          *num    = ctx->ola_ring;
    float          *den    = ctx->ola_den_ring;
    const uint32_t  N      = LFM3_CODEC_N_FFT;
    const uint32_t  H      = LFM3_CODEC_HOP_LEN;

    for (uint32_t i = 0U; i < N; ++i) {
        num[i] += time_buf[i] * win[i];
        den[i] += win_sq[i];
    }

    if (ctx->cola_mode == LFM_ISTFT_COLA_DYNAMIC_ENVELOPE) {
        const float fl = (ctx->ola_den_floor > 0.0f) ? ctx->ola_den_floor : 1e-8f;
        for (uint32_t i = 0U; i < H; ++i) {
            out_pcm_320[i] = (den[i] > fl) ? (num[i] / den[i]) : 0.0f;
        }
    } else {
        const float *inv_d = ctx->steady_inv_den;
        for (uint32_t i = 0U; i < H; ++i) {
            out_pcm_320[i] = num[i] * inv_d[i];
        }
    }

    memmove(num, num + H, (size_t)(N - H) * sizeof(float));
    memset(num + (N - H), 0, (size_t)H * sizeof(float));
    memmove(den, den + H, (size_t)(N - H) * sizeof(float));
    memset(den + (N - H), 0, (size_t)H * sizeof(float));
    ctx->ola_pos += H;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_istft_1280_step_polar(lfm_istft_1280_t *ctx,
                                       const float      *log_mag_641,
                                       const float      *phase_641,
                                       float            *out_pcm_320) {
    if (!log_mag_641 || !phase_641) return LFM_AUDIO_ERR_INVAL;
    float raw_logits[2U * LFM3_CODEC_FREQ_BINS];
    float re[LFM3_CODEC_FREQ_BINS];
    float im[LFM3_CODEC_FREQ_BINS];

    memcpy(raw_logits,                        log_mag_641, LFM3_CODEC_FREQ_BINS * sizeof(float));
    memcpy(raw_logits + LFM3_CODEC_FREQ_BINS, phase_641,   LFM3_CODEC_FREQ_BINS * sizeof(float));

    lfm_status_t st = lfm_spec_head_to_complex(
        raw_logits, LFM3_CODEC_FREQ_BINS, LFM_SPEC_HEAD_POLAR_EXP, 0.0f, re, im);
    if (st != LFM_AUDIO_OK) return st;
    return lfm_istft_1280_step(ctx, re, im, out_pcm_320);
}

lfm_status_t lfm_istft_1280_flush(lfm_istft_1280_t *ctx, float *pcm_tail_960) {
    if (!ctx || !ctx->ola_ring || !ctx->ola_den_ring || !ctx->steady_inv_den || !pcm_tail_960) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const uint32_t tail_len = LFM3_CODEC_N_FFT - LFM3_CODEC_HOP_LEN;
    const float    fl       = (ctx->ola_den_floor > 0.0f) ? ctx->ola_den_floor : 1e-8f;

    for (uint32_t i = 0U; i < tail_len; ++i) {
        if (ctx->cola_mode == LFM_ISTFT_COLA_DYNAMIC_ENVELOPE) {
            float dval = ctx->ola_den_ring[i];
            pcm_tail_960[i] = (dval > fl) ? (ctx->ola_ring[i] / dval) : 0.0f;
        } else {
            pcm_tail_960[i] = ctx->ola_ring[i] * ctx->steady_inv_den[i % LFM3_CODEC_HOP_LEN];
        }
    }

    lfm_istft_1280_reset(ctx);
    return LFM_AUDIO_OK;
}

/* ============================================================================
 * SECTION 2: Algebraic GFSQ & Spectral Head Primitives
 * ============================================================================ */

lfm_status_t lfm_fsq_decode_indices(const uint16_t     *codes,
                                    uint32_t            n_codebooks,
                                    const uint32_t     *levels,
                                    uint32_t            fsq_dims,
                                    lfm_fsq_norm_mode_t norm_mode,
                                    bool                msb_first,
                                    float              *out_z) {
    if (!codes || !levels || !out_z || n_codebooks == 0U ||
        fsq_dims == 0U || fsq_dims > LFM_FSQ_MAX_DIMS) {
        return LFM_AUDIO_ERR_INVAL;
    }

    uint32_t basis[LFM_FSQ_MAX_DIMS];
    uint64_t prod = 1ULL;

    if (!msb_first) {
        for (uint32_t d = 0U; d < fsq_dims; ++d) {
            if (levels[d] < 2U) return LFM_AUDIO_ERR_INVAL;
            basis[d] = (uint32_t)prod;
            prod *= (uint64_t)levels[d];
            if (prod > 65536ULL) return LFM_AUDIO_ERR_INVAL;
        }
    } else {
        for (uint32_t k = fsq_dims; k > 0U; --k) {
            uint32_t d = k - 1U;
            if (levels[d] < 2U) return LFM_AUDIO_ERR_INVAL;
            basis[d] = (uint32_t)prod;
            prod *= (uint64_t)levels[d];
            if (prod > 65536ULL) return LFM_AUDIO_ERR_INVAL;
        }
    }

    for (uint32_t cb = 0U; cb < n_codebooks; ++cb) {
        uint32_t code = (uint32_t)codes[cb];
        if ((uint64_t)code >= prod) return LFM_AUDIO_ERR_INVAL;

        float *z_cb = out_z + (size_t)cb * (size_t)fsq_dims;
        for (uint32_t d = 0U; d < fsq_dims; ++d) {
            uint32_t L     = levels[d];
            uint32_t digit = (code / basis[d]) % L;
            if (norm_mode == LFM_FSQ_NORM_SYMMETRIC) {
                z_cb[d] = (2.0f * (float)digit) / (float)(L - 1U) - 1.0f;
            } else {
                float half_w = (float)(L >> 1);
                z_cb[d] = ((float)digit - half_w) / half_w;
            }
        }
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_spec_head_to_complex(const float         *raw_logits,
                                      uint32_t             n_bins,
                                      lfm_spec_head_mode_t mode,
                                      float                mag_clamp_max,
                                      float               *out_re,
                                      float               *out_im) {
    if (!raw_logits || !out_re || !out_im || n_bins == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    if (mode == LFM_SPEC_HEAD_CARTESIAN) {
        memcpy(out_re, raw_logits,          (size_t)n_bins * sizeof(float));
        memcpy(out_im, raw_logits + n_bins, (size_t)n_bins * sizeof(float));
        return LFM_AUDIO_OK;
    }

    const float max_lm = (mag_clamp_max > 0.0f && mag_clamp_max < 80.0f) ? mag_clamp_max : 80.0f;
    const float min_lm = -80.0f;

    if (mode == LFM_SPEC_HEAD_POLAR_EXP) {
        const float *log_mag = raw_logits;
        const float *angle   = raw_logits + n_bins;
        for (uint32_t k = 0U; k < n_bins; ++k) {
            float lm = log_mag[k];
            if (!isfinite(lm)) lm = min_lm;
            else if (lm > max_lm) lm = max_lm;
            else if (lm < min_lm) lm = min_lm;

            float ang = isfinite(angle[k]) ? angle[k] : 0.0f;
            float mag = expf(lm);
            out_re[k] = mag * cosf(ang);
            out_im[k] = mag * sinf(ang);
        }
        return LFM_AUDIO_OK;
    }

    if (mode == LFM_SPEC_HEAD_POLAR_EXP_INTERLEAVED) {
        for (uint32_t k = 0U; k < n_bins; ++k) {
            float lm = raw_logits[2U * k + 0U];
            if (!isfinite(lm)) lm = min_lm;
            else if (lm > max_lm) lm = max_lm;
            else if (lm < min_lm) lm = min_lm;

            float ang = isfinite(raw_logits[2U * k + 1U]) ? raw_logits[2U * k + 1U] : 0.0f;
            float mag = expf(lm);
            out_re[k] = mag * cosf(ang);
            out_im[k] = mag * sinf(ang);
        }
        return LFM_AUDIO_OK;
    }

    return LFM_AUDIO_ERR_INVAL;
}

/* ============================================================================
 * SECTION 3: 8-Layer Causal LFM3 (W=30, k=7) LiquidCodec & Zero-Copy Loaders
 * ============================================================================ */

typedef struct {
    const float      *op_norm_w;
    const float      *attn_post_norm_w;
    const float      *conv_kernel_w; /* tap-major [k, d_model] (lag 0 first) */
    const float      *q_norm_w;
    const float      *k_norm_w;
    const float      *ffn_norm_w;
    const float      *ffn_post_norm_w;

    lfm_tensor_view_t conv_in_proj_w;
    lfm_tensor_view_t conv_out_proj_w;
    lfm_tensor_view_t wq, wk, wv, wo;
    lfm_tensor_view_t gate_w;
    lfm_tensor_view_t w_gate, w_up, w_down;
} voc_layer_views_t;

typedef struct {
    lfm_tensor_view_t fsq_cb_embd;      /* [n_cb * vocab, d_model] legacy lookup */
    lfm_tensor_view_t quant_codebook;   /* [vocab, fsq_dims] continuous GFSQ codebook */
    lfm_tensor_view_t from_quantizer_w; /* [fq_out_dim, n_cb * fsq_dims] */
    const float      *from_quantizer_b; /* [fq_out_dim] (nullable) */
    lfm_tensor_view_t in_proj_w;        /* [d_model, fq_out_dim] (nullable e.g. 256->512) */
    const float      *in_proj_b;        /* [d_model] (nullable) */
    const float      *upsample_pos_embd;/* [upsample, d_model] (nullable) */
    voc_layer_views_t layers[LFM3_CODEC_MAX_LAYERS];
    const float      *final_norm_w;
    lfm_tensor_view_t spec_head_w;      /* [2 * 641, d_model] */
    const float      *spec_head_b;
    const float      *istft_window;     /* [1280] custom synthesis window (nullable) */
} voc_weights_views_t;

typedef struct {
    uint32_t               eff_batch_m;
    uint32_t               step_pos;
    lfm_threadpool_t      *tp;

    lfm3_shortconv_state_t conv_states[LFM3_CODEC_MAX_LAYERS];
    lfm3_swa_kv_t          kv_caches[LFM3_CODEC_MAX_LAYERS];

    float *buf_cur, *buf_norm, *buf_bcx, *buf_gated;
    float *buf_q, *buf_k, *buf_v, *buf_gate, *buf_attn, *buf_proj;
    float *buf_ffn_gate, *buf_ffn_up;
    float *buf_latents, *buf_hidden, *buf_spec;
    float *fsq_z_buf, *fq_proj_buf, *in_proj_buf;
    float *spec_re_buf, *spec_im_buf;
} lfm_vocoder_priv_t;

static inline bool voc_view_matches_2d(const lfm_tensor_view_t *v, uint32_t rows, uint32_t cols) {
    if (!v || !v->data) return false;
    uint32_t v_rows = (v->n_dims >= 2U) ? v->ne[1] : 1U;
    return v->ne[0] == cols && v_rows == rows;
}

static inline float voc_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static void voc_rmsnorm_f32(const float *x, const float *w, uint32_t n, float eps, float *out) {
    double ss = 0.0;
    for (uint32_t i = 0U; i < n; ++i) {
        double v = (double)x[i];
        ss += v * v;
    }
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) {
        for (uint32_t i = 0U; i < n; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (uint32_t i = 0U; i < n; ++i) out[i] = x[i] * inv;
    }
}

static void voc_post_norm_add_f32(float       *res,
                                  const float *h,
                                  const float *w,
                                  uint32_t     n,
                                  float        eps) {
    double ss = 0.0;
    for (uint32_t i = 0U; i < n; ++i) {
        double v = (double)h[i];
        ss += v * v;
    }
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) {
        for (uint32_t i = 0U; i < n; ++i) res[i] += (h[i] * inv) * w[i];
    } else {
        for (uint32_t i = 0U; i < n; ++i) res[i] += h[i] * inv;
    }
}

static void voc_add_inplace_f32(float *dst, const float *src, uint32_t n) {
    for (uint32_t i = 0U; i < n; ++i) dst[i] += src[i];
}

static lfm_status_t voc_load_f32_checked(const lfm_tensor_view_t *tv,
                                         uint32_t                 expected_elems,
                                         bool                     required,
                                         lfm_arena_t             *arena,
                                         const float            **out_ptr) {
    *out_ptr = NULL;
    if (!tv) return required ? LFM_AUDIO_ERR_FORMAT : LFM_AUDIO_OK;
    if (expected_elems > 0U && tv->numel != (uint64_t)expected_elems) {
        return LFM_AUDIO_ERR_FORMAT;
    }
    const float *p = lfm_tensor_to_f32_arena(tv, arena);
    if (!p) return LFM_AUDIO_ERR_NOMEM;
    *out_ptr = p;
    return LFM_AUDIO_OK;
}

static lfm_status_t voc_conv_dw_to_tap_major(const lfm_tensor_view_t *tv,
                                             uint32_t                 d_model,
                                             uint32_t                 k_size,
                                             lfm_arena_t             *arena,
                                             const float            **out_ptr) {
    *out_ptr = NULL;
    if (!tv || !tv->data || !arena) return LFM_AUDIO_ERR_FORMAT;
    if (k_size == 0U || k_size > 16U) return LFM_AUDIO_ERR_INVAL;
    if (tv->numel != (uint64_t)d_model * (uint64_t)k_size) return LFM_AUDIO_ERR_FORMAT;

    if (tv->ne[0] == d_model && tv->ne[1] == k_size) {
        const float *p = lfm_tensor_to_f32_arena(tv, arena);
        if (!p) return LFM_AUDIO_ERR_NOMEM;
        *out_ptr = p;
        return LFM_AUDIO_OK;
    }
    if (tv->ne[0] == k_size && tv->ne[1] == d_model) {
        float *dst = (float *)lfm_arena_alloc(
            arena, (size_t)k_size * (size_t)d_model * sizeof(float), LFM_CACHE_LINE);
        if (!dst) return LFM_AUDIO_ERR_NOMEM;
        for (uint32_t d = 0U; d < d_model; ++d) {
            float row_k[16] = {0};
            lfm_status_t st = lfm_embed_add_row(tv, d, row_k, k_size);
            if (st != LFM_AUDIO_OK) return st;
            for (uint32_t k = 0U; k < k_size; ++k) {
                dst[(size_t)(k_size - 1U - k) * (size_t)d_model + (size_t)d] = row_k[k];
            }
        }
        *out_ptr = dst;
        return LFM_AUDIO_OK;
    }
    return LFM_AUDIO_ERR_FORMAT;
}

static bool validate_vocoder_cfg(const lfm_vocoder_cfg_t *cfg) {
    if (!cfg) return false;
    if (cfg->d_model == 0U || cfg->n_layers > LFM3_CODEC_MAX_LAYERS) return false;
    if (cfg->n_codebooks == 0U || cfg->vocab_per_cb == 0U || cfg->upsample_factor == 0U) return false;

    if (cfg->use_algebraic_fsq) {
        if (cfg->fsq_dims == 0U || cfg->fsq_dims > LFM_FSQ_MAX_DIMS) return false;
        uint64_t prod = 1ULL;
        for (uint32_t d = 0U; d < cfg->fsq_dims; ++d) {
            if (cfg->fsq_levels[d] < 2U) return false;
            prod *= (uint64_t)cfg->fsq_levels[d];
            if (prod > 65536ULL) return false;
        }
    }

    if (cfg->n_layers > 0U) {
        if (cfg->ffn_dim == 0U) return false;
        for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
            if (cfg->layer_types[l] == LFM_CODEC_LAYER_SHORTCONV) {
                if (cfg->conv_k == 0U || cfg->conv_k > 16U) return false;
            } else if (cfg->layer_types[l] == LFM_CODEC_LAYER_SWA) {
                if (cfg->swa_window == 0U || cfg->n_heads == 0U || cfg->n_kv_heads == 0U ||
                    cfg->head_dim == 0U || (cfg->n_heads % cfg->n_kv_heads) != 0U ||
                    cfg->n_heads * cfg->head_dim != cfg->d_model ||
                    !(cfg->rope_theta > 0.0f)) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    return true;
}

static bool validate_vocoder_views(const voc_weights_views_t *wv, const lfm_vocoder_cfg_t *cfg) {
    if (!wv) return false;

    if (cfg->use_algebraic_fsq) {
        uint32_t in_dim   = cfg->n_codebooks * cfg->fsq_dims;
        uint32_t fq_out_d = (wv->from_quantizer_w.n_dims >= 2U) ? wv->from_quantizer_w.ne[1] : 1U;
        if (!wv->from_quantizer_w.data || wv->from_quantizer_w.ne[0] != in_dim) return false;
        if (wv->in_proj_w.data) {
            if (!voc_view_matches_2d(&wv->in_proj_w, cfg->d_model, fq_out_d)) return false;
        } else {
            if (fq_out_d != cfg->d_model && fq_out_d != cfg->upsample_factor * cfg->d_model) {
                return false;
            }
        }
        if (wv->quant_codebook.data) {
            uint32_t cb_rows = (wv->quant_codebook.n_dims >= 2U) ? wv->quant_codebook.ne[1] : 1U;
            if (wv->quant_codebook.ne[0] != cfg->fsq_dims || cb_rows < cfg->vocab_per_cb) {
                return false;
            }
        }
    } else {
        if (!wv->fsq_cb_embd.data || wv->fsq_cb_embd.ne[0] != cfg->d_model) return false;
        uint64_t expected_embd_rows = (uint64_t)cfg->n_codebooks * (uint64_t)cfg->vocab_per_cb;
        if (wv->fsq_cb_embd.numel != expected_embd_rows * (uint64_t)cfg->d_model) return false;
    }

    if (!voc_view_matches_2d(&wv->spec_head_w, 2U * LFM3_CODEC_FREQ_BINS, cfg->d_model)) {
        return false;
    }

    const uint32_t D      = cfg->d_model;
    const uint32_t FFN    = cfg->ffn_dim;
    const uint32_t kv_dim = cfg->n_kv_heads * cfg->head_dim;

    for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
        const voc_layer_views_t *lw = &wv->layers[l];
        if (!lw->op_norm_w || !lw->ffn_norm_w ||
            !voc_view_matches_2d(&lw->w_gate, FFN, D) ||
            !voc_view_matches_2d(&lw->w_up,   FFN, D) ||
            !voc_view_matches_2d(&lw->w_down, D, FFN)) {
            return false;
        }
        if (cfg->layer_types[l] == LFM_CODEC_LAYER_SHORTCONV) {
            if (!lw->conv_kernel_w ||
                !voc_view_matches_2d(&lw->conv_in_proj_w,  3U * D, D) ||
                !voc_view_matches_2d(&lw->conv_out_proj_w, D,      D)) {
                return false;
            }
        } else {
            if (!voc_view_matches_2d(&lw->wq, D,      D) ||
                !voc_view_matches_2d(&lw->wk, kv_dim, D) ||
                !voc_view_matches_2d(&lw->wv, kv_dim, D) ||
                !voc_view_matches_2d(&lw->wo, D,      D)) {
                return false;
            }
            if (lw->gate_w.data && !voc_view_matches_2d(&lw->gate_w, cfg->n_heads, D)) {
                return false;
            }
        }
    }
    return true;
}

static lfm_status_t vocoder_init_views(lfm_vocoder_ctx_t         *ctx,
                                       lfm_arena_t               *arena,
                                       const voc_weights_views_t *wv,
                                       const lfm_vocoder_cfg_t   *cfg,
                                       bool                       is_raw_fp32) {
    if (!ctx || !arena || !validate_vocoder_cfg(cfg) || !validate_vocoder_views(wv, cfg)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->cfg = *cfg;

    lfm_status_t st = lfm_istft_1280_init(&ctx->istft, arena);
    if (st != LFM_AUDIO_OK) return st;

    if (wv->istft_window) {
        st = lfm_istft_1280_set_window(&ctx->istft, wv->istft_window);
        if (st != LFM_AUDIO_OK) return st;
    }
    st = lfm_istft_1280_set_cola_mode(&ctx->istft, cfg->istft_cola_mode, 1e-8f);
    if (st != LFM_AUDIO_OK) return st;

    voc_weights_views_t *w_copy = (voc_weights_views_t *)lfm_arena_alloc(
        arena, sizeof(voc_weights_views_t), LFM_CACHE_LINE);
    if (!w_copy) return LFM_AUDIO_ERR_NOMEM;
    *w_copy = *wv;

    lfm_vocoder_priv_t *priv = (lfm_vocoder_priv_t *)lfm_arena_alloc(
        arena, sizeof(lfm_vocoder_priv_t), LFM_CACHE_LINE);
    if (!priv) return LFM_AUDIO_ERR_NOMEM;
    memset(priv, 0, sizeof(*priv));

    const uint32_t B = (cfg->max_batch_m < cfg->upsample_factor)
                           ? cfg->upsample_factor
                           : cfg->max_batch_m;
    priv->eff_batch_m = B;

    for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
        st = (cfg->layer_types[l] == LFM_CODEC_LAYER_SHORTCONV)
            ? lfm3_shortconv_init(&priv->conv_states[l], arena, cfg->d_model, cfg->conv_k)
            : lfm3_swa_kv_init(&priv->kv_caches[l], arena, cfg->swa_window,
                               cfg->n_kv_heads, cfg->head_dim);
        if (st != LFM_AUDIO_OK) return st;
    }

    const size_t D          = cfg->d_model;
    const size_t kv_dim     = (cfg->n_kv_heads > 0U && cfg->head_dim > 0U)
                                  ? ((size_t)cfg->n_kv_heads * cfg->head_dim)
                                  : 1U;
    const size_t n_h        = (cfg->n_heads > 0U) ? (size_t)cfg->n_heads : 1U;
    const size_t ffn        = (cfg->ffn_dim > 0U) ? (size_t)cfg->ffn_dim : 1U;
    const size_t max_frames = (B + cfg->upsample_factor - 1U) / cfg->upsample_factor;
    const size_t fsq_d      = cfg->use_algebraic_fsq ? (size_t)cfg->fsq_dims : 1U;
    const size_t fq_out_d   = (cfg->use_algebraic_fsq && wv->from_quantizer_w.n_dims >= 2U)
                                  ? (size_t)wv->from_quantizer_w.ne[1]
                                  : 1U;

    priv->buf_cur      = (float *)lfm_arena_alloc(arena, B * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_norm     = (float *)lfm_arena_alloc(arena, B * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_bcx      = (float *)lfm_arena_alloc(arena, B * 3U * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_gated    = (float *)lfm_arena_alloc(arena, B * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_q        = (float *)lfm_arena_alloc(arena, B * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_k        = (float *)lfm_arena_alloc(arena, B * kv_dim * sizeof(float), LFM_CACHE_LINE);
    priv->buf_v        = (float *)lfm_arena_alloc(arena, B * kv_dim * sizeof(float), LFM_CACHE_LINE);
    priv->buf_gate     = (float *)lfm_arena_alloc(arena, B * n_h * sizeof(float), LFM_CACHE_LINE);
    priv->buf_attn     = (float *)lfm_arena_alloc(arena, B * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_proj     = (float *)lfm_arena_alloc(arena, B * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_ffn_gate = (float *)lfm_arena_alloc(arena, B * ffn * sizeof(float), LFM_CACHE_LINE);
    priv->buf_ffn_up   = (float *)lfm_arena_alloc(arena, B * ffn * sizeof(float), LFM_CACHE_LINE);
    priv->buf_latents  = (float *)lfm_arena_alloc(arena, B * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_hidden   = (float *)lfm_arena_alloc(arena, B * D * sizeof(float), LFM_CACHE_LINE);
    priv->buf_spec     = (float *)lfm_arena_alloc(arena, B * 2U * LFM3_CODEC_FREQ_BINS * sizeof(float), LFM_CACHE_LINE);
    priv->fsq_z_buf    = (float *)lfm_arena_alloc(arena, max_frames * (size_t)cfg->n_codebooks * fsq_d * sizeof(float), LFM_CACHE_LINE);
    priv->fq_proj_buf  = (float *)lfm_arena_alloc(arena, max_frames * fq_out_d * sizeof(float), LFM_CACHE_LINE);
    priv->in_proj_buf  = (float *)lfm_arena_alloc(arena, max_frames * D * sizeof(float), LFM_CACHE_LINE);
    priv->spec_re_buf  = (float *)lfm_arena_alloc(arena, LFM3_CODEC_FREQ_BINS * sizeof(float), LFM_CACHE_LINE);
    priv->spec_im_buf  = (float *)lfm_arena_alloc(arena, LFM3_CODEC_FREQ_BINS * sizeof(float), LFM_CACHE_LINE);

    if (!priv->buf_cur      || !priv->buf_norm     || !priv->buf_bcx      || !priv->buf_gated   ||
        !priv->buf_q        || !priv->buf_k        || !priv->buf_v        || !priv->buf_gate    ||
        !priv->buf_attn     || !priv->buf_proj     || !priv->buf_ffn_gate || !priv->buf_ffn_up  ||
        !priv->buf_latents  || !priv->buf_hidden   || !priv->buf_spec     || !priv->fsq_z_buf   ||
        !priv->fq_proj_buf  || !priv->in_proj_buf  || !priv->spec_re_buf  || !priv->spec_im_buf) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    ctx->priv        = priv;
    ctx->weights     = w_copy;
    ctx->is_raw_fp32 = is_raw_fp32;
    lfm_vocoder_reset(ctx);
    return LFM_AUDIO_OK;
}

static void voc_default_algebraic_fsq(lfm_vocoder_cfg_t *rcfg) {
    if (rcfg->fsq_dims == 0U) rcfg->fsq_dims = 4U;
    bool all_zero = true;
    for (uint32_t d = 0U; d < rcfg->fsq_dims && d < LFM_FSQ_MAX_DIMS; ++d) {
        if (rcfg->fsq_levels[d] != 0U) { all_zero = false; break; }
    }
    if (all_zero && rcfg->fsq_dims == 4U) {
        rcfg->fsq_levels[0] = 8U;
        rcfg->fsq_levels[1] = 7U;
        rcfg->fsq_levels[2] = 6U;
        rcfg->fsq_levels[3] = 6U;
    }
}

lfm_status_t lfm_vocoder_init_raw(lfm_vocoder_ctx_t           *ctx,
                                  lfm_arena_t                 *arena,
                                  const lfm_vocoder_weights_t *weights,
                                  const lfm_vocoder_cfg_t     *cfg) {
    if (!ctx || !arena || !weights || !cfg) return LFM_AUDIO_ERR_INVAL;

    lfm_vocoder_cfg_t rcfg = *cfg;
    if (rcfg.upsample_factor == 0U) rcfg.upsample_factor = LFM3_CODEC_UPSAMPLE;
    if (rcfg.n_codebooks == 0U)     rcfg.n_codebooks     = LFM3_FSQ_CODEBOOKS;
    if (rcfg.use_algebraic_fsq)     voc_default_algebraic_fsq(&rcfg);

    if (!validate_vocoder_cfg(&rcfg)) return LFM_AUDIO_ERR_INVAL;
    if (!weights->spec_head_w || (rcfg.n_layers > 0U && !weights->layers)) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (rcfg.use_algebraic_fsq) {
        if (!weights->from_quantizer_w) return LFM_AUDIO_ERR_INVAL;
    } else if (!weights->fsq_cb_embd) {
        return LFM_AUDIO_ERR_INVAL;
    }

    voc_weights_views_t wv;
    memset(&wv, 0, sizeof(wv));

    const uint32_t D      = rcfg.d_model;
    const uint32_t FFN    = rcfg.ffn_dim;
    const uint32_t kv_dim = rcfg.n_kv_heads * rcfg.head_dim;

    if (rcfg.use_algebraic_fsq) {
        uint32_t in_dim = rcfg.n_codebooks * rcfg.fsq_dims;
        uint32_t out_d  = (weights->from_quantizer_out_dim > 0U) ? weights->from_quantizer_out_dim : D;
        wv.from_quantizer_w = lfm_tensor_wrap_f32(weights->from_quantizer_w, out_d, in_dim);
        wv.from_quantizer_b = weights->from_quantizer_b;
        if (weights->quant_codebook) {
            wv.quant_codebook = lfm_tensor_wrap_f32(weights->quant_codebook, rcfg.vocab_per_cb, rcfg.fsq_dims);
        }
        if (weights->in_proj_w) {
            wv.in_proj_w = lfm_tensor_wrap_f32(weights->in_proj_w, D, out_d);
            wv.in_proj_b = weights->in_proj_b;
        }
    } else {
        wv.fsq_cb_embd = lfm_tensor_wrap_f32(weights->fsq_cb_embd,
                                             rcfg.n_codebooks * rcfg.vocab_per_cb, D);
    }

    wv.upsample_pos_embd = weights->upsample_pos_embd;
    wv.final_norm_w      = weights->final_norm_w;
    wv.spec_head_w       = lfm_tensor_wrap_f32(weights->spec_head_w, 2U * LFM3_CODEC_FREQ_BINS, D);
    wv.spec_head_b       = weights->spec_head_b;
    wv.istft_window      = weights->istft_window;

    for (uint32_t l = 0U; l < rcfg.n_layers; ++l) {
        const lfm_codec_layer_weights_t *src = &weights->layers[l];
        voc_layer_views_t               *dst = &wv.layers[l];

        dst->op_norm_w        = src->op_norm_w;
        dst->attn_post_norm_w = src->attn_post_norm_w;
        dst->conv_kernel_w    = src->conv_kernel_w;
        dst->q_norm_w         = src->q_norm_w;
        dst->k_norm_w         = src->k_norm_w;
        dst->ffn_norm_w       = src->ffn_norm_w;
        dst->ffn_post_norm_w  = src->ffn_post_norm_w;

        if (rcfg.layer_types[l] == LFM_CODEC_LAYER_SHORTCONV) {
            dst->conv_in_proj_w  = lfm_tensor_wrap_f32(src->conv_in_proj_w,  3U * D, D);
            dst->conv_out_proj_w = lfm_tensor_wrap_f32(src->conv_out_proj_w, D,      D);
        } else {
            dst->wq = lfm_tensor_wrap_f32(src->wq, D,      D);
            dst->wk = lfm_tensor_wrap_f32(src->wk, kv_dim, D);
            dst->wv = lfm_tensor_wrap_f32(src->wv, kv_dim, D);
            dst->wo = lfm_tensor_wrap_f32(src->wo, D,      D);
            if (src->gate_w) {
                dst->gate_w = lfm_tensor_wrap_f32(src->gate_w, rcfg.n_heads, D);
            }
        }
        dst->w_gate = lfm_tensor_wrap_f32(src->w_gate, FFN, D);
        dst->w_up   = lfm_tensor_wrap_f32(src->w_up,   FFN, D);
        dst->w_down = lfm_tensor_wrap_f32(src->w_down, D,   FFN);
    }

    return vocoder_init_views(ctx, arena, &wv, &rcfg, true);
}

static const lfm_tensor_view_t *voc_resolve_blk(const lfm_rpack_t        *sidecar,
                                                const lfm_mmproj_index_t *idx,
                                                bool                      use_raw_only,
                                                bool                      prefer_a_gen_wav,
                                                const char               *suffix,
                                                uint32_t                  layer_idx) {
    char name_agw[96];
    char name_cod[96];
    (void)snprintf(name_agw, sizeof(name_agw), "a.gen.wav.tfm.blk.%u.%s", layer_idx, suffix);
    (void)snprintf(name_cod, sizeof(name_cod), "codec.blk.%u.%s", layer_idx, suffix);

    const char *aliases[2];
    aliases[0] = prefer_a_gen_wav ? name_agw : name_cod;
    aliases[1] = prefer_a_gen_wav ? name_cod : name_agw;

    return use_raw_only
        ? lfm_mmproj_find_any(idx, aliases, 2U)
        : lfm_rpack_resolve_any(sidecar, idx, aliases, 2U);
}

static bool voc_has_explicit_codec_rope_kv(const lfm_mmproj_index_t *idx, float *out_theta) {
    const char *const keys[4] = {
        "clip.gen.audio.codec.rope.freq_base",
        "clip.audio.codec.rope.freq_base",
        "audio.codec.rope.freq_base",
        "codec.rope.freq_base"
    };
    for (uint32_t i = 0U; i < 4U; ++i) {
        if (lfm_mmproj_kv_f32(idx, keys[i], out_theta) && *out_theta > 0.0f) return true;
    }
    return false;
}

lfm_status_t lfm_vocoder_init(lfm_vocoder_ctx_t       *ctx,
                              lfm_arena_t             *arena,
                              const lfm_dual_gguf_t   *weights,
                              const lfm_rpack_t       *sidecar,
                              const lfm_vocoder_cfg_t *cfg) {
    if (!ctx || !arena || !weights || !cfg || cfg->n_layers > LFM3_CODEC_MAX_LAYERS) {
        return LFM_AUDIO_ERR_INVAL;
    }
    const lfm_gguf_file_t *gf = weights->mmproj.map_base
                                    ? &weights->mmproj
                                    : (weights->backbone.map_base ? &weights->backbone : NULL);
    if (!weights->is_open || !gf) return LFM_AUDIO_ERR_FORMAT;
    if (sidecar && !lfm_rpack_matches_gguf(sidecar, gf)) return LFM_AUDIO_ERR_FORMAT;

    lfm_mmproj_index_t idx;
    lfm_status_t st = lfm_mmproj_index_open(&idx, arena, gf);
    if (st != LFM_AUDIO_OK) return st;

    lfm_mmproj_model_meta_t meta;
    memset(&meta, 0, sizeof(meta));
    (void)lfm_mmproj_extract_model_meta(&idx, &meta);

    lfm_vocoder_cfg_t rcfg = *cfg;
    voc_weights_views_t wv;
    memset(&wv, 0, sizeof(wv));

    const char *const qcb_a[] = { "a.gen.wav.quant.first.codebook.weight", "decoder.quant.first.codebook.weight" };
    const char *const fq_w[]  = { "a.gen.wav.quant.first.out_proj.weight", "decoder.from_quantizer.weight", "codec.from_quantizer.weight" };
    const char *const fq_b[]  = { "a.gen.wav.quant.first.out_proj.bias",   "decoder.from_quantizer.bias",   "codec.from_quantizer.bias" };
    const char *const in_w[]  = { "a.gen.wav.tfm.in_proj.weight",          "decoder.in_proj.weight",        "codec.in_proj.weight" };
    const char *const in_b[]  = { "a.gen.wav.tfm.in_proj.bias",            "decoder.in_proj.bias",          "codec.in_proj.bias" };
    const char *const cb_a[]  = { "codec.fsq_embd.weight",                 "codec.cb_embd.weight" };
    const char *const fn_a[]  = { "a.gen.wav.tfm.output_norm.weight", "a.gen.wav.tfm.norm.weight", "decoder.norm.weight", "codec.output_norm.weight", "codec.norm.weight" };
    const char *const sh_w[]  = { "a.gen.wav.tfm.out_proj.weight",    "decoder.lin.weight",        "codec.spec_head.weight", "codec.head.weight" };
    const char *const sh_b[]  = { "a.gen.wav.tfm.out_proj.bias",      "decoder.lin.bias",          "codec.spec_head.bias",   "codec.head.bias" };
    const char *const win_a[] = { "a.gen.wav.istft.window",           "decoder.istft.window",      "codec.istft.window" };

    const lfm_tensor_view_t *tv_qcb = lfm_mmproj_find_any(&idx, qcb_a, 2U);
    const lfm_tensor_view_t *tv_fq  = lfm_rpack_resolve_any(sidecar, &idx, fq_w, 3U);
    const lfm_tensor_view_t *tv_in  = lfm_rpack_resolve_any(sidecar, &idx, in_w, 3U);
    const lfm_tensor_view_t *tv_cb  = lfm_mmproj_find_any(&idx, cb_a, 2U);
    const lfm_tensor_view_t *tv_lin = lfm_rpack_resolve_any(sidecar, &idx, sh_w, 2U); /* a.gen.wav.tfm.out_proj or decoder.lin */
    const lfm_tensor_view_t *tv_sh  = tv_lin ? tv_lin : lfm_rpack_resolve_any(sidecar, &idx, sh_w + 2U, 2U);

    if ((!tv_fq && !tv_cb) || !tv_sh) return LFM_AUDIO_ERR_FORMAT;

    const bool is_a_gen_wav = (lfm_mmproj_find(&idx, "a.gen.wav.tfm.out_proj.weight") != NULL ||
                               lfm_mmproj_find(&idx, "a.gen.wav.quant.first.out_proj.weight") != NULL);

    if (rcfg.d_model == 0U)         rcfg.d_model         = tv_sh->ne[0];
    if (rcfg.upsample_factor == 0U) rcfg.upsample_factor = LFM3_CODEC_UPSAMPLE;
    if (rcfg.n_codebooks == 0U)     rcfg.n_codebooks     = LFM3_FSQ_CODEBOOKS;
    if (rcfg.max_batch_m == 0U)     rcfg.max_batch_m     = 12U;
    if (rcfg.swa_window == 0U)      rcfg.swa_window      = (meta.codec_swa_window > 0U) ? meta.codec_swa_window : LFM3_SWA_CODEC_WIN;
    if (rcfg.rms_eps <= 0.0f)       rcfg.rms_eps         = (meta.codec_rms_eps > 0.0f) ? meta.codec_rms_eps : 1e-5f;

    if (rcfg.rope_theta <= 0.0f) {
        float kv_theta = 0.0f;
        if (voc_has_explicit_codec_rope_kv(&idx, &kv_theta)) {
            rcfg.rope_theta = kv_theta;
        } else if (is_a_gen_wav) {
            rcfg.rope_theta = 1000000.0f;
        } else {
            rcfg.rope_theta = (meta.codec_rope_theta > 0.0f) ? meta.codec_rope_theta : 1000000.0f;
        }
    }

    if (rcfg.n_layers == 0U) {
        uint32_t detected = 0U;
        while (detected < LFM3_CODEC_MAX_LAYERS) {
            if (!voc_resolve_blk(sidecar, &idx, true, is_a_gen_wav, "ffn_gate.weight", detected)) break;
            ++detected;
        }
        rcfg.n_layers = detected;
    }

    if (tv_fq) {
        rcfg.use_algebraic_fsq = true;
        voc_default_algebraic_fsq(&rcfg);
        wv.from_quantizer_w = *tv_fq;
        uint32_t fq_out_d   = (tv_fq->n_dims >= 2U) ? tv_fq->ne[1] : 1U;
        st = voc_load_f32_checked(lfm_mmproj_find_any(&idx, fq_b, 3U), fq_out_d, false, arena, &wv.from_quantizer_b);
        if (st != LFM_AUDIO_OK) return st;

        if (tv_qcb) wv.quant_codebook = *tv_qcb;
        if (rcfg.vocab_per_cb == 0U) {
            if (tv_qcb && tv_qcb->n_dims >= 2U) {
                rcfg.vocab_per_cb = tv_qcb->ne[1];
            } else {
                uint32_t prod = 1U;
                for (uint32_t d = 0U; d < rcfg.fsq_dims; ++d) prod *= rcfg.fsq_levels[d];
                rcfg.vocab_per_cb = prod;
            }
        }
        if (tv_in) {
            wv.in_proj_w = *tv_in;
            st = voc_load_f32_checked(lfm_mmproj_find_any(&idx, in_b, 3U), rcfg.d_model, false, arena, &wv.in_proj_b);
            if (st != LFM_AUDIO_OK) return st;
        }
    } else {
        wv.fsq_cb_embd = *tv_cb;
        if (rcfg.vocab_per_cb == 0U && tv_cb->n_dims >= 2U) {
            rcfg.vocab_per_cb = tv_cb->ne[1] / rcfg.n_codebooks;
        }
    }

    if (tv_lin && rcfg.spec_head_mode == LFM_SPEC_HEAD_CARTESIAN) {
        rcfg.spec_head_mode = LFM_SPEC_HEAD_POLAR_EXP;
    }

    const lfm_tensor_view_t *tv_up = lfm_mmproj_find(&idx, "codec.upsample_pos.weight");
    st = voc_load_f32_checked(tv_up, rcfg.upsample_factor * rcfg.d_model, false, arena, &wv.upsample_pos_embd);
    if (st != LFM_AUDIO_OK) return st;

    st = voc_load_f32_checked(lfm_mmproj_find_any(&idx, fn_a, 5U), rcfg.d_model, false, arena, &wv.final_norm_w);
    if (st != LFM_AUDIO_OK) return st;

    wv.spec_head_w = *tv_sh;
    st = voc_load_f32_checked(lfm_mmproj_find_any(&idx, sh_b, 4U), 2U * LFM3_CODEC_FREQ_BINS, false, arena, &wv.spec_head_b);
    if (st != LFM_AUDIO_OK) return st;

    const lfm_tensor_view_t *tv_win = lfm_mmproj_find_any(&idx, win_a, 3U);
    st = voc_load_f32_checked(tv_win, LFM3_CODEC_N_FFT, false, arena, &wv.istft_window);
    if (st != LFM_AUDIO_OK) return st;

    for (uint32_t l = 0U; l < rcfg.n_layers; ++l) {
        voc_layer_views_t *lw = &wv.layers[l];

        const lfm_tensor_view_t *n1 = voc_resolve_blk(sidecar, &idx, true, is_a_gen_wav, "ln1.weight", l);
        if (!n1) n1 = voc_resolve_blk(sidecar, &idx, true, is_a_gen_wav, "attn_norm.weight", l);
        const lfm_tensor_view_t *n2 = voc_resolve_blk(sidecar, &idx, true, is_a_gen_wav, "ln2.weight", l);
        if (!n2) n2 = voc_resolve_blk(sidecar, &idx, true, is_a_gen_wav, "ffn_norm.weight", l);

        const lfm_tensor_view_t *apn = voc_resolve_blk(sidecar, &idx, true, is_a_gen_wav, "attn_post_norm.weight", l);
        const lfm_tensor_view_t *fpn = voc_resolve_blk(sidecar, &idx, true, is_a_gen_wav, "ffn_post_norm.weight",  l);

        if ((st = voc_load_f32_checked(n1,  rcfg.d_model, true,  arena, &lw->op_norm_w))        != LFM_AUDIO_OK) return st;
        if ((st = voc_load_f32_checked(n2,  rcfg.d_model, true,  arena, &lw->ffn_norm_w))       != LFM_AUDIO_OK) return st;
        if ((st = voc_load_f32_checked(apn, rcfg.d_model, false, arena, &lw->attn_post_norm_w)) != LFM_AUDIO_OK) return st;
        if ((st = voc_load_f32_checked(fpn, rcfg.d_model, false, arena, &lw->ffn_post_norm_w))  != LFM_AUDIO_OK) return st;

        const lfm_tensor_view_t *pw1 = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "conv_pw1.weight", l);
        if (pw1) {
            const lfm_tensor_view_t *dw  = voc_resolve_blk(sidecar, &idx, true,  is_a_gen_wav, "conv_dw.weight",  l);
            const lfm_tensor_view_t *pw2 = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "conv_pw2.weight", l);
            if (!dw || !pw2) return LFM_AUDIO_ERR_FORMAT;

            if (rcfg.conv_k == 0U) rcfg.conv_k = (dw->ne[0] < dw->ne[1]) ? dw->ne[0] : dw->ne[1];
            rcfg.layer_types[l] = LFM_CODEC_LAYER_SHORTCONV;
            lw->conv_in_proj_w  = *pw1;
            lw->conv_out_proj_w = *pw2;
            if ((st = voc_conv_dw_to_tap_major(dw, rcfg.d_model, rcfg.conv_k, arena, &lw->conv_kernel_w)) != LFM_AUDIO_OK) {
                return st;
            }
        } else {
            const lfm_tensor_view_t *wq   = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "attn_q.weight",   l);
            const lfm_tensor_view_t *wk   = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "attn_k.weight",   l);
            const lfm_tensor_view_t *wv_t = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "attn_v.weight",   l);
            const lfm_tensor_view_t *wo   = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "attn_out.weight", l);
            if (!wo) wo = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "attn_output.weight", l);
            const lfm_tensor_view_t *qn   = voc_resolve_blk(sidecar, &idx, true,  is_a_gen_wav, "attn_q_norm.weight", l);
            const lfm_tensor_view_t *kn   = voc_resolve_blk(sidecar, &idx, true,  is_a_gen_wav, "attn_k_norm.weight", l);
            const lfm_tensor_view_t *gw   = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "attn_gate.weight",   l);
            if (!wq || !wk || !wv_t || !wo) return LFM_AUDIO_ERR_FORMAT;

            if (rcfg.head_dim == 0U)   rcfg.head_dim   = qn ? qn->ne[0] : 64U;
            if (rcfg.n_heads == 0U)    rcfg.n_heads    = rcfg.d_model / rcfg.head_dim;
            if (rcfg.n_kv_heads == 0U) rcfg.n_kv_heads = wk->ne[1] / rcfg.head_dim;

            rcfg.layer_types[l] = LFM_CODEC_LAYER_SWA;
            lw->wq = *wq;
            lw->wk = *wk;
            lw->wv = *wv_t;
            lw->wo = *wo;
            if ((st = voc_load_f32_checked(qn, rcfg.head_dim, false, arena, &lw->q_norm_w)) != LFM_AUDIO_OK) return st;
            if ((st = voc_load_f32_checked(kn, rcfg.head_dim, false, arena, &lw->k_norm_w)) != LFM_AUDIO_OK) return st;
            if (gw) lw->gate_w = *gw;
        }

        const lfm_tensor_view_t *fg = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "ffn_gate.weight", l);
        const lfm_tensor_view_t *fu = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "ffn_up.weight",   l);
        const lfm_tensor_view_t *fd = voc_resolve_blk(sidecar, &idx, false, is_a_gen_wav, "ffn_down.weight", l);
        if (!fg || !fu || !fd) return LFM_AUDIO_ERR_FORMAT;

        if (rcfg.ffn_dim == 0U) rcfg.ffn_dim = fd->ne[0];
        lw->w_gate = *fg;
        lw->w_up   = *fu;
        lw->w_down = *fd;
    }

    return vocoder_init_views(ctx, arena, &wv, &rcfg, false);
}

lfm_status_t lfm_vocoder_set_threadpool(lfm_vocoder_ctx_t *ctx, lfm_threadpool_t *tp) {
    if (!ctx || !ctx->priv) return LFM_AUDIO_ERR_INVAL;
    ((lfm_vocoder_priv_t *)ctx->priv)->tp = tp;
    return LFM_AUDIO_OK;
}

void lfm_vocoder_reset(lfm_vocoder_ctx_t *ctx) {
    if (!ctx) return;
    lfm_istft_1280_reset(&ctx->istft);
    if (!ctx->priv) return;

    lfm_vocoder_priv_t *priv = (lfm_vocoder_priv_t *)ctx->priv;
    for (uint32_t l = 0U; l < ctx->cfg.n_layers; ++l) {
        if (ctx->cfg.layer_types[l] == LFM_CODEC_LAYER_SHORTCONV) {
            lfm3_shortconv_reset(&priv->conv_states[l]);
        } else {
            lfm3_swa_kv_reset(&priv->kv_caches[l]);
        }
    }
    priv->step_pos = 0U;
}

static lfm_status_t voc_step_shortconv_layer(lfm_vocoder_priv_t      *priv,
                                           const voc_layer_views_t *lw,
                                           uint32_t                 layer_idx,
                                           uint32_t                 M,
                                           uint32_t                 D) {
    lfm_status_t st = lfm_gemm_f32_weight_mt(
        priv->tp, &lw->conv_in_proj_w, NULL, priv->buf_norm, M, priv->buf_bcx);
    if (st != LFM_AUDIO_OK) return st;

    for (uint32_t t = 0U; t < M; ++t) {
        const float *b_t = priv->buf_bcx + (size_t)t * 3U * D;
        const float *c_t = b_t + D;
        const float *x_t = b_t + (size_t)2U * D;
        st = lfm3_shortconv_step(&priv->conv_states[layer_idx], b_t, c_t, x_t,
                                 lw->conv_kernel_w,
                                 priv->buf_gated + (size_t)t * D);
        if (st != LFM_AUDIO_OK) return st;
    }

    return lfm_gemm_f32_weight_mt(
        priv->tp, &lw->conv_out_proj_w, NULL, priv->buf_gated, M, priv->buf_proj);
}

static lfm_status_t voc_step_swa_layer(lfm_vocoder_priv_t      *priv,
                                     const lfm_vocoder_cfg_t *cfg,
                                     const voc_layer_views_t *lw,
                                     uint32_t                 layer_idx,
                                     uint32_t                 M,
                                     float                    attn_scale) {
    const uint32_t D          = cfg->d_model;
    const uint32_t n_heads    = cfg->n_heads;
    const uint32_t n_kv_heads = cfg->n_kv_heads;
    const uint32_t head_dim   = cfg->head_dim;
    const uint32_t kv_dim     = n_kv_heads * head_dim;
    const float    eps        = cfg->rms_eps;
    const float    theta      = cfg->rope_theta;

    lfm_status_t st;
    if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->wq, NULL, priv->buf_norm, M, priv->buf_q)) != LFM_AUDIO_OK) return st;
    if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->wk, NULL, priv->buf_norm, M, priv->buf_k)) != LFM_AUDIO_OK) return st;
    if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->wv, NULL, priv->buf_norm, M, priv->buf_v)) != LFM_AUDIO_OK) return st;
    if (lw->gate_w.data) {
        if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->gate_w, NULL, priv->buf_norm, M, priv->buf_gate)) != LFM_AUDIO_OK) return st;
    }

    for (uint32_t t = 0U; t < M; ++t) {
        float *q_t = priv->buf_q    + (size_t)t * D;
        float *k_t = priv->buf_k    + (size_t)t * kv_dim;
        float *v_t = priv->buf_v    + (size_t)t * kv_dim;
        float *a_t = priv->buf_attn + (size_t)t * D;

        if (lw->q_norm_w) {
            for (uint32_t h = 0U; h < n_heads; ++h) {
                float *qh = q_t + (size_t)h * head_dim;
                voc_rmsnorm_f32(qh, lw->q_norm_w, head_dim, eps, qh);
            }
        }
        if (lw->k_norm_w) {
            for (uint32_t h = 0U; h < n_kv_heads; ++h) {
                float *kh = k_t + (size_t)h * head_dim;
                voc_rmsnorm_f32(kh, lw->k_norm_w, head_dim, eps, kh);
            }
        }

        uint32_t pos = priv->step_pos + t;
        if ((st = lfm3_rope_apply(q_t, n_heads,    head_dim, head_dim, pos, theta)) != LFM_AUDIO_OK) return st;
        if ((st = lfm3_rope_apply(k_t, n_kv_heads, head_dim, head_dim, pos, theta)) != LFM_AUDIO_OK) return st;
        if ((st = lfm3_swa_step(&priv->kv_caches[layer_idx], q_t, k_t, v_t, n_heads, attn_scale, a_t)) != LFM_AUDIO_OK) return st;

        if (lw->gate_w.data) {
            if ((st = lfm3_head_sigmoid_gate(a_t, priv->buf_gate + (size_t)t * n_heads, n_heads, head_dim)) != LFM_AUDIO_OK) {
                return st;
            }
        }
    }

    return lfm_gemm_f32_weight_mt(priv->tp, &lw->wo, NULL, priv->buf_attn, M, priv->buf_proj);
}

static void voc_apply_residual(float       *cur,
                               const float *proj,
                               const float *post_norm_w,
                               uint32_t     M,
                               uint32_t     D,
                               float        eps) {
    if (post_norm_w) {
        for (uint32_t t = 0U; t < M; ++t) {
            voc_post_norm_add_f32(cur + (size_t)t * D, proj + (size_t)t * D, post_norm_w, D, eps);
        }
    } else {
        voc_add_inplace_f32(cur, proj, M * D);
    }
}

lfm_status_t lfm_vocoder_backbone_step(lfm_vocoder_ctx_t *ctx,
                                       const float       *in_latents,
                                       uint32_t           n_steps,
                                       float             *out_hidden) {
    if (!ctx || !ctx->priv || !ctx->weights || !in_latents || !out_hidden) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (n_steps == 0U) return LFM_AUDIO_OK;

    lfm_vocoder_priv_t        *priv = (lfm_vocoder_priv_t *)ctx->priv;
    const lfm_vocoder_cfg_t   *cfg  = &ctx->cfg;
    const voc_weights_views_t *wv   = (const voc_weights_views_t *)ctx->weights;

    const uint32_t D          = cfg->d_model;
    const uint32_t ffn_dim    = cfg->ffn_dim;
    const uint32_t head_dim   = cfg->head_dim;
    const float    eps        = cfg->rms_eps;
    const float    attn_scale = (head_dim > 0U) ? (1.0f / sqrtf((float)head_dim)) : 1.0f;

    uint32_t offset = 0U;
    while (offset < n_steps) {
        uint32_t rem = n_steps - offset;
        uint32_t M   = (rem < priv->eff_batch_m) ? rem : priv->eff_batch_m;

        memcpy(priv->buf_cur, in_latents + (size_t)offset * D, (size_t)M * D * sizeof(float));

        for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
            const voc_layer_views_t *lw = &wv->layers[l];
            lfm_status_t st;

            for (uint32_t t = 0U; t < M; ++t) {
                voc_rmsnorm_f32(priv->buf_cur + (size_t)t * D, lw->op_norm_w, D, eps,
                                priv->buf_norm + (size_t)t * D);
            }

            st = (cfg->layer_types[l] == LFM_CODEC_LAYER_SHORTCONV)
                ? voc_step_shortconv_layer(priv, lw, l, M, D)
                : voc_step_swa_layer(priv, cfg, lw, l, M, attn_scale);
            if (st != LFM_AUDIO_OK) return st;

            voc_apply_residual(priv->buf_cur, priv->buf_proj, lw->attn_post_norm_w, M, D, eps);

            for (uint32_t t = 0U; t < M; ++t) {
                voc_rmsnorm_f32(priv->buf_cur + (size_t)t * D, lw->ffn_norm_w, D, eps,
                                priv->buf_norm + (size_t)t * D);
            }

            if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->w_gate, NULL, priv->buf_norm, M, priv->buf_ffn_gate)) != LFM_AUDIO_OK) return st;
            if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->w_up,   NULL, priv->buf_norm, M, priv->buf_ffn_up))   != LFM_AUDIO_OK) return st;

            const uint32_t total_ffn = M * ffn_dim;
            for (uint32_t i = 0U; i < total_ffn; ++i) {
                priv->buf_ffn_gate[i] = voc_silu_f32(priv->buf_ffn_gate[i]) * priv->buf_ffn_up[i];
            }

            if ((st = lfm_gemm_f32_weight_mt(priv->tp, &lw->w_down, NULL, priv->buf_ffn_gate, M, priv->buf_proj)) != LFM_AUDIO_OK) return st;
            voc_apply_residual(priv->buf_cur, priv->buf_proj, lw->ffn_post_norm_w, M, D, eps);
        }

        for (uint32_t t = 0U; t < M; ++t) {
            float *dst = out_hidden + (size_t)(offset + t) * D;
            if (wv->final_norm_w) {
                voc_rmsnorm_f32(priv->buf_cur + (size_t)t * D, wv->final_norm_w, D, eps, dst);
            } else {
                memcpy(dst, priv->buf_cur + (size_t)t * D, (size_t)D * sizeof(float));
            }
        }

        priv->step_pos += M;
        offset         += M;
    }

    return LFM_AUDIO_OK;
}

static lfm_status_t voc_prepare_chunk_latents(lfm_vocoder_priv_t        *priv,
                                              const lfm_vocoder_cfg_t   *cfg,
                                              const voc_weights_views_t *wv,
                                              const uint16_t            *codes,
                                              uint32_t                   frame_off,
                                              uint32_t                   cf) {
    const uint32_t D        = cfg->d_model;
    const uint32_t n_cb     = cfg->n_codebooks;
    const uint32_t vocab    = cfg->vocab_per_cb;
    const uint32_t upsample = cfg->upsample_factor;
    const uint32_t M        = cf * upsample;

    if (cfg->use_algebraic_fsq) {
        const uint32_t fsq_d    = cfg->fsq_dims;
        const uint32_t z_dim    = n_cb * fsq_d;
        const uint32_t fq_out_d = (wv->from_quantizer_w.n_dims >= 2U) ? wv->from_quantizer_w.ne[1] : 1U;

        if (wv->quant_codebook.data) {
            memset(priv->fsq_z_buf, 0, (size_t)cf * (size_t)z_dim * sizeof(float));
            for (uint32_t f = 0U; f < cf; ++f) {
                const uint16_t *fc = codes + (size_t)(frame_off + f) * n_cb;
                float          *zf = priv->fsq_z_buf + (size_t)f * z_dim;
                for (uint32_t cb = 0U; cb < n_cb; ++cb) {
                    lfm_status_t st = lfm_embed_add_row(&wv->quant_codebook, fc[cb], zf + (size_t)cb * fsq_d, fsq_d);
                    if (st != LFM_AUDIO_OK) return st;
                }
            }
        } else {
            for (uint32_t f = 0U; f < cf; ++f) {
                const uint16_t *fc = codes + (size_t)(frame_off + f) * n_cb;
                lfm_status_t st = lfm_fsq_decode_indices(
                    fc, n_cb, cfg->fsq_levels, fsq_d, cfg->fsq_norm_mode, cfg->fsq_msb_first,
                    priv->fsq_z_buf + (size_t)f * z_dim);
                if (st != LFM_AUDIO_OK) return st;
            }
        }

        lfm_status_t st = lfm_gemm_f32_weight_mt(
            priv->tp, &wv->from_quantizer_w, wv->from_quantizer_b, priv->fsq_z_buf, cf, priv->fq_proj_buf);
        if (st != LFM_AUDIO_OK) return st;

        if (wv->in_proj_w.data) {
            st = lfm_gemm_f32_weight_mt(
                priv->tp, &wv->in_proj_w, wv->in_proj_b, priv->fq_proj_buf, cf, priv->in_proj_buf);
            if (st != LFM_AUDIO_OK) return st;
            for (uint32_t f = 0U; f < cf; ++f) {
                const float *base = priv->in_proj_buf + (size_t)f * D;
                for (uint32_t u = 0U; u < upsample; ++u) {
                    memcpy(priv->buf_latents + (size_t)(f * upsample + u) * D, base, (size_t)D * sizeof(float));
                }
            }
        } else if (fq_out_d == upsample * D) {
            memcpy(priv->buf_latents, priv->fq_proj_buf, (size_t)M * (size_t)D * sizeof(float));
        } else {
            for (uint32_t f = 0U; f < cf; ++f) {
                const float *base = priv->fq_proj_buf + (size_t)f * D;
                for (uint32_t u = 0U; u < upsample; ++u) {
                    memcpy(priv->buf_latents + (size_t)(f * upsample + u) * D, base, (size_t)D * sizeof(float));
                }
            }
        }
    } else {
        for (uint32_t f = 0U; f < cf; ++f) {
            const uint16_t *f_codes = codes + (size_t)(frame_off + f) * n_cb;
            float          *base_v  = priv->buf_latents + (size_t)(f * upsample) * D;
            memset(base_v, 0, (size_t)D * sizeof(float));

            for (uint32_t cb = 0U; cb < n_cb; ++cb) {
                uint32_t row_idx = cb * vocab + (uint32_t)f_codes[cb];
                lfm_status_t st = lfm_embed_add_row(&wv->fsq_cb_embd, row_idx, base_v, D);
                if (st != LFM_AUDIO_OK) return st;
            }
            for (uint32_t u = 1U; u < upsample; ++u) {
                memcpy(priv->buf_latents + (size_t)(f * upsample + u) * D, base_v, (size_t)D * sizeof(float));
            }
        }
    }

    if (wv->upsample_pos_embd) {
        for (uint32_t f = 0U; f < cf; ++f) {
            for (uint32_t u = 0U; u < upsample; ++u) {
                voc_add_inplace_f32(priv->buf_latents + (size_t)(f * upsample + u) * D,
                                    wv->upsample_pos_embd + (size_t)u * D, D);
            }
        }
    }
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_vocoder_decode_frames(lfm_vocoder_ctx_t *ctx,
                                       const uint16_t    *codes,
                                       uint32_t           n_frames,
                                       float             *out_pcm_24k) {
    if (!ctx || !ctx->priv || !ctx->weights || (n_frames > 0U && (!codes || !out_pcm_24k))) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (n_frames == 0U) return LFM_AUDIO_OK;

    lfm_vocoder_priv_t        *priv = (lfm_vocoder_priv_t *)ctx->priv;
    const lfm_vocoder_cfg_t   *cfg  = &ctx->cfg;
    const voc_weights_views_t *wv   = (const voc_weights_views_t *)ctx->weights;

    const uint32_t n_cb     = cfg->n_codebooks;
    const uint32_t vocab    = cfg->vocab_per_cb;
    const uint32_t upsample = cfg->upsample_factor;

    const size_t total_codes = (size_t)n_frames * (size_t)n_cb;
    for (size_t i = 0U; i < total_codes; ++i) {
        if ((uint32_t)codes[i] >= vocab) return LFM_AUDIO_ERR_INVAL;
    }

    uint32_t max_frames_per_chunk = priv->eff_batch_m / upsample;
    if (max_frames_per_chunk == 0U) max_frames_per_chunk = 1U;

    uint32_t frame_off = 0U;
    while (frame_off < n_frames) {
        uint32_t rem_f = n_frames - frame_off;
        uint32_t cf    = (rem_f < max_frames_per_chunk) ? rem_f : max_frames_per_chunk;
        uint32_t M     = cf * upsample;

        lfm_status_t st = voc_prepare_chunk_latents(priv, cfg, wv, codes, frame_off, cf);
        if (st != LFM_AUDIO_OK) return st;

        st = lfm_vocoder_backbone_step(ctx, priv->buf_latents, M, priv->buf_hidden);
        if (st != LFM_AUDIO_OK) return st;

        st = lfm_gemm_f32_weight_mt(
            priv->tp, &wv->spec_head_w, wv->spec_head_b, priv->buf_hidden, M, priv->buf_spec);
        if (st != LFM_AUDIO_OK) return st;

        const size_t pcm_base = (size_t)frame_off * (size_t)upsample * LFM3_CODEC_HOP_LEN;
        for (uint32_t s = 0U; s < M; ++s) {
            const float *raw_s = priv->buf_spec + (size_t)s * 2U * LFM3_CODEC_FREQ_BINS;
            st = lfm_spec_head_to_complex(
                raw_s, LFM3_CODEC_FREQ_BINS, cfg->spec_head_mode, cfg->spec_mag_clamp_max,
                priv->spec_re_buf, priv->spec_im_buf);
            if (st != LFM_AUDIO_OK) return st;

            st = lfm_istft_1280_step(
                &ctx->istft, priv->spec_re_buf, priv->spec_im_buf,
                out_pcm_24k + pcm_base + (size_t)s * LFM3_CODEC_HOP_LEN);
            if (st != LFM_AUDIO_OK) return st;
        }

        frame_off += cf;
    }

    return LFM_AUDIO_OK;
}
