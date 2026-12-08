#include "lfm_audio_dsp.h"

#include <math.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#if defined(__FMA__)
#define LFM_DSP_FMADD_PS(a, b, c)  _mm256_fmadd_ps((a), (b), (c))
#define LFM_DSP_FNMADD_PS(a, b, c) _mm256_fnmadd_ps((a), (b), (c))
#else
#define LFM_DSP_FMADD_PS(a, b, c)  _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#define LFM_DSP_FNMADD_PS(a, b, c) _mm256_sub_ps((c), _mm256_mul_ps((a), (b)))
#endif
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

static const double K_TWO_PI = 6.28318530717958647692;

/* 64-byte aligned sub-table offsets inside ctx->fft_twiddles (704 floats = 2,816 B):
 *   TW200_RE[25][8] :   0..199 (padded to 208)
 *   TW200_IM[25][8] : 208..407 (padded to 416)
 *   TW25_RE[5][5]   : 416..440 (padded to 448)
 *   TW25_IM[5][5]   : 448..472 (padded to 480)
 *   TW400_RE[100]   : 480..579 (padded to 592)
 *   TW400_IM[100]   : 592..691 (padded to 704)
 */
#define LFM_TW200_RE_OFF    0U
#define LFM_TW200_IM_OFF  208U
#define LFM_TW25_RE_OFF   416U
#define LFM_TW25_IM_OFF   448U
#define LFM_TW400_RE_OFF  480U
#define LFM_TW400_IM_OFF  592U
#define LFM_TW400_TOTAL   704U

#define LFM_SINC_LOBES      16U
#define LFM_SINC_MAX_HALFW  512
#define LFM_SINC_CUTOFF_K   0.90 /* Transition finishes cleanly before dst Nyquist */

/* --------------------------------------------------------------------------
 * Internal Helpers (Slaney Scale, SIMD Kernels, 5-pt Vec8 Butterfly)
 * -------------------------------------------------------------------------- */

static double hz_to_mel_slaney(double hz) {
    const double f_sp        = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = min_log_hz / f_sp; /* 15.0 */
    const double logstep     = log(6.4) / 27.0;
    if (hz >= min_log_hz) {
        return min_log_mel + log(hz / min_log_hz) / logstep;
    }
    return hz / f_sp;
}

static double mel_to_hz_slaney(double mel) {
    const double f_sp        = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = min_log_hz / f_sp; /* 15.0 */
    const double logstep     = log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return min_log_hz * exp(logstep * (mel - min_log_mel));
    }
    return mel * f_sp;
}

static inline float sparse_dot_f32(const float *a, const float *b, uint32_t len) {
    uint32_t i = 0U;
    float sum = 0.0f;

#if defined(__AVX2__)
    if (len >= 8U) {
        __m256 acc = _mm256_setzero_ps();
        for (; i + 8U <= len; i += 8U) {
            acc = LFM_DSP_FMADD_PS(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
        }
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        sum = _mm_cvtss_f32(s1);
    }
#elif defined(__aarch64__)
    if (len >= 4U) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; i + 4U <= len; i += 4U) {
            acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
        }
        sum = vaddvq_f32(acc);
    }
#endif

    for (; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline void apply_hann_400(const float *pcm_400, const float *hann_400, float *dst_400) {
    uint32_t i = 0U;
#if defined(__AVX2__)
    for (; i < LFM3_MEL_WIN_LEN; i += 8U) {
        _mm256_store_ps(dst_400 + i,
                        _mm256_mul_ps(_mm256_load_ps(pcm_400 + i), _mm256_load_ps(hann_400 + i)));
    }
#elif defined(__aarch64__)
    for (; i < LFM3_MEL_WIN_LEN; i += 4U) {
        vst1q_f32(dst_400 + i, vmulq_f32(vld1q_f32(pcm_400 + i), vld1q_f32(hann_400 + i)));
    }
#else
    for (; i < LFM3_MEL_WIN_LEN; ++i) {
        dst_400[i] = pcm_400[i] * hann_400[i];
    }
#endif
}

static inline void compute_power_201(const float *re, const float *im, float *power) {
    uint32_t k = 0U;
#if defined(__AVX2__)
    for (; k < 200U; k += 8U) {
        __m256 vr = _mm256_load_ps(re + k);
        __m256 vi = _mm256_load_ps(im + k);
        _mm256_store_ps(power + k, LFM_DSP_FMADD_PS(vr, vr, _mm256_mul_ps(vi, vi)));
    }
#elif defined(__aarch64__)
    for (; k < 200U; k += 4U) {
        float32x4_t vr = vld1q_f32(re + k);
        float32x4_t vi = vld1q_f32(im + k);
        vst1q_f32(power + k, vfmaq_f32(vmulq_f32(vi, vi), vr, vr));
    }
#else
    for (; k < 200U; ++k) {
        power[k] = re[k] * re[k] + im[k] * im[k];
    }
#endif
    power[200] = re[200] * re[200] + im[200] * im[200];
}

#if defined(__AVX2__)
static inline __m256 avx2_reverse_ps(__m256 v) {
    const __m256i idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    return _mm256_permutevar8x32_ps(v, idx);
}
#elif defined(__aarch64__)
static inline float32x4_t neon_reverse_f32(float32x4_t v) {
    float32x4_t r = vrev64q_f32(v);
    return vextq_f32(r, r, 2);
}
#endif

/* 5-point forward complex DFT across 8 parallel lanes (32B-aligned rows) */
static inline void dft5_vec8(const float *x0r, const float *x0i,
                             const float *x1r, const float *x1i,
                             const float *x2r, const float *x2i,
                             const float *x3r, const float *x3i,
                             const float *x4r, const float *x4i,
                             float *o0r, float *o0i,
                             float *o1r, float *o1i,
                             float *o2r, float *o2i,
                             float *o3r, float *o3i,
                             float *o4r, float *o4i) {
    const float C1 =  0.30901699437494742410f; /* cos(2*pi/5) */
    const float C2 = -0.80901699437494742410f; /* cos(4*pi/5) */
    const float S1 =  0.95105651629515357212f; /* sin(2*pi/5) */
    const float S2 =  0.58778525229247312917f; /* sin(4*pi/5) */

#if defined(__AVX2__)
    const __m256 vc1 = _mm256_set1_ps(C1);
    const __m256 vc2 = _mm256_set1_ps(C2);
    const __m256 vs1 = _mm256_set1_ps(S1);
    const __m256 vs2 = _mm256_set1_ps(S2);

    __m256 a0r = _mm256_load_ps(x0r), a0i = _mm256_load_ps(x0i);
    __m256 a1r = _mm256_load_ps(x1r), a1i = _mm256_load_ps(x1i);
    __m256 a2r = _mm256_load_ps(x2r), a2i = _mm256_load_ps(x2i);
    __m256 a3r = _mm256_load_ps(x3r), a3i = _mm256_load_ps(x3i);
    __m256 a4r = _mm256_load_ps(x4r), a4i = _mm256_load_ps(x4i);

    __m256 t1r = _mm256_add_ps(a1r, a4r), t1i = _mm256_add_ps(a1i, a4i);
    __m256 t2r = _mm256_add_ps(a2r, a3r), t2i = _mm256_add_ps(a2i, a3i);
    __m256 t3r = _mm256_sub_ps(a1r, a4r), t3i = _mm256_sub_ps(a1i, a4i);
    __m256 t4r = _mm256_sub_ps(a2r, a3r), t4i = _mm256_sub_ps(a2i, a3i);

    _mm256_store_ps(o0r, _mm256_add_ps(a0r, _mm256_add_ps(t1r, t2r)));
    _mm256_store_ps(o0i, _mm256_add_ps(a0i, _mm256_add_ps(t1i, t2i)));

    __m256 m1r = LFM_DSP_FMADD_PS(vc2, t2r, LFM_DSP_FMADD_PS(vc1, t1r, a0r));
    __m256 m1i = LFM_DSP_FMADD_PS(vc2, t2i, LFM_DSP_FMADD_PS(vc1, t1i, a0i));
    __m256 u1r = LFM_DSP_FMADD_PS(vs2, t4r, _mm256_mul_ps(vs1, t3r));
    __m256 u1i = LFM_DSP_FMADD_PS(vs2, t4i, _mm256_mul_ps(vs1, t3i));

    _mm256_store_ps(o1r, _mm256_add_ps(m1r, u1i));
    _mm256_store_ps(o1i, _mm256_sub_ps(m1i, u1r));
    _mm256_store_ps(o4r, _mm256_sub_ps(m1r, u1i));
    _mm256_store_ps(o4i, _mm256_add_ps(m1i, u1r));

    __m256 m2r = LFM_DSP_FMADD_PS(vc1, t2r, LFM_DSP_FMADD_PS(vc2, t1r, a0r));
    __m256 m2i = LFM_DSP_FMADD_PS(vc1, t2i, LFM_DSP_FMADD_PS(vc2, t1i, a0i));
    __m256 u2r = LFM_DSP_FNMADD_PS(vs1, t4r, _mm256_mul_ps(vs2, t3r));
    __m256 u2i = LFM_DSP_FNMADD_PS(vs1, t4i, _mm256_mul_ps(vs2, t3i));

    _mm256_store_ps(o2r, _mm256_add_ps(m2r, u2i));
    _mm256_store_ps(o2i, _mm256_sub_ps(m2i, u2r));
    _mm256_store_ps(o3r, _mm256_sub_ps(m2r, u2i));
    _mm256_store_ps(o3i, _mm256_add_ps(m2i, u2r));

#elif defined(__aarch64__)
    const float32x4_t vc1 = vdupq_n_f32(C1);
    const float32x4_t vc2 = vdupq_n_f32(C2);
    const float32x4_t vs1 = vdupq_n_f32(S1);
    const float32x4_t vs2 = vdupq_n_f32(S2);

    for (uint32_t off = 0U; off < 8U; off += 4U) {
        float32x4_t a0r = vld1q_f32(x0r + off), a0i = vld1q_f32(x0i + off);
        float32x4_t a1r = vld1q_f32(x1r + off), a1i = vld1q_f32(x1i + off);
        float32x4_t a2r = vld1q_f32(x2r + off), a2i = vld1q_f32(x2i + off);
        float32x4_t a3r = vld1q_f32(x3r + off), a3i = vld1q_f32(x3i + off);
        float32x4_t a4r = vld1q_f32(x4r + off), a4i = vld1q_f32(x4i + off);

        float32x4_t t1r = vaddq_f32(a1r, a4r), t1i = vaddq_f32(a1i, a4i);
        float32x4_t t2r = vaddq_f32(a2r, a3r), t2i = vaddq_f32(a2i, a3i);
        float32x4_t t3r = vsubq_f32(a1r, a4r), t3i = vsubq_f32(a1i, a4i);
        float32x4_t t4r = vsubq_f32(a2r, a3r), t4i = vsubq_f32(a2i, a3i);

        vst1q_f32(o0r + off, vaddq_f32(a0r, vaddq_f32(t1r, t2r)));
        vst1q_f32(o0i + off, vaddq_f32(a0i, vaddq_f32(t1i, t2i)));

        float32x4_t m1r = vfmaq_f32(vfmaq_f32(a0r, vc1, t1r), vc2, t2r);
        float32x4_t m1i = vfmaq_f32(vfmaq_f32(a0i, vc1, t1i), vc2, t2i);
        float32x4_t u1r = vfmaq_f32(vmulq_f32(vs1, t3r), vs2, t4r);
        float32x4_t u1i = vfmaq_f32(vmulq_f32(vs1, t3i), vs2, t4i);

        vst1q_f32(o1r + off, vaddq_f32(m1r, u1i));
        vst1q_f32(o1i + off, vsubq_f32(m1i, u1r));
        vst1q_f32(o4r + off, vsubq_f32(m1r, u1i));
        vst1q_f32(o4i + off, vaddq_f32(m1i, u1r));

        float32x4_t m2r = vfmaq_f32(vfmaq_f32(a0r, vc2, t1r), vc1, t2r);
        float32x4_t m2i = vfmaq_f32(vfmaq_f32(a0i, vc2, t1i), vc1, t2i);
        float32x4_t u2r = vfmsq_f32(vmulq_f32(vs2, t3r), vs1, t4r);
        float32x4_t u2i = vfmsq_f32(vmulq_f32(vs2, t3i), vs1, t4i);

        vst1q_f32(o2r + off, vaddq_f32(m2r, u2i));
        vst1q_f32(o2i + off, vsubq_f32(m2i, u2r));
        vst1q_f32(o3r + off, vsubq_f32(m2r, u2i));
        vst1q_f32(o3i + off, vaddq_f32(m2i, u2r));
    }

#else
    for (uint32_t k = 0U; k < 8U; ++k) {
        float a0r = x0r[k], a0i = x0i[k];
        float a1r = x1r[k], a1i = x1i[k];
        float a2r = x2r[k], a2i = x2i[k];
        float a3r = x3r[k], a3i = x3i[k];
        float a4r = x4r[k], a4i = x4i[k];

        float t1r = a1r + a4r, t1i = a1i + a4i;
        float t2r = a2r + a3r, t2i = a2i + a3i;
        float t3r = a1r - a4r, t3i = a1i - a4i;
        float t4r = a2r - a3r, t4i = a2i - a3i;

        o0r[k] = a0r + t1r + t2r;
        o0i[k] = a0i + t1i + t2i;

        float m1r = a0r + C1 * t1r + C2 * t2r;
        float m1i = a0i + C1 * t1i + C2 * t2i;
        float u1r = S1 * t3r + S2 * t4r;
        float u1i = S1 * t3i + S2 * t4i;

        o1r[k] = m1r + u1i;  o1i[k] = m1i - u1r;
        o4r[k] = m1r - u1i;  o4i[k] = m1i + u1r;

        float m2r = a0r + C2 * t1r + C1 * t2r;
        float m2i = a0i + C2 * t1i + C1 * t2i;
        float u2r = S2 * t3r - S1 * t4r;
        float u2i = S2 * t3i - S1 * t4i;

        o2r[k] = m2r + u2i;  o2i[k] = m2i - u2r;
        o3r[k] = m2r - u2i;  o3i[k] = m2i + u2r;
    }
#endif
}

/* Multiply 8-lane complex vector in-place by scalar complex twiddle (wr, wi) */
static inline void cmul_scalar_vec8(float *re, float *im, float wr, float wi) {
#if defined(__AVX2__)
    __m256 vr  = _mm256_load_ps(re);
    __m256 vi  = _mm256_load_ps(im);
    __m256 vwr = _mm256_set1_ps(wr);
    __m256 vwi = _mm256_set1_ps(wi);
    _mm256_store_ps(re, LFM_DSP_FNMADD_PS(vi, vwi, _mm256_mul_ps(vr, vwr)));
    _mm256_store_ps(im, LFM_DSP_FMADD_PS(vr, vwi, _mm256_mul_ps(vi, vwr)));
#elif defined(__aarch64__)
    float32x4_t vwr = vdupq_n_f32(wr);
    float32x4_t vwi = vdupq_n_f32(wi);
    for (uint32_t off = 0U; off < 8U; off += 4U) {
        float32x4_t vr = vld1q_f32(re + off);
        float32x4_t vi = vld1q_f32(im + off);
        vst1q_f32(re + off, vfmsq_f32(vmulq_f32(vr, vwr), vi, vwi));
        vst1q_f32(im + off, vfmaq_f32(vmulq_f32(vi, vwr), vr, vwi));
    }
#else
    for (uint32_t k = 0U; k < 8U; ++k) {
        float r = re[k], i = im[k];
        re[k] = r * wr - i * wi;
        im[k] = r * wi + i * wr;
    }
#endif
}

/* --------------------------------------------------------------------------
 * 1. Initialization & Reset
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_mel_init(lfm_mel_ctx_t *ctx, lfm_arena_t *arena,
                          float sample_rate, float f_min, float f_max,
                          float log_floor, float norm_offset, float norm_divisor) {
    if (!ctx || !arena) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (!(sample_rate > 0.0f) || !(norm_divisor > 0.0f) ||
        !(f_min >= 0.0f) || !(f_max > f_min) || f_max > sample_rate * 0.5f + 1e-3f) {
        return LFM_AUDIO_ERR_INVAL;
    }

    memset(ctx, 0, sizeof(*ctx));

    ctx->hann_win     = (float *)lfm_arena_alloc(arena, LFM3_MEL_WIN_LEN * sizeof(float), LFM_CACHE_LINE);
    ctx->fft_twiddles = (float *)lfm_arena_alloc(arena, LFM_TW400_TOTAL * sizeof(float), LFM_CACHE_LINE);
    ctx->mel_spans    = (lfm_mel_span_t *)lfm_arena_alloc(arena, LFM3_MEL_BINS * sizeof(lfm_mel_span_t), LFM_CACHE_LINE);
    ctx->pcm_ring     = (float *)lfm_arena_alloc(arena, LFM3_MEL_WIN_LEN * sizeof(float), LFM_CACHE_LINE);
    ctx->fft_scratch  = (float *)lfm_arena_alloc(arena, LFM3_MEL_N_FFT * sizeof(float), LFM_CACHE_LINE);
    ctx->power_bins   = (float *)lfm_arena_alloc(arena, 208U * sizeof(float), LFM_CACHE_LINE);

    if (!ctx->hann_win || !ctx->fft_twiddles || !ctx->mel_spans ||
        !ctx->pcm_ring || !ctx->fft_scratch  || !ctx->power_bins) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    /* 1. Periodic 400-pt Hann window (torch.hann_window(400, periodic=True)) */
    for (uint32_t n = 0U; n < LFM3_MEL_WIN_LEN; ++n) {
        ctx->hann_win[n] = (float)(0.5 * (1.0 - cos(K_TWO_PI * (double)n / (double)LFM3_MEL_WIN_LEN)));
    }

    /* 2. Precompute 400-pt (2 x 8 x 25) mixed-radix FFT twiddle tables */
    memset(ctx->fft_twiddles, 0, LFM_TW400_TOTAL * sizeof(float));

    float *tw200_re = ctx->fft_twiddles + LFM_TW200_RE_OFF;
    float *tw200_im = ctx->fft_twiddles + LFM_TW200_IM_OFF;
    for (uint32_t m2 = 0U; m2 < 25U; ++m2) {
        for (uint32_t k1 = 0U; k1 < 8U; ++k1) {
            double ang = K_TWO_PI * (double)(m2 * k1) / 200.0;
            tw200_re[m2 * 8U + k1] = (float)cos(ang);
            tw200_im[m2 * 8U + k1] = (float)(-sin(ang));
        }
    }

    float *tw25_re = ctx->fft_twiddles + LFM_TW25_RE_OFF;
    float *tw25_im = ctx->fft_twiddles + LFM_TW25_IM_OFF;
    for (uint32_t b = 0U; b < 5U; ++b) {
        for (uint32_t p = 0U; p < 5U; ++p) {
            double ang = K_TWO_PI * (double)(b * p) / 25.0;
            tw25_re[b * 5U + p] = (float)cos(ang);
            tw25_im[b * 5U + p] = (float)(-sin(ang));
        }
    }

    float *tw400_re = ctx->fft_twiddles + LFM_TW400_RE_OFF;
    float *tw400_im = ctx->fft_twiddles + LFM_TW400_IM_OFF;
    for (uint32_t k = 0U; k < 100U; ++k) {
        double ang = K_TWO_PI * (double)k / 400.0;
        tw400_re[k] = (float)cos(ang);
        tw400_im[k] = (float)(-sin(ang));
    }

    /* 3. Two-pass exact Slaney triangular mel filterbank over 201 FFT bins */
    double f_pts[LFM3_MEL_BINS + 2U];
    double mel_min = hz_to_mel_slaney((double)f_min);
    double mel_max = hz_to_mel_slaney((double)f_max);
    for (uint32_t i = 0U; i < LFM3_MEL_BINS + 2U; ++i) {
        double m = mel_min + (mel_max - mel_min) * (double)i / (double)(LFM3_MEL_BINS + 1U);
        f_pts[i] = mel_to_hz_slaney(m);
    }

    const double bin_hz = (double)sample_rate / (double)LFM3_MEL_N_FFT; /* 40.0 Hz @ 16 kHz */
    uint32_t total_nnz = 0U;

    for (uint32_t m = 0U; m < LFM3_MEL_BINS; ++m) {
        double f_left = f_pts[m], f_center = f_pts[m + 1U], f_right = f_pts[m + 2U];
        uint32_t first_k = LFM3_MEL_FREQ_BINS;
        uint32_t last_k  = 0U;

        for (uint32_t k = 0U; k < LFM3_MEL_FREQ_BINS; ++k) {
            double freq  = (double)k * bin_hz;
            double lower = (freq - f_left) / (f_center - f_left);
            double upper = (f_right - freq) / (f_right - f_center);
            double w     = (lower < upper) ? lower : upper;
            if (w > 0.0) {
                if (first_k == LFM3_MEL_FREQ_BINS) first_k = k;
                last_k = k;
            }
        }

        if (first_k < LFM3_MEL_FREQ_BINS) {
            uint32_t span_len = last_k - first_k + 1U;
            ctx->mel_spans[m].start_bin     = (uint16_t)first_k;
            ctx->mel_spans[m].len           = (uint16_t)span_len;
            ctx->mel_spans[m].weight_offset = total_nnz;
            total_nnz += span_len;
        } else {
            ctx->mel_spans[m].start_bin     = 0U;
            ctx->mel_spans[m].len           = 0U;
            ctx->mel_spans[m].weight_offset = total_nnz;
        }
    }

    ctx->mel_nnz = total_nnz;
    ctx->mel_weights = (float *)lfm_arena_alloc(
        arena, (size_t)(total_nnz > 0U ? total_nnz : 1U) * sizeof(float), LFM_CACHE_LINE);
    if (!ctx->mel_weights) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    for (uint32_t m = 0U; m < LFM3_MEL_BINS; ++m) {
        const lfm_mel_span_t sp = ctx->mel_spans[m];
        double f_left = f_pts[m], f_center = f_pts[m + 1U], f_right = f_pts[m + 2U];
        double enorm  = 2.0 / (f_right - f_left);

        for (uint32_t j = 0U; j < (uint32_t)sp.len; ++j) {
            uint32_t k     = (uint32_t)sp.start_bin + j;
            double   freq  = (double)k * bin_hz;
            double   lower = (freq - f_left) / (f_center - f_left);
            double   upper = (f_right - freq) / (f_right - f_center);
            double   w     = (lower < upper) ? lower : upper;
            ctx->mel_weights[sp.weight_offset + j] = (w > 0.0) ? (float)(w * enorm) : 0.0f;
        }
    }

    ctx->log_floor        = log_floor;
    ctx->norm_offset      = norm_offset;
    ctx->inv_norm_divisor = 1.0f / norm_divisor;
    lfm_mel_reset(ctx);
    return LFM_AUDIO_OK;
}

void lfm_mel_reset(lfm_mel_ctx_t *ctx) {
    if (!ctx) return;
    ctx->pcm_filled     = 0U;
    ctx->total_samples  = 0ULL;
    ctx->frames_emitted = 0ULL;
    if (ctx->pcm_ring)    memset(ctx->pcm_ring,    0, LFM3_MEL_WIN_LEN * sizeof(float));
    if (ctx->fft_scratch) memset(ctx->fft_scratch, 0, LFM3_MEL_N_FFT   * sizeof(float));
}

/* --------------------------------------------------------------------------
 * 2. Exact 400-Point Mixed-Radix RFFT (Even/Odd Pack + 8x25 Complex FFT)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_rfft_400(const lfm_mel_ctx_t *ctx, const float *in_time,
                          float *out_re, float *out_im) {
    if (!ctx || !ctx->fft_twiddles || !in_time || !out_re || !out_im) {
        return LFM_AUDIO_ERR_INVAL;
    }

    LFM_ALIGN64 float a_re[8][32];
    LFM_ALIGN64 float a_im[8][32];
    LFM_ALIGN64 float b_re[25][8];
    LFM_ALIGN64 float b_im[25][8];
    LFM_ALIGN64 float mid_re[25][8];
    LFM_ALIGN64 float mid_im[25][8];
    LFM_ALIGN64 float z_mat_re[25][8];
    LFM_ALIGN64 float z_mat_im[25][8];

    /* 1. Even/odd pack real[400] -> complex[8][25] (zero-pad cols 25..31) */
    for (uint32_t m1 = 0U; m1 < 8U; ++m1) {
        uint32_t base = m1 * 50U; /* 2 * 25 * m1 */
        for (uint32_t m2 = 0U; m2 < 25U; ++m2) {
            a_re[m1][m2] = in_time[base + (m2 << 1)];
            a_im[m1][m2] = in_time[base + (m2 << 1) + 1U];
        }
        memset(&a_re[m1][25], 0, 7U * sizeof(float));
        memset(&a_im[m1][25], 0, 7U * sizeof(float));
    }

    /* 2. Vertical SIMD 8-point complex DFT across all 25 columns */
    const float SQRT1_2 = 0.70710678118654752440f;

#if defined(__AVX2__)
    const __m256 vc = _mm256_set1_ps(SQRT1_2);
    for (uint32_t m2 = 0U; m2 < 32U; m2 += 8U) {
        __m256 x0r = _mm256_load_ps(&a_re[0][m2]), x0i = _mm256_load_ps(&a_im[0][m2]);
        __m256 x1r = _mm256_load_ps(&a_re[1][m2]), x1i = _mm256_load_ps(&a_im[1][m2]);
        __m256 x2r = _mm256_load_ps(&a_re[2][m2]), x2i = _mm256_load_ps(&a_im[2][m2]);
        __m256 x3r = _mm256_load_ps(&a_re[3][m2]), x3i = _mm256_load_ps(&a_im[3][m2]);
        __m256 x4r = _mm256_load_ps(&a_re[4][m2]), x4i = _mm256_load_ps(&a_im[4][m2]);
        __m256 x5r = _mm256_load_ps(&a_re[5][m2]), x5i = _mm256_load_ps(&a_im[5][m2]);
        __m256 x6r = _mm256_load_ps(&a_re[6][m2]), x6i = _mm256_load_ps(&a_im[6][m2]);
        __m256 x7r = _mm256_load_ps(&a_re[7][m2]), x7i = _mm256_load_ps(&a_im[7][m2]);

        __m256 t0r = _mm256_add_ps(x0r, x4r), t0i = _mm256_add_ps(x0i, x4i);
        __m256 t1r = _mm256_sub_ps(x0r, x4r), t1i = _mm256_sub_ps(x0i, x4i);
        __m256 t2r = _mm256_add_ps(x2r, x6r), t2i = _mm256_add_ps(x2i, x6i);
        __m256 t3r = _mm256_sub_ps(x2r, x6r), t3i = _mm256_sub_ps(x2i, x6i);
        __m256 t4r = _mm256_add_ps(x1r, x5r), t4i = _mm256_add_ps(x1i, x5i);
        __m256 t5r = _mm256_sub_ps(x1r, x5r), t5i = _mm256_sub_ps(x1i, x5i);
        __m256 t6r = _mm256_add_ps(x3r, x7r), t6i = _mm256_add_ps(x3i, x7i);
        __m256 t7r = _mm256_sub_ps(x3r, x7r), t7i = _mm256_sub_ps(x3i, x7i);

        __m256 e0r = _mm256_add_ps(t0r, t2r), e0i = _mm256_add_ps(t0i, t2i);
        __m256 e2r = _mm256_sub_ps(t0r, t2r), e2i = _mm256_sub_ps(t0i, t2i);
        __m256 e1r = _mm256_add_ps(t1r, t3i), e1i = _mm256_sub_ps(t1i, t3r);
        __m256 e3r = _mm256_sub_ps(t1r, t3i), e3i = _mm256_add_ps(t1i, t3r);

        __m256 o0r = _mm256_add_ps(t4r, t6r), o0i = _mm256_add_ps(t4i, t6i);
        __m256 o2r = _mm256_sub_ps(t4r, t6r), o2i = _mm256_sub_ps(t4i, t6i);
        __m256 o1r = _mm256_add_ps(t5r, t7i), o1i = _mm256_sub_ps(t5i, t7r);
        __m256 o3r = _mm256_sub_ps(t5r, t7i), o3i = _mm256_add_ps(t5i, t7r);

        __m256 w1r = _mm256_mul_ps(vc, _mm256_add_ps(o1r, o1i));
        __m256 w1i = _mm256_mul_ps(vc, _mm256_sub_ps(o1i, o1r));
        __m256 w3r = _mm256_mul_ps(vc, _mm256_sub_ps(o3i, o3r));
        __m256 w3i = _mm256_mul_ps(vc, _mm256_add_ps(o3r, o3i));

        _mm256_store_ps(&a_re[0][m2], _mm256_add_ps(e0r, o0r));
        _mm256_store_ps(&a_im[0][m2], _mm256_add_ps(e0i, o0i));
        _mm256_store_ps(&a_re[4][m2], _mm256_sub_ps(e0r, o0r));
        _mm256_store_ps(&a_im[4][m2], _mm256_sub_ps(e0i, o0i));

        _mm256_store_ps(&a_re[1][m2], _mm256_add_ps(e1r, w1r));
        _mm256_store_ps(&a_im[1][m2], _mm256_add_ps(e1i, w1i));
        _mm256_store_ps(&a_re[5][m2], _mm256_sub_ps(e1r, w1r));
        _mm256_store_ps(&a_im[5][m2], _mm256_sub_ps(e1i, w1i));

        _mm256_store_ps(&a_re[2][m2], _mm256_add_ps(e2r, o2i));
        _mm256_store_ps(&a_im[2][m2], _mm256_sub_ps(e2i, o2r));
        _mm256_store_ps(&a_re[6][m2], _mm256_sub_ps(e2r, o2i));
        _mm256_store_ps(&a_im[6][m2], _mm256_add_ps(e2i, o2r));

        _mm256_store_ps(&a_re[3][m2], _mm256_add_ps(e3r, w3r));
        _mm256_store_ps(&a_im[3][m2], _mm256_sub_ps(e3i, w3i));
        _mm256_store_ps(&a_re[7][m2], _mm256_sub_ps(e3r, w3r));
        _mm256_store_ps(&a_im[7][m2], _mm256_add_ps(e3i, w3i));
    }
#elif defined(__aarch64__)
    const float32x4_t vc = vdupq_n_f32(SQRT1_2);
    for (uint32_t m2 = 0U; m2 < 28U; m2 += 4U) {
        float32x4_t x0r = vld1q_f32(&a_re[0][m2]), x0i = vld1q_f32(&a_im[0][m2]);
        float32x4_t x1r = vld1q_f32(&a_re[1][m2]), x1i = vld1q_f32(&a_im[1][m2]);
        float32x4_t x2r = vld1q_f32(&a_re[2][m2]), x2i = vld1q_f32(&a_im[2][m2]);
        float32x4_t x3r = vld1q_f32(&a_re[3][m2]), x3i = vld1q_f32(&a_im[3][m2]);
        float32x4_t x4r = vld1q_f32(&a_re[4][m2]), x4i = vld1q_f32(&a_im[4][m2]);
        float32x4_t x5r = vld1q_f32(&a_re[5][m2]), x5i = vld1q_f32(&a_im[5][m2]);
        float32x4_t x6r = vld1q_f32(&a_re[6][m2]), x6i = vld1q_f32(&a_im[6][m2]);
        float32x4_t x7r = vld1q_f32(&a_re[7][m2]), x7i = vld1q_f32(&a_im[7][m2]);

        float32x4_t t0r = vaddq_f32(x0r, x4r), t0i = vaddq_f32(x0i, x4i);
        float32x4_t t1r = vsubq_f32(x0r, x4r), t1i = vsubq_f32(x0i, x4i);
        float32x4_t t2r = vaddq_f32(x2r, x6r), t2i = vaddq_f32(x2i, x6i);
        float32x4_t t3r = vsubq_f32(x2r, x6r), t3i = vsubq_f32(x2i, x6i);
        float32x4_t t4r = vaddq_f32(x1r, x5r), t4i = vaddq_f32(x1i, x5i);
        float32x4_t t5r = vsubq_f32(x1r, x5r), t5i = vsubq_f32(x1i, x5i);
        float32x4_t t6r = vaddq_f32(x3r, x7r), t6i = vaddq_f32(x3i, x7i);
        float32x4_t t7r = vsubq_f32(x3r, x7r), t7i = vsubq_f32(x3i, x7i);

        float32x4_t e0r = vaddq_f32(t0r, t2r), e0i = vaddq_f32(t0i, t2i);
        float32x4_t e2r = vsubq_f32(t0r, t2r), e2i = vsubq_f32(t0i, t2i);
        float32x4_t e1r = vaddq_f32(t1r, t3i), e1i = vsubq_f32(t1i, t3r);
        float32x4_t e3r = vsubq_f32(t1r, t3i), e3i = vaddq_f32(t1i, t3r);

        float32x4_t o0r = vaddq_f32(t4r, t6r), o0i = vaddq_f32(t4i, t6i);
        float32x4_t o2r = vsubq_f32(t4r, t6r), o2i = vsubq_f32(t4i, t6i);
        float32x4_t o1r = vaddq_f32(t5r, t7i), o1i = vsubq_f32(t5i, t7r);
        float32x4_t o3r = vsubq_f32(t5r, t7i), o3i = vaddq_f32(t5i, t7r);

        float32x4_t w1r = vmulq_f32(vc, vaddq_f32(o1r, o1i));
        float32x4_t w1i = vmulq_f32(vc, vsubq_f32(o1i, o1r));
        float32x4_t w3r = vmulq_f32(vc, vsubq_f32(o3i, o3r));
        float32x4_t w3i = vmulq_f32(vc, vaddq_f32(o3r, o3i));

        vst1q_f32(&a_re[0][m2], vaddq_f32(e0r, o0r));
        vst1q_f32(&a_im[0][m2], vaddq_f32(e0i, o0i));
        vst1q_f32(&a_re[4][m2], vsubq_f32(e0r, o0r));
        vst1q_f32(&a_im[4][m2], vsubq_f32(e0i, o0i));

        vst1q_f32(&a_re[1][m2], vaddq_f32(e1r, w1r));
        vst1q_f32(&a_im[1][m2], vaddq_f32(e1i, w1i));
        vst1q_f32(&a_re[5][m2], vsubq_f32(e1r, w1r));
        vst1q_f32(&a_im[5][m2], vsubq_f32(e1i, w1i));

        vst1q_f32(&a_re[2][m2], vaddq_f32(e2r, o2i));
        vst1q_f32(&a_im[2][m2], vsubq_f32(e2i, o2r));
        vst1q_f32(&a_re[6][m2], vsubq_f32(e2r, o2i));
        vst1q_f32(&a_im[6][m2], vaddq_f32(e2i, o2r));

        vst1q_f32(&a_re[3][m2], vaddq_f32(e3r, w3r));
        vst1q_f32(&a_im[3][m2], vsubq_f32(e3i, w3i));
        vst1q_f32(&a_re[7][m2], vsubq_f32(e3r, w3r));
        vst1q_f32(&a_im[7][m2], vaddq_f32(e3i, w3i));
    }
#else
    for (uint32_t m2 = 0U; m2 < 25U; ++m2) {
        float x0r = a_re[0][m2], x0i = a_im[0][m2];
        float x1r = a_re[1][m2], x1i = a_im[1][m2];
        float x2r = a_re[2][m2], x2i = a_im[2][m2];
        float x3r = a_re[3][m2], x3i = a_im[3][m2];
        float x4r = a_re[4][m2], x4i = a_im[4][m2];
        float x5r = a_re[5][m2], x5i = a_im[5][m2];
        float x6r = a_re[6][m2], x6i = a_im[6][m2];
        float x7r = a_re[7][m2], x7i = a_im[7][m2];

        float t0r = x0r + x4r, t0i = x0i + x4i;
        float t1r = x0r - x4r, t1i = x0i - x4i;
        float t2r = x2r + x6r, t2i = x2i + x6i;
        float t3r = x2r - x6r, t3i = x2i - x6i;
        float t4r = x1r + x5r, t4i = x1i + x5i;
        float t5r = x1r - x5r, t5i = x1i - x5i;
        float t6r = x3r + x7r, t6i = x3i + x7i;
        float t7r = x3r - x7r, t7i = x3i - x7i;

        float e0r = t0r + t2r, e0i = t0i + t2i;
        float e2r = t0r - t2r, e2i = t0i - t2i;
        float e1r = t1r + t3i, e1i = t1i - t3r;
        float e3r = t1r - t3i, e3i = t1i + t3r;

        float o0r = t4r + t6r, o0i = t4i + t6i;
        float o2r = t4r - t6r, o2i = t4i - t6i;
        float o1r = t5r + t7i, o1i = t5i - t7r;
        float o3r = t5r - t7i, o3i = t5i + t7r;

        float w1r = SQRT1_2 * (o1r + o1i), w1i = SQRT1_2 * (o1i - o1r);
        float w3r = SQRT1_2 * (o3i - o3r), w3i = SQRT1_2 * (o3r + o3i);

        a_re[0][m2] = e0r + o0r;  a_im[0][m2] = e0i + o0i;
        a_re[4][m2] = e0r - o0r;  a_im[4][m2] = e0i - o0i;
        a_re[1][m2] = e1r + w1r;  a_im[1][m2] = e1i + w1i;
        a_re[5][m2] = e1r - w1r;  a_im[5][m2] = e1i - w1i;
        a_re[2][m2] = e2r + o2i;  a_im[2][m2] = e2i - o2r;
        a_re[6][m2] = e2r - o2i;  a_im[6][m2] = e2i + o2r;
        a_re[3][m2] = e3r + w3r;  a_im[3][m2] = e3i - w3i;
        a_re[7][m2] = e3r - w3r;  a_im[7][m2] = e3i + w3i;
    }
#endif

    /* 3. Transpose [8][25] -> [25][8] and multiply by W_200^{m2 * k1} */
    const float *tw200_re = ctx->fft_twiddles + LFM_TW200_RE_OFF;
    const float *tw200_im = ctx->fft_twiddles + LFM_TW200_IM_OFF;

    for (uint32_t m2 = 0U; m2 < 25U; ++m2) {
        for (uint32_t k1 = 0U; k1 < 8U; ++k1) {
            b_re[m2][k1] = a_re[k1][m2];
            b_im[m2][k1] = a_im[k1][m2];
        }
        if (m2 > 0U) {
            const float *wr_p = tw200_re + m2 * 8U;
            const float *wi_p = tw200_im + m2 * 8U;
#if defined(__AVX2__)
            __m256 vr = _mm256_load_ps(b_re[m2]);
            __m256 vi = _mm256_load_ps(b_im[m2]);
            __m256 wr = _mm256_load_ps(wr_p);
            __m256 wi = _mm256_load_ps(wi_p);
            _mm256_store_ps(b_re[m2], LFM_DSP_FNMADD_PS(vi, wi, _mm256_mul_ps(vr, wr)));
            _mm256_store_ps(b_im[m2], LFM_DSP_FMADD_PS(vr, wi, _mm256_mul_ps(vi, wr)));
#elif defined(__aarch64__)
            for (uint32_t off = 0U; off < 8U; off += 4U) {
                float32x4_t vr = vld1q_f32(b_re[m2] + off);
                float32x4_t vi = vld1q_f32(b_im[m2] + off);
                float32x4_t wr = vld1q_f32(wr_p + off);
                float32x4_t wi = vld1q_f32(wi_p + off);
                vst1q_f32(b_re[m2] + off, vfmsq_f32(vmulq_f32(vr, wr), vi, wi));
                vst1q_f32(b_im[m2] + off, vfmaq_f32(vmulq_f32(vi, wr), vr, wi));
            }
#else
            for (uint32_t k1 = 0U; k1 < 8U; ++k1) {
                float vr = b_re[m2][k1], vi = b_im[m2][k1];
                float wr = wr_p[k1],     wi = wi_p[k1];
                b_re[m2][k1] = vr * wr - vi * wi;
                b_im[m2][k1] = vr * wi + vi * wr;
            }
#endif
        }
    }

    /* 4. 25-point (5x5) FFT across m2, 8-wide SIMD across k1 -> linear Z[0..199] */
    const float *tw25_re = ctx->fft_twiddles + LFM_TW25_RE_OFF;
    const float *tw25_im = ctx->fft_twiddles + LFM_TW25_IM_OFF;

    /* Pass 4a: 5-pt DFT over a=0..4 for each b=0..4, then multiply by W_25^{b*p} */
    for (uint32_t b = 0U; b < 5U; ++b) {
        dft5_vec8(b_re[b],        b_im[b],
                  b_re[b + 5U],   b_im[b + 5U],
                  b_re[b + 10U],  b_im[b + 10U],
                  b_re[b + 15U],  b_im[b + 15U],
                  b_re[b + 20U],  b_im[b + 20U],
                  mid_re[b],      mid_im[b],
                  mid_re[5U + b], mid_im[5U + b],
                  mid_re[10U + b],mid_im[10U + b],
                  mid_re[15U + b],mid_im[15U + b],
                  mid_re[20U + b],mid_im[20U + b]);

        if (b > 0U) {
            for (uint32_t p = 1U; p < 5U; ++p) {
                cmul_scalar_vec8(mid_re[p * 5U + b], mid_im[p * 5U + b],
                                 tw25_re[b * 5U + p], tw25_im[b * 5U + p]);
            }
        }
    }

    /* Pass 4b: 5-pt DFT over b=0..4 for each p=0..4 -> z_mat[p + 5*q][k1] == Z[k] */
    for (uint32_t p = 0U; p < 5U; ++p) {
        uint32_t row = p * 5U;
        dft5_vec8(mid_re[row],      mid_im[row],
                  mid_re[row + 1U], mid_im[row + 1U],
                  mid_re[row + 2U], mid_im[row + 2U],
                  mid_re[row + 3U], mid_im[row + 3U],
                  mid_re[row + 4U], mid_im[row + 4U],
                  z_mat_re[p],       z_mat_im[p],
                  z_mat_re[p + 5U],  z_mat_im[p + 5U],
                  z_mat_re[p + 10U], z_mat_im[p + 10U],
                  z_mat_re[p + 15U], z_mat_im[p + 15U],
                  z_mat_re[p + 20U], z_mat_im[p + 20U]);
    }

    /* 5. Unpack 200-pt complex spectrum -> 201 bins of 400-pt real spectrum */
    const float *z_re  = &z_mat_re[0][0];
    const float *z_im  = &z_mat_im[0][0];
    const float *up_re = ctx->fft_twiddles + LFM_TW400_RE_OFF;
    const float *up_im = ctx->fft_twiddles + LFM_TW400_IM_OFF;

    out_re[0]   = z_re[0] + z_im[0];
    out_im[0]   = 0.0f;
    out_re[200] = z_re[0] - z_im[0];
    out_im[200] = 0.0f;
    out_re[100] = z_re[100];
    out_im[100] = -z_im[100];

    uint32_t k = 1U;

#if defined(__AVX2__)
    const __m256 v_half = _mm256_set1_ps(0.5f);
    for (; k + 8U <= 100U; k += 8U) {
        uint32_t m_base = 200U - k - 7U;
        __m256 zkr = _mm256_loadu_ps(z_re + k);
        __m256 zki = _mm256_loadu_ps(z_im + k);
        __m256 zmr = avx2_reverse_ps(_mm256_loadu_ps(z_re + m_base));
        __m256 zmi = avx2_reverse_ps(_mm256_loadu_ps(z_im + m_base));

        __m256 er  = _mm256_mul_ps(v_half, _mm256_add_ps(zkr, zmr));
        __m256 ei  = _mm256_mul_ps(v_half, _mm256_sub_ps(zki, zmi));
        __m256 or_ = _mm256_mul_ps(v_half, _mm256_add_ps(zki, zmi));
        __m256 oi  = _mm256_mul_ps(v_half, _mm256_sub_ps(zmr, zkr));

        __m256 wr = _mm256_loadu_ps(up_re + k);
        __m256 wi = _mm256_loadu_ps(up_im + k);
        __m256 tr = LFM_DSP_FNMADD_PS(oi, wi, _mm256_mul_ps(or_, wr));
        __m256 ti = LFM_DSP_FMADD_PS(or_, wi, _mm256_mul_ps(oi, wr));

        _mm256_storeu_ps(out_re + k, _mm256_add_ps(er, tr));
        _mm256_storeu_ps(out_im + k, _mm256_add_ps(ei, ti));
        _mm256_storeu_ps(out_re + m_base, avx2_reverse_ps(_mm256_sub_ps(er, tr)));
        _mm256_storeu_ps(out_im + m_base, avx2_reverse_ps(_mm256_sub_ps(ti, ei)));
    }
#elif defined(__aarch64__)
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    for (; k + 4U <= 100U; k += 4U) {
        uint32_t m_base = 200U - k - 3U;
        float32x4_t zkr = vld1q_f32(z_re + k);
        float32x4_t zki = vld1q_f32(z_im + k);
        float32x4_t zmr = neon_reverse_f32(vld1q_f32(z_re + m_base));
        float32x4_t zmi = neon_reverse_f32(vld1q_f32(z_im + m_base));

        float32x4_t er  = vmulq_f32(v_half, vaddq_f32(zkr, zmr));
        float32x4_t ei  = vmulq_f32(v_half, vsubq_f32(zki, zmi));
        float32x4_t or_ = vmulq_f32(v_half, vaddq_f32(zki, zmi));
        float32x4_t oi  = vmulq_f32(v_half, vsubq_f32(zmr, zkr));

        float32x4_t wr = vld1q_f32(up_re + k);
        float32x4_t wi = vld1q_f32(up_im + k);
        float32x4_t tr = vfmsq_f32(vmulq_f32(or_, wr), oi, wi);
        float32x4_t ti = vfmaq_f32(vmulq_f32(oi, wr), or_, wi);

        vst1q_f32(out_re + k, vaddq_f32(er, tr));
        vst1q_f32(out_im + k, vaddq_f32(ei, ti));
        vst1q_f32(out_re + m_base, neon_reverse_f32(vsubq_f32(er, tr)));
        vst1q_f32(out_im + m_base, neon_reverse_f32(vsubq_f32(ti, ei)));
    }
#endif

    for (; k < 100U; ++k) {
        uint32_t mk = 200U - k;
        float zkr = z_re[k],  zki = z_im[k];
        float zmr = z_re[mk], zmi = z_im[mk];

        float er  = 0.5f * (zkr + zmr);
        float ei  = 0.5f * (zki - zmi);
        float or_ = 0.5f * (zki + zmi);
        float oi  = 0.5f * (zmr - zkr);

        float wr = up_re[k], wi = up_im[k];
        float tr = or_ * wr - oi * wi;
        float ti = or_ * wi + oi * wr;

        out_re[k]  = er + tr;
        out_im[k]  = ei + ti;
        out_re[mk] = er - tr;
        out_im[mk] = ti - ei;
    }

    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 3. Sparse CSR Slaney Projection + log10 Clamp (-12.0) + Affine (x+4)/4
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_mel_project_sparse(const lfm_mel_ctx_t *ctx, const float *power_201,
                                    float *out_mel_128) {
    if (!ctx || !ctx->mel_spans || !ctx->mel_weights || !power_201 || !out_mel_128) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const float floor_val = ctx->log_floor;
    const float offset    = ctx->norm_offset;
    const float inv_div   = ctx->inv_norm_divisor;

    for (uint32_t m = 0U; m < LFM3_MEL_BINS; ++m) {
        const lfm_mel_span_t sp = ctx->mel_spans[m];
        float energy = sparse_dot_f32(power_201 + sp.start_bin,
                                      ctx->mel_weights + sp.weight_offset,
                                      (uint32_t)sp.len);
        float lv = (energy > 0.0f) ? log10f(energy) : floor_val;
        if (lv < floor_val) {
            lv = floor_val;
        }
        out_mel_128[m] = (lv + offset) * inv_div;
    }

    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 4. Strictly Causal Streaming PCM Framing + End-of-Clip Right-Pad Flush
 * -------------------------------------------------------------------------- */

static lfm_status_t mel_emit_current_ring(lfm_mel_ctx_t *ctx, float *dst_128) {
    LFM_ALIGN64 float spec_re[208];
    LFM_ALIGN64 float spec_im[208];

    apply_hann_400(ctx->pcm_ring, ctx->hann_win, ctx->fft_scratch);
    lfm_status_t st = lfm_rfft_400(ctx, ctx->fft_scratch, spec_re, spec_im);
    if (st != LFM_AUDIO_OK) return st;

    compute_power_201(spec_re, spec_im, ctx->power_bins);
    return lfm_mel_project_sparse(ctx, ctx->power_bins, dst_128);
}

lfm_status_t lfm_mel_push_pcm(lfm_mel_ctx_t *ctx, const float *pcm, uint32_t n_samples,
                              float *out_frames, uint32_t max_frames, uint32_t *out_n_frames) {
    if (!ctx || !ctx->hann_win || !ctx->pcm_ring || !ctx->fft_scratch ||
        !ctx->power_bins || !out_n_frames) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if ((n_samples > 0U && !pcm) || (max_frames > 0U && !out_frames)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    *out_n_frames = 0U;
    if (n_samples == 0U) {
        return LFM_AUDIO_OK;
    }

    uint32_t pos     = 0U;
    uint32_t emitted = 0U;

    while (pos < n_samples) {
        if (ctx->pcm_filled < LFM3_MEL_WIN_LEN) {
            uint32_t need = LFM3_MEL_WIN_LEN - ctx->pcm_filled;
            uint32_t rem  = n_samples - pos;
            uint32_t take = (rem < need) ? rem : need;

            memcpy(ctx->pcm_ring + ctx->pcm_filled, pcm + pos, (size_t)take * sizeof(float));
            ctx->pcm_filled    += take;
            ctx->total_samples += (uint64_t)take;
            pos                += take;
        }

        if (ctx->pcm_filled == LFM3_MEL_WIN_LEN) {
            if (emitted >= max_frames) {
                *out_n_frames = emitted;
                return LFM_AUDIO_ERR_FULL;
            }

            lfm_status_t st = mel_emit_current_ring(
                ctx, out_frames + (size_t)emitted * LFM3_MEL_BINS);
            if (st != LFM_AUDIO_OK) {
                *out_n_frames = emitted;
                return st;
            }

            emitted++;
            ctx->frames_emitted++;

            const uint32_t keep = LFM3_MEL_WIN_LEN - LFM3_MEL_HOP_LEN; /* 240 */
            memmove(ctx->pcm_ring, ctx->pcm_ring + LFM3_MEL_HOP_LEN, (size_t)keep * sizeof(float));
            ctx->pcm_filled = keep;
        }
    }

    *out_n_frames = emitted;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_mel_flush(lfm_mel_ctx_t *ctx, float *out_frame_128,
                           uint32_t max_frames, uint32_t *out_n_frames) {
    if (!ctx || !ctx->hann_win || !ctx->pcm_ring || !out_n_frames) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (max_frames > 0U && !out_frame_128) {
        return LFM_AUDIO_ERR_INVAL;
    }

    *out_n_frames = 0U;

    const uint32_t keep = LFM3_MEL_WIN_LEN - LFM3_MEL_HOP_LEN; /* 240 */
    bool need_final_frame = false;
    if (ctx->total_samples > 0ULL) {
        if (ctx->frames_emitted == 0ULL) {
            /* Short clip (< 400 samples): pad to 400 and emit 1 frame */
            need_final_frame = true;
        } else if (ctx->pcm_filled > keep) {
            /* Trailing 1..159 samples past the last hop boundary */
            need_final_frame = true;
        }
    }

    if (!need_final_frame) {
        lfm_mel_reset(ctx);
        return LFM_AUDIO_OK;
    }

    if (max_frames < 1U) {
        return LFM_AUDIO_ERR_FULL;
    }

    if (ctx->pcm_filled < LFM3_MEL_WIN_LEN) {
        memset(ctx->pcm_ring + ctx->pcm_filled, 0,
               (size_t)(LFM3_MEL_WIN_LEN - ctx->pcm_filled) * sizeof(float));
    }

    lfm_status_t st = mel_emit_current_ring(ctx, out_frame_128);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    *out_n_frames = 1U;
    lfm_mel_reset(ctx);
    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 5. Zero-Malloc Blackman-Harris Windowed-Sinc Resampler
 * -------------------------------------------------------------------------- */

uint32_t lfm_resample_sinc_out_len(uint32_t src_len, uint32_t src_sr, uint32_t dst_sr) {
    if (src_len == 0U || src_sr == 0U || dst_sr == 0U) return 0U;
    if (src_sr == dst_sr) return src_len;
    double est = ((double)src_len * (double)dst_sr) / (double)src_sr;
    long long rounded = llround(est);
    if (rounded < 1LL) return 1U;
    if (rounded > (long long)UINT32_MAX) return UINT32_MAX;
    return (uint32_t)rounded;
}

lfm_status_t lfm_resample_sinc_f32(const float *src, uint32_t src_len, uint32_t src_sr,
                                   float *dst, uint32_t dst_cap, uint32_t dst_sr,
                                   uint32_t *out_len) {
    if (!src || !dst || src_sr == 0U || dst_sr == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (src_len == 0U) {
        if (out_len) *out_len = 0U;
        return LFM_AUDIO_OK;
    }

    uint32_t dst_len = lfm_resample_sinc_out_len(src_len, src_sr, dst_sr);
    if (dst_cap < dst_len) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    if (src_sr == dst_sr) {
        memcpy(dst, src, (size_t)src_len * sizeof(float));
        if (out_len) *out_len = src_len;
        return LFM_AUDIO_OK;
    }

    static const double k_pi  = 3.14159265358979323846;
    static const double k_2pi = 6.28318530717958647692;

    const double ratio  = (double)src_sr / (double)dst_sr;
    const double fc     = ((dst_sr < src_sr) ? ((double)dst_sr / (double)src_sr) : 1.0)
                        * LFM_SINC_CUTOFF_K;
    int64_t      half_w = (int64_t)ceil((double)LFM_SINC_LOBES / fc);
    if (half_w < (int64_t)LFM_SINC_LOBES) half_w = (int64_t)LFM_SINC_LOBES;
    if (half_w > LFM_SINC_MAX_HALFW)      half_w = LFM_SINC_MAX_HALFW;

    const double radius    = (double)half_w;
    const double inv_rad   = 1.0 / radius;
    const double pi_fc     = k_pi * fc;
    const int64_t n_src    = (int64_t)src_len;

    for (uint32_t i = 0U; i < dst_len; ++i) {
        const double  pos = (double)i * ratio;
        const int64_t c   = (int64_t)floor(pos);
        const int64_t k0  = c - half_w;
        const int64_t k1  = c + half_w;

        double acc   = 0.0;
        double w_sum = 0.0;

        for (int64_t k = k0; k <= k1; ++k) {
            const double dx = pos - (double)k;
            if (dx <= -radius || dx >= radius) continue;

            /* 4-term Blackman-Harris window (-92 dB sidelobes, zero external deps) */
            const double u   = 0.5 * (1.0 + dx * inv_rad);
            const double a   = k_2pi * u;
            const double win = 0.35875
                             - 0.48829 * cos(a)
                             + 0.14128 * cos(2.0 * a)
                             - 0.01168 * cos(3.0 * a);

            const double arg  = pi_fc * dx;
            const double sinc = (fabs(arg) < 1e-12) ? 1.0 : (sin(arg) / arg);
            const double tap  = sinc * win;

            w_sum += tap;
            if (k >= 0 && k < n_src) {
                acc += (double)src[k] * tap;
            }
        }

        dst[i] = (fabs(w_sum) > 1e-12) ? (float)(acc / w_sum) : 0.0f;
    }

    if (out_len) *out_len = dst_len;
    return LFM_AUDIO_OK;
}
