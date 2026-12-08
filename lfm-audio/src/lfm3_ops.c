#include "lfm3_ops.h"

#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#if defined(__FMA__)
#define LFM_MM256_FMADD_PS(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define LFM_MM256_FMADD_PS(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#endif
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#define LFM_PREWARM_CHUNK_BYTES (16U * 1024U * 1024U)

/* --------------------------------------------------------------------------
 * Internal Helpers & SIMD Micro-Kernels
 * -------------------------------------------------------------------------- */

static uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1U) return 1U;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1U;
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t read_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float simd_dot_f32(const float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    float sum = 0.0f;

#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8U <= n; i += 8U) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = LFM_MM256_FMADD_PS(va, vb, acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    sum = _mm_cvtss_f32(s1);
#elif defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4U <= n; i += 4U) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        acc = vfmaq_f32(acc, va, vb);
    }
    sum = vaddvq_f32(acc);
#endif

    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline void simd_scale_f32(float *dst, float s, uint32_t n) {
    uint32_t i = 0;

#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(s);
    for (; i + 8U <= n; i += 8U) {
        __m256 v = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, vs));
    }
#elif defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(s);
    for (; i + 4U <= n; i += 4U) {
        float32x4_t v = vld1q_f32(dst + i);
        vst1q_f32(dst + i, vmulq_f32(v, vs));
    }
#endif

    for (; i < n; ++i) {
        dst[i] *= s;
    }
}

/* dst[i] = dst[i] * alpha + src[i] */
static inline void simd_scale_add1_f32(float *dst, float alpha, const float *src, uint32_t n) {
    uint32_t i = 0;

#if defined(__AVX2__)
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8U <= n; i += 8U) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, LFM_MM256_FMADD_PS(vd, va, vs));
    }
#elif defined(__aarch64__)
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4U <= n; i += 4U) {
        float32x4_t vd = vld1q_f32(dst + i);
        float32x4_t vs = vld1q_f32(src + i);
        vst1q_f32(dst + i, vfmaq_f32(vs, vd, va));
    }
#endif

    for (; i < n; ++i) {
        dst[i] = dst[i] * alpha + src[i];
    }
}

/* dst[i] += src[i] * w */
static inline void simd_axpy_f32(float *dst, const float *src, float w, uint32_t n) {
    uint32_t i = 0;

#if defined(__AVX2__)
    __m256 vw = _mm256_set1_ps(w);
    for (; i + 8U <= n; i += 8U) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, LFM_MM256_FMADD_PS(vs, vw, vd));
    }
#elif defined(__aarch64__)
    float32x4_t vw = vdupq_n_f32(w);
    for (; i + 4U <= n; i += 4U) {
        float32x4_t vd = vld1q_f32(dst + i);
        float32x4_t vs = vld1q_f32(src + i);
        vst1q_f32(dst + i, vfmaq_f32(vd, vs, vw));
    }
#endif

    for (; i < n; ++i) {
        dst[i] += src[i] * w;
    }
}

/* --------------------------------------------------------------------------
 * 1. Variable-Width Causal Gated ShortConv Ring (k=3, k=7, generic k<=16)
 *    Weight layout: tap-major [k_size][d_model] where tap 0 is lag 0 (newest).
 * -------------------------------------------------------------------------- */

lfm_status_t lfm3_shortconv_init(lfm3_shortconv_state_t *st, lfm_arena_t *arena,
                                 uint32_t d_model, uint32_t k_size) {
    if (!st || !arena || d_model == 0U || k_size == 0U || k_size > 16U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    memset(st, 0, sizeof(*st));

    uint32_t cap = next_pow2_u32(k_size);
    size_t bytes = (size_t)cap * (size_t)d_model * sizeof(float);
    float *buf = (float *)lfm_arena_alloc(arena, bytes, LFM_CACHE_LINE);
    if (!buf) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    memset(buf, 0, bytes);
    st->ring     = buf;
    st->d_model  = d_model;
    st->k_size   = k_size;
    st->slot_cap = cap;
    st->head     = 0U;
    return LFM_AUDIO_OK;
}

void lfm3_shortconv_reset(lfm3_shortconv_state_t *st) {
    if (!st || !st->ring) return;
    size_t bytes = (size_t)st->slot_cap * (size_t)st->d_model * sizeof(float);
    memset(st->ring, 0, bytes);
    st->head = 0U;
}

lfm_status_t lfm3_shortconv_step(lfm3_shortconv_state_t *st, const float *b_in,
                                 const float *c_in, const float *x_in,
                                 const float *weight, float *out) {
    if (!st || !st->ring || !b_in || !c_in || !x_in || !weight || !out) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const uint32_t d_model = st->d_model;
    const uint32_t k_size  = st->k_size;
    const uint32_t mask    = st->slot_cap - 1U;
    const uint32_t cur_idx = st->head & mask;

    /* Hoist tap row pointers (r[0] = current slot, r[t] = lag t) */
    float       *r0 = st->ring + (size_t)cur_idx * (size_t)d_model;
    const float *hist[16];
    const float *wtap[16];
    hist[0] = r0;
    wtap[0] = weight;
    for (uint32_t t = 1U; t < k_size; ++t) {
        uint32_t slot = (cur_idx - t) & mask;
        hist[t] = st->ring + (size_t)slot * (size_t)d_model;
        wtap[t] = weight + (size_t)t * (size_t)d_model;
    }

    uint32_t d = 0U;

#if defined(__AVX2__)
    for (; d + 8U <= d_model; d += 8U) {
        __m256 vb  = _mm256_loadu_ps(b_in + d);
        __m256 vx  = _mm256_loadu_ps(x_in + d);
        __m256 vbx = _mm256_mul_ps(vb, vx);
        _mm256_storeu_ps(r0 + d, vbx);

        __m256 acc = _mm256_mul_ps(vbx, _mm256_loadu_ps(wtap[0] + d));
        for (uint32_t t = 1U; t < k_size; ++t) {
            __m256 vh = _mm256_loadu_ps(hist[t] + d);
            __m256 vw = _mm256_loadu_ps(wtap[t] + d);
            acc = LFM_MM256_FMADD_PS(vh, vw, acc);
        }

        __m256 vc = _mm256_loadu_ps(c_in + d);
        _mm256_storeu_ps(out + d, _mm256_mul_ps(acc, vc));
    }
#elif defined(__aarch64__)
    for (; d + 4U <= d_model; d += 4U) {
        float32x4_t vb  = vld1q_f32(b_in + d);
        float32x4_t vx  = vld1q_f32(x_in + d);
        float32x4_t vbx = vmulq_f32(vb, vx);
        vst1q_f32(r0 + d, vbx);

        float32x4_t acc = vmulq_f32(vbx, vld1q_f32(wtap[0] + d));
        for (uint32_t t = 1U; t < k_size; ++t) {
            float32x4_t vh = vld1q_f32(hist[t] + d);
            float32x4_t vw = vld1q_f32(wtap[t] + d);
            acc = vfmaq_f32(acc, vh, vw);
        }

        float32x4_t vc = vld1q_f32(c_in + d);
        vst1q_f32(out + d, vmulq_f32(acc, vc));
    }
#endif

    for (; d < d_model; ++d) {
        float bx = b_in[d] * x_in[d];
        r0[d] = bx;

        float acc = bx * wtap[0][d];
        for (uint32_t t = 1U; t < k_size; ++t) {
            acc += hist[t][d] * wtap[t][d];
        }
        out[d] = acc * c_in[d];
    }

    st->head = (cur_idx + 1U) & mask;
    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 2. Circular Sliding-Window Attention KV Cache (W=256 backbone, W=30 codec)
 *    Online FlashAttention softmax: zero scratchpad, zero malloc, O(1) stack.
 * -------------------------------------------------------------------------- */

lfm_status_t lfm3_swa_kv_init(lfm3_swa_kv_t *kv, lfm_arena_t *arena,
                              uint32_t window, uint32_t n_kv_heads, uint32_t head_dim) {
    if (!kv || !arena || window == 0U || n_kv_heads == 0U || head_dim == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    memset(kv, 0, sizeof(*kv));

    uint32_t cap = next_pow2_u32(window);
    size_t bytes = (size_t)cap * (size_t)n_kv_heads * (size_t)head_dim * sizeof(float);

    float *k_buf = (float *)lfm_arena_alloc(arena, bytes, LFM_CACHE_LINE);
    if (!k_buf) return LFM_AUDIO_ERR_NOMEM;

    float *v_buf = (float *)lfm_arena_alloc(arena, bytes, LFM_CACHE_LINE);
    if (!v_buf) return LFM_AUDIO_ERR_NOMEM;

    memset(k_buf, 0, bytes);
    memset(v_buf, 0, bytes);

    kv->k_buf      = k_buf;
    kv->v_buf      = v_buf;
    kv->window     = window;
    kv->cap        = cap;
    kv->n_kv_heads = n_kv_heads;
    kv->head_dim   = head_dim;
    kv->total_pos  = 0ULL;
    return LFM_AUDIO_OK;
}

void lfm3_swa_kv_reset(lfm3_swa_kv_t *kv) {
    if (!kv) return;
    kv->total_pos = 0ULL;
}

lfm_status_t lfm3_swa_step(lfm3_swa_kv_t *kv, const float *q, const float *k_new,
                           const float *v_new, uint32_t n_heads, float scale, float *out) {
    if (!kv || !kv->k_buf || !kv->v_buf || !q || !k_new || !v_new || !out) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (n_heads == 0U || n_heads < kv->n_kv_heads || (n_heads % kv->n_kv_heads) != 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const uint32_t n_kv_heads  = kv->n_kv_heads;
    const uint32_t head_dim    = kv->head_dim;
    const uint32_t group_size  = n_heads / n_kv_heads;
    const uint64_t mask        = (uint64_t)(kv->cap - 1U);
    const size_t   frame_elems = (size_t)n_kv_heads * (size_t)head_dim;

    /* 1. Push incoming K, V into circular ring */
    uint32_t write_slot = (uint32_t)(kv->total_pos & mask);
    memcpy(kv->k_buf + (size_t)write_slot * frame_elems, k_new, frame_elems * sizeof(float));
    memcpy(kv->v_buf + (size_t)write_slot * frame_elems, v_new, frame_elems * sizeof(float));
    kv->total_pos++;

    /* 2. Active causal sliding window bounds */
    uint32_t valid_len = (kv->total_pos < (uint64_t)kv->window)
                             ? (uint32_t)kv->total_pos
                             : kv->window;
    uint64_t start_pos = kv->total_pos - (uint64_t)valid_len;

    /* 3. Online softmax per query head */
    for (uint32_t h = 0U; h < n_heads; ++h) {
        uint32_t     kv_h = h / group_size;
        const float *q_h  = q + (size_t)h * (size_t)head_dim;
        float       *o_h  = out + (size_t)h * (size_t)head_dim;

        memset(o_h, 0, (size_t)head_dim * sizeof(float));
        float m_max = -INFINITY;
        float l_sum = 0.0f;

        for (uint32_t t = 0U; t < valid_len; ++t) {
            uint32_t     slot = (uint32_t)((start_pos + (uint64_t)t) & mask);
            size_t       off  = ((size_t)slot * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            const float *k_t  = kv->k_buf + off;
            const float *v_t  = kv->v_buf + off;

            float score = simd_dot_f32(q_h, k_t, head_dim) * scale;
            if (score > m_max) {
                float exp_old = (l_sum == 0.0f) ? 0.0f : expf(m_max - score);
                simd_scale_add1_f32(o_h, exp_old, v_t, head_dim);
                l_sum = l_sum * exp_old + 1.0f;
                m_max = score;
            } else {
                float w = expf(score - m_max);
                simd_axpy_f32(o_h, v_t, w, head_dim);
                l_sum += w;
            }
        }

        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        simd_scale_f32(o_h, inv_l, head_dim);
    }

    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 3. NeoX Half-Split RoPE (Full for SWA, Partial rot_dim <= head_dim Global)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm3_rope_apply(float *vec, uint32_t n_heads, uint32_t head_dim,
                             uint32_t rot_dim, uint32_t pos, float theta) {
    if (!vec || n_heads == 0U || head_dim == 0U ||
        rot_dim > head_dim || (rot_dim & 1U) != 0U || theta <= 0.0f) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (rot_dim == 0U) {
        return LFM_AUDIO_OK;
    }

    const uint32_t half = rot_dim >> 1;

    /* Fast path: cache trig tables on stack once and reuse across all heads */
    if (half <= 256U) {
        LFM_ALIGN64 float cos_tbl[256];
        LFM_ALIGN64 float sin_tbl[256];

        const double step = pow((double)theta, -2.0 / (double)rot_dim);
        double inv_freq = 1.0;
        for (uint32_t i = 0U; i < half; ++i) {
            double angle = (double)pos * inv_freq;
            cos_tbl[i]   = (float)cos(angle);
            sin_tbl[i]   = (float)sin(angle);
            inv_freq    *= step;
        }

        for (uint32_t h = 0U; h < n_heads; ++h) {
            float *lo = vec + (size_t)h * (size_t)head_dim;
            float *hi = lo + half;
            uint32_t i = 0U;

#if defined(__AVX2__)
            for (; i + 8U <= half; i += 8U) {
                __m256 x0 = _mm256_loadu_ps(lo + i);
                __m256 x1 = _mm256_loadu_ps(hi + i);
                __m256 vc = _mm256_load_ps(cos_tbl + i);
                __m256 vs = _mm256_load_ps(sin_tbl + i);
                __m256 r0 = _mm256_sub_ps(_mm256_mul_ps(x0, vc), _mm256_mul_ps(x1, vs));
                __m256 r1 = LFM_MM256_FMADD_PS(x0, vs, _mm256_mul_ps(x1, vc));
                _mm256_storeu_ps(lo + i, r0);
                _mm256_storeu_ps(hi + i, r1);
            }
#elif defined(__aarch64__)
            for (; i + 4U <= half; i += 4U) {
                float32x4_t x0 = vld1q_f32(lo + i);
                float32x4_t x1 = vld1q_f32(hi + i);
                float32x4_t vc = vld1q_f32(cos_tbl + i);
                float32x4_t vs = vld1q_f32(sin_tbl + i);
                float32x4_t r0 = vfmsq_f32(vmulq_f32(x0, vc), x1, vs);
                float32x4_t r1 = vfmaq_f32(vmulq_f32(x1, vc), x0, vs);
                vst1q_f32(lo + i, r0);
                vst1q_f32(hi + i, r1);
            }
#endif

            for (; i < half; ++i) {
                float x0 = lo[i];
                float x1 = hi[i];
                float c  = cos_tbl[i];
                float s  = sin_tbl[i];
                lo[i] = x0 * c - x1 * s;
                hi[i] = x0 * s + x1 * c;
            }
        }
        return LFM_AUDIO_OK;
    }

    /* Fallback for unusually large head_dim > 512 */
    const double step = pow((double)theta, -2.0 / (double)rot_dim);
    double inv_freq = 1.0;
    for (uint32_t i = 0U; i < half; ++i) {
        double angle = (double)pos * inv_freq;
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        inv_freq *= step;

        for (uint32_t h = 0U; h < n_heads; ++h) {
            float *lo = vec + (size_t)h * (size_t)head_dim;
            float x0 = lo[i];
            float x1 = lo[i + half];
            lo[i]        = x0 * c - x1 * s;
            lo[i + half] = x0 * s + x1 * c;
        }
    }
    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 4. Fused RMSNorm -> Q8_0 Activation Quantizer & Head-wise Sigmoid Gate
 * -------------------------------------------------------------------------- */

lfm_status_t lfm3_rmsnorm_q8_0(const float *x, const float *weight, uint32_t n,
                               float eps, lfm_q8_0_block_t *out_q8) {
    if (!x || !weight || !out_q8 || n == 0U || (n % 32U) != 0U || eps < 0.0f) {
        return LFM_AUDIO_ERR_INVAL;
    }

    float ss = simd_dot_f32(x, x, n);
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    uint32_t n_blocks = n >> 5;

    for (uint32_t b = 0U; b < n_blocks; ++b) {
        const float *xb = x + (size_t)b * 32U;
        const float *wb = weight + (size_t)b * 32U;
        LFM_ALIGN64 float tmp[32];
        float amax = 0.0f;

#if defined(__AVX2__)
        const __m256 v_irms = _mm256_set1_ps(inv_rms);
        const __m256 v_sign = _mm256_set1_ps(-0.0f);
        __m256 v_max = _mm256_setzero_ps();

        for (uint32_t j = 0U; j < 32U; j += 8U) {
            __m256 vx = _mm256_loadu_ps(xb + j);
            __m256 vw = _mm256_loadu_ps(wb + j);
            __m256 vn = _mm256_mul_ps(_mm256_mul_ps(vx, v_irms), vw);
            _mm256_store_ps(tmp + j, vn);
            v_max = _mm256_max_ps(v_max, _mm256_andnot_ps(v_sign, vn));
        }

        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(v_max),
                               _mm256_extractf128_ps(v_max, 1));
        __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        amax = _mm_cvtss_f32(m1);

        float scale     = amax / 127.0f;
        float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_q8[b].scale = scale;

        const __m256  v_isc = _mm256_set1_ps(inv_scale);
        const __m256i v_lo  = _mm256_set1_epi32(-127);
        const __m256i v_hi  = _mm256_set1_epi32(127);

        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(tmp +  0), v_isc));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(tmp +  8), v_isc));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(tmp + 16), v_isc));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(tmp + 24), v_isc));

        q0 = _mm256_min_epi32(_mm256_max_epi32(q0, v_lo), v_hi);
        q1 = _mm256_min_epi32(_mm256_max_epi32(q1, v_lo), v_hi);
        q2 = _mm256_min_epi32(_mm256_max_epi32(q2, v_lo), v_hi);
        q3 = _mm256_min_epi32(_mm256_max_epi32(q3, v_lo), v_hi);

        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        __m256i q03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);

        /* qs sits at byte offset 4 inside lfm_q8_0_block_t: store aligned then memcpy */
        LFM_ALIGN64 int8_t qbuf[32];
        _mm256_store_si256((__m256i *)qbuf, q03);
        memcpy(out_q8[b].qs, qbuf, sizeof(qbuf));

#elif defined(__aarch64__)
        const float32x4_t v_irms = vdupq_n_f32(inv_rms);
        float32x4_t v_max = vdupq_n_f32(0.0f);

        for (uint32_t j = 0U; j < 32U; j += 4U) {
            float32x4_t vx = vld1q_f32(xb + j);
            float32x4_t vw = vld1q_f32(wb + j);
            float32x4_t vn = vmulq_f32(vmulq_f32(vx, v_irms), vw);
            vst1q_f32(tmp + j, vn);
            v_max = vmaxq_f32(v_max, vabsq_f32(vn));
        }
        amax = vmaxvq_f32(v_max);

        float scale     = amax / 127.0f;
        float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_q8[b].scale = scale;

        const float32x4_t v_isc = vdupq_n_f32(inv_scale);
        const int32x4_t   v_lo  = vdupq_n_s32(-127);
        const int32x4_t   v_hi  = vdupq_n_s32(127);

        for (uint32_t half_b = 0U; half_b < 2U; ++half_b) {
            uint32_t off = half_b * 16U;
            int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + off +  0U), v_isc)), v_lo), v_hi);
            int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + off +  4U), v_isc)), v_lo), v_hi);
            int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + off +  8U), v_isc)), v_lo), v_hi);
            int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + off + 12U), v_isc)), v_lo), v_hi);

            int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            int8x16_t b16 = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
            vst1q_s8(out_q8[b].qs + off, b16);
        }

#else
        for (uint32_t j = 0U; j < 32U; ++j) {
            float vn = xb[j] * inv_rms * wb[j];
            tmp[j] = vn;
            float av = fabsf(vn);
            if (av > amax) amax = av;
        }

        float scale     = amax / 127.0f;
        float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_q8[b].scale = scale;

        for (uint32_t j = 0U; j < 32U; ++j) {
            float sc = tmp[j] * inv_scale;
            if (sc > 127.0f) sc = 127.0f;
            else if (sc < -127.0f) sc = -127.0f;
            out_q8[b].qs[j] = (int8_t)(int32_t)lrintf(sc);
        }
#endif
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm3_head_sigmoid_gate(float *attn_out, const float *gate_logits,
                                    uint32_t n_heads, uint32_t head_dim) {
    if (!attn_out || !gate_logits || n_heads == 0U || head_dim == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    for (uint32_t h = 0U; h < n_heads; ++h) {
        float g = gate_logits[h];
        float sig;
        if (g >= 0.0f) {
            float z = expf(-g);
            sig = 1.0f / (1.0f + z);
        } else {
            float z = expf(g);
            sig = z / (1.0f + z);
        }
        simd_scale_f32(attn_out + (size_t)h * (size_t)head_dim, sig, head_dim);
    }

    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 5. Dual-GGUF mmap Loader & Page Pre-Warm (zero malloc, leak-free)
 * -------------------------------------------------------------------------- */

static void gguf_unmap_one(lfm_gguf_file_t *f) {
    if (!f) return;
    if (f->map_base && f->map_base != MAP_FAILED && f->map_size > 0U) {
        (void)munmap(f->map_base, f->map_size);
    }
    if (f->fd >= 0) {
        (void)close(f->fd);
    }
    f->fd           = -1;
    f->map_base     = NULL;
    f->map_size     = 0U;
    f->version      = 0U;
    f->tensor_count = 0ULL;
}

static lfm_status_t gguf_map_one(lfm_gguf_file_t *f, const char *path) {
    f->fd           = -1;
    f->map_base     = NULL;
    f->map_size     = 0U;
    f->version      = 0U;
    f->tensor_count = 0ULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return LFM_AUDIO_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)close(fd);
        return LFM_AUDIO_ERR_IO;
    }

    /* Minimum GGUF v2/v3 header: 4B magic + 4B version + 8B n_tensors + 8B n_kv = 24B */
    if (st.st_size < 24) {
        (void)close(fd);
        return LFM_AUDIO_ERR_FORMAT;
    }

    size_t map_size = (size_t)st.st_size;
    void *map = mmap(NULL, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        (void)close(fd);
        return LFM_AUDIO_ERR_IO;
    }

    const uint8_t *hdr = (const uint8_t *)map;
    if (memcmp(hdr, "GGUF", 4U) != 0) {
        (void)munmap(map, map_size);
        (void)close(fd);
        return LFM_AUDIO_ERR_FORMAT;
    }

    uint32_t ver = read_u32_le(hdr + 4U);
    if (ver != 2U && ver != 3U) {
        (void)munmap(map, map_size);
        (void)close(fd);
        return LFM_AUDIO_ERR_FORMAT;
    }

    uint64_t n_tensors = read_u64_le(hdr + 8U);

#if defined(__ANDROID__) || defined(MADV_WILLNEED)
    (void)madvise(map, map_size, MADV_WILLNEED);
#elif defined(POSIX_MADV_WILLNEED)
    (void)posix_madvise(map, map_size, POSIX_MADV_WILLNEED);
#endif

    f->fd           = fd;
    f->map_base     = map;
    f->map_size     = map_size;
    f->version      = ver;
    f->tensor_count = n_tensors;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_dual_gguf_open(lfm_dual_gguf_t *ctx, const char *backbone_path,
                                const char *mmproj_path) {
    if (!ctx || !backbone_path || !mmproj_path) {
        return LFM_AUDIO_ERR_INVAL;
    }

    ctx->backbone.fd       = -1;
    ctx->mmproj.fd         = -1;
    ctx->backbone.map_base = NULL;
    ctx->mmproj.map_base   = NULL;
    ctx->backbone.map_size = 0U;
    ctx->mmproj.map_size   = 0U;
    ctx->is_open           = false;

    lfm_status_t st = gguf_map_one(&ctx->backbone, backbone_path);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    st = gguf_map_one(&ctx->mmproj, mmproj_path);
    if (st != LFM_AUDIO_OK) {
        gguf_unmap_one(&ctx->backbone);
        return st;
    }

    ctx->is_open = true;
    return LFM_AUDIO_OK;
}

void lfm_dual_gguf_close(lfm_dual_gguf_t *ctx) {
    if (!ctx) return;
    gguf_unmap_one(&ctx->mmproj);
    gguf_unmap_one(&ctx->backbone);
    ctx->is_open = false;
}

lfm_status_t lfm_mmap_prewarm(const void *map_base, size_t map_size,
                              size_t max_bytes, bool fault_pages,
                              size_t *out_bytes_warmed) {
    if (out_bytes_warmed) *out_bytes_warmed = 0U;
    if (map_size == 0U) return LFM_AUDIO_OK;
    if (!map_base) return LFM_AUDIO_ERR_INVAL;

    const size_t target = (max_bytes > 0U && max_bytes < map_size) ? max_bytes : map_size;
    long         ps     = sysconf(_SC_PAGESIZE);
    const size_t pg_sz  = (ps > 0L) ? (size_t)ps : 4096U;

#if defined(MADV_WILLNEED) || defined(POSIX_MADV_WILLNEED)
    /* Page-align down so madvise() never fails with EINVAL on sub-slice pointers */
    uintptr_t raw_addr  = (uintptr_t)map_base;
    uintptr_t pg_addr   = raw_addr & ~(uintptr_t)(pg_sz - 1U);
    size_t    lead_pad  = (size_t)(raw_addr - pg_addr);
    size_t    adv_total = target + lead_pad;
    size_t    adv_off   = 0U;

    while (adv_off < adv_total) {
        size_t chunk = adv_total - adv_off;
        if (chunk > LFM_PREWARM_CHUNK_BYTES) chunk = LFM_PREWARM_CHUNK_BYTES;
#if defined(MADV_WILLNEED)
        (void)madvise((void *)(pg_addr + adv_off), chunk, MADV_WILLNEED);
#else
        (void)posix_madvise((void *)(pg_addr + adv_off), chunk, POSIX_MADV_WILLNEED);
#endif
        adv_off += chunk;
    }
#endif

    if (fault_pages) {
        const volatile uint8_t *p   = (const volatile uint8_t *)map_base;
        uint8_t                 acc = 0U;
        for (size_t off = 0U; off < target; off += pg_sz) {
            acc ^= p[off];
        }
        acc ^= p[target - 1U];
        (void)acc;
    }

    if (out_bytes_warmed) *out_bytes_warmed = target;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_dual_gguf_prewarm(const lfm_dual_gguf_t *dual,
                                   bool warm_backbone, bool warm_mmproj,
                                   bool fault_pages, size_t *out_bytes_warmed) {
    if (out_bytes_warmed) *out_bytes_warmed = 0U;
    if (!dual || !dual->is_open) return LFM_AUDIO_ERR_INVAL;

    size_t total = 0U;
    if (warm_mmproj && dual->mmproj.map_base && dual->mmproj.map_size > 0U) {
        size_t warmed = 0U;
        lfm_status_t st = lfm_mmap_prewarm(dual->mmproj.map_base, dual->mmproj.map_size,
                                           0U, fault_pages, &warmed);
        if (st != LFM_AUDIO_OK) return st;
        total += warmed;
    }

    if (warm_backbone && dual->backbone.map_base && dual->backbone.map_size > 0U &&
        dual->backbone.map_base != dual->mmproj.map_base) {
        size_t warmed = 0U;
        lfm_status_t st = lfm_mmap_prewarm(dual->backbone.map_base, dual->backbone.map_size,
                                           0U, fault_pages, &warmed);
        if (st != LFM_AUDIO_OK) return st;
        total += warmed;
    }

    if (out_bytes_warmed) *out_bytes_warmed = total;
    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 6. Raw Embedding Injection Helper (Phase 0 adapter stub)
 * -------------------------------------------------------------------------- */

struct lfm3_backbone_ctx {
    uint32_t d_model;
    lfm_status_t (*forward_fn)(void *engine_state, const float *embd,
                               uint32_t n_tokens, uint32_t d_model, float *hidden_out);
    void *engine_state;
};

lfm_status_t lfm3_ops_forward_embd(lfm3_backbone_ctx_t *ctx, const float *embd,
                                   uint32_t n_tokens, float *hidden_out) {
    if (!ctx || !embd || !hidden_out || n_tokens == 0U || ctx->d_model == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (ctx->forward_fn) {
        return ctx->forward_fn(ctx->engine_state, embd, n_tokens, ctx->d_model, hidden_out);
    }
    /* Pass-through fallback when no layer runner is bound yet */
    memcpy(hidden_out, embd, (size_t)n_tokens * (size_t)ctx->d_model * sizeof(float));
    return LFM_AUDIO_OK;
}
