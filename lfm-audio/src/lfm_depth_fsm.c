#include "lfm_depth_fsm.h"
#include "lfm_gguf_mmproj.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#if defined(__FMA__)
#define LFM_DEPTH_FMADD_PS(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define LFM_DEPTH_FMADD_PS(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#endif
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

/* --------------------------------------------------------------------------
 * SIMD Micro-Kernels (Norms, Residuals, 12x12 Attention & Activations)
 * -------------------------------------------------------------------------- */

static inline float depth_silu_f32(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + expf(-x));
    }
    float z = expf(x);
    return (x * z) / (1.0f + z);
}

static inline uint64_t xorshift64star(uint64_t *state) {
    uint64_t x = *state ? *state : 0x853C49E6748FEA9BULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

#if defined(__AVX2__)
static inline float depth_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}
#endif

static inline float depth_dot_f32(const float *a, const float *b, uint32_t n) {
    uint32_t i = 0U;
    float sum = 0.0f;

#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16U <= n; i += 16U) {
        acc0 = LFM_DEPTH_FMADD_PS(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = LFM_DEPTH_FMADD_PS(_mm256_loadu_ps(a + i + 8U), _mm256_loadu_ps(b + i + 8U), acc1);
    }
    for (; i + 8U <= n; i += 8U) {
        acc0 = LFM_DEPTH_FMADD_PS(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    sum = depth_hsum_ps(_mm256_add_ps(acc0, acc1));
#elif defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8U <= n; i += 8U) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4U), vld1q_f32(b + i + 4U));
    }
    for (; i + 4U <= n; i += 4U) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif

    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static void depth_rmsnorm_f32(const float *x, const float *w, uint32_t n, float eps, float *out) {
    float ss      = depth_dot_f32(x, x, n);
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    uint32_t i    = 0U;

    if (w) {
#if defined(__AVX2__)
        __m256 vir = _mm256_set1_ps(inv_rms);
        for (; i + 8U <= n; i += 8U) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vir), vw));
        }
#elif defined(__aarch64__)
        float32x4_t vir = vdupq_n_f32(inv_rms);
        for (; i + 4U <= n; i += 4U) {
            float32x4_t vx = vld1q_f32(x + i);
            float32x4_t vw = vld1q_f32(w + i);
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vir), vw));
        }
#endif
        for (; i < n; ++i) {
            out[i] = x[i] * inv_rms * w[i];
        }
    } else {
#if defined(__AVX2__)
        __m256 vir = _mm256_set1_ps(inv_rms);
        for (; i + 8U <= n; i += 8U) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vir));
        }
#elif defined(__aarch64__)
        float32x4_t vir = vdupq_n_f32(inv_rms);
        for (; i + 4U <= n; i += 4U) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vir));
        }
#endif
        for (; i < n; ++i) {
            out[i] = x[i] * inv_rms;
        }
    }
}

static inline void depth_add_inplace_f32(float *dst, const float *src, uint32_t n) {
    uint32_t i = 0U;
#if defined(__AVX2__)
    for (; i + 8U <= n; i += 8U) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
#elif defined(__aarch64__)
    for (; i + 4U <= n; i += 4U) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] += src[i];
    }
}

static inline void depth_axpy_f32(float *dst, const float *src, float alpha, uint32_t n) {
    uint32_t i = 0U;
#if defined(__AVX2__)
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8U <= n; i += 8U) {
        _mm256_storeu_ps(dst + i, LFM_DEPTH_FMADD_PS(_mm256_loadu_ps(src + i), va, _mm256_loadu_ps(dst + i)));
    }
#elif defined(__aarch64__)
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4U <= n; i += 4U) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
    }
#endif
    for (; i < n; ++i) {
        dst[i] += src[i] * alpha;
    }
}

/* --------------------------------------------------------------------------
 * Unified Zero-Copy Weight Views (2D/3D Matrices & Embeddings Stay in mmap)
 * -------------------------------------------------------------------------- */

typedef struct {
    const float      *attn_norm_w;
    const float      *q_norm_w;
    const float      *k_norm_w;
    const float      *ffn_norm_w;
    lfm_tensor_view_t wq, wk, wv, wo;
    lfm_tensor_view_t w_gate_attn; /* optional [n_heads, d_model] sigmoid gate */
    lfm_tensor_view_t w_gate, w_up, w_down;
} depth_layer_views_t;

typedef struct {
    lfm_tensor_view_t   backbone_proj_w;               /* [d_model or 12*d_model, backbone_dim] */
    const float        *backbone_proj_b;               /* [d_model or 12*d_model] (nullable) */
    lfm_tensor_view_t   mask_embd;                     /* [12, d_model] or [d_model] */
    lfm_tensor_view_t   pos_embd;                      /* [12, d_model] (optional) */
    lfm_tensor_view_t   depth_cb_embd;                 /* [12 * vocab, d_model] or 3D [d_model, vocab, 12] */
    depth_layer_views_t layers[LFM3_DEPTH_MAX_LAYERS]; /* [n_layers] */
    const float        *final_norm_w;                  /* [d_model] (nullable) */
    const float        *head_norm_w;                   /* [12 * d_model] per-codebook norm (nullable) */
    lfm_tensor_view_t   lm_heads[LFM3_FSQ_CODEBOOKS];  /* 12x [vocab, d_model] */
    lfm_tensor_view_t   backbone_cb_embd;              /* [12 * vocab, backbone_dim] */
    bool                proj_in_per_cb;
    bool                mask_is_shared;
} depth_weights_views_t;

typedef struct {
    float *cur;
    float *norm;
    float *q;
    float *k;
    float *v;
    float *attn;
    float *proj;
    float *fg;
    float *fu;
    float *gate;
    float *h_proj;
    float *logits;
} depth_scratch_ptrs_t;

static inline bool depth_view_matches_2d(const lfm_tensor_view_t *v,
                                         uint32_t rows, uint32_t cols) {
    if (!v || !v->data) return false;
    uint32_t v_rows = (v->n_dims >= 2U) ? v->ne[1] : 1U;
    return v->ne[0] == cols && v_rows == rows;
}

static inline bool depth_view_matches_rows(const lfm_tensor_view_t *v,
                                           uint32_t expected_rows, uint32_t dim) {
    if (!v || !v->data || v->ne[0] != dim) return false;
    return v->numel == (uint64_t)expected_rows * (uint64_t)dim;
}

static bool slice_stacked_lm_heads(const lfm_tensor_view_t *stacked,
                                   uint32_t n_cb, uint32_t vocab, uint32_t d_model,
                                   lfm_tensor_view_t out_heads[LFM3_FSQ_CODEBOOKS]) {
    if (!stacked || !stacked->data || n_cb != LFM3_FSQ_CODEBOOKS) return false;
    if (stacked->ne[0] != d_model) return false;

    /* Packed MR=4 AoSoA panels only split cleanly across stacked heads if vocab % 4 == 0.
     * Note: real mmproj a.gen.code.embd.weight is 3D so .rpack skips repacking it. */
    bool is_aosoa = (stacked->dtype == LFM_DTYPE_Q4_0_AOSOA ||
                     stacked->dtype == LFM_DTYPE_Q8_0_AOSOA ||
                     stacked->dtype == LFM_DTYPE_Q4_K_AOSOA ||
                     stacked->dtype == LFM_DTYPE_Q6_K_AOSOA);
    if (is_aosoa && (vocab % LFM_AOSOA_MR) != 0U) {
        return false;
    }

    uint64_t expected_numel = (uint64_t)n_cb * (uint64_t)vocab * (uint64_t)d_model;
    if (stacked->numel != expected_numel) return false;
    if ((stacked->nbytes % (size_t)n_cb) != 0U) return false;

    const size_t   slice_bytes = stacked->nbytes / (size_t)n_cb;
    const uint8_t *base        = (const uint8_t *)stacked->data;
    for (uint32_t cb = 0U; cb < n_cb; ++cb) {
        out_heads[cb].data   = base + (size_t)cb * slice_bytes;
        out_heads[cb].dtype  = stacked->dtype;
        out_heads[cb].n_dims = 2U;
        out_heads[cb].ne[0]  = d_model;
        out_heads[cb].ne[1]  = vocab;
        out_heads[cb].ne[2]  = 1U;
        out_heads[cb].ne[3]  = 1U;
        out_heads[cb].numel  = (uint64_t)vocab * (uint64_t)d_model;
        out_heads[cb].nbytes = slice_bytes;
    }
    return true;
}

/* Unified scratchpad partition (single source of truth for sizing and indexing) */
static size_t depth_layout_scratch(const lfm_depth_cfg_t *cfg,
                                   bool proj_in_per_cb,
                                   float *base,
                                   depth_scratch_ptrs_t *ptrs) {
    const uint32_t T         = cfg->n_codebooks;
    const uint32_t D         = cfg->d_model;
    const uint32_t KVD       = cfg->n_kv_heads * cfg->head_dim;
    const uint32_t FFN       = cfg->ffn_dim;
    const uint32_t H         = cfg->n_heads;
    const uint32_t proj_rows = proj_in_per_cb ? (T * D) : D;

    size_t off = 0U;
    if (ptrs) ptrs->cur    = base + off;
    off += (size_t)T * D;
    if (ptrs) ptrs->norm   = base + off;
    off += (size_t)T * D;
    if (ptrs) ptrs->q      = base + off;
    off += (size_t)T * D;
    if (ptrs) ptrs->k      = base + off;
    off += (size_t)T * KVD;
    if (ptrs) ptrs->v      = base + off;
    off += (size_t)T * KVD;
    if (ptrs) ptrs->attn   = base + off;
    off += (size_t)T * D;
    if (ptrs) ptrs->proj   = base + off;
    off += (size_t)T * D;
    if (ptrs) ptrs->fg     = base + off;
    off += (size_t)T * FFN;
    if (ptrs) ptrs->fu     = base + off;
    off += (size_t)T * FFN;
    if (ptrs) ptrs->gate   = base + off;
    off += (size_t)T * H;
    if (ptrs) ptrs->h_proj = base + off;
    off += (size_t)proj_rows;
    if (ptrs) ptrs->logits = base + off;
    off += (size_t)T * (size_t)cfg->vocab_per_cb;
    return off;
}

static bool validate_depth_cfg(const lfm_depth_cfg_t *cfg) {
    if (!cfg) return false;
    if (cfg->n_codebooks != LFM3_FSQ_CODEBOOKS) return false;
    if (cfg->d_model == 0U || cfg->vocab_per_cb == 0U || cfg->backbone_dim == 0U) return false;
    if (cfg->n_layers > LFM3_DEPTH_MAX_LAYERS) return false;
    if (cfg->n_layers > 0U) {
        if (cfg->ffn_dim == 0U || cfg->n_heads == 0U || cfg->n_kv_heads == 0U ||
            cfg->head_dim == 0U || (cfg->n_heads % cfg->n_kv_heads) != 0U ||
            cfg->n_heads * cfg->head_dim != cfg->d_model) {
            return false;
        }
        if (cfg->rope_theta > 0.0f && (cfg->head_dim & 1U) != 0U) {
            return false;
        }
    }
    uint32_t sched_sum = (uint32_t)cfg->reveal_schedule[0]
                       + (uint32_t)cfg->reveal_schedule[1]
                       + (uint32_t)cfg->reveal_schedule[2];
    if (sched_sum != 0U && sched_sum != LFM3_FSQ_CODEBOOKS) {
        return false;
    }
    return true;
}

static bool validate_depth_views(const depth_weights_views_t *wv, const lfm_depth_cfg_t *cfg) {
    if (!wv) return false;

    const uint32_t T     = cfg->n_codebooks;
    const uint32_t D     = cfg->d_model;
    const uint32_t BB    = cfg->backbone_dim;
    const uint32_t FFN   = cfg->ffn_dim;
    const uint32_t vocab = cfg->vocab_per_cb;

    if (wv->backbone_cb_embd.data &&
        !depth_view_matches_rows(&wv->backbone_cb_embd, T * vocab, BB)) {
        return false;
    }

    if (cfg->n_layers > 0U) {
        const uint32_t kv_dim    = cfg->n_kv_heads * cfg->head_dim;
        const uint32_t proj_rows = wv->proj_in_per_cb ? (T * D) : D;
        const uint32_t mask_rows = wv->mask_is_shared ? 1U : T;

        if (!depth_view_matches_2d(&wv->backbone_proj_w, proj_rows, BB) ||
            !depth_view_matches_rows(&wv->mask_embd, mask_rows, D) ||
            !depth_view_matches_rows(&wv->depth_cb_embd, T * vocab, D)) {
            return false;
        }
        if (wv->pos_embd.data && !depth_view_matches_rows(&wv->pos_embd, T, D)) {
            return false;
        }
        for (uint32_t cb = 0U; cb < T; ++cb) {
            if (!depth_view_matches_2d(&wv->lm_heads[cb], vocab, D)) {
                return false;
            }
        }
        for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
            const depth_layer_views_t *lw = &wv->layers[l];
            if (!lw->attn_norm_w || !lw->ffn_norm_w ||
                !depth_view_matches_2d(&lw->wq,     D,      D) ||
                !depth_view_matches_2d(&lw->wk,     kv_dim, D) ||
                !depth_view_matches_2d(&lw->wv,     kv_dim, D) ||
                !depth_view_matches_2d(&lw->wo,     D,      D) ||
                !depth_view_matches_2d(&lw->w_gate, FFN,    D) ||
                !depth_view_matches_2d(&lw->w_up,   FFN,    D) ||
                !depth_view_matches_2d(&lw->w_down, D,      FFN)) {
                return false;
            }
            if (lw->w_gate_attn.data &&
                !depth_view_matches_2d(&lw->w_gate_attn, cfg->n_heads, D)) {
                return false;
            }
        }
    }

    return true;
}

static lfm_status_t depth_init_views(lfm_depth_ctx_t             *ctx,
                                     lfm_arena_t                 *arena,
                                     const depth_weights_views_t *wv,
                                     const lfm_depth_cfg_t       *cfg,
                                     bool                         is_raw_fp32) {
    if (!ctx || !arena || !validate_depth_cfg(cfg) || !validate_depth_views(wv, cfg)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    size_t total_floats = depth_layout_scratch(cfg, wv->proj_in_per_cb, NULL, NULL);
    float *scratch = (float *)lfm_arena_alloc(arena, total_floats * sizeof(float), LFM_CACHE_LINE);
    if (!scratch) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    depth_weights_views_t *w_copy = (depth_weights_views_t *)lfm_arena_alloc(
        arena, sizeof(depth_weights_views_t), LFM_CACHE_LINE);
    if (!w_copy) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    memset(scratch, 0, total_floats * sizeof(float));
    *w_copy = *wv;

    lfm_depth_cfg_t norm_cfg = *cfg;
    if (norm_cfg.reveal_schedule[0] == 0U &&
        norm_cfg.reveal_schedule[1] == 0U &&
        norm_cfg.reveal_schedule[2] == 0U) {
        norm_cfg.reveal_schedule[0] = 4U;
        norm_cfg.reveal_schedule[1] = 4U;
        norm_cfg.reveal_schedule[2] = 4U;
    }

    ctx->cfg         = norm_cfg;
    ctx->scratch     = scratch;
    ctx->weights     = w_copy;
    ctx->tp          = NULL;
    ctx->is_raw_fp32 = is_raw_fp32;
    return LFM_AUDIO_OK;
}

/* Resolve layer tensor trying LFM3 a.gen.code.blk first, then depth.blk aliases */
static const lfm_tensor_view_t *depth_resolve_layer_pair(
    const lfm_rpack_t        *sidecar,
    const lfm_mmproj_index_t *idx,
    const char               *fmt_lfm3,
    const char               *fmt_depth_a,
    const char               *fmt_depth_b,
    uint32_t                  layer_idx) {
    const lfm_tensor_view_t *v = NULL;
    if (fmt_lfm3) {
        v = lfm_rpack_resolve_layer(sidecar, idx, fmt_lfm3, layer_idx);
        if (v) return v;
    }
    if (fmt_depth_a) {
        v = lfm_rpack_resolve_layer(sidecar, idx, fmt_depth_a, layer_idx);
        if (v) return v;
    }
    if (fmt_depth_b) {
        v = lfm_rpack_resolve_layer(sidecar, idx, fmt_depth_b, layer_idx);
        if (v) return v;
    }
    return NULL;
}

/* --------------------------------------------------------------------------
 * 1. Initialization (Raw FP32 & Zero-Copy Mapped GGUF v3 + .rpack)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_depth_init_raw(lfm_depth_ctx_t *ctx, lfm_arena_t *arena,
                                const lfm_depth_weights_t *weights,
                                const lfm_depth_cfg_t *cfg) {
    if (!ctx || !arena || !weights || !validate_depth_cfg(cfg)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    depth_weights_views_t wv;
    memset(&wv, 0, sizeof(wv));

    const uint32_t T     = cfg->n_codebooks;
    const uint32_t D     = cfg->d_model;
    const uint32_t BB    = cfg->backbone_dim;
    const uint32_t FFN   = cfg->ffn_dim;
    const uint32_t vocab = cfg->vocab_per_cb;

    wv.proj_in_per_cb = weights->proj_in_per_cb;
    wv.mask_is_shared = weights->mask_is_shared;

    if (weights->backbone_cb_embd) {
        wv.backbone_cb_embd = lfm_tensor_wrap_f32(weights->backbone_cb_embd, T * vocab, BB);
    }

    if (cfg->n_layers > 0U) {
        if (!weights->backbone_proj_w || !weights->mask_embd ||
            !weights->depth_cb_embd   || !weights->layers) {
            return LFM_AUDIO_ERR_INVAL;
        }
        const uint32_t kv_dim    = cfg->n_kv_heads * cfg->head_dim;
        const uint32_t proj_rows = weights->proj_in_per_cb ? (T * D) : D;
        const uint32_t mask_rows = weights->mask_is_shared ? 1U : T;

        wv.backbone_proj_w = lfm_tensor_wrap_f32(weights->backbone_proj_w, proj_rows, BB);
        wv.backbone_proj_b = weights->backbone_proj_b;
        wv.mask_embd       = lfm_tensor_wrap_f32(weights->mask_embd, mask_rows, D);
        if (weights->pos_embd) {
            wv.pos_embd = lfm_tensor_wrap_f32(weights->pos_embd, T, D);
        }
        wv.depth_cb_embd = lfm_tensor_wrap_f32(weights->depth_cb_embd, T * vocab, D);
        wv.final_norm_w  = weights->final_norm_w;
        wv.head_norm_w   = weights->head_norm_w;

        const float *heads_src = weights->lm_heads ? weights->lm_heads : weights->depth_cb_embd;
        lfm_tensor_view_t stacked_lh = lfm_tensor_wrap_f32(heads_src, T * vocab, D);
        if (!slice_stacked_lm_heads(&stacked_lh, T, vocab, D, wv.lm_heads)) {
            return LFM_AUDIO_ERR_INVAL;
        }

        for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
            const lfm_depth_layer_weights_t *src = &weights->layers[l];
            depth_layer_views_t             *dst = &wv.layers[l];
            dst->attn_norm_w = src->attn_norm_w;
            dst->q_norm_w    = src->q_norm_w;
            dst->k_norm_w    = src->k_norm_w;
            dst->ffn_norm_w  = src->ffn_norm_w;
            dst->wq          = lfm_tensor_wrap_f32(src->wq,     D,      D);
            dst->wk          = lfm_tensor_wrap_f32(src->wk,     kv_dim, D);
            dst->wv          = lfm_tensor_wrap_f32(src->wv,     kv_dim, D);
            dst->wo          = lfm_tensor_wrap_f32(src->wo,     D,      D);
            if (src->attn_gate_w) {
                dst->w_gate_attn = lfm_tensor_wrap_f32(src->attn_gate_w, cfg->n_heads, D);
            }
            dst->w_gate      = lfm_tensor_wrap_f32(src->w_gate, FFN,    D);
            dst->w_up        = lfm_tensor_wrap_f32(src->w_up,   FFN,    D);
            dst->w_down      = lfm_tensor_wrap_f32(src->w_down, D,      FFN);
        }
    }

    return depth_init_views(ctx, arena, &wv, cfg, true);
}

static lfm_status_t depth_load_f32_checked(const lfm_tensor_view_t *tv,
                                           uint32_t                 expected_elems,
                                           bool                     required,
                                           lfm_arena_t             *arena,
                                           const float            **out_ptr) {
    *out_ptr = NULL;
    if (!tv) return required ? LFM_AUDIO_ERR_FORMAT : LFM_AUDIO_OK;
    if (tv->numel == 0U || (expected_elems > 0U && tv->numel != (uint64_t)expected_elems)) {
        return LFM_AUDIO_ERR_FORMAT;
    }
    const float *p = lfm_tensor_to_f32_arena(tv, arena);
    if (!p) return LFM_AUDIO_ERR_NOMEM;
    *out_ptr = p;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_depth_init(lfm_depth_ctx_t *ctx, lfm_arena_t *arena,
                            const lfm_dual_gguf_t *weights,
                            const lfm_rpack_t *sidecar,
                            const lfm_depth_cfg_t *cfg) {
    if (!ctx || !arena || !weights || !cfg || cfg->n_layers > LFM3_DEPTH_MAX_LAYERS) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (!weights->is_open || !weights->mmproj.map_base) {
        return LFM_AUDIO_ERR_FORMAT;
    }
    if (sidecar && !lfm_rpack_matches_gguf(sidecar, &weights->mmproj)) {
        return LFM_AUDIO_ERR_FORMAT;
    }

    lfm_mmproj_index_t idx;
    lfm_status_t st = lfm_mmproj_index_open(&idx, arena, &weights->mmproj);
    if (st != LFM_AUDIO_OK) return st;

    lfm_mmproj_model_meta_t meta;
    (void)lfm_mmproj_extract_model_meta(&idx, &meta);

    lfm_depth_cfg_t rcfg = *cfg;
    if (rcfg.n_codebooks == 0U) rcfg.n_codebooks = LFM3_FSQ_CODEBOOKS;
    if (!(rcfg.rms_eps > 0.0f)) {
        rcfg.rms_eps = (meta.depth_rms_eps > 0.0f) ? meta.depth_rms_eps : 1e-5f;
    }

    depth_weights_views_t wv;
    memset(&wv, 0, sizeof(wv));

    const char *bp_a[] = {
        "a.gen.code.proj_in.weight", "depth.input_proj.weight",
        "audio_depth.input_proj.weight", "depth.in_proj.weight"
    };
    const char *bb_a[] = {
        "a.gen.code.proj_in.bias", "depth.input_proj.bias",
        "audio_depth.input_proj.bias", "depth.in_proj.bias"
    };
    const char *mk_a[] = {
        "a.gen.code.mask_embd", "depth.mask_embd.weight", "audio_depth.mask_embd.weight"
    };
    const char *ps_a[] = { "depth.pos_embd.weight", "audio_depth.pos_embd.weight" };
    const char *dc_a[] = {
        "a.gen.code.embd.weight", "depth.cb_embd.weight", "audio_depth.cb_embd.weight"
    };
    const char *fn_a[] = {
        "a.gen.code.output_norm.weight", "depth.norm.weight",
        "audio_depth.norm.weight", "depth.output_norm.weight"
    };
    const char *hn_a[] = { "a.gen.code.head_norm.weight", "depth.head_norm.weight" };
    const char *lh_a[] = { "depth.lm_heads.weight", "audio_depth.lm_heads.weight" };
    const char *bc_a[] = {
        "a.gen.code.out_embd.weight", "audio.cb_embd.weight", "depth.backbone_cb_embd.weight"
    };

    const lfm_tensor_view_t *v_bc = lfm_rpack_resolve_any(sidecar, &idx, bc_a, 3U);
    if (v_bc) {
        wv.backbone_cb_embd = *v_bc; /* ZERO-COPY */
        if (rcfg.backbone_dim == 0U) rcfg.backbone_dim = v_bc->ne[0];
    }

    if (rcfg.n_layers > 0U) {
        const lfm_tensor_view_t *v_bp = lfm_rpack_resolve_any(sidecar, &idx, bp_a, 4U);
        const lfm_tensor_view_t *v_mk = lfm_rpack_resolve_any(sidecar, &idx, mk_a, 3U);
        const lfm_tensor_view_t *v_dc = lfm_rpack_resolve_any(sidecar, &idx, dc_a, 3U);
        if (!v_bp || !v_mk || !v_dc) return LFM_AUDIO_ERR_FORMAT;

        if (rcfg.backbone_dim == 0U) rcfg.backbone_dim = v_bp->ne[0];
        if (rcfg.d_model == 0U)      rcfg.d_model      = v_dc->ne[0];
        if (rcfg.vocab_per_cb == 0U && rcfg.d_model > 0U) {
            rcfg.vocab_per_cb = (uint32_t)(v_dc->numel / ((uint64_t)LFM3_FSQ_CODEBOOKS * rcfg.d_model));
        }
        if (rcfg.end_audio_code == 0U && rcfg.vocab_per_cb > 0U) {
            rcfg.end_audio_code = (meta.depth_eos_code_id < rcfg.vocab_per_cb)
                                  ? meta.depth_eos_code_id
                                  : (rcfg.vocab_per_cb - 1U);
        }

        wv.proj_in_per_cb  = (v_bp->ne[1] == LFM3_FSQ_CODEBOOKS * rcfg.d_model);
        wv.mask_is_shared  = (v_mk->numel == (uint64_t)rcfg.d_model);
        const uint32_t proj_rows = wv.proj_in_per_cb
                                     ? (LFM3_FSQ_CODEBOOKS * rcfg.d_model)
                                     : rcfg.d_model;
        wv.backbone_proj_w = *v_bp; /* ZERO-COPY */
        st = depth_load_f32_checked(lfm_rpack_resolve_any(sidecar, &idx, bb_a, 4U),
                                    proj_rows, false, arena, &wv.backbone_proj_b);
        if (st != LFM_AUDIO_OK) return st;
        wv.mask_embd       = *v_mk; /* ZERO-COPY */
        wv.depth_cb_embd   = *v_dc; /* ZERO-COPY */
        st = depth_load_f32_checked(lfm_rpack_resolve_any(sidecar, &idx, fn_a, 4U),
                                    rcfg.d_model, false, arena, &wv.final_norm_w);
        if (st != LFM_AUDIO_OK) return st;
        st = depth_load_f32_checked(lfm_rpack_resolve_any(sidecar, &idx, hn_a, 2U),
                                    LFM3_FSQ_CODEBOOKS * rcfg.d_model, false, arena, &wv.head_norm_w);
        if (st != LFM_AUDIO_OK) return st;

        const lfm_tensor_view_t *v_pos = lfm_rpack_resolve_any(sidecar, &idx, ps_a, 2U);
        if (v_pos) wv.pos_embd = *v_pos; /* ZERO-COPY */

        /* LM heads: explicit stacked, per-codebook, or tied depth_cb_embd */
        const lfm_tensor_view_t *v_lh = lfm_rpack_resolve_any(sidecar, &idx, lh_a, 2U);
        if (v_lh) {
            if (!slice_stacked_lm_heads(v_lh, LFM3_FSQ_CODEBOOKS,
                                        rcfg.vocab_per_cb, rcfg.d_model, wv.lm_heads)) {
                return LFM_AUDIO_ERR_FORMAT;
            }
        } else {
            bool found_split = true;
            for (uint32_t cb = 0U; cb < LFM3_FSQ_CODEBOOKS; ++cb) {
                const lfm_tensor_view_t *h_cb = lfm_rpack_resolve_layer(
                    sidecar, &idx, "depth.lm_heads.%u.weight", cb);
                if (!h_cb) {
                    h_cb = lfm_rpack_resolve_layer(sidecar, &idx, "depth.lm_head.%u.weight", cb);
                }
                if (!h_cb) {
                    h_cb = lfm_rpack_resolve_layer(sidecar, &idx, "depth.head.%u.weight", cb);
                }
                if (!h_cb) {
                    found_split = false;
                    break;
                }
                wv.lm_heads[cb] = *h_cb; /* ZERO-COPY */
            }
            if (!found_split) {
                /* Tied LFM3 table a.gen.code.embd.weight [d_model, vocab_per_cb, 12] */
                if (!slice_stacked_lm_heads(v_dc, LFM3_FSQ_CODEBOOKS,
                                            rcfg.vocab_per_cb, rcfg.d_model, wv.lm_heads)) {
                    return LFM_AUDIO_ERR_FORMAT;
                }
            }
        }

        const bool saw_lfm3_blk = (lfm_mmproj_find(&idx, "a.gen.code.blk.0.attn_q.weight") != NULL);
        for (uint32_t l = 0U; l < rcfg.n_layers; ++l) {
            const lfm_tensor_view_t *n1 = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.ln1.weight",
                "depth.blk.%u.attn_norm.weight", "depth.blk.%u.ln1.weight", l);
            const lfm_tensor_view_t *n2 = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.ln2.weight",
                "depth.blk.%u.ffn_norm.weight", "depth.blk.%u.ln2.weight", l);
            const lfm_tensor_view_t *wq = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.attn_q.weight",
                "depth.blk.%u.attn_q.weight", NULL, l);
            const lfm_tensor_view_t *wk = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.attn_k.weight",
                "depth.blk.%u.attn_k.weight", NULL, l);
            const lfm_tensor_view_t *wv_t = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.attn_v.weight",
                "depth.blk.%u.attn_v.weight", NULL, l);
            const lfm_tensor_view_t *wo = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.attn_out.weight",
                "depth.blk.%u.attn_out.weight", "depth.blk.%u.attn_output.weight", l);
            const lfm_tensor_view_t *qn = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.attn_q_norm.weight",
                "depth.blk.%u.attn_q_norm.weight", NULL, l);
            const lfm_tensor_view_t *kn = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.attn_k_norm.weight",
                "depth.blk.%u.attn_k_norm.weight", NULL, l);
            const lfm_tensor_view_t *ag = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.attn_gate.weight",
                "depth.blk.%u.attn_gate.weight", NULL, l);
            const lfm_tensor_view_t *fg = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.ffn_gate.weight",
                "depth.blk.%u.ffn_gate.weight", NULL, l);
            const lfm_tensor_view_t *fu = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.ffn_up.weight",
                "depth.blk.%u.ffn_up.weight", NULL, l);
            const lfm_tensor_view_t *fd = depth_resolve_layer_pair(
                sidecar, &idx, "a.gen.code.blk.%u.ffn_down.weight",
                "depth.blk.%u.ffn_down.weight", NULL, l);

            if (!n1 || !n2 || !wq || !wk || !wv_t || !wo || !fg || !fu || !fd) {
                return LFM_AUDIO_ERR_FORMAT;
            }

            if (rcfg.head_dim == 0U) {
                if (qn) {
                    rcfg.head_dim = qn->ne[0];
                } else if (meta.depth_n_heads > 0U && (rcfg.d_model % meta.depth_n_heads) == 0U) {
                    rcfg.head_dim = rcfg.d_model / meta.depth_n_heads;
                } else {
                    rcfg.head_dim = 64U;
                }
            }
            if (rcfg.n_heads == 0U)    rcfg.n_heads    = rcfg.d_model / rcfg.head_dim;
            if (rcfg.n_kv_heads == 0U) rcfg.n_kv_heads = wk->ne[1] / rcfg.head_dim;
            if (rcfg.ffn_dim == 0U)    rcfg.ffn_dim    = fd->ne[0];

            depth_layer_views_t *dst = &wv.layers[l];
            if ((st = depth_load_f32_checked(n1, rcfg.d_model,  true,  arena, &dst->attn_norm_w)) != LFM_AUDIO_OK) return st;
            if ((st = depth_load_f32_checked(qn, rcfg.head_dim, false, arena, &dst->q_norm_w))    != LFM_AUDIO_OK) return st;
            if ((st = depth_load_f32_checked(kn, rcfg.head_dim, false, arena, &dst->k_norm_w))    != LFM_AUDIO_OK) return st;
            if ((st = depth_load_f32_checked(n2, rcfg.d_model,  true,  arena, &dst->ffn_norm_w))  != LFM_AUDIO_OK) return st;
            dst->wq          = *wq;   /* ZERO-COPY */
            dst->wk          = *wk;   /* ZERO-COPY */
            dst->wv          = *wv_t; /* ZERO-COPY */
            dst->wo          = *wo;   /* ZERO-COPY */
            if (ag) {
                dst->w_gate_attn = *ag; /* ZERO-COPY */
            }
            dst->w_gate      = *fg;   /* ZERO-COPY */
            dst->w_up        = *fu;   /* ZERO-COPY */
            dst->w_down      = *fd;   /* ZERO-COPY */
        }

        if (saw_lfm3_blk && !wv.pos_embd.data && !(rcfg.rope_theta > 0.0f)) {
            rcfg.rope_theta = (meta.depth_rope_theta > 0.0f) ? meta.depth_rope_theta : 1000000.0f;
        }
    }

    return depth_init_views(ctx, arena, &wv, &rcfg, false);
}

void lfm_depth_set_threadpool(lfm_depth_ctx_t *ctx, lfm_threadpool_t *tp) {
    if (ctx) {
        ctx->tp = tp;
    }
}

/* --------------------------------------------------------------------------
 * 2. Bidirectional 12x12 Micro-Transformer Forward Pass (Zero-Copy Native)
 * -------------------------------------------------------------------------- */

static lfm_status_t depth_forward_12_impl(lfm_depth_ctx_t *ctx,
                                          const float     *backbone_h,
                                          const uint16_t   codes_in[LFM3_FSQ_CODEBOOKS],
                                          const uint8_t    is_masked[LFM3_FSQ_CODEBOOKS],
                                          bool             skip_unmasked_heads,
                                          float           *logits_out) {
    if (!ctx || !ctx->scratch || !ctx->weights ||
        !backbone_h || !codes_in || !is_masked || !logits_out) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const lfm_depth_cfg_t       *cfg = &ctx->cfg;
    const depth_weights_views_t *wv  = (const depth_weights_views_t *)ctx->weights;

    if (cfg->n_layers == 0U || !validate_depth_views(wv, cfg)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const uint32_t T          = cfg->n_codebooks; /* 12 */
    const uint32_t D          = cfg->d_model;
    const uint32_t FFN        = cfg->ffn_dim;
    const uint32_t n_heads    = cfg->n_heads;
    const uint32_t n_kv_heads = cfg->n_kv_heads;
    const uint32_t head_dim   = cfg->head_dim;
    const uint32_t kv_dim     = n_kv_heads * head_dim;
    const uint32_t vocab      = cfg->vocab_per_cb;
    const uint32_t group_sz   = n_heads / n_kv_heads;
    const float    eps        = cfg->rms_eps;
    const float    rope_theta = cfg->rope_theta;
    const float    scale      = 1.0f / sqrtf((float)head_dim);

    for (uint32_t cb = 0U; cb < T; ++cb) {
        if (!is_masked[cb] && (uint32_t)codes_in[cb] >= vocab) {
            return LFM_AUDIO_ERR_INVAL;
        }
    }

    depth_scratch_ptrs_t sp;
    (void)depth_layout_scratch(cfg, wv->proj_in_per_cb, ctx->scratch, &sp);

    lfm_status_t st;

    /* 1. Project 2048-d backbone hidden state once ([1, d_model] or [1, 12*d_model]) */
    st = lfm_gemm_f32_weight_mt(ctx->tp, &wv->backbone_proj_w, wv->backbone_proj_b,
                                backbone_h, 1U, sp.h_proj);
    if (st != LFM_AUDIO_OK) return st;

    /* 2. Build 12 token embeddings directly from mmap views (zero FP32 table expansion) */
    for (uint32_t cb = 0U; cb < T; ++cb) {
        float       *row_cur = sp.cur + (size_t)cb * D;
        const float *h_slot  = wv->proj_in_per_cb ? (sp.h_proj + (size_t)cb * D) : sp.h_proj;
        memcpy(row_cur, h_slot, (size_t)D * sizeof(float));

        if (is_masked[cb]) {
            uint32_t m_row = wv->mask_is_shared ? 0U : cb;
            st = lfm_embed_add_row(&wv->mask_embd, m_row, row_cur, D);
        } else {
            st = lfm_embed_add_row(&wv->depth_cb_embd, cb * vocab + (uint32_t)codes_in[cb], row_cur, D);
        }
        if (st != LFM_AUDIO_OK) return st;

        if (wv->pos_embd.data) {
            st = lfm_embed_add_row(&wv->pos_embd, cb, row_cur, D);
            if (st != LFM_AUDIO_OK) return st;
        }
    }

    /* 3. Three bidirectional transformer layers (batched M=12 native-dtype GEMM) */
    for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
        const depth_layer_views_t *lw = &wv->layers[l];

        for (uint32_t t = 0U; t < T; ++t) {
            depth_rmsnorm_f32(sp.cur + (size_t)t * D, lw->attn_norm_w, D, eps, sp.norm + (size_t)t * D);
        }

        if ((st = lfm_gemm_f32_weight_mt(ctx->tp, &lw->wq, NULL, sp.norm, T, sp.q)) != LFM_AUDIO_OK) return st;
        if ((st = lfm_gemm_f32_weight_mt(ctx->tp, &lw->wk, NULL, sp.norm, T, sp.k)) != LFM_AUDIO_OK) return st;
        if ((st = lfm_gemm_f32_weight_mt(ctx->tp, &lw->wv, NULL, sp.norm, T, sp.v)) != LFM_AUDIO_OK) return st;
        if (lw->w_gate_attn.data) {
            if ((st = lfm_gemm_f32_weight_mt(ctx->tp, &lw->w_gate_attn, NULL,
                                             sp.norm, T, sp.gate)) != LFM_AUDIO_OK) {
                return st;
            }
        }

        if (lw->q_norm_w) {
            for (uint32_t t = 0U; t < T; ++t) {
                float *q_t = sp.q + (size_t)t * D;
                for (uint32_t h = 0U; h < n_heads; ++h) {
                    float *qh = q_t + (size_t)h * head_dim;
                    depth_rmsnorm_f32(qh, lw->q_norm_w, head_dim, eps, qh);
                }
            }
        }
        if (lw->k_norm_w) {
            for (uint32_t t = 0U; t < T; ++t) {
                float *k_t = sp.k + (size_t)t * kv_dim;
                for (uint32_t h = 0U; h < n_kv_heads; ++h) {
                    float *kh = k_t + (size_t)h * head_dim;
                    depth_rmsnorm_f32(kh, lw->k_norm_w, head_dim, eps, kh);
                }
            }
        }

        if (rope_theta > 0.0f) {
            for (uint32_t t = 0U; t < T; ++t) {
                if ((st = lfm3_rope_apply(sp.q + (size_t)t * D, n_heads, head_dim,
                                          head_dim, t, rope_theta)) != LFM_AUDIO_OK) {
                    return st;
                }
                if ((st = lfm3_rope_apply(sp.k + (size_t)t * kv_dim, n_kv_heads, head_dim,
                                          head_dim, t, rope_theta)) != LFM_AUDIO_OK) {
                    return st;
                }
            }
        }

        /* Full 12x12 bidirectional attention (no causal mask, no KV cache) */
        for (uint32_t i = 0U; i < T; ++i) {
            float       *a_i = sp.attn + (size_t)i * D;
            const float *q_i = sp.q    + (size_t)i * D;
            memset(a_i, 0, (size_t)D * sizeof(float));

            for (uint32_t h = 0U; h < n_heads; ++h) {
                uint32_t     kvh = h / group_sz;
                const float *qh  = q_i + (size_t)h * head_dim;
                float       *ah  = a_i + (size_t)h * head_dim;

                float scores[LFM3_FSQ_CODEBOOKS];
                float mx = -INFINITY;
                for (uint32_t j = 0U; j < T; ++j) {
                    const float *kj = sp.k + ((size_t)j * kv_dim) + ((size_t)kvh * head_dim);
                    float sc = depth_dot_f32(qh, kj, head_dim) * scale;
                    scores[j] = sc;
                    if (sc > mx) mx = sc;
                }

                float sum = 0.0f;
                for (uint32_t j = 0U; j < T; ++j) {
                    float p = expf(scores[j] - mx);
                    scores[j] = p;
                    sum += p;
                }

                float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (uint32_t j = 0U; j < T; ++j) {
                    const float *vj = sp.v + ((size_t)j * kv_dim) + ((size_t)kvh * head_dim);
                    depth_axpy_f32(ah, vj, scores[j] * inv_sum, head_dim);
                }
            }

            if (lw->w_gate_attn.data) {
                st = lfm3_head_sigmoid_gate(a_i, sp.gate + (size_t)i * n_heads, n_heads, head_dim);
                if (st != LFM_AUDIO_OK) return st;
            }
        }

        if ((st = lfm_gemm_f32_weight_mt(ctx->tp, &lw->wo, NULL, sp.attn, T, sp.proj)) != LFM_AUDIO_OK) {
            return st;
        }
        depth_add_inplace_f32(sp.cur, sp.proj, T * D);

        /* Batched M=12 SwiGLU FFN */
        for (uint32_t t = 0U; t < T; ++t) {
            depth_rmsnorm_f32(sp.cur + (size_t)t * D, lw->ffn_norm_w, D, eps, sp.norm + (size_t)t * D);
        }

        if ((st = lfm_gemm_f32_weight_mt(ctx->tp, &lw->w_gate, NULL, sp.norm, T, sp.fg)) != LFM_AUDIO_OK) return st;
        if ((st = lfm_gemm_f32_weight_mt(ctx->tp, &lw->w_up,   NULL, sp.norm, T, sp.fu)) != LFM_AUDIO_OK) return st;

        const uint32_t total_ffn = T * FFN;
        for (uint32_t i = 0U; i < total_ffn; ++i) {
            sp.fg[i] = depth_silu_f32(sp.fg[i]) * sp.fu[i];
        }

        if ((st = lfm_gemm_f32_weight_mt(ctx->tp, &lw->w_down, NULL, sp.fg, T, sp.proj)) != LFM_AUDIO_OK) return st;
        depth_add_inplace_f32(sp.cur, sp.proj, T * D);
    }

    /* 4. Final normalization (+ per-codebook head_norm) + LM head projections */
    for (uint32_t cb = 0U; cb < T; ++cb) {
        if (skip_unmasked_heads && !is_masked[cb]) {
            continue;
        }
        const float *src      = sp.cur + (size_t)cb * D;
        float       *norm_dst = sp.norm + (size_t)cb * D;
        if (wv->final_norm_w) {
            depth_rmsnorm_f32(src, wv->final_norm_w, D, eps, norm_dst);
            src = norm_dst;
        }
        if (wv->head_norm_w) {
            depth_rmsnorm_f32(src, wv->head_norm_w + (size_t)cb * D, D, eps, norm_dst);
            src = norm_dst;
        }
        st = lfm_gemm_f32_weight_mt(ctx->tp, &wv->lm_heads[cb], NULL,
                                    src, 1U, logits_out + (size_t)cb * vocab);
        if (st != LFM_AUDIO_OK) return st;
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_depth_forward_12(lfm_depth_ctx_t *ctx, const float *backbone_h,
                                  const uint16_t codes_in[LFM3_FSQ_CODEBOOKS],
                                  const uint8_t is_masked[LFM3_FSQ_CODEBOOKS],
                                  float *logits_out) {
    return depth_forward_12_impl(ctx, backbone_h, codes_in, is_masked, false, logits_out);
}

/* --------------------------------------------------------------------------
 * 3. Three-Pass [4, 4, 4] MaskGIT Decoder (Deterministic & HF-Full Sampling)
 * -------------------------------------------------------------------------- */

static void depth_apply_rep_penalty(float          *scores,
                                    uint32_t        vocab,
                                    uint32_t        cb,
                                    const uint16_t *history_codes,
                                    uint32_t        history_frames,
                                    float           penalty) {
    if (!history_codes || history_frames == 0U || !(penalty > 1.0f)) {
        return;
    }
    for (uint32_t base = 0U; base < vocab; base += 4096U) {
        uint64_t seen[64] = {0};
        uint32_t end      = base + 4096U;
        if (end > vocab) end = vocab;

        for (uint32_t f = 0U; f < history_frames; ++f) {
            uint32_t tok = (uint32_t)history_codes[(size_t)f * LFM3_FSQ_CODEBOOKS + cb];
            if (tok >= base && tok < end) {
                uint32_t rel = tok - base;
                seen[rel >> 6] |= (1ULL << (rel & 63U));
            }
        }
        for (uint32_t w = 0U; w < 64U; ++w) {
            uint64_t bits = seen[w];
            while (bits) {
                uint32_t bit = (uint32_t)__builtin_ctzll(bits);
                uint32_t idx = base + (w << 6) + bit;
                if (idx < vocab) {
                    scores[idx] = (scores[idx] < 0.0f)
                                  ? (scores[idx] * penalty)
                                  : (scores[idx] / penalty);
                }
                bits &= (bits - 1ULL);
            }
        }
    }
}

/* Return exact top-k threshold (k-th highest score) without heap allocation */
static float depth_find_topk_threshold(const float *scores, uint32_t vocab, uint32_t top_k) {
    float heap[256];
    if (top_k == 0U || top_k >= vocab || top_k > 256U) return -INFINITY;

    uint32_t k = top_k;
    for (uint32_t i = 0U; i < k; ++i) {
        heap[i] = scores[i];
    }
    for (int32_t i = (int32_t)(k / 2U) - 1; i >= 0; --i) {
        uint32_t cur = (uint32_t)i;
        for (;;) {
            uint32_t left = 2U * cur + 1U;
            if (left >= k) break;
            uint32_t right = left + 1U;
            uint32_t sm    = (right < k && heap[right] < heap[left]) ? right : left;
            if (heap[cur] <= heap[sm]) break;
            float tmp = heap[cur];
            heap[cur] = heap[sm];
            heap[sm]  = tmp;
            cur       = sm;
        }
    }
    for (uint32_t i = k; i < vocab; ++i) {
        if (scores[i] > heap[0]) {
            heap[0]      = scores[i];
            uint32_t cur = 0U;
            for (;;) {
                uint32_t left = 2U * cur + 1U;
                if (left >= k) break;
                uint32_t right = left + 1U;
                uint32_t sm    = (right < k && heap[right] < heap[left]) ? right : left;
                if (heap[cur] <= heap[sm]) break;
                float tmp = heap[cur];
                heap[cur] = heap[sm];
                heap[sm]  = tmp;
                cur       = sm;
            }
        }
    }
    return heap[0];
}

lfm_status_t lfm_depth_decode_frame_ex(lfm_depth_ctx_t              *ctx,
                                       const float                  *backbone_h,
                                       const lfm_depth_sample_cfg_t *sample_cfg,
                                       uint64_t                     *rng_state,
                                       uint16_t                      codes_out[LFM3_FSQ_CODEBOOKS]) {
    if (!ctx || !ctx->scratch || !ctx->weights || !backbone_h || !sample_cfg || !codes_out) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const float temperature = sample_cfg->temperature;
    const bool  greedy      = !(temperature > 0.0f);
    if ((!greedy || sample_cfg->random_order) && !rng_state) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const lfm_depth_cfg_t       *cfg   = &ctx->cfg;
    const depth_weights_views_t *wv    = (const depth_weights_views_t *)ctx->weights;
    if (!greedy && sample_cfg->top_k > 256U && sample_cfg->top_k < cfg->vocab_per_cb) {
        return LFM_AUDIO_ERR_INVAL;
    }
    const uint32_t               T     = cfg->n_codebooks; /* 12 */
    const uint32_t               vocab = cfg->vocab_per_cb;

    depth_scratch_ptrs_t sp;
    (void)depth_layout_scratch(cfg, wv->proj_in_per_cb, ctx->scratch, &sp);
    float *logits = sp.logits;

    uint16_t codes_in[LFM3_FSQ_CODEBOOKS] = {0};
    uint8_t  is_masked[LFM3_FSQ_CODEBOOKS];
    uint8_t  rand_order[LFM3_FSQ_CODEBOOKS];
    for (uint32_t cb = 0U; cb < T; ++cb) {
        is_masked[cb]  = 1U;
        codes_out[cb]  = 0U;
        rand_order[cb] = (uint8_t)cb;
    }

    if (sample_cfg->random_order) {
        for (uint32_t i = T - 1U; i > 0U; --i) {
            uint32_t j    = (uint32_t)(xorshift64star(rng_state) % (uint64_t)(i + 1U));
            uint8_t  tmp  = rand_order[i];
            rand_order[i] = rand_order[j];
            rand_order[j] = tmp;
        }
    }

    const float    inv_temp = greedy ? 1.0f : (1.0f / temperature);
    const bool     use_rep  = (sample_cfg->history_codes != NULL &&
                               sample_cfg->history_frames > 0U &&
                               sample_cfg->repetition_penalty > 1.0f);
    const uint32_t top_k    = sample_cfg->top_k;
    uint32_t       ord_pos  = 0U;

    for (uint32_t pass = 0U; pass < LFM3_MASKGIT_PASSES; ++pass) {
        lfm_status_t st = depth_forward_12_impl(ctx, backbone_h, codes_in, is_masked, true, logits);
        if (st != LFM_AUDIO_OK) return st;

        uint16_t cand_code[LFM3_FSQ_CODEBOOKS] = {0};
        float    cand_conf[LFM3_FSQ_CODEBOOKS];

        for (uint32_t cb = 0U; cb < T; ++cb) {
            if (!is_masked[cb]) {
                cand_conf[cb] = -1.0f;
                continue;
            }

            float *row = logits + (size_t)cb * vocab;
            if (use_rep) {
                depth_apply_rep_penalty(row, vocab, cb, sample_cfg->history_codes,
                                        sample_cfg->history_frames, sample_cfg->repetition_penalty);
            }

            float cutoff = (top_k > 0U && top_k < vocab && !greedy)
                           ? depth_find_topk_threshold(row, vocab, top_k)
                           : -INFINITY;

            float    mx     = -INFINITY;
            uint32_t argmax = 0U;
            for (uint32_t v = 0U; v < vocab; ++v) {
                if (row[v] > mx) {
                    mx     = row[v];
                    argmax = v;
                }
            }

            if (greedy) {
                double sum = 0.0;
                for (uint32_t v = 0U; v < vocab; ++v) {
                    sum += exp((double)(row[v] - mx));
                }
                cand_code[cb] = (uint16_t)argmax;
                cand_conf[cb] = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
            } else {
                double sum = 0.0;
                for (uint32_t v = 0U; v < vocab; ++v) {
                    if (row[v] < cutoff) continue;
                    sum += exp((double)((row[v] - mx) * inv_temp));
                }
                uint64_t rbits  = xorshift64star(rng_state);
                double   u      = ((double)(rbits >> 11) / (double)(1ULL << 53)) * sum;
                double   acc    = 0.0;
                uint32_t chosen = argmax;
                for (uint32_t v = 0U; v < vocab; ++v) {
                    if (row[v] < cutoff) continue;
                    acc += exp((double)((row[v] - mx) * inv_temp));
                    if (acc >= u) {
                        chosen = v;
                        break;
                    }
                }
                cand_code[cb] = (uint16_t)chosen;
                double p_chosen = exp((double)((row[chosen] - mx) * inv_temp))
                                / (sum > 0.0 ? sum : 1.0);
                cand_conf[cb] = (float)p_chosen;
            }
        }

        uint32_t n_reveal = cfg->reveal_schedule[pass];
        if (sample_cfg->random_order) {
            for (uint32_t r = 0U; r < n_reveal && ord_pos < T; ++r, ++ord_pos) {
                uint32_t cb    = rand_order[ord_pos];
                codes_in[cb]   = cand_code[cb];
                codes_out[cb]  = cand_code[cb];
                is_masked[cb]  = 0U;
            }
        } else {
            for (uint32_t r = 0U; r < n_reveal; ++r) {
                int   best_cb = -1;
                float best_c  = -1.0f;
                for (uint32_t cb = 0U; cb < T; ++cb) {
                    if (is_masked[cb] && cand_conf[cb] > best_c) {
                        best_c  = cand_conf[cb];
                        best_cb = (int)cb;
                    }
                }
                if (best_cb < 0) break;
                codes_in[best_cb]  = cand_code[best_cb];
                codes_out[best_cb] = cand_code[best_cb];
                is_masked[best_cb] = 0U;
                cand_conf[best_cb] = -1.0f;
            }
        }
    }

    if (sample_cfg->flood_eos) {
        bool hit_eos = false;
        for (uint32_t cb = 0U; cb < T; ++cb) {
            if ((uint32_t)codes_out[cb] == cfg->end_audio_code) {
                hit_eos = true;
                break;
            }
        }
        if (hit_eos) {
            for (uint32_t cb = 0U; cb < T; ++cb) {
                codes_out[cb] = (uint16_t)cfg->end_audio_code;
            }
        }
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_depth_decode_frame(lfm_depth_ctx_t *ctx, const float *backbone_h,
                                    float temperature, uint64_t *rng_state,
                                    uint16_t codes_out[LFM3_FSQ_CODEBOOKS]) {
    lfm_depth_sample_cfg_t scfg = {
        .temperature        = temperature,
        .top_k              = 0U,
        .repetition_penalty = 1.0f,
        .history_codes      = NULL,
        .history_frames     = 0U,
        .random_order       = false,
        .flood_eos          = false
    };
    return lfm_depth_decode_frame_ex(ctx, backbone_h, &scfg, rng_state, codes_out);
}

/* --------------------------------------------------------------------------
 * 4. Sum 12 Codebook Embedding Rows -> Next 2048-d Backbone Input (Zero-Copy)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_depth_sum_embeddings(const lfm_depth_ctx_t *ctx,
                                      const uint16_t codes[LFM3_FSQ_CODEBOOKS],
                                      float *embd_out) {
    if (!ctx || !ctx->weights || !codes || !embd_out) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const lfm_depth_cfg_t       *cfg = &ctx->cfg;
    const depth_weights_views_t *wv  = (const depth_weights_views_t *)ctx->weights;
    if (!wv->backbone_cb_embd.data) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const uint32_t T     = cfg->n_codebooks; /* 12 */
    const uint32_t vocab = cfg->vocab_per_cb;
    const uint32_t BB    = cfg->backbone_dim;

    for (uint32_t cb = 0U; cb < T; ++cb) {
        if ((uint32_t)codes[cb] >= vocab) {
            return LFM_AUDIO_ERR_INVAL;
        }
    }

    memset(embd_out, 0, (size_t)BB * sizeof(float));

    for (uint32_t cb = 0U; cb < T; ++cb) {
        uint32_t     row_idx = cb * vocab + (uint32_t)codes[cb];
        lfm_status_t st      = lfm_embed_add_row(&wv->backbone_cb_embd, row_idx, embd_out, BB);
        if (st != LFM_AUDIO_OK) return st;
    }

    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 5. Interleaved Modality Scheduler (ASR, TTS, 6-Text / 12-Audio S2S)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_fsm_init(lfm_s2s_fsm_t *fsm, lfm_audio_mode_t mode,
                          uint32_t tok_text_end, uint32_t tok_im_end,
                          uint16_t code_audio_end) {
    if (!fsm) return LFM_AUDIO_ERR_INVAL;
    if (mode != LFM_MODE_ASR && mode != LFM_MODE_TTS && mode != LFM_MODE_S2S) {
        return LFM_AUDIO_ERR_INVAL;
    }

    fsm->mode            = mode;
    fsm->text_burst_len  = LFM3_S2S_TEXT_BURST;  /* 6 */
    fsm->audio_burst_len = LFM3_S2S_AUDIO_BURST; /* 12 */
    fsm->burst_counter   = 0U;
    fsm->in_audio_phase  = (mode == LFM_MODE_TTS);
    fsm->text_ended      = (mode == LFM_MODE_TTS);
    fsm->audio_ended     = (mode == LFM_MODE_ASR);
    fsm->tok_text_end    = tok_text_end;
    fsm->tok_im_end      = tok_im_end;
    fsm->code_audio_end  = code_audio_end;
    return LFM_AUDIO_OK;
}

lfm_fsm_action_t lfm_fsm_next_action(const lfm_s2s_fsm_t *fsm) {
    if (!fsm) return LFM_FSM_DONE;

    if (fsm->mode == LFM_MODE_ASR) {
        return fsm->text_ended ? LFM_FSM_DONE : LFM_FSM_EMIT_TEXT;
    }

    if (fsm->mode == LFM_MODE_TTS) {
        return fsm->audio_ended ? LFM_FSM_DONE : LFM_FSM_EMIT_AUDIO;
    }

    if (fsm->text_ended) {
        return fsm->audio_ended ? LFM_FSM_DONE : LFM_FSM_EMIT_AUDIO;
    }
    if (fsm->audio_ended) {
        return LFM_FSM_EMIT_TEXT;
    }
    return fsm->in_audio_phase ? LFM_FSM_EMIT_AUDIO : LFM_FSM_EMIT_TEXT;
}

lfm_status_t lfm_fsm_on_text_token(lfm_s2s_fsm_t *fsm, uint32_t token_id) {
    if (!fsm) return LFM_AUDIO_ERR_INVAL;
    if (lfm_fsm_next_action(fsm) != LFM_FSM_EMIT_TEXT) {
        return LFM_AUDIO_ERR_INVAL;
    }

    if (token_id == fsm->tok_im_end) {
        fsm->text_ended  = true;
        fsm->audio_ended = true;
        return LFM_AUDIO_OK;
    }

    if (token_id == fsm->tok_text_end) {
        fsm->text_ended     = true;
        fsm->in_audio_phase = true;
        fsm->burst_counter  = 0U;
        return LFM_AUDIO_OK;
    }

    if (fsm->mode == LFM_MODE_S2S && !fsm->audio_ended) {
        fsm->burst_counter++;
        if (fsm->burst_counter >= fsm->text_burst_len) {
            fsm->burst_counter  = 0U;
            fsm->in_audio_phase = true;
        }
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_fsm_on_audio_frame(lfm_s2s_fsm_t *fsm,
                                    const uint16_t codes[LFM3_FSQ_CODEBOOKS]) {
    if (!fsm || !codes) return LFM_AUDIO_ERR_INVAL;
    if (lfm_fsm_next_action(fsm) != LFM_FSM_EMIT_AUDIO) {
        return LFM_AUDIO_ERR_INVAL;
    }

    bool hit_eos = false;
    for (uint32_t cb = 0U; cb < LFM3_FSQ_CODEBOOKS; ++cb) {
        if (codes[cb] == fsm->code_audio_end) {
            hit_eos = true;
            break;
        }
    }

    if (hit_eos) {
        fsm->audio_ended    = true;
        fsm->in_audio_phase = false;
        fsm->burst_counter  = 0U;
        return LFM_AUDIO_OK;
    }

    if (fsm->mode == LFM_MODE_S2S && !fsm->text_ended) {
        fsm->burst_counter++;
        if (fsm->burst_counter >= fsm->audio_burst_len) {
            fsm->burst_counter  = 0U;
            fsm->in_audio_phase = false;
        }
    }

    return LFM_AUDIO_OK;
}
