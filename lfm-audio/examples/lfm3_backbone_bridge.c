#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "lfm_audio_common.h"
#include "lfm3_ops.h"
#include "lfm_audio_enc.h"
#include "lfm_cpu_governor.h"
#include "lfm_depth_fsm.h"
#include "lfm_gguf_mmproj.h"
#include "lfm_rpack.h"
#include "lfm_rt_pipeline.h"
#include "lfm_s2s_engine.h"
#include "lfm_threadpool.h"
#include "lfm_vocoder.h"

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#define BB_MAX_LAYERS 48U

/* --------------------------------------------------------------------------
 * Minimal Arena & Math Helpers
 * -------------------------------------------------------------------------- */

static inline uint64_t ex_now_ns(void) {
    struct timespec ts;
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool ex_arena_mmap(lfm_arena_t *a, size_t bytes) {
    void *mem = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return false;
    a->base     = (uint8_t *)mem;
    a->cap      = bytes;
    a->offset   = 0U;
    a->owns_mem = true;
    return true;
}

static void ex_arena_unmap(lfm_arena_t *a) {
    if (a && a->owns_mem && a->base && a->cap > 0U) {
        (void)munmap(a->base, a->cap);
    }
    if (a) memset(a, 0, sizeof(*a));
}

static inline float ex_silu(float x) {
    if (x >= 0.0f) return x / (1.0f + expf(-x));
    float z = expf(x);
    return (x * z) / (1.0f + z);
}

static void ex_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *out) {
    double ss = 0.0;
    for (uint32_t i = 0U; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    if (w) {
        for (uint32_t i = 0U; i < n; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (uint32_t i = 0U; i < n; ++i) out[i] = x[i] * inv;
    }
}

static void ex_post_norm_add(float *x_cur, const float *proj_buf, const float *post_norm_w,
                             uint32_t n, float eps, float *tmp_norm) {
    if (post_norm_w) {
        ex_rmsnorm(proj_buf, post_norm_w, n, eps, tmp_norm);
        for (uint32_t i = 0U; i < n; ++i) x_cur[i] += tmp_norm[i];
    } else {
        for (uint32_t i = 0U; i < n; ++i) x_cur[i] += proj_buf[i];
    }
}

static const float *ex_conv_dw_tap_major(const lfm_tensor_view_t *tv,
                                         uint32_t d_model, uint32_t k_size,
                                         lfm_arena_t *arena) {
    if (!tv || !tv->data || k_size == 0U || k_size > 16U) return NULL;
    if (tv->numel != (uint64_t)d_model * (uint64_t)k_size) return NULL;
    if (tv->ne[0] == d_model && tv->ne[1] == k_size) {
        /* GGUF conv.weight [d_model, k_size]: ne[1]=k_size, oldest->newest rows: reverse to lag 0 first */
        const float *src = lfm_tensor_to_f32_arena(tv, arena);
        if (!src) return NULL;
        float *dst = (float *)lfm_arena_alloc(
            arena, (size_t)k_size * (size_t)d_model * sizeof(float), LFM_CACHE_LINE);
        if (!dst) return NULL;
        for (uint32_t k = 0U; k < k_size; ++k) {
            memcpy(dst + (size_t)(k_size - 1U - k) * (size_t)d_model,
                   src + (size_t)k * (size_t)d_model,
                   (size_t)d_model * sizeof(float));
        }
        return dst;
    }
    if (tv->ne[0] == k_size && tv->ne[1] == d_model) {
        float *dst = (float *)lfm_arena_alloc(
            arena, (size_t)k_size * (size_t)d_model * sizeof(float), LFM_CACHE_LINE);
        if (!dst) return NULL;
        for (uint32_t d = 0U; d < d_model; ++d) {
            float row_k[16] = {0};
            if (lfm_embed_add_row(tv, d, row_k, k_size) != LFM_AUDIO_OK) return NULL;
            for (uint32_t k = 0U; k < k_size; ++k) {
                dst[(size_t)(k_size - 1U - k) * (size_t)d_model + (size_t)d] = row_k[k];
            }
        }
        return dst;
    }
    return NULL;
}

/* --------------------------------------------------------------------------
 * GGUF KV Metadata Helpers (lfm3.* / lfm2.* + Array Support)
 * -------------------------------------------------------------------------- */

static bool bb_kv_u32_any(const lfm_mmproj_index_t *idx, const char *k3, const char *k2, uint32_t *out) {
    return lfm_mmproj_kv_u32(idx, k3, out) || lfm_mmproj_kv_u32(idx, k2, out);
}

static bool bb_kv_f32_any(const lfm_mmproj_index_t *idx, const char *k3, const char *k2, float *out) {
    return lfm_mmproj_kv_f32(idx, k3, out) || lfm_mmproj_kv_f32(idx, k2, out);
}

static void bb_kv_read_swa_pattern(const lfm_mmproj_index_t *idx,
                                   bool is_swa_out[BB_MAX_LAYERS]) {
    const lfm_mmproj_kv_entry_t *kv = lfm_mmproj_kv_find(idx, "lfm3.attention.sliding_window_pattern");
    if (!kv) kv = lfm_mmproj_kv_find(idx, "lfm2.attention.sliding_window_pattern");
    if (!kv || kv->type != LFM_GGUF_KV_ARRAY || kv->val_nbytes < 12U || !kv->val_ptr) {
        return;
    }

    uint32_t elem_type = 0U;
    uint64_t count     = 0ULL;
    memcpy(&elem_type, kv->val_ptr, 4U);
    memcpy(&count, kv->val_ptr + 4U, 8U);

    const uint8_t *elems = kv->val_ptr + 12U;
    size_t         rem   = kv->val_nbytes - 12U;

    for (uint64_t i = 0U; i < count && i < BB_MAX_LAYERS; ++i) {
        if (elem_type == 7U && i < rem) { /* BOOL */
            is_swa_out[i] = (elems[i] != 0U);
        } else if (elem_type == 4U && (i + 1U) * 4U <= rem) { /* UINT32 */
            uint32_t v = 0U;
            memcpy(&v, elems + i * 4U, 4U);
            is_swa_out[i] = (v != 0U);
        }
    }
}

/* --------------------------------------------------------------------------
 * Section 1: Zero-Malloc 24L LFM2/LFM3 GGUF + .rpack Text Backbone
 * -------------------------------------------------------------------------- */

typedef struct {
    bool              is_shortconv;
    bool              is_swa;
    bool              has_attn_gate;
    uint32_t          n_kv_heads;
    const float      *op_norm_w;
    const float      *post_attn_norm_w; /* nullable sandwich norm */
    const float      *ffn_norm_w;
    const float      *post_ffn_norm_w;  /* nullable sandwich norm */
    const float      *conv_dw_w;
    const float      *q_norm_w;
    const float      *k_norm_w;
    lfm_tensor_view_t conv_in_w, conv_out_w;
    lfm_tensor_view_t wq, wk, wv, wo, attn_gate_w;
    lfm_tensor_view_t w_gate, w_up, w_down;
} bb_layer_t;

typedef struct {
    uint32_t               n_layers;
    uint32_t               d_model;
    uint32_t               ffn_dim;
    uint32_t               n_heads;
    uint32_t               head_dim;
    uint32_t               rot_dim;
    uint32_t               sliding_window;
    uint32_t               conv_k;
    uint32_t               vocab_size;
    uint32_t               eos_token_id;
    uint32_t               max_seq;
    float                  rms_eps;
    float                  rope_theta_full;
    float                  rope_theta_swa;

    lfm_threadpool_t      *tp;          /* Optional caller-bound conflict-free N-1 pool */
    lfm_tensor_view_t      tok_embd;
    lfm_tensor_view_t      lm_head;     /* output.weight or tied tok_embd */
    const float           *final_norm_w;
    bb_layer_t             layers[BB_MAX_LAYERS];

    lfm3_shortconv_state_t conv_states[BB_MAX_LAYERS];
    lfm3_swa_kv_t          kv_caches[BB_MAX_LAYERS];
    uint32_t               pos;

    /* Arena scratchpads (zero runtime malloc) */
    float                 *x_cur;
    float                 *x_norm;
    float                 *bcx;
    float                 *gated;
    float                 *q_buf;
    float                 *k_buf;
    float                 *v_buf;
    float                 *gate_logits;
    float                 *attn_buf;
    float                 *proj_buf;
    float                 *ffn_gate;
    float                 *ffn_up;

    uint64_t               steps_run;
    uint64_t               lm_head_runs;
    uint64_t               lm_head_skips;
} lfm3_bb_ctx_t;

static lfm_status_t bb_init_from_gguf(lfm3_bb_ctx_t         *bb,
                                      lfm_arena_t           *arena,
                                      const lfm_gguf_file_t *gguf_file,
                                      const lfm_rpack_t     *sidecar,
                                      uint32_t               max_seq) {
    if (!bb || !arena || !gguf_file || !gguf_file->map_base || max_seq == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    memset(bb, 0, sizeof(*bb));
    bb->max_seq         = max_seq;
    bb->rms_eps         = 1e-5f;
    bb->rope_theta_full = 1000000.0f;
    bb->rope_theta_swa  = 10000.0f;
    bb->sliding_window  = LFM3_SWA_BACKBONE_WIN;
    bb->eos_token_id    = LFM3_TOK_IM_END;

    lfm_mmproj_index_t idx;
    lfm_status_t st = lfm_mmproj_index_open(&idx, arena, gguf_file);
    if (st != LFM_AUDIO_OK) return st;

    (void)bb_kv_f32_any(&idx, "lfm3.attention.layer_norm_rms_epsilon",
                        "lfm2.attention.layer_norm_rms_epsilon", &bb->rms_eps);
    (void)bb_kv_f32_any(&idx, "lfm3.rope.freq_base",     "lfm2.rope.freq_base",     &bb->rope_theta_full);
    (void)bb_kv_f32_any(&idx, "lfm3.rope.freq_base_swa", "lfm2.rope.freq_base_swa", &bb->rope_theta_swa);
    (void)bb_kv_u32_any(&idx, "lfm3.attention.sliding_window",
                        "lfm2.attention.sliding_window", &bb->sliding_window);
    (void)bb_kv_u32_any(&idx, "lfm3.attention.head_count",
                        "lfm2.attention.head_count", &bb->n_heads);
    (void)bb_kv_u32_any(&idx, "lfm3.attention.key_length",
                        "lfm2.attention.key_length", &bb->head_dim);
    (void)bb_kv_u32_any(&idx, "lfm3.rope.dimension_count",
                        "lfm2.rope.dimension_count", &bb->rot_dim);
    (void)lfm_mmproj_kv_u32(&idx, "tokenizer.ggml.eos_token_id", &bb->eos_token_id);

    bool is_swa_arr[BB_MAX_LAYERS];
    memset(is_swa_arr, 0, sizeof(is_swa_arr));
    bb_kv_read_swa_pattern(&idx, is_swa_arr);

    const lfm_tensor_view_t *tv_tok = lfm_rpack_resolve_or_fallback(sidecar, &idx, "token_embd.weight");
    const lfm_tensor_view_t *tv_out = lfm_rpack_resolve_or_fallback(sidecar, &idx, "output.weight");
    const lfm_tensor_view_t *tv_fn  = lfm_mmproj_find(&idx, "output_norm.weight");
    if (!tv_fn) tv_fn               = lfm_mmproj_find(&idx, "token_embd_norm.weight");
    if (!tv_tok || !tv_fn) return LFM_AUDIO_ERR_FORMAT;

    bb->d_model      = tv_tok->ne[0];
    bb->vocab_size   = tv_tok->ne[1];
    bb->tok_embd     = *tv_tok;
    bb->lm_head      = tv_out ? *tv_out : *tv_tok;
    bb->final_norm_w = lfm_tensor_to_f32_arena(tv_fn, arena);
    if (!bb->final_norm_w) return LFM_AUDIO_ERR_NOMEM;

    uint32_t max_kvd = 1U;
    for (uint32_t l = 0U; l < BB_MAX_LAYERS; ++l) {
        const lfm_tensor_view_t *n1 = lfm_mmproj_find_layer(&idx, "blk.%u.attn_norm.weight", l);
        if (!n1) break;
        const lfm_tensor_view_t *n2 = lfm_mmproj_find_layer(&idx, "blk.%u.ffn_norm.weight", l);
        const lfm_tensor_view_t *fg = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.ffn_gate.weight", l);
        const lfm_tensor_view_t *fu = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.ffn_up.weight",   l);
        const lfm_tensor_view_t *fd = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.ffn_down.weight", l);
        if (!n2 || !fg || !fu || !fd) return LFM_AUDIO_ERR_FORMAT;

        if (fd->ne[0] > bb->ffn_dim) bb->ffn_dim = fd->ne[0];

        const lfm_tensor_view_t *pan = lfm_mmproj_find_layer(&idx, "blk.%u.post_attention_norm.weight", l);
        if (!pan) pan                = lfm_mmproj_find_layer(&idx, "blk.%u.post_attn_norm.weight", l);
        const lfm_tensor_view_t *pfn = lfm_mmproj_find_layer(&idx, "blk.%u.post_ffw_norm.weight", l);
        if (!pfn) pfn                = lfm_mmproj_find_layer(&idx, "blk.%u.post_ffn_norm.weight", l);

        bb_layer_t *lw = &bb->layers[l];
        lw->op_norm_w        = lfm_tensor_to_f32_arena(n1, arena);
        lw->post_attn_norm_w = pan ? lfm_tensor_to_f32_arena(pan, arena) : NULL;
        lw->ffn_norm_w       = lfm_tensor_to_f32_arena(n2, arena);
        lw->post_ffn_norm_w  = pfn ? lfm_tensor_to_f32_arena(pfn, arena) : NULL;
        lw->w_gate           = *fg;
        lw->w_up             = *fu;
        lw->w_down           = *fd;

        const lfm_tensor_view_t *in_p = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.shortconv.in_proj.weight", l);
        if (!in_p) in_p               = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.conv_pw1.weight", l);

        if (in_p) {
            const lfm_tensor_view_t *dw = lfm_mmproj_find_layer(&idx, "blk.%u.shortconv.conv.weight", l);
            if (!dw) dw                 = lfm_mmproj_find_layer(&idx, "blk.%u.conv_dw.weight", l);
            const lfm_tensor_view_t *op = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.shortconv.out_proj.weight", l);
            if (!op) op                 = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.conv_pw2.weight", l);
            if (!dw || !op) return LFM_AUDIO_ERR_FORMAT;

            if (bb->conv_k == 0U) bb->conv_k = (dw->ne[0] < dw->ne[1]) ? dw->ne[0] : dw->ne[1];
            lw->is_shortconv = true;
            lw->conv_in_w    = *in_p;
            lw->conv_out_w   = *op;
            lw->conv_dw_w    = ex_conv_dw_tap_major(dw, bb->d_model, bb->conv_k, arena);
            if (!lw->conv_dw_w) return LFM_AUDIO_ERR_NOMEM;

            st = lfm3_shortconv_init(&bb->conv_states[l], arena, bb->d_model, bb->conv_k);
            if (st != LFM_AUDIO_OK) return st;
        } else {
            const lfm_tensor_view_t *wq = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.attn_q.weight",   l);
            const lfm_tensor_view_t *wk = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.attn_k.weight",   l);
            const lfm_tensor_view_t *wv = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.attn_v.weight",   l);
            const lfm_tensor_view_t *wo = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.attn_output.weight", l);
            if (!wo) wo                 = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.attn_out.weight", l);
            const lfm_tensor_view_t *qn = lfm_mmproj_find_layer(&idx, "blk.%u.attn_q_norm.weight", l);
            const lfm_tensor_view_t *kn = lfm_mmproj_find_layer(&idx, "blk.%u.attn_k_norm.weight", l);
            const lfm_tensor_view_t *ag = lfm_rpack_resolve_layer(sidecar, &idx, "blk.%u.attn_gate.weight", l);
            if (!wq || !wk || !wv || !wo) return LFM_AUDIO_ERR_FORMAT;

            if (bb->head_dim == 0U) bb->head_dim = qn ? qn->ne[0] : 128U;
            if (bb->n_heads  == 0U) bb->n_heads  = bb->d_model / bb->head_dim;
            if (bb->rot_dim  == 0U) bb->rot_dim  = bb->head_dim;

            lw->is_shortconv = false;
            lw->is_swa       = is_swa_arr[l];
            lw->n_kv_heads   = wk->ne[1] / bb->head_dim;
            if (lw->n_kv_heads == 0U) return LFM_AUDIO_ERR_FORMAT;
            if (lw->n_kv_heads * bb->head_dim > max_kvd) max_kvd = lw->n_kv_heads * bb->head_dim;

            lw->wq = *wq;
            lw->wk = *wk;
            lw->wv = *wv;
            lw->wo = *wo;
            if (ag && ag->ne[1] >= bb->n_heads) {
                lw->has_attn_gate = true;
                lw->attn_gate_w   = *ag;
            }
            lw->q_norm_w = lfm_tensor_to_f32_arena(qn, arena);
            lw->k_norm_w = lfm_tensor_to_f32_arena(kn, arena);

            uint32_t win = (lw->is_swa && bb->sliding_window > 0U && bb->sliding_window < max_seq)
                               ? bb->sliding_window : max_seq;
            st = lfm3_swa_kv_init(&bb->kv_caches[l], arena, win, lw->n_kv_heads, bb->head_dim);
            if (st != LFM_AUDIO_OK) return st;
        }
        bb->n_layers++;
    }

    if (bb->n_layers == 0U) return LFM_AUDIO_ERR_FORMAT;

    const size_t D   = bb->d_model;
    const size_t FFN = bb->ffn_dim;
    const size_t NH  = (bb->n_heads > 0U) ? bb->n_heads : 16U;

    bb->x_cur       = (float *)lfm_arena_alloc(arena, D       * sizeof(float), LFM_CACHE_LINE);
    bb->x_norm      = (float *)lfm_arena_alloc(arena, D       * sizeof(float), LFM_CACHE_LINE);
    bb->bcx         = (float *)lfm_arena_alloc(arena, 3U * D  * sizeof(float), LFM_CACHE_LINE);
    bb->gated       = (float *)lfm_arena_alloc(arena, D       * sizeof(float), LFM_CACHE_LINE);
    bb->q_buf       = (float *)lfm_arena_alloc(arena, D       * sizeof(float), LFM_CACHE_LINE);
    bb->k_buf       = (float *)lfm_arena_alloc(arena, max_kvd * sizeof(float), LFM_CACHE_LINE);
    bb->v_buf       = (float *)lfm_arena_alloc(arena, max_kvd * sizeof(float), LFM_CACHE_LINE);
    bb->gate_logits = (float *)lfm_arena_alloc(arena, NH      * sizeof(float), LFM_CACHE_LINE);
    bb->attn_buf    = (float *)lfm_arena_alloc(arena, D       * sizeof(float), LFM_CACHE_LINE);
    bb->proj_buf    = (float *)lfm_arena_alloc(arena, D       * sizeof(float), LFM_CACHE_LINE);
    bb->ffn_gate    = (float *)lfm_arena_alloc(arena, FFN     * sizeof(float), LFM_CACHE_LINE);
    bb->ffn_up      = (float *)lfm_arena_alloc(arena, FFN     * sizeof(float), LFM_CACHE_LINE);

    if (!bb->x_cur || !bb->x_norm || !bb->bcx || !bb->gated || !bb->q_buf || !bb->k_buf ||
        !bb->v_buf || !bb->gate_logits || !bb->attn_buf || !bb->proj_buf || !bb->ffn_gate || !bb->ffn_up) {
        return LFM_AUDIO_ERR_NOMEM;
    }
    return LFM_AUDIO_OK;
}

/* Single-step forward on bb->x_cur[d_model] with conditional LM-head skip. */
static lfm_status_t bb_forward_one_hidden(lfm3_bb_ctx_t *bb, float *out_hidden, float *out_logits) {
    if (bb->pos >= bb->max_seq) return LFM_AUDIO_ERR_FULL;

    const uint32_t D     = bb->d_model;
    const float    eps   = bb->rms_eps;
    const float    scale = (bb->head_dim > 0U) ? (1.0f / sqrtf((float)bb->head_dim)) : 1.0f;

    for (uint32_t l = 0U; l < bb->n_layers; ++l) {
        const bb_layer_t *lw = &bb->layers[l];
        lfm_status_t st;

        ex_rmsnorm(bb->x_cur, lw->op_norm_w, D, eps, bb->x_norm);

        if (lw->is_shortconv) {
            if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->conv_in_w, NULL, bb->x_norm, 1U, bb->bcx)) != LFM_AUDIO_OK) return st;
            if ((st = lfm3_shortconv_step(&bb->conv_states[l],
                                          bb->bcx, bb->bcx + D, bb->bcx + (size_t)2U * D,
                                          lw->conv_dw_w, bb->gated)) != LFM_AUDIO_OK) return st;
            if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->conv_out_w, NULL, bb->gated, 1U, bb->proj_buf)) != LFM_AUDIO_OK) return st;
        } else {
            if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->wq, NULL, bb->x_norm, 1U, bb->q_buf)) != LFM_AUDIO_OK) return st;
            if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->wk, NULL, bb->x_norm, 1U, bb->k_buf)) != LFM_AUDIO_OK) return st;
            if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->wv, NULL, bb->x_norm, 1U, bb->v_buf)) != LFM_AUDIO_OK) return st;

            if (lw->q_norm_w) {
                for (uint32_t h = 0U; h < bb->n_heads; ++h) {
                    float *qh = bb->q_buf + (size_t)h * bb->head_dim;
                    ex_rmsnorm(qh, lw->q_norm_w, bb->head_dim, eps, qh);
                }
            }
            if (lw->k_norm_w) {
                for (uint32_t h = 0U; h < lw->n_kv_heads; ++h) {
                    float *kh = bb->k_buf + (size_t)h * bb->head_dim;
                    ex_rmsnorm(kh, lw->k_norm_w, bb->head_dim, eps, kh);
                }
            }

            float theta = lw->is_swa ? bb->rope_theta_swa : bb->rope_theta_full;
            if ((st = lfm3_rope_apply(bb->q_buf, bb->n_heads,    bb->head_dim, bb->rot_dim, bb->pos, theta)) != LFM_AUDIO_OK) return st;
            if ((st = lfm3_rope_apply(bb->k_buf, lw->n_kv_heads, bb->head_dim, bb->rot_dim, bb->pos, theta)) != LFM_AUDIO_OK) return st;
            if ((st = lfm3_swa_step(&bb->kv_caches[l], bb->q_buf, bb->k_buf, bb->v_buf, bb->n_heads, scale, bb->attn_buf)) != LFM_AUDIO_OK) return st;

            if (lw->has_attn_gate) {
                if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->attn_gate_w, NULL, bb->x_norm, 1U, bb->gate_logits)) != LFM_AUDIO_OK) return st;
                if ((st = lfm3_head_sigmoid_gate(bb->attn_buf, bb->gate_logits, bb->n_heads, bb->head_dim)) != LFM_AUDIO_OK) return st;
            }
            if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->wo, NULL, bb->attn_buf, 1U, bb->proj_buf)) != LFM_AUDIO_OK) return st;
        }

        ex_post_norm_add(bb->x_cur, bb->proj_buf, lw->post_attn_norm_w, D, eps, bb->x_norm);

        const uint32_t layer_ffn = lw->w_gate.ne[1];
        ex_rmsnorm(bb->x_cur, lw->ffn_norm_w, D, eps, bb->x_norm);
        if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->w_gate, NULL, bb->x_norm, 1U, bb->ffn_gate)) != LFM_AUDIO_OK) return st;
        if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->w_up,   NULL, bb->x_norm, 1U, bb->ffn_up))   != LFM_AUDIO_OK) return st;
        for (uint32_t i = 0U; i < layer_ffn; ++i) bb->ffn_gate[i] = ex_silu(bb->ffn_gate[i]) * bb->ffn_up[i];
        if ((st = lfm_gemm_f32_weight_mt(bb->tp, &lw->w_down, NULL, bb->ffn_gate, 1U, bb->proj_buf)) != LFM_AUDIO_OK) return st;

        ex_post_norm_add(bb->x_cur, bb->proj_buf, lw->post_ffn_norm_w, D, eps, bb->x_norm);
    }

    bb->pos++;
    bb->steps_run++;

    ex_rmsnorm(bb->x_cur, bb->final_norm_w, D, eps, bb->x_norm);
    if (out_hidden) {
        memcpy(out_hidden, bb->x_norm, (size_t)D * sizeof(float));
    }

    if (out_logits) {
        bb->lm_head_runs++;
        return lfm_gemm_f32_weight_mt(bb->tp, &bb->lm_head, NULL, bb->x_norm, 1U, out_logits);
    }
    bb->lm_head_skips++;
    return LFM_AUDIO_OK;
}

/* ==========================================================================
 * Section 2: Zero-Malloc lfm_backbone_vtbl_t Adapter Bridge
 * ========================================================================== */

static lfm_status_t bb_bridge_reset(void *bb_ctx) {
    lfm3_bb_ctx_t *bb = (lfm3_bb_ctx_t *)bb_ctx;
    if (!bb) return LFM_AUDIO_ERR_INVAL;
    for (uint32_t l = 0U; l < bb->n_layers; ++l) {
        if (bb->layers[l].is_shortconv) lfm3_shortconv_reset(&bb->conv_states[l]);
        else                            lfm3_swa_kv_reset(&bb->kv_caches[l]);
    }
    bb->pos = 0U;
    return LFM_AUDIO_OK;
}

static lfm_status_t bb_bridge_forward_token(void     *bb_ctx,
                                            uint32_t  token_id,
                                            float    *out_hidden,
                                            float    *out_logits) {
    lfm3_bb_ctx_t *bb = (lfm3_bb_ctx_t *)bb_ctx;
    if (!bb || token_id >= bb->vocab_size) return LFM_AUDIO_ERR_INVAL;

    memset(bb->x_cur, 0, (size_t)bb->d_model * sizeof(float));
    lfm_status_t st = lfm_embed_add_row(&bb->tok_embd, token_id, bb->x_cur, bb->d_model);
    if (st != LFM_AUDIO_OK) return st;

    return bb_forward_one_hidden(bb, out_hidden, out_logits);
}

static lfm_status_t bb_bridge_forward_embd(void        *bb_ctx,
                                           const float *embd,
                                           uint32_t     n_tokens,
                                           float       *out_hidden,
                                           float       *out_logits) {
    lfm3_bb_ctx_t *bb = (lfm3_bb_ctx_t *)bb_ctx;
    if (!bb || (n_tokens > 0U && !embd)) return LFM_AUDIO_ERR_INVAL;

    for (uint32_t t = 0U; t < n_tokens; ++t) {
        bool is_last = (t + 1U == n_tokens);
        memcpy(bb->x_cur, embd + (size_t)t * (size_t)bb->d_model, (size_t)bb->d_model * sizeof(float));

        lfm_status_t st = bb_forward_one_hidden(bb,
                                                is_last ? out_hidden : NULL,
                                                is_last ? out_logits : NULL);
        if (st != LFM_AUDIO_OK) return st;
    }
    return LFM_AUDIO_OK;
}

static const lfm_backbone_vtbl_t g_lfm3_bb_vtbl = {
    .reset         = bb_bridge_reset,
    .forward_token = bb_bridge_forward_token,
    .forward_embd  = bb_bridge_forward_embd
};

#ifndef LFM3_BB_NO_MAIN
/* ==========================================================================
 * Section 3: Streaming S2S Observer Callbacks & Complete End-to-End Driver
 * ========================================================================== */

static void on_stream_text(void *user_ctx, uint32_t token_id) {
    (void)user_ctx;
    printf("[TEXT ] tok=%u\n", token_id);
}

static void on_stream_audio(void *user_ctx, const uint16_t codes[LFM3_FSQ_CODEBOOKS], bool is_eos) {
    uint32_t *frame_cnt = (uint32_t *)user_ctx;
    if (is_eos) {
        printf("[AUDIO] <AUDIO_EOS> after %u frames\n", *frame_cnt);
    } else {
        (*frame_cnt)++;
        printf("[AUDIO] frame #%u codes=[%u,%u,%u,...,%u]\n",
               *frame_cnt, codes[0], codes[1], codes[2], codes[11]);
    }
}

int main(int argc, char **argv) {
    const char      *bb_path   = NULL;
    const char      *mm_path   = NULL;
    uint32_t         max_steps = 48U;
    lfm_audio_mode_t mode      = LFM_MODE_S2S;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--backbone") == 0 && i + 1 < argc) {
            bb_path = argv[++i];
        } else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) {
            mm_path = argv[++i];
        } else if (strcmp(argv[i], "--max-steps") == 0 && i + 1 < argc) {
            max_steps = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "asr") == 0)      mode = LFM_MODE_ASR;
            else if (strcmp(m, "tts") == 0) mode = LFM_MODE_TTS;
            else                            mode = LFM_MODE_S2S;
        }
    }

    if (!bb_path || !mm_path) {
        printf("Usage: %s --backbone <LFM3-Audio-2B.gguf> --mmproj <mmproj.gguf> "
               "[--mode s2s|asr|tts] [--max-steps 48]\n", argv[0]);
        return 1;
    }

    lfm_dual_gguf_t dual = {0};
    if (lfm_dual_gguf_open(&dual, bb_path, mm_path) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: failed to open backbone/mmproj GGUF files\n");
        return 1;
    }

    lfm_arena_t bb_arena = {0}, s2s_arena = {0};
    if (!ex_arena_mmap(&bb_arena, 128U * 1024U * 1024U) ||
        !ex_arena_mmap(&s2s_arena, 8U  * 1024U * 1024U)) {
        ex_arena_unmap(&bb_arena);
        lfm_dual_gguf_close(&dual);
        return 1;
    }

    char bb_rp_path[512], mm_rp_path[512];
    (void)snprintf(bb_rp_path, sizeof(bb_rp_path), "%s.rpack", bb_path);
    (void)snprintf(mm_rp_path, sizeof(mm_rp_path), "%s.rpack", mm_path);

    lfm_rpack_t bb_rp = { .fd = -1 }, mm_rp = { .fd = -1 };
    const lfm_rpack_t *bb_rp_ptr =
        (lfm_rpack_open(&bb_rp, &bb_arena, bb_rp_path, &dual.backbone, false) == LFM_AUDIO_OK)
            ? &bb_rp : NULL;
    const lfm_rpack_t *mm_rp_ptr =
        (lfm_rpack_open(&mm_rp, &bb_arena, mm_rp_path, &dual.mmproj, false) == LFM_AUDIO_OK)
            ? &mm_rp : NULL;

    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = {
        .n_backbone_threads = 0U,
        .spin_us            = 80U,
        .pin_prime_cores    = true
    };
    lfm_cpu_governor_t gov = {0};
    (void)lfm_cpu_gov_discover(&gov);
    sched.n_backbone_threads = lfm_cpu_gov_clamp_threads(&gov, 0U);

    if (lfm_rt_pipeline_init(&rt_pipe, &dual, &sched) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_rt_pipeline_init failed\n");
        goto cleanup;
    }

    lfm_threadpool_t tp;
    lfm_tp_cfg_t tp_cfg = { .n_threads = 0U, .spin_us = 80U, .pin_cores = false, .reserve_core0 = true };
    if (lfm_tp_init(&tp, &rt_pipe.arena_bb, &tp_cfg) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_tp_init failed\n");
        goto cleanup_pipe;
    }

    lfm_audio_enc_cfg_t ecfg = {0};
    (void)lfm_audio_enc_init_lfm3(&rt_pipe.enc, &rt_pipe.arena_enc, &dual, mm_rp_ptr, &ecfg);

    lfm_depth_cfg_t dcfg = {
        .n_layers = LFM3_DEPTH_LAYERS, .end_audio_code = LFM3_AUDIO_EOS_CODE,
        .reveal_schedule = {4U, 4U, 4U}
    };
    if (lfm_depth_init(&rt_pipe.depth, &rt_pipe.arena_depth, &dual, mm_rp_ptr, &dcfg) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_depth_init failed\n");
        goto cleanup_tp;
    }

    lfm_vocoder_cfg_t vcfg = {0};
    (void)lfm_vocoder_init(&rt_pipe.vocoder, &rt_pipe.arena_voc, &dual, mm_rp_ptr, &vcfg);

    lfm3_bb_ctx_t bb;
    if (bb_init_from_gguf(&bb, &bb_arena, &dual.backbone, bb_rp_ptr, 512U) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: bb_init_from_gguf failed\n");
        goto cleanup_tp;
    }
    bb.tp = &tp;
    (void)lfm_rt_bind_threadpool(&rt_pipe, &tp);

    lfm_backbone_adapter_t bb_adapter = {
        .vtbl            = &g_lfm3_bb_vtbl,
        .ctx             = &bb,
        .backbone_dim    = bb.d_model,
        .text_vocab_size = bb.vocab_size
    };

    uint32_t audio_frames = 0U;
    lfm_s2s_cfg_t s2s_cfg = {
        .tok_text_end         = LFM3_TOK_TEXT_END,
        .tok_im_end           = bb.eos_token_id,
        .code_audio_end       = LFM3_AUDIO_EOS_CODE,
        .text_temperature     = 0.0f,
        .audio_temperature    = 0.0f,
        .max_prefill_batch    = 8U,
        .backpressure_wait_us = 1000U,
        .on_text_token        = on_stream_text,
        .on_audio_frame       = on_stream_audio,
        .cb_user_ctx          = &audio_frames
    };

    lfm_s2s_engine_t s2s;
    if (lfm_s2s_engine_init(&s2s, &s2s_arena, &rt_pipe, &rt_pipe.depth, &bb_adapter, &s2s_cfg) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_s2s_engine_init failed\n");
        goto cleanup_bind;
    }

    if (lfm_rt_pipeline_start(&rt_pipe, mode) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_rt_pipeline_start failed\n");
        goto cleanup_bind;
    }

    /* Inject synthetic 80ms PCM frame on ASR/S2S modes or run prompt tokens directly */
    const uint32_t prompt_tokens[4] = { 124894U, 124899U, 5922U, 124900U };
    uint32_t ingested = 0U, steps = 0U;

    uint64_t t0 = ex_now_ns();
    (void)lfm_s2s_turn_begin(&s2s, mode, prompt_tokens, 4U);
    (void)lfm_s2s_ingest_audio(&s2s, 64U, &ingested);
    (void)lfm_s2s_run_turn(&s2s, max_steps, NULL, &steps);
    uint64_t t1 = ex_now_ns();

    printf("\n=== Standalone Zero-Malloc S2S Bridge Summary ===\n");
    printf("  Layers: %u | Hidden: %u | Vocab: %u | EOS: %u | PoolThreads: %u\n",
           bb.n_layers, bb.d_model, bb.vocab_size, bb.eos_token_id, tp.n_threads);
    printf("  Steps: %u | TextToks: %llu | AudioFrames: %llu | Elapsed: %.2f ms\n",
           steps,
           (unsigned long long)s2s.stats.text_tokens_emitted,
           (unsigned long long)s2s.stats.audio_frames_emitted,
           (double)(t1 - t0) * 1e-6);
    printf("  Backbone LM-Head: %llu computed | %llu SKIPPED (out_logits == NULL)\n",
           (unsigned long long)bb.lm_head_runs,
           (unsigned long long)bb.lm_head_skips);

    lfm_rt_pipeline_stop(&rt_pipe);

cleanup_bind:
    bb.tp = NULL;
    (void)lfm_rt_bind_threadpool(&rt_pipe, NULL);
cleanup_tp:
    lfm_tp_destroy(&tp);
cleanup_pipe:
    lfm_rt_pipeline_destroy(&rt_pipe);
cleanup:
    lfm_rpack_close(&mm_rp);
    lfm_rpack_close(&bb_rp);
    ex_arena_unmap(&s2s_arena);
    ex_arena_unmap(&bb_arena);
    lfm_dual_gguf_close(&dual);
    return 0;
}
#endif /* LFM3_BB_NO_MAIN */
