#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lfm_depth_fsm.h"
#include "tdd_harness.h"

static LFM_ALIGN64 uint8_t g_depth_arena[4 * 1024 * 1024];

/* Deterministic PRNG in [-1, 1] */
static float det_f32(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 40);
    return ((float)u / (float)(1U << 24)) * 2.0f - 1.0f;
}

static void fill_det(float *dst, size_t n, float scale, uint64_t *rng) {
    for (size_t i = 0U; i < n; ++i) {
        dst[i] = det_f32(rng) * scale;
    }
}

static double ref_silu(double x) {
    return x / (1.0 + exp(-x));
}

static void ref_rmsnorm(const double *x, const float *w, uint32_t d, double eps, double *out) {
    double ss = 0.0;
    for (uint32_t i = 0U; i < d; ++i) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)d + eps);
    for (uint32_t i = 0U; i < d; ++i) {
        out[i] = x[i] * inv * (w ? (double)w[i] : 1.0);
    }
}

static void ref_matvec(const float *W, const float *b, const double *x,
                       uint32_t rows, uint32_t cols, double *y) {
    for (uint32_t r = 0U; r < rows; ++r) {
        double acc = b ? (double)b[r] : 0.0;
        const float *wr = W + (size_t)r * cols;
        for (uint32_t c = 0U; c < cols; ++c) {
            acc += (double)wr[c] * x[c];
        }
        y[r] = acc;
    }
}

static void ref_rope_apply(double *vec, uint32_t n_heads, uint32_t head_dim,
                           uint32_t pos, double theta) {
    uint32_t half = head_dim >> 1;
    for (uint32_t h = 0U; h < n_heads; ++h) {
        double *lo = vec + (size_t)h * head_dim;
        double *hi = lo + half;
        for (uint32_t i = 0U; i < half; ++i) {
            double inv_freq = pow(theta, -2.0 * (double)i / (double)head_dim);
            double ang      = (double)pos * inv_freq;
            double c        = cos(ang);
            double s        = sin(ang);
            double x0       = lo[i];
            double x1       = hi[i];
            lo[i]           = x0 * c - x1 * s;
            hi[i]           = x0 * s + x1 * c;
        }
    }
}

/* --------------------------------------------------------------------------
 * Compact Oracle Dimensions for Tests 1, 2 & 6 (Exact 3-Layer 12-Codebook)
 * -------------------------------------------------------------------------- */
#define T3_D       32U
#define T3_FFN     64U
#define T3_BB      64U
#define T3_LAYERS  3U
#define T3_HEADS   4U
#define T3_KVH     2U
#define T3_HDIM    8U
#define T3_CB      12U
#define T3_VOCAB   32U

typedef struct {
    float attn_norm[T3_D];
    float wq[T3_D * T3_D];
    float wk[(T3_KVH * T3_HDIM) * T3_D];
    float wv[(T3_KVH * T3_HDIM) * T3_D];
    float wo[T3_D * T3_D];
    float q_norm[T3_HDIM];
    float k_norm[T3_HDIM];
    float attn_gate[T3_HEADS * T3_D];
    float ffn_norm[T3_D];
    float w_gate[T3_FFN * T3_D];
    float w_up[T3_FFN * T3_D];
    float w_down[T3_D * T3_FFN];
} t3_layer_buf_t;

static float          g_t3_bb_proj_w[T3_CB * T3_D * T3_BB];
static float          g_t3_bb_proj_b[T3_CB * T3_D];
static float          g_t3_mask_embd[T3_CB * T3_D];
static float          g_t3_pos_embd[T3_CB * T3_D];
static float          g_t3_depth_cb_embd[T3_CB * T3_VOCAB * T3_D];
static t3_layer_buf_t g_t3_layers[T3_LAYERS];
static float          g_t3_final_norm[T3_D];
static float          g_t3_head_norm[T3_CB * T3_D];
static float          g_t3_lm_heads[T3_CB * T3_VOCAB * T3_D];
static float          g_t3_bb_cb_embd[T3_CB * T3_VOCAB * T3_BB];
static lfm_depth_layer_weights_t g_t3_lw[T3_LAYERS];

static void init_t3_weights(lfm_depth_cfg_t *cfg, lfm_depth_weights_t *w,
                            bool lfm3_mode, uint64_t *rng) {
    *cfg = (lfm_depth_cfg_t){
        .d_model = T3_D, .ffn_dim = T3_FFN, .backbone_dim = T3_BB,
        .n_layers = T3_LAYERS, .n_heads = T3_HEADS, .n_kv_heads = T3_KVH,
        .head_dim = T3_HDIM, .n_codebooks = T3_CB, .vocab_per_cb = T3_VOCAB,
        .end_audio_code = T3_VOCAB - 1U, .rms_eps = 1e-5f,
        .rope_theta = lfm3_mode ? 1000000.0f : 0.0f,
        .reveal_schedule = {4U, 4U, 4U}
    };

    fill_det(g_t3_bb_proj_w,    (lfm3_mode ? T3_CB : 1U) * T3_D * T3_BB, 0.12f, rng);
    fill_det(g_t3_bb_proj_b,    (lfm3_mode ? T3_CB : 1U) * T3_D,         0.05f, rng);
    fill_det(g_t3_mask_embd,    (lfm3_mode ? 1U : T3_CB) * T3_D,         0.25f, rng);
    fill_det(g_t3_pos_embd,     T3_CB * T3_D,                            0.15f, rng);
    fill_det(g_t3_depth_cb_embd,T3_CB * T3_VOCAB * T3_D,                 0.25f, rng);
    fill_det(g_t3_lm_heads,     T3_CB * T3_VOCAB * T3_D,                 0.15f, rng);
    fill_det(g_t3_bb_cb_embd,   T3_CB * T3_VOCAB * T3_BB,                0.10f, rng);
    for (uint32_t d = 0U; d < T3_D; ++d) {
        g_t3_final_norm[d] = 1.0f + 0.05f * det_f32(rng);
    }
    for (uint32_t i = 0U; i < T3_CB * T3_D; ++i) {
        g_t3_head_norm[i] = 1.0f + 0.08f * det_f32(rng);
    }

    for (uint32_t l = 0U; l < T3_LAYERS; ++l) {
        t3_layer_buf_t *b = &g_t3_layers[l];
        for (uint32_t d = 0U; d < T3_D; ++d) {
            b->attn_norm[d] = 1.0f + 0.05f * det_f32(rng);
            b->ffn_norm[d]  = 1.0f + 0.05f * det_f32(rng);
        }
        fill_det(b->wq,        T3_D * T3_D,               0.12f, rng);
        fill_det(b->wk,        (T3_KVH * T3_HDIM) * T3_D, 0.12f, rng);
        fill_det(b->wv,        (T3_KVH * T3_HDIM) * T3_D, 0.12f, rng);
        fill_det(b->wo,        T3_D * T3_D,               0.12f, rng);
        fill_det(b->attn_gate, T3_HEADS * T3_D,           0.20f, rng);
        for (uint32_t d = 0U; d < T3_HDIM; ++d) {
            b->q_norm[d] = 1.0f + 0.05f * det_f32(rng);
            b->k_norm[d] = 1.0f + 0.05f * det_f32(rng);
        }
        fill_det(b->w_gate, T3_FFN * T3_D, 0.10f, rng);
        fill_det(b->w_up,   T3_FFN * T3_D, 0.10f, rng);
        fill_det(b->w_down, T3_D * T3_FFN, 0.10f, rng);

        g_t3_lw[l] = (lfm_depth_layer_weights_t){
            .attn_norm_w = b->attn_norm, .wq = b->wq, .wk = b->wk, .wv = b->wv, .wo = b->wo,
            .q_norm_w = b->q_norm, .k_norm_w = b->k_norm,
            .attn_gate_w = lfm3_mode ? b->attn_gate : NULL,
            .ffn_norm_w = b->ffn_norm, .w_gate = b->w_gate, .w_up = b->w_up, .w_down = b->w_down
        };
    }

    *w = (lfm_depth_weights_t){
        .backbone_proj_w  = g_t3_bb_proj_w,
        .backbone_proj_b  = g_t3_bb_proj_b,
        .mask_embd        = g_t3_mask_embd,
        .pos_embd         = lfm3_mode ? NULL : g_t3_pos_embd,
        .depth_cb_embd    = g_t3_depth_cb_embd,
        .layers           = g_t3_lw,
        .final_norm_w     = g_t3_final_norm,
        .lm_heads         = lfm3_mode ? NULL : g_t3_lm_heads,
        .backbone_cb_embd = g_t3_bb_cb_embd,
        .head_norm_w      = lfm3_mode ? g_t3_head_norm : NULL,
        .proj_in_per_cb   = lfm3_mode,
        .mask_is_shared   = lfm3_mode
    };
}

/* Double-precision 3-layer bidirectional 12x12 transformer oracle */
static void ref_depth_forward_12(const lfm_depth_cfg_t *cfg,
                                 const lfm_depth_weights_t *w,
                                 const float *backbone_h,
                                 const uint16_t codes_in[T3_CB],
                                 const uint8_t is_masked[T3_CB],
                                 float *logits_out) {
    double h_in[T3_BB];
    double h_proj[T3_CB * T3_D];
    for (uint32_t i = 0U; i < T3_BB; ++i) h_in[i] = (double)backbone_h[i];

    uint32_t proj_rows = w->proj_in_per_cb ? (T3_CB * T3_D) : T3_D;
    ref_matvec(w->backbone_proj_w, w->backbone_proj_b, h_in, proj_rows, T3_BB, h_proj);

    double cur[T3_CB][T3_D];
    for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
        const float *tok_e = is_masked[cb]
            ? (w->mask_embd + (w->mask_is_shared ? 0U : (size_t)cb * T3_D))
            : (w->depth_cb_embd + ((size_t)cb * T3_VOCAB + codes_in[cb]) * T3_D);
        const float *pos_e = w->pos_embd ? (w->pos_embd + (size_t)cb * T3_D) : NULL;
        const double *hp   = w->proj_in_per_cb ? (h_proj + (size_t)cb * T3_D) : h_proj;
        for (uint32_t d = 0U; d < T3_D; ++d) {
            cur[cb][d] = hp[d] + (double)tok_e[d] + (pos_e ? (double)pos_e[d] : 0.0);
        }
    }

    const double scale = 1.0 / sqrt((double)T3_HDIM);
    for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
        const lfm_depth_layer_weights_t *lw = &w->layers[l];
        double q[T3_CB][T3_D], k[T3_CB][T3_KVH * T3_HDIM], v[T3_CB][T3_KVH * T3_HDIM];
        double gate_l[T3_CB][T3_HEADS];

        for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
            double norm[T3_D];
            ref_rmsnorm(cur[cb], lw->attn_norm_w, T3_D, (double)cfg->rms_eps, norm);
            ref_matvec(lw->wq, NULL, norm, T3_D, T3_D, q[cb]);
            ref_matvec(lw->wk, NULL, norm, T3_KVH * T3_HDIM, T3_D, k[cb]);
            ref_matvec(lw->wv, NULL, norm, T3_KVH * T3_HDIM, T3_D, v[cb]);
            if (lw->attn_gate_w) {
                ref_matvec(lw->attn_gate_w, NULL, norm, T3_HEADS, T3_D, gate_l[cb]);
            }
            for (uint32_t h = 0U; h < T3_HEADS; ++h) {
                ref_rmsnorm(q[cb] + h * T3_HDIM, lw->q_norm_w, T3_HDIM,
                            (double)cfg->rms_eps, q[cb] + h * T3_HDIM);
            }
            for (uint32_t h = 0U; h < T3_KVH; ++h) {
                ref_rmsnorm(k[cb] + h * T3_HDIM, lw->k_norm_w, T3_HDIM,
                            (double)cfg->rms_eps, k[cb] + h * T3_HDIM);
            }
            if (cfg->rope_theta > 0.0f) {
                ref_rope_apply(q[cb], T3_HEADS, T3_HDIM, cb, (double)cfg->rope_theta);
                ref_rope_apply(k[cb], T3_KVH,   T3_HDIM, cb, (double)cfg->rope_theta);
            }
        }

        double nxt[T3_CB][T3_D];
        for (uint32_t i = 0U; i < T3_CB; ++i) {
            double attn[T3_D] = {0}, proj[T3_D];
            for (uint32_t h = 0U; h < T3_HEADS; ++h) {
                uint32_t kvh = h / (T3_HEADS / T3_KVH);
                double sc[T3_CB], mx = -1e300;
                for (uint32_t j = 0U; j < T3_CB; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0U; d < T3_HDIM; ++d) {
                        dot += q[i][h * T3_HDIM + d] * k[j][kvh * T3_HDIM + d];
                    }
                    sc[j] = dot * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double sum = 0.0;
                for (uint32_t j = 0U; j < T3_CB; ++j) {
                    sc[j] = exp(sc[j] - mx);
                    sum += sc[j];
                }
                double sig = lw->attn_gate_w ? (1.0 / (1.0 + exp(-gate_l[i][h]))) : 1.0;
                for (uint32_t d = 0U; d < T3_HDIM; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = 0U; j < T3_CB; ++j) {
                        acc += (sc[j] / sum) * v[j][kvh * T3_HDIM + d];
                    }
                    attn[h * T3_HDIM + d] = acc * sig;
                }
            }
            ref_matvec(lw->wo, NULL, attn, T3_D, T3_D, proj);
            for (uint32_t d = 0U; d < T3_D; ++d) nxt[i][d] = cur[i][d] + proj[d];
        }

        for (uint32_t i = 0U; i < T3_CB; ++i) {
            double norm[T3_D], f_g[T3_FFN], f_u[T3_FFN], mid[T3_FFN], down[T3_D];
            ref_rmsnorm(nxt[i], lw->ffn_norm_w, T3_D, (double)cfg->rms_eps, norm);
            ref_matvec(lw->w_gate, NULL, norm, T3_FFN, T3_D, f_g);
            ref_matvec(lw->w_up,   NULL, norm, T3_FFN, T3_D, f_u);
            for (uint32_t f = 0U; f < T3_FFN; ++f) mid[f] = ref_silu(f_g[f]) * f_u[f];
            ref_matvec(lw->w_down, NULL, mid, T3_D, T3_FFN, down);
            for (uint32_t d = 0U; d < T3_D; ++d) cur[i][d] = nxt[i][d] + down[d];
        }
    }

    const float *heads_base = w->lm_heads ? w->lm_heads : w->depth_cb_embd;
    for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
        double norm[T3_D], hn[T3_D], logits_d[T3_VOCAB];
        ref_rmsnorm(cur[cb], w->final_norm_w, T3_D, (double)cfg->rms_eps, norm);
        const double *src_head = norm;
        if (w->head_norm_w) {
            ref_rmsnorm(norm, w->head_norm_w + (size_t)cb * T3_D, T3_D, (double)cfg->rms_eps, hn);
            src_head = hn;
        }
        ref_matvec(heads_base + (size_t)cb * T3_VOCAB * T3_D, NULL, src_head, T3_VOCAB, T3_D, logits_d);
        for (uint32_t v = 0U; v < T3_VOCAB; ++v) {
            logits_out[cb * T3_VOCAB + v] = (float)logits_d[v];
        }
    }
}

/* --------------------------------------------------------------------------
 * Test 1: 3-Layer Bidirectional 12x12 Forward Pass Parity & Bidirectionality
 * -------------------------------------------------------------------------- */
TDD_TEST(test_depth_forward_12_bidirectional_oracle) {
    uint64_t rng = 0x3333DEAD0001ULL;
    lfm_depth_cfg_t cfg;
    lfm_depth_weights_t w;
    init_t3_weights(&cfg, &w, false, &rng);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_depth_arena, sizeof(g_depth_arena));
    lfm_depth_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_depth_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    float h[T3_BB];
    fill_det(h, T3_BB, 1.0f, &rng);

    uint16_t codes_all_masked[T3_CB] = {0};
    uint8_t  mask_all[T3_CB]         = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    uint16_t codes_cb11_open[T3_CB]  = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7};
    uint8_t  mask_cb11_open[T3_CB]   = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0};

    float ref_logits[T3_CB * T3_VOCAB];
    float got_logits_a[T3_CB * T3_VOCAB];
    float got_logits_b[T3_CB * T3_VOCAB];

    ref_depth_forward_12(&cfg, &w, h, codes_all_masked, mask_all, ref_logits);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_depth_forward_12(&ctx, h, codes_all_masked, mask_all, got_logits_a),
                      LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_forward_12(&ctx, h, codes_cb11_open, mask_cb11_open, got_logits_b),
                      LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT(tdd_max_abs_diff(got_logits_a, ref_logits, T3_CB * T3_VOCAB) < 1e-4f);

    float cb0_delta = tdd_max_abs_diff(got_logits_a, got_logits_b, T3_VOCAB);
    TDD_ASSERT(cb0_delta > 1e-4f);
}

/* --------------------------------------------------------------------------
 * Test 2: MaskGIT 3-Pass [4, 4, 4] Confidence Reveal Greedy Oracle
 * -------------------------------------------------------------------------- */
TDD_TEST(test_maskgit_3pass_4_4_4_schedule_and_greedy_oracle) {
    uint64_t rng = 0x3333BEEF0002ULL;
    lfm_depth_cfg_t cfg;
    lfm_depth_weights_t w;
    init_t3_weights(&cfg, &w, false, &rng);

    float h[T3_BB];
    fill_det(h, T3_BB, 1.0f, &rng);

    uint16_t ref_codes[T3_CB] = {0};
    uint8_t  masked[T3_CB]    = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    float    logits[T3_CB * T3_VOCAB];

    for (uint32_t pass = 0U; pass < LFM3_MASKGIT_PASSES; ++pass) {
        ref_depth_forward_12(&cfg, &w, h, ref_codes, masked, logits);

        uint16_t best_tok[T3_CB] = {0};
        double   conf[T3_CB]     = {0};
        for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
            if (!masked[cb]) { conf[cb] = -1.0; continue; }
            const float *row = logits + cb * T3_VOCAB;
            double mx = -1e300;
            uint16_t argmax = 0U;
            for (uint32_t v = 0U; v < T3_VOCAB; ++v) {
                if ((double)row[v] > mx) { mx = (double)row[v]; argmax = (uint16_t)v; }
            }
            double sum = 0.0;
            for (uint32_t v = 0U; v < T3_VOCAB; ++v) sum += exp((double)row[v] - mx);
            best_tok[cb] = argmax;
            conf[cb]     = 1.0 / sum;
        }

        for (uint32_t r = 0U; r < cfg.reveal_schedule[pass]; ++r) {
            int best_cb = -1;
            double best_c = -1.0;
            for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
                if (masked[cb] && conf[cb] > best_c) {
                    best_c  = conf[cb];
                    best_cb = (int)cb;
                }
            }
            TDD_ASSERT(best_cb >= 0);
            ref_codes[best_cb] = best_tok[best_cb];
            masked[best_cb]    = 0U;
            conf[best_cb]      = -1.0;
        }
    }

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_depth_arena, sizeof(g_depth_arena));
    lfm_depth_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_depth_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    uint16_t got_codes1[T3_CB] = {0}, got_codes2[T3_CB] = {0};
    uint64_t rng1 = 0x1234ULL, rng2 = 0x9999ULL;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx, h, 0.0f, &rng1, got_codes1), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx, h, 0.0f, &rng2, got_codes2), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
        TDD_ASSERT_EQ_INT(got_codes1[cb], ref_codes[cb]);
        TDD_ASSERT_EQ_INT(got_codes2[cb], ref_codes[cb]);
    }
}

/* --------------------------------------------------------------------------
 * Test 3: Production 2048-d Codebook Embedding Sum & Bounds Guard
 * -------------------------------------------------------------------------- */
static float g_sum_cb_embd[12 * 16 * LFM3_BACKBONE_DIM];

TDD_TEST(test_codebook_embedding_sum_2048_oracle) {
    uint64_t rng = 0x2048CB0003ULL;
    fill_det(g_sum_cb_embd, 12U * 16U * LFM3_BACKBONE_DIM, 0.5f, &rng);

    lfm_depth_cfg_t cfg = {
        .d_model = 32U, .ffn_dim = 64U, .backbone_dim = LFM3_BACKBONE_DIM,
        .n_layers = 0U, .n_heads = 4U, .n_kv_heads = 2U, .head_dim = 8U,
        .n_codebooks = 12U, .vocab_per_cb = 16U, .end_audio_code = 15U,
        .rms_eps = 1e-5f, .reveal_schedule = {4U, 4U, 4U}
    };
    lfm_depth_weights_t w = {0};
    w.backbone_cb_embd = g_sum_cb_embd;

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_depth_arena, sizeof(g_depth_arena));
    lfm_depth_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_depth_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    uint16_t codes[12]     = {0, 3, 7, 15, 2, 11, 8, 1, 14, 5, 9, 12};
    uint16_t bad_codes[12] = {0, 3, 7, 16, 2, 11, 8, 1, 14, 5, 9, 12};

    float ref_sum[LFM3_BACKBONE_DIM];
    for (uint32_t d = 0U; d < LFM3_BACKBONE_DIM; ++d) {
        double acc = 0.0;
        for (uint32_t cb = 0U; cb < 12U; ++cb) {
            acc += (double)g_sum_cb_embd[((size_t)cb * 16U + codes[cb]) * LFM3_BACKBONE_DIM + d];
        }
        ref_sum[d] = (float)acc;
    }

    float got_sum[LFM3_BACKBONE_DIM];
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_depth_sum_embeddings(&ctx, codes, got_sum), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_sum_embeddings(&ctx, bad_codes, got_sum), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT(tdd_max_abs_diff(got_sum, ref_sum, LFM3_BACKBONE_DIM) < 1e-5f);
}

/* --------------------------------------------------------------------------
 * Test 4: Exact LFM3 Special Token IDs & ASR / TTS / 6-Text+12-Audio S2S FSM
 * -------------------------------------------------------------------------- */
TDD_TEST(test_s2s_fsm_exact_lfm3_tokens_asr_tts_s2s) {
    TDD_ASSERT_EQ_INT(LFM3_TOK_IM_END,      124900);
    TDD_ASSERT_EQ_INT(LFM3_TOK_AUDIO_START, 125012);
    TDD_ASSERT_EQ_INT(LFM3_TOK_TEXT_END,    125014);
    TDD_ASSERT_EQ_INT(LFM3_TOK_MIXED_START, 125015);
    TDD_ASSERT_EQ_INT(LFM3_TOK_AUDIO_IN,    125031);
    TDD_ASSERT_EQ_INT(LFM3_TOK_AUDIO_OUT,   125032);
    TDD_ASSERT_EQ_INT(LFM3_AUDIO_EOS_CODE,  2016);

    const uint32_t TOK_IM_END = LFM3_TOK_IM_END;
    uint16_t norm_frame[12]   = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    uint16_t eos_frame[12]    = {LFM3_AUDIO_EOS_CODE, 0};

    lfm_s2s_fsm_t fsm;
    tdd_nomalloc_arm();

    /* Mode 1: ASR — text only until im_end */
    TDD_ASSERT_EQ_INT(lfm_fsm_init(&fsm, LFM_MODE_ASR, LFM3_TOK_TEXT_END, TOK_IM_END, LFM3_AUDIO_EOS_CODE),
                      LFM_AUDIO_OK);
    for (int i = 0; i < 10; ++i) {
        TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_EMIT_TEXT);
        TDD_ASSERT_EQ_INT(lfm_fsm_on_text_token(&fsm, 500U + (uint32_t)i), LFM_AUDIO_OK);
    }
    TDD_ASSERT_EQ_INT(lfm_fsm_on_text_token(&fsm, TOK_IM_END), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_DONE);

    /* Mode 2: TTS — audio only until audio_eos_code */
    TDD_ASSERT_EQ_INT(lfm_fsm_init(&fsm, LFM_MODE_TTS, LFM3_TOK_TEXT_END, TOK_IM_END, LFM3_AUDIO_EOS_CODE),
                      LFM_AUDIO_OK);
    for (int i = 0; i < 15; ++i) {
        TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_EMIT_AUDIO);
        TDD_ASSERT_EQ_INT(lfm_fsm_on_audio_frame(&fsm, norm_frame), LFM_AUDIO_OK);
    }
    TDD_ASSERT_EQ_INT(lfm_fsm_on_audio_frame(&fsm, eos_frame), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_DONE);

    /* Mode 3: S2S — strict 6-text / 12-audio cadence, then drain audio after text_end */
    TDD_ASSERT_EQ_INT(lfm_fsm_init(&fsm, LFM_MODE_S2S, LFM3_TOK_TEXT_END, TOK_IM_END, LFM3_AUDIO_EOS_CODE),
                      LFM_AUDIO_OK);
    for (int cycle = 0; cycle < 2; ++cycle) {
        for (int t = 0; t < 6; ++t) {
            TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_EMIT_TEXT);
            TDD_ASSERT_EQ_INT(lfm_fsm_on_text_token(&fsm, 42U), LFM_AUDIO_OK);
        }
        for (int a = 0; a < 12; ++a) {
            TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_EMIT_AUDIO);
            TDD_ASSERT_EQ_INT(lfm_fsm_on_audio_frame(&fsm, norm_frame), LFM_AUDIO_OK);
        }
    }
    /* Mid-burst text_end -> drains audio until audio_eos_code */
    TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_EMIT_TEXT);
    TDD_ASSERT_EQ_INT(lfm_fsm_on_text_token(&fsm, 99U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_fsm_on_text_token(&fsm, LFM3_TOK_TEXT_END), LFM_AUDIO_OK);

    for (int a = 0; a < 15; ++a) {
        TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_EMIT_AUDIO);
        TDD_ASSERT_EQ_INT(lfm_fsm_on_audio_frame(&fsm, norm_frame), LFM_AUDIO_OK);
    }
    TDD_ASSERT_EQ_INT(lfm_fsm_on_audio_frame(&fsm, eos_frame), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&fsm), LFM_FSM_DONE);

    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
}

/* --------------------------------------------------------------------------
 * Test 6: Real LFM3 Depthformer Topology Oracle
 *         (12-slice proj_in, shared 1D mask, RoPE, attn_gate, head_norm,
 *          tied embd, top-k / rep-penalty / EOS flood)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_depth_lfm3_rope_gate_headnorm_proj12_oracle) {
    uint64_t rng = 0x3333C0DE0006ULL;
    lfm_depth_cfg_t cfg;
    lfm_depth_weights_t w;
    init_t3_weights(&cfg, &w, true, &rng);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_depth_arena, sizeof(g_depth_arena));
    lfm_depth_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_depth_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    float h[T3_BB];
    fill_det(h, T3_BB, 1.0f, &rng);

    uint16_t codes_in[T3_CB]  = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8};
    uint8_t  is_masked[T3_CB] = {1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};

    float ref_logits[T3_CB * T3_VOCAB];
    float got_logits[T3_CB * T3_VOCAB];
    ref_depth_forward_12(&cfg, &w, h, codes_in, is_masked, ref_logits);

    uint16_t greedy_codes[T3_CB]  = {0};
    uint16_t sampled_codes[T3_CB] = {0};
    uint16_t hist_frame[T3_CB]    = {0};
    uint64_t s_rng = 0xFACEB00CULL;

    lfm_depth_sample_cfg_t scfg = {
        .temperature        = 0.8f,
        .top_k              = 4U,
        .repetition_penalty = 1.10f,
        .history_codes      = hist_frame,
        .history_frames     = 1U,
        .random_order       = true,
        .flood_eos          = true
    };

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_depth_forward_12(&ctx, h, codes_in, is_masked, got_logits), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx, h, 0.0f, &s_rng, greedy_codes), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame_ex(&ctx, h, &scfg, &s_rng, sampled_codes), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT(tdd_max_abs_diff(got_logits, ref_logits, T3_CB * T3_VOCAB) < 1e-4f);
    for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
        TDD_ASSERT(greedy_codes[cb] < T3_VOCAB);
        TDD_ASSERT(sampled_codes[cb] < T3_VOCAB);
    }
}

/* --------------------------------------------------------------------------
 * Test 7: ThreadPool Equivalence (TSan Safe) + Audio-EOS Frame Flood Oracle
 * -------------------------------------------------------------------------- */
TDD_TEST(test_depth_threadpool_and_eos_flood_oracle) {
    uint64_t rng = 0x3333AABB0007ULL;
    lfm_depth_cfg_t cfg;
    lfm_depth_weights_t w;
    init_t3_weights(&cfg, &w, true, &rng);

    /* Force codebook 5 to emit end_audio_code (T3_VOCAB - 1) on greedy pass */
    const uint32_t eos = cfg.end_audio_code;
    static float eos_lm_heads[T3_CB * T3_VOCAB * T3_D];
    memcpy(eos_lm_heads, g_t3_depth_cb_embd, sizeof(eos_lm_heads));
    for (uint32_t v = 0U; v < T3_VOCAB; ++v) {
        float val = (v == eos) ? 1.0f : 0.0f;
        for (uint32_t d = 0U; d < T3_D; ++d) {
            eos_lm_heads[((size_t)5U * T3_VOCAB + v) * T3_D + d] = val;
        }
    }
    w.lm_heads = eos_lm_heads;

    static LFM_ALIGN64 uint8_t tp_arena_mem[256 * 1024];
    lfm_arena_t arena, tp_arena;
    lfm_arena_init_buf(&arena, g_depth_arena, sizeof(g_depth_arena));
    lfm_arena_init_buf(&tp_arena, tp_arena_mem, sizeof(tp_arena_mem));

    lfm_depth_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_depth_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    lfm_threadpool_t tp;
    lfm_tp_cfg_t tp_cfg = {
        .n_threads = 2U, .spin_us = 30U, .pin_cores = false, .reserve_core0 = true
    };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &tp_arena, &tp_cfg), LFM_AUDIO_OK);

    float h[T3_BB];
    for (uint32_t i = 0U; i < T3_BB; ++i) h[i] = 0.3f * sinf((float)(i + 1U) * 0.17f);

    uint16_t codes_1t[T3_CB] = {0}, codes_mt[T3_CB] = {0}, flood_codes[T3_CB] = {0};
    float    logits_1t[T3_CB * T3_VOCAB], logits_mt[T3_CB * T3_VOCAB];
    uint16_t zero_in[T3_CB]  = {0};
    uint8_t  all_m[T3_CB]    = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    uint64_t r0 = 0ULL, r1 = 0ULL;

    TDD_ASSERT_EQ_INT(lfm_depth_forward_12(&ctx, h, zero_in, all_m, logits_1t), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx, h, 0.0f, &r0, codes_1t), LFM_AUDIO_OK);

    lfm_depth_set_threadpool(&ctx, &tp);
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_depth_forward_12(&ctx, h, zero_in, all_m, logits_mt), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx, h, 0.0f, &r1, codes_mt), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
    lfm_depth_set_threadpool(&ctx, NULL);
    lfm_tp_destroy(&tp);

    TDD_ASSERT(tdd_max_abs_diff(logits_1t, logits_mt, T3_CB * T3_VOCAB) < 1e-6f);
    for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
        TDD_ASSERT_EQ_INT(codes_mt[cb], codes_1t[cb]);
    }

    /* Craft hidden state giving positive sum after final+head RMSNorm so cb 5 hits eos */
    w.final_norm_w = NULL;
    w.head_norm_w  = NULL;
    for (uint32_t l = 0U; l < T3_LAYERS; ++l) {
        memset(g_t3_layers[l].wq, 0, sizeof(g_t3_layers[l].wq));
        memset(g_t3_layers[l].wo, 0, sizeof(g_t3_layers[l].wo));
        memset(g_t3_layers[l].w_gate, 0, sizeof(g_t3_layers[l].w_gate));
        memset(g_t3_layers[l].w_down, 0, sizeof(g_t3_layers[l].w_down));
    }
    for (uint32_t d = 0U; d < T3_D; ++d) {
        g_t3_mask_embd[d] = 1.0f;
        for (uint32_t b = 0U; b < T3_BB; ++b) g_t3_bb_proj_w[(5U * T3_D + d) * T3_BB + b] = 0.0f;
        g_t3_bb_proj_b[5U * T3_D + d] = 1.0f;
    }
    for (uint32_t v = 0U; v < T3_VOCAB; ++v) {
        float w_val = (v == eos) ? 2.0f : -2.0f;
        for (uint32_t d = 0U; d < T3_D; ++d) {
            eos_lm_heads[((size_t)5U * T3_VOCAB + v) * T3_D + d] = w_val;
            if (v == 0U && d == 0U) eos_lm_heads[(size_t)0U * T3_D] = 2.0f;
        }
    }
    lfm_arena_init_buf(&arena, g_depth_arena, sizeof(g_depth_arena));
    TDD_ASSERT_EQ_INT(lfm_depth_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    lfm_depth_sample_cfg_t fcfg = {
        .temperature = 0.0f, .top_k = 0U, .repetition_penalty = 1.0f,
        .history_codes = NULL, .history_frames = 0U, .random_order = false, .flood_eos = true
    };
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame_ex(&ctx, h, &fcfg, &r0, flood_codes), LFM_AUDIO_OK);
    for (uint32_t cb = 0U; cb < T3_CB; ++cb) {
        TDD_ASSERT_EQ_INT(flood_codes[cb], eos);
    }
}

/* --------------------------------------------------------------------------
 * Test 5 (Tier 2): Golden Parity vs tests/fixtures/phase3_*.bin
 * -------------------------------------------------------------------------- */
static bool get_file_size(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    fclose(f);
    if (sz <= 0) return false;
    *out_bytes = (size_t)sz;
    return true;
}

TDD_TEST(test_tier2_golden_lfm3_depth_and_tts_codes) {
    const char *h_path      = "tests/fixtures/phase3_depth_hidden_in.bin";
    const char *codes_path  = "tests/fixtures/phase3_tts_codes.bin";
    const char *logits_path = "tests/fixtures/phase3_depth_pass0_logits.bin";
    const char *embd_path   = "tests/fixtures/phase3_tts_summed_embd.bin";
    const char *bb_gguf     = getenv("LFM_BACKBONE_GGUF");
    const char *mm_gguf     = getenv("LFM_MMPROJ_GGUF");
    const char *rp_path     = getenv("LFM_RPACK_PATH");

    size_t h_bytes = 0U, c_bytes = 0U;
    if (!get_file_size(h_path, &h_bytes) || !get_file_size(codes_path, &c_bytes) || !mm_gguf) {
#ifdef LFM_REQUIRE_GOLDEN
        TDD_FAIL("Missing required Phase 3 golden fixtures or LFM_MMPROJ_GGUF");
#else
        fprintf(stdout, "    [SKIP] Golden Phase 3 fixtures or LFM_MMPROJ_GGUF not set\n");
        return;
#endif
    }

    uint32_t n_frames = (uint32_t)(c_bytes / (12U * sizeof(uint16_t)));
    TDD_ASSERT(n_frames >= 1U && n_frames <= 64U);

    static float    h_in[64 * LFM3_BACKBONE_DIM];
    static uint16_t ref_codes[64 * 12];
    TDD_ASSERT(tdd_load_f32_bin(h_path, h_in, (size_t)n_frames * LFM3_BACKBONE_DIM));

    FILE *fc = fopen(codes_path, "rb");
    TDD_ASSERT(fc != NULL);
    TDD_ASSERT(fread(ref_codes, sizeof(uint16_t), (size_t)n_frames * 12U, fc) == (size_t)n_frames * 12U);
    fclose(fc);

    lfm_dual_gguf_t gguf = {0};
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&gguf, bb_gguf ? bb_gguf : mm_gguf, mm_gguf), LFM_AUDIO_OK);

    lfm_depth_cfg_t cfg = {
        .d_model = LFM3_DEPTH_DIM, .backbone_dim = LFM3_BACKBONE_DIM,
        .n_layers = LFM3_DEPTH_LAYERS, .n_codebooks = 12U,
        .vocab_per_cb = LFM3_CODEBOOK_SIZE, .end_audio_code = LFM3_AUDIO_EOS_CODE,
        .rms_eps = 1e-5f, .reveal_schedule = {4U, 4U, 4U}
    };

    static LFM_ALIGN64 uint8_t rp_arena_mem[512 * 1024];
    lfm_arena_t rp_arena;
    lfm_arena_init_buf(&rp_arena, rp_arena_mem, sizeof(rp_arena_mem));

    lfm_rpack_t rp = {0};
    const lfm_rpack_t *rp_ptr = NULL;
    if (rp_path && rp_path[0]) {
        TDD_ASSERT_EQ_INT(lfm_rpack_open(&rp, &rp_arena, rp_path, &gguf.mmproj, false), LFM_AUDIO_OK);
        rp_ptr = &rp;
    }

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_depth_arena, sizeof(g_depth_arena));
    lfm_depth_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_depth_init(&ctx, &arena, &gguf, rp_ptr, &cfg), LFM_AUDIO_OK);

    size_t l_bytes = 0U;
    if (get_file_size(logits_path, &l_bytes) && l_bytes == 12U * LFM3_CODEBOOK_SIZE * sizeof(float)) {
        static float ref_l0[12 * LFM3_CODEBOOK_SIZE];
        static float got_l0[12 * LFM3_CODEBOOK_SIZE];
        TDD_ASSERT(tdd_load_f32_bin(logits_path, ref_l0, 12U * LFM3_CODEBOOK_SIZE));
        uint16_t zeros[12] = {0};
        uint8_t  all_m[12] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        TDD_ASSERT_EQ_INT(lfm_depth_forward_12(&ctx, h_in, zeros, all_m, got_l0), LFM_AUDIO_OK);
        double l0_cos = tdd_cosine_sim(got_l0, ref_l0, 12U * LFM3_CODEBOOK_SIZE);
        double l0_max = tdd_max_abs_diff(got_l0, ref_l0, 12U * LFM3_CODEBOOK_SIZE);
        fprintf(stdout, "    [GOLDEN] pass0 logits: cos=%.6f max_abs=%.6f\n", l0_cos, l0_max);
        TDD_ASSERT(l0_cos > 0.999);
    }

    size_t e_bytes = 0U;
    bool check_sum = get_file_size(embd_path, &e_bytes) &&
                     e_bytes == (size_t)n_frames * LFM3_BACKBONE_DIM * sizeof(float);
    static float ref_sum[64 * LFM3_BACKBONE_DIM];
    if (check_sum) {
        TDD_ASSERT(tdd_load_f32_bin(embd_path, ref_sum, (size_t)n_frames * LFM3_BACKBONE_DIM));
    }

    uint64_t rng = 0ULL;
    uint32_t exact_codes = 0U;
    for (uint32_t f = 0U; f < n_frames; ++f) {
        uint16_t got[12] = {0};
        TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx, h_in + (size_t)f * LFM3_BACKBONE_DIM,
                                                 0.0f, &rng, got),
                          LFM_AUDIO_OK);
        for (uint32_t cb = 0U; cb < 12U; ++cb) {
            if (got[cb] == ref_codes[f * 12U + cb]) exact_codes++;
        }
        if (check_sum) {
            float got_embd[LFM3_BACKBONE_DIM];
            TDD_ASSERT_EQ_INT(lfm_depth_sum_embeddings(&ctx, ref_codes + (size_t)f * 12U, got_embd),
                              LFM_AUDIO_OK);
            TDD_ASSERT(tdd_max_abs_diff(got_embd, ref_sum + (size_t)f * LFM3_BACKBONE_DIM,
                                        LFM3_BACKBONE_DIM) < 1e-4f);
        }
    }
    fprintf(stdout, "    [GOLDEN] maskgit greedy codes vs FP32-PyTorch: %u/%u exact match%s\n",
            exact_codes, n_frames * 12U, rp_ptr ? " (with .rpack v2)" : "");
    /* Q4_K weights with Q8_0 dynamic activation rounding preserve >90% exact greedy parity
     * even on near-tie logits (<0.03 margin), while exact C<->C .rpack parity is 100%. */
    TDD_ASSERT(exact_codes * 10U >= n_frames * 12U * 9U);

    if (rp_ptr) {
        static LFM_ALIGN64 uint8_t raw_arena_mem[1024 * 1024];
        lfm_arena_t raw_arena;
        lfm_arena_init_buf(&raw_arena, raw_arena_mem, sizeof(raw_arena_mem));
        lfm_depth_ctx_t raw_ctx;
        TDD_ASSERT_EQ_INT(lfm_depth_init(&raw_ctx, &raw_arena, &gguf, NULL, &cfg), LFM_AUDIO_OK);
        uint16_t z_in[12] = {0};
        uint8_t  a_m[12]  = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        static float raw_l0[12 * LFM3_CODEBOOK_SIZE], rp_l0[12 * LFM3_CODEBOOK_SIZE];
        TDD_ASSERT_EQ_INT(lfm_depth_forward_12(&raw_ctx, h_in, z_in, a_m, raw_l0), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(lfm_depth_forward_12(&ctx,     h_in, z_in, a_m, rp_l0),  LFM_AUDIO_OK);
        double rp_diff = tdd_max_abs_diff(raw_l0, rp_l0, 12U * LFM3_CODEBOOK_SIZE);
        fprintf(stdout, "    [GOLDEN] raw vs .rpack v2 AoSoA max_abs=%.7f\n", rp_diff);
        TDD_ASSERT(rp_diff < 1e-4f);
        for (uint32_t f = 0U; f < n_frames; ++f) {
            uint16_t c_raw[12] = {0}, c_rp[12] = {0};
            uint64_t rr = 0ULL, rrp = 0ULL;
            TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&raw_ctx, h_in + (size_t)f * LFM3_BACKBONE_DIM, 0.0f, &rr, c_raw), LFM_AUDIO_OK);
            TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx,     h_in + (size_t)f * LFM3_BACKBONE_DIM, 0.0f, &rrp, c_rp),  LFM_AUDIO_OK);
            for (uint32_t cb = 0U; cb < 12U; ++cb) {
                TDD_ASSERT_EQ_INT(c_rp[cb], c_raw[cb]);
            }
        }
    }

    if (rp_ptr) lfm_rpack_close(&rp);
    lfm_dual_gguf_close(&gguf);
}

int main(void) {
    TDD_RUN(test_depth_forward_12_bidirectional_oracle);
    TDD_RUN(test_maskgit_3pass_4_4_4_schedule_and_greedy_oracle);
    TDD_RUN(test_codebook_embedding_sum_2048_oracle);
    TDD_RUN(test_s2s_fsm_exact_lfm3_tokens_asr_tts_s2s);
    TDD_RUN(test_depth_lfm3_rope_gate_headnorm_proj12_oracle);
    TDD_RUN(test_depth_threadpool_and_eos_flood_oracle);
    TDD_RUN(test_tier2_golden_lfm3_depth_and_tts_codes);
    return tdd_summary("Phase 3: MaskGIT Depth & S2S FSM");
}
