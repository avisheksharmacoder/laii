#include "lfm_audio_enc.h"
#include "lfm_audio_dsp.h"
#include "tdd_harness.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static LFM_ALIGN64 uint8_t g_enc_arena[32 * 1024 * 1024];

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
    for (size_t i = 0U; i < n; i++) dst[i] = det_f32(rng) * scale;
}

static double ref_silu(double x) {
    return x / (1.0 + exp(-x));
}

static double ref_gelu_erf(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440));
}

/* Double-precision PyTorch-exact 3x3 stride-2 Conv2d oracle with odd right-zero pad */
static void ref_conv2d_s2_pad1(const double *in, uint32_t T_in, uint32_t C_in, uint32_t F_in,
                               const float *w, const float *b, uint32_t C_out, bool depthwise,
                               double *out) {
    uint32_t T_out = (T_in + 1U) / 2U;
    uint32_t F_out = F_in / 2U;

    for (uint32_t to = 0U; to < T_out; to++) {
        for (uint32_t co = 0U; co < C_out; co++) {
            double bias = b ? (double)b[co] : 0.0;
            uint32_t ci_begin = depthwise ? co : 0U;
            uint32_t ci_end   = depthwise ? (co + 1U) : C_in;

            for (uint32_t fo = 0U; fo < F_out; fo++) {
                double acc = bias;
                for (uint32_t ci = ci_begin; ci < ci_end; ci++) {
                    for (int kt = 0; kt < 3; kt++) {
                        int ti = (int)(to * 2U) - 1 + kt;
                        if (ti < 0 || ti >= (int)T_in) continue;
                        for (int kf = 0; kf < 3; kf++) {
                            int fi = (int)(fo * 2U) - 1 + kf;
                            if (fi < 0 || fi >= (int)F_in) continue;

                            size_t in_idx = ((size_t)ti * C_in + ci) * F_in + (size_t)fi;
                            size_t w_idx = depthwise
                                ? ((size_t)co * 9U + (size_t)kt * 3U + (size_t)kf)
                                : (((size_t)co * C_in + ci) * 9U + (size_t)kt * 3U + (size_t)kf);
                            acc += in[in_idx] * (double)w[w_idx];
                        }
                    }
                }
                out[((size_t)to * C_out + co) * F_out + fo] = acc;
            }
        }
    }
}

static void ref_pointwise_silu(const double *in, uint32_t T, uint32_t C, uint32_t F,
                               const float *w, const float *b, double *out) {
    for (uint32_t t = 0U; t < T; t++) {
        for (uint32_t co = 0U; co < C; co++) {
            double bias = b ? (double)b[co] : 0.0;
            for (uint32_t f = 0U; f < F; f++) {
                double acc = bias;
                for (uint32_t ci = 0U; ci < C; ci++) {
                    acc += in[((size_t)t * C + ci) * F + f] * (double)w[(size_t)co * C + ci];
                }
                out[((size_t)t * C + co) * F + f] = ref_silu(acc);
            }
        }
    }
}

static void ref_rmsnorm(const double *x, const float *w, uint32_t d, double eps, double *out) {
    double ss = 0.0;
    for (uint32_t i = 0U; i < d; i++) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)d + eps);
    for (uint32_t i = 0U; i < d; i++) {
        out[i] = x[i] * inv * (w ? (double)w[i] : 1.0);
    }
}

static void ref_layernorm(const double *x, const float *w, const float *b,
                          uint32_t d, double eps, double *out) {
    double mean = 0.0;
    for (uint32_t i = 0U; i < d; i++) mean += x[i];
    mean /= (double)d;
    double var = 0.0;
    for (uint32_t i = 0U; i < d; i++) {
        double df = x[i] - mean;
        var += df * df;
    }
    double inv = 1.0 / sqrt(var / (double)d + eps);
    for (uint32_t i = 0U; i < d; i++) {
        out[i] = (x[i] - mean) * inv * (w ? (double)w[i] : 1.0) + (b ? (double)b[i] : 0.0);
    }
}

static void ref_matvec(const float *W, const float *b, const double *x,
                       uint32_t rows, uint32_t cols, double *y) {
    for (uint32_t r = 0U; r < rows; r++) {
        double acc = b ? (double)b[r] : 0.0;
        const float *wr = W + (size_t)r * cols;
        for (uint32_t c = 0U; c < cols; c++) acc += (double)wr[c] * x[c];
        y[r] = acc;
    }
}

static void ref_rope_inplace(double *v, uint32_t n_heads, uint32_t head_dim,
                             uint32_t pos, double theta) {
    uint32_t half = head_dim / 2U;
    for (uint32_t h = 0U; h < n_heads; h++) {
        double *vh = v + (size_t)h * head_dim;
        for (uint32_t i = 0U; i < half; i++) {
            double ang = (double)pos * pow(theta, -2.0 * (double)i / (double)head_dim);
            double c = cos(ang), s = sin(ang);
            double x0 = vh[i], x1 = vh[i + half];
            vh[i]        = x0 * c - x1 * s;
            vh[i + half] = x0 * s + x1 * c;
        }
    }
}

/* --------------------------------------------------------------------------
 * Static Storage for Test 1 & Test 6 (Production 256-Channel Conv2d Stem)
 * -------------------------------------------------------------------------- */
static float g_s1_conv_start_w[256 * 1 * 9];
static float g_s1_conv_start_b[256];
static float g_s1_conv_mid_w[256 * 9];
static float g_s1_conv_mid_b[256];
static float g_s1_lin_mid_w[256 * 256];
static float g_s1_lin_mid_b[256];
static float g_s1_conv_end_w[256 * 9];
static float g_s1_conv_end_b[256];
static float g_s1_lin_end_w[256 * 256];
static float g_s1_lin_end_b[256];
static float g_s1_lin_out_w[768 * 256 * 16];
static float g_s1_lin_out_b[768];

static double g_ref_in[16 * 1 * 128];
static double g_ref_c1[8 * 256 * 64];
static double g_ref_c2_dw[4 * 256 * 32];
static double g_ref_c2[4 * 256 * 32];
static double g_ref_c3_dw[2 * 256 * 16];
static double g_ref_c3[2 * 256 * 16];

static void init_s1_stem_weights(uint64_t rng) {
    fill_det(g_s1_conv_start_w, sizeof(g_s1_conv_start_w) / sizeof(float), 0.15f, &rng);
    fill_det(g_s1_conv_start_b, 256U, 0.05f, &rng);
    fill_det(g_s1_conv_mid_w,   sizeof(g_s1_conv_mid_w)   / sizeof(float), 0.15f, &rng);
    fill_det(g_s1_conv_mid_b,   256U, 0.05f, &rng);
    fill_det(g_s1_lin_mid_w,    sizeof(g_s1_lin_mid_w)    / sizeof(float), 0.06f, &rng);
    fill_det(g_s1_lin_mid_b,    256U, 0.05f, &rng);
    fill_det(g_s1_conv_end_w,   sizeof(g_s1_conv_end_w)   / sizeof(float), 0.15f, &rng);
    fill_det(g_s1_conv_end_b,   256U, 0.05f, &rng);
    fill_det(g_s1_lin_end_w,    sizeof(g_s1_lin_end_w)    / sizeof(float), 0.06f, &rng);
    fill_det(g_s1_lin_end_b,    256U, 0.05f, &rng);
    fill_det(g_s1_lin_out_w,    sizeof(g_s1_lin_out_w)    / sizeof(float), 0.02f, &rng);
    fill_det(g_s1_lin_out_b,    768U, 0.05f, &rng);
}

static lfm_audio_enc_cfg_t make_s1_cfg(void) {
    lfm_audio_enc_cfg_t cfg = {
        .mel_bins = 128U, .conv_channels = 256U, .enc_dim = 768U,
        .enc_layers = 0U, .proj_hidden_dim = 0U, .proj_out_dim = 768U, .rms_eps = 1e-5f
    };
    return cfg;
}

static lfm_audio_enc_weights_t make_s1_weights(void) {
    lfm_audio_enc_weights_t w = {0};
    w.stem.conv_start_w = g_s1_conv_start_w;
    w.stem.conv_start_b = g_s1_conv_start_b;
    w.stem.conv_mid_w   = g_s1_conv_mid_w;
    w.stem.conv_mid_b   = g_s1_conv_mid_b;
    w.stem.lin_mid_w    = g_s1_lin_mid_w;
    w.stem.lin_mid_b    = g_s1_lin_mid_b;
    w.stem.conv_end_w   = g_s1_conv_end_w;
    w.stem.conv_end_b   = g_s1_conv_end_b;
    w.stem.lin_end_w    = g_s1_lin_end_w;
    w.stem.lin_end_b    = g_s1_lin_end_b;
    w.stem.lin_out_w    = g_s1_lin_out_w;
    w.stem.lin_out_b    = g_s1_lin_out_b;
    return w;
}

TDD_TEST(test_causal_conv2d_256ch_streaming_vs_batch_oracle) {
    const uint32_t T_MEL = 16U, F_MEL = 128U, C = 256U, D_ENC = 768U;
    uint64_t rng = 0x20261128A001ULL;
    init_s1_stem_weights(rng);

    static float mel[16 * 128];
    fill_det(mel, T_MEL * F_MEL, 1.0f, &rng);
    for (uint32_t i = 0U; i < T_MEL * F_MEL; i++) g_ref_in[i] = (double)mel[i];

    ref_conv2d_s2_pad1(g_ref_in, 16U, 1U, 128U, g_s1_conv_start_w, g_s1_conv_start_b, C, false, g_ref_c1);
    for (size_t i = 0U; i < 8U * 256U * 64U; i++) g_ref_c1[i] = ref_silu(g_ref_c1[i]);
    ref_conv2d_s2_pad1(g_ref_c1, 8U, C, 64U, g_s1_conv_mid_w, g_s1_conv_mid_b, C, true, g_ref_c2_dw);
    ref_pointwise_silu(g_ref_c2_dw, 4U, C, 32U, g_s1_lin_mid_w, g_s1_lin_mid_b, g_ref_c2);
    ref_conv2d_s2_pad1(g_ref_c2, 4U, C, 32U, g_s1_conv_end_w, g_s1_conv_end_b, C, true, g_ref_c3_dw);
    ref_pointwise_silu(g_ref_c3_dw, 2U, C, 16U, g_s1_lin_end_w, g_s1_lin_end_b, g_ref_c3);

    static float ref_out[2 * 768];
    for (uint32_t t = 0U; t < 2U; t++) {
        double tmp[768];
        ref_matvec(g_s1_lin_out_w, g_s1_lin_out_b, g_ref_c3 + (size_t)t * (C * 16U),
                   D_ENC, C * 16U, tmp);
        for (uint32_t d = 0U; d < D_ENC; d++) ref_out[t * D_ENC + d] = (float)tmp[d];
    }

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_enc_arena, sizeof(g_enc_arena));
    lfm_audio_enc_cfg_t cfg = make_s1_cfg();
    lfm_audio_enc_weights_t w = make_s1_weights();

    lfm_audio_enc_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    float out_batch[2 * 768], out_stream[2 * 768];
    uint32_t n_batch = 0U, total_s = 0U;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_conv2d_subsample_step(&ctx, mel, 16U, out_batch, 2U, &n_batch), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(n_batch, 2U);
    TDD_ASSERT(tdd_max_abs_diff(out_batch, ref_out, 2U * D_ENC) < 1e-4f);

    TDD_ASSERT_EQ_INT(lfm_audio_enc_reset(&ctx), LFM_AUDIO_OK);
    const uint32_t chunks[4] = {1U, 3U, 5U, 7U};
    uint32_t off = 0U;
    for (int ci = 0; ci < 4; ci++) {
        uint32_t got = 0U;
        TDD_ASSERT_EQ_INT(lfm_conv2d_subsample_step(&ctx, mel + (size_t)off * F_MEL, chunks[ci],
                                                    out_stream + (size_t)total_s * D_ENC,
                                                    2U - total_s, &got),
                          LFM_AUDIO_OK);
        off += chunks[ci];
        total_s += got;
    }
    TDD_ASSERT_EQ_INT(total_s, 2U);
    TDD_ASSERT(tdd_max_abs_diff(out_stream, ref_out, 2U * D_ENC) < 1e-4f);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
}

/* --------------------------------------------------------------------------
 * Test 2: 17-Layer Causal ShortConv(k=3) + GQA/RoPE/SWA Continuity Oracle
 * -------------------------------------------------------------------------- */
#define T2_LAYERS 17U
#define T2_DIM    64U
#define T2_FFN    128U
#define T2_HEADS  4U
#define T2_KVH    2U
#define T2_HD     16U
#define T2_KVD    (T2_KVH * T2_HD)
#define T2_SEQ    12U

static float g_t2_op_norm[T2_LAYERS][T2_DIM];
static float g_t2_ffn_norm[T2_LAYERS][T2_DIM];
static float g_t2_in_proj[T2_LAYERS][3 * T2_DIM * T2_DIM];
static float g_t2_kernel[T2_LAYERS][3 * T2_DIM];
static float g_t2_out_proj[T2_LAYERS][T2_DIM * T2_DIM];
static float g_t2_wq[T2_LAYERS][T2_DIM * T2_DIM];
static float g_t2_wk[T2_LAYERS][T2_KVD * T2_DIM];
static float g_t2_wv[T2_LAYERS][T2_KVD * T2_DIM];
static float g_t2_wo[T2_LAYERS][T2_DIM * T2_DIM];
static float g_t2_qn[T2_LAYERS][T2_HD];
static float g_t2_kn[T2_LAYERS][T2_HD];
static float g_t2_wgate[T2_LAYERS][T2_FFN * T2_DIM];
static float g_t2_wup[T2_LAYERS][T2_FFN * T2_DIM];
static float g_t2_wdown[T2_LAYERS][T2_DIM * T2_FFN];
static float g_t2_final_norm[T2_DIM];
static lfm_enc_layer_weights_t g_t2_lw[T2_LAYERS];

static void ref_lfm2_17l_oracle(const lfm_audio_enc_cfg_t *cfg,
                                const lfm_audio_enc_weights_t *w,
                                const float *in_seq, uint32_t seq_len, uint32_t swa_w,
                                float *out_seq) {
    static double k_hist[T2_LAYERS][T2_SEQ][T2_KVD];
    static double v_hist[T2_LAYERS][T2_SEQ][T2_KVD];
    static double sc_hist[T2_LAYERS][T2_SEQ][T2_DIM];
    memset(k_hist, 0, sizeof(k_hist));
    memset(v_hist, 0, sizeof(v_hist));
    memset(sc_hist, 0, sizeof(sc_hist));

    uint32_t ratio = cfg->enc_n_heads / cfg->enc_n_kv_heads;
    double scale = 1.0 / sqrt((double)cfg->enc_head_dim);

    for (uint32_t t = 0U; t < seq_len; t++) {
        double cur[T2_DIM];
        for (uint32_t i = 0U; i < T2_DIM; i++) cur[i] = (double)in_seq[t * T2_DIM + i];

        for (uint32_t l = 0U; l < cfg->enc_layers; l++) {
            const lfm_enc_layer_weights_t *lw = &w->layers[l];
            double norm[T2_DIM], proj[T2_DIM];
            ref_rmsnorm(cur, lw->op_norm_w, T2_DIM, cfg->rms_eps, norm);

            if (cfg->layer_types[l] == LFM_ENC_LAYER_SHORTCONV) {
                double bcx[3 * T2_DIM];
                ref_matvec(lw->conv_in_proj_w, NULL, norm, 3U * T2_DIM, T2_DIM, bcx);
                for (uint32_t d = 0U; d < T2_DIM; d++) {
                    sc_hist[l][t][d] = bcx[d] * bcx[2U * T2_DIM + d];
                }
                double conv_out[T2_DIM];
                for (uint32_t d = 0U; d < T2_DIM; d++) {
                    double s = 0.0;
                    for (uint32_t tap = 0U; tap < cfg->enc_conv_k; tap++) {
                        if (t >= tap) {
                            s += (double)lw->conv_kernel_w[tap * T2_DIM + d] * sc_hist[l][t - tap][d];
                        }
                    }
                    conv_out[d] = bcx[T2_DIM + d] * s;
                }
                ref_matvec(lw->conv_out_proj_w, NULL, conv_out, T2_DIM, T2_DIM, proj);
            } else {
                double q[T2_DIM], k[T2_KVD], v[T2_KVD];
                ref_matvec(lw->wq, NULL, norm, T2_DIM, T2_DIM, q);
                ref_matvec(lw->wk, NULL, norm, T2_KVD, T2_DIM, k);
                ref_matvec(lw->wv, NULL, norm, T2_KVD, T2_DIM, v);
                if (lw->q_norm_w) {
                    for (uint32_t h = 0U; h < T2_HEADS; h++) {
                        double tmp[T2_HD];
                        ref_rmsnorm(q + h * T2_HD, lw->q_norm_w, T2_HD, cfg->rms_eps, tmp);
                        memcpy(q + h * T2_HD, tmp, sizeof(tmp));
                    }
                }
                if (lw->k_norm_w) {
                    for (uint32_t h = 0U; h < T2_KVH; h++) {
                        double tmp[T2_HD];
                        ref_rmsnorm(k + h * T2_HD, lw->k_norm_w, T2_HD, cfg->rms_eps, tmp);
                        memcpy(k + h * T2_HD, tmp, sizeof(tmp));
                    }
                }
                ref_rope_inplace(q, T2_HEADS, T2_HD, t, cfg->rope_theta);
                ref_rope_inplace(k, T2_KVH,   T2_HD, t, cfg->rope_theta);
                memcpy(k_hist[l][t], k, sizeof(k));
                memcpy(v_hist[l][t], v, sizeof(v));

                uint32_t s_start = (t + 1U > swa_w) ? (t + 1U - swa_w) : 0U;
                double attn_out[T2_DIM];
                for (uint32_t h = 0U; h < T2_HEADS; h++) {
                    uint32_t kvh = h / ratio;
                    double scores[T2_SEQ];
                    double mx = -1e30;
                    for (uint32_t s = s_start; s <= t; s++) {
                        double dot = 0.0;
                        for (uint32_t d = 0U; d < T2_HD; d++) {
                            dot += q[h * T2_HD + d] * k_hist[l][s][kvh * T2_HD + d];
                        }
                        scores[s] = dot * scale;
                        if (scores[s] > mx) mx = scores[s];
                    }
                    double sumw = 0.0;
                    for (uint32_t s = s_start; s <= t; s++) {
                        scores[s] = exp(scores[s] - mx);
                        sumw += scores[s];
                    }
                    for (uint32_t d = 0U; d < T2_HD; d++) {
                        double val = 0.0;
                        for (uint32_t s = s_start; s <= t; s++) {
                            val += (scores[s] / sumw) * v_hist[l][s][kvh * T2_HD + d];
                        }
                        attn_out[h * T2_HD + d] = val;
                    }
                }
                ref_matvec(lw->wo, NULL, attn_out, T2_DIM, T2_DIM, proj);
            }

            for (uint32_t i = 0U; i < T2_DIM; i++) cur[i] += proj[i];
            ref_rmsnorm(cur, lw->ffn_norm_w, T2_DIM, cfg->rms_eps, norm);
            double fg[T2_FFN], fu[T2_FFN], fd[T2_DIM];
            ref_matvec(lw->w_gate, NULL, norm, T2_FFN, T2_DIM, fg);
            ref_matvec(lw->w_up,   NULL, norm, T2_FFN, T2_DIM, fu);
            for (uint32_t i = 0U; i < T2_FFN; i++) fg[i] = ref_silu(fg[i]) * fu[i];
            ref_matvec(lw->w_down, NULL, fg, T2_DIM, T2_FFN, fd);
            for (uint32_t i = 0U; i < T2_DIM; i++) cur[i] += fd[i];
        }

        double fn[T2_DIM];
        ref_rmsnorm(cur, w->final_norm_w, T2_DIM, cfg->rms_eps, fn);
        for (uint32_t i = 0U; i < T2_DIM; i++) out_seq[t * T2_DIM + i] = (float)fn[i];
    }
}

TDD_TEST(test_lfm2_17layer_causal_state_continuity_oracle) {
    uint64_t rng = 0x1717CAFE0002ULL;
    const uint32_t SWA_W = 4U; /* strict < T2_SEQ=12 to verify sliding window eviction */

    lfm_audio_enc_cfg_t cfg = {
        .conv_channels = 0U, .enc_dim = T2_DIM, .enc_ffn_dim = T2_FFN,
        .enc_layers = T2_LAYERS, .enc_n_heads = T2_HEADS, .enc_n_kv_heads = T2_KVH,
        .enc_head_dim = T2_HD, .enc_conv_k = 3U, .enc_max_seq = 64U,
        .enc_window_size = SWA_W, .proj_hidden_dim = 0U,
        .rms_eps = 1e-5f, .rope_theta = 1000000.0f
    };
    const uint8_t pattern[17] = {0,0,1, 0,0,1, 0,0,1, 0,0,1, 0,0,1, 1,1};
    for (uint32_t l = 0U; l < T2_LAYERS; l++) {
        cfg.layer_types[l] = pattern[l];
        fill_det(g_t2_op_norm[l], T2_DIM, 0.5f, &rng);
        fill_det(g_t2_ffn_norm[l], T2_DIM, 0.5f, &rng);
        fill_det(g_t2_in_proj[l], 3U * T2_DIM * T2_DIM, 0.12f, &rng);
        fill_det(g_t2_kernel[l],  3U * T2_DIM, 0.25f, &rng);
        fill_det(g_t2_out_proj[l], T2_DIM * T2_DIM, 0.12f, &rng);
        fill_det(g_t2_wq[l], T2_DIM * T2_DIM, 0.12f, &rng);
        fill_det(g_t2_wk[l], T2_KVD * T2_DIM, 0.12f, &rng);
        fill_det(g_t2_wv[l], T2_KVD * T2_DIM, 0.12f, &rng);
        fill_det(g_t2_wo[l], T2_DIM * T2_DIM, 0.12f, &rng);
        fill_det(g_t2_qn[l], T2_HD, 0.5f, &rng);
        fill_det(g_t2_kn[l], T2_HD, 0.5f, &rng);
        fill_det(g_t2_wgate[l], T2_FFN * T2_DIM, 0.1f, &rng);
        fill_det(g_t2_wup[l],   T2_FFN * T2_DIM, 0.1f, &rng);
        fill_det(g_t2_wdown[l], T2_DIM * T2_FFN, 0.1f, &rng);
        for (uint32_t i = 0U; i < T2_DIM; i++) {
            g_t2_op_norm[l][i]  += 1.0f;
            g_t2_ffn_norm[l][i] += 1.0f;
        }

        g_t2_lw[l].op_norm_w       = g_t2_op_norm[l];
        g_t2_lw[l].conv_in_proj_w  = g_t2_in_proj[l];
        g_t2_lw[l].conv_kernel_w   = g_t2_kernel[l];
        g_t2_lw[l].conv_out_proj_w = g_t2_out_proj[l];
        g_t2_lw[l].wq              = g_t2_wq[l];
        g_t2_lw[l].wk              = g_t2_wk[l];
        g_t2_lw[l].wv              = g_t2_wv[l];
        g_t2_lw[l].wo              = g_t2_wo[l];
        g_t2_lw[l].q_norm_w        = g_t2_qn[l];
        g_t2_lw[l].k_norm_w        = g_t2_kn[l];
        g_t2_lw[l].ffn_norm_w      = g_t2_ffn_norm[l];
        g_t2_lw[l].w_gate          = g_t2_wgate[l];
        g_t2_lw[l].w_up            = g_t2_wup[l];
        g_t2_lw[l].w_down          = g_t2_wdown[l];
    }
    fill_det(g_t2_final_norm, T2_DIM, 0.5f, &rng);

    lfm_audio_enc_weights_t w = {0};
    w.layers       = g_t2_lw;
    w.final_norm_w = g_t2_final_norm;

    float in_seq[T2_SEQ * T2_DIM], in_mut[T2_SEQ * T2_DIM];
    float ref_out[T2_SEQ * T2_DIM], out_batch[T2_SEQ * T2_DIM];
    float out_1x1[T2_SEQ * T2_DIM], out_chunk[T2_SEQ * T2_DIM], out_causal[T2_SEQ * T2_DIM];
    fill_det(in_seq, T2_SEQ * T2_DIM, 0.8f, &rng);
    ref_lfm2_17l_oracle(&cfg, &w, in_seq, T2_SEQ, SWA_W, ref_out);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_enc_arena, sizeof(g_enc_arena));
    lfm_audio_enc_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_audio_enc_layers_step(&ctx, in_seq, T2_SEQ, out_batch), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(out_batch, ref_out, T2_SEQ * T2_DIM) < 1e-4f);

    TDD_ASSERT_EQ_INT(lfm_audio_enc_reset(&ctx), LFM_AUDIO_OK);
    for (uint32_t t = 0U; t < T2_SEQ; t++) {
        TDD_ASSERT_EQ_INT(lfm_audio_enc_layers_step(&ctx, in_seq + t * T2_DIM, 1U, out_1x1 + t * T2_DIM),
                          LFM_AUDIO_OK);
    }
    TDD_ASSERT(tdd_max_abs_diff(out_1x1, out_batch, T2_SEQ * T2_DIM) < 1e-5f);

    TDD_ASSERT_EQ_INT(lfm_audio_enc_reset(&ctx), LFM_AUDIO_OK);
    const uint32_t cs[4] = {1U, 3U, 2U, 6U};
    uint32_t pos = 0U;
    for (int ci = 0; ci < 4; ci++) {
        TDD_ASSERT_EQ_INT(lfm_audio_enc_layers_step(&ctx, in_seq + pos * T2_DIM, cs[ci],
                                                    out_chunk + pos * T2_DIM),
                          LFM_AUDIO_OK);
        pos += cs[ci];
    }
    TDD_ASSERT(tdd_max_abs_diff(out_chunk, out_batch, T2_SEQ * T2_DIM) < 1e-5f);

    /* Mutate future token 7 -> prefix tokens 0..6 must stay bit-exact causal */
    memcpy(in_mut, in_seq, sizeof(in_mut));
    in_mut[7 * T2_DIM] += 10.0f;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_reset(&ctx), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_audio_enc_layers_step(&ctx, in_mut, T2_SEQ, out_causal), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(out_causal, out_batch, 7U * T2_DIM) == 0.0f);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
}

/* --------------------------------------------------------------------------
 * Test 3: Projector Oracles (RMSNorm+SiLU legacy & LayerNorm+GELU LFM3)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_mlp_projector_768_to_2048_silu_and_layernorm_gelu_oracle) {
    uint64_t rng = 0x3333CAFE0003ULL;
    const uint32_t IN_D = 768U, HID_D = 2048U, OUT_D = 2048U;

    static float nw[768], nb[768], w1[2048 * 768], b1[2048], w2[2048 * 2048], b2[2048];
    static float in_x[3 * 768], out_c[3 * 2048], out_ref[3 * 2048];
    fill_det(nw, IN_D,  0.5f, &rng);
    fill_det(nb, IN_D,  0.2f, &rng);
    fill_det(w1, HID_D * IN_D,  0.03f, &rng);
    fill_det(b1, HID_D, 0.1f, &rng);
    fill_det(w2, OUT_D * HID_D, 0.02f, &rng);
    fill_det(b2, OUT_D, 0.1f, &rng);
    fill_det(in_x, 3U * IN_D, 1.0f, &rng);
    for (uint32_t i = 0U; i < IN_D; i++) nw[i] += 1.0f;

    /* 1. Real LFM3 LayerNorm(bias) -> Linear1 -> GELU(erf) -> Linear2 */
    lfm_audio_enc_cfg_t cfg = {
        .conv_channels = 0U, .enc_dim = IN_D, .enc_layers = 0U,
        .proj_hidden_dim = HID_D, .proj_out_dim = OUT_D,
        .rms_eps = 1e-5f, .proj_use_gelu = true
    };
    lfm_audio_enc_weights_t w = {0};
    w.proj.norm_w = nw;
    w.proj.norm_b = nb;
    w.proj.w1 = w1;
    w.proj.b1 = b1;
    w.proj.w2 = w2;
    w.proj.b2 = b2;

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_enc_arena, sizeof(g_enc_arena));
    lfm_audio_enc_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_audio_projector_step(&ctx, in_x, 3U, out_c), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    for (uint32_t t = 0U; t < 3U; t++) {
        double ix[768], nx[768], h[2048], o[2048];
        for (uint32_t i = 0U; i < IN_D; i++) ix[i] = (double)in_x[t * IN_D + i];
        ref_layernorm(ix, nw, nb, IN_D, 1e-5, nx);
        ref_matvec(w1, b1, nx, HID_D, IN_D, h);
        for (uint32_t i = 0U; i < HID_D; i++) h[i] = ref_gelu_erf(h[i]);
        ref_matvec(w2, b2, h, OUT_D, HID_D, o);
        for (uint32_t i = 0U; i < OUT_D; i++) out_ref[t * OUT_D + i] = (float)o[i];
    }
    TDD_ASSERT(tdd_max_abs_diff(out_c, out_ref, 3U * OUT_D) < 1e-4f);

    /* 2. Legacy RMSNorm -> Linear1 -> SiLU -> Linear2 when norm_b == NULL && proj_use_gelu == false */
    cfg.proj_use_gelu = false;
    w.proj.norm_b     = NULL;
    lfm_arena_init_buf(&arena, g_enc_arena, sizeof(g_enc_arena));
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_audio_projector_step(&ctx, in_x, 3U, out_c), LFM_AUDIO_OK);
    for (uint32_t t = 0U; t < 3U; t++) {
        double ix[768], nx[768], h[2048], o[2048];
        for (uint32_t i = 0U; i < IN_D; i++) ix[i] = (double)in_x[t * IN_D + i];
        ref_rmsnorm(ix, nw, IN_D, 1e-5, nx);
        ref_matvec(w1, b1, nx, HID_D, IN_D, h);
        for (uint32_t i = 0U; i < HID_D; i++) h[i] = ref_silu(h[i]);
        ref_matvec(w2, b2, h, OUT_D, HID_D, o);
        for (uint32_t i = 0U; i < OUT_D; i++) out_ref[t * OUT_D + i] = (float)o[i];
    }
    TDD_ASSERT(tdd_max_abs_diff(out_c, out_ref, 3U * OUT_D) < 1e-4f);
}

/* --------------------------------------------------------------------------
 * Test 4: Reset, Bounds, Canary ERR_FULL, and Flush Rem=0..7 Parity Oracle
 * -------------------------------------------------------------------------- */
TDD_TEST(test_encoder_reset_bounds_canary_and_flush_rem_0_to_7) {
    uint64_t rng = 0x4444CAFE0004ULL;
    init_s1_stem_weights(rng);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_enc_arena, sizeof(g_enc_arena));
    lfm_audio_enc_cfg_t cfg = make_s1_cfg();
    lfm_audio_enc_weights_t w = make_s1_weights();
    lfm_audio_enc_ctx_t ctx;

    lfm_audio_enc_cfg_t bad = cfg;
    bad.mel_bins = 127U;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_raw(NULL, &arena, &w, &cfg), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_raw(&ctx, &arena, &w, &bad), LFM_AUDIO_ERR_INVAL);

    /* Tight arena OOM must leave ctx cleanly untouched (no partial-init vtbl) */
    static LFM_ALIGN64 uint8_t tiny[64];
    lfm_arena_t tiny_arena;
    lfm_arena_init_buf(&tiny_arena, tiny, sizeof(tiny));
    memset(&ctx, 0, sizeof(ctx));
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_raw(&ctx, &tiny_arena, &w, &cfg), LFM_AUDIO_ERR_NOMEM);
    TDD_ASSERT(ctx.vtbl == NULL && ctx.priv == NULL);

    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_raw(&ctx, &arena, &w, &cfg), LFM_AUDIO_OK);

    static float mel[16 * 128];
    fill_det(mel, 16U * 128U, 1.0f, &rng);

    float small_out[768 + 4];
    small_out[768] = 999.0f; /* canary */
    uint32_t n_emit = 0U;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_push_mel(&ctx, mel, 16U, small_out, 1U, &n_emit),
                      LFM_AUDIO_ERR_FULL);
    TDD_ASSERT_EQ_INT(n_emit, 1U);
    TDD_ASSERT(small_out[768] == 999.0f);

    /* Verify exact flush parity across ALL remainders rem = 0..7 */
    for (uint32_t rem = 0U; rem <= 7U; rem++) {
        uint32_t total_frames = 8U + rem;
        uint32_t exp_toks     = (total_frames + 7U) / 8U;

        TDD_ASSERT_EQ_INT(lfm_audio_enc_reset(&ctx), LFM_AUDIO_OK);
        float out_stream[2 * 768];
        uint32_t n1 = 0U, nf = 0U;

        tdd_nomalloc_arm();
        TDD_ASSERT_EQ_INT(lfm_audio_enc_push_mel(&ctx, mel, total_frames, out_stream, 2U, &n1),
                          LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(n1, 1U);

        if (rem > 0U) {
            /* max_out_tokens=0 before mutating state must return ERR_FULL cleanly */
            TDD_ASSERT_EQ_INT(lfm_audio_enc_flush(&ctx, out_stream + 768U, 0U, &nf),
                              LFM_AUDIO_ERR_FULL);
            TDD_ASSERT_EQ_INT(nf, 0U);
        }

        TDD_ASSERT_EQ_INT(lfm_audio_enc_flush(&ctx, out_stream + n1 * 768U, 1U, &nf), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(nf, rem > 0U ? 1U : 0U);
        TDD_ASSERT_EQ_INT(n1 + nf, exp_toks);

        /* Repeat flush must be a clean 0-token no-op */
        uint32_t nf2 = 99U;
        TDD_ASSERT_EQ_INT(lfm_audio_enc_flush(&ctx, out_stream, 1U, &nf2), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(nf2, 0U);
        TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

        /* Compare against PyTorch-exact whole-sequence double oracle over [0 .. 8+rem-1] */
        double ref_in_sub[16 * 128];
        for (uint32_t i = 0U; i < total_frames * 128U; i++) ref_in_sub[i] = (double)mel[i];
        static double rc1[8 * 256 * 64], rc2d[4 * 256 * 32], rc2[4 * 256 * 32],
                      rc3d[2 * 256 * 16], rc3[2 * 256 * 16];
        uint32_t t1 = (total_frames + 1U) / 2U;
        uint32_t t2 = (t1 + 1U) / 2U;
        uint32_t t3 = (t2 + 1U) / 2U;
        ref_conv2d_s2_pad1(ref_in_sub, total_frames, 1U, 128U, g_s1_conv_start_w, g_s1_conv_start_b, 256U, false, rc1);
        for (size_t i = 0U; i < (size_t)t1 * 256U * 64U; i++) rc1[i] = ref_silu(rc1[i]);
        ref_conv2d_s2_pad1(rc1, t1, 256U, 64U, g_s1_conv_mid_w, g_s1_conv_mid_b, 256U, true, rc2d);
        ref_pointwise_silu(rc2d, t2, 256U, 32U, g_s1_lin_mid_w, g_s1_lin_mid_b, rc2);
        ref_conv2d_s2_pad1(rc2, t2, 256U, 32U, g_s1_conv_end_w, g_s1_conv_end_b, 256U, true, rc3d);
        ref_pointwise_silu(rc3d, t3, 256U, 16U, g_s1_lin_end_w, g_s1_lin_end_b, rc3);

        float ref_tok[2 * 768];
        for (uint32_t t = 0U; t < t3; t++) {
            double tmp[768];
            ref_matvec(g_s1_lin_out_w, g_s1_lin_out_b, rc3 + (size_t)t * (256U * 16U), 768U, 4096U, tmp);
            for (uint32_t d = 0U; d < 768U; d++) ref_tok[t * 768U + d] = (float)tmp[d];
        }
        TDD_ASSERT(tdd_max_abs_diff(out_stream, ref_tok, t3 * 768U) < 1e-4f);
    }
}

/* --------------------------------------------------------------------------
 * Test 5 (Real mmproj GGUF + .rpack v2 + Threadpool End-to-End Integration)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_encoder_real_mmproj_init_rpack_v2_mt_and_flush_zero_malloc) {
    const char *bb = "models/LFM3-Audio-2B-Q4_K_M.gguf";
    const char *mm = "models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf";
    FILE *fp = fopen(mm, "rb");
    if (!fp) {
        bb = "../models/LFM3-Audio-2B-Q4_K_M.gguf";
        mm = "../models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf";
        fp = fopen(mm, "rb");
    }
    if (!fp) {
        fprintf(stdout, "    [SKIP] real mmproj GGUF not present\n");
        return;
    }
    fclose(fp);

    lfm_dual_gguf_t dual = {0};
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&dual, bb, mm), LFM_AUDIO_OK);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_enc_arena, sizeof(g_enc_arena));

    /* Auto-detect all architecture hyperparameters directly from real clip.* GGUF + shapes */
    lfm_audio_enc_cfg_t cfg = {
        .conv_channels = 256U, .enc_max_seq = 256U
    };
    lfm_audio_enc_ctx_t ctx_gg;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_lfm3(&ctx_gg, &arena, &dual, NULL, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.mel_bins, 128U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.enc_dim, 768U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.enc_ffn_dim, 1792U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.enc_layers, 17U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.enc_n_heads, 8U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.enc_n_kv_heads, 4U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.enc_head_dim, 96U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.enc_window_size, 32U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.proj_hidden_dim, 2048U);
    TDD_ASSERT_EQ_INT(ctx_gg.cfg.proj_out_dim, 2048U);
    TDD_ASSERT(ctx_gg.cfg.proj_use_gelu == true);
    TDD_ASSERT(fabsf(ctx_gg.cfg.rope_theta - 1000000.0f) < 1.0f);

    /* Real Phase 1 DSP -> Phase 2 Encoder end-to-end (3680 PCM samples @ 16kHz -> 22 mel -> 3 tok) */
    static float pcm[3680], mel_22[24 * 128];
    const float two_pi = 6.28318530717958647692f;
    for (uint32_t i = 0U; i < 3680U; i++) {
        float t = (float)i / 16000.0f;
        pcm[i] = 0.35f * sinf(two_pi * 440.0f * t) + 0.15f * sinf(two_pi * 880.0f * t);
    }

    static LFM_ALIGN64 uint8_t dsp_arena_buf[512 * 1024];
    lfm_arena_t dsp_arena;
    lfm_arena_init_buf(&dsp_arena, dsp_arena_buf, sizeof(dsp_arena_buf));
    lfm_mel_ctx_t mel_ctx;
    TDD_ASSERT_EQ_INT(lfm_mel_init(&mel_ctx, &dsp_arena, 16000.0f, 0.0f, 8000.0f,
                                   LFM3_MEL_LOG10_FLOOR, 4.0f, 4.0f),
                      LFM_AUDIO_OK);

    uint32_t m_frames = 0U, m_fl = 0U;
    static float embd_gg[3 * 2048];
    uint32_t n1 = 0U, nf = 0U;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&mel_ctx, pcm, 3680U, mel_22, 24U, &m_frames), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_mel_flush(&mel_ctx, mel_22 + m_frames * 128U, 24U - m_frames, &m_fl),
                      LFM_AUDIO_OK);
    uint32_t total_mel = m_frames + m_fl;
    TDD_ASSERT_EQ_INT(total_mel, 22U);

    TDD_ASSERT_EQ_INT(lfm_audio_enc_push_mel(&ctx_gg, mel_22, total_mel, embd_gg, 3U, &n1), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(n1, 2U);
    TDD_ASSERT_EQ_INT(lfm_audio_enc_flush(&ctx_gg, embd_gg + 2U * 2048U, 1U, &nf), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(nf, 1U);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    for (uint32_t i = 0U; i < 3U * 2048U; i++) {
        TDD_ASSERT(isfinite(embd_gg[i]));
    }

    /* Now build/open v2 .rpack sidecar using 32MB g_enc_arena as scratch (re-initialized after) */
    static LFM_ALIGN64 uint8_t rp_idx_buf[512 * 1024];
    lfm_arena_t rp_idx_arena, rp_scr_arena;
    lfm_arena_init_buf(&rp_idx_arena, rp_idx_buf, sizeof(rp_idx_buf));
    lfm_arena_init_buf(&rp_scr_arena, g_enc_arena, sizeof(g_enc_arena));

    lfm_mmproj_index_t mm_idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&mm_idx, &rp_idx_arena, &dual.mmproj), LFM_AUDIO_OK);

    char rp_path[128];
    snprintf(rp_path, sizeof(rp_path), "/tmp/lfm_real_mmproj_v2_%lu.rpack", (unsigned long)getpid());
    (void)unlink(rp_path);

    lfm_rpack_t rp;
    bool rebuilt = false;
    TDD_ASSERT_EQ_INT(
        lfm_rpack_open_or_build(&rp, &rp_idx_arena, &rp_scr_arena, rp_path, &dual.mmproj, &mm_idx, &rebuilt),
        LFM_AUDIO_OK);
    TDD_ASSERT(rebuilt == true);
    TDD_ASSERT_EQ_INT(rp.hdr.version, LFM_RPACK_VERSION_V2);

    lfm_arena_init_buf(&arena, g_enc_arena, sizeof(g_enc_arena));
    lfm_threadpool_t tp;
    lfm_tp_cfg_t tpcfg = { .n_threads = 0U, .spin_us = 20U, .pin_cores = false, .reserve_core0 = true };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &tpcfg), LFM_AUDIO_OK);

    lfm_audio_enc_ctx_t ctx_rp;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_lfm3(&ctx_rp, &arena, &dual, &rp, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_audio_enc_set_threadpool(&ctx_rp, &tp), LFM_AUDIO_OK);

    static float embd_rp[3 * 2048];
    uint32_t n2 = 0U, nf2 = 0U;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_audio_enc_push_mel(&ctx_rp, mel_22, total_mel, embd_rp, 3U, &n2), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_audio_enc_flush(&ctx_rp, embd_rp + 2U * 2048U, 1U, &nf2), LFM_AUDIO_OK);
    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);
    TDD_ASSERT_EQ_INT(n2, 2U);
    TDD_ASSERT_EQ_INT(nf2, 1U);
    TDD_ASSERT(tdd_max_abs_diff(embd_gg, embd_rp, 3U * 2048U) < 1e-4f);
    TDD_ASSERT(tdd_cosine_sim(embd_gg, embd_rp, 3U * 2048U) > 0.99999);

    lfm_tp_destroy(&tp);
    lfm_rpack_close(&rp);
    (void)unlink(rp_path);
    lfm_dual_gguf_close(&dual);
}

/* --------------------------------------------------------------------------
 * Test 6 (Tier 2): Golden Cosine Parity vs tests/fixtures/phase2_enc_projected.bin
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

TDD_TEST(test_tier2_golden_lfm3_encoder_cosine_parity) {
    const char *mel_path  = "tests/fixtures/phase1_log_mel.bin";
    const char *proj_path = "tests/fixtures/phase2_enc_projected.bin";
    const char *bb_gguf   = getenv("LFM_BACKBONE_GGUF");
    const char *mm_gguf   = getenv("LFM_MMPROJ_GGUF");

    size_t mel_bytes = 0U, proj_bytes = 0U;
    if (!get_file_size(mel_path, &mel_bytes) || !get_file_size(proj_path, &proj_bytes) ||
        !bb_gguf || !mm_gguf) {
#ifdef LFM_REQUIRE_GOLDEN
        TDD_FAIL("Missing required Tier 2 fixtures or LFM_BACKBONE_GGUF / LFM_MMPROJ_GGUF");
#else
        fprintf(stdout, "    [SKIP] Golden Phase 2 fixtures or GGUF env vars not set\n");
        return;
#endif
    }

    uint32_t n_mel  = (uint32_t)(mel_bytes  / (128U  * sizeof(float)));
    uint32_t n_toks = (uint32_t)(proj_bytes / (2048U * sizeof(float)));
    TDD_ASSERT(n_mel >= 8U && n_mel <= 1024U);
    TDD_ASSERT(n_toks >= 1U && n_toks <= 128U);

    static float mel_in[1024 * 128];
    static float ref_embd[128 * 2048];
    static float got_batch[128 * 2048];
    static float got_stream[128 * 2048];

    TDD_ASSERT(tdd_load_f32_bin(mel_path,  mel_in,   (size_t)n_mel  * 128U));
    TDD_ASSERT(tdd_load_f32_bin(proj_path, ref_embd, (size_t)n_toks * 2048U));

    lfm_dual_gguf_t gguf = {0};
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&gguf, bb_gguf, mm_gguf), LFM_AUDIO_OK);

    lfm_audio_enc_cfg_t cfg = { .conv_channels = 256U, .enc_max_seq = 512U };
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_enc_arena, sizeof(g_enc_arena));
    lfm_audio_enc_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_lfm3(&ctx, &arena, &gguf, NULL, &cfg), LFM_AUDIO_OK);

    uint32_t out_b = 0U, out_b_fl = 0U, out_s = 0U, out_s_fl = 0U;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_audio_enc_push_mel(&ctx, mel_in, n_mel, got_batch, n_toks, &out_b), LFM_AUDIO_OK);
    if (out_b < n_toks) {
        TDD_ASSERT_EQ_INT(lfm_audio_enc_flush(&ctx, got_batch + out_b * 2048U, n_toks - out_b, &out_b_fl),
                          LFM_AUDIO_OK);
        out_b += out_b_fl;
    }
    TDD_ASSERT_EQ_INT(out_b, n_toks);

    TDD_ASSERT_EQ_INT(lfm_audio_enc_reset(&ctx), LFM_AUDIO_OK);
    for (uint32_t off = 0U; off < n_mel; off += 8U) {
        uint32_t take = (n_mel - off < 8U) ? (n_mel - off) : 8U;
        uint32_t got  = 0U;
        TDD_ASSERT_EQ_INT(lfm_audio_enc_push_mel(&ctx, mel_in + (size_t)off * 128U, take,
                                                 got_stream + (size_t)out_s * 2048U, n_toks - out_s, &got),
                          LFM_AUDIO_OK);
        out_s += got;
    }
    if (out_s < n_toks) {
        TDD_ASSERT_EQ_INT(lfm_audio_enc_flush(&ctx, got_stream + out_s * 2048U, n_toks - out_s, &out_s_fl),
                          LFM_AUDIO_OK);
        out_s += out_s_fl;
    }
    TDD_ASSERT_EQ_INT(out_s, n_toks);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    double cos_batch  = tdd_cosine_sim(got_batch,  ref_embd, (size_t)n_toks * 2048U);
    double cos_stream = tdd_cosine_sim(got_stream, ref_embd, (size_t)n_toks * 2048U);
    fprintf(stdout, "    [GOLDEN] %u audio tokens: cosine batch=%.6f stream=%.6f\n",
            n_toks, cos_batch, cos_stream);
    TDD_ASSERT(cos_batch > 0.99);
    TDD_ASSERT(cos_stream > 0.99);
    lfm_dual_gguf_close(&gguf);
}

int main(void) {
    TDD_RUN(test_causal_conv2d_256ch_streaming_vs_batch_oracle);
    TDD_RUN(test_lfm2_17layer_causal_state_continuity_oracle);
    TDD_RUN(test_mlp_projector_768_to_2048_silu_and_layernorm_gelu_oracle);
    TDD_RUN(test_encoder_reset_bounds_canary_and_flush_rem_0_to_7);
    TDD_RUN(test_encoder_real_mmproj_init_rpack_v2_mt_and_flush_zero_malloc);
    TDD_RUN(test_tier2_golden_lfm3_encoder_cosine_parity);
    return tdd_summary("Conformer / LFM2 Audio Encoder (Phase 2.5)");
}
