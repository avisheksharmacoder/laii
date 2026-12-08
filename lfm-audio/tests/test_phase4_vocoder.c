#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lfm_vocoder.h"
#include "tdd_harness.h"

static const double K_PI = 3.14159265358979323846;

/* 8 MiB static arena (matches Phase 4 design budget: ISTFT + 8L W=30/k=7 + GEMM scratch) */
static LFM_ALIGN64 uint8_t g_voc_arena[8 * 1024 * 1024];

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

static double ref_sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

/* --------------------------------------------------------------------------
 * Double-Precision Reference Oracles (Independent of Engine Internals)
 * -------------------------------------------------------------------------- */

static void ref_naive_irfft_1280(const float re[641], const float im[641], double out[1280]) {
    const double inv_n = 1.0 / 1280.0;
    for (uint32_t n = 0U; n < 1280U; ++n) {
        double acc = (double)re[0] + ((n & 1U) ? -(double)re[640] : (double)re[640]);
        double base = 2.0 * K_PI * (double)n * inv_n;
        for (uint32_t k = 1U; k < 640U; ++k) {
            double ang = base * (double)k;
            acc += 2.0 * ((double)re[k] * cos(ang) - (double)im[k] * sin(ang));
        }
        out[n] = acc * inv_n;
    }
}

static void ref_naive_rfft_1280(const double in[1280], double out_re[641], double out_im[641]) {
    const double inv_n = 1.0 / 1280.0;
    for (uint32_t k = 0U; k <= 640U; ++k) {
        double re = 0.0, im = 0.0;
        double base = -2.0 * K_PI * (double)k * inv_n;
        for (uint32_t n = 0U; n < 1280U; ++n) {
            double ang = base * (double)n;
            re += in[n] * cos(ang);
            im += in[n] * sin(ang);
        }
        out_re[k] = re;
        out_im[k] = im;
    }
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

static void ref_rope_inplace(double *v, uint32_t n_heads, uint32_t head_dim,
                             uint32_t pos, double theta) {
    uint32_t half = head_dim / 2U;
    for (uint32_t h = 0U; h < n_heads; ++h) {
        double *vh = v + (size_t)h * head_dim;
        for (uint32_t i = 0U; i < half; ++i) {
            double ang = (double)pos * pow(theta, -2.0 * (double)i / (double)head_dim);
            double c = cos(ang), s = sin(ang);
            double x0 = vh[i], x1 = vh[i + half];
            vh[i]        = x0 * c - x1 * s;
            vh[i + half] = x0 * s + x1 * c;
        }
    }
}

/* --------------------------------------------------------------------------
 * Test 1: 1280-pt Mixed-Radix (256x5) IRFFT vs Naive IDFT + Parseval Energy
 * -------------------------------------------------------------------------- */
TDD_TEST(test_irfft1280_mixed_radix_naive_idft_and_parseval) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_voc_arena, sizeof(g_voc_arena));

    lfm_istft_1280_t istft;
    TDD_ASSERT_EQ_INT(lfm_istft_1280_init(&istft, &arena), LFM_AUDIO_OK);
    TDD_ASSERT(((uintptr_t)istft.synth_win    & 63U) == 0U);
    TDD_ASSERT(((uintptr_t)istft.ifft_scratch & 63U) == 0U);
    TDD_ASSERT(((uintptr_t)istft.ola_ring     & 63U) == 0U);

    float  re[641], im[641], got[1280];
    double ref[1280];

    /* Case A: DC impulse -> all 1.0f */
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    re[0] = 1280.0f;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_irfft_1280(&istft, re, im, got), LFM_AUDIO_OK);
    for (uint32_t n = 0U; n < 1280U; ++n) {
        TDD_ASSERT_NEAR(got[n], 1.0f, 1e-5f);
    }

    /* Case B: Nyquist alternating impulse -> (-1)^n */
    re[0]   = 0.0f;
    re[640] = 1280.0f;
    TDD_ASSERT_EQ_INT(lfm_irfft_1280(&istft, re, im, got), LFM_AUDIO_OK);
    for (uint32_t n = 0U; n < 1280U; ++n) {
        TDD_ASSERT_NEAR(got[n], (n & 1U) ? -1.0f : 1.0f, 1e-5f);
    }

    /* Case C: Broadband random conjugate-symmetric spectrum (exercises all 256x5 twiddles) */
    uint64_t rng = 0x12802565ULL;
    re[0]   = det_f32(&rng) * 20.0f;
    im[0]   = 0.0f;
    re[640] = det_f32(&rng) * 20.0f;
    im[640] = 0.0f;
    double freq_energy = (double)re[0] * re[0] + (double)re[640] * re[640];
    for (uint32_t k = 1U; k < 640U; ++k) {
        re[k] = det_f32(&rng) * 15.0f;
        im[k] = det_f32(&rng) * 15.0f;
        freq_energy += 2.0 * ((double)re[k] * re[k] + (double)im[k] * im[k]);
    }

    TDD_ASSERT_EQ_INT(lfm_irfft_1280(&istft, re, im, got), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    ref_naive_irfft_1280(re, im, ref);
    double time_energy = 0.0;
    for (uint32_t n = 0U; n < 1280U; ++n) {
        TDD_ASSERT_NEAR(got[n], (float)ref[n], 1e-4f);
        time_energy += (double)got[n] * (double)got[n];
    }

    /* Parseval conservation for 1/N-scaled IDFT: sum |x[n]|^2 == (1/1280) * sum |X[k]|^2 */
    TDD_ASSERT_NEAR(time_energy, freq_energy / 1280.0, 1e-2);
}

/* --------------------------------------------------------------------------
 * Test 2: Streaming OLA (hop=320, 24 kHz) Sine-Sweep Reconstruction (>110 dB SNR)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_istft1280_streaming_ola_sine_sweep_snr_gt_110db) {
    const uint32_t N_HOPS  = 12U;
    const uint32_t SIG_LEN = (N_HOPS - 1U) * LFM3_CODEC_HOP_LEN + LFM3_CODEC_N_FFT; /* 4800 */
    const uint32_t OUT_LEN = N_HOPS * LFM3_CODEC_HOP_LEN;                           /* 3840 */

    static float  src_f32[4800];
    static double src_f64[4800];
    for (uint32_t n = 0U; n < SIG_LEN; ++n) {
        double t = (double)n / (double)LFM3_SAMPLE_RATE_OUT;
        double phase = 2.0 * K_PI * (180.0 * t + 23550.0 * t * t);
        double val   = 0.70 * sin(phase) + 0.25 * cos(2.0 * K_PI * 1320.0 * t + 0.4);
        src_f64[n] = val;
        src_f32[n] = (float)val;
    }

    static double hann[1280];
    for (uint32_t n = 0U; n < 1280U; ++n) {
        hann[n] = 0.5 * (1.0 - cos(2.0 * K_PI * (double)n / 1280.0));
    }

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_voc_arena, sizeof(g_voc_arena));
    lfm_istft_1280_t istft;
    TDD_ASSERT_EQ_INT(lfm_istft_1280_init(&istft, &arena), LFM_AUDIO_OK);

    static float recon[3840];
    float log_mag[641], phase[641];

    static float all_log_mag[12][641];
    static float all_phase[12][641];
    for (uint32_t m = 0U; m < N_HOPS; ++m) {
        double windowed[1280], re[641], im[641];
        uint32_t base = m * LFM3_CODEC_HOP_LEN;
        for (uint32_t n = 0U; n < 1280U; ++n) {
            windowed[n] = src_f64[base + n] * hann[n];
        }
        ref_naive_rfft_1280(windowed, re, im);
        for (uint32_t k = 0U; k <= 640U; ++k) {
            double mag = hypot(re[k], im[k]);
            all_log_mag[m][k] = (float)log(mag > 1e-12 ? mag : 1e-12);
            all_phase[m][k]   = (float)atan2(im[k], re[k]);
        }
    }

    tdd_nomalloc_arm();
    for (uint32_t m = 0U; m < N_HOPS; ++m) {
        memcpy(log_mag, all_log_mag[m], sizeof(log_mag));
        memcpy(phase,   all_phase[m],   sizeof(phase));
        TDD_ASSERT_EQ_INT(lfm_istft_1280_step_polar(&istft, log_mag, phase,
                                                    recon + (size_t)m * LFM3_CODEC_HOP_LEN),
                          LFM_AUDIO_OK);
    }
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    for (uint32_t n = 0U; n < OUT_LEN; ++n) {
        TDD_ASSERT(!isnan(recon[n]) && !isinf(recon[n]));
    }

    const uint32_t STEADY_START = 3U * LFM3_CODEC_HOP_LEN; /* 960 */
    const uint32_t STEADY_LEN   = OUT_LEN - STEADY_START;  /* 2880 */
    double snr = tdd_snr_db(src_f32 + STEADY_START, recon + STEADY_START, STEADY_LEN);
    float  err = tdd_max_abs_diff(src_f32 + STEADY_START, recon + STEADY_START, STEADY_LEN);
    fprintf(stdout, "    [OLA-SWEEP] steady-state SNR = %.2f dB, max_err = %.3e\n", snr, (double)err);
    TDD_ASSERT(snr > 110.0);
    TDD_ASSERT(err < 1e-4f);
}

/* --------------------------------------------------------------------------
 * Test 3: 8-Layer Causal LFM3 (W=30, k=7) LiquidCodec Batched M=12/M=6 == M=1
 * -------------------------------------------------------------------------- */
#define T4_LAYERS   8U
#define T4_DIM      32U
#define T4_FFN      64U
#define T4_HEADS    4U
#define T4_KVH      2U
#define T4_HDIM     8U
#define T4_CONV_K   7U
#define T4_SWA_WIN  30U
#define T4_CB       12U
#define T4_VOCAB    16U
#define T4_FRAMES   6U  /* 6 audio frames * 6 upsample = 36 steps (> W=30 and > cap=32!) */
#define T4_STEPS    36U

typedef struct {
    float op_norm[T4_DIM];
    float attn_post_norm[T4_DIM];
    float conv_in[3 * T4_DIM * T4_DIM];
    float conv_k[T4_CONV_K * T4_DIM];
    float conv_out[T4_DIM * T4_DIM];
    float wq[T4_DIM * T4_DIM];
    float wk[(T4_KVH * T4_HDIM) * T4_DIM];
    float wv[(T4_KVH * T4_HDIM) * T4_DIM];
    float wo[T4_DIM * T4_DIM];
    float q_norm[T4_HDIM];
    float k_norm[T4_HDIM];
    float gate_w[T4_HEADS * T4_DIM];
    float ffn_norm[T4_DIM];
    float ffn_post_norm[T4_DIM];
    float w_gate[T4_FFN * T4_DIM];
    float w_up[T4_FFN * T4_DIM];
    float w_down[T4_DIM * T4_FFN];
} t4_layer_buf_t;

static float                     g_t4_cb_embd[T4_CB * T4_VOCAB * T4_DIM];
static float                     g_t4_up_pos[LFM3_CODEC_UPSAMPLE * T4_DIM];
static t4_layer_buf_t            g_t4_layers[T4_LAYERS];
static lfm_codec_layer_weights_t g_t4_lw[T4_LAYERS];
static float                     g_t4_final_norm[T4_DIM];
static float                     g_t4_spec_w[2 * LFM3_CODEC_FREQ_BINS * T4_DIM];
static float                     g_t4_spec_b[2 * LFM3_CODEC_FREQ_BINS];

static void init_t4_codec_weights(lfm_vocoder_cfg_t *cfg, lfm_vocoder_weights_t *w,
                                  bool with_post_norms, uint64_t *rng) {
    /* 8-layer LFM3 LiquidCodec schedule: 5 ShortConv (k=7) + 3 SWA (W=30) */
    const uint8_t sched[T4_LAYERS] = {0, 0, 1, 0, 0, 1, 0, 1};

    *cfg = (lfm_vocoder_cfg_t){
        .n_layers = T4_LAYERS, .d_model = T4_DIM, .ffn_dim = T4_FFN,
        .n_heads = T4_HEADS, .n_kv_heads = T4_KVH, .head_dim = T4_HDIM,
        .conv_k = T4_CONV_K, .swa_window = T4_SWA_WIN,
        .n_codebooks = T4_CB, .vocab_per_cb = T4_VOCAB,
        .upsample_factor = LFM3_CODEC_UPSAMPLE, .max_batch_m = 12U,
        .rms_eps = 1e-5f, .rope_theta = 1000000.0f
    };
    memcpy(cfg->layer_types, sched, T4_LAYERS);

    fill_det(g_t4_cb_embd, T4_CB * T4_VOCAB * T4_DIM, 0.15f, rng);
    fill_det(g_t4_up_pos,  LFM3_CODEC_UPSAMPLE * T4_DIM, 0.10f, rng);
    for (uint32_t d = 0U; d < T4_DIM; ++d) g_t4_final_norm[d] = 1.0f + 0.05f * det_f32(rng);
    fill_det(g_t4_spec_w, 2U * LFM3_CODEC_FREQ_BINS * T4_DIM, 0.08f, rng);
    fill_det(g_t4_spec_b, 2U * LFM3_CODEC_FREQ_BINS, 0.05f, rng);

    for (uint32_t l = 0U; l < T4_LAYERS; ++l) {
        t4_layer_buf_t *b = &g_t4_layers[l];
        for (uint32_t d = 0U; d < T4_DIM; ++d) {
            b->op_norm[d]        = 1.0f + 0.05f * det_f32(rng);
            b->attn_post_norm[d] = 1.0f + 0.05f * det_f32(rng);
            b->ffn_norm[d]       = 1.0f + 0.05f * det_f32(rng);
            b->ffn_post_norm[d]  = 1.0f + 0.05f * det_f32(rng);
        }
        fill_det(b->conv_in,  3U * T4_DIM * T4_DIM, 0.12f, rng);
        fill_det(b->conv_k,   T4_CONV_K * T4_DIM,   0.18f, rng);
        fill_det(b->conv_out, T4_DIM * T4_DIM,      0.12f, rng);
        fill_det(b->wq,       T4_DIM * T4_DIM,      0.12f, rng);
        fill_det(b->wk,       (T4_KVH * T4_HDIM) * T4_DIM, 0.12f, rng);
        fill_det(b->wv,       (T4_KVH * T4_HDIM) * T4_DIM, 0.12f, rng);
        fill_det(b->wo,       T4_DIM * T4_DIM,      0.12f, rng);
        for (uint32_t d = 0U; d < T4_HDIM; ++d) {
            b->q_norm[d] = 1.0f + 0.05f * det_f32(rng);
            b->k_norm[d] = 1.0f + 0.05f * det_f32(rng);
        }
        fill_det(b->gate_w, T4_HEADS * T4_DIM, 0.15f, rng);
        fill_det(b->w_gate, T4_FFN * T4_DIM,   0.10f, rng);
        fill_det(b->w_up,   T4_FFN * T4_DIM,   0.10f, rng);
        fill_det(b->w_down, T4_DIM * T4_FFN,   0.10f, rng);

        g_t4_lw[l] = (lfm_codec_layer_weights_t){
            .op_norm_w        = b->op_norm,
            .attn_post_norm_w = with_post_norms ? b->attn_post_norm : NULL,
            .conv_in_proj_w   = b->conv_in,
            .conv_kernel_w    = b->conv_k,
            .conv_out_proj_w  = b->conv_out,
            .wq               = b->wq,
            .wk               = b->wk,
            .wv               = b->wv,
            .wo               = b->wo,
            .q_norm_w         = b->q_norm,
            .k_norm_w         = b->k_norm,
            .gate_w           = b->gate_w,
            .ffn_norm_w       = b->ffn_norm,
            .w_gate           = b->w_gate,
            .w_up             = b->w_up,
            .w_down           = b->w_down,
            .ffn_post_norm_w  = with_post_norms ? b->ffn_post_norm : NULL
        };
    }

    *w = (lfm_vocoder_weights_t){
        .fsq_cb_embd       = g_t4_cb_embd,
        .upsample_pos_embd = g_t4_up_pos,
        .layers            = g_t4_lw,
        .final_norm_w      = g_t4_final_norm,
        .spec_head_w       = g_t4_spec_w,
        .spec_head_b       = g_t4_spec_b
    };
}

/* Independent double-precision 8L LFM3 (W=30, k=7, QK-norm, gate, optional post-norm) oracle */
static void ref_codec_8l_oracle(const lfm_vocoder_cfg_t *cfg,
                                const lfm_vocoder_weights_t *w,
                                const float *in_latents, uint32_t n_steps,
                                float *out_hidden) {
    static double cur[T4_STEPS][T4_DIM];
    static double nxt[T4_STEPS][T4_DIM];

    for (uint32_t t = 0U; t < n_steps; ++t) {
        for (uint32_t d = 0U; d < T4_DIM; ++d) cur[t][d] = (double)in_latents[t * T4_DIM + d];
    }

    for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
        const lfm_codec_layer_weights_t *lw = &w->layers[l];

        if (cfg->layer_types[l] == LFM_CODEC_LAYER_SHORTCONV) {
            static double bx[T4_STEPS][T4_DIM];
            static double c_gate[T4_STEPS][T4_DIM];

            for (uint32_t t = 0U; t < n_steps; ++t) {
                double norm[T4_DIM], bcx[3 * T4_DIM];
                ref_rmsnorm(cur[t], lw->op_norm_w, T4_DIM, (double)cfg->rms_eps, norm);
                ref_matvec(lw->conv_in_proj_w, NULL, norm, 3U * T4_DIM, T4_DIM, bcx);
                for (uint32_t d = 0U; d < T4_DIM; ++d) {
                    bx[t][d]     = bcx[d] * bcx[2U * T4_DIM + d];
                    c_gate[t][d] = bcx[T4_DIM + d];
                }
            }
            for (uint32_t t = 0U; t < n_steps; ++t) {
                double gated[T4_DIM], proj[T4_DIM], post[T4_DIM];
                for (uint32_t d = 0U; d < T4_DIM; ++d) {
                    double acc = 0.0;
                    for (uint32_t k = 0U; k < cfg->conv_k; ++k) {
                        if (t >= k) acc += (double)lw->conv_kernel_w[k * T4_DIM + d] * bx[t - k][d];
                    }
                    gated[d] = acc * c_gate[t][d];
                }
                ref_matvec(lw->conv_out_proj_w, NULL, gated, T4_DIM, T4_DIM, proj);
                if (lw->attn_post_norm_w) {
                    ref_rmsnorm(proj, lw->attn_post_norm_w, T4_DIM, (double)cfg->rms_eps, post);
                } else {
                    memcpy(post, proj, sizeof(post));
                }
                for (uint32_t d = 0U; d < T4_DIM; ++d) nxt[t][d] = cur[t][d] + post[d];
            }
        } else {
            static double q_all[T4_STEPS][T4_DIM];
            static double k_all[T4_STEPS][T4_KVH * T4_HDIM];
            static double v_all[T4_STEPS][T4_KVH * T4_HDIM];
            static double g_all[T4_STEPS][T4_HEADS];

            for (uint32_t t = 0U; t < n_steps; ++t) {
                double norm[T4_DIM];
                ref_rmsnorm(cur[t], lw->op_norm_w, T4_DIM, (double)cfg->rms_eps, norm);
                ref_matvec(lw->wq, NULL, norm, T4_DIM, T4_DIM, q_all[t]);
                ref_matvec(lw->wk, NULL, norm, T4_KVH * T4_HDIM, T4_DIM, k_all[t]);
                ref_matvec(lw->wv, NULL, norm, T4_KVH * T4_HDIM, T4_DIM, v_all[t]);
                if (lw->gate_w) {
                    ref_matvec(lw->gate_w, NULL, norm, T4_HEADS, T4_DIM, g_all[t]);
                }

                for (uint32_t h = 0U; h < T4_HEADS; ++h) {
                    ref_rmsnorm(q_all[t] + h * T4_HDIM, lw->q_norm_w, T4_HDIM,
                                (double)cfg->rms_eps, q_all[t] + h * T4_HDIM);
                }
                for (uint32_t h = 0U; h < T4_KVH; ++h) {
                    ref_rmsnorm(k_all[t] + h * T4_HDIM, lw->k_norm_w, T4_HDIM,
                                (double)cfg->rms_eps, k_all[t] + h * T4_HDIM);
                }
                ref_rope_inplace(q_all[t], T4_HEADS, T4_HDIM, t, (double)cfg->rope_theta);
                ref_rope_inplace(k_all[t], T4_KVH,   T4_HDIM, t, (double)cfg->rope_theta);
            }

            const double scale = 1.0 / sqrt((double)T4_HDIM);
            for (uint32_t t = 0U; t < n_steps; ++t) {
                uint32_t start = (t + 1U > cfg->swa_window) ? (t + 1U - cfg->swa_window) : 0U;
                double attn[T4_DIM] = {0}, proj[T4_DIM], post[T4_DIM];

                for (uint32_t h = 0U; h < T4_HEADS; ++h) {
                    uint32_t kvh = h / (T4_HEADS / T4_KVH);
                    double sc[T4_STEPS], mx = -1e300;
                    for (uint32_t s = start; s <= t; ++s) {
                        double dot = 0.0;
                        for (uint32_t d = 0U; d < T4_HDIM; ++d) {
                            dot += q_all[t][h * T4_HDIM + d] * k_all[s][kvh * T4_HDIM + d];
                        }
                        sc[s] = dot * scale;
                        if (sc[s] > mx) mx = sc[s];
                    }
                    double sum_e = 0.0;
                    for (uint32_t s = start; s <= t; ++s) { sc[s] = exp(sc[s] - mx); sum_e += sc[s]; }
                    double hgate = lw->gate_w ? ref_sigmoid(g_all[t][h]) : 1.0;
                    for (uint32_t d = 0U; d < T4_HDIM; ++d) {
                        double acc = 0.0;
                        for (uint32_t s = start; s <= t; ++s) {
                            acc += (sc[s] / sum_e) * v_all[s][kvh * T4_HDIM + d];
                        }
                        attn[h * T4_HDIM + d] = acc * hgate;
                    }
                }
                ref_matvec(lw->wo, NULL, attn, T4_DIM, T4_DIM, proj);
                if (lw->attn_post_norm_w) {
                    ref_rmsnorm(proj, lw->attn_post_norm_w, T4_DIM, (double)cfg->rms_eps, post);
                } else {
                    memcpy(post, proj, sizeof(post));
                }
                for (uint32_t d = 0U; d < T4_DIM; ++d) nxt[t][d] = cur[t][d] + post[d];
            }
        }

        /* SwiGLU FFN */
        for (uint32_t t = 0U; t < n_steps; ++t) {
            double norm[T4_DIM], gate[T4_FFN], up[T4_FFN], mid[T4_FFN], down[T4_DIM], post[T4_DIM];
            ref_rmsnorm(nxt[t], lw->ffn_norm_w, T4_DIM, (double)cfg->rms_eps, norm);
            ref_matvec(lw->w_gate, NULL, norm, T4_FFN, T4_DIM, gate);
            ref_matvec(lw->w_up,   NULL, norm, T4_FFN, T4_DIM, up);
            for (uint32_t i = 0U; i < T4_FFN; ++i) mid[i] = ref_silu(gate[i]) * up[i];
            ref_matvec(lw->w_down, NULL, mid, T4_DIM, T4_FFN, down);
            if (lw->ffn_post_norm_w) {
                ref_rmsnorm(down, lw->ffn_post_norm_w, T4_DIM, (double)cfg->rms_eps, post);
            } else {
                memcpy(post, down, sizeof(post));
            }
            for (uint32_t d = 0U; d < T4_DIM; ++d) cur[t][d] = nxt[t][d] + post[d];
        }
    }

    for (uint32_t t = 0U; t < n_steps; ++t) {
        double out_d[T4_DIM];
        ref_rmsnorm(cur[t], w->final_norm_w, T4_DIM, (double)cfg->rms_eps, out_d);
        for (uint32_t d = 0U; d < T4_DIM; ++d) out_hidden[t * T4_DIM + d] = (float)out_d[d];
    }
}

TDD_TEST(test_liquid_codec_8l_w30_batched_m12_m6_m1_oracle) {
    uint64_t rng = 0x4444C0DEC003ULL;
    lfm_vocoder_cfg_t cfg;
    lfm_vocoder_weights_t w;
    init_t4_codec_weights(&cfg, &w, false, &rng);

    uint16_t codes[T4_FRAMES * T4_CB];
    for (uint32_t i = 0U; i < T4_FRAMES * T4_CB; ++i) {
        codes[i] = (uint16_t)((i * 7U + 3U) % T4_VOCAB);
    }

    static float in_latents[T4_STEPS * T4_DIM];
    for (uint32_t f = 0U; f < T4_FRAMES; ++f) {
        float base[T4_DIM] = {0};
        for (uint32_t cb = 0U; cb < T4_CB; ++cb) {
            const float *row = g_t4_cb_embd + ((size_t)cb * T4_VOCAB + codes[f * T4_CB + cb]) * T4_DIM;
            for (uint32_t d = 0U; d < T4_DIM; ++d) base[d] += row[d];
        }
        for (uint32_t u = 0U; u < LFM3_CODEC_UPSAMPLE; ++u) {
            uint32_t step = f * LFM3_CODEC_UPSAMPLE + u;
            for (uint32_t d = 0U; d < T4_DIM; ++d) {
                in_latents[step * T4_DIM + d] = base[d] + g_t4_up_pos[u * T4_DIM + d];
            }
        }
    }

    static float ref_hidden[T4_STEPS * T4_DIM];
    ref_codec_8l_oracle(&cfg, &w, in_latents, T4_STEPS, ref_hidden);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_voc_arena, sizeof(g_voc_arena));
    lfm_vocoder_ctx_t voc;
    TDD_ASSERT_EQ_INT(lfm_vocoder_init_raw(&voc, &arena, &w, &cfg), LFM_AUDIO_OK);

    static float hid_m1[T4_STEPS * T4_DIM];
    static float hid_m6[T4_STEPS * T4_DIM];
    static float hid_m12[T4_STEPS * T4_DIM];

    tdd_nomalloc_arm();

    for (uint32_t t = 0U; t < T4_STEPS; ++t) {
        TDD_ASSERT_EQ_INT(lfm_vocoder_backbone_step(&voc, in_latents + t * T4_DIM, 1U,
                                                    hid_m1 + t * T4_DIM),
                          LFM_AUDIO_OK);
    }

    lfm_vocoder_reset(&voc);
    for (uint32_t t = 0U; t < T4_STEPS; t += 6U) {
        TDD_ASSERT_EQ_INT(lfm_vocoder_backbone_step(&voc, in_latents + t * T4_DIM, 6U,
                                                    hid_m6 + t * T4_DIM),
                          LFM_AUDIO_OK);
    }

    lfm_vocoder_reset(&voc);
    for (uint32_t t = 0U; t < T4_STEPS; t += 12U) {
        TDD_ASSERT_EQ_INT(lfm_vocoder_backbone_step(&voc, in_latents + t * T4_DIM, 12U,
                                                    hid_m12 + t * T4_DIM),
                          LFM_AUDIO_OK);
    }

    static float pcm_1f[T4_FRAMES * LFM3_CODEC_SAMPLES_PER_FRAME];
    static float pcm_2f[T4_FRAMES * LFM3_CODEC_SAMPLES_PER_FRAME];
    static float pcm_all[T4_FRAMES * LFM3_CODEC_SAMPLES_PER_FRAME];

    lfm_vocoder_reset(&voc);
    for (uint32_t f = 0U; f < T4_FRAMES; ++f) {
        TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, codes + f * T4_CB, 1U,
                                                    pcm_1f + (size_t)f * LFM3_CODEC_SAMPLES_PER_FRAME),
                          LFM_AUDIO_OK);
    }

    lfm_vocoder_reset(&voc);
    for (uint32_t f = 0U; f < T4_FRAMES; f += 2U) {
        TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, codes + f * T4_CB, 2U,
                                                    pcm_2f + (size_t)f * LFM3_CODEC_SAMPLES_PER_FRAME),
                          LFM_AUDIO_OK);
    }

    lfm_vocoder_reset(&voc);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, codes, T4_FRAMES, pcm_all), LFM_AUDIO_OK);

    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT(tdd_max_abs_diff(hid_m1, hid_m6,     T4_STEPS * T4_DIM) < 1e-5f);
    TDD_ASSERT(tdd_max_abs_diff(hid_m1, hid_m12,    T4_STEPS * T4_DIM) < 1e-5f);
    TDD_ASSERT(tdd_max_abs_diff(hid_m1, ref_hidden, T4_STEPS * T4_DIM) < 1e-4f);

    const size_t total_pcm = (size_t)T4_FRAMES * LFM3_CODEC_SAMPLES_PER_FRAME;
    TDD_ASSERT(tdd_max_abs_diff(pcm_1f, pcm_2f,  total_pcm) < 1e-4f);
    TDD_ASSERT(tdd_max_abs_diff(pcm_1f, pcm_all, total_pcm) < 1e-4f);
}

/* --------------------------------------------------------------------------
 * Test 4: Reset Idempotency, Invalid FSQ Code Bounds & Zero-Malloc Guard
 * -------------------------------------------------------------------------- */
TDD_TEST(test_vocoder_reset_bounds_and_zero_malloc) {
    uint64_t rng = 0x44445AFEA004ULL;
    lfm_vocoder_cfg_t cfg;
    lfm_vocoder_weights_t w;
    init_t4_codec_weights(&cfg, &w, false, &rng);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_voc_arena, sizeof(g_voc_arena));
    lfm_vocoder_ctx_t voc;

    TDD_ASSERT_EQ_INT(lfm_vocoder_init_raw(NULL, &arena, &w, &cfg), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_vocoder_init_raw(&voc, &arena, NULL, &cfg), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_vocoder_init_raw(&voc, &arena, &w, &cfg), LFM_AUDIO_OK);

    uint16_t good_codes[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    uint16_t bad_codes[12]  = {0, 1, 2, T4_VOCAB, 4, 5, 6, 7, 8, 9, 10, 11};

    static float pcm_a[LFM3_CODEC_SAMPLES_PER_FRAME];
    static float pcm_b[LFM3_CODEC_SAMPLES_PER_FRAME];

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, bad_codes, 1U, pcm_a), LFM_AUDIO_ERR_INVAL);

    lfm_vocoder_reset(&voc);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, good_codes, 1U, pcm_a), LFM_AUDIO_OK);

    lfm_vocoder_reset(&voc);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, good_codes, 1U, pcm_b), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT(tdd_max_abs_diff(pcm_a, pcm_b, LFM3_CODEC_SAMPLES_PER_FRAME) == 0.0f);
}

/* --------------------------------------------------------------------------
 * Test A: Algebraic GFSQ [8,7,6,6] Bijection, Normalization & Bounds (0 Malloc)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_algebraic_gfsq_8766_bijection_and_polar_spectral_head) {
    const uint32_t levels[4] = { 8U, 7U, 6U, 6U };
    float z[4];
    bool seen_tuple[8][7][6][6];
    memset(seen_tuple, 0, sizeof(seen_tuple));

    tdd_nomalloc_arm();

    for (uint32_t c = 0U; c < 2016U; ++c) {
        uint16_t code1 = (uint16_t)c;
        TDD_ASSERT_EQ_INT(lfm_fsq_decode_indices(&code1, 1U, levels, 4U,
                                                 LFM_FSQ_NORM_FLOOR_HALF, false, z),
                          LFM_AUDIO_OK);

        int d0 = (int)lrintf(z[0] * 4.0f + 4.0f);
        int d1 = (int)lrintf(z[1] * 3.0f + 3.0f);
        int d2 = (int)lrintf(z[2] * 3.0f + 3.0f);
        int d3 = (int)lrintf(z[3] * 3.0f + 3.0f);
        TDD_ASSERT(d0 >= 0 && d0 < 8 && d1 >= 0 && d1 < 7 && d2 >= 0 && d2 < 6 && d3 >= 0 && d3 < 6);
        TDD_ASSERT(!seen_tuple[d0][d1][d2][d3]);
        seen_tuple[d0][d1][d2][d3] = true;
    }

    uint16_t c_zero = 0U, c_max = 2015U, c_eos = 2016U;
    TDD_ASSERT_EQ_INT(lfm_fsq_decode_indices(&c_zero, 1U, levels, 4U, LFM_FSQ_NORM_FLOOR_HALF, false, z), LFM_AUDIO_OK);
    TDD_ASSERT_NEAR(z[0], -1.0f, 1e-6f);
    TDD_ASSERT_NEAR(z[1], -1.0f, 1e-6f);
    TDD_ASSERT_EQ_INT(lfm_fsq_decode_indices(&c_max, 1U, levels, 4U, LFM_FSQ_NORM_FLOOR_HALF, false, z), LFM_AUDIO_OK);
    TDD_ASSERT_NEAR(z[0],  0.75f, 1e-6f);
    TDD_ASSERT_NEAR(z[1],  1.00f, 1e-6f);
    TDD_ASSERT_NEAR(z[2],  2.0f / 3.0f, 1e-6f);

    TDD_ASSERT_EQ_INT(lfm_fsq_decode_indices(&c_max, 1U, levels, 4U, LFM_FSQ_NORM_SYMMETRIC, false, z), LFM_AUDIO_OK);
    TDD_ASSERT_NEAR(z[0], 1.0f, 1e-6f);
    TDD_ASSERT_NEAR(z[3], 1.0f, 1e-6f);

    uint16_t c_msb = 857U;
    TDD_ASSERT_EQ_INT(lfm_fsq_decode_indices(&c_msb, 1U, levels, 4U, LFM_FSQ_NORM_FLOOR_HALF, true, z), LFM_AUDIO_OK);
    TDD_ASSERT_NEAR(z[0], -0.25f, 1e-6f);
    TDD_ASSERT_NEAR(z[1], -1.0f / 3.0f, 1e-6f);
    TDD_ASSERT_NEAR(z[2],  1.0f / 3.0f, 1e-6f);
    TDD_ASSERT_NEAR(z[3],  2.0f / 3.0f, 1e-6f);

    TDD_ASSERT_EQ_INT(lfm_fsq_decode_indices(&c_eos, 1U, levels, 4U, LFM_FSQ_NORM_FLOOR_HALF, false, z),
                      LFM_AUDIO_ERR_INVAL);

    float raw[8] = {
        0.0f,  1.5f, 500.0f, -500.0f,
        0.0f,  0.7f,   1.2f,    0.5f
    };
    float re[4], im[4];
    TDD_ASSERT_EQ_INT(lfm_spec_head_to_complex(raw, 4U, LFM_SPEC_HEAD_POLAR_EXP, 10.0f, re, im), LFM_AUDIO_OK);

    TDD_ASSERT_NEAR(re[0], 1.0f, 1e-6f);
    TDD_ASSERT_NEAR(im[0], 0.0f, 1e-6f);
    TDD_ASSERT_NEAR(re[1], (float)(exp(1.5) * cos(0.7)), 1e-5f);
    TDD_ASSERT_NEAR(im[1], (float)(exp(1.5) * sin(0.7)), 1e-5f);
    TDD_ASSERT_NEAR(re[2], (float)(exp(10.0) * cos(1.2)), 1e-1f);
    TDD_ASSERT_NEAR(im[2], (float)(exp(10.0) * sin(1.2)), 1e-1f);
    TDD_ASSERT(isfinite(re[3]) && isfinite(im[3]) && fabsf(re[3]) < 1e-30f);

    float raw_int[8] = { 0.0f, 0.0f, 1.5f, 0.7f, 500.0f, 1.2f, -500.0f, 0.5f };
    float re_i[4], im_i[4];
    TDD_ASSERT_EQ_INT(lfm_spec_head_to_complex(raw_int, 4U, LFM_SPEC_HEAD_POLAR_EXP_INTERLEAVED, 10.0f, re_i, im_i),
                      LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(re, re_i, 4U) == 0.0f);
    TDD_ASSERT(tdd_max_abs_diff(im, im_i, 4U) == 0.0f);

    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
}

/* --------------------------------------------------------------------------
 * Test B: Dynamic COLA Envelope Normalization (Custom Hamming Window + Flush)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_istft_dynamic_cola_envelope_custom_hamming_and_flush) {
    static LFM_ALIGN64 uint8_t istft_arena_mem[128 * 1024];
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, istft_arena_mem, sizeof(istft_arena_mem));

    lfm_istft_1280_t istft;
    TDD_ASSERT_EQ_INT(lfm_istft_1280_init(&istft, &arena), LFM_AUDIO_OK);

    float hamming[LFM3_CODEC_N_FFT];
    const double two_pi = 2.0 * K_PI;
    for (uint32_t i = 0U; i < LFM3_CODEC_N_FFT; ++i) {
        hamming[i] = (float)(0.54 - 0.46 * cos(two_pi * (double)i / (double)LFM3_CODEC_N_FFT));
    }

    /* Windowed constant-1.0f Hamming spectrum: hamming[n] = 0.54 - 0.46*cos(2*pi*n/N) */
    static float re[LFM3_CODEC_FREQ_BINS];
    static float im[LFM3_CODEC_FREQ_BINS];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    re[0] = (float)LFM3_CODEC_N_FFT * 0.54f;
    re[1] = -(float)LFM3_CODEC_N_FFT * 0.23f;

    static float out_dyn[8 * 320 + 960];
    static float out_std[8 * 320];

    tdd_nomalloc_arm();

    TDD_ASSERT_EQ_INT(lfm_istft_1280_set_window(&istft, hamming), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_istft_1280_set_cola_mode(&istft, LFM_ISTFT_COLA_DYNAMIC_ENVELOPE, 1e-8f), LFM_AUDIO_OK);
    for (uint32_t h = 0U; h < 8U; ++h) {
        TDD_ASSERT_EQ_INT(lfm_istft_1280_step(&istft, re, im, out_dyn + (size_t)h * 320U), LFM_AUDIO_OK);
    }
    TDD_ASSERT_EQ_INT(lfm_istft_1280_flush(&istft, out_dyn + 8U * 320U), LFM_AUDIO_OK);

    TDD_ASSERT_EQ_INT(lfm_istft_1280_set_cola_mode(&istft, LFM_ISTFT_COLA_STEADY_STATE, 1e-8f), LFM_AUDIO_OK);
    lfm_istft_1280_reset(&istft);
    for (uint32_t h = 0U; h < 8U; ++h) {
        TDD_ASSERT_EQ_INT(lfm_istft_1280_step(&istft, re, im, out_std + (size_t)h * 320U), LFM_AUDIO_OK);
    }

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);

    for (uint32_t i = 0U; i < 8U * 320U + 960U; ++i) {
        TDD_ASSERT_NEAR(out_dyn[i], 1.0f, 1e-5f);
    }
    for (uint32_t i = 3U * 320U; i < 8U * 320U; ++i) {
        TDD_ASSERT_NEAR(out_std[i], 1.0f, 1e-5f);
    }
}

/* --------------------------------------------------------------------------
 * Test C: End-to-End LiquidCodec (GFSQ -> from_quantizer -> Polar -> COLA)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_vocoder_e2e_gfsq_polar_cola_and_mt_parity_zero_malloc) {
    const uint32_t D        = 32U;
    const uint32_t UPSAMPLE = 6U;
    const uint32_t Z_DIM    = 48U;

    static float fq_w_6d[6 * 32 * 48];
    static float fq_b_6d[6 * 32];
    static float final_ln[32];
    static float spec_w[2 * LFM3_CODEC_FREQ_BINS * 32];
    static float spec_b[2 * LFM3_CODEC_FREQ_BINS];
    static float pcm_st[2 * LFM3_CODEC_SAMPLES_PER_FRAME];
    static float pcm_mt[2 * LFM3_CODEC_SAMPLES_PER_FRAME];
    static LFM_ALIGN64 uint8_t a_voc_mem[1024 * 1024];
    static LFM_ALIGN64 uint8_t a_tp_mem[256 * 1024];

    for (uint32_t i = 0U; i < 6U * D * Z_DIM; ++i) fq_w_6d[i] = 0.05f * sinf((float)(i + 1U) * 0.13f);
    for (uint32_t i = 0U; i < 6U * D; ++i)         fq_b_6d[i] = 0.01f * cosf((float)i * 0.17f);
    for (uint32_t i = 0U; i < D; ++i)              final_ln[i] = 1.0f;
    for (uint32_t i = 0U; i < 2U * LFM3_CODEC_FREQ_BINS * D; ++i) {
        spec_w[i] = 0.04f * sinf((float)(i + 1U) * 0.07f);
    }
    for (uint32_t k = 0U; k < LFM3_CODEC_FREQ_BINS; ++k) {
        spec_b[k]                       = -2.0f;
        spec_b[LFM3_CODEC_FREQ_BINS + k] = 0.1f * (float)(k & 7U);
    }

    lfm_vocoder_weights_t w;
    memset(&w, 0, sizeof(w));
    w.from_quantizer_w       = fq_w_6d;
    w.from_quantizer_b       = fq_b_6d;
    w.from_quantizer_out_dim = UPSAMPLE * D;
    w.final_norm_w           = final_ln;
    w.spec_head_w            = spec_w;
    w.spec_head_b            = spec_b;

    lfm_vocoder_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers           = 0U;
    cfg.d_model            = D;
    cfg.n_codebooks        = 12U;
    cfg.vocab_per_cb       = 2016U;
    cfg.upsample_factor    = UPSAMPLE;
    cfg.max_batch_m        = 12U;
    cfg.rms_eps            = 1e-5f;
    cfg.spec_head_mode     = LFM_SPEC_HEAD_POLAR_EXP;
    cfg.spec_mag_clamp_max = 10.0f;
    cfg.use_algebraic_fsq  = true;
    cfg.fsq_dims           = 4U;
    cfg.fsq_levels[0] = 8U; cfg.fsq_levels[1] = 7U; cfg.fsq_levels[2] = 6U; cfg.fsq_levels[3] = 6U;
    cfg.istft_cola_mode    = LFM_ISTFT_COLA_DYNAMIC_ENVELOPE;

    lfm_arena_t voc_arena, tp_arena;
    lfm_arena_init_buf(&voc_arena, a_voc_mem, sizeof(a_voc_mem));
    lfm_arena_init_buf(&tp_arena,  a_tp_mem,  sizeof(a_tp_mem));

    lfm_vocoder_ctx_t voc;
    TDD_ASSERT_EQ_INT(lfm_vocoder_init_raw(&voc, &voc_arena, &w, &cfg), LFM_AUDIO_OK);

    lfm_tp_cfg_t tpcfg = { .n_threads = 3U, .spin_us = 40U, .pin_cores = false, .reserve_core0 = true };
    lfm_threadpool_t tp;
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &tp_arena, &tpcfg), LFM_AUDIO_OK);

    const uint16_t frames[24] = {
        0U, 17U, 255U, 512U, 1024U, 1500U, 2015U, 42U, 99U, 777U, 1234U, 888U,
        11U, 300U, 600U, 900U, 1200U, 1800U, 2000U, 5U, 77U, 444U, 999U, 1600U
    };

    tdd_nomalloc_arm();

    TDD_ASSERT_EQ_INT(lfm_vocoder_set_threadpool(&voc, NULL), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, frames, 2U, pcm_st), LFM_AUDIO_OK);

    lfm_vocoder_reset(&voc);
    TDD_ASSERT_EQ_INT(lfm_vocoder_set_threadpool(&voc, &tp), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, frames, 2U, pcm_mt), LFM_AUDIO_OK);

    uint64_t hits = tdd_nomalloc_disarm_and_count();

    (void)lfm_vocoder_set_threadpool(&voc, NULL);
    lfm_tp_destroy(&tp);

    TDD_ASSERT_EQ_INT(hits, 0);
    TDD_ASSERT(tdd_max_abs_diff(pcm_st, pcm_mt, 2U * LFM3_CODEC_SAMPLES_PER_FRAME) == 0.0f);

    double rms = 0.0;
    for (uint32_t i = 0U; i < 2U * LFM3_CODEC_SAMPLES_PER_FRAME; ++i) {
        TDD_ASSERT(isfinite(pcm_st[i]));
        rms += (double)pcm_st[i] * (double)pcm_st[i];
    }
    rms = sqrt(rms / (double)(2U * LFM3_CODEC_SAMPLES_PER_FRAME));
    TDD_ASSERT(rms > 1e-4);
}

/* --------------------------------------------------------------------------
 * Test D: Sandwich Post-Norms + quant_first->in_proj (a.gen.wav) Oracle
 * -------------------------------------------------------------------------- */
TDD_TEST(test_vocoder_sandwich_post_norms_and_in_proj_oracle) {
    uint64_t rng = 0x5A11DC0DE00DU;
    lfm_vocoder_cfg_t cfg;
    lfm_vocoder_weights_t w;
    init_t4_codec_weights(&cfg, &w, true, &rng);

    static float fq_w[16 * 48];
    static float fq_b[16];
    static float in_w[T4_DIM * 16];
    static float in_b[T4_DIM];
    fill_det(fq_w, 16U * 48U, 0.10f, &rng);
    fill_det(fq_b, 16U,       0.05f, &rng);
    fill_det(in_w, T4_DIM * 16U, 0.12f, &rng);
    fill_det(in_b, T4_DIM,       0.04f, &rng);

    cfg.use_algebraic_fsq  = true;
    cfg.fsq_dims           = 4U;
    cfg.fsq_levels[0] = 8U; cfg.fsq_levels[1] = 7U; cfg.fsq_levels[2] = 6U; cfg.fsq_levels[3] = 6U;
    cfg.vocab_per_cb       = 2016U;
    cfg.spec_head_mode     = LFM_SPEC_HEAD_POLAR_EXP;
    cfg.spec_mag_clamp_max = 10.0f;

    w.fsq_cb_embd            = NULL;
    w.upsample_pos_embd      = NULL;
    w.from_quantizer_w       = fq_w;
    w.from_quantizer_b       = fq_b;
    w.from_quantizer_out_dim = 16U;
    w.in_proj_w              = in_w;
    w.in_proj_b              = in_b;

    uint16_t codes[T4_FRAMES * T4_CB];
    for (uint32_t i = 0U; i < T4_FRAMES * T4_CB; ++i) {
        codes[i] = (uint16_t)((i * 131U + 19U) % 2016U);
    }

    /* Reference 6x repeated projected latents for backbone oracle */
    static float in_latents[T4_STEPS * T4_DIM];
    for (uint32_t f = 0U; f < T4_FRAMES; ++f) {
        float z[48];
        TDD_ASSERT_EQ_INT(lfm_fsq_decode_indices(codes + f * T4_CB, T4_CB, cfg.fsq_levels, 4U,
                                                 LFM_FSQ_NORM_FLOOR_HALF, false, z),
                          LFM_AUDIO_OK);
        double zd[48], p1[16], p2[T4_DIM];
        for (uint32_t i = 0U; i < 48U; ++i) zd[i] = (double)z[i];
        ref_matvec(fq_w, fq_b, zd, 16U, 48U, p1);
        ref_matvec(in_w, in_b, p1, T4_DIM, 16U, p2);
        for (uint32_t u = 0U; u < LFM3_CODEC_UPSAMPLE; ++u) {
            uint32_t step = f * LFM3_CODEC_UPSAMPLE + u;
            for (uint32_t d = 0U; d < T4_DIM; ++d) in_latents[step * T4_DIM + d] = (float)p2[d];
        }
    }

    static float ref_hidden[T4_STEPS * T4_DIM];
    ref_codec_8l_oracle(&cfg, &w, in_latents, T4_STEPS, ref_hidden);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_voc_arena, sizeof(g_voc_arena));
    lfm_vocoder_ctx_t voc;
    TDD_ASSERT_EQ_INT(lfm_vocoder_init_raw(&voc, &arena, &w, &cfg), LFM_AUDIO_OK);

    static float got_hidden[T4_STEPS * T4_DIM];
    static float got_pcm[T4_FRAMES * LFM3_CODEC_SAMPLES_PER_FRAME];
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_vocoder_backbone_step(&voc, in_latents, 12U, got_hidden), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_vocoder_backbone_step(&voc, in_latents + 12U * T4_DIM, 24U, got_hidden + 12U * T4_DIM),
                      LFM_AUDIO_OK);
    lfm_vocoder_reset(&voc);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, codes, T4_FRAMES, got_pcm), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT(tdd_max_abs_diff(got_hidden, ref_hidden, T4_STEPS * T4_DIM) < 1e-4f);
    for (size_t i = 0U; i < (size_t)T4_FRAMES * LFM3_CODEC_SAMPLES_PER_FRAME; ++i) {
        TDD_ASSERT(isfinite(got_pcm[i]));
    }
}

/* --------------------------------------------------------------------------
 * Test 5 (Tier 2): Golden 24 kHz PCM SNR Parity vs LFM3-Audio-2B LiquidCodec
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

TDD_TEST(test_tier2_golden_lfm3_vocoder_24k_snr) {
    const char *codes_path = "tests/fixtures/phase4_codec_in_codes.bin";
    const char *pcm_path   = "tests/fixtures/phase4_pcm_24k.bin";
    const char *bb_gguf    = getenv("LFM_BACKBONE_GGUF");
    const char *mm_gguf    = getenv("LFM_MMPROJ_GGUF");

    size_t c_bytes = 0U, p_bytes = 0U;
    if (!get_file_size(codes_path, &c_bytes) || !get_file_size(pcm_path, &p_bytes) ||
        !bb_gguf || !mm_gguf) {
#ifdef LFM_REQUIRE_GOLDEN
        TDD_FAIL("Missing required Phase 4 golden fixtures or LFM_BACKBONE_GGUF / LFM_MMPROJ_GGUF");
#else
        fprintf(stdout, "    [SKIP] Golden Phase 4 fixtures or GGUF env vars not set\n");
        return;
#endif
    }

    uint32_t n_frames  = (uint32_t)(c_bytes / (12U * sizeof(uint16_t)));
    uint32_t n_samples = (uint32_t)(p_bytes / sizeof(float));
    TDD_ASSERT(n_frames >= 1U && n_frames <= 64U);
    TDD_ASSERT(n_samples <= 64U * LFM3_CODEC_SAMPLES_PER_FRAME);

    static uint16_t in_codes[64 * 12];
    static float    ref_pcm[64 * LFM3_CODEC_SAMPLES_PER_FRAME];
    static float    got_batch[64 * LFM3_CODEC_SAMPLES_PER_FRAME];
    static float    got_stream[64 * LFM3_CODEC_SAMPLES_PER_FRAME];

    FILE *fc = fopen(codes_path, "rb");
    TDD_ASSERT(fc != NULL);
    TDD_ASSERT(fread(in_codes, sizeof(uint16_t), (size_t)n_frames * 12U, fc) == (size_t)n_frames * 12U);
    fclose(fc);
    TDD_ASSERT(tdd_load_f32_bin(pcm_path, ref_pcm, n_samples));

    lfm_dual_gguf_t gguf = {0};
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&gguf, bb_gguf, mm_gguf), LFM_AUDIO_OK);

    lfm_vocoder_cfg_t cfg = {
        .n_layers = 8U, .d_model = 512U, .swa_window = 30U,
        .n_codebooks = 12U, .vocab_per_cb = 2016U, .upsample_factor = 6U,
        .max_batch_m = 24U, .rms_eps = 1e-5f, .rope_theta = 1000000.0f
    };

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_voc_arena, sizeof(g_voc_arena));
    lfm_vocoder_ctx_t voc;
    TDD_ASSERT_EQ_INT(lfm_vocoder_init(&voc, &arena, &gguf, NULL, &cfg), LFM_AUDIO_OK);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, in_codes, n_frames, got_batch), LFM_AUDIO_OK);

    lfm_vocoder_reset(&voc);
    for (uint32_t f = 0U; f < n_frames; f += 2U) {
        uint32_t take = (n_frames - f < 2U) ? (n_frames - f) : 2U;
        TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, in_codes + (size_t)f * 12U, take,
                                                    got_stream + (size_t)f * LFM3_CODEC_SAMPLES_PER_FRAME),
                          LFM_AUDIO_OK);
    }
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    uint32_t cmp_len = n_samples < (n_frames * LFM3_CODEC_SAMPLES_PER_FRAME)
                           ? n_samples
                           : (n_frames * LFM3_CODEC_SAMPLES_PER_FRAME);
    double snr_batch  = tdd_snr_db(ref_pcm, got_batch,  cmp_len);
    double snr_stream = tdd_snr_db(ref_pcm, got_stream, cmp_len);
    fprintf(stdout, "    [GOLDEN] %u frames: 24kHz SNR batch=%.2f dB stream=%.2f dB\n",
            n_frames, snr_batch, snr_stream);

    lfm_dual_gguf_close(&gguf);
    TDD_ASSERT(snr_batch  > 60.0);
    TDD_ASSERT(snr_stream > 60.0);
}

int main(void) {
    TDD_RUN(test_irfft1280_mixed_radix_naive_idft_and_parseval);
    TDD_RUN(test_istft1280_streaming_ola_sine_sweep_snr_gt_110db);
    TDD_RUN(test_liquid_codec_8l_w30_batched_m12_m6_m1_oracle);
    TDD_RUN(test_vocoder_reset_bounds_and_zero_malloc);
    TDD_RUN(test_algebraic_gfsq_8766_bijection_and_polar_spectral_head);
    TDD_RUN(test_istft_dynamic_cola_envelope_custom_hamming_and_flush);
    TDD_RUN(test_vocoder_e2e_gfsq_polar_cola_and_mt_parity_zero_malloc);
    TDD_RUN(test_vocoder_sandwich_post_norms_and_in_proj_oracle);
    TDD_RUN(test_tier2_golden_lfm3_vocoder_24k_snr);
    return tdd_summary("Phase 4: LiquidCodec & 1280-pt ISTFT");
}
