#include <math.h>
#include <stdio.h>
#include <string.h>
#include "lfm_audio_dsp.h"
#include "tdd_harness.h"

static const double K_PI = 3.14159265358979323846;

static LFM_ALIGN64 uint8_t g_dsp_arena[512 * 1024];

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

/* --------------------------------------------------------------------------
 * Reference Oracles (Double Precision, Independent of Engine Internals)
 * -------------------------------------------------------------------------- */

static void ref_naive_rfft_400(const float in[400], double out_re[201], double out_im[201]) {
    for (uint32_t k = 0U; k <= 200U; ++k) {
        double re = 0.0;
        double im = 0.0;
        double base = -2.0 * K_PI * (double)k / 400.0;
        for (uint32_t n = 0U; n < 400U; ++n) {
            double ang = base * (double)n;
            re += (double)in[n] * cos(ang);
            im += (double)in[n] * sin(ang);
        }
        out_re[k] = re;
        out_im[k] = im;
    }
}

static double ref_hz_to_mel_slaney(double hz) {
    const double f_sp        = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = min_log_hz / f_sp; /* 15.0 */
    const double logstep     = log(6.4) / 27.0;
    if (hz >= min_log_hz) {
        return min_log_mel + log(hz / min_log_hz) / logstep;
    }
    return hz / f_sp;
}

static double ref_mel_to_hz_slaney(double mel) {
    const double f_sp        = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = min_log_hz / f_sp; /* 15.0 */
    const double logstep     = log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return min_log_hz * exp(logstep * (mel - min_log_mel));
    }
    return mel * f_sp;
}

static void ref_build_dense_slaney_fb(double fb[128][201], double sample_rate,
                                      double f_min, double f_max) {
    double mel_min = ref_hz_to_mel_slaney(f_min);
    double mel_max = ref_hz_to_mel_slaney(f_max);

    double f_pts[130];
    for (uint32_t i = 0U; i < 130U; ++i) {
        double m = mel_min + (mel_max - mel_min) * (double)i / 129.0;
        f_pts[i] = ref_mel_to_hz_slaney(m);
    }

    for (uint32_t m = 0U; m < 128U; ++m) {
        double f_left   = f_pts[m];
        double f_center = f_pts[m + 1U];
        double f_right  = f_pts[m + 2U];
        double enorm    = 2.0 / (f_right - f_left);

        for (uint32_t k = 0U; k <= 200U; ++k) {
            double freq  = (double)k * (sample_rate / 400.0);
            double lower = (freq - f_left) / (f_center - f_left);
            double upper = (f_right - freq) / (f_right - f_center);
            double w     = lower < upper ? lower : upper;
            fb[m][k]     = (w > 0.0) ? (w * enorm) : 0.0;
        }
    }
}

static void ref_dense_lfm3_log10_affine(const double fb[128][201], const double power[201],
                                        double log_floor, double offset, double divisor,
                                        float out_mel[128]) {
    for (uint32_t m = 0U; m < 128U; ++m) {
        double e = 0.0;
        for (uint32_t k = 0U; k <= 200U; ++k) {
            e += fb[m][k] * power[k];
        }
        double lv = (e > 0.0) ? log10(e) : log_floor;
        if (lv < log_floor) lv = log_floor;
        out_mel[m] = (float)((lv + offset) / divisor);
    }
}

static uint32_t ref_lfm3_num_frames(uint32_t n_samples) {
    if (n_samples == 0U) return 0U;
    if (n_samples < 400U) return 1U;
    uint32_t rem = (n_samples - 400U) % 160U;
    uint32_t padded = (rem == 0U) ? n_samples : (n_samples + (160U - rem));
    return 1U + (padded - 400U) / 160U;
}

/* --------------------------------------------------------------------------
 * Test 1: 400-pt Mixed-Radix RFFT vs Naive DFT + Parseval Energy
 * -------------------------------------------------------------------------- */
TDD_TEST(test_rfft400_naive_dft_parity_and_parseval) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_dsp_arena, sizeof(g_dsp_arena));

    lfm_mel_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_mel_init(&ctx, &arena, 16000.0f, 0.0f, 8000.0f,
                                   LFM3_MEL_LOG10_FLOOR, LFM3_MEL_NORM_OFFSET,
                                   LFM3_MEL_NORM_DIVISOR),
                      LFM_AUDIO_OK);
    TDD_ASSERT(((uintptr_t)ctx.hann_win    & 63U) == 0U);
    TDD_ASSERT(((uintptr_t)ctx.fft_scratch & 63U) == 0U);
    TDD_ASSERT(((uintptr_t)ctx.power_bins  & 63U) == 0U);

    uint64_t rng = 0xDEADBEEF42ULL;
    for (int tc = 0; tc < 2; ++tc) {
        float in[400];
        double time_energy = 0.0;

        for (uint32_t n = 0U; n < 400U; ++n) {
            if (tc == 0) {
                double s = 0.35
                         + 0.80 * sin(2.0 * K_PI * 13.0  * (double)n / 400.0)
                         - 0.45 * cos(2.0 * K_PI * 61.0  * (double)n / 400.0)
                         + 0.25 * sin(2.0 * K_PI * 173.0 * (double)n / 400.0)
                         + ((n & 1U) ? -0.15 : 0.15);
                in[n] = (float)s;
            } else {
                in[n] = det_f32(&rng);
            }
            time_energy += (double)in[n] * (double)in[n];
        }

        double ref_re[201], ref_im[201];
        ref_naive_rfft_400(in, ref_re, ref_im);

        float got_re[201], got_im[201];
        tdd_nomalloc_arm();
        TDD_ASSERT_EQ_INT(lfm_rfft_400(&ctx, in, got_re, got_im), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

        /* DC (k=0) and Nyquist (k=200) must be strictly real */
        TDD_ASSERT_NEAR(got_im[0],   0.0f, 1e-5f);
        TDD_ASSERT_NEAR(got_im[200], 0.0f, 1e-5f);

        double freq_energy = (double)got_re[0] * got_re[0] + (double)got_re[200] * got_re[200];
        for (uint32_t k = 0U; k <= 200U; ++k) {
            TDD_ASSERT_NEAR(got_re[k], (float)ref_re[k], 1e-4f);
            TDD_ASSERT_NEAR(got_im[k], (float)ref_im[k], 1e-4f);
            if (k > 0U && k < 200U) {
                freq_energy += 2.0 * ((double)got_re[k] * got_re[k] + (double)got_im[k] * got_im[k]);
            }
        }

        /* Parseval conservation: (1/400) * sum |X[k]|^2 == sum |x[n]|^2 */
        TDD_ASSERT_NEAR(freq_energy / 400.0, time_energy, 1e-3);
    }
}

/* --------------------------------------------------------------------------
 * Test 2: Sparse Slaney (128x201), log10 Clamp (-12.0) & Affine (x+4)/4
 * -------------------------------------------------------------------------- */
TDD_TEST(test_sparse_mel_slaney_log10_affine_parity) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_dsp_arena, sizeof(g_dsp_arena));

    lfm_mel_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_mel_init(&ctx, &arena, 16000.0f, 0.0f, 8000.0f,
                                   LFM3_MEL_LOG10_FLOOR, LFM3_MEL_NORM_OFFSET,
                                   LFM3_MEL_NORM_DIVISOR),
                      LFM_AUDIO_OK);

    /* 128 * 201 = 25,728 dense entries; sparse CSR must skip >96% zeros */
    TDD_ASSERT(ctx.mel_nnz >= 128U && ctx.mel_nnz <= 900U);

    static double dense_fb[128][201];
    ref_build_dense_slaney_fb(dense_fb, 16000.0, 0.0, 8000.0);

    for (uint32_t m = 0U; m < 128U; ++m) {
        lfm_mel_span_t sp = ctx.mel_spans[m];
        TDD_ASSERT(sp.len >= 1U);
        TDD_ASSERT((uint32_t)sp.start_bin + (uint32_t)sp.len <= 201U);
        TDD_ASSERT(sp.weight_offset + sp.len <= ctx.mel_nnz);

        for (uint32_t k = 0U; k <= 200U; ++k) {
            float got_w = 0.0f;
            if (k >= sp.start_bin && k < (uint32_t)sp.start_bin + (uint32_t)sp.len) {
                got_w = ctx.mel_weights[sp.weight_offset + (k - sp.start_bin)];
            }
            TDD_ASSERT_NEAR(got_w, (float)dense_fb[m][k], 1e-6f);
        }
    }

    /* Dense matmul vs sparse projection on 10 random positive power spectra */
    uint64_t rng = 0x112233445566ULL;
    float power_f[201], got_mel[128], ref_mel[128];
    double power_d[201];

    tdd_nomalloc_arm();
    for (int trial = 0; trial < 10; ++trial) {
        for (uint32_t k = 0U; k <= 200U; ++k) {
            float r = 0.5f * (det_f32(&rng) + 1.0f);
            power_f[k] = r * r * 100.0f;
            power_d[k] = (double)power_f[k];
        }
        TDD_ASSERT_EQ_INT(lfm_mel_project_sparse(&ctx, power_f, got_mel), LFM_AUDIO_OK);
        ref_dense_lfm3_log10_affine(dense_fb, power_d, -12.0, 4.0, 4.0, ref_mel);
        TDD_ASSERT(tdd_max_abs_diff(got_mel, ref_mel, 128U) < 1e-5f);
    }

    /* Silence (0.0) & sub-floor (1e-18) must both clamp to (-12 + 4) / 4 = -2.0f */
    memset(power_f, 0, sizeof(power_f));
    TDD_ASSERT_EQ_INT(lfm_mel_project_sparse(&ctx, power_f, got_mel), LFM_AUDIO_OK);
    for (uint32_t m = 0U; m < 128U; ++m) {
        TDD_ASSERT_NEAR(got_mel[m], -2.0f, 1e-6f);
    }

    for (uint32_t k = 0U; k <= 200U; ++k) power_f[k] = 1e-18f;
    TDD_ASSERT_EQ_INT(lfm_mel_project_sparse(&ctx, power_f, got_mel), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
    for (uint32_t m = 0U; m < 128U; ++m) {
        TDD_ASSERT_NEAR(got_mel[m], -2.0f, 1e-6f);
    }
}

/* --------------------------------------------------------------------------
 * Test 3: Streaming (160-sample & Jitter) + Flush == Exact LFM3 Right-Pad Oracle
 * -------------------------------------------------------------------------- */
TDD_TEST(test_streaming_and_flush_match_lfm3_right_pad_oracle) {
    /* 3,280 samples -> (3280-400) = 2880 (exact multiple of 160 -> 19 frames, flush=0)
     * 3,200 samples -> (3200-400) = 2800 (rem=80 -> 18 streamed + 1 flushed = 19 frames) */
    const uint32_t N_SAMPLES  = 3200U;
    const uint32_t EXP_STREAM = 18U;
    const uint32_t EXP_TOTAL  = 19U;

    static float pcm[3280];
    memset(pcm, 0, sizeof(pcm));
    uint64_t rng = 0xABCDEF0123456789ULL;
    for (uint32_t i = 0U; i < N_SAMPLES; ++i) {
        double t = (double)i / 16000.0;
        double phase = 2.0 * K_PI * (200.0 * t + 8000.0 * t * t);
        pcm[i] = (float)(0.6 * sin(phase) + 0.3 * cos(2.0 * K_PI * 1150.0 * t)
                         + 0.08 * (double)det_f32(&rng));
    }

    static double dense_fb[128][201];
    ref_build_dense_slaney_fb(dense_fb, 16000.0, 0.0, 8000.0);

    static float ref_frames[19 * 128];
    for (uint32_t f = 0U; f < EXP_TOTAL; ++f) {
        uint32_t start = f * 160U;
        float win_frame[400];
        for (uint32_t n = 0U; n < 400U; ++n) {
            double h = 0.5 * (1.0 - cos(2.0 * K_PI * (double)n / 400.0));
            win_frame[n] = (float)((double)pcm[start + n] * h);
        }
        double re[201], im[201], power[201];
        ref_naive_rfft_400(win_frame, re, im);
        for (uint32_t k = 0U; k <= 200U; ++k) {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        ref_dense_lfm3_log10_affine(dense_fb, power, -12.0, 4.0, 4.0, ref_frames + f * 128U);
    }

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_dsp_arena, sizeof(g_dsp_arena));
    lfm_mel_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_mel_init(&ctx, &arena, 16000.0f, 0.0f, 8000.0f,
                                   LFM3_MEL_LOG10_FLOOR, LFM3_MEL_NORM_OFFSET,
                                   LFM3_MEL_NORM_DIVISOR),
                      LFM_AUDIO_OK);

    static float out_batch[19 * 128];
    static float out_jitter[19 * 128];

    tdd_nomalloc_arm();

    /* Mode A: Batch push + flush */
    uint32_t n_push = 0U, n_flush = 0U;
    TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm, N_SAMPLES, out_batch, EXP_TOTAL, &n_push), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(n_push, EXP_STREAM);
    TDD_ASSERT_EQ_INT(lfm_mel_flush(&ctx, out_batch + n_push * 128U, EXP_TOTAL - n_push, &n_flush), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(n_flush, 1);

    /* Mode B: Irregular prime-sized mic jitter chunks + flush */
    lfm_mel_reset(&ctx);
    const uint32_t chunks[] = {37U, 113U, 251U, 7U, 503U, 19U, 311U, 89U, 419U, 61U, 999U, 391U};
    uint32_t n_jit = 0U, pos = 0U;
    for (size_t ci = 0; ci < sizeof(chunks) / sizeof(chunks[0]); ++ci) {
        uint32_t got = 0U;
        TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm + pos, chunks[ci],
                                           out_jitter + n_jit * 128U,
                                           EXP_TOTAL - n_jit, &got),
                          LFM_AUDIO_OK);
        pos   += chunks[ci];
        n_jit += got;
    }
    TDD_ASSERT_EQ_INT(pos, N_SAMPLES);
    TDD_ASSERT_EQ_INT(n_jit, EXP_STREAM);
    TDD_ASSERT_EQ_INT(lfm_mel_flush(&ctx, out_jitter + n_jit * 128U, EXP_TOTAL - n_jit, &n_flush), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(n_flush, 1);

    /* Edge case: Short clip (< 400 samples) emits 0 on push and 1 zero-padded frame on flush */
    lfm_mel_reset(&ctx);
    float short_out[128];
    uint32_t ns = 0U, nf = 0U;
    TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm, 120U, short_out, 1U, &ns), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(ns, 0);
    TDD_ASSERT_EQ_INT(lfm_mel_flush(&ctx, short_out, 1U, &nf), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(nf, 1);

    /* Edge case: Exact multiple (560 = 400 + 160 -> 2 frames) emits 0 on flush */
    lfm_mel_reset(&ctx);
    float exact_out[2 * 128];
    TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm, 560U, exact_out, 2U, &ns), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(ns, 2);
    TDD_ASSERT_EQ_INT(lfm_mel_flush(&ctx, short_out, 1U, &nf), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(nf, 0);

    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT(tdd_max_abs_diff(out_batch, out_jitter, EXP_TOTAL * 128U) < 1e-6f);
    TDD_ASSERT(tdd_max_abs_diff(out_batch, ref_frames, EXP_TOTAL * 128U) < 1e-4f);
}

/* --------------------------------------------------------------------------
 * Test 4: Reset Idempotency, Overflow Canary & Invalid-Arg Guard
 * -------------------------------------------------------------------------- */
TDD_TEST(test_reset_idempotency_and_bounds_safety) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_dsp_arena, sizeof(g_dsp_arena));

    lfm_mel_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_mel_init(NULL, &arena, 16000.0f, 0.0f, 8000.0f, -12.0f, 4.0f, 4.0f), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_mel_init(&ctx, &arena, 16000.0f, 0.0f, 8000.0f, -12.0f, 4.0f, 0.0f), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_mel_init(&ctx, &arena, 16000.0f, 5000.0f, 4000.0f, -12.0f, 4.0f, 4.0f), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_mel_init(&ctx, &arena, 16000.0f, 0.0f, 8000.0f, -12.0f, 4.0f, 4.0f), LFM_AUDIO_OK);

    float pcm[800];
    for (uint32_t i = 0U; i < 800U; ++i) pcm[i] = sinf(0.05f * (float)i);

    float small_out[2 * 128 + 1];
    const float CANARY = -98765.0f;
    small_out[2 * 128] = CANARY;
    uint32_t produced = 0U;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm, 800U, small_out, 2U, &produced), LFM_AUDIO_ERR_FULL);
    TDD_ASSERT_NEAR(small_out[2 * 128], CANARY, 1e-7f);

    float run1[3 * 128], run2[3 * 128];
    uint32_t n1 = 0U, n2 = 0U;
    lfm_mel_reset(&ctx);
    TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm, 800U, run1, 3U, &n1), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(n1, 3);

    lfm_mel_reset(&ctx);
    TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm, 800U, run2, 3U, &n2), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(n2, 3);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
    TDD_ASSERT(tdd_max_abs_diff(run1, run2, 3U * 128U) == 0.0f);
}

/* --------------------------------------------------------------------------
 * Test 5: Blackman-Harris Windowed-Sinc Resampler (V1.0 Anti-Aliasing)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_windowed_sinc_resampler_antialiasing_and_passband) {
    /* 1. 48 kHz -> 16 kHz: 12 kHz tone lies above 8 kHz dst Nyquist (aliases to 4 kHz under linear!)
     *    Blackman-Harris windowed sinc must reject it by > 75 dB while preserving 1 kHz passband. */
    const uint32_t src_sr = 48000U;
    const uint32_t dst_sr = 16000U;
    const uint32_t n_in   = 4800U; /* 100 ms */
    const uint32_t n_exp  = lfm_resample_sinc_out_len(n_in, src_sr, dst_sr);
    TDD_ASSERT_EQ_INT(n_exp, 1600);

    static float in_hi[4800];
    static float in_lo[4800];
    static float in_dc[4800];
    static float out_buf[1600];
    static float unity_buf[4800];
    const double two_pi = 6.28318530717958647692;

    for (uint32_t i = 0U; i < n_in; ++i) {
        in_hi[i] = (float)sin(two_pi * 12000.0 * (double)i / (double)src_sr);
        in_lo[i] = (float)sin(two_pi *  1000.0 * (double)i / (double)src_sr);
        in_dc[i] = 1.0f;
    }

    uint32_t got_hi = 0U, got_lo = 0U, got_dc = 0U, got_same = 0U;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_resample_sinc_f32(in_hi, n_in, src_sr, out_buf, 1600U, dst_sr, &got_hi), LFM_AUDIO_OK);
    double rms_hi = 0.0;
    for (uint32_t i = 100U; i < 1500U; ++i) rms_hi += (double)out_buf[i] * (double)out_buf[i];
    rms_hi = sqrt(rms_hi / 1400.0);

    TDD_ASSERT_EQ_INT(lfm_resample_sinc_f32(in_lo, n_in, src_sr, out_buf, 1600U, dst_sr, &got_lo), LFM_AUDIO_OK);
    double rms_lo = 0.0;
    for (uint32_t i = 100U; i < 1500U; ++i) rms_lo += (double)out_buf[i] * (double)out_buf[i];
    rms_lo = sqrt(rms_lo / 1400.0);

    TDD_ASSERT_EQ_INT(lfm_resample_sinc_f32(in_dc, n_in, src_sr, out_buf, 1600U, dst_sr, &got_dc), LFM_AUDIO_OK);
    float dc_err = 0.0f;
    for (uint32_t i = 100U; i < 1500U; ++i) {
        float d = fabsf(out_buf[i] - 1.0f);
        if (d > dc_err) dc_err = d;
    }

    /* Unity SR fast-copy path + invalid-arg guards */
    TDD_ASSERT_EQ_INT(lfm_resample_sinc_f32(in_lo, n_in, dst_sr, unity_buf, 4800U, dst_sr, &got_same), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(got_same, n_in);
    TDD_ASSERT(tdd_max_abs_diff(unity_buf, in_lo, n_in) == 0.0f);
    TDD_ASSERT_EQ_INT(lfm_resample_sinc_f32(NULL, n_in, src_sr, out_buf, 1600U, dst_sr, &got_same), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_resample_sinc_f32(in_lo, n_in, 0U, out_buf, 1600U, dst_sr, &got_same), LFM_AUDIO_ERR_INVAL);

    /* Upsampling 8 kHz -> 16 kHz sanity & short-buffer guard */
    static float up_out[3200];
    uint32_t got_up = 0U;
    TDD_ASSERT_EQ_INT(lfm_resample_sinc_f32(in_dc, 800U, 8000U, up_out, 3200U, 16000U, &got_up), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_resample_sinc_f32(in_dc, 800U, 8000U, up_out, 100U,  16000U, &got_up), LFM_AUDIO_ERR_NOMEM);
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    /* Expected: 1 kHz RMS ~ 1/sqrt(2) = 0.7071; 12 kHz alias rejected by > 75 dB */
    double atten_db = 20.0 * log10((rms_lo > 1e-12 ? rms_lo : 1e-12) / (rms_hi > 1e-12 ? rms_hi : 1e-12));
    TDD_ASSERT_EQ_INT(hits,   0);
    TDD_ASSERT_EQ_INT(got_hi, 1600);
    TDD_ASSERT_EQ_INT(got_lo, 1600);
    TDD_ASSERT_EQ_INT(got_dc, 1600);
    TDD_ASSERT_EQ_INT(got_up, 1600);
    TDD_ASSERT(fabs(rms_lo - 0.70710678) < 0.005);
    TDD_ASSERT(atten_db > 75.0);
    TDD_ASSERT(dc_err < 1e-5f);
}

/* --------------------------------------------------------------------------
 * Test 6 (Tier 2): Optional/Strict Golden .bin Parity vs LFM3-Audio-2B
 *   Compile with -DLFM_REQUIRE_GOLDEN=1 to fail if fixtures are missing.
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

TDD_TEST(test_tier2_golden_lfm3_log_mel_parity) {
    const char *pcm_path = "tests/fixtures/phase1_pcm_16k.bin";
    const char *mel_path = "tests/fixtures/phase1_log_mel.bin";
    const char *fb_path  = "tests/fixtures/phase1_mel_filters.bin";

    size_t pcm_bytes = 0U, mel_bytes = 0U;
    if (!get_file_size(pcm_path, &pcm_bytes) || !get_file_size(mel_path, &mel_bytes)) {
#ifdef LFM_REQUIRE_GOLDEN
        TDD_FAIL("Missing required golden fixtures (%s / %s)", pcm_path, mel_path);
#else
        fprintf(stdout, "    [SKIP] Golden fixtures not found in tests/fixtures/ (run tools/gen_golden_fixtures.py)\n");
        return;
#endif
    }

    uint32_t n_pcm    = (uint32_t)(pcm_bytes / sizeof(float));
    uint32_t n_frames = (uint32_t)(mel_bytes / (LFM3_MEL_BINS * sizeof(float)));
    TDD_ASSERT_EQ_INT(n_frames, ref_lfm3_num_frames(n_pcm));
    TDD_ASSERT(n_pcm <= 160000U && n_frames <= 1024U);

    static float pcm_buf[160000];
    static float ref_mel[1024 * 128];
    static float got_batch[1024 * 128];
    static float got_stream[1024 * 128];

    TDD_ASSERT(tdd_load_f32_bin(pcm_path, pcm_buf, n_pcm));
    TDD_ASSERT(tdd_load_f32_bin(mel_path, ref_mel, (size_t)n_frames * 128U));

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_dsp_arena, sizeof(g_dsp_arena));
    lfm_mel_ctx_t ctx;
    TDD_ASSERT_EQ_INT(lfm_mel_init(&ctx, &arena, 16000.0f, 0.0f, 8000.0f,
                                   LFM3_MEL_LOG10_FLOOR, LFM3_MEL_NORM_OFFSET,
                                   LFM3_MEL_NORM_DIVISOR),
                      LFM_AUDIO_OK);

    /* Optional filterbank exactness check if phase1_mel_filters.bin was dumped */
    size_t fb_bytes = 0U;
    if (get_file_size(fb_path, &fb_bytes) && fb_bytes == 128U * 201U * sizeof(float)) {
        static float ref_fb[128 * 201];
        TDD_ASSERT(tdd_load_f32_bin(fb_path, ref_fb, 128U * 201U));
        for (uint32_t m = 0U; m < 128U; ++m) {
            lfm_mel_span_t sp = ctx.mel_spans[m];
            for (uint32_t k = 0U; k <= 200U; ++k) {
                float w = (k >= sp.start_bin && k < (uint32_t)sp.start_bin + (uint32_t)sp.len)
                              ? ctx.mel_weights[sp.weight_offset + (k - sp.start_bin)]
                              : 0.0f;
                TDD_ASSERT_NEAR(w, ref_fb[m * 201U + k], 1e-6f);
            }
        }
    }

    tdd_nomalloc_arm();

    /* 1. Full batch push + flush */
    uint32_t got_p = 0U, got_f = 0U;
    TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm_buf, n_pcm, got_batch, n_frames, &got_p), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_mel_flush(&ctx, got_batch + (size_t)got_p * 128U, n_frames - got_p, &got_f), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(got_p + got_f, n_frames);

    /* 2. Streaming 160-sample (10 ms) chunks + flush */
    lfm_mel_reset(&ctx);
    uint32_t total_s = 0U;
    for (uint32_t off = 0U; off < n_pcm; off += 160U) {
        uint32_t take = (n_pcm - off < 160U) ? (n_pcm - off) : 160U;
        uint32_t emitted = 0U;
        TDD_ASSERT_EQ_INT(lfm_mel_push_pcm(&ctx, pcm_buf + off, take,
                                           got_stream + (size_t)total_s * 128U,
                                           n_frames - total_s, &emitted),
                          LFM_AUDIO_OK);
        total_s += emitted;
    }
    TDD_ASSERT_EQ_INT(lfm_mel_flush(&ctx, got_stream + (size_t)total_s * 128U, n_frames - total_s, &got_f), LFM_AUDIO_OK);
    total_s += got_f;
    TDD_ASSERT_EQ_INT(total_s, n_frames);

    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    float max_diff_batch  = tdd_max_abs_diff(got_batch,  ref_mel, (size_t)n_frames * 128U);
    float max_diff_stream = tdd_max_abs_diff(got_stream, ref_mel, (size_t)n_frames * 128U);
    fprintf(stdout, "    [GOLDEN] %u frames: max_abs_diff batch=%.3e stream=%.3e\n",
            n_frames, (double)max_diff_batch, (double)max_diff_stream);
    TDD_ASSERT(max_diff_batch  < 1e-4f);
    TDD_ASSERT(max_diff_stream < 1e-4f);
}

int main(void) {
    TDD_RUN(test_rfft400_naive_dft_parity_and_parseval);
    TDD_RUN(test_sparse_mel_slaney_log10_affine_parity);
    TDD_RUN(test_streaming_and_flush_match_lfm3_right_pad_oracle);
    TDD_RUN(test_reset_idempotency_and_bounds_safety);
    TDD_RUN(test_windowed_sinc_resampler_antialiasing_and_passband);
    TDD_RUN(test_tier2_golden_lfm3_log_mel_parity);
    return tdd_summary("Phase 1: Audio DSP Frontend (LFM3 n_fft=400)");
}
