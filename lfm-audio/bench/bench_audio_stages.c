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

#if defined(__linux__)
#include <sched.h>
#endif

#include "lfm_audio_common.h"
#include "lfm_audio_dsp.h"
#include "lfm_audio_enc.h"
#include "lfm_depth_fsm.h"
#include "lfm_gguf_mmproj.h"
#include "lfm_rt_pipeline.h"
#include "lfm_threadpool.h"
#include "lfm_vocoder.h"

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#define LFM_FRAME_BUDGET_US 80000.0 /* 80 ms per 12.5 Hz audio token */

static volatile float g_bench_sink = 0.0f;

typedef struct {
    uint32_t warmup;
    uint32_t iters;
    int32_t  pin_core;
    uint32_t threads_req; /* 0 -> auto N-1 for AoSoA MT Roofline */
    bool     compact;
    bool     aosoa_only;
} bench_opts_t;

typedef struct {
    double min_us;
    double p50_us;
    double p95_us;
    double mean_us;
} bench_stats_t;

/* --------------------------------------------------------------------------
 * Timing, Statistics & Fast Non-Subnormal Weight Slab Allocator
 * -------------------------------------------------------------------------- */

static inline uint64_t now_ns(void) {
    struct timespec ts;
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static bench_stats_t summarize_samples(double *us_samples, uint32_t n) {
    qsort(us_samples, (size_t)n, sizeof(double), cmp_double_asc);
    double sum = 0.0;
    for (uint32_t i = 0U; i < n; ++i) {
        sum += us_samples[i];
    }
    uint32_t p50_idx = n / 2U;
    uint32_t p95_idx = (uint32_t)((double)(n - 1U) * 0.95);
    return (bench_stats_t){
        .min_us  = us_samples[0],
        .p50_us  = us_samples[p50_idx],
        .p95_us  = us_samples[p95_idx],
        .mean_us = sum / (double)n
    };
}

static void print_row(const char *stage, bench_stats_t st, double weight_bytes_per_frame) {
    double rtf   = st.p50_us / LFM_FRAME_BUDGET_US;
    double xrt   = (st.p50_us > 0.0) ? (LFM_FRAME_BUDGET_US / st.p50_us) : 0.0;
    double bw_gb = (st.p50_us > 0.0 && weight_bytes_per_frame > 0.0)
                       ? (weight_bytes_per_frame / (st.p50_us * 1e3))
                       : 0.0;

    printf("%-34s | %9.2f | %9.2f | %9.2f | %6.3f | %7.1fx | %6.2f\n",
           stage, st.min_us, st.p50_us, st.p95_us, rtf, xrt, bw_gb);
}

typedef struct {
    uint8_t *base;
    size_t   cap;
    size_t   off;
} weight_slab_t;

static bool slab_open(weight_slab_t *s, size_t bytes) {
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
    s->base = (uint8_t *)p;
    s->cap  = bytes;
    s->off  = 0U;
    return true;
}

static void slab_close(weight_slab_t *s) {
    if (s->base && s->cap > 0U) {
        (void)munmap(s->base, s->cap);
    }
    s->base = NULL;
    s->cap  = 0U;
    s->off  = 0U;
}

static float *slab_alloc_f32(weight_slab_t *s, size_t count, float scale, uint64_t seed) {
    size_t bytes   = count * sizeof(float);
    size_t aligned = lfm_align_up(s->off, LFM_CACHE_LINE);
    if (aligned + bytes > s->cap) {
        fprintf(stderr, "FATAL: weight slab exhausted (need %zu MB, cap %zu MB)\n",
                (aligned + bytes) / (1024U * 1024U), s->cap / (1024U * 1024U));
        exit(1);
    }
    float *dst = (float *)(s->base + aligned);
    s->off = aligned + bytes;

    float tile[1024];
    uint64_t x = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0U; i < 1024U; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 40);
        float v = (((float)u / (float)(1U << 24)) * 2.0f - 1.0f) * scale;
        if (fabsf(v) < 1e-4f) v = (v >= 0.0f) ? 1e-4f : -1e-4f;
        tile[i] = v;
    }

    size_t pos = 0U;
    while (pos < count) {
        size_t chunk = (count - pos < 1024U) ? (count - pos) : 1024U;
        memcpy(dst + pos, tile, chunk * sizeof(float));
        pos += chunk;
    }
    return dst;
}

static float *slab_alloc_ones(weight_slab_t *s, size_t count) {
    float *dst = slab_alloc_f32(s, count, 0.01f, 0x1111ULL);
    for (size_t i = 0U; i < count; ++i) dst[i] += 1.0f;
    return dst;
}

/* --------------------------------------------------------------------------
 * Phase 1 Benchmark: 16 kHz 400-pt Mixed-Radix Log-Mel (80 ms = 1280 samples)
 * -------------------------------------------------------------------------- */

static void bench_phase1_dsp(const bench_opts_t *opts, double *samples) {
    weight_slab_t arena_mem;
    if (!slab_open(&arena_mem, 512U * 1024U)) exit(1);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, arena_mem.base, arena_mem.cap);

    lfm_mel_ctx_t mel;
    if (lfm_mel_init(&mel, &arena, 16000.0f, 0.0f, 8000.0f,
                     LFM3_MEL_LOG10_FLOOR, LFM3_MEL_NORM_OFFSET,
                     LFM3_MEL_NORM_DIVISOR) != LFM_AUDIO_OK) {
        fprintf(stderr, "FATAL: lfm_mel_init failed\n");
        exit(1);
    }

    LFM_ALIGN64 float pcm_80ms[1280];
    LFM_ALIGN64 float mel_out[16 * LFM3_MEL_BINS];
    for (uint32_t i = 0U; i < 1280U; ++i) {
        pcm_80ms[i] = 0.5f * sinf(0.11f * (float)i) + 0.25f * cosf(0.37f * (float)i);
    }

    uint32_t n_out = 0U;
    (void)lfm_mel_push_pcm(&mel, pcm_80ms, 400U, mel_out, 16U, &n_out);

    const uint32_t dsp_iters = opts->iters * 20U;
    double *fast_samples = (double *)calloc((size_t)dsp_iters, sizeof(double));
    if (!fast_samples) exit(1);

    for (uint32_t i = 0U; i < opts->warmup * 10U; ++i) {
        (void)lfm_mel_push_pcm(&mel, pcm_80ms, 1280U, mel_out, 16U, &n_out);
    }

    for (uint32_t i = 0U; i < dsp_iters; ++i) {
        uint64_t t0 = now_ns();
        (void)lfm_mel_push_pcm(&mel, pcm_80ms, 1280U, mel_out, 16U, &n_out);
        uint64_t t1 = now_ns();
        fast_samples[i] = (double)(t1 - t0) * 1e-3;
        g_bench_sink += mel_out[0];
    }

    print_row("P1: Log-Mel 400-pt (80ms/8fr)", summarize_samples(fast_samples, dsp_iters), 0.0);

    free(fast_samples);
    (void)samples;
    slab_close(&arena_mem);
}

/* --------------------------------------------------------------------------
 * Phase 2 Benchmark: 256-Ch Causal Conv2d + 17L LFM2 Encoder + MLP Projector
 * -------------------------------------------------------------------------- */

static void bench_phase2_encoder(const bench_opts_t *opts, double *samples) {
    const uint32_t C        = opts->compact ? 64U  : 256U;
    const uint32_t D        = opts->compact ? 192U : 768U;
    const uint32_t FFN      = opts->compact ? 512U : 2048U;
    const uint32_t LAYERS   = 17U;
    const uint32_t N_HEADS  = opts->compact ? 4U   : 12U;
    const uint32_t N_KVH    = opts->compact ? 2U   : 4U;
    const uint32_t HDIM     = D / N_HEADS;
    const uint32_t PROJ_HID = opts->compact ? 256U : 1024U;
    const uint32_t PROJ_OUT = opts->compact ? 512U : 2048U;
    const uint32_t MAX_SEQ  = 256U;

    const uint8_t sched[17] = {
        0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1
    };

    lfm_audio_enc_cfg_t cfg = {
        .mel_bins = 128U, .conv_channels = C, .enc_dim = D, .enc_ffn_dim = FFN,
        .enc_layers = LAYERS, .enc_n_heads = N_HEADS, .enc_n_kv_heads = N_KVH,
        .enc_head_dim = HDIM, .enc_conv_k = 3U, .enc_max_seq = MAX_SEQ,
        .enc_window_size = 32U, .proj_hidden_dim = PROJ_HID, .proj_out_dim = PROJ_OUT,
        .rms_eps = 1e-5f, .rope_theta = 1000000.0f, .proj_use_gelu = true
    };
    memcpy(cfg.layer_types, sched, LAYERS);

    size_t slab_bytes = opts->compact ? (64U * 1024U * 1024U) : (600U * 1024U * 1024U);
    weight_slab_t wslab, arena_mem;
    if (!slab_open(&wslab, slab_bytes) || !slab_open(&arena_mem, 16U * 1024U * 1024U)) exit(1);

    lfm_audio_enc_weights_t w = {0};
    lfm_enc_layer_weights_t lw[17];
    memset(lw, 0, sizeof(lw));

    w.stem.conv_start_w = slab_alloc_f32(&wslab, (size_t)C * 9U, 0.05f, 1U);
    w.stem.conv_start_b = slab_alloc_f32(&wslab, C, 0.01f, 2U);
    w.stem.conv_mid_w   = slab_alloc_f32(&wslab, (size_t)C * 9U, 0.05f, 3U);
    w.stem.conv_mid_b   = slab_alloc_f32(&wslab, C, 0.01f, 4U);
    w.stem.lin_mid_w    = slab_alloc_f32(&wslab, (size_t)C * C, 0.04f, 5U);
    w.stem.lin_mid_b    = slab_alloc_f32(&wslab, C, 0.01f, 6U);
    w.stem.conv_end_w   = slab_alloc_f32(&wslab, (size_t)C * 9U, 0.05f, 7U);
    w.stem.conv_end_b   = slab_alloc_f32(&wslab, C, 0.01f, 8U);
    w.stem.lin_end_w    = slab_alloc_f32(&wslab, (size_t)C * C, 0.04f, 9U);
    w.stem.lin_end_b    = slab_alloc_f32(&wslab, C, 0.01f, 10U);
    w.stem.lin_out_w    = slab_alloc_f32(&wslab, (size_t)D * C * 16U, 0.02f, 11U);
    w.stem.lin_out_b    = slab_alloc_f32(&wslab, D, 0.01f, 12U);
    size_t stem_bytes   = wslab.off;

    for (uint32_t l = 0U; l < LAYERS; ++l) {
        uint64_t sd = 100ULL + (uint64_t)l * 16ULL;
        lw[l].op_norm_w  = slab_alloc_ones(&wslab, D);
        lw[l].ffn_norm_w = slab_alloc_ones(&wslab, D);
        if (sched[l] == LFM_ENC_LAYER_SHORTCONV) {
            lw[l].conv_in_proj_w  = slab_alloc_f32(&wslab, (size_t)3U * D * D, 0.03f, sd + 1ULL);
            lw[l].conv_kernel_w   = slab_alloc_f32(&wslab, (size_t)3U * D,     0.08f, sd + 2ULL);
            lw[l].conv_out_proj_w = slab_alloc_f32(&wslab, (size_t)D * D,      0.03f, sd + 3ULL);
        } else {
            lw[l].wq       = slab_alloc_f32(&wslab, (size_t)D * D,              0.03f, sd + 4ULL);
            lw[l].wk       = slab_alloc_f32(&wslab, (size_t)(N_KVH * HDIM) * D, 0.03f, sd + 5ULL);
            lw[l].wv       = slab_alloc_f32(&wslab, (size_t)(N_KVH * HDIM) * D, 0.03f, sd + 6ULL);
            lw[l].wo       = slab_alloc_f32(&wslab, (size_t)D * D,              0.03f, sd + 7ULL);
            lw[l].q_norm_w = slab_alloc_ones(&wslab, HDIM);
            lw[l].k_norm_w = slab_alloc_ones(&wslab, HDIM);
        }
        lw[l].w_gate = slab_alloc_f32(&wslab, (size_t)FFN * D, 0.02f, sd + 8ULL);
        lw[l].w_up   = slab_alloc_f32(&wslab, (size_t)FFN * D, 0.02f, sd + 9ULL);
        lw[l].w_down = slab_alloc_f32(&wslab, (size_t)D * FFN, 0.02f, sd + 10ULL);
    }
    w.layers       = lw;
    w.final_norm_w = slab_alloc_ones(&wslab, D);
    size_t enc_bytes = wslab.off - stem_bytes;

    w.proj.norm_w = slab_alloc_ones(&wslab, D);
    w.proj.w1     = slab_alloc_f32(&wslab, (size_t)PROJ_HID * D,        0.03f, 501ULL);
    w.proj.b1     = slab_alloc_f32(&wslab, PROJ_HID,                    0.01f, 502ULL);
    w.proj.w2     = slab_alloc_f32(&wslab, (size_t)PROJ_OUT * PROJ_HID, 0.03f, 503ULL);
    w.proj.b2     = slab_alloc_f32(&wslab, PROJ_OUT,                    0.01f, 504ULL);
    size_t total_enc_bytes = wslab.off;

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, arena_mem.base, arena_mem.cap);
    lfm_audio_enc_ctx_t ctx;
    if (lfm_audio_enc_init_raw(&ctx, &arena, &w, &cfg) != LFM_AUDIO_OK) {
        fprintf(stderr, "FATAL: lfm_audio_enc_init_raw failed\n");
        exit(1);
    }

    LFM_ALIGN64 float mel_8[8 * 128];
    LFM_ALIGN64 float feat_768[768];
    LFM_ALIGN64 float out_768[768];
    LFM_ALIGN64 float embd_2048[2048];
    for (uint32_t i = 0U; i < 8U * 128U; ++i) mel_8[i] = 0.2f * sinf(0.03f * (float)i);

    uint32_t got = 0U;
    for (uint32_t i = 0U; i < opts->warmup; ++i) {
        (void)lfm_conv2d_subsample_step(&ctx, mel_8, 8U, feat_768, 1U, &got);
    }
    for (uint32_t i = 0U; i < opts->iters; ++i) {
        uint64_t t0 = now_ns();
        (void)lfm_conv2d_subsample_step(&ctx, mel_8, 8U, feat_768, 1U, &got);
        uint64_t t1 = now_ns();
        samples[i] = (double)(t1 - t0) * 1e-3;
        g_bench_sink += feat_768[0];
    }
    print_row("P2a: Conv2d Stem (8mel->1tok)", summarize_samples(samples, opts->iters), (double)stem_bytes);

    (void)lfm_audio_enc_reset(&ctx);
    for (uint32_t i = 0U; i < 64U; ++i) {
        (void)lfm_audio_enc_layers_step(&ctx, feat_768, 1U, out_768);
    }
    uint32_t kv_len = 64U;
    for (uint32_t i = 0U; i < opts->iters; ++i) {
        if (kv_len >= 192U) {
            (void)lfm_audio_enc_reset(&ctx);
            for (uint32_t p = 0U; p < 64U; ++p) (void)lfm_audio_enc_layers_step(&ctx, feat_768, 1U, out_768);
            kv_len = 64U;
        }
        uint64_t t0 = now_ns();
        (void)lfm_audio_enc_layers_step(&ctx, feat_768, 1U, out_768);
        uint64_t t1 = now_ns();
        samples[i] = (double)(t1 - t0) * 1e-3;
        kv_len++;
        g_bench_sink += out_768[0];
    }
    print_row("P2b: 17L LFM2 Enc (1tok, FP32)", summarize_samples(samples, opts->iters), (double)enc_bytes);

    (void)lfm_audio_enc_reset(&ctx);
    for (uint32_t i = 0U; i < opts->warmup; ++i) {
        (void)lfm_audio_enc_push_mel(&ctx, mel_8, 8U, embd_2048, 1U, &got);
    }
    uint32_t pos = opts->warmup;
    for (uint32_t i = 0U; i < opts->iters; ++i) {
        if (pos >= 200U) {
            (void)lfm_audio_enc_reset(&ctx);
            pos = 0U;
        }
        uint64_t t0 = now_ns();
        (void)lfm_audio_enc_push_mel(&ctx, mel_8, 8U, embd_2048, 1U, &got);
        uint64_t t1 = now_ns();
        samples[i] = (double)(t1 - t0) * 1e-3;
        pos++;
        g_bench_sink += embd_2048[0];
    }
    print_row("P2c: Full Audio Enc E2E (FP32)", summarize_samples(samples, opts->iters), (double)total_enc_bytes);

    slab_close(&arena_mem);
    slab_close(&wslab);
}

/* --------------------------------------------------------------------------
 * Phase 3 Benchmark: L1 MaskGIT M=12 (3L 1024-d, 3 Passes, Vocab 2017) + Sum
 * -------------------------------------------------------------------------- */

static void bench_phase3_maskgit(const bench_opts_t *opts, double *samples) {
    const uint32_t D      = opts->compact ? 256U : LFM3_DEPTH_DIM;
    const uint32_t FFN    = opts->compact ? 704U : 2816U;
    const uint32_t BB     = opts->compact ? 512U : LFM3_BACKBONE_DIM;
    const uint32_t LAYERS = LFM3_DEPTH_LAYERS;
    const uint32_t HEADS  = opts->compact ? 4U   : 16U;
    const uint32_t KVH    = opts->compact ? 2U   : 4U;
    const uint32_t HDIM   = D / HEADS;
    const uint32_t VOCAB  = opts->compact ? 512U : LFM3_CODEBOOK_SIZE;

    lfm_depth_cfg_t cfg = {
        .d_model = D, .ffn_dim = FFN, .backbone_dim = BB, .n_layers = LAYERS,
        .n_heads = HEADS, .n_kv_heads = KVH, .head_dim = HDIM,
        .n_codebooks = LFM3_FSQ_CODEBOOKS, .vocab_per_cb = VOCAB,
        .end_audio_code = VOCAB - 1U, .rms_eps = 1e-5f,
        .rope_theta = 1000000.0f,
        .reveal_schedule = {4U, 4U, 4U}
    };

    size_t slab_bytes = opts->compact ? (64U * 1024U * 1024U) : (640U * 1024U * 1024U);
    weight_slab_t wslab, arena_mem;
    if (!slab_open(&wslab, slab_bytes) || !slab_open(&arena_mem, 4U * 1024U * 1024U)) exit(1);

    lfm_depth_weights_t w = {0};
    lfm_depth_layer_weights_t lw[3];
    memset(lw, 0, sizeof(lw));

    w.backbone_proj_w  = slab_alloc_f32(&wslab, (size_t)D * BB, 0.02f, 1U);
    w.backbone_proj_b  = slab_alloc_f32(&wslab, D, 0.01f, 2U);
    w.mask_embd        = slab_alloc_f32(&wslab, (size_t)12U * D, 0.05f, 3U);
    w.pos_embd         = slab_alloc_f32(&wslab, (size_t)12U * D, 0.05f, 4U);
    w.depth_cb_embd    = slab_alloc_f32(&wslab, (size_t)12U * VOCAB * D, 0.04f, 5U);

    size_t layer_start = wslab.off;
    for (uint32_t l = 0U; l < LAYERS; ++l) {
        uint64_t sd = 200ULL + (uint64_t)l * 16ULL;
        lw[l].attn_norm_w = slab_alloc_ones(&wslab, D);
        lw[l].wq          = slab_alloc_f32(&wslab, (size_t)D * D,              0.03f, sd + 1ULL);
        lw[l].wk          = slab_alloc_f32(&wslab, (size_t)(KVH * HDIM) * D,   0.03f, sd + 2ULL);
        lw[l].wv          = slab_alloc_f32(&wslab, (size_t)(KVH * HDIM) * D,   0.03f, sd + 3ULL);
        lw[l].wo          = slab_alloc_f32(&wslab, (size_t)D * D,              0.03f, sd + 4ULL);
        lw[l].q_norm_w    = slab_alloc_ones(&wslab, HDIM);
        lw[l].k_norm_w    = slab_alloc_ones(&wslab, HDIM);
        lw[l].ffn_norm_w  = slab_alloc_ones(&wslab, D);
        lw[l].w_gate      = slab_alloc_f32(&wslab, (size_t)FFN * D,            0.02f, sd + 5ULL);
        lw[l].w_up        = slab_alloc_f32(&wslab, (size_t)FFN * D,            0.02f, sd + 6ULL);
        lw[l].w_down      = slab_alloc_f32(&wslab, (size_t)D * FFN,            0.02f, sd + 7ULL);
    }
    size_t layers_bytes = wslab.off - layer_start;

    w.layers           = lw;
    w.final_norm_w     = slab_alloc_ones(&wslab, D);
    w.lm_heads         = slab_alloc_f32(&wslab, (size_t)12U * VOCAB * D,  0.02f, 300ULL);
    w.backbone_cb_embd = slab_alloc_f32(&wslab, (size_t)12U * VOCAB * BB, 0.02f, 301ULL);

    double pass_bytes = (double)((size_t)D * BB * sizeof(float)
                               + layers_bytes
                               + (size_t)12U * VOCAB * D * sizeof(float));

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, arena_mem.base, arena_mem.cap);
    lfm_depth_ctx_t ctx;
    if (lfm_depth_init_raw(&ctx, &arena, &w, &cfg) != LFM_AUDIO_OK) {
        fprintf(stderr, "FATAL: lfm_depth_init_raw failed\n");
        exit(1);
    }

    LFM_ALIGN64 float h_bb[LFM3_BACKBONE_DIM];
    LFM_ALIGN64 float embd_out[LFM3_BACKBONE_DIM];
    for (uint32_t i = 0U; i < BB; ++i) h_bb[i] = 0.25f * sinf(0.02f * (float)i);

    uint16_t codes[12] = {0};
    uint64_t rng = 0xCAFEULL;

    for (uint32_t i = 0U; i < opts->warmup; ++i) {
        (void)lfm_depth_decode_frame(&ctx, h_bb, 0.0f, &rng, codes);
        (void)lfm_depth_sum_embeddings(&ctx, codes, embd_out);
    }
    for (uint32_t i = 0U; i < opts->iters; ++i) {
        uint64_t t0 = now_ns();
        (void)lfm_depth_decode_frame(&ctx, h_bb, 0.0f, &rng, codes);
        (void)lfm_depth_sum_embeddings(&ctx, codes, embd_out);
        uint64_t t1 = now_ns();
        samples[i] = (double)(t1 - t0) * 1e-3;
        g_bench_sink += embd_out[0] + (float)codes[0];
    }
    print_row("P3: MaskGIT 3-Pass M=12 (FP32)", summarize_samples(samples, opts->iters), pass_bytes * 3.0);

    slab_close(&arena_mem);
    slab_close(&wslab);
}

/* --------------------------------------------------------------------------
 * Phase 4 Benchmark: 1280-pt ISTFT + Batched LiquidCodec (M=1 vs M=6 vs M=12)
 * -------------------------------------------------------------------------- */

static void bench_phase4_vocoder(const bench_opts_t *opts, double *samples) {
    const uint32_t D      = opts->compact ? 128U : 512U;
    const uint32_t FFN    = opts->compact ? 384U : 1536U;
    const uint32_t LAYERS = 8U;
    const uint32_t HEADS  = opts->compact ? 4U   : 8U;
    const uint32_t KVH    = opts->compact ? 2U   : 4U;
    const uint32_t HDIM   = D / HEADS;
    const uint32_t VOCAB  = opts->compact ? 512U : LFM3_CODEBOOK_SIZE;
    const uint8_t  sched[8] = {0, 0, 1, 0, 0, 1, 0, 1};

    lfm_vocoder_cfg_t cfg = {
        .n_layers = LAYERS, .d_model = D, .ffn_dim = FFN,
        .n_heads = HEADS, .n_kv_heads = KVH, .head_dim = HDIM,
        .conv_k = LFM3_SHORTCONV_K7, .swa_window = LFM3_SWA_CODEC_WIN,
        .n_codebooks = LFM3_FSQ_CODEBOOKS, .vocab_per_cb = VOCAB,
        .upsample_factor = LFM3_CODEC_UPSAMPLE, .max_batch_m = 12U,
        .rms_eps = 1e-5f, .rope_theta = 1000000.0f,
        .spec_head_mode = LFM_SPEC_HEAD_POLAR_EXP,
        .spec_mag_clamp_max = 80.0f,
        .istft_cola_mode = LFM_ISTFT_COLA_DYNAMIC_ENVELOPE
    };
    memcpy(cfg.layer_types, sched, LAYERS);

    size_t slab_bytes = opts->compact ? (32U * 1024U * 1024U) : (220U * 1024U * 1024U);
    weight_slab_t wslab, arena_mem;
    if (!slab_open(&wslab, slab_bytes) || !slab_open(&arena_mem, 8U * 1024U * 1024U)) exit(1);

    lfm_vocoder_weights_t w = {0};
    lfm_codec_layer_weights_t lw[8];
    memset(lw, 0, sizeof(lw));

    w.fsq_cb_embd       = slab_alloc_f32(&wslab, (size_t)12U * VOCAB * D, 0.04f, 1U);
    w.upsample_pos_embd = slab_alloc_f32(&wslab, (size_t)6U * D,          0.04f, 2U);

    size_t bb_start = wslab.off;
    for (uint32_t l = 0U; l < LAYERS; ++l) {
        uint64_t sd = 400ULL + (uint64_t)l * 16ULL;
        lw[l].op_norm_w  = slab_alloc_ones(&wslab, D);
        lw[l].ffn_norm_w = slab_alloc_ones(&wslab, D);
        if (sched[l] == LFM_CODEC_LAYER_SHORTCONV) {
            lw[l].conv_in_proj_w  = slab_alloc_f32(&wslab, (size_t)3U * D * D, 0.03f, sd + 1ULL);
            lw[l].conv_kernel_w   = slab_alloc_f32(&wslab, (size_t)7U * D,     0.08f, sd + 2ULL);
            lw[l].conv_out_proj_w = slab_alloc_f32(&wslab, (size_t)D * D,      0.03f, sd + 3ULL);
        } else {
            lw[l].wq       = slab_alloc_f32(&wslab, (size_t)D * D,              0.03f, sd + 4ULL);
            lw[l].wk       = slab_alloc_f32(&wslab, (size_t)(KVH * HDIM) * D,   0.03f, sd + 5ULL);
            lw[l].wv       = slab_alloc_f32(&wslab, (size_t)(KVH * HDIM) * D,   0.03f, sd + 6ULL);
            lw[l].wo       = slab_alloc_f32(&wslab, (size_t)D * D,              0.03f, sd + 7ULL);
            lw[l].q_norm_w = slab_alloc_ones(&wslab, HDIM);
            lw[l].k_norm_w = slab_alloc_ones(&wslab, HDIM);
            lw[l].gate_w   = slab_alloc_f32(&wslab, (size_t)HEADS * D,          0.04f, sd + 8ULL);
        }
        lw[l].w_gate = slab_alloc_f32(&wslab, (size_t)FFN * D, 0.02f, sd + 9ULL);
        lw[l].w_up   = slab_alloc_f32(&wslab, (size_t)FFN * D, 0.02f, sd + 10ULL);
        lw[l].w_down = slab_alloc_f32(&wslab, (size_t)D * FFN, 0.02f, sd + 11ULL);
    }
    size_t bb_bytes = wslab.off - bb_start;

    w.layers       = lw;
    w.final_norm_w = slab_alloc_ones(&wslab, D);
    w.spec_head_w  = slab_alloc_f32(&wslab, (size_t)2U * LFM3_CODEC_FREQ_BINS * D, 0.02f, 500ULL);
    w.spec_head_b  = slab_alloc_f32(&wslab, (size_t)2U * LFM3_CODEC_FREQ_BINS,     0.01f, 501ULL);
    size_t head_bytes = (size_t)2U * LFM3_CODEC_FREQ_BINS * D * sizeof(float);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, arena_mem.base, arena_mem.cap);
    lfm_vocoder_ctx_t voc;
    if (lfm_vocoder_init_raw(&voc, &arena, &w, &cfg) != LFM_AUDIO_OK) {
        fprintf(stderr, "FATAL: lfm_vocoder_init_raw failed\n");
        exit(1);
    }

    LFM_ALIGN64 float re_mag[LFM3_CODEC_FREQ_BINS];
    LFM_ALIGN64 float im_ph[LFM3_CODEC_FREQ_BINS];
    LFM_ALIGN64 float pcm_2f[2 * LFM3_CODEC_SAMPLES_PER_FRAME];
    for (uint32_t k = 0U; k < LFM3_CODEC_FREQ_BINS; ++k) {
        re_mag[k] = 0.01f * cosf(0.05f * (float)k);
        im_ph[k]  = 0.01f * sinf(0.05f * (float)k);
    }

    const uint32_t istft_iters = opts->iters * 10U;
    double *fast_samples = (double *)calloc((size_t)istft_iters, sizeof(double));
    if (!fast_samples) exit(1);

    for (uint32_t i = 0U; i < opts->warmup * 5U; ++i) {
        for (uint32_t h = 0U; h < 6U; ++h) {
            (void)lfm_istft_1280_step(&voc.istft, re_mag, im_ph, pcm_2f + h * 320U);
        }
    }
    for (uint32_t i = 0U; i < istft_iters; ++i) {
        uint64_t t0 = now_ns();
        for (uint32_t h = 0U; h < 6U; ++h) {
            (void)lfm_istft_1280_step(&voc.istft, re_mag, im_ph, pcm_2f + h * 320U);
        }
        uint64_t t1 = now_ns();
        fast_samples[i] = (double)(t1 - t0) * 1e-3;
        g_bench_sink += pcm_2f[0];
    }
    print_row("P4a: ISTFT 1280-pt + OLA (6hop)", summarize_samples(fast_samples, istft_iters), 0.0);
    free(fast_samples);

    LFM_ALIGN64 float lat6[6 * 512];
    LFM_ALIGN64 float hid6[6 * 512];
    for (uint32_t i = 0U; i < 6U * D; ++i) lat6[i] = 0.2f * cosf(0.04f * (float)i);

    lfm_vocoder_reset(&voc);
    for (uint32_t p = 0U; p < 5U; ++p) (void)lfm_vocoder_backbone_step(&voc, lat6, 6U, hid6);

    for (uint32_t i = 0U; i < opts->iters; ++i) {
        uint64_t t0 = now_ns();
        for (uint32_t s = 0U; s < 6U; ++s) {
            (void)lfm_vocoder_backbone_step(&voc, lat6 + (size_t)s * D, 1U, hid6 + (size_t)s * D);
        }
        uint64_t t1 = now_ns();
        samples[i] = (double)(t1 - t0) * 1e-3;
        g_bench_sink += hid6[0];
    }
    print_row("P4b: Codec Backbone M=1 (6x BW)", summarize_samples(samples, opts->iters), (double)bb_bytes * 6.0);

    uint16_t codes_2f[24];
    for (uint32_t i = 0U; i < 24U; ++i) codes_2f[i] = (uint16_t)((i * 19U + 5U) % VOCAB);

    lfm_vocoder_reset(&voc);
    for (uint32_t p = 0U; p < 5U; ++p) (void)lfm_vocoder_decode_frames(&voc, codes_2f, 1U, pcm_2f);

    for (uint32_t i = 0U; i < opts->iters; ++i) {
        uint64_t t0 = now_ns();
        (void)lfm_vocoder_decode_frames(&voc, codes_2f, 1U, pcm_2f);
        uint64_t t1 = now_ns();
        samples[i] = (double)(t1 - t0) * 1e-3;
        g_bench_sink += pcm_2f[0];
    }
    print_row("P4c: LiquidCodec M=6 E2E (1fr)", summarize_samples(samples, opts->iters), (double)(bb_bytes + head_bytes));

    lfm_vocoder_reset(&voc);
    for (uint32_t p = 0U; p < 3U; ++p) (void)lfm_vocoder_decode_frames(&voc, codes_2f, 2U, pcm_2f);

    for (uint32_t i = 0U; i < opts->iters; ++i) {
        uint64_t t0 = now_ns();
        (void)lfm_vocoder_decode_frames(&voc, codes_2f, 2U, pcm_2f);
        uint64_t t1 = now_ns();
        samples[i] = ((double)(t1 - t0) * 1e-3) * 0.5;
        g_bench_sink += pcm_2f[1920];
    }
    print_row("P4d: LiquidCodec M=12 E2E(/fr)", summarize_samples(samples, opts->iters), (double)(bb_bytes + head_bytes));

    slab_close(&arena_mem);
    slab_close(&wslab);
}

/* --------------------------------------------------------------------------
 * Phase 5 Roofline: Raw GGML Q4_0/Q8_0 vs AoSoA Repacked (M=1,6,12 | 1T & N-1)
 * -------------------------------------------------------------------------- */

static uint16_t bench_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFU;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000U) >> 13));
}

static void bench_encode_q4_0_row(const float *src, uint32_t n, uint8_t *dst) {
    for (uint32_t b = 0U; b < (n >> 5); ++b) {
        const float *xb = src + (size_t)b * 32U;
        float max_v = 0.0f, amax = 0.0f;
        for (uint32_t j = 0U; j < 32U; ++j) {
            if (fabsf(xb[j]) > amax) { amax = fabsf(xb[j]); max_v = xb[j]; }
        }
        float d  = max_v / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t dh = bench_f32_to_fp16(d);
        uint8_t *blk = dst + (size_t)b * 18U;
        memcpy(blk, &dh, 2U);
        for (uint32_t j = 0U; j < 16U; ++j) {
            int q0 = (int)lrintf(xb[j] * id + 8.5f);
            int q1 = (int)lrintf(xb[j + 16U] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            blk[2U + j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

static void bench_encode_q8_0_row(const float *src, uint32_t n, uint8_t *dst) {
    for (uint32_t b = 0U; b < (n >> 5); ++b) {
        const float *xb = src + (size_t)b * 32U;
        float amax = 0.0f;
        for (uint32_t j = 0U; j < 32U; ++j) {
            if (fabsf(xb[j]) > amax) amax = fabsf(xb[j]);
        }
        float d  = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t dh = bench_f32_to_fp16(d);
        uint8_t *blk = dst + (size_t)b * 34U;
        memcpy(blk, &dh, 2U);
        for (uint32_t j = 0U; j < 32U; ++j) {
            int q = (int)lrintf(xb[j] * id);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            blk[2U + j] = (uint8_t)(int8_t)q;
        }
    }
}

static float bench_max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0U; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || d > mx) mx = d;
    }
    return mx;
}

static void bench_aosoa_one_dtype(const bench_opts_t *opts,
                                  lfm_threadpool_t   *tp,
                                  lfm_dtype_t         raw_dtype,
                                  uint32_t            rows,
                                  uint32_t            cols,
                                  uint32_t            n_mats) {
    const bool     is_q4     = (raw_dtype == LFM_DTYPE_Q4_0);
    const char    *tag       = is_q4 ? "Q4_0" : "Q8_0";
    const uint32_t nb        = cols >> 5;
    const size_t   blk_bytes = is_q4 ? 18U : 34U;
    const size_t   row_bytes = (size_t)nb * blk_bytes;
    const size_t   mat_bytes = (size_t)rows * row_bytes;
    const size_t   mat_algn  = lfm_align_up(mat_bytes, LFM_CACHE_LINE);

    weight_slab_t raw_slab, repack_slab;
    if (!slab_open(&raw_slab, mat_algn * (size_t)n_mats)) exit(1);

    uint8_t *row_pool = (uint8_t *)calloc(32U, row_bytes);
    float   *tmp_row  = (float *)calloc((size_t)cols, sizeof(float));
    float   *x_buf    = (float *)calloc((size_t)12U * cols, sizeof(float));
    float   *y_raw    = (float *)calloc((size_t)12U * rows, sizeof(float));
    float   *y_aosoa  = (float *)calloc((size_t)12U * rows, sizeof(float));
    if (!row_pool || !tmp_row || !x_buf || !y_raw || !y_aosoa) exit(1);

    uint64_t rng = is_q4 ? 0x4040A050ULL : 0x8080A050ULL;
    for (uint32_t p = 0U; p < 32U; ++p) {
        for (uint32_t c = 0U; c < cols; ++c) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint32_t u = (uint32_t)((rng * 2685821657736338717ULL) >> 40);
            tmp_row[c] = (((float)u / (float)(1U << 24)) * 2.0f - 1.0f) * 0.5f;
        }
        if (is_q4) bench_encode_q4_0_row(tmp_row, cols, row_pool + (size_t)p * row_bytes);
        else       bench_encode_q8_0_row(tmp_row, cols, row_pool + (size_t)p * row_bytes);
    }
    for (uint32_t i = 0U; i < 12U * cols; ++i) {
        x_buf[i] = 0.5f * sinf(0.013f * (float)(i + 1U)) + 0.25f * cosf(0.037f * (float)i);
    }

    lfm_tensor_view_t raw_views[32];
    lfm_tensor_view_t pk_views[32];
    if (n_mats > 32U) n_mats = 32U;

    for (uint32_t m = 0U; m < n_mats; ++m) {
        uint8_t *dst = raw_slab.base + (size_t)m * mat_algn;
        for (uint32_t r = 0U; r < rows; ++r) {
            uint32_t src_idx = (m * 7U + r * 3U) & 31U;
            memcpy(dst + (size_t)r * row_bytes, row_pool + (size_t)src_idx * row_bytes, row_bytes);
        }
        raw_views[m] = (lfm_tensor_view_t){
            .data   = dst,
            .dtype  = raw_dtype,
            .n_dims = 2U,
            .ne     = { cols, rows, 1U, 1U },
            .numel  = (uint64_t)rows * (uint64_t)cols,
            .nbytes = mat_bytes
        };
    }

    size_t one_pk_bytes = lfm_repack_aosoa_bytes(&raw_views[0]);
    size_t pk_arena_cap = lfm_align_up(one_pk_bytes, LFM_CACHE_LINE) * (size_t)n_mats + 4096U;
    if (!slab_open(&repack_slab, pk_arena_cap)) exit(1);

    lfm_arena_t pk_arena;
    lfm_arena_init_buf(&pk_arena, repack_slab.base, repack_slab.cap);

    uint64_t rp_t0 = now_ns();
    for (uint32_t m = 0U; m < n_mats; ++m) {
        if (lfm_tensor_repack_aosoa(&raw_views[m], &pk_arena, &pk_views[m]) != LFM_AUDIO_OK) {
            fprintf(stderr, "FATAL: lfm_tensor_repack_aosoa failed for %s\n", tag);
            exit(1);
        }
    }
    uint64_t rp_t1 = now_ns();
    double repack_ms = (double)(rp_t1 - rp_t0) * 1e-6;

    printf("  [%s] Ring: %u x [%ux%u] | Raw=%.1f MiB | AoSoA=%.1f MiB (+%.1f%%) | Repack=%.2f ms (%.2f ms/mat)\n",
           tag, n_mats, rows, cols,
           (double)(mat_bytes * (size_t)n_mats) / (1024.0 * 1024.0),
           (double)(one_pk_bytes * (size_t)n_mats) / (1024.0 * 1024.0),
           100.0 * ((double)one_pk_bytes - (double)mat_bytes) / (double)mat_bytes,
           repack_ms, repack_ms / (double)n_mats);

    const uint32_t m_list[3] = { 1U, 6U, 12U };
    const uint32_t n_iters   = (opts->iters < 12U) ? 12U : opts->iters;
    double *s_raw   = (double *)calloc((size_t)n_iters, sizeof(double));
    double *s_aosoa = (double *)calloc((size_t)n_iters, sizeof(double));
    if (!s_raw || !s_aosoa) exit(1);

    lfm_threadpool_t *pools[2] = { NULL, tp };
    uint32_t          tcnts[2] = { 1U, tp ? tp->n_threads : 1U };
    uint32_t          n_modes  = (tp && tp->n_threads > 1U) ? 2U : 1U;

    for (uint32_t tm = 0U; tm < n_modes; ++tm) {
        for (uint32_t mi = 0U; mi < 3U; ++mi) {
            uint32_t M = m_list[mi];

            (void)lfm_gemm_f32_weight_mt(pools[tm], &raw_views[0], NULL, x_buf, M, y_raw);
            (void)lfm_gemm_f32_weight_mt(pools[tm], &pk_views[0],  NULL, x_buf, M, y_aosoa);
            float parity_err = bench_max_abs_diff(y_raw, y_aosoa, (size_t)M * rows);
            if (parity_err > 1e-4f) {
                fprintf(stderr, "FATAL: %s AoSoA parity mismatch (M=%u, T=%u, diff=%.3e)\n",
                        tag, M, tcnts[tm], (double)parity_err);
                exit(1);
            }

            for (uint32_t w = 0U; w < opts->warmup; ++w) {
                uint32_t idx = w % n_mats;
                (void)lfm_gemm_f32_weight_mt(pools[tm], &raw_views[idx], NULL, x_buf, M, y_raw);
                (void)lfm_gemm_f32_weight_mt(pools[tm], &pk_views[idx],  NULL, x_buf, M, y_aosoa);
            }

            for (uint32_t it = 0U; it < n_iters; ++it) {
                uint32_t idx = it % n_mats;
                uint64_t t0 = now_ns();
                (void)lfm_gemm_f32_weight_mt(pools[tm], &raw_views[idx], NULL, x_buf, M, y_raw);
                uint64_t t1 = now_ns();
                s_raw[it] = (double)(t1 - t0) * 1e-3;
                g_bench_sink += y_raw[0];
            }
            for (uint32_t it = 0U; it < n_iters; ++it) {
                uint32_t idx = it % n_mats;
                uint64_t t0 = now_ns();
                (void)lfm_gemm_f32_weight_mt(pools[tm], &pk_views[idx], NULL, x_buf, M, y_aosoa);
                uint64_t t1 = now_ns();
                s_aosoa[it] = (double)(t1 - t0) * 1e-3;
                g_bench_sink += y_aosoa[0];
            }

            bench_stats_t st_raw = summarize_samples(s_raw, n_iters);
            bench_stats_t st_pk  = summarize_samples(s_aosoa, n_iters);

            double flops   = 2.0 * (double)M * (double)rows * (double)cols;
            double ai      = flops / (double)mat_bytes;
            double speedup = (st_pk.p50_us > 0.0) ? (st_raw.p50_us / st_pk.p50_us) : 0.0;
            double bw_raw  = (st_raw.p50_us > 0.0) ? ((double)mat_bytes    / (st_raw.p50_us * 1e3)) : 0.0;
            double bw_pk   = (st_pk.p50_us  > 0.0) ? ((double)one_pk_bytes / (st_pk.p50_us  * 1e3)) : 0.0;
            double gops_pk = (st_pk.p50_us  > 0.0) ? (flops / (st_pk.p50_us * 1e3)) : 0.0;

            char label[40];
            (void)snprintf(label, sizeof(label), "%s | %2uT | M=%-2u", tag, tcnts[tm], M);
            printf("%-18s | %6.2f | %9.1f | %9.1f | %6.2fx | %7.2f | %8.2f | %8.2f\n",
                   label, ai, st_raw.p50_us, st_pk.p50_us, speedup, bw_raw, bw_pk, gops_pk);
        }
    }

    free(s_raw);
    free(s_aosoa);
    free(row_pool);
    free(tmp_row);
    free(x_buf);
    free(y_raw);
    free(y_aosoa);
    slab_close(&repack_slab);
    slab_close(&raw_slab);
}

static void bench_aosoa_roofline(const bench_opts_t *opts) {
    const uint32_t rows = opts->compact ? 512U : LFM3_BACKBONE_DIM;
    const uint32_t cols = opts->compact ? 512U : LFM3_BACKBONE_DIM;
    const uint32_t n_q4 = opts->compact ? 4U   : 16U;
    const uint32_t n_q8 = opts->compact ? 4U   : 10U;

    weight_slab_t tp_slab;
    if (!slab_open(&tp_slab, 256U * 1024U)) exit(1);
    lfm_arena_t tp_arena;
    lfm_arena_init_buf(&tp_arena, tp_slab.base, tp_slab.cap);

    lfm_tp_cfg_t tp_cfg = {
        .n_threads     = opts->threads_req,
        .spin_us       = 80U,
        .pin_cores     = true,
        .reserve_core0 = true
    };
    lfm_threadpool_t tp;
    lfm_threadpool_t *tp_ptr = NULL;
    if (lfm_tp_init(&tp, &tp_arena, &tp_cfg) == LFM_AUDIO_OK) {
        tp_ptr = &tp;
    }

    printf("\n====================================================================================================\n");
    printf("Roofline Comparison: Raw GGML Q4_0/Q8_0 vs AoSoA Repacked (1T vs %uT N-1 | Matrix %ux%u)\n",
           tp_ptr ? tp_ptr->n_threads : 1U, rows, cols);
    printf("====================================================================================================\n");
    printf("%-18s | %6s | %9s | %9s | %7s | %7s | %8s | %8s\n",
           "Case (Fmt/Thr/M)", "AI o/B", "Raw (us)", "AoSoA(us)", "Speedup",
           "RawGB/s", "AoSoAGB/s", "AoSoAGOP");
    printf("-------------------+--------+-----------+-----------+---------+---------+----------+----------\n");

    bench_aosoa_one_dtype(opts, tp_ptr, LFM_DTYPE_Q4_0, rows, cols, n_q4);
    printf("-------------------+--------+-----------+-----------+---------+---------+----------+----------\n");
    bench_aosoa_one_dtype(opts, tp_ptr, LFM_DTYPE_Q8_0, rows, cols, n_q8);
    printf("====================================================================================================\n");

    if (tp_ptr) {
        lfm_tp_destroy(tp_ptr);
    }
    slab_close(&tp_slab);
}

/* --------------------------------------------------------------------------
 * CLI Entrypoint
 * -------------------------------------------------------------------------- */

static void print_usage(const char *prog) {
    printf("Usage: %s [--iters N] [--warmup N] [--pin CORE] [--threads N] [--compact] [--aosoa-only]\n", prog);
}

int main(int argc, char **argv) {
    bench_opts_t opts = {
        .warmup      = 3U,
        .iters       = 15U,
        .pin_core    = -1,
        .threads_req = 0U,
        .compact     = false,
        .aosoa_only  = false
    };

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            opts.iters = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            opts.warmup = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--pin") == 0 && i + 1 < argc) {
            opts.pin_core = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            opts.threads_req = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--compact") == 0) {
            opts.compact = true;
        } else if (strcmp(argv[i], "--aosoa-only") == 0) {
            opts.aosoa_only = true;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }
    if (opts.iters == 0U) opts.iters = 1U;

    lfm_cpu_caps_t caps = {0};
    (void)lfm_rt_detect_caps(&caps);

    printf("====================================================================================================\n");
    printf("LFM3-Audio-2B Pure C11 Roofline Micro-Benchmark (80 ms = 80,000 us Frame Budget)\n");
    printf("Mode: %s | Warmup: %u | Iters: %u | Pinned Core: %d\n",
           opts.compact ? "COMPACT (1/4 width)" : "PRODUCTION DIMS",
           opts.warmup, opts.iters, opts.pin_core);
    printf("ISA:  AVX2=%d FMA=%d F16C=%d VNNI=%d | NEON=%d FP16=%d DotProd=%d I8MM=%d\n",
           caps.has_avx2, caps.has_fma, caps.has_f16c, caps.has_avx_vnni,
           caps.has_neon, caps.has_fp16, caps.has_dotprod, caps.has_i8mm);
    printf("====================================================================================================\n");

#if defined(__linux__)
    cpu_set_t orig_affinity;
    bool      have_orig_affinity = (sched_getaffinity(0, sizeof(orig_affinity), &orig_affinity) == 0);
#endif

    if (!opts.aosoa_only) {
        if (opts.pin_core >= 0) {
            if (lfm_rt_pin_current_thread((uint32_t)opts.pin_core) != LFM_AUDIO_OK) {
                fprintf(stderr, "WARN: failed to pin thread to core %d\n", opts.pin_core);
            }
        }

        printf("%-34s | %9s | %9s | %9s | %6s | %8s | %6s\n",
               "Stage (per 80 ms audio frame)", "Min (us)", "P50 (us)", "P95 (us)", "RTF", "Speed", "BW GB/s");
        printf("-----------------------------------+-----------+-----------+-----------+--------+----------+--------\n");

        double *samples = (double *)calloc((size_t)opts.iters, sizeof(double));
        if (!samples) return 1;

        bench_phase1_dsp(&opts, samples);
        bench_phase2_encoder(&opts, samples);
        bench_phase3_maskgit(&opts, samples);
        bench_phase4_vocoder(&opts, samples);
        free(samples);

#if defined(__linux__)
        if (opts.pin_core >= 0 && have_orig_affinity) {
            (void)sched_setaffinity(0, sizeof(orig_affinity), &orig_affinity);
        }
#endif
    }

    bench_aosoa_roofline(&opts);
    printf("(sink=%.2e)\n", (double)g_bench_sink);
    return 0;
}
