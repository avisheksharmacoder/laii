#include <string.h>
#include "lfm3_ops.h"
#include "tdd_harness.h"

static LFM_ALIGN64 uint8_t g_arena_mem[4 * 1024 * 1024];

/* Deterministic PRNG for test vectors (zero libc rand state) */
static float det_f32(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 40);
    return ((float)u / (float)(1U << 24)) * 2.0f - 1.0f;
}

/* Oracle 1: 1,000-step k=7 AND k=3 causal ShortConv vs naive linear buffer
 * Uses odd d_model = 27 to stress both SIMD vector lanes AND scalar tail! */
TDD_TEST(test_shortconv_k7_and_k3_1000step_oracle) {
    const uint32_t D = 27U;
    const uint32_t STEPS = 1000U;
    const uint32_t ks[2] = {7U, 3U};

    for (int ki = 0; ki < 2; ++ki) {
        uint32_t K = ks[ki];
        lfm_arena_t arena;
        lfm_arena_init_buf(&arena, g_arena_mem, sizeof(g_arena_mem));

        lfm3_shortconv_state_t st;
        TDD_ASSERT_EQ_INT(lfm3_shortconv_init(&st, &arena, D, K), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(st.slot_cap, (K == 7U) ? 8U : 4U);
        TDD_ASSERT(((uintptr_t)st.ring & 63U) == 0U);

        uint64_t rng = 0xCAFEBABE1234ULL + (uint64_t)K;
        float w[7 * 27];
        for (uint32_t i = 0; i < K * D; ++i) w[i] = det_f32(&rng);

        /* Naive linear history of B_t * x_t across all 1000 steps */
        static float bx_hist[1000][27];
        float b[27], c[27], x[27], out[27], ref[27];

        tdd_nomalloc_arm();
        for (uint32_t step = 0; step < STEPS; ++step) {
            for (uint32_t d = 0; d < D; ++d) {
                b[d] = det_f32(&rng);
                c[d] = det_f32(&rng);
                x[d] = det_f32(&rng);
                bx_hist[step][d] = b[d] * x[d];
            }

            TDD_ASSERT_EQ_INT(lfm3_shortconv_step(&st, b, c, x, w, out), LFM_AUDIO_OK);

            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0; t < K; ++t) {
                    if (step >= t) {
                        acc += (double)w[t * D + d] * (double)bx_hist[step - t][d];
                    }
                }
                ref[d] = (float)(acc * (double)c[d]);
            }

            float diff = tdd_max_abs_diff(out, ref, D);
            TDD_ASSERT(diff < 1e-5f);
        }

        /* Reset must reproduce step 0 output cleanly */
        lfm3_shortconv_reset(&st);
        uint64_t rng_reset = 0xCAFEBABE1234ULL + (uint64_t)K;
        for (uint32_t i = 0; i < K * D; ++i) (void)det_f32(&rng_reset);
        for (uint32_t d = 0; d < D; ++d) {
            b[d] = det_f32(&rng_reset);
            c[d] = det_f32(&rng_reset);
            x[d] = det_f32(&rng_reset);
        }
        TDD_ASSERT_EQ_INT(lfm3_shortconv_step(&st, b, c, x, w, out), LFM_AUDIO_OK);
        for (uint32_t d = 0; d < D; ++d) {
            ref[d] = w[d] * (b[d] * x[d]) * c[d];
        }
        TDD_ASSERT(tdd_max_abs_diff(out, ref, D) < 1e-6f);

        uint64_t hits = tdd_nomalloc_disarm_and_count();
        TDD_ASSERT_EQ_INT(hits, 0);
    }
}

/* Oracle 2: Circular SWA (W=30 cap=32 and W=256 cap=256) vs naive 2-pass GQA */
static void run_swa_oracle(uint32_t window, uint32_t expected_cap, uint32_t steps) {
    const uint32_t N_HEADS    = 4U;
    const uint32_t N_KV_HEADS = 2U;
    const uint32_t HEAD_DIM   = 19U; /* non-multiple of 4/8 to stress SIMD tail */
    const float    SCALE      = 1.0f / sqrtf((float)HEAD_DIM);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_arena_mem, sizeof(g_arena_mem));

    lfm3_swa_kv_t kv;
    TDD_ASSERT_EQ_INT(lfm3_swa_kv_init(&kv, &arena, window, N_KV_HEADS, HEAD_DIM), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(kv.cap, expected_cap);
    TDD_ASSERT(((uintptr_t)kv.k_buf & 63U) == 0U);
    TDD_ASSERT(((uintptr_t)kv.v_buf & 63U) == 0U);

    static float ref_k[320][2 * 19];
    static float ref_v[320][2 * 19];
    float q[4 * 19], k[2 * 19], v[2 * 19], out[4 * 19], ref[4 * 19];
    double scores[320];

    uint64_t rng = 0x9E3779B97F4A7C15ULL + (uint64_t)window;
    tdd_nomalloc_arm();

    for (uint32_t s = 0; s < steps; ++s) {
        for (uint32_t i = 0; i < N_HEADS * HEAD_DIM; ++i) q[i] = det_f32(&rng);
        for (uint32_t i = 0; i < N_KV_HEADS * HEAD_DIM; ++i) {
            k[i] = det_f32(&rng);
            v[i] = det_f32(&rng);
            ref_k[s][i] = k[i];
            ref_v[s][i] = v[i];
        }

        TDD_ASSERT_EQ_INT(lfm3_swa_step(&kv, q, k, v, N_HEADS, SCALE, out), LFM_AUDIO_OK);

        /* Naive 2-pass reference over exact sliding window [start..s] */
        uint32_t start = (s + 1U > window) ? (s + 1U - window) : 0U;
        for (uint32_t h = 0; h < N_HEADS; ++h) {
            uint32_t kv_h = h / (N_HEADS / N_KV_HEADS);
            double mx = -1e300;
            for (uint32_t t = start; t <= s; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0; d < HEAD_DIM; ++d) {
                    dot += (double)q[h * HEAD_DIM + d] * (double)ref_k[t][kv_h * HEAD_DIM + d];
                }
                scores[t] = dot * (double)SCALE;
                if (scores[t] > mx) mx = scores[t];
            }
            double denom = 0.0;
            for (uint32_t t = start; t <= s; ++t) {
                scores[t] = exp(scores[t] - mx);
                denom += scores[t];
            }
            for (uint32_t d = 0; d < HEAD_DIM; ++d) {
                double acc = 0.0;
                for (uint32_t t = start; t <= s; ++t) {
                    acc += (scores[t] / denom) * (double)ref_v[t][kv_h * HEAD_DIM + d];
                }
                ref[h * HEAD_DIM + d] = (float)acc;
            }
        }

        float diff = tdd_max_abs_diff(out, ref, N_HEADS * HEAD_DIM);
        TDD_ASSERT(diff < 1e-5f);
    }

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);
}

TDD_TEST(test_swa_circular_w30_and_w256_oracle) {
    run_swa_oracle(30U,  32U,  100U); /* Wraps >3x with cap > window */
    run_swa_oracle(256U, 256U, 300U); /* Wraps past 256 with cap == window */
}

/* Oracle 3: Partial RoPE (rot_dim=32 of 64) & Full RoPE (rot_dim=64) */
TDD_TEST(test_partial_and_full_rope_oracle) {
    const uint32_t N_HEADS  = 4U;
    const uint32_t HEAD_DIM = 64U;
    const uint32_t rot_dims[2] = {32U, 64U};
    const uint32_t POS      = 137U;
    const float    THETA    = 1000000.0f;

    for (int ri = 0; ri < 2; ++ri) {
        const uint32_t ROT_DIM = rot_dims[ri];
        float v[4 * 64], orig[4 * 64];
        uint64_t rng = 0x5555AAAA1111ULL + (uint64_t)ROT_DIM;
        for (uint32_t i = 0; i < 4U * 64U; ++i) {
            v[i] = det_f32(&rng);
            orig[i] = v[i];
        }

        tdd_nomalloc_arm();
        TDD_ASSERT_EQ_INT(lfm3_rope_apply(v, N_HEADS, HEAD_DIM, ROT_DIM, POS, THETA), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

        for (uint32_t h = 0; h < N_HEADS; ++h) {
            const float *o = orig + h * HEAD_DIM;
            const float *r = v + h * HEAD_DIM;

            /* Unrotated tail [rot_dim..head_dim) must be bit-identical */
            for (uint32_t d = ROT_DIM; d < HEAD_DIM; ++d) {
                TDD_ASSERT_NEAR(r[d], o[d], 1e-7f);
            }

            /* Rotated half [0..rot_dim) must match exact NeoX half-split formula + preserve norm */
            double norm_before = 0.0, norm_after = 0.0;
            for (uint32_t i = 0; i < ROT_DIM / 2U; ++i) {
                double ang = (double)POS * pow((double)THETA, -2.0 * (double)i / (double)ROT_DIM);
                double c = cos(ang), s = sin(ang);
                float exp0 = (float)((double)o[i] * c - (double)o[i + ROT_DIM / 2U] * s);
                float exp1 = (float)((double)o[i] * s + (double)o[i + ROT_DIM / 2U] * c);
                TDD_ASSERT_NEAR(r[i], exp0, 1e-5f);
                TDD_ASSERT_NEAR(r[i + ROT_DIM / 2U], exp1, 1e-5f);
                norm_before += (double)o[i] * o[i] + (double)o[i + ROT_DIM / 2U] * o[i + ROT_DIM / 2U];
                norm_after  += (double)r[i] * r[i] + (double)r[i + ROT_DIM / 2U] * r[i + ROT_DIM / 2U];
            }
            TDD_ASSERT_NEAR(norm_after, norm_before, 1e-4);
        }
    }
}

/* Oracle 4: Fused RMSNorm -> Q8_0 dequant accuracy + Head Sigmoid Gate stability */
TDD_TEST(test_rmsnorm_q8_and_head_sigmoid_gate_oracle) {
    const uint32_t N = 128U; /* 4 Q8_0 blocks */
    float x[128], w[128], ref_norm[128];
    lfm_q8_0_block_t q8[4];
    uint64_t rng = 0x13579BDFULL;

    double ss = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = det_f32(&rng) * 3.0f;
        w[i] = 0.5f + 0.5f * det_f32(&rng);
        ss += (double)x[i] * (double)x[i];
    }
    double inv_rms = 1.0 / sqrt(ss / (double)N + 1e-5);
    for (uint32_t i = 0; i < N; ++i) {
        ref_norm[i] = (float)((double)x[i] * inv_rms * (double)w[i]);
    }

    float attn[3 * 19];
    for (uint32_t i = 0; i < 3U * 19U; ++i) attn[i] = 2.0f;
    float logits[3] = {0.0f, 500.0f, -500.0f}; /* extreme logits test overflow safety */

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm3_rmsnorm_q8_0(x, w, N, 1e-5f, q8), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm3_head_sigmoid_gate(attn, logits, 3U, 19U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    /* Dequantize Q8_0 and verify quantization error <= 0.55 * scale per element */
    for (uint32_t b = 0; b < 4U; ++b) {
        for (uint32_t j = 0; j < 32U; ++j) {
            float deq = (float)q8[b].qs[j] * q8[b].scale;
            float tol = q8[b].scale * 0.55f + 1e-5f;
            TDD_ASSERT_NEAR(deq, ref_norm[b * 32U + j], tol);
        }
    }

    /* Sigmoid checks: sigmoid(0)=0.5 -> 1.0, sigmoid(500)=1.0 -> 2.0, sigmoid(-500)=0.0 -> 0.0 */
    TDD_ASSERT_NEAR(attn[0],      1.0f, 1e-5f);
    TDD_ASSERT_NEAR(attn[19],     2.0f, 1e-5f);
    TDD_ASSERT_NEAR(attn[38],     0.0f, 1e-5f);
    TDD_ASSERT_NEAR(attn[56],     0.0f, 1e-5f);
}

/* Oracle 5: Synthetic Dual-GGUF v3 mmap lifecycle, format rejection & zero malloc */
static bool write_mock_gguf(const char *path, const char magic[4],
                            uint32_t version, uint64_t n_tensors) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    uint8_t buf[32] = {0};
    memcpy(buf, magic, 4U);
    memcpy(buf + 4U, &version, 4U);
    memcpy(buf + 8U, &n_tensors, 8U);
    size_t wr = fwrite(buf, 1U, sizeof(buf), f);
    fclose(f);
    return wr == sizeof(buf);
}

TDD_TEST(test_dual_gguf_mmap_valid_corrupt_and_missing) {
    const char *p_bb  = "/tmp/lfm_tdd_bb.gguf";
    const char *p_mm  = "/tmp/lfm_tdd_mm.gguf";
    const char *p_bad = "/tmp/lfm_tdd_bad.gguf";

    TDD_ASSERT(write_mock_gguf(p_bb,  "GGUF", 3U, 312ULL));
    TDD_ASSERT(write_mock_gguf(p_mm,  "GGUF", 3U, 148ULL));
    TDD_ASSERT(write_mock_gguf(p_bad, "NOPE", 3U, 1ULL));

    lfm_dual_gguf_t ctx = {0};

    tdd_nomalloc_arm();
    /* 1. Missing file -> LFM_AUDIO_ERR_IO */
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&ctx, "/tmp/does_not_exist_lfm.gguf", p_mm),
                      LFM_AUDIO_ERR_IO);
    /* 2. Valid backbone + corrupt mmproj -> LFM_AUDIO_ERR_FORMAT and cleans up backbone */
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&ctx, p_bb, p_bad), LFM_AUDIO_ERR_FORMAT);
    TDD_ASSERT(!ctx.is_open);
    TDD_ASSERT_EQ_INT(ctx.backbone.fd, -1);

    /* 3. Valid dual GGUF v3 mmap */
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&ctx, p_bb, p_mm), LFM_AUDIO_OK);
    TDD_ASSERT(ctx.is_open);
    TDD_ASSERT_EQ_INT(ctx.backbone.version, 3);
    TDD_ASSERT_EQ_INT(ctx.backbone.tensor_count, 312);
    TDD_ASSERT_EQ_INT(ctx.mmproj.tensor_count, 148);

    /* 4. Pre-warm over dual GGUF (validates MADV_WILLNEED + page touch with 0 malloc) */
    size_t warmed = 0U;
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_prewarm(&ctx, true, true, true, &warmed), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(warmed, 64);

    lfm_dual_gguf_close(&ctx);
    lfm_dual_gguf_close(&ctx); /* Idempotent close */
    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);

    (void)remove(p_bb);
    (void)remove(p_mm);
    (void)remove(p_bad);
}

/* Oracle 6: V1.0 guards — overflow-safe arena alloc, prewarm bounds, & ops forward stub */
TDD_TEST(test_v1_arena_overflow_prewarm_and_ops_forward_guards) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_arena_mem, 1024U);

    tdd_nomalloc_arm();
    void *p0 = lfm_arena_alloc(&arena, 128U, LFM_CACHE_LINE);
    TDD_ASSERT(p0 != NULL);
    /* Huge allocation must fail cleanly without uint overflow wrapping */
    void *p_wrap = lfm_arena_alloc(&arena, SIZE_MAX - 16U, LFM_CACHE_LINE);
    TDD_ASSERT(p_wrap == NULL);
    TDD_ASSERT_EQ_INT(arena.offset, 128);

    size_t warmed = 0U;
    TDD_ASSERT_EQ_INT(lfm_mmap_prewarm(NULL, 4096U, 0U, true, &warmed), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_mmap_prewarm(g_arena_mem, 8192U, 4096U, true, &warmed), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(warmed, 4096);

    lfm_status_t st_bad = lfm3_ops_forward_embd(NULL, NULL, 0U, NULL);
    TDD_ASSERT_EQ_INT(st_bad, LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
}

int main(void) {
    TDD_RUN(test_shortconv_k7_and_k3_1000step_oracle);
    TDD_RUN(test_swa_circular_w30_and_w256_oracle);
    TDD_RUN(test_partial_and_full_rope_oracle);
    TDD_RUN(test_rmsnorm_q8_and_head_sigmoid_gate_oracle);
    TDD_RUN(test_dual_gguf_mmap_valid_corrupt_and_missing);
    TDD_RUN(test_v1_arena_overflow_prewarm_and_ops_forward_guards);
    return tdd_summary("Phase 0: LFM3 Ops & Dual-GGUF");
}
