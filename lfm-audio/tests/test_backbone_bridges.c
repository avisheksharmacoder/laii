#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define LFM3_BB_NO_MAIN 1
#include "../examples/lfm3_backbone_bridge.c"
#include "../examples/lfm3_root_adapter.h"
#include "tdd_harness.h"

/* Helper to open toy GGUF whether executed from repo root or lfm-audio/ */
static const char *resolve_asset_path(const char *rel_from_lfmaudio, const char *rel_from_root) {
    if (access(rel_from_lfmaudio, R_OK) == 0) return rel_from_lfmaudio;
    if (access(rel_from_root, R_OK) == 0)     return rel_from_root;
    return NULL;
}

/* --------------------------------------------------------------------------
 * Test 1: Root Adapter Error Handling, Batched Embd (>LFM2_MAX_BATCH), Reset
 * -------------------------------------------------------------------------- */
TDD_TEST(test_root_adapter_contracts_and_toy_parity_with_standalone) {
    lfm_root_bb_t         *null_bb = NULL;
    lfm_backbone_adapter_t bad_ad  = {0};
    TDD_ASSERT_EQ_INT(lfm_root_bb_open(NULL,     "x.gguf", 64U, 1U), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_root_bb_open(&null_bb, NULL,     64U, 1U), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_root_bb_open(&null_bb, "nonexistent_lfm.gguf", 64U, 1U), LFM_AUDIO_ERR_IO);
    TDD_ASSERT_EQ_INT(lfm_root_bb_fill_adapter(NULL, &bad_ad), LFM_AUDIO_ERR_INVAL);
    lfm_root_bb_close(NULL);

    const char *toy_path = resolve_asset_path("../tests/lfm2_toy.gguf", "tests/lfm2_toy.gguf");
    if (!toy_path) {
        printf("    [SKIP] tests/lfm2_toy.gguf not found on disk\n");
        return;
    }

    /* 1. Open root tools/lfm3_engine.c adapter on toy GGUF */
    lfm_root_bb_t *rbb = NULL;
    TDD_ASSERT_EQ_INT(lfm_root_bb_open(&rbb, toy_path, 64U, 1U), LFM_AUDIO_OK);
    lfm_backbone_adapter_t root_ad = {0};
    TDD_ASSERT_EQ_INT(lfm_root_bb_fill_adapter(rbb, &root_ad), LFM_AUDIO_OK);

    uint32_t nl = 0U, dm = 0U, vs = 0U, pos = 0U;
    uint64_t lm_runs = 0ULL, lm_skips = 0ULL;
    lfm_root_bb_get_info(rbb, &nl, &dm, &vs, &pos, &lm_runs, &lm_skips);
    TDD_ASSERT(nl > 0U && dm > 0U && vs > 0U && dm <= LFM3_BACKBONE_DIM);

    /* 2. Open standalone zero-malloc bridge on exact same toy GGUF */
    lfm_dual_gguf_t gf_dual = {0};
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&gf_dual, toy_path, toy_path), LFM_AUDIO_OK);

    lfm_arena_t bb_arena = {0};
    TDD_ASSERT(ex_arena_mmap(&bb_arena, 16U * 1024U * 1024U));
    lfm3_bb_ctx_t sbb;
    TDD_ASSERT_EQ_INT(bb_init_from_gguf(&sbb, &bb_arena, &gf_dual.backbone, NULL, 64U), LFM_AUDIO_OK);
    lfm_backbone_adapter_t sa_ad = {
        .vtbl            = &g_lfm3_bb_vtbl,
        .ctx             = &sbb,
        .backbone_dim    = sbb.d_model,
        .text_vocab_size = sbb.vocab_size
    };
    TDD_ASSERT_EQ_INT(sbb.n_layers,   nl);
    TDD_ASSERT_EQ_INT(sbb.d_model,    dm);
    TDD_ASSERT_EQ_INT(sbb.vocab_size, vs);

    float *h_root = (float *)calloc(dm, sizeof(float));
    float *h_sa   = (float *)calloc(dm, sizeof(float));
    float *l_root = (float *)calloc(vs, sizeof(float));
    float *l_sa   = (float *)calloc(vs, sizeof(float));
    float *emb10  = (float *)calloc((size_t)10U * dm, sizeof(float));
    TDD_ASSERT(h_root && h_sa && l_root && l_sa && emb10);

    /* 3. Compare sequential forward_token() with out_logits skipped then requested */
    TDD_ASSERT_EQ_INT(root_ad.vtbl->forward_token(root_ad.ctx, 1U, NULL, NULL),   LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(sa_ad.vtbl->forward_token(sa_ad.ctx,     1U, NULL, NULL),   LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(root_ad.vtbl->forward_token(root_ad.ctx, 2U, h_root, l_root), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(sa_ad.vtbl->forward_token(sa_ad.ctx,     2U, h_sa,   l_sa),   LFM_AUDIO_OK);

    lfm_root_bb_get_info(rbb, NULL, NULL, NULL, &pos, &lm_runs, &lm_skips);
    TDD_ASSERT_EQ_INT(pos,      2);
    TDD_ASSERT_EQ_INT(lm_runs,  1);
    TDD_ASSERT_EQ_INT(lm_skips, 1);

    float max_h_diff = 0.0f;
    for (uint32_t d = 0U; d < dm; ++d) {
        float df = fabsf(h_root[d] - h_sa[d]);
        if (df > max_h_diff) max_h_diff = df;
    }
    uint32_t best_r = 0U, best_s = 0U;
    float max_l_diff = 0.0f;
    for (uint32_t v = 0U; v < vs; ++v) {
        if (l_root[v] > l_root[best_r]) best_r = v;
        if (l_sa[v]   > l_sa[best_s])   best_s = v;
        float df = fabsf(l_root[v] - l_sa[v]);
        if (df > max_l_diff) max_l_diff = df;
    }
    printf("    [TOY ] h_max_diff=%.3e | logits_max_diff=%.3e | top1 root=%u standalone=%u\n",
           (double)max_h_diff, (double)max_l_diff, best_r, best_s);
    TDD_ASSERT_EQ_INT(best_r, best_s);
    TDD_ASSERT(max_h_diff < 5e-2f);
    TDD_ASSERT(max_l_diff < 2e-1f);

    /* 4. Test reset + multi-chunk batched lfm3_forward_embd (10 tokens > LFM2_MAX_BATCH=8) */
    TDD_ASSERT_EQ_INT(root_ad.vtbl->reset(root_ad.ctx), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(sa_ad.vtbl->reset(sa_ad.ctx),     LFM_AUDIO_OK);

    for (uint32_t i = 0U; i < 10U * dm; ++i) {
        emb10[i] = 0.05f * sinf(0.17f * (float)(i + 1U));
    }
    TDD_ASSERT_EQ_INT(lfm3_forward_embd(&root_ad, emb10, 10U, h_root, l_root), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm3_forward_embd(&sa_ad,   emb10, 10U, h_sa,   l_sa),   LFM_AUDIO_OK);

    lfm_root_bb_get_info(rbb, NULL, NULL, NULL, &pos, &lm_runs, &lm_skips);
    TDD_ASSERT_EQ_INT(pos,      10);
    TDD_ASSERT_EQ_INT(lm_runs,  2);
    TDD_ASSERT_EQ_INT(lm_skips, 9); /* first 8-chunk skipped lm head + 1 prefill */

    best_r = 0U; best_s = 0U; max_l_diff = 0.0f;
    for (uint32_t v = 0U; v < vs; ++v) {
        if (l_root[v] > l_root[best_r]) best_r = v;
        if (l_sa[v]   > l_sa[best_s])   best_s = v;
        float df = fabsf(l_root[v] - l_sa[v]);
        if (df > max_l_diff) max_l_diff = df;
    }
    printf("    [EMBD] B=10 batch: logits_max_diff=%.3e | top1 root=%u standalone=%u\n",
           (double)max_l_diff, best_r, best_s);
    TDD_ASSERT_EQ_INT(best_r, best_s);
    TDD_ASSERT(max_l_diff < 2e-1f);

    free(h_root); free(h_sa); free(l_root); free(l_sa); free(emb10);
    ex_arena_unmap(&bb_arena);
    lfm_dual_gguf_close(&gf_dual);
    lfm_root_bb_close(rbb);
}

/* --------------------------------------------------------------------------
 * Test 2: Real 24L LFM3-Audio-2B + mmproj Parity & S2S Turn Across Both Bridges
 * -------------------------------------------------------------------------- */
TDD_TEST(test_real_lfm3_2b_both_bridges_parity_and_s2s_turn) {
    const char *bb_path = resolve_asset_path("../models/LFM3-Audio-2B-Q4_K_M.gguf",
                                             "models/LFM3-Audio-2B-Q4_K_M.gguf");
    const char *mm_path = resolve_asset_path("../models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf",
                                             "models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf");
    if (!bb_path || !mm_path) {
#if defined(LFM_REQUIRE_GOLDEN)
        TDD_ASSERT(bb_path != NULL && mm_path != NULL);
#else
        printf("    [SKIP] LFM3-Audio-2B GGUFs absent (run with models/ for full 24L E2E check)\n");
        return;
#endif
    }

    /* 1. Open both real GGUFs via dual mmap + root engine */
    lfm_dual_gguf_t dual = {0};
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&dual, bb_path, mm_path), LFM_AUDIO_OK);

    lfm_root_bb_t *rbb = NULL;
    TDD_ASSERT_EQ_INT(lfm_root_bb_open(&rbb, bb_path, 256U, 0U), LFM_AUDIO_OK);
    lfm_backbone_adapter_t root_ad = {0};
    TDD_ASSERT_EQ_INT(lfm_root_bb_fill_adapter(rbb, &root_ad), LFM_AUDIO_OK);

    lfm_arena_t bb_arena = {0};
    TDD_ASSERT(ex_arena_mmap(&bb_arena, 128U * 1024U * 1024U));
    lfm3_bb_ctx_t sbb;
    TDD_ASSERT_EQ_INT(bb_init_from_gguf(&sbb, &bb_arena, &dual.backbone, NULL, 256U), LFM_AUDIO_OK);

    lfm_arena_t tp_arena = {0};
    TDD_ASSERT(ex_arena_mmap(&tp_arena, 256U * 1024U));
    lfm_tp_cfg_t tpcfg = { .n_threads = 0U, .spin_us = 80U, .pin_cores = false, .reserve_core0 = true };
    lfm_threadpool_t tp;
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &tp_arena, &tpcfg), LFM_AUDIO_OK);
    sbb.tp = &tp;

    lfm_backbone_adapter_t sa_ad = {
        .vtbl            = &g_lfm3_bb_vtbl,
        .ctx             = &sbb,
        .backbone_dim    = sbb.d_model,
        .text_vocab_size = sbb.vocab_size
    };

    TDD_ASSERT_EQ_INT(sbb.n_layers,   24);
    TDD_ASSERT_EQ_INT(sbb.d_model,    2048);
    TDD_ASSERT_EQ_INT(sbb.vocab_size, 128000);
    TDD_ASSERT_EQ_INT(root_ad.backbone_dim,    2048);
    TDD_ASSERT_EQ_INT(root_ad.text_vocab_size, 128000);

    float *h_r = (float *)calloc(2048U, sizeof(float));
    float *h_s = (float *)calloc(2048U, sizeof(float));
    float *l_r = (float *)calloc(128000U, sizeof(float));
    float *l_s = (float *)calloc(128000U, sizeof(float));
    TDD_ASSERT(h_r && h_s && l_r && l_s);

    /* 2. Compare 3-token prefill forward across all 24 ShortConv/SWA/Full layers + tied Q6_K LM head */
    const uint32_t prompt[3] = { 124894U, 124899U, 5922U };
    for (uint32_t i = 0U; i < 3U; ++i) {
        bool want = (i == 2U);
        TDD_ASSERT_EQ_INT(root_ad.vtbl->forward_token(root_ad.ctx, prompt[i],
                                                      want ? h_r : NULL, want ? l_r : NULL),
                          LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(sa_ad.vtbl->forward_token(sa_ad.ctx, prompt[i],
                                                    want ? h_s : NULL, want ? l_s : NULL),
                          LFM_AUDIO_OK);
    }

    uint32_t top_r = 0U, top_s = 0U;
    double l_sum_abs = 0.0;
    float  h_max_diff = 0.0f;
    for (uint32_t d = 0U; d < 2048U; ++d) {
        float df = fabsf(h_r[d] - h_s[d]);
        if (df > h_max_diff) h_max_diff = df;
    }
    for (uint32_t v = 0U; v < 128000U; ++v) {
        if (l_r[v] > l_r[top_r]) top_r = v;
        if (l_s[v] > l_s[top_s]) top_s = v;
        l_sum_abs += (double)fabsf(l_r[v] - l_s[v]);
    }
    double l_mae = l_sum_abs / 128000.0;
    printf("    [2B  ] 24L top1: root=%u (%.3f) | standalone=%u (%.3f) | h_max=%.4f | l_mae=%.4f\n",
           top_r, (double)l_r[top_r], top_s, (double)l_s[top_s], (double)h_max_diff, l_mae);
    TDD_ASSERT_EQ_INT(top_r, top_s);
    TDD_ASSERT(l_mae < 0.25);

    /* 3. Drive a real lfm_s2s_engine_t S2S turn (8 steps) via the root engine adapter + real mmproj depth */
    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = tp.n_threads, .spin_us = 20U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, &dual, &sched), LFM_AUDIO_OK);
    lfm_depth_cfg_t dcfg = {
        .n_layers = LFM3_DEPTH_LAYERS, .end_audio_code = LFM3_AUDIO_EOS_CODE,
        .reveal_schedule = {4U, 4U, 4U}
    };
    TDD_ASSERT_EQ_INT(lfm_depth_init(&rt_pipe.depth, &rt_pipe.arena_depth, &dual, NULL, &dcfg), LFM_AUDIO_OK);

    lfm_arena_t s2s_arena = {0};
    TDD_ASSERT(ex_arena_mmap(&s2s_arena, 4U * 1024U * 1024U));

    lfm_s2s_cfg_t s2s_cfg = {
        .tok_text_end = LFM3_TOK_TEXT_END, .tok_im_end = 124900U,
        .code_audio_end = LFM3_AUDIO_EOS_CODE, .backpressure_wait_us = 100U
    };
    lfm_s2s_engine_t eng;
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &s2s_arena, &rt_pipe, &rt_pipe.depth, &root_ad, &s2s_cfg),
                      LFM_AUDIO_OK);

    TDD_ASSERT_EQ_INT(root_ad.vtbl->reset(root_ad.ctx), LFM_AUDIO_OK);
    uint32_t steps = 0U;
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_S2S, prompt, 3U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_run_turn(&eng, 8U, NULL, &steps), LFM_AUDIO_OK);
    printf("    [S2S ] 8 steps -> text=%llu audio=%llu\n",
           (unsigned long long)eng.stats.text_tokens_emitted,
           (unsigned long long)eng.stats.audio_frames_emitted);
    TDD_ASSERT(steps >= 1U && steps <= 8U);

    ex_arena_unmap(&s2s_arena);
    lfm_rt_pipeline_destroy(&rt_pipe);
    free(h_r); free(h_s); free(l_r); free(l_s);
    sbb.tp = NULL;
    lfm_tp_destroy(&tp);
    ex_arena_unmap(&tp_arena);
    ex_arena_unmap(&bb_arena);
    lfm_root_bb_close(rbb);
    lfm_dual_gguf_close(&dual);
}

/* --------------------------------------------------------------------------
 * Test 3: BPE ChatML Tokenization + Full WAV-In -> Backbone -> Audio-Out E2E
 * -------------------------------------------------------------------------- */
typedef struct {
    const lfm_root_bb_t *bb;
    char                 text_buf[512];
    size_t               text_len;
    uint32_t             audio_frames;
} bridge_e2e_obs_t;

static void bridge_obs_text(void *u, uint32_t tok) {
    bridge_e2e_obs_t *o = (bridge_e2e_obs_t *)u;
    if (o->text_len + 16U < sizeof(o->text_buf)) {
        char   piece[64];
        size_t n = lfm_root_bb_detokenize(o->bb, tok, piece, sizeof(piece));
        if (n > 0U && o->text_len + n < sizeof(o->text_buf)) {
            memcpy(o->text_buf + o->text_len, piece, n);
            o->text_len += n;
            o->text_buf[o->text_len] = '\0';
        }
    }
}

static void bridge_obs_audio(void *u, const uint16_t codes[LFM3_FSQ_CODEBOOKS], bool is_eos) {
    (void)codes;
    bridge_e2e_obs_t *o = (bridge_e2e_obs_t *)u;
    if (!is_eos) o->audio_frames++;
}

TDD_TEST(test_real_lfm3_2b_bpe_chatml_and_e2e_audio_to_audio) {
    lfm_root_bb_specials_t sp_null = {0};
    uint32_t tok_cnt = 0U;
    uint32_t tmp_ids[8];
    char     det_buf[32];
    TDD_ASSERT(!lfm_root_bb_has_vocab(NULL));
    TDD_ASSERT_EQ_INT(lfm_root_bb_max_seq(NULL), 0);
    TDD_ASSERT_EQ_INT(lfm_root_bb_get_specials(NULL, &sp_null), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_root_bb_tokenize(NULL, "hi", tmp_ids, 8U, &tok_cnt), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_root_bb_detokenize(NULL, 1U, det_buf, sizeof(det_buf)), 0);

    const char *bb_path = resolve_asset_path("../models/LFM3-Audio-2B-Q4_K_M.gguf",
                                             "models/LFM3-Audio-2B-Q4_K_M.gguf");
    const char *mm_path = resolve_asset_path("../models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf",
                                             "models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf");
    if (!bb_path || !mm_path) {
        printf("    [SKIP] LFM3-Audio-2B GGUFs absent\n");
        return;
    }

    lfm_root_bb_t *rbb = NULL;
    TDD_ASSERT_EQ_INT(lfm_root_bb_open(&rbb, bb_path, 1024U, 0U), LFM_AUDIO_OK);
    TDD_ASSERT(lfm_root_bb_has_vocab(rbb));
    TDD_ASSERT_EQ_INT(lfm_root_bb_max_seq(rbb), 1024);

    lfm_root_bb_specials_t sp = {0};
    TDD_ASSERT_EQ_INT(lfm_root_bb_get_specials(rbb, &sp), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(sp.bos,         124894);
    TDD_ASSERT_EQ_INT(sp.im_start,    124899);
    TDD_ASSERT_EQ_INT(sp.im_end,      124900);
    TDD_ASSERT_EQ_INT(sp.audio_start, 125012);
    TDD_ASSERT_EQ_INT(sp.text_end,    125014);
    TDD_ASSERT_EQ_INT(sp.mixed_start, 125015);
    TDD_ASSERT_EQ_INT(sp.audio_in,    125031);
    TDD_ASSERT_EQ_INT(sp.audio_out,   125032);

    /* Validate atomic ChatML special-tag tokenization & UTF-8 round-trip */
    const char *sys_prompt =
        "<|startoftext|><|im_start|>system\nRespond with interleaved text and audio.<|im_end|>\n"
        "<|im_start|>user\n";
    uint32_t prefix_ids[128];
    uint32_t n_prefix = 0U;
    TDD_ASSERT_EQ_INT(lfm_root_bb_tokenize(rbb, sys_prompt, prefix_ids, 128U, &n_prefix), LFM_AUDIO_OK);
    TDD_ASSERT(n_prefix >= 10U && n_prefix < 40U);
    TDD_ASSERT_EQ_INT(prefix_ids[0], sp.bos);
    TDD_ASSERT_EQ_INT(prefix_ids[1], sp.im_start);
    TDD_ASSERT_EQ_INT(prefix_ids[n_prefix - 3U], sp.im_start);

    /* Control tags must yield 0 bytes when detokenized; plain text pieces must decode cleanly */
    TDD_ASSERT_EQ_INT(lfm_root_bb_detokenize(rbb, sp.im_end, det_buf, sizeof(det_buf)), 0);
    char roundtrip[128] = {0};
    size_t rt_pos = 0U;
    for (uint32_t i = 0U; i < n_prefix; ++i) {
        size_t n = lfm_root_bb_detokenize(rbb, prefix_ids[i],
                                          roundtrip + rt_pos, sizeof(roundtrip) - rt_pos);
        rt_pos += n;
    }
    TDD_ASSERT(strstr(roundtrip, "Respond with interleaved text and audio.") != NULL);

    /* Full Audio-In (0.5 s speech-modulated waveform) -> Encoder -> BB-RT -> Depth -> Vocoder */
    lfm_dual_gguf_t dual = {0};
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&dual, bb_path, mm_path), LFM_AUDIO_OK);

    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 0U, .spin_us = 40U, .pin_prime_cores = false };
    lfm_cpu_governor_t gov = {0};
    (void)lfm_cpu_gov_discover(&gov);
    sched.n_backbone_threads = lfm_cpu_gov_clamp_threads(&gov, 0U);
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, &dual, &sched), LFM_AUDIO_OK);

    lfm_threadpool_t tp;
    lfm_tp_cfg_t tpcfg = { .n_threads = 0U, .spin_us = 60U, .pin_cores = false, .reserve_core0 = true };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &rt_pipe.arena_bb, &tpcfg), LFM_AUDIO_OK);

    lfm_audio_enc_cfg_t ecfg = {0};
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_lfm3(&rt_pipe.enc, &rt_pipe.arena_enc, &dual, NULL, &ecfg),
                      LFM_AUDIO_OK);
    lfm_depth_cfg_t dcfg = {
        .n_layers = LFM3_DEPTH_LAYERS, .end_audio_code = LFM3_AUDIO_EOS_CODE,
        .reveal_schedule = {4U, 4U, 4U}
    };
    TDD_ASSERT_EQ_INT(lfm_depth_init(&rt_pipe.depth, &rt_pipe.arena_depth, &dual, NULL, &dcfg),
                      LFM_AUDIO_OK);
    lfm_vocoder_cfg_t vcfg = {0};
    TDD_ASSERT_EQ_INT(lfm_vocoder_init(&rt_pipe.vocoder, &rt_pipe.arena_voc, &dual, NULL, &vcfg),
                      LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(&rt_pipe, &tp), LFM_AUDIO_OK);
    TDD_ASSERT(rt_pipe.depth.tp == &tp);

    lfm_vad_cfg_t vcfg_vad;
    lfm_vad_default_cfg(&vcfg_vad);
    vcfg_vad.hangover_frames = 8U;
    TDD_ASSERT_EQ_INT(lfm_rt_set_vad_cfg(&rt_pipe, &vcfg_vad, true), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_start(&rt_pipe, LFM_MODE_S2S), LFM_AUDIO_OK);

    /* Push 0.5 s speech-band signal + 0.12 s silence for VAD start + end auto-flush */
    static float pcm_in[9920];
    const double two_pi = 6.28318530717958647692;
    for (uint32_t i = 0U; i < 8000U; ++i) {
        double t = (double)i / 16000.0;
        pcm_in[i] = 0.25f * (float)(sin(two_pi * 220.0 * t) + 0.5 * sin(two_pi * 440.0 * t));
    }
    memset(pcm_in + 8000U, 0, 1920U * sizeof(float));
    for (uint32_t off = 0U; off < 9920U; off += 160U) {
        TDD_ASSERT_EQ_INT(lfm_rt_on_mic_capture(&rt_pipe, pcm_in + off, 160U), 160);
    }

    lfm_rt_telemetry_t wait_tel = {0};
    for (uint32_t ms = 0U; ms < 2500U; ++ms) {
        (void)lfm_rt_get_telemetry(&rt_pipe, &wait_tel);
        if (lfm_spsc_available(&rt_pipe.ring_pcm_in) == 0U && wait_tel.vad_enc_flushes >= 1ULL &&
            lfm_spsc_available(&rt_pipe.ring_embd) >= 5U) {
            break;
        }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        (void)nanosleep(&ts, NULL);
    }

    uint32_t suffix_ids[32];
    uint32_t n_suffix = 0U;
    TDD_ASSERT_EQ_INT(lfm_root_bb_tokenize(rbb, "<|im_end|>\n<|im_start|>assistant\n<|mixed_start|>",
                                           suffix_ids, 32U, &n_suffix), LFM_AUDIO_OK);

    lfm_backbone_adapter_t root_ad = {0};
    TDD_ASSERT_EQ_INT(lfm_root_bb_fill_adapter(rbb, &root_ad), LFM_AUDIO_OK);

    bridge_e2e_obs_t obs = { .bb = rbb };
    lfm_s2s_cfg_t s2s_cfg = {
        .tok_text_end = sp.text_end, .tok_im_end = sp.im_end,
        .code_audio_end = LFM3_AUDIO_EOS_CODE, .backpressure_wait_us = 200U,
        .on_text_token = bridge_obs_text, .on_audio_frame = bridge_obs_audio,
        .cb_user_ctx = &obs
    };
    lfm_arena_t s2s_arena = {0};
    TDD_ASSERT(ex_arena_mmap(&s2s_arena, 4U * 1024U * 1024U));

    lfm_s2s_engine_t eng;
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &s2s_arena, &rt_pipe, &rt_pipe.depth, &root_ad, &s2s_cfg),
                      LFM_AUDIO_OK);

    uint32_t ingested = 0U, steps = 0U;
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_S2S, prefix_ids, n_prefix), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_ingest_audio(&eng, 64U, &ingested), LFM_AUDIO_OK);
    TDD_ASSERT(ingested >= 5U);
    TDD_ASSERT_EQ_INT(lfm_s2s_prefill_tokens(&eng, suffix_ids, n_suffix), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_run_turn(&eng, 24U, NULL, &steps), LFM_AUDIO_OK);

    /* Drain Worker 2 decoded 24 kHz PCM output */
    float pcm_out[24U * LFM3_CODEC_SAMPLES_PER_FRAME];
    uint32_t pcm_got = 0U;
    for (uint32_t ms = 0U; ms < 500U; ++ms) {
        uint32_t got = lfm_rt_on_speaker_play(&rt_pipe, pcm_out + pcm_got,
                                              (uint32_t)(sizeof(pcm_out) / sizeof(pcm_out[0])) - pcm_got);
        pcm_got += got;
        if (pcm_got >= obs.audio_frames * LFM3_CODEC_SAMPLES_PER_FRAME &&
            lfm_spsc_available(&rt_pipe.ring_codes) == 0U &&
            lfm_spsc_available(&rt_pipe.ring_pcm_out) == 0U) {
            break;
        }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        (void)nanosleep(&ts, NULL);
    }

    double sum_sq = 0.0;
    for (uint32_t i = 0U; i < pcm_got; ++i) {
        TDD_ASSERT(isfinite(pcm_out[i]));
        sum_sq += (double)pcm_out[i] * (double)pcm_out[i];
    }
    double out_rms = (pcm_got > 0U) ? sqrt(sum_sq / (double)pcm_got) : 0.0;
    printf("    [E2E ] in_toks=%u -> steps=%u text=\"%s\" audio_fr=%llu pcm=%u rms=%.4f\n",
           ingested, steps, obs.text_buf,
           (unsigned long long)eng.stats.audio_frames_emitted, pcm_got, out_rms);

    TDD_ASSERT(steps >= 1U);
    if (eng.stats.audio_frames_emitted > 0ULL) {
        TDD_ASSERT(pcm_got >= LFM3_CODEC_SAMPLES_PER_FRAME);
        TDD_ASSERT(out_rms > 1e-4);
    }

    /* Turn 2 multi-turn continuation check (close assistant turn & advance) */
    uint32_t cont_ids[32];
    uint32_t n_cont = 0U;
    TDD_ASSERT_EQ_INT(lfm_root_bb_tokenize(rbb, "<|im_end|>\n<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n<|mixed_start|>",
                                           cont_ids, 32U, &n_cont), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_S2S, cont_ids, n_cont), LFM_AUDIO_OK);
    uint32_t steps2 = 0U;
    TDD_ASSERT_EQ_INT(lfm_s2s_run_turn(&eng, 8U, NULL, &steps2), LFM_AUDIO_OK);
    TDD_ASSERT(steps2 >= 1U);

    ex_arena_unmap(&s2s_arena);
    lfm_rt_pipeline_stop(&rt_pipe);
    (void)lfm_rt_bind_threadpool(&rt_pipe, NULL);
    lfm_tp_destroy(&tp);
    lfm_rt_pipeline_destroy(&rt_pipe);
    lfm_root_bb_close(rbb);
    lfm_dual_gguf_close(&dual);
}

int main(void) {
    TDD_RUN(test_root_adapter_contracts_and_toy_parity_with_standalone);
    TDD_RUN(test_real_lfm3_2b_both_bridges_parity_and_s2s_turn);
    TDD_RUN(test_real_lfm3_2b_bpe_chatml_and_e2e_audio_to_audio);
    return tdd_summary("Backbone Bridges (Standalone + Root tools/lfm3_engine.c)");
}
