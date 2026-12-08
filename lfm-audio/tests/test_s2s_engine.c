#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "lfm_depth_fsm.h"
#include "lfm_rt_pipeline.h"
#include "lfm_s2s_engine.h"
#include "tdd_harness.h"

#define S2S_T_D      16U
#define S2S_T_FFN    32U
#define S2S_T_BB     32U
#define S2S_T_HEADS  2U
#define S2S_T_KVH    2U
#define S2S_T_HDIM   8U
#define S2S_T_VOCAB  16U /* codes 0..14 normal, code 15 = EOS */
#define S2S_T_EOS_A  15U
#define S2S_T_TVOC   64U
#define S2S_T_TEND   60U
#define S2S_T_IMEND  61U

static LFM_ALIGN64 uint8_t g_s2s_depth_arena[512 * 1024];
static LFM_ALIGN64 uint8_t g_s2s_eng_arena[512 * 1024];

/* --------------------------------------------------------------------------
 * Real 1-Layer MaskGIT Depth Model Fixture
 *   backbone_h[0] = +10.0f -> decodes distinct normal codes [1..12]
 *   backbone_h[0] = -10.0f -> decodes EOS code 15 on all 12 codebooks
 * -------------------------------------------------------------------------- */

typedef struct {
    float bp_w[S2S_T_D * S2S_T_BB];
    float bp_b[S2S_T_D];
    float mask_e[12 * S2S_T_D];
    float depth_cb[12 * S2S_T_VOCAB * S2S_T_D];
    float attn_norm[S2S_T_D];
    float wq[S2S_T_D * S2S_T_D];
    float wk[S2S_T_D * S2S_T_D];
    float wv[S2S_T_D * S2S_T_D];
    float wo[S2S_T_D * S2S_T_D];
    float ffn_norm[S2S_T_D];
    float wg[S2S_T_FFN * S2S_T_D];
    float wu[S2S_T_FFN * S2S_T_D];
    float wd[S2S_T_D * S2S_T_FFN];
    float final_norm[S2S_T_D];
    float lm_heads[12 * S2S_T_VOCAB * S2S_T_D];
    float bb_cb[12 * S2S_T_VOCAB * S2S_T_BB];
    lfm_depth_layer_weights_t lw[1];
} s2s_depth_fixture_t;

static s2s_depth_fixture_t g_dfix;

static void init_depth_fixture(lfm_depth_ctx_t *depth, lfm_arena_t *arena) {
    memset(&g_dfix, 0, sizeof(g_dfix));

    g_dfix.bp_w[0] = 1.0f;
    for (uint32_t d = 0U; d < S2S_T_D; ++d) {
        g_dfix.attn_norm[d]  = 1.0f;
        g_dfix.ffn_norm[d]   = 1.0f;
        g_dfix.final_norm[d] = 1.0f;
    }

    for (uint32_t cb = 0U; cb < 12U; ++cb) {
        uint32_t normal_code = cb + 1U;
        g_dfix.lm_heads[((size_t)cb * S2S_T_VOCAB + normal_code) * S2S_T_D + 0U] =  5.0f;
        g_dfix.lm_heads[((size_t)cb * S2S_T_VOCAB + S2S_T_EOS_A) * S2S_T_D + 0U] = -5.0f;

        for (uint32_t v = 0U; v < S2S_T_VOCAB; ++v) {
            g_dfix.bb_cb[((size_t)cb * S2S_T_VOCAB + v) * S2S_T_BB + 0U] = (float)v;
            g_dfix.bb_cb[((size_t)cb * S2S_T_VOCAB + v) * S2S_T_BB + 1U] = 1.0f;
        }
    }

    g_dfix.lw[0] = (lfm_depth_layer_weights_t){
        .attn_norm_w = g_dfix.attn_norm,
        .wq = g_dfix.wq, .wk = g_dfix.wk, .wv = g_dfix.wv, .wo = g_dfix.wo,
        .ffn_norm_w = g_dfix.ffn_norm,
        .w_gate = g_dfix.wg, .w_up = g_dfix.wu, .w_down = g_dfix.wd
    };

    lfm_depth_weights_t w = {
        .backbone_proj_w  = g_dfix.bp_w,
        .backbone_proj_b  = g_dfix.bp_b,
        .mask_embd        = g_dfix.mask_e,
        .pos_embd         = NULL,
        .depth_cb_embd    = g_dfix.depth_cb,
        .layers           = g_dfix.lw,
        .final_norm_w     = g_dfix.final_norm,
        .lm_heads         = g_dfix.lm_heads,
        .backbone_cb_embd = g_dfix.bb_cb
    };

    lfm_depth_cfg_t cfg = {
        .d_model = S2S_T_D, .ffn_dim = S2S_T_FFN, .backbone_dim = S2S_T_BB,
        .n_layers = 1U, .n_heads = S2S_T_HEADS, .n_kv_heads = S2S_T_KVH,
        .head_dim = S2S_T_HDIM, .n_codebooks = 12U, .vocab_per_cb = S2S_T_VOCAB,
        .end_audio_code = S2S_T_EOS_A, .rms_eps = 1e-5f, .reveal_schedule = {4U, 4U, 4U}
    };

    lfm_arena_reset(arena);
    TDD_ASSERT_EQ_INT(lfm_depth_init_raw(depth, arena, &w, &cfg), LFM_AUDIO_OK);
}

/* --------------------------------------------------------------------------
 * Scripted Mock LFM Text Backbone (Implements lfm_backbone_vtbl_t)
 * -------------------------------------------------------------------------- */

typedef struct {
    const uint32_t *text_script;
    uint32_t        text_script_len;
    uint32_t        text_cursor;

    uint32_t        audio_normal_budget;
    uint32_t        audio_feedback_seen;

    uint32_t        tok_calls;
    uint32_t        embd_calls;
    uint32_t        embd_tokens_total;
    uint32_t        logits_requests;
    float           last_embd_s0;
    float           last_embd_s1;
} mock_bb_t;

static void mock_emit_state(mock_bb_t *m, float *out_hidden, float *out_logits) {
    if (out_hidden) {
        memset(out_hidden, 0, S2S_T_BB * sizeof(float));
        bool emit_eos = (m->audio_feedback_seen >= m->audio_normal_budget);
        out_hidden[0] = emit_eos ? -10.0f : 10.0f;
    }
    if (out_logits) {
        m->logits_requests++;
        for (uint32_t v = 0U; v < S2S_T_TVOC; ++v) out_logits[v] = -10.0f;
        uint32_t next_tok = (m->text_cursor < m->text_script_len)
                                ? m->text_script[m->text_cursor++]
                                : S2S_T_IMEND;
        out_logits[next_tok] = 10.0f;
    }
}

static lfm_status_t mock_bb_reset(void *ctx) {
    mock_bb_t *m = (mock_bb_t *)ctx;
    m->text_cursor         = 0U;
    m->audio_feedback_seen = 0U;
    m->tok_calls           = 0U;
    m->embd_calls          = 0U;
    m->embd_tokens_total   = 0U;
    m->logits_requests     = 0U;
    return LFM_AUDIO_OK;
}

static lfm_status_t mock_bb_forward_token(void *ctx, uint32_t token_id,
                                          float *out_hidden, float *out_logits) {
    (void)token_id;
    mock_bb_t *m = (mock_bb_t *)ctx;
    m->tok_calls++;
    mock_emit_state(m, out_hidden, out_logits);
    return LFM_AUDIO_OK;
}

static lfm_status_t mock_bb_forward_embd(void *ctx, const float *embd, uint32_t n_tokens,
                                         float *out_hidden, float *out_logits) {
    mock_bb_t *m = (mock_bb_t *)ctx;
    m->embd_calls++;
    m->embd_tokens_total += n_tokens;
    const float *last = embd + (size_t)(n_tokens - 1U) * S2S_T_BB;
    m->last_embd_s0 = last[0];
    m->last_embd_s1 = last[1];

    if (n_tokens == 1U && fabsf(last[1] - 12.0f) < 1e-3f) {
        m->audio_feedback_seen++;
    }
    mock_emit_state(m, out_hidden, out_logits);
    return LFM_AUDIO_OK;
}

static const lfm_backbone_vtbl_t g_mock_bb_vtbl = {
    .reset         = mock_bb_reset,
    .forward_token = mock_bb_forward_token,
    .forward_embd  = mock_bb_forward_embd
};

typedef struct {
    uint32_t text_log[64];
    uint32_t n_text;
    uint32_t n_audio_normal;
    uint32_t n_audio_eos;
} obs_log_t;

static void obs_on_text(void *u, uint32_t tok) {
    obs_log_t *o = (obs_log_t *)u;
    if (o->n_text < 64U) o->text_log[o->n_text++] = tok;
}

static void obs_on_audio(void *u, const uint16_t codes[12], bool is_eos) {
    (void)codes;
    obs_log_t *o = (obs_log_t *)u;
    if (is_eos) o->n_audio_eos++;
    else        o->n_audio_normal++;
}

/* --------------------------------------------------------------------------
 * Test 1: ASR Mode (ring_embd Ingest -> Batched lfm3_forward_embd -> Text)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_s2s_asr_mode_audio_ingest_and_greedy_text) {
    lfm_arena_t d_arena, e_arena;
    lfm_arena_init_buf(&d_arena, g_s2s_depth_arena, sizeof(g_s2s_depth_arena));
    lfm_arena_init_buf(&e_arena, g_s2s_eng_arena,   sizeof(g_s2s_eng_arena));

    lfm_depth_ctx_t depth;
    init_depth_fixture(&depth, &d_arena);

    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 20U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    const uint32_t script[5] = { 10U, 20U, 30U, 40U, S2S_T_TEND };
    mock_bb_t bb_state = { .text_script = script, .text_script_len = 5U };
    lfm_backbone_adapter_t bb = {
        .vtbl = &g_mock_bb_vtbl, .ctx = &bb_state,
        .backbone_dim = S2S_T_BB, .text_vocab_size = S2S_T_TVOC
    };

    obs_log_t obs;
    memset(&obs, 0, sizeof(obs));
    lfm_s2s_cfg_t cfg = {
        .tok_text_end = S2S_T_TEND, .tok_im_end = S2S_T_IMEND, .code_audio_end = S2S_T_EOS_A,
        .text_temperature = 0.0f, .audio_temperature = 0.0f, .max_prefill_batch = 4U,
        .on_text_token = obs_on_text, .on_audio_frame = obs_on_audio, .cb_user_ctx = &obs
    };

    lfm_s2s_engine_t eng;
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &e_arena, &rt_pipe, &depth, &bb, &cfg), LFM_AUDIO_OK);

    static float enc_slot[LFM3_BACKBONE_DIM];
    for (uint32_t k = 0U; k < 4U; ++k) {
        memset(enc_slot, 0, sizeof(enc_slot));
        enc_slot[0] = (float)(k + 1U) * 0.5f;
        enc_slot[1] = 2.0f;
        TDD_ASSERT_EQ_INT(lfm_spsc_push(&rt_pipe.ring_embd, enc_slot, 1U), 1);
    }

    uint32_t ingested = 0U, steps = 0U;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_ASR, NULL, 0U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_ingest_audio(&eng, 8U, &ingested), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_run_turn(&eng, 32U, NULL, &steps), LFM_AUDIO_OK);
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    TDD_ASSERT_EQ_INT(hits,      0);
    TDD_ASSERT_EQ_INT(ingested,  4);
    TDD_ASSERT_EQ_INT(bb_state.embd_calls,        1);
    TDD_ASSERT_EQ_INT(bb_state.embd_tokens_total, 4);
    TDD_ASSERT_NEAR(bb_state.last_embd_s0, 2.0f, 1e-6f);
    TDD_ASSERT_EQ_INT(steps,     5);
    TDD_ASSERT_EQ_INT(obs.n_text, 5);
    for (uint32_t i = 0U; i < 5U; ++i) {
        TDD_ASSERT_EQ_INT(obs.text_log[i], script[i]);
    }
    TDD_ASSERT_EQ_INT(obs.n_audio_normal, 0);
    TDD_ASSERT_EQ_INT(obs.n_audio_eos,    0);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&rt_pipe.ring_codes), 0);
    TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&eng.fsm), LFM_FSM_DONE);

    lfm_rt_pipeline_destroy(&rt_pipe);
}

/* --------------------------------------------------------------------------
 * Test 2: TTS Mode (MaskGIT -> ring_codes -> Sum Embd -> EOS Never Pushed)
 * -------------------------------------------------------------------------- */
TDD_TEST(test_s2s_tts_mode_maskgit_sum_embd_and_eos_isolation) {
    lfm_arena_t d_arena, e_arena;
    lfm_arena_init_buf(&d_arena, g_s2s_depth_arena, sizeof(g_s2s_depth_arena));
    lfm_arena_init_buf(&e_arena, g_s2s_eng_arena,   sizeof(g_s2s_eng_arena));

    lfm_depth_ctx_t depth;
    init_depth_fixture(&depth, &d_arena);

    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 20U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    mock_bb_t bb_state = { .audio_normal_budget = 5U };
    lfm_backbone_adapter_t bb = {
        .vtbl = &g_mock_bb_vtbl, .ctx = &bb_state,
        .backbone_dim = S2S_T_BB, .text_vocab_size = S2S_T_TVOC
    };

    obs_log_t obs;
    memset(&obs, 0, sizeof(obs));
    lfm_s2s_cfg_t cfg = {
        .tok_text_end = S2S_T_TEND, .tok_im_end = S2S_T_IMEND, .code_audio_end = S2S_T_EOS_A,
        .on_text_token = obs_on_text, .on_audio_frame = obs_on_audio, .cb_user_ctx = &obs
    };

    lfm_s2s_engine_t eng;
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &e_arena, &rt_pipe, &depth, &bb, &cfg), LFM_AUDIO_OK);

    const uint32_t prompt[3] = { 1U, 2U, 3U };
    uint32_t steps = 0U;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_TTS, prompt, 3U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_run_turn(&eng, 32U, NULL, &steps), LFM_AUDIO_OK);
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    TDD_ASSERT_EQ_INT(hits,  0);
    TDD_ASSERT_EQ_INT(steps, 6);
    TDD_ASSERT_EQ_INT(bb_state.tok_calls,       3);
    TDD_ASSERT_EQ_INT(bb_state.logits_requests, 0);
    TDD_ASSERT_EQ_INT(bb_state.embd_calls,      5);
    TDD_ASSERT_NEAR(bb_state.last_embd_s0, 78.0f, 1e-4f);
    TDD_ASSERT_EQ_INT(obs.n_audio_normal, 5);
    TDD_ASSERT_EQ_INT(obs.n_audio_eos,    1);

    TDD_ASSERT_EQ_INT(lfm_spsc_available(&rt_pipe.ring_codes), 5);
    for (uint32_t f = 0U; f < 5U; ++f) {
        uint16_t popped[12];
        TDD_ASSERT_EQ_INT(lfm_spsc_pop(&rt_pipe.ring_codes, popped, 1U), 1);
        for (uint32_t cb = 0U; cb < 12U; ++cb) {
            TDD_ASSERT_EQ_INT(popped[cb], cb + 1U);
            TDD_ASSERT(popped[cb] != S2S_T_EOS_A);
        }
    }

    lfm_rt_pipeline_destroy(&rt_pipe);
}

/* --------------------------------------------------------------------------
 * Test 3: Interleaved 6-Text / 12-Audio S2S + Tail Drain & Early Audio EOS
 * -------------------------------------------------------------------------- */
TDD_TEST(test_s2s_interleaved_6_text_12_audio_and_early_eos_paths) {
    lfm_arena_t d_arena, e_arena;
    lfm_arena_init_buf(&d_arena, g_s2s_depth_arena, sizeof(g_s2s_depth_arena));
    lfm_arena_init_buf(&e_arena, g_s2s_eng_arena,   sizeof(g_s2s_eng_arena));

    lfm_depth_ctx_t depth;
    init_depth_fixture(&depth, &d_arena);

    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 20U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    const uint32_t script_a[10] = { 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, S2S_T_TEND };
    mock_bb_t bb_a = { .text_script = script_a, .text_script_len = 10U, .audio_normal_budget = 15U };
    lfm_backbone_adapter_t ad_a = {
        .vtbl = &g_mock_bb_vtbl, .ctx = &bb_a,
        .backbone_dim = S2S_T_BB, .text_vocab_size = S2S_T_TVOC
    };

    lfm_s2s_cfg_t cfg = {
        .tok_text_end = S2S_T_TEND, .tok_im_end = S2S_T_IMEND, .code_audio_end = S2S_T_EOS_A
    };
    lfm_s2s_engine_t eng;
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &e_arena, &rt_pipe, &depth, &ad_a, &cfg), LFM_AUDIO_OK);

    const uint32_t p_tok[1] = { 5U };
    lfm_fsm_action_t trace[32];
    uint32_t n_trace = 0U;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_S2S, p_tok, 1U), LFM_AUDIO_OK);
    while (lfm_fsm_next_action(&eng.fsm) != LFM_FSM_DONE && n_trace < 32U) {
        lfm_s2s_step_result_t r;
        TDD_ASSERT_EQ_INT(lfm_s2s_step(&eng, &r), LFM_AUDIO_OK);
        trace[n_trace++] = r.action;
    }
    uint64_t hits_a = tdd_nomalloc_disarm_and_count();

    TDD_ASSERT_EQ_INT(hits_a,  0);
    TDD_ASSERT_EQ_INT(n_trace, 26);
    for (uint32_t i = 0U;  i < 6U;  ++i) TDD_ASSERT_EQ_INT(trace[i], LFM_FSM_EMIT_TEXT);
    for (uint32_t i = 6U;  i < 18U; ++i) TDD_ASSERT_EQ_INT(trace[i], LFM_FSM_EMIT_AUDIO);
    for (uint32_t i = 18U; i < 22U; ++i) TDD_ASSERT_EQ_INT(trace[i], LFM_FSM_EMIT_TEXT);
    for (uint32_t i = 22U; i < 26U; ++i) TDD_ASSERT_EQ_INT(trace[i], LFM_FSM_EMIT_AUDIO);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&rt_pipe.ring_codes), 15);
    TDD_ASSERT_EQ_INT(bb_a.logits_requests, 10);

    lfm_spsc_reset(&rt_pipe.ring_codes);
    const uint32_t script_b[9] = { 1U, 2U, 3U, 4U, 5U, 6U, 11U, 12U, S2S_T_IMEND };
    mock_bb_t bb_b = { .text_script = script_b, .text_script_len = 9U, .audio_normal_budget = 2U };
    lfm_backbone_adapter_t ad_b = {
        .vtbl = &g_mock_bb_vtbl, .ctx = &bb_b,
        .backbone_dim = S2S_T_BB, .text_vocab_size = S2S_T_TVOC
    };

    lfm_arena_reset(&e_arena);
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &e_arena, &rt_pipe, &depth, &ad_b, &cfg), LFM_AUDIO_OK);

    uint32_t steps_b = 0U;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_S2S, p_tok, 1U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_run_turn(&eng, 32U, NULL, &steps_b), LFM_AUDIO_OK);
    uint64_t hits_b = tdd_nomalloc_disarm_and_count();

    TDD_ASSERT_EQ_INT(hits_b,  0);
    TDD_ASSERT_EQ_INT(steps_b, 12);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&rt_pipe.ring_codes), 2);
    TDD_ASSERT_EQ_INT(eng.stats.text_tokens_emitted,  9);
    TDD_ASSERT_EQ_INT(eng.stats.audio_frames_emitted, 2);
    TDD_ASSERT_EQ_INT(lfm_fsm_next_action(&eng.fsm), LFM_FSM_DONE);

    lfm_rt_pipeline_destroy(&rt_pipe);
}

/* --------------------------------------------------------------------------
 * Test 4: Ring-Codes Backpressure Lossless Retry & Barge-In Cancellation
 * -------------------------------------------------------------------------- */
TDD_TEST(test_s2s_ring_codes_backpressure_lossless_retry_and_barge_in) {
    lfm_arena_t d_arena, e_arena;
    lfm_arena_init_buf(&d_arena, g_s2s_depth_arena, sizeof(g_s2s_depth_arena));
    lfm_arena_init_buf(&e_arena, g_s2s_eng_arena,   sizeof(g_s2s_eng_arena));

    lfm_depth_ctx_t depth;
    init_depth_fixture(&depth, &d_arena);

    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 20U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    mock_bb_t bb_state = { .audio_normal_budget = 10U };
    lfm_backbone_adapter_t bb = {
        .vtbl = &g_mock_bb_vtbl, .ctx = &bb_state,
        .backbone_dim = S2S_T_BB, .text_vocab_size = S2S_T_TVOC
    };

    lfm_s2s_cfg_t cfg = {
        .tok_text_end = S2S_T_TEND, .tok_im_end = S2S_T_IMEND,
        .code_audio_end = S2S_T_EOS_A, .backpressure_wait_us = 0U
    };
    lfm_s2s_engine_t eng;
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &e_arena, &rt_pipe, &depth, &bb, &cfg), LFM_AUDIO_OK);

    uint16_t dummy[12] = {0};
    uint32_t cap = rt_pipe.ring_codes.cap_mask + 1U;
    for (uint32_t i = 0U; i < cap; ++i) {
        TDD_ASSERT_EQ_INT(lfm_spsc_push(&rt_pipe.ring_codes, dummy, 1U), 1);
    }

    const uint32_t prompt[1] = { 1U };
    lfm_s2s_step_result_t res;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_TTS, prompt, 1U), LFM_AUDIO_OK);

    TDD_ASSERT_EQ_INT(lfm_s2s_step(&eng, &res), LFM_AUDIO_ERR_FULL);
    TDD_ASSERT(eng.has_pending_audio);
    TDD_ASSERT_EQ_INT(bb_state.embd_calls, 0);
    TDD_ASSERT_EQ_INT(eng.stats.backpressure_retries, 1);

    TDD_ASSERT_EQ_INT(lfm_s2s_step(&eng, &res), LFM_AUDIO_ERR_FULL);
    TDD_ASSERT_EQ_INT(bb_state.embd_calls, 0);

    TDD_ASSERT_EQ_INT(lfm_spsc_pop(&rt_pipe.ring_codes, dummy, 1U), 1);
    TDD_ASSERT_EQ_INT(lfm_s2s_step(&eng, &res), LFM_AUDIO_OK);
    TDD_ASSERT(!eng.has_pending_audio);
    TDD_ASSERT_EQ_INT(bb_state.embd_calls, 1);
    TDD_ASSERT_EQ_INT(res.audio_codes[0],  1);
    TDD_ASSERT_EQ_INT(res.audio_codes[11], 12);

    lfm_spsc_reset(&rt_pipe.ring_codes);
    _Atomic bool cancel = true;
    uint32_t steps = 99U;
    TDD_ASSERT_EQ_INT(lfm_s2s_run_turn(&eng, 20U, &cancel, &steps), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(steps, 0);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    lfm_rt_pipeline_destroy(&rt_pipe);
}

/* --------------------------------------------------------------------------
 * Test 5: Live Concurrent TSan Stress with Active N-1 rt_pipeline Workers
 * -------------------------------------------------------------------------- */
TDD_TEST(test_s2s_live_concurrent_tsan_workers_and_zero_malloc) {
    lfm_arena_t d_arena, e_arena;
    lfm_arena_init_buf(&d_arena, g_s2s_depth_arena, sizeof(g_s2s_depth_arena));
    lfm_arena_init_buf(&e_arena, g_s2s_eng_arena,   sizeof(g_s2s_eng_arena));

    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 3U, .spin_us = 30U, .pin_prime_cores = true };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    /* Initialize Depthformer directly inside rt_pipe.depth + bind shared pool */
    init_depth_fixture(&rt_pipe.depth, &rt_pipe.arena_depth);

    lfm_threadpool_t tp;
    lfm_tp_cfg_t tp_cfg = {
        .n_threads = 2U, .spin_us = 30U, .pin_cores = false, .reserve_core0 = true
    };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &d_arena, &tp_cfg), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(&rt_pipe, &tp), LFM_AUDIO_OK);
    TDD_ASSERT(rt_pipe.depth.tp == &tp);

    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_start(&rt_pipe, LFM_MODE_S2S), LFM_AUDIO_OK);

    const uint32_t script[7] = { 1U, 2U, 3U, 4U, 5U, 6U, S2S_T_TEND };
    mock_bb_t bb_state = { .text_script = script, .text_script_len = 7U, .audio_normal_budget = 24U };
    lfm_backbone_adapter_t bb = {
        .vtbl = &g_mock_bb_vtbl, .ctx = &bb_state,
        .backbone_dim = S2S_T_BB, .text_vocab_size = S2S_T_TVOC
    };

    lfm_s2s_cfg_t cfg = {
        .tok_text_end = S2S_T_TEND, .tok_im_end = S2S_T_IMEND,
        .code_audio_end = S2S_T_EOS_A, .backpressure_wait_us = 200U
    };
    lfm_s2s_engine_t eng;
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &e_arena, &rt_pipe, &rt_pipe.depth, &bb, &cfg), LFM_AUDIO_OK);

    static float embd_in[LFM3_BACKBONE_DIM];
    memset(embd_in, 0, sizeof(embd_in));
    embd_in[0] = 1.0f;
    TDD_ASSERT_EQ_INT(lfm_spsc_push(&rt_pipe.ring_embd, embd_in, 1U), 1);

    uint32_t ingested = 0U, steps = 0U;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_S2S, NULL, 0U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_ingest_audio(&eng, 4U, &ingested), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_s2s_run_turn(&eng, 64U, NULL, &steps), LFM_AUDIO_OK);

    uint32_t waited_ms = 0U;
    while (lfm_spsc_available(&rt_pipe.ring_codes) > 0U && waited_ms < 200U) {
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        (void)nanosleep(&ts, NULL);
        waited_ms++;
    }
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    lfm_rt_pipeline_stop(&rt_pipe);
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(&rt_pipe, NULL), LFM_AUDIO_OK);
    TDD_ASSERT(rt_pipe.depth.tp == NULL);
    lfm_tp_destroy(&tp);
    lfm_rt_pipeline_destroy(&rt_pipe);

    TDD_ASSERT_EQ_INT(hits,     0);
    TDD_ASSERT_EQ_INT(ingested, 1);
    TDD_ASSERT_EQ_INT(steps,    32);
    TDD_ASSERT_EQ_INT(eng.stats.audio_frames_emitted, 24);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&rt_pipe.ring_codes), 0);
}

/* --------------------------------------------------------------------------
 * Test 6: Zero-Malloc Top-K, Top-P & Deduplicated Repetition Penalty Sampler
 * -------------------------------------------------------------------------- */
TDD_TEST(test_s2s_topk_topp_repetition_penalty_zero_malloc) {
    lfm_sample_cand_t cands[64];
    float logits[64];
    uint64_t rng = 0x5A190001ULL;

    tdd_nomalloc_arm();

    for (uint32_t i = 0U; i < 16U; ++i) logits[i] = -5.0f;
    logits[3] =  4.0f;
    logits[5] =  2.5f;
    logits[7] = -1.0f;
    const uint32_t hist[5] = { 3U, 7U, 3U, 3U, 999U };

    uint32_t tok = lfm_s2s_sample_logits(logits, 16U, 0.0f, 0U, 1.0f, 2.0f,
                                         hist, 5U, cands, 64U, &rng);
    TDD_ASSERT_EQ_INT(tok, 5);
    TDD_ASSERT_NEAR(logits[3],  2.0f, 1e-6f);
    TDD_ASSERT_NEAR(logits[7], -2.0f, 1e-6f);

    uint32_t counts[64] = {0};
    for (uint32_t d = 0U; d < 2000U; ++d) {
        for (uint32_t v = 0U; v < 64U; ++v) logits[v] = -1.0f;
        logits[11] = 2.0f;
        logits[27] = 1.8f;
        logits[42] = 1.6f;
        logits[5]  = NAN;
        uint32_t s = lfm_s2s_sample_logits(logits, 64U, 1.0f, 3U, 1.0f, 1.0f,
                                           NULL, 0U, cands, 64U, &rng);
        TDD_ASSERT(s == 11U || s == 27U || s == 42U);
        counts[s]++;
    }
    TDD_ASSERT(counts[11] > 400U && counts[27] > 300U && counts[42] > 200U);

    memset(counts, 0, sizeof(counts));
    for (uint32_t d = 0U; d < 2000U; ++d) {
        for (uint32_t v = 0U; v < 16U; ++v) logits[v] = -30.0f;
        logits[2]  = logf(0.55f);
        logits[9]  = logf(0.35f);
        logits[13] = logf(0.05f);
        logits[14] = logf(0.05f);
        uint32_t s = lfm_s2s_sample_logits(logits, 16U, 1.0f, 0U, 0.80f, 1.0f,
                                           NULL, 0U, cands, 64U, &rng);
        TDD_ASSERT(s == 2U || s == 9U);
        counts[s]++;
    }
    TDD_ASSERT(counts[2] > 1050U && counts[2] < 1380U);
    TDD_ASSERT(counts[9] >  620U && counts[9] <  950U);

    for (uint32_t d = 0U; d < 200U; ++d) {
        for (uint32_t v = 0U; v < 32U; ++v) logits[v] = 0.0f;
        logits[19] = 6.0f;
        uint32_t s = lfm_s2s_sample_logits(logits, 32U, 1.0f, 4U, 0.50f, 1.0f,
                                           NULL, 0U, cands, 64U, &rng);
        TDD_ASSERT_EQ_INT(s, 19);
    }

    lfm_arena_t d_arena, e_arena;
    lfm_arena_init_buf(&d_arena, g_s2s_depth_arena, sizeof(g_s2s_depth_arena));
    lfm_arena_init_buf(&e_arena, g_s2s_eng_arena,   sizeof(g_s2s_eng_arena));

    lfm_depth_ctx_t depth;
    init_depth_fixture(&depth, &d_arena);

    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 20U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    const uint32_t script[2] = { 12U, S2S_T_TEND };
    mock_bb_t bb_state = { .text_script = script, .text_script_len = 2U };
    lfm_backbone_adapter_t bb = {
        .vtbl = &g_mock_bb_vtbl, .ctx = &bb_state,
        .backbone_dim = S2S_T_BB, .text_vocab_size = S2S_T_TVOC
    };

    lfm_s2s_cfg_t cfg = {
        .tok_text_end = S2S_T_TEND, .tok_im_end = S2S_T_IMEND, .code_audio_end = S2S_T_EOS_A,
        .text_temperature = 0.8f, .text_top_k = 8U, .text_top_p = 0.9f,
        .repeat_penalty = 1.25f, .repeat_last_n = 16U
    };
    lfm_s2s_engine_t eng;
    TDD_ASSERT_EQ_INT(lfm_s2s_engine_init(&eng, &e_arena, &rt_pipe, &depth, &bb, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(eng.sample_cand_cap, 8);
    TDD_ASSERT_EQ_INT(eng.rep_ring_cap,    16);

    const uint32_t prompt[2] = { 4U, 8U };
    TDD_ASSERT_EQ_INT(lfm_s2s_turn_begin(&eng, LFM_MODE_ASR, prompt, 2U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(eng.rep_ring_len, 2);

    lfm_s2s_step_result_t r;
    TDD_ASSERT_EQ_INT(lfm_s2s_step(&eng, &r), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(eng.rep_ring_len, 3);

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    lfm_rt_pipeline_destroy(&rt_pipe);
    TDD_ASSERT_EQ_INT(hits, 0);
}

int main(void) {
    TDD_RUN(test_s2s_asr_mode_audio_ingest_and_greedy_text);
    TDD_RUN(test_s2s_tts_mode_maskgit_sum_embd_and_eos_isolation);
    TDD_RUN(test_s2s_interleaved_6_text_12_audio_and_early_eos_paths);
    TDD_RUN(test_s2s_ring_codes_backpressure_lossless_retry_and_barge_in);
    TDD_RUN(test_s2s_live_concurrent_tsan_workers_and_zero_malloc);
    TDD_RUN(test_s2s_topk_topp_repetition_penalty_zero_malloc);
    return tdd_summary("S2S Backbone Adapter & Coordinator Engine");
}
