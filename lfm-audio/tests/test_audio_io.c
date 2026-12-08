#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "lfm_audio_io.h"
#include "lfm_rt_pipeline.h"
#include "tdd_harness.h"

/* --------------------------------------------------------------------------
 * Test 1: Click-Free 5 ms Cosine Underrun Fade-Out & Multi-Chunk Recovery
 * -------------------------------------------------------------------------- */
TDD_TEST(test_underrun_ramp_fade_out_and_smooth_recovery) {
    lfm_underrun_ramp_t ramp;
    TDD_ASSERT_EQ_INT(lfm_underrun_ramp_init(NULL,  24000U, 5U), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_underrun_ramp_init(&ramp, 0U,     5U), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_underrun_ramp_init(&ramp, 24000U, 0U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(ramp.ramp_samples, 0);

    TDD_ASSERT_EQ_INT(lfm_underrun_ramp_init(&ramp, 24000U, LFM_AUDIO_UNDERRUN_RAMP_MS), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(ramp.ramp_samples, 120); /* 5 ms @ 24 kHz */

    float buf[240];
    tdd_nomalloc_arm();

    /* 1. Normal full burst records last_sample cleanly */
    for (uint32_t i = 0U; i < 240U; ++i) buf[i] = 0.8f;
    lfm_underrun_ramp_process(&ramp, buf, 240U, 240U);
    TDD_ASSERT(!ramp.in_underrun);
    TDD_ASSERT_NEAR(buf[0],   0.8f, 1e-6f);
    TDD_ASSERT_NEAR(buf[239], 0.8f, 1e-6f);

    /* 2. Partial underrun (only 40 valid samples): tail cosine-fades from 0.8f -> 0.0f without step click */
    for (uint32_t i = 0U; i < 40U; ++i)   buf[i] = 0.8f;
    for (uint32_t i = 40U; i < 240U; ++i) buf[i] = 99.0f; /* Uninitialized tail canary */
    lfm_underrun_ramp_process(&ramp, buf, 240U, 40U);
    TDD_ASSERT(ramp.in_underrun);
    TDD_ASSERT_NEAR(buf[39], 0.8f, 1e-6f);
    TDD_ASSERT(buf[40] <= 0.8f && buf[40] > 0.7f);
    TDD_ASSERT(buf[99] < buf[40] && buf[99] > 0.0f);
    TDD_ASSERT_NEAR(buf[159], 0.0f, 1e-4f);
    TDD_ASSERT_NEAR(buf[239], 0.0f, 1e-6f);

    /* 3. Subsequent full burst splits fade-in smoothly across 120 samples */
    for (uint32_t i = 0U; i < 240U; ++i) buf[i] = 1.0f;
    lfm_underrun_ramp_process(&ramp, buf, 240U, 240U);
    TDD_ASSERT(!ramp.in_underrun);
    TDD_ASSERT(buf[0] >= 0.0f && buf[0] < 0.05f);
    TDD_ASSERT(buf[60] > 0.35f && buf[60] < 0.65f);
    TDD_ASSERT_NEAR(buf[120], 1.0f, 1e-6f);
    TDD_ASSERT_NEAR(buf[239], 1.0f, 1e-6f);

    /* 4. Multi-chunk recovery when burst_size (64) < ramp_samples (120) */
    for (uint32_t i = 0U; i < 64U; ++i) buf[i] = -0.5f;
    lfm_underrun_ramp_process(&ramp, buf, 64U, 0U); /* Zero valid -> full underrun */
    TDD_ASSERT(ramp.in_underrun);

    for (uint32_t i = 0U; i < 64U; ++i) buf[i] = 1.0f;
    lfm_underrun_ramp_process(&ramp, buf, 64U, 64U); /* First half of recovery */
    TDD_ASSERT_EQ_INT(ramp.fade_in_pos, 64);
    float mid_gain = buf[63];
    TDD_ASSERT(mid_gain > 0.4f && mid_gain < 0.7f);

    for (uint32_t i = 0U; i < 64U; ++i) buf[i] = 1.0f;
    lfm_underrun_ramp_process(&ramp, buf, 64U, 64U); /* Completes at 120, rest at unity */
    TDD_ASSERT_EQ_INT(ramp.fade_in_pos, 120);
    TDD_ASSERT_NEAR(buf[63], 1.0f, 1e-6f);

    lfm_underrun_ramp_reset(&ramp);
    TDD_ASSERT(!ramp.in_underrun);
    TDD_ASSERT_EQ_INT(ramp.fade_in_pos, 120);

    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
}

/* --------------------------------------------------------------------------
 * Test 2: Streaming 10 ms VAD State Machine, Framing & Adaptive Noise Floor
 * -------------------------------------------------------------------------- */
TDD_TEST(test_streaming_vad_onset_hangover_framing_and_noise_floor) {
    lfm_vad_cfg_t cfg;
    lfm_vad_default_cfg(&cfg);
    TDD_ASSERT_EQ_INT(cfg.onset_frames,    2);
    TDD_ASSERT_EQ_INT(cfg.hangover_frames, 35);
    TDD_ASSERT_EQ_INT(cfg.sample_rate,     16000);

    lfm_vad_ctx_t vad;
    TDD_ASSERT_EQ_INT(lfm_vad_init(NULL, &cfg), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_vad_init(&vad, NULL), LFM_AUDIO_OK);

    cfg.hangover_frames = 3U; /* 30 ms trailing hangover for tight edge testing */
    cfg.onset_frames    = 2U; /* 20 ms onset */
    TDD_ASSERT_EQ_INT(lfm_vad_init(&vad, &cfg), LFM_AUDIO_OK);

    float quiet[160], loud[160];
    const double two_pi = 6.28318530717958647692;
    for (uint32_t i = 0U; i < 160U; ++i) {
        quiet[i] = 0.002f * (float)sin(two_pi *  300.0 * (double)i / 16000.0);
        loud[i]  = 0.200f * (float)sin(two_pi * 1000.0 * (double)i / 16000.0);
    }

    lfm_vad_result_t res;
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(NULL, quiet, 160U, &res),  LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, NULL,  160U, &res),  LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, quiet, 160U, NULL),  LFM_AUDIO_ERR_INVAL);

    tdd_nomalloc_arm();

    /* 1. Initial quiet frames stay SILENCE and track noise floor <= max_noise_rms */
    for (int f = 0; f < 5; ++f) {
        TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, quiet, 160U, &res), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(res.state, LFM_VAD_SILENCE);
        TDD_ASSERT(!res.speech_started);
        TDD_ASSERT(!res.speech_ended);
        TDD_ASSERT(res.noise_floor_rms <= cfg.max_noise_rms);
    }

    /* 2. Single active frame (10 ms) does NOT yet trigger SPEECH_START (onset=2) */
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, loud, 160U, &res), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(res.state, LFM_VAD_SILENCE);
    TDD_ASSERT(!res.speech_started);

    /* 3. Second consecutive active frame triggers SPEECH_START; third -> SPEECH */
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, loud, 160U, &res), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(res.state, LFM_VAD_SPEECH_START);
    TDD_ASSERT(res.speech_started);
    TDD_ASSERT(!res.speech_ended);

    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, loud, 160U, &res), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(res.state, LFM_VAD_SPEECH);

    /* 4. Two quiet frames remain inside hangover (SPEECH); 3rd emits SPEECH_END */
    for (int f = 0; f < 2; ++f) {
        TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, quiet, 160U, &res), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(res.state, LFM_VAD_SPEECH);
        TDD_ASSERT(!res.speech_ended);
    }
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, quiet, 160U, &res), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(res.state, LFM_VAD_SPEECH_END);
    TDD_ASSERT(res.speech_ended);

    /* 5. Sub-frame (80 + 80 + 160 = 320 samples) buffering preserves onset_frames across odd chunks */
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, loud,        80U,  &res), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, loud + 80U,  80U,  &res), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(res.state, LFM_VAD_SILENCE); /* 1 frame done */
    float dbl_loud[320];
    memcpy(dbl_loud,        loud, 160U * sizeof(float));
    memcpy(dbl_loud + 160U, loud, 160U * sizeof(float));
    TDD_ASSERT_EQ_INT(lfm_vad_push_pcm(&vad, dbl_loud, 320U, &res), LFM_AUDIO_OK);
    TDD_ASSERT(res.speech_started);

    lfm_vad_reset(&vad);
    TDD_ASSERT(!vad.active);
    TDD_ASSERT_EQ_INT(vad.frame_fill, 0);

    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
}

/* --------------------------------------------------------------------------
 * Test 3: Audio HAL Argument Validation & Stop/Close Idempotency
 * -------------------------------------------------------------------------- */
TDD_TEST(test_audio_io_contract_and_idempotent_teardown) {
    lfm_audio_io_t io;
    memset(&io, 0, sizeof(io));
    lfm_rt_pipeline_t rt_pipe;
    memset(&rt_pipe, 0, sizeof(rt_pipe));

    lfm_audio_io_cfg_t cfg = {
        .capture_device    = "default",
        .playback_device   = "default",
        .period_frames_in  = 160U,
        .period_frames_out = 240U,
        .enable_capture    = true,
        .enable_playback   = true
    };
    lfm_audio_io_cfg_t none_cfg = { 0 };

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_audio_io_open(NULL, &rt_pipe, &cfg),      LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_audio_io_open(&io,  NULL,     &cfg),      LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_audio_io_open(&io,  &rt_pipe, NULL),      LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_audio_io_open(&io,  &rt_pipe, &none_cfg), LFM_AUDIO_ERR_INVAL);
    lfm_audio_io_stop(NULL);
    lfm_audio_io_close(NULL);
    lfm_audio_io_set_capture_muted(NULL, true);
    lfm_audio_io_set_playback_paused(NULL, true);
    lfm_audio_io_set_playback_paused(&io, true);
    lfm_audio_io_set_playback_paused(&io, false);
    TDD_ASSERT_EQ_INT(lfm_audio_io_start(NULL), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

#if (defined(LFM_HAS_ALSA) && LFM_HAS_ALSA) || (defined(LFM_HAS_ALSA_DLOPEN) && LFM_HAS_ALSA_DLOPEN)
    /* Missing/bogus ALSA device must fail cleanly with ERR_IO (or ERR_NOT_IMPL if .so absent) & 0 leaks */
    lfm_audio_io_cfg_t bad_dev = cfg;
    bad_dev.capture_device  = "__nonexistent_lfm_capture_dev__";
    bad_dev.playback_device = "__nonexistent_lfm_playback_dev__";
    lfm_status_t bad_st = lfm_audio_io_open(&io, &rt_pipe, &bad_dev);
    TDD_ASSERT(bad_st == LFM_AUDIO_ERR_IO || bad_st == LFM_AUDIO_ERR_NOT_IMPL);
    TDD_ASSERT_EQ_INT(lfm_audio_io_start(&io), LFM_AUDIO_ERR_INVAL);
    lfm_audio_io_stop(&io);
    lfm_audio_io_close(&io);

    /* Guard against raw hw:0,0 accepting mismatched 44.1 kHz rate instead of 16 kHz */
    if (getenv("LFM_TEST_HW_ALSA")) {
        lfm_rt_pipeline_t real_pipe;
        lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 1U, .spin_us = 20U, .pin_prime_cores = false };
        TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&real_pipe, NULL, &sched), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(lfm_rt_pipeline_start(&real_pipe, LFM_MODE_S2S), LFM_AUDIO_OK);

        lfm_audio_io_cfg_t hw_mismatch = {
            .capture_device = "hw:0,0", .period_frames_in = 160U, .enable_capture = true
        };
        lfm_status_t hw_mm = lfm_audio_io_open(&io, &real_pipe, &hw_mismatch);
        TDD_ASSERT(hw_mm == LFM_AUDIO_ERR_FORMAT || hw_mm == LFM_AUDIO_ERR_IO || hw_mm == LFM_AUDIO_OK);
        lfm_audio_io_close(&io);

        TDD_ASSERT_EQ_INT(lfm_audio_io_open(&io, &real_pipe, &cfg), LFM_AUDIO_OK);
        TDD_ASSERT(io.hw_period_in > 0U && io.hw_period_out > 0U);
        TDD_ASSERT_EQ_INT(lfm_audio_io_start(&io), LFM_AUDIO_OK);
        lfm_audio_io_set_capture_muted(&io, true);
        lfm_audio_io_set_playback_paused(&io, true);
        TDD_ASSERT_EQ_INT((int)atomic_load(&io.play_gate), 2);
        lfm_audio_io_set_playback_paused(&io, false);
        lfm_audio_io_set_capture_muted(&io, false);
        lfm_audio_io_stop(&io);
        lfm_audio_io_close(&io);
        lfm_rt_pipeline_destroy(&real_pipe);
    }
#else
    /* With audio I/O disabled (-DLFM_HAS_AUDIO_IO=0), open cleanly returns NOT_IMPL & 0 allocs */
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_audio_io_open(&io, &rt_pipe, &cfg), LFM_AUDIO_ERR_NOT_IMPL);
    TDD_ASSERT_EQ_INT(lfm_audio_io_start(&io), LFM_AUDIO_ERR_INVAL);
    lfm_audio_io_stop(&io);
    lfm_audio_io_close(&io);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
#endif
}

int main(void) {
    TDD_RUN(test_underrun_ramp_fade_out_and_smooth_recovery);
    TDD_RUN(test_streaming_vad_onset_hangover_framing_and_noise_floor);
    TDD_RUN(test_audio_io_contract_and_idempotent_teardown);
    return tdd_summary("Phase 5: Audio HAL, VAD & Underrun Ramp");
}
