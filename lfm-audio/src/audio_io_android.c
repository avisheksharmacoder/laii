#include "lfm_audio_io.h"
#include "lfm_rt_pipeline.h"

#include <string.h>

#if defined(__ANDROID__)

#include <aaudio/AAudio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>

#define LFM_AAUDIO_CHUNK_FRAMES 256U

typedef struct {
    lfm_audio_io_t     *owner;
    lfm_rt_pipeline_t  *rt_pipe;
    AAudioStream       *cap_stream;
    AAudioStream       *play_stream;
    aaudio_format_t     cap_format;
    aaudio_format_t     play_format;
    lfm_underrun_ramp_t underrun_ramp;
} aaudio_io_priv_t;

static aaudio_data_callback_result_t aaudio_cap_data_cb(AAudioStream *stream,
                                                        void         *userData,
                                                        void         *audioData,
                                                        int32_t       numFrames) {
    (void)stream;
    aaudio_io_priv_t *p = (aaudio_io_priv_t *)userData;
    if (!p || !p->rt_pipe || !audioData || numFrames <= 0) {
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }

    const uint32_t n_frames = (uint32_t)numFrames;
    if (atomic_load_explicit(&p->owner->capture_muted, memory_order_acquire)) {
        atomic_fetch_add_explicit(&p->owner->mic_frames_total, (uint64_t)n_frames, memory_order_relaxed);
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }
    if (p->cap_format == AAUDIO_FORMAT_PCM_FLOAT) {
        uint32_t pushed = lfm_rt_on_mic_capture(p->rt_pipe, (const float *)audioData, n_frames);
        if (pushed < n_frames) {
            atomic_fetch_add_explicit(&p->owner->mic_overruns, 1ULL, memory_order_relaxed);
        }
    } else {
        const int16_t *in_i16 = (const int16_t *)audioData;
        float          tmp[LFM_AAUDIO_CHUNK_FRAMES];
        uint32_t       off = 0U;
        while (off < n_frames) {
            uint32_t chunk = n_frames - off;
            if (chunk > LFM_AAUDIO_CHUNK_FRAMES) chunk = LFM_AAUDIO_CHUNK_FRAMES;
            for (uint32_t i = 0U; i < chunk; ++i) {
                tmp[i] = (float)in_i16[off + i] * (1.0f / 32768.0f);
            }
            if (lfm_rt_on_mic_capture(p->rt_pipe, tmp, chunk) < chunk) {
                atomic_fetch_add_explicit(&p->owner->mic_overruns, 1ULL, memory_order_relaxed);
            }
            off += chunk;
        }
    }

    atomic_fetch_add_explicit(&p->owner->mic_frames_total, (uint64_t)n_frames, memory_order_relaxed);
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

static aaudio_data_callback_result_t aaudio_play_data_cb(AAudioStream *stream,
                                                         void         *userData,
                                                         void         *audioData,
                                                         int32_t       numFrames) {
    (void)stream;
    aaudio_io_priv_t *p = (aaudio_io_priv_t *)userData;
    if (!p || !p->rt_pipe || !audioData || numFrames <= 0) {
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }

    const uint32_t n_frames     = (uint32_t)numFrames;
    bool           had_underrun = false;
    uint32_t       gate         = atomic_load_explicit(&p->owner->play_gate, memory_order_acquire);
    if (gate == 1U) {
        uint32_t exp = 1U;
        (void)atomic_compare_exchange_strong_explicit(
            &p->owner->play_gate, &exp, 2U, memory_order_acq_rel, memory_order_acquire);
        gate = 2U;
    }

    if (p->play_format == AAUDIO_FORMAT_PCM_FLOAT) {
        float   *out = (float *)audioData;
        uint32_t got = (gate == 0U) ? lfm_rt_on_speaker_play(p->rt_pipe, out, n_frames) : 0U;
        if (gate == 0U && got < n_frames) {
            had_underrun = true;
        }
        lfm_underrun_ramp_process(&p->underrun_ramp, out, n_frames, got);
    } else {
        int16_t *out_i16 = (int16_t *)audioData;
        float    tmp_f32[LFM_AAUDIO_CHUNK_FRAMES];
        uint32_t off = 0U;

        while (off < n_frames) {
            uint32_t chunk = n_frames - off;
            if (chunk > LFM_AAUDIO_CHUNK_FRAMES) chunk = LFM_AAUDIO_CHUNK_FRAMES;

            uint32_t got = (gate == 0U) ? lfm_rt_on_speaker_play(p->rt_pipe, tmp_f32, chunk) : 0U;
            if (gate == 0U && got < chunk) {
                had_underrun = true;
            }
            lfm_underrun_ramp_process(&p->underrun_ramp, tmp_f32, chunk, got);

            for (uint32_t i = 0U; i < chunk; ++i) {
                float v = tmp_f32[i];
                if (!isfinite(v)) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                else if (v < -1.0f) v = -1.0f;
                long q = lrintf(v * 32767.0f);
                if (q > 32767L) q = 32767L;
                else if (q < -32767L) q = -32767L;
                out_i16[off + i] = (int16_t)q;
            }
            off += chunk;
        }
    }

    if (had_underrun) {
        atomic_fetch_add_explicit(&p->owner->spk_underruns, 1ULL, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&p->owner->spk_frames_total, (uint64_t)n_frames, memory_order_relaxed);
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

static lfm_status_t aaudio_open_one(aaudio_direction_t          dir,
                                    uint32_t                    sr,
                                    uint32_t                    period_frames,
                                    bool                        exclusive,
                                    AAudioStream_dataCallback   cb,
                                    aaudio_io_priv_t           *priv,
                                    AAudioStream              **out_stream) {
    AAudioStreamBuilder *b = NULL;
    if (AAudio_createStreamBuilder(&b) != AAUDIO_OK || !b) {
        return LFM_AUDIO_ERR_IO;
    }

    AAudioStreamBuilder_setDirection(b, dir);
    AAudioStreamBuilder_setSampleRate(b, (int32_t)sr);
    AAudioStreamBuilder_setChannelCount(b, 1);
    AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_FLOAT);
    AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setSharingMode(
        b, exclusive ? AAUDIO_SHARING_MODE_EXCLUSIVE : AAUDIO_SHARING_MODE_SHARED);
    if (period_frames > 0U) {
        AAudioStreamBuilder_setFramesPerDataCallback(b, (int32_t)period_frames);
    }
    AAudioStreamBuilder_setDataCallback(b, cb, priv);

    aaudio_result_t rc = AAudioStreamBuilder_openStream(b, out_stream);
    AAudioStreamBuilder_delete(b);
    return (rc == AAUDIO_OK && *out_stream) ? LFM_AUDIO_OK : LFM_AUDIO_ERR_IO;
}

lfm_status_t lfm_audio_io_open(lfm_audio_io_t *io, lfm_rt_pipeline_t *rt_pipe,
                               const lfm_audio_io_cfg_t *cfg) {
    if (!io || !rt_pipe || !cfg || (!cfg->enable_capture && !cfg->enable_playback)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    memset(io, 0, sizeof(*io));
    io->cfg     = *cfg;
    io->rt_pipe = rt_pipe;
    atomic_init(&io->running,          false);
    atomic_init(&io->capture_muted,    false);
    atomic_init(&io->play_gate,        0U);
    atomic_init(&io->mic_frames_total, 0ULL);
    atomic_init(&io->mic_overruns,     0ULL);
    atomic_init(&io->spk_frames_total, 0ULL);
    atomic_init(&io->spk_underruns,    0ULL);
    atomic_init(&io->last_hw_error,    0);

    aaudio_io_priv_t *p = (aaudio_io_priv_t *)calloc(1U, sizeof(aaudio_io_priv_t));
    if (!p) return LFM_AUDIO_ERR_NOMEM;
    p->owner   = io;
    p->rt_pipe = rt_pipe;

    lfm_status_t st = LFM_AUDIO_OK;
    if (cfg->enable_capture) {
        st = aaudio_open_one(AAUDIO_DIRECTION_INPUT, LFM3_SAMPLE_RATE_IN, cfg->period_frames_in,
                             cfg->exclusive_mode, aaudio_cap_data_cb, p, &p->cap_stream);
        if (st != LFM_AUDIO_OK) goto fail;
        p->cap_format    = AAudioStream_getFormat(p->cap_stream);
        io->hw_period_in = (uint32_t)AAudioStream_getFramesPerBurst(p->cap_stream);
    }

    if (cfg->enable_playback) {
        st = aaudio_open_one(AAUDIO_DIRECTION_OUTPUT, LFM3_SAMPLE_RATE_OUT, cfg->period_frames_out,
                             cfg->exclusive_mode, aaudio_play_data_cb, p, &p->play_stream);
        if (st != LFM_AUDIO_OK) goto fail;
        p->play_format    = AAudioStream_getFormat(p->play_stream);
        io->hw_period_out = (uint32_t)AAudioStream_getFramesPerBurst(p->play_stream);
        int32_t  play_sr  = AAudioStream_getSampleRate(p->play_stream);
        uint32_t eff_sr   = (play_sr > 0) ? (uint32_t)play_sr : LFM3_SAMPLE_RATE_OUT;
        (void)lfm_underrun_ramp_init(&p->underrun_ramp, eff_sr, LFM_AUDIO_UNDERRUN_RAMP_MS);
    }

    io->priv = p;
    return LFM_AUDIO_OK;

fail:
    if (p->cap_stream)  AAudioStream_close(p->cap_stream);
    if (p->play_stream) AAudioStream_close(p->play_stream);
    free(p);
    memset(io, 0, sizeof(*io));
    return st;
}

lfm_status_t lfm_audio_io_start(lfm_audio_io_t *io) {
    if (!io || !io->priv) return LFM_AUDIO_ERR_INVAL;
    aaudio_io_priv_t *p = (aaudio_io_priv_t *)io->priv;

    atomic_store_explicit(&io->play_gate, 0U, memory_order_release);
    atomic_store_explicit(&io->running,   true, memory_order_release);
    if (p->cap_stream && AAudioStream_requestStart(p->cap_stream) != AAUDIO_OK) {
        lfm_audio_io_stop(io);
        return LFM_AUDIO_ERR_IO;
    }
    if (p->play_stream) {
        lfm_underrun_ramp_reset(&p->underrun_ramp);
        if (AAudioStream_requestStart(p->play_stream) != AAUDIO_OK) {
            lfm_audio_io_stop(io);
            return LFM_AUDIO_ERR_IO;
        }
    }
    return LFM_AUDIO_OK;
}

void lfm_audio_io_stop(lfm_audio_io_t *io) {
    if (!io || !io->priv) return;
    aaudio_io_priv_t *p = (aaudio_io_priv_t *)io->priv;
    atomic_store_explicit(&io->running, false, memory_order_release);
    if (p->cap_stream)  (void)AAudioStream_requestStop(p->cap_stream);
    if (p->play_stream) (void)AAudioStream_requestStop(p->play_stream);
}

void lfm_audio_io_close(lfm_audio_io_t *io) {
    if (!io || !io->priv) return;
    lfm_audio_io_stop(io);
    aaudio_io_priv_t *p = (aaudio_io_priv_t *)io->priv;
    if (p->cap_stream)  (void)AAudioStream_close(p->cap_stream);
    if (p->play_stream) (void)AAudioStream_close(p->play_stream);
    free(p);
    memset(io, 0, sizeof(*io));
}

void lfm_audio_io_set_playback_paused(lfm_audio_io_t *io, bool paused) {
    if (!io) return;
    if (!paused) {
        atomic_store_explicit(&io->play_gate, 0U, memory_order_release);
        return;
    }
    if (!atomic_load_explicit(&io->running, memory_order_acquire) || !io->cfg.enable_playback) {
        return;
    }
    if (atomic_load_explicit(&io->play_gate, memory_order_acquire) == 2U) {
        return;
    }
    atomic_store_explicit(&io->play_gate, 1U, memory_order_release);
    for (uint32_t i = 0U; i < 300U; ++i) {
        if (!atomic_load_explicit(&io->running, memory_order_acquire)) break;
        if (atomic_load_explicit(&io->play_gate, memory_order_acquire) == 2U) break;
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        (void)nanosleep(&ts, NULL);
    }
}

#else

lfm_status_t lfm_audio_io_open(lfm_audio_io_t *io, lfm_rt_pipeline_t *rt_pipe,
                               const lfm_audio_io_cfg_t *cfg) {
    if (!io || !rt_pipe || !cfg || (!cfg->enable_capture && !cfg->enable_playback)) {
        return LFM_AUDIO_ERR_INVAL;
    }
    memset(io, 0, sizeof(*io));
    return LFM_AUDIO_ERR_NOT_IMPL;
}

lfm_status_t lfm_audio_io_start(lfm_audio_io_t *io) {
    if (!io || !io->priv) return LFM_AUDIO_ERR_INVAL;
    return LFM_AUDIO_ERR_NOT_IMPL;
}

void lfm_audio_io_stop(lfm_audio_io_t *io) {
    (void)io;
}

void lfm_audio_io_set_playback_paused(lfm_audio_io_t *io, bool paused) {
    (void)io;
    (void)paused;
}

void lfm_audio_io_close(lfm_audio_io_t *io) {
    if (io) memset(io, 0, sizeof(*io));
}

#endif
