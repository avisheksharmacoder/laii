#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "lfm_audio_io.h"
#include "lfm_rt_pipeline.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#if !defined(LFM_HAS_ALSA)
#if defined(__linux__) && !defined(__ANDROID__)
#define LFM_HAS_ALSA 1
#else
#define LFM_HAS_ALSA 0
#endif
#endif

#if !defined(LFM_HAS_ALSA_DLOPEN)
#if !LFM_HAS_ALSA && defined(__linux__) && !defined(__ANDROID__)
#define LFM_HAS_ALSA_DLOPEN 1
#else
#define LFM_HAS_ALSA_DLOPEN 0
#endif
#endif

#if !defined(LFM_HAS_AUDIO_IO)
#define LFM_HAS_AUDIO_IO (LFM_HAS_ALSA || LFM_HAS_ALSA_DLOPEN)
#endif

#if LFM_HAS_AUDIO_IO && (LFM_HAS_ALSA || LFM_HAS_ALSA_DLOPEN) && defined(__linux__) && !defined(__ANDROID__)

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <time.h>

#if LFM_HAS_ALSA
#include <alsa/asoundlib.h>
#endif

#define LFM_ALSA_MAX_CHANNELS   2U
#define LFM_ALSA_CHUNK_FRAMES   256U
#define LFM_ALSA_HW_PARAMS_MAX  4096U

#define LFM_ALSA_STREAM_PLAYBACK    0
#define LFM_ALSA_STREAM_CAPTURE     1
#define LFM_ALSA_ACCESS_MMAP_INTERL 0

typedef struct {
    void        *addr;
    unsigned int first;
    unsigned int step;
} alsa_area_t;

#if LFM_HAS_ALSA
_Static_assert(sizeof(snd_pcm_uframes_t) == sizeof(unsigned long),
               "snd_pcm_uframes_t must match unsigned long");
_Static_assert(sizeof(snd_pcm_sframes_t) == sizeof(long),
               "snd_pcm_sframes_t must match long");
_Static_assert(sizeof(snd_pcm_channel_area_t) == sizeof(alsa_area_t),
               "alsa_area_t size must match snd_pcm_channel_area_t");
_Static_assert(offsetof(snd_pcm_channel_area_t, step) == offsetof(alsa_area_t, step),
               "alsa_area_t layout must match snd_pcm_channel_area_t");
_Static_assert((int)SND_PCM_STREAM_PLAYBACK == LFM_ALSA_STREAM_PLAYBACK, "ALSA playback enum");
_Static_assert((int)SND_PCM_STREAM_CAPTURE == LFM_ALSA_STREAM_CAPTURE, "ALSA capture enum");
_Static_assert((int)SND_PCM_ACCESS_MMAP_INTERLEAVED == LFM_ALSA_ACCESS_MMAP_INTERL, "ALSA mmap enum");
#endif

typedef struct {
    void *dl_handle;
    int   fmt_float;
    int   fmt_s16;

    int    (*pcm_open)(void **pcm, const char *name, int stream, int mode);
    int    (*pcm_close)(void *pcm);
    int    (*pcm_prepare)(void *pcm);
    int    (*pcm_start)(void *pcm);
    int    (*pcm_drop)(void *pcm);
    int    (*pcm_state)(void *pcm);
    int    (*pcm_recover)(void *pcm, int err, int silent);
    long   (*pcm_avail_update)(void *pcm);
    int    (*pcm_wait)(void *pcm, int timeout);
    int    (*pcm_mmap_begin)(void *pcm, const alsa_area_t **areas,
                             unsigned long *offset, unsigned long *frames);
    long   (*pcm_mmap_commit)(void *pcm, unsigned long offset, unsigned long frames);
    size_t (*hw_params_sizeof)(void);
    int    (*hw_params_any)(void *pcm, void *params);
    int    (*hw_params_set_access)(void *pcm, void *params, int access);
    int    (*hw_params_set_format)(void *pcm, void *params, int val);
    int    (*pcm_format_value)(const char *name);
    int    (*hw_params_set_channels_near)(void *pcm, void *params, unsigned int *val);
    int    (*hw_params_set_rate_near)(void *pcm, void *params, unsigned int *val, int *dir);
    int    (*hw_params_set_period_size_near)(void *pcm, void *params,
                                            unsigned long *val, int *dir);
    int    (*hw_params_set_buffer_size_near)(void *pcm, void *params, unsigned long *val);
    int    (*hw_params)(void *pcm, void *params);
} alsa_api_t;

#if LFM_HAS_ALSA

static int wrap_pcm_open(void **pcm, const char *name, int stream, int mode) {
    return snd_pcm_open((snd_pcm_t **)pcm, name, (snd_pcm_stream_t)stream, mode);
}
static int wrap_pcm_close(void *pcm) { return snd_pcm_close((snd_pcm_t *)pcm); }
static int wrap_pcm_prepare(void *pcm) { return snd_pcm_prepare((snd_pcm_t *)pcm); }
static int wrap_pcm_start(void *pcm) { return snd_pcm_start((snd_pcm_t *)pcm); }
static int wrap_pcm_drop(void *pcm) { return snd_pcm_drop((snd_pcm_t *)pcm); }
static int wrap_pcm_state(void *pcm) { return (int)snd_pcm_state((snd_pcm_t *)pcm); }
static int wrap_pcm_recover(void *pcm, int err, int silent) {
    return snd_pcm_recover((snd_pcm_t *)pcm, err, silent);
}
static long wrap_pcm_avail_update(void *pcm) {
    return (long)snd_pcm_avail_update((snd_pcm_t *)pcm);
}
static int wrap_pcm_wait(void *pcm, int timeout) { return snd_pcm_wait((snd_pcm_t *)pcm, timeout); }
static int wrap_pcm_mmap_begin(void *pcm, const alsa_area_t **areas,
                               unsigned long *offset, unsigned long *frames) {
    const snd_pcm_channel_area_t *a = NULL;
    int rc = snd_pcm_mmap_begin((snd_pcm_t *)pcm, &a,
                                (snd_pcm_uframes_t *)offset, (snd_pcm_uframes_t *)frames);
    *areas = (const alsa_area_t *)a;
    return rc;
}
static long wrap_pcm_mmap_commit(void *pcm, unsigned long offset, unsigned long frames) {
    return (long)snd_pcm_mmap_commit((snd_pcm_t *)pcm,
                                     (snd_pcm_uframes_t)offset, (snd_pcm_uframes_t)frames);
}
static int wrap_hw_params_any(void *pcm, void *params) {
    return snd_pcm_hw_params_any((snd_pcm_t *)pcm, (snd_pcm_hw_params_t *)params);
}
static int wrap_hw_params_set_access(void *pcm, void *params, int access) {
    return snd_pcm_hw_params_set_access((snd_pcm_t *)pcm, (snd_pcm_hw_params_t *)params,
                                        (snd_pcm_access_t)access);
}
static int wrap_hw_params_set_format(void *pcm, void *params, int val) {
    return snd_pcm_hw_params_set_format((snd_pcm_t *)pcm, (snd_pcm_hw_params_t *)params,
                                        (snd_pcm_format_t)val);
}
static int wrap_hw_params_set_channels_near(void *pcm, void *params, unsigned int *val) {
    return snd_pcm_hw_params_set_channels_near((snd_pcm_t *)pcm, (snd_pcm_hw_params_t *)params, val);
}
static int wrap_hw_params_set_rate_near(void *pcm, void *params, unsigned int *val, int *dir) {
    return snd_pcm_hw_params_set_rate_near((snd_pcm_t *)pcm, (snd_pcm_hw_params_t *)params, val, dir);
}
static int wrap_hw_params_set_period_size_near(void *pcm, void *params,
                                               unsigned long *val, int *dir) {
    return snd_pcm_hw_params_set_period_size_near((snd_pcm_t *)pcm,
                                                  (snd_pcm_hw_params_t *)params,
                                                  (snd_pcm_uframes_t *)val, dir);
}
static int wrap_hw_params_set_buffer_size_near(void *pcm, void *params, unsigned long *val) {
    return snd_pcm_hw_params_set_buffer_size_near((snd_pcm_t *)pcm,
                                                  (snd_pcm_hw_params_t *)params,
                                                  (snd_pcm_uframes_t *)val);
}
static int wrap_hw_params(void *pcm, void *params) {
    return snd_pcm_hw_params((snd_pcm_t *)pcm, (snd_pcm_hw_params_t *)params);
}

static bool alsa_api_load(alsa_api_t *api) {
    memset(api, 0, sizeof(*api));
    api->fmt_float                      = (int)SND_PCM_FORMAT_FLOAT_LE;
    api->fmt_s16                        = (int)SND_PCM_FORMAT_S16_LE;
    api->pcm_open                       = wrap_pcm_open;
    api->pcm_close                      = wrap_pcm_close;
    api->pcm_prepare                    = wrap_pcm_prepare;
    api->pcm_start                      = wrap_pcm_start;
    api->pcm_drop                       = wrap_pcm_drop;
    api->pcm_state                      = wrap_pcm_state;
    api->pcm_recover                    = wrap_pcm_recover;
    api->pcm_avail_update               = wrap_pcm_avail_update;
    api->pcm_wait                       = wrap_pcm_wait;
    api->pcm_mmap_begin                 = wrap_pcm_mmap_begin;
    api->pcm_mmap_commit                = wrap_pcm_mmap_commit;
    api->hw_params_sizeof               = snd_pcm_hw_params_sizeof;
    api->hw_params_any                  = wrap_hw_params_any;
    api->hw_params_set_access           = wrap_hw_params_set_access;
    api->hw_params_set_format           = wrap_hw_params_set_format;
    api->hw_params_set_channels_near    = wrap_hw_params_set_channels_near;
    api->hw_params_set_rate_near        = wrap_hw_params_set_rate_near;
    api->hw_params_set_period_size_near = wrap_hw_params_set_period_size_near;
    api->hw_params_set_buffer_size_near = wrap_hw_params_set_buffer_size_near;
    api->hw_params                      = wrap_hw_params;
    return true;
}

#else /* LFM_HAS_ALSA_DLOPEN */

static bool alsa_sym(void *h, const char *sym, void *dst_fn_ptr) {
    void *p = dlsym(h, sym);
    if (!p) return false;
    memcpy(dst_fn_ptr, &p, sizeof(p));
    return true;
}

static bool alsa_api_load(alsa_api_t *api) {
    memset(api, 0, sizeof(*api));
    /* Keep loaded w/ RTLD_NODELETE when available so ALSA global config caches do not trip LSan on unload */
#ifdef RTLD_NODELETE
    const int flags = RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE;
#else
    const int flags = RTLD_LAZY | RTLD_LOCAL;
#endif
    void *h = dlopen("libasound.so.2", flags);
    if (!h) h = dlopen("libasound.so", flags);
    if (!h) return false;

    bool ok = true;
    ok = ok && alsa_sym(h, "snd_pcm_open",                       &api->pcm_open);
    ok = ok && alsa_sym(h, "snd_pcm_close",                      &api->pcm_close);
    ok = ok && alsa_sym(h, "snd_pcm_prepare",                    &api->pcm_prepare);
    ok = ok && alsa_sym(h, "snd_pcm_start",                      &api->pcm_start);
    ok = ok && alsa_sym(h, "snd_pcm_drop",                       &api->pcm_drop);
    ok = ok && alsa_sym(h, "snd_pcm_state",                      &api->pcm_state);
    ok = ok && alsa_sym(h, "snd_pcm_recover",                    &api->pcm_recover);
    ok = ok && alsa_sym(h, "snd_pcm_avail_update",               &api->pcm_avail_update);
    ok = ok && alsa_sym(h, "snd_pcm_wait",                       &api->pcm_wait);
    ok = ok && alsa_sym(h, "snd_pcm_mmap_begin",                 &api->pcm_mmap_begin);
    ok = ok && alsa_sym(h, "snd_pcm_mmap_commit",                &api->pcm_mmap_commit);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params_sizeof",           &api->hw_params_sizeof);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params_any",              &api->hw_params_any);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params_set_access",       &api->hw_params_set_access);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params_set_format",       &api->hw_params_set_format);
    ok = ok && alsa_sym(h, "snd_pcm_format_value",               &api->pcm_format_value);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params_set_channels_near",&api->hw_params_set_channels_near);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params_set_rate_near",    &api->hw_params_set_rate_near);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params_set_period_size_near",&api->hw_params_set_period_size_near);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params_set_buffer_size_near",&api->hw_params_set_buffer_size_near);
    ok = ok && alsa_sym(h, "snd_pcm_hw_params",                  &api->hw_params);
    if (!ok) {
        dlclose(h);
        return false;
    }

    api->dl_handle = h;
    api->fmt_float = api->pcm_format_value("FLOAT_LE");
    api->fmt_s16   = api->pcm_format_value("S16_LE");
    if (api->fmt_float < 0 && api->fmt_s16 < 0) {
        dlclose(h);
        memset(api, 0, sizeof(*api));
        return false;
    }
    return true;
}

#endif /* LFM_HAS_ALSA */

typedef struct {
    lfm_audio_io_t     *owner;
    alsa_api_t          api;
    void               *cap_pcm;
    void               *play_pcm;
    uint32_t            cap_channels;
    uint32_t            play_channels;
    int                 cap_fmt;
    int                 play_fmt;
    unsigned long       cap_period;
    unsigned long       play_period;
    lfm_underrun_ramp_t underrun_ramp;
    pthread_t           th_cap;
    pthread_t           th_play;
    bool                cap_spawned;
    bool                play_spawned;
} alsa_priv_t;

static bool alsa_rate_within_tolerance(uint32_t target_sr, uint32_t actual_sr) {
    if (target_sr == 0U || actual_sr == 0U) return false;
    uint32_t diff = (actual_sr > target_sr) ? (actual_sr - target_sr) : (target_sr - actual_sr);
    return (uint64_t)diff * 100ULL <= (uint64_t)target_sr;
}

static lfm_status_t alsa_configure_stream(const alsa_api_t *api,
                                          void             *pcm,
                                          uint32_t          target_sr,
                                          unsigned long     period_req,
                                          int              *out_fmt,
                                          uint32_t         *out_ch,
                                          unsigned long    *out_period) {
    size_t hw_sz = api->hw_params_sizeof();
    if (hw_sz == 0U || hw_sz > LFM_ALSA_HW_PARAMS_MAX) {
        return LFM_AUDIO_ERR_FORMAT;
    }

    LFM_ALIGN64 uint8_t hw_buf[LFM_ALSA_HW_PARAMS_MAX];
    memset(hw_buf, 0, hw_sz);
    void *hw = hw_buf;

    if (api->hw_params_any(pcm, hw) < 0) return LFM_AUDIO_ERR_IO;
    if (api->hw_params_set_access(pcm, hw, LFM_ALSA_ACCESS_MMAP_INTERL) < 0) {
        return LFM_AUDIO_ERR_IO;
    }

    int fmt = api->fmt_float;
    if (fmt < 0 || api->hw_params_set_format(pcm, hw, fmt) < 0) {
        fmt = api->fmt_s16;
        if (fmt < 0 || api->hw_params_set_format(pcm, hw, fmt) < 0) {
            return LFM_AUDIO_ERR_FORMAT;
        }
    }

    unsigned int ch = 1U;
    if (api->hw_params_set_channels_near(pcm, hw, &ch) < 0) return LFM_AUDIO_ERR_IO;
    if (ch == 0U || ch > LFM_ALSA_MAX_CHANNELS) return LFM_AUDIO_ERR_FORMAT;

    unsigned int sr = target_sr;
    if (api->hw_params_set_rate_near(pcm, hw, &sr, NULL) < 0) return LFM_AUDIO_ERR_IO;
    if (!alsa_rate_within_tolerance(target_sr, (uint32_t)sr)) {
        fprintf(stderr,
                "ERROR: ALSA stream negotiated %u Hz (expected %u Hz); use 'default' or 'plughw:0,0' for rate conversion.\n",
                sr, target_sr);
        return LFM_AUDIO_ERR_FORMAT;
    }

    unsigned long period = (period_req > 0UL) ? period_req : 240UL;
    if (api->hw_params_set_period_size_near(pcm, hw, &period, NULL) < 0) return LFM_AUDIO_ERR_IO;

    unsigned long buf_sz = period * 4UL;
    (void)api->hw_params_set_buffer_size_near(pcm, hw, &buf_sz);

    if (api->hw_params(pcm, hw) < 0) return LFM_AUDIO_ERR_IO;

    *out_fmt    = fmt;
    *out_ch     = (uint32_t)ch;
    *out_period = period;
    return LFM_AUDIO_OK;
}

static void *alsa_capture_thread(void *arg) {
    alsa_priv_t      *p   = (alsa_priv_t *)arg;
    const alsa_api_t *api = &p->api;
    lfm_audio_io_t   *io  = p->owner;
    float             mono[LFM_ALSA_CHUNK_FRAMES];

    while (atomic_load_explicit(&io->running, memory_order_acquire)) {
        long avail = api->pcm_avail_update(p->cap_pcm);
        if (avail < 0L) {
            if (api->pcm_recover(p->cap_pcm, (int)avail, 1) < 0) {
                atomic_store_explicit(&io->last_hw_error, (int32_t)avail, memory_order_relaxed);
                struct timespec ts = { .tv_sec = 0, .tv_nsec = 2000000L };
                (void)nanosleep(&ts, NULL);
            } else {
                atomic_fetch_add_explicit(&io->mic_overruns, 1ULL, memory_order_relaxed);
            }
            continue;
        }
        if ((unsigned long)avail < p->cap_period) {
            int wrc = api->pcm_wait(p->cap_pcm, 20);
            if (wrc < 0) (void)api->pcm_recover(p->cap_pcm, wrc, 1);
            continue;
        }

        const alsa_area_t *areas  = NULL;
        unsigned long      offset = 0UL;
        unsigned long      frames = LFM_ALSA_CHUNK_FRAMES;
        int rc = api->pcm_mmap_begin(p->cap_pcm, &areas, &offset, &frames);
        if (rc < 0) {
            (void)api->pcm_recover(p->cap_pcm, rc, 1);
            atomic_fetch_add_explicit(&io->mic_overruns, 1ULL, memory_order_relaxed);
            continue;
        }
        if (frames == 0UL) {
            (void)api->pcm_mmap_commit(p->cap_pcm, offset, 0UL);
            continue;
        }
        if (frames > LFM_ALSA_CHUNK_FRAMES) frames = LFM_ALSA_CHUNK_FRAMES;

        const uint8_t *base   = (const uint8_t *)areas[0].addr + (areas[0].first >> 3);
        const size_t   step_b = (size_t)areas[0].step >> 3;
        const uint8_t *src    = base + (size_t)offset * step_b;

        if (p->cap_fmt == api->fmt_float && p->cap_channels == 1U) {
            memcpy(mono, src, (size_t)frames * sizeof(float));
        } else if (p->cap_fmt == api->fmt_float) {
            for (unsigned long i = 0UL; i < frames; ++i) {
                const float *row = (const float *)(src + (size_t)i * step_b);
                mono[i] = (p->cap_channels == 2U) ? 0.5f * (row[0] + row[1]) : row[0];
            }
        } else {
            for (unsigned long i = 0UL; i < frames; ++i) {
                const int16_t *row = (const int16_t *)(src + (size_t)i * step_b);
                float v = (p->cap_channels == 2U)
                              ? 0.5f * ((float)row[0] + (float)row[1])
                              : (float)row[0];
                mono[i] = v * (1.0f / 32768.0f);
            }
        }

        long c_rc = api->pcm_mmap_commit(p->cap_pcm, offset, frames);
        if (c_rc < 0L) {
            (void)api->pcm_recover(p->cap_pcm, (int)c_rc, 1);
            atomic_fetch_add_explicit(&io->mic_overruns, 1ULL, memory_order_relaxed);
            continue;
        }

        if (!atomic_load_explicit(&io->capture_muted, memory_order_acquire)) {
            (void)lfm_rt_on_mic_capture(io->rt_pipe, mono, (uint32_t)frames);
        }
        atomic_fetch_add_explicit(&io->mic_frames_total, (uint64_t)frames, memory_order_relaxed);
    }
    return NULL;
}

static void *alsa_playback_thread(void *arg) {
    alsa_priv_t      *p   = (alsa_priv_t *)arg;
    const alsa_api_t *api = &p->api;
    lfm_audio_io_t   *io  = p->owner;
    float             mono[LFM_ALSA_CHUNK_FRAMES];

    while (atomic_load_explicit(&io->running, memory_order_acquire)) {
        uint32_t gate = atomic_load_explicit(&io->play_gate, memory_order_acquire);
        if (gate == 1U) {
            uint32_t exp = 1U;
            (void)atomic_compare_exchange_strong_explicit(
                &io->play_gate, &exp, 2U, memory_order_acq_rel, memory_order_acquire);
        }

        long avail = api->pcm_avail_update(p->play_pcm);
        if (avail < 0L) {
            if (api->pcm_recover(p->play_pcm, (int)avail, 1) < 0) {
                atomic_store_explicit(&io->last_hw_error, (int32_t)avail, memory_order_relaxed);
                struct timespec ts = { .tv_sec = 0, .tv_nsec = 2000000L };
                (void)nanosleep(&ts, NULL);
            } else {
                atomic_fetch_add_explicit(&io->spk_underruns, 1ULL, memory_order_relaxed);
            }
            continue;
        }
        if ((unsigned long)avail < p->play_period) {
            int wrc = api->pcm_wait(p->play_pcm, 20);
            if (wrc < 0) (void)api->pcm_recover(p->play_pcm, wrc, 1);
            continue;
        }

        const alsa_area_t *areas  = NULL;
        unsigned long      offset = 0UL;
        unsigned long      frames = LFM_ALSA_CHUNK_FRAMES;
        int rc = api->pcm_mmap_begin(p->play_pcm, &areas, &offset, &frames);
        if (rc < 0) {
            (void)api->pcm_recover(p->play_pcm, rc, 1);
            atomic_fetch_add_explicit(&io->spk_underruns, 1ULL, memory_order_relaxed);
            continue;
        }
        if (frames == 0UL) {
            (void)api->pcm_mmap_commit(p->play_pcm, offset, 0UL);
            continue;
        }
        if (frames > LFM_ALSA_CHUNK_FRAMES) frames = LFM_ALSA_CHUNK_FRAMES;

        uint32_t got  = 0U;
        gate = atomic_load_explicit(&io->play_gate, memory_order_acquire);
        if (gate == 0U) {
            got = lfm_rt_on_speaker_play(io->rt_pipe, mono, (uint32_t)frames);
            if (got < (uint32_t)frames) {
                atomic_fetch_add_explicit(&io->spk_underruns, 1ULL, memory_order_relaxed);
            }
        } else if (gate == 1U) {
            uint32_t exp = 1U;
            (void)atomic_compare_exchange_strong_explicit(
                &io->play_gate, &exp, 2U, memory_order_acq_rel, memory_order_acquire);
        }
        lfm_underrun_ramp_process(&p->underrun_ramp, mono, (uint32_t)frames, got);

        uint8_t      *base   = (uint8_t *)areas[0].addr + (areas[0].first >> 3);
        const size_t  step_b = (size_t)areas[0].step >> 3;
        uint8_t      *dst    = base + (size_t)offset * step_b;

        if (p->play_fmt == api->fmt_float && p->play_channels == 1U) {
            memcpy(dst, mono, (size_t)frames * sizeof(float));
        } else if (p->play_fmt == api->fmt_float) {
            for (unsigned long i = 0UL; i < frames; ++i) {
                float *row = (float *)(dst + (size_t)i * step_b);
                for (uint32_t c = 0U; c < p->play_channels; ++c) row[c] = mono[i];
            }
        } else {
            for (unsigned long i = 0UL; i < frames; ++i) {
                float v = mono[i];
                if (!isfinite(v)) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                else if (v < -1.0f) v = -1.0f;
                long q = lrintf(v * 32767.0f);
                if (q > 32767L) q = 32767L;
                else if (q < -32767L) q = -32767L;
                int16_t *row = (int16_t *)(dst + (size_t)i * step_b);
                for (uint32_t c = 0U; c < p->play_channels; ++c) row[c] = (int16_t)q;
            }
        }

        long c_rc = api->pcm_mmap_commit(p->play_pcm, offset, frames);
        if (c_rc < 0L) {
            (void)api->pcm_recover(p->play_pcm, (int)c_rc, 1);
            atomic_fetch_add_explicit(&io->spk_underruns, 1ULL, memory_order_relaxed);
            continue;
        }
        /* PipeWire/dmix ALSA mmap streams can stay in PREPARED(2) if threshold == buffer_size; kick start */
        if (api->pcm_state(p->play_pcm) == 2) {
            (void)api->pcm_start(p->play_pcm);
        }

        atomic_fetch_add_explicit(&io->spk_frames_total, (uint64_t)frames, memory_order_relaxed);
    }
    return NULL;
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

    alsa_priv_t *p = (alsa_priv_t *)calloc(1U, sizeof(alsa_priv_t));
    if (!p) return LFM_AUDIO_ERR_NOMEM;
    p->owner = io;

    if (!alsa_api_load(&p->api)) {
        free(p);
        memset(io, 0, sizeof(*io));
        return LFM_AUDIO_ERR_NOT_IMPL;
    }

    lfm_status_t st = LFM_AUDIO_OK;
    if (cfg->enable_capture) {
        const char *dev = cfg->capture_device ? cfg->capture_device : "default";
        if (p->api.pcm_open(&p->cap_pcm, dev, LFM_ALSA_STREAM_CAPTURE, 0) < 0) {
            st = LFM_AUDIO_ERR_IO;
            goto fail;
        }
        unsigned long req = cfg->period_frames_in ? (unsigned long)cfg->period_frames_in : 160UL;
        st = alsa_configure_stream(&p->api, p->cap_pcm, LFM3_SAMPLE_RATE_IN, req,
                                   &p->cap_fmt, &p->cap_channels, &p->cap_period);
        if (st != LFM_AUDIO_OK) goto fail;
        io->hw_period_in = (uint32_t)p->cap_period;
    }

    if (cfg->enable_playback) {
        const char *dev = cfg->playback_device ? cfg->playback_device : "default";
        if (p->api.pcm_open(&p->play_pcm, dev, LFM_ALSA_STREAM_PLAYBACK, 0) < 0) {
            st = LFM_AUDIO_ERR_IO;
            goto fail;
        }
        unsigned long req = cfg->period_frames_out ? (unsigned long)cfg->period_frames_out : 240UL;
        st = alsa_configure_stream(&p->api, p->play_pcm, LFM3_SAMPLE_RATE_OUT, req,
                                   &p->play_fmt, &p->play_channels, &p->play_period);
        if (st != LFM_AUDIO_OK) goto fail;
        io->hw_period_out = (uint32_t)p->play_period;
        (void)lfm_underrun_ramp_init(&p->underrun_ramp, LFM3_SAMPLE_RATE_OUT, LFM_AUDIO_UNDERRUN_RAMP_MS);
    }

    io->priv = p;
    return LFM_AUDIO_OK;

fail:
    if (p->cap_pcm)  (void)p->api.pcm_close(p->cap_pcm);
    if (p->play_pcm) (void)p->api.pcm_close(p->play_pcm);
    if (p->api.dl_handle) (void)dlclose(p->api.dl_handle);
    free(p);
    memset(io, 0, sizeof(*io));
    return st;
}

lfm_status_t lfm_audio_io_start(lfm_audio_io_t *io) {
    if (!io || !io->priv) return LFM_AUDIO_ERR_INVAL;
    if (atomic_load_explicit(&io->running, memory_order_acquire)) return LFM_AUDIO_ERR_INVAL;

    alsa_priv_t *p = (alsa_priv_t *)io->priv;
    if (p->cap_pcm && p->api.pcm_prepare(p->cap_pcm) < 0) return LFM_AUDIO_ERR_IO;
    if (p->play_pcm) {
        if (p->api.pcm_prepare(p->play_pcm) < 0) return LFM_AUDIO_ERR_IO;
        lfm_underrun_ramp_reset(&p->underrun_ramp);
    }

    atomic_store_explicit(&io->play_gate, 0U, memory_order_release);
    atomic_store_explicit(&io->running,   true, memory_order_release);
    if (p->cap_pcm) {
        (void)p->api.pcm_start(p->cap_pcm);
        if (pthread_create(&p->th_cap, NULL, alsa_capture_thread, p) != 0) {
            lfm_audio_io_stop(io);
            return LFM_AUDIO_ERR_IO;
        }
        p->cap_spawned = true;
    }
    if (p->play_pcm) {
        if (pthread_create(&p->th_play, NULL, alsa_playback_thread, p) != 0) {
            lfm_audio_io_stop(io);
            return LFM_AUDIO_ERR_IO;
        }
        p->play_spawned = true;
    }
    return LFM_AUDIO_OK;
}

void lfm_audio_io_stop(lfm_audio_io_t *io) {
    if (!io || !io->priv) return;
    alsa_priv_t *p = (alsa_priv_t *)io->priv;
    atomic_store_explicit(&io->running, false, memory_order_release);
    if (p->cap_spawned) {
        (void)pthread_join(p->th_cap, NULL);
        p->cap_spawned = false;
    }
    if (p->play_spawned) {
        (void)pthread_join(p->th_play, NULL);
        p->play_spawned = false;
    }
    if (p->cap_pcm)  (void)p->api.pcm_drop(p->cap_pcm);
    if (p->play_pcm) (void)p->api.pcm_drop(p->play_pcm);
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

void lfm_audio_io_close(lfm_audio_io_t *io) {
    if (!io || !io->priv) return;
    lfm_audio_io_stop(io);
    alsa_priv_t *p = (alsa_priv_t *)io->priv;
    if (p->cap_pcm)  (void)p->api.pcm_close(p->cap_pcm);
    if (p->play_pcm) (void)p->api.pcm_close(p->play_pcm);
    if (p->api.dl_handle) (void)dlclose(p->api.dl_handle);
    free(p);
    memset(io, 0, sizeof(*io));
}

#else

/* Host/non-ALSA fallback when audio I/O is explicitly disabled (-DLFM_HAS_AUDIO_IO=0). */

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

#endif /* LFM_HAS_AUDIO_IO */
