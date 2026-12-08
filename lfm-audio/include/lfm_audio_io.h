#ifndef LFM_AUDIO_IO_H
#define LFM_AUDIO_IO_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#include "lfm_audio_common.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LFM_RT_PIPELINE_TYPEDEF
#define LFM_RT_PIPELINE_TYPEDEF
typedef struct lfm_rt_pipeline lfm_rt_pipeline_t;
#endif

#define LFM_AUDIO_UNDERRUN_RAMP_MS 5U
#define LFM_VAD_FRAME_SAMPLES      160U

/* --------------------------------------------------------------------------
 * 1. Click-Free Cosine Underrun Fade-Out / Recovery Ramp (Zero Malloc)
 * -------------------------------------------------------------------------- */

typedef struct {
    uint32_t ramp_samples;
    uint32_t sample_rate;
    uint32_t fade_in_pos;
    float    last_sample;
    bool     in_underrun;
} lfm_underrun_ramp_t;

/** Initialize cosine underrun ramp state for the given playback rate and duration. */
lfm_status_t lfm_underrun_ramp_init(
    lfm_underrun_ramp_t *r,
    uint32_t             sample_rate,
    uint32_t             ramp_ms);

/** Reset ramp phase before starting/restarting an audio output stream. */
void lfm_underrun_ramp_reset(lfm_underrun_ramp_t *r);

/**
 * Apply seamless cosine fade-out on underrun (valid_frames < total_frames) and
 * smooth fade-in upon stream recovery across burst boundaries.
 */
void lfm_underrun_ramp_process(
    lfm_underrun_ramp_t *r,
    float               *pcm,
    uint32_t             total_frames,
    uint32_t             valid_frames);

/* --------------------------------------------------------------------------
 * 2. Streaming 10 ms RMS Energy + Adaptive Noise-Floor VAD (Zero Malloc)
 * -------------------------------------------------------------------------- */

typedef enum {
    LFM_VAD_SILENCE      = 0,
    LFM_VAD_SPEECH_START = 1,
    LFM_VAD_SPEECH       = 2,
    LFM_VAD_SPEECH_END   = 3
} lfm_vad_state_t;

typedef struct {
    float    rms_threshold;   /* Minimum SNR delta / floor for speech detection (0.015f) */
    float    max_noise_rms;   /* Upper clamp for tracked background RMS (0.05f) */
    float    noise_ema_alpha; /* Background RMS smoothing factor in [0, 1) (0.95f) */
    uint32_t onset_frames;    /* Consecutive active 10 ms frames to trigger SPEECH_START (2) */
    uint32_t hangover_frames; /* Consecutive silent 10 ms frames to trigger SPEECH_END (35) */
    uint32_t sample_rate;     /* Nominal 16000 Hz */
} lfm_vad_cfg_t;

typedef struct {
    lfm_vad_state_t state;
    bool            speech_started;
    bool            speech_ended;
    float           last_rms;
    float           noise_floor_rms;
} lfm_vad_result_t;

typedef struct {
    lfm_vad_cfg_t cfg;
    float         noise_rms;
    uint32_t      speech_run;
    uint32_t      silence_run;
    bool          active;
    float         frame_buf[LFM_VAD_FRAME_SAMPLES];
    uint32_t      frame_fill;
} lfm_vad_ctx_t;

/** Populate default streaming VAD configuration (10 ms @ 16 kHz, 2-frame onset, 35-frame hangover). */
void lfm_vad_default_cfg(lfm_vad_cfg_t *cfg);

/** Initialize VAD state (pass cfg == NULL for defaults). */
lfm_status_t lfm_vad_init(lfm_vad_ctx_t *vad, const lfm_vad_cfg_t *cfg);

/** Reset VAD frame accumulator and adaptive floor for a new stream. */
void lfm_vad_reset(lfm_vad_ctx_t *vad);

/** Push 16 kHz mono PCM samples through the 10 ms framing VAD without heap allocation. */
lfm_status_t lfm_vad_push_pcm(
    lfm_vad_ctx_t    *vad,
    const float      *pcm,
    uint32_t          n_samples,
    lfm_vad_result_t *out_res);

/* --------------------------------------------------------------------------
 * 3. Platform Audio Hardware Abstraction (Linux ALSA mmap / Android AAudio)
 * -------------------------------------------------------------------------- */

typedef struct {
    const char *capture_device;    /* ALSA PCM name (e.g. "default"); ignored on Android */
    const char *playback_device;   /* ALSA PCM name (e.g. "default"); ignored on Android */
    uint32_t    period_frames_in;  /* Capture period @ 16 kHz (0 -> 160 / 10 ms) */
    uint32_t    period_frames_out; /* Playback period @ 24 kHz (0 -> 240 / 10 ms) */
    bool        enable_capture;
    bool        enable_playback;
    bool        exclusive_mode;    /* Low-latency exclusive AAudio on Android when available */
} lfm_audio_io_cfg_t;

typedef struct {
    lfm_audio_io_cfg_t            cfg;
    lfm_rt_pipeline_t            *rt_pipe;
    void                         *priv;
    _Atomic bool                  running;
    _Atomic bool                  capture_muted; /* Soft-mute mic capture during half-duplex playback */
    _Atomic uint32_t              play_gate;     /* 0=active, 1=pause_req, 2=paused (skip ring_pcm_out pop) */
    LFM_ALIGN64 _Atomic uint64_t  mic_frames_total;
    LFM_ALIGN64 _Atomic uint64_t  mic_overruns;
    LFM_ALIGN64 _Atomic uint64_t  spk_frames_total;
    LFM_ALIGN64 _Atomic uint64_t  spk_underruns;
    _Atomic int32_t               last_hw_error;
    uint32_t                      hw_period_in;
    uint32_t                      hw_period_out;
} lfm_audio_io_t;

/** Open OS capture/playback audio devices bound to a wait-free pipeline. */
lfm_status_t lfm_audio_io_open(
    lfm_audio_io_t           *io,
    lfm_rt_pipeline_t        *rt_pipe,
    const lfm_audio_io_cfg_t *cfg);

/** Start OS audio callbacks/threads. */
lfm_status_t lfm_audio_io_start(lfm_audio_io_t *io);

/** Stop OS audio callbacks/threads cleanly (idempotent). */
void lfm_audio_io_stop(lfm_audio_io_t *io);

/** Soft-mute mic push into ring_pcm_in while keeping ALSA/AAudio streams synchronized. */
static inline void lfm_audio_io_set_capture_muted(lfm_audio_io_t *io, bool muted) {
    if (io) atomic_store_explicit(&io->capture_muted, muted, memory_order_release);
}

/**
 * Pause/resume speaker ring consumption cleanly (outputs silence while keeping ALSA/AAudio warm).
 * When pausing, synchronizes until the playback thread acknowledges paused state before returning.
 */
void lfm_audio_io_set_playback_paused(lfm_audio_io_t *io, bool paused);

/** Close OS audio devices and release backend resources (idempotent). */
void lfm_audio_io_close(lfm_audio_io_t *io);

#ifdef __cplusplus
}
#endif

#endif /* LFM_AUDIO_IO_H */
