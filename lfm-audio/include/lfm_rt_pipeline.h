#ifndef LFM_RT_PIPELINE_H
#define LFM_RT_PIPELINE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lfm_audio_common.h"
#include "lfm_audio_dsp.h"
#include "lfm_audio_enc.h"
#include "lfm_audio_io.h"
#include "lfm_depth_fsm.h"
#include "lfm_threadpool.h"
#include "lfm_vocoder.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * 1. Cache-Line Isolated Wait-Free SPSC Ring Buffer (Power-of-2 Capacity)
 * -------------------------------------------------------------------------- */

typedef struct {
    uint8_t                      *buf;
    uint32_t                      elem_size;
    uint32_t                      cap_mask; /* cap - 1 */
    LFM_ALIGN64 _Atomic uint32_t  head;     /* Producer writes */
    LFM_ALIGN64 _Atomic uint32_t  tail;     /* Consumer reads */
} lfm_spsc_ring_t;

/** Initialize a power-of-2 wait-free SPSC ring inside an arena. */
lfm_status_t lfm_spsc_init(
    lfm_spsc_ring_t *r,
    lfm_arena_t     *arena,
    uint32_t         elem_size,
    uint32_t         capacity_pow2);

/** Reset ring read/write indices to empty (call only when quiescent). */
void lfm_spsc_reset(lfm_spsc_ring_t *r);

/** Push up to count elements without locks or allocations; returns count pushed. */
uint32_t lfm_spsc_push(lfm_spsc_ring_t *r, const void *items, uint32_t count);

/** Pop up to max_count elements without locks or allocations; returns count popped. */
uint32_t lfm_spsc_pop(lfm_spsc_ring_t *r, void *out_items, uint32_t max_count);

/** Query number of items currently readable in the SPSC ring. */
uint32_t lfm_spsc_available(const lfm_spsc_ring_t *r);

/* --------------------------------------------------------------------------
 * 2. Platform Affinity & Adaptive Spin-Futex Scheduler Contracts
 * -------------------------------------------------------------------------- */

typedef struct {
    uint32_t n_backbone_threads; /* Requested compute threads (clamped to N-1) */
    uint32_t spin_us;            /* Bounded spin window before futex wait (~20-100 us) */
    bool     pin_prime_cores;    /* Confine workers off OS core onto compute pool */
} lfm_rt_sched_cfg_t;

typedef struct {
    uint32_t n_phys_cores;
    uint32_t max_compute_cores;
    uint32_t reserved_os_core;
    bool     has_reserved_os_core;
    uint32_t enc_worker_core;
    uint32_t voc_worker_core;
    bool     enc_excludes_os_core;
    bool     voc_excludes_os_core;
} lfm_rt_cpu_report_t;

typedef struct {
    uint64_t        embd_tokens_produced;
    uint64_t        ring_embd_drops;
    uint64_t        enc_seq_resets;
    uint64_t        ring_pcm_in_drops;
    uint64_t        ring_codes_drops;

    lfm_vad_state_t vad_state;
    uint64_t        vad_speech_starts;
    uint64_t        vad_speech_ends;
    uint64_t        vad_enc_flushes;
    float           vad_last_rms;
    float           vad_noise_rms;
} lfm_rt_telemetry_t;

/** Probe host SIMD ISA capabilities (CPUID+XGETBV on x86_64, HWCAP on ARM64). */
lfm_status_t lfm_rt_detect_caps(lfm_cpu_caps_t *caps);

/** Pin calling thread onto a single validated logical OS core ID. */
lfm_status_t lfm_rt_pin_current_thread(uint32_t core_id);

/* --------------------------------------------------------------------------
 * 3. Four-Arena Zero-Malloc Real-Time Audio Runtime
 * -------------------------------------------------------------------------- */

struct lfm_rt_pipeline {
    lfm_arena_t         arena_enc;     /* Arena 1: DSP + Causal Encoder (16 MiB) */
    lfm_arena_t         arena_bb;      /* Arena 2: Backbone Bridge Rings (4 MiB) */
    lfm_arena_t         arena_depth;   /* Arena 3: Depth MaskGIT Scratch (1 MiB) */
    lfm_arena_t         arena_voc;     /* Arena 4: LiquidCodec + ISTFT + OLA (8 MiB) */

    lfm_spsc_ring_t     ring_pcm_in;   /* Mic -> Worker 1 (16 kHz float) */
    lfm_spsc_ring_t     ring_embd;     /* Worker 1 -> Backbone (2048-d float) */
    lfm_spsc_ring_t     ring_codes;    /* Backbone -> Worker 2 (12 x uint16) */
    lfm_spsc_ring_t     ring_pcm_out;  /* Worker 2 -> Speaker (24 kHz float) */

    lfm_mel_ctx_t       mel;
    lfm_audio_enc_ctx_t enc;
    lfm_depth_ctx_t     depth;
    lfm_s2s_fsm_t       fsm;
    lfm_vocoder_ctx_t   vocoder;
    lfm_rt_sched_cfg_t  sched;
    _Atomic bool        running;
    void               *runtime_priv;
};

/** Initialize 4-arena zero-malloc pipeline (weights == NULL opens offline/loopback runtime). */
lfm_status_t lfm_rt_pipeline_init(
    lfm_rt_pipeline_t        *rt_pipe,
    const lfm_dual_gguf_t    *weights,
    const lfm_rt_sched_cfg_t *sched);

/** Stop workers if needed and unmap all 4 arenas (idempotent). */
void lfm_rt_pipeline_destroy(lfm_rt_pipeline_t *rt_pipe);

/** Reset stream state, telemetry, and start asynchronous Worker 1 + Worker 2. */
lfm_status_t lfm_rt_pipeline_start(lfm_rt_pipeline_t *rt_pipe, lfm_audio_mode_t mode);

/** Signal shutdown and join Worker 1 + Worker 2 cleanly (idempotent). */
void lfm_rt_pipeline_stop(lfm_rt_pipeline_t *rt_pipe);

/** Wait-free mic callback: push 16 kHz samples into ring_pcm_in and wake Worker 1 if sleeping. */
uint32_t lfm_rt_on_mic_capture(
    lfm_rt_pipeline_t *rt_pipe,
    const float       *pcm_16k,
    uint32_t           n_samples);

/** Wait-free speaker callback: pop 24 kHz samples from ring_pcm_out. */
uint32_t lfm_rt_on_speaker_play(
    lfm_rt_pipeline_t *rt_pipe,
    float             *pcm_24k_out,
    uint32_t           n_samples);

/** Pop encoded 2048-d audio embeddings from Worker 1 -> Backbone SPSC ring. */
uint32_t lfm_rt_pop_audio_embd(
    lfm_rt_pipeline_t *rt_pipe,
    float             *out_embd_2048,
    uint32_t           max_tokens);

/** Push 2048-d embeddings into ring_embd while recording production and drop telemetry. */
uint32_t lfm_rt_push_audio_embd(
    lfm_rt_pipeline_t *rt_pipe,
    const float       *embd_2048,
    uint32_t           n_tokens);

/** Push 12-codebook FSQ frames into Backbone -> Worker 2 ring and wake vocoder worker. */
uint32_t lfm_rt_push_audio_codes(
    lfm_rt_pipeline_t *rt_pipe,
    const uint16_t    *codes_12,
    uint32_t           n_frames);

/** Snapshot kernel-verified worker topology and OS-core exclusion telemetry. */
lfm_status_t lfm_rt_get_cpu_report(
    const lfm_rt_pipeline_t *rt_pipe,
    lfm_rt_cpu_report_t     *out_report);

/** Explicitly bind or detach a conflict-free threadpool on initialized enc, depth, and vocoder contexts. */
lfm_status_t lfm_rt_bind_threadpool(
    lfm_rt_pipeline_t *rt_pipe,
    lfm_threadpool_t  *tp);

/** Snapshot wait-free queue drop counts and live Worker-1 VAD telemetry. */
lfm_status_t lfm_rt_get_telemetry(
    const lfm_rt_pipeline_t *rt_pipe,
    lfm_rt_telemetry_t      *out_telemetry);

/** Configure Worker-1 VAD parameters while the pipeline is stopped (cfg == NULL -> defaults). */
lfm_status_t lfm_rt_set_vad_cfg(
    lfm_rt_pipeline_t   *rt_pipe,
    const lfm_vad_cfg_t *cfg,
    bool                 auto_flush_enc);

#ifdef __cplusplus
}
#endif

#endif /* LFM_RT_PIPELINE_H */
