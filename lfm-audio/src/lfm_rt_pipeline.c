#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "lfm_rt_pipeline.h"
#include "lfm_cpu_governor.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <cpuid.h>
#elif defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <sys/auxv.h>
#endif

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

_Static_assert(sizeof(_Atomic uint32_t) == sizeof(uint32_t),
               "Linux futex requires 32-bit atomic word");

/* Arena capacities for the 4-arena zero-malloc real-time runtime (29 MiB total) */
#define LFM_RT_ARENA_ENC_BYTES    (16U * 1024U * 1024U)
#define LFM_RT_ARENA_BB_BYTES     (4U  * 1024U * 1024U)
#define LFM_RT_ARENA_DEPTH_BYTES  (1U  * 1024U * 1024U)
#define LFM_RT_ARENA_VOC_BYTES    (8U  * 1024U * 1024U)

/* Power-of-2 capacities for the 4 wait-free SPSC rings */
#define LFM_RT_RING_PCM_IN_CAP    16384U /* ~1.02 s @ 16 kHz */
#define LFM_RT_RING_EMBD_CAP      32U    /* ~2.56 s @ 12.5 Hz */
#define LFM_RT_RING_CODES_CAP     64U    /* ~5.12 s @ 12.5 Hz */
#define LFM_RT_RING_PCM_OUT_CAP   32768U /* ~1.36 s @ 24 kHz */

/* --------------------------------------------------------------------------
 * Internal Atomic, Bit-Cast, Time & Futex Helpers
 * -------------------------------------------------------------------------- */

static inline uint32_t atomic_load_u32_const(const _Atomic uint32_t *p, memory_order ord) {
    return atomic_load_explicit((_Atomic uint32_t *)(uintptr_t)p, ord);
}

static inline uint64_t atomic_load_u64_const(const _Atomic uint64_t *p, memory_order ord) {
    return atomic_load_explicit((_Atomic uint64_t *)(uintptr_t)p, ord);
}

static inline uint32_t rt_f32_to_u32(float v) {
    uint32_t bits = 0U;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline float rt_u32_to_f32(uint32_t bits) {
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

static inline uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void futex_wake_one(_Atomic uint32_t *word) {
#if defined(__linux__) && defined(SYS_futex)
    (void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
#else
    (void)word;
#endif
}

static inline void futex_wait_bounded(_Atomic uint32_t *word, uint32_t expected, uint32_t timeout_ms) {
#if defined(__linux__) && defined(SYS_futex)
    struct timespec ts;
    ts.tv_sec  = (time_t)(timeout_ms / 1000U);
    ts.tv_nsec = (long)((timeout_ms % 1000U) * 1000000U);
    (void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAIT_PRIVATE, expected, &ts, NULL, 0);
#else
    (void)word;
    (void)expected;
    struct timespec ts;
    ts.tv_sec  = 0;
    ts.tv_nsec = (long)(timeout_ms > 0U ? 1000000U : 100000U);
    (void)nanosleep(&ts, NULL);
#endif
}

/* Dekker seq_cst wakeup paired with rt_wait_adaptive() so ARM64 never misses a wake. */
static inline void rt_signal_worker(_Atomic uint32_t *wake_word, const _Atomic uint32_t *sleep_flag) {
    atomic_fetch_add_explicit(wake_word, 1U, memory_order_seq_cst);
    if (atomic_load_explicit(sleep_flag, memory_order_seq_cst) != 0U) {
        futex_wake_one(wake_word);
    }
}

/* --------------------------------------------------------------------------
 * 1. Click-Free Cosine Underrun Fade-Out / Recovery Ramp
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_underrun_ramp_init(lfm_underrun_ramp_t *r, uint32_t sample_rate, uint32_t ramp_ms) {
    if (!r || sample_rate == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    uint64_t samples = ((uint64_t)sample_rate * (uint64_t)ramp_ms) / 1000ULL;
    if (samples > (uint64_t)UINT32_MAX) {
        samples = (uint64_t)UINT32_MAX;
    }

    r->ramp_samples = (uint32_t)samples;
    r->sample_rate  = sample_rate;
    r->fade_in_pos  = r->ramp_samples;
    r->last_sample  = 0.0f;
    r->in_underrun  = false;
    return LFM_AUDIO_OK;
}

void lfm_underrun_ramp_reset(lfm_underrun_ramp_t *r) {
    if (!r) return;
    r->fade_in_pos = r->ramp_samples;
    r->last_sample = 0.0f;
    r->in_underrun = false;
}

void lfm_underrun_ramp_process(lfm_underrun_ramp_t *r, float *pcm,
                               uint32_t total_frames, uint32_t valid_frames) {
    if (!r || !pcm || total_frames == 0U) {
        return;
    }
    if (valid_frames > total_frames) {
        valid_frames = total_frames;
    }

    const float pi = 3.14159265358979323846f;

    /* Apply smooth cosine fade-in on recovery across as many bursts as needed. */
    if (valid_frames > 0U && r->in_underrun) {
        r->in_underrun = false;
        r->fade_in_pos = 0U;
    }
    if (valid_frames > 0U && r->fade_in_pos < r->ramp_samples && r->ramp_samples > 0U) {
        uint32_t rem = r->ramp_samples - r->fade_in_pos;
        uint32_t n   = (valid_frames < rem) ? valid_frames : rem;
        for (uint32_t i = 0U; i < n; ++i) {
            float t    = (float)(r->fade_in_pos + i) / (float)r->ramp_samples;
            float gain = 0.5f * (1.0f - cosf(pi * t));
            pcm[i] *= gain;
        }
        r->fade_in_pos += n;
    }

    if (valid_frames == total_frames) {
        r->last_sample = pcm[total_frames - 1U];
        return;
    }

    /* Partial or full underrun: cosine fade-out from last valid sample to 0.0f. */
    uint32_t tail = total_frames - valid_frames;
    if (!r->in_underrun || valid_frames > 0U) {
        float start_val = (valid_frames > 0U) ? pcm[valid_frames - 1U] : r->last_sample;
        uint32_t fade_n = (r->ramp_samples > 0U && r->ramp_samples < tail) ? r->ramp_samples : tail;
        for (uint32_t k = 0U; k < fade_n; ++k) {
            float t    = (float)(k + 1U) / (float)fade_n;
            float gain = 0.5f * (1.0f + cosf(pi * t));
            pcm[valid_frames + k] = start_val * gain;
        }
        for (uint32_t k = fade_n; k < tail; ++k) {
            pcm[valid_frames + k] = 0.0f;
        }
    } else {
        memset(pcm + valid_frames, 0, (size_t)tail * sizeof(float));
    }

    r->in_underrun = true;
    r->fade_in_pos = 0U;
    r->last_sample = 0.0f;
}

/* --------------------------------------------------------------------------
 * 2. Streaming 10 ms RMS Energy + Adaptive Noise-Floor VAD
 * -------------------------------------------------------------------------- */

void lfm_vad_default_cfg(lfm_vad_cfg_t *cfg) {
    if (!cfg) return;
    cfg->rms_threshold   = 0.015f;
    cfg->max_noise_rms   = 0.050f;
    cfg->noise_ema_alpha = 0.95f;
    cfg->onset_frames    = 2U;
    cfg->hangover_frames = 35U;
    cfg->sample_rate     = LFM3_SAMPLE_RATE_IN;
}

lfm_status_t lfm_vad_init(lfm_vad_ctx_t *vad, const lfm_vad_cfg_t *cfg) {
    if (!vad) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_vad_cfg_t eff;
    lfm_vad_default_cfg(&eff);
    if (cfg) {
        if (cfg->rms_threshold <= 0.0f || cfg->max_noise_rms <= 0.0f ||
            cfg->noise_ema_alpha < 0.0f || cfg->noise_ema_alpha >= 1.0f ||
            cfg->onset_frames == 0U || cfg->hangover_frames == 0U) {
            return LFM_AUDIO_ERR_INVAL;
        }
        eff = *cfg;
        if (eff.sample_rate == 0U) {
            eff.sample_rate = LFM3_SAMPLE_RATE_IN;
        }
    }

    memset(vad, 0, sizeof(*vad));
    vad->cfg = eff;
    lfm_vad_reset(vad);
    return LFM_AUDIO_OK;
}

void lfm_vad_reset(lfm_vad_ctx_t *vad) {
    if (!vad) return;
    vad->noise_rms   = (vad->cfg.rms_threshold < vad->cfg.max_noise_rms)
                           ? vad->cfg.rms_threshold * 0.25f
                           : vad->cfg.max_noise_rms * 0.25f;
    vad->speech_run  = 0U;
    vad->silence_run = 0U;
    vad->active      = false;
    vad->frame_fill  = 0U;
    memset(vad->frame_buf, 0, sizeof(vad->frame_buf));
}

static lfm_vad_state_t vad_eval_10ms_frame(lfm_vad_ctx_t *vad, bool *out_start, bool *out_end, float *out_rms) {
    double sum_sq = 0.0;
    for (uint32_t i = 0U; i < LFM_VAD_FRAME_SAMPLES; ++i) {
        float s = vad->frame_buf[i];
        sum_sq += (double)s * (double)s;
    }
    float rms = (float)sqrt(sum_sq / (double)LFM_VAD_FRAME_SAMPLES);
    *out_rms = rms;

    float thresh = vad->noise_rms * 2.5f;
    if (thresh < vad->cfg.rms_threshold) {
        thresh = vad->cfg.rms_threshold;
    }

    if (!vad->active) {
        if (rms >= thresh) {
            vad->speech_run++;
            vad->silence_run = 0U;
            if (vad->speech_run >= vad->cfg.onset_frames) {
                vad->active = true;
                *out_start  = true;
                return LFM_VAD_SPEECH_START;
            }
            return LFM_VAD_SILENCE;
        }

        vad->speech_run = 0U;
        float alpha = vad->cfg.noise_ema_alpha;
        float nr    = alpha * vad->noise_rms + (1.0f - alpha) * rms;
        if (nr > vad->cfg.max_noise_rms) nr = vad->cfg.max_noise_rms;
        if (nr < 1e-6f)                  nr = 1e-6f;
        vad->noise_rms = nr;
        return LFM_VAD_SILENCE;
    }

    if (rms >= thresh) {
        vad->silence_run = 0U;
        return LFM_VAD_SPEECH;
    }

    vad->silence_run++;
    if (vad->silence_run >= vad->cfg.hangover_frames) {
        vad->active      = false;
        vad->speech_run  = 0U;
        vad->silence_run = 0U;
        *out_end         = true;
        return LFM_VAD_SPEECH_END;
    }

    return LFM_VAD_SPEECH;
}

lfm_status_t lfm_vad_push_pcm(lfm_vad_ctx_t *vad, const float *pcm, uint32_t n_samples,
                              lfm_vad_result_t *out_res) {
    if (!vad || !pcm || !out_res) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_vad_state_t last_state = vad->active ? LFM_VAD_SPEECH : LFM_VAD_SILENCE;
    bool            any_start  = false;
    bool            any_end    = false;
    float           last_rms   = 0.0f;

    uint32_t pos = 0U;
    while (pos < n_samples) {
        uint32_t need = LFM_VAD_FRAME_SAMPLES - vad->frame_fill;
        uint32_t take = n_samples - pos;
        if (take > need) take = need;

        memcpy(vad->frame_buf + vad->frame_fill, pcm + pos, (size_t)take * sizeof(float));
        vad->frame_fill += take;
        pos             += take;

        if (vad->frame_fill == LFM_VAD_FRAME_SAMPLES) {
            vad->frame_fill = 0U;
            last_state = vad_eval_10ms_frame(vad, &any_start, &any_end, &last_rms);
        }
    }

    out_res->state           = last_state;
    out_res->speech_started  = any_start;
    out_res->speech_ended    = any_end;
    out_res->last_rms        = last_rms;
    out_res->noise_floor_rms = vad->noise_rms;
    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 3. Wait-Free Cache-Line-Isolated SPSC Ring Buffer
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_spsc_init(lfm_spsc_ring_t *r, lfm_arena_t *arena,
                           uint32_t elem_size, uint32_t capacity_pow2) {
    if (!r || !arena || elem_size == 0U || capacity_pow2 < 2U ||
        (capacity_pow2 & (capacity_pow2 - 1U)) != 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    size_t cap_sz  = (size_t)capacity_pow2;
    size_t elem_sz = (size_t)elem_size;
    if (cap_sz > SIZE_MAX / elem_sz) {
        return LFM_AUDIO_ERR_INVAL;
    }

    size_t total_bytes = cap_sz * elem_sz;
    uint8_t *buf = (uint8_t *)lfm_arena_alloc(arena, total_bytes, LFM_CACHE_LINE);
    if (!buf) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    memset(buf, 0, total_bytes);
    r->buf       = buf;
    r->elem_size = elem_size;
    r->cap_mask  = capacity_pow2 - 1U;
    atomic_init(&r->head, 0U);
    atomic_init(&r->tail, 0U);
    return LFM_AUDIO_OK;
}

void lfm_spsc_reset(lfm_spsc_ring_t *r) {
    if (!r) return;
    atomic_store_explicit(&r->head, 0U, memory_order_release);
    atomic_store_explicit(&r->tail, 0U, memory_order_release);
}

uint32_t lfm_spsc_available(const lfm_spsc_ring_t *r) {
    if (!r || !r->buf) return 0U;
    uint32_t head = atomic_load_u32_const(&r->head, memory_order_acquire);
    uint32_t tail = atomic_load_u32_const(&r->tail, memory_order_acquire);
    return (uint32_t)(head - tail);
}

uint32_t lfm_spsc_push(lfm_spsc_ring_t *r, const void *items, uint32_t count) {
    if (!r || !r->buf || !items || count == 0U) {
        return 0U;
    }

    const uint32_t cap  = r->cap_mask + 1U;
    const uint32_t mask = r->cap_mask;

    uint32_t head = atomic_load_explicit(&r->head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&r->tail, memory_order_acquire);
    uint32_t used = (uint32_t)(head - tail);
    if (used >= cap) {
        return 0U;
    }

    uint32_t free_slots = cap - used;
    uint32_t to_write   = (count < free_slots) ? count : free_slots;
    if (to_write == 0U) {
        return 0U;
    }

    const size_t esz    = (size_t)r->elem_size;
    uint32_t     idx    = head & mask;
    uint32_t     first  = cap - idx;
    if (first > to_write) first = to_write;
    uint32_t     second = to_write - first;

    memcpy(r->buf + (size_t)idx * esz, items, (size_t)first * esz);
    if (second > 0U) {
        memcpy(r->buf, (const uint8_t *)items + (size_t)first * esz, (size_t)second * esz);
    }

    atomic_store_explicit(&r->head, head + to_write, memory_order_release);
    return to_write;
}

uint32_t lfm_spsc_pop(lfm_spsc_ring_t *r, void *out_items, uint32_t max_count) {
    if (!r || !r->buf || !out_items || max_count == 0U) {
        return 0U;
    }

    const uint32_t cap  = r->cap_mask + 1U;
    const uint32_t mask = r->cap_mask;

    uint32_t tail    = atomic_load_explicit(&r->tail, memory_order_relaxed);
    uint32_t head    = atomic_load_explicit(&r->head, memory_order_acquire);
    uint32_t avail   = (uint32_t)(head - tail);
    uint32_t to_read = (max_count < avail) ? max_count : avail;
    if (to_read == 0U) {
        return 0U;
    }

    const size_t esz    = (size_t)r->elem_size;
    uint32_t     idx    = tail & mask;
    uint32_t     first  = cap - idx;
    if (first > to_read) first = to_read;
    uint32_t     second = to_read - first;

    memcpy(out_items, r->buf + (size_t)idx * esz, (size_t)first * esz);
    if (second > 0U) {
        memcpy((uint8_t *)out_items + (size_t)first * esz, r->buf, (size_t)second * esz);
    }

    atomic_store_explicit(&r->tail, tail + to_read, memory_order_release);
    return to_read;
}

/* --------------------------------------------------------------------------
 * 4. Runtime CPU ISA Dispatch & Thread Affinity Pinning
 * -------------------------------------------------------------------------- */

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
static inline uint64_t x86_read_xcr0(void) {
    uint32_t lo = 0U, hi = 0U;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0U));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}
#endif

lfm_status_t lfm_rt_detect_caps(lfm_cpu_caps_t *caps) {
    if (!caps) {
        return LFM_AUDIO_ERR_INVAL;
    }
    memset(caps, 0, sizeof(*caps));

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    unsigned int eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    unsigned int max_leaf = __get_cpuid_max(0U, NULL);

    bool os_ymm = false;
    if (max_leaf >= 1U && __get_cpuid(1U, &eax, &ebx, &ecx, &edx)) {
        bool has_osxsave = (ecx & (1U << 27)) != 0U;
        if (has_osxsave) {
            uint64_t xcr0 = x86_read_xcr0();
            os_ymm = ((xcr0 & 0x6ULL) == 0x6ULL);
        }
        caps->has_fma  = os_ymm && ((ecx & (1U << 12)) != 0U);
        caps->has_f16c = os_ymm && ((ecx & (1U << 29)) != 0U);
    }

    if (max_leaf >= 7U && __get_cpuid_count(7U, 0U, &eax, &ebx, &ecx, &edx)) {
        unsigned int max_subleaf = eax;
        caps->has_avx2 = os_ymm && ((ebx & (1U << 5)) != 0U);

        if (max_subleaf >= 1U) {
            unsigned int a1 = 0U, b1 = 0U, c1 = 0U, d1 = 0U;
            if (__get_cpuid_count(7U, 1U, &a1, &b1, &c1, &d1)) {
                caps->has_avx_vnni = os_ymm && ((a1 & (1U << 4)) != 0U);
            }
        }
    }

#elif defined(__aarch64__)
    caps->has_neon = true;

#if defined(__linux__) || defined(__ANDROID__)
    const unsigned long LFM_HWCAP_ASIMDHP = (1UL << 10);
    const unsigned long LFM_HWCAP_ASIMDDP = (1UL << 20);
    const unsigned long LFM_HWCAP2_I8MM   = (1UL << 13);

    unsigned long hwcap  = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);

    caps->has_fp16    = (hwcap  & LFM_HWCAP_ASIMDHP) != 0UL;
    caps->has_dotprod = (hwcap  & LFM_HWCAP_ASIMDDP) != 0UL;
    caps->has_i8mm    = (hwcap2 & LFM_HWCAP2_I8MM)   != 0UL;
#else
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    caps->has_fp16 = true;
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    caps->has_dotprod = true;
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    caps->has_i8mm = true;
#endif
#endif
#endif

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_rt_pin_current_thread(uint32_t core_id) {
#if defined(__linux__)
    if (core_id >= (uint32_t)CPU_SETSIZE) {
        return LFM_AUDIO_ERR_INVAL;
    }

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((int)core_id, &set);

    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        return LFM_AUDIO_ERR_INVAL;
    }
    return LFM_AUDIO_OK;
#else
    (void)core_id;
    return LFM_AUDIO_OK;
#endif
}

/* --------------------------------------------------------------------------
 * 5. Four-Arena Zero-Malloc Real-Time Audio Runtime & Adaptive Spin-Futex
 * -------------------------------------------------------------------------- */

typedef struct {
    lfm_rt_pipeline_t  *owner;
    lfm_cpu_governor_t  gov;
    bool                has_weights;
    bool                workers_spawned;

    pthread_t           th_enc;
    pthread_t           th_voc;

    /* Arena scratch buffers for worker threads */
    float              *enc_embd_scratch;  /* [LFM3_BACKBONE_DIM] */
    float              *voc_pcm_scratch;   /* [LFM3_CODEC_SAMPLES_PER_FRAME] */

    /* Streaming 10 ms RMS VAD owned exclusively by Worker 1 while running */
    lfm_vad_ctx_t       vad;
    bool                vad_auto_flush;

    LFM_ALIGN64 _Atomic uint32_t enc_worker_core;
    LFM_ALIGN64 _Atomic uint32_t voc_worker_core;
    LFM_ALIGN64 _Atomic uint32_t enc_excludes_os;
    LFM_ALIGN64 _Atomic uint32_t voc_excludes_os;

    LFM_ALIGN64 _Atomic uint32_t workers_ready;
    LFM_ALIGN64 _Atomic uint32_t wake_enc;
    LFM_ALIGN64 _Atomic uint32_t enc_sleeping;
    LFM_ALIGN64 _Atomic uint32_t wake_voc;
    LFM_ALIGN64 _Atomic uint32_t voc_sleeping;

    /* Wait-free drop & VAD telemetry */
    LFM_ALIGN64 _Atomic uint64_t embd_tokens_produced;
    LFM_ALIGN64 _Atomic uint64_t ring_embd_drops;
    LFM_ALIGN64 _Atomic uint64_t enc_seq_resets;
    LFM_ALIGN64 _Atomic uint64_t ring_pcm_in_drops;
    LFM_ALIGN64 _Atomic uint64_t ring_codes_drops;

    LFM_ALIGN64 _Atomic uint32_t vad_state;
    LFM_ALIGN64 _Atomic uint32_t vad_last_rms_bits;
    LFM_ALIGN64 _Atomic uint32_t vad_noise_rms_bits;
    LFM_ALIGN64 _Atomic uint64_t vad_speech_starts;
    LFM_ALIGN64 _Atomic uint64_t vad_speech_ends;
    LFM_ALIGN64 _Atomic uint64_t vad_enc_flushes;
} lfm_rt_priv_t;

static lfm_status_t arena_mmap_alloc(lfm_arena_t *a, size_t bytes) {
    void *mem = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        memset(a, 0, sizeof(*a));
        return LFM_AUDIO_ERR_NOMEM;
    }
    a->base     = (uint8_t *)mem;
    a->cap      = bytes;
    a->offset   = 0U;
    a->owns_mem = true;
    return LFM_AUDIO_OK;
}

static void arena_mmap_free(lfm_arena_t *a) {
    if (!a) return;
    if (a->owns_mem && a->base && a->cap > 0U) {
        (void)munmap(a->base, a->cap);
    }
    a->base     = NULL;
    a->cap      = 0U;
    a->offset   = 0U;
    a->owns_mem = false;
}

static bool rt_verify_current_excludes_os(const lfm_cpu_governor_t *gov) {
    if (!gov || !gov->has_reserved_os_core) {
        return true;
    }
#if defined(__linux__)
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) {
        return false;
    }
    uint32_t lim = (CPU_SETSIZE < (int)LFM_CPU_MAX_LOGICAL)
                       ? (uint32_t)CPU_SETSIZE
                       : LFM_CPU_MAX_LOGICAL;
    for (uint32_t c = 0U; c < lim; ++c) {
        if (lfm_cpu_mask_test(&gov->reserved_sibling_mask, c) && CPU_ISSET((int)c, &cur)) {
            return false;
        }
    }
    return true;
#else
    return true;
#endif
}

static uint32_t rt_confine_worker_and_query_cpu(const lfm_cpu_governor_t *gov, uint32_t fallback_slot) {
    if (!gov || gov->max_compute_cores == 0U) {
        return UINT32_MAX;
    }

    (void)lfm_cpu_gov_confine_current_thread(gov);

#if defined(__linux__)
    int cpu = sched_getcpu();
    if (cpu >= 0 && lfm_cpu_mask_test(&gov->compute_logical_mask, (uint32_t)cpu)) {
        return (uint32_t)cpu;
    }
#endif
    return gov->compute_cores[fallback_slot % gov->max_compute_cores];
}

static void rt_publish_worker_affinity(lfm_rt_priv_t *rt, uint32_t fallback_slot,
                                       _Atomic uint32_t *core_out, _Atomic uint32_t *excl_out) {
    uint32_t assigned_core = rt_confine_worker_and_query_cpu(&rt->gov, fallback_slot);
    bool     excl          = rt_verify_current_excludes_os(&rt->gov);
    atomic_store_explicit(core_out, assigned_core, memory_order_release);
    atomic_store_explicit(excl_out, excl ? 1U : 0U, memory_order_release);
    atomic_fetch_add_explicit(&rt->workers_ready, 1U, memory_order_release);
}

static void rt_wait_adaptive(lfm_rt_pipeline_t     *rt_pipe,
                             _Atomic uint32_t      *wake_word,
                             _Atomic uint32_t      *sleep_flag,
                             const lfm_spsc_ring_t *watched_ring) {
    uint32_t observed = atomic_load_explicit(wake_word, memory_order_acquire);
    if (lfm_spsc_available(watched_ring) > 0U ||
        !atomic_load_explicit(&rt_pipe->running, memory_order_acquire)) {
        return;
    }

    uint64_t spin_ns = (uint64_t)rt_pipe->sched.spin_us * 1000ULL;
    if (spin_ns > 0ULL) {
        uint64_t deadline = monotonic_ns() + spin_ns;
        uint32_t iter = 0U;
        for (;;) {
            if (lfm_spsc_available(watched_ring) > 0U ||
                !atomic_load_explicit(&rt_pipe->running, memory_order_acquire) ||
                atomic_load_explicit(wake_word, memory_order_acquire) != observed) {
                return;
            }
            cpu_relax();
            if ((++iter & 63U) == 0U && monotonic_ns() >= deadline) {
                break;
            }
        }
    }

    observed = atomic_load_explicit(wake_word, memory_order_seq_cst);
    atomic_store_explicit(sleep_flag, 1U, memory_order_seq_cst);

    if (lfm_spsc_available(watched_ring) == 0U &&
        atomic_load_explicit(&rt_pipe->running, memory_order_seq_cst) &&
        atomic_load_explicit(wake_word, memory_order_seq_cst) == observed) {
        futex_wait_bounded(wake_word, observed, 5U);
    }

    atomic_store_explicit(sleep_flag, 0U, memory_order_release);
}

static void *worker_enc_fn(void *arg) {
    lfm_rt_priv_t     *rt      = (lfm_rt_priv_t *)arg;
    lfm_rt_pipeline_t *rt_pipe = rt->owner;

    rt_publish_worker_affinity(rt, 0U, &rt->enc_worker_core, &rt->enc_excludes_os);

    LFM_ALIGN64 float pcm_chunk[320];
    LFM_ALIGN64 float mel_frames[4 * LFM3_MEL_BINS];

    while (atomic_load_explicit(&rt_pipe->running, memory_order_acquire)) {
        uint32_t got = lfm_spsc_pop(&rt_pipe->ring_pcm_in, pcm_chunk, 320U);
        if (got == 0U) {
            rt_wait_adaptive(rt_pipe, &rt->wake_enc, &rt->enc_sleeping, &rt_pipe->ring_pcm_in);
            continue;
        }

        uint32_t n_mel = 0U;
        if (lfm_mel_push_pcm(&rt_pipe->mel, pcm_chunk, got, mel_frames, 4U, &n_mel) == LFM_AUDIO_OK &&
            n_mel > 0U && rt->has_weights && rt_pipe->enc.vtbl) {
            uint32_t n_tok = 0U;
            lfm_status_t enc_st = lfm_audio_enc_push_mel(&rt_pipe->enc, mel_frames, n_mel,
                                                         rt->enc_embd_scratch, 1U, &n_tok);
            if (enc_st == LFM_AUDIO_ERR_FULL) {
                atomic_fetch_add_explicit(&rt->enc_seq_resets, 1ULL, memory_order_relaxed);
                (void)lfm_audio_enc_reset(&rt_pipe->enc);
            } else if (enc_st == LFM_AUDIO_OK && n_tok > 0U) {
                (void)lfm_rt_push_audio_embd(rt_pipe, rt->enc_embd_scratch, n_tok);
            }
        }

        lfm_vad_result_t vres;
        if (lfm_vad_push_pcm(&rt->vad, pcm_chunk, got, &vres) == LFM_AUDIO_OK) {
            if (vres.speech_started) {
                atomic_fetch_add_explicit(&rt->vad_speech_starts, 1ULL, memory_order_relaxed);
            }
            if (vres.speech_ended) {
                atomic_fetch_add_explicit(&rt->vad_speech_ends, 1ULL, memory_order_relaxed);
                if (rt->vad_auto_flush && rt->has_weights && rt_pipe->enc.vtbl) {
                    uint32_t n_fl = 0U;
                    if (lfm_audio_enc_flush(&rt_pipe->enc, rt->enc_embd_scratch, 1U, &n_fl) == LFM_AUDIO_OK) {
                        atomic_fetch_add_explicit(&rt->vad_enc_flushes, 1ULL, memory_order_relaxed);
                        if (n_fl > 0U) {
                            (void)lfm_rt_push_audio_embd(rt_pipe, rt->enc_embd_scratch, n_fl);
                        }
                    }
                }
            }
            atomic_store_explicit(&rt->vad_state,          (uint32_t)vres.state,              memory_order_release);
            atomic_store_explicit(&rt->vad_last_rms_bits,  rt_f32_to_u32(vres.last_rms),      memory_order_relaxed);
            atomic_store_explicit(&rt->vad_noise_rms_bits, rt_f32_to_u32(vres.noise_floor_rms), memory_order_relaxed);
        }
    }

    return NULL;
}

static void *worker_voc_fn(void *arg) {
    lfm_rt_priv_t     *rt      = (lfm_rt_priv_t *)arg;
    lfm_rt_pipeline_t *rt_pipe = rt->owner;

    rt_publish_worker_affinity(rt, 1U, &rt->voc_worker_core, &rt->voc_excludes_os);

    uint16_t frame_codes[LFM3_FSQ_CODEBOOKS];

    while (atomic_load_explicit(&rt_pipe->running, memory_order_acquire)) {
        uint32_t got = lfm_spsc_pop(&rt_pipe->ring_codes, frame_codes, 1U);
        if (got == 0U) {
            rt_wait_adaptive(rt_pipe, &rt->wake_voc, &rt->voc_sleeping, &rt_pipe->ring_codes);
            continue;
        }

        if (rt->has_weights && rt_pipe->vocoder.priv && rt_pipe->vocoder.weights) {
            if (lfm_vocoder_decode_frames(&rt_pipe->vocoder, frame_codes, 1U,
                                          rt->voc_pcm_scratch) == LFM_AUDIO_OK) {
                uint32_t pushed = 0U;
                while (pushed < LFM3_CODEC_SAMPLES_PER_FRAME &&
                       atomic_load_explicit(&rt_pipe->running, memory_order_acquire)) {
                    uint32_t n = lfm_spsc_push(&rt_pipe->ring_pcm_out,
                                               rt->voc_pcm_scratch + pushed,
                                               LFM3_CODEC_SAMPLES_PER_FRAME - pushed);
                    if (n == 0U) {
                        cpu_relax();
                    } else {
                        pushed += n;
                    }
                }
            }
        }
    }

    return NULL;
}

static void rt_reset_telemetry_words(lfm_rt_priv_t *rt) {
    atomic_store_explicit(&rt->embd_tokens_produced, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&rt->ring_embd_drops,      0ULL, memory_order_relaxed);
    atomic_store_explicit(&rt->enc_seq_resets,       0ULL, memory_order_relaxed);
    atomic_store_explicit(&rt->ring_pcm_in_drops,    0ULL, memory_order_relaxed);
    atomic_store_explicit(&rt->ring_codes_drops,     0ULL, memory_order_relaxed);

    atomic_store_explicit(&rt->vad_state,          (uint32_t)LFM_VAD_SILENCE,        memory_order_relaxed);
    atomic_store_explicit(&rt->vad_last_rms_bits,  rt_f32_to_u32(0.0f),              memory_order_relaxed);
    atomic_store_explicit(&rt->vad_noise_rms_bits, rt_f32_to_u32(rt->vad.noise_rms), memory_order_relaxed);
    atomic_store_explicit(&rt->vad_speech_starts,  0ULL,                             memory_order_relaxed);
    atomic_store_explicit(&rt->vad_speech_ends,    0ULL,                             memory_order_relaxed);
    atomic_store_explicit(&rt->vad_enc_flushes,    0ULL,                             memory_order_relaxed);
}

lfm_status_t lfm_rt_pipeline_init(lfm_rt_pipeline_t        *rt_pipe,
                                  const lfm_dual_gguf_t    *weights,
                                  const lfm_rt_sched_cfg_t *sched) {
    if (!rt_pipe || !sched || sched->n_backbone_threads == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (weights && !weights->is_open) {
        return LFM_AUDIO_ERR_FORMAT;
    }

    memset(rt_pipe, 0, sizeof(*rt_pipe));
    rt_pipe->sched = *sched;
    atomic_init(&rt_pipe->running, false);

    lfm_status_t st;
    if ((st = arena_mmap_alloc(&rt_pipe->arena_enc,   LFM_RT_ARENA_ENC_BYTES))   != LFM_AUDIO_OK) goto fail;
    if ((st = arena_mmap_alloc(&rt_pipe->arena_bb,    LFM_RT_ARENA_BB_BYTES))    != LFM_AUDIO_OK) goto fail;
    if ((st = arena_mmap_alloc(&rt_pipe->arena_depth, LFM_RT_ARENA_DEPTH_BYTES)) != LFM_AUDIO_OK) goto fail;
    if ((st = arena_mmap_alloc(&rt_pipe->arena_voc,   LFM_RT_ARENA_VOC_BYTES))   != LFM_AUDIO_OK) goto fail;

    lfm_rt_priv_t *rt = (lfm_rt_priv_t *)lfm_arena_alloc(&rt_pipe->arena_bb,
                                                         sizeof(lfm_rt_priv_t), LFM_CACHE_LINE);
    if (!rt) { st = LFM_AUDIO_ERR_NOMEM; goto fail; }
    memset(rt, 0, sizeof(*rt));

    rt->owner          = rt_pipe;
    rt->has_weights    = (weights != NULL);
    rt->vad_auto_flush = true;
    (void)lfm_vad_init(&rt->vad, NULL);

    atomic_init(&rt->enc_worker_core, UINT32_MAX);
    atomic_init(&rt->voc_worker_core, UINT32_MAX);
    atomic_init(&rt->enc_excludes_os, 0U);
    atomic_init(&rt->voc_excludes_os, 0U);
    atomic_init(&rt->workers_ready,   0U);
    atomic_init(&rt->wake_enc,        0U);
    atomic_init(&rt->enc_sleeping,    0U);
    atomic_init(&rt->wake_voc,        0U);
    atomic_init(&rt->voc_sleeping,    0U);
    rt_reset_telemetry_words(rt);

    st = lfm_cpu_gov_discover(&rt->gov);
    if (st != LFM_AUDIO_OK) goto fail;
    rt_pipe->sched.n_backbone_threads =
        lfm_cpu_gov_clamp_threads(&rt->gov, sched->n_backbone_threads);

    rt->enc_embd_scratch = (float *)lfm_arena_alloc(
        &rt_pipe->arena_enc, LFM3_BACKBONE_DIM * sizeof(float), LFM_CACHE_LINE);
    rt->voc_pcm_scratch  = (float *)lfm_arena_alloc(
        &rt_pipe->arena_voc, LFM3_CODEC_SAMPLES_PER_FRAME * sizeof(float), LFM_CACHE_LINE);
    if (!rt->enc_embd_scratch || !rt->voc_pcm_scratch) {
        st = LFM_AUDIO_ERR_NOMEM;
        goto fail;
    }

    st = lfm_spsc_init(&rt_pipe->ring_pcm_in, &rt_pipe->arena_enc,
                       (uint32_t)sizeof(float), LFM_RT_RING_PCM_IN_CAP);
    if (st != LFM_AUDIO_OK) goto fail;

    st = lfm_spsc_init(&rt_pipe->ring_embd, &rt_pipe->arena_enc,
                       (uint32_t)(LFM3_BACKBONE_DIM * sizeof(float)), LFM_RT_RING_EMBD_CAP);
    if (st != LFM_AUDIO_OK) goto fail;

    st = lfm_spsc_init(&rt_pipe->ring_codes, &rt_pipe->arena_bb,
                       (uint32_t)(LFM3_FSQ_CODEBOOKS * sizeof(uint16_t)), LFM_RT_RING_CODES_CAP);
    if (st != LFM_AUDIO_OK) goto fail;

    st = lfm_spsc_init(&rt_pipe->ring_pcm_out, &rt_pipe->arena_voc,
                       (uint32_t)sizeof(float), LFM_RT_RING_PCM_OUT_CAP);
    if (st != LFM_AUDIO_OK) goto fail;

    st = lfm_mel_init(&rt_pipe->mel, &rt_pipe->arena_enc,
                      (float)LFM3_SAMPLE_RATE_IN, 0.0f, 8000.0f,
                      LFM3_MEL_LOG10_FLOOR, LFM3_MEL_NORM_OFFSET, LFM3_MEL_NORM_DIVISOR);
    if (st != LFM_AUDIO_OK) goto fail;

    st = lfm_istft_1280_init(&rt_pipe->vocoder.istft, &rt_pipe->arena_voc);
    if (st != LFM_AUDIO_OK) goto fail;

    st = lfm_fsm_init(&rt_pipe->fsm, LFM_MODE_S2S, LFM3_TOK_TEXT_END, 7U, LFM3_AUDIO_EOS_CODE);
    if (st != LFM_AUDIO_OK) goto fail;

    rt_pipe->runtime_priv = rt;
    return LFM_AUDIO_OK;

fail:
    arena_mmap_free(&rt_pipe->arena_voc);
    arena_mmap_free(&rt_pipe->arena_depth);
    arena_mmap_free(&rt_pipe->arena_bb);
    arena_mmap_free(&rt_pipe->arena_enc);
    memset(rt_pipe, 0, sizeof(*rt_pipe));
    return st;
}

void lfm_rt_pipeline_destroy(lfm_rt_pipeline_t *rt_pipe) {
    if (!rt_pipe) {
        return;
    }

    lfm_rt_pipeline_stop(rt_pipe);
    rt_pipe->runtime_priv = NULL;

    arena_mmap_free(&rt_pipe->arena_voc);
    arena_mmap_free(&rt_pipe->arena_depth);
    arena_mmap_free(&rt_pipe->arena_bb);
    arena_mmap_free(&rt_pipe->arena_enc);
    memset(rt_pipe, 0, sizeof(*rt_pipe));
}

lfm_status_t lfm_rt_pipeline_start(lfm_rt_pipeline_t *rt_pipe, lfm_audio_mode_t mode) {
    if (!rt_pipe || !rt_pipe->runtime_priv) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (atomic_load_explicit(&rt_pipe->running, memory_order_acquire)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_status_t st = lfm_fsm_init(&rt_pipe->fsm, mode, LFM3_TOK_TEXT_END, 7U, LFM3_AUDIO_EOS_CODE);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    lfm_rt_priv_t *rt = (lfm_rt_priv_t *)rt_pipe->runtime_priv;

    lfm_spsc_reset(&rt_pipe->ring_pcm_in);
    lfm_spsc_reset(&rt_pipe->ring_embd);
    lfm_spsc_reset(&rt_pipe->ring_codes);
    lfm_spsc_reset(&rt_pipe->ring_pcm_out);
    lfm_mel_reset(&rt_pipe->mel);
    lfm_istft_1280_reset(&rt_pipe->vocoder.istft);
    lfm_vad_reset(&rt->vad);
    if (rt_pipe->enc.vtbl)     (void)lfm_audio_enc_reset(&rt_pipe->enc);
    if (rt_pipe->vocoder.priv) lfm_vocoder_reset(&rt_pipe->vocoder);

    rt_reset_telemetry_words(rt);
    atomic_store_explicit(&rt->enc_worker_core, UINT32_MAX, memory_order_relaxed);
    atomic_store_explicit(&rt->voc_worker_core, UINT32_MAX, memory_order_relaxed);
    atomic_store_explicit(&rt->enc_excludes_os, 0U,         memory_order_relaxed);
    atomic_store_explicit(&rt->voc_excludes_os, 0U,         memory_order_relaxed);
    atomic_store_explicit(&rt->workers_ready,   0U,         memory_order_relaxed);
    atomic_store_explicit(&rt->enc_sleeping,    0U,         memory_order_relaxed);
    atomic_store_explicit(&rt->voc_sleeping,    0U,         memory_order_relaxed);
    atomic_store_explicit(&rt_pipe->running,    true,       memory_order_release);

    if (pthread_create(&rt->th_enc, NULL, worker_enc_fn, rt) != 0) {
        atomic_store_explicit(&rt_pipe->running, false, memory_order_release);
        return LFM_AUDIO_ERR_IO;
    }

    if (pthread_create(&rt->th_voc, NULL, worker_voc_fn, rt) != 0) {
        atomic_store_explicit(&rt_pipe->running, false, memory_order_release);
        rt_signal_worker(&rt->wake_enc, &rt->enc_sleeping);
        (void)pthread_join(rt->th_enc, NULL);
        return LFM_AUDIO_ERR_IO;
    }

    rt->workers_spawned = true;

    while (atomic_load_explicit(&rt->workers_ready, memory_order_acquire) < 2U) {
        cpu_relax();
    }

    return LFM_AUDIO_OK;
}

void lfm_rt_pipeline_stop(lfm_rt_pipeline_t *rt_pipe) {
    if (!rt_pipe || !rt_pipe->runtime_priv) {
        return;
    }

    lfm_rt_priv_t *rt = (lfm_rt_priv_t *)rt_pipe->runtime_priv;
    bool was_running  = atomic_exchange_explicit(&rt_pipe->running, false, memory_order_acq_rel);
    if (!was_running && !rt->workers_spawned) {
        return;
    }

    atomic_fetch_add_explicit(&rt->wake_enc, 1U, memory_order_seq_cst);
    atomic_fetch_add_explicit(&rt->wake_voc, 1U, memory_order_seq_cst);
    futex_wake_one(&rt->wake_enc);
    futex_wake_one(&rt->wake_voc);

    if (rt->workers_spawned) {
        (void)pthread_join(rt->th_enc, NULL);
        (void)pthread_join(rt->th_voc, NULL);
        rt->workers_spawned = false;
    }
}

uint32_t lfm_rt_on_mic_capture(lfm_rt_pipeline_t *rt_pipe,
                               const float *pcm_16k, uint32_t n_samples) {
    if (!rt_pipe || !pcm_16k || n_samples == 0U) {
        return 0U;
    }

    uint32_t pushed = lfm_spsc_push(&rt_pipe->ring_pcm_in, pcm_16k, n_samples);
    if (rt_pipe->runtime_priv) {
        lfm_rt_priv_t *rt = (lfm_rt_priv_t *)rt_pipe->runtime_priv;
        if (pushed < n_samples) {
            atomic_fetch_add_explicit(&rt->ring_pcm_in_drops, (uint64_t)(n_samples - pushed),
                                      memory_order_relaxed);
        }
        if (pushed > 0U) {
            rt_signal_worker(&rt->wake_enc, &rt->enc_sleeping);
        }
    }
    return pushed;
}

uint32_t lfm_rt_on_speaker_play(lfm_rt_pipeline_t *rt_pipe,
                                float *pcm_24k_out, uint32_t n_samples) {
    if (!rt_pipe || !pcm_24k_out || n_samples == 0U) {
        return 0U;
    }
    return lfm_spsc_pop(&rt_pipe->ring_pcm_out, pcm_24k_out, n_samples);
}

uint32_t lfm_rt_pop_audio_embd(lfm_rt_pipeline_t *rt_pipe,
                               float *out_embd_2048, uint32_t max_tokens) {
    if (!rt_pipe || !out_embd_2048 || max_tokens == 0U) {
        return 0U;
    }
    return lfm_spsc_pop(&rt_pipe->ring_embd, out_embd_2048, max_tokens);
}

uint32_t lfm_rt_push_audio_embd(lfm_rt_pipeline_t *rt_pipe,
                                const float *embd_2048, uint32_t n_tokens) {
    if (!rt_pipe || !embd_2048 || n_tokens == 0U) {
        return 0U;
    }

    uint32_t pushed = lfm_spsc_push(&rt_pipe->ring_embd, embd_2048, n_tokens);
    if (rt_pipe->runtime_priv) {
        lfm_rt_priv_t *rt = (lfm_rt_priv_t *)rt_pipe->runtime_priv;
        atomic_fetch_add_explicit(&rt->embd_tokens_produced, (uint64_t)n_tokens,
                                  memory_order_relaxed);
        if (pushed < n_tokens) {
            atomic_fetch_add_explicit(&rt->ring_embd_drops, (uint64_t)(n_tokens - pushed),
                                      memory_order_relaxed);
        }
    }
    return pushed;
}

uint32_t lfm_rt_push_audio_codes(lfm_rt_pipeline_t *rt_pipe,
                                 const uint16_t *codes_12, uint32_t n_frames) {
    if (!rt_pipe || !codes_12 || n_frames == 0U) {
        return 0U;
    }

    uint32_t pushed = lfm_spsc_push(&rt_pipe->ring_codes, codes_12, n_frames);
    if (rt_pipe->runtime_priv) {
        lfm_rt_priv_t *rt = (lfm_rt_priv_t *)rt_pipe->runtime_priv;
        if (pushed < n_frames) {
            atomic_fetch_add_explicit(&rt->ring_codes_drops, (uint64_t)(n_frames - pushed),
                                      memory_order_relaxed);
        }
        if (pushed > 0U) {
            rt_signal_worker(&rt->wake_voc, &rt->voc_sleeping);
        }
    }
    return pushed;
}

lfm_status_t lfm_rt_get_cpu_report(const lfm_rt_pipeline_t *rt_pipe,
                                   lfm_rt_cpu_report_t     *out_report) {
    if (!rt_pipe || !rt_pipe->runtime_priv || !out_report) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const lfm_rt_priv_t *rt = (const lfm_rt_priv_t *)rt_pipe->runtime_priv;
    out_report->n_phys_cores         = rt->gov.n_phys_cores;
    out_report->max_compute_cores    = rt->gov.max_compute_cores;
    out_report->reserved_os_core     = rt->gov.reserved_os_core;
    out_report->has_reserved_os_core = rt->gov.has_reserved_os_core;
    out_report->enc_worker_core      = atomic_load_u32_const(&rt->enc_worker_core, memory_order_acquire);
    out_report->voc_worker_core      = atomic_load_u32_const(&rt->voc_worker_core, memory_order_acquire);
    out_report->enc_excludes_os_core = atomic_load_u32_const(&rt->enc_excludes_os, memory_order_acquire) != 0U;
    out_report->voc_excludes_os_core = atomic_load_u32_const(&rt->voc_excludes_os, memory_order_acquire) != 0U;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_rt_bind_threadpool(lfm_rt_pipeline_t *rt_pipe, lfm_threadpool_t *tp) {
    if (!rt_pipe) return LFM_AUDIO_ERR_INVAL;
    if (rt_pipe->enc.priv) {
        lfm_status_t st = lfm_audio_enc_set_threadpool(&rt_pipe->enc, tp);
        if (st != LFM_AUDIO_OK) return st;
    }
    if (!tp || (rt_pipe->depth.weights != NULL && rt_pipe->depth.scratch != NULL)) {
        lfm_depth_set_threadpool(&rt_pipe->depth, tp);
    }
    if (rt_pipe->vocoder.priv) {
        lfm_status_t st = lfm_vocoder_set_threadpool(&rt_pipe->vocoder, tp);
        if (st != LFM_AUDIO_OK) return st;
    }
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_rt_get_telemetry(const lfm_rt_pipeline_t *rt_pipe,
                                  lfm_rt_telemetry_t      *out_telemetry) {
    if (!rt_pipe || !rt_pipe->runtime_priv || !out_telemetry) {
        return LFM_AUDIO_ERR_INVAL;
    }

    const lfm_rt_priv_t *rt = (const lfm_rt_priv_t *)rt_pipe->runtime_priv;
    out_telemetry->embd_tokens_produced = atomic_load_u64_const(&rt->embd_tokens_produced, memory_order_relaxed);
    out_telemetry->ring_embd_drops      = atomic_load_u64_const(&rt->ring_embd_drops,      memory_order_relaxed);
    out_telemetry->enc_seq_resets       = atomic_load_u64_const(&rt->enc_seq_resets,       memory_order_relaxed);
    out_telemetry->ring_pcm_in_drops    = atomic_load_u64_const(&rt->ring_pcm_in_drops,    memory_order_relaxed);
    out_telemetry->ring_codes_drops     = atomic_load_u64_const(&rt->ring_codes_drops,     memory_order_relaxed);

    out_telemetry->vad_state            = (lfm_vad_state_t)atomic_load_u32_const(&rt->vad_state, memory_order_acquire);
    out_telemetry->vad_speech_starts    = atomic_load_u64_const(&rt->vad_speech_starts, memory_order_relaxed);
    out_telemetry->vad_speech_ends      = atomic_load_u64_const(&rt->vad_speech_ends,   memory_order_relaxed);
    out_telemetry->vad_enc_flushes      = atomic_load_u64_const(&rt->vad_enc_flushes,   memory_order_relaxed);
    out_telemetry->vad_last_rms         = rt_u32_to_f32(atomic_load_u32_const(&rt->vad_last_rms_bits,  memory_order_relaxed));
    out_telemetry->vad_noise_rms        = rt_u32_to_f32(atomic_load_u32_const(&rt->vad_noise_rms_bits, memory_order_relaxed));
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_rt_set_vad_cfg(lfm_rt_pipeline_t   *rt_pipe,
                                const lfm_vad_cfg_t *cfg,
                                bool                 auto_flush_enc) {
    if (!rt_pipe || !rt_pipe->runtime_priv) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (atomic_load_explicit(&rt_pipe->running, memory_order_acquire)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_rt_priv_t *rt = (lfm_rt_priv_t *)rt_pipe->runtime_priv;
    lfm_status_t   st = lfm_vad_init(&rt->vad, cfg);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    rt->vad_auto_flush = auto_flush_enc;
    atomic_store_explicit(&rt->vad_state,          (uint32_t)LFM_VAD_SILENCE,        memory_order_relaxed);
    atomic_store_explicit(&rt->vad_noise_rms_bits, rt_f32_to_u32(rt->vad.noise_rms), memory_order_relaxed);
    return LFM_AUDIO_OK;
}
