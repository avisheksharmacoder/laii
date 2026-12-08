#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#include "lfm_rt_pipeline.h"
#include "tdd_harness.h"

static LFM_ALIGN64 uint8_t g_rt_arena[512 * 1024];

typedef struct {
    uint64_t seq;
    uint32_t tag;
    uint32_t crc;
} spsc_rec16_t;

typedef struct {
    uint32_t seq;
    uint32_t magic;
    float    samples[4];
} spsc_msg24_t;

static inline uint32_t make_crc(uint64_t seq, uint32_t tag) {
    return (uint32_t)((seq * 2654435761ULL) ^ (uint64_t)tag ^ 0xA5A55A5AULL);
}

/* --------------------------------------------------------------------------
 * Test 1: Cache-Line Isolation, Invalid Args, Full/Empty & uint32 Wraparound
 * -------------------------------------------------------------------------- */
TDD_TEST(test_spsc_cacheline_isolation_wraparound_and_bounds) {
    size_t off_head = offsetof(lfm_spsc_ring_t, head);
    size_t off_tail = offsetof(lfm_spsc_ring_t, tail);
    TDD_ASSERT(off_tail >= off_head + LFM_CACHE_LINE);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_rt_arena, sizeof(g_rt_arena));

    lfm_spsc_ring_t bad;
    TDD_ASSERT_EQ_INT(lfm_spsc_init(NULL, &arena, 16U, 8U),   LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&bad, NULL,   16U, 8U),   LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&bad, &arena, 0U,  8U),   LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&bad, &arena, 16U, 0U),   LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&bad, &arena, 16U, 1U),   LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&bad, &arena, 16U, 3U),   LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&bad, &arena, 16U, 100U), LFM_AUDIO_ERR_INVAL);

    uint8_t tiny_mem[32];
    lfm_arena_t tiny_arena;
    lfm_arena_init_buf(&tiny_arena, tiny_mem, sizeof(tiny_mem));
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&bad, &tiny_arena, 16U, 8U), LFM_AUDIO_ERR_NOMEM);

    lfm_spsc_ring_t ring;
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&ring, &arena, (uint32_t)sizeof(spsc_rec16_t), 8U), LFM_AUDIO_OK);
    TDD_ASSERT(((uintptr_t)ring.buf & 63U) == 0U);
    TDD_ASSERT_EQ_INT(ring.cap_mask, 7);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 0);

    spsc_rec16_t in[10], out[10];
    for (uint32_t i = 0U; i < 10U; ++i) {
        in[i] = (spsc_rec16_t){ .seq = i, .tag = 100U + i, .crc = make_crc(i, 100U + i) };
    }

    tdd_nomalloc_arm();

    TDD_ASSERT_EQ_INT(lfm_spsc_pop(&ring, out, 4U), 0);
    TDD_ASSERT_EQ_INT(lfm_spsc_push(&ring, in, 10U), 8);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 8);
    TDD_ASSERT_EQ_INT(lfm_spsc_push(&ring, in, 1U), 0);

    TDD_ASSERT_EQ_INT(lfm_spsc_pop(&ring, out, 3U), 3);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 5);
    for (uint32_t i = 0U; i < 3U; ++i) {
        TDD_ASSERT_EQ_INT(out[i].seq, i);
        TDD_ASSERT_EQ_INT(out[i].crc, make_crc(i, 100U + i));
    }

    spsc_rec16_t extra[3];
    for (uint32_t i = 0U; i < 3U; ++i) {
        uint64_t s = 8ULL + i;
        extra[i] = (spsc_rec16_t){ .seq = s, .tag = 200U + i, .crc = make_crc(s, 200U + i) };
    }
    TDD_ASSERT_EQ_INT(lfm_spsc_push(&ring, extra, 3U), 3);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 8);

    TDD_ASSERT_EQ_INT(lfm_spsc_pop(&ring, out, 10U), 8);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 0);
    for (uint32_t i = 0U; i < 8U; ++i) {
        uint64_t exp_seq = 3ULL + i;
        uint32_t exp_tag = (exp_seq < 8ULL) ? (uint32_t)(100ULL + exp_seq)
                                            : (uint32_t)(200ULL + (exp_seq - 8ULL));
        TDD_ASSERT_EQ_INT(out[i].seq, exp_seq);
        TDD_ASSERT_EQ_INT(out[i].tag, exp_tag);
        TDD_ASSERT_EQ_INT(out[i].crc, make_crc(exp_seq, exp_tag));
    }

    /* Whitebox uint32_t monotonic index wraparound (0xFFFFFFFC -> 0x0000001C) */
    atomic_store_explicit(&ring.head, 0xFFFFFFFCU, memory_order_relaxed);
    atomic_store_explicit(&ring.tail, 0xFFFFFFFCU, memory_order_relaxed);
    for (uint32_t step = 0U; step < 32U; step += 5U) {
        spsc_rec16_t batch_in[5], batch_out[5];
        for (uint32_t j = 0U; j < 5U; ++j) {
            uint64_t s = (uint64_t)(step + j);
            batch_in[j] = (spsc_rec16_t){ .seq = s, .tag = 777U, .crc = make_crc(s, 777U) };
        }
        TDD_ASSERT_EQ_INT(lfm_spsc_push(&ring, batch_in, 5U), 5);
        TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 5);
        TDD_ASSERT_EQ_INT(lfm_spsc_pop(&ring, batch_out, 5U), 5);
        TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 0);
        for (uint32_t j = 0U; j < 5U; ++j) {
            TDD_ASSERT_EQ_INT(batch_out[j].seq, step + j);
            TDD_ASSERT_EQ_INT(batch_out[j].crc, make_crc(step + j, 777U));
        }
    }

    TDD_ASSERT_EQ_INT(lfm_spsc_push(&ring, in, 4U), 4);
    lfm_spsc_reset(&ring);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 0);

    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
}

/* --------------------------------------------------------------------------
 * Test 2: Irregular Burst Push/Pop & Canary Protection on 12-Code FSQ Frames
 * -------------------------------------------------------------------------- */
TDD_TEST(test_spsc_burst_and_jitter_fifo_integrity) {
    typedef struct {
        uint16_t codes[LFM3_FSQ_CODEBOOKS];
    } fsq_frame_t;

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_rt_arena, sizeof(g_rt_arena));

    lfm_spsc_ring_t ring;
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&ring, &arena, (uint32_t)sizeof(fsq_frame_t), 64U), LFM_AUDIO_OK);

    const uint32_t push_pat[8] = {1U, 7U, 13U, 29U, 3U, 64U, 19U, 5U};
    const uint32_t pop_pat[7]  = {5U, 11U, 2U, 23U, 17U, 31U, 4U};

    const uint32_t TOTAL_FRAMES = 2000U;
    uint32_t pushed_seq = 0U;
    uint32_t popped_seq = 0U;
    uint32_t pi = 0U, ci = 0U;

    fsq_frame_t src_buf[64];
    fsq_frame_t dst_buf[65];
    const uint16_t CANARY = 0xBEEFU;
    for (uint32_t k = 0U; k < LFM3_FSQ_CODEBOOKS; ++k) dst_buf[64].codes[k] = CANARY;

    tdd_nomalloc_arm();
    while (popped_seq < TOTAL_FRAMES) {
        if (pushed_seq < TOTAL_FRAMES) {
            uint32_t want = push_pat[pi++ & 7U];
            uint32_t rem  = TOTAL_FRAMES - pushed_seq;
            if (want > rem) want = rem;
            for (uint32_t i = 0U; i < want; ++i) {
                uint32_t s = pushed_seq + i;
                for (uint32_t cb = 0U; cb < LFM3_FSQ_CODEBOOKS; ++cb) {
                    src_buf[i].codes[cb] = (uint16_t)((s * 13U + cb * 37U) & 0x07FFU);
                }
            }
            pushed_seq += lfm_spsc_push(&ring, src_buf, want);
        }

        uint32_t want_pop = pop_pat[ci++ % 7U];
        uint32_t got = lfm_spsc_pop(&ring, dst_buf, want_pop);
        for (uint32_t i = 0U; i < got; ++i) {
            uint32_t s = popped_seq + i;
            for (uint32_t cb = 0U; cb < LFM3_FSQ_CODEBOOKS; ++cb) {
                uint16_t exp = (uint16_t)((s * 13U + cb * 37U) & 0x07FFU);
                TDD_ASSERT_EQ_INT(dst_buf[i].codes[cb], exp);
            }
        }
        popped_seq += got;
    }
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring), 0);

    for (uint32_t k = 0U; k < LFM3_FSQ_CODEBOOKS; ++k) {
        TDD_ASSERT_EQ_INT(dst_buf[64].codes[k], CANARY);
    }
}

/* --------------------------------------------------------------------------
 * Test 3: TSan Full-Duplex 200,000-Item Mixed-Burst Stress + Zero Malloc
 * -------------------------------------------------------------------------- */
typedef struct {
    lfm_spsc_ring_t  *ring;
    uint32_t          total_items;
    _Atomic uint32_t *ready_cnt;
    _Atomic uint32_t *go_flag;
    _Atomic uint32_t *done_cnt;
    bool              error;
} tsan_stress_arg_t;

static void *tsan_producer_fn(void *arg) {
    tsan_stress_arg_t *a = (tsan_stress_arg_t *)arg;
    atomic_fetch_add_explicit(a->ready_cnt, 1U, memory_order_release);
    while (!atomic_load_explicit(a->go_flag, memory_order_acquire)) {
#if defined(__linux__)
        sched_yield();
#endif
    }

    spsc_msg24_t burst[17];
    uint32_t seq  = 0U;
    uint32_t step = 0U;
    while (seq < a->total_items) {
        uint32_t want = 1U + (step++ % 17U);
        uint32_t rem  = a->total_items - seq;
        if (want > rem) want = rem;

        for (uint32_t i = 0U; i < want; ++i) {
            uint32_t s = seq + i;
            burst[i].seq        = s;
            burst[i].magic      = s ^ 0x5A5AA5A5U;
            burst[i].samples[0] = (float)(s & 0xFFU) * 0.25f;
            burst[i].samples[1] = (float)((s >> 3) & 0xFFU) * -0.5f;
            burst[i].samples[2] = (float)(s % 97U);
            burst[i].samples[3] = (float)(s % 13U) * 0.125f;
        }

        uint32_t pushed = lfm_spsc_push(a->ring, burst, want);
        if (pushed == 0U) {
#if defined(__linux__)
            sched_yield();
#endif
        } else {
            seq += pushed;
        }
    }

    atomic_fetch_add_explicit(a->done_cnt, 1U, memory_order_release);
    return NULL;
}

static void *tsan_consumer_fn(void *arg) {
    tsan_stress_arg_t *a = (tsan_stress_arg_t *)arg;
    atomic_fetch_add_explicit(a->ready_cnt, 1U, memory_order_release);
    while (!atomic_load_explicit(a->go_flag, memory_order_acquire)) {
#if defined(__linux__)
        sched_yield();
#endif
    }

    spsc_msg24_t burst[13];
    uint32_t seq  = 0U;
    uint32_t step = 0U;
    while (seq < a->total_items) {
        uint32_t want = 1U + (step++ % 13U);
        uint32_t rem  = a->total_items - seq;
        if (want > rem) want = rem;

        uint32_t got = lfm_spsc_pop(a->ring, burst, want);
        if (got == 0U) {
#if defined(__linux__)
            sched_yield();
#endif
            continue;
        }

        for (uint32_t i = 0U; i < got; ++i) {
            uint32_t s = seq + i;
            if (burst[i].seq != s ||
                burst[i].magic != (s ^ 0x5A5AA5A5U) ||
                burst[i].samples[0] != (float)(s & 0xFFU) * 0.25f ||
                burst[i].samples[1] != (float)((s >> 3) & 0xFFU) * -0.5f ||
                burst[i].samples[2] != (float)(s % 97U) ||
                burst[i].samples[3] != (float)(s % 13U) * 0.125f) {
                a->error = true;
                atomic_fetch_add_explicit(a->done_cnt, 1U, memory_order_release);
                return NULL;
            }
        }
        seq += got;
    }

    atomic_fetch_add_explicit(a->done_cnt, 1U, memory_order_release);
    return NULL;
}

TDD_TEST(test_spsc_tsan_stress_200k_mixed_bursts) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_rt_arena, sizeof(g_rt_arena));

    lfm_spsc_ring_t ring_up, ring_dn;
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&ring_up, &arena, (uint32_t)sizeof(spsc_msg24_t), 64U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_spsc_init(&ring_dn, &arena, (uint32_t)sizeof(spsc_msg24_t), 64U), LFM_AUDIO_OK);

    _Atomic uint32_t ready_cnt = 0U;
    _Atomic uint32_t go_flag   = 0U;
    _Atomic uint32_t done_cnt  = 0U;

    const uint32_t ITEMS = 100000U;
    tsan_stress_arg_t p_up = { &ring_up, ITEMS, &ready_cnt, &go_flag, &done_cnt, false };
    tsan_stress_arg_t c_up = { &ring_up, ITEMS, &ready_cnt, &go_flag, &done_cnt, false };
    tsan_stress_arg_t p_dn = { &ring_dn, ITEMS, &ready_cnt, &go_flag, &done_cnt, false };
    tsan_stress_arg_t c_dn = { &ring_dn, ITEMS, &ready_cnt, &go_flag, &done_cnt, false };

    pthread_t th[4];
    TDD_ASSERT_EQ_INT(pthread_create(&th[0], NULL, tsan_producer_fn, &p_up), 0);
    TDD_ASSERT_EQ_INT(pthread_create(&th[1], NULL, tsan_consumer_fn, &c_up), 0);
    TDD_ASSERT_EQ_INT(pthread_create(&th[2], NULL, tsan_producer_fn, &p_dn), 0);
    TDD_ASSERT_EQ_INT(pthread_create(&th[3], NULL, tsan_consumer_fn, &c_dn), 0);

    while (atomic_load_explicit(&ready_cnt, memory_order_acquire) < 4U) {
#if defined(__linux__)
        sched_yield();
#endif
    }

    tdd_nomalloc_arm();
    atomic_store_explicit(&go_flag, 1U, memory_order_release);

    while (atomic_load_explicit(&done_cnt, memory_order_acquire) < 4U) {
#if defined(__linux__)
        sched_yield();
#endif
    }
    uint64_t heap_calls = tdd_nomalloc_disarm_and_count();

    for (int i = 0; i < 4; ++i) {
        pthread_join(th[i], NULL);
    }

    TDD_ASSERT(!c_up.error);
    TDD_ASSERT(!c_dn.error);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring_up), 0);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&ring_dn), 0);
    TDD_ASSERT_EQ_INT(heap_calls, 0);
}

/* --------------------------------------------------------------------------
 * Test 4: CPU ISA Capability Detection & Thread Core Affinity Pinning
 * -------------------------------------------------------------------------- */
TDD_TEST(test_cpu_isa_caps_and_thread_affinity_pinning) {
    TDD_ASSERT_EQ_INT(lfm_rt_detect_caps(NULL), LFM_AUDIO_ERR_INVAL);

    lfm_cpu_caps_t caps;
    memset(&caps, 0xAA, sizeof(caps));

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_rt_detect_caps(&caps), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

#if defined(__x86_64__) || defined(_M_X64)
    TDD_ASSERT(!caps.has_neon);
    TDD_ASSERT(!caps.has_fp16);
    TDD_ASSERT(!caps.has_dotprod);
    TDD_ASSERT(!caps.has_i8mm);
#if defined(__AVX2__)
    TDD_ASSERT(caps.has_avx2);
#endif
#if defined(__FMA__)
    TDD_ASSERT(caps.has_fma);
#endif
#if defined(__F16C__)
    TDD_ASSERT(caps.has_f16c);
#endif
#elif defined(__aarch64__)
    TDD_ASSERT(!caps.has_avx2);
    TDD_ASSERT(!caps.has_fma);
    TDD_ASSERT(!caps.has_f16c);
    TDD_ASSERT(!caps.has_avx_vnni);
    TDD_ASSERT(caps.has_neon);
#endif

#if defined(__linux__)
    cpu_set_t orig_set, cur_set;
    CPU_ZERO(&orig_set);
    CPU_ZERO(&cur_set);
    TDD_ASSERT_EQ_INT(sched_getaffinity(0, sizeof(orig_set), &orig_set), 0);

    uint32_t target_core = 0U;
    bool found_core = false;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &orig_set)) {
            target_core = (uint32_t)c;
            found_core  = true;
            break;
        }
    }
    TDD_ASSERT(found_core);

    tdd_nomalloc_arm();
    lfm_status_t st_ok  = lfm_rt_pin_current_thread(target_core);
    int          ga_rc  = sched_getaffinity(0, sizeof(cur_set), &cur_set);
    lfm_status_t st_bad = lfm_rt_pin_current_thread(999999U);
    uint64_t     hits   = tdd_nomalloc_disarm_and_count();

    (void)sched_setaffinity(0, sizeof(orig_set), &orig_set);

    TDD_ASSERT_EQ_INT(st_ok,  LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(ga_rc,  0);
    TDD_ASSERT_EQ_INT(CPU_COUNT(&cur_set), 1);
    TDD_ASSERT(CPU_ISSET((int)target_core, &cur_set));
    TDD_ASSERT_EQ_INT(st_bad, LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(hits,   0);
#endif
}

/* --------------------------------------------------------------------------
 * Test 5: 4-Arena Zero-Malloc RT Pipeline Lifecycle & Lock-Free Audio I/O
 * -------------------------------------------------------------------------- */
static bool ranges_overlap(const uint8_t *a, size_t a_len,
                           const uint8_t *b, size_t b_len) {
    uintptr_t a0 = (uintptr_t)a, a1 = a0 + a_len;
    uintptr_t b0 = (uintptr_t)b, b1 = b0 + b_len;
    return (a0 < b1) && (b0 < a1);
}

TDD_TEST(test_rt_pipeline_4arena_lifecycle_and_zero_malloc_io) {
    lfm_rt_pipeline_t rt_pipe;
    memset(&rt_pipe, 0, sizeof(rt_pipe));

    lfm_rt_sched_cfg_t bad_sched = { .n_backbone_threads = 0U, .spin_us = 50U, .pin_prime_cores = false };
    lfm_rt_sched_cfg_t sched     = { .n_backbone_threads = 2U, .spin_us = 50U, .pin_prime_cores = false };

    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(NULL,     NULL, &sched),     LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, NULL),       LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &bad_sched), LFM_AUDIO_ERR_INVAL);

    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    const lfm_arena_t *arenas[4] = {
        &rt_pipe.arena_enc, &rt_pipe.arena_bb, &rt_pipe.arena_depth, &rt_pipe.arena_voc
    };
    for (int i = 0; i < 4; ++i) {
        TDD_ASSERT(arenas[i]->base != NULL);
        TDD_ASSERT(arenas[i]->cap  > 0U);
        TDD_ASSERT(((uintptr_t)arenas[i]->base & 63U) == 0U);
        for (int j = i + 1; j < 4; ++j) {
            TDD_ASSERT(!ranges_overlap(arenas[i]->base, arenas[i]->cap,
                                       arenas[j]->base, arenas[j]->cap));
        }
    }

    TDD_ASSERT(rt_pipe.ring_pcm_in.buf  != NULL && rt_pipe.ring_pcm_in.cap_mask  > 0U);
    TDD_ASSERT(rt_pipe.ring_embd.buf    != NULL && rt_pipe.ring_embd.cap_mask    > 0U);
    TDD_ASSERT(rt_pipe.ring_codes.buf   != NULL && rt_pipe.ring_codes.cap_mask   > 0U);
    TDD_ASSERT(rt_pipe.ring_pcm_out.buf != NULL && rt_pipe.ring_pcm_out.cap_mask > 0U);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&rt_pipe.ring_pcm_in),  0);
    TDD_ASSERT_EQ_INT(lfm_spsc_available(&rt_pipe.ring_pcm_out), 0);

    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_start(&rt_pipe, LFM_MODE_S2S), LFM_AUDIO_OK);
    TDD_ASSERT(atomic_load_explicit(&rt_pipe.running, memory_order_acquire));

    float mic_10ms[160];
    float spk_10ms[240];
    for (uint32_t i = 0U; i < 160U; ++i) {
        mic_10ms[i] = sinf(2.0f * 3.14159265f * 440.0f * (float)i / 16000.0f);
    }

    float seed_24k[240];
    for (uint32_t i = 0U; i < 240U; ++i) seed_24k[i] = (float)i * 0.001f;

    tdd_nomalloc_arm();

    uint32_t total_mic_accepted = 0U;
    for (uint32_t cb = 0U; cb < 100U; ++cb) {
        total_mic_accepted += lfm_rt_on_mic_capture(&rt_pipe, mic_10ms, 160U);

        uint32_t seeded = lfm_spsc_push(&rt_pipe.ring_pcm_out, seed_24k, 240U);
        uint32_t played = lfm_rt_on_speaker_play(&rt_pipe, spk_10ms, 240U);
        if (seeded == 240U) {
            TDD_ASSERT_EQ_INT(played, 240);
            TDD_ASSERT_NEAR(spk_10ms[0],   0.0f,   1e-6f);
            TDD_ASSERT_NEAR(spk_10ms[239], 0.239f, 1e-6f);
        }
    }

    uint64_t live_heap_calls = tdd_nomalloc_disarm_and_count();

    TDD_ASSERT(total_mic_accepted > 0U);
    TDD_ASSERT_EQ_INT(live_heap_calls, 0);

    lfm_rt_pipeline_stop(&rt_pipe);
    TDD_ASSERT(!atomic_load_explicit(&rt_pipe.running, memory_order_acquire));
    lfm_rt_pipeline_stop(&rt_pipe);

    lfm_rt_pipeline_destroy(&rt_pipe);
    lfm_rt_pipeline_destroy(&rt_pipe);
}

/* --------------------------------------------------------------------------
 * Test 6: ring_embd / ring_codes Drop Telemetry & MADV_WILLNEED Pre-Warm
 * -------------------------------------------------------------------------- */
TDD_TEST(test_rt_ring_embd_drop_telemetry_and_mmap_prewarm) {
    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 20U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    static float embd_tok[LFM3_BACKBONE_DIM];
    memset(embd_tok, 0, sizeof(embd_tok));
    embd_tok[0] = 1.0f;

    const uint32_t embd_cap  = rt_pipe.ring_embd.cap_mask + 1U;
    const uint32_t codes_cap = rt_pipe.ring_codes.cap_mask + 1U;
    uint16_t dummy_codes[LFM3_FSQ_CODEBOOKS] = {0};

    tdd_nomalloc_arm();

    for (uint32_t i = 0U; i < embd_cap; ++i) {
        TDD_ASSERT_EQ_INT(lfm_rt_push_audio_embd(&rt_pipe, embd_tok, 1U), 1);
    }
    for (uint32_t i = 0U; i < 5U; ++i) {
        TDD_ASSERT_EQ_INT(lfm_rt_push_audio_embd(&rt_pipe, embd_tok, 1U), 0);
    }

    for (uint32_t i = 0U; i < codes_cap; ++i) {
        TDD_ASSERT_EQ_INT(lfm_rt_push_audio_codes(&rt_pipe, dummy_codes, 1U), 1);
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
        TDD_ASSERT_EQ_INT(lfm_rt_push_audio_codes(&rt_pipe, dummy_codes, 1U), 0);
    }

    lfm_rt_telemetry_t tel;
    TDD_ASSERT_EQ_INT(lfm_rt_get_telemetry(&rt_pipe, &tel), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tel.embd_tokens_produced, (uint64_t)embd_cap + 5ULL);
    TDD_ASSERT_EQ_INT(tel.ring_embd_drops,      5ULL);
    TDD_ASSERT_EQ_INT(tel.ring_codes_drops,     3ULL);

    size_t warmed = 0U;
    TDD_ASSERT_EQ_INT(lfm_mmap_prewarm(rt_pipe.arena_enc.base, rt_pipe.arena_enc.cap,
                                       64U * 1024U, true, &warmed), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(warmed, 64U * 1024U);
    TDD_ASSERT_EQ_INT(lfm_mmap_prewarm(NULL, 4096U, 0U, true, &warmed), LFM_AUDIO_ERR_INVAL);

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);

    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_start(&rt_pipe, LFM_MODE_S2S), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_get_telemetry(&rt_pipe, &tel), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tel.embd_tokens_produced, 0ULL);
    TDD_ASSERT_EQ_INT(tel.ring_embd_drops,      0ULL);
    TDD_ASSERT_EQ_INT(tel.ring_codes_drops,     0ULL);
    TDD_ASSERT_EQ_INT(tel.ring_pcm_in_drops,    0ULL);
    TDD_ASSERT_EQ_INT(tel.enc_seq_resets,       0ULL);

    lfm_rt_pipeline_stop(&rt_pipe);
    lfm_rt_pipeline_destroy(&rt_pipe);
}

/* --------------------------------------------------------------------------
 * Test 7: Live Worker-1 VAD Endpoint Telemetry & Auto-Flush Under TSan
 * -------------------------------------------------------------------------- */
TDD_TEST(test_rt_pipeline_live_vad_endpoint_telemetry_tsan_zero_malloc) {
    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 30U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    lfm_vad_cfg_t vcfg;
    lfm_vad_default_cfg(&vcfg);
    vcfg.hangover_frames = 10U;
    TDD_ASSERT_EQ_INT(lfm_rt_set_vad_cfg(&rt_pipe, &vcfg, true), LFM_AUDIO_OK);

    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_start(&rt_pipe, LFM_MODE_S2S), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_set_vad_cfg(&rt_pipe, &vcfg, true), LFM_AUDIO_ERR_INVAL);

    const double two_pi = 6.28318530717958647692;
    static float speech_200ms[3200];
    static float quiet_200ms[3200];
    for (uint32_t i = 0U; i < 3200U; ++i) {
        speech_200ms[i] = 0.25f  * (float)sin(two_pi * 1000.0 * (double)i / 16000.0);
        quiet_200ms[i]  = 0.001f * (float)sin(two_pi *  400.0 * (double)i / 16000.0);
    }

    tdd_nomalloc_arm();

    for (uint32_t off = 0U; off < 3200U; off += 160U) {
        TDD_ASSERT_EQ_INT(lfm_rt_on_mic_capture(&rt_pipe, speech_200ms + off, 160U), 160);
    }
    for (uint32_t off = 0U; off < 3200U; off += 160U) {
        TDD_ASSERT_EQ_INT(lfm_rt_on_mic_capture(&rt_pipe, quiet_200ms + off, 160U), 160);
    }

    lfm_rt_telemetry_t tel = {0};
    for (uint32_t ms = 0U; ms < 250U; ++ms) {
        (void)lfm_rt_get_telemetry(&rt_pipe, &tel);
        if (lfm_spsc_available(&rt_pipe.ring_pcm_in) == 0U && tel.vad_speech_ends >= 1ULL) {
            break;
        }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        (void)nanosleep(&ts, NULL);
    }

    uint64_t hits = tdd_nomalloc_disarm_and_count();

    lfm_rt_pipeline_stop(&rt_pipe);
    lfm_rt_pipeline_destroy(&rt_pipe);

    TDD_ASSERT_EQ_INT(hits,                  0);
    TDD_ASSERT_EQ_INT(tel.vad_speech_starts, 1ULL);
    TDD_ASSERT_EQ_INT(tel.vad_speech_ends,   1ULL);
    TDD_ASSERT(tel.vad_state == LFM_VAD_SILENCE || tel.vad_state == LFM_VAD_SPEECH_END);
    TDD_ASSERT(tel.vad_noise_rms > 0.0f && tel.vad_noise_rms <= vcfg.max_noise_rms);
}

/* --------------------------------------------------------------------------
 * Test 8: Worker CPU Confinement Report & Threadpool Bind Contract
 * -------------------------------------------------------------------------- */
TDD_TEST(test_rt_cpu_report_and_worker_confinement) {
    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 20U, .pin_prime_cores = true };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_start(&rt_pipe, LFM_MODE_S2S), LFM_AUDIO_OK);

    lfm_rt_cpu_report_t rep;
    memset(&rep, 0, sizeof(rep));

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_rt_get_cpu_report(NULL,     &rep), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_rt_get_cpu_report(&rt_pipe, NULL), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_rt_get_cpu_report(&rt_pipe, &rep), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(NULL,    NULL), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(&rt_pipe, NULL), LFM_AUDIO_OK);
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    TDD_ASSERT_EQ_INT(hits, 0);
    TDD_ASSERT(rep.n_phys_cores >= 1U);
    TDD_ASSERT(rep.max_compute_cores >= 1U);
    if (rep.has_reserved_os_core) {
        TDD_ASSERT(rep.enc_excludes_os_core);
        TDD_ASSERT(rep.voc_excludes_os_core);
    }

    lfm_rt_pipeline_stop(&rt_pipe);
    lfm_rt_pipeline_destroy(&rt_pipe);
}

/* --------------------------------------------------------------------------
 * Test 9: lfm_rt_bind_threadpool Safely Binds/Detaches Depthformer & Parity
 * -------------------------------------------------------------------------- */
typedef struct {
    float bp_w[16 * 16];
    float bp_b[16];
    float mask_e[12 * 16];
    float depth_cb[12 * 16 * 16];
    float attn_norm[16];
    float wq[16 * 16];
    float wk[16 * 16];
    float wv[16 * 16];
    float wo[16 * 16];
    float ffn_norm[16];
    float wg[32 * 16];
    float wu[32 * 16];
    float wd[16 * 32];
    float final_norm[16];
    float lm_heads[12 * 16 * 16];
    float bb_cb[12 * 16 * 16];
    lfm_depth_layer_weights_t lw[1];
} rt_depth_fix_t;

static rt_depth_fix_t      g_rt_dfix;
static LFM_ALIGN64 uint8_t g_rt_tp_arena[256 * 1024];

static lfm_status_t init_rt_depth_fixture(lfm_depth_ctx_t *depth, lfm_arena_t *arena) {
    memset(&g_rt_dfix, 0, sizeof(g_rt_dfix));
    for (uint32_t d = 0U; d < 16U; ++d) {
        g_rt_dfix.bp_w[(size_t)d * 16U + d] = 1.0f;
        g_rt_dfix.attn_norm[d]              = 1.0f;
        g_rt_dfix.ffn_norm[d]               = 1.0f;
        g_rt_dfix.final_norm[d]             = 1.0f;
    }
    for (uint32_t cb = 0U; cb < 12U; ++cb) {
        for (uint32_t v = 0U; v < 16U; ++v) {
            g_rt_dfix.lm_heads[((size_t)cb * 16U + v) * 16U + 0U] =
                (v == cb + 1U) ? 4.0f : -1.0f;
            g_rt_dfix.depth_cb[((size_t)cb * 16U + v) * 16U + 1U] = 0.05f * (float)v;
        }
    }
    g_rt_dfix.lw[0] = (lfm_depth_layer_weights_t){
        .attn_norm_w = g_rt_dfix.attn_norm,
        .wq = g_rt_dfix.wq, .wk = g_rt_dfix.wk, .wv = g_rt_dfix.wv, .wo = g_rt_dfix.wo,
        .ffn_norm_w = g_rt_dfix.ffn_norm,
        .w_gate = g_rt_dfix.wg, .w_up = g_rt_dfix.wu, .w_down = g_rt_dfix.wd
    };

    lfm_depth_weights_t w = {
        .backbone_proj_w  = g_rt_dfix.bp_w,
        .backbone_proj_b  = g_rt_dfix.bp_b,
        .mask_embd        = g_rt_dfix.mask_e,
        .depth_cb_embd    = g_rt_dfix.depth_cb,
        .layers           = g_rt_dfix.lw,
        .final_norm_w     = g_rt_dfix.final_norm,
        .lm_heads         = g_rt_dfix.lm_heads,
        .backbone_cb_embd = g_rt_dfix.bb_cb
    };
    lfm_depth_cfg_t cfg = {
        .d_model = 16U, .ffn_dim = 32U, .backbone_dim = 16U,
        .n_layers = 1U, .n_heads = 2U, .n_kv_heads = 2U, .head_dim = 8U,
        .n_codebooks = 12U, .vocab_per_cb = 16U, .end_audio_code = 15U,
        .rms_eps = 1e-5f, .reveal_schedule = {4U, 4U, 4U}
    };
    return lfm_depth_init_raw(depth, arena, &w, &cfg);
}

TDD_TEST(test_rt_bind_threadpool_binds_and_detaches_depth_zero_malloc) {
    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = 2U, .spin_us = 20U, .pin_prime_cores = false };
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);

    lfm_arena_t tp_arena;
    lfm_arena_init_buf(&tp_arena, g_rt_tp_arena, sizeof(g_rt_tp_arena));
    lfm_threadpool_t tp;
    lfm_tp_cfg_t tp_cfg = {
        .n_threads = 2U, .spin_us = 20U, .pin_cores = false, .reserve_core0 = true
    };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &tp_arena, &tp_cfg), LFM_AUDIO_OK);

    /* Guard: uninitialized rt_pipe.depth must remain unbound when tp != NULL */
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(&rt_pipe, &tp), LFM_AUDIO_OK);
    TDD_ASSERT(rt_pipe.depth.tp == NULL);

    /* Initialize rt_pipe.depth inside its dedicated arena and verify 1T baseline */
    TDD_ASSERT_EQ_INT(init_rt_depth_fixture(&rt_pipe.depth, &rt_pipe.arena_depth), LFM_AUDIO_OK);
    TDD_ASSERT(rt_pipe.depth.tp == NULL);

    float h_bb[16] = { 1.0f };
    uint16_t codes_1t[12] = {0}, codes_mt[12] = {0};
    uint64_t r1 = 0x111ULL, r2 = 0x111ULL;
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&rt_pipe.depth, h_bb, 0.0f, &r1, codes_1t), LFM_AUDIO_OK);

    /* Bind shared pool via rt_pipe and execute MT Depthformer with zero heap allocs */
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(&rt_pipe, &tp), LFM_AUDIO_OK);
    TDD_ASSERT(rt_pipe.depth.tp == &tp);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&rt_pipe.depth, h_bb, 0.0f, &r2, codes_mt), LFM_AUDIO_OK);
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    TDD_ASSERT_EQ_INT(hits, 0);
    for (uint32_t cb = 0U; cb < 12U; ++cb) {
        TDD_ASSERT_EQ_INT(codes_mt[cb], codes_1t[cb]);
        TDD_ASSERT_EQ_INT(codes_mt[cb], cb + 1U);
    }

    /* Detach cleanly before pool teardown */
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(&rt_pipe, NULL), LFM_AUDIO_OK);
    TDD_ASSERT(rt_pipe.depth.tp == NULL);

    lfm_tp_destroy(&tp);
    lfm_rt_pipeline_destroy(&rt_pipe);
}

int main(void) {
    TDD_RUN(test_spsc_cacheline_isolation_wraparound_and_bounds);
    TDD_RUN(test_spsc_burst_and_jitter_fifo_integrity);
    TDD_RUN(test_spsc_tsan_stress_200k_mixed_bursts);
    TDD_RUN(test_cpu_isa_caps_and_thread_affinity_pinning);
    TDD_RUN(test_rt_pipeline_4arena_lifecycle_and_zero_malloc_io);
    TDD_RUN(test_rt_ring_embd_drop_telemetry_and_mmap_prewarm);
    TDD_RUN(test_rt_pipeline_live_vad_endpoint_telemetry_tsan_zero_malloc);
    TDD_RUN(test_rt_cpu_report_and_worker_confinement);
    TDD_RUN(test_rt_bind_threadpool_binds_and_detaches_depth_zero_malloc);
    return tdd_summary("Phase 5: Lock-Free RT Pipeline");
}
