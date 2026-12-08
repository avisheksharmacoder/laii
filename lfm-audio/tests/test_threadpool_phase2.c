#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "lfm_threadpool.h"
#include "tdd_harness.h"

static LFM_ALIGN64 uint8_t g_tp2_arena[256 * 1024];

typedef struct {
    uint32_t         *visits;
    uint32_t          grain;
    _Atomic uint32_t  align_errors;
} part_ctx_t;

static void part_worker_fn(void *arg, uint32_t tid, uint32_t start, uint32_t end) {
    (void)tid;
    part_ctx_t *pc = (part_ctx_t *)arg;
    if ((start % pc->grain) != 0U) {
        atomic_fetch_add_explicit(&pc->align_errors, 1U, memory_order_relaxed);
    }
    for (uint32_t i = start; i < end; ++i) {
        pc->visits[i] += 1U;
    }
}

TDD_TEST(test_tp_n_minus_1_and_exhaustive_grain_partitioning) {
    TDD_ASSERT(lfm_tp_default_threads() >= 1U);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_tp2_arena, sizeof(g_tp2_arena));
    lfm_threadpool_t tp;

    lfm_tp_cfg_t bad_cfg = { .n_threads = LFM_TP_MAX_THREADS + 1U };
    TDD_ASSERT_EQ_INT(lfm_tp_init(NULL, &arena, NULL),     LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp,  NULL,   NULL),     LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp,  &arena, &bad_cfg), LFM_AUDIO_ERR_INVAL);

    const uint32_t thread_counts[3] = { 1U, 3U, 4U };
    const uint32_t sizes[4]         = { 1U, 3U, 256U, 1009U };
    const uint32_t grains[3]        = { 1U, 4U, 16U };
    static uint32_t visits[1024];

    for (int ti = 0; ti < 3; ++ti) {
        lfm_arena_reset(&arena);
        lfm_tp_cfg_t cfg = {
            .n_threads = thread_counts[ti], .spin_us = 30U,
            .pin_cores = true, .reserve_core0 = true
        };
        TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &cfg), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(tp.n_threads, lfm_cpu_gov_clamp_threads(&tp.gov, thread_counts[ti]));

        tdd_nomalloc_arm();
        for (int si = 0; si < 4; ++si) {
            for (int gi = 0; gi < 3; ++gi) {
                uint32_t n = sizes[si];
                uint32_t g = grains[gi];
                memset(visits, 0, (size_t)n * sizeof(uint32_t));
                part_ctx_t pc = { .visits = visits, .grain = g };
                atomic_init(&pc.align_errors, 0U);

                TDD_ASSERT_EQ_INT(lfm_tp_parallel_for(&tp, n, g, part_worker_fn, &pc), LFM_AUDIO_OK);
                TDD_ASSERT_EQ_INT(atomic_load(&pc.align_errors), 0);
                for (uint32_t k = 0U; k < n; ++k) {
                    TDD_ASSERT_EQ_INT(visits[k], 1);
                }
            }
        }
        uint64_t hits = tdd_nomalloc_disarm_and_count();
        lfm_tp_destroy(&tp);
        lfm_tp_destroy(&tp);
        TDD_ASSERT_EQ_INT(hits, 0);
    }
}

typedef struct {
    uint64_t *arr;
    uint64_t  gen;
} stress_ctx_t;

static void stress_worker_fn(void *arg, uint32_t tid, uint32_t start, uint32_t end) {
    (void)tid;
    stress_ctx_t *sc = (stress_ctx_t *)arg;
    for (uint32_t i = start; i < end; ++i) {
        sc->arr[i] = (uint64_t)i * 31ULL + sc->gen;
    }
}

TDD_TEST(test_tp_tsan_2000_dispatches_spin_and_futex_zero_malloc) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_tp2_arena, sizeof(g_tp2_arena));

    lfm_tp_cfg_t cfg = {
        .n_threads = 4U, .spin_us = 25U, .pin_cores = false, .reserve_core0 = true
    };
    lfm_threadpool_t tp;
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &cfg), LFM_AUDIO_OK);

    static uint64_t data[512];
    tdd_nomalloc_arm();

    for (uint64_t g = 1ULL; g <= 2000ULL; ++g) {
        if (g == 500ULL || g == 1000ULL || g == 1500ULL) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 2000000L };
            (void)nanosleep(&ts, NULL);
        }
        stress_ctx_t sc = { .arr = data, .gen = g };
        TDD_ASSERT_EQ_INT(lfm_tp_parallel_for(&tp, 512U, 16U, stress_worker_fn, &sc), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(data[0],   g);
        TDD_ASSERT_EQ_INT(data[255], 255ULL * 31ULL + g);
        TDD_ASSERT_EQ_INT(data[511], 511ULL * 31ULL + g);
    }

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    lfm_tp_destroy(&tp);
    TDD_ASSERT_EQ_INT(hits, 0);
}

typedef struct {
    uint32_t *out;
} slow_worker_ctx_t;

static void slow_bg_worker_fn(void *arg, uint32_t tid, uint32_t start, uint32_t end) {
    slow_worker_ctx_t *sc = (slow_worker_ctx_t *)arg;
    if (tid == 1U) {
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 400000L }; /* 400 us */
        (void)nanosleep(&ts, NULL);
    }
    for (uint32_t i = start; i < end; ++i) {
        sc->out[i] = i + 1U;
    }
}

TDD_TEST(test_caller_bounded_spin_then_futex_wake_tsan_zero_malloc) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_tp2_arena, sizeof(g_tp2_arena));

    lfm_tp_cfg_t tpcfg = {
        .n_threads = 0U, .spin_us = 15U, .pin_cores = false, .reserve_core0 = true
    };
    lfm_threadpool_t tp;
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &tpcfg), LFM_AUDIO_OK);

    static uint32_t out_buf[128];
    slow_worker_ctx_t sc = { .out = out_buf };

    tdd_nomalloc_arm();
    for (int rep = 0; rep < 8; ++rep) {
        memset(out_buf, 0, sizeof(out_buf));
        TDD_ASSERT_EQ_INT(lfm_tp_parallel_for(&tp, 128U, 16U, slow_bg_worker_fn, &sc), LFM_AUDIO_OK);
        for (uint32_t i = 0U; i < 128U; ++i) {
            TDD_ASSERT_EQ_INT(out_buf[i], i + 1U);
        }
    }
    uint64_t hits = tdd_nomalloc_disarm_and_count();
    lfm_tp_destroy(&tp);
    TDD_ASSERT_EQ_INT(hits, 0);
}

int main(void) {
    TDD_RUN(test_tp_n_minus_1_and_exhaustive_grain_partitioning);
    TDD_RUN(test_tp_tsan_2000_dispatches_spin_and_futex_zero_malloc);
    TDD_RUN(test_caller_bounded_spin_then_futex_wake_tsan_zero_malloc);
    return tdd_summary("Spin-Futex ThreadPool (Phase 2.2)");
}
