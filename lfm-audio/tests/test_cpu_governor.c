#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <sched.h>
#endif

#include "lfm_cpu_governor.h"
#include "lfm_gguf_mmproj.h"
#include "lfm_rt_pipeline.h"
#include "tdd_harness.h"

static void write_sysfs_file(const char *path, const char *content) {
    FILE *f = fopen(path, "wb");
    if (f) {
        (void)fwrite(content, 1U, strlen(content), f);
        (void)fclose(f);
    }
}

TDD_TEST(test_gov_cpulist_parser_and_malformed_inputs) {
    lfm_cpu_mask_t m;

    TDD_ASSERT_EQ_INT(lfm_cpu_gov_parse_cpulist(NULL, &m), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_parse_cpulist("0", NULL), LFM_AUDIO_ERR_INVAL);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_parse_cpulist("", &m), LFM_AUDIO_ERR_FORMAT);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_parse_cpulist("3-1", &m), LFM_AUDIO_ERR_FORMAT);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_parse_cpulist("0,", &m), LFM_AUDIO_ERR_FORMAT);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_parse_cpulist("256", &m), LFM_AUDIO_ERR_FORMAT);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_parse_cpulist("0,abc", &m), LFM_AUDIO_ERR_FORMAT);

    TDD_ASSERT_EQ_INT(lfm_cpu_gov_parse_cpulist(" 0-1, 4, 6-7 \n", &m), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_cpu_mask_count(&m), 5);
    TDD_ASSERT(lfm_cpu_mask_test(&m, 0U));
    TDD_ASSERT(lfm_cpu_mask_test(&m, 1U));
    TDD_ASSERT(!lfm_cpu_mask_test(&m, 2U));
    TDD_ASSERT(lfm_cpu_mask_test(&m, 4U));
    TDD_ASSERT(lfm_cpu_mask_test(&m, 6U));
    TDD_ASSERT(lfm_cpu_mask_test(&m, 7U));
}

TDD_TEST(test_gov_smt_4c8t_homogeneous_dedup_and_core0_exclusion) {
    lfm_cpu_topo_entry_t entries[8];
    for (uint32_t c = 0U; c < 8U; ++c) {
        entries[c].logical_id = c;
        entries[c].capacity   = 1024U;
        lfm_cpu_mask_zero(&entries[c].core_siblings);
        uint32_t phys = c & 3U;
        lfm_cpu_mask_set(&entries[c].core_siblings, phys);
        lfm_cpu_mask_set(&entries[c].core_siblings, phys + 4U);
    }

    lfm_cpu_governor_t gov;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_build(&gov, entries, 8U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT_EQ_INT(gov.n_logical_avail, 8);
    TDD_ASSERT_EQ_INT(gov.n_phys_cores, 4);
    TDD_ASSERT_EQ_INT(gov.max_compute_cores, 3);
    TDD_ASSERT(!gov.is_heterogeneous);
    TDD_ASSERT(gov.has_reserved_os_core);
    TDD_ASSERT_EQ_INT(gov.reserved_os_core, 0);
    TDD_ASSERT(lfm_cpu_mask_test(&gov.reserved_sibling_mask, 0U));
    TDD_ASSERT(lfm_cpu_mask_test(&gov.reserved_sibling_mask, 4U));
    TDD_ASSERT(!lfm_cpu_mask_intersects(&gov.compute_logical_mask, &gov.reserved_sibling_mask));
    TDD_ASSERT_EQ_INT(gov.compute_cores[0], 1);
    TDD_ASSERT_EQ_INT(gov.compute_cores[1], 2);
    TDD_ASSERT_EQ_INT(gov.compute_cores[2], 3);

    TDD_ASSERT_EQ_INT(lfm_cpu_gov_clamp_threads(&gov, 0U), 3);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_clamp_threads(&gov, 2U), 2);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_clamp_threads(&gov, 8U), 3);
}

TDD_TEST(test_gov_heterogeneous_big_little_ranking_and_os_core) {
    /* Mobile 1+3+4 big.LITTLE (no SMT): Little 0..3 (cap 300), Big 4..6 (cap 750), Prime 7 (1024) */
    lfm_cpu_topo_entry_t entries[8];
    for (uint32_t c = 0U; c < 8U; ++c) {
        entries[c].logical_id = c;
        entries[c].capacity   = (c == 7U) ? 1024U : ((c >= 4U) ? 750U : 300U);
        lfm_cpu_mask_zero(&entries[c].core_siblings);
        lfm_cpu_mask_set(&entries[c].core_siblings, c);
    }

    lfm_cpu_governor_t gov;
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_build(&gov, entries, 8U), LFM_AUDIO_OK);
    TDD_ASSERT(gov.is_heterogeneous);
    TDD_ASSERT_EQ_INT(gov.n_phys_cores, 8);
    TDD_ASSERT_EQ_INT(gov.max_compute_cores, 7);
    TDD_ASSERT_EQ_INT(gov.reserved_os_core, 0);
    TDD_ASSERT_EQ_INT(gov.compute_cores[0], 7);
    TDD_ASSERT_EQ_INT(gov.compute_cores[1], 4);
    TDD_ASSERT_EQ_INT(gov.compute_cores[2], 5);
    TDD_ASSERT_EQ_INT(gov.compute_cores[3], 6);
    TDD_ASSERT_EQ_INT(gov.compute_cores[4], 1);
    TDD_ASSERT_EQ_INT(gov.compute_cores[5], 2);
    TDD_ASSERT_EQ_INT(gov.compute_cores[6], 3);

    /* Single-core fallback */
    lfm_cpu_topo_entry_t one = entries[0];
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_build(&gov, &one, 1U), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(gov.n_phys_cores, 1);
    TDD_ASSERT_EQ_INT(gov.max_compute_cores, 1);
    TDD_ASSERT(!gov.has_reserved_os_core);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_clamp_threads(&gov, 8U), 1);
}

TDD_TEST(test_gov_synthetic_sysfs_and_live_affinity_confinement) {
    char root[128];
    (void)snprintf(root, sizeof(root), "/tmp/lfm_gov_sysfs_%lu", (unsigned long)getpid());
    (void)mkdir(root, 0755);

    const uint32_t caps[4] = { 256U, 256U, 800U, 1024U };
    const char    *sibs[4] = { "0,2", "1", "0,2", "3" }; /* 0 & 2 share physical core */
    for (uint32_t c = 0U; c < 4U; ++c) {
        char dir[192], topo[224], fpath[256], cbuf[32];
        (void)snprintf(dir, sizeof(dir), "%s/cpu%u", root, c);
        (void)snprintf(topo, sizeof(topo), "%s/topology", dir);
        (void)mkdir(dir, 0755);
        (void)mkdir(topo, 0755);

        (void)snprintf(fpath, sizeof(fpath), "%s/cpu_capacity", dir);
        (void)snprintf(cbuf, sizeof(cbuf), "%u\n", caps[c]);
        write_sysfs_file(fpath, cbuf);

        (void)snprintf(fpath, sizeof(fpath), "%s/%s", topo,
                       (c % 2U == 0U) ? "core_cpus_list" : "thread_siblings_list");
        write_sysfs_file(fpath, sibs[c]);
    }

    lfm_cpu_mask_t allowed;
    lfm_cpu_mask_zero(&allowed);
    for (uint32_t c = 0U; c < 4U; ++c) lfm_cpu_mask_set(&allowed, c);

    lfm_cpu_governor_t gov;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_discover_sysfs(&gov, root, &allowed), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    TDD_ASSERT_EQ_INT(gov.n_phys_cores, 3);
    TDD_ASSERT_EQ_INT(gov.reserved_os_core, 1); /* min capacity 256 without merged big sib */
    TDD_ASSERT_EQ_INT(gov.max_compute_cores, 2);
    TDD_ASSERT_EQ_INT(gov.compute_cores[0], 3); /* cap=1024 sorted first */
    TDD_ASSERT_EQ_INT(gov.compute_cores[1], 0); /* cap=max(256,800)=800 sorted second */

    for (uint32_t c = 0U; c < 4U; ++c) {
        char fpath[256], dir[192], topo[224];
        (void)snprintf(dir, sizeof(dir), "%s/cpu%u", root, c);
        (void)snprintf(topo, sizeof(topo), "%s/topology", dir);
        (void)snprintf(fpath, sizeof(fpath), "%s/cpu_capacity", dir); (void)unlink(fpath);
        (void)snprintf(fpath, sizeof(fpath), "%s/core_cpus_list", topo); (void)unlink(fpath);
        (void)snprintf(fpath, sizeof(fpath), "%s/thread_siblings_list", topo); (void)unlink(fpath);
        (void)rmdir(topo);
        (void)rmdir(dir);
    }
    (void)rmdir(root);

    /* Live discovery + affinity confinement & restoration */
    lfm_cpu_governor_t live;
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_discover(&live), LFM_AUDIO_OK);
    TDD_ASSERT(live.n_phys_cores >= 1U);
    TDD_ASSERT(live.max_compute_cores >= 1U);

#if defined(__linux__)
    cpu_set_t orig;
    CPU_ZERO(&orig);
    TDD_ASSERT_EQ_INT(sched_getaffinity(0, sizeof(orig), &orig), 0);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_confine_current_thread(&live), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_pin_compute_slot(&live, 0U), LFM_AUDIO_OK);
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    if (live.has_reserved_os_core) {
        cpu_set_t cur;
        CPU_ZERO(&cur);
        TDD_ASSERT_EQ_INT(sched_getaffinity(0, sizeof(cur), &cur), 0);
        for (uint32_t c = 0U; c < LFM_CPU_MAX_LOGICAL && c < (uint32_t)CPU_SETSIZE; ++c) {
            if (lfm_cpu_mask_test(&live.reserved_sibling_mask, c)) {
                TDD_ASSERT(!CPU_ISSET(c, &cur));
            }
        }
    }

    (void)sched_setaffinity(0, sizeof(orig), &orig);
    TDD_ASSERT_EQ_INT(hits, 0);
#endif
}

/* --------------------------------------------------------------------------
 * Test 7: Dual-Worker Concurrent Shared Pool (No Pinning Livelock + TSan + 0 Malloc)
 * -------------------------------------------------------------------------- */
static LFM_ALIGN64 uint8_t g_gov_tp_arena[256 * 1024];

typedef struct {
    lfm_threadpool_t        *tp;
    const lfm_tensor_view_t *W;
    const float             *X;
    const float             *Y_ref;
    float                   *Y_out;
    uint32_t                 M;
    uint32_t                 iters;
    _Atomic uint32_t         errors;
    _Atomic uint32_t         os_core_violations;
} dual_gemm_arg_t;

static void *dual_gemm_thread_fn(void *arg) {
    dual_gemm_arg_t *a = (dual_gemm_arg_t *)arg;

    (void)lfm_cpu_gov_confine_current_thread(&a->tp->gov);

#if defined(__linux__)
    if (a->tp->gov.has_reserved_os_core) {
        cpu_set_t cur;
        CPU_ZERO(&cur);
        if (sched_getaffinity(0, sizeof(cur), &cur) != 0) {
            atomic_fetch_add_explicit(&a->os_core_violations, 1U, memory_order_relaxed);
        } else {
            for (uint32_t c = 0U; c < LFM_CPU_MAX_LOGICAL && c < (uint32_t)CPU_SETSIZE; ++c) {
                if (lfm_cpu_mask_test(&a->tp->gov.reserved_sibling_mask, c) &&
                    CPU_ISSET((int)c, &cur)) {
                    atomic_fetch_add_explicit(&a->os_core_violations, 1U, memory_order_relaxed);
                }
            }
        }
    }
#endif

    const size_t out_n = (size_t)a->M * (size_t)a->W->ne[1];
    for (uint32_t it = 0U; it < a->iters; ++it) {
        if (lfm_gemm_f32_weight_mt(a->tp, a->W, NULL, a->X, a->M, a->Y_out) != LFM_AUDIO_OK) {
            atomic_fetch_add_explicit(&a->errors, 1U, memory_order_relaxed);
            break;
        }
        if (tdd_max_abs_diff(a->Y_ref, a->Y_out, out_n) != 0.0f) {
            atomic_fetch_add_explicit(&a->errors, 1U, memory_order_relaxed);
            break;
        }
    }
    return NULL;
}

static float g_dw_w[256 * 256];
static float g_dw_x[6 * 256];
static float g_dw_yref[6 * 256];
static float g_dw_ya[6 * 256];
static float g_dw_yb[6 * 256];

TDD_TEST(test_dual_worker_shared_pool_no_livelock_tsan_zero_malloc) {
    const uint32_t ROWS = 256U, COLS = 256U, M = 6U;
    for (uint32_t i = 0U; i < ROWS * COLS; ++i) g_dw_w[i] = (float)((int)(i % 19U) - 9) * 0.02f;
    for (uint32_t i = 0U; i < M * COLS; ++i)    g_dw_x[i] = (float)((int)(i % 13U) - 6) * 0.05f;

    lfm_tensor_view_t W = lfm_tensor_wrap_f32(g_dw_w, ROWS, COLS);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&W, NULL, g_dw_x, M, g_dw_yref), LFM_AUDIO_OK);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_gov_tp_arena, sizeof(g_gov_tp_arena));

    lfm_tp_cfg_t tpcfg = {
        .n_threads = 0U, .spin_us = 30U, .pin_cores = false, .reserve_core0 = true
    };
    lfm_threadpool_t tp;
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &tpcfg), LFM_AUDIO_OK);

    lfm_rt_sched_cfg_t sched = { .n_backbone_threads = tp.n_threads, .spin_us = 30U, .pin_prime_cores = true };
    lfm_rt_pipeline_t rt_pipe;
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_init(&rt_pipe, NULL, &sched), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_bind_threadpool(&rt_pipe, &tp), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_rt_pipeline_start(&rt_pipe, LFM_MODE_S2S), LFM_AUDIO_OK);

    dual_gemm_arg_t arg_a = {
        .tp = &tp, .W = &W, .X = g_dw_x, .Y_ref = g_dw_yref, .Y_out = g_dw_ya,
        .M = M, .iters = 60U
    };
    dual_gemm_arg_t arg_b = {
        .tp = &tp, .W = &W, .X = g_dw_x, .Y_ref = g_dw_yref, .Y_out = g_dw_yb,
        .M = M, .iters = 60U
    };
    atomic_init(&arg_a.errors, 0U); atomic_init(&arg_a.os_core_violations, 0U);
    atomic_init(&arg_b.errors, 0U); atomic_init(&arg_b.os_core_violations, 0U);

    pthread_t ta, tb;
    TDD_ASSERT_EQ_INT(pthread_create(&ta, NULL, dual_gemm_thread_fn, &arg_a), 0);
    TDD_ASSERT_EQ_INT(pthread_create(&tb, NULL, dual_gemm_thread_fn, &arg_b), 0);
    TDD_ASSERT_EQ_INT(pthread_join(ta, NULL), 0);
    TDD_ASSERT_EQ_INT(pthread_join(tb, NULL), 0);

    tdd_nomalloc_arm();
    lfm_status_t st_z = lfm_gemm_f32_weight_mt(&tp, &W, NULL, g_dw_x, M, g_dw_ya);
    uint64_t     hits = tdd_nomalloc_disarm_and_count();

    lfm_rt_pipeline_stop(&rt_pipe);
    (void)lfm_rt_bind_threadpool(&rt_pipe, NULL);
    lfm_rt_pipeline_destroy(&rt_pipe);
    lfm_tp_destroy(&tp);

    TDD_ASSERT_EQ_INT(st_z, LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(hits, 0);
    TDD_ASSERT_EQ_INT(atomic_load(&arg_a.errors),             0);
    TDD_ASSERT_EQ_INT(atomic_load(&arg_b.errors),             0);
    TDD_ASSERT_EQ_INT(atomic_load(&arg_a.os_core_violations), 0);
    TDD_ASSERT_EQ_INT(atomic_load(&arg_b.os_core_violations), 0);
}

/* --------------------------------------------------------------------------
 * Test 8: Forced Caller Bounded-Spin -> FUTEX_WAIT_PRIVATE Wake Path
 * -------------------------------------------------------------------------- */
typedef struct {
    uint32_t *out;
} slow_worker_ctx_t;

static void slow_bg_worker_fn(void *arg, uint32_t tid, uint32_t start, uint32_t end) {
    slow_worker_ctx_t *sc = (slow_worker_ctx_t *)arg;
    if (tid == 1U) {
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 400000L };
        (void)nanosleep(&ts, NULL);
    }
    for (uint32_t i = start; i < end; ++i) {
        sc->out[i] = i + 1U;
    }
}

TDD_TEST(test_caller_bounded_spin_then_futex_wake_tsan_zero_malloc) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_gov_tp_arena, sizeof(g_gov_tp_arena));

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
    TDD_RUN(test_gov_cpulist_parser_and_malformed_inputs);
    TDD_RUN(test_gov_smt_4c8t_homogeneous_dedup_and_core0_exclusion);
    TDD_RUN(test_gov_heterogeneous_big_little_ranking_and_os_core);
    TDD_RUN(test_gov_synthetic_sysfs_and_live_affinity_confinement);
    TDD_RUN(test_dual_worker_shared_pool_no_livelock_tsan_zero_malloc);
    TDD_RUN(test_caller_bounded_spin_then_futex_wake_tsan_zero_malloc);
    return tdd_summary("Hardware CPU Governor & Concurrent Pool");
}
