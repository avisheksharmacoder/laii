#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "lfm_threadpool.h"

#include <limits.h>
#include <pthread.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#endif

_Static_assert(sizeof(_Atomic uint32_t) == sizeof(uint32_t),
               "Linux futex requires 32-bit atomic word");

struct lfm_tp_worker {
    LFM_ALIGN64 lfm_threadpool_t *tp;
    pthread_t                     thread;
    uint32_t                      tid;     /* 1 .. n_threads - 1 */
    uint32_t                      core_id; /* Compute core assigned by governor */
    bool                          spawned;
};

/* --------------------------------------------------------------------------
 * Low-Level Helpers (Relax, Clock, Futex, Caller Affinity Save/Restore)
 * -------------------------------------------------------------------------- */

static inline void tp_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

static inline uint64_t tp_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void tp_futex_wake_all(_Atomic uint32_t *word) {
#if defined(__linux__) && defined(SYS_futex)
    (void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#else
    (void)word;
#endif
}

static inline void tp_futex_wake_one(_Atomic uint32_t *word) {
#if defined(__linux__) && defined(SYS_futex)
    (void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
#else
    (void)word;
#endif
}

static inline void tp_futex_wait_bounded(_Atomic uint32_t *word, uint32_t expected, uint32_t timeout_ms) {
#if defined(__linux__) && defined(SYS_futex)
    struct timespec ts;
    ts.tv_sec  = (time_t)(timeout_ms / 1000U);
    ts.tv_nsec = (long)((timeout_ms % 1000U) * 1000000U);
    (void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAIT_PRIVATE, expected, &ts, NULL, 0);
#else
    (void)word;
    (void)expected;
    struct timespec ts = { .tv_sec = 0, .tv_nsec = (long)(timeout_ms > 0U ? 1000000U : 100000U) };
    (void)nanosleep(&ts, NULL);
#endif
}

static bool tp_save_caller_affinity(lfm_cpu_mask_t *out_mask) {
    lfm_cpu_mask_zero(out_mask);
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return false;
    uint32_t lim = (CPU_SETSIZE < (int)LFM_CPU_MAX_LOGICAL)
                       ? (uint32_t)CPU_SETSIZE
                       : LFM_CPU_MAX_LOGICAL;
    for (uint32_t c = 0U; c < lim; ++c) {
        if (CPU_ISSET(c, &set)) {
            lfm_cpu_mask_set(out_mask, c);
        }
    }
    return lfm_cpu_mask_count(out_mask) > 0U;
#else
    return false;
#endif
}

static void tp_restore_caller_affinity(const lfm_cpu_mask_t *mask) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    uint32_t lim = (CPU_SETSIZE < (int)LFM_CPU_MAX_LOGICAL)
                       ? (uint32_t)CPU_SETSIZE
                       : LFM_CPU_MAX_LOGICAL;
    uint32_t cnt = 0U;
    for (uint32_t c = 0U; c < lim; ++c) {
        if (lfm_cpu_mask_test(mask, c)) {
            CPU_SET(c, &set);
            cnt++;
        }
    }
    if (cnt > 0U) {
        (void)sched_setaffinity(0, sizeof(set), &set);
    }
#else
    (void)mask;
#endif
}

static inline void tp_compute_slice(uint32_t total, uint32_t grain,
                                    uint32_t n_threads, uint32_t tid,
                                    uint32_t *out_start, uint32_t *out_end) {
    uint32_t g        = (grain == 0U) ? 1U : grain;
    uint32_t n_chunks = (total + g - 1U) / g;
    uint32_t base     = n_chunks / n_threads;
    uint32_t rem      = n_chunks % n_threads;
    uint32_t c_start  = tid * base + ((tid < rem) ? tid : rem);
    uint32_t c_end    = c_start + base + ((tid < rem) ? 1U : 0U);

    uint64_t s = (uint64_t)c_start * (uint64_t)g;
    uint64_t e = (uint64_t)c_end   * (uint64_t)g;
    if (s > (uint64_t)total) s = (uint64_t)total;
    if (e > (uint64_t)total) e = (uint64_t)total;

    *out_start = (uint32_t)s;
    *out_end   = (uint32_t)e;
}

/* --------------------------------------------------------------------------
 * Worker Loop: Bounded Spin -> Seq-Cst Dekker -> FUTEX_WAIT_PRIVATE
 * -------------------------------------------------------------------------- */

static void tp_worker_wait_next_gen(lfm_threadpool_t *tp, uint32_t last_gen) {
    uint64_t spin_ns = (uint64_t)tp->cfg.spin_us * 1000ULL;
    if (spin_ns > 0ULL) {
        uint64_t deadline = tp_now_ns() + spin_ns;
        uint32_t iter = 0U;
        for (;;) {
            if (atomic_load_explicit(&tp->job_gen, memory_order_acquire) != last_gen ||
                atomic_load_explicit(&tp->shutdown, memory_order_acquire) != 0U) {
                return;
            }
            tp_cpu_relax();
            if ((++iter & 63U) == 0U) {
                if (tp_now_ns() >= deadline) break;
            }
        }
    }

    atomic_fetch_add_explicit(&tp->sleeping_count, 1U, memory_order_seq_cst);
    if (atomic_load_explicit(&tp->job_gen, memory_order_seq_cst) == last_gen &&
        atomic_load_explicit(&tp->shutdown, memory_order_seq_cst) == 0U) {
        tp_futex_wait_bounded(&tp->job_gen, last_gen, 5U);
    }
    atomic_fetch_sub_explicit(&tp->sleeping_count, 1U, memory_order_release);
}

static void *tp_worker_main(void *arg) {
    lfm_tp_worker_t  *w  = (lfm_tp_worker_t *)arg;
    lfm_threadpool_t *tp = w->tp;

    /* Enforce strict Zero-OS-Core affinity on every background worker */
    if (tp->cfg.pin_cores) {
        (void)lfm_cpu_gov_pin_compute_slot(&tp->gov, w->tid);
    } else if (tp->gov.has_reserved_os_core) {
        (void)lfm_cpu_gov_confine_current_thread(&tp->gov);
    }

    uint32_t last_gen = atomic_load_explicit(&tp->job_gen, memory_order_acquire);
    atomic_fetch_add_explicit(&tp->workers_ready, 1U, memory_order_release);

    for (;;) {
        uint32_t cur_gen = atomic_load_explicit(&tp->job_gen, memory_order_acquire);
        if (cur_gen == last_gen) {
            if (atomic_load_explicit(&tp->shutdown, memory_order_acquire) != 0U) {
                break;
            }
            tp_worker_wait_next_gen(tp, last_gen);
            continue;
        }

        if (atomic_load_explicit(&tp->shutdown, memory_order_acquire) != 0U) {
            break;
        }

        last_gen = cur_gen;

        uint32_t start = 0U, end = 0U;
        tp_compute_slice(tp->job_total, tp->job_grain, tp->n_threads, w->tid, &start, &end);
        if (start < end) {
            tp->job_fn(tp->job_ctx, w->tid, start, end);
        }

        uint32_t finished = atomic_fetch_add_explicit(&tp->done_count, 1U, memory_order_seq_cst) + 1U;
        if (finished == tp->n_bg_workers) {
            if (atomic_load_explicit(&tp->caller_waiting, memory_order_seq_cst) != 0U) {
                tp_futex_wake_one(&tp->done_count);
            }
        }
    }

    return NULL;
}

/* --------------------------------------------------------------------------
 * Public API (Hard N-1 Physical-Core Governor Enforced)
 * -------------------------------------------------------------------------- */

uint32_t lfm_tp_default_threads(void) {
    lfm_cpu_governor_t gov;
    if (lfm_cpu_gov_discover(&gov) != LFM_AUDIO_OK) {
        return 1U;
    }
    uint32_t t = gov.max_compute_cores;
    if (t > LFM_TP_MAX_THREADS) t = LFM_TP_MAX_THREADS;
    return (t == 0U) ? 1U : t;
}

lfm_status_t lfm_tp_init(lfm_threadpool_t *tp, lfm_arena_t *arena, const lfm_tp_cfg_t *cfg) {
    if (!tp || !arena) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_tp_cfg_t eff = {
        .n_threads     = 0U,
        .spin_us       = 80U,
        .pin_cores     = true,
        .reserve_core0 = true
    };
    if (cfg) {
        if (cfg->n_threads > LFM_TP_MAX_THREADS) {
            return LFM_AUDIO_ERR_INVAL;
        }
        eff = *cfg;
        if (eff.spin_us == 0U) eff.spin_us = 80U;
    }

    memset(tp, 0, sizeof(*tp));

    lfm_status_t st = lfm_cpu_gov_discover(&tp->gov);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    /* Hard physical N-1 ceiling clamp (cannot exceed N_phys - 1) */
    uint32_t n_threads = lfm_cpu_gov_clamp_threads(&tp->gov, eff.n_threads);
    if (n_threads > LFM_TP_MAX_THREADS) n_threads = LFM_TP_MAX_THREADS;
    if (n_threads == 0U) n_threads = 1U;

    tp->cfg          = eff;
    tp->n_threads    = n_threads;
    tp->n_bg_workers = n_threads - 1U;

    atomic_init(&tp->in_use,         0U);
    atomic_init(&tp->job_gen,        0U);
    atomic_init(&tp->done_count,     0U);
    atomic_init(&tp->caller_waiting, 0U);
    atomic_init(&tp->sleeping_count, 0U);
    atomic_init(&tp->workers_ready,  0U);
    atomic_init(&tp->shutdown,       0U);

    for (uint32_t i = 0U; i < n_threads; ++i) {
        tp->core_ids[i] = tp->gov.compute_cores[i % tp->gov.max_compute_cores];
    }

    /* Save caller affinity BEFORE constraining tid=0 so lfm_tp_destroy() restores it cleanly */
    tp->init_thread           = pthread_self();
    tp->caller_affinity_saved = tp_save_caller_affinity(&tp->caller_orig_mask);

    /* Spawn background workers BEFORE restricting caller affinity so each worker starts cleanly */
    if (tp->n_bg_workers > 0U) {
        tp->workers = (lfm_tp_worker_t *)lfm_arena_alloc(
            arena, (size_t)tp->n_bg_workers * sizeof(lfm_tp_worker_t), LFM_CACHE_LINE);
        if (!tp->workers) {
            memset(tp, 0, sizeof(*tp));
            return LFM_AUDIO_ERR_NOMEM;
        }
        memset(tp->workers, 0, (size_t)tp->n_bg_workers * sizeof(lfm_tp_worker_t));

        for (uint32_t i = 0U; i < tp->n_bg_workers; ++i) {
            tp->workers[i].tp      = tp;
            tp->workers[i].tid     = i + 1U;
            tp->workers[i].core_id = tp->core_ids[i + 1U];
            tp->workers[i].spawned = false;

            if (pthread_create(&tp->workers[i].thread, NULL, tp_worker_main, &tp->workers[i]) != 0) {
                lfm_tp_destroy(tp);
                return LFM_AUDIO_ERR_IO;
            }
            tp->workers[i].spawned = true;
        }

        while (atomic_load_explicit(&tp->workers_ready, memory_order_acquire) < tp->n_bg_workers) {
            tp_cpu_relax();
        }
    }

    /* Confine/pin caller thread (tid=0) strictly off the reserved OS core + its SMT siblings */
    if (tp->cfg.pin_cores) {
        (void)lfm_cpu_gov_pin_compute_slot(&tp->gov, 0U);
    } else if (tp->gov.has_reserved_os_core) {
        (void)lfm_cpu_gov_confine_current_thread(&tp->gov);
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_tp_parallel_for(lfm_threadpool_t *tp, uint32_t total_items,
                                 uint32_t min_grain, lfm_tp_task_fn fn, void *ctx) {
    if (!fn) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (total_items == 0U) {
        return LFM_AUDIO_OK;
    }

    uint32_t grain    = (min_grain == 0U) ? 1U : min_grain;
    uint32_t n_chunks = (total_items + grain - 1U) / grain;

    if (!tp || tp->n_bg_workers == 0U || n_chunks <= 1U) {
        fn(ctx, 0U, 0U, total_items);
        return LFM_AUDIO_OK;
    }

    /* Lock-free reentrancy guard: if another pipeline worker owns pool, run inline */
    if (atomic_exchange_explicit(&tp->in_use, 1U, memory_order_acquire) != 0U) {
        fn(ctx, 0U, 0U, total_items);
        return LFM_AUDIO_OK;
    }

    tp->job_fn    = fn;
    tp->job_ctx   = ctx;
    tp->job_total = total_items;
    tp->job_grain = grain;
    atomic_store_explicit(&tp->done_count, 0U, memory_order_relaxed);

    atomic_fetch_add_explicit(&tp->job_gen, 1U, memory_order_seq_cst);
    if (atomic_load_explicit(&tp->sleeping_count, memory_order_seq_cst) > 0U) {
        tp_futex_wake_all(&tp->job_gen);
    }

    uint32_t s0 = 0U, e0 = 0U;
    tp_compute_slice(total_items, grain, tp->n_threads, 0U, &s0, &e0);
    if (s0 < e0) {
        fn(ctx, 0U, s0, e0);
    }

    /* Bounded spin, then seq_cst Dekker FUTEX_WAIT on done_count (zero livelock) */
    if (atomic_load_explicit(&tp->done_count, memory_order_acquire) < tp->n_bg_workers) {
        uint64_t spin_ns = (uint64_t)tp->cfg.spin_us * 1000ULL;
        if (spin_ns > 0ULL) {
            uint64_t deadline = tp_now_ns() + spin_ns;
            uint32_t iter = 0U;
            while (atomic_load_explicit(&tp->done_count, memory_order_acquire) < tp->n_bg_workers) {
                tp_cpu_relax();
                if ((++iter & 63U) == 0U) {
                    if (tp_now_ns() >= deadline) break;
                }
            }
        }

        while (atomic_load_explicit(&tp->done_count, memory_order_acquire) < tp->n_bg_workers) {
            atomic_store_explicit(&tp->caller_waiting, 1U, memory_order_seq_cst);
            uint32_t cur_done = atomic_load_explicit(&tp->done_count, memory_order_seq_cst);
            if (cur_done < tp->n_bg_workers) {
                tp_futex_wait_bounded(&tp->done_count, cur_done, 5U);
            }
            atomic_store_explicit(&tp->caller_waiting, 0U, memory_order_release);
        }
    }

    atomic_store_explicit(&tp->in_use, 0U, memory_order_release);
    return LFM_AUDIO_OK;
}

void lfm_tp_destroy(lfm_threadpool_t *tp) {
    if (!tp) return;

    if (tp->workers && tp->n_bg_workers > 0U) {
        atomic_store_explicit(&tp->shutdown, 1U, memory_order_seq_cst);
        atomic_fetch_add_explicit(&tp->job_gen, 1U, memory_order_seq_cst);
        tp_futex_wake_all(&tp->job_gen);

        for (uint32_t i = 0U; i < tp->n_bg_workers; ++i) {
            if (tp->workers[i].spawned) {
                (void)pthread_join(tp->workers[i].thread, NULL);
                tp->workers[i].spawned = false;
            }
        }
    }

    if (tp->caller_affinity_saved && pthread_equal(pthread_self(), tp->init_thread)) {
        tp_restore_caller_affinity(&tp->caller_orig_mask);
    }
    tp->caller_affinity_saved = false;

    tp->workers      = NULL;
    tp->n_threads    = 0U;
    tp->n_bg_workers = 0U;
}
