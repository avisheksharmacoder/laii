#ifndef LFM_THREADPOOL_H
#define LFM_THREADPOOL_H

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lfm_audio_common.h"
#include "lfm_cpu_governor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM_TP_MAX_THREADS 64U

typedef void (*lfm_tp_task_fn)(void *ctx, uint32_t tid, uint32_t start, uint32_t end);

typedef struct {
    uint32_t n_threads;      /* 0 -> auto N_phys - 1; >0 hard-clamped to N_phys - 1 */
    uint32_t spin_us;        /* Bounded spin before FUTEX_WAIT_PRIVATE (0 -> 80 us) */
    bool     pin_cores;      /* true: 1:1 pin (CLI/bench); false: compute_logical_mask (RT) */
    bool     reserve_core0;  /* Enforced unconditionally via lfm_cpu_governor_t */
} lfm_tp_cfg_t;

typedef struct lfm_tp_worker lfm_tp_worker_t;

typedef struct {
    lfm_tp_cfg_t       cfg;
    lfm_cpu_governor_t gov;
    uint32_t           n_threads;       /* Clamped threads including caller (tid=0) */
    uint32_t           n_bg_workers;    /* Spawned pthreads (n_threads - 1) */
    uint32_t           core_ids[LFM_TP_MAX_THREADS];
    lfm_tp_worker_t   *workers;         /* Arena-allocated [n_bg_workers] */

    /* Saved caller affinity mask (restored only if lfm_tp_destroy runs on init_thread) */
    pthread_t          init_thread;
    lfm_cpu_mask_t     caller_orig_mask;
    bool               caller_affinity_saved;

    /* Active job payload (written by caller before job_gen release, read-only by workers) */
    lfm_tp_task_fn     job_fn;
    void              *job_ctx;
    uint32_t           job_total;
    uint32_t           job_grain;

    /* Cache-line isolated synchronization words */
    LFM_ALIGN64 _Atomic uint32_t in_use;
    LFM_ALIGN64 _Atomic uint32_t job_gen;
    LFM_ALIGN64 _Atomic uint32_t done_count;
    LFM_ALIGN64 _Atomic uint32_t caller_waiting;
    LFM_ALIGN64 _Atomic uint32_t sleeping_count;
    LFM_ALIGN64 _Atomic uint32_t workers_ready;
    LFM_ALIGN64 _Atomic uint32_t shutdown;
} lfm_threadpool_t;

/* Query hardware-safe N-1 thread count (minimum 1) */
uint32_t lfm_tp_default_threads(void);

/* Initialize pool into arena and spawn N-1 background workers (waits until workers ready) */
lfm_status_t lfm_tp_init(
    lfm_threadpool_t   *tp,
    lfm_arena_t        *arena,
    const lfm_tp_cfg_t *cfg);

/* Zero-malloc parallel-for over [0, total_items) aligned to min_grain boundaries */
lfm_status_t lfm_tp_parallel_for(
    lfm_threadpool_t *tp,
    uint32_t          total_items,
    uint32_t          min_grain,
    lfm_tp_task_fn    fn,
    void             *ctx);

/* Wake all sleeping workers, join cleanly, restore caller affinity, and reset pool */
void lfm_tp_destroy(lfm_threadpool_t *tp);

#ifdef __cplusplus
}
#endif

#endif /* LFM_THREADPOOL_H */
