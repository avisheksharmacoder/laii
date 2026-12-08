#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "lfm_gguf_mmproj.h"
#include "tdd_harness.h"

#include <math.h>
#include <pthread.h>
#include <string.h>

static LFM_ALIGN64 uint8_t g_tp_arena[512 * 1024];

static float det_f32(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 40);
    return ((float)u / (float)(1U << 24)) * 2.0f - 1.0f;
}

TDD_TEST(test_threadpool_hardware_clamp_and_mask) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_tp_arena, sizeof(g_tp_arena));

    lfm_cpu_governor_t gov;
    TDD_ASSERT_EQ_INT(lfm_cpu_gov_discover(&gov), LFM_AUDIO_OK);

    lfm_threadpool_t tp;
    lfm_tp_cfg_t cfg = {
        .n_threads     = 64U,
        .spin_us       = 10U,
        .pin_cores     = true,
        .reserve_core0 = true
    };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT(tp.n_threads <= lfm_cpu_gov_clamp_threads(&gov, 64U));
    TDD_ASSERT(tp.n_threads >= 1U);
    TDD_ASSERT(lfm_tp_default_threads() >= 1U);
    TDD_ASSERT(lfm_tp_default_threads() <= (gov.max_compute_cores > 0U ? gov.max_compute_cores : 1U));

    if (gov.has_reserved_os_core && gov.max_compute_cores >= 1U) {
        for (uint32_t i = 0U; i < tp.n_threads; i++) {
            TDD_ASSERT(!lfm_cpu_mask_test(&gov.reserved_sibling_mask, tp.core_ids[i]));
        }
    }
    lfm_tp_destroy(&tp);
}

TDD_TEST(test_threadpool_parallel_gemm_multi_dtype_mt) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_tp_arena, sizeof(g_tp_arena));

    lfm_threadpool_t tp;
    lfm_tp_cfg_t cfg = {
        .n_threads = 0U, .spin_us = 30U, .pin_cores = false, .reserve_core0 = true
    };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &cfg), LFM_AUDIO_OK);

    const uint32_t rows = 64U;
    const uint32_t cols = 256U;
    uint64_t rng = 0xAA11BB22CC33DD44ULL;

    static float    w_f32[64 * 256];
    static uint8_t  w_q4k[64 * LFM_Q4_K_BLOCK_BYTES];
    static float    X[3 * 256], bias[64], Y_st[3 * 64], Y_mt[3 * 64];

    for (uint32_t i = 0U; i < rows * cols; i++) w_f32[i] = det_f32(&rng);
    for (uint32_t i = 0U; i < rows * LFM_Q4_K_BLOCK_BYTES; i++) {
        w_q4k[i] = (uint8_t)((i * 37U + 11U) & 0xFFU);
    }
    /* Fix fp16 d / dmin to clean finite positive scales in Q4_K blocks */
    for (uint32_t r = 0U; r < rows; r++) {
        uint8_t *blk = w_q4k + (size_t)r * LFM_Q4_K_BLOCK_BYTES;
        blk[0] = 0x00U; blk[1] = 0x34U; /* 0.25 */
        blk[2] = 0x00U; blk[3] = 0x30U; /* 0.125 */
    }
    for (uint32_t i = 0U; i < 3U * cols; i++) X[i] = det_f32(&rng);
    for (uint32_t i = 0U; i < rows; i++) bias[i] = det_f32(&rng);

    lfm_tensor_view_t vf32 = lfm_tensor_wrap_f32(w_f32, rows, cols);
    lfm_tensor_view_t vq4k = {
        .data = w_q4k, .dtype = LFM_DTYPE_Q4_K, .n_dims = 2U,
        .ne = {cols, rows, 1U, 1U}, .numel = (uint64_t)rows * cols, .nbytes = sizeof(w_q4k)
    };

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(NULL, &vf32, bias, X, 3U, Y_st), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(&tp,  &vf32, bias, X, 3U, Y_mt), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(Y_st, Y_mt, 3U * rows) < 1e-4f);

    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(NULL, &vq4k, bias, X, 3U, Y_st), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(&tp,  &vq4k, bias, X, 3U, Y_mt), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(Y_st, Y_mt, 3U * rows) < 1e-5f);

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    lfm_tp_destroy(&tp);
    TDD_ASSERT_EQ_INT(hits, 0);
}

static void *destroy_worker_fn(void *arg) {
    lfm_threadpool_t *tp = (lfm_threadpool_t *)arg;
    lfm_tp_destroy(tp);
    return NULL;
}

TDD_TEST(test_threadpool_rt_non_pin_and_destroy_from_other_thread) {
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_tp_arena, sizeof(g_tp_arena));

    lfm_threadpool_t tp;
    lfm_tp_cfg_t cfg = {
        .n_threads = 0U, .spin_us = 15U, .pin_cores = false, .reserve_core0 = true
    };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &cfg), LFM_AUDIO_OK);

    /* Ensure destroy from non-init thread cleanly shuts down without restoring another thread's mask */
    pthread_t th;
    TDD_ASSERT_EQ_INT(pthread_create(&th, NULL, destroy_worker_fn, &tp), 0);
    TDD_ASSERT_EQ_INT(pthread_join(th, NULL), 0);
    TDD_ASSERT_EQ_INT(tp.n_threads, 0U);
}

int main(void) {
    TDD_RUN(test_threadpool_hardware_clamp_and_mask);
    TDD_RUN(test_threadpool_parallel_gemm_multi_dtype_mt);
    TDD_RUN(test_threadpool_rt_non_pin_and_destroy_from_other_thread);
    return tdd_summary("ThreadPool + MMProj MT (Step 2.3)");
}
