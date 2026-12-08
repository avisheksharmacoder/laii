#include "lfm_gguf_mmproj.h"
#include "tdd_harness.h"

#include <math.h>
#include <string.h>

static LFM_ALIGN64 uint8_t g_aosoa_arena[8 * 1024 * 1024];

static float det_f32(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 40);
    return ((float)u / (float)(1U << 24)) * 2.0f - 1.0f;
}

static uint16_t f32_to_f16(float v) {
    uint32_t u = 0U;
    memcpy(&u, &v, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFU;
    if ((u & 0x7FFFFFFFU) == 0U) return (uint16_t)sign;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_q4_0(uint8_t *dst, uint32_t rows, uint32_t cols, uint64_t *rng) {
    uint32_t nb = cols / 32U;
    for (uint32_t r = 0U; r < rows; r++) {
        uint8_t *rowp = dst + (size_t)r * nb * 18U;
        for (uint32_t b = 0U; b < nb; b++) {
            uint8_t *blk = rowp + (size_t)b * 18U;
            uint16_t dh = f32_to_f16(0.02f + 0.03f * fabsf(det_f32(rng)));
            memcpy(blk, &dh, 2U);
            for (uint32_t j = 0U; j < 16U; j++) {
                uint8_t lo = (uint8_t)((r + b * 3U + j * 5U) & 0x0FU);
                uint8_t hi = (uint8_t)((r * 3U + b * 7U + j * 11U) & 0x0FU);
                blk[2U + j] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

static void fill_q8_0(uint8_t *dst, uint32_t rows, uint32_t cols, uint64_t *rng) {
    uint32_t nb = cols / 32U;
    for (uint32_t r = 0U; r < rows; r++) {
        uint8_t *rowp = dst + (size_t)r * nb * 34U;
        for (uint32_t b = 0U; b < nb; b++) {
            uint8_t *blk = rowp + (size_t)b * 34U;
            uint16_t dh = f32_to_f16(0.01f + 0.02f * fabsf(det_f32(rng)));
            memcpy(blk, &dh, 2U);
            int8_t *qs = (int8_t *)(blk + 2U);
            for (uint32_t j = 0U; j < 32U; j++) {
                int32_t q = (int32_t)(det_f32(rng) * 100.0f);
                qs[j] = (int8_t)q;
            }
        }
    }
}

static void fill_q4_k(uint8_t *dst, uint32_t rows, uint32_t cols, uint64_t *rng) {
    uint32_t nb_k = cols / LFM_QK_K;
    for (uint32_t r = 0U; r < rows; r++) {
        uint8_t *rowp = dst + (size_t)r * nb_k * LFM_Q4_K_BLOCK_BYTES;
        for (uint32_t b = 0U; b < nb_k; b++) {
            uint8_t *blk = rowp + (size_t)b * LFM_Q4_K_BLOCK_BYTES;
            uint16_t dh    = f32_to_f16(0.015f + 0.02f * fabsf(det_f32(rng)));
            uint16_t dminh = f32_to_f16(0.006f + 0.01f * fabsf(det_f32(rng)));
            memcpy(blk, &dh, 2U);
            memcpy(blk + 2U, &dminh, 2U);
            for (uint32_t i = 0U; i < 12U; i++) {
                blk[4U + i] = (uint8_t)((r * 13U + b * 7U + i * 29U + 5U) & 0xFFU);
            }
            for (uint32_t i = 0U; i < 128U; i++) {
                blk[16U + i] = (uint8_t)((r * 17U + b * 31U + i * 19U + 3U) & 0xFFU);
            }
        }
    }
}

static void fill_q6_k(uint8_t *dst, uint32_t rows, uint32_t cols, uint64_t *rng) {
    uint32_t nb_k = cols / LFM_QK_K;
    for (uint32_t r = 0U; r < rows; r++) {
        uint8_t *rowp = dst + (size_t)r * nb_k * LFM_Q6_K_BLOCK_BYTES;
        for (uint32_t b = 0U; b < nb_k; b++) {
            uint8_t *blk = rowp + (size_t)b * LFM_Q6_K_BLOCK_BYTES;
            for (uint32_t i = 0U; i < 128U; i++) blk[i] = (uint8_t)((r * 7U + b * 11U + i * 13U) & 0xFFU);
            for (uint32_t i = 0U; i < 64U; i++)  blk[128U + i] = (uint8_t)((r * 5U + b * 17U + i * 23U) & 0xFFU);
            for (uint32_t i = 0U; i < 16U; i++)  blk[192U + i] = (uint8_t)((int8_t)(det_f32(rng) * 90.0f));
            uint16_t dh = f32_to_f16(0.01f + 0.02f * fabsf(det_f32(rng)));
            memcpy(blk + 208U, &dh, 2U);
        }
    }
}

TDD_TEST(test_aosoa_repack_q4_0_and_q8_0_gemm_parity_tail_rows) {
    const uint32_t rows = 35U; /* tail: 35 % 4 == 3 */
    const uint32_t cols = 256U;
    uint64_t rng = 0x1122334455667788ULL;

    static uint8_t raw_q4[35 * 8 * 18];
    static uint8_t raw_q8[35 * 8 * 34];
    fill_q4_0(raw_q4, rows, cols, &rng);
    fill_q8_0(raw_q8, rows, cols, &rng);

    lfm_tensor_view_t w_q4 = {
        .data = raw_q4, .dtype = LFM_DTYPE_Q4_0, .n_dims = 2U,
        .ne = {cols, rows, 1U, 1U}, .numel = (uint64_t)rows * cols, .nbytes = sizeof(raw_q4)
    };
    lfm_tensor_view_t w_q8 = {
        .data = raw_q8, .dtype = LFM_DTYPE_Q8_0, .n_dims = 2U,
        .ne = {cols, rows, 1U, 1U}, .numel = (uint64_t)rows * cols, .nbytes = sizeof(raw_q8)
    };

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_aosoa_arena, sizeof(g_aosoa_arena));
    lfm_tensor_view_t a_q4, a_q8;
    TDD_ASSERT_EQ_INT(lfm_tensor_repack_aosoa(&w_q4, &arena, &a_q4), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_tensor_repack_aosoa(&w_q8, &arena, &a_q8), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(a_q4.dtype, LFM_DTYPE_Q4_0_AOSOA);
    TDD_ASSERT_EQ_INT(a_q8.dtype, LFM_DTYPE_Q8_0_AOSOA);

    static float X[4 * 256], bias[35], y0[4 * 35], y1[4 * 35], er0[256], er1[256];
    for (uint32_t i = 0U; i < 4U * cols; i++) X[i] = det_f32(&rng);
    for (uint32_t i = 0U; i < rows; i++) bias[i] = det_f32(&rng);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&w_q4, bias, X, 4U, y0), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&a_q4, bias, X, 4U, y1), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y0, y1, 4U * rows) < 1e-4f);

    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&w_q8, bias, X, 4U, y0), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&a_q8, bias, X, 4U, y1), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y0, y1, 4U * rows) < 1e-4f);

    memset(er0, 0, sizeof(er0));
    memset(er1, 0, sizeof(er1));
    TDD_ASSERT_EQ_INT(lfm_embed_add_row(&w_q4, 34U, er0, cols), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_embed_add_row(&a_q4, 34U, er1, cols), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(er0, er1, cols) < 1e-6f);

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);
}

TDD_TEST(test_aosoa_maybe_repack_fallback_tight_arena) {
    uint64_t rng = 0x55AA33CC77112299ULL;
    static uint8_t raw_q8[8 * 2 * 34];
    fill_q8_0(raw_q8, 8U, 64U, &rng);
    lfm_tensor_view_t src = {
        .data = raw_q8, .dtype = LFM_DTYPE_Q8_0, .n_dims = 2U,
        .ne = {64U, 8U, 1U, 1U}, .numel = 512U, .nbytes = sizeof(raw_q8)
    };
    size_t need = lfm_repack_aosoa_bytes(&src);
    TDD_ASSERT(need > 0U);

    /* Insufficient arena: must leave arena->offset untouched and fall back to src */
    static LFM_ALIGN64 uint8_t small_buf[16384];
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, small_buf, need - 16U);
    lfm_tensor_view_t dst;
    TDD_ASSERT_EQ_INT(lfm_tensor_maybe_repack_aosoa(&src, &arena, &dst), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(dst.dtype, LFM_DTYPE_Q8_0);
    TDD_ASSERT(dst.data == src.data);
    TDD_ASSERT_EQ_INT(arena.offset, 0U);

    /* Exact fit: must succeed */
    lfm_arena_init_buf(&arena, small_buf, need);
    TDD_ASSERT_EQ_INT(lfm_tensor_maybe_repack_aosoa(&src, &arena, &dst), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(dst.dtype, LFM_DTYPE_Q8_0_AOSOA);
    TDD_ASSERT_EQ_INT(arena.offset, need);
}

TDD_TEST(test_aosoa_q4_k_and_q6_k_v2_mt_parity_odd_tail) {
    const uint32_t rows = 67U; /* odd tail: 67 % 4 == 3 */
    const uint32_t cols = 512U;
    const uint32_t nb_k = cols / LFM_QK_K;
    uint64_t rng = 0xDEADBEEF10203040ULL;

    static uint8_t raw_q4k[67 * 2 * LFM_Q4_K_BLOCK_BYTES];
    static uint8_t raw_q6k[67 * 2 * LFM_Q6_K_BLOCK_BYTES];
    fill_q4_k(raw_q4k, rows, cols, &rng);
    fill_q6_k(raw_q6k, rows, cols, &rng);

    lfm_tensor_view_t w_q4k = {
        .data = raw_q4k, .dtype = LFM_DTYPE_Q4_K, .n_dims = 2U,
        .ne = {cols, rows, 1U, 1U}, .numel = (uint64_t)rows * cols, .nbytes = sizeof(raw_q4k)
    };
    lfm_tensor_view_t w_q6k = {
        .data = raw_q6k, .dtype = LFM_DTYPE_Q6_K, .n_dims = 2U,
        .ne = {cols, rows, 1U, 1U}, .numel = (uint64_t)rows * cols, .nbytes = sizeof(raw_q6k)
    };

    size_t exp_q4k = (size_t)((rows + 3U) / 4U) * (nb_k * 512U + lfm_align_up(nb_k * 96U, 64U));
    size_t exp_q6k = (size_t)((rows + 3U) / 4U) * (nb_k * 832U + lfm_align_up(nb_k * 16U, 64U));
    TDD_ASSERT_EQ_INT(lfm_repack_aosoa_bytes(&w_q4k), exp_q4k);
    TDD_ASSERT_EQ_INT(lfm_repack_aosoa_bytes(&w_q6k), exp_q6k);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_aosoa_arena, sizeof(g_aosoa_arena));

    lfm_tensor_view_t a_q4k, a_q6k;
    TDD_ASSERT_EQ_INT(lfm_tensor_repack_aosoa(&w_q4k, &arena, &a_q4k), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_tensor_repack_aosoa(&w_q6k, &arena, &a_q6k), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(a_q4k.dtype, LFM_DTYPE_Q4_K_AOSOA);
    TDD_ASSERT_EQ_INT(a_q6k.dtype, LFM_DTYPE_Q6_K_AOSOA);

    lfm_threadpool_t tp;
    lfm_tp_cfg_t cfg = { .n_threads = 0U, .spin_us = 20U, .pin_cores = false, .reserve_core0 = true };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &cfg), LFM_AUDIO_OK);

    static float X[5 * 512], bias[67], y_raw[5 * 67], y_ao[5 * 67];
    for (uint32_t i = 0U; i < 5U * cols; i++) X[i] = det_f32(&rng);
    for (uint32_t i = 0U; i < rows; i++) bias[i] = det_f32(&rng);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(NULL, &w_q4k, bias, X, 5U, y_raw), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(&tp,  &a_q4k, bias, X, 5U, y_ao),  LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y_raw, y_ao, 5U * rows) < 1e-4f);

    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(NULL, &w_q6k, bias, X, 5U, y_raw), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(&tp,  &a_q6k, bias, X, 5U, y_ao),  LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y_raw, y_ao, 5U * rows) < 1e-4f);

    float er_raw[512], er_ao[512];
    for (uint32_t r = 64U; r < rows; r++) {
        memset(er_raw, 0, sizeof(er_raw));
        memset(er_ao,  0, sizeof(er_ao));
        TDD_ASSERT_EQ_INT(lfm_embed_add_row(&w_q4k, r, er_raw, cols), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(lfm_embed_add_row(&a_q4k, r, er_ao,  cols), LFM_AUDIO_OK);
        TDD_ASSERT(tdd_max_abs_diff(er_raw, er_ao, cols) < 1e-6f);

        memset(er_raw, 0, sizeof(er_raw));
        memset(er_ao,  0, sizeof(er_ao));
        TDD_ASSERT_EQ_INT(lfm_embed_add_row(&w_q6k, r, er_raw, cols), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(lfm_embed_add_row(&a_q6k, r, er_ao,  cols), LFM_AUDIO_OK);
        TDD_ASSERT(tdd_max_abs_diff(er_raw, er_ao, cols) < 1e-6f);
    }

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    lfm_tp_destroy(&tp);
    TDD_ASSERT_EQ_INT(hits, 0);
}

TDD_TEST(test_aosoa_k_tile_overflow_boundary_k_gt_8192) {
    /* K = 8448 (nb_k = 33) forces 2 K-tiles (> 8192) so bias is added only on tile 0 */
    const uint32_t rows = 5U;
    const uint32_t cols = 8448U;
    const uint32_t nb_k = cols / LFM_QK_K;
    uint64_t rng = 0x7766554433221100ULL;

    static uint8_t raw_q4k[5 * 33 * LFM_Q4_K_BLOCK_BYTES];
    static uint8_t raw_q6k[5 * 33 * LFM_Q6_K_BLOCK_BYTES];
    fill_q4_k(raw_q4k, rows, cols, &rng);
    fill_q6_k(raw_q6k, rows, cols, &rng);

    lfm_tensor_view_t w_q4k = {
        .data = raw_q4k, .dtype = LFM_DTYPE_Q4_K, .n_dims = 2U,
        .ne = {cols, rows, 1U, 1U}, .numel = (uint64_t)rows * cols, .nbytes = sizeof(raw_q4k)
    };
    lfm_tensor_view_t w_q6k = {
        .data = raw_q6k, .dtype = LFM_DTYPE_Q6_K, .n_dims = 2U,
        .ne = {cols, rows, 1U, 1U}, .numel = (uint64_t)rows * cols, .nbytes = sizeof(raw_q6k)
    };

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_aosoa_arena, sizeof(g_aosoa_arena));
    lfm_tensor_view_t a_q4k, a_q6k;
    TDD_ASSERT_EQ_INT(lfm_tensor_repack_aosoa(&w_q4k, &arena, &a_q4k), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_tensor_repack_aosoa(&w_q6k, &arena, &a_q6k), LFM_AUDIO_OK);

    static float X[2 * 8448], bias[5], y_q4k[2 * 5], y_aq4k[2 * 5], y_q6k[2 * 5], y_aq6k[2 * 5];
    static float dq_row[8448], y_ref[2 * 5];
    for (uint32_t i = 0U; i < 2U * cols; i++) X[i] = det_f32(&rng) * 0.1f;
    for (uint32_t i = 0U; i < rows; i++) bias[i] = det_f32(&rng);

    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&w_q4k, bias, X, 2U, y_q4k),  LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&a_q4k, bias, X, 2U, y_aq4k), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y_q4k, y_aq4k, 2U * rows) < 1e-3f);

    for (uint32_t m = 0U; m < 2U; m++) {
        for (uint32_t r = 0U; r < rows; r++) {
            lfm_dequant_q4_k_row(raw_q4k + (size_t)r * nb_k * LFM_Q4_K_BLOCK_BYTES, cols, dq_row);
            double acc = (double)bias[r];
            for (uint32_t k = 0U; k < cols; k++) acc += (double)dq_row[k] * (double)X[(size_t)m * cols + k];
            y_ref[(size_t)m * rows + r] = (float)acc;
        }
    }
    TDD_ASSERT(tdd_cosine_sim(y_aq4k, y_ref, 2U * rows) > 0.999f);

    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&w_q6k, bias, X, 2U, y_q6k),  LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(&a_q6k, bias, X, 2U, y_aq6k), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y_q6k, y_aq6k, 2U * rows) < 1e-3f);
}

int main(void) {
    TDD_RUN(test_aosoa_repack_q4_0_and_q8_0_gemm_parity_tail_rows);
    TDD_RUN(test_aosoa_maybe_repack_fallback_tight_arena);
    TDD_RUN(test_aosoa_q4_k_and_q6_k_v2_mt_parity_odd_tail);
    TDD_RUN(test_aosoa_k_tile_overflow_boundary_k_gt_8192);
    return tdd_summary("AoSoA v1 + v2 Repack (Step 2.3)");
}
