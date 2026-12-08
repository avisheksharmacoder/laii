#include "lfm_gguf_mmproj.h"
#include "lfm_audio_enc.h"
#include "lfm_depth_fsm.h"
#include "lfm_vocoder.h"
#include "tdd_harness.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static LFM_ALIGN64 uint8_t g_mm_arena_mem[4 * 1024 * 1024];
static LFM_ALIGN64 uint8_t g_gguf_blob[512 * 1024];

typedef struct {
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
} gguf_writer_t;

static float det_f32(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 40);
    return ((float)u / (float)(1U << 24)) * 2.0f - 1.0f;
}

static uint16_t f32_to_f16_bits(float v) {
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

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0U;
    memcpy(&u, &v, sizeof(u));
    return (uint16_t)(u >> 16);
}

static float ref_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1FU;
    uint32_t mant = (uint32_t)(h & 0x03FFU);
    uint32_t bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            uint32_t sh = 0U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                sh++;
            }
            mant &= 0x03FFU;
            bits = sign | ((127U - 15U + 1U - sh) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void w_bytes(gguf_writer_t *w, const void *p, size_t n) {
    memcpy(w->buf + w->pos, p, n);
    w->pos += n;
}

static void w_u8(gguf_writer_t *w, uint8_t v)   { w_bytes(w, &v, sizeof(v)); }
static void w_u32(gguf_writer_t *w, uint32_t v) { w_bytes(w, &v, sizeof(v)); }
static void w_u64(gguf_writer_t *w, uint64_t v) { w_bytes(w, &v, sizeof(v)); }
static void w_f32(gguf_writer_t *w, float v)    { w_bytes(w, &v, sizeof(v)); }

static void w_str(gguf_writer_t *w, const char *s) {
    uint64_t len = (uint64_t)strlen(s);
    w_u64(w, len);
    w_bytes(w, s, (size_t)len);
}

static void w_kv_u32(gguf_writer_t *w, const char *k, uint32_t v) {
    w_str(w, k);
    w_u32(w, LFM_GGUF_KV_UINT32);
    w_u32(w, v);
}

static void w_kv_f32(gguf_writer_t *w, const char *k, float v) {
    w_str(w, k);
    w_u32(w, LFM_GGUF_KV_FLOAT32);
    w_f32(w, v);
}

static void w_kv_bool(gguf_writer_t *w, const char *k, bool v) {
    w_str(w, k);
    w_u32(w, LFM_GGUF_KV_BOOL);
    w_u8(w, v ? 1U : 0U);
}

static void w_kv_str(gguf_writer_t *w, const char *k, const char *v) {
    w_str(w, k);
    w_u32(w, LFM_GGUF_KV_STRING);
    w_str(w, v);
}

static void w_tensor_info(gguf_writer_t *w, const char *name, uint32_t n_dims,
                          const uint32_t *ne, lfm_dtype_t dtype, uint64_t rel_off) {
    w_str(w, name);
    w_u32(w, n_dims);
    for (uint32_t d = 0U; d < n_dims; d++) w_u64(w, (uint64_t)ne[d]);
    w_u32(w, (uint32_t)dtype);
    w_u64(w, rel_off);
}

static void w_pad_align(gguf_writer_t *w, size_t align) {
    size_t aligned = lfm_align_up(w->pos, align);
    if (aligned > w->pos) {
        memset(w->buf + w->pos, 0, aligned - w->pos);
        w->pos = aligned;
    }
}

static void build_q4_0_row(uint8_t *dst, uint32_t cols, float *ref_out, uint64_t *rng) {
    uint32_t nb = cols / 32U;
    for (uint32_t b = 0U; b < nb; b++) {
        float scale = 0.02f + 0.04f * fabsf(det_f32(rng));
        uint16_t dh = f32_to_f16_bits(scale);
        float d = ref_fp16_to_f32(dh);
        uint8_t *blk = dst + (size_t)b * 18U;
        memcpy(blk, &dh, sizeof(dh));
        for (uint32_t j = 0U; j < 16U; j++) {
            uint8_t lo = (uint8_t)(((uint32_t)(b * 7U + j * 3U + 1U)) & 0x0FU);
            uint8_t hi = (uint8_t)(((uint32_t)(b * 5U + j * 11U + 2U)) & 0x0FU);
            blk[2U + j] = (uint8_t)(lo | (hi << 4));
            ref_out[b * 32U + j]       = d * (float)((int32_t)lo - 8);
            ref_out[b * 32U + j + 16U] = d * (float)((int32_t)hi - 8);
        }
    }
}

static void build_q8_0_row(uint8_t *dst, uint32_t cols, float *ref_out, uint64_t *rng) {
    uint32_t nb = cols / 32U;
    for (uint32_t b = 0U; b < nb; b++) {
        float scale = 0.01f + 0.02f * fabsf(det_f32(rng));
        uint16_t dh = f32_to_f16_bits(scale);
        float d = ref_fp16_to_f32(dh);
        uint8_t *blk = dst + (size_t)b * 34U;
        memcpy(blk, &dh, sizeof(dh));
        int8_t *qs = (int8_t *)(blk + 2U);
        for (uint32_t j = 0U; j < 32U; j++) {
            int32_t q = (int32_t)((det_f32(rng)) * 110.0f);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qs[j] = (int8_t)q;
            ref_out[b * 32U + j] = d * (float)q;
        }
    }
}

static void build_q4_k_row(uint8_t *dst, uint32_t cols, float *ref_out, uint64_t *rng) {
    uint32_t nb_k = cols / LFM_QK_K;
    for (uint32_t b = 0U; b < nb_k; b++) {
        uint8_t *blk = dst + (size_t)b * LFM_Q4_K_BLOCK_BYTES;
        uint16_t dh    = f32_to_f16_bits(0.015f + 0.02f * fabsf(det_f32(rng)));
        uint16_t dminh = f32_to_f16_bits(0.008f + 0.01f * fabsf(det_f32(rng)));
        float d    = ref_fp16_to_f32(dh);
        float dmin = ref_fp16_to_f32(dminh);
        memcpy(blk, &dh, 2U);
        memcpy(blk + 2U, &dminh, 2U);

        uint8_t sc[8], mn[8];
        for (uint32_t j = 0U; j < 8U; j++) {
            sc[j] = (uint8_t)((11U + b * 5U + j * 7U) & 63U);
            mn[j] = (uint8_t)((3U  + b * 9U + j * 5U) & 63U);
        }
        uint8_t *scales = blk + 4U;
        for (uint32_t j = 0U; j < 4U; j++) {
            scales[j]      = (uint8_t)((sc[j] & 63U) | ((sc[j + 4U] >> 4) << 6));
            scales[j + 4U] = (uint8_t)((mn[j] & 63U) | ((mn[j + 4U] >> 4) << 6));
            scales[j + 8U] = (uint8_t)((sc[j + 4U] & 0x0FU) | ((mn[j + 4U] & 0x0FU) << 4));
        }

        uint8_t *qs = blk + 16U;
        for (uint32_t c = 0U; c < 4U; c++) {
            float d1  = d * (float)sc[2U * c];
            float dm1 = dmin * (float)mn[2U * c];
            float d2  = d * (float)sc[2U * c + 1U];
            float dm2 = dmin * (float)mn[2U * c + 1U];
            for (uint32_t l = 0U; l < 32U; l++) {
                uint8_t qlo = (uint8_t)((b * 3U + c * 5U + l * 7U) & 0x0FU);
                uint8_t qhi = (uint8_t)((b * 11U + c * 3U + l * 13U + 1U) & 0x0FU);
                qs[c * 32U + l] = (uint8_t)(qlo | (qhi << 4));
                ref_out[b * 256U + c * 64U + l]       = d1 * (float)qlo - dm1;
                ref_out[b * 256U + c * 64U + 32U + l] = d2 * (float)qhi - dm2;
            }
        }
    }
}

static void build_q6_k_row(uint8_t *dst, uint32_t cols, float *ref_out, uint64_t *rng) {
    uint32_t nb_k = cols / LFM_QK_K;
    for (uint32_t b = 0U; b < nb_k; b++) {
        uint8_t *blk = dst + (size_t)b * LFM_Q6_K_BLOCK_BYTES;
        uint8_t *ql  = blk;
        uint8_t *qh  = blk + 128U;
        int8_t  *sc  = (int8_t *)(blk + 192U);
        uint16_t dh  = f32_to_f16_bits(0.012f + 0.02f * fabsf(det_f32(rng)));
        float d      = ref_fp16_to_f32(dh);
        memcpy(blk + 208U, &dh, 2U);

        for (uint32_t i = 0U; i < 16U; i++) {
            int32_t sv = (int32_t)(det_f32(rng) * 90.0f);
            if (sv == 0) sv = 7;
            sc[i] = (int8_t)sv;
        }
        for (uint32_t h = 0U; h < 2U; h++) {
            uint8_t *ql_h = ql + h * 64U;
            uint8_t *qh_h = qh + h * 32U;
            const int8_t *sc_h = sc + h * 8U;
            float *y_h = ref_out + b * 256U + h * 128U;
            for (uint32_t l = 0U; l < 32U; l++) {
                uint32_t q1 = (b * 5U + h * 7U + l * 3U + 1U) & 63U;
                uint32_t q2 = (b * 3U + h * 11U + l * 5U + 2U) & 63U;
                uint32_t q3 = (b * 9U + h * 13U + l * 7U + 3U) & 63U;
                uint32_t q4 = (b * 13U + h * 5U + l * 11U + 4U) & 63U;

                ql_h[l]       = (uint8_t)((q1 & 0x0FU) | ((q3 & 0x0FU) << 4));
                ql_h[l + 32U] = (uint8_t)((q2 & 0x0FU) | ((q4 & 0x0FU) << 4));
                qh_h[l]       = (uint8_t)(((q1 >> 4) << 0) | ((q2 >> 4) << 2) |
                                          ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
                uint32_t is = l >> 4;
                y_h[l +  0U] = d * (float)sc_h[is + 0U] * (float)((int32_t)q1 - 32);
                y_h[l + 32U] = d * (float)sc_h[is + 2U] * (float)((int32_t)q2 - 32);
                y_h[l + 64U] = d * (float)sc_h[is + 4U] * (float)((int32_t)q3 - 32);
                y_h[l + 96U] = d * (float)sc_h[is + 6U] * (float)((int32_t)q4 - 32);
            }
        }
    }
}

static void ref_gemm_f32(const float *W, const float *bias, const float *X,
                         uint32_t M, uint32_t N, uint32_t K, float *Y) {
    for (uint32_t m = 0U; m < M; m++) {
        for (uint32_t n = 0U; n < N; n++) {
            double acc = bias ? (double)bias[n] : 0.0;
            for (uint32_t k = 0U; k < K; k++) {
                acc += (double)W[(size_t)n * K + k] * (double)X[(size_t)m * K + k];
            }
            Y[(size_t)m * N + n] = (float)acc;
        }
    }
}

TDD_TEST(test_mmproj_gguf_v3_index_f16_q4_0_and_q8_0_roundtrip) {
    const uint32_t rows = 12U;
    const uint32_t cols = 64U;
    uint64_t rng = 0x12345678ABCDEF01ULL;

    float w_f32[12 * 64], w_f16_ref[12 * 64], w_q4_ref[12 * 64], w_q8_ref[12 * 64];
    uint16_t w_f16_raw[12 * 64];
    uint8_t  w_q4_raw[12 * 2 * 18];
    uint8_t  w_q8_raw[12 * 2 * 34];

    for (uint32_t r = 0U; r < rows; r++) {
        for (uint32_t c = 0U; c < cols; c++) {
            float v = det_f32(&rng);
            w_f32[r * cols + c] = v;
            uint16_t h = f32_to_f16_bits(v);
            w_f16_raw[r * cols + c] = h;
            w_f16_ref[r * cols + c] = ref_fp16_to_f32(h);
        }
        build_q4_0_row(w_q4_raw + (size_t)r * 2U * 18U, cols, w_q4_ref + r * cols, &rng);
        build_q8_0_row(w_q8_raw + (size_t)r * 2U * 34U, cols, w_q8_ref + r * cols, &rng);
    }

    gguf_writer_t gw = { g_gguf_blob, sizeof(g_gguf_blob), 0U };
    w_u32(&gw, 0x46554747U);
    w_u32(&gw, 3U);
    w_u64(&gw, 4U); /* n_tensors */
    w_u64(&gw, 1U); /* n_kv: general.alignment = 64 */
    w_kv_u32(&gw, "general.alignment", 64U);

    uint32_t dims[2] = {cols, rows};
    size_t sz_f32 = sizeof(w_f32);
    size_t sz_f16 = sizeof(w_f16_raw);
    size_t sz_q4  = sizeof(w_q4_raw);
    size_t sz_q8  = sizeof(w_q8_raw);
    uint64_t off0 = 0U;
    uint64_t off1 = (uint64_t)lfm_align_up(off0 + sz_f32, 64U);
    uint64_t off2 = (uint64_t)lfm_align_up(off1 + sz_f16, 64U);
    uint64_t off3 = (uint64_t)lfm_align_up(off2 + sz_q4, 64U);

    w_tensor_info(&gw, "a.blk.2.attn_q.weight", 2U, dims, LFM_DTYPE_F32, off0);
    w_tensor_info(&gw, "t.f16",                 2U, dims, LFM_DTYPE_F16, off1);
    w_tensor_info(&gw, "t.q4_0",                2U, dims, LFM_DTYPE_Q4_0, off2);
    w_tensor_info(&gw, "t.q8_0",                2U, dims, LFM_DTYPE_Q8_0, off3);
    w_pad_align(&gw, 64U);
    size_t data_start = gw.pos;
    w_bytes(&gw, w_f32, sz_f32);     gw.pos = data_start + (size_t)off1;
    w_bytes(&gw, w_f16_raw, sz_f16); gw.pos = data_start + (size_t)off2;
    w_bytes(&gw, w_q4_raw, sz_q4);   gw.pos = data_start + (size_t)off3;
    w_bytes(&gw, w_q8_raw, sz_q8);

    lfm_gguf_file_t gf = {
        .fd = -1, .map_base = g_gguf_blob, .map_size = gw.pos, .version = 3U, .tensor_count = 4U
    };
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_mm_arena_mem, sizeof(g_mm_arena_mem));

    lfm_mmproj_index_t idx;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &arena, &gf), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(idx.alignment, 64U);
    TDD_ASSERT_EQ_INT(idx.n_tensors, 4U);

    const lfm_tensor_view_t *vf32 = lfm_mmproj_find_layer(&idx, "a.blk.%u.attn_q.weight", 2U);
    const lfm_tensor_view_t *vf16 = lfm_mmproj_find(&idx, "t.f16");
    const lfm_tensor_view_t *vq4  = lfm_mmproj_find(&idx, "t.q4_0");
    const lfm_tensor_view_t *vq8  = lfm_mmproj_find(&idx, "t.q8_0");
    TDD_ASSERT(vf32 != NULL && vf16 != NULL && vq4 != NULL && vq8 != NULL);
    TDD_ASSERT(((uintptr_t)vf32->data & 63U) == 0U);
    TDD_ASSERT(lfm_tensor_to_f32_arena(vf32, &arena) == (const float *)vf32->data);

    const float *f16_unpacked = lfm_tensor_to_f32_arena(vf16, &arena);
    TDD_ASSERT(f16_unpacked != NULL);
    TDD_ASSERT(tdd_max_abs_diff(f16_unpacked, w_f16_ref, rows * cols) < 1e-6f);

    float X[3 * 64], bias[12], Y_f32[3 * 12], Y_f16[3 * 12], Y_q4[3 * 12], Y_q8[3 * 12];
    float R_f32[3 * 12], R_f16[3 * 12], R_q4[3 * 12], R_q8[3 * 12];
    for (uint32_t i = 0U; i < 3U * 64U; i++) X[i] = det_f32(&rng);
    for (uint32_t i = 0U; i < 12U; i++) bias[i] = det_f32(&rng);

    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(vf32, bias, X, 3U, Y_f32), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(vf16, bias, X, 3U, Y_f16), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(vq4,  bias, X, 3U, Y_q4),  LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(vq8,  bias, X, 3U, Y_q8),  LFM_AUDIO_OK);

    ref_gemm_f32(w_f32,     bias, X, 3U, rows, cols, R_f32);
    ref_gemm_f32(w_f16_ref, bias, X, 3U, rows, cols, R_f16);
    ref_gemm_f32(w_q4_ref,  bias, X, 3U, rows, cols, R_q4);
    ref_gemm_f32(w_q8_ref,  bias, X, 3U, rows, cols, R_q8);

    TDD_ASSERT(tdd_max_abs_diff(Y_f32, R_f32, 3U * rows) < 1e-4f);
    TDD_ASSERT(tdd_max_abs_diff(Y_f16, R_f16, 3U * rows) < 1e-4f);
    TDD_ASSERT(tdd_cosine_sim(Y_q4, R_q4, 3U * rows) > 0.998f);
    TDD_ASSERT(tdd_cosine_sim(Y_q8, R_q8, 3U * rows) > 0.9995f);

    float emb[64], emb_ref[64];
    memset(emb, 0, sizeof(emb));
    TDD_ASSERT_EQ_INT(lfm_embed_add_row(vq4, 5U, emb, cols), LFM_AUDIO_OK);
    memcpy(emb_ref, w_q4_ref + 5U * cols, sizeof(emb_ref));
    TDD_ASSERT(tdd_max_abs_diff(emb, emb_ref, cols) < 1e-6f);

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);
}

TDD_TEST(test_mmproj_find_any_bf16_gemm_and_clip_kv) {
    uint64_t rng = 0xCAFE009988776655ULL;
    const uint32_t rows = 8U, cols = 64U;
    uint16_t bf_raw[8 * 64];
    float    bf_ref[8 * 64];
    for (uint32_t i = 0U; i < rows * cols; i++) {
        bf_raw[i] = f32_to_bf16_bits(det_f32(&rng));
        uint32_t bits = ((uint32_t)bf_raw[i]) << 16;
        memcpy(&bf_ref[i], &bits, sizeof(float));
    }

    gguf_writer_t gw = { g_gguf_blob, sizeof(g_gguf_blob), 0U };
    w_u32(&gw, 0x46554747U);
    w_u32(&gw, 3U);
    w_u64(&gw, 1U);
    w_u64(&gw, 8U);
    /* Write fallback audio.* first, then clip.audio.* so priority wins regardless of order */
    w_kv_str(&gw, "clip.audio.projector_type", "lfm3a");
    w_kv_u32(&gw, "audio.embedding_length", 512U);
    w_kv_u32(&gw, "clip.audio.embedding_length", 768U);
    w_kv_u32(&gw, "clip.audio.projection_dim", 2048U);
    w_kv_u32(&gw, "clip.audio.feed_forward_length", 1792U);
    w_kv_u32(&gw, "clip.audio.window_size", 32U);
    w_kv_f32(&gw, "clip.audio.attention.layer_norm_epsilon", 1e-5f);
    w_kv_bool(&gw, "clip.has_audio_encoder", true);

    uint32_t dims[2] = {cols, rows};
    w_tensor_info(&gw, "mm.a.mlp.3.weight", 2U, dims, LFM_DTYPE_BF16, 0U);
    w_pad_align(&gw, 32U);
    w_bytes(&gw, bf_raw, sizeof(bf_raw));

    lfm_gguf_file_t gf = {
        .fd = -1, .map_base = g_gguf_blob, .map_size = gw.pos, .version = 3U, .tensor_count = 1U
    };
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_mm_arena_mem, sizeof(g_mm_arena_mem));

    lfm_mmproj_index_t idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &arena, &gf), LFM_AUDIO_OK);

    lfm_mmproj_model_meta_t meta;
    TDD_ASSERT_EQ_INT(lfm_mmproj_extract_model_meta(&idx, &meta), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(meta.enc_dim, 768U);
    TDD_ASSERT_EQ_INT(meta.enc_proj_dim, 2048U);
    TDD_ASSERT_EQ_INT(meta.enc_ffn_dim, 1792U);
    TDD_ASSERT_EQ_INT(meta.enc_window_size, 32U);
    TDD_ASSERT(fabsf(meta.enc_rms_eps - 1e-5f) < 1e-8f);
    bool has_aud = false;
    TDD_ASSERT(lfm_mmproj_kv_bool(&idx, "clip.has_audio_encoder", &has_aud) && has_aud);
    const char *proj_s = NULL;
    uint32_t proj_len = 0U;
    TDD_ASSERT(lfm_mmproj_kv_str(&idx, "clip.audio.projector_type", &proj_s, &proj_len));
    TDD_ASSERT_EQ_INT(proj_len, 5U);
    TDD_ASSERT(memcmp(proj_s, "lfm3a", 5U) == 0);

    const char *const aliases[3] = {"missing.w", "mm.a.mlp.3.weight", "fallback.w"};
    const lfm_tensor_view_t *v = lfm_mmproj_find_any(&idx, aliases, 3U);
    TDD_ASSERT(v != NULL);

    float X[2 * 64], Y[2 * 8], R[2 * 8];
    for (uint32_t i = 0U; i < 2U * 64U; i++) X[i] = det_f32(&rng);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(v, NULL, X, 2U, Y), LFM_AUDIO_OK);
    ref_gemm_f32(bf_ref, NULL, X, 2U, rows, cols, R);
    TDD_ASSERT(tdd_max_abs_diff(Y, R, 2U * rows) < 1e-4f);
}

TDD_TEST(test_mmproj_ubsan_unaligned_and_empty_kv_arena) {
    static LFM_ALIGN64 uint8_t tiny_arena_buf[4096];
    float vals[32] = {1.0f, 2.0f, 3.0f};
    gguf_writer_t gw = { g_gguf_blob, sizeof(g_gguf_blob), 0U };
    w_u32(&gw, 0x46554747U);
    w_u32(&gw, 3U);
    w_u64(&gw, 1U);
    w_u64(&gw, 0U); /* zero KVs -> 0 bytes allocated for kvs */
    uint32_t dims[1] = {32U};
    /* Force rel_offset = 1 inside data_base so F32 tensor is unaligned (tests UBSan fix!) */
    w_tensor_info(&gw, "unaligned.vec", 1U, dims, LFM_DTYPE_F32, 1U);
    w_pad_align(&gw, 32U);
    w_u8(&gw, 0U);
    w_bytes(&gw, vals, sizeof(vals));

    lfm_gguf_file_t gf = {
        .fd = -1, .map_base = g_gguf_blob, .map_size = gw.pos, .version = 3U, .tensor_count = 1U
    };
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, tiny_arena_buf, sizeof(tiny_arena_buf));

    lfm_mmproj_index_t idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &arena, &gf), LFM_AUDIO_OK);
    TDD_ASSERT(idx.kvs == NULL && idx.kv_slots == NULL);

    const lfm_tensor_view_t *v = lfm_mmproj_find(&idx, "unaligned.vec");
    TDD_ASSERT(v != NULL);
    /* Unaligned F32 must copy to 64B-aligned arena rather than returning misaligned ptr */
    const float *aligned_f = lfm_tensor_to_f32_arena(v, &arena);
    TDD_ASSERT(aligned_f != NULL);
    TDD_ASSERT(((uintptr_t)aligned_f & 63U) == 0U);
    TDD_ASSERT(tdd_max_abs_diff(aligned_f, vals, 32U) < 1e-7f);

    /* Guard against zero-dim / bad-magic errors without UB */
    lfm_tensor_view_t bad = *v;
    bad.ne[0] = 0U;
    TDD_ASSERT(lfm_tensor_to_f32_arena(&bad, &arena) == NULL);

    g_gguf_blob[0] = 0U; /* corrupt magic */
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &arena, &gf), LFM_AUDIO_ERR_FORMAT);
}

TDD_TEST(test_q4_k_and_q6_k_dequant_simd_mt_and_gguf_parity) {
    const uint32_t rows = 40U;
    const uint32_t cols = 512U;
    const uint32_t nb_k = cols / LFM_QK_K;
    uint64_t rng = 0x9988776655443322ULL;

    static float w_q4k_ref[40 * 512], w_q6k_ref[40 * 512];
    static uint8_t w_q4k_raw[40 * 2 * LFM_Q4_K_BLOCK_BYTES];
    static uint8_t w_q6k_raw[40 * 2 * LFM_Q6_K_BLOCK_BYTES];

    for (uint32_t r = 0U; r < rows; r++) {
        build_q4_k_row(w_q4k_raw + (size_t)r * nb_k * LFM_Q4_K_BLOCK_BYTES,
                       cols, w_q4k_ref + r * cols, &rng);
        build_q6_k_row(w_q6k_raw + (size_t)r * nb_k * LFM_Q6_K_BLOCK_BYTES,
                       cols, w_q6k_ref + r * cols, &rng);
    }

    gguf_writer_t gw = { g_gguf_blob, sizeof(g_gguf_blob), 0U };
    w_u32(&gw, 0x46554747U);
    w_u32(&gw, 3U);
    w_u64(&gw, 2U);
    w_u64(&gw, 0U);
    uint32_t dims[2] = {cols, rows};
    uint64_t off_q6k = (uint64_t)lfm_align_up(sizeof(w_q4k_raw), 32U);
    w_tensor_info(&gw, "w.q4k", 2U, dims, LFM_DTYPE_Q4_K, 0U);
    w_tensor_info(&gw, "w.q6k", 2U, dims, LFM_DTYPE_Q6_K, off_q6k);
    w_pad_align(&gw, 32U);
    size_t dstart = gw.pos;
    w_bytes(&gw, w_q4k_raw, sizeof(w_q4k_raw));
    gw.pos = dstart + (size_t)off_q6k;
    w_bytes(&gw, w_q6k_raw, sizeof(w_q6k_raw));

    lfm_gguf_file_t gf = {
        .fd = -1, .map_base = g_gguf_blob, .map_size = gw.pos, .version = 3U, .tensor_count = 2U
    };
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_mm_arena_mem, sizeof(g_mm_arena_mem));

    lfm_mmproj_index_t idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &arena, &gf), LFM_AUDIO_OK);

    const lfm_tensor_view_t *vq4k = lfm_mmproj_find(&idx, "w.q4k");
    const lfm_tensor_view_t *vq6k = lfm_mmproj_find(&idx, "w.q6k");
    TDD_ASSERT(vq4k != NULL && vq6k != NULL);

    float dq_row[512];
    for (uint32_t r = 0U; r < rows; r++) {
        TDD_ASSERT_EQ_INT(
            lfm_dequant_q4_k_row(w_q4k_raw + (size_t)r * nb_k * LFM_Q4_K_BLOCK_BYTES, cols, dq_row),
            LFM_AUDIO_OK);
        TDD_ASSERT(tdd_max_abs_diff(dq_row, w_q4k_ref + r * cols, cols) < 1e-6f);

        TDD_ASSERT_EQ_INT(
            lfm_dequant_q6_k_row(w_q6k_raw + (size_t)r * nb_k * LFM_Q6_K_BLOCK_BYTES, cols, dq_row),
            LFM_AUDIO_OK);
        TDD_ASSERT(tdd_max_abs_diff(dq_row, w_q6k_ref + r * cols, cols) < 1e-6f);
    }

    lfm_threadpool_t tp;
    lfm_tp_cfg_t cfg = { .n_threads = 0U, .spin_us = 20U, .pin_cores = false, .reserve_core0 = true };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &arena, &cfg), LFM_AUDIO_OK);

    static float X[4 * 512], bias[40], Y_st[4 * 40], Y_mt[4 * 40], Y_ref[4 * 40];
    for (uint32_t i = 0U; i < 4U * cols; i++) X[i] = det_f32(&rng);
    for (uint32_t i = 0U; i < rows; i++) bias[i] = det_f32(&rng);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(NULL, vq4k, bias, X, 4U, Y_st), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(&tp,  vq4k, bias, X, 4U, Y_mt), LFM_AUDIO_OK);
    uint64_t hits_q4k = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits_q4k, 0);

    TDD_ASSERT(tdd_max_abs_diff(Y_st, Y_mt, 4U * rows) < 1e-5f);
    ref_gemm_f32(w_q4k_ref, bias, X, 4U, rows, cols, Y_ref);
    TDD_ASSERT(tdd_cosine_sim(Y_mt, Y_ref, 4U * rows) > 0.999f);

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(NULL, vq6k, bias, X, 4U, Y_st), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight_mt(&tp,  vq6k, bias, X, 4U, Y_mt), LFM_AUDIO_OK);
    uint64_t hits_q6k = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits_q6k, 0);

    TDD_ASSERT(tdd_max_abs_diff(Y_st, Y_mt, 4U * rows) < 1e-5f);
    ref_gemm_f32(w_q6k_ref, bias, X, 4U, rows, cols, Y_ref);
    TDD_ASSERT(tdd_cosine_sim(Y_mt, Y_ref, 4U * rows) > 0.999f);

    lfm_tp_destroy(&tp);
}

TDD_TEST(test_real_mmproj_gguf_meta_and_tensors_if_present) {
    const char *bb = "models/LFM3-Audio-2B-Q4_K_M.gguf";
    const char *mm = "models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf";
    FILE *fp = fopen(mm, "rb");
    if (!fp) {
        bb = "../models/LFM3-Audio-2B-Q4_K_M.gguf";
        mm = "../models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf";
        fp = fopen(mm, "rb");
    }
    if (!fp) {
        printf("  [SKIP] real mmproj GGUF not present in CWD/parent models/\n");
        return;
    }
    fclose(fp);

    lfm_dual_gguf_t dual;
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&dual, bb, mm), LFM_AUDIO_OK);

    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, g_mm_arena_mem, sizeof(g_mm_arena_mem));
    lfm_mmproj_index_t idx;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &arena, &dual.mmproj), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(idx.n_tensors, 319U);

    lfm_mmproj_model_meta_t meta;
    TDD_ASSERT_EQ_INT(lfm_mmproj_extract_model_meta(&idx, &meta), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(meta.enc_dim, 768U);
    TDD_ASSERT_EQ_INT(meta.enc_proj_dim, 2048U);
    TDD_ASSERT_EQ_INT(meta.enc_ffn_dim, 1792U);
    TDD_ASSERT_EQ_INT(meta.enc_layers, 17U);
    TDD_ASSERT_EQ_INT(meta.enc_n_heads, 8U);
    TDD_ASSERT_EQ_INT(meta.enc_n_kv_heads, 4U);
    TDD_ASSERT_EQ_INT(meta.enc_n_mels, 128U);
    TDD_ASSERT_EQ_INT(meta.enc_window_size, 32U);
    TDD_ASSERT_EQ_INT(meta.depth_dim, 1024U);
    TDD_ASSERT_EQ_INT(meta.depth_proj_dim, 2048U);
    TDD_ASSERT_EQ_INT(meta.depth_ffn_dim, 2816U);
    TDD_ASSERT_EQ_INT(meta.depth_layers, 3U);
    TDD_ASSERT_EQ_INT(meta.depth_n_heads, 32U);
    TDD_ASSERT_EQ_INT(meta.depth_n_kv_heads, 8U);
    TDD_ASSERT_EQ_INT(meta.depth_eos_code_id, 2016U);
    TDD_ASSERT_EQ_INT(meta.text_end_token_id, 125014U);
    TDD_ASSERT_EQ_INT(meta.im_end_token_id, 124900U);

    const lfm_tensor_view_t *pre_w = lfm_mmproj_find(&idx, "a.pre_encode.out.weight");
    const lfm_tensor_view_t *mlp0  = lfm_mmproj_find(&idx, "mm.a.mlp.0.weight");
    TDD_ASSERT(pre_w != NULL && pre_w->dtype == LFM_DTYPE_Q4_K);
    TDD_ASSERT(mlp0 != NULL && mlp0->dtype == LFM_DTYPE_F32 && mlp0->ne[0] == 768U);

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    lfm_dual_gguf_close(&dual);
    TDD_ASSERT_EQ_INT(hits, 0);
}

TDD_TEST(test_phase2_gguf_zero_copy_no_f32_expansion) {
    /* 1 ShortConv layer + 1 GQA layer + projector with Q8_0/Q4_0 weights inside a tight 96 KB
     * arena (< FP32 weight size), proving 2D weights stay zero-copy in GGUF mmap. */
    const uint32_t D = 64U, FFN = 256U, HEADS = 4U, KVH = 2U, HD = 16U, KVD = 32U;
    gguf_writer_t gw = { g_gguf_blob, sizeof(g_gguf_blob), 0U };
    w_u32(&gw, 0x46554747U);
    w_u32(&gw, 3U);
    w_u64(&gw, 26U);
    w_u64(&gw, 0U);

    typedef struct { const char *name; uint32_t nd; uint32_t ne[2]; lfm_dtype_t dt; size_t nb; } td_t;
    const size_t q8_D   = (D / 32U) * 34U;
    const size_t q8_FFN = (FFN / 32U) * 34U;
    const size_t q8_2D  = ((2U * D) / 32U) * 34U;
    td_t defs[26] = {
        { "a.blk.0.ln1.weight",         1U, {D, 1U},   LFM_DTYPE_F32,  D * 4U },
        { "a.blk.0.ln2.weight",         1U, {D, 1U},   LFM_DTYPE_F32,  D * 4U },
        { "a.blk.0.conv_pw1.weight",    2U, {D, 3U*D}, LFM_DTYPE_Q8_0, 3U * D * q8_D },
        { "a.blk.0.conv_dw.weight",     2U, {3U, D},   LFM_DTYPE_F32,  3U * D * 4U },
        { "a.blk.0.conv_pw2.weight",    2U, {D, D},    LFM_DTYPE_Q8_0, D * q8_D },
        { "a.blk.0.ffn_gate.weight",    2U, {D, FFN},  LFM_DTYPE_Q8_0, FFN * q8_D },
        { "a.blk.0.ffn_up.weight",      2U, {D, FFN},  LFM_DTYPE_Q8_0, FFN * q8_D },
        { "a.blk.0.ffn_down.weight",    2U, {FFN, D},  LFM_DTYPE_Q8_0, D * q8_FFN },
        { "a.blk.1.ln1.weight",         1U, {D, 1U},   LFM_DTYPE_F32,  D * 4U },
        { "a.blk.1.ln2.weight",         1U, {D, 1U},   LFM_DTYPE_F32,  D * 4U },
        { "a.blk.1.attn_q.weight",      2U, {D, D},    LFM_DTYPE_Q8_0, D * q8_D },
        { "a.blk.1.attn_k.weight",      2U, {D, KVD},  LFM_DTYPE_Q8_0, KVD * q8_D },
        { "a.blk.1.attn_v.weight",      2U, {D, KVD},  LFM_DTYPE_Q8_0, KVD * q8_D },
        { "a.blk.1.attn_out.weight",    2U, {D, D},    LFM_DTYPE_Q8_0, D * q8_D },
        { "a.blk.1.attn_q_norm.weight", 1U, {HD, 1U},  LFM_DTYPE_F32,  HD * 4U },
        { "a.blk.1.attn_k_norm.weight", 1U, {HD, 1U},  LFM_DTYPE_F32,  HD * 4U },
        { "a.blk.1.ffn_gate.weight",    2U, {D, FFN},  LFM_DTYPE_Q8_0, FFN * q8_D },
        { "a.blk.1.ffn_up.weight",      2U, {D, FFN},  LFM_DTYPE_Q8_0, FFN * q8_D },
        { "a.blk.1.ffn_down.weight",    2U, {FFN, D},  LFM_DTYPE_Q8_0, D * q8_FFN },
        { "a.post_ln.weight",           1U, {D, 1U},   LFM_DTYPE_F32,  D * 4U },
        { "mm.a.mlp.0.weight",          1U, {D, 1U},   LFM_DTYPE_F32,  D * 4U },
        { "mm.a.mlp.0.bias",            1U, {D, 1U},   LFM_DTYPE_F32,  D * 4U },
        { "mm.a.mlp.1.weight",          2U, {D, 2U*D}, LFM_DTYPE_Q8_0, 2U * D * q8_D },
        { "mm.a.mlp.1.bias",            1U, {2U*D, 1U},LFM_DTYPE_F32,  2U * D * 4U },
        { "mm.a.mlp.3.weight",          2U, {2U*D, D}, LFM_DTYPE_Q8_0, D * q8_2D },
        { "mm.a.mlp.3.bias",            1U, {D, 1U},   LFM_DTYPE_F32,  D * 4U }
    };

    uint64_t rel = 0ULL;
    for (int i = 0; i < 26; i++) {
        w_tensor_info(&gw, defs[i].name, defs[i].nd, defs[i].ne, defs[i].dt, rel);
        rel = (uint64_t)lfm_align_up((size_t)(rel + defs[i].nb), 32U);
    }
    w_pad_align(&gw, 32U);
    memset(gw.buf + gw.pos, 0, (size_t)rel);
    size_t dbase = gw.pos;
    gw.pos += (size_t)rel;

    /* Set F32 norm weights to 1.0f cleanly */
    rel = 0ULL;
    for (int i = 0; i < 26; i++) {
        if (defs[i].dt == LFM_DTYPE_F32) {
            uint64_t cnt = (uint64_t)defs[i].ne[0] * defs[i].ne[1];
            float *fp32 = (float *)(gw.buf + dbase + rel);
            for (uint64_t j = 0U; j < cnt; j++) fp32[j] = 0.5f;
        }
        rel = (uint64_t)lfm_align_up((size_t)(rel + defs[i].nb), 32U);
    }

    /* Full FP32 expansion of all 2D matrices would be > 750 KB; tight 96 KB arena proves zero-copy */
    static LFM_ALIGN64 uint8_t tight_enc_arena[96 * 1024];
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, tight_enc_arena, sizeof(tight_enc_arena));

    lfm_dual_gguf_t dual = {
        .backbone = { .fd = -1 },
        .mmproj   = { .fd = -1, .map_base = g_gguf_blob, .map_size = gw.pos, .version = 3U, .tensor_count = 26U },
        .is_open  = true
    };
    lfm_audio_enc_cfg_t cfg = {
        .mel_bins = 128U, .conv_channels = 0U, .enc_dim = D, .enc_ffn_dim = FFN,
        .enc_layers = 2U, .enc_n_heads = HEADS, .enc_n_kv_heads = KVH, .enc_head_dim = HD,
        .enc_conv_k = 3U, .enc_max_seq = 16U, .enc_window_size = 8U,
        .proj_hidden_dim = 2U * D, .proj_out_dim = D, .rms_eps = 1e-5f, .rope_theta = 1000000.0f
    };
    lfm_audio_enc_ctx_t enc;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_audio_enc_init_lfm3(&enc, &arena, &dual, NULL, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT(arena.offset < sizeof(tight_enc_arena));

    float in_tok[64], hid[64], embd[64];
    for (uint32_t i = 0U; i < D; i++) in_tok[i] = 0.25f;
    TDD_ASSERT_EQ_INT(lfm_audio_enc_layers_step(&enc, in_tok, 1U, hid), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_audio_projector_step(&enc, hid, 1U, embd), LFM_AUDIO_OK);
    uint64_t hits2 = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits2, 0);
}

TDD_TEST(test_phase3_depth_gguf_zero_copy_no_f32_expansion) {
    /* Synthetic F16 GGUF v3: 1-layer MaskGIT (D=32, FFN=64, BB=64, CB=12, VOCAB=16).
     * Full FP32 expansion > 142 KB; tight 40 KB arena fails if ANY matrix expands! */
    const char *names[17] = {
        "depth.input_proj.weight",     "depth.mask_embd.weight",
        "depth.cb_embd.weight",        "depth.lm_heads.weight",
        "audio.cb_embd.weight",        "depth.norm.weight",
        "depth.blk.0.attn_norm.weight","depth.blk.0.ffn_norm.weight",
        "depth.blk.0.attn_q_norm.weight","depth.blk.0.attn_k_norm.weight",
        "depth.blk.0.attn_q.weight",   "depth.blk.0.attn_k.weight",
        "depth.blk.0.attn_v.weight",   "depth.blk.0.attn_out.weight",
        "depth.blk.0.ffn_gate.weight", "depth.blk.0.ffn_up.weight",
        "depth.blk.0.ffn_down.weight"
    };
    const uint32_t d0[17] = {
        64U, 32U,  32U,  32U,  64U, 32U,
        32U, 32U,   8U,   8U,
        32U, 32U,  32U,  32U,  32U, 32U, 64U
    };
    const uint32_t d1[17] = {
        32U, 12U, 192U, 192U, 192U,  1U,
         1U,  1U,   1U,   1U,
        32U, 16U,  16U,  32U,  64U, 64U, 32U
    };
    const uint32_t nd[17] = {
         2U,  2U,   2U,   2U,   2U,  1U,
         1U,  1U,   1U,   1U,
         2U,  2U,   2U,   2U,   2U,  2U,  2U
    };
    const lfm_dtype_t dt[17] = {
        LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F32,
        LFM_DTYPE_F32, LFM_DTYPE_F32, LFM_DTYPE_F32, LFM_DTYPE_F32,
        LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F16, LFM_DTYPE_F16
    };

    gguf_writer_t gw = { g_gguf_blob, sizeof(g_gguf_blob), 0U };
    w_u32(&gw, 0x46554747U);
    w_u32(&gw, 3U);
    w_u64(&gw, 17ULL);
    w_u64(&gw, 0ULL);

    size_t rel = 0U, offs[17];
    for (int i = 0; i < 17; ++i) {
        offs[i] = rel;
        uint32_t ne[2] = { d0[i], d1[i] };
        w_tensor_info(&gw, names[i], nd[i], ne, dt[i], (uint64_t)rel);
        size_t nb = (size_t)d0[i] * d1[i] * (dt[i] == LFM_DTYPE_F32 ? 4U : 2U);
        rel = lfm_align_up(rel + nb, 32U);
    }

    w_pad_align(&gw, 32U);
    size_t data_start = gw.pos;
    size_t total_sz   = data_start + rel;
    TDD_ASSERT(total_sz <= sizeof(g_gguf_blob));

    uint64_t rng = 0xDE974F16ULL;
    for (int i = 0; i < 17; ++i) {
        uint8_t *dst = gw.buf + data_start + offs[i];
        size_t n = (size_t)d0[i] * d1[i];
        if (dt[i] == LFM_DTYPE_F32) {
            float one = 1.0f;
            for (size_t k = 0U; k < n; ++k) memcpy(dst + k * 4U, &one, 4U);
        } else {
            for (size_t k = 0U; k < n; ++k) {
                uint16_t h = f32_to_f16_bits(det_f32(&rng) * 0.1f);
                memcpy(dst + k * 2U, &h, 2U);
            }
        }
    }

    /* 40 KB tight arena (< 1/3 of FP32 weight size -> guarantees zero-copy mmap) */
    static LFM_ALIGN64 uint8_t tight_mem[40 * 1024];
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, tight_mem, sizeof(tight_mem));

    lfm_dual_gguf_t fake_dual = {
        .backbone = { .fd = -1 },
        .mmproj   = { .fd = -1, .map_base = g_gguf_blob, .map_size = total_sz, .version = 3U, .tensor_count = 17ULL },
        .is_open  = true
    };
    lfm_depth_cfg_t cfg = {
        .n_layers = 1U, .end_audio_code = 15U, .reveal_schedule = {4U, 4U, 4U}
    };

    lfm_depth_ctx_t ctx;
    float h_bb[64], embd_out[64];
    for (int i = 0; i < 64; ++i) h_bb[i] = 0.25f * sinf((float)(i + 1) * 0.1f);
    uint16_t codes[LFM3_FSQ_CODEBOOKS] = {0};
    uint64_t dec_rng = 0ULL;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_depth_init(&ctx, &arena, &fake_dual, NULL, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT(arena.offset <= sizeof(tight_mem));
    TDD_ASSERT(!ctx.is_raw_fp32);
    TDD_ASSERT_EQ_INT(ctx.cfg.d_model,      32);
    TDD_ASSERT_EQ_INT(ctx.cfg.backbone_dim, 64);
    TDD_ASSERT_EQ_INT(ctx.cfg.ffn_dim,      64);
    TDD_ASSERT_EQ_INT(ctx.cfg.head_dim,     8);
    TDD_ASSERT_EQ_INT(ctx.cfg.n_heads,      4);
    TDD_ASSERT_EQ_INT(ctx.cfg.n_kv_heads,   2);
    TDD_ASSERT_EQ_INT(ctx.cfg.vocab_per_cb, 16);

    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx, h_bb, 0.0f, &dec_rng, codes), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_sum_embeddings(&ctx, codes, embd_out), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    for (uint32_t cb = 0U; cb < LFM3_FSQ_CODEBOOKS; ++cb) {
        TDD_ASSERT(codes[cb] < 16U);
    }
    TDD_ASSERT(!isnan(embd_out[0]) && !isinf(embd_out[0]));
}

TDD_TEST(test_real_mmproj_phase3_depth_if_present) {
    const char *bb = "models/LFM3-Audio-2B-Q4_K_M.gguf";
    const char *mm = "models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf";
    FILE *fp = fopen(mm, "rb");
    if (!fp) {
        bb = "../models/LFM3-Audio-2B-Q4_K_M.gguf";
        mm = "../models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf";
        fp = fopen(mm, "rb");
    }
    if (!fp) {
        printf("  [SKIP] real mmproj GGUF not present in CWD/parent models/\n");
        return;
    }
    fclose(fp);

    lfm_dual_gguf_t dual;
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&dual, bb, mm), LFM_AUDIO_OK);

    /* Strict 1 MiB arena budget matching Phase 5 arena_depth = 1 MiB */
    static LFM_ALIGN64 uint8_t depth_1mib[1024 * 1024];
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, depth_1mib, sizeof(depth_1mib));

    lfm_depth_cfg_t cfg = { .n_layers = LFM3_DEPTH_LAYERS, .reveal_schedule = {4U, 4U, 4U} };
    lfm_depth_ctx_t ctx;

    static float    h_bb[LFM3_BACKBONE_DIM];
    static float    embd_out[LFM3_BACKBONE_DIM];
    for (uint32_t i = 0U; i < LFM3_BACKBONE_DIM; ++i) {
        h_bb[i] = 0.05f * sinf((float)(i + 1U) * 0.13f);
    }
    uint16_t codes[LFM3_FSQ_CODEBOOKS] = {0};
    uint64_t rng = 0ULL;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_depth_init(&ctx, &arena, &dual, NULL, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT(arena.offset <= sizeof(depth_1mib));
    TDD_ASSERT_EQ_INT(ctx.cfg.d_model,        LFM3_DEPTH_DIM);
    TDD_ASSERT_EQ_INT(ctx.cfg.backbone_dim,   LFM3_BACKBONE_DIM);
    TDD_ASSERT_EQ_INT(ctx.cfg.ffn_dim,        2816U);
    TDD_ASSERT_EQ_INT(ctx.cfg.n_heads,        32U);
    TDD_ASSERT_EQ_INT(ctx.cfg.n_kv_heads,     8U);
    TDD_ASSERT_EQ_INT(ctx.cfg.head_dim,       32U);
    TDD_ASSERT_EQ_INT(ctx.cfg.vocab_per_cb,   LFM3_CODEBOOK_SIZE);
    TDD_ASSERT_EQ_INT(ctx.cfg.end_audio_code, LFM3_AUDIO_EOS_CODE);
    TDD_ASSERT(fabsf(ctx.cfg.rope_theta - 1000000.0f) < 1e-1f);

    TDD_ASSERT_EQ_INT(lfm_depth_decode_frame(&ctx, h_bb, 0.0f, &rng, codes), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_depth_sum_embeddings(&ctx, codes, embd_out), LFM_AUDIO_OK);
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    lfm_dual_gguf_close(&dual);
    TDD_ASSERT_EQ_INT(hits, 0);
    for (uint32_t cb = 0U; cb < LFM3_FSQ_CODEBOOKS; ++cb) {
        TDD_ASSERT(codes[cb] < LFM3_CODEBOOK_SIZE);
    }
    TDD_ASSERT(!isnan(embd_out[0]) && !isinf(embd_out[0]));
}

TDD_TEST(test_phase4_gguf_zero_copy_no_f32_expansion_and_rpack) {
    /* 1 ShortConv (k=7) + 1 SWA (W=30) + spec_head (1282 non-mult-of-4 rows) in Q8_0/F16.
     * Full FP32 weight expansion > 880 KB; tight 224 KB arena proves 2D weights stay zero-copy. */
    const uint32_t D = 64U, FFN = 256U, HEADS = 4U, KVH = 2U, HD = 16U, KVD = 32U;
    const uint32_t CB = 12U, VOCAB = 16U, CONV_K = 7U, SWA = 30U, UPS = 6U;
    gguf_writer_t gw = { g_gguf_blob, sizeof(g_gguf_blob), 0U };
    w_u32(&gw, 0x46554747U);
    w_u32(&gw, 3U);
    w_u64(&gw, 25U);
    w_u64(&gw, 0U);

    typedef struct { const char *name; uint32_t nd; uint32_t ne[2]; lfm_dtype_t dt; size_t nb; } td_t;
    const size_t q8_D   = (D / 32U) * 34U;
    const size_t q8_FFN = (FFN / 32U) * 34U;
    td_t defs[25] = {
        { "codec.fsq_embd.weight",         2U, {D, CB * VOCAB},            LFM_DTYPE_F16,  (size_t)CB * VOCAB * D * 2U },
        { "codec.upsample_pos.weight",     2U, {D, UPS},                   LFM_DTYPE_F32,  (size_t)UPS * D * 4U },
        { "codec.norm.weight",             1U, {D, 1U},                    LFM_DTYPE_F32,  D * 4U },
        { "codec.spec_head.weight",        2U, {D, 2U * LFM3_CODEC_FREQ_BINS}, LFM_DTYPE_Q8_0, (2U * LFM3_CODEC_FREQ_BINS) * q8_D },
        { "codec.spec_head.bias",          1U, {2U * LFM3_CODEC_FREQ_BINS, 1U}, LFM_DTYPE_F32, 2U * LFM3_CODEC_FREQ_BINS * 4U },
        { "codec.blk.0.ln1.weight",        1U, {D, 1U},                    LFM_DTYPE_F32,  D * 4U },
        { "codec.blk.0.ln2.weight",        1U, {D, 1U},                    LFM_DTYPE_F32,  D * 4U },
        { "codec.blk.0.conv_pw1.weight",   2U, {D, 3U * D},                LFM_DTYPE_Q8_0, 3U * D * q8_D },
        { "codec.blk.0.conv_dw.weight",    2U, {CONV_K, D},                LFM_DTYPE_F32,  CONV_K * D * 4U },
        { "codec.blk.0.conv_pw2.weight",   2U, {D, D},                     LFM_DTYPE_Q8_0, D * q8_D },
        { "codec.blk.0.ffn_gate.weight",   2U, {D, FFN},                   LFM_DTYPE_Q8_0, FFN * q8_D },
        { "codec.blk.0.ffn_up.weight",     2U, {D, FFN},                   LFM_DTYPE_Q8_0, FFN * q8_D },
        { "codec.blk.0.ffn_down.weight",   2U, {FFN, D},                   LFM_DTYPE_Q8_0, D * q8_FFN },
        { "codec.blk.1.ln1.weight",        1U, {D, 1U},                    LFM_DTYPE_F32,  D * 4U },
        { "codec.blk.1.ln2.weight",        1U, {D, 1U},                    LFM_DTYPE_F32,  D * 4U },
        { "codec.blk.1.attn_q.weight",     2U, {D, D},                     LFM_DTYPE_Q8_0, D * q8_D },
        { "codec.blk.1.attn_k.weight",     2U, {D, KVD},                   LFM_DTYPE_Q8_0, KVD * q8_D },
        { "codec.blk.1.attn_v.weight",     2U, {D, KVD},                   LFM_DTYPE_Q8_0, KVD * q8_D },
        { "codec.blk.1.attn_out.weight",   2U, {D, D},                     LFM_DTYPE_Q8_0, D * q8_D },
        { "codec.blk.1.attn_q_norm.weight",1U, {HD, 1U},                   LFM_DTYPE_F32,  HD * 4U },
        { "codec.blk.1.attn_k_norm.weight",1U, {HD, 1U},                   LFM_DTYPE_F32,  HD * 4U },
        { "codec.blk.1.attn_gate.weight",  2U, {D, HEADS},                 LFM_DTYPE_Q8_0, HEADS * q8_D },
        { "codec.blk.1.ffn_gate.weight",   2U, {D, FFN},                   LFM_DTYPE_Q8_0, FFN * q8_D },
        { "codec.blk.1.ffn_up.weight",     2U, {D, FFN},                   LFM_DTYPE_Q8_0, FFN * q8_D },
        { "codec.blk.1.ffn_down.weight",   2U, {FFN, D},                   LFM_DTYPE_Q8_0, D * q8_FFN }
    };

    uint64_t rel = 0ULL;
    for (int i = 0; i < 25; ++i) {
        w_tensor_info(&gw, defs[i].name, defs[i].nd, defs[i].ne, defs[i].dt, rel);
        rel = (uint64_t)lfm_align_up((size_t)(rel + defs[i].nb), 32U);
    }
    w_pad_align(&gw, 32U);
    TDD_ASSERT(gw.pos + (size_t)rel <= sizeof(g_gguf_blob));
    size_t dbase = gw.pos;
    memset(gw.buf + dbase, 0, (size_t)rel);
    gw.pos += (size_t)rel;

    uint64_t rng = 0x4C0DEC0816ULL;
    rel = 0ULL;
    for (int i = 0; i < 25; ++i) {
        uint8_t *dst = gw.buf + dbase + rel;
        size_t cnt = (size_t)defs[i].ne[0] * defs[i].ne[1];
        if (defs[i].dt == LFM_DTYPE_F32) {
            float *fp = (float *)dst;
            bool is_norm = (strstr(defs[i].name, "ln") || strstr(defs[i].name, "norm"));
            for (size_t j = 0U; j < cnt; ++j) {
                fp[j] = is_norm ? 0.5f : (det_f32(&rng) * 0.05f);
            }
        } else if (defs[i].dt == LFM_DTYPE_F16) {
            uint16_t *hp = (uint16_t *)dst;
            for (size_t j = 0U; j < cnt; ++j) hp[j] = f32_to_f16_bits(det_f32(&rng) * 0.1f);
        } else {
            uint32_t nb = defs[i].ne[0] / 32U;
            for (uint32_t r = 0U; r < defs[i].ne[1]; ++r) {
                for (uint32_t b = 0U; b < nb; ++b) {
                    uint8_t *blk = dst + ((size_t)r * nb + b) * 34U;
                    uint16_t dh = f32_to_f16_bits(0.008f + 0.006f * fabsf(det_f32(&rng)));
                    memcpy(blk, &dh, 2U);
                    int8_t *qs = (int8_t *)(blk + 2U);
                    for (uint32_t q = 0U; q < 32U; ++q) {
                        qs[q] = (int8_t)(det_f32(&rng) * 60.0f);
                    }
                }
            }
        }
        rel = (uint64_t)lfm_align_up((size_t)(rel + defs[i].nb), 32U);
    }

    static LFM_ALIGN64 uint8_t tight_voc_arena[224 * 1024];
    lfm_arena_t arena;
    lfm_arena_init_buf(&arena, tight_voc_arena, sizeof(tight_voc_arena));

    lfm_dual_gguf_t dual = {
        .backbone = { .fd = -1 },
        .mmproj   = { .fd = -1, .map_base = g_gguf_blob, .map_size = gw.pos, .version = 3U, .tensor_count = 25U },
        .is_open  = true
    };
    lfm_vocoder_cfg_t cfg = {
        .n_layers = 2U, .d_model = D, .ffn_dim = FFN, .n_heads = HEADS, .n_kv_heads = KVH,
        .head_dim = HD, .conv_k = CONV_K, .swa_window = SWA, .n_codebooks = CB,
        .vocab_per_cb = VOCAB, .upsample_factor = UPS, .max_batch_m = 6U,
        .rms_eps = 1e-5f, .rope_theta = 1000000.0f,
        .spec_head_mode = LFM_SPEC_HEAD_POLAR_EXP, .spec_mag_clamp_max = 10.0f
    };

    const uint16_t codes[12] = { 1U, 3U, 5U, 7U, 9U, 11U, 2U, 4U, 6U, 8U, 10U, 12U };
    static float pcm_raw[LFM3_CODEC_SAMPLES_PER_FRAME];
    static float pcm_rp_st[LFM3_CODEC_SAMPLES_PER_FRAME];
    static float pcm_rp_mt[LFM3_CODEC_SAMPLES_PER_FRAME];

    lfm_vocoder_ctx_t voc;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_vocoder_init(&voc, &arena, &dual, NULL, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT(arena.offset < sizeof(tight_voc_arena));
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, codes, 1U, pcm_raw), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(tdd_nomalloc_disarm_and_count(), 0);

    double rms = 0.0;
    for (uint32_t i = 0U; i < LFM3_CODEC_SAMPLES_PER_FRAME; ++i) {
        TDD_ASSERT(isfinite(pcm_raw[i]));
        rms += (double)pcm_raw[i] * (double)pcm_raw[i];
    }
    TDD_ASSERT(sqrt(rms / LFM3_CODEC_SAMPLES_PER_FRAME) > 1e-5);

    /* .rpack AoSoA parity (including 1282-row spec_head % 4 != 0 tail panel) + MT */
    static LFM_ALIGN64 uint8_t rp_idx_mem[256 * 1024];
    static LFM_ALIGN64 uint8_t rp_scratch_mem[256 * 1024];
    static LFM_ALIGN64 uint8_t rp_voc_arena[224 * 1024];
    static LFM_ALIGN64 uint8_t rp_tp_arena[256 * 1024];

    lfm_arena_t rp_idx_a, rp_scr_a, rp_voc_a, rp_tp_a;
    lfm_arena_init_buf(&rp_idx_a, rp_idx_mem, sizeof(rp_idx_mem));
    lfm_arena_init_buf(&rp_scr_a, rp_scratch_mem, sizeof(rp_scratch_mem));
    lfm_arena_init_buf(&rp_voc_a, rp_voc_arena, sizeof(rp_voc_arena));
    lfm_arena_init_buf(&rp_tp_a,  rp_tp_arena, sizeof(rp_tp_arena));

    lfm_mmproj_index_t rp_idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&rp_idx, &rp_idx_a, &dual.mmproj), LFM_AUDIO_OK);

    char rp_path[128];
    snprintf(rp_path, sizeof(rp_path), "/tmp/lfm_mmproj_p4_%lu.rpack", (unsigned long)getpid());
    (void)unlink(rp_path);

    lfm_rpack_t rp;
    bool rebuilt = false;
    TDD_ASSERT_EQ_INT(
        lfm_rpack_open_or_build(&rp, &rp_idx_a, &rp_scr_a, rp_path, &dual.mmproj, &rp_idx, &rebuilt),
        LFM_AUDIO_OK);
    TDD_ASSERT(rebuilt == true);

    lfm_threadpool_t tp;
    lfm_tp_cfg_t tpcfg = { .n_threads = 2U, .spin_us = 20U, .pin_cores = false, .reserve_core0 = false };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &rp_tp_a, &tpcfg), LFM_AUDIO_OK);

    lfm_vocoder_ctx_t voc_rp;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_vocoder_init(&voc_rp, &rp_voc_a, &dual, &rp, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc_rp, codes, 1U, pcm_rp_st), LFM_AUDIO_OK);
    lfm_vocoder_reset(&voc_rp);
    TDD_ASSERT_EQ_INT(lfm_vocoder_set_threadpool(&voc_rp, &tp), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc_rp, codes, 1U, pcm_rp_mt), LFM_AUDIO_OK);
    uint64_t rp_hits = tdd_nomalloc_disarm_and_count();

    (void)lfm_vocoder_set_threadpool(&voc_rp, NULL);
    lfm_tp_destroy(&tp);
    lfm_rpack_close(&rp);
    (void)unlink(rp_path);

    TDD_ASSERT_EQ_INT(rp_hits, 0);
    TDD_ASSERT(tdd_max_abs_diff(pcm_raw,   pcm_rp_st, LFM3_CODEC_SAMPLES_PER_FRAME) < 1e-4f);
    TDD_ASSERT(tdd_max_abs_diff(pcm_rp_st, pcm_rp_mt, LFM3_CODEC_SAMPLES_PER_FRAME) < 1e-5f);
}

TDD_TEST(test_real_mmproj_phase4_vocoder_if_present) {
    const char *bb = "models/LFM3-Audio-2B-Q4_K_M.gguf";
    const char *mm = "models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf";
    FILE *fp = fopen(mm, "rb");
    if (!fp) {
        bb = "../models/LFM3-Audio-2B-Q4_K_M.gguf";
        mm = "../models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf";
        fp = fopen(mm, "rb");
    }
    if (!fp) {
        printf("  [SKIP] real mmproj GGUF not present for Phase 4 check\n");
        return;
    }
    fclose(fp);

    lfm_dual_gguf_t dual;
    TDD_ASSERT_EQ_INT(lfm_dual_gguf_open(&dual, bb, mm), LFM_AUDIO_OK);

    /* Verify quant.first.codebook matches algebraic GFSQ [8,7,6,6] FLOOR_HALF LSB-first */
    lfm_arena_t idx_arena;
    lfm_arena_init_buf(&idx_arena, g_mm_arena_mem, sizeof(g_mm_arena_mem));
    lfm_mmproj_index_t idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &idx_arena, &dual.mmproj), LFM_AUDIO_OK);
    const lfm_tensor_view_t *qcb = lfm_mmproj_find(&idx, "a.gen.wav.quant.first.codebook.weight");
    TDD_ASSERT(qcb != NULL && qcb->ne[0] == 4U && qcb->ne[1] == 2016U);
    const uint32_t fsq_lvl[4] = { 8U, 7U, 6U, 6U };
    for (uint32_t c = 0U; c < 2016U; ++c) {
        float row[4] = {0}, alg[4] = {0};
        uint16_t code1 = (uint16_t)c;
        TDD_ASSERT_EQ_INT(lfm_embed_add_row(qcb, c, row, 4U), LFM_AUDIO_OK);
        TDD_ASSERT_EQ_INT(lfm_fsq_decode_indices(&code1, 1U, fsq_lvl, 4U,
                                                 LFM_FSQ_NORM_FLOOR_HALF, false, alg),
                          LFM_AUDIO_OK);
        TDD_ASSERT(tdd_max_abs_diff(row, alg, 4U) < 1e-6f);
    }

    static LFM_ALIGN64 uint8_t real_voc_arena[8 * 1024 * 1024];
    static LFM_ALIGN64 uint8_t real_tp_arena[256 * 1024];
    static float pcm_st[2 * LFM3_CODEC_SAMPLES_PER_FRAME];
    static float pcm_mt[2 * LFM3_CODEC_SAMPLES_PER_FRAME];

    lfm_arena_t voc_arena, tp_arena;
    lfm_arena_init_buf(&voc_arena, real_voc_arena, sizeof(real_voc_arena));
    lfm_arena_init_buf(&tp_arena,  real_tp_arena,  sizeof(real_tp_arena));

    lfm_vocoder_cfg_t cfg = {0};
    cfg.max_batch_m = 12U;
    cfg.rms_eps     = 1e-5f;

    lfm_vocoder_ctx_t voc;
    lfm_threadpool_t tp;
    lfm_tp_cfg_t tpcfg = { .n_threads = 2U, .spin_us = 20U, .pin_cores = false, .reserve_core0 = false };
    TDD_ASSERT_EQ_INT(lfm_tp_init(&tp, &tp_arena, &tpcfg), LFM_AUDIO_OK);

    const uint16_t codes[24] = {
        120U, 340U, 560U, 780U, 910U, 1024U, 1200U, 1450U, 1600U, 1750U, 1900U, 2000U,
        15U,  250U, 410U, 620U, 830U, 1001U, 1111U, 1333U, 1555U, 1777U, 1888U, 1999U
    };

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(lfm_vocoder_init(&voc, &voc_arena, &dual, NULL, &cfg), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(voc.cfg.n_layers, 8U);
    TDD_ASSERT_EQ_INT(voc.cfg.d_model, 512U);
    TDD_ASSERT_EQ_INT(voc.cfg.ffn_dim, 2304U);
    TDD_ASSERT_EQ_INT(voc.cfg.n_heads, 8U);
    TDD_ASSERT_EQ_INT(voc.cfg.n_kv_heads, 2U);
    TDD_ASSERT_EQ_INT(voc.cfg.head_dim, 64U);
    TDD_ASSERT_EQ_INT(voc.cfg.conv_k, 7U);
    TDD_ASSERT_EQ_INT(voc.cfg.swa_window, 30U);
    TDD_ASSERT_EQ_INT(voc.cfg.vocab_per_cb, 2016U);
    TDD_ASSERT(voc.cfg.use_algebraic_fsq == true);
    TDD_ASSERT_EQ_INT(voc.cfg.spec_head_mode, LFM_SPEC_HEAD_POLAR_EXP);
    TDD_ASSERT_NEAR(voc.cfg.rope_theta, 1000000.0f, 1e-1f);
    TDD_ASSERT(voc_arena.offset < 2U * 1024U * 1024U);

    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, codes, 2U, pcm_st), LFM_AUDIO_OK);

    lfm_vocoder_reset(&voc);
    TDD_ASSERT_EQ_INT(lfm_vocoder_set_threadpool(&voc, &tp), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_vocoder_decode_frames(&voc, codes, 2U, pcm_mt), LFM_AUDIO_OK);
    uint64_t hits = tdd_nomalloc_disarm_and_count();

    (void)lfm_vocoder_set_threadpool(&voc, NULL);
    lfm_tp_destroy(&tp);
    lfm_dual_gguf_close(&dual);

    TDD_ASSERT_EQ_INT(hits, 0);
    TDD_ASSERT(tdd_max_abs_diff(pcm_st, pcm_mt, 2U * LFM3_CODEC_SAMPLES_PER_FRAME) == 0.0f);

    double rms = 0.0;
    for (uint32_t i = 0U; i < 2U * LFM3_CODEC_SAMPLES_PER_FRAME; ++i) {
        TDD_ASSERT(isfinite(pcm_st[i]));
        rms += (double)pcm_st[i] * (double)pcm_st[i];
    }
    rms = sqrt(rms / (double)(2U * LFM3_CODEC_SAMPLES_PER_FRAME));
    printf("    [REAL-MMPROJ-VOC] arena=%zu KB / 8192 KB, 2f_rms=%.5f\n",
           voc_arena.offset / 1024U, rms);
    TDD_ASSERT(rms > 1e-4);
}

TDD_TEST(test_phase3_depth_oom_shape_and_topk_hardening) {
    /* Verify Phase 3 rejects malformed 1D norm shapes, propagates OOM instead of
     * silently NULLing present F16 optional norms, and rejects 256 < top_k < vocab. */
    const uint32_t D = 32U, FFN = 64U, BB = 64U, HEADS = 4U, KVH = 2U, HD = 8U;
    const uint32_t CB = 12U, VOCAB = 300U;
    const size_t q8_D   = (D / 32U) * 34U;
    const size_t q8_FFN = (FFN / 32U) * 34U;
    const size_t q8_BB  = (BB / 32U) * 34U;

    typedef struct { const char *name; uint32_t nd; uint32_t ne[2]; lfm_dtype_t dt; size_t nb; } ddef_t;
    for (int mode = 0; mode < 3; ++mode) {
        /* mode 0: malformed head_norm len (D instead of 12*D) -> ERR_FORMAT
         * mode 1: F16 optional final_norm under tight arena   -> ERR_NOMEM
         * mode 2: valid GGUF with vocab=300                  -> top_k=260 ERR_INVAL, 64/500 OK */
        uint32_t hn_elems   = (mode == 0) ? D : (CB * D);
        lfm_dtype_t fn_dt   = (mode == 1) ? LFM_DTYPE_F16 : LFM_DTYPE_F32;
        size_t fn_bytes     = (mode == 1) ? (D * 2U) : (D * 4U);

        ddef_t defs[17] = {
            { "depth.input_proj.weight",       2U, {BB, D},          LFM_DTYPE_Q8_0, D * q8_BB },
            { "depth.mask_embd.weight",        2U, {D, CB},          LFM_DTYPE_F16,  CB * D * 2U },
            { "depth.cb_embd.weight",          2U, {D, CB * VOCAB},  LFM_DTYPE_Q8_0, CB * VOCAB * q8_D },
            { "depth.lm_heads.weight",         2U, {D, CB * VOCAB},  LFM_DTYPE_Q8_0, CB * VOCAB * q8_D },
            { "depth.norm.weight",             1U, {D, 1U},          fn_dt,          fn_bytes },
            { "depth.head_norm.weight",        1U, {hn_elems, 1U},   LFM_DTYPE_F32,  hn_elems * 4U },
            { "depth.blk.0.attn_norm.weight",  1U, {D, 1U},          LFM_DTYPE_F32,  D * 4U },
            { "depth.blk.0.ffn_norm.weight",   1U, {D, 1U},          LFM_DTYPE_F32,  D * 4U },
            { "depth.blk.0.attn_q_norm.weight",1U, {HD, 1U},         LFM_DTYPE_F32,  HD * 4U },
            { "depth.blk.0.attn_k_norm.weight",1U, {HD, 1U},         LFM_DTYPE_F32,  HD * 4U },
            { "depth.blk.0.attn_q.weight",     2U, {D, D},           LFM_DTYPE_Q8_0, D * q8_D },
            { "depth.blk.0.attn_k.weight",     2U, {D, KVH * HD},    LFM_DTYPE_Q8_0, KVH * HD * q8_D },
            { "depth.blk.0.attn_v.weight",     2U, {D, KVH * HD},    LFM_DTYPE_Q8_0, KVH * HD * q8_D },
            { "depth.blk.0.attn_out.weight",   2U, {D, D},           LFM_DTYPE_Q8_0, D * q8_D },
            { "depth.blk.0.ffn_gate.weight",   2U, {D, FFN},         LFM_DTYPE_Q8_0, FFN * q8_D },
            { "depth.blk.0.ffn_up.weight",     2U, {D, FFN},         LFM_DTYPE_Q8_0, FFN * q8_D },
            { "depth.blk.0.ffn_down.weight",   2U, {FFN, D},         LFM_DTYPE_Q8_0, D * q8_FFN }
        };

        gguf_writer_t gw = { g_gguf_blob, sizeof(g_gguf_blob), 0U };
        w_u32(&gw, 0x46554747U);
        w_u32(&gw, 3U);
        w_u64(&gw, 17ULL);
        w_u64(&gw, 0ULL);

        uint64_t rel = 0ULL;
        for (int i = 0; i < 17; ++i) {
            w_tensor_info(&gw, defs[i].name, defs[i].nd, defs[i].ne, defs[i].dt, rel);
            rel = (uint64_t)lfm_align_up((size_t)(rel + defs[i].nb), 32U);
        }
        w_pad_align(&gw, 32U);
        TDD_ASSERT(gw.pos + (size_t)rel <= sizeof(g_gguf_blob));
        size_t dbase = gw.pos;
        memset(gw.buf + dbase, 0, (size_t)rel);
        gw.pos += (size_t)rel;

        uint64_t rng = 0x3D3970C0FFEEULL;
        rel = 0ULL;
        for (int i = 0; i < 17; ++i) {
            uint8_t *dst = gw.buf + dbase + rel;
            size_t cnt = (size_t)defs[i].ne[0] * defs[i].ne[1];
            if (defs[i].dt == LFM_DTYPE_F32) {
                float one = 1.0f;
                for (size_t j = 0U; j < cnt; ++j) memcpy(dst + j * 4U, &one, 4U);
            } else if (defs[i].dt == LFM_DTYPE_F16) {
                uint16_t h = f32_to_f16_bits(0.05f);
                for (size_t j = 0U; j < cnt; ++j) memcpy(dst + j * 2U, &h, 2U);
            } else {
                uint32_t nb = defs[i].ne[0] / 32U;
                for (uint32_t r = 0U; r < defs[i].ne[1]; ++r) {
                    for (uint32_t b = 0U; b < nb; ++b) {
                        uint8_t *blk = dst + ((size_t)r * nb + b) * 34U;
                        uint16_t dh = f32_to_f16_bits(0.01f);
                        memcpy(blk, &dh, 2U);
                        int8_t *qs = (int8_t *)(blk + 2U);
                        for (uint32_t q = 0U; q < 32U; ++q) qs[q] = (int8_t)(det_f32(&rng) * 30.0f);
                    }
                }
            }
            rel = (uint64_t)lfm_align_up((size_t)(rel + defs[i].nb), 32U);
        }

        lfm_dual_gguf_t dual = {
            .backbone = { .fd = -1 },
            .mmproj   = { .fd = -1, .map_base = g_gguf_blob, .map_size = gw.pos, .version = 3U, .tensor_count = 17U },
            .is_open  = true
        };
        lfm_depth_cfg_t cfg = {
            .n_layers = 1U, .d_model = D, .ffn_dim = FFN, .backbone_dim = BB,
            .n_heads = HEADS, .n_kv_heads = KVH, .head_dim = HD,
            .n_codebooks = CB, .vocab_per_cb = VOCAB, .end_audio_code = VOCAB - 1U,
            .rms_eps = 1e-5f, .rope_theta = 1000000.0f
        };

        lfm_depth_ctx_t ctx;
        if (mode == 0) {
            lfm_arena_t arena;
            lfm_arena_init_buf(&arena, g_mm_arena_mem, 256U * 1024U);
            TDD_ASSERT_EQ_INT(lfm_depth_init(&ctx, &arena, &dual, NULL, &cfg), LFM_AUDIO_ERR_FORMAT);
        } else if (mode == 1) {
            /* Measure exact index bytes first so tight arena has room for index ONLY,
             * forcing depth.norm.weight (F16) lfm_tensor_to_f32_arena() to fail OOM. */
            lfm_arena_t meas;
            lfm_arena_init_buf(&meas, g_mm_arena_mem, 256U * 1024U);
            lfm_mmproj_index_t tmp_idx;
            TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&tmp_idx, &meas, &dual.mmproj), LFM_AUDIO_OK);
            size_t tight_sz = meas.offset + 64U;
            static LFM_ALIGN64 uint8_t tight_oom_buf[32 * 1024];
            TDD_ASSERT(tight_sz <= sizeof(tight_oom_buf));
            lfm_arena_t arena;
            lfm_arena_init_buf(&arena, tight_oom_buf, tight_sz);
            TDD_ASSERT_EQ_INT(lfm_depth_init(&ctx, &arena, &dual, NULL, &cfg), LFM_AUDIO_ERR_NOMEM);
        } else {
            lfm_arena_t arena;
            lfm_arena_init_buf(&arena, g_mm_arena_mem, 256U * 1024U);
            TDD_ASSERT_EQ_INT(lfm_depth_init(&ctx, &arena, &dual, NULL, &cfg), LFM_AUDIO_OK);

            float h_in[64];
            for (uint32_t i = 0U; i < BB; ++i) h_in[i] = 0.05f * sinf((float)i * 0.2f);
            uint16_t codes_out[12];
            uint64_t sample_rng = 0x987654321ULL;
            lfm_depth_sample_cfg_t scfg = {
                .temperature = 0.8f, .top_k = 260U, .repetition_penalty = 1.0f
            };
            TDD_ASSERT_EQ_INT(lfm_depth_decode_frame_ex(&ctx, h_in, &scfg, &sample_rng, codes_out),
                              LFM_AUDIO_ERR_INVAL);

            scfg.top_k = 64U;
            TDD_ASSERT_EQ_INT(lfm_depth_decode_frame_ex(&ctx, h_in, &scfg, &sample_rng, codes_out),
                              LFM_AUDIO_OK);

            scfg.top_k = 500U; /* >= vocab (300): disables top_k filter cleanly */
            TDD_ASSERT_EQ_INT(lfm_depth_decode_frame_ex(&ctx, h_in, &scfg, &sample_rng, codes_out),
                              LFM_AUDIO_OK);
        }
    }
}

int main(void) {
    TDD_RUN(test_mmproj_gguf_v3_index_f16_q4_0_and_q8_0_roundtrip);
    TDD_RUN(test_mmproj_find_any_bf16_gemm_and_clip_kv);
    TDD_RUN(test_mmproj_ubsan_unaligned_and_empty_kv_arena);
    TDD_RUN(test_q4_k_and_q6_k_dequant_simd_mt_and_gguf_parity);
    TDD_RUN(test_real_mmproj_gguf_meta_and_tensors_if_present);
    TDD_RUN(test_phase2_gguf_zero_copy_no_f32_expansion);
    TDD_RUN(test_phase3_depth_gguf_zero_copy_no_f32_expansion);
    TDD_RUN(test_real_mmproj_phase3_depth_if_present);
    TDD_RUN(test_phase4_gguf_zero_copy_no_f32_expansion_and_rpack);
    TDD_RUN(test_real_mmproj_phase4_vocoder_if_present);
    TDD_RUN(test_phase3_depth_oom_shape_and_topk_hardening);
    return tdd_summary("MMProj GGUF + Q4_K/Q6_K (Step 2.3/2.5/3/4)");
}
