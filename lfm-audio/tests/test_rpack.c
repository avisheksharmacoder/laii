#include "lfm_rpack.h"
#include "tdd_harness.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static LFM_ALIGN64 uint8_t g_rp_idx_arena[4 * 1024 * 1024];
static LFM_ALIGN64 uint8_t g_rp_scratch[2 * 1024 * 1024];
static LFM_ALIGN64 uint8_t g_rp_gguf_buf[512 * 1024];

typedef struct {
    uint8_t *buf;
    size_t   pos;
} rw_buf_t;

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

static void rb_write(rw_buf_t *w, const void *p, size_t n) {
    memcpy(w->buf + w->pos, p, n);
    w->pos += n;
}
static void rb_u32(rw_buf_t *w, uint32_t v) { rb_write(w, &v, 4U); }
static void rb_u64(rw_buf_t *w, uint64_t v) { rb_write(w, &v, 8U); }
static void rb_str(rw_buf_t *w, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    rb_u64(w, n);
    rb_write(w, s, (size_t)n);
}
static void rb_tinfo(rw_buf_t *w, const char *name, const uint32_t ne[2],
                     lfm_dtype_t dt, uint64_t rel_off) {
    rb_str(w, name);
    rb_u32(w, 2U);
    rb_u64(w, ne[0]);
    rb_u64(w, ne[1]);
    rb_u32(w, (uint32_t)dt);
    rb_u64(w, rel_off);
}

static bool flip_file_byte(const char *path, size_t offset, uint8_t mask) {
    int fd = open(path, O_RDWR);
    if (fd < 0) return false;
    uint8_t b = 0U;
    bool ok = (pread(fd, &b, 1U, (off_t)offset) == 1);
    if (ok) {
        b ^= mask;
        ok = (pwrite(fd, &b, 1U, (off_t)offset) == 1);
    }
    (void)close(fd);
    return ok;
}

static size_t build_v1_gguf_blob(uint64_t *rng) {
    const uint32_t rows = 16U, cols = 64U;
    static uint8_t raw_q4[16 * 2 * 18], raw_q8[16 * 2 * 34];
    static uint16_t raw_f16[16 * 64];

    for (uint32_t r = 0U; r < rows; r++) {
        for (uint32_t b = 0U; b < 2U; b++) {
            uint16_t dh = f32_to_f16(0.02f + 0.02f * fabsf(det_f32(rng)));
            uint8_t *q4 = raw_q4 + ((size_t)r * 2U + b) * 18U;
            memcpy(q4, &dh, 2U);
            for (uint32_t j = 0U; j < 16U; j++) q4[2U + j] = (uint8_t)((r + b + j) & 0xFFU);

            uint8_t *q8 = raw_q8 + ((size_t)r * 2U + b) * 34U;
            memcpy(q8, &dh, 2U);
            for (uint32_t j = 0U; j < 32U; j++) q8[2U + j] = (uint8_t)((int8_t)(det_f32(rng) * 90.0f));
        }
        for (uint32_t c = 0U; c < cols; c++) raw_f16[r * cols + c] = f32_to_f16(det_f32(rng));
    }

    rw_buf_t w = { g_rp_gguf_buf, 0U };
    rb_u32(&w, 0x46554747U);
    rb_u32(&w, 3U);
    rb_u64(&w, 3U);
    rb_u64(&w, 0U);
    uint32_t dims[2] = {cols, rows};
    uint64_t off0 = 0U;
    uint64_t off1 = (uint64_t)lfm_align_up(sizeof(raw_q4), 32U);
    uint64_t off2 = (uint64_t)lfm_align_up(off1 + sizeof(raw_q8), 32U);
    rb_tinfo(&w, "a.blk.0.ffn_gate.weight",    dims, LFM_DTYPE_Q4_0, off0);
    rb_tinfo(&w, "depth.blk.0.attn_q.weight",  dims, LFM_DTYPE_Q8_0, off1);
    rb_tinfo(&w, "codec.blk.0.attn_q.weight",  dims, LFM_DTYPE_F16,  off2);
    size_t dstart = lfm_align_up(w.pos, 32U);
    memset(w.buf + w.pos, 0, dstart - w.pos);
    w.pos = dstart;
    memcpy(w.buf + dstart + off0, raw_q4, sizeof(raw_q4));
    memcpy(w.buf + dstart + off1, raw_q8, sizeof(raw_q8));
    memcpy(w.buf + dstart + off2, raw_f16, sizeof(raw_f16));
    w.pos = dstart + (size_t)off2 + sizeof(raw_f16);
    return w.pos;
}

TDD_TEST(test_rpack_v1_build_open_fallback_and_prewarm) {
    uint64_t rng = 0x1020304050607080ULL;
    size_t gsz = build_v1_gguf_blob(&rng);
    lfm_gguf_file_t gf = {
        .fd = -1, .map_base = g_rp_gguf_buf, .map_size = gsz, .version = 3U, .tensor_count = 3U
    };

    lfm_arena_t idx_arena, scratch;
    lfm_arena_init_buf(&idx_arena, g_rp_idx_arena, sizeof(g_rp_idx_arena));
    lfm_arena_init_buf(&scratch,   g_rp_scratch,   sizeof(g_rp_scratch));

    lfm_mmproj_index_t idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &idx_arena, &gf), LFM_AUDIO_OK);

    char rp_path[128];
    snprintf(rp_path, sizeof(rp_path), "/tmp/lfm_rpack_t1_%lu.rpack", (unsigned long)getpid());
    (void)unlink(rp_path);

    lfm_rpack_t rp;
    bool rebuilt = false;

    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(
        lfm_rpack_open_or_build(&rp, &idx_arena, &scratch, rp_path, &gf, &idx, &rebuilt),
        LFM_AUDIO_OK);
    TDD_ASSERT(rebuilt == true);
    TDD_ASSERT_EQ_INT(rp.hdr.version, LFM_RPACK_VERSION);
    TDD_ASSERT_EQ_INT(rp.hdr.n_tensors, 2U); /* F16 stays out of .rpack */
    TDD_ASSERT(lfm_rpack_matches_gguf(&rp, &gf));
    TDD_ASSERT_EQ_INT(lfm_rpack_verify_payload(&rp), LFM_AUDIO_OK);

    size_t warmed = 0U;
    TDD_ASSERT_EQ_INT(lfm_rpack_prewarm(&rp, true, &warmed), LFM_AUDIO_OK);
    TDD_ASSERT(warmed == rp.map_size);

    const lfm_tensor_view_t *vq4 = lfm_rpack_resolve_layer(&rp, &idx, "a.blk.%u.ffn_gate.weight", 0U);
    const lfm_tensor_view_t *vq8 = lfm_rpack_resolve_layer(&rp, &idx, "depth.blk.%u.attn_q.weight", 0U);
    const lfm_tensor_view_t *vf16 = lfm_rpack_resolve_or_fallback(&rp, &idx, "codec.blk.0.attn_q.weight");
    const char *const al[2] = { "missing.weight", "a.blk.0.ffn_gate.weight" };
    const lfm_tensor_view_t *vany = lfm_rpack_resolve_any(&rp, &idx, al, 2U);

    TDD_ASSERT(vq4 != NULL && vq4->dtype == LFM_DTYPE_Q4_0_AOSOA && vany == vq4);
    TDD_ASSERT(vq8 != NULL && vq8->dtype == LFM_DTYPE_Q8_0_AOSOA);
    TDD_ASSERT(vf16 != NULL && vf16->dtype == LFM_DTYPE_F16);

    float X[2 * 64], y_rp[2 * 16], y_gg[2 * 16];
    for (uint32_t i = 0U; i < 2U * 64U; i++) X[i] = det_f32(&rng);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(vq4, NULL, X, 2U, y_rp), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(lfm_mmproj_find(&idx, "a.blk.0.ffn_gate.weight"),
                                          NULL, X, 2U, y_gg), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y_rp, y_gg, 32U) < 1e-4f);

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);

    lfm_rpack_close(&rp);
    lfm_rpack_close(&rp); /* idempotent */

    /* Second open_or_build must hit cached mmap with rebuilt=false */
    rebuilt = true;
    TDD_ASSERT_EQ_INT(
        lfm_rpack_open_or_build(&rp, &idx_arena, &scratch, rp_path, &gf, &idx, &rebuilt),
        LFM_AUDIO_OK);
    TDD_ASSERT(rebuilt == false);
    lfm_rpack_close(&rp);
    (void)unlink(rp_path);
}

TDD_TEST(test_rpack_corruption_stale_gguf_and_truncation_guards) {
    uint64_t rng = 0x5544332211009988ULL;
    size_t gsz = build_v1_gguf_blob(&rng);
    lfm_gguf_file_t gf = {
        .fd = -1, .map_base = g_rp_gguf_buf, .map_size = gsz, .version = 3U, .tensor_count = 3U
    };

    lfm_arena_t idx_arena, scratch;
    lfm_arena_init_buf(&idx_arena, g_rp_idx_arena, sizeof(g_rp_idx_arena));
    lfm_arena_init_buf(&scratch,   g_rp_scratch,   sizeof(g_rp_scratch));
    lfm_mmproj_index_t idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &idx_arena, &gf), LFM_AUDIO_OK);

    char rp_path[128];
    snprintf(rp_path, sizeof(rp_path), "/tmp/lfm_rpack_t2_%lu.rpack", (unsigned long)getpid());
    TDD_ASSERT_EQ_INT(lfm_rpack_build_from_mmproj(rp_path, &gf, &idx, &scratch), LFM_AUDIO_OK);

    lfm_rpack_t rp;
    /* 1. Mutate source GGUF tail byte -> stale cache detection rejects open */
    g_rp_gguf_buf[gsz - 1U] ^= 0x01U;
    TDD_ASSERT_EQ_INT(lfm_rpack_open(&rp, &idx_arena, rp_path, &gf, false), LFM_AUDIO_ERR_FORMAT);
    g_rp_gguf_buf[gsz - 1U] ^= 0x01U;

    /* 2. Flip header byte -> open rejects */
    TDD_ASSERT(flip_file_byte(rp_path, offsetof(lfm_rpack_header_t, flags), 0x80U));
    TDD_ASSERT_EQ_INT(lfm_rpack_open(&rp, &idx_arena, rp_path, &gf, false), LFM_AUDIO_ERR_FORMAT);
    TDD_ASSERT(flip_file_byte(rp_path, offsetof(lfm_rpack_header_t, flags), 0x80U));

    /* 3. Flip directory byte -> open rejects */
    TDD_ASSERT(flip_file_byte(rp_path, sizeof(lfm_rpack_header_t) + 4U, 0x01U));
    TDD_ASSERT_EQ_INT(lfm_rpack_open(&rp, &idx_arena, rp_path, &gf, false), LFM_AUDIO_ERR_FORMAT);
    TDD_ASSERT(flip_file_byte(rp_path, sizeof(lfm_rpack_header_t) + 4U, 0x01U));

    /* 4. Flip payload byte -> verify=false opens, verify=true rejects */
    struct stat sb;
    TDD_ASSERT_EQ_INT(stat(rp_path, &sb), 0);
    size_t pay_byte = (size_t)sb.st_size - 8U;
    TDD_ASSERT(flip_file_byte(rp_path, pay_byte, 0x40U));
    TDD_ASSERT_EQ_INT(lfm_rpack_open(&rp, &idx_arena, rp_path, &gf, false), LFM_AUDIO_OK);
    lfm_rpack_close(&rp);
    TDD_ASSERT_EQ_INT(lfm_rpack_open(&rp, &idx_arena, rp_path, &gf, true), LFM_AUDIO_ERR_FORMAT);
    TDD_ASSERT(flip_file_byte(rp_path, pay_byte, 0x40U));

    /* 5. Truncate by 1 byte -> open rejects */
    TDD_ASSERT_EQ_INT(truncate(rp_path, sb.st_size - 1), 0);
    TDD_ASSERT_EQ_INT(lfm_rpack_open(&rp, &idx_arena, rp_path, &gf, false), LFM_AUDIO_ERR_FORMAT);
    (void)unlink(rp_path);
}

TDD_TEST(test_rpack_v2_kquant_sidecar_and_real_mmproj_parity) {
    /* Synthetic v2 sidecar containing Q4_K + Q6_K -> Q4_K_AOSOA(112) + Q6_K_AOSOA(114) */
    const uint32_t rows = 11U, cols = 256U;
    static uint8_t raw_q4k[11 * LFM_Q4_K_BLOCK_BYTES];
    static uint8_t raw_q6k[11 * LFM_Q6_K_BLOCK_BYTES];
    uint64_t rng = 0x8899AABBCCDDEEFFULL;

    for (uint32_t r = 0U; r < rows; r++) {
        uint8_t *b4 = raw_q4k + (size_t)r * LFM_Q4_K_BLOCK_BYTES;
        uint16_t dh = f32_to_f16(0.02f), dmh = f32_to_f16(0.008f);
        memcpy(b4, &dh, 2U);
        memcpy(b4 + 2U, &dmh, 2U);
        for (uint32_t i = 4U; i < LFM_Q4_K_BLOCK_BYTES; i++) b4[i] = (uint8_t)((r + i) & 0xFFU);

        uint8_t *b6 = raw_q6k + (size_t)r * LFM_Q6_K_BLOCK_BYTES;
        for (uint32_t i = 0U; i < 208U; i++) b6[i] = (uint8_t)((r * 3U + i * 7U) & 0xFFU);
        memcpy(b6 + 208U, &dh, 2U);
    }

    rw_buf_t w = { g_rp_gguf_buf, 0U };
    rb_u32(&w, 0x46554747U);
    rb_u32(&w, 3U);
    rb_u64(&w, 2U);
    rb_u64(&w, 0U);
    uint32_t dims[2] = {cols, rows};
    uint64_t off_q6k = (uint64_t)lfm_align_up(sizeof(raw_q4k), 32U);
    rb_tinfo(&w, "a.blk.0.ffn_gate.weight", dims, LFM_DTYPE_Q4_K, 0U);
    rb_tinfo(&w, "a.blk.2.ffn_down.weight", dims, LFM_DTYPE_Q6_K, off_q6k);
    size_t dstart = lfm_align_up(w.pos, 32U);
    memset(w.buf + w.pos, 0, dstart - w.pos);
    memcpy(w.buf + dstart, raw_q4k, sizeof(raw_q4k));
    memcpy(w.buf + dstart + off_q6k, raw_q6k, sizeof(raw_q6k));
    size_t gsz = dstart + (size_t)off_q6k + sizeof(raw_q6k);

    lfm_gguf_file_t gf = {
        .fd = -1, .map_base = g_rp_gguf_buf, .map_size = gsz, .version = 3U, .tensor_count = 2U
    };
    lfm_arena_t idx_arena, scratch;
    lfm_arena_init_buf(&idx_arena, g_rp_idx_arena, sizeof(g_rp_idx_arena));
    lfm_arena_init_buf(&scratch,   g_rp_scratch,   sizeof(g_rp_scratch));
    lfm_mmproj_index_t idx;
    TDD_ASSERT_EQ_INT(lfm_mmproj_index_open(&idx, &idx_arena, &gf), LFM_AUDIO_OK);

    char rp_path[128];
    snprintf(rp_path, sizeof(rp_path), "/tmp/lfm_rpack_v2_%lu.rpack", (unsigned long)getpid());
    (void)unlink(rp_path);

    lfm_rpack_t rp;
    bool rebuilt = false;
    tdd_nomalloc_arm();
    TDD_ASSERT_EQ_INT(
        lfm_rpack_open_or_build(&rp, &idx_arena, &scratch, rp_path, &gf, &idx, &rebuilt),
        LFM_AUDIO_OK);
    TDD_ASSERT(rebuilt == true);
    TDD_ASSERT_EQ_INT(rp.hdr.version, LFM_RPACK_VERSION_V2);
    TDD_ASSERT_EQ_INT(rp.hdr.n_tensors, 2U);
    TDD_ASSERT_EQ_INT(lfm_rpack_verify_payload(&rp), LFM_AUDIO_OK);

    const lfm_tensor_view_t *vq4k = lfm_rpack_find(&rp, "a.blk.0.ffn_gate.weight");
    const lfm_tensor_view_t *vq6k = lfm_rpack_find(&rp, "a.blk.2.ffn_down.weight");
    TDD_ASSERT(vq4k != NULL && vq4k->dtype == LFM_DTYPE_Q4_K_AOSOA);
    TDD_ASSERT(vq6k != NULL && vq6k->dtype == LFM_DTYPE_Q6_K_AOSOA);

    float X[3 * 256], y_rp[3 * 11], y_gg[3 * 11];
    for (uint32_t i = 0U; i < 3U * 256U; i++) X[i] = det_f32(&rng);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(vq4k, NULL, X, 3U, y_rp), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(lfm_mmproj_find(&idx, "a.blk.0.ffn_gate.weight"),
                                          NULL, X, 3U, y_gg), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y_rp, y_gg, 33U) < 1e-4f);

    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(vq6k, NULL, X, 3U, y_rp), LFM_AUDIO_OK);
    TDD_ASSERT_EQ_INT(lfm_gemm_f32_weight(lfm_mmproj_find(&idx, "a.blk.2.ffn_down.weight"),
                                          NULL, X, 3U, y_gg), LFM_AUDIO_OK);
    TDD_ASSERT(tdd_max_abs_diff(y_rp, y_gg, 33U) < 1e-4f);

    uint64_t hits = tdd_nomalloc_disarm_and_count();
    TDD_ASSERT_EQ_INT(hits, 0);
    lfm_rpack_close(&rp);
    (void)unlink(rp_path);
}

int main(void) {
    TDD_RUN(test_rpack_v1_build_open_fallback_and_prewarm);
    TDD_RUN(test_rpack_corruption_stale_gguf_and_truncation_guards);
    TDD_RUN(test_rpack_v2_kquant_sidecar_and_real_mmproj_parity);
    return tdd_summary("RPACK v1/v2 Zero-Copy Cache (Step 2.4)");
}
