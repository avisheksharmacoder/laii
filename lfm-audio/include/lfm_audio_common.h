#ifndef LFM_AUDIO_COMMON_H
#define LFM_AUDIO_COMMON_H

#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LFM_CACHE_LINE 64U
#define LFM_ALIGN64    _Alignas(64)

typedef enum {
    LFM_AUDIO_OK           =  0,
    LFM_AUDIO_ERR_NOT_IMPL = -1,
    LFM_AUDIO_ERR_INVAL    = -2,
    LFM_AUDIO_ERR_NOMEM    = -3,
    LFM_AUDIO_ERR_IO       = -4,
    LFM_AUDIO_ERR_FORMAT   = -5,
    LFM_AUDIO_ERR_FULL     = -6,
    LFM_AUDIO_ERR_EMPTY    = -7
} lfm_status_t;

typedef enum {
    LFM_DTYPE_F32        = 0,
    LFM_DTYPE_F16        = 1,
    LFM_DTYPE_Q4_0       = 2,
    LFM_DTYPE_Q8_0       = 8,
    LFM_DTYPE_Q4_K       = 12,  /* GGML Q4_K super-block: 256 weights / 144 B */
    LFM_DTYPE_Q6_K       = 14,  /* GGML Q6_K super-block: 256 weights / 210 B */
    LFM_DTYPE_BF16       = 30,  /* GGML BF16 */
    LFM_DTYPE_Q4_0_AOSOA = 102, /* 4-row 64B-aligned SoA-per-panel Q4_0 + FP32 scales */
    LFM_DTYPE_Q8_0_AOSOA = 108, /* 4-row 64B-aligned SoA-per-panel Q8_0 + FP32 scales */
    LFM_DTYPE_Q4_K_AOSOA = 112, /* 4-row 64B-aligned SoA-per-panel Q4_K + unpacked scales */
    LFM_DTYPE_Q6_K_AOSOA = 114  /* 4-row 64B-aligned SoA-per-panel Q6_K + FP32 scales */
} lfm_dtype_t;

/* Fixed-capacity bump arena (zero runtime malloc after init) */
typedef struct {
    uint8_t *base;
    size_t   cap;
    size_t   offset;
    bool     owns_mem;
} lfm_arena_t;

static inline size_t lfm_align_up(size_t n, size_t align) {
    return (n + align - 1U) & ~(align - 1U);
}

static inline void lfm_arena_init_buf(lfm_arena_t *a, void *buf, size_t cap) {
    a->base     = (uint8_t *)buf;
    a->cap      = cap;
    a->offset   = 0U;
    a->owns_mem = false;
}

static inline void *lfm_arena_alloc(lfm_arena_t *a, size_t bytes, size_t align) {
    if (!a || !a->base) return NULL;
    size_t eff_align = align < 8U ? 8U : align;
    size_t aligned   = lfm_align_up(a->offset, eff_align);
    if (aligned < a->offset || aligned > a->cap || bytes > a->cap - aligned) return NULL;
    void *ptr = a->base + aligned;
    a->offset = aligned + bytes;
    return ptr;
}

static inline void lfm_arena_reset(lfm_arena_t *a) {
    if (a) a->offset = 0U;
}

/* Runtime SIMD capabilities (detected once via CPUID / getauxval) */
typedef struct {
    bool has_avx2;
    bool has_fma;
    bool has_f16c;
    bool has_avx_vnni;
    bool has_neon;
    bool has_fp16;
    bool has_dotprod;
    bool has_i8mm;
} lfm_cpu_caps_t;

/* Q8_0 activation block for fused RMSNorm -> Q8_0 GEMV input */
typedef struct {
    float  scale;
    int8_t qs[32];
} lfm_q8_0_block_t;

/* Canonical LFM3-Audio-2B architectural & V1.0 upstream extractor constants */
#define LFM3_SAMPLE_RATE_IN     16000U
#define LFM3_SAMPLE_RATE_OUT    24000U
#define LFM3_MEL_BINS           128U
#define LFM3_MEL_WIN_LEN        400U
#define LFM3_MEL_HOP_LEN        160U
#define LFM3_MEL_N_FFT          400U
#define LFM3_MEL_FREQ_BINS      201U
#define LFM3_MEL_LOG10_FLOOR    (-12.0f)
#define LFM3_MEL_NORM_OFFSET    (4.0f)
#define LFM3_MEL_NORM_DIVISOR   (4.0f)
#define LFM3_ENC_DIM            768U
#define LFM3_ENC_LAYERS         17U
#define LFM3_BACKBONE_DIM       2048U
#define LFM3_BACKBONE_LAYERS    24U
#define LFM3_SHORTCONV_K7       7U
#define LFM3_SWA_BACKBONE_WIN   256U
#define LFM3_SWA_CODEC_WIN      30U
#define LFM3_FSQ_CODEBOOKS      12U
#define LFM3_MASKGIT_PASSES     3U
#define LFM3_CODEC_UPSAMPLE     6U
#define LFM3_CODEC_N_FFT        1280U
#define LFM3_CODEC_HOP_LEN      320U
#define LFM3_S2S_TEXT_BURST     6U
#define LFM3_S2S_AUDIO_BURST    12U

#ifdef __cplusplus
}
#endif

#endif /* LFM_AUDIO_COMMON_H */
