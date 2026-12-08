#ifndef LFM_GGUF_MMPROJ_H
#define LFM_GGUF_MMPROJ_H

#include "lfm_audio_common.h"
#include "lfm3_ops.h"
#include "lfm_threadpool.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM_AOSOA_MR         4U   /* Rows per AoSoA micro-panel */
#define LFM_QK_K             256U /* GGML K-quant super-block elements */
#define LFM_Q4_K_BLOCK_BYTES 144U /* d(2) + dmin(2) + scales(12) + qs(128) */
#define LFM_Q6_K_BLOCK_BYTES 210U /* ql(128) + qh(64) + scales(16) + d(2) */

/* Per-super-block Q4_K_AOSOA (4 rows x 256 weights) unpacked metadata: 96 B */
typedef struct {
    float   d[4];
    float   dmin[4];
    uint8_t sc[8][4];
    uint8_t m[8][4];
} lfm_q4_k_aosoa_meta_t;

_Static_assert(sizeof(lfm_q4_k_aosoa_meta_t) == 96U,
               "lfm_q4_k_aosoa_meta_t must be 96 bytes");

/* Zero-copy descriptor pointing directly into mapped GGUF / .rpack weight pages */
typedef struct {
    const void *data;      /* Pointer into mmap region (valid while mapping is open) */
    lfm_dtype_t dtype;     /* F32/F16/Q4_0/Q8_0/Q4_K/Q6_K/BF16 or *_AOSOA (102..114) */
    uint32_t    n_dims;    /* 1..4 */
    uint32_t    ne[4];     /* GGML order: ne[0]=cols (contiguous), ne[1]=rows, ... */
    uint64_t    numel;
    size_t      nbytes;
} lfm_tensor_view_t;

typedef struct {
    const char        *name;      /* Non-NUL-terminated slice inside mmap header */
    uint32_t           name_len;
    uint64_t           hash;      /* 64-bit FNV-1a */
    lfm_tensor_view_t  view;
} lfm_mmproj_entry_t;

typedef enum {
    LFM_GGUF_KV_UINT8   = 0,
    LFM_GGUF_KV_INT8    = 1,
    LFM_GGUF_KV_UINT16  = 2,
    LFM_GGUF_KV_INT16   = 3,
    LFM_GGUF_KV_UINT32  = 4,
    LFM_GGUF_KV_INT32   = 5,
    LFM_GGUF_KV_FLOAT32 = 6,
    LFM_GGUF_KV_BOOL    = 7,
    LFM_GGUF_KV_STRING  = 8,
    LFM_GGUF_KV_ARRAY   = 9,
    LFM_GGUF_KV_UINT64  = 10,
    LFM_GGUF_KV_INT64   = 11,
    LFM_GGUF_KV_FLOAT64 = 12
} lfm_gguf_kv_type_t;

typedef struct {
    const char        *key;       /* Non-NUL-terminated slice inside mmap header */
    uint32_t           key_len;
    uint64_t           hash;      /* 64-bit FNV-1a */
    lfm_gguf_kv_type_t type;
    const uint8_t     *val_ptr;   /* Points directly into mapped GGUF bytes */
    size_t             val_nbytes;
} lfm_mmproj_kv_entry_t;

/* Extracted LFM3-Audio hyperparameter bundle (clip.audio.* / clip.gen.audio.* + legacy audio.*) */
typedef struct {
    /* Encoder (Phase 2) */
    uint32_t enc_dim;
    uint32_t enc_proj_dim;
    uint32_t enc_ffn_dim;
    uint32_t enc_layers;
    uint32_t enc_n_heads;
    uint32_t enc_n_kv_heads;
    uint32_t enc_n_mels;
    uint32_t enc_window_size;
    float    enc_rms_eps;
    float    enc_rope_theta;

    /* Depth MaskGIT (Phase 3) */
    uint32_t depth_dim;
    uint32_t depth_proj_dim;
    uint32_t depth_ffn_dim;
    uint32_t depth_layers;
    uint32_t depth_n_heads;
    uint32_t depth_n_kv_heads;
    uint32_t depth_eos_code_id;
    float    depth_rms_eps;
    float    depth_rope_theta;

    /* LiquidCodec Vocoder (Phase 4) */
    uint32_t codec_swa_window;
    float    codec_rms_eps;
    float    codec_rope_theta;

    /* Modality token IDs (S2S / Phase 5) */
    uint32_t text_end_token_id;
    uint32_t im_end_token_id;
} lfm_mmproj_model_meta_t;

/* Arena-backed O(1) open-addressed tensor + KV index for mmproj GGUFs */
typedef struct {
    lfm_mmproj_entry_t    *entries;     /* [n_tensors] */
    uint32_t              *hash_slots;  /* [hash_cap] -> index+1 (0 = empty) */
    uint32_t               n_tensors;
    uint32_t               hash_cap;    /* power of 2 >= 2 * n_tensors */

    lfm_mmproj_kv_entry_t *kvs;         /* [n_kvs] (NULL when n_kvs == 0) */
    uint32_t              *kv_slots;    /* [kv_hash_cap] -> index+1 (0 = empty) */
    uint32_t               n_kvs;
    uint32_t               kv_hash_cap;

    uint32_t               alignment;   /* general.alignment KV (default 32) */
    uint32_t               version;     /* GGUF v2 or v3 */
    const uint8_t         *data_base;
    size_t                 data_bytes;
} lfm_mmproj_index_t;

/* Parse GGUF v2/v3 header, KV table, alignment & tensor directory into arena (0 malloc) */
lfm_status_t lfm_mmproj_index_open(
    lfm_mmproj_index_t    *idx,
    lfm_arena_t           *arena,
    const lfm_gguf_file_t *file);

/* O(1) KV lookup + typed readers (0 malloc) */
const lfm_mmproj_kv_entry_t *lfm_mmproj_kv_find(
    const lfm_mmproj_index_t *idx,
    const char               *key);

bool lfm_mmproj_kv_u32(const lfm_mmproj_index_t *idx, const char *key, uint32_t *out);
bool lfm_mmproj_kv_f32(const lfm_mmproj_index_t *idx, const char *key, float *out);
bool lfm_mmproj_kv_bool(const lfm_mmproj_index_t *idx, const char *key, bool *out);
bool lfm_mmproj_kv_str(const lfm_mmproj_index_t *idx, const char *key,
                       const char **out_ptr, uint32_t *out_len);

/* Populate hyperparameters preferring clip.audio.* / clip.gen.audio.*, fallback to audio.* */
lfm_status_t lfm_mmproj_extract_model_meta(
    const lfm_mmproj_index_t *idx,
    lfm_mmproj_model_meta_t  *out_meta);

/* O(1) exact tensor lookup */
const lfm_tensor_view_t *lfm_mmproj_find(
    const lfm_mmproj_index_t *idx,
    const char               *name);

/* Try multiple alias names in priority order */
const lfm_tensor_view_t *lfm_mmproj_find_any(
    const lfm_mmproj_index_t *idx,
    const char *const        *aliases,
    uint32_t                  n_aliases);

/* Format-string lookup (e.g. "a.blk.%u.conv_pw1.weight") using zero-malloc stack buf */
const lfm_tensor_view_t *lfm_mmproj_find_layer(
    const lfm_mmproj_index_t *idx,
    const char               *fmt,
    uint32_t                  layer_idx);

/* Convert small 1D norms/biases/conv-kernels into 64B-aligned FP32 inside arena.
 * If already F32 and 4-byte aligned, returns zero-copy pointer directly into mmap. */
const float *lfm_tensor_to_f32_arena(
    const lfm_tensor_view_t *t,
    lfm_arena_t             *arena);

/* --------------------------------------------------------------------------
 * Native Q4_K / Q6_K Row Dequantizers & AoSoA Repacker (v1 + v2)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_dequant_q4_k_row(const uint8_t *src, uint32_t n_elems, float *dst);
lfm_status_t lfm_dequant_q6_k_row(const uint8_t *src, uint32_t n_elems, float *dst);

/* Exact 64B-aligned arena byte requirement to repack a 2D Q4_0/Q8_0/Q4_K/Q6_K tensor */
size_t lfm_repack_aosoa_bytes(const lfm_tensor_view_t *src);

/* Load-time repack Q4_0/Q8_0/Q4_K/Q6_K -> *_AOSOA into arena (0 runtime malloc) */
lfm_status_t lfm_tensor_repack_aosoa(
    const lfm_tensor_view_t *src,
    lfm_arena_t             *arena,
    lfm_tensor_view_t       *dst_out);

/* Best-effort repack: converts supported quants into AoSoA if arena fits; else copies *src */
lfm_status_t lfm_tensor_maybe_repack_aosoa(
    const lfm_tensor_view_t *src,
    lfm_arena_t             *arena,
    lfm_tensor_view_t       *dst_out);

/* --------------------------------------------------------------------------
 * Fused Quantized SIMD Linear Algebra & Embedding Lookup (Zero Malloc)
 * -------------------------------------------------------------------------- */

static inline lfm_tensor_view_t lfm_tensor_wrap_f32(const float *ptr,
                                                    uint32_t rows, uint32_t cols) {
    lfm_tensor_view_t v;
    v.data   = ptr;
    v.dtype  = LFM_DTYPE_F32;
    v.n_dims = 2U;
    v.ne[0]  = cols;
    v.ne[1]  = rows;
    v.ne[2]  = 1U;
    v.ne[3]  = 1U;
    v.numel  = (uint64_t)rows * (uint64_t)cols;
    v.nbytes = (size_t)v.numel * sizeof(float);
    return v;
}

typedef struct {
    float   scale;
    int32_t sum_q;
    int8_t  qs[32];
} lfm_q8_act_block_t;

lfm_status_t lfm_quantize_row_q8_act(
    const float        *src,
    uint32_t            n,
    lfm_q8_act_block_t *dst_blocks);

/* Pure single-threaded convenience wrapper (routes through lfm_gemm_f32_weight_mt(NULL, ...)) */
lfm_status_t lfm_gemm_f32_weight(
    const lfm_tensor_view_t *W,
    const float             *bias,
    const float             *X,
    uint32_t                 M,
    float                   *Y);

/* Explicit parallel multi-dtype GEMM/GEMV with 16-row (64B) cache-line row partitioning.
 * Supports F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q6_K, and all 4 *_AOSOA (102..114) types. */
lfm_status_t lfm_gemm_f32_weight_mt(
    lfm_threadpool_t        *tp,
    const lfm_tensor_view_t *W,
    const float             *bias,
    const float             *X,
    uint32_t                 M,
    float                   *Y);

/* Dequantize single row (row_idx) of table [n_rows, dim] and accumulate into dst[dim] */
lfm_status_t lfm_embed_add_row(
    const lfm_tensor_view_t *table,
    uint32_t                 row_idx,
    float                   *dst,
    uint32_t                 dim);

void lfm_mmproj_dump_tensors(const lfm_mmproj_index_t *idx, uint32_t max_print);

#ifdef __cplusplus
}
#endif

#endif /* LFM_GGUF_MMPROJ_H */
