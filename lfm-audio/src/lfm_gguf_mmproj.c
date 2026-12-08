#include "lfm_gguf_mmproj.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LFM_MMPROJ_USE_AVX2 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define LFM_MMPROJ_USE_NEON 1
#endif

#define GGUF_MAGIC_U32  0x46554747U /* "GGUF" little-endian */
#define K_TILE_BLOCKS   256U        /* 256 * 32 = 8192 floats/chunk (bounded stack) */
#define GEMM_MC_MAX     4U
#define GEMM_OUT_GRAIN  16U

/* --------------------------------------------------------------------------
 * Scalar Bit-Cast, Hashing & Endian Helpers (strict-aliasing & UB safe)
 * -------------------------------------------------------------------------- */

static inline uint16_t mm_read_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t mm_read_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int32_t mm_read_i32(const uint8_t *p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t mm_read_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int64_t mm_read_i64(const uint8_t *p) {
    int64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float mm_read_f32(const uint8_t *p) {
    float v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline double mm_read_f64(const uint8_t *p) {
    double v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float mm_u32_to_f32(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float mm_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1FU;
    uint32_t mant = (uint32_t)(h & 0x03FFU);

    if (exp == 0U) {
        if (mant == 0U) return mm_u32_to_f32(sign);
        uint32_t shift = 0U;
        while ((mant & 0x0400U) == 0U) {
            mant <<= 1;
            shift++;
        }
        mant &= 0x03FFU;
        uint32_t f_exp = 127U - 15U + 1U - shift;
        return mm_u32_to_f32(sign | (f_exp << 23) | (mant << 13));
    }
    if (exp == 31U) {
        return mm_u32_to_f32(sign | 0x7F800000U | (mant << 13));
    }
    return mm_u32_to_f32(sign | ((exp + (127U - 15U)) << 23) | (mant << 13));
}

static inline float mm_bf16_to_f32(uint16_t b) {
    return mm_u32_to_f32((uint32_t)b << 16);
}

static inline uint64_t mm_fnv1a64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0U; i < len; i++) {
        h ^= (uint64_t)(uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline void mm_get_scale_min_k4(uint32_t j, const uint8_t *scales,
                                       uint8_t *sc_out, uint8_t *m_out) {
    if (j < 4U) {
        *sc_out = (uint8_t)(scales[j] & 63U);
        *m_out  = (uint8_t)(scales[j + 4U] & 63U);
    } else {
        *sc_out = (uint8_t)((scales[j + 4U] & 0x0FU) | ((scales[j - 4U] >> 6) << 4));
        *m_out  = (uint8_t)((scales[j + 4U] >> 4)     | ((scales[j]      >> 6) << 4));
    }
}

/* --------------------------------------------------------------------------
 * GGUF v2/v3 Parser, Tensor Directory & KV Index
 * -------------------------------------------------------------------------- */

static size_t gguf_kv_fixed_size(uint32_t vtype) {
    switch (vtype) {
    case LFM_GGUF_KV_UINT8:
    case LFM_GGUF_KV_INT8:
    case LFM_GGUF_KV_BOOL:
        return 1U;
    case LFM_GGUF_KV_UINT16:
    case LFM_GGUF_KV_INT16:
        return 2U;
    case LFM_GGUF_KV_UINT32:
    case LFM_GGUF_KV_INT32:
    case LFM_GGUF_KV_FLOAT32:
        return 4U;
    case LFM_GGUF_KV_UINT64:
    case LFM_GGUF_KV_INT64:
    case LFM_GGUF_KV_FLOAT64:
        return 8U;
    default:
        return 0U;
    }
}

static bool gguf_skip_val(const uint8_t **cur, const uint8_t *end,
                          uint32_t vtype, uint32_t depth) {
    if (depth > 16U) return false;
    size_t fsz = gguf_kv_fixed_size(vtype);
    if (fsz > 0U) {
        if ((size_t)(end - *cur) < fsz) return false;
        *cur += fsz;
        return true;
    }
    if (vtype == LFM_GGUF_KV_STRING) {
        if ((size_t)(end - *cur) < 8U) return false;
        uint64_t slen = mm_read_u64(*cur);
        *cur += 8U;
        if (slen > (uint64_t)(end - *cur)) return false;
        *cur += (size_t)slen;
        return true;
    }
    if (vtype == LFM_GGUF_KV_ARRAY) {
        if ((size_t)(end - *cur) < 12U) return false;
        uint32_t elem_type = mm_read_u32(*cur);
        uint64_t count     = mm_read_u64(*cur + 4U);
        *cur += 12U;
        size_t esz = gguf_kv_fixed_size(elem_type);
        if (esz > 0U) {
            if (count > (uint64_t)(end - *cur) / esz) return false;
            *cur += (size_t)count * esz;
            return true;
        }
        for (uint64_t i = 0U; i < count; i++) {
            if (!gguf_skip_val(cur, end, elem_type, depth + 1U)) return false;
        }
        return true;
    }
    return false;
}

static size_t mm_ggml_tensor_nbytes(lfm_dtype_t dtype, const uint32_t ne[4], uint32_t n_dims) {
    if (n_dims == 0U || n_dims > 4U) return 0U;
    uint64_t cols = (uint64_t)ne[0];
    uint64_t rows = 1ULL;
    for (uint32_t d = 1U; d < n_dims; d++) {
        if (ne[d] == 0U) return 0U;
        if (rows > UINT64_MAX / ne[d]) return 0U;
        rows *= ne[d];
    }
    if (cols == 0U) return 0U;

    size_t row_bytes = 0U;
    switch (dtype) {
    case LFM_DTYPE_F32:
        if (cols > SIZE_MAX / 4U) return 0U;
        row_bytes = (size_t)cols * 4U;
        break;
    case LFM_DTYPE_F16:
    case LFM_DTYPE_BF16:
        if (cols > SIZE_MAX / 2U) return 0U;
        row_bytes = (size_t)cols * 2U;
        break;
    case LFM_DTYPE_Q4_0:
        if ((cols % 32ULL) != 0ULL) return 0U;
        row_bytes = (size_t)(cols / 32ULL) * 18U;
        break;
    case LFM_DTYPE_Q8_0:
        if ((cols % 32ULL) != 0ULL) return 0U;
        row_bytes = (size_t)(cols / 32ULL) * 34U;
        break;
    case LFM_DTYPE_Q4_K:
        if ((cols % LFM_QK_K) != 0ULL) return 0U;
        row_bytes = (size_t)(cols / LFM_QK_K) * LFM_Q4_K_BLOCK_BYTES;
        break;
    case LFM_DTYPE_Q6_K:
        if ((cols % LFM_QK_K) != 0ULL) return 0U;
        row_bytes = (size_t)(cols / LFM_QK_K) * LFM_Q6_K_BLOCK_BYTES;
        break;
    default:
        return 0U;
    }

    if (rows > (uint64_t)(SIZE_MAX / row_bytes)) return 0U;
    return (size_t)rows * row_bytes;
}

static lfm_status_t mm_read_gguf_str(const uint8_t **cur, const uint8_t *end,
                                     const char **out_ptr, uint32_t *out_len) {
    if ((size_t)(end - *cur) < 8U) return LFM_AUDIO_ERR_FORMAT;
    uint64_t len64 = mm_read_u64(*cur);
    *cur += 8U;
    if (len64 > (uint64_t)(end - *cur) || len64 > (uint64_t)UINT32_MAX) {
        return LFM_AUDIO_ERR_FORMAT;
    }
    *out_ptr = (const char *)(*cur);
    *out_len = (uint32_t)len64;
    *cur += (size_t)len64;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_mmproj_index_open(
    lfm_mmproj_index_t    *idx,
    lfm_arena_t           *arena,
    const lfm_gguf_file_t *file) {
    if (!idx || !arena || !file || !file->map_base || file->map_size < 24U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    memset(idx, 0, sizeof(*idx));

    const uint8_t *base = (const uint8_t *)file->map_base;
    const uint8_t *end  = base + file->map_size;
    const uint8_t *cur  = base;

    uint32_t magic   = mm_read_u32(cur);
    uint32_t version = mm_read_u32(cur + 4U);
    if (magic != GGUF_MAGIC_U32 || (version != 2U && version != 3U)) {
        return LFM_AUDIO_ERR_FORMAT;
    }
    uint64_t n_tensors64 = mm_read_u64(cur + 8U);
    uint64_t n_kv64      = mm_read_u64(cur + 16U);
    cur += 24U;

    if (n_tensors64 == 0U || n_tensors64 > (1ULL << 20) || n_kv64 > (1ULL << 20)) {
        return LFM_AUDIO_ERR_FORMAT;
    }

    uint32_t n_tensors = (uint32_t)n_tensors64;
    uint32_t n_kvs     = (uint32_t)n_kv64;
    uint32_t alignment = 32U;

    idx->version   = version;
    idx->n_tensors = n_tensors;
    idx->n_kvs     = n_kvs;

    if (n_kvs > 0U) {
        uint32_t kv_cap = 8U;
        while (kv_cap < n_kvs * 2U) kv_cap <<= 1U;
        idx->kv_hash_cap = kv_cap;

        idx->kvs = (lfm_mmproj_kv_entry_t *)lfm_arena_alloc(
            arena, (size_t)n_kvs * sizeof(*idx->kvs), 64U);
        idx->kv_slots = (uint32_t *)lfm_arena_alloc(
            arena, (size_t)kv_cap * sizeof(uint32_t), 64U);
        if (!idx->kvs || !idx->kv_slots) return LFM_AUDIO_ERR_NOMEM;
        memset(idx->kv_slots, 0, (size_t)kv_cap * sizeof(uint32_t));

        uint32_t kv_mask = kv_cap - 1U;
        for (uint32_t i = 0U; i < n_kvs; i++) {
            const char *kptr = NULL;
            uint32_t    klen = 0U;
            lfm_status_t st = mm_read_gguf_str(&cur, end, &kptr, &klen);
            if (st != LFM_AUDIO_OK) return st;
            if ((size_t)(end - cur) < 4U) return LFM_AUDIO_ERR_FORMAT;

            uint32_t vtype = mm_read_u32(cur);
            cur += 4U;
            const uint8_t *val_start = cur;
            if (!gguf_skip_val(&cur, end, vtype, 0U)) return LFM_AUDIO_ERR_FORMAT;
            size_t val_nbytes = (size_t)(cur - val_start);

            uint64_t kh = mm_fnv1a64(kptr, klen);
            idx->kvs[i].key        = kptr;
            idx->kvs[i].key_len    = klen;
            idx->kvs[i].hash       = kh;
            idx->kvs[i].type       = (lfm_gguf_kv_type_t)vtype;
            idx->kvs[i].val_ptr    = val_start;
            idx->kvs[i].val_nbytes = val_nbytes;

            uint32_t slot = (uint32_t)kh & kv_mask;
            while (idx->kv_slots[slot] != 0U) slot = (slot + 1U) & kv_mask;
            idx->kv_slots[slot] = i + 1U;

            if (klen == 17U && memcmp(kptr, "general.alignment", 17U) == 0) {
                uint32_t a = 0U;
                if (vtype == LFM_GGUF_KV_UINT32) {
                    a = mm_read_u32(val_start);
                } else if (vtype == LFM_GGUF_KV_INT32) {
                    int32_t ia = mm_read_i32(val_start);
                    if (ia <= 0) return LFM_AUDIO_ERR_FORMAT;
                    a = (uint32_t)ia;
                } else if (vtype == LFM_GGUF_KV_UINT64) {
                    uint64_t ua = mm_read_u64(val_start);
                    if (ua == 0U || ua > UINT32_MAX) return LFM_AUDIO_ERR_FORMAT;
                    a = (uint32_t)ua;
                } else {
                    return LFM_AUDIO_ERR_FORMAT;
                }
                if (a == 0U || (a & (a - 1U)) != 0U) return LFM_AUDIO_ERR_FORMAT;
                alignment = a;
            }
        }
    }
    idx->alignment = alignment;

    uint32_t t_cap = 8U;
    while (t_cap < n_tensors * 2U) t_cap <<= 1U;
    idx->hash_cap = t_cap;
    idx->entries = (lfm_mmproj_entry_t *)lfm_arena_alloc(
        arena, (size_t)n_tensors * sizeof(*idx->entries), 64U);
    idx->hash_slots = (uint32_t *)lfm_arena_alloc(
        arena, (size_t)t_cap * sizeof(uint32_t), 64U);
    if (!idx->entries || !idx->hash_slots) return LFM_AUDIO_ERR_NOMEM;
    memset(idx->entries, 0, (size_t)n_tensors * sizeof(*idx->entries));
    memset(idx->hash_slots, 0, (size_t)t_cap * sizeof(uint32_t));

    const uint8_t *dir_start = cur;
    uint32_t       t_mask    = t_cap - 1U;

    for (uint32_t t = 0U; t < n_tensors; t++) {
        const char *tname = NULL;
        uint32_t    tlen  = 0U;
        lfm_status_t st = mm_read_gguf_str(&cur, end, &tname, &tlen);
        if (st != LFM_AUDIO_OK) return st;
        if ((size_t)(end - cur) < 4U) return LFM_AUDIO_ERR_FORMAT;

        uint32_t n_dims = mm_read_u32(cur);
        cur += 4U;
        if (n_dims == 0U || n_dims > 4U) return LFM_AUDIO_ERR_FORMAT;
        if ((size_t)(end - cur) < (size_t)n_dims * 8U + 12U) return LFM_AUDIO_ERR_FORMAT;

        uint32_t ne[4] = {1U, 1U, 1U, 1U};
        uint64_t numel = 1ULL;
        for (uint32_t d = 0U; d < n_dims; d++) {
            uint64_t dim = mm_read_u64(cur);
            cur += 8U;
            if (dim == 0U || dim > UINT32_MAX) return LFM_AUDIO_ERR_FORMAT;
            ne[d] = (uint32_t)dim;
            if (numel > UINT64_MAX / dim) return LFM_AUDIO_ERR_FORMAT;
            numel *= dim;
        }

        uint32_t raw_dtype = mm_read_u32(cur);
        cur += 12U; /* dtype(4) + rel_offset(8), resolved in pass 2 */

        size_t nbytes = mm_ggml_tensor_nbytes((lfm_dtype_t)raw_dtype, ne, n_dims);
        if (nbytes == 0U) return LFM_AUDIO_ERR_FORMAT;

        uint64_t th = mm_fnv1a64(tname, tlen);
        lfm_mmproj_entry_t *e = &idx->entries[t];
        e->name     = tname;
        e->name_len = tlen;
        e->hash     = th;
        e->view.dtype  = (lfm_dtype_t)raw_dtype;
        e->view.n_dims = n_dims;
        for (uint32_t d = 0U; d < 4U; d++) e->view.ne[d] = ne[d];
        e->view.numel  = numel;
        e->view.nbytes = nbytes;

        uint32_t slot = (uint32_t)th & t_mask;
        while (idx->hash_slots[slot] != 0U) slot = (slot + 1U) & t_mask;
        idx->hash_slots[slot] = t + 1U;
    }

    size_t dir_end_off = (size_t)(cur - base);
    size_t data_off    = lfm_align_up(dir_end_off, (size_t)alignment);
    if (data_off > file->map_size) return LFM_AUDIO_ERR_FORMAT;

    idx->data_base  = base + data_off;
    idx->data_bytes = file->map_size - data_off;

    /* Pass 2 over compact tensor directory to resolve data pointers without extra buffers */
    const uint8_t *dcur = dir_start;
    for (uint32_t t = 0U; t < n_tensors; t++) {
        uint64_t tlen = mm_read_u64(dcur);
        dcur += 8U + (size_t)tlen;
        uint32_t n_dims = mm_read_u32(dcur);
        dcur += 4U + (size_t)n_dims * 8U + 4U;
        uint64_t rel_off = mm_read_u64(dcur);
        dcur += 8U;

        size_t nb = idx->entries[t].view.nbytes;
        if (rel_off > (uint64_t)idx->data_bytes || nb > idx->data_bytes - (size_t)rel_off) {
            return LFM_AUDIO_ERR_FORMAT;
        }
        idx->entries[t].view.data = idx->data_base + (size_t)rel_off;
    }

    return LFM_AUDIO_OK;
}

const lfm_mmproj_kv_entry_t *lfm_mmproj_kv_find(
    const lfm_mmproj_index_t *idx,
    const char               *key) {
    if (!idx || !key || idx->n_kvs == 0U || !idx->kv_slots) return NULL;
    size_t   len  = strlen(key);
    uint64_t h    = mm_fnv1a64(key, len);
    uint32_t mask = idx->kv_hash_cap - 1U;
    uint32_t slot = (uint32_t)h & mask;

    for (;;) {
        uint32_t val = idx->kv_slots[slot];
        if (val == 0U) return NULL;
        const lfm_mmproj_kv_entry_t *e = &idx->kvs[val - 1U];
        if (e->hash == h && (size_t)e->key_len == len && memcmp(e->key, key, len) == 0) {
            return e;
        }
        slot = (slot + 1U) & mask;
    }
}

bool lfm_mmproj_kv_u32(const lfm_mmproj_index_t *idx, const char *key, uint32_t *out) {
    const lfm_mmproj_kv_entry_t *e = lfm_mmproj_kv_find(idx, key);
    if (!e || !e->val_ptr || !out) return false;
    switch (e->type) {
    case LFM_GGUF_KV_UINT8:  *out = (uint32_t)e->val_ptr[0]; return true;
    case LFM_GGUF_KV_INT8: {
        int8_t v = (int8_t)e->val_ptr[0];
        if (v < 0) return false;
        *out = (uint32_t)v;
        return true;
    }
    case LFM_GGUF_KV_UINT16: *out = (uint32_t)mm_read_u16(e->val_ptr); return true;
    case LFM_GGUF_KV_INT16: {
        int16_t v;
        memcpy(&v, e->val_ptr, sizeof(v));
        if (v < 0) return false;
        *out = (uint32_t)v;
        return true;
    }
    case LFM_GGUF_KV_UINT32: *out = mm_read_u32(e->val_ptr); return true;
    case LFM_GGUF_KV_INT32: {
        int32_t v = mm_read_i32(e->val_ptr);
        if (v < 0) return false;
        *out = (uint32_t)v;
        return true;
    }
    case LFM_GGUF_KV_UINT64: {
        uint64_t v = mm_read_u64(e->val_ptr);
        if (v > UINT32_MAX) return false;
        *out = (uint32_t)v;
        return true;
    }
    case LFM_GGUF_KV_INT64: {
        int64_t v = mm_read_i64(e->val_ptr);
        if (v < 0 || v > (int64_t)UINT32_MAX) return false;
        *out = (uint32_t)v;
        return true;
    }
    default:
        return false;
    }
}

bool lfm_mmproj_kv_f32(const lfm_mmproj_index_t *idx, const char *key, float *out) {
    const lfm_mmproj_kv_entry_t *e = lfm_mmproj_kv_find(idx, key);
    if (!e || !e->val_ptr || !out) return false;
    switch (e->type) {
    case LFM_GGUF_KV_FLOAT32: *out = mm_read_f32(e->val_ptr); return true;
    case LFM_GGUF_KV_FLOAT64: *out = (float)mm_read_f64(e->val_ptr); return true;
    case LFM_GGUF_KV_UINT32:  *out = (float)mm_read_u32(e->val_ptr); return true;
    case LFM_GGUF_KV_INT32:   *out = (float)mm_read_i32(e->val_ptr); return true;
    default:                  return false;
    }
}

bool lfm_mmproj_kv_bool(const lfm_mmproj_index_t *idx, const char *key, bool *out) {
    const lfm_mmproj_kv_entry_t *e = lfm_mmproj_kv_find(idx, key);
    if (!e || !e->val_ptr || !out) return false;
    if (e->type == LFM_GGUF_KV_BOOL || e->type == LFM_GGUF_KV_UINT8 ||
        e->type == LFM_GGUF_KV_INT8) {
        *out = (e->val_ptr[0] != 0U);
        return true;
    }
    uint32_t u = 0U;
    if (lfm_mmproj_kv_u32(idx, key, &u)) {
        *out = (u != 0U);
        return true;
    }
    return false;
}

bool lfm_mmproj_kv_str(const lfm_mmproj_index_t *idx, const char *key,
                       const char **out_ptr, uint32_t *out_len) {
    const lfm_mmproj_kv_entry_t *e = lfm_mmproj_kv_find(idx, key);
    if (!e || e->type != LFM_GGUF_KV_STRING || !e->val_ptr || e->val_nbytes < 8U) {
        return false;
    }
    uint64_t slen = mm_read_u64(e->val_ptr);
    if (slen > UINT32_MAX || 8U + (size_t)slen > e->val_nbytes) return false;
    if (out_ptr) *out_ptr = (const char *)(e->val_ptr + 8U);
    if (out_len) *out_len = (uint32_t)slen;
    return true;
}

static void mm_kv_u32_any(const lfm_mmproj_index_t *idx, const char *const *keys,
                          uint32_t n_keys, uint32_t *dst) {
    for (uint32_t i = 0U; i < n_keys; i++) {
        if (lfm_mmproj_kv_u32(idx, keys[i], dst)) return;
    }
}

static void mm_kv_f32_any(const lfm_mmproj_index_t *idx, const char *const *keys,
                          uint32_t n_keys, float *dst) {
    for (uint32_t i = 0U; i < n_keys; i++) {
        if (lfm_mmproj_kv_f32(idx, keys[i], dst)) return;
    }
}

lfm_status_t lfm_mmproj_extract_model_meta(
    const lfm_mmproj_index_t *idx,
    lfm_mmproj_model_meta_t  *out_meta) {
    if (!idx || !out_meta) return LFM_AUDIO_ERR_INVAL;

    memset(out_meta, 0, sizeof(*out_meta));
    /* LFM3-Audio-2B defaults overridden by clip.audio.* / clip.gen.audio.* / audio.* */
    out_meta->enc_dim           = 768U;
    out_meta->enc_proj_dim      = 2048U;
    out_meta->enc_ffn_dim       = 1792U;
    out_meta->enc_layers        = 17U;
    out_meta->enc_n_heads       = 8U;
    out_meta->enc_n_kv_heads    = 4U;
    out_meta->enc_n_mels        = 128U;
    out_meta->enc_window_size   = 32U;
    out_meta->enc_rms_eps       = 1e-5f;
    out_meta->enc_rope_theta    = 1000000.0f;

    out_meta->depth_dim         = 1024U;
    out_meta->depth_proj_dim    = 2048U;
    out_meta->depth_ffn_dim     = 2816U;
    out_meta->depth_layers      = 3U;
    out_meta->depth_n_heads     = 32U;
    out_meta->depth_n_kv_heads  = 8U;
    out_meta->depth_eos_code_id = 2016U;
    out_meta->depth_rms_eps     = 1e-5f;
    out_meta->depth_rope_theta  = 1000000.0f;

    out_meta->codec_swa_window  = 30U;
    out_meta->codec_rms_eps     = 1e-5f;
    out_meta->codec_rope_theta  = 10000.0f;

    out_meta->text_end_token_id = 125014U;
    out_meta->im_end_token_id   = 124900U;

    const char *const k_enc_dim[]   = {"clip.audio.embedding_length", "audio.embedding_length"};
    const char *const k_enc_proj[]  = {"clip.audio.projection_dim", "audio.projection_dim"};
    const char *const k_enc_ffn[]   = {"clip.audio.feed_forward_length", "audio.feed_forward_length"};
    const char *const k_enc_blk[]   = {"clip.audio.block_count", "audio.block_count"};
    const char *const k_enc_h[]     = {"clip.audio.attention.head_count", "audio.attention.head_count"};
    const char *const k_enc_kvh[]   = {"clip.audio.attention.head_count_kv", "audio.attention.head_count_kv"};
    const char *const k_enc_mels[]  = {"clip.audio.num_mel_bins", "audio.num_mel_bins"};
    const char *const k_enc_win[]   = {"clip.audio.window_size", "audio.window_size", "clip.audio.attention.sliding_window"};
    const char *const k_enc_eps[]   = {"clip.audio.attention.layer_norm_epsilon", "clip.audio.attention.rms_norm_eps", "audio.attention.layer_norm_epsilon", "audio.attention.rms_norm_eps"};
    const char *const k_enc_rope[]  = {"clip.audio.rope.freq_base", "audio.rope.freq_base"};

    const char *const k_dep_dim[]   = {"clip.gen.audio.depth.embedding_length", "clip.gen.audio.embedding_length", "audio.depth.embedding_length"};
    const char *const k_dep_proj[]  = {"clip.gen.audio.projection_dim", "clip.gen.audio.depth.projection_dim", "audio.depth.projection_dim"};
    const char *const k_dep_ffn[]   = {"clip.gen.audio.depth.feed_forward_length", "clip.gen.audio.feed_forward_length", "audio.depth.feed_forward_length"};
    const char *const k_dep_blk[]   = {"clip.gen.audio.depth.block_count", "clip.gen.audio.block_count", "audio.depth.block_count"};
    const char *const k_dep_h[]     = {"clip.gen.audio.depth.attention.head_count", "clip.gen.audio.attention.head_count", "audio.depth.attention.head_count"};
    const char *const k_dep_kvh[]   = {"clip.gen.audio.depth.attention.head_count_kv", "clip.gen.audio.attention.head_count_kv", "audio.depth.attention.head_count_kv"};
    const char *const k_dep_eos[]   = {"clip.gen.audio.depth.eos_code_id", "clip.gen.audio.eos_code_id", "audio.depth.eos_code_id"};
    const char *const k_dep_eps[]   = {"clip.gen.audio.depth.rms_norm_eps", "clip.gen.audio.attention.layer_norm_epsilon", "audio.depth.rms_norm_eps"};
    const char *const k_dep_rope[]  = {"clip.gen.audio.rope.freq_base", "clip.gen.audio.depth.rope.freq_base", "audio.depth.rope.freq_base"};

    const char *const k_cod_win[]   = {"clip.gen.audio.codec.sliding_window", "clip.gen.audio.attention.sliding_window", "audio.codec.sliding_window"};
    const char *const k_cod_eps[]   = {"clip.gen.audio.codec.rms_norm_eps", "audio.codec.rms_norm_eps"};
    const char *const k_cod_rope[]  = {"clip.gen.audio.codec.rope.freq_base", "audio.codec.rope.freq_base"};
    const char *const k_tok_tend[]  = {"clip.audio.text_end_token_id", "audio.text_end_token_id", "lfm3.audio.text_end_token_id"};
    const char *const k_tok_imend[] = {"clip.audio.im_end_token_id", "audio.im_end_token_id", "lfm3.audio.im_end_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eos_token_id"};

    mm_kv_u32_any(idx, k_enc_dim,  2U, &out_meta->enc_dim);
    mm_kv_u32_any(idx, k_enc_proj, 2U, &out_meta->enc_proj_dim);
    mm_kv_u32_any(idx, k_enc_ffn,  2U, &out_meta->enc_ffn_dim);
    mm_kv_u32_any(idx, k_enc_blk,  2U, &out_meta->enc_layers);
    mm_kv_u32_any(idx, k_enc_h,    2U, &out_meta->enc_n_heads);
    mm_kv_u32_any(idx, k_enc_kvh,  2U, &out_meta->enc_n_kv_heads);
    mm_kv_u32_any(idx, k_enc_mels, 2U, &out_meta->enc_n_mels);
    mm_kv_u32_any(idx, k_enc_win,  3U, &out_meta->enc_window_size);
    mm_kv_f32_any(idx, k_enc_eps,  4U, &out_meta->enc_rms_eps);
    mm_kv_f32_any(idx, k_enc_rope, 2U, &out_meta->enc_rope_theta);

    mm_kv_u32_any(idx, k_dep_dim,  3U, &out_meta->depth_dim);
    mm_kv_u32_any(idx, k_dep_proj, 3U, &out_meta->depth_proj_dim);
    mm_kv_u32_any(idx, k_dep_ffn,  3U, &out_meta->depth_ffn_dim);
    mm_kv_u32_any(idx, k_dep_blk,  3U, &out_meta->depth_layers);
    mm_kv_u32_any(idx, k_dep_h,    3U, &out_meta->depth_n_heads);
    mm_kv_u32_any(idx, k_dep_kvh,  3U, &out_meta->depth_n_kv_heads);
    mm_kv_u32_any(idx, k_dep_eos,  3U, &out_meta->depth_eos_code_id);
    mm_kv_f32_any(idx, k_dep_eps,  3U, &out_meta->depth_rms_eps);
    mm_kv_f32_any(idx, k_dep_rope, 3U, &out_meta->depth_rope_theta);

    mm_kv_u32_any(idx, k_cod_win,  3U, &out_meta->codec_swa_window);
    mm_kv_f32_any(idx, k_cod_eps,  2U, &out_meta->codec_rms_eps);
    mm_kv_f32_any(idx, k_cod_rope, 2U, &out_meta->codec_rope_theta);

    mm_kv_u32_any(idx, k_tok_tend,  3U, &out_meta->text_end_token_id);
    mm_kv_u32_any(idx, k_tok_imend, 5U, &out_meta->im_end_token_id);

    return LFM_AUDIO_OK;
}

const lfm_tensor_view_t *lfm_mmproj_find(
    const lfm_mmproj_index_t *idx,
    const char               *name) {
    if (!idx || !name || idx->n_tensors == 0U || !idx->hash_slots) return NULL;
    size_t   len  = strlen(name);
    uint64_t h    = mm_fnv1a64(name, len);
    uint32_t mask = idx->hash_cap - 1U;
    uint32_t slot = (uint32_t)h & mask;

    for (;;) {
        uint32_t val = idx->hash_slots[slot];
        if (val == 0U) return NULL;
        const lfm_mmproj_entry_t *e = &idx->entries[val - 1U];
        if (e->hash == h && (size_t)e->name_len == len && memcmp(e->name, name, len) == 0) {
            return &e->view;
        }
        slot = (slot + 1U) & mask;
    }
}

const lfm_tensor_view_t *lfm_mmproj_find_any(
    const lfm_mmproj_index_t *idx,
    const char *const        *aliases,
    uint32_t                  n_aliases) {
    if (!idx || !aliases) return NULL;
    for (uint32_t i = 0U; i < n_aliases; i++) {
        if (!aliases[i]) continue;
        const lfm_tensor_view_t *v = lfm_mmproj_find(idx, aliases[i]);
        if (v) return v;
    }
    return NULL;
}

const lfm_tensor_view_t *lfm_mmproj_find_layer(
    const lfm_mmproj_index_t *idx,
    const char               *fmt,
    uint32_t                  layer_idx) {
    if (!idx || !fmt) return NULL;
    char buf[256];
    int n = snprintf(buf, sizeof(buf), fmt, layer_idx);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return NULL;
    return lfm_mmproj_find(idx, buf);
}

/* --------------------------------------------------------------------------
 * Native Q4_K & Q6_K Row Dequantizers + Unified Row Unpacker (11 Dtypes)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_dequant_q4_k_row(const uint8_t *src, uint32_t n_elems, float *dst) {
    if (!src || !dst || n_elems == 0U || (n_elems % LFM_QK_K) != 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    uint32_t nb = n_elems / LFM_QK_K;
    for (uint32_t b = 0U; b < nb; b++) {
        const uint8_t *blk    = src + (size_t)b * LFM_Q4_K_BLOCK_BYTES;
        float          d      = mm_fp16_to_f32(mm_read_u16(blk));
        float          dmin   = mm_fp16_to_f32(mm_read_u16(blk + 2U));
        const uint8_t *scales = blk + 4U;
        const uint8_t *qs     = blk + 16U;
        float         *y      = dst + (size_t)b * LFM_QK_K;

        for (uint32_t c = 0U; c < 4U; c++) {
            uint8_t sc0 = 0U, m0 = 0U, sc1 = 0U, m1 = 0U;
            mm_get_scale_min_k4(2U * c, scales, &sc0, &m0);
            mm_get_scale_min_k4(2U * c + 1U, scales, &sc1, &m1);

            float d1  = d * (float)sc0;
            float dm1 = dmin * (float)m0;
            float d2  = d * (float)sc1;
            float dm2 = dmin * (float)m1;

            const uint8_t *q = qs + (size_t)c * 32U;
            float         *y0 = y + (size_t)c * 64U;
            float         *y1 = y0 + 32U;
            for (uint32_t l = 0U; l < 32U; l++) {
                uint8_t v = q[l];
                y0[l] = d1 * (float)(v & 0x0FU) - dm1;
                y1[l] = d2 * (float)(v >> 4)     - dm2;
            }
        }
    }
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_dequant_q6_k_row(const uint8_t *src, uint32_t n_elems, float *dst) {
    if (!src || !dst || n_elems == 0U || (n_elems % LFM_QK_K) != 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    uint32_t nb = n_elems / LFM_QK_K;
    for (uint32_t b = 0U; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * LFM_Q6_K_BLOCK_BYTES;
        const uint8_t *ql  = blk;
        const uint8_t *qh  = blk + 128U;
        const int8_t  *sc  = (const int8_t *)(blk + 192U);
        float          d   = mm_fp16_to_f32(mm_read_u16(blk + 208U));
        float         *y   = dst + (size_t)b * LFM_QK_K;

        for (uint32_t h = 0U; h < 2U; h++) {
            const uint8_t *ql_h = ql + (size_t)h * 64U;
            const uint8_t *qh_h = qh + (size_t)h * 32U;
            const int8_t  *sc_h = sc + (size_t)h * 8U;
            float         *y_h  = y + (size_t)h * 128U;

            for (uint32_t l = 0U; l < 32U; l++) {
                uint32_t is = l >> 4;
                uint32_t q1 = ((uint32_t)(ql_h[l]       & 0x0FU)) | ((((uint32_t)qh_h[l] >> 0) & 3U) << 4);
                uint32_t q2 = ((uint32_t)(ql_h[l + 32U] & 0x0FU)) | ((((uint32_t)qh_h[l] >> 2) & 3U) << 4);
                uint32_t q3 = ((uint32_t)(ql_h[l]       >> 4))    | ((((uint32_t)qh_h[l] >> 4) & 3U) << 4);
                uint32_t q4 = ((uint32_t)(ql_h[l + 32U] >> 4))    | ((((uint32_t)qh_h[l] >> 6) & 3U) << 4);

                y_h[l +  0U] = d * (float)sc_h[is + 0U] * (float)((int32_t)q1 - 32);
                y_h[l + 32U] = d * (float)sc_h[is + 2U] * (float)((int32_t)q2 - 32);
                y_h[l + 64U] = d * (float)sc_h[is + 4U] * (float)((int32_t)q3 - 32);
                y_h[l + 96U] = d * (float)sc_h[is + 6U] * (float)((int32_t)q4 - 32);
            }
        }
    }
    return LFM_AUDIO_OK;
}

static size_t mm_aosoa_panel_stride(lfm_dtype_t dtype, uint32_t cols) {
    if (dtype == LFM_DTYPE_Q4_0_AOSOA || dtype == LFM_DTYPE_Q8_0_AOSOA) {
        if (cols == 0U || (cols % 32U) != 0U) return 0U;
        size_t nb = (size_t)(cols / 32U);
        size_t q_bytes = (dtype == LFM_DTYPE_Q4_0_AOSOA) ? (nb * 64U) : (nb * 128U);
        return q_bytes + lfm_align_up(nb * 16U, 64U);
    }
    if (dtype == LFM_DTYPE_Q4_K_AOSOA) {
        if (cols == 0U || (cols % LFM_QK_K) != 0U) return 0U;
        size_t nb_k = (size_t)(cols / LFM_QK_K);
        return nb_k * 512U + lfm_align_up(nb_k * sizeof(lfm_q4_k_aosoa_meta_t), 64U);
    }
    if (dtype == LFM_DTYPE_Q6_K_AOSOA) {
        if (cols == 0U || (cols % LFM_QK_K) != 0U) return 0U;
        size_t nb_k = (size_t)(cols / LFM_QK_K);
        return nb_k * 832U + lfm_align_up(nb_k * 16U, 64U);
    }
    return 0U;
}

static lfm_status_t mm_decode_row(const lfm_tensor_view_t *t, uint32_t row_idx,
                                  float *dst, bool accumulate) {
    if (!t || !t->data || !dst || t->ne[0] == 0U) return LFM_AUDIO_ERR_INVAL;
    uint64_t total_rows = 1ULL;
    for (uint32_t d = 1U; d < t->n_dims; d++) total_rows *= t->ne[d];
    if ((uint64_t)row_idx >= total_rows) return LFM_AUDIO_ERR_INVAL;

    uint32_t cols = t->ne[0];
    const uint8_t *base = (const uint8_t *)t->data;

    switch (t->dtype) {
    case LFM_DTYPE_F32: {
        const uint8_t *src = base + (size_t)row_idx * cols * 4U;
        for (uint32_t i = 0U; i < cols; i++) {
            float v = mm_read_f32(src + (size_t)i * 4U);
            dst[i] = accumulate ? (dst[i] + v) : v;
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_F16: {
        const uint8_t *src = base + (size_t)row_idx * cols * 2U;
        for (uint32_t i = 0U; i < cols; i++) {
            float v = mm_fp16_to_f32(mm_read_u16(src + (size_t)i * 2U));
            dst[i] = accumulate ? (dst[i] + v) : v;
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_BF16: {
        const uint8_t *src = base + (size_t)row_idx * cols * 2U;
        for (uint32_t i = 0U; i < cols; i++) {
            float v = mm_bf16_to_f32(mm_read_u16(src + (size_t)i * 2U));
            dst[i] = accumulate ? (dst[i] + v) : v;
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_Q4_0: {
        if ((cols % 32U) != 0U) return LFM_AUDIO_ERR_FORMAT;
        uint32_t nb = cols / 32U;
        const uint8_t *src = base + (size_t)row_idx * nb * 18U;
        for (uint32_t b = 0U; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 18U;
            float          d   = mm_fp16_to_f32(mm_read_u16(blk));
            const uint8_t *qs  = blk + 2U;
            float         *y   = dst + (size_t)b * 32U;
            for (uint32_t j = 0U; j < 16U; j++) {
                float v0 = d * (float)((int32_t)(qs[j] & 0x0FU) - 8);
                float v1 = d * (float)((int32_t)(qs[j] >> 4)     - 8);
                y[j]       = accumulate ? (y[j]       + v0) : v0;
                y[j + 16U] = accumulate ? (y[j + 16U] + v1) : v1;
            }
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_Q8_0: {
        if ((cols % 32U) != 0U) return LFM_AUDIO_ERR_FORMAT;
        uint32_t nb = cols / 32U;
        const uint8_t *src = base + (size_t)row_idx * nb * 34U;
        for (uint32_t b = 0U; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 34U;
            float          d   = mm_fp16_to_f32(mm_read_u16(blk));
            const int8_t  *qs  = (const int8_t *)(blk + 2U);
            float         *y   = dst + (size_t)b * 32U;
            for (uint32_t j = 0U; j < 32U; j++) {
                float v = d * (float)qs[j];
                y[j] = accumulate ? (y[j] + v) : v;
            }
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_Q4_K: {
        if ((cols % LFM_QK_K) != 0U) return LFM_AUDIO_ERR_FORMAT;
        uint32_t nb_k = cols / LFM_QK_K;
        const uint8_t *src = base + (size_t)row_idx * nb_k * LFM_Q4_K_BLOCK_BYTES;
        if (!accumulate) return lfm_dequant_q4_k_row(src, cols, dst);
        float tmp[LFM_QK_K];
        for (uint32_t b = 0U; b < nb_k; b++) {
            lfm_dequant_q4_k_row(src + (size_t)b * LFM_Q4_K_BLOCK_BYTES, LFM_QK_K, tmp);
            float *y = dst + (size_t)b * LFM_QK_K;
            for (uint32_t i = 0U; i < LFM_QK_K; i++) y[i] += tmp[i];
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_Q6_K: {
        if ((cols % LFM_QK_K) != 0U) return LFM_AUDIO_ERR_FORMAT;
        uint32_t nb_k = cols / LFM_QK_K;
        const uint8_t *src = base + (size_t)row_idx * nb_k * LFM_Q6_K_BLOCK_BYTES;
        if (!accumulate) return lfm_dequant_q6_k_row(src, cols, dst);
        float tmp[LFM_QK_K];
        for (uint32_t b = 0U; b < nb_k; b++) {
            lfm_dequant_q6_k_row(src + (size_t)b * LFM_Q6_K_BLOCK_BYTES, LFM_QK_K, tmp);
            float *y = dst + (size_t)b * LFM_QK_K;
            for (uint32_t i = 0U; i < LFM_QK_K; i++) y[i] += tmp[i];
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_Q4_0_AOSOA: {
        size_t pstride = mm_aosoa_panel_stride(t->dtype, cols);
        if (pstride == 0U) return LFM_AUDIO_ERR_FORMAT;
        uint32_t nb     = cols / 32U;
        uint32_t panel  = row_idx / LFM_AOSOA_MR;
        uint32_t r      = row_idx % LFM_AOSOA_MR;
        const uint8_t *pptr   = base + (size_t)panel * pstride;
        const uint8_t *qs_all = pptr;
        const float   *d_all  = (const float *)(pptr + (size_t)nb * 64U);
        for (uint32_t b = 0U; b < nb; b++) {
            float          d  = d_all[b * 4U + r];
            const uint8_t *qs = qs_all + ((size_t)b * 4U + r) * 16U;
            float         *y  = dst + (size_t)b * 32U;
            for (uint32_t j = 0U; j < 16U; j++) {
                float v0 = d * (float)((int32_t)(qs[j] & 0x0FU) - 8);
                float v1 = d * (float)((int32_t)(qs[j] >> 4)     - 8);
                y[j]       = accumulate ? (y[j]       + v0) : v0;
                y[j + 16U] = accumulate ? (y[j + 16U] + v1) : v1;
            }
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_Q8_0_AOSOA: {
        size_t pstride = mm_aosoa_panel_stride(t->dtype, cols);
        if (pstride == 0U) return LFM_AUDIO_ERR_FORMAT;
        uint32_t nb     = cols / 32U;
        uint32_t panel  = row_idx / LFM_AOSOA_MR;
        uint32_t r      = row_idx % LFM_AOSOA_MR;
        const uint8_t *pptr   = base + (size_t)panel * pstride;
        const int8_t  *qs_all = (const int8_t *)pptr;
        const float   *d_all  = (const float *)(pptr + (size_t)nb * 128U);
        for (uint32_t b = 0U; b < nb; b++) {
            float         d  = d_all[b * 4U + r];
            const int8_t *qs = qs_all + ((size_t)b * 4U + r) * 32U;
            float        *y  = dst + (size_t)b * 32U;
            for (uint32_t j = 0U; j < 32U; j++) {
                float v = d * (float)qs[j];
                y[j] = accumulate ? (y[j] + v) : v;
            }
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_Q4_K_AOSOA: {
        size_t pstride = mm_aosoa_panel_stride(t->dtype, cols);
        if (pstride == 0U) return LFM_AUDIO_ERR_FORMAT;
        uint32_t nb_k  = cols / LFM_QK_K;
        uint32_t panel = row_idx / LFM_AOSOA_MR;
        uint32_t r     = row_idx % LFM_AOSOA_MR;
        const uint8_t *pptr   = base + (size_t)panel * pstride;
        const uint8_t *qs_all = pptr;
        const lfm_q4_k_aosoa_meta_t *meta =
            (const lfm_q4_k_aosoa_meta_t *)(pptr + (size_t)nb_k * 512U);
        for (uint32_t b = 0U; b < nb_k; b++) {
            const lfm_q4_k_aosoa_meta_t *mb = &meta[b];
            float  d    = mb->d[r];
            float  dmin = mb->dmin[r];
            float *y    = dst + (size_t)b * LFM_QK_K;
            for (uint32_t c = 0U; c < 4U; c++) {
                float d1  = d * (float)mb->sc[2U * c][r];
                float dm1 = dmin * (float)mb->m[2U * c][r];
                float d2  = d * (float)mb->sc[2U * c + 1U][r];
                float dm2 = dmin * (float)mb->m[2U * c + 1U][r];
                const uint8_t *q  = qs_all + ((size_t)b * 4U + c) * 128U + (size_t)r * 32U;
                float         *y0 = y + (size_t)c * 64U;
                float         *y1 = y0 + 32U;
                for (uint32_t l = 0U; l < 32U; l++) {
                    float v0 = d1 * (float)(q[l] & 0x0FU) - dm1;
                    float v1 = d2 * (float)(q[l] >> 4)     - dm2;
                    y0[l] = accumulate ? (y0[l] + v0) : v0;
                    y1[l] = accumulate ? (y1[l] + v1) : v1;
                }
            }
        }
        return LFM_AUDIO_OK;
    }
    case LFM_DTYPE_Q6_K_AOSOA: {
        size_t pstride = mm_aosoa_panel_stride(t->dtype, cols);
        if (pstride == 0U) return LFM_AUDIO_ERR_FORMAT;
        uint32_t nb_k  = cols / LFM_QK_K;
        uint32_t panel = row_idx / LFM_AOSOA_MR;
        uint32_t r     = row_idx % LFM_AOSOA_MR;
        const uint8_t *pptr   = base + (size_t)panel * pstride;
        const uint8_t *ql_all = pptr;
        const uint8_t *qh_all = ql_all + (size_t)nb_k * 512U;
        const int8_t  *sc_all = (const int8_t *)(qh_all + (size_t)nb_k * 256U);
        const float   *d_all  = (const float *)(sc_all + (size_t)nb_k * 64U);
        for (uint32_t b = 0U; b < nb_k; b++) {
            float  d = d_all[b * 4U + r];
            float *y = dst + (size_t)b * LFM_QK_K;
            for (uint32_t h = 0U; h < 2U; h++) {
                const uint8_t *ql0 = ql_all + ((size_t)b * 4U + h * 2U + 0U) * 128U + (size_t)r * 32U;
                const uint8_t *ql1 = ql_all + ((size_t)b * 4U + h * 2U + 1U) * 128U + (size_t)r * 32U;
                const uint8_t *qh  = qh_all + ((size_t)b * 2U + h) * 128U + (size_t)r * 32U;
                const int8_t  *scb = sc_all + ((size_t)b * 16U + h * 8U) * 4U;
                float         *yh  = y + (size_t)h * 128U;
                for (uint32_t l = 0U; l < 32U; l++) {
                    uint32_t is = l >> 4;
                    uint32_t q1 = ((uint32_t)(ql0[l] & 0x0FU)) | ((((uint32_t)qh[l] >> 0) & 3U) << 4);
                    uint32_t q2 = ((uint32_t)(ql1[l] & 0x0FU)) | ((((uint32_t)qh[l] >> 2) & 3U) << 4);
                    uint32_t q3 = ((uint32_t)(ql0[l] >> 4))    | ((((uint32_t)qh[l] >> 4) & 3U) << 4);
                    uint32_t q4 = ((uint32_t)(ql1[l] >> 4))    | ((((uint32_t)qh[l] >> 6) & 3U) << 4);

                    float v1 = d * (float)scb[(is + 0U) * 4U + r] * (float)((int32_t)q1 - 32);
                    float v2 = d * (float)scb[(is + 2U) * 4U + r] * (float)((int32_t)q2 - 32);
                    float v3 = d * (float)scb[(is + 4U) * 4U + r] * (float)((int32_t)q3 - 32);
                    float v4 = d * (float)scb[(is + 6U) * 4U + r] * (float)((int32_t)q4 - 32);
                    yh[l +  0U] = accumulate ? (yh[l +  0U] + v1) : v1;
                    yh[l + 32U] = accumulate ? (yh[l + 32U] + v2) : v2;
                    yh[l + 64U] = accumulate ? (yh[l + 64U] + v3) : v3;
                    yh[l + 96U] = accumulate ? (yh[l + 96U] + v4) : v4;
                }
            }
        }
        return LFM_AUDIO_OK;
    }
    default:
        return LFM_AUDIO_ERR_FORMAT;
    }
}

const float *lfm_tensor_to_f32_arena(
    const lfm_tensor_view_t *t,
    lfm_arena_t             *arena) {
    if (!t || !t->data || t->ne[0] == 0U || t->numel == 0U) return NULL;
    if (t->dtype == LFM_DTYPE_F32 && (((uintptr_t)t->data & 3U) == 0U)) {
        return (const float *)t->data;
    }
    if (!arena || t->numel > (uint64_t)(SIZE_MAX / sizeof(float))) return NULL;
    float *out = (float *)lfm_arena_alloc(arena, (size_t)t->numel * sizeof(float), 64U);
    if (!out) return NULL;

    uint32_t cols = t->ne[0];
    uint64_t rows = t->numel / cols;
    for (uint64_t r = 0ULL; r < rows; r++) {
        if (mm_decode_row(t, (uint32_t)r, out + (size_t)r * cols, false) != LFM_AUDIO_OK) {
            return NULL;
        }
    }
    return out;
}

lfm_status_t lfm_embed_add_row(
    const lfm_tensor_view_t *table,
    uint32_t                 row_idx,
    float                   *dst,
    uint32_t                 dim) {
    if (!table || !dst || dim == 0U || table->ne[0] != dim) return LFM_AUDIO_ERR_INVAL;
    return mm_decode_row(table, row_idx, dst, true);
}

/* --------------------------------------------------------------------------
 * AoSoA Repacking (v1 Q4_0/Q8_0 & v2 Q4_K/Q6_K)
 * -------------------------------------------------------------------------- */

static lfm_dtype_t mm_aosoa_target_dtype(lfm_dtype_t src_dtype) {
    switch (src_dtype) {
    case LFM_DTYPE_Q4_0: return LFM_DTYPE_Q4_0_AOSOA;
    case LFM_DTYPE_Q8_0: return LFM_DTYPE_Q8_0_AOSOA;
    case LFM_DTYPE_Q4_K: return LFM_DTYPE_Q4_K_AOSOA;
    case LFM_DTYPE_Q6_K: return LFM_DTYPE_Q6_K_AOSOA;
    default:             return src_dtype;
    }
}

size_t lfm_repack_aosoa_bytes(const lfm_tensor_view_t *src) {
    if (!src || src->ne[0] == 0U || src->ne[1] == 0U ||
        src->ne[2] != 1U || src->ne[3] != 1U) {
        return 0U;
    }
    lfm_dtype_t dst_dtype = mm_aosoa_target_dtype(src->dtype);
    if (dst_dtype == src->dtype) return 0U;
    size_t pstride = mm_aosoa_panel_stride(dst_dtype, src->ne[0]);
    if (pstride == 0U) return 0U;
    size_t n_panels = ((size_t)src->ne[1] + LFM_AOSOA_MR - 1U) / LFM_AOSOA_MR;
    if (n_panels > SIZE_MAX / pstride) return 0U;
    return n_panels * pstride;
}

lfm_status_t lfm_tensor_repack_aosoa(
    const lfm_tensor_view_t *src,
    lfm_arena_t             *arena,
    lfm_tensor_view_t       *dst_out) {
    if (!src || !src->data || !arena || !dst_out) return LFM_AUDIO_ERR_INVAL;
    size_t need = lfm_repack_aosoa_bytes(src);
    if (need == 0U) return LFM_AUDIO_ERR_FORMAT;

    uint8_t *dst_mem = (uint8_t *)lfm_arena_alloc(arena, need, 64U);
    if (!dst_mem) return LFM_AUDIO_ERR_NOMEM;
    memset(dst_mem, 0, need);

    lfm_dtype_t dst_dtype = mm_aosoa_target_dtype(src->dtype);
    uint32_t    rows      = src->ne[1];
    uint32_t    cols      = src->ne[0];
    size_t      pstride   = mm_aosoa_panel_stride(dst_dtype, cols);
    uint32_t    n_panels  = (rows + LFM_AOSOA_MR - 1U) / LFM_AOSOA_MR;
    const uint8_t *sbase  = (const uint8_t *)src->data;

    for (uint32_t p = 0U; p < n_panels; p++) {
        uint8_t *pptr = dst_mem + (size_t)p * pstride;
        uint32_t rbase = p * LFM_AOSOA_MR;

        if (dst_dtype == LFM_DTYPE_Q4_0_AOSOA || dst_dtype == LFM_DTYPE_Q8_0_AOSOA) {
            uint32_t nb = cols / 32U;
            size_t qblk_bytes = (dst_dtype == LFM_DTYPE_Q4_0_AOSOA) ? 16U : 32U;
            size_t sblk_bytes = qblk_bytes + 2U;
            uint8_t *qs_all = pptr;
            float   *d_all  = (float *)(pptr + (size_t)nb * (LFM_AOSOA_MR * qblk_bytes));

            for (uint32_t r = 0U; r < LFM_AOSOA_MR; r++) {
                uint32_t row = rbase + r;
                if (row >= rows) continue;
                const uint8_t *srow = sbase + (size_t)row * nb * sblk_bytes;
                for (uint32_t b = 0U; b < nb; b++) {
                    const uint8_t *blk = srow + (size_t)b * sblk_bytes;
                    d_all[b * 4U + r] = mm_fp16_to_f32(mm_read_u16(blk));
                    memcpy(qs_all + ((size_t)b * 4U + r) * qblk_bytes, blk + 2U, qblk_bytes);
                }
            }
        } else if (dst_dtype == LFM_DTYPE_Q4_K_AOSOA) {
            uint32_t nb_k   = cols / LFM_QK_K;
            uint8_t *qs_all = pptr;
            lfm_q4_k_aosoa_meta_t *meta =
                (lfm_q4_k_aosoa_meta_t *)(pptr + (size_t)nb_k * 512U);

            for (uint32_t r = 0U; r < LFM_AOSOA_MR; r++) {
                uint32_t row = rbase + r;
                if (row >= rows) continue;
                const uint8_t *srow = sbase + (size_t)row * nb_k * LFM_Q4_K_BLOCK_BYTES;
                for (uint32_t b = 0U; b < nb_k; b++) {
                    const uint8_t *blk = srow + (size_t)b * LFM_Q4_K_BLOCK_BYTES;
                    meta[b].d[r]    = mm_fp16_to_f32(mm_read_u16(blk));
                    meta[b].dmin[r] = mm_fp16_to_f32(mm_read_u16(blk + 2U));
                    const uint8_t *scales = blk + 4U;
                    for (uint32_t j = 0U; j < 8U; j++) {
                        mm_get_scale_min_k4(j, scales, &meta[b].sc[j][r], &meta[b].m[j][r]);
                    }
                    const uint8_t *qs = blk + 16U;
                    for (uint32_t c = 0U; c < 4U; c++) {
                        memcpy(qs_all + ((size_t)b * 4U + c) * 128U + (size_t)r * 32U,
                               qs + (size_t)c * 32U, 32U);
                    }
                }
            }
        } else { /* LFM_DTYPE_Q6_K_AOSOA */
            uint32_t nb_k   = cols / LFM_QK_K;
            uint8_t *ql_all = pptr;
            uint8_t *qh_all = ql_all + (size_t)nb_k * 512U;
            int8_t  *sc_all = (int8_t *)(qh_all + (size_t)nb_k * 256U);
            float   *d_all  = (float *)(sc_all + (size_t)nb_k * 64U);

            for (uint32_t r = 0U; r < LFM_AOSOA_MR; r++) {
                uint32_t row = rbase + r;
                if (row >= rows) continue;
                const uint8_t *srow = sbase + (size_t)row * nb_k * LFM_Q6_K_BLOCK_BYTES;
                for (uint32_t b = 0U; b < nb_k; b++) {
                    const uint8_t *blk = srow + (size_t)b * LFM_Q6_K_BLOCK_BYTES;
                    const uint8_t *ql  = blk;
                    const uint8_t *qh  = blk + 128U;
                    const int8_t  *sc  = (const int8_t *)(blk + 192U);
                    d_all[b * 4U + r]  = mm_fp16_to_f32(mm_read_u16(blk + 208U));

                    for (uint32_t h = 0U; h < 2U; h++) {
                        memcpy(ql_all + ((size_t)b * 4U + h * 2U + 0U) * 128U + (size_t)r * 32U,
                               ql + (size_t)h * 64U + 0U, 32U);
                        memcpy(ql_all + ((size_t)b * 4U + h * 2U + 1U) * 128U + (size_t)r * 32U,
                               ql + (size_t)h * 64U + 32U, 32U);
                        memcpy(qh_all + ((size_t)b * 2U + h) * 128U + (size_t)r * 32U,
                               qh + (size_t)h * 32U, 32U);
                    }
                    for (uint32_t sb = 0U; sb < 16U; sb++) {
                        sc_all[((size_t)b * 16U + sb) * 4U + r] = sc[sb];
                    }
                }
            }
        }
    }

    *dst_out        = *src;
    dst_out->data   = dst_mem;
    dst_out->dtype  = dst_dtype;
    dst_out->nbytes = need;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_tensor_maybe_repack_aosoa(
    const lfm_tensor_view_t *src,
    lfm_arena_t             *arena,
    lfm_tensor_view_t       *dst_out) {
    if (!src || !dst_out) return LFM_AUDIO_ERR_INVAL;
    size_t need = lfm_repack_aosoa_bytes(src);
    if (need == 0U || !arena || !arena->base) {
        *dst_out = *src;
        return LFM_AUDIO_OK;
    }
    size_t aligned = lfm_align_up(arena->offset, 64U);
    if (aligned > arena->cap || need > arena->cap - aligned) {
        *dst_out = *src;
        return LFM_AUDIO_OK;
    }
    return lfm_tensor_repack_aosoa(src, arena, dst_out);
}

/* --------------------------------------------------------------------------
 * Q8_0 Activation Quantizer
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_quantize_row_q8_act(
    const float        *src,
    uint32_t            n,
    lfm_q8_act_block_t *dst_blocks) {
    if (!src || !dst_blocks || n == 0U || (n & 31U) != 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    uint32_t nb = n >> 5;
    for (uint32_t b = 0U; b < nb; b++) {
        const float        *x   = src + (size_t)b * 32U;
        lfm_q8_act_block_t *dst = &dst_blocks[b];
        float amax = 0.0f;

#if defined(LFM_MMPROJ_USE_AVX2)
        __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 v0 = _mm256_and_ps(_mm256_loadu_ps(x +  0U), abs_mask);
        __m256 v1 = _mm256_and_ps(_mm256_loadu_ps(x +  8U), abs_mask);
        __m256 v2 = _mm256_and_ps(_mm256_loadu_ps(x + 16U), abs_mask);
        __m256 v3 = _mm256_and_ps(_mm256_loadu_ps(x + 24U), abs_mask);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        __m128 hi = _mm256_extractf128_ps(mx, 1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), hi);
        __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        amax = _mm_cvtss_f32(m1);
#else
        for (uint32_t i = 0U; i < 32U; i++) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
#endif
        if (amax == 0.0f) {
            dst->scale = 0.0f;
            dst->sum_q = 0;
            memset(dst->qs, 0, sizeof(dst->qs));
            continue;
        }

        float inv = 127.0f / amax;
        dst->scale = amax / 127.0f;
        int32_t sum_q = 0;
        for (uint32_t i = 0U; i < 32U; i++) {
            float scaled = x[i] * inv;
            int32_t q = (int32_t)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst->qs[i] = (int8_t)q;
            sum_q += q;
        }
        dst->sum_q = sum_q;
    }
    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * Inner SIMD & Scalar Dot Kernels (single row + 4-row AoSoA)
 * -------------------------------------------------------------------------- */

#if defined(LFM_MMPROJ_USE_AVX2)
static inline float mm_hsum_ps256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    return _mm_cvtss_f32(s1);
}

static inline int32_t mm_hsum_i32_256(__m256i v) {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(v), hi);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
    return _mm_cvtsi128_si32(s1);
}

static inline int32_t mm_hsum_i32_128(__m128i v) {
    __m128i s2 = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
    return _mm_cvtsi128_si32(s1);
}

static inline void mm_expand_nibbles_16_to_32(const uint8_t *qs16, __m256i *out_u8) {
    __m128i raw = _mm_loadu_si128((const __m128i *)qs16);
    __m128i lo  = _mm_and_si128(raw, _mm_set1_epi8(0x0F));
    __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
    *out_u8 = _mm256_set_m128i(hi, lo);
}

static inline void mm_q6k_sub16_sums(const int8_t *xq32, int32_t *sum0, int32_t *sum1) {
    __m128i x0 = _mm_loadu_si128((const __m128i *)xq32);
    __m128i x1 = _mm_loadu_si128((const __m128i *)(xq32 + 16U));
    __m128i ones = _mm_set1_epi8(1);
    __m128i ones16 = _mm_set1_epi16(1);
    __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(ones, x0), ones16);
    __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(ones, x1), ones16);
    *sum0 = mm_hsum_i32_128(p0);
    *sum1 = mm_hsum_i32_128(p1);
}
#endif

static float mm_dot_f32(const uint8_t *w_bytes, const float *x, uint32_t cols) {
    uint32_t k = 0U;
    float sum = 0.0f;
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (; k + 8U <= cols; k += 8U) {
        __m256 vw = _mm256_loadu_ps((const float *)(w_bytes + (size_t)k * 4U));
        __m256 vx = _mm256_loadu_ps(x + k);
        acc = _mm256_fmadd_ps(vw, vx, acc);
    }
    sum = mm_hsum_ps256(acc);
#elif defined(LFM_MMPROJ_USE_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; k + 4U <= cols; k += 4U) {
        float32x4_t vw = vld1q_f32((const float *)(w_bytes + (size_t)k * 4U));
        float32x4_t vx = vld1q_f32(x + k);
        acc = vfmaq_f32(acc, vw, vx);
    }
    sum = vaddvq_f32(acc);
#endif
    for (; k < cols; k++) {
        sum += mm_read_f32(w_bytes + (size_t)k * 4U) * x[k];
    }
    return sum;
}

static float mm_dot_f16(const uint8_t *w_bytes, const float *x, uint32_t cols) {
    uint32_t k = 0U;
    float sum = 0.0f;
#if defined(LFM_MMPROJ_USE_AVX2) && defined(__F16C__)
    __m256 acc = _mm256_setzero_ps();
    for (; k + 8U <= cols; k += 8U) {
        __m128i vh = _mm_loadu_si128((const __m128i *)(w_bytes + (size_t)k * 2U));
        __m256  vw = _mm256_cvtph_ps(vh);
        __m256  vx = _mm256_loadu_ps(x + k);
        acc = _mm256_fmadd_ps(vw, vx, acc);
    }
    sum = mm_hsum_ps256(acc);
#endif
    for (; k < cols; k++) {
        sum += mm_fp16_to_f32(mm_read_u16(w_bytes + (size_t)k * 2U)) * x[k];
    }
    return sum;
}

static float mm_dot_bf16(const uint8_t *w_bytes, const float *x, uint32_t cols) {
    uint32_t k = 0U;
    float sum = 0.0f;
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (; k + 8U <= cols; k += 8U) {
        __m128i vb16 = _mm_loadu_si128((const __m128i *)(w_bytes + (size_t)k * 2U));
        __m256i vu32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(vb16), 16);
        __m256  vw   = _mm256_castsi256_ps(vu32);
        __m256  vx   = _mm256_loadu_ps(x + k);
        acc = _mm256_fmadd_ps(vw, vx, acc);
    }
    sum = mm_hsum_ps256(acc);
#endif
    for (; k < cols; k++) {
        sum += mm_bf16_to_f32(mm_read_u16(w_bytes + (size_t)k * 2U)) * x[k];
    }
    return sum;
}

static float mm_dot_q4_0_q8(const uint8_t *w_row, const lfm_q8_act_block_t *ab, uint32_t nb) {
    float acc = 0.0f;
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (uint32_t b = 0U; b < nb; b++) {
        const uint8_t *blk = w_row + (size_t)b * 18U;
        float          d   = mm_fp16_to_f32(mm_read_u16(blk));
        const uint8_t *qs  = blk + 2U;
        int32_t        dot = 0;

#if defined(LFM_MMPROJ_USE_AVX2)
        __m256i wu;
        mm_expand_nibbles_16_to_32(qs, &wu);
        __m256i xq   = _mm256_loadu_si256((const __m256i *)ab[b].qs);
        __m256i p16  = _mm256_maddubs_epi16(wu, xq);
        __m256i p32  = _mm256_madd_epi16(p16, ones16);
        dot = mm_hsum_i32_256(p32) - ab[b].sum_q * 8;
#else
        for (uint32_t j = 0U; j < 16U; j++) {
            dot += (int32_t)(qs[j] & 0x0FU) * (int32_t)ab[b].qs[j];
            dot += (int32_t)(qs[j] >> 4)     * (int32_t)ab[b].qs[j + 16U];
        }
        dot -= ab[b].sum_q * 8;
#endif
        acc += d * ab[b].scale * (float)dot;
    }
    return acc;
}

static float mm_dot_q8_0_q8(const uint8_t *w_row, const lfm_q8_act_block_t *ab, uint32_t nb) {
    float acc = 0.0f;
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (uint32_t b = 0U; b < nb; b++) {
        const uint8_t *blk = w_row + (size_t)b * 34U;
        float          d   = mm_fp16_to_f32(mm_read_u16(blk));
        const int8_t  *qs  = (const int8_t *)(blk + 2U);
        int32_t        dot = 0;

#if defined(LFM_MMPROJ_USE_AVX2)
        __m256i wq  = _mm256_loadu_si256((const __m256i *)qs);
        __m256i xq  = _mm256_loadu_si256((const __m256i *)ab[b].qs);
        __m256i ax  = _mm256_sign_epi8(wq, wq);
        __m256i sy  = _mm256_sign_epi8(xq, wq);
        __m256i p16 = _mm256_maddubs_epi16(ax, sy);
        __m256i p32 = _mm256_madd_epi16(p16, ones16);
        dot = mm_hsum_i32_256(p32);
#elif defined(LFM_MMPROJ_USE_NEON)
        int16x8_t acc16 = vdupq_n_s16(0);
        for (uint32_t j = 0U; j < 32U; j += 16U) {
            int8x16_t vw = vld1q_s8(qs + j);
            int8x16_t vx = vld1q_s8(ab[b].qs + j);
            acc16 = vmlal_s8(acc16, vget_low_s8(vw), vget_low_s8(vx));
            acc16 = vmlal_high_s8(acc16, vw, vx);
        }
        dot = vaddlvq_s16(acc16);
#else
        for (uint32_t j = 0U; j < 32U; j++) {
            dot += (int32_t)qs[j] * (int32_t)ab[b].qs[j];
        }
#endif
        acc += d * ab[b].scale * (float)dot;
    }
    return acc;
}

static float mm_dot_q4_k_q8(const uint8_t *w_row, const lfm_q8_act_block_t *ab, uint32_t nb_k) {
    float acc = 0.0f;
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256i ones16  = _mm256_set1_epi16(1);
#endif
    for (uint32_t b = 0U; b < nb_k; b++) {
        const uint8_t *blk    = w_row + (size_t)b * LFM_Q4_K_BLOCK_BYTES;
        float          d      = mm_fp16_to_f32(mm_read_u16(blk));
        float          dmin   = mm_fp16_to_f32(mm_read_u16(blk + 2U));
        const uint8_t *scales = blk + 4U;
        const uint8_t *qs     = blk + 16U;

        for (uint32_t c = 0U; c < 4U; c++) {
            uint8_t sc0 = 0U, m0 = 0U, sc1 = 0U, m1 = 0U;
            mm_get_scale_min_k4(2U * c, scales, &sc0, &m0);
            mm_get_scale_min_k4(2U * c + 1U, scales, &sc1, &m1);

            const lfm_q8_act_block_t *ab0 = &ab[b * 8U + 2U * c];
            const lfm_q8_act_block_t *ab1 = &ab[b * 8U + 2U * c + 1U];
            const uint8_t *q = qs + (size_t)c * 32U;

            int32_t dot0 = 0;
            int32_t dot1 = 0;
#if defined(LFM_MMPROJ_USE_AVX2)
            __m256i qv   = _mm256_loadu_si256((const __m256i *)q);
            __m256i qlo  = _mm256_and_si256(qv, mask_lo);
            __m256i qhi  = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_lo);
            __m256i x0   = _mm256_loadu_si256((const __m256i *)ab0->qs);
            __m256i x1   = _mm256_loadu_si256((const __m256i *)ab1->qs);
            dot0 = mm_hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(qlo, x0), ones16));
            dot1 = mm_hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(qhi, x1), ones16));
#else
            for (uint32_t l = 0U; l < 32U; l++) {
                dot0 += (int32_t)(q[l] & 0x0FU) * (int32_t)ab0->qs[l];
                dot1 += (int32_t)(q[l] >> 4)     * (int32_t)ab1->qs[l];
            }
#endif
            acc += ab0->scale * (d * (float)sc0 * (float)dot0 - dmin * (float)m0 * (float)ab0->sum_q);
            acc += ab1->scale * (d * (float)sc1 * (float)dot1 - dmin * (float)m1 * (float)ab1->sum_q);
        }
    }
    return acc;
}

static float mm_dot_q6_k_q8(const uint8_t *w_row, const lfm_q8_act_block_t *ab, uint32_t nb_k) {
    float acc = 0.0f;
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256i mask_2b = _mm256_set1_epi8(0x03);
    __m256i ones16  = _mm256_set1_epi16(1);
#endif
    for (uint32_t b = 0U; b < nb_k; b++) {
        const uint8_t *blk = w_row + (size_t)b * LFM_Q6_K_BLOCK_BYTES;
        const uint8_t *ql  = blk;
        const uint8_t *qh  = blk + 128U;
        const int8_t  *sc  = (const int8_t *)(blk + 192U);
        float          d   = mm_fp16_to_f32(mm_read_u16(blk + 208U));

        float blk_sum = 0.0f;
        for (uint32_t h = 0U; h < 2U; h++) {
            const uint8_t *ql_h = ql + (size_t)h * 64U;
            const uint8_t *qh_h = qh + (size_t)h * 32U;
            const int8_t  *sc_h = sc + (size_t)h * 8U;
            const lfm_q8_act_block_t *ab0 = &ab[b * 8U + h * 4U + 0U];
            const lfm_q8_act_block_t *ab1 = &ab[b * 8U + h * 4U + 1U];
            const lfm_q8_act_block_t *ab2 = &ab[b * 8U + h * 4U + 2U];
            const lfm_q8_act_block_t *ab3 = &ab[b * 8U + h * 4U + 3U];

#if defined(LFM_MMPROJ_USE_AVX2)
            __m256i ql0 = _mm256_loadu_si256((const __m256i *)ql_h);
            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql_h + 32U));
            __m256i qhv = _mm256_loadu_si256((const __m256i *)qh_h);

            __m256i u0 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(qhv, mask_2b), 4));
            __m256i u1 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_2b), 4));
            __m256i u2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_2b), 4));
            __m256i u3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_2b), 4));

            const __m256i uvec[4] = {u0, u1, u2, u3};
            const lfm_q8_act_block_t *abs[4] = {ab0, ab1, ab2, ab3};
            for (uint32_t g = 0U; g < 4U; g++) {
                __m256i xq   = _mm256_loadu_si256((const __m256i *)abs[g]->qs);
                __m256i p16  = _mm256_maddubs_epi16(uvec[g], xq);
                __m256i p32  = _mm256_madd_epi16(p16, ones16);
                int32_t s_lo = mm_hsum_i32_128(_mm256_castsi256_si128(p32));
                int32_t s_hi = mm_hsum_i32_128(_mm256_extracti128_si256(p32, 1));
                int32_t x_lo = 0, x_hi = 0;
                mm_q6k_sub16_sums(abs[g]->qs, &x_lo, &x_hi);
                int32_t d_lo = s_lo - 32 * x_lo;
                int32_t d_hi = s_hi - 32 * x_hi;
                float gsum = (float)sc_h[g * 2U + 0U] * (float)d_lo +
                             (float)sc_h[g * 2U + 1U] * (float)d_hi;
                blk_sum += abs[g]->scale * gsum;
            }
#else
            int32_t dot0[2] = {0, 0}, dot1[2] = {0, 0};
            int32_t dot2[2] = {0, 0}, dot3[2] = {0, 0};
            for (uint32_t l = 0U; l < 32U; l++) {
                uint32_t is = l >> 4;
                uint32_t q1 = ((uint32_t)(ql_h[l]       & 0x0FU)) | ((((uint32_t)qh_h[l] >> 0) & 3U) << 4);
                uint32_t q2 = ((uint32_t)(ql_h[l + 32U] & 0x0FU)) | ((((uint32_t)qh_h[l] >> 2) & 3U) << 4);
                uint32_t q3 = ((uint32_t)(ql_h[l]       >> 4))    | ((((uint32_t)qh_h[l] >> 4) & 3U) << 4);
                uint32_t q4 = ((uint32_t)(ql_h[l + 32U] >> 4))    | ((((uint32_t)qh_h[l] >> 6) & 3U) << 4);

                dot0[is] += ((int32_t)q1 - 32) * (int32_t)ab0->qs[l];
                dot1[is] += ((int32_t)q2 - 32) * (int32_t)ab1->qs[l];
                dot2[is] += ((int32_t)q3 - 32) * (int32_t)ab2->qs[l];
                dot3[is] += ((int32_t)q4 - 32) * (int32_t)ab3->qs[l];
            }
            blk_sum += ab0->scale * ((float)sc_h[0] * (float)dot0[0] + (float)sc_h[1] * (float)dot0[1]);
            blk_sum += ab1->scale * ((float)sc_h[2] * (float)dot1[0] + (float)sc_h[3] * (float)dot1[1]);
            blk_sum += ab2->scale * ((float)sc_h[4] * (float)dot2[0] + (float)sc_h[5] * (float)dot2[1]);
            blk_sum += ab3->scale * ((float)sc_h[6] * (float)dot3[0] + (float)sc_h[7] * (float)dot3[1]);
#endif
        }
        acc += d * blk_sum;
    }
    return acc;
}

/* 4-row AoSoA micro-panel kernels */
static void mm_panel4_q4_0_aosoa(const uint8_t *pptr, const lfm_q8_act_block_t *ab,
                                 uint32_t nb, float out4[4]) {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
    const uint8_t *qs_all = pptr;
    const float   *d_all  = (const float *)(pptr + (size_t)nb * 64U);
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (uint32_t b = 0U; b < nb; b++) {
        float xscale  = ab[b].scale;
        int32_t xsum8 = ab[b].sum_q * 8;
#if defined(LFM_MMPROJ_USE_AVX2)
        __m256i xq = _mm256_loadu_si256((const __m256i *)ab[b].qs);
        for (uint32_t r = 0U; r < 4U; r++) {
            __m256i wu;
            mm_expand_nibbles_16_to_32(qs_all + ((size_t)b * 4U + r) * 16U, &wu);
            int32_t dot = mm_hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, xq), ones16));
            out4[r] += d_all[b * 4U + r] * xscale * (float)(dot - xsum8);
        }
#else
        for (uint32_t r = 0U; r < 4U; r++) {
            const uint8_t *qs = qs_all + ((size_t)b * 4U + r) * 16U;
            int32_t dot = 0;
            for (uint32_t j = 0U; j < 16U; j++) {
                dot += (int32_t)(qs[j] & 0x0FU) * (int32_t)ab[b].qs[j];
                dot += (int32_t)(qs[j] >> 4)     * (int32_t)ab[b].qs[j + 16U];
            }
            out4[r] += d_all[b * 4U + r] * xscale * (float)(dot - xsum8);
        }
#endif
    }
}

static void mm_panel4_q8_0_aosoa(const uint8_t *pptr, const lfm_q8_act_block_t *ab,
                                 uint32_t nb, float out4[4]) {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
    const int8_t *qs_all = (const int8_t *)pptr;
    const float  *d_all  = (const float *)(pptr + (size_t)nb * 128U);
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (uint32_t b = 0U; b < nb; b++) {
        float xscale = ab[b].scale;
#if defined(LFM_MMPROJ_USE_AVX2)
        __m256i xq = _mm256_loadu_si256((const __m256i *)ab[b].qs);
        for (uint32_t r = 0U; r < 4U; r++) {
            __m256i wq = _mm256_loadu_si256((const __m256i *)(qs_all + ((size_t)b * 4U + r) * 32U));
            __m256i ax = _mm256_sign_epi8(wq, wq);
            __m256i sy = _mm256_sign_epi8(xq, wq);
            int32_t dot = mm_hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16));
            out4[r] += d_all[b * 4U + r] * xscale * (float)dot;
        }
#else
        for (uint32_t r = 0U; r < 4U; r++) {
            const int8_t *qs = qs_all + ((size_t)b * 4U + r) * 32U;
            int32_t dot = 0;
            for (uint32_t j = 0U; j < 32U; j++) {
                dot += (int32_t)qs[j] * (int32_t)ab[b].qs[j];
            }
            out4[r] += d_all[b * 4U + r] * xscale * (float)dot;
        }
#endif
    }
}

static void mm_panel4_q4_k_aosoa(const uint8_t *pptr, const lfm_q8_act_block_t *ab,
                                 uint32_t nb_k, float out4[4]) {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
    const uint8_t *qs_all = pptr;
    const lfm_q4_k_aosoa_meta_t *meta =
        (const lfm_q4_k_aosoa_meta_t *)(pptr + (size_t)nb_k * 512U);
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256i ones16  = _mm256_set1_epi16(1);
#endif
    for (uint32_t b = 0U; b < nb_k; b++) {
        const lfm_q4_k_aosoa_meta_t *mb = &meta[b];
        for (uint32_t c = 0U; c < 4U; c++) {
            const lfm_q8_act_block_t *ab0 = &ab[b * 8U + 2U * c];
            const lfm_q8_act_block_t *ab1 = &ab[b * 8U + 2U * c + 1U];
            const uint8_t *qc = qs_all + ((size_t)b * 4U + c) * 128U;
#if defined(LFM_MMPROJ_USE_AVX2)
            __m256i x0 = _mm256_loadu_si256((const __m256i *)ab0->qs);
            __m256i x1 = _mm256_loadu_si256((const __m256i *)ab1->qs);
            for (uint32_t r = 0U; r < 4U; r++) {
                __m256i qv  = _mm256_loadu_si256((const __m256i *)(qc + (size_t)r * 32U));
                __m256i qlo = _mm256_and_si256(qv, mask_lo);
                __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_lo);
                int32_t d0 = mm_hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(qlo, x0), ones16));
                int32_t d1 = mm_hsum_i32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(qhi, x1), ones16));
                out4[r] += ab0->scale * (mb->d[r] * (float)mb->sc[2U * c][r] * (float)d0 -
                                         mb->dmin[r] * (float)mb->m[2U * c][r] * (float)ab0->sum_q);
                out4[r] += ab1->scale * (mb->d[r] * (float)mb->sc[2U * c + 1U][r] * (float)d1 -
                                         mb->dmin[r] * (float)mb->m[2U * c + 1U][r] * (float)ab1->sum_q);
            }
#else
            for (uint32_t r = 0U; r < 4U; r++) {
                const uint8_t *qr = qc + (size_t)r * 32U;
                int32_t d0 = 0, d1 = 0;
                for (uint32_t l = 0U; l < 32U; l++) {
                    d0 += (int32_t)(qr[l] & 0x0FU) * (int32_t)ab0->qs[l];
                    d1 += (int32_t)(qr[l] >> 4)     * (int32_t)ab1->qs[l];
                }
                out4[r] += ab0->scale * (mb->d[r] * (float)mb->sc[2U * c][r] * (float)d0 -
                                         mb->dmin[r] * (float)mb->m[2U * c][r] * (float)ab0->sum_q);
                out4[r] += ab1->scale * (mb->d[r] * (float)mb->sc[2U * c + 1U][r] * (float)d1 -
                                         mb->dmin[r] * (float)mb->m[2U * c + 1U][r] * (float)ab1->sum_q);
            }
#endif
        }
    }
}

static void mm_panel4_q6_k_aosoa(const uint8_t *pptr, const lfm_q8_act_block_t *ab,
                                 uint32_t nb_k, float out4[4]) {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
    const uint8_t *ql_all = pptr;
    const uint8_t *qh_all = ql_all + (size_t)nb_k * 512U;
    const int8_t  *sc_all = (const int8_t *)(qh_all + (size_t)nb_k * 256U);
    const float   *d_all  = (const float *)(sc_all + (size_t)nb_k * 64U);
#if defined(LFM_MMPROJ_USE_AVX2)
    __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256i mask_2b = _mm256_set1_epi8(0x03);
    __m256i ones16  = _mm256_set1_epi16(1);
#endif
    for (uint32_t b = 0U; b < nb_k; b++) {
        float acc_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t h = 0U; h < 2U; h++) {
            const lfm_q8_act_block_t *abs[4] = {
                &ab[b * 8U + h * 4U + 0U],
                &ab[b * 8U + h * 4U + 1U],
                &ab[b * 8U + h * 4U + 2U],
                &ab[b * 8U + h * 4U + 3U]
            };
            const uint8_t *ql0_b = ql_all + ((size_t)b * 4U + h * 2U + 0U) * 128U;
            const uint8_t *ql1_b = ql_all + ((size_t)b * 4U + h * 2U + 1U) * 128U;
            const uint8_t *qh_b  = qh_all + ((size_t)b * 2U + h) * 128U;
            const int8_t  *scb   = sc_all + ((size_t)b * 16U + h * 8U) * 4U;

#if defined(LFM_MMPROJ_USE_AVX2)
            __m256i xvecs[4] = {
                _mm256_loadu_si256((const __m256i *)abs[0]->qs),
                _mm256_loadu_si256((const __m256i *)abs[1]->qs),
                _mm256_loadu_si256((const __m256i *)abs[2]->qs),
                _mm256_loadu_si256((const __m256i *)abs[3]->qs)
            };
            int32_t xlo[4], xhi[4];
            for (uint32_t g = 0U; g < 4U; g++) {
                mm_q6k_sub16_sums(abs[g]->qs, &xlo[g], &xhi[g]);
            }
            for (uint32_t r = 0U; r < 4U; r++) {
                __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql0_b + (size_t)r * 32U));
                __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql1_b + (size_t)r * 32U));
                __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh_b  + (size_t)r * 32U));

                __m256i uvec[4] = {
                    _mm256_or_si256(_mm256_and_si256(ql0, mask_lo),
                                    _mm256_slli_epi16(_mm256_and_si256(qhv, mask_2b), 4)),
                    _mm256_or_si256(_mm256_and_si256(ql1, mask_lo),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_2b), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_2b), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_2b), 4))
                };
                for (uint32_t g = 0U; g < 4U; g++) {
                    __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(uvec[g], xvecs[g]), ones16);
                    int32_t s_lo = mm_hsum_i32_128(_mm256_castsi256_si128(p32)) - 32 * xlo[g];
                    int32_t s_hi = mm_hsum_i32_128(_mm256_extracti128_si256(p32, 1)) - 32 * xhi[g];
                    float gsum = (float)scb[(g * 2U + 0U) * 4U + r] * (float)s_lo +
                                 (float)scb[(g * 2U + 1U) * 4U + r] * (float)s_hi;
                    acc_r[r] += abs[g]->scale * gsum;
                }
            }
#else
            for (uint32_t r = 0U; r < 4U; r++) {
                const uint8_t *ql0 = ql0_b + (size_t)r * 32U;
                const uint8_t *ql1 = ql1_b + (size_t)r * 32U;
                const uint8_t *qh  = qh_b  + (size_t)r * 32U;
                int32_t dot0[2] = {0, 0}, dot1[2] = {0, 0};
                int32_t dot2[2] = {0, 0}, dot3[2] = {0, 0};
                for (uint32_t l = 0U; l < 32U; l++) {
                    uint32_t is = l >> 4;
                    uint32_t q1 = ((uint32_t)(ql0[l] & 0x0FU)) | ((((uint32_t)qh[l] >> 0) & 3U) << 4);
                    uint32_t q2 = ((uint32_t)(ql1[l] & 0x0FU)) | ((((uint32_t)qh[l] >> 2) & 3U) << 4);
                    uint32_t q3 = ((uint32_t)(ql0[l] >> 4))    | ((((uint32_t)qh[l] >> 4) & 3U) << 4);
                    uint32_t q4 = ((uint32_t)(ql1[l] >> 4))    | ((((uint32_t)qh[l] >> 6) & 3U) << 4);
                    dot0[is] += ((int32_t)q1 - 32) * (int32_t)abs[0]->qs[l];
                    dot1[is] += ((int32_t)q2 - 32) * (int32_t)abs[1]->qs[l];
                    dot2[is] += ((int32_t)q3 - 32) * (int32_t)abs[2]->qs[l];
                    dot3[is] += ((int32_t)q4 - 32) * (int32_t)abs[3]->qs[l];
                }
                acc_r[r] += abs[0]->scale * ((float)scb[0 * 4U + r] * (float)dot0[0] + (float)scb[1 * 4U + r] * (float)dot0[1]);
                acc_r[r] += abs[1]->scale * ((float)scb[2 * 4U + r] * (float)dot1[0] + (float)scb[3 * 4U + r] * (float)dot1[1]);
                acc_r[r] += abs[2]->scale * ((float)scb[4 * 4U + r] * (float)dot2[0] + (float)scb[5 * 4U + r] * (float)dot2[1]);
                acc_r[r] += abs[3]->scale * ((float)scb[6 * 4U + r] * (float)dot3[0] + (float)scb[7 * 4U + r] * (float)dot3[1]);
            }
#endif
        }
        for (uint32_t r = 0U; r < 4U; r++) {
            out4[r] += d_all[b * 4U + r] * acc_r[r];
        }
    }
}

/* --------------------------------------------------------------------------
 * Multi-Threaded Multi-Dtype GEMM / GEMV
 * -------------------------------------------------------------------------- */

typedef struct {
    const lfm_tensor_view_t  *W;
    const float              *bias;
    const float              *X_batch;     /* F32 input rows [m_cur][K] (for unquantized W) */
    const lfm_q8_act_block_t *ab_batch;    /* Q8 input rows [m_cur][ab_stride] */
    uint32_t                  ab_stride;   /* K_TILE_BLOCKS for Q8 path */
    uint32_t                  k_blk_off;   /* starting Q8 block offset in W */
    uint32_t                  k_blk_count; /* blocks in this K tile */
    uint32_t                  m_cur;
    uint32_t                  N;
    uint32_t                  K;
    float                    *Y_batch;     /* [m_cur][N] */
    bool                      first_tile;
} mm_gemm_task_ctx_t;

static void mm_gemm_task_float(void *vctx, uint32_t tid, uint32_t start, uint32_t end) {
    (void)tid;
    const mm_gemm_task_ctx_t *ctx = (const mm_gemm_task_ctx_t *)vctx;
    const uint8_t *wbase = (const uint8_t *)ctx->W->data;
    lfm_dtype_t    dtype = ctx->W->dtype;
    uint32_t       K     = ctx->K;
    uint32_t       N     = ctx->N;
    size_t elem_bytes = (dtype == LFM_DTYPE_F32) ? 4U : 2U;
    size_t row_stride = (size_t)K * elem_bytes;

    for (uint32_t n = start; n < end; n++) {
        const uint8_t *wrow = wbase + (size_t)n * row_stride;
        float          bval = ctx->bias ? ctx->bias[n] : 0.0f;
        for (uint32_t m = 0U; m < ctx->m_cur; m++) {
            const float *xr = ctx->X_batch + (size_t)m * K;
            float val = 0.0f;
            if (dtype == LFM_DTYPE_F32)      val = mm_dot_f32(wrow, xr, K);
            else if (dtype == LFM_DTYPE_F16) val = mm_dot_f16(wrow, xr, K);
            else                             val = mm_dot_bf16(wrow, xr, K);
            ctx->Y_batch[(size_t)m * N + n] = val + bval;
        }
    }
}

static void mm_gemm_task_qrow(void *vctx, uint32_t tid, uint32_t start, uint32_t end) {
    (void)tid;
    const mm_gemm_task_ctx_t *ctx = (const mm_gemm_task_ctx_t *)vctx;
    const uint8_t *wbase  = (const uint8_t *)ctx->W->data;
    lfm_dtype_t    dtype  = ctx->W->dtype;
    uint32_t       K      = ctx->K;
    uint32_t       N      = ctx->N;
    uint32_t       blk_off = ctx->k_blk_off;
    uint32_t       n_blks  = ctx->k_blk_count;

    size_t row_stride = 0U;
    size_t tile_off   = 0U;
    uint32_t n_units  = 0U;

    if (dtype == LFM_DTYPE_Q4_0) {
        row_stride = (size_t)(K / 32U) * 18U;
        tile_off   = (size_t)blk_off * 18U;
        n_units    = n_blks;
    } else if (dtype == LFM_DTYPE_Q8_0) {
        row_stride = (size_t)(K / 32U) * 34U;
        tile_off   = (size_t)blk_off * 34U;
        n_units    = n_blks;
    } else if (dtype == LFM_DTYPE_Q4_K) {
        row_stride = (size_t)(K / LFM_QK_K) * LFM_Q4_K_BLOCK_BYTES;
        tile_off   = (size_t)(blk_off / 8U) * LFM_Q4_K_BLOCK_BYTES;
        n_units    = n_blks / 8U;
    } else { /* LFM_DTYPE_Q6_K */
        row_stride = (size_t)(K / LFM_QK_K) * LFM_Q6_K_BLOCK_BYTES;
        tile_off   = (size_t)(blk_off / 8U) * LFM_Q6_K_BLOCK_BYTES;
        n_units    = n_blks / 8U;
    }

    for (uint32_t n = start; n < end; n++) {
        const uint8_t *wtile = wbase + (size_t)n * row_stride + tile_off;
        float bval = (ctx->first_tile && ctx->bias) ? ctx->bias[n] : 0.0f;
        for (uint32_t m = 0U; m < ctx->m_cur; m++) {
            const lfm_q8_act_block_t *ab = ctx->ab_batch + (size_t)m * ctx->ab_stride;
            float dot = 0.0f;
            if (dtype == LFM_DTYPE_Q4_0)      dot = mm_dot_q4_0_q8(wtile, ab, n_units);
            else if (dtype == LFM_DTYPE_Q8_0) dot = mm_dot_q8_0_q8(wtile, ab, n_units);
            else if (dtype == LFM_DTYPE_Q4_K) dot = mm_dot_q4_k_q8(wtile, ab, n_units);
            else                              dot = mm_dot_q6_k_q8(wtile, ab, n_units);

            float *out = &ctx->Y_batch[(size_t)m * N + n];
            *out = ctx->first_tile ? (dot + bval) : (*out + dot);
        }
    }
}

static void mm_gemm_task_aosoa(void *vctx, uint32_t tid, uint32_t start, uint32_t end) {
    (void)tid;
    const mm_gemm_task_ctx_t *ctx = (const mm_gemm_task_ctx_t *)vctx;
    const uint8_t *wbase   = (const uint8_t *)ctx->W->data;
    lfm_dtype_t    dtype   = ctx->W->dtype;
    uint32_t       K       = ctx->K;
    uint32_t       N       = ctx->N;
    size_t         pstride = mm_aosoa_panel_stride(dtype, K);

    /* Note: AoSoA weights store full K per panel; K <= 8192 executes in 1 tile cleanly,
     * and for K > 8192 we run Q8 block-by-block from the full row's ab if tiled, or
     * compute exact sub-block slices inside the panel. */
    uint32_t blk_off = ctx->k_blk_off;
    uint32_t n_blks  = ctx->k_blk_count;

    uint32_t n = start;
    while (n < end) {
        uint32_t panel   = n / LFM_AOSOA_MR;
        uint32_t r_start = n % LFM_AOSOA_MR;
        uint32_t take    = end - n;
        if (take > LFM_AOSOA_MR - r_start) take = LFM_AOSOA_MR - r_start;

        const uint8_t *pptr = wbase + (size_t)panel * pstride;

        for (uint32_t m = 0U; m < ctx->m_cur; m++) {
            const lfm_q8_act_block_t *ab = ctx->ab_batch + (size_t)m * ctx->ab_stride;
            float out4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            if (dtype == LFM_DTYPE_Q4_0_AOSOA) {
                uint32_t nb_tot = K / 32U;
                /* Offset into panel's qs and scales for K tile [blk_off, blk_off+n_blks) */
                const uint8_t *qs = pptr + (size_t)blk_off * 64U;
                const float   *ds = (const float *)(pptr + (size_t)nb_tot * 64U) + (size_t)blk_off * 4U;
                /* Reuse mm_panel4 only when whole panel (K <= K_TILE), else slice cleanly */
                if (blk_off == 0U && n_blks == nb_tot) {
                    mm_panel4_q4_0_aosoa(pptr, ab, nb_tot, out4);
                } else {
                    for (uint32_t b = 0U; b < n_blks; b++) {
                        for (uint32_t r = r_start; r < r_start + take; r++) {
                            const uint8_t *q = qs + ((size_t)b * 4U + r) * 16U;
                            int32_t dot = 0;
                            for (uint32_t j = 0U; j < 16U; j++) {
                                dot += (int32_t)(q[j] & 0x0FU) * (int32_t)ab[b].qs[j];
                                dot += (int32_t)(q[j] >> 4)     * (int32_t)ab[b].qs[j + 16U];
                            }
                            out4[r] += ds[b * 4U + r] * ab[b].scale * (float)(dot - ab[b].sum_q * 8);
                        }
                    }
                }
            } else if (dtype == LFM_DTYPE_Q8_0_AOSOA) {
                uint32_t nb_tot = K / 32U;
                if (blk_off == 0U && n_blks == nb_tot) {
                    mm_panel4_q8_0_aosoa(pptr, ab, nb_tot, out4);
                } else {
                    const int8_t *qs = (const int8_t *)pptr + (size_t)blk_off * 128U;
                    const float  *ds = (const float *)(pptr + (size_t)nb_tot * 128U) + (size_t)blk_off * 4U;
                    for (uint32_t b = 0U; b < n_blks; b++) {
                        for (uint32_t r = r_start; r < r_start + take; r++) {
                            const int8_t *q = qs + ((size_t)b * 4U + r) * 32U;
                            int32_t dot = 0;
                            for (uint32_t j = 0U; j < 32U; j++) dot += (int32_t)q[j] * (int32_t)ab[b].qs[j];
                            out4[r] += ds[b * 4U + r] * ab[b].scale * (float)dot;
                        }
                    }
                }
            } else if (dtype == LFM_DTYPE_Q4_K_AOSOA) {
                uint32_t nbk_tot = K / LFM_QK_K;
                uint32_t sb_off  = blk_off / 8U;
                uint32_t sb_cnt  = n_blks / 8U;
                if (sb_off == 0U && sb_cnt == nbk_tot) {
                    mm_panel4_q4_k_aosoa(pptr, ab, nbk_tot, out4);
                } else {
                    const uint8_t *qs = pptr + (size_t)sb_off * 512U;
                    const lfm_q4_k_aosoa_meta_t *meta =
                        (const lfm_q4_k_aosoa_meta_t *)(pptr + (size_t)nbk_tot * 512U) + sb_off;
                    for (uint32_t b = 0U; b < sb_cnt; b++) {
                        for (uint32_t c = 0U; c < 4U; c++) {
                            const lfm_q8_act_block_t *ab0 = &ab[b * 8U + 2U * c];
                            const lfm_q8_act_block_t *ab1 = &ab[b * 8U + 2U * c + 1U];
                            for (uint32_t r = r_start; r < r_start + take; r++) {
                                const uint8_t *q = qs + ((size_t)b * 4U + c) * 128U + (size_t)r * 32U;
                                int32_t d0 = 0, d1 = 0;
                                for (uint32_t l = 0U; l < 32U; l++) {
                                    d0 += (int32_t)(q[l] & 0x0FU) * (int32_t)ab0->qs[l];
                                    d1 += (int32_t)(q[l] >> 4)     * (int32_t)ab1->qs[l];
                                }
                                out4[r] += ab0->scale * (meta[b].d[r] * (float)meta[b].sc[2U * c][r] * (float)d0 -
                                                         meta[b].dmin[r] * (float)meta[b].m[2U * c][r] * (float)ab0->sum_q);
                                out4[r] += ab1->scale * (meta[b].d[r] * (float)meta[b].sc[2U * c + 1U][r] * (float)d1 -
                                                         meta[b].dmin[r] * (float)meta[b].m[2U * c + 1U][r] * (float)ab1->sum_q);
                            }
                        }
                    }
                }
            } else { /* LFM_DTYPE_Q6_K_AOSOA */
                uint32_t nbk_tot = K / LFM_QK_K;
                uint32_t sb_off  = blk_off / 8U;
                uint32_t sb_cnt  = n_blks / 8U;
                if (sb_off == 0U && sb_cnt == nbk_tot) {
                    mm_panel4_q6_k_aosoa(pptr, ab, nbk_tot, out4);
                } else {
                    const uint8_t *ql_all = pptr;
                    const uint8_t *qh_all = ql_all + (size_t)nbk_tot * 512U;
                    const int8_t  *sc_all = (const int8_t *)(qh_all + (size_t)nbk_tot * 256U);
                    const float   *d_all  = (const float *)(sc_all + (size_t)nbk_tot * 64U);
                    for (uint32_t b = 0U; b < sb_cnt; b++) {
                        uint32_t gb = sb_off + b;
                        for (uint32_t r = r_start; r < r_start + take; r++) {
                            float acc_r = 0.0f;
                            for (uint32_t h = 0U; h < 2U; h++) {
                                const uint8_t *ql0 = ql_all + ((size_t)gb * 4U + h * 2U + 0U) * 128U + (size_t)r * 32U;
                                const uint8_t *ql1 = ql_all + ((size_t)gb * 4U + h * 2U + 1U) * 128U + (size_t)r * 32U;
                                const uint8_t *qh  = qh_all + ((size_t)gb * 2U + h) * 128U + (size_t)r * 32U;
                                const int8_t  *scb = sc_all + ((size_t)gb * 16U + h * 8U) * 4U;
                                int32_t dot0[2] = {0, 0}, dot1[2] = {0, 0};
                                int32_t dot2[2] = {0, 0}, dot3[2] = {0, 0};
                                const lfm_q8_act_block_t *abs[4] = {
                                    &ab[b * 8U + h * 4U + 0U], &ab[b * 8U + h * 4U + 1U],
                                    &ab[b * 8U + h * 4U + 2U], &ab[b * 8U + h * 4U + 3U]
                                };
                                for (uint32_t l = 0U; l < 32U; l++) {
                                    uint32_t is = l >> 4;
                                    uint32_t q1 = ((uint32_t)(ql0[l] & 0x0FU)) | ((((uint32_t)qh[l] >> 0) & 3U) << 4);
                                    uint32_t q2 = ((uint32_t)(ql1[l] & 0x0FU)) | ((((uint32_t)qh[l] >> 2) & 3U) << 4);
                                    uint32_t q3 = ((uint32_t)(ql0[l] >> 4))    | ((((uint32_t)qh[l] >> 4) & 3U) << 4);
                                    uint32_t q4 = ((uint32_t)(ql1[l] >> 4))    | ((((uint32_t)qh[l] >> 6) & 3U) << 4);
                                    dot0[is] += ((int32_t)q1 - 32) * (int32_t)abs[0]->qs[l];
                                    dot1[is] += ((int32_t)q2 - 32) * (int32_t)abs[1]->qs[l];
                                    dot2[is] += ((int32_t)q3 - 32) * (int32_t)abs[2]->qs[l];
                                    dot3[is] += ((int32_t)q4 - 32) * (int32_t)abs[3]->qs[l];
                                }
                                acc_r += abs[0]->scale * ((float)scb[0 * 4U + r] * (float)dot0[0] + (float)scb[1 * 4U + r] * (float)dot0[1]);
                                acc_r += abs[1]->scale * ((float)scb[2 * 4U + r] * (float)dot1[0] + (float)scb[3 * 4U + r] * (float)dot1[1]);
                                acc_r += abs[2]->scale * ((float)scb[4 * 4U + r] * (float)dot2[0] + (float)scb[5 * 4U + r] * (float)dot2[1]);
                                acc_r += abs[3]->scale * ((float)scb[6 * 4U + r] * (float)dot3[0] + (float)scb[7 * 4U + r] * (float)dot3[1]);
                            }
                            out4[r] += d_all[gb * 4U + r] * acc_r;
                        }
                    }
                }
            }

            for (uint32_t r = r_start; r < r_start + take; r++) {
                uint32_t col_n = panel * LFM_AOSOA_MR + r;
                float bval = (ctx->first_tile && ctx->bias) ? ctx->bias[col_n] : 0.0f;
                float *dst = &ctx->Y_batch[(size_t)m * N + col_n];
                *dst = ctx->first_tile ? (out4[r] + bval) : (*dst + out4[r]);
            }
        }
        n += take;
    }
}

static lfm_status_t mm_dispatch_task(lfm_threadpool_t *tp, uint32_t N, uint32_t K,
                                     uint32_t m_cur, lfm_tp_task_fn fn,
                                     mm_gemm_task_ctx_t *ctx) {
    uint64_t ops = (uint64_t)m_cur * (uint64_t)N * (uint64_t)K;
    if (tp && tp->n_threads > 1U && N >= 32U && ops >= 32768ULL) {
        return lfm_tp_parallel_for(tp, N, GEMM_OUT_GRAIN, fn, ctx);
    }
    fn(ctx, 0U, 0U, N);
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_gemm_f32_weight_mt(
    lfm_threadpool_t        *tp,
    const lfm_tensor_view_t *W,
    const float             *bias,
    const float             *X,
    uint32_t                 M,
    float                   *Y) {
    if (!W || !W->data || !X || !Y || M == 0U ||
        W->ne[0] == 0U || W->ne[1] == 0U || W->ne[2] != 1U || W->ne[3] != 1U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    uint32_t K = W->ne[0];
    uint32_t N = W->ne[1];
    lfm_dtype_t dtype = W->dtype;

    bool is_float = (dtype == LFM_DTYPE_F32 || dtype == LFM_DTYPE_F16 || dtype == LFM_DTYPE_BF16);
    bool is_aosoa = (dtype == LFM_DTYPE_Q4_0_AOSOA || dtype == LFM_DTYPE_Q8_0_AOSOA ||
                     dtype == LFM_DTYPE_Q4_K_AOSOA || dtype == LFM_DTYPE_Q6_K_AOSOA);
    bool is_kquant = (dtype == LFM_DTYPE_Q4_K || dtype == LFM_DTYPE_Q6_K ||
                      dtype == LFM_DTYPE_Q4_K_AOSOA || dtype == LFM_DTYPE_Q6_K_AOSOA);
    bool is_qrow   = (dtype == LFM_DTYPE_Q4_0 || dtype == LFM_DTYPE_Q8_0 ||
                      dtype == LFM_DTYPE_Q4_K || dtype == LFM_DTYPE_Q6_K);

    if (!is_float && !is_aosoa && !is_qrow) return LFM_AUDIO_ERR_FORMAT;
    if (!is_float && ((K % 32U) != 0U)) return LFM_AUDIO_ERR_INVAL;
    if (is_kquant && ((K % LFM_QK_K) != 0U)) return LFM_AUDIO_ERR_INVAL;

    if (is_float) {
        mm_gemm_task_ctx_t ctx = {
            .W           = W,
            .bias        = bias,
            .X_batch     = X,
            .ab_batch    = NULL,
            .ab_stride   = 0U,
            .k_blk_off   = 0U,
            .k_blk_count = 0U,
            .m_cur       = M,
            .N           = N,
            .K           = K,
            .Y_batch     = Y,
            .first_tile  = true
        };
        return mm_dispatch_task(tp, N, K, M, mm_gemm_task_float, &ctx);
    }

    /* Bounded stack buffer (4 rows x 256 blocks x 40 B = 40 KB): zero malloc for any M, K */
    lfm_q8_act_block_t ab_buf[GEMM_MC_MAX * K_TILE_BLOCKS];
    uint32_t total_blocks = K >> 5;
    lfm_tp_task_fn fn = is_aosoa ? mm_gemm_task_aosoa : mm_gemm_task_qrow;

    for (uint32_t mb = 0U; mb < M; mb += GEMM_MC_MAX) {
        uint32_t m_cur = M - mb;
        if (m_cur > GEMM_MC_MAX) m_cur = GEMM_MC_MAX;

        for (uint32_t kb = 0U; kb < total_blocks; kb += K_TILE_BLOCKS) {
            uint32_t kb_cur = total_blocks - kb;
            if (kb_cur > K_TILE_BLOCKS) kb_cur = K_TILE_BLOCKS;

            uint32_t elem_off = kb * 32U;
            uint32_t elem_cnt = kb_cur * 32U;
            for (uint32_t m = 0U; m < m_cur; m++) {
                lfm_status_t st = lfm_quantize_row_q8_act(
                    X + (size_t)(mb + m) * K + elem_off,
                    elem_cnt,
                    ab_buf + (size_t)m * K_TILE_BLOCKS);
                if (st != LFM_AUDIO_OK) return st;
            }

            mm_gemm_task_ctx_t ctx = {
                .W           = W,
                .bias        = bias,
                .X_batch     = NULL,
                .ab_batch    = ab_buf,
                .ab_stride   = K_TILE_BLOCKS,
                .k_blk_off   = kb,
                .k_blk_count = kb_cur,
                .m_cur       = m_cur,
                .N           = N,
                .K           = K,
                .Y_batch     = Y + (size_t)mb * N,
                .first_tile  = (kb == 0U)
            };
            lfm_status_t st = mm_dispatch_task(tp, N, elem_cnt, m_cur, fn, &ctx);
            if (st != LFM_AUDIO_OK) return st;
        }
    }

    return LFM_AUDIO_OK;
}

lfm_status_t lfm_gemm_f32_weight(
    const lfm_tensor_view_t *W,
    const float             *bias,
    const float             *X,
    uint32_t                 M,
    float                   *Y) {
    return lfm_gemm_f32_weight_mt(NULL, W, bias, X, M, Y);
}

void lfm_mmproj_dump_tensors(const lfm_mmproj_index_t *idx, uint32_t max_print) {
    if (!idx) return;
    uint32_t limit = idx->n_tensors < max_print ? idx->n_tensors : max_print;
    for (uint32_t i = 0U; i < limit; i++) {
        const lfm_mmproj_entry_t *e = &idx->entries[i];
        printf("  [%3u] %.*s dtype=%d dims=[%u,%u,%u,%u] (%zu B)\n",
               i, (int)e->name_len, e->name, (int)e->view.dtype,
               e->view.ne[0], e->view.ne[1], e->view.ne[2], e->view.ne[3],
               e->view.nbytes);
    }
}
