#ifndef LFM3_OPS_H
#define LFM3_OPS_H

#include "lfm_audio_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Variable-width causal ShortConv ring (k=3 or k=7, power-of-2 padded slots) */
typedef struct {
    float   *ring;      /* [slot_cap][d_model], 64-byte aligned */
    uint32_t d_model;
    uint32_t k_size;    /* 3 or 7 (generic <= 16) */
    uint32_t slot_cap;  /* power of 2 >= k_size (4 or 8) */
    uint32_t head;      /* next write slot index */
} lfm3_shortconv_state_t;

lfm_status_t lfm3_shortconv_init(
    lfm3_shortconv_state_t *st,
    lfm_arena_t            *arena,
    uint32_t                d_model,
    uint32_t                k_size);

void lfm3_shortconv_reset(lfm3_shortconv_state_t *st);

/* Causal gated depthwise step:
 * b_in, c_in, x_in: [d_model] (from bias-free fused in_proj)
 * weight:           [k_size][d_model] tap-major (tap 0 is lag 0 / newest)
 * out:              [d_model] = c_in * sum_{t=0..k-1} w[t] * (b_{n-t} * x_{n-t})
 */
lfm_status_t lfm3_shortconv_step(
    lfm3_shortconv_state_t *st,
    const float            *b_in,
    const float            *c_in,
    const float            *x_in,
    const float            *weight,
    float                  *out);

/* 2. Circular Sliding-Window Attention KV Cache (W=256 backbone, W=30 codec) */
typedef struct {
    float   *k_buf;      /* [cap][n_kv_heads][head_dim], 64B aligned */
    float   *v_buf;      /* [cap][n_kv_heads][head_dim], 64B aligned */
    uint32_t window;     /* logical window (e.g., 256 or 30) */
    uint32_t cap;        /* power of 2 >= window (256 or 32) */
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint64_t total_pos;  /* monotonic tokens written so far */
} lfm3_swa_kv_t;

lfm_status_t lfm3_swa_kv_init(
    lfm3_swa_kv_t *kv,
    lfm_arena_t   *arena,
    uint32_t       window,
    uint32_t       n_kv_heads,
    uint32_t       head_dim);

void lfm3_swa_kv_reset(lfm3_swa_kv_t *kv);

/* Push 1 KV frame and compute GQA SWA output for query q [n_heads * head_dim] */
lfm_status_t lfm3_swa_step(
    lfm3_swa_kv_t *kv,
    const float   *q,
    const float   *k_new,
    const float   *v_new,
    uint32_t       n_heads,
    float          scale,
    float         *out);

/* 3. RoPE (Full RoPE for SWA layers, Partial RoPE rotating rot_dim <= head_dim for Global) */
lfm_status_t lfm3_rope_apply(
    float   *vec,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t rot_dim,
    uint32_t pos,
    float    theta);

/* 4. Fused RMSNorm -> Q8_0 activation quant + Head-wise Sigmoid Gate */
lfm_status_t lfm3_rmsnorm_q8_0(
    const float      *x,
    const float      *weight,
    uint32_t          n,
    float             eps,
    lfm_q8_0_block_t *out_q8);

lfm_status_t lfm3_head_sigmoid_gate(
    float       *attn_out,    /* [n_heads * head_dim], modified in-place */
    const float *gate_logits, /* [n_heads] */
    uint32_t     n_heads,
    uint32_t     head_dim);

/* 5. Dual-GGUF mmap descriptor (backbone + mmproj) & pre-warm helpers */
typedef struct {
    int      fd;
    void    *map_base;
    size_t   map_size;
    uint32_t version;
    uint64_t tensor_count;
} lfm_gguf_file_t;

typedef struct {
    lfm_gguf_file_t backbone;
    lfm_gguf_file_t mmproj;
    bool            is_open;
} lfm_dual_gguf_t;

lfm_status_t lfm_dual_gguf_open(
    lfm_dual_gguf_t *ctx,
    const char      *backbone_path,
    const char      *mmproj_path);

void lfm_dual_gguf_close(lfm_dual_gguf_t *ctx);

/* Issue chunked MADV_WILLNEED readahead + optional sequential page touch (zero malloc).
 * max_bytes == 0 warms the entire mapping; non-zero caps bytes touched to protect RAM. */
lfm_status_t lfm_mmap_prewarm(
    const void *map_base,
    size_t      map_size,
    size_t      max_bytes,
    bool        fault_pages,
    size_t     *out_bytes_warmed);

/* Pre-warm mapped backbone and/or mmproj GGUF pages prior to starting real-time audio I/O */
lfm_status_t lfm_dual_gguf_prewarm(
    const lfm_dual_gguf_t *dual,
    bool                   warm_backbone,
    bool                   warm_mmproj,
    bool                   fault_pages,
    size_t                *out_bytes_warmed);

/* 6. Raw embedding injection helper (phase-0 stub; V1.0 S2S uses lfm3_forward_embd in lfm_s2s_engine.h) */
typedef struct lfm3_backbone_ctx lfm3_backbone_ctx_t;

lfm_status_t lfm3_ops_forward_embd(
    lfm3_backbone_ctx_t *ctx,
    const float         *embd,      /* [n_tokens * d_model] */
    uint32_t             n_tokens,
    float               *hidden_out /* [n_tokens * d_model] */);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_OPS_H */
