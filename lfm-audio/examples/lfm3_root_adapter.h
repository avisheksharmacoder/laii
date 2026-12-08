#ifndef LFM3_ROOT_ADAPTER_H
#define LFM3_ROOT_ADAPTER_H

#include <stdbool.h>
#include <stdint.h>

#include "lfm_audio_common.h"
#include "lfm_s2s_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque wrapper owning root LFM2Model + LFM3State + current KV sequence position. */
typedef struct lfm_root_bb lfm_root_bb_t;

/** Load GGUF backbone via root lfm2_load_gguf() + initialize LFM3State (thread count clamped N-1). */
lfm_status_t lfm_root_bb_open(
    lfm_root_bb_t **out_bb,
    const char     *gguf_path,
    uint32_t        max_seq_len,
    uint32_t        n_threads);

/** Free LFM3State, LFM2Model, and handle cleanly (NULL-safe). */
void lfm_root_bb_close(lfm_root_bb_t *bb);

/** Populate lfm_backbone_adapter_t wired to root lfm3_forward_token / lfm3_forward_embd_batch. */
lfm_status_t lfm_root_bb_fill_adapter(
    lfm_root_bb_t          *bb,
    lfm_backbone_adapter_t *out_adapter);

/** Special control token IDs resolved from the loaded GGUF BPE vocabulary. */
typedef struct {
    uint32_t bos;         /* <|startoftext|> */
    uint32_t im_start;    /* <|im_start|> */
    uint32_t im_end;      /* <|im_end|> */
    uint32_t audio_start; /* <|audio_start|> */
    uint32_t text_start;  /* <|text_start|> */
    uint32_t text_end;    /* <|text_end|> */
    uint32_t mixed_start; /* <|mixed_start|> */
    uint32_t mixed_end;   /* <|mixed_end|> */
    uint32_t audio_in;    /* <|audio|> */
    uint32_t audio_out;   /* <|audio_out|> */
} lfm_root_bb_specials_t;

/** Query loaded architecture telemetry from the wrapped root backbone. */
void lfm_root_bb_get_info(
    const lfm_root_bb_t *bb,
    uint32_t            *out_n_layers,
    uint32_t            *out_d_model,
    uint32_t            *out_vocab_size,
    uint32_t            *out_pos,
    uint64_t            *out_lm_runs,
    uint64_t            *out_lm_skips);

/** Return maximum KV sequence length allocated for the wrapped root backbone. */
uint32_t lfm_root_bb_max_seq(const lfm_root_bb_t *bb);

/** Return true when GGUF BPE tokenizer tables were loaded cleanly. */
bool lfm_root_bb_has_vocab(const lfm_root_bb_t *bb);

/** Resolve LFM3-Audio-2B special token IDs (falling back to canonical IDs if absent). */
lfm_status_t lfm_root_bb_get_specials(
    const lfm_root_bb_t    *bb,
    lfm_root_bb_specials_t *out_specials);

/** Encode UTF-8 text (preserving ChatML <|...|> special tags) into token IDs. */
lfm_status_t lfm_root_bb_tokenize(
    const lfm_root_bb_t *bb,
    const char          *text,
    uint32_t            *out_ids,
    uint32_t             max_ids,
    uint32_t            *out_count);

/** Decode one token ID into UTF-8 bytes; skips control/special tags cleanly (returns 0). */
size_t lfm_root_bb_detokenize(
    const lfm_root_bb_t *bb,
    uint32_t             token_id,
    char                *out_buf,
    size_t               out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_ROOT_ADAPTER_H */
