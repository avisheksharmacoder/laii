#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#define LFM3_ENGINE_NO_MAIN 1
#include "tools/lfm3_engine.c"
#include "tools/lfm2_bpe.c"

#include "lfm3_root_adapter.h"
#include "lfm_cpu_governor.h"
#include "lfm_depth_fsm.h"

#include <stdlib.h>
#include <string.h>

struct lfm_root_bb {
    LFM2Model              model;
    LFM3State              state;
    LFM2Vocab              vocab;
    bool                   vocab_loaded;
    lfm_root_bb_specials_t specials;
    uint32_t               pos;
    uint64_t               lm_head_runs;
    uint64_t               lm_head_skips;
};

static uint32_t root_resolve_special(const LFM2Vocab *v, const char *tag, uint32_t fallback) {
    if (!v || !tag) return fallback;
    uint32_t tid = vocab_lookup_str(v, tag, strlen(tag));
    return (tid != UINT32_MAX) ? tid : fallback;
}

static bool root_is_control_tag_str(const char *s, uint32_t len) {
    return (s && len >= 4U && s[0] == '<' && s[1] == '|' &&
            s[len - 2U] == '|' && s[len - 1U] == '>');
}

static lfm_status_t root_bb_reset(void *bb_ctx) {
    struct lfm_root_bb *r = (struct lfm_root_bb *)bb_ctx;
    if (!r) return LFM_AUDIO_ERR_INVAL;
    lfm3_state_reset(&r->state, &r->model);
    r->pos = 0U;
    return LFM_AUDIO_OK;
}

static lfm_status_t root_bb_forward_token(void     *bb_ctx,
                                          uint32_t  token_id,
                                          float    *out_hidden,
                                          float    *out_logits) {
    struct lfm_root_bb *r = (struct lfm_root_bb *)bb_ctx;
    if (!r || token_id >= r->model.cfg.n_vocab) return LFM_AUDIO_ERR_INVAL;
    if (r->pos >= r->state.max_seq_len) return LFM_AUDIO_ERR_FULL;

    const bool compute_logits = (out_logits != NULL);
    float     *logits = lfm3_forward_token(&r->model, &r->state, token_id, r->pos, compute_logits);
    if (compute_logits && !logits) {
        return LFM_AUDIO_ERR_IO;
    }

    r->pos++;
    if (compute_logits) {
        r->lm_head_runs++;
        memcpy(out_logits, logits, (size_t)r->model.cfg.n_vocab * sizeof(float));
    } else {
        r->lm_head_skips++;
    }

    if (out_hidden) {
        lfm2_rmsnorm(out_hidden, r->state.x, r->model.output_norm,
                     r->model.cfg.n_embd, r->model.cfg.rms_norm_eps);
    }
    return LFM_AUDIO_OK;
}

static lfm_status_t root_bb_forward_embd(void        *bb_ctx,
                                         const float *embd,
                                         uint32_t     n_tokens,
                                         float       *out_hidden,
                                         float       *out_logits) {
    struct lfm_root_bb *r = (struct lfm_root_bb *)bb_ctx;
    if (!r || (n_tokens > 0U && !embd)) return LFM_AUDIO_ERR_INVAL;
    if (n_tokens == 0U) return LFM_AUDIO_OK;
    if ((uint64_t)r->pos + (uint64_t)n_tokens > (uint64_t)r->state.max_seq_len) {
        return LFM_AUDIO_ERR_FULL;
    }

    const uint32_t D        = r->model.cfg.n_embd;
    uint32_t       offset   = 0U;
    uint32_t       last_b   = 1U;

    while (offset < n_tokens) {
        uint32_t chunk = n_tokens - offset;
        if (chunk > LFM2_MAX_BATCH) chunk = LFM2_MAX_BATCH;
        bool is_final_chunk = (offset + chunk == n_tokens);
        bool want_logits    = (is_final_chunk && out_logits != NULL);

        lfm3_forward_embd_batch(&r->model, &r->state,
                                embd + (size_t)offset * (size_t)D,
                                chunk, r->pos, want_logits);
        r->pos += chunk;
        last_b  = chunk;

        if (want_logits) {
            r->lm_head_runs++;
            memcpy(out_logits, r->state.logits, (size_t)r->model.cfg.n_vocab * sizeof(float));
        } else {
            r->lm_head_skips += chunk;
        }
        offset += chunk;
    }

    if (out_hidden) {
        const float *last_x = r->state.x + (size_t)(last_b - 1U) * (size_t)D;
        lfm2_rmsnorm(out_hidden, last_x, r->model.output_norm, D, r->model.cfg.rms_norm_eps);
    }
    return LFM_AUDIO_OK;
}

static const lfm_backbone_vtbl_t g_root_bb_vtbl = {
    .reset         = root_bb_reset,
    .forward_token = root_bb_forward_token,
    .forward_embd  = root_bb_forward_embd
};

lfm_status_t lfm_root_bb_open(lfm_root_bb_t **out_bb,
                              const char     *gguf_path,
                              uint32_t        max_seq_len,
                              uint32_t        n_threads) {
    if (!out_bb || !gguf_path || max_seq_len == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    *out_bb = NULL;

    lfm_cpu_governor_t gov = {0};
    uint32_t eff_threads   = n_threads;
    if (lfm_cpu_gov_discover(&gov) == LFM_AUDIO_OK) {
        eff_threads = lfm_cpu_gov_clamp_threads(&gov, n_threads);
    }

    struct lfm_root_bb *r = (struct lfm_root_bb *)calloc(1U, sizeof(struct lfm_root_bb));
    if (!r) return LFM_AUDIO_ERR_NOMEM;

    if (!lfm2_load_gguf(gguf_path, &r->model)) {
        free(r);
        return LFM_AUDIO_ERR_IO;
    }
    if (!lfm3_state_init(&r->state, &r->model, max_seq_len, eff_threads)) {
        lfm2_free_model(&r->model);
        free(r);
        return LFM_AUDIO_ERR_NOMEM;
    }

    /* Harden LFM2 conv_k < 7 models: lfm3_shortconv7_gate_conv always indexes LFM3_SHORTCONV_HIST (6) slots */
    if (r->state.hist_len < LFM3_SHORTCONV_HIST) {
        const size_t full_conv_bytes = (size_t)LFM3_SHORTCONV_HIST * (size_t)r->model.cfg.n_embd * sizeof(float);
        for (uint32_t l = 0U; l < r->model.cfg.n_layers; ++l) {
            if (r->model.layers[l].block_type == LFM2_BLOCK_SHORTCONV) {
                free(r->state.conv_ring[l]);
                r->state.conv_ring[l] = (float *)lfm3_aligned_calloc_64(full_conv_bytes);
                if (!r->state.conv_ring[l]) {
                    lfm3_state_free(&r->state);
                    lfm2_free_model(&r->model);
                    free(r);
                    return LFM_AUDIO_ERR_NOMEM;
                }
                for (uint32_t b = 0U; b < LFM2_MAX_BATCH; ++b) {
                    free(r->state.conv_trace[b][l]);
                    r->state.conv_trace[b][l] = (float *)lfm3_aligned_calloc_64(full_conv_bytes);
                    if (!r->state.conv_trace[b][l]) {
                        lfm3_state_free(&r->state);
                        lfm2_free_model(&r->model);
                        free(r);
                        return LFM_AUDIO_ERR_NOMEM;
                    }
                }
            }
        }
        r->state.hist_len = LFM3_SHORTCONV_HIST;
    }

    if (!lfm2_vocab_load(&r->vocab, &r->model)) {
        lfm2_vocab_free(&r->vocab);
        r->vocab_loaded = false;
    } else {
        r->vocab_loaded = true;
    }

    const uint32_t def_bos = (r->model.cfg.n_vocab > 124900U) ? 124894U : 1U;
    const uint32_t def_im  = (r->model.cfg.n_vocab > 124900U) ? 124899U : 6U;
    const uint32_t def_eos = (r->model.cfg.n_vocab > 124900U) ? 124900U : 7U;
    r->specials.bos         = r->vocab_loaded
                                  ? root_resolve_special(&r->vocab, "<|startoftext|>", r->vocab.id_bos)
                                  : def_bos;
    r->specials.im_start    = r->vocab_loaded
                                  ? root_resolve_special(&r->vocab, "<|im_start|>", r->vocab.id_im_start)
                                  : def_im;
    r->specials.im_end      = r->vocab_loaded
                                  ? root_resolve_special(&r->vocab, "<|im_end|>", r->vocab.id_im_end)
                                  : def_eos;
    r->specials.audio_start = root_resolve_special(r->vocab_loaded ? &r->vocab : NULL, "<|audio_start|>", LFM3_TOK_AUDIO_START);
    r->specials.text_start  = root_resolve_special(r->vocab_loaded ? &r->vocab : NULL, "<|text_start|>",  125013U);
    r->specials.text_end    = root_resolve_special(r->vocab_loaded ? &r->vocab : NULL, "<|text_end|>",    LFM3_TOK_TEXT_END);
    r->specials.mixed_start = root_resolve_special(r->vocab_loaded ? &r->vocab : NULL, "<|mixed_start|>", LFM3_TOK_MIXED_START);
    r->specials.mixed_end   = root_resolve_special(r->vocab_loaded ? &r->vocab : NULL, "<|mixed_end|>",   125016U);
    r->specials.audio_in    = root_resolve_special(r->vocab_loaded ? &r->vocab : NULL, "<|audio|>",       LFM3_TOK_AUDIO_IN);
    r->specials.audio_out   = root_resolve_special(r->vocab_loaded ? &r->vocab : NULL, "<|audio_out|>",   LFM3_TOK_AUDIO_OUT);

    *out_bb = r;
    return LFM_AUDIO_OK;
}

void lfm_root_bb_close(lfm_root_bb_t *bb) {
    if (!bb) return;
    if (bb->vocab_loaded) {
        lfm2_vocab_free(&bb->vocab);
        bb->vocab_loaded = false;
    }
    lfm3_state_free(&bb->state);
    lfm2_free_model(&bb->model);
    free(bb);
}

lfm_status_t lfm_root_bb_fill_adapter(lfm_root_bb_t *bb, lfm_backbone_adapter_t *out_adapter) {
    if (!bb || !out_adapter) return LFM_AUDIO_ERR_INVAL;
    out_adapter->vtbl            = &g_root_bb_vtbl;
    out_adapter->ctx             = bb;
    out_adapter->backbone_dim    = bb->model.cfg.n_embd;
    out_adapter->text_vocab_size = bb->model.cfg.n_vocab;
    return LFM_AUDIO_OK;
}

void lfm_root_bb_get_info(const lfm_root_bb_t *bb,
                          uint32_t            *out_n_layers,
                          uint32_t            *out_d_model,
                          uint32_t            *out_vocab_size,
                          uint32_t            *out_pos,
                          uint64_t            *out_lm_runs,
                          uint64_t            *out_lm_skips) {
    if (!bb) return;
    if (out_n_layers)   *out_n_layers   = bb->model.cfg.n_layers;
    if (out_d_model)    *out_d_model    = bb->model.cfg.n_embd;
    if (out_vocab_size) *out_vocab_size = bb->model.cfg.n_vocab;
    if (out_pos)        *out_pos        = bb->pos;
    if (out_lm_runs)    *out_lm_runs    = bb->lm_head_runs;
    if (out_lm_skips)   *out_lm_skips   = bb->lm_head_skips;
}

uint32_t lfm_root_bb_max_seq(const lfm_root_bb_t *bb) {
    return bb ? (uint32_t)bb->state.max_seq_len : 0U;
}

bool lfm_root_bb_has_vocab(const lfm_root_bb_t *bb) {
    return (bb != NULL && bb->vocab_loaded);
}

lfm_status_t lfm_root_bb_get_specials(const lfm_root_bb_t    *bb,
                                      lfm_root_bb_specials_t *out_specials) {
    if (!bb || !out_specials) return LFM_AUDIO_ERR_INVAL;
    *out_specials = bb->specials;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_root_bb_tokenize(const lfm_root_bb_t *bb,
                                  const char          *text,
                                  uint32_t            *out_ids,
                                  uint32_t             max_ids,
                                  uint32_t            *out_count) {
    if (!bb || !text || !out_count || (max_ids > 0U && !out_ids)) {
        return LFM_AUDIO_ERR_INVAL;
    }
    *out_count = 0U;
    if (!bb->vocab_loaded) return LFM_AUDIO_ERR_FORMAT;
    if (text[0] == '\0') return LFM_AUDIO_OK;
    if (max_ids == 0U) return LFM_AUDIO_ERR_FULL;

    *out_count = lfm2_tokenize(&bb->vocab, text, out_ids, max_ids);
    return LFM_AUDIO_OK;
}

size_t lfm_root_bb_detokenize(const lfm_root_bb_t *bb,
                              uint32_t             token_id,
                              char                *out_buf,
                              size_t               out_cap) {
    if (!bb || !bb->vocab_loaded || !out_buf || out_cap == 0U || token_id >= bb->vocab.n_vocab) {
        return 0U;
    }
    if (token_id == bb->vocab.id_bos || token_id == bb->vocab.id_im_end ||
        token_id == bb->vocab.id_im_start || token_id == bb->vocab.id_pad ||
        token_id == bb->specials.text_end || token_id == bb->specials.audio_start ||
        token_id == bb->specials.mixed_start || token_id == bb->specials.mixed_end ||
        token_id == bb->specials.audio_in || token_id == bb->specials.audio_out) {
        out_buf[0] = '\0';
        return 0U;
    }
    const char    *tok = bb->vocab.tokens[token_id];
    const uint32_t len = bb->vocab.token_lens[token_id];
    if (root_is_control_tag_str(tok, len)) {
        out_buf[0] = '\0';
        return 0U;
    }
    size_t n = lfm2_detokenize_token(&bb->vocab, token_id, out_buf, (out_cap > 1U) ? (out_cap - 1U) : out_cap);
    if (n < out_cap) out_buf[n] = '\0';
    else out_buf[out_cap - 1U] = '\0';
    return n;
}
