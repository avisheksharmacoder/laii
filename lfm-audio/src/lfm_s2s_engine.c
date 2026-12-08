#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "lfm_s2s_engine.h"

#include <math.h>
#include <string.h>
#include <time.h>

/* --------------------------------------------------------------------------
 * Internal Helpers (PRNG, EOS Check, Atomic Barge-In, Bounded Sleep)
 * -------------------------------------------------------------------------- */

static inline uint64_t s2s_xorshift64star(uint64_t *state) {
    uint64_t x = *state ? *state : 0x853C49E6748FEA9BULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static inline bool s2s_codes_hit_eos(const uint16_t codes[LFM3_FSQ_CODEBOOKS], uint16_t eos_code) {
    for (uint32_t cb = 0U; cb < LFM3_FSQ_CODEBOOKS; ++cb) {
        if (codes[cb] == eos_code) return true;
    }
    return false;
}

static inline bool s2s_atomic_cancelled(const _Atomic bool *flag) {
    if (!flag) return false;
    return atomic_load_explicit((_Atomic bool *)(uintptr_t)flag, memory_order_acquire);
}

static void s2s_sleep_us(uint32_t us) {
    if (us == 0U) return;
    struct timespec ts;
    ts.tv_sec  = (time_t)(us / 1000000U);
    ts.tv_nsec = (long)((us % 1000000U) * 1000U);
    (void)nanosleep(&ts, NULL);
}

static inline void s2s_rep_ring_push(lfm_s2s_engine_t *eng, uint32_t tok) {
    if (!eng->rep_ring || eng->rep_ring_cap == 0U) return;
    eng->rep_ring[eng->rep_ring_head] = tok;
    eng->rep_ring_head = (eng->rep_ring_head + 1U) % eng->rep_ring_cap;
    if (eng->rep_ring_len < eng->rep_ring_cap) eng->rep_ring_len++;
}

/* --------------------------------------------------------------------------
 * Zero-Malloc Sampler: Deduplicated Repetition Penalty + O(V log K) Top-K
 * + Iterative Descending Heapsort Top-P Nucleus
 * -------------------------------------------------------------------------- */

static float s2s_find_max_logit(const float *logits, uint32_t vocab_size, uint32_t *out_argmax) {
    float    mx     = -INFINITY;
    uint32_t argmax = 0U;
    for (uint32_t v = 0U; v < vocab_size; ++v) {
        float lv = logits[v];
        if (!isnan(lv) && lv > mx) {
            mx     = lv;
            argmax = v;
        }
    }
    *out_argmax = argmax;
    return mx;
}

static inline bool cand_is_worse(lfm_sample_cand_t a, lfm_sample_cand_t b) {
    return (a.val < b.val) || (a.val == b.val && a.id > b.id);
}

static void cand_minheap_sift_down(lfm_sample_cand_t *cands, uint32_t n, uint32_t i) {
    for (;;) {
        uint32_t l = 2U * i + 1U;
        if (l >= n) break;
        uint32_t r = l + 1U;
        uint32_t w = (r < n && cand_is_worse(cands[r], cands[l])) ? r : l;
        if (!cand_is_worse(cands[w], cands[i])) break;
        lfm_sample_cand_t tmp = cands[i];
        cands[i] = cands[w];
        cands[w] = tmp;
        i = w;
    }
}

static void cand_sort_descending(lfm_sample_cand_t *cands, uint32_t n) {
    if (n <= 1U) return;
    for (uint32_t i = n >> 1; i > 0U; --i) {
        cand_minheap_sift_down(cands, n, i - 1U);
    }
    for (uint32_t end = n - 1U; end > 0U; --end) {
        lfm_sample_cand_t tmp = cands[0];
        cands[0]   = cands[end];
        cands[end] = tmp;
        cand_minheap_sift_down(cands, end, 0U);
    }
}

static void s2s_apply_repetition_penalty(float          *logits,
                                         uint32_t        vocab_size,
                                         float           repeat_penalty,
                                         const uint32_t *recent_tokens,
                                         uint32_t        n_recent) {
    if (!(repeat_penalty > 1.0f) || !recent_tokens || n_recent == 0U) {
        return;
    }
    const float inv_pen = 1.0f / repeat_penalty;

    for (uint32_t i = 0U; i < n_recent; ++i) {
        uint32_t tok = recent_tokens[i];
        if (tok >= vocab_size) continue;

        bool dup = false;
        for (uint32_t j = 0U; j < i; ++j) {
            if (recent_tokens[j] == tok) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        float lv = logits[tok];
        if (isnan(lv)) continue;
        logits[tok] = (lv > 0.0f) ? (lv * inv_pen) : (lv * repeat_penalty);
    }
}

static uint32_t s2s_draw_from_cands(const lfm_sample_cand_t *cands,
                                    uint32_t                 n,
                                    double                   total_w,
                                    float                    top_p,
                                    uint64_t                *rng_state) {
    if (n == 0U) return 0U;
    if (n == 1U || !(total_w > 0.0)) return cands[0].id;

    uint32_t keep     = n;
    double   kept_sum = total_w;

    if (top_p > 0.0f && top_p < 1.0f) {
        const double threshold = (double)top_p * total_w;
        double       cum       = 0.0;
        keep = 0U;
        for (uint32_t i = 0U; i < n; ++i) {
            cum += (double)cands[i].val;
            keep = i + 1U;
            if (cum >= threshold) break;
        }
        if (keep == 0U) keep = 1U;
        kept_sum = cum;
    }

    if (keep == 1U || !(kept_sum > 0.0)) {
        return cands[0].id;
    }

    uint64_t rbits = s2s_xorshift64star(rng_state);
    double   u     = ((double)(rbits >> 11) / (double)(1ULL << 53)) * kept_sum;
    double   acc   = 0.0;
    for (uint32_t i = 0U; i < keep; ++i) {
        acc += (double)cands[i].val;
        if (acc >= u) {
            return cands[i].id;
        }
    }
    return cands[keep - 1U].id;
}

uint32_t lfm_s2s_sample_logits(float             *logits,
                               uint32_t           vocab_size,
                               float              temperature,
                               uint32_t           top_k,
                               float              top_p,
                               float              repeat_penalty,
                               const uint32_t    *recent_tokens,
                               uint32_t           n_recent,
                               lfm_sample_cand_t *cand_scratch,
                               uint32_t           cand_cap,
                               uint64_t          *rng_state) {
    if (!logits || vocab_size == 0U) return 0U;

    s2s_apply_repetition_penalty(logits, vocab_size, repeat_penalty, recent_tokens, n_recent);

    if (!(temperature > 0.0f) || top_k == 1U) {
        uint32_t argmax = 0U;
        (void)s2s_find_max_logit(logits, vocab_size, &argmax);
        return argmax;
    }

    const double inv_t    = 1.0 / (double)temperature;
    const bool   use_topk = (top_k > 1U && top_k < vocab_size && cand_scratch && cand_cap >= top_k);
    const bool   use_topp = (top_p > 0.0f && top_p < 1.0f);

    if (use_topk) {
        uint32_t hsz = 0U;
        for (uint32_t v = 0U; v < vocab_size; ++v) {
            float lv = logits[v];
            if (isnan(lv)) continue;

            lfm_sample_cand_t cur = { .val = lv, .id = v };
            if (hsz < top_k) {
                cand_scratch[hsz++] = cur;
                if (hsz == top_k) {
                    for (uint32_t i = top_k >> 1; i > 0U; --i) {
                        cand_minheap_sift_down(cand_scratch, top_k, i - 1U);
                    }
                }
            } else if (cand_is_worse(cand_scratch[0], cur)) {
                cand_scratch[0] = cur;
                cand_minheap_sift_down(cand_scratch, top_k, 0U);
            }
        }
        if (hsz == 0U) return 0U;

        cand_sort_descending(cand_scratch, hsz);

        const double mx  = (double)cand_scratch[0].val;
        double       sum = 0.0;
        for (uint32_t i = 0U; i < hsz; ++i) {
            double w = exp(((double)cand_scratch[i].val - mx) * inv_t);
            cand_scratch[i].val = (float)w;
            sum += w;
        }
        return s2s_draw_from_cands(cand_scratch, hsz, sum, use_topp ? top_p : 1.0f, rng_state);
    }

    uint32_t argmax = 0U;
    float    mx     = s2s_find_max_logit(logits, vocab_size, &argmax);
    if (isinf(mx)) return argmax;

    if (use_topp && cand_scratch && cand_cap >= vocab_size) {
        uint32_t n_cand = 0U;
        double   sum    = 0.0;
        for (uint32_t v = 0U; v < vocab_size; ++v) {
            float lv = logits[v];
            if (isnan(lv)) continue;
            double w = exp(((double)lv - (double)mx) * inv_t);
            cand_scratch[n_cand].val = (float)w;
            cand_scratch[n_cand].id  = v;
            n_cand++;
            sum += w;
        }
        if (n_cand == 0U || !(sum > 0.0)) return argmax;

        cand_sort_descending(cand_scratch, n_cand);
        return s2s_draw_from_cands(cand_scratch, n_cand, sum, top_p, rng_state);
    }

    double sum = 0.0;
    for (uint32_t v = 0U; v < vocab_size; ++v) {
        float lv = logits[v];
        if (!isnan(lv)) sum += exp(((double)lv - (double)mx) * inv_t);
    }
    if (!(sum > 0.0)) return argmax;

    uint64_t rbits = s2s_xorshift64star(rng_state);
    double   u     = ((double)(rbits >> 11) / (double)(1ULL << 53)) * sum;
    double   acc   = 0.0;
    for (uint32_t v = 0U; v < vocab_size; ++v) {
        float lv = logits[v];
        if (!isnan(lv)) {
            acc += exp(((double)lv - (double)mx) * inv_t);
            if (acc >= u) return v;
        }
    }
    return argmax;
}

/* --------------------------------------------------------------------------
 * 1. Initialization (100% Arena-Backed, Zero Runtime Malloc)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_s2s_engine_init(lfm_s2s_engine_t             *eng,
                                 lfm_arena_t                  *arena,
                                 lfm_rt_pipeline_t            *rt_pipe,
                                 lfm_depth_ctx_t              *depth,
                                 const lfm_backbone_adapter_t *bb,
                                 const lfm_s2s_cfg_t          *cfg) {
    if (!eng || !arena || !rt_pipe || !depth || !bb || !bb->vtbl ||
        !bb->vtbl->forward_token || !bb->vtbl->forward_embd ||
        bb->backbone_dim == 0U || bb->text_vocab_size == 0U ||
        bb->backbone_dim > LFM3_BACKBONE_DIM ||
        depth->cfg.backbone_dim != bb->backbone_dim) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_s2s_cfg_t eff = {
        .tok_text_end         = LFM3_TOK_TEXT_END,
        .tok_im_end           = LFM3_TOK_IM_END,
        .code_audio_end       = LFM3_AUDIO_EOS_CODE,
        .text_temperature     = 0.0f,
        .text_top_k           = 0U,
        .text_top_p           = 1.0f,
        .repeat_penalty       = 1.0f,
        .repeat_last_n        = 0U,
        .audio_temperature    = 0.0f,
        .rng_seed             = 0x5250CAFE0001ULL,
        .max_prefill_batch    = 8U,
        .backpressure_wait_us = 1000U,
        .on_text_token        = NULL,
        .on_audio_frame       = NULL,
        .cb_user_ctx          = NULL
    };
    if (cfg) {
        eff = *cfg;
        if (eff.max_prefill_batch == 0U) eff.max_prefill_batch = 8U;
        if (eff.rng_seed == 0ULL)        eff.rng_seed          = 0x5250CAFE0001ULL;
    }

    const size_t bb_dim = (size_t)bb->backbone_dim;
    const size_t vocab  = (size_t)bb->text_vocab_size;
    const size_t batch  = (size_t)eff.max_prefill_batch;

    uint32_t rep_cap = 0U;
    if (eff.repeat_penalty > 1.0f) {
        rep_cap = (eff.repeat_last_n > 0U) ? eff.repeat_last_n : 64U;
    }

    uint32_t cand_cap = 0U;
    if (eff.text_top_k > 1U && eff.text_top_k < bb->text_vocab_size) {
        cand_cap = eff.text_top_k;
    } else if (eff.text_top_p > 0.0f && eff.text_top_p < 1.0f) {
        cand_cap = bb->text_vocab_size;
    }

    float *cur_hidden     = (float *)lfm_arena_alloc(arena, bb_dim * sizeof(float), LFM_CACHE_LINE);
    float *cur_logits     = (float *)lfm_arena_alloc(arena, vocab  * sizeof(float), LFM_CACHE_LINE);
    float *audio_embd_sum = (float *)lfm_arena_alloc(arena, bb_dim * sizeof(float), LFM_CACHE_LINE);
    float *embd_batch     = (float *)lfm_arena_alloc(arena, batch * bb_dim * sizeof(float), LFM_CACHE_LINE);
    float *ring_embd_tmp  = (float *)lfm_arena_alloc(arena, LFM3_BACKBONE_DIM * sizeof(float), LFM_CACHE_LINE);

    if (!cur_hidden || !cur_logits || !audio_embd_sum || !embd_batch || !ring_embd_tmp) {
        return LFM_AUDIO_ERR_NOMEM;
    }

    lfm_sample_cand_t *sample_cands = NULL;
    uint32_t          *rep_ring     = NULL;
    if (cand_cap > 0U) {
        sample_cands = (lfm_sample_cand_t *)lfm_arena_alloc(
            arena, (size_t)cand_cap * sizeof(lfm_sample_cand_t), LFM_CACHE_LINE);
        if (!sample_cands) return LFM_AUDIO_ERR_NOMEM;
    }
    if (rep_cap > 0U) {
        rep_ring = (uint32_t *)lfm_arena_alloc(
            arena, (size_t)rep_cap * sizeof(uint32_t), LFM_CACHE_LINE);
        if (!rep_ring) return LFM_AUDIO_ERR_NOMEM;
    }

    memset(eng, 0, sizeof(*eng));
    memset(cur_hidden,     0, bb_dim * sizeof(float));
    memset(cur_logits,     0, vocab  * sizeof(float));
    memset(audio_embd_sum, 0, bb_dim * sizeof(float));

    eng->cfg             = eff;
    eng->bb              = *bb;
    eng->rt_pipe         = rt_pipe;
    eng->depth           = depth;
    eng->rng_state       = eff.rng_seed;
    eng->cur_hidden      = cur_hidden;
    eng->cur_logits      = cur_logits;
    eng->audio_embd_sum  = audio_embd_sum;
    eng->embd_batch      = embd_batch;
    eng->ring_embd_tmp   = ring_embd_tmp;
    eng->sample_cands    = sample_cands;
    eng->sample_cand_cap = cand_cap;
    eng->rep_ring        = rep_ring;
    eng->rep_ring_cap    = rep_cap;

    return lfm_fsm_init(&eng->fsm, LFM_MODE_S2S,
                        eff.tok_text_end, eff.tok_im_end, eff.code_audio_end);
}

/* --------------------------------------------------------------------------
 * 2. Turn Setup, Text Prefill & Audio Embedding Ingestion
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_s2s_prefill_tokens(lfm_s2s_engine_t *eng,
                                    const uint32_t   *tokens,
                                    uint32_t          n_tokens) {
    if (!eng || !eng->bb.vtbl || (n_tokens > 0U && !tokens)) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (n_tokens == 0U) {
        return LFM_AUDIO_OK;
    }

    bool need_logits = (lfm_fsm_next_action(&eng->fsm) == LFM_FSM_EMIT_TEXT);
    for (uint32_t i = 0U; i < n_tokens; ++i) {
        bool   is_last = (i + 1U == n_tokens);
        float *out_h   = is_last ? eng->cur_hidden : NULL;
        float *out_l   = (is_last && need_logits) ? eng->cur_logits : NULL;

        lfm_status_t st = eng->bb.vtbl->forward_token(eng->bb.ctx, tokens[i], out_h, out_l);
        if (st != LFM_AUDIO_OK) {
            return st;
        }
        s2s_rep_ring_push(eng, tokens[i]);
    }

    eng->has_hidden = true;
    eng->has_logits = need_logits;
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_s2s_turn_begin(lfm_s2s_engine_t *eng,
                                lfm_audio_mode_t  mode,
                                const uint32_t   *prompt_tokens,
                                uint32_t          n_prompt_tokens) {
    if (!eng || !eng->bb.vtbl || (n_prompt_tokens > 0U && !prompt_tokens)) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_status_t st = lfm_fsm_init(&eng->fsm, mode,
                                   eng->cfg.tok_text_end,
                                   eng->cfg.tok_im_end,
                                   eng->cfg.code_audio_end);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    eng->has_hidden        = false;
    eng->has_logits        = false;
    eng->has_pending_audio = false;
    eng->rep_ring_len      = 0U;
    eng->rep_ring_head     = 0U;
    memset(&eng->stats, 0, sizeof(eng->stats));

    if (n_prompt_tokens > 0U) {
        return lfm_s2s_prefill_tokens(eng, prompt_tokens, n_prompt_tokens);
    }
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_s2s_ingest_audio(lfm_s2s_engine_t *eng,
                                  uint32_t          max_tokens,
                                  uint32_t         *out_ingested) {
    if (!eng || !eng->rt_pipe || !out_ingested) {
        return LFM_AUDIO_ERR_INVAL;
    }

    *out_ingested = 0U;
    if (max_tokens == 0U) {
        return LFM_AUDIO_OK;
    }

    const uint32_t bb_dim      = eng->bb.backbone_dim;
    const size_t   bb_bytes    = (size_t)bb_dim * sizeof(float);
    const bool     direct_pop  = (eng->rt_pipe->ring_embd.elem_size == bb_bytes);
    const bool     need_logits = (lfm_fsm_next_action(&eng->fsm) == LFM_FSM_EMIT_TEXT);

    uint32_t total = 0U;
    while (total < max_tokens) {
        uint32_t want = max_tokens - total;
        if (want > eng->cfg.max_prefill_batch) {
            want = eng->cfg.max_prefill_batch;
        }

        uint32_t got = 0U;
        if (direct_pop) {
            got = lfm_rt_pop_audio_embd(eng->rt_pipe, eng->embd_batch, want);
        } else {
            for (uint32_t k = 0U; k < want; ++k) {
                if (lfm_rt_pop_audio_embd(eng->rt_pipe, eng->ring_embd_tmp, 1U) == 0U) {
                    break;
                }
                memcpy(eng->embd_batch + (size_t)k * (size_t)bb_dim,
                       eng->ring_embd_tmp, bb_bytes);
                got++;
            }
        }

        if (got == 0U) {
            break;
        }

        bool   more_in_ring = (lfm_spsc_available(&eng->rt_pipe->ring_embd) > 0U) &&
                              (total + got < max_tokens);
        float *out_l        = (!more_in_ring && need_logits) ? eng->cur_logits : NULL;

        lfm_status_t st = lfm3_forward_embd(&eng->bb, eng->embd_batch, got,
                                            eng->cur_hidden, out_l);
        if (st != LFM_AUDIO_OK) {
            *out_ingested = total;
            return st;
        }

        total += got;
        eng->stats.audio_tokens_ingested += (uint64_t)got;
        eng->has_hidden = true;
        eng->has_logits = (out_l != NULL);
    }

    *out_ingested = total;
    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 3. Single FSM-Governed Generation Step (Text Sample OR MaskGIT Audio Frame)
 * -------------------------------------------------------------------------- */

static lfm_status_t s2s_commit_audio_frame(lfm_s2s_engine_t      *eng,
                                           const uint16_t         codes[LFM3_FSQ_CODEBOOKS],
                                           bool                   is_eos,
                                           lfm_s2s_step_result_t *out_res) {
    lfm_status_t st = lfm_fsm_on_audio_frame(&eng->fsm, codes);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    if (!is_eos) {
        eng->stats.audio_frames_emitted++;
    }
    if (eng->cfg.on_audio_frame) {
        eng->cfg.on_audio_frame(eng->cfg.cb_user_ctx, codes, is_eos);
    }

    if (out_res) {
        out_res->action       = LFM_FSM_EMIT_AUDIO;
        out_res->text_token   = 0U;
        out_res->audio_is_eos = is_eos;
        memcpy(out_res->audio_codes, codes, sizeof(out_res->audio_codes));
    }

    lfm_fsm_action_t next_act = lfm_fsm_next_action(&eng->fsm);
    if (next_act == LFM_FSM_DONE) {
        eng->has_hidden = false;
        eng->has_logits = false;
        return LFM_AUDIO_OK;
    }

    st = lfm_depth_sum_embeddings(eng->depth, codes, eng->audio_embd_sum);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    float *next_logits = (next_act == LFM_FSM_EMIT_TEXT) ? eng->cur_logits : NULL;
    st = lfm3_forward_embd(&eng->bb, eng->audio_embd_sum, 1U, eng->cur_hidden, next_logits);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    eng->has_hidden = true;
    eng->has_logits = (next_logits != NULL);
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_s2s_step(lfm_s2s_engine_t *eng, lfm_s2s_step_result_t *out_res) {
    if (!eng || !eng->rt_pipe || !eng->depth || !eng->bb.vtbl) {
        return LFM_AUDIO_ERR_INVAL;
    }

    if (out_res) {
        memset(out_res, 0, sizeof(*out_res));
    }

    if (eng->has_pending_audio) {
        if (lfm_rt_push_audio_codes(eng->rt_pipe, eng->pending_audio_codes, 1U) == 0U) {
            eng->stats.backpressure_retries++;
            return LFM_AUDIO_ERR_FULL;
        }
        eng->has_pending_audio = false;
        return s2s_commit_audio_frame(eng, eng->pending_audio_codes, false, out_res);
    }

    lfm_fsm_action_t act = lfm_fsm_next_action(&eng->fsm);
    if (act == LFM_FSM_DONE) {
        if (out_res) out_res->action = LFM_FSM_DONE;
        return LFM_AUDIO_OK;
    }

    if (!eng->has_hidden) {
        return LFM_AUDIO_ERR_INVAL;
    }

    if (act == LFM_FSM_EMIT_TEXT) {
        if (!eng->has_logits) {
            return LFM_AUDIO_ERR_INVAL;
        }

        uint32_t tok = lfm_s2s_sample_logits(
            eng->cur_logits, eng->bb.text_vocab_size,
            eng->cfg.text_temperature, eng->cfg.text_top_k, eng->cfg.text_top_p,
            eng->cfg.repeat_penalty, eng->rep_ring, eng->rep_ring_len,
            eng->sample_cands, eng->sample_cand_cap, &eng->rng_state);
        s2s_rep_ring_push(eng, tok);

        lfm_status_t st = lfm_fsm_on_text_token(&eng->fsm, tok);
        if (st != LFM_AUDIO_OK) {
            return st;
        }

        eng->stats.text_tokens_emitted++;
        if (eng->cfg.on_text_token) {
            eng->cfg.on_text_token(eng->cfg.cb_user_ctx, tok);
        }

        if (out_res) {
            out_res->action     = LFM_FSM_EMIT_TEXT;
            out_res->text_token = tok;
        }

        lfm_fsm_action_t next_act = lfm_fsm_next_action(&eng->fsm);
        if (next_act == LFM_FSM_DONE) {
            eng->has_hidden = false;
            eng->has_logits = false;
            return LFM_AUDIO_OK;
        }

        float *next_logits = (next_act == LFM_FSM_EMIT_TEXT) ? eng->cur_logits : NULL;
        st = eng->bb.vtbl->forward_token(eng->bb.ctx, tok, eng->cur_hidden, next_logits);
        if (st != LFM_AUDIO_OK) {
            return st;
        }

        eng->has_hidden = true;
        eng->has_logits = (next_logits != NULL);
        return LFM_AUDIO_OK;
    }

    uint16_t codes[LFM3_FSQ_CODEBOOKS];
    lfm_status_t st = lfm_depth_decode_frame(eng->depth, eng->cur_hidden,
                                             eng->cfg.audio_temperature,
                                             &eng->rng_state, codes);
    if (st != LFM_AUDIO_OK) {
        return st;
    }

    bool is_eos = s2s_codes_hit_eos(codes, eng->cfg.code_audio_end);
    if (!is_eos) {
        if (lfm_rt_push_audio_codes(eng->rt_pipe, codes, 1U) == 0U) {
            memcpy(eng->pending_audio_codes, codes, sizeof(codes));
            eng->has_pending_audio = true;
            eng->stats.backpressure_retries++;
            return LFM_AUDIO_ERR_FULL;
        }
    }

    return s2s_commit_audio_frame(eng, codes, is_eos, out_res);
}

/* --------------------------------------------------------------------------
 * 4. Turn Loop with Backpressure Wait & Atomic Barge-In Cancellation
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_s2s_run_turn(lfm_s2s_engine_t   *eng,
                              uint32_t            max_steps,
                              const _Atomic bool *cancel_flag,
                              uint32_t           *out_steps) {
    if (!eng) {
        return LFM_AUDIO_ERR_INVAL;
    }

    uint32_t steps = 0U;
    while (steps < max_steps) {
        if (s2s_atomic_cancelled(cancel_flag)) {
            break;
        }
        if (!eng->has_pending_audio && lfm_fsm_next_action(&eng->fsm) == LFM_FSM_DONE) {
            break;
        }

        lfm_s2s_step_result_t res;
        lfm_status_t st = lfm_s2s_step(eng, &res);
        if (st == LFM_AUDIO_ERR_FULL) {
            if (eng->cfg.backpressure_wait_us == 0U) {
                if (out_steps) *out_steps = steps;
                return LFM_AUDIO_ERR_FULL;
            }
            s2s_sleep_us(eng->cfg.backpressure_wait_us);
            continue;
        }
        if (st != LFM_AUDIO_OK) {
            if (out_steps) *out_steps = steps;
            return st;
        }

        if (res.action == LFM_FSM_DONE) {
            break;
        }
        steps++;
    }

    if (out_steps) {
        *out_steps = steps;
    }
    return LFM_AUDIO_OK;
}
