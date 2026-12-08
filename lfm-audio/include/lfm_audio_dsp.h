#ifndef LFM_AUDIO_DSP_H
#define LFM_AUDIO_DSP_H

#include "lfm_audio_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Sparse CSR row for triangular mel filterbank (201 FFT bins -> 128 mel bins) */
typedef struct {
    uint16_t start_bin;
    uint16_t len;
    uint32_t weight_offset;
} lfm_mel_span_t;

typedef struct {
    /* Precomputed tables (arena-allocated, 64B-aligned, read-only during inference) */
    float          *hann_win;         /* [400] periodic Hann window */
    float          *fft_twiddles;     /* 400-pt mixed-radix (2 x 8 x 25) tables */
    lfm_mel_span_t *mel_spans;        /* [128] sparse Slaney spans */
    float          *mel_weights;      /* packed non-zero filter weights */
    uint32_t        mel_nnz;

    /* Streaming ring state */
    float          *pcm_ring;         /* [400] contiguous sliding window */
    float          *fft_scratch;      /* [400] 64B-aligned windowed frame */
    float          *power_bins;       /* [208] 201 power bins (padded to 64B) */
    uint32_t        pcm_filled;
    uint64_t        total_samples;    /* total samples pushed since init/reset */
    uint64_t        frames_emitted;   /* total frames emitted since init/reset */

    /* Lfm3AudioFeatureExtractor log10 + affine parameters */
    float           log_floor;        /* -12.0f */
    float           norm_offset;      /*  4.0f  */
    float           inv_norm_divisor; /*  0.25f (= 1.0f / 4.0f) */
} lfm_mel_ctx_t;

lfm_status_t lfm_mel_init(
    lfm_mel_ctx_t *ctx,
    lfm_arena_t   *arena,
    float          sample_rate,
    float          f_min,
    float          f_max,
    float          log_floor,
    float          norm_offset,
    float          norm_divisor);

void lfm_mel_reset(lfm_mel_ctx_t *ctx);

/* Exact 400-point mixed-radix (16x25 via 2x8x25) real-to-complex FFT:
 * in_time[400] -> out_re[201], out_im[201] */
lfm_status_t lfm_rfft_400(
    const lfm_mel_ctx_t *ctx,
    const float         *in_time,
    float               *out_re,
    float               *out_im);

/* Sparse Slaney mel projection + log10 clamp + affine norm:
 * power_201[201] -> (max(log10(mel), log_floor) + norm_offset) / norm_divisor */
lfm_status_t lfm_mel_project_sparse(
    const lfm_mel_ctx_t *ctx,
    const float         *power_201,
    float               *out_mel_128);

/* Causal streaming PCM push (16 kHz mono float [-1, 1], center=False):
 * emits completed 128-bin frames every 160 samples once 400 samples accumulate. */
lfm_status_t lfm_mel_push_pcm(
    lfm_mel_ctx_t *ctx,
    const float   *pcm,
    uint32_t       n_samples,
    float         *out_frames,
    uint32_t       max_frames,
    uint32_t      *out_n_frames);

/* End-of-clip right-pad flush (matches Lfm3AudioFeatureExtractor pad_length):
 * emits 0 or 1 final zero-padded frame if trailing samples remain, then resets state. */
lfm_status_t lfm_mel_flush(
    lfm_mel_ctx_t *ctx,
    float         *out_frame_128,
    uint32_t       max_frames,
    uint32_t      *out_n_frames);

/* Exact output sample count for resampling src_len samples from src_sr -> dst_sr */
uint32_t lfm_resample_sinc_out_len(uint32_t src_len, uint32_t src_sr, uint32_t dst_sr);

/* Zero-malloc Blackman-Harris windowed-sinc resampler (anti-aliasing for downsampling,
 * band-limited interpolation for upsampling). dst_cap must be >= lfm_resample_sinc_out_len(). */
lfm_status_t lfm_resample_sinc_f32(
    const float *src,
    uint32_t     src_len,
    uint32_t     src_sr,
    float       *dst,
    uint32_t     dst_cap,
    uint32_t     dst_sr,
    uint32_t    *out_len);

#ifdef __cplusplus
}
#endif

#endif /* LFM_AUDIO_DSP_H */
