#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <math.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "lfm_audio_common.h"
#include "lfm3_ops.h"
#include "lfm_audio_dsp.h"
#include "lfm_audio_enc.h"
#include "lfm_audio_io.h"
#include "lfm_cpu_governor.h"
#include "lfm_depth_fsm.h"
#include "lfm_gguf_mmproj.h"
#include "lfm_rpack.h"
#include "lfm_rt_pipeline.h"
#include "lfm_s2s_engine.h"
#include "lfm_threadpool.h"
#include "lfm_vocoder.h"
#include "../examples/lfm3_root_adapter.h"

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#ifndef LFM_HAS_AUDIO_IO
#define LFM_HAS_AUDIO_IO 1
#endif

/* --------------------------------------------------------------------------
 * Timing, Binary I/O & Parity Metrics
 * -------------------------------------------------------------------------- */

static inline uint64_t cli_now_ns(void) {
    struct timespec ts;
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2U); return v; }
static inline uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4U); return v; }

static inline void wr_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2U); }
static inline void wr_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4U); }

static uint8_t *read_whole_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);

    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1U, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return NULL;
    }
    *out_size = (size_t)sz;
    return buf;
}

static bool write_whole_file(const char *path, const void *data, size_t nbytes) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    size_t wr = fwrite(data, 1U, nbytes, f);
    fclose(f);
    return wr == nbytes;
}

static float cli_max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0U; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || d > mx) mx = d;
    }
    return mx;
}

static double cli_cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static double cli_snr_db(const float *ref, const float *est, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        double r = (double)ref[i];
        double e = r - (double)est[i];
        sig += r * r;
        err += e * e;
    }
    if (err == 0.0) return 200.0;
    if (sig == 0.0) return -200.0;
    return 10.0 * log10(sig / err);
}

static bool cli_arena_mmap(lfm_arena_t *a, size_t bytes) {
    void *mem = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return false;
    a->base     = (uint8_t *)mem;
    a->cap      = bytes;
    a->offset   = 0U;
    a->owns_mem = true;
    return true;
}

static void cli_arena_unmap(lfm_arena_t *a) {
    if (a && a->owns_mem && a->base && a->cap > 0U) {
        (void)munmap(a->base, a->cap);
    }
    if (a) memset(a, 0, sizeof(*a));
}

static const lfm_rpack_t *cli_open_optional_rpack(lfm_rpack_t *rp,
                                                  lfm_arena_t *arena,
                                                  const char  *explicit_path,
                                                  const char  *gguf_path,
                                                  const lfm_gguf_file_t *gguf) {
    if (!rp || !arena || !gguf || !gguf->map_base) return NULL;
    memset(rp, 0, sizeof(*rp));
    rp->fd = -1;

    char derived[512];
    const char *path = explicit_path;
    if (!path && gguf_path) {
        int n = snprintf(derived, sizeof(derived), "%s.rpack", gguf_path);
        if (n > 0 && (size_t)n < sizeof(derived)) {
            path = derived;
        }
    }
    if (!path) return NULL;

    if (lfm_rpack_open(rp, arena, path, gguf, false) == LFM_AUDIO_OK) {
        return rp;
    }
    return NULL;
}

/* --------------------------------------------------------------------------
 * Zero-Dependency RIFF/WAVE Reader, Windowed-Sinc Resampler & Writer
 * -------------------------------------------------------------------------- */

typedef struct {
    float   *samples;
    uint32_t n_samples;
    uint32_t sample_rate;
    uint16_t orig_channels;
    uint16_t orig_bits;
} wav_audio_t;

static bool wav_read_mono_f32(const char *path, wav_audio_t *out) {
    memset(out, 0, sizeof(*out));
    size_t   sz  = 0U;
    uint8_t *raw = read_whole_file(path, &sz);
    if (!raw) return false;

    if (sz < 12U || memcmp(raw, "RIFF", 4U) != 0 || memcmp(raw + 8U, "WAVE", 4U) != 0) {
        free(raw);
        return false;
    }

    bool           have_fmt  = false;
    bool           have_data = false;
    uint16_t       fmt_tag   = 0U;
    uint16_t       channels  = 0U;
    uint32_t       sr        = 0U;
    uint16_t       bits      = 0U;
    uint16_t       block_aln = 0U;
    const uint8_t *data_ptr  = NULL;
    uint32_t       data_sz   = 0U;

    size_t off = 12U;
    while (off + 8U <= sz) {
        const uint8_t *cid = raw + off;
        uint32_t csz       = rd_u32(raw + off + 4U);
        off += 8U;
        if (csz > sz - off) break;

        if (memcmp(cid, "fmt ", 4U) == 0 && csz >= 16U) {
            fmt_tag   = rd_u16(raw + off + 0U);
            channels  = rd_u16(raw + off + 2U);
            sr        = rd_u32(raw + off + 4U);
            block_aln = rd_u16(raw + off + 12U);
            bits      = rd_u16(raw + off + 14U);
            if (fmt_tag == 0xFFFEU && csz >= 40U) {
                fmt_tag = rd_u16(raw + off + 24U);
            }
            have_fmt = true;
        } else if (memcmp(cid, "data", 4U) == 0) {
            data_ptr  = raw + off;
            data_sz   = csz;
            have_data = true;
        }

        off += (size_t)csz + (csz & 1U);
    }

    if (!have_fmt || !have_data || channels == 0U || sr == 0U || block_aln == 0U) {
        free(raw);
        return false;
    }

    bool ok_fmt = (fmt_tag == 1U && (bits == 16U || bits == 24U || bits == 32U)) ||
                  (fmt_tag == 3U && bits == 32U);
    if (!ok_fmt) {
        fprintf(stderr, "ERROR: unsupported WAV format tag=%u bits=%u\n", fmt_tag, bits);
        free(raw);
        return false;
    }

    uint32_t n_frames = data_sz / (uint32_t)block_aln;
    float *pcm = (float *)malloc((size_t)(n_frames > 0U ? n_frames : 1U) * sizeof(float));
    if (!pcm) {
        free(raw);
        return false;
    }

    const uint32_t bps    = bits >> 3;
    const float    inv_ch = 1.0f / (float)channels;

    for (uint32_t i = 0U; i < n_frames; ++i) {
        const uint8_t *fp = data_ptr + (size_t)i * (size_t)block_aln;
        float acc = 0.0f;
        for (uint16_t ch = 0U; ch < channels; ++ch) {
            const uint8_t *sp = fp + (size_t)ch * (size_t)bps;
            float s = 0.0f;
            if (fmt_tag == 3U) {
                memcpy(&s, sp, 4U);
            } else if (bits == 16U) {
                int16_t v = (int16_t)rd_u16(sp);
                s = (float)v * (1.0f / 32768.0f);
            } else if (bits == 24U) {
                /* Unsigned shift + sign extension (100% UBSan-clean on negative samples) */
                uint32_t u = ((uint32_t)sp[0]) | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16);
                if (u & 0x00800000U) u |= 0xFF000000U;
                int32_t v = (int32_t)u;
                s = (float)v * (1.0f / 8388608.0f);
            } else {
                int32_t v = (int32_t)rd_u32(sp);
                s = (float)((double)v / 2147483648.0);
            }
            acc += s;
        }
        pcm[i] = acc * inv_ch;
    }

    free(raw);
    out->samples       = pcm;
    out->n_samples     = n_frames;
    out->sample_rate   = sr;
    out->orig_channels = channels;
    out->orig_bits     = bits;
    return true;
}

static bool wav_resample_sinc(wav_audio_t *wav, uint32_t target_sr) {
    if (wav->sample_rate == target_sr || wav->n_samples == 0U) return true;

    uint32_t new_n = lfm_resample_sinc_out_len(wav->n_samples, wav->sample_rate, target_sr);
    if (new_n == 0U) return false;

    float *dst = (float *)malloc((size_t)new_n * sizeof(float));
    if (!dst) return false;

    uint32_t actual_n = 0U;
    lfm_status_t st = lfm_resample_sinc_f32(wav->samples, wav->n_samples, wav->sample_rate,
                                            dst, new_n, target_sr, &actual_n);
    if (st != LFM_AUDIO_OK) {
        free(dst);
        return false;
    }

    free(wav->samples);
    wav->samples     = dst;
    wav->n_samples   = actual_n;
    wav->sample_rate = target_sr;
    return true;
}

static bool wav_write_mono(const char *path, const float *samples, uint32_t n_samples,
                           uint32_t sample_rate, bool as_float32) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;

    uint16_t fmt_tag   = as_float32 ? 3U : 1U;
    uint16_t bits      = as_float32 ? 32U : 16U;
    uint16_t block_aln = bits >> 3;
    uint32_t byte_rate = sample_rate * (uint32_t)block_aln;
    uint32_t data_sz   = n_samples * (uint32_t)block_aln;
    uint32_t riff_sz   = 36U + data_sz;

    uint8_t hdr[44];
    memcpy(hdr + 0U,  "RIFF", 4U);
    wr_u32(hdr + 4U,  riff_sz);
    memcpy(hdr + 8U,  "WAVE", 4U);
    memcpy(hdr + 12U, "fmt ", 4U);
    wr_u32(hdr + 16U, 16U);
    wr_u16(hdr + 20U, fmt_tag);
    wr_u16(hdr + 22U, 1U);
    wr_u32(hdr + 24U, sample_rate);
    wr_u32(hdr + 28U, byte_rate);
    wr_u16(hdr + 32U, block_aln);
    wr_u16(hdr + 34U, bits);
    memcpy(hdr + 36U, "data", 4U);
    wr_u32(hdr + 40U, data_sz);

    if (fwrite(hdr, 1U, sizeof(hdr), f) != sizeof(hdr)) {
        fclose(f);
        return false;
    }

    bool ok = true;
    if (as_float32) {
        ok = (fwrite(samples, sizeof(float), (size_t)n_samples, f) == (size_t)n_samples);
    } else {
        int16_t chunk[512];
        uint32_t off = 0U;
        while (off < n_samples) {
            uint32_t n = n_samples - off;
            if (n > 512U) n = 512U;
            for (uint32_t i = 0U; i < n; ++i) {
                float v = samples[off + i];
                if (isnan(v)) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                else if (v < -1.0f) v = -1.0f;
                long q = lrintf(v * 32767.0f);
                if (q > 32767L) q = 32767L;
                else if (q < -32767L) q = -32767L;
                chunk[i] = (int16_t)q;
            }
            if (fwrite(chunk, sizeof(int16_t), (size_t)n, f) != (size_t)n) {
                ok = false;
                break;
            }
            off += n;
        }
    }

    fclose(f);
    return ok;
}

/* --------------------------------------------------------------------------
 * Hardware ISA & Clamped N-1 Governor Diagnostics
 * -------------------------------------------------------------------------- */

static void print_runtime_banner(uint32_t threads_req) {
    lfm_cpu_caps_t     caps = {0};
    lfm_cpu_governor_t gov  = {0};
    (void)lfm_rt_detect_caps(&caps);
    (void)lfm_cpu_gov_discover(&gov);
    uint32_t eff = lfm_cpu_gov_clamp_threads(&gov, threads_req);
    printf("[SYS] ISA: AVX2=%d FMA=%d F16C=%d VNNI=%d | NEON=%d FP16=%d DotProd=%d I8MM=%d | "
           "PhysCores=%u ComputeCap=%u Active=%u ReservedOS=%u\n",
           caps.has_avx2, caps.has_fma, caps.has_f16c, caps.has_avx_vnni,
           caps.has_neon, caps.has_fp16, caps.has_dotprod, caps.has_i8mm,
           gov.n_phys_cores, gov.max_compute_cores, eff,
           gov.has_reserved_os_core ? gov.reserved_os_core : 0U);
}

/* --------------------------------------------------------------------------
 * Subcommand 1: inspect — Open GGUF + mmproj, Dump Tensors & Probe Aliases
 * -------------------------------------------------------------------------- */

static void probe_group(const lfm_mmproj_index_t *idx, const char *label,
                        const char *const *names, uint32_t n) {
    const lfm_tensor_view_t *v = lfm_mmproj_find_any(idx, names, n);
    if (v) {
        printf("  [OK  ] %-24s dtype=%2d shape=[%u,%u,%u,%u] (%zu B)\n",
               label, (int)v->dtype, v->ne[0], v->ne[1], v->ne[2], v->ne[3], v->nbytes);
    } else {
        printf("  [MISS] %-24s (checked %s%s)\n", label, names[0], n > 1U ? ", ..." : "");
    }
}

static int cmd_inspect(const char *bb_path, const char *mm_path, uint32_t limit) {
    if (!mm_path) {
        fprintf(stderr, "ERROR: inspect requires --mmproj <file.gguf>\n");
        return 1;
    }

    lfm_dual_gguf_t dual = {0};
    const char *eff_bb = bb_path ? bb_path : mm_path;
    lfm_status_t st = lfm_dual_gguf_open(&dual, eff_bb, mm_path);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_dual_gguf_open failed (status=%d)\n", (int)st);
        return 1;
    }

    printf("[GGUF] mmproj  : %s (v%u, %llu tensors, %.2f MiB)\n",
           mm_path, dual.mmproj.version,
           (unsigned long long)dual.mmproj.tensor_count,
           (double)dual.mmproj.map_size / (1024.0 * 1024.0));
    if (bb_path) {
        printf("[GGUF] backbone: %s (v%u, %llu tensors, %.2f MiB)\n",
               bb_path, dual.backbone.version,
               (unsigned long long)dual.backbone.tensor_count,
               (double)dual.backbone.map_size / (1024.0 * 1024.0));
    }

    lfm_arena_t arena;
    if (!cli_arena_mmap(&arena, 8U * 1024U * 1024U)) {
        lfm_dual_gguf_close(&dual);
        return 1;
    }

    lfm_mmproj_index_t idx;
    st = lfm_mmproj_index_open(&idx, &arena, &dual.mmproj);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_mmproj_index_open failed (status=%d)\n", (int)st);
        cli_arena_unmap(&arena);
        lfm_dual_gguf_close(&dual);
        return 1;
    }

    printf("[IDX ] Indexed %u tensors (kvs=%u, alignment=%u B, hash_cap=%u)\n",
           idx.n_tensors, idx.n_kvs, idx.alignment, idx.hash_cap);

    lfm_mmproj_model_meta_t meta;
    if (lfm_mmproj_extract_model_meta(&idx, &meta) == LFM_AUDIO_OK) {
        printf("[META] enc=(dim=%u L=%u H=%u) depth=(dim=%u L=%u eos=%u) codec=(W=%u)\n",
               meta.enc_dim, meta.enc_layers, meta.enc_n_heads,
               meta.depth_dim, meta.depth_layers, meta.depth_eos_code_id,
               meta.codec_swa_window);
    }

    printf("\n--- Subsystem Alias Probe ---\n");
    const char *p_stem[]  = { "a.conv_stem.0.weight", "a.conv1d.0.weight", "a.conv_start.weight" };
    const char *p_enc0[]  = { "a.blk.0.conv_pw1.weight", "a.blk.0.shortconv.in_proj.weight", "a.blk.0.attn_q.weight" };
    const char *p_proj[]  = { "mm.a.0.weight", "mm.a.mlp.0.weight", "a.mm.0.weight" };
    const char *p_dep[]   = { "a.gen.code.proj_in.weight", "depth.input_proj.weight", "audio_depth.input_proj.weight" };
    const char *p_dlh[]   = { "a.gen.code.out_embd.weight", "depth.lm_heads.weight", "depth.lm_heads.0.weight" };
    const char *p_cod[]   = { "a.gen.wav.quant.first.codebook.weight", "codec.fsq_embd.weight", "codec.cb_embd.weight" };
    const char *p_chead[] = { "a.gen.wav.tfm.out_proj.weight", "codec.spec_head.weight", "codec.head.weight" };

    probe_group(&idx, "P2 Stem Conv0",     p_stem,  3U);
    probe_group(&idx, "P2 Encoder Blk0",   p_enc0,  3U);
    probe_group(&idx, "P2 MLP Projector",  p_proj,  3U);
    probe_group(&idx, "P3 Depth InProj",   p_dep,   3U);
    probe_group(&idx, "P3 Depth LMHead",   p_dlh,   3U);
    probe_group(&idx, "P4 Codec FSQEmbd",  p_cod,   3U);
    probe_group(&idx, "P4 Codec SpecHead", p_chead, 3U);

    printf("\n--- Indexed Tensors (limit=%u, 0=all) ---\n", limit);
    lfm_mmproj_dump_tensors(&idx, limit == 0U ? idx.n_tensors : limit);

    cli_arena_unmap(&arena);
    lfm_dual_gguf_close(&dual);
    return 0;
}

/* --------------------------------------------------------------------------
 * Subcommand 2: encode — WAV -> 400-pt Log-Mel -> 17L Causal Encoder + Flush
 * -------------------------------------------------------------------------- */

static int cmd_encode(const char *wav_path, const char *bb_path, const char *mm_path,
                      const char *rpack_path, const char *ref_mel_path, const char *ref_embd_path,
                      const char *out_mel_path, const char *out_embd_path, uint32_t threads_req) {
    if (!wav_path) {
        fprintf(stderr, "ERROR: encode requires --wav <input.wav>\n");
        return 1;
    }

    wav_audio_t wav;
    if (!wav_read_mono_f32(wav_path, &wav)) {
        fprintf(stderr, "ERROR: failed to read WAV file: %s\n", wav_path);
        return 1;
    }
    printf("[WAV ] Loaded %s: %u samples (%.3f s) @ %u Hz (%u ch, %u-bit)\n",
           wav_path, wav.n_samples, (double)wav.n_samples / (double)wav.sample_rate,
           wav.sample_rate, wav.orig_channels, wav.orig_bits);

    if (wav.sample_rate != LFM3_SAMPLE_RATE_IN) {
        fprintf(stderr, "[INFO] Resampling %u Hz -> 16000 Hz (Blackman-Harris windowed sinc)\n",
                wav.sample_rate);
        if (!wav_resample_sinc(&wav, LFM3_SAMPLE_RATE_IN)) {
            free(wav.samples);
            return 1;
        }
    }

    lfm_arena_t arena;
    if (!cli_arena_mmap(&arena, 64U * 1024U * 1024U)) {
        free(wav.samples);
        return 1;
    }

    lfm_mel_ctx_t mel;
    if (lfm_mel_init(&mel, &arena, 16000.0f, 0.0f, 8000.0f,
                     LFM3_MEL_LOG10_FLOOR, LFM3_MEL_NORM_OFFSET,
                     LFM3_MEL_NORM_DIVISOR) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_mel_init failed\n");
        cli_arena_unmap(&arena);
        free(wav.samples);
        return 1;
    }

    uint32_t max_mel = wav.n_samples / LFM3_MEL_HOP_LEN + 8U;
    float *mel_frames = (float *)malloc((size_t)max_mel * LFM3_MEL_BINS * sizeof(float));
    if (!mel_frames) {
        cli_arena_unmap(&arena);
        free(wav.samples);
        return 1;
    }

    uint32_t n_push = 0U, n_flush = 0U;
    uint64_t t0 = cli_now_ns();
    lfm_status_t st = lfm_mel_push_pcm(&mel, wav.samples, wav.n_samples, mel_frames, max_mel, &n_push);
    if (st == LFM_AUDIO_OK) {
        st = lfm_mel_flush(&mel, mel_frames + (size_t)n_push * LFM3_MEL_BINS,
                           max_mel - n_push, &n_flush);
    }
    uint64_t t1 = cli_now_ns();
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: Phase 1 mel failed (status=%d)\n", (int)st);
        free(mel_frames);
        cli_arena_unmap(&arena);
        free(wav.samples);
        return 1;
    }

    uint32_t n_mel = n_push + n_flush;
    double dur_s   = (double)wav.n_samples / 16000.0;
    double mel_ms  = (double)(t1 - t0) * 1e-6;
    printf("[P1  ] Log-Mel: %u frames [x128] in %.3f ms (%.1fx RT)\n",
           n_mel, mel_ms, (dur_s * 1000.0) / (mel_ms > 1e-6 ? mel_ms : 1e-6));

    if (out_mel_path) {
        if (write_whole_file(out_mel_path, mel_frames, (size_t)n_mel * LFM3_MEL_BINS * sizeof(float))) {
            printf("[OUT ] Wrote log-mel -> %s\n", out_mel_path);
        }
    }

    if (ref_mel_path) {
        size_t rsz = 0U;
        uint8_t *rb = read_whole_file(ref_mel_path, &rsz);
        if (rb && rsz == (size_t)n_mel * LFM3_MEL_BINS * sizeof(float)) {
            float diff = cli_max_abs_diff(mel_frames, (const float *)rb, (size_t)n_mel * LFM3_MEL_BINS);
            printf("[CHK ] Log-Mel vs %s: max_abs_diff = %.3e (%s)\n",
                   ref_mel_path, (double)diff, diff < 1e-4f ? "PASS" : "FAIL");
        } else {
            fprintf(stderr, "[WARN] ref-mel size mismatch or missing: %s (got %zu B, expect %zu B)\n",
                    ref_mel_path, rsz, (size_t)n_mel * LFM3_MEL_BINS * sizeof(float));
        }
        free(rb);
    }

    int exit_rc = 0;
    if (mm_path) {
        lfm_dual_gguf_t dual = {0};
        st = lfm_dual_gguf_open(&dual, bb_path ? bb_path : mm_path, mm_path);
        if (st != LFM_AUDIO_OK) {
            fprintf(stderr, "ERROR: failed to open GGUF/mmproj (status=%d)\n", (int)st);
            exit_rc = 1;
            goto cleanup_encode;
        }

        lfm_rpack_t rp = { .fd = -1 };
        const lfm_rpack_t *rp_ptr = cli_open_optional_rpack(&rp, &arena, rpack_path, mm_path, &dual.mmproj);

        lfm_threadpool_t tp;
        lfm_tp_cfg_t tp_cfg = {
            .n_threads = threads_req, .spin_us = 80U,
            .pin_cores = true, .reserve_core0 = true
        };
        if (lfm_tp_init(&tp, &arena, &tp_cfg) != LFM_AUDIO_OK) {
            fprintf(stderr, "ERROR: lfm_tp_init failed\n");
            lfm_rpack_close(&rp);
            lfm_dual_gguf_close(&dual);
            exit_rc = 1;
            goto cleanup_encode;
        }

        uint32_t max_toks = n_mel / 8U + 16U;
        lfm_audio_enc_cfg_t enc_cfg = {
            .mel_bins = LFM3_MEL_BINS, .conv_channels = 256U, .enc_dim = LFM3_ENC_DIM,
            .enc_layers = LFM3_ENC_LAYERS, .enc_max_seq = max_toks < 512U ? 512U : max_toks,
            .proj_out_dim = LFM3_BACKBONE_DIM, .rms_eps = 1e-5f, .rope_theta = 1000000.0f
        };

        lfm_audio_enc_ctx_t enc;
        st = lfm_audio_enc_init_lfm3(&enc, &arena, &dual, rp_ptr, &enc_cfg);
        if (st != LFM_AUDIO_OK) {
            fprintf(stderr, "ERROR: lfm_audio_enc_init_lfm3 failed (status=%d). Run 'inspect' to verify tensor names.\n",
                    (int)st);
            lfm_tp_destroy(&tp);
            lfm_rpack_close(&rp);
            lfm_dual_gguf_close(&dual);
            exit_rc = 1;
            goto cleanup_encode;
        }
        (void)lfm_audio_enc_set_threadpool(&enc, &tp);

        uint32_t out_dim = (enc.cfg.proj_hidden_dim > 0U) ? enc.cfg.proj_out_dim : enc.cfg.enc_dim;
        float *embd = (float *)malloc((size_t)max_toks * (size_t)out_dim * sizeof(float));
        if (!embd) {
            (void)lfm_audio_enc_set_threadpool(&enc, NULL);
            lfm_tp_destroy(&tp);
            lfm_rpack_close(&rp);
            lfm_dual_gguf_close(&dual);
            exit_rc = 1;
            goto cleanup_encode;
        }

        uint32_t n_toks = 0U, n_fl = 0U;
        uint64_t e0 = cli_now_ns();
        st = lfm_audio_enc_push_mel(&enc, mel_frames, n_mel, embd, max_toks, &n_toks);
        if (st == LFM_AUDIO_OK && n_toks < max_toks) {
            lfm_status_t fl_st = lfm_audio_enc_flush(&enc, embd + (size_t)n_toks * (size_t)out_dim,
                                                     max_toks - n_toks, &n_fl);
            if (fl_st == LFM_AUDIO_OK) n_toks += n_fl;
        }
        uint64_t e1 = cli_now_ns();

        if (st == LFM_AUDIO_OK) {
            double enc_ms = (double)(e1 - e0) * 1e-6;
            printf("[P2  ] Audio Encoder: %u tokens (flush=%u) [x%u] in %.2f ms (%.2fx RT, %.2f ms/tok)\n",
                   n_toks, n_fl, out_dim, enc_ms,
                   (dur_s * 1000.0) / (enc_ms > 1e-6 ? enc_ms : 1e-6),
                   n_toks > 0U ? (enc_ms / (double)n_toks) : 0.0);

            if (out_embd_path) {
                if (write_whole_file(out_embd_path, embd, (size_t)n_toks * (size_t)out_dim * sizeof(float))) {
                    printf("[OUT ] Wrote embeddings -> %s\n", out_embd_path);
                }
            }
            if (ref_embd_path) {
                size_t rsz = 0U;
                uint8_t *rb = read_whole_file(ref_embd_path, &rsz);
                if (rb && rsz == (size_t)n_toks * (size_t)out_dim * sizeof(float)) {
                    double cs = cli_cosine_sim(embd, (const float *)rb, (size_t)n_toks * (size_t)out_dim);
                    float  md = cli_max_abs_diff(embd, (const float *)rb, (size_t)n_toks * (size_t)out_dim);
                    printf("[CHK ] Encoder vs %s: cosine=%.6f max_diff=%.3e (%s)\n",
                           ref_embd_path, cs, (double)md, cs > 0.9999 ? "PASS" : "FAIL");
                } else {
                    fprintf(stderr, "[WARN] ref-embd size mismatch or missing: %s\n", ref_embd_path);
                }
                free(rb);
            }
        } else {
            fprintf(stderr, "ERROR: lfm_audio_enc_push_mel failed (status=%d)\n", (int)st);
            exit_rc = 1;
        }

        free(embd);
        (void)lfm_audio_enc_set_threadpool(&enc, NULL);
        lfm_tp_destroy(&tp);
        lfm_rpack_close(&rp);
        lfm_dual_gguf_close(&dual);
    }

cleanup_encode:
    free(mel_frames);
    cli_arena_unmap(&arena);
    free(wav.samples);
    return exit_rc;
}

/* --------------------------------------------------------------------------
 * Subcommand 3: decode — FSQ Codes [T, 12] -> Batched LiquidCodec -> 24 kHz WAV
 * -------------------------------------------------------------------------- */

static int cmd_decode(const char *codes_path, const char *bb_path, const char *mm_path,
                      const char *rpack_path, const char *out_wav_path, const char *ref_pcm_path,
                      uint32_t batch_frames, uint32_t threads_req, bool float_wav) {
    if (!codes_path || !mm_path || !out_wav_path) {
        fprintf(stderr, "ERROR: decode requires --codes <f.bin> --mmproj <m.gguf> --out-wav <o.wav>\n");
        return 1;
    }

    size_t csz = 0U;
    uint8_t *craw = read_whole_file(codes_path, &csz);
    if (!craw || csz == 0U || (csz % (LFM3_FSQ_CODEBOOKS * sizeof(uint16_t))) != 0U) {
        fprintf(stderr, "ERROR: invalid FSQ codes file (must be uint16[T, 12]): %s\n", codes_path);
        free(craw);
        return 1;
    }
    uint32_t n_frames = (uint32_t)(csz / (LFM3_FSQ_CODEBOOKS * sizeof(uint16_t)));
    const uint16_t *codes = (const uint16_t *)craw;

    lfm_dual_gguf_t dual = {0};
    lfm_status_t st = lfm_dual_gguf_open(&dual, bb_path ? bb_path : mm_path, mm_path);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_dual_gguf_open failed (status=%d)\n", (int)st);
        free(craw);
        return 1;
    }

    lfm_arena_t arena;
    if (!cli_arena_mmap(&arena, 32U * 1024U * 1024U)) {
        lfm_dual_gguf_close(&dual);
        free(craw);
        return 1;
    }

    lfm_rpack_t rp = { .fd = -1 };
    const lfm_rpack_t *rp_ptr = cli_open_optional_rpack(&rp, &arena, rpack_path, mm_path, &dual.mmproj);

    lfm_threadpool_t tp;
    lfm_tp_cfg_t tp_cfg = {
        .n_threads = threads_req, .spin_us = 80U,
        .pin_cores = true, .reserve_core0 = true
    };
    if (lfm_tp_init(&tp, &arena, &tp_cfg) != LFM_AUDIO_OK) {
        lfm_rpack_close(&rp);
        cli_arena_unmap(&arena);
        lfm_dual_gguf_close(&dual);
        free(craw);
        return 1;
    }

    if (batch_frames == 0U) batch_frames = 2U;
    lfm_vocoder_cfg_t vcfg = {
        .n_layers = 0U, .d_model = 0U, .ffn_dim = 0U,
        .swa_window = LFM3_SWA_CODEC_WIN, .n_codebooks = LFM3_FSQ_CODEBOOKS,
        .vocab_per_cb = 0U, .upsample_factor = LFM3_CODEC_UPSAMPLE,
        .max_batch_m = batch_frames * LFM3_CODEC_UPSAMPLE,
        .rms_eps = 1e-5f, .rope_theta = 1000000.0f
    };

    lfm_vocoder_ctx_t voc;
    st = lfm_vocoder_init(&voc, &arena, &dual, rp_ptr, &vcfg);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_vocoder_init failed (status=%d). Run 'inspect' to verify codec tensor names.\n",
                (int)st);
        lfm_tp_destroy(&tp);
        lfm_rpack_close(&rp);
        cli_arena_unmap(&arena);
        lfm_dual_gguf_close(&dual);
        free(craw);
        return 1;
    }
    (void)lfm_vocoder_set_threadpool(&voc, &tp);

    uint32_t total_samples = n_frames * LFM3_CODEC_SAMPLES_PER_FRAME;
    float *pcm_24k = (float *)malloc((size_t)total_samples * sizeof(float));
    if (!pcm_24k) {
        (void)lfm_vocoder_set_threadpool(&voc, NULL);
        lfm_tp_destroy(&tp);
        lfm_rpack_close(&rp);
        cli_arena_unmap(&arena);
        lfm_dual_gguf_close(&dual);
        free(craw);
        return 1;
    }

    uint64_t t0 = cli_now_ns();
    st = lfm_vocoder_decode_frames(&voc, codes, n_frames, pcm_24k);
    uint64_t t1 = cli_now_ns();

    int rc = 0;
    if (st == LFM_AUDIO_OK) {
        double audio_ms  = (double)total_samples / 24.0;
        double decode_ms = (double)(t1 - t0) * 1e-6;
        printf("[P4  ] LiquidCodec (M=%u): %u frames -> %u samples (%.2f s @ 24kHz) in %.2f ms (%.2fx RT)\n",
               batch_frames * LFM3_CODEC_UPSAMPLE, n_frames, total_samples,
               audio_ms * 1e-3, decode_ms, audio_ms / (decode_ms > 1e-6 ? decode_ms : 1e-6));

        if (!wav_write_mono(out_wav_path, pcm_24k, total_samples, LFM3_SAMPLE_RATE_OUT, float_wav)) {
            fprintf(stderr, "ERROR: failed to write WAV: %s\n", out_wav_path);
            rc = 1;
        } else {
            printf("[OUT ] Wrote 24 kHz WAV (%s) -> %s\n",
                   float_wav ? "IEEE_FLOAT" : "PCM_16", out_wav_path);
        }

        if (ref_pcm_path) {
            size_t rsz = 0U;
            uint8_t *rb = read_whole_file(ref_pcm_path, &rsz);
            if (rb && rsz >= sizeof(float)) {
                uint32_t ref_n = (uint32_t)(rsz / sizeof(float));
                uint32_t cmp_n = (ref_n < total_samples) ? ref_n : total_samples;
                double snr = cli_snr_db((const float *)rb, pcm_24k, cmp_n);
                printf("[CHK ] Vocoder vs %s (%u samples): SNR = %.2f dB (%s)\n",
                       ref_pcm_path, cmp_n, snr, snr > 60.0 ? "PASS" : "FAIL");
            } else {
                fprintf(stderr, "[WARN] ref-pcm missing: %s\n", ref_pcm_path);
            }
            free(rb);
        }
    } else {
        fprintf(stderr, "ERROR: lfm_vocoder_decode_frames failed (status=%d)\n", (int)st);
        rc = 1;
    }

    free(pcm_24k);
    (void)lfm_vocoder_set_threadpool(&voc, NULL);
    lfm_tp_destroy(&tp);
    lfm_rpack_close(&rp);
    cli_arena_unmap(&arena);
    lfm_dual_gguf_close(&dual);
    free(craw);
    return rc;
}

/* --------------------------------------------------------------------------
 * Subcommand 4: live — Full-Duplex ALSA mmap / AAudio + Live VAD HUD
 * -------------------------------------------------------------------------- */

/* --------------------------------------------------------------------------
 * Voice Turn Coordinator Helpers (Shared Across s2s-wav and live)
 * -------------------------------------------------------------------------- */

typedef struct {
    float   *data;
    uint32_t len;
    uint32_t cap;
} cli_pcm_buf_t;

static bool cli_pcm_buf_append(cli_pcm_buf_t *b, const float *src, uint32_t n) {
    if (!b || (n > 0U && !src)) return false;
    if (n == 0U) return true;
    if (b->len + n > b->cap) {
        uint32_t new_cap = b->cap ? b->cap : 32768U;
        while (new_cap < b->len + n) {
            if (new_cap > (UINT32_MAX / 2U)) return false;
            new_cap *= 2U;
        }
        float *p = (float *)realloc(b->data, (size_t)new_cap * sizeof(float));
        if (!p) return false;
        b->data = p;
        b->cap  = new_cap;
    }
    memcpy(b->data + b->len, src, (size_t)n * sizeof(float));
    b->len += n;
    return true;
}

static void cli_pcm_buf_free(cli_pcm_buf_t *b) {
    if (!b) return;
    free(b->data);
    b->data = NULL;
    b->len  = 0U;
    b->cap  = 0U;
}

static bool cli_parse_voice_mode(const char *s, lfm_audio_mode_t *out_mode) {
    if (!s || !out_mode) return false;
    if (strcmp(s, "s2s") == 0) { *out_mode = LFM_MODE_S2S; return true; }
    if (strcmp(s, "asr") == 0) { *out_mode = LFM_MODE_ASR; return true; }
    if (strcmp(s, "tts") == 0) { *out_mode = LFM_MODE_TTS; return true; }
    return false;
}

typedef struct {
    lfm_audio_mode_t mode;
    const char      *system_prompt;
    const char      *text_prompt;
    uint32_t         max_steps;
    float            text_temp;
    uint32_t         text_top_k;
    float            text_top_p;
    float            repeat_penalty;
    float            audio_temp;
    uint64_t         rng_seed;
} cli_voice_cfg_t;

typedef struct {
    const lfm_root_bb_t   *bb;
    lfm_root_bb_specials_t sp;
    uint32_t               text_tokens;
    uint32_t               audio_frames;
    uint32_t               last_text_tok;
    bool                   saw_im_end;
    bool                   saw_audio_eos;
    bool                   printed_header;
} cli_voice_obs_t;

static void cli_voice_on_text(void *user_ctx, uint32_t token_id) {
    cli_voice_obs_t *o = (cli_voice_obs_t *)user_ctx;
    o->text_tokens++;
    o->last_text_tok = token_id;
    if (token_id == o->sp.im_end) {
        o->saw_im_end = true;
    }
    char piece[128];
    size_t n = lfm_root_bb_detokenize(o->bb, token_id, piece, sizeof(piece));
    if (n > 0U) {
        if (!o->printed_header) {
            fputs("[ASST] ", stdout);
            o->printed_header = true;
        }
        fwrite(piece, 1U, n, stdout);
        fflush(stdout);
    }
}

static void cli_voice_on_audio(void *user_ctx,
                               const uint16_t codes[LFM3_FSQ_CODEBOOKS],
                               bool is_eos) {
    (void)codes;
    cli_voice_obs_t *o = (cli_voice_obs_t *)user_ctx;
    if (is_eos) o->saw_audio_eos = true;
    else        o->audio_frames++;
}

typedef struct {
    lfm_root_bb_t         *rbb;
    lfm_backbone_adapter_t bb_ad;
    lfm_root_bb_specials_t sp;
    lfm_arena_t            s2s_arena;
    lfm_s2s_engine_t       eng;
    cli_voice_obs_t        obs;
    cli_voice_cfg_t        cfg;
    uint32_t               turn_count;
    bool                   needs_turn_close;
    bool                   active;
} cli_voice_ctx_t;

static void cli_voice_close(cli_voice_ctx_t *vc) {
    if (!vc) return;
    cli_arena_unmap(&vc->s2s_arena);
    if (vc->rbb) {
        lfm_root_bb_close(vc->rbb);
        vc->rbb = NULL;
    }
    vc->active = false;
}

static bool cli_voice_init(cli_voice_ctx_t       *vc,
                           const char            *bb_path,
                           lfm_rt_pipeline_t     *rt_pipe,
                           const lfm_dual_gguf_t *dual,
                           const lfm_rpack_t     *rp_ptr,
                           uint32_t               n_threads,
                           const cli_voice_cfg_t *vcfg) {
    memset(vc, 0, sizeof(*vc));
    vc->cfg = *vcfg;
    if (vc->cfg.max_steps == 0U) vc->cfg.max_steps = 192U;

    lfm_status_t st = lfm_root_bb_open(&vc->rbb, bb_path, 2048U, n_threads);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_root_bb_open failed (status=%d) for %s\n", (int)st, bb_path);
        return false;
    }
    if (!lfm_root_bb_has_vocab(vc->rbb)) {
        fprintf(stderr, "ERROR: backbone GGUF lacks BPE vocabulary: %s\n", bb_path);
        cli_voice_close(vc);
        return false;
    }
    (void)lfm_root_bb_get_specials(vc->rbb, &vc->sp);
    (void)lfm_root_bb_fill_adapter(vc->rbb, &vc->bb_ad);

    if (!rt_pipe->depth.weights || !rt_pipe->depth.scratch) {
        lfm_depth_cfg_t dcfg = {
            .n_layers = LFM3_DEPTH_LAYERS, .end_audio_code = LFM3_AUDIO_EOS_CODE,
            .reveal_schedule = {4U, 4U, 4U}
        };
        st = lfm_depth_init(&rt_pipe->depth, &rt_pipe->arena_depth, dual, rp_ptr, &dcfg);
        if (st != LFM_AUDIO_OK) {
            fprintf(stderr, "ERROR: lfm_depth_init failed (status=%d)\n", (int)st);
            cli_voice_close(vc);
            return false;
        }
    }

    if (!cli_arena_mmap(&vc->s2s_arena, 8U * 1024U * 1024U)) {
        cli_voice_close(vc);
        return false;
    }

    vc->obs.bb = vc->rbb;
    vc->obs.sp = vc->sp;

    lfm_s2s_cfg_t scfg = {
        .tok_text_end         = vc->sp.text_end,
        .tok_im_end           = vc->sp.im_end,
        .code_audio_end       = LFM3_AUDIO_EOS_CODE,
        .text_temperature     = vc->cfg.text_temp,
        .text_top_k           = vc->cfg.text_top_k,
        .text_top_p           = vc->cfg.text_top_p,
        .repeat_penalty       = vc->cfg.repeat_penalty,
        .audio_temperature    = vc->cfg.audio_temp,
        .rng_seed             = vc->cfg.rng_seed,
        .max_prefill_batch    = 8U,
        .backpressure_wait_us = 500U,
        .on_text_token        = cli_voice_on_text,
        .on_audio_frame       = cli_voice_on_audio,
        .cb_user_ctx          = &vc->obs
    };
    st = lfm_s2s_engine_init(&vc->eng, &vc->s2s_arena, rt_pipe, &rt_pipe->depth, &vc->bb_ad, &scfg);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_s2s_engine_init failed (status=%d)\n", (int)st);
        cli_voice_close(vc);
        return false;
    }

    vc->active = true;
    return true;
}

static bool cli_voice_start_user_turn(cli_voice_ctx_t *vc) {
    uint32_t cur_pos = 0U;
    lfm_root_bb_get_info(vc->rbb, NULL, NULL, NULL, &cur_pos, NULL, NULL);
    uint32_t max_seq = lfm_root_bb_max_seq(vc->rbb);
    if (max_seq > 0U && cur_pos + 384U >= max_seq) {
        (void)vc->bb_ad.vtbl->reset(vc->bb_ad.ctx);
        vc->turn_count       = 0U;
        vc->needs_turn_close = false;
    }

    const char *sys = vc->cfg.system_prompt;
    if (!sys) {
        if (vc->cfg.mode == LFM_MODE_S2S)      sys = "Respond with interleaved text and audio.";
        else if (vc->cfg.mode == LFM_MODE_TTS) sys = "Perform TTS in American English using a female voice.";
        else                                   sys = "";
    }

    char prompt[2048];
    int n = 0;
    if (vc->turn_count == 0U) {
        if (sys[0] != '\0') {
            n = snprintf(prompt, sizeof(prompt),
                         "<|startoftext|><|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n", sys);
        } else {
            n = snprintf(prompt, sizeof(prompt), "<|startoftext|><|im_start|>user\n");
        }
    } else if (vc->needs_turn_close) {
        n = snprintf(prompt, sizeof(prompt), "<|im_end|>\n<|im_start|>user\n");
    } else {
        n = snprintf(prompt, sizeof(prompt), "<|im_start|>user\n");
    }
    if (n <= 0 || (size_t)n >= sizeof(prompt)) return false;

    uint32_t ids[512];
    uint32_t n_ids = 0U;
    if (lfm_root_bb_tokenize(vc->rbb, prompt, ids, 512U, &n_ids) != LFM_AUDIO_OK) return false;

    lfm_status_t st = lfm_s2s_turn_begin(&vc->eng, vc->cfg.mode, ids, n_ids);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_s2s_turn_begin failed (status=%d)\n", (int)st);
        return false;
    }
    vc->needs_turn_close = false;
    return true;
}

static bool cli_voice_drain_pcm_ring(lfm_rt_pipeline_t *rt_pipe, cli_pcm_buf_t *out) {
    if (!out) return true;
    float tmp[LFM3_CODEC_SAMPLES_PER_FRAME];
    for (;;) {
        uint32_t got = lfm_rt_on_speaker_play(rt_pipe, tmp, LFM3_CODEC_SAMPLES_PER_FRAME);
        if (got == 0U) break;
        if (!cli_pcm_buf_append(out, tmp, got)) return false;
    }
    return true;
}

static bool cli_voice_run_assistant_turn(cli_voice_ctx_t     *vc,
                                         lfm_rt_pipeline_t   *rt_pipe,
                                         cli_pcm_buf_t       *opt_pcm_out,
                                         const volatile sig_atomic_t *opt_stop) {
    const char *text_in = vc->cfg.text_prompt ? vc->cfg.text_prompt : "Hello, this is a test.";
    char suffix[2048];
    int sn = 0;
    if (vc->cfg.mode == LFM_MODE_TTS) {
        sn = snprintf(suffix, sizeof(suffix), "%s<|im_end|>\n<|im_start|>assistant\n<|audio_start|>", text_in);
    } else if (vc->cfg.mode == LFM_MODE_S2S) {
        sn = snprintf(suffix, sizeof(suffix), "<|im_end|>\n<|im_start|>assistant\n<|mixed_start|>");
    } else {
        sn = snprintf(suffix, sizeof(suffix), "<|im_end|>\n<|im_start|>assistant\n");
    }
    if (sn <= 0 || (size_t)sn >= sizeof(suffix)) return false;

    uint32_t sids[512];
    uint32_t nsids = 0U;
    if (lfm_root_bb_tokenize(vc->rbb, suffix, sids, 512U, &nsids) != LFM_AUDIO_OK) return false;
    if (lfm_s2s_prefill_tokens(&vc->eng, sids, nsids) != LFM_AUDIO_OK) return false;

    vc->obs.text_tokens    = 0U;
    vc->obs.audio_frames   = 0U;
    vc->obs.last_text_tok  = 0U;
    vc->obs.saw_im_end     = false;
    vc->obs.saw_audio_eos  = false;
    vc->obs.printed_header = false;
    if (opt_pcm_out) opt_pcm_out->len = 0U;

    const uint32_t max_steps = vc->cfg.max_steps;
    for (uint32_t step = 0U; step < max_steps; ++step) {
        if (opt_stop && *opt_stop) break;
        if (lfm_fsm_next_action(&vc->eng.fsm) == LFM_FSM_DONE) break;

        for (;;) {
            if (opt_pcm_out && !cli_voice_drain_pcm_ring(rt_pipe, opt_pcm_out)) return false;
            lfm_s2s_step_result_t sres;
            lfm_status_t st = lfm_s2s_step(&vc->eng, &sres);
            if (st == LFM_AUDIO_ERR_FULL) {
                if (opt_stop && *opt_stop) break;
                struct timespec ts = { .tv_sec = 0, .tv_nsec = 500000L };
                (void)nanosleep(&ts, NULL);
                continue;
            }
            if (st != LFM_AUDIO_OK) {
                fprintf(stderr, "\n[WARN] lfm_s2s_step ended early (status=%d)\n", (int)st);
                step = max_steps;
                break;
            }
            break;
        }
        if (opt_pcm_out && !cli_voice_drain_pcm_ring(rt_pipe, opt_pcm_out)) return false;
    }

    if (vc->obs.printed_header) {
        fputc('\n', stdout);
        fflush(stdout);
    }

    if (opt_pcm_out) {
        const uint32_t want_samples = vc->obs.audio_frames * LFM3_CODEC_SAMPLES_PER_FRAME;
        for (uint32_t ms = 0U; ms < 1500U; ++ms) {
            if (!cli_voice_drain_pcm_ring(rt_pipe, opt_pcm_out)) return false;
            if (opt_pcm_out->len >= want_samples &&
                lfm_spsc_available(&rt_pipe->ring_codes) == 0U &&
                lfm_spsc_available(&rt_pipe->ring_pcm_out) == 0U) {
                break;
            }
            if (opt_stop && *opt_stop) break;
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            (void)nanosleep(&ts, NULL);
        }
    }

    vc->turn_count++;
    vc->needs_turn_close = !vc->obs.saw_im_end;
    return true;
}

typedef struct {
    const char *mode_str;
    const char *cap_dev;
    const char *play_dev;
    const char *bb_path;
    const char *mm_path;
    const char *rpack_path;
    const char *codes_path;
    const char *out_wav_path;
    const char *system_prompt;
    const char *text_prompt;
    const char *play_mode;
    uint32_t    period_in;
    uint32_t    period_out;
    uint32_t    duration_sec;
    uint32_t    threads_req;
    uint32_t    max_steps;
    float       text_temp;
    uint32_t    text_top_k;
    float       text_top_p;
    float       repeat_penalty;
    float       audio_temp;
    bool        float_wav;
    bool        tone_out;
    bool        exclusive;
    bool        no_prewarm;
    bool        once;
    float       vad_thresh;
    uint32_t    vad_hangover_ms;
    bool        no_vad_flush;
} live_opts_t;

#if LFM_HAS_AUDIO_IO

static const char *vad_state_tag(lfm_vad_state_t st) {
    switch (st) {
    case LFM_VAD_SPEECH_START: return "STR";
    case LFM_VAD_SPEECH:       return "SPK";
    case LFM_VAD_SPEECH_END:   return "END";
    default:                   return "SIL";
    }
}

static volatile sig_atomic_t g_live_stop = 0;

static void live_sig_handler(int sig) {
    (void)sig;
    g_live_stop = 1;
}

static void live_sleep_us(uint32_t us) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(us / 1000000U);
    ts.tv_nsec = (long)((us % 1000000U) * 1000U);
    (void)nanosleep(&ts, NULL);
}

static void cli_live_wait_playback_drain(lfm_rt_pipeline_t           *rt_pipe,
                                         uint32_t                     audio_frames,
                                         const volatile sig_atomic_t *opt_stop) {
    uint32_t max_ms = audio_frames * 80U + 1500U;
    uint32_t iters  = (max_ms + 1U) / 2U;
    for (uint32_t i = 0U; i < iters && (!opt_stop || !*opt_stop); ++i) {
        if (lfm_spsc_available(&rt_pipe->ring_codes) == 0U &&
            lfm_spsc_available(&rt_pipe->ring_pcm_out) == 0U) {
            break;
        }
        live_sleep_us(2000U);
    }
}

static void cli_live_play_buffered(lfm_audio_io_t              *io,
                                   lfm_rt_pipeline_t           *rt_pipe,
                                   const cli_pcm_buf_t         *pcm,
                                   const char                  *out_wav_path,
                                   bool                         float_wav,
                                   uint32_t                     audio_frames,
                                   const volatile sig_atomic_t *opt_stop) {
    if (pcm && pcm->len > 0U && out_wav_path) {
        (void)wav_write_mono(out_wav_path, pcm->data, pcm->len,
                             LFM3_SAMPLE_RATE_OUT, float_wav);
    }
    if (!pcm || pcm->len == 0U) {
        lfm_audio_io_set_playback_paused(io, false);
        return;
    }

    printf("[PLAY] Speaking %u frames (%.2f s @ 24kHz)...\n",
           audio_frames, (double)pcm->len / (double)LFM3_SAMPLE_RATE_OUT);
    fflush(stdout);

    /* Pre-buffer up to 16384 samples (~0.68 s) while playback gate is paused so speech starts glitch-free */
    uint32_t pre_cap = 16384U;
    if (pre_cap > pcm->len) pre_cap = pcm->len;
    uint32_t pos = lfm_spsc_push(&rt_pipe->ring_pcm_out, pcm->data, pre_cap);
    lfm_audio_io_set_playback_paused(io, false);

    while (pos < pcm->len && (!opt_stop || !*opt_stop)) {
        pos += lfm_spsc_push(&rt_pipe->ring_pcm_out, pcm->data + pos, pcm->len - pos);
        if (pos < pcm->len) live_sleep_us(5000U);
    }
    cli_live_wait_playback_drain(rt_pipe, audio_frames, opt_stop);
}

static int cmd_live(const live_opts_t *opt) {
    bool is_loopback = (opt->mode_str && strcmp(opt->mode_str, "loopback") == 0);
    lfm_audio_mode_t voice_mode = LFM_MODE_S2S;
    if (opt->mode_str && !is_loopback && !cli_parse_voice_mode(opt->mode_str, &voice_mode)) {
        fprintf(stderr, "ERROR: --mode must be 's2s', 'asr', 'tts', or 'loopback' (got '%s')\n",
                opt->mode_str);
        return 1;
    }

    const bool has_backbone = (!is_loopback && opt->bb_path != NULL);
    if (has_backbone && !opt->mm_path) {
        fprintf(stderr, "ERROR: --backbone in 'live' mode also requires --mmproj <mm.gguf>\n");
        return 1;
    }
    const bool stream_play = (opt->play_mode && strcmp(opt->play_mode, "stream") == 0);
    if (opt->play_mode && !stream_play && strcmp(opt->play_mode, "buffered") != 0) {
        fprintf(stderr, "ERROR: --play-mode must be 'buffered' or 'stream' (got '%s')\n", opt->play_mode);
        return 1;
    }

    g_live_stop = 0;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = live_sig_handler;
    (void)sigaction(SIGINT,  &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);

    uint8_t        *codes_raw   = NULL;
    const uint16_t *loop_codes  = NULL;
    uint32_t        loop_frames = 0U;
    if (opt->codes_path) {
        size_t csz = 0U;
        codes_raw = read_whole_file(opt->codes_path, &csz);
        if (!codes_raw || csz == 0U || (csz % (LFM3_FSQ_CODEBOOKS * sizeof(uint16_t))) != 0U) {
            fprintf(stderr, "ERROR: invalid FSQ codes file: %s\n", opt->codes_path);
            free(codes_raw);
            return 1;
        }
        loop_codes  = (const uint16_t *)codes_raw;
        loop_frames = (uint32_t)(csz / (LFM3_FSQ_CODEBOOKS * sizeof(uint16_t)));
    }

    lfm_dual_gguf_t dual = {0};
    bool has_gguf = false;
    if (opt->mm_path && !is_loopback) {
        lfm_status_t st = lfm_dual_gguf_open(&dual, opt->mm_path, opt->mm_path);
        if (st != LFM_AUDIO_OK) {
            fprintf(stderr, "ERROR: lfm_dual_gguf_open failed (status=%d)\n", (int)st);
            free(codes_raw);
            return 1;
        }
        has_gguf = true;
    }

    lfm_cpu_governor_t gov = {0};
    (void)lfm_cpu_gov_discover(&gov);
    lfm_rt_pipeline_t rt_pipe;
    lfm_rt_sched_cfg_t sched = {
        .n_backbone_threads = lfm_cpu_gov_clamp_threads(&gov, opt->threads_req),
        .spin_us            = 80U,
        .pin_prime_cores    = true
    };
    lfm_status_t st = lfm_rt_pipeline_init(&rt_pipe, has_gguf ? &dual : NULL, &sched);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_rt_pipeline_init failed (status=%d)\n", (int)st);
        if (has_gguf) lfm_dual_gguf_close(&dual);
        free(codes_raw);
        return 1;
    }

    lfm_threadpool_t   tp;
    lfm_rpack_t        rp     = { .fd = -1 };
    const lfm_rpack_t *rp_ptr = NULL;
    bool               tp_ready   = false;
    bool               enc_loaded = false;
    bool               voc_loaded = false;
    cli_voice_ctx_t    voice      = {0};
    cli_pcm_buf_t      reply_pcm  = {0};

    if (has_gguf) {
        rp_ptr = cli_open_optional_rpack(&rp, &rt_pipe.arena_bb, opt->rpack_path, opt->mm_path, &dual.mmproj);

        /* Conflict-free shared pool (pin_cores = false avoids livelock with RT workers) */
        lfm_tp_cfg_t tp_cfg = {
            .n_threads = opt->threads_req, .spin_us = 80U,
            .pin_cores = false, .reserve_core0 = true
        };
        if (lfm_tp_init(&tp, &rt_pipe.arena_bb, &tp_cfg) == LFM_AUDIO_OK) {
            tp_ready = true;
        }

        lfm_audio_enc_cfg_t enc_cfg = {
            .mel_bins = LFM3_MEL_BINS, .conv_channels = 256U, .enc_dim = LFM3_ENC_DIM,
            .enc_layers = LFM3_ENC_LAYERS, .enc_max_seq = 512U,
            .proj_out_dim = LFM3_BACKBONE_DIM, .rms_eps = 1e-5f, .rope_theta = 1000000.0f
        };
        if (lfm_audio_enc_init_lfm3(&rt_pipe.enc, &rt_pipe.arena_enc, &dual, rp_ptr, &enc_cfg) == LFM_AUDIO_OK) {
            enc_loaded = true;
        } else {
            fprintf(stderr, "[WARN] Encoder tensors not matched in mmproj; running live DSP + VAD only.\n");
        }

        lfm_vocoder_cfg_t vcfg = {
            .n_layers = 0U, .d_model = 0U, .ffn_dim = 0U,
            .swa_window = LFM3_SWA_CODEC_WIN, .n_codebooks = LFM3_FSQ_CODEBOOKS,
            .vocab_per_cb = 0U, .upsample_factor = LFM3_CODEC_UPSAMPLE,
            .max_batch_m = 6U, .rms_eps = 1e-5f, .rope_theta = 1000000.0f
        };
        if (lfm_vocoder_init(&rt_pipe.vocoder, &rt_pipe.arena_voc, &dual, rp_ptr, &vcfg) == LFM_AUDIO_OK) {
            voc_loaded = true;
        } else if (loop_frames > 0U || (has_backbone && voice_mode != LFM_MODE_ASR)) {
            fprintf(stderr, "[WARN] Vocoder tensors not matched in mmproj; spoken output unavailable.\n");
        }

        if (has_backbone) {
            cli_voice_cfg_t vopt = {
                .mode           = voice_mode,
                .system_prompt  = opt->system_prompt,
                .text_prompt    = opt->text_prompt,
                .max_steps      = opt->max_steps,
                .text_temp      = opt->text_temp,
                .text_top_k     = opt->text_top_k,
                .text_top_p     = opt->text_top_p,
                .repeat_penalty = opt->repeat_penalty,
                .audio_temp     = opt->audio_temp,
                .rng_seed       = 0x9E3779B97F4A7C15ULL
            };
            if (!cli_voice_init(&voice, opt->bb_path, &rt_pipe, &dual, rp_ptr,
                                sched.n_backbone_threads, &vopt)) {
                if (tp_ready) lfm_tp_destroy(&tp);
                lfm_rpack_close(&rp);
                lfm_rt_pipeline_destroy(&rt_pipe);
                lfm_dual_gguf_close(&dual);
                free(codes_raw);
                return 1;
            }
        }

        if (tp_ready) {
            (void)lfm_rt_bind_threadpool(&rt_pipe, &tp);
        }

        if (!opt->no_prewarm) {
            size_t   gguf_warmed = 0U, rp_warmed = 0U;
            uint64_t pw0 = cli_now_ns();
            (void)lfm_dual_gguf_prewarm(&dual, false, true, true, &gguf_warmed);
            if (rp_ptr) (void)lfm_rpack_prewarm(rp_ptr, true, &rp_warmed);
            uint64_t pw1 = cli_now_ns();
            printf("[WARM] MADV_WILLNEED pre-warmed %.2f MiB (gguf=%.2f + rpack=%.2f) in %.1f ms\n",
                   (double)(gguf_warmed + rp_warmed) / (1024.0 * 1024.0),
                   (double)gguf_warmed / (1024.0 * 1024.0),
                   (double)rp_warmed / (1024.0 * 1024.0),
                   (double)(pw1 - pw0) * 1e-6);
        }
    }

    lfm_vad_cfg_t vad_cfg;
    lfm_vad_default_cfg(&vad_cfg);
    if (opt->vad_thresh > 0.0f) vad_cfg.rms_threshold = opt->vad_thresh;
    if (opt->vad_hangover_ms > 0U) {
        uint32_t hf = opt->vad_hangover_ms / 10U;
        vad_cfg.hangover_frames = (hf > 0U) ? hf : 1U;
    }
    (void)lfm_rt_set_vad_cfg(&rt_pipe, &vad_cfg, !opt->no_vad_flush);

    lfm_vad_ctx_t lb_vad;
    (void)lfm_vad_init(&lb_vad, &vad_cfg);
    uint64_t         lb_vad_starts = 0ULL, lb_vad_ends = 0ULL;
    lfm_vad_result_t lb_vres = { .noise_floor_rms = lb_vad.noise_rms };

    if (!is_loopback) {
        st = lfm_rt_pipeline_start(&rt_pipe, has_backbone ? voice_mode : LFM_MODE_S2S);
        if (st != LFM_AUDIO_OK) {
            fprintf(stderr, "ERROR: lfm_rt_pipeline_start failed (status=%d)\n", (int)st);
            cli_voice_close(&voice);
            if (tp_ready) { (void)lfm_rt_bind_threadpool(&rt_pipe, NULL); lfm_tp_destroy(&tp); }
            lfm_rpack_close(&rp);
            lfm_rt_pipeline_destroy(&rt_pipe);
            if (has_gguf) lfm_dual_gguf_close(&dual);
            free(codes_raw);
            return 1;
        }
    }

    lfm_audio_io_cfg_t io_cfg = {
        .capture_device    = opt->cap_dev  ? opt->cap_dev  : "default",
        .playback_device   = opt->play_dev ? opt->play_dev : "default",
        .period_frames_in  = opt->period_in  > 0U ? opt->period_in  : 160U,
        .period_frames_out = opt->period_out > 0U ? opt->period_out : 240U,
        .enable_capture    = (voice_mode != LFM_MODE_TTS) || is_loopback || !has_backbone,
        .enable_playback   = (voice_mode != LFM_MODE_ASR) || is_loopback || !has_backbone,
        .exclusive_mode    = opt->exclusive
    };

    lfm_audio_io_t io;
    st = lfm_audio_io_open(&io, &rt_pipe, &io_cfg);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_audio_io_open failed (status=%d, cap='%s', play='%s')\n",
                (int)st, io_cfg.capture_device, io_cfg.playback_device);
        lfm_rt_pipeline_stop(&rt_pipe);
        cli_voice_close(&voice);
        if (tp_ready) { (void)lfm_rt_bind_threadpool(&rt_pipe, NULL); lfm_tp_destroy(&tp); }
        lfm_rpack_close(&rp);
        lfm_rt_pipeline_destroy(&rt_pipe);
        if (has_gguf) lfm_dual_gguf_close(&dual);
        free(codes_raw);
        return 1;
    }

    st = lfm_audio_io_start(&io);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_audio_io_start failed (status=%d)\n", (int)st);
        lfm_audio_io_close(&io);
        lfm_rt_pipeline_stop(&rt_pipe);
        cli_voice_close(&voice);
        if (tp_ready) { (void)lfm_rt_bind_threadpool(&rt_pipe, NULL); lfm_tp_destroy(&tp); }
        lfm_rpack_close(&rp);
        lfm_rt_pipeline_destroy(&rt_pipe);
        if (has_gguf) lfm_dual_gguf_close(&dual);
        free(codes_raw);
        return 1;
    }

    printf("[LIVE] Mode=%s | Cap='%s' (16kHz, %u fr) | Play='%s' (24kHz, %u fr) | Enc=%s | Voc=%s | BB=%s\n",
           is_loopback ? "LOOPBACK" : (opt->mode_str ? opt->mode_str : "s2s"),
           io_cfg.capture_device, io_cfg.period_frames_in,
           io_cfg.playback_device, io_cfg.period_frames_out,
           enc_loaded ? "MMPROJ" : (is_loopback ? "BYPASS" : "DSP-ONLY"),
           voc_loaded ? "MMPROJ" : (opt->tone_out ? "440Hz-TONE" : "SILENCE"),
           has_backbone ? (stream_play ? "24L-STREAM" : "24L-BUFFERED") : "NONE");
    printf("[LIVE] %s\n",
           has_backbone ? "Speak into mic (pause triggers reply); Ctrl+C to exit."
                        : (opt->duration_sec > 0U ? "Running until Ctrl+C or --duration..."
                                                 : "Press Ctrl+C to stop..."));

    const uint64_t t_start      = cli_now_ns();
    const uint64_t end_ns       = (opt->duration_sec > 0U)
                                      ? (t_start + (uint64_t)opt->duration_sec * 1000000000ULL)
                                      : UINT64_MAX;
    const double   hw_period_ms = ((double)io_cfg.period_frames_in / 16.0)
                                + ((double)io_cfg.period_frames_out / 24.0);

    uint64_t last_hud_ns   = t_start;
    uint64_t last_embd_ns  = 0ULL;
    uint64_t embd_tok_rx   = 0ULL;
    uint64_t voc_frames_tx = 0ULL;
    double   embd_dt_sum   = 0.0;
    double   embd_dt_max   = 0.0;
    uint64_t embd_dt_cnt   = 0ULL;
    double   max_lat_ms    = 0.0;
    uint32_t code_cursor   = 0U;
    double   tone_phase    = 0.0;
    float    prev_lb       = 0.0f;

    uint64_t seen_starts   = 0ULL;
    uint64_t seen_ends     = 0ULL;
    uint64_t seen_flushes  = 0ULL;
    bool     in_speech     = false;

    static LFM_ALIGN64 float embd_buf[LFM3_BACKBONE_DIM];
    LFM_ALIGN64 float lb_in[160];
    LFM_ALIGN64 float lb_out[240];

    while (!g_live_stop) {
        uint64_t t_now = cli_now_ns();
        if (t_now >= end_ns) break;

        if (is_loopback) {
            uint32_t got = lfm_spsc_pop(&rt_pipe.ring_pcm_in, lb_in, 160U);
            if (got > 0U) {
                if (lfm_vad_push_pcm(&lb_vad, lb_in, got, &lb_vres) == LFM_AUDIO_OK) {
                    if (lb_vres.speech_started) lb_vad_starts++;
                    if (lb_vres.speech_ended)   lb_vad_ends++;
                }
                uint32_t out_n = (got * 3U) / 2U;
                if (out_n > 240U) out_n = 240U;
                for (uint32_t i = 0U; i < out_n; ++i) {
                    double   pos  = (double)i * (2.0 / 3.0);
                    uint32_t idx0 = (uint32_t)pos;
                    float    frac = (float)(pos - (double)idx0);
                    float    s0   = (idx0 == 0U && pos == 0.0) ? prev_lb
                                  : (idx0 < got ? lb_in[idx0] : lb_in[got - 1U]);
                    float    s1   = (idx0 + 1U < got) ? lb_in[idx0 + 1U] : lb_in[got - 1U];
                    lb_out[i]     = s0 * (1.0f - frac) + s1 * frac;
                }
                prev_lb = lb_in[got - 1U];
                (void)lfm_spsc_push(&rt_pipe.ring_pcm_out, lb_out, out_n);
            } else {
                live_sleep_us(500U);
            }
        } else if (has_backbone) {
            if (voice_mode == LFM_MODE_TTS) {
                lfm_audio_io_set_capture_muted(&io, true);
                if (!stream_play) lfm_audio_io_set_playback_paused(&io, true);
                bool ok_turn = cli_voice_start_user_turn(&voice) &&
                               cli_voice_run_assistant_turn(&voice, &rt_pipe,
                                                            stream_play ? NULL : &reply_pcm,
                                                            &g_live_stop);
                voc_frames_tx += voice.obs.audio_frames;
                if (ok_turn) {
                    if (!stream_play) {
                        cli_live_play_buffered(&io, &rt_pipe, &reply_pcm, opt->out_wav_path,
                                               opt->float_wav, voice.obs.audio_frames, &g_live_stop);
                    } else {
                        cli_live_wait_playback_drain(&rt_pipe, voice.obs.audio_frames, &g_live_stop);
                    }
                } else if (!stream_play) {
                    lfm_audio_io_set_playback_paused(&io, false);
                }
                break;
            }

            lfm_rt_telemetry_t vtel = {0};
            (void)lfm_rt_get_telemetry(&rt_pipe, &vtel);

            if (!in_speech) {
                /* Retain at most 2 onset tokens (~160 ms) before speech trigger */
                while (lfm_spsc_available(&rt_pipe.ring_embd) > 2U) {
                    (void)lfm_rt_pop_audio_embd(&rt_pipe, embd_buf, 1U);
                }
                if (vtel.vad_speech_starts > seen_starts) {
                    seen_starts = vtel.vad_speech_starts;
                    if (cli_voice_start_user_turn(&voice)) {
                        in_speech = true;
                        printf("\n[MIC ] Speech detected — listening...\n");
                        fflush(stdout);
                    }
                } else {
                    live_sleep_us(2000U);
                }
            }

            if (in_speech) {
                uint32_t ing_now = 0U;
                if (lfm_spsc_available(&rt_pipe.ring_embd) > 0U &&
                    lfm_s2s_ingest_audio(&voice.eng, 16U, &ing_now) == LFM_AUDIO_OK) {
                    embd_tok_rx += ing_now;
                }

                bool speech_done = opt->no_vad_flush
                                       ? (vtel.vad_speech_ends > seen_ends)
                                       : (vtel.vad_enc_flushes > seen_flushes);
                if (speech_done) {
                    seen_ends    = vtel.vad_speech_ends;
                    seen_flushes = vtel.vad_enc_flushes;
                    lfm_audio_io_set_capture_muted(&io, true);

                    for (uint32_t ms = 0U; ms < 40U; ++ms) {
                        uint32_t tail_ing = 0U;
                        if (lfm_spsc_available(&rt_pipe.ring_embd) > 0U &&
                            lfm_s2s_ingest_audio(&voice.eng, 16U, &tail_ing) == LFM_AUDIO_OK) {
                            embd_tok_rx += tail_ing;
                        }
                        if (lfm_spsc_available(&rt_pipe.ring_pcm_in) == 0U &&
                            lfm_spsc_available(&rt_pipe.ring_embd) == 0U) break;
                        live_sleep_us(2000U);
                    }

                    if (voice.eng.stats.audio_tokens_ingested > 0ULL) {
                        const bool use_buf = (!stream_play && voice_mode != LFM_MODE_ASR);
                        printf("[TURN] Thinking on %llu audio tokens...\n",
                               (unsigned long long)voice.eng.stats.audio_tokens_ingested);
                        fflush(stdout);

                        if (use_buf) lfm_audio_io_set_playback_paused(&io, true);
                        bool ok_turn = cli_voice_run_assistant_turn(
                            &voice, &rt_pipe, use_buf ? &reply_pcm : NULL, &g_live_stop);
                        voc_frames_tx += voice.obs.audio_frames;
                        if (ok_turn) {
                            if (voice_mode != LFM_MODE_ASR) {
                                if (use_buf) {
                                    cli_live_play_buffered(&io, &rt_pipe, &reply_pcm,
                                                           opt->out_wav_path, opt->float_wav,
                                                           voice.obs.audio_frames, &g_live_stop);
                                } else {
                                    cli_live_wait_playback_drain(&rt_pipe, voice.obs.audio_frames,
                                                                 &g_live_stop);
                                }
                                live_sleep_us(180000U); /* Speaker echo decay tail before unmute */
                            }
                        } else if (use_buf) {
                            lfm_audio_io_set_playback_paused(&io, false);
                        }
                    } else {
                        printf("[MIC ] Ignored short transient (0 audio tokens).\n");
                    }

                    /* Drain any residual buffered capture while still muted & re-arm clean state */
                    float junk_pcm[160];
                    while (lfm_spsc_pop(&rt_pipe.ring_pcm_in, junk_pcm, 160U) > 0U) {}
                    live_sleep_us(20000U);
                    while (lfm_rt_pop_audio_embd(&rt_pipe, embd_buf, 1U) == 1U) {}
                    (void)lfm_rt_get_telemetry(&rt_pipe, &vtel);
                    seen_starts  = vtel.vad_speech_starts;
                    seen_ends    = vtel.vad_speech_ends;
                    seen_flushes = vtel.vad_enc_flushes;
                    in_speech    = false;
                    lfm_audio_io_set_capture_muted(&io, false);

                    if (opt->once) break;
                    printf("[MIC ] Ready for next turn...\n");
                    fflush(stdout);
                } else {
                    live_sleep_us(5000U);
                }
            }
        } else {
            bool did_work = false;
            while (lfm_rt_pop_audio_embd(&rt_pipe, embd_buf, 1U) == 1U) {
                uint64_t rx_ns = cli_now_ns();
                if (last_embd_ns > 0ULL) {
                    double dt_ms = (double)(rx_ns - last_embd_ns) * 1e-6;
                    embd_dt_sum += dt_ms;
                    if (dt_ms > embd_dt_max) embd_dt_max = dt_ms;
                    embd_dt_cnt++;
                }
                last_embd_ns = rx_ns;
                embd_tok_rx++;
                did_work = true;
            }

            if (voc_loaded && loop_frames > 0U) {
                while (lfm_spsc_available(&rt_pipe.ring_pcm_out) < (LFM3_CODEC_SAMPLES_PER_FRAME * 2U) &&
                       lfm_spsc_available(&rt_pipe.ring_codes) < 4U) {
                    if (lfm_rt_push_audio_codes(&rt_pipe,
                                                loop_codes + (size_t)code_cursor * LFM3_FSQ_CODEBOOKS,
                                                1U) == 1U) {
                        code_cursor = (code_cursor + 1U) % loop_frames;
                        voc_frames_tx++;
                        did_work = true;
                    } else {
                        break;
                    }
                }
            } else if (opt->tone_out) {
                while (lfm_spsc_available(&rt_pipe.ring_pcm_out) < 960U) {
                    for (uint32_t i = 0U; i < 240U; ++i) {
                        lb_out[i] = 0.15f * sinf((float)tone_phase);
                        tone_phase += 6.28318530717958647692 * 440.0 / 24000.0;
                        if (tone_phase >= 6.28318530717958647692) tone_phase -= 6.28318530717958647692;
                    }
                    if (lfm_spsc_push(&rt_pipe.ring_pcm_out, lb_out, 240U) == 0U) break;
                    did_work = true;
                }
            }

            if (!did_work) live_sleep_us(1000U);
        }

        if (!in_speech && (t_now - last_hud_ns >= 250000000ULL)) {
            double   el_s   = (double)(t_now - t_start) * 1e-9;
            uint32_t in_q   = lfm_spsc_available(&rt_pipe.ring_pcm_in);
            uint32_t out_q  = lfm_spsc_available(&rt_pipe.ring_pcm_out);
            uint64_t mic_ov = atomic_load_explicit(&io.mic_overruns,  memory_order_relaxed);
            uint64_t spk_ud = atomic_load_explicit(&io.spk_underruns, memory_order_relaxed);
            int32_t  hw_err = atomic_load_explicit(&io.last_hw_error, memory_order_acquire);

            double est_lat = hw_period_ms + ((double)in_q / 16.0) + ((double)out_q / 24.0);
            if (est_lat > max_lat_ms) max_lat_ms = est_lat;

            lfm_rt_telemetry_t tel = {0};
            (void)lfm_rt_get_telemetry(&rt_pipe, &tel);

            lfm_vad_state_t v_st  = is_loopback ? lb_vres.state           : tel.vad_state;
            uint64_t        v_str = is_loopback ? lb_vad_starts           : tel.vad_speech_starts;
            uint64_t        v_end = is_loopback ? lb_vad_ends             : tel.vad_speech_ends;
            float           v_rms = is_loopback ? lb_vres.last_rms        : tel.vad_last_rms;
            float           v_nf  = is_loopback ? lb_vres.noise_floor_rms : tel.vad_noise_rms;

            fprintf(stdout,
                    "\r[LIVE %5.1fs] Lat=%4.1fms | VAD=%s(%llu/%llu rms=%.3f/%.3f) | "
                    "TokRx=%4llu Drop=%llu | XRUN(%llu/%llu) err=%d  ",
                    el_s, est_lat, vad_state_tag(v_st),
                    (unsigned long long)v_str, (unsigned long long)v_end,
                    (double)v_rms, (double)v_nf,
                    (unsigned long long)embd_tok_rx,
                    (unsigned long long)tel.ring_embd_drops,
                    (unsigned long long)mic_ov, (unsigned long long)spk_ud, hw_err);
            fflush(stdout);
            last_hud_ns = t_now;

            if (hw_err != 0) {
                fprintf(stderr, "\n[WARN] Audio backend signaled error=%d; stopping.\n", hw_err);
                break;
            }
        }
    }

    lfm_audio_io_stop(&io);
    const uint64_t sum_mic_frames = atomic_load_explicit(&io.mic_frames_total, memory_order_relaxed);
    const uint64_t sum_mic_ov     = atomic_load_explicit(&io.mic_overruns,     memory_order_relaxed);
    const uint64_t sum_spk_frames = atomic_load_explicit(&io.spk_frames_total, memory_order_relaxed);
    const uint64_t sum_spk_ud     = atomic_load_explicit(&io.spk_underruns,    memory_order_relaxed);
    lfm_audio_io_close(&io);
    lfm_rt_pipeline_stop(&rt_pipe);

    double total_s = (double)(cli_now_ns() - t_start) * 1e-9;
    lfm_rt_telemetry_t final_tel = {0};
    (void)lfm_rt_get_telemetry(&rt_pipe, &final_tel);

    printf("\n\n=== Live Session Summary (%.2f s) ===\n", total_s);
    printf("  Capture (16 kHz) : %llu frames | overruns  = %llu\n",
           (unsigned long long)sum_mic_frames,
           (unsigned long long)sum_mic_ov);
    printf("  Playback (24 kHz): %llu frames | underruns = %llu\n",
           (unsigned long long)sum_spk_frames,
           (unsigned long long)sum_spk_ud);
    printf("  Peak Est. IO Lat : %.2f ms (hw period floor = %.2f ms)\n", max_lat_ms, hw_period_ms);
    printf("  Ring Drops       : embd=%llu (produced=%llu, enc_resets=%llu) | pcm_in=%llu | codes=%llu\n",
           (unsigned long long)final_tel.ring_embd_drops,
           (unsigned long long)final_tel.embd_tokens_produced,
           (unsigned long long)final_tel.enc_seq_resets,
           (unsigned long long)final_tel.ring_pcm_in_drops,
           (unsigned long long)final_tel.ring_codes_drops);
    printf("  VAD Endpoints    : starts=%llu | ends=%llu | enc_flushes=%llu | noise_floor=%.4f\n",
           (unsigned long long)(is_loopback ? lb_vad_starts : final_tel.vad_speech_starts),
           (unsigned long long)(is_loopback ? lb_vad_ends   : final_tel.vad_speech_ends),
           (unsigned long long)final_tel.vad_enc_flushes,
           (double)(is_loopback ? lb_vad.noise_rms : final_tel.vad_noise_rms));
    if (has_backbone) {
        printf("  Voice Turns      : %u | AudioFramesOut=%llu | Vocoder=%s\n",
               voice.turn_count, (unsigned long long)voc_frames_tx,
               voc_loaded ? "MMPROJ" : "NONE");
    } else if (embd_dt_cnt > 0ULL) {
        printf("  Encoder Cadence  : %llu tokens | mean=%.2f ms/tok | max=%.2f ms/tok (target=80.0 ms)\n",
               (unsigned long long)embd_tok_rx, embd_dt_sum / (double)embd_dt_cnt, embd_dt_max);
    }

    cli_pcm_buf_free(&reply_pcm);
    cli_voice_close(&voice);
    if (tp_ready) { (void)lfm_rt_bind_threadpool(&rt_pipe, NULL); lfm_tp_destroy(&tp); }
    lfm_rpack_close(&rp);
    lfm_rt_pipeline_destroy(&rt_pipe);
    if (has_gguf) lfm_dual_gguf_close(&dual);
    free(codes_raw);
    return 0;
}

#else

static int cmd_live(const live_opts_t *opt) {
    (void)opt;
    fprintf(stderr, "ERROR: 'live' hardware ALSA I/O is disabled in cli-offline (-DLFM_HAS_AUDIO_IO=0).\n"
                    "       Install libasound2-dev and run 'make cli', or run 's2s-wav' for headless WAV S2S.\n");
    return 1;
}

#endif /* LFM_HAS_AUDIO_IO */

/* --------------------------------------------------------------------------
 * Subcommand 5: s2s-wav — Headless Real-Time Pipeline WAV -> Enc -> Dec -> WAV
 * -------------------------------------------------------------------------- */

static int cmd_s2s_wav(const char *wav_path, const char *codes_path,
                       const char *bb_path, const char *mm_path, const char *rpack_path,
                       const char *out_wav_path, const char *out_embd_path,
                       const char *mode_str, const char *system_prompt, const char *text_prompt,
                       uint32_t max_steps, float text_temp, uint32_t text_top_k,
                       float text_top_p, float repeat_penalty, float audio_temp,
                       uint32_t threads_req, float vad_thresh, uint32_t vad_hangover_ms,
                       bool no_vad_flush, bool float_wav) {
    lfm_audio_mode_t voice_mode = LFM_MODE_S2S;
    if (mode_str && !cli_parse_voice_mode(mode_str, &voice_mode)) {
        fprintf(stderr, "ERROR: s2s-wav --mode must be 's2s', 'asr', or 'tts' (got '%s')\n", mode_str);
        return 1;
    }
    if (!mm_path || (!wav_path && !(bb_path && voice_mode == LFM_MODE_TTS))) {
        fprintf(stderr, "ERROR: s2s-wav requires --wav <in.wav> --mmproj <m.gguf> (or --backbone + --mode tts --prompt)\n");
        return 1;
    }

    wav_audio_t wav = {0};
    if (wav_path) {
        if (!wav_read_mono_f32(wav_path, &wav)) {
            fprintf(stderr, "ERROR: failed to read WAV: %s\n", wav_path);
            return 1;
        }
        if (wav.sample_rate != LFM3_SAMPLE_RATE_IN && !wav_resample_sinc(&wav, LFM3_SAMPLE_RATE_IN)) {
            free(wav.samples);
            return 1;
        }
    }

    uint8_t        *codes_raw = NULL;
    const uint16_t *in_codes  = NULL;
    uint32_t        n_codes   = 0U;
    if (codes_path) {
        size_t csz = 0U;
        codes_raw = read_whole_file(codes_path, &csz);
        if (!codes_raw || csz == 0U || (csz % (LFM3_FSQ_CODEBOOKS * sizeof(uint16_t))) != 0U) {
            fprintf(stderr, "ERROR: invalid FSQ codes file: %s\n", codes_path);
            free(codes_raw);
            free(wav.samples);
            return 1;
        }
        in_codes = (const uint16_t *)codes_raw;
        n_codes  = (uint32_t)(csz / (LFM3_FSQ_CODEBOOKS * sizeof(uint16_t)));
    }

    lfm_dual_gguf_t dual = {0};
    lfm_status_t st = lfm_dual_gguf_open(&dual, mm_path, mm_path);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_dual_gguf_open failed (status=%d)\n", (int)st);
        free(codes_raw);
        free(wav.samples);
        return 1;
    }

    lfm_cpu_governor_t gov = {0};
    (void)lfm_cpu_gov_discover(&gov);
    lfm_rt_sched_cfg_t sched = {
        .n_backbone_threads = lfm_cpu_gov_clamp_threads(&gov, threads_req),
        .spin_us            = 50U,
        .pin_prime_cores    = true
    };
    lfm_rt_pipeline_t rt_pipe;
    if (lfm_rt_pipeline_init(&rt_pipe, &dual, &sched) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_rt_pipeline_init failed\n");
        lfm_dual_gguf_close(&dual);
        free(codes_raw);
        free(wav.samples);
        return 1;
    }

    lfm_rpack_t rp = { .fd = -1 };
    const lfm_rpack_t *rp_ptr = cli_open_optional_rpack(&rp, &rt_pipe.arena_bb, rpack_path, mm_path, &dual.mmproj);

    lfm_threadpool_t tp;
    lfm_tp_cfg_t tp_cfg = { .n_threads = threads_req, .spin_us = 60U, .pin_cores = false, .reserve_core0 = true };
    bool tp_ready = (lfm_tp_init(&tp, &rt_pipe.arena_bb, &tp_cfg) == LFM_AUDIO_OK);

    lfm_audio_enc_cfg_t enc_cfg = {
        .mel_bins = LFM3_MEL_BINS, .conv_channels = 256U, .enc_dim = LFM3_ENC_DIM,
        .enc_layers = LFM3_ENC_LAYERS, .enc_max_seq = 512U,
        .proj_out_dim = LFM3_BACKBONE_DIM, .rms_eps = 1e-5f, .rope_theta = 1000000.0f
    };
    bool has_enc = (lfm_audio_enc_init_lfm3(&rt_pipe.enc, &rt_pipe.arena_enc, &dual, rp_ptr, &enc_cfg) == LFM_AUDIO_OK);
    lfm_vocoder_cfg_t vcfg = { .n_layers = 0U, .vocab_per_cb = 0U, .max_batch_m = 12U };
    bool has_voc = (lfm_vocoder_init(&rt_pipe.vocoder, &rt_pipe.arena_voc, &dual, rp_ptr, &vcfg) == LFM_AUDIO_OK);

    cli_voice_ctx_t voice = {0};
    if (bb_path) {
        cli_voice_cfg_t vopt = {
            .mode           = voice_mode,
            .system_prompt  = system_prompt,
            .text_prompt    = text_prompt,
            .max_steps      = max_steps,
            .text_temp      = text_temp,
            .text_top_k     = text_top_k,
            .text_top_p     = text_top_p,
            .repeat_penalty = repeat_penalty,
            .audio_temp     = audio_temp,
            .rng_seed       = 0x9E3779B97F4A7C15ULL
        };
        if (!cli_voice_init(&voice, bb_path, &rt_pipe, &dual, rp_ptr, sched.n_backbone_threads, &vopt)) {
            if (tp_ready) lfm_tp_destroy(&tp);
            lfm_rpack_close(&rp);
            lfm_rt_pipeline_destroy(&rt_pipe);
            lfm_dual_gguf_close(&dual);
            free(codes_raw);
            free(wav.samples);
            return 1;
        }
    }

    if (tp_ready) (void)lfm_rt_bind_threadpool(&rt_pipe, &tp);

    lfm_vad_cfg_t vad_cfg;
    lfm_vad_default_cfg(&vad_cfg);
    if (vad_thresh > 0.0f) vad_cfg.rms_threshold = vad_thresh;
    if (vad_hangover_ms > 0U) vad_cfg.hangover_frames = (vad_hangover_ms / 10U > 0U) ? (vad_hangover_ms / 10U) : 1U;
    (void)lfm_rt_set_vad_cfg(&rt_pipe, &vad_cfg, !no_vad_flush);

    if (lfm_rt_pipeline_start(&rt_pipe, bb_path ? voice_mode : LFM_MODE_S2S) != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_rt_pipeline_start failed\n");
        cli_voice_close(&voice);
        if (tp_ready) { (void)lfm_rt_bind_threadpool(&rt_pipe, NULL); lfm_tp_destroy(&tp); }
        lfm_rpack_close(&rp);
        lfm_rt_pipeline_destroy(&rt_pipe);
        lfm_dual_gguf_close(&dual);
        free(codes_raw);
        free(wav.samples);
        return 1;
    }

    uint32_t max_embd = wav.n_samples / 1280U + 16U;
    float   *embd_out = (out_embd_path && max_embd > 0U)
                            ? (float *)malloc((size_t)max_embd * LFM3_BACKBONE_DIM * sizeof(float))
                            : NULL;
    cli_pcm_buf_t pcm_buf = {0};

    if (bb_path && voice_mode != LFM_MODE_TTS) {
        if (!cli_voice_start_user_turn(&voice)) {
            cli_pcm_buf_free(&pcm_buf);
            free(embd_out);
            lfm_rt_pipeline_stop(&rt_pipe);
            cli_voice_close(&voice);
            if (tp_ready) { (void)lfm_rt_bind_threadpool(&rt_pipe, NULL); lfm_tp_destroy(&tp); }
            lfm_rpack_close(&rp);
            lfm_rt_pipeline_destroy(&rt_pipe);
            lfm_dual_gguf_close(&dual);
            free(codes_raw);
            free(wav.samples);
            return 1;
        }
    }

    uint32_t n_embd_rx = 0U;
    if (wav.n_samples > 0U) {
        uint32_t wav_pos = 0U;
        while (wav_pos < wav.n_samples) {
            uint32_t chunk = wav.n_samples - wav_pos;
            if (chunk > 160U) chunk = 160U;
            uint32_t pushed = lfm_rt_on_mic_capture(&rt_pipe, wav.samples + wav_pos, chunk);
            wav_pos += pushed;

            if (bb_path && voice_mode != LFM_MODE_TTS) {
                uint32_t ing = 0U;
                if (lfm_spsc_available(&rt_pipe.ring_embd) > 0U &&
                    lfm_s2s_ingest_audio(&voice.eng, 16U, &ing) == LFM_AUDIO_OK) {
                    n_embd_rx += ing;
                }
            } else if (embd_out) {
                while (n_embd_rx < max_embd &&
                       lfm_rt_pop_audio_embd(&rt_pipe, embd_out + (size_t)n_embd_rx * LFM3_BACKBONE_DIM, 1U) == 1U) {
                    n_embd_rx++;
                }
            }

            if (pushed == 0U) {
                struct timespec ts = { .tv_sec = 0, .tv_nsec = 500000L };
                (void)nanosleep(&ts, NULL);
            }
        }

        /* Pad trailing silence so closely cropped WAVs cleanly trigger VAD hangover flush */
        if (bb_path && !no_vad_flush && voice_mode != LFM_MODE_TTS) {
            lfm_rt_telemetry_t pre_tel = {0};
            (void)lfm_rt_get_telemetry(&rt_pipe, &pre_tel);
            if (pre_tel.vad_enc_flushes == 0ULL) {
                float zero160[160] = {0};
                uint32_t pad_fr = vad_cfg.hangover_frames + 4U;
                for (uint32_t pf = 0U; pf < pad_fr; ++pf) {
                    while (lfm_rt_on_mic_capture(&rt_pipe, zero160, 160U) < 160U) {
                        struct timespec ts = { .tv_sec = 0, .tv_nsec = 500000L };
                        (void)nanosleep(&ts, NULL);
                    }
                }
            }
        }

        /* Drain remaining Worker 1 output */
        for (uint32_t ms = 0U; ms < 500U; ++ms) {
            if (bb_path && voice_mode != LFM_MODE_TTS) {
                uint32_t ing = 0U;
                if (lfm_spsc_available(&rt_pipe.ring_embd) > 0U &&
                    lfm_s2s_ingest_audio(&voice.eng, 16U, &ing) == LFM_AUDIO_OK) {
                    n_embd_rx += ing;
                }
            } else if (embd_out) {
                while (n_embd_rx < max_embd &&
                       lfm_rt_pop_audio_embd(&rt_pipe, embd_out + (size_t)n_embd_rx * LFM3_BACKBONE_DIM, 1U) == 1U) {
                    n_embd_rx++;
                }
            } else {
                float discard[LFM3_BACKBONE_DIM];
                while (lfm_rt_pop_audio_embd(&rt_pipe, discard, 1U) == 1U) n_embd_rx++;
            }
            if (lfm_spsc_available(&rt_pipe.ring_pcm_in) == 0U &&
                lfm_spsc_available(&rt_pipe.ring_embd) == 0U) {
                break;
            }
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            (void)nanosleep(&ts, NULL);
        }
    }

    int rc = 0;
    if (bb_path) {
        if (voice_mode == LFM_MODE_TTS && !cli_voice_start_user_turn(&voice)) {
            rc = 1;
        } else if (!cli_voice_run_assistant_turn(&voice, &rt_pipe, &pcm_buf, NULL)) {
            rc = 1;
        }
    } else if (has_voc && in_codes && n_codes > 0U) {
        uint32_t f_pos = 0U;
        while (f_pos < n_codes || pcm_buf.len < n_codes * LFM3_CODEC_SAMPLES_PER_FRAME) {
            if (f_pos < n_codes) {
                f_pos += lfm_rt_push_audio_codes(&rt_pipe, in_codes + (size_t)f_pos * LFM3_FSQ_CODEBOOKS, 1U);
            }
            size_t before = pcm_buf.len;
            (void)cli_voice_drain_pcm_ring(&rt_pipe, &pcm_buf);
            if (pcm_buf.len == before) {
                if (f_pos == n_codes && lfm_spsc_available(&rt_pipe.ring_codes) == 0U &&
                    lfm_spsc_available(&rt_pipe.ring_pcm_out) == 0U) {
                    struct timespec ts = { .tv_sec = 0, .tv_nsec = 5000000L };
                    (void)nanosleep(&ts, NULL);
                    (void)cli_voice_drain_pcm_ring(&rt_pipe, &pcm_buf);
                    if (pcm_buf.len >= n_codes * LFM3_CODEC_SAMPLES_PER_FRAME || pcm_buf.len == before) break;
                } else {
                    struct timespec ts = { .tv_sec = 0, .tv_nsec = 500000L };
                    (void)nanosleep(&ts, NULL);
                }
            }
        }
    }

    lfm_rt_telemetry_t tel = {0};
    (void)lfm_rt_get_telemetry(&rt_pipe, &tel);
    lfm_rt_pipeline_stop(&rt_pipe);

    printf("[S2S ] WAV=%s (%u samples @16k) | Enc=%s -> %u embd toks | VAD starts=%llu ends=%llu flushes=%llu\n",
           wav_path ? wav_path : "<TTS-TEXT>", wav.n_samples,
           has_enc ? "OK" : "NONE", n_embd_rx,
           (unsigned long long)tel.vad_speech_starts,
           (unsigned long long)tel.vad_speech_ends,
           (unsigned long long)tel.vad_enc_flushes);
    if (bb_path) {
        printf("[TURN] Backbone=OK | TextToks=%u | AudioFrames=%u | OutSamples=%u (%.2f s @ 24kHz)\n",
               voice.obs.text_tokens, voice.obs.audio_frames,
               pcm_buf.len, (double)pcm_buf.len / 24000.0);
    }

    if (out_embd_path && embd_out && n_embd_rx > 0U) {
        if (write_whole_file(out_embd_path, embd_out, (size_t)n_embd_rx * LFM3_BACKBONE_DIM * sizeof(float))) {
            printf("[OUT ] Wrote %u embeddings -> %s\n", n_embd_rx, out_embd_path);
        }
    }
    if (out_wav_path && pcm_buf.len > 0U) {
        if (wav_write_mono(out_wav_path, pcm_buf.data, pcm_buf.len, LFM3_SAMPLE_RATE_OUT, float_wav)) {
            printf("[OUT ] Wrote %u 24kHz PCM samples -> %s\n", pcm_buf.len, out_wav_path);
        }
    }

    cli_pcm_buf_free(&pcm_buf);
    free(embd_out);
    cli_voice_close(&voice);
    if (tp_ready) { (void)lfm_rt_bind_threadpool(&rt_pipe, NULL); lfm_tp_destroy(&tp); }
    lfm_rpack_close(&rp);
    lfm_rt_pipeline_destroy(&rt_pipe);
    lfm_dual_gguf_close(&dual);
    free(codes_raw);
    free(wav.samples);
    return rc;
}

/* --------------------------------------------------------------------------
 * Subcommand 6: repack — Build / Verify Zero-Copy .rpack AoSoA Sidecar Cache
 * -------------------------------------------------------------------------- */

typedef struct {
    const char *src_gguf_path;
    const char *out_path;
    bool        force_rebuild;
    bool        verify_crc;
    bool        verify_only;
} repack_opts_t;

static int cmd_repack(const repack_opts_t *opt) {
    if (!opt || !opt->src_gguf_path || opt->src_gguf_path[0] == '\0') {
        fprintf(stderr, "ERROR: repack requires --mmproj <file.gguf> (or --gguf <file.gguf>)\n");
        return 1;
    }

    char derived_path[512];
    const char *rpack_path = opt->out_path;
    if (!rpack_path || rpack_path[0] == '\0') {
        int n = snprintf(derived_path, sizeof(derived_path), "%s.rpack", opt->src_gguf_path);
        if (n <= 0 || (size_t)n >= sizeof(derived_path)) {
            fprintf(stderr, "ERROR: derived .rpack path exceeds %zu bytes; pass --out explicitly\n",
                    sizeof(derived_path));
            return 1;
        }
        rpack_path = derived_path;
    }

    lfm_dual_gguf_t dual = {0};
    lfm_status_t st = lfm_dual_gguf_open(&dual, opt->src_gguf_path, opt->src_gguf_path);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: failed to open GGUF '%s' (status=%d)\n",
                opt->src_gguf_path, (int)st);
        return 1;
    }

    lfm_arena_t idx_arena = {0};
    if (!cli_arena_mmap(&idx_arena, 16U * 1024U * 1024U)) {
        lfm_dual_gguf_close(&dual);
        return 1;
    }

    lfm_mmproj_index_t idx;
    st = lfm_mmproj_index_open(&idx, &idx_arena, &dual.mmproj);
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_mmproj_index_open failed (status=%d)\n", (int)st);
        cli_arena_unmap(&idx_arena);
        lfm_dual_gguf_close(&dual);
        return 1;
    }

    uint32_t n_q4 = 0U, n_q8 = 0U, n_skipped = 0U;
    uint64_t raw_pack_bytes = 0ULL;
    size_t   max_tensor_bytes = 0U, strtab_est = 0U;

    for (uint32_t i = 0U; i < idx.n_tensors; ++i) {
        const lfm_mmproj_entry_t *e = &idx.entries[i];
        size_t pk_nb = lfm_repack_aosoa_bytes(&e->view);
        if (pk_nb > 0U) {
            if (e->view.dtype == LFM_DTYPE_Q4_0 || e->view.dtype == LFM_DTYPE_Q4_K) n_q4++;
            else if (e->view.dtype == LFM_DTYPE_Q8_0 || e->view.dtype == LFM_DTYPE_Q6_K) n_q8++;
            raw_pack_bytes += (uint64_t)e->view.nbytes;
            if (pk_nb > max_tensor_bytes) max_tensor_bytes = pk_nb;
            strtab_est += (size_t)e->name_len + 1U;
        } else {
            n_skipped++;
        }
    }

    uint32_t n_packable = n_q4 + n_q8;
    printf("[RPACK] Source  : %s (v%u, %u tensors, %.2f MiB)\n",
           opt->src_gguf_path, dual.mmproj.version, idx.n_tensors,
           (double)dual.mmproj.map_size / (1024.0 * 1024.0));
    printf("[RPACK] Sidecar : %s\n", rpack_path);
    printf("[RPACK] Tensors : %u packable (Q4=%u, Q8/K=%u) | %u passthrough\n",
           n_packable, n_q4, n_q8, n_skipped);

    if (opt->verify_only) {
        lfm_rpack_t rp;
        uint64_t t0 = cli_now_ns();
        st = lfm_rpack_open(&rp, &idx_arena, rpack_path, &dual.mmproj, false);
        uint64_t t1 = cli_now_ns();
        if (st != LFM_AUDIO_OK) {
            fprintf(stderr, "ERROR: sidecar validation failed (status=%d)\n", (int)st);
            cli_arena_unmap(&idx_arena);
            lfm_dual_gguf_close(&dual);
            return 1;
        }

        uint64_t v0 = cli_now_ns();
        lfm_status_t vst = lfm_rpack_verify_payload(&rp);
        uint64_t v1 = cli_now_ns();

        double pay_mib = (double)rp.hdr.payload_bytes / (1024.0 * 1024.0);
        double delta_pct = (raw_pack_bytes > 0ULL)
                               ? (100.0 * ((double)rp.hdr.payload_bytes - (double)raw_pack_bytes) / (double)raw_pack_bytes)
                               : 0.0;
        printf("[RPACK] Size    : raw=%.2f MiB -> payload=%.2f MiB (%+.2f%%) | file=%.2f MiB\n",
               (double)raw_pack_bytes / (1024.0 * 1024.0), pay_mib, delta_pct,
               (double)rp.hdr.total_file_bytes / (1024.0 * 1024.0));
        printf("[RPACK] WarmOpen: %.1f us | Payload: %s in %.2f ms (CRC32=0x%08X, %u tensors)\n",
               (double)(t1 - t0) * 1e-3,
               vst == LFM_AUDIO_OK ? "VERIFIED OK" : "CRC32 MISMATCH",
               (double)(v1 - v0) * 1e-6, rp.hdr.payload_crc32, rp.hdr.n_tensors);

        lfm_rpack_close(&rp);
        cli_arena_unmap(&idx_arena);
        lfm_dual_gguf_close(&dual);
        return (vst == LFM_AUDIO_OK) ? 0 : 1;
    }

    size_t dir_overhead = (size_t)n_packable * (sizeof(lfm_rpack_disk_entry_t) + sizeof(uint32_t))
                        + strtab_est + 4096U;
    size_t scratch_cap  = lfm_align_up(dir_overhead + max_tensor_bytes + (4U * 1024U * 1024U), 4096U);
    if (scratch_cap < (16U * 1024U * 1024U)) scratch_cap = 16U * 1024U * 1024U;

    lfm_arena_t scratch_arena = {0};
    if (!cli_arena_mmap(&scratch_arena, scratch_cap)) {
        cli_arena_unmap(&idx_arena);
        lfm_dual_gguf_close(&dual);
        return 1;
    }

    if (opt->force_rebuild) {
        (void)unlink(rpack_path);
    }

    size_t      idx_mark = idx_arena.offset;
    lfm_rpack_t rp;
    bool        rebuilt  = false;

    uint64_t b0 = cli_now_ns();
    st = lfm_rpack_open_or_build(&rp, &idx_arena, &scratch_arena,
                                 rpack_path, &dual.mmproj, &idx, &rebuilt);
    uint64_t b1 = cli_now_ns();
    if (st != LFM_AUDIO_OK) {
        fprintf(stderr, "ERROR: lfm_rpack_open_or_build failed (status=%d)\n", (int)st);
        cli_arena_unmap(&scratch_arena);
        cli_arena_unmap(&idx_arena);
        lfm_dual_gguf_close(&dual);
        return 1;
    }

    double   build_ms  = (double)(b1 - b0) * 1e-6;
    uint64_t pay_bytes = rp.hdr.payload_bytes;
    uint64_t tot_bytes = rp.hdr.total_file_bytes;
    uint32_t n_packed  = rp.hdr.n_tensors;
    uint32_t pay_crc   = rp.hdr.payload_crc32;
    lfm_rpack_close(&rp);

    idx_arena.offset = idx_mark;
    uint64_t w0 = cli_now_ns();
    st = lfm_rpack_open(&rp, &idx_arena, rpack_path, &dual.mmproj, false);
    uint64_t w1 = cli_now_ns();
    if (st != LFM_AUDIO_OK) {
        cli_arena_unmap(&scratch_arena);
        cli_arena_unmap(&idx_arena);
        lfm_dual_gguf_close(&dual);
        return 1;
    }

    int    rc        = 0;
    double verify_ms = 0.0;
    if (opt->verify_crc) {
        uint64_t v0 = cli_now_ns();
        lfm_status_t vst = lfm_rpack_verify_payload(&rp);
        uint64_t v1 = cli_now_ns();
        verify_ms = (double)(v1 - v0) * 1e-6;
        if (vst != LFM_AUDIO_OK) {
            fprintf(stderr, "ERROR: payload CRC32 verification failed (status=%d)\n", (int)vst);
            rc = 1;
        }
    }

    double raw_mib   = (double)raw_pack_bytes / (1024.0 * 1024.0);
    double pay_mib   = (double)pay_bytes      / (1024.0 * 1024.0);
    double file_mib  = (double)tot_bytes      / (1024.0 * 1024.0);
    double delta_pct = (raw_pack_bytes > 0ULL)
                           ? (100.0 * ((double)pay_bytes - (double)raw_pack_bytes) / (double)raw_pack_bytes)
                           : 0.0;

    printf("[RPACK] Status  : %s (%u AoSoA tensors, CRC32=0x%08X)\n",
           rebuilt ? "REBUILT" : "CACHE HIT (up-to-date)", n_packed, pay_crc);
    printf("[RPACK] Size    : raw=%.2f MiB -> payload=%.2f MiB (%+.2f%%) | file=%.2f MiB\n",
           raw_mib, pay_mib, delta_pct, file_mib);
    printf("[RPACK] WarmOpen: %.1f us | Build=%.2f ms%s\n",
           (double)(w1 - w0) * 1e-3, build_ms,
           opt->verify_crc ? (rc == 0 ? " | Verify=PASS" : " | Verify=FAIL") : "");
    if (opt->verify_crc) {
        printf("[RPACK] Verify  : %.2f ms full CRC32\n", verify_ms);
    }

    lfm_rpack_close(&rp);
    cli_arena_unmap(&scratch_arena);
    cli_arena_unmap(&idx_arena);
    lfm_dual_gguf_close(&dual);
    return rc;
}

/* --------------------------------------------------------------------------
 * CLI Argument Dispatch
 * -------------------------------------------------------------------------- */

static void print_usage(const char *prog) {
    printf("LFM3-Audio-2B Pure C11 CLI Tool\n"
           "Usage:\n"
           "  %s inspect --mmproj <mm.gguf> [--backbone <bb.gguf>] [--limit N]\n"
           "  %s encode  --wav <in.wav> [--mmproj <mm.gguf>] [--backbone <bb.gguf>]\n"
           "             [--rpack <sidecar.rpack>] [--ref-mel <f.bin>] [--ref-embd <f.bin>]\n"
           "             [--out-mel <f.bin>] [--out-embd <f.bin>] [--threads N]\n"
           "  %s decode  --codes <fsq.bin> --mmproj <mm.gguf> --out-wav <out_24k.wav>\n"
           "             [--backbone <bb.gguf>] [--rpack <sidecar.rpack>] [--ref-pcm <f.bin>]\n"
           "             [--batch-frames K] [--float-wav] [--threads N]\n"
           "  %s s2s-wav [--wav <in.wav>] --mmproj <mm.gguf> [--backbone <bb.gguf>] [--codes <fsq.bin>]\n"
           "             [--mode s2s|asr|tts] [--system <str>] [--prompt <str>] [--out-wav <out_24k.wav>]\n"
           "             [--out-embd <f.bin>] [--rpack <f.rpack>] [--max-steps N] [--temp F]\n"
           "             [--top-k N] [--top-p F] [--repeat-penalty F] [--vad-thresh F] [--vad-hangover MS]\n"
           "             [--no-vad-flush] [--float-wav] [--threads N]\n"
           "  %s live    [--mode s2s|asr|tts|loopback] [--cap-dev DEV] [--play-dev DEV]\n"
           "             [--mmproj <mm.gguf>] [--backbone <bb.gguf>] [--rpack <sidecar.rpack>]\n"
           "             [--play-mode buffered|stream] [--system <str>] [--prompt <str>] [--once]\n"
           "             [--out-wav <last_reply.wav>] [--codes <fsq.bin>] [--period-in 160] [--period-out 240]\n"
           "             [--duration SEC] [--max-steps N] [--temp F] [--top-k N] [--top-p F]\n"
           "             [--repeat-penalty F] [--audio-temp F] [--vad-thresh F] [--vad-hangover MS]\n"
           "             [--no-vad-flush] [--no-prewarm] [--tone] [--exclusive] [--threads N]\n"
           "  %s repack  --mmproj <m.gguf> [--gguf <g.gguf>] [--out <o.rpack>]\n"
           "             [--force] [--verify] [--verify-only]\n",
           prog, prog, prog, prog, prog, prog);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const char *cmd             = argv[1];
    if (strcmp(cmd, "--help") == 0 || strcmp(cmd, "-h") == 0 || strcmp(cmd, "help") == 0) {
        print_usage(argv[0]);
        return 0;
    }
    const char *bb_path         = NULL;
    const char *mm_path         = NULL;
    const char *gguf_path       = NULL;
    const char *rpack_path      = NULL;
    const char *rpack_out       = NULL;
    const char *wav_path        = NULL;
    const char *codes_path      = NULL;
    const char *out_wav_path    = NULL;
    const char *out_mel_path    = NULL;
    const char *out_embd_path   = NULL;
    const char *ref_mel_path    = NULL;
    const char *ref_embd_path   = NULL;
    const char *ref_pcm_path    = NULL;
    const char *live_mode       = "s2s";
    const char *cap_dev         = NULL;
    const char *play_dev        = NULL;
    const char *system_prompt   = NULL;
    const char *text_prompt     = NULL;
    const char *play_mode       = NULL;
    uint32_t    limit           = 0U;
    uint32_t    threads_req     = 0U;
    uint32_t    batch_frames    = 2U;
    uint32_t    period_in       = 160U;
    uint32_t    period_out      = 240U;
    uint32_t    duration_s      = 0U;
    uint32_t    vad_hangover_ms = 0U;
    uint32_t    max_steps       = 192U;
    uint32_t    text_top_k      = 0U;
    float       vad_thresh      = 0.0f;
    float       text_temp       = 0.0f;
    float       text_top_p      = 1.0f;
    float       repeat_penalty  = 1.0f;
    float       audio_temp      = 0.0f;
    bool        no_vad_flush    = false;
    bool        no_prewarm      = false;
    bool        float_wav       = false;
    bool        tone_out        = false;
    bool        exclusive       = false;
    bool        once            = false;
    bool        force_rebuild   = false;
    bool        verify_crc      = false;
    bool        verify_only     = false;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--backbone") == 0 && i + 1 < argc) {
            bb_path = argv[++i];
        } else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) {
            mm_path = argv[++i];
        } else if (strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) {
            gguf_path = argv[++i];
        } else if (strcmp(argv[i], "--rpack") == 0 && i + 1 < argc) {
            rpack_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            rpack_out = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_path = argv[++i];
        } else if (strcmp(argv[i], "--codes") == 0 && i + 1 < argc) {
            codes_path = argv[++i];
        } else if (strcmp(argv[i], "--out-wav") == 0 && i + 1 < argc) {
            out_wav_path = argv[++i];
        } else if (strcmp(argv[i], "--out-mel") == 0 && i + 1 < argc) {
            out_mel_path = argv[++i];
        } else if (strcmp(argv[i], "--out-embd") == 0 && i + 1 < argc) {
            out_embd_path = argv[++i];
        } else if (strcmp(argv[i], "--ref-mel") == 0 && i + 1 < argc) {
            ref_mel_path = argv[++i];
        } else if (strcmp(argv[i], "--ref-embd") == 0 && i + 1 < argc) {
            ref_embd_path = argv[++i];
        } else if (strcmp(argv[i], "--ref-pcm") == 0 && i + 1 < argc) {
            ref_pcm_path = argv[++i];
        } else if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) {
            limit = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads_req = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--batch-frames") == 0 && i + 1 < argc) {
            batch_frames = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            live_mode = argv[++i];
        } else if (strcmp(argv[i], "--cap-dev") == 0 && i + 1 < argc) {
            cap_dev = argv[++i];
        } else if (strcmp(argv[i], "--play-dev") == 0 && i + 1 < argc) {
            play_dev = argv[++i];
        } else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            system_prompt = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            text_prompt = argv[++i];
        } else if (strcmp(argv[i], "--play-mode") == 0 && i + 1 < argc) {
            play_mode = argv[++i];
        } else if (strcmp(argv[i], "--period-in") == 0 && i + 1 < argc) {
            period_in = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--period-out") == 0 && i + 1 < argc) {
            period_out = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
            duration_s = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-steps") == 0 && i + 1 < argc) {
            max_steps = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            text_temp = (float)strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            text_top_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            text_top_p = (float)strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            repeat_penalty = (float)strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--audio-temp") == 0 && i + 1 < argc) {
            audio_temp = (float)strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--vad-thresh") == 0 && i + 1 < argc) {
            vad_thresh = (float)strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--vad-hangover") == 0 && i + 1 < argc) {
            vad_hangover_ms = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--no-vad-flush") == 0) {
            no_vad_flush = true;
        } else if (strcmp(argv[i], "--no-prewarm") == 0) {
            no_prewarm = true;
        } else if (strcmp(argv[i], "--float-wav") == 0) {
            float_wav = true;
        } else if (strcmp(argv[i], "--tone") == 0) {
            tone_out = true;
        } else if (strcmp(argv[i], "--exclusive") == 0) {
            exclusive = true;
        } else if (strcmp(argv[i], "--once") == 0) {
            once = true;
        } else if (strcmp(argv[i], "--force") == 0) {
            force_rebuild = true;
        } else if (strcmp(argv[i], "--verify") == 0) {
            verify_crc = true;
        } else if (strcmp(argv[i], "--verify-only") == 0) {
            verify_only = true;
        } else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    print_runtime_banner(threads_req);

    if (strcmp(cmd, "inspect") == 0) {
        return cmd_inspect(bb_path, mm_path, limit);
    }
    if (strcmp(cmd, "encode") == 0) {
        return cmd_encode(wav_path, bb_path, mm_path, rpack_path,
                          ref_mel_path, ref_embd_path,
                          out_mel_path, out_embd_path, threads_req);
    }
    if (strcmp(cmd, "decode") == 0) {
        return cmd_decode(codes_path, bb_path, mm_path, rpack_path, out_wav_path,
                          ref_pcm_path, batch_frames, threads_req, float_wav);
    }
    if (strcmp(cmd, "s2s-wav") == 0) {
        return cmd_s2s_wav(wav_path, codes_path, bb_path, mm_path, rpack_path,
                           out_wav_path, out_embd_path, live_mode, system_prompt,
                           text_prompt, max_steps, text_temp, text_top_k, text_top_p,
                           repeat_penalty, audio_temp, threads_req,
                           vad_thresh, vad_hangover_ms, no_vad_flush, float_wav);
    }
    if (strcmp(cmd, "live") == 0) {
        live_opts_t lopt = {
            .mode_str        = live_mode,
            .cap_dev         = cap_dev,
            .play_dev        = play_dev,
            .bb_path         = bb_path,
            .mm_path         = mm_path,
            .rpack_path      = rpack_path,
            .codes_path      = codes_path,
            .out_wav_path    = out_wav_path,
            .system_prompt   = system_prompt,
            .text_prompt     = text_prompt,
            .play_mode       = play_mode,
            .period_in       = period_in,
            .period_out      = period_out,
            .duration_sec    = duration_s,
            .threads_req     = threads_req,
            .max_steps       = max_steps,
            .text_temp       = text_temp,
            .text_top_k      = text_top_k,
            .text_top_p      = text_top_p,
            .repeat_penalty  = repeat_penalty,
            .audio_temp      = audio_temp,
            .float_wav       = float_wav,
            .tone_out        = tone_out,
            .exclusive       = exclusive,
            .no_prewarm      = no_prewarm,
            .once            = once,
            .vad_thresh      = vad_thresh,
            .vad_hangover_ms = vad_hangover_ms,
            .no_vad_flush    = no_vad_flush
        };
        return cmd_live(&lopt);
    }
    if (strcmp(cmd, "repack") == 0) {
        const char *src_path = mm_path ? mm_path : (gguf_path ? gguf_path : bb_path);
        repack_opts_t ropt = {
            .src_gguf_path = src_path,
            .out_path      = rpack_out,
            .force_rebuild = force_rebuild,
            .verify_crc    = verify_crc,
            .verify_only   = verify_only
        };
        return cmd_repack(&ropt);
    }

    print_usage(argv[0]);
    return 1;
}
