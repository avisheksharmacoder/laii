#include "lfm_rpack.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* Sarwate 4-bit-at-a-time IEEE 802.3 CRC32 (immutable table, TSan-clean) */
static uint32_t rp_crc32_update(uint32_t crc, const void *data, size_t len) {
    static const uint32_t tbl[16] = {
        0x00000000U, 0x1DB71064U, 0x3B6E20C8U, 0x26D930ACU,
        0x76DC4190U, 0x6B6B51F4U, 0x4DB26158U, 0x5005713CU,
        0xEDB88320U, 0xF00F9344U, 0xD6D6A3E8U, 0xCB61B38CU,
        0x9B64C2B0U, 0x86D3D2D4U, 0xA00AE278U, 0xBDBDF21CU
    };
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = crc ^ 0xFFFFFFFFU;
    for (size_t i = 0U; i < len; i++) {
        uint8_t b = p[i];
        c = (c >> 4) ^ tbl[(c ^ b) & 0x0FU];
        c = (c >> 4) ^ tbl[(c ^ (b >> 4)) & 0x0FU];
    }
    return c ^ 0xFFFFFFFFU;
}

static uint32_t rp_crc32_buf(const void *data, size_t len) {
    return rp_crc32_update(0U, data, len);
}

static uint64_t rp_fnv1a64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0U; i < len; i++) {
        h ^= (uint64_t)(uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static lfm_status_t rp_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0U) {
        ssize_t w = write(fd, p, rem);
        if (w < 0) {
            if (errno == EINTR) continue;
            return LFM_AUDIO_ERR_IO;
        }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    return LFM_AUDIO_OK;
}

static bool rp_is_supported_aosoa_dtype(uint32_t dtype, uint32_t version) {
    if (dtype == (uint32_t)LFM_DTYPE_Q4_0_AOSOA ||
        dtype == (uint32_t)LFM_DTYPE_Q8_0_AOSOA) {
        return true;
    }
    if (version >= LFM_RPACK_VERSION_V2 &&
        (dtype == (uint32_t)LFM_DTYPE_Q4_K_AOSOA ||
         dtype == (uint32_t)LFM_DTYPE_Q6_K_AOSOA)) {
        return true;
    }
    return false;
}

static lfm_dtype_t rp_target_aosoa_dtype(lfm_dtype_t src_dtype) {
    switch (src_dtype) {
    case LFM_DTYPE_Q4_0: return LFM_DTYPE_Q4_0_AOSOA;
    case LFM_DTYPE_Q8_0: return LFM_DTYPE_Q8_0_AOSOA;
    case LFM_DTYPE_Q4_K: return LFM_DTYPE_Q4_K_AOSOA;
    case LFM_DTYPE_Q6_K: return LFM_DTYPE_Q6_K_AOSOA;
    default:             return src_dtype;
    }
}

static lfm_dtype_t rp_source_dtype_from_aosoa(uint32_t aosoa_dtype) {
    switch (aosoa_dtype) {
    case LFM_DTYPE_Q4_0_AOSOA: return LFM_DTYPE_Q4_0;
    case LFM_DTYPE_Q8_0_AOSOA: return LFM_DTYPE_Q8_0;
    case LFM_DTYPE_Q4_K_AOSOA: return LFM_DTYPE_Q4_K;
    case LFM_DTYPE_Q6_K_AOSOA: return LFM_DTYPE_Q6_K;
    default:                   return LFM_DTYPE_F32;
    }
}

uint64_t lfm_rpack_gguf_fingerprint(const lfm_gguf_file_t *gguf) {
    if (!gguf || !gguf->map_base || gguf->map_size == 0U) return 0ULL;
    const uint8_t *base = (const uint8_t *)gguf->map_base;
    uint64_t h = 14695981039346656037ULL;

    const uint64_t meta[3] = {
        (uint64_t)gguf->map_size,
        (uint64_t)gguf->version,
        gguf->tensor_count
    };
    const uint8_t *mp = (const uint8_t *)meta;
    for (size_t i = 0U; i < sizeof(meta); i++) {
        h ^= mp[i];
        h *= 1099511628211ULL;
    }

    size_t head_len = gguf->map_size < 4096U ? gguf->map_size : 4096U;
    for (size_t i = 0U; i < head_len; i++) {
        h ^= base[i];
        h *= 1099511628211ULL;
    }

    if (gguf->map_size > 4096U) {
        size_t tail_off = gguf->map_size - 4096U;
        for (size_t i = tail_off; i < gguf->map_size; i++) {
            h ^= base[i];
            h *= 1099511628211ULL;
        }
    }
    return h;
}

lfm_status_t lfm_rpack_build_from_mmproj(
    const char               *rpack_path,
    const lfm_gguf_file_t    *src_gguf,
    const lfm_mmproj_index_t *idx,
    lfm_arena_t              *scratch_arena) {
    if (!rpack_path || !rpack_path[0] || !src_gguf || !src_gguf->map_base ||
        !idx || !scratch_arena || !scratch_arena->base) {
        return LFM_AUDIO_ERR_INVAL;
    }

    uint32_t n_pack      = 0U;
    uint64_t strtab_bytes = 0ULL;
    bool     has_kquant  = false;

    for (uint32_t i = 0U; i < idx->n_tensors; i++) {
        const lfm_mmproj_entry_t *e = &idx->entries[i];
        if (lfm_repack_aosoa_bytes(&e->view) > 0U) {
            if (n_pack >= LFM_RPACK_MAX_TENSORS) return LFM_AUDIO_ERR_FORMAT;
            if (e->view.dtype == LFM_DTYPE_Q4_K || e->view.dtype == LFM_DTYPE_Q6_K) {
                has_kquant = true;
            }
            n_pack++;
            strtab_bytes += (uint64_t)e->name_len + 1ULL;
        }
    }

    lfm_arena_reset(scratch_arena);
    lfm_rpack_disk_entry_t *dir = NULL;
    if (n_pack > 0U) {
        dir = (lfm_rpack_disk_entry_t *)lfm_arena_alloc(
            scratch_arena, (size_t)n_pack * sizeof(lfm_rpack_disk_entry_t), LFM_RPACK_ALIGN);
        if (!dir) return LFM_AUDIO_ERR_NOMEM;
        memset(dir, 0, (size_t)n_pack * sizeof(lfm_rpack_disk_entry_t));
    }

    const uint64_t dir_offset    = (uint64_t)sizeof(lfm_rpack_header_t);
    const uint64_t dir_bytes     = (uint64_t)n_pack * (uint64_t)sizeof(lfm_rpack_disk_entry_t);
    const uint64_t strtab_offset = dir_offset + dir_bytes;
    const uint64_t pre_pad_end   = strtab_offset + strtab_bytes;
    const uint64_t payload_off   = (uint64_t)lfm_align_up((size_t)pre_pad_end, LFM_RPACK_ALIGN);
    const uint64_t pad_hdr_bytes = payload_off - pre_pad_end;

    /* Pass 1: Precompute directory offsets and string offsets */
    uint32_t str_cur  = 0U;
    uint64_t data_cur = 0ULL;
    uint32_t pi       = 0U;

    for (uint32_t i = 0U; i < idx->n_tensors; i++) {
        const lfm_mmproj_entry_t *e = &idx->entries[i];
        size_t nb = lfm_repack_aosoa_bytes(&e->view);
        if (nb == 0U) continue;

        dir[pi].name_hash   = e->hash;
        dir[pi].name_off    = str_cur;
        dir[pi].name_len    = e->name_len;
        dir[pi].dtype       = (uint32_t)rp_target_aosoa_dtype(e->view.dtype);
        dir[pi].ne[0]       = e->view.ne[0];
        dir[pi].ne[1]       = e->view.ne[1];
        dir[pi].data_crc32  = 0U;
        dir[pi].data_off    = data_cur;
        dir[pi].data_nbytes = (uint64_t)nb;

        str_cur  += e->name_len + 1U;
        data_cur += (uint64_t)lfm_align_up(nb, LFM_RPACK_ALIGN);
        pi++;
    }
    const uint64_t payload_bytes    = data_cur;
    const uint64_t total_file_bytes = payload_off + payload_bytes;

    char tmp_path[1024];
    int pn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%lu",
                      rpack_path, (unsigned long)getpid());
    if (pn <= 0 || (size_t)pn >= sizeof(tmp_path)) return LFM_AUDIO_ERR_INVAL;

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return LFM_AUDIO_ERR_IO;

    lfm_status_t st = LFM_AUDIO_OK;
    lfm_rpack_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, LFM_RPACK_MAGIC, 8U);
    hdr.version          = has_kquant ? LFM_RPACK_VERSION_V2 : LFM_RPACK_VERSION;
    hdr.flags            = LFM_RPACK_FLAG_LITTLE_ENDIAN;
    hdr.aosoa_mr         = LFM_AOSOA_MR;
    hdr.data_align       = LFM_RPACK_ALIGN;
    hdr.n_tensors        = n_pack;
    hdr.src_file_bytes   = (uint64_t)src_gguf->map_size;
    hdr.src_fingerprint  = lfm_rpack_gguf_fingerprint(src_gguf);
    hdr.dir_offset       = dir_offset;
    hdr.strtab_offset    = strtab_offset;
    hdr.strtab_bytes     = strtab_bytes;
    hdr.payload_offset   = payload_off;
    hdr.payload_bytes    = payload_bytes;
    hdr.total_file_bytes = total_file_bytes;

    /* Reserve space at file offsets [0 .. payload_off) via lseek, stream payload first */
    if (lseek(fd, (off_t)payload_off, SEEK_SET) < 0) {
        st = LFM_AUDIO_ERR_IO;
        goto fail;
    }

    uint8_t zero_pad[LFM_RPACK_ALIGN];
    memset(zero_pad, 0, sizeof(zero_pad));

    uint32_t payload_crc = 0U;
    size_t   arena_mark  = scratch_arena->offset;
    pi = 0U;

    for (uint32_t i = 0U; i < idx->n_tensors; i++) {
        const lfm_mmproj_entry_t *e = &idx->entries[i];
        size_t nb = lfm_repack_aosoa_bytes(&e->view);
        if (nb == 0U) continue;

        scratch_arena->offset = arena_mark;
        lfm_tensor_view_t pk;
        st = lfm_tensor_repack_aosoa(&e->view, scratch_arena, &pk);
        if (st != LFM_AUDIO_OK) goto fail;

        dir[pi].data_crc32 = rp_crc32_buf(pk.data, pk.nbytes);
        payload_crc = rp_crc32_update(payload_crc, pk.data, pk.nbytes);
        st = rp_write_all(fd, pk.data, pk.nbytes);
        if (st != LFM_AUDIO_OK) goto fail;

        size_t aligned_nb = lfm_align_up(pk.nbytes, LFM_RPACK_ALIGN);
        size_t pad_len    = aligned_nb - pk.nbytes;
        if (pad_len > 0U) {
            payload_crc = rp_crc32_update(payload_crc, zero_pad, pad_len);
            st = rp_write_all(fd, zero_pad, pad_len);
            if (st != LFM_AUDIO_OK) goto fail;
        }
        pi++;
    }

    /* Compute dir_crc32 over dir + strtab + padding, then write [0 .. payload_off) */
    uint32_t dir_crc = 0U;
    if (n_pack > 0U) {
        dir_crc = rp_crc32_update(dir_crc, dir, (size_t)dir_bytes);
        for (uint32_t i = 0U; i < idx->n_tensors; i++) {
            const lfm_mmproj_entry_t *e = &idx->entries[i];
            if (lfm_repack_aosoa_bytes(&e->view) == 0U) continue;
            dir_crc = rp_crc32_update(dir_crc, e->name, e->name_len);
            dir_crc = rp_crc32_update(dir_crc, zero_pad, 1U);
        }
    }
    if (pad_hdr_bytes > 0U) {
        dir_crc = rp_crc32_update(dir_crc, zero_pad, (size_t)pad_hdr_bytes);
    }

    hdr.dir_crc32     = dir_crc;
    hdr.payload_crc32 = payload_crc;
    hdr.header_crc32  = rp_crc32_buf(&hdr, offsetof(lfm_rpack_header_t, header_crc32));

    if (lseek(fd, 0, SEEK_SET) < 0) {
        st = LFM_AUDIO_ERR_IO;
        goto fail;
    }
    st = rp_write_all(fd, &hdr, sizeof(hdr));
    if (st != LFM_AUDIO_OK) goto fail;

    if (n_pack > 0U) {
        st = rp_write_all(fd, dir, (size_t)dir_bytes);
        if (st != LFM_AUDIO_OK) goto fail;

        for (uint32_t i = 0U; i < idx->n_tensors; i++) {
            const lfm_mmproj_entry_t *e = &idx->entries[i];
            if (lfm_repack_aosoa_bytes(&e->view) == 0U) continue;
            st = rp_write_all(fd, e->name, e->name_len);
            if (st != LFM_AUDIO_OK) goto fail;
            st = rp_write_all(fd, zero_pad, 1U);
            if (st != LFM_AUDIO_OK) goto fail;
        }
    }
    if (pad_hdr_bytes > 0U) {
        st = rp_write_all(fd, zero_pad, (size_t)pad_hdr_bytes);
        if (st != LFM_AUDIO_OK) goto fail;
    }

    if (fsync(fd) != 0) {
        st = LFM_AUDIO_ERR_IO;
        goto fail;
    }
    if (close(fd) != 0) {
        fd = -1;
        st = LFM_AUDIO_ERR_IO;
        goto fail;
    }
    fd = -1;

    if (rename(tmp_path, rpack_path) != 0) {
        st = LFM_AUDIO_ERR_IO;
        goto fail;
    }
    return LFM_AUDIO_OK;

fail:
    if (fd >= 0) (void)close(fd);
    (void)unlink(tmp_path);
    return st;
}

lfm_status_t lfm_rpack_verify_payload(const lfm_rpack_t *rp) {
    if (!rp || !rp->is_open || !rp->map_base) return LFM_AUDIO_ERR_INVAL;
    if (rp->hdr.payload_bytes > 0U) {
        uint32_t actual_pcrc = rp_crc32_buf(rp->payload_base, (size_t)rp->hdr.payload_bytes);
        if (actual_pcrc != rp->hdr.payload_crc32) return LFM_AUDIO_ERR_FORMAT;
    }
    for (uint32_t i = 0U; i < rp->hdr.n_tensors; i++) {
        const lfm_rpack_disk_entry_t *e = &rp->disk_entries[i];
        const uint8_t *ptr = rp->payload_base + (size_t)e->data_off;
        if (rp_crc32_buf(ptr, (size_t)e->data_nbytes) != e->data_crc32) {
            return LFM_AUDIO_ERR_FORMAT;
        }
    }
    return LFM_AUDIO_OK;
}

lfm_status_t lfm_rpack_open(
    lfm_rpack_t           *rp,
    lfm_arena_t           *arena,
    const char            *rpack_path,
    const lfm_gguf_file_t *expected_src_gguf,
    bool                   verify_payload) {
    if (!rp || !arena || !arena->base || !rpack_path || !rpack_path[0]) {
        return LFM_AUDIO_ERR_INVAL;
    }
    memset(rp, 0, sizeof(*rp));
    rp->fd = -1;

    int fd = open(rpack_path, O_RDONLY);
    if (fd < 0) return LFM_AUDIO_ERR_IO;

    struct stat st_buf;
    if (fstat(fd, &st_buf) != 0 || st_buf.st_size < (off_t)sizeof(lfm_rpack_header_t)) {
        (void)close(fd);
        return LFM_AUDIO_ERR_FORMAT;
    }
    size_t map_size = (size_t)st_buf.st_size;
    void *base = mmap(NULL, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        (void)close(fd);
        return LFM_AUDIO_ERR_IO;
    }

    rp->fd       = fd;
    rp->map_base = base;
    rp->map_size = map_size;

    lfm_rpack_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    rp->hdr = hdr;

    if (memcmp(hdr.magic, LFM_RPACK_MAGIC, 8U) != 0 ||
        (hdr.version != LFM_RPACK_VERSION && hdr.version != LFM_RPACK_VERSION_V2) ||
        hdr.flags      != LFM_RPACK_FLAG_LITTLE_ENDIAN ||
        hdr.aosoa_mr   != LFM_AOSOA_MR ||
        hdr.data_align != LFM_RPACK_ALIGN ||
        hdr.n_tensors   > LFM_RPACK_MAX_TENSORS ||
        hdr.total_file_bytes != (uint64_t)map_size) {
        lfm_rpack_close(rp);
        return LFM_AUDIO_ERR_FORMAT;
    }

    uint32_t exp_hcrc = rp_crc32_buf(&hdr, offsetof(lfm_rpack_header_t, header_crc32));
    if (hdr.header_crc32 != exp_hcrc) {
        lfm_rpack_close(rp);
        return LFM_AUDIO_ERR_FORMAT;
    }

    if (expected_src_gguf) {
        if (hdr.src_file_bytes != (uint64_t)expected_src_gguf->map_size ||
            hdr.src_fingerprint != lfm_rpack_gguf_fingerprint(expected_src_gguf)) {
            lfm_rpack_close(rp);
            return LFM_AUDIO_ERR_FORMAT;
        }
    }

    uint64_t dir_bytes    = (uint64_t)hdr.n_tensors * (uint64_t)sizeof(lfm_rpack_disk_entry_t);
    uint64_t pre_pad_end  = hdr.strtab_offset + hdr.strtab_bytes;
    uint64_t exp_pay_off  = (uint64_t)lfm_align_up((size_t)pre_pad_end, LFM_RPACK_ALIGN);
    if (hdr.dir_offset     != (uint64_t)sizeof(lfm_rpack_header_t) ||
        hdr.strtab_offset  != hdr.dir_offset + dir_bytes ||
        hdr.payload_offset != exp_pay_off ||
        hdr.payload_offset > hdr.total_file_bytes ||
        hdr.payload_bytes  != hdr.total_file_bytes - hdr.payload_offset) {
        lfm_rpack_close(rp);
        return LFM_AUDIO_ERR_FORMAT;
    }

    const uint8_t *bptr = (const uint8_t *)base;
    if (hdr.payload_offset > hdr.dir_offset) {
        uint32_t dcrc = rp_crc32_buf(bptr + (size_t)hdr.dir_offset,
                                     (size_t)(hdr.payload_offset - hdr.dir_offset));
        if (dcrc != hdr.dir_crc32) {
            lfm_rpack_close(rp);
            return LFM_AUDIO_ERR_FORMAT;
        }
    }

    rp->disk_entries = (const lfm_rpack_disk_entry_t *)(bptr + (size_t)hdr.dir_offset);
    rp->strtab       = (const char *)(bptr + (size_t)hdr.strtab_offset);
    rp->payload_base = bptr + (size_t)hdr.payload_offset;

    if (((uintptr_t)rp->payload_base & (LFM_RPACK_ALIGN - 1U)) != 0U) {
        lfm_rpack_close(rp);
        return LFM_AUDIO_ERR_FORMAT;
    }

    if (hdr.n_tensors > 0U) {
        uint32_t hcap = 8U;
        while (hcap < hdr.n_tensors * 2U) hcap <<= 1U;
        rp->hash_cap = hcap;
        rp->views = (lfm_tensor_view_t *)lfm_arena_alloc(
            arena, (size_t)hdr.n_tensors * sizeof(lfm_tensor_view_t), LFM_RPACK_ALIGN);
        rp->hash_slots = (uint32_t *)lfm_arena_alloc(
            arena, (size_t)hcap * sizeof(uint32_t), LFM_RPACK_ALIGN);
        if (!rp->views || !rp->hash_slots) {
            lfm_rpack_close(rp);
            return LFM_AUDIO_ERR_NOMEM;
        }
        memset(rp->hash_slots, 0, (size_t)hcap * sizeof(uint32_t));

        uint32_t hmask = hcap - 1U;
        for (uint32_t i = 0U; i < hdr.n_tensors; i++) {
            const lfm_rpack_disk_entry_t *e = &rp->disk_entries[i];
            if (!rp_is_supported_aosoa_dtype(e->dtype, hdr.version) ||
                e->ne[0] == 0U || e->ne[1] == 0U ||
                e->name_len == 0U ||
                (uint64_t)e->name_off + (uint64_t)e->name_len + 1ULL > hdr.strtab_bytes ||
                rp->strtab[e->name_off + e->name_len] != '\0' ||
                (e->data_off & (LFM_RPACK_ALIGN - 1U)) != 0U ||
                e->data_off > hdr.payload_bytes ||
                e->data_nbytes > hdr.payload_bytes - e->data_off) {
                lfm_rpack_close(rp);
                return LFM_AUDIO_ERR_FORMAT;
            }

            if (rp_fnv1a64(rp->strtab + e->name_off, e->name_len) != e->name_hash) {
                lfm_rpack_close(rp);
                return LFM_AUDIO_ERR_FORMAT;
            }

            lfm_tensor_view_t src_check;
            memset(&src_check, 0, sizeof(src_check));
            src_check.dtype  = rp_source_dtype_from_aosoa(e->dtype);
            src_check.n_dims = 2U;
            src_check.ne[0]  = e->ne[0];
            src_check.ne[1]  = e->ne[1];
            src_check.ne[2]  = 1U;
            src_check.ne[3]  = 1U;
            if ((uint64_t)lfm_repack_aosoa_bytes(&src_check) != e->data_nbytes) {
                lfm_rpack_close(rp);
                return LFM_AUDIO_ERR_FORMAT;
            }

            lfm_tensor_view_t *v = &rp->views[i];
            v->data   = rp->payload_base + (size_t)e->data_off;
            v->dtype  = (lfm_dtype_t)e->dtype;
            v->n_dims = 2U;
            v->ne[0]  = e->ne[0];
            v->ne[1]  = e->ne[1];
            v->ne[2]  = 1U;
            v->ne[3]  = 1U;
            v->numel  = (uint64_t)e->ne[0] * (uint64_t)e->ne[1];
            v->nbytes = (size_t)e->data_nbytes;

            uint32_t slot = (uint32_t)e->name_hash & hmask;
            while (rp->hash_slots[slot] != 0U) slot = (slot + 1U) & hmask;
            rp->hash_slots[slot] = i + 1U;
        }
    }

    rp->is_open = true;
    if (verify_payload) {
        lfm_status_t pst = lfm_rpack_verify_payload(rp);
        if (pst != LFM_AUDIO_OK) {
            lfm_rpack_close(rp);
            return pst;
        }
    }
    return LFM_AUDIO_OK;
}

bool lfm_rpack_matches_gguf(
    const lfm_rpack_t     *rp,
    const lfm_gguf_file_t *gguf) {
    if (!rp || !rp->is_open || !gguf || !gguf->map_base) return false;
    return rp->hdr.src_file_bytes == (uint64_t)gguf->map_size &&
           rp->hdr.src_fingerprint == lfm_rpack_gguf_fingerprint(gguf);
}

const lfm_tensor_view_t *lfm_rpack_find(
    const lfm_rpack_t *rp,
    const char        *name) {
    if (!rp || !rp->is_open || !name || rp->hdr.n_tensors == 0U || !rp->hash_slots) {
        return NULL;
    }
    size_t   len   = strlen(name);
    uint64_t h     = rp_fnv1a64(name, len);
    uint32_t hmask = rp->hash_cap - 1U;
    uint32_t slot  = (uint32_t)h & hmask;

    for (;;) {
        uint32_t ent_id = rp->hash_slots[slot];
        if (ent_id == 0U) return NULL;
        const lfm_rpack_disk_entry_t *e = &rp->disk_entries[ent_id - 1U];
        if (e->name_hash == h && (size_t)e->name_len == len &&
            memcmp(rp->strtab + e->name_off, name, len) == 0) {
            return &rp->views[ent_id - 1U];
        }
        slot = (slot + 1U) & hmask;
    }
}

const lfm_tensor_view_t *lfm_rpack_resolve_or_fallback(
    const lfm_rpack_t        *rp,
    const lfm_mmproj_index_t *idx,
    const char               *name) {
    if (rp && rp->is_open) {
        const lfm_tensor_view_t *v = lfm_rpack_find(rp, name);
        if (v) return v;
    }
    return idx ? lfm_mmproj_find(idx, name) : NULL;
}

const lfm_tensor_view_t *lfm_rpack_resolve_any(
    const lfm_rpack_t        *rp,
    const lfm_mmproj_index_t *idx,
    const char *const        *aliases,
    uint32_t                  n_aliases) {
    if (!aliases) return NULL;
    for (uint32_t i = 0U; i < n_aliases; i++) {
        if (!aliases[i]) continue;
        const lfm_tensor_view_t *v = lfm_rpack_resolve_or_fallback(rp, idx, aliases[i]);
        if (v) return v;
    }
    return NULL;
}

const lfm_tensor_view_t *lfm_rpack_resolve_layer(
    const lfm_rpack_t        *rp,
    const lfm_mmproj_index_t *idx,
    const char               *fmt,
    uint32_t                  layer_idx) {
    if (!fmt) return NULL;
    char buf[256];
    int n = snprintf(buf, sizeof(buf), fmt, layer_idx);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return NULL;
    return lfm_rpack_resolve_or_fallback(rp, idx, buf);
}

lfm_status_t lfm_rpack_open_or_build(
    lfm_rpack_t              *rp,
    lfm_arena_t              *index_arena,
    lfm_arena_t              *scratch_arena,
    const char               *rpack_path,
    const lfm_gguf_file_t    *src_gguf,
    const lfm_mmproj_index_t *idx,
    bool                     *out_rebuilt) {
    if (out_rebuilt) *out_rebuilt = false;
    if (!rp || !index_arena || !scratch_arena || !rpack_path || !src_gguf || !idx) {
        return LFM_AUDIO_ERR_INVAL;
    }

    size_t idx_mark = index_arena->offset;
    if (lfm_rpack_open(rp, index_arena, rpack_path, src_gguf, false) == LFM_AUDIO_OK) {
        return LFM_AUDIO_OK;
    }

    index_arena->offset = idx_mark;
    lfm_status_t st = lfm_rpack_build_from_mmproj(rpack_path, src_gguf, idx, scratch_arena);
    if (st != LFM_AUDIO_OK) return st;

    st = lfm_rpack_open(rp, index_arena, rpack_path, src_gguf, false);
    if (st == LFM_AUDIO_OK && out_rebuilt) *out_rebuilt = true;
    return st;
}

void lfm_rpack_close(lfm_rpack_t *rp) {
    if (!rp) return;
    if (rp->map_base && rp->map_size > 0U) {
        (void)munmap(rp->map_base, rp->map_size);
    }
    if (rp->fd >= 0) {
        (void)close(rp->fd);
    }
    memset(rp, 0, sizeof(*rp));
    rp->fd = -1;
}

lfm_status_t lfm_rpack_prewarm(
    const lfm_rpack_t *rp,
    bool               fault_pages,
    size_t            *out_bytes_warmed) {
    if (out_bytes_warmed) *out_bytes_warmed = 0U;
    if (!rp || !rp->is_open || !rp->map_base) return LFM_AUDIO_ERR_INVAL;
    return lfm_mmap_prewarm(rp->map_base, rp->map_size, 0U, fault_pages, out_bytes_warmed);
}
