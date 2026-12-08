#ifndef LFM_RPACK_H
#define LFM_RPACK_H

#include "lfm_gguf_mmproj.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM_RPACK_MAGIC              "LFMRP001"
#define LFM_RPACK_VERSION            1U /* v1: Q4_0_AOSOA / Q8_0_AOSOA */
#define LFM_RPACK_VERSION_V2         2U /* v2: adds Q4_K_AOSOA / Q6_K_AOSOA */
#define LFM_RPACK_ALIGN              64U
#define LFM_RPACK_FLAG_LITTLE_ENDIAN 1U
#define LFM_RPACK_MAX_TENSORS        16384U

/* 128-byte fixed on-disk header (2 cache lines, zero struct padding) */
typedef struct {
    char     magic[8];          /* "LFMRP001" */
    uint32_t version;           /* LFM_RPACK_VERSION (1) or LFM_RPACK_VERSION_V2 (2) */
    uint32_t flags;             /* bit 0: little-endian */
    uint32_t aosoa_mr;          /* Must match LFM_AOSOA_MR (4) */
    uint32_t data_align;        /* Must match LFM_RPACK_ALIGN (64) */
    uint32_t n_tensors;         /* Number of repacked AoSoA tensors */
    uint32_t dir_crc32;         /* IEEE CRC32 over [dir_offset .. payload_offset) */
    uint64_t src_file_bytes;    /* Source GGUF byte size for stale-cache detection */
    uint64_t src_fingerprint;   /* 64-bit fingerprint of source GGUF header/tail */
    uint64_t dir_offset;        /* 128 */
    uint64_t strtab_offset;     /* dir_offset + n_tensors * 48 */
    uint64_t strtab_bytes;      /* Total bytes of NUL-terminated name table */
    uint64_t payload_offset;    /* 64B-aligned byte offset of first AoSoA tensor */
    uint64_t payload_bytes;     /* Total byte size of payload region */
    uint64_t total_file_bytes;  /* payload_offset + payload_bytes */
    uint32_t payload_crc32;     /* IEEE CRC32 over [payload_offset .. total_file_bytes) */
    uint32_t reserved[6];       /* Zero-reserved */
    uint32_t header_crc32;      /* IEEE CRC32 over header bytes [0 .. 124) */
} lfm_rpack_header_t;

/* 48-byte fixed on-disk directory entry (zero struct padding) */
typedef struct {
    uint64_t name_hash;         /* 64-bit FNV-1a of tensor name */
    uint32_t name_off;          /* Offset into string table */
    uint32_t name_len;          /* Byte length of name (excluding NUL) */
    uint32_t dtype;             /* *_AOSOA (102, 108, 112, 114) */
    uint32_t ne[2];             /* ne[0]=cols, ne[1]=rows */
    uint32_t data_crc32;        /* IEEE CRC32 of this tensor's AoSoA bytes */
    uint64_t data_off;          /* 64B-aligned offset relative to payload_offset */
    uint64_t data_nbytes;       /* Exact AoSoA byte size */
} lfm_rpack_disk_entry_t;

_Static_assert(sizeof(lfm_rpack_header_t)     == 128U, "lfm_rpack_header_t must be 128 bytes");
_Static_assert(sizeof(lfm_rpack_disk_entry_t) == 48U,  "lfm_rpack_disk_entry_t must be 48 bytes");

/* Mapped read-only .rpack handle (O(1) lookup, zero runtime malloc) */
typedef struct {
    int                           fd;
    void                         *map_base;
    size_t                        map_size;
    lfm_rpack_header_t            hdr;
    const lfm_rpack_disk_entry_t *disk_entries; /* Points into mmap */
    const char                   *strtab;       /* Points into mmap */
    const uint8_t                *payload_base; /* 64B-aligned pointer into mmap */
    lfm_tensor_view_t            *views;        /* Arena-allocated [n_tensors] */
    uint32_t                     *hash_slots;   /* Arena-allocated [hash_cap] */
    uint32_t                      hash_cap;
    bool                          is_open;
} lfm_rpack_t;

/* Fast (<50 us) 64-bit source GGUF fingerprint (header + tail + size + tensor count) */
uint64_t lfm_rpack_gguf_fingerprint(const lfm_gguf_file_t *gguf);

/* Atomically build a .rpack sidecar containing all 2D Q4_0/Q8_0/Q4_K/Q6_K tensors from idx.
 * Uses scratch_arena one tensor at a time (0 malloc, O(1 tensor) peak RAM). */
lfm_status_t lfm_rpack_build_from_mmproj(
    const char               *rpack_path,
    const lfm_gguf_file_t    *src_gguf,
    const lfm_mmproj_index_t *idx,
    lfm_arena_t              *scratch_arena);

/* Open and mmap an existing .rpack sidecar (<1 ms when verify_payload == false).
 * Accepts v1 and v2 sidecars. Zero runtime malloc. */
lfm_status_t lfm_rpack_open(
    lfm_rpack_t           *rp,
    lfm_arena_t           *arena,
    const char            *rpack_path,
    const lfm_gguf_file_t *expected_src_gguf,
    bool                   verify_payload);

/* Check whether an open sidecar matches gguf's size and fingerprint */
bool lfm_rpack_matches_gguf(
    const lfm_rpack_t     *rp,
    const lfm_gguf_file_t *gguf);

/* Full payload + per-tensor CRC32 verification (offline audit / strict mode) */
lfm_status_t lfm_rpack_verify_payload(const lfm_rpack_t *rp);

/* O(1) lookup returning a zero-copy 64B-aligned AoSoA tensor view pointing into mmap */
const lfm_tensor_view_t *lfm_rpack_find(
    const lfm_rpack_t *rp,
    const char        *name);

/* Return mmap'd AoSoA view from .rpack if present, else fallback to raw tensor in idx */
const lfm_tensor_view_t *lfm_rpack_resolve_or_fallback(
    const lfm_rpack_t        *rp,
    const lfm_mmproj_index_t *idx,
    const char               *name);

/* Alias priority resolver returning .rpack AoSoA view when available */
const lfm_tensor_view_t *lfm_rpack_resolve_any(
    const lfm_rpack_t        *rp,
    const lfm_mmproj_index_t *idx,
    const char *const        *aliases,
    uint32_t                  n_aliases);

/* Layer-formatted resolver returning .rpack AoSoA view when available */
const lfm_tensor_view_t *lfm_rpack_resolve_layer(
    const lfm_rpack_t        *rp,
    const lfm_mmproj_index_t *idx,
    const char               *fmt,
    uint32_t                  layer_idx);

/* Production startup helper: mmaps valid sidecar immediately; if missing, stale,
 * or corrupted, atomically rebuilds it via scratch_arena and opens the new sidecar. */
lfm_status_t lfm_rpack_open_or_build(
    lfm_rpack_t              *rp,
    lfm_arena_t              *index_arena,
    lfm_arena_t              *scratch_arena,
    const char               *rpack_path,
    const lfm_gguf_file_t    *src_gguf,
    const lfm_mmproj_index_t *idx,
    bool                     *out_rebuilt);

/* Unmap and close sidecar cleanly (idempotent) */
void lfm_rpack_close(lfm_rpack_t *rp);

/* Pre-warm mapped .rpack AoSoA payload pages via MADV_WILLNEED + optional page touch */
lfm_status_t lfm_rpack_prewarm(
    const lfm_rpack_t *rp,
    bool               fault_pages,
    size_t            *out_bytes_warmed);

#ifdef __cplusplus
}
#endif

#endif /* LFM_RPACK_H */
