#ifndef LFM_CPU_GOVERNOR_H
#define LFM_CPU_GOVERNOR_H

#include "lfm_audio_common.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM_CPU_MAX_LOGICAL 256U
#define LFM_CPU_MASK_WORDS  (LFM_CPU_MAX_LOGICAL / 64U)
#define LFM_CPU_MAX_CORES   128U

typedef struct {
    uint64_t bits[LFM_CPU_MASK_WORDS];
} lfm_cpu_mask_t;

typedef struct {
    uint32_t       logical_id;
    uint32_t       capacity;       /* sysfs cpu_capacity or default 1024 */
    lfm_cpu_mask_t core_siblings;  /* thread_siblings_list bitmask */
} lfm_cpu_topo_entry_t;

typedef struct {
    uint32_t       n_logical_avail;
    uint32_t       n_phys_cores;
    uint32_t       max_compute_cores;
    uint32_t       reserved_os_core;
    bool           has_reserved_os_core;
    bool           is_heterogeneous;
    uint32_t       compute_cores[LFM_CPU_MAX_CORES];
    lfm_cpu_mask_t reserved_sibling_mask;
    lfm_cpu_mask_t compute_logical_mask;
} lfm_cpu_governor_t;

static inline void lfm_cpu_mask_zero(lfm_cpu_mask_t *m) {
    if (!m) return;
    for (uint32_t i = 0U; i < LFM_CPU_MASK_WORDS; ++i) {
        m->bits[i] = 0ULL;
    }
}

static inline void lfm_cpu_mask_set(lfm_cpu_mask_t *m, uint32_t cpu) {
    if (!m || cpu >= LFM_CPU_MAX_LOGICAL) return;
    m->bits[cpu >> 6] |= (1ULL << (cpu & 63U));
}

static inline bool lfm_cpu_mask_test(const lfm_cpu_mask_t *m, uint32_t cpu) {
    if (!m || cpu >= LFM_CPU_MAX_LOGICAL) return false;
    return (m->bits[cpu >> 6] & (1ULL << (cpu & 63U))) != 0ULL;
}

static inline bool lfm_cpu_mask_intersects(const lfm_cpu_mask_t *a, const lfm_cpu_mask_t *b) {
    if (!a || !b) return false;
    for (uint32_t i = 0U; i < LFM_CPU_MASK_WORDS; ++i) {
        if ((a->bits[i] & b->bits[i]) != 0ULL) return true;
    }
    return false;
}

static inline uint32_t lfm_cpu_mask_count(const lfm_cpu_mask_t *m) {
    if (!m) return 0U;
    uint32_t cnt = 0U;
    for (uint32_t i = 0U; i < LFM_CPU_MASK_WORDS; ++i) {
        uint64_t v = m->bits[i];
        while (v != 0ULL) {
            v &= (v - 1ULL);
            ++cnt;
        }
    }
    return cnt;
}

lfm_status_t lfm_cpu_gov_parse_cpulist(const char *list_str, lfm_cpu_mask_t *out_mask);
lfm_status_t lfm_cpu_gov_build(lfm_cpu_governor_t *gov,
                               const lfm_cpu_topo_entry_t *entries,
                               uint32_t n_entries);
lfm_status_t lfm_cpu_gov_discover_sysfs(lfm_cpu_governor_t *gov,
                                        const char *sysfs_cpu_dir,
                                        const lfm_cpu_mask_t *allowed_mask);
lfm_status_t lfm_cpu_gov_discover(lfm_cpu_governor_t *gov);
uint32_t     lfm_cpu_gov_clamp_threads(const lfm_cpu_governor_t *gov, uint32_t requested);
lfm_status_t lfm_cpu_gov_pin_compute_slot(const lfm_cpu_governor_t *gov, uint32_t slot_idx);
lfm_status_t lfm_cpu_gov_confine_current_thread(const lfm_cpu_governor_t *gov);

#ifdef __cplusplus
}
#endif

#endif /* LFM_CPU_GOVERNOR_H */
