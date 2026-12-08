#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "lfm_cpu_governor.h"

#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#if defined(__linux__)
#include <sched.h>
#endif

/* --------------------------------------------------------------------------
 * Internal Helpers (Zero-Malloc Raw Sysfs Read & Unsigned Parsing)
 * -------------------------------------------------------------------------- */

static inline bool is_cpulist_ws(char c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n');
}

static bool parse_u32_bounded(const char **pp, uint32_t *out_val) {
    const char *p = *pp;
    if (*p < '0' || *p > '9') {
        return false;
    }

    uint32_t val = 0U;
    while (*p >= '0' && *p <= '9') {
        uint32_t d = (uint32_t)(*p - '0');
        if (val > 10000U) {
            return false; /* Prevents uint32_t overflow */
        }
        val = val * 10U + d;
        p++;
    }

    *pp      = p;
    *out_val = val;
    return true;
}

static bool read_sysfs_text(const char *path, char *buf, size_t cap) {
    if (!path || !buf || cap < 2U) return false;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;

    ssize_t nr = read(fd, buf, cap - 1U);
    (void)close(fd);
    if (nr <= 0) return false;

    buf[(size_t)nr] = '\0';
    return true;
}

static bool read_sysfs_u32(const char *path, uint32_t *out_val) {
    char buf[64];
    if (!read_sysfs_text(path, buf, sizeof(buf))) return false;

    const char *p = buf;
    while (is_cpulist_ws(*p)) p++;
    uint32_t v = 0U;
    if (!parse_u32_bounded(&p, &v)) return false;

    *out_val = v;
    return true;
}

static inline void cpu_mask_or_inplace(lfm_cpu_mask_t *dst, const lfm_cpu_mask_t *src) {
    for (uint32_t i = 0U; i < LFM_CPU_MASK_WORDS; ++i) {
        dst->bits[i] |= src->bits[i];
    }
}

/* --------------------------------------------------------------------------
 * 1. Linux Sysfs cpulist Parser ("0,4", "0-3,8-11", " 2 , 6 \n")
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_cpu_gov_parse_cpulist(const char *list_str, lfm_cpu_mask_t *out_mask) {
    if (!list_str || !out_mask) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_cpu_mask_zero(out_mask);

    const char *p = list_str;
    while (is_cpulist_ws(*p)) p++;
    if (*p == '\0') {
        return LFM_AUDIO_ERR_FORMAT;
    }

    bool any_set = false;
    for (;;) {
        uint32_t lo = 0U;
        if (!parse_u32_bounded(&p, &lo) || lo >= LFM_CPU_MAX_LOGICAL) {
            lfm_cpu_mask_zero(out_mask);
            return LFM_AUDIO_ERR_FORMAT;
        }

        uint32_t hi = lo;
        if (*p == '-') {
            p++;
            if (!parse_u32_bounded(&p, &hi) || hi >= LFM_CPU_MAX_LOGICAL || hi < lo) {
                lfm_cpu_mask_zero(out_mask);
                return LFM_AUDIO_ERR_FORMAT;
            }
        }

        for (uint32_t c = lo; c <= hi; ++c) {
            lfm_cpu_mask_set(out_mask, c);
            any_set = true;
        }

        while (is_cpulist_ws(*p)) p++;
        if (*p == '\0') {
            break;
        }
        if (*p != ',') {
            lfm_cpu_mask_zero(out_mask);
            return LFM_AUDIO_ERR_FORMAT;
        }
        p++;
        while (is_cpulist_ws(*p)) p++;
        if (*p == '\0') {
            lfm_cpu_mask_zero(out_mask);
            return LFM_AUDIO_ERR_FORMAT;
        }
    }

    return any_set ? LFM_AUDIO_OK : LFM_AUDIO_ERR_FORMAT;
}

/* --------------------------------------------------------------------------
 * 2. Pure Physical-Core Deduplication & Hard N-1 Policy Builder
 * -------------------------------------------------------------------------- */

typedef struct {
    uint32_t       primary_id;
    uint32_t       capacity;
    lfm_cpu_mask_t siblings;
} phys_core_rec_t;

lfm_status_t lfm_cpu_gov_build(lfm_cpu_governor_t         *gov,
                               const lfm_cpu_topo_entry_t *entries,
                               uint32_t                    n_entries) {
    if (!gov || !entries || n_entries == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    memset(gov, 0, sizeof(*gov));

    phys_core_rec_t phys[LFM_CPU_MAX_CORES];
    uint32_t        n_phys = 0U;
    lfm_cpu_mask_t  seen_logical;
    lfm_cpu_mask_zero(&seen_logical);

    /* Deduplicate logical CPUs into physical-core equivalence classes */
    for (uint32_t i = 0U; i < n_entries; ++i) {
        uint32_t id = entries[i].logical_id;
        if (id >= LFM_CPU_MAX_LOGICAL) {
            return LFM_AUDIO_ERR_INVAL;
        }

        lfm_cpu_mask_set(&seen_logical, id);

        uint32_t cap = (entries[i].capacity > 0U) ? entries[i].capacity : 1024U;
        lfm_cpu_mask_t eff_sib = entries[i].core_siblings;
        lfm_cpu_mask_set(&eff_sib, id);

        /* Merge into existing physical core if sibling masks intersect */
        int found = -1;
        for (uint32_t p = 0U; p < n_phys; ++p) {
            if (lfm_cpu_mask_intersects(&phys[p].siblings, &eff_sib)) {
                found = (int)p;
                break;
            }
        }

        if (found >= 0) {
            phys_core_rec_t *rec = &phys[found];
            if (id < rec->primary_id) rec->primary_id = id;
            if (cap > rec->capacity)  rec->capacity   = cap;
            cpu_mask_or_inplace(&rec->siblings, &eff_sib);
        } else if (n_phys < LFM_CPU_MAX_CORES) {
            phys[n_phys].primary_id = id;
            phys[n_phys].capacity   = cap;
            phys[n_phys].siblings   = eff_sib;
            n_phys++;
        }
    }

    if (n_phys == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    uint32_t min_cap = UINT32_MAX;
    uint32_t max_cap = 0U;
    for (uint32_t p = 0U; p < n_phys; ++p) {
        if (phys[p].capacity < min_cap) min_cap = phys[p].capacity;
        if (phys[p].capacity > max_cap) max_cap = phys[p].capacity;
    }

    gov->n_logical_avail  = lfm_cpu_mask_count(&seen_logical);
    gov->n_phys_cores     = n_phys;
    gov->is_heterogeneous = (n_phys > 1U && max_cap > min_cap);

    if (n_phys == 1U) {
        gov->max_compute_cores    = 1U;
        gov->has_reserved_os_core = false;
        gov->reserved_os_core     = 0U;
        lfm_cpu_mask_zero(&gov->reserved_sibling_mask);
        gov->compute_cores[0]     = phys[0].primary_id;
        lfm_cpu_mask_set(&gov->compute_logical_mask, phys[0].primary_id);
        return LFM_AUDIO_OK;
    }

    /* Unified OS-core selection: minimum capacity, tie-broken by lowest primary_id.
     * - Homogeneous CPUs (equal capacity): reserves physical Core 0 + all SMT siblings.
     * - Heterogeneous big.LITTLE (Android): reserves lowest-ID Little core for OS/UI/IRQ. */
    uint32_t res_idx = 0U;
    for (uint32_t p = 1U; p < n_phys; ++p) {
        if (phys[p].capacity < phys[res_idx].capacity ||
            (phys[p].capacity == phys[res_idx].capacity &&
             phys[p].primary_id < phys[res_idx].primary_id)) {
            res_idx = p;
        }
    }

    gov->has_reserved_os_core  = true;
    gov->reserved_os_core      = phys[res_idx].primary_id;
    gov->reserved_sibling_mask = phys[res_idx].siblings;

    /* Collect remaining N_phys - 1 compute cores */
    phys_core_rec_t comp[LFM_CPU_MAX_CORES];
    uint32_t        n_comp = 0U;
    for (uint32_t p = 0U; p < n_phys; ++p) {
        if (p == res_idx) continue;
        comp[n_comp++] = phys[p];
    }

    /* Sort compute cores: descending by capacity (Prime -> Big -> Little),
     * then ascending by primary_id (deterministic {1, 2, 3} on homogeneous 4-core). */
    for (uint32_t i = 1U; i < n_comp; ++i) {
        phys_core_rec_t key = comp[i];
        uint32_t j = i;
        while (j > 0U &&
               (comp[j - 1U].capacity < key.capacity ||
                (comp[j - 1U].capacity == key.capacity &&
                 comp[j - 1U].primary_id > key.primary_id))) {
            comp[j] = comp[j - 1U];
            j--;
        }
        comp[j] = key;
    }

    gov->max_compute_cores = n_comp;
    lfm_cpu_mask_zero(&gov->compute_logical_mask);
    for (uint32_t i = 0U; i < n_comp; ++i) {
        gov->compute_cores[i] = comp[i].primary_id;
        lfm_cpu_mask_set(&gov->compute_logical_mask, comp[i].primary_id);
    }

    return LFM_AUDIO_OK;
}

/* --------------------------------------------------------------------------
 * 3. Zero-Malloc Sysfs Discovery (core_cpus_list -> thread_siblings_list)
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_cpu_gov_discover_sysfs(lfm_cpu_governor_t   *gov,
                                        const char           *sysfs_cpu_dir,
                                        const lfm_cpu_mask_t *allowed_mask) {
    if (!gov || !sysfs_cpu_dir || !allowed_mask || lfm_cpu_mask_count(allowed_mask) == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_cpu_topo_entry_t entries[LFM_CPU_MAX_LOGICAL];
    uint32_t             n_entries = 0U;
    char                 path[256];
    char                 text[128];

    for (uint32_t c = 0U; c < LFM_CPU_MAX_LOGICAL; ++c) {
        if (!lfm_cpu_mask_test(allowed_mask, c)) continue;

        lfm_cpu_topo_entry_t *e = &entries[n_entries];
        e->logical_id = c;
        e->capacity   = 1024U;
        lfm_cpu_mask_zero(&e->core_siblings);
        lfm_cpu_mask_set(&e->core_siblings, c);

        int plen = snprintf(path, sizeof(path), "%s/cpu%u/cpu_capacity", sysfs_cpu_dir, c);
        if (plen > 0 && (size_t)plen < sizeof(path)) {
            uint32_t parsed_cap = 0U;
            if (read_sysfs_u32(path, &parsed_cap) && parsed_cap > 0U) {
                e->capacity = parsed_cap;
            }
        }

        /* Prefer Linux 5.3+ core_cpus_list; fall back to legacy thread_siblings_list */
        bool got_sibs = false;
        plen = snprintf(path, sizeof(path), "%s/cpu%u/topology/core_cpus_list", sysfs_cpu_dir, c);
        if (plen > 0 && (size_t)plen < sizeof(path) && read_sysfs_text(path, text, sizeof(text))) {
            lfm_cpu_mask_t parsed;
            if (lfm_cpu_gov_parse_cpulist(text, &parsed) == LFM_AUDIO_OK) {
                e->core_siblings = parsed;
                got_sibs         = true;
            }
        }
        if (!got_sibs) {
            plen = snprintf(path, sizeof(path),
                            "%s/cpu%u/topology/thread_siblings_list", sysfs_cpu_dir, c);
            if (plen > 0 && (size_t)plen < sizeof(path) &&
                read_sysfs_text(path, text, sizeof(text))) {
                lfm_cpu_mask_t parsed;
                if (lfm_cpu_gov_parse_cpulist(text, &parsed) == LFM_AUDIO_OK) {
                    e->core_siblings = parsed;
                }
            }
        }

        lfm_cpu_mask_set(&e->core_siblings, c);
        n_entries++;
    }

    return lfm_cpu_gov_build(gov, entries, n_entries);
}

/* --------------------------------------------------------------------------
 * 4. Live Host Discovery, Clamping & Thread Affinity Enforcement
 * -------------------------------------------------------------------------- */

lfm_status_t lfm_cpu_gov_discover(lfm_cpu_governor_t *gov) {
    if (!gov) {
        return LFM_AUDIO_ERR_INVAL;
    }

    lfm_cpu_mask_t allowed;
    lfm_cpu_mask_zero(&allowed);

#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        uint32_t lim = (CPU_SETSIZE < (int)LFM_CPU_MAX_LOGICAL)
                           ? (uint32_t)CPU_SETSIZE
                           : LFM_CPU_MAX_LOGICAL;
        for (uint32_t c = 0U; c < lim; ++c) {
            if (CPU_ISSET(c, &set)) {
                lfm_cpu_mask_set(&allowed, c);
            }
        }
    }
#endif

    if (lfm_cpu_mask_count(&allowed) == 0U) {
        long onln = sysconf(_SC_NPROCESSORS_ONLN);
        uint32_t n = (onln > 0L) ? (uint32_t)onln : 1U;
        if (n > LFM_CPU_MAX_LOGICAL) n = LFM_CPU_MAX_LOGICAL;
        for (uint32_t c = 0U; c < n; ++c) {
            lfm_cpu_mask_set(&allowed, c);
        }
    }

    return lfm_cpu_gov_discover_sysfs(gov, "/sys/devices/system/cpu", &allowed);
}

uint32_t lfm_cpu_gov_clamp_threads(const lfm_cpu_governor_t *gov, uint32_t requested) {
    if (!gov || gov->max_compute_cores == 0U) {
        return 1U;
    }
    if (requested == 0U || requested > gov->max_compute_cores) {
        return gov->max_compute_cores;
    }
    return requested;
}

lfm_status_t lfm_cpu_gov_pin_compute_slot(const lfm_cpu_governor_t *gov, uint32_t slot_idx) {
    if (!gov || gov->max_compute_cores == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

#if defined(__linux__)
    uint32_t core_id = gov->compute_cores[slot_idx % gov->max_compute_cores];
    if (core_id >= (uint32_t)CPU_SETSIZE) {
        return LFM_AUDIO_ERR_INVAL;
    }

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);

    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        return LFM_AUDIO_ERR_IO;
    }
    return LFM_AUDIO_OK;
#else
    (void)slot_idx;
    return LFM_AUDIO_OK;
#endif
}

lfm_status_t lfm_cpu_gov_confine_current_thread(const lfm_cpu_governor_t *gov) {
    if (!gov || gov->max_compute_cores == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }

#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    uint32_t lim = (CPU_SETSIZE < (int)LFM_CPU_MAX_LOGICAL)
                       ? (uint32_t)CPU_SETSIZE
                       : LFM_CPU_MAX_LOGICAL;
    uint32_t count = 0U;
    for (uint32_t c = 0U; c < lim; ++c) {
        if (lfm_cpu_mask_test(&gov->compute_logical_mask, c)) {
            CPU_SET(c, &set);
            count++;
        }
    }
    if (count == 0U) {
        return LFM_AUDIO_ERR_INVAL;
    }
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        return LFM_AUDIO_ERR_IO;
    }
    return LFM_AUDIO_OK;
#else
    return LFM_AUDIO_OK;
#endif
}
