#ifndef LFM_TDD_HARNESS_H
#define LFM_TDD_HARNESS_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int g_tdd_tests_run    = 0;
static int g_tdd_tests_failed = 0;
static int g_tdd_cur_failed   = 0;

/* Zero-malloc runtime trap hooks (defined in nomalloc_guard.c or stubbed) */
#ifdef LFM_NOMALLOC_STUB
static inline void tdd_nomalloc_arm(void) {}
static inline uint64_t tdd_nomalloc_disarm_and_count(void) { return 0; }
#else
void     tdd_nomalloc_arm(void);
uint64_t tdd_nomalloc_disarm_and_count(void);
#endif

#define TDD_TEST(name) static void name(void)

#define TDD_RUN(fn) do {                                                \
    g_tdd_tests_run++;                                                  \
    g_tdd_cur_failed = 0;                                               \
    fn();                                                               \
    if (g_tdd_cur_failed) {                                             \
        g_tdd_tests_failed++;                                           \
        fprintf(stderr, "  [RED ] %s\n", #fn);                          \
    } else {                                                            \
        fprintf(stdout, "  [PASS] %s\n", #fn);                          \
    }                                                                   \
} while (0)

#define TDD_FAIL(fmt, ...) do {                                         \
    fprintf(stderr, "    FAIL %s:%d: " fmt "\n",                        \
            __FILE__, __LINE__, ##__VA_ARGS__);                         \
    g_tdd_cur_failed = 1;                                               \
    return;                                                             \
} while (0)

#define TDD_ASSERT(cond) do {                                           \
    if (!(cond)) { TDD_FAIL("assertion failed: %s", #cond); }           \
} while (0)

#define TDD_ASSERT_EQ_INT(a, b) do {                                    \
    long long _va = (long long)(a), _vb = (long long)(b);               \
    if (_va != _vb) {                                                   \
        TDD_FAIL("%s (%lld) != %s (%lld)", #a, _va, #b, _vb);           \
    }                                                                   \
} while (0)

#define TDD_ASSERT_NEAR(a, b, tol) do {                                 \
    double _da = (double)(a), _db = (double)(b);                        \
    double _diff = fabs(_da - _db);                                     \
    if (isnan(_da) || isnan(_db) || _diff > (double)(tol)) {            \
        TDD_FAIL("|%s (%.8g) - %s (%.8g)| = %.8g > tol %.8g",           \
                 #a, _da, #b, _db, _diff, (double)(tol));               \
    }                                                                   \
} while (0)

static inline float tdd_max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || d > mx) mx = d;
    }
    return mx;
}

static inline double tdd_cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static inline double tdd_snr_db(const float *ref, const float *est, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i];
        double e = r - (double)est[i];
        sig += r * r;
        err += e * e;
    }
    if (err == 0.0) return 200.0;
    if (sig == 0.0) return -200.0;
    return 10.0 * log10(sig / err);
}

static inline bool tdd_load_f32_bin(const char *path, float *dst, size_t count) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    size_t got = fread(dst, sizeof(float), count, f);
    fclose(f);
    return got == count;
}

static inline int tdd_summary(const char *suite) {
    fprintf(stdout, "[%s] %d/%d passed (%d RED)\n",
            suite, g_tdd_tests_run - g_tdd_tests_failed,
            g_tdd_tests_run, g_tdd_tests_failed);
    return g_tdd_tests_failed == 0 ? 0 : 1;
}

#endif /* LFM_TDD_HARNESS_H */
