#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

extern void *__real_malloc(size_t size);
extern void *__real_calloc(size_t nmemb, size_t size);
extern void *__real_realloc(void *ptr, size_t size);
extern void  __real_free(void *ptr);

static _Atomic int      g_guard_armed = 0;
static _Atomic uint64_t g_alloc_hits  = 0;

void tdd_nomalloc_arm(void) {
    atomic_store_explicit(&g_alloc_hits, 0, memory_order_release);
    atomic_store_explicit(&g_guard_armed, 1, memory_order_release);
}

uint64_t tdd_nomalloc_disarm_and_count(void) {
    atomic_store_explicit(&g_guard_armed, 0, memory_order_release);
    return atomic_load_explicit(&g_alloc_hits, memory_order_acquire);
}

void *__wrap_malloc(size_t size) {
    if (atomic_load_explicit(&g_guard_armed, memory_order_acquire)) {
        atomic_fetch_add_explicit(&g_alloc_hits, 1, memory_order_relaxed);
    }
    return __real_malloc(size);
}

void *__wrap_calloc(size_t nmemb, size_t size) {
    if (atomic_load_explicit(&g_guard_armed, memory_order_acquire)) {
        atomic_fetch_add_explicit(&g_alloc_hits, 1, memory_order_relaxed);
    }
    return __real_calloc(nmemb, size);
}

void *__wrap_realloc(void *ptr, size_t size) {
    if (atomic_load_explicit(&g_guard_armed, memory_order_acquire)) {
        atomic_fetch_add_explicit(&g_alloc_hits, 1, memory_order_relaxed);
    }
    return __real_realloc(ptr, size);
}

void __wrap_free(void *ptr) {
    if (ptr && atomic_load_explicit(&g_guard_armed, memory_order_acquire)) {
        atomic_fetch_add_explicit(&g_alloc_hits, 1, memory_order_relaxed);
    }
    __real_free(ptr);
}
