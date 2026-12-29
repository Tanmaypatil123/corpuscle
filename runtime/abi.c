#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
uint64_t hg_clock(void) { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
uint64_t hg_frequency(void) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f.QuadPart; }
#else
#include <time.h>
uint64_t hg_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
uint64_t hg_frequency(void) { return 1000000000; }
#endif

// CUDA takes a void** whose entries must point to stable values during each call.
// Allocate once per problem size. All CUDA calls (including launch) are in Blood.
typedef struct {
    void *argv[4];
    uint64_t a, b, out;
    int32_t n;
} Params;

uint64_t hg_params(uint64_t a, uint64_t b, uint64_t out, int32_t n) {
    Params *p = malloc(sizeof(*p));
    if (!p) return 0;
    p->a = a; p->b = b; p->out = out; p->n = n;
    p->argv[0] = &p->a; p->argv[1] = &p->b;
    p->argv[2] = &p->out; p->argv[3] = &p->n;
    return (uintptr_t)p;
}
void hg_release(uint64_t p) { free((void *)(uintptr_t)p); }
