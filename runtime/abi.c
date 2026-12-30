#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
uint64_t corpuscle_clock(void) { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
uint64_t corpuscle_frequency(void) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f.QuadPart; }
#else
#include <time.h>
uint64_t corpuscle_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
uint64_t corpuscle_frequency(void) { return 1000000000; }
#endif

// Keep void** and its aligned pointees together, independent of the borrowed slice.
uint64_t corpuscle_params(const uint64_t *values, size_t n) {
    if (n > SIZE_MAX / (sizeof(void *) + sizeof(uint64_t))) return 0;
    void **argv = malloc(n * (sizeof(void *) + sizeof(uint64_t)));
    if (!argv) return 0;
    uint64_t *slots = (uint64_t *)(argv + n);
    for (size_t i = 0; i < n; ++i) {
        slots[i] = values[i];
        argv[i] = &slots[i];
    }
    return (uintptr_t)argv;
}
void corpuscle_release(uint64_t p) { free((void *)(uintptr_t)p); }
