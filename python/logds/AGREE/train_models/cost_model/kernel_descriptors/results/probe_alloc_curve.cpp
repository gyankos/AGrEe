// Fresh output buffer cost curve T_alloc(bytes): allocate, write 1 byte per 4 KiB page (first touch), free.  Three allocators so the artefact is visible:
//   malloc   default glibc (the dynamic mmap threshold grows after the first free of an mmapped chunk: later iterations reuse the heap and never fault -> under-measures)
//   malloc_fixed  mallopt(M_MMAP_THRESHOLD, 64 KiB) + M_TRIM_THRESHOLD small: every block above 64 KiB is a fresh mmap and returned to the OS on free
//   mmap     mmap/munmap directly
// usage: probe_alloc_curve mode bytes -> median ns of 21 trials (cold-process: the first trial is dropped)
#include <malloc.h>
#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int, char** a) {
    const char* mode = a[1]; const size_t bytes = size_t(atof(a[2])); if (!strcmp(mode, "malloc_fixed")) { mallopt(M_MMAP_THRESHOLD, 65536); mallopt(M_TRIM_THRESHOLD, 65536); }
    std::vector<double> t;
    for (int r = 0; r < 21; ++r) {
        auto t0 = std::chrono::steady_clock::now(); volatile unsigned char* p;
        if (!strcmp(mode, "mmap")) p = (volatile unsigned char*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); else p = (volatile unsigned char*)std::malloc(bytes);
        for (size_t off = 0; off < bytes; off += 4096) p[off] = 1;
        if (!strcmp(mode, "mmap")) munmap((void*)p, bytes); else std::free((void*)p);
        auto t1 = std::chrono::steady_clock::now(); if (r) t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end()); std::printf("%s %zu %.0f\n", mode, bytes, t[t.size() / 2]);
}
