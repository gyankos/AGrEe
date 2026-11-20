// first-touch cost of fresh memory: malloc(bytes) (mmap above the threshold), write one float per 4 KiB page, free.  usage: probe_pagefault MB -> ns per page (median of 9)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int, char** a) {
    const size_t bytes = size_t(atof(a[1]) * 1048576), pages = bytes / 4096; std::vector<double> t;
    for (int r = 0; r < 9; ++r) { auto t0 = std::chrono::steady_clock::now(); volatile char* p = (volatile char*)std::malloc(bytes); for (size_t i = 0; i < pages; ++i) p[i * 4096] = 1; auto t1 = std::chrono::steady_clock::now(); std::free((void*)p); t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / pages); }
    std::sort(t.begin(), t.end()); std::printf("%.1f\n", t[4]);
}
