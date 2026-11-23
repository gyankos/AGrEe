// Clone of sddmm.cpp move_last (16x16-tile transpose of every [L,Bq] slab: dst[q*L+l] = src[l*Bq+q]) timed in two ways, library flags (-O3, no -march):
//   warm   : destination pre-allocated and already touched (pure copy cost)
//   fresh  : destination aligned_alloc'd (64 B) inside the timed region and freed after, like NdVec::uninitialised (adds the first-touch cost)
// usage: probe_move_last A L Bq -> "A L Bq | warm_ns fresh_ns" (median of 9, one process)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
static void mv(const float* in, float* o, size_t A, size_t L, size_t Bq) {
    constexpr size_t T = 16;
    for (size_t a = 0; a < A; ++a) { const float* src = in + a * L * Bq; float* dst = o + a * L * Bq;
        for (size_t l0 = 0; l0 < L; l0 += T) for (size_t q0 = 0; q0 < Bq; q0 += T) { const size_t l1 = std::min(L, l0 + T), q1 = std::min(Bq, q0 + T);
            for (size_t l = l0; l < l1; ++l) for (size_t q = q0; q < q1; ++q) dst[q * L + l] = src[l * Bq + q]; } }
}
int main(int, char** a) {
    const size_t A = atol(a[1]), L = atol(a[2]), Bq = atol(a[3]), n = A * L * Bq, bytes = (n * 4 + 63) / 64 * 64;
    std::vector<float> src(n); for (size_t i = 0; i < n; ++i) src[i] = float(i & 255); float* warm = (float*)std::aligned_alloc(64, bytes); for (size_t i = 0; i < n; ++i) warm[i] = 0.f;
    auto med = [](std::vector<double>& t) { std::sort(t.begin(), t.end()); return t[t.size() / 2]; }; std::vector<double> tw, tf;
    for (int r = 0; r < 9; ++r) {
        auto t0 = std::chrono::steady_clock::now(); mv(src.data(), warm, A, L, Bq); auto t1 = std::chrono::steady_clock::now();
        float* f = (float*)std::aligned_alloc(64, bytes); mv(src.data(), f, A, L, Bq); asm volatile("" ::"r"(f) : "memory"); std::free(f); auto t2 = std::chrono::steady_clock::now();
        tw.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count()); tf.push_back(std::chrono::duration<double, std::nano>(t2 - t1).count());
    }
    std::printf("%zu %zu %zu | %.0f %.0f\n", A, L, Bq, med(tw), med(tf));
}
