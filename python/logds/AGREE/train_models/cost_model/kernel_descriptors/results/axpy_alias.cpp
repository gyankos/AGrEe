#include <hwy/highway.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
namespace hn = hwy::HWY_NAMESPACE;
__attribute__((noinline)) void Axpy(float* HWY_RESTRICT y, const float* HWY_RESTRICT x, float v, size_t N) {
    const hn::ScalableTag<float> d; const size_t L = hn::Lanes(d); const auto vv = hn::Set(d, v); size_t n = 0;
    for (; n + L <= N; n += L) hn::StoreU(hn::MulAdd(vv, hn::LoadU(d, x + n), hn::LoadU(d, y + n)), d, y + n);
}
int main() {
    const size_t N = 1024, R = 200000; std::vector<char> raw(1 << 20);
    char* base = (char*)(((size_t)raw.data() + 4095) & ~size_t(4095));
    printf("y - x offset (bytes, x at base):  ns/call  ns/vec(16 lanes)\n");
    for (size_t off : {size_t(8192), size_t(8192 + 16), size_t(8192 + 64), size_t(8192 + 128), size_t(8192 + 1024), size_t(8192 + 2048), size_t(12288 + 32), size_t(16384 + 4096 * 0 + 576)}) {
        float* x = (float*)base; float* y = (float*)(base + off); for (size_t i = 0; i < N; ++i) { x[i] = 1; y[i] = 0; }
        double best = 1e30;
        for (int t = 0; t < 7; ++t) { auto t0 = std::chrono::steady_clock::now(); for (size_t r = 0; r < R; ++r) Axpy(y, x, 1e-3f, N); auto t1 = std::chrono::steady_clock::now(); best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / R); }
        printf("  %6zu (mod 4096 = %4zu): %7.2f  %.3f\n", off, off % 4096, best, best / (N / 16));
    }
}
