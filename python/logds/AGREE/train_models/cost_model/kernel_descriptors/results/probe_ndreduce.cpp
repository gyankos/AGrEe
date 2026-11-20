// Dense n-D reduction y[rest] = sum over `axis` of X[d0,d1,d2,d3] (float, row-major), natural loop nest: output indices outer (row-major), reduction INNER (stride of that axis). One process per case.
// usage: probe_ndreduce d0 d1 d2 d3 axis  -> "d0 d1 d2 d3 axis | ns"  (median of 7 runs)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int, char** a) {
    long d[4]; for (int i = 0; i < 4; ++i) d[i] = atol(a[1 + i]); const int ax = atoi(a[5]);
    long st[4] = {d[1] * d[2] * d[3], d[2] * d[3], d[3], 1}; const long total = d[0] * d[1] * d[2] * d[3];
    std::vector<float> X(total); for (long i = 0; i < total; ++i) X[i] = float(i & 255); const long red = d[ax], rs = st[ax];
    int o[3], n = 0; for (int i = 0; i < 4; ++i) if (i != ax) o[n++] = i; std::vector<float> y(total / red);
    std::vector<double> t;
    for (int rep = 0; rep < 7; ++rep) {
        auto t0 = std::chrono::steady_clock::now(); long yi = 0;
        for (long i = 0; i < d[o[0]]; ++i) for (long j = 0; j < d[o[1]]; ++j) for (long k = 0; k < d[o[2]]; ++k) {
            const float* p = X.data() + i * st[o[0]] + j * st[o[1]] + k * st[o[2]]; float s = 0.f; for (long r = 0; r < red; ++r) s += p[r * rs]; y[yi++] = s; }
        t.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count()); asm volatile("" ::"r"(y.data()) : "memory");
    }
    std::sort(t.begin(), t.end()); std::printf("%ld %ld %ld %ld %d | %.0f\n", d[0], d[1], d[2], d[3], ax, t[3]);
}
