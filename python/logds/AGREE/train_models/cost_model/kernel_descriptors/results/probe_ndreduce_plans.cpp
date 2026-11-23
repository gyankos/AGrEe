// Plan A: natural nest, reduction innermost (strided).  Plan B: loop interchange: [outer dims] x reduction x [inner contiguous dims], y[outer,inner] += X[outer,r,inner] (contiguous inner, vectorisable; no copy).
// For axis==3 there is no inner dim: B == A.  usage: probe_ndreduce_plans d0 d1 d2 d3 axis -> "d0 d1 d2 d3 axis | A_ns B_ns"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int, char** a) {
    long d[4]; for (int i = 0; i < 4; ++i) d[i] = atol(a[1 + i]); const int ax = atoi(a[5]); const long total = d[0] * d[1] * d[2] * d[3];
    long outer = 1, inner = 1; for (int i = 0; i < ax; ++i) outer *= d[i]; for (int i = ax + 1; i < 4; ++i) inner *= d[i]; const long red = d[ax];
    std::vector<float> X(total); for (long i = 0; i < total; ++i) X[i] = float(i & 255); std::vector<float> y(outer * inner);
    auto med = [](std::vector<double>& t) { std::sort(t.begin(), t.end()); return t[t.size() / 2]; }; std::vector<double> ta, tb;
    for (int rep = 0; rep < 7; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        for (long o = 0; o < outer; ++o) for (long i = 0; i < inner; ++i) { const float* p = X.data() + o * red * inner + i; float s = 0.f; for (long r = 0; r < red; ++r) s += p[r * inner]; y[o * inner + i] = s; }
        auto t1 = std::chrono::steady_clock::now();
        for (long o = 0; o < outer; ++o) { float* yo = y.data() + o * inner; for (long i = 0; i < inner; ++i) yo[i] = 0.f; for (long r = 0; r < red; ++r) { const float* p = X.data() + (o * red + r) * inner; for (long i = 0; i < inner; ++i) yo[i] += p[i]; } }
        auto t2 = std::chrono::steady_clock::now(); asm volatile("" ::"r"(y.data()) : "memory");
        ta.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count()); tb.push_back(std::chrono::duration<double, std::nano>(t2 - t1).count());
    }
    std::printf("%ld %ld %ld %ld %d | %.0f %.0f\n", d[0], d[1], d[2], d[3], ax, med(ta), med(tb));
}
