#include <chrono>
#include <cstdio>
#include <vector>
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
using namespace logds::AGREE;
int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 10000;
    NdVec a({n}), b({n});
    for (int i = 0; i < n; ++i) { a.values()[i] = 1.0f + i % 7; b.values()[i] = 0.5f + i % 5; }
    for (int rep = 0; rep < 3; ++rep) {
        auto t = std::chrono::steady_clock::now();
        NdVec y = NdVec::einsum("a,b->ab", {a, b}, 0u);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        std::printf("n=%d cells=%.3g dense einsum a,b->ab: %.1f ms = %.2f ns/cell (y[1]=%g)\n", n, double(n) * n, ms, ms * 1e6 / (double(n) * n), y.values()[1]);
    }
}
