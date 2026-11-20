// Gustavson multiply (numeric pass, Stats::numeric_ms) in the user's three regimes. args: M K N ra rb
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
using namespace logds::AGREE::coo;
static Coo mk(int64_t R, int64_t C, int64_t per, unsigned seed) {
    std::mt19937_64 g(seed); std::vector<std::uint64_t> k; std::vector<float> v; k.reserve(R * per);
    std::vector<std::uint64_t> row(per);
    for (int64_t r = 0; r < R; ++r) { for (auto& x : row) x = g() % C; std::sort(row.begin(), row.end()); row.erase(std::unique(row.begin(), row.end()), row.end()); for (auto c : row) { k.push_back(r * C + c); v.push_back(1.f); } row.resize(per); }
    return Coo::from_sorted_unique(Dims{R, C}, k, v);
}
int main(int, char** a) {
    int64_t M = atoll(a[1]), K = atoll(a[2]), N = atoll(a[3]), ra = atoll(a[4]), rb = atoll(a[5]);
    Coo A = mk(M, K, ra, 1), B = mk(K, N, rb, 2); spgemm::Stats st; Coo out; std::vector<double> t, s;
    spgemm::multiply(A, M, K, B, N, out, true, &st);   // warm: builds the CSR caches
    for (int i = 0; i < 7; ++i) { spgemm::Stats x; Coo o; spgemm::multiply(A, M, K, B, N, o, true, &x); t.push_back(x.numeric_ms); s.push_back(x.symbolic_ms); }
    std::sort(t.begin(), t.end()); std::sort(s.begin(), s.end());
    spgemm::Stats an; spgemm::analyse(A, M, K, B, N, an);
    double num = t[3] * 1e6;
    std::printf("M=%ld K=%ld N=%ld ra=%ld rb=%ld | nnzA=%zu nnzB=%zu flops=%.0f nnzC=%zu | numeric %.0f ns (%.2f ns/flop, %.1f ns/start, %.1f ns/Cnnz) symbolic %.0f ns\n", M, K, N, ra, rb, A.nnz(), B.nnz(), an.flops, out.nnz(), num, num / an.flops, num / A.nnz(), num / out.nnz(), s[3] * 1e6);
}
