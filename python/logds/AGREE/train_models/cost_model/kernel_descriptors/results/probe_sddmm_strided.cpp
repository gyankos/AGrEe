// Timing of the EXISTING strided-contraction routes of einsum_at_pattern ("bh,bk->kh", contracted label b has stride H / K in X[B,H], G[B,K]):
//   Dot     = move_last (one tiled-transpose copy of each operand) + Highway dot per stored cell   (the code's rule: copy when ops sizes <= nnz*B)
//   CellVec = lane per cell, strided gather-FMA, no copies (sddmm.cellvec.dense)
// usage: probe_sddmm_strided B H K density_ppm   -> "B H K dens nnz | Dot_ns CellVec_ns" (median of 7, one process)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
using namespace logds::AGREE; using namespace logds::AGREE::coo;
int main(int, char** a) {
    const long B = atol(a[1]), H = atol(a[2]), K = atol(a[3]); const double dens = atof(a[4]) * 1e-6; std::mt19937_64 g(5);
    std::vector<float> xv(B * H), gv(B * K); for (auto& x : xv) x = float(g() % 17) * .05f - .4f; for (auto& x : gv) x = float(g() % 13) * .05f - .3f;
    NdVec X(IntShape{B, H}, xv), G(IntShape{B, K}, gv);
    const std::size_t cells = std::size_t(K) * H, nnz = std::max<std::size_t>(1, std::size_t(cells * dens)); std::vector<std::int64_t> co; std::vector<float> va;
    { std::vector<std::uint64_t> pick(cells); for (std::size_t i = 0; i < cells; ++i) pick[i] = i; for (std::size_t i = 0; i < nnz; ++i) { std::swap(pick[i], pick[i + g() % (cells - i)]); } std::sort(pick.begin(), pick.begin() + nnz);
      for (std::size_t i = 0; i < nnz; ++i) { co.push_back(pick[i] / H); co.push_back(pick[i] % H); va.push_back(1.f); } }
    const Coo P = Coo::from_triplets(Dims{K, H}, co.data(), va.data(), nnz);
    auto t = [&](PatKernel k) { std::vector<double> v; for (int r = 0; r < 7; ++r) { auto t0 = std::chrono::steady_clock::now(); NdVec o = einsum_at_pattern_kernel(k, "bh,bk->kh", {X, G}, P); v.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count()); asm volatile("" ::"r"(o.values().data()) : "memory"); } std::sort(v.begin(), v.end()); return v[3]; };
    const double d = t(PatKernel::Dot), c = t(PatKernel::CellVec); std::printf("%ld %ld %ld %.0f %zu | %.0f %.0f\n", B, H, K, dens * 1e6, nnz, d, c);
}
