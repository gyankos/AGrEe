// cost_probe.cpp - feature vectors of the einsum cost model. The model is linear in its eight constants (mac, copy, scan, node_sparse, node_dense, inner,
// seek, term), so evaluating it with the constants set to the unit vectors gives, per workload and density, the coefficient of every constant for the sparse
// (multiway CSF join) estimate and for the dense (GEMM plan) estimate. python/logds/AGREE/train_models/cost_model/fit_cost.py fits the constants to measured times.
//   cost_probe [--scale 1] > features.csv        columns: workload,density,kind,f_mac,...,f_term
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <sstream>
#include <random>
#include <string>
#include <vector>

#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"

using namespace logds::AGREE;

int main(int argc, char** argv) {
    double scale = 1.0;
    bool measure = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--scale") scale = std::stod(argv[++i]);
        else if (std::string(argv[i]) == "--measure-extract") measure = true;
    }
    if (measure) {  // ns per element of the dense -> COO extraction (what the dense strategy pays to hand back a COO result)
        std::mt19937 g(1);
        std::uniform_real_distribution<float> U(0.f, 1.f);
        const std::size_t n = 1u << 26;   // 6.7e7 cells: beyond the last-level cache, as the large results are
        for (double d : {0.9, 0.5, 0.25, 0.1, 0.05, 0.01, 0.001}) {
            std::vector<float> x(n);
            for (auto& v : x) v = U(g) < d ? 1.f : 0.f;
            double best = 1e30;
            for (int r = 0; r < 7; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                auto c = coo::Coo::from_dense(x.data(), {static_cast<std::int64_t>(n)});
                best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / static_cast<double>(n));
                if (c.nnz() == 0) std::puts("");
            }
            std::printf("extract density %g: %.3f ns/element\n", d, best);
        }
        return 0;
    }
    auto sc = [&](std::int64_t v) { return std::max<std::int64_t>(2, static_cast<std::int64_t>(v * scale + 0.5)); };
    struct W { const char* name; const char* eq; std::vector<std::string> lab; const char* roles; std::vector<std::pair<char, std::int64_t>> size; };
    const std::vector<W> ws = {
        {"matmul", "bi,ij->bj", {"bi", "ij"}, "DP", {{'b', sc(2048)}, {'i', sc(512)}, {'j', sc(256)}}},
        {"batched", "bij,bjk->bik", {"bij", "bjk"}, "DP", {{'b', sc(32)}, {'i', 64}, {'j', 64}, {'k', 64}}},
        {"chain3", "bi,ia,ac->bc", {"bi", "ia", "ac"}, "DPP", {{'b', sc(1024)}, {'i', sc(512)}, {'a', 64}, {'c', 64}}},
        {"star", "sa,sb,sc->s", {"sa", "sb", "sc"}, "DSS", {{'s', sc(4096)}, {'a', 64}, {'b', 64}, {'c', 64}}},
        {"triangle", "ij,jk,ki->", {"ij", "jk", "ki"}, "SSS", {{'i', sc(500)}, {'j', sc(500)}, {'k', sc(500)}}},
        {"mttkrp", "ijk,jr,kr->ir", {"ijk", "jr", "kr"}, "DPP", {{'i', sc(128)}, {'j', sc(128)}, {'k', sc(128)}, {'r', 32}}},
        {"ttm", "abc,cd->abd", {"abc", "cd"}, "DP", {{'a', sc(96)}, {'b', sc(96)}, {'c', sc(96)}, {'d', 32}}},
        {"outer2", "ab,cd->abcd", {"ab", "cd"}, "SS", {{'a', sc(48)}, {'b', sc(48)}, {'c', sc(48)}, {'d', sc(48)}}},
    };
    std::vector<double> dens = {0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.003};   // the densities of bench_coo's default sweep
    for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == "--densities") { dens.clear(); std::stringstream ss(argv[i + 1]); std::string t; while (std::getline(ss, t, ',')) dens.push_back(std::atof(t.c_str())); }
    const auto saved = NdVec::einsum_cost_constants();
    std::printf("workload,density,kind,f_mac,f_copy,f_scan,f_node_sparse,f_node_dense,f_inner,f_seek,f_term,f_row,out_cells,out_elems,sparse_numel,sparse_nnz\n");
    for (const W& w : ws)
        for (double d : dens) {
            std::vector<IntShape> shapes;
            std::vector<double> rho;
            std::vector<bool> sp;
            for (std::size_t k = 0; k < w.lab.size(); ++k) {
                IntShape s;
                for (char c : w.lab[k])
                    for (auto& [l, n] : w.size) if (l == c) s.push_back(n);
                shapes.push_back(s);
                const bool sparse = w.roles[k] != 'P';
                rho.push_back(sparse ? d : 1.0);
                sp.push_back(sparse);
            }
            for (const char* kind : {"sparse", "dense", "factorised"}) {
                std::printf("%s,%g,%s", w.name, d, kind);
                for (int i = 0; i < 9; ++i) {
                    std::vector<double> c(9, 0.0);
                    c[static_cast<std::size_t>(i)] = 1.0;
                    NdVec::set_einsum_cost_constants(c);
                    const auto e = NdVec::estimate_einsum_cost(w.eq, shapes, rho, sp, true);
                    const double v = std::string(kind) == "sparse" ? e.sparse_ns : std::string(kind) == "dense" ? e.dense_ns : e.factorised_ns;
                    std::printf(",%.6g", v >= 1e299 ? -1.0 : v);
                }
                const auto e0 = NdVec::estimate_einsum_cost(w.eq, shapes, rho, sp, true);
                std::printf(",%.6g,%.6g,%.6g,%.6g\n", e0.out_cells, e0.out_elems, e0.sparse_numel, e0.sparse_nnz);
            }
        }
    NdVec::set_einsum_cost_constants(saved);
    return 0;
}
