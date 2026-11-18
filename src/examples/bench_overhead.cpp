// bench_overhead.cpp - fixed per-call overhead and per-non-zero slopes of the join, by stage (calibration microbenchmark for the cost model).
// For SpMM  y[b,j] = sum_i x[b,i] w[i,j]  (x sparse COO, w dense 64 x 64) at nnz = 2^k: ingest, CSF conversion (cold), join (warm), auto cold / warm (plan cache hit), and the
// pure dispatcher overhead (a plan-cache hit on a 1-nnz problem). Prints ms and fits  t = a + b * nnz  by least squares per column (a = fixed overhead in us, b = ns per nnz).
// Usage: bench_overhead [--reps N] [--csv file]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;

template <class F>
static double med_us(int reps, F&& f) {
    f();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const auto a = clk::now();
        f();
        t.push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char** argv) {
    int reps = 21, profile = 0;
    std::string csv = "bench_overhead.csv";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--reps") reps = std::stoi(argv[++i]);
        else if (a == "--csv") csv = argv[++i];
        else if (a == "--profile") profile = std::stoi(argv[++i]);   // N warm einsum_auto calls on a 4-nnz problem (for callgrind)
    }
    const std::int64_t J = 64, I = 64;
    std::vector<float> W(static_cast<std::size_t>(I * J));
    std::mt19937 g(7);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    for (auto& x : W) x = U(g);
    if (profile > 0) {
        std::vector<std::uint64_t> keys{1, 70, 130, 200};
        std::vector<float> vals{1.f, 2.f, 3.f, 4.f};
        coo::Coo X = coo::Coo::from_keys({8, I}, keys, vals);
        coo::Arg ax, aw;
        ax.sparse = &X; aw.dense = W.data(); aw.dense_dims = {I, J};
        for (int r = 0; r < profile; ++r) (void)coo::einsum_auto("bi,ij->bj", {ax, aw});
        return 0;
    }
    std::ofstream out(csv);
    out << "nnz,ingest_us,convert_us,join_us,finish_us,einsum_cold_us,einsum_warm_us,auto_cold_us,auto_warm_us,auto_dense_out_warm_us\n";
    std::vector<std::vector<double>> rows;
    for (int k = 0; k <= 17; k += 1) {
        const std::size_t nnz = std::size_t{1} << k;
        const std::int64_t B = std::max<std::int64_t>(8, static_cast<std::int64_t>(nnz) / 4);   // ~4 entries per row
        const std::uint64_t numel = static_cast<std::uint64_t>(B * I);
        std::vector<std::uint64_t> keys(nnz);
        std::vector<float> vals(nnz);
        for (std::size_t i = 0; i < nnz; ++i) { keys[i] = g() % numel; vals[i] = U(g) + 1.5f; }
        coo::Dims dims{B, I};
        double ingest = med_us(reps, [&] { auto c = coo::Coo::from_keys(dims, keys, vals); (void)c; });
        coo::Coo X = coo::Coo::from_keys(dims, keys, vals);
        coo::Arg ax, aw;
        ax.sparse = &X;
        aw.dense = W.data();
        aw.dense_dims = {I, J};
        const std::string eq = "bi,ij->bj";
        coo::EinsumStats st;
        std::vector<double> cv, jn, fn;
        for (int r = 0; r < reps; ++r) {
            X.invalidate_csf();
            (void)coo::einsum(eq, {ax, aw}, &st);
            cv.push_back(st.convert_ms * 1e3); jn.push_back(st.join_ms * 1e3); fn.push_back(st.finish_ms * 1e3);
        }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        double e_cold = med_us(reps, [&] { X.invalidate_csf(); (void)coo::einsum(eq, {ax, aw}); });
        double e_warm = med_us(reps, [&] { (void)coo::einsum(eq, {ax, aw}); });
        double a_cold = med_us(reps, [&] { coo::clear_plan_cache(); X.invalidate_csf(); (void)coo::einsum_auto(eq, {ax, aw}); });
        double a_warm = med_us(reps, [&] { (void)coo::einsum_auto(eq, {ax, aw}); });
        double a_dout = med_us(reps, [&] { (void)coo::einsum_auto_dense(eq, {ax, aw}); });
        out << nnz << ',' << ingest << ',' << med(cv) << ',' << med(jn) << ',' << med(fn) << ',' << e_cold << ',' << e_warm << ',' << a_cold << ',' << a_warm << ',' << a_dout << '\n';
        out.flush();
        rows.push_back({static_cast<double>(nnz), ingest, med(cv), med(jn), med(fn), e_cold, e_warm, a_cold, a_warm, a_dout});
    }
    const char* names[] = {"ingest", "convert", "join", "finish", "einsum_cold", "einsum_warm", "auto_cold", "auto_warm", "auto_dense_out"};
    std::cout << "t = a + b*nnz fitted on nnz >= 4096 (large end) and a read at nnz = 1 (small end):\n";
    for (int c = 1; c <= 9; ++c) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
        for (auto& r : rows) if (r[0] >= 4096) { sx += r[0]; sy += r[c]; sxx += r[0] * r[0]; sxy += r[0] * r[c]; n += 1; }
        const double b = (n * sxy - sx * sy) / (n * sxx - sx * sx), a = (sy - b * sx) / n;
        std::cout << names[c - 1] << ": fixed(nnz=1) " << rows[0][c] << " us; slope " << b * 1e3 << " ns/nnz; extrapolated intercept " << a << " us\n";
    }
    return 0;
}
