// bench_tune.cpp - sweep of the hyper-parameters of the adaptive pair intersection / bitmap layout (csf::Tuning) on  out[i,k] = sum_j A[i,j] B[k,j]
// (an all-sparse join: every (i,k) pair intersects two fibres of the axis j). The grid covers the axis extent, the fill of both fibres and their skew.
// For every case the parameters are varied ONE AT A TIME around the defaults, then two rounds of coordinate descent. All strategies keep the summation
// order, so the results are bit-identical (checked); only time changes. Output CSV: case,param,value,join_ms.
//   bench_tune [--csv tune.csv] [--reps 5]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;

namespace {
coo::Coo make(std::int64_t rows, std::int64_t cols, double dens, std::uint32_t seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> U(0.f, 1.f), V(-1.f, 1.f);
    std::vector<std::int64_t> c;
    std::vector<float> v;
    for (std::int64_t i = 0; i < rows; ++i)
        for (std::int64_t j = 0; j < cols; ++j)
            if (U(g) < dens) { c.push_back(i); c.push_back(j); v.push_back(V(g)); }
    return coo::Coo::from_triplets({rows, cols}, c.data(), v.data(), v.size());
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
    std::string csvp = "tune.csv";
    int reps = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--csv") csvp = argv[++i];
        else if (a == "--reps") reps = std::stoi(argv[++i]);
    }
    std::ofstream out(csvp);
    out << "case,extent,dA,dB,param,value,join_ms\n";
    struct Case { std::int64_t J; double dA, dB; };
    std::vector<Case> cases;
    for (std::int64_t J : {256, 2048, 16384})
        for (auto [da, db] : std::vector<std::pair<double, double>>{{0.01, 0.01}, {0.05, 0.05}, {0.2, 0.2}, {0.5, 0.5}, {0.01, 0.5}, {0.05, 0.9}}) cases.push_back({J, da, db});
    const csf::Tuning base = csf::tuning();
    const std::int64_t rows = 48;
    struct Axis { const char* name; std::vector<int> values; int csf::Tuning::*field; };
    const std::vector<Axis> axes = {{"ratio", {2, 4, 8, 16, 32}, &csf::Tuning::ratio},
                                    {"simd_min", {8, 16, 32, 64, 128}, &csf::Tuning::simd_min},
                                    {"bm_div", {4, 8, 16, 21, 32, 64}, &csf::Tuning::bm_div},
                                    {"bm_min", {8, 16, 32, 64}, &csf::Tuning::bm_min}};
    for (const Case& c : cases) {
        coo::Coo A = make(rows, c.J, c.dA, 1), B = make(rows, c.J, c.dB, 2);
        coo::Arg x, y;
        x.sparse = &A;
        y.sparse = &B;
        std::vector<float> ref;
        auto run = [&](const csf::Tuning& t) {
            csf::set_tuning(t);
            A.invalidate_csf();  // drops the cached bitmaps too: every configuration builds its own layout
            B.invalidate_csf();
            std::vector<double> js;
            coo::Coo r;
            for (int k = 0; k < reps + 1; ++k) {
                coo::EinsumStats st;
                r = coo::einsum("ij,kj->ik", {x, y}, &st);
                if (k) js.push_back(st.join_ms);
            }
            std::vector<float> vals(r.val.begin(), r.val.end());
            if (ref.empty()) ref = vals;
            else if (vals != ref) { std::fprintf(stderr, "RESULT MISMATCH (strategies must be bit-identical)\n"); std::exit(2); }
            return median(js);
        };
        const std::string cname = "J" + std::to_string(c.J) + "_" + std::to_string(c.dA) + "_" + std::to_string(c.dB);
        auto emit = [&](const char* p, int v, double ms) { out << cname << ',' << c.J << ',' << c.dA << ',' << c.dB << ',' << p << ',' << v << ',' << ms << '\n'; out.flush(); };
        emit("galloping_only", 0, [&] { csf::Tuning t = base; t.adaptive = false; return run(t); }());
        emit("adaptive_no_bitmap", 0, [&] { csf::Tuning t = base; t.bitmaps = false; return run(t); }());
        for (const Axis& ax : axes)
            for (int v : ax.values) { csf::Tuning t = base; t.*(ax.field) = v; emit(ax.name, v, run(t)); }
        std::fprintf(stderr, "%s done\n", cname.c_str());
    }
    csf::set_tuning(base);
    return 0;
}
