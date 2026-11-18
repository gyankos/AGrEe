// probe_dense_fit.cpp - time the pure dense einsum (NdVec::einsum on random dense operands of the workload shapes) and print the plan's work counters.
// Usage: probe_dense_fit <cases_dir> <out.csv> [max_total_elems=4e7]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    const std::string dir = argv[1]; std::ofstream out(argv[2]); const double cap = argc > 3 ? std::stod(argv[3]) : 4e7;
    out << "case,family,time_ns,calls,mac,kn,mn,naive,perm,alloc,alloc_far,out_elems,total_elems\n";
    std::ifstream man(dir + "/manifest2.csv"); std::string line; std::getline(man, line);
    std::mt19937 rng(7); std::uniform_real_distribution<float> u(-1.f, 1.f);
    while (std::getline(man, line)) {
        std::vector<std::string> f(1); bool q = false;
        for (char ch : line) { if (ch == '\r') continue; if (ch == '"') q = !q; else if (ch == ',' && !q) f.emplace_back(); else f.back() += ch; }
        const std::string& name = f[0]; const std::string& eq = f[2]; const std::string& roles = f[9];
        std::vector<IntShape> shapes; double total = 0;
        for (std::size_t k = 0; k < roles.size(); ++k) {
            const std::string pre = dir + "/" + name + ".o" + std::to_string(k);
            IntShape sh;
            if (roles[k] == 'S') { const coo::NpyArray a = coo::load_npy(pre + ".dims.npy"); for (auto d : a.i64) sh.push_back(d); }
            else { coo::Dims d; (void)coo::load_dense(pre + ".npy", d); for (auto x : d) sh.push_back(x); }
            double e = 1; for (auto d : sh) e *= static_cast<double>(d); total += e; shapes.push_back(sh);
        }
        const std::vector<double> w = NdVec::dense_work_features(eq, shapes);
        if (w.empty() || w[6] > cap || total > cap) continue;   // alloc elements bound the run time
        std::vector<NdVec> ops;
        for (auto& sh : shapes) { NdVec x(sh); float* p = x.values().data(); for (std::size_t i = 0; i < x.size(); ++i) p[i] = u(rng); ops.push_back(std::move(x)); }
        (void)NdVec::einsum(eq, ops, 0u);
        std::vector<double> t; const int reps = w[6] > 2e7 ? 3 : 7;
        for (int i = 0; i < reps; ++i) { const auto a = clk::now(); NdVec y = NdVec::einsum(eq, ops, 0u); (void)y; t.push_back(std::chrono::duration<double, std::nano>(clk::now() - a).count()); }
        std::sort(t.begin(), t.end());
        double oe = 1;   // output elements: the product of the output-label extents is not needed by the fit
        out << name << ',' << f[1] << ',' << t[t.size() / 2]; for (double x : w) out << ',' << x; out << ',' << oe << ',' << total << '\n'; out.flush();
    }
}
