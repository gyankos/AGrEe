// probe_plan_cost.cpp - steady-state cost (us) of the planning components on small cases: plan_einsum, NdVec::estimate_einsum_cost, and the whole einsum_auto decision with the plan cache off.
// Usage: probe_plan_cost <cases_dir> [substring ...]
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
template <class F> static double best_us(F&& f, int reps = 300) { double b = 1e30; for (int i = 0; i < reps; ++i) { auto t = clk::now(); f(); b = std::min(b, std::chrono::duration<double, std::micro>(clk::now() - t).count()); } return b; }
int main(int argc, char** argv) {
    const std::string dir = argv[1];
    std::ifstream man(dir + "/manifest2.csv"); std::string line; std::getline(man, line);
    std::printf("%-28s %-22s %9s %12s %14s %14s\n", "case", "equation", "warm_us", "plan_einsum", "estimate_cost", "decision(nocache)");
    while (std::getline(man, line)) {
        std::vector<std::string> f(1); bool q = false;
        for (char ch : line) { if (ch == '\r') continue; if (ch == '"') q = !q; else if (ch == ',' && !q) f.emplace_back(); else f.back() += ch; }
        bool want = argc <= 2; for (int i = 2; i < argc; ++i) if (f[0].find(argv[i]) != std::string::npos) want = true;
        if (!want) continue;
        const std::string& roles = f[9];
        std::vector<coo::Coo> sp(roles.size()); std::vector<std::vector<float>> dn(roles.size()); std::vector<coo::Arg> args(roles.size());
        std::vector<IntShape> sh; std::vector<double> rho; std::vector<bool> mask;
        for (std::size_t k = 0; k < roles.size(); ++k) {
            const std::string pre = dir + "/" + f[0] + ".o" + std::to_string(k);
            IntShape s;
            if (roles[k] == 'S') { sp[k] = coo::load_coo(pre); args[k].sparse = &sp[k]; for (auto d : sp[k].dims) s.push_back(d); double nm = 1; for (auto d : sp[k].dims) nm *= d; rho.push_back(sp[k].nnz() / nm); mask.push_back(true); }
            else { coo::Dims d; dn[k] = coo::load_dense(pre + ".npy", d); args[k].dense = dn[k].data(); args[k].dense_dims = d; for (auto x : d) s.push_back(x); rho.push_back(1.0); mask.push_back(false); }
            sh.push_back(s);
        }
        coo::AutoOptions o; o.use_cache = false;
        coo::PlanInfo pi;
        const double warm = best_us([&] { (void)coo::einsum_auto(f[2], args, &pi); }, 20);
        const double pe = best_us([&] { (void)coo::plan_einsum(f[2], args); });
        const double ec = best_us([&] { (void)NdVec::estimate_einsum_cost(f[2], sh, rho, mask, true, {}); });
        const double dec = best_us([&] { (void)coo::einsum_auto(f[2], args, &pi, o); pi.analyse_ms = pi.analyse_ms; }, 50);
        std::printf("%-28s %-22s %9.1f %12.1f %14.1f %14.1f   (analyse %.1f us)\n", f[0].c_str(), f[2].c_str(), warm, pe, ec, dec, pi.analyse_ms * 1e3);
    }
}
