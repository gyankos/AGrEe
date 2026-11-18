// probe_overhead.cpp - cost of the first call (plan built), of a call on a FRESH tensor object with the same header (served by the header-only plan key when the plan is
// pattern-independent), and of a repeat call on the same object. Usage: probe_overhead <cases_dir> <out.csv> [max_numel]
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }
int main(int argc, char** argv) {
    const std::string dir = argv[1]; std::ofstream out(argv[2]); const double max_numel = argc > 3 ? std::stod(argv[3]) : 1e6;
    out << "case,family,numel,nnz,first_us,fresh_same_header_us,header_hit,warm_us,first_analyse_us,first_exec_us,first_prereduce_us,first_prefilter_us,header_decided,strategy\n";
    std::ifstream man(dir + "/manifest2.csv"); std::string line; std::getline(man, line);
    while (std::getline(man, line)) {
        std::vector<std::string> f(1); bool q = false;
        for (char ch : line) { if (ch == '\r') continue; if (ch == '"') q = !q; else if (ch == ',' && !q) f.emplace_back(); else f.back() += ch; }
        if (std::stod(f[5]) > max_numel) continue;
        const std::string& name = f[0]; const std::string& roles = f[9];
        auto load = [&](std::vector<coo::Coo>& sp, std::vector<std::vector<float>>& dn, std::vector<coo::Arg>& args) {
            sp.assign(roles.size(), coo::Coo()); dn.assign(roles.size(), {}); args.assign(roles.size(), coo::Arg());
            std::size_t nnz = 0;
            for (std::size_t k = 0; k < roles.size(); ++k) {
                const std::string pre = dir + "/" + name + ".o" + std::to_string(k);
                if (roles[k] == 'S') { sp[k] = coo::load_coo(pre); args[k].sparse = &sp[k]; nnz += sp[k].nnz(); }
                else { coo::Dims d; dn[k] = coo::load_dense(pre + ".npy", d); args[k].dense = dn[k].data(); args[k].dense_dims = d; }
            }
            return nnz;
        };
        std::vector<coo::Coo> sp1, sp2; std::vector<std::vector<float>> dn1, dn2; std::vector<coo::Arg> a1, a2;
        const std::size_t nnz = load(sp1, dn1, a1); load(sp2, dn2, a2);
        coo::clear_plan_cache();
        coo::PlanInfo p;
        auto t = clk::now(); (void)coo::einsum_auto(f[2], a1, &p); const double first = us_since(t); const int hd0 = int(p.header_decided), st0 = int(p.strategy); const double fa = p.analyse_ms * 1e3, fe = p.exec_ms * 1e3, fpr = p.prereduce_ms * 1e3, fpf = p.prefilter_ms * 1e3;
        t = clk::now(); (void)coo::einsum_auto(f[2], a2, &p); const double fresh = us_since(t); const bool hh = p.header_hit;
        double warm = 1e30;
        for (int r = 0; r < 7; ++r) { t = clk::now(); (void)coo::einsum_auto(f[2], a1, &p); warm = std::min(warm, us_since(t)); }
        out << name << ',' << f[1] << ',' << f[5] << ',' << nnz << ',' << first << ',' << fresh << ',' << hh << ',' << warm << ',' << fa << ',' << fe << ',' << fpr << ',' << fpf << ',' << hd0 << ',' << st0 << '\n';
    }
}
