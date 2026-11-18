// probe_decide_loop.cpp - WARM loop (plan cache on) N times on one case, for callgrind. Usage: probe_decide_loop <cases_dir> <case> [N]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
using namespace logds::AGREE;
int main(int argc, char** argv) {
    const std::string dir = argv[1], name = argv[2]; const int N = argc > 3 ? std::atoi(argv[3]) : 200;
    std::ifstream man(dir + "/manifest2.csv"); std::string line; std::getline(man, line);
    while (std::getline(man, line)) {
        std::vector<std::string> f(1); bool q = false;
        for (char ch : line) { if (ch == '\r') continue; if (ch == '"') q = !q; else if (ch == ',' && !q) f.emplace_back(); else f.back() += ch; }
        if (f[0] != name) continue;
        const std::string& roles = f[9];
        std::vector<coo::Coo> sp(roles.size()); std::vector<std::vector<float>> dn(roles.size()); std::vector<coo::Arg> args(roles.size());
        for (std::size_t k = 0; k < roles.size(); ++k) {
            const std::string pre = dir + "/" + name + ".o" + std::to_string(k);
            if (roles[k] == 'S') { sp[k] = coo::load_coo(pre); args[k].sparse = &sp[k]; }
            else { coo::Dims d; dn[k] = coo::load_dense(pre + ".npy", d); args[k].dense = dn[k].data(); args[k].dense_dims = d; }
        }
        coo::AutoOptions o; coo::PlanInfo pi;
        using clk = std::chrono::steady_clock;
        auto bench = [&](const char* nm, auto&& fn) { for (int i = 0; i < 50; ++i) fn(); std::vector<double> t; for (int r = 0; r < 9; ++r) { const auto a = clk::now(); for (int i = 0; i < N; ++i) fn(); t.push_back(std::chrono::duration<double, std::micro>(clk::now() - a).count() / N); } std::sort(t.begin(), t.end()); std::printf("  %-22s %.2f us (median of 9 x %d)\n", nm, t[4], N); };
        if (const char* e = std::getenv("LOGDS_FORCE")) o.force = std::atoi(e);
        if (std::getenv("LOGDS_MIRROR")) o.mirror = true;
        if (std::getenv("LOGDS_NOPREFILTER")) o.prefilter = false;
        if (std::getenv("LOGDS_NOPREREDUCE")) o.prereduce = false;
        const bool dout = std::getenv("LOGDS_DENSE_OUT") != nullptr;
        coo::AutoOptions oj = o; oj.force = 0;
        bench("auto/forced (see env)", [&] { if (dout) (void)coo::einsum_auto_dense(f[2], args, &pi, o); else (void)coo::einsum_auto(f[2], args, &pi, o); });
        std::printf("  phases of the last call: analyse %.3f prereduce %.3f prefilter %.3f exec %.3f ms (strategy %s)\n", pi.analyse_ms, pi.prereduce_ms, pi.prefilter_ms, pi.exec_ms, coo::strategy_name(pi.strategy));
        if (std::getenv("LOGDS_ONLY")) return 0;
        bench("auto, no PlanInfo", [&] { (void)coo::einsum_auto(f[2], args, nullptr, o); });
        bench("auto forced join", [&] { (void)coo::einsum_auto(f[2], args, &pi, oj); });
        bench("bare coo::einsum", [&] { (void)coo::einsum(f[2], args); });
        std::printf("%s exec %.2f us analyse %.2f us\n", name.c_str(), pi.exec_ms * 1e3, pi.analyse_ms * 1e3);
    }
}
