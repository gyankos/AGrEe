// probe_decide_loop.cpp - runs the dispatcher's decision (plan cache off) N times on one case, for callgrind. Usage: probe_decide_loop <cases_dir> <case> [N]
#include <cstdio>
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
        coo::AutoOptions o; o.use_cache = false; coo::PlanInfo pi;
        for (int i = 0; i < N; ++i) (void)coo::einsum_auto(f[2], args, &pi, o);
        std::printf("%s: %d decisions, last analyse %.1f us, exec %.1f us\n", name.c_str(), N, pi.analyse_ms * 1e3, pi.exec_ms * 1e3);
    }
}
