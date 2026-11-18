// probe_mttkrp_plan.cpp - plan_einsum features of the mttkrp family (dummy dense factors: planning never reads them). Usage: probe_mttkrp_plan <cases_dir> <out.csv>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
using namespace logds::AGREE;
static std::vector<std::string> split_csv(const std::string& l) {
    std::vector<std::string> o; std::string cur; bool q = false;
    for (char c : l) { if (c == '\r') continue; if (c == '"') q = !q; else if (c == ',' && !q) { o.push_back(cur); cur.clear(); } else cur += c; }
    o.push_back(cur); return o;
}
int main(int argc, char** argv) {
    const std::string dir = argv[1]; std::ofstream out(argv[2]);
    out << "case,rank,n,nnz,R,nd,steps,visits,leaf,inner,out_cells,out_elems\n";
    std::ifstream f(dir + "/manifest.csv"); std::string line; std::getline(f, line);
    while (std::getline(f, line)) {
        auto c = split_csv(line); if (c.size() < 11 || c[1] != "mttkrp") continue;
        coo::Coo A = coo::load_coo(dir + "/" + c[10] + ".A");
        const std::int64_t R = std::stoll(c[8]);
        std::vector<std::vector<float>> F(A.dims.size() - 1);
        std::vector<coo::Arg> args(A.dims.size());
        args[0].sparse = &A;
        for (std::size_t i = 1; i < A.dims.size(); ++i) { F[i - 1].assign(static_cast<std::size_t>(A.dims[i] * R), 0.f); args[i].dense = F[i - 1].data(); args[i].dense_dims = {A.dims[i], R}; }
        const coo::JoinPlan p = coo::plan_einsum(c[2], args);
        out << c[0] << ',' << c[3] << ',' << c[4] << ',' << A.nnz() << ',' << R << ',' << (A.dims.size() - 1) << ',' << p.steps << ',' << p.visits << ',' << p.leaf << ',' << p.inner << ',' << p.out_cells << ',' << p.out_elems << '\n';
    }
}
