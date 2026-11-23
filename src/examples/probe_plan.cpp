// probe_plan.cpp - predicted vs measured visits / output cells of the single-join plan on the sparse x sparse cases. Usage: probe_plan <cases_dir> <out.csv> [max_nnz]
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"

// the loop order as letters: label ids -> the Equation's chr table (LabelOrder holds ids, not an enum, so there is no enumerator name to print)
static std::string order_text(const logds::AGREE::coo::LabelOrder& o, const std::string& eq) {
    const auto E = logds::AGREE::coo::parse_equation(eq); std::string t;
    for (int i = 0; i < o.n; ++i) t += E.chr[o.a[static_cast<std::size_t>(i)]];
    return t;
}
using namespace logds::AGREE;
static std::vector<std::string> split_csv(const std::string& l) {
    std::vector<std::string> o; std::string cur; bool q = false;
    for (char c : l) { if (c == '\r') continue; if (c == '"') q = !q; else if (c == ',' && !q) { o.push_back(cur); cur.clear(); } else cur += c; }
    o.push_back(cur); return o;
}
int main(int argc, char** argv) {
    const std::string dir = argv[1]; std::ofstream out(argv[2]); const double max_nnz = argc > 3 ? std::stod(argv[3]) : 3e6;
    out << "case,rank,n,density,pred_visits,visits,pred_out,out_nnz,pred_leaves,order\n";
    std::ifstream f(dir + "/manifest.csv"); std::string line; std::getline(f, line);
    while (std::getline(f, line)) {
        auto c = split_csv(line); if (c.size() < 11 || c[1] != "ss" || std::stod(c[7]) > max_nnz) continue;
        coo::Coo A = coo::load_coo(dir + "/" + c[0] + ".A"), B = coo::load_coo(dir + "/" + c[0] + ".B");
        std::vector<coo::Arg> args(2); args[0].sparse = &A; args[1].sparse = &B;
        coo::JoinPlan pl = coo::plan_einsum(c[2], args);
        coo::EinsumStats st; (void)coo::einsum(c[2], args, &st);
        out << c[0] << ',' << c[3] << ',' << c[4] << ',' << c[6] << ',' << pl.visits << ',' << st.visits << ',' << pl.out_cells << ',' << st.out_nnz << ',' << pl.leaves << ',' << order_text(pl.order, c[2]) << '\n';
    }
}
