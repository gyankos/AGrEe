// probe_ss.cpp - for the sparse x sparse family of a manifest: warm join time, visits, output nnz, input sizes (to test candidate join cost models). Usage: probe_ss <cases_dir> <out.csv> [max_nnz]
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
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
    const std::string dir = argv[1]; std::ofstream out(argv[2]); const double max_nnz = argc > 3 ? std::stod(argv[3]) : 3e6;
    out << "case,rank,n,density,nnz_a,nnz_b,out_nnz,visits,join_ms,convert_ms,finish_ms\n";
    std::ifstream f(dir + "/manifest.csv"); std::string line; std::getline(f, line);
    while (std::getline(f, line)) {
        auto c = split_csv(line); if (c.size() < 11 || c[1] != "ss" || std::stod(c[7]) > max_nnz) continue;
        coo::Coo A = coo::load_coo(dir + "/" + c[0] + ".A"), B = coo::load_coo(dir + "/" + c[0] + ".B");
        std::vector<coo::Arg> args(2); args[0].sparse = &A; args[1].sparse = &B;
        coo::EinsumStats st; double best = 1e300; coo::EinsumStats bs;
        for (int rep = 0; rep < 4; ++rep) { (void)coo::einsum(c[2], args, &st); if (rep > 0 && st.join_ms < best) { best = st.join_ms; bs = st; } }
        out << c[0] << ',' << c[3] << ',' << c[4] << ',' << c[6] << ',' << A.nnz() << ',' << B.nnz() << ',' << bs.out_nnz << ',' << bs.visits << ',' << bs.join_ms << ',' << bs.convert_ms << ',' << bs.finish_ms << '\n';
        std::printf("%s visits %zu out %zu join %.3f ms\n", c[0].c_str(), bs.visits, bs.out_nnz, bs.join_ms);
    }
}
