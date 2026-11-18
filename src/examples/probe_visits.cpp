#include <cstdio>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
using namespace logds::AGREE;
int main(int argc, char** argv) {
    std::string pre = argv[1];   // /tmp/lg_cases/chain3_r2_n3162_d0.01
    coo::Coo A = coo::load_coo(pre + ".o0");
    coo::Dims d1, d2;
    std::vector<float> P1 = coo::load_dense(pre + ".o1.npy", d1), P2 = coo::load_dense(pre + ".o2.npy", d2);
    std::vector<coo::Arg> args(3);
    args[0].sparse = &A; args[1].dense = P1.data(); args[1].dense_dims = d1; args[2].dense = P2.data(); args[2].dense_dims = d2;
    std::printf("nnz %zu, P1 %zux%zu, P2 %zux%zu\n", A.nnz(), (size_t)d1[0], (size_t)d1[1], (size_t)d2[0], (size_t)d2[1]);
    coo::EinsumStats st;
    for (int i = 0; i < 2; ++i) { auto Y = coo::einsum("ab,by,yz->az", args, &st); std::printf("einsum (3 operands): out_nnz %zu visits %zu join_ms %.3f convert_ms %.3f finish_ms %.3f\n", st.out_nnz, st.visits, st.join_ms, st.convert_ms, st.finish_ms); }
    coo::EinsumStats s2; std::vector<coo::Arg> a2 = {args[0], args[1]};
    auto Z = coo::einsum("ab,by->ay", a2, &s2); std::printf("step 1 (S x P1 -> [a,y]): out_nnz %zu visits %zu join_ms %.3f\n", s2.out_nnz, s2.visits, s2.join_ms);
    std::printf("fused would visit about nnz*R + nnz*R*R = %.3g ; pairwise about nnz + nnz*R + A*R*R\n", (double)A.nnz() * d1[1] + (double)A.nnz() * d1[1] * d2[1]);
}
