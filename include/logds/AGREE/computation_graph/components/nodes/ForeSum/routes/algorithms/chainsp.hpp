// algorithms/chainsp.hpp - the algorithm of the "chainsp" group: one sparse operand x two or more dense ones, the sparse operand is never densified. Registered in chainsp.cpp (object library logds_routes); nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
namespace logds::AGREE::coo::routes::algo {

struct ChainspTraits {   // chain X W1 W2 and its gradients: dense operands contracted into a small intermediate, ONE sparse x dense product over the stored entries
    static constexpr std::array equations = {EqId::Star3, EqId::Star4, EqId::Chain3, EqId::Chain4, EqId::Triangle, EqId::Mttkrp, EqId::Ttmc};   // what its probe accepts (measured: dump_applicability)
    static constexpr std::string_view name = "chainsp.pairwise.dense", family = "chainsp";
    static constexpr std::string_view inputs = "one sparse operand (COO, any stored order) and >= 2 dense operands, explicit output";
    static constexpr std::string_view summary = "dense operands -> small dense intermediate T (GEMM), then v*T[row,:] scattered into the output row for every stored entry of the sparse operand (dense-first), or the sparse operand times one dense operand first and the rest densely (sparse-first); the sparse operand is never densified";
    static constexpr std::string_view backward_of = "ndvec.einsum / plan.chain.* (the chain X W1 W2 with a sparse X: dW1 = X^T (G W2^T), dW2 = (X W1)^T G)";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"bk,bi,hk->ih", "D:8x6 S:8x10:0.3 D:5x6", true};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnzN"}, Term{"chain_dflops"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 6e-3}, Term{"nnzN", 3e-7}, Term{"chain_dflops", 3e-8}, Term{"cells", 2e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: sparse-chain contraction (dense operands into one intermediate, one sparse x dense scatter)", "Related work: operation-minimising contraction orders with sparse operands (Kjolstad et al., TACO, OOPSLA 2017; Henry et al., Compilation of sparse array programming models, OOPSLA 2021); not reproduced from them.", false}};
    static constexpr Complexity complexity = {"O(nnz*F + dense flops of the intermediate)", "O(size of the intermediate + the output)"};
};
struct ChainspAlg : ChainspTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_chainsp(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_chainsp(E, a, o); }
};
}  // namespace logds::AGREE::coo::routes::algo
