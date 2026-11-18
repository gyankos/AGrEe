// algorithms/tspmm.hpp - the algorithm(s) of the "tspmm" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Scanned by python/logds/AGREE/data_gen/gen_algorithm_wiring.py into algorithms/wiring.hpp; nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm.hpp"
namespace logds::AGREE::coo::routes::algo {

template <tspmm::Kernel K> struct TspmmTraits {   // out[b,c,:] = sum_r S[b,r,c] G[b,r,:]: the backward of a sparse input, dD = X^T g
    static constexpr bool L1 = K == tspmm::Kernel::L1Workspace;
    static constexpr std::string_view name = L1 ? "tspmm.l1ws.dense" : "tspmm.csc.dense";
    static constexpr std::string_view family = "tspmm", inputs = "transposed product: sparse S[b,r,c] (identity order, any stored order) x dense G[b,r,n] -> dense [b,c,n]";
    static constexpr std::string_view summary = L1 ? "scatter v*G[r,:] of every nonzero of a batch into an L1/L2-resident C x N workspace, one streaming copy to the output" : "loop inversion through a cached CSC index: every output row accumulated in registers and written once";
    static constexpr std::string_view backward_of = "batched.* / spgemm.* / ndvec.einsum (dD of Y = S.D, a sparse operand times a dense one)";
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = Witness{"bij,bik->bjk", "S:2x16x12:0.2 D:2x16x8", true};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnzN"}, Term{"liveN"}, Term{"cells"}, Term{"out_far"}, Term{"ws_cells"}};
    static constexpr std::array<Term, 0> cold = {};
    static constexpr std::array sources = {L1 ? Source{SourceKind::Own, "L1 workspace outer-product scatter", "NOT a published algorithm (own design). Related work: A. Buluc, J. T. Fineman, M. Frigo, J. R. Gilbert, C. E. Leiserson, Parallel sparse matrix-vector and matrix-transpose-vector multiplication using compressed sparse blocks, SPAA 2009, pp. 233-244", true}
                                              : Source{SourceKind::Literature, "CSC loop inversion for the transposed product: standard technique (e.g. Y. Saad, Iterative Methods for Sparse Linear Systems, 2nd ed., SIAM 2003, ch. 3 on sparse storage and matrix-vector products)", "reference to be checked (textbook chapter from memory)", false}};
    static constexpr Complexity complexity = {"O(nnz*N)", L1 ? "O(C*N) workspace + the output" : "O(nnz) CSC index (cached per pattern) + the output"};
};

// ---- kernels and their self-registration (priority = registration order within the registry) ----
template <tspmm::Kernel K> struct TspmmAlg : TspmmTraits<K> {   // out[b,c,:] = sum_r S[b,r,c] G[b,r,:]: the backward of a sparse input, dD = X^T g
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_tspmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { static const auto f = kernels::run_tspmm(K); return f(E, a, o); }
};
inline const AutoRegisterAlgorithm<TspmmAlg<tspmm::Kernel::L1Workspace>, 90> auto_register_tspmm_l1{};
inline const AutoRegisterAlgorithm<TspmmAlg<tspmm::Kernel::Csc>, 100> auto_register_tspmm_csc{};
}  // namespace logds::AGREE::coo::routes::algo
