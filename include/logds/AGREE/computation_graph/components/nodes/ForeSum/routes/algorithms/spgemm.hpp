// algorithms/spgemm.hpp - the algorithm(s) of the "spgemm" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Scanned by python/logds/AGREE/data_gen/gen_algorithm_wiring.py into algorithms/wiring.hpp; nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
namespace logds::AGREE::coo::routes::algo {

struct SpgemmTwoPhaseTraits {   // C = A.B for two sparse matrices, Gustavson with a symbolic pass
    static constexpr std::string_view name = "spgemm.twophase", family = "spgemm", inputs = "two sparse matrices in identity level order, one contracted label";
    static constexpr std::string_view summary = "Gustavson row-by-row with a dense accumulator and a stamp array; a symbolic pass sizes every output row exactly, the numeric pass fills the result in place";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ij,jk->ik", "S:24x16:0.2 S:16x12:0.2"};
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"flops"}, Term{"out_nnz"}, Term{"rows_ne"}, Term{"nA"}};
    static constexpr std::array cold = {Term{"1", 5e-3}, Term{"flops", 4e-6}, Term{"out_nnz", 1.5e-5}};
    static constexpr std::array sources = {kGustavson, Source{SourceKind::Literature, "Y. Nagasaka, S. Matsuoka, A. Azad, A. Buluc, High-performance sparse matrix-matrix products on Intel KNL and multicore architectures, ICPP 2018, doi:10.1145/3229710.3229720", "two-phase (symbolic + numeric) organisation", true}};
    static constexpr Complexity complexity = {"O(flops + output emit), flops = sum over A[i,k] of nnz(B[k,:])", "O(N) accumulator + O(nnz(C))"};
};

// ---- kernels and their self-registration (priority = registration order within the registry) ----
struct SpgemmTwoPhaseAlg : SpgemmTwoPhaseTraits {   // C = A.B for two sparse matrices, Gustavson with a symbolic pass
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_spgemm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_spgemm(E, a, o.coo, true)) return false; o.format = Format::Coo; o.dims = o.coo.dims; return true; }
};
inline const AutoRegisterAlgorithm<SpgemmTwoPhaseAlg, 190> auto_register_spgemm_twophase{};
}  // namespace logds::AGREE::coo::routes::algo
