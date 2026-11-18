// algorithms/rows_chain.hpp - the algorithm(s) of the "rows_chain" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Scanned by python/logds/AGREE/data_gen/gen_algorithm_wiring.py into algorithms/wiring.hpp; nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
namespace logds::AGREE::coo::routes::algo {

struct RowsChainTraits {   // sparse x dense x dense ... chains whose result support is whole rows: RowSparse result
    static constexpr std::string_view name = "rows.chain", family = "chain", inputs = "a sparse operand times dense factors; every touched row of the result is a dense vector";
    static constexpr std::string_view summary = "row-wise chain into the RowSparse format (sparse prefix, dense tail): index and emit paid once per row, empty rows never written";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"bi,ia,ac->bc", "S:16x12:0.2 D:12x8 D:8x6"};
    static constexpr Format native = Format::RowSparse;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnzN"}, Term{"rowsNZ"}, Term{"rowsZ"}};
    static constexpr std::array cold = {Term{"1", 1.45e-5}, Term{"nnzN", 3.77e-7}, Term{"rowsNZ", 4.28e-7}, Term{"rowsZ", 1.03e-6}};
    static constexpr std::array sources = {Source{SourceKind::Own, "RowSparse chain", "NOT a published algorithm (own design). Related work: the format is an instance of the sparse-prefix/dense-tail level formats of F. Kjolstad, S. Kamil, S. Chou, D. Lugato, S. Amarasinghe, The tensor algebra compiler, Proc. ACM Program. Lang. (OOPSLA 2017), doi:10.1145/3133901; row-wise formulation after Gustavson 1978", true}, kGustavson};
    static constexpr Complexity complexity = {"O(sum over chain steps of nnz * N)", "O(stored rows * tail)"};
};

// ---- kernels and their self-registration (priority = registration order within the registry) ----
struct RowsChainAlg : RowsChainTraits {   // sparse x dense x dense ... chains whose result support is whole rows: RowSparse result
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_rows(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_rows(E, a, o.rs)) return false; o.format = Format::RowSparse; o.dims = o.rs.dims; return true; }
};
inline const AutoRegisterAlgorithm<RowsChainAlg, 180> auto_register_rows_chain{};
}  // namespace logds::AGREE::coo::routes::algo
