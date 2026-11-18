// algorithms/ndvec.hpp - the algorithm(s) of the "ndvec" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Scanned by python/logds/AGREE/data_gen/gen_algorithm_wiring.py into algorithms/wiring.hpp; nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
namespace logds::AGREE::coo::routes::algo {

struct NdvecEinsumTraits {   // the tape's dense/sparse einsum engine
    static constexpr std::string_view name = "ndvec.einsum", family = "ndvec", inputs = "any equation; operands dense (sparse ones through their dense twin)";
    static constexpr std::string_view summary = "NdVec::einsum: pairwise contraction with cache-blocked kernels over dense operands";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ij,jk->ik", "S:24x16:0.2 D:16x8"};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"ndv_est"}, Term{"ndv_dense"}, Term{"anumel"}, Term{"dflops"}, Term{"out_cells"}};
    static constexpr std::array cold = {Term{"1", 0.005}, Term{"ndv_est", 1.0}, Term{"anumel", 2e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "NdVec pairwise einsum", "NOT a published algorithm. Related work: D. G. A. Smith, J. Gray, opt_einsum - A Python package for optimizing contraction order for einsum-like expressions, JOSS 3(26), 2018; K. Goto, R. van de Geijn, Anatomy of high-performance matrix multiplication, ACM TOMS 34(3), 2008 (volume/issue not shown on the preprint; from memory)", true}};
    static constexpr Complexity complexity = {"O(product of the extents of all labels of the contraction path steps)", "O(largest intermediate)"};
};

struct StreamAutoTraits {   // streamed delivery: the cursor consumed batch by batch, nothing kept
    static constexpr std::string_view name = "stream.auto", family = "stream", inputs = "any equation; operands sparse or dense";
    static constexpr std::string_view summary = "bounded-memory delivery of the planner's result as a cursor of batches (what a streaming consumer pays); not selected automatically";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ij,jk->ik", "S:24x16:0.2 D:16x8"};
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = false, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"ndv_est"}, Term{"ndv_dense"}, Term{"out_cells"}};
    static constexpr std::array cold = {Term{"1", 0.05}, Term{"ndv_est", 0.5}, Term{"out_cells", 3e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "einsum_auto_stream", "NOT a published algorithm: bounded-memory evaluation in batches of output rows", true}};
    static constexpr Complexity complexity = {"same as the planner's strategy for the query", "O(batch) + whatever the consumer keeps"};
};

// ---- kernels and their self-registration (priority = registration order within the registry) ----
struct NdvecEinsumAlg : NdvecEinsumTraits {   // the tape's dense/sparse einsum engine
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_ndvec_twin(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_ndvec(E, a, o); }
};
inline const AutoRegisterAlgorithm<NdvecEinsumAlg, 120> auto_register_ndvec_einsum{};
struct StreamAutoAlg : StreamAutoTraits {   // streamed delivery: the cursor consumed batch by batch, nothing kept
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_ndvec(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_stream(E, a, o); }
};
inline const AutoRegisterAlgorithm<StreamAutoAlg, 130> auto_register_stream_auto{};
}  // namespace logds::AGREE::coo::routes::algo
