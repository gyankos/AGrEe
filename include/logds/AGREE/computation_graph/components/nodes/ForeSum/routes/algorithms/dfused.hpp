// algorithms/dfused.hpp - the fused DENSE star kernels (dense_fused.hpp) as a route: the engine's meta gate ran them as its "Dense" class, outside the registry, so the learned decision could not choose them.
// Scanned by python/logds/AGREE/data_gen/gen_algorithm_wiring.py.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
namespace logds::AGREE::coo::routes::algo {

struct DfstarTraits {
    static constexpr std::string_view name = "dfused.star.dense", family = "dfused";
    static constexpr std::string_view inputs = "star contraction sbx,sby,sbz->s (2..4 operands) or the gradient of one star input; operands dense (a sparse one through its dense twin)";
    static constexpr std::string_view summary = "fused dense star kernels: per (s,b) the row sums of every operand are multiplied at once and the b-sum accumulates; the S*B*X intermediate is never written (star_fused / star_presum / star_bwd, chosen by the kernel's own cost rule)";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"sbx,sby,sbz->s", "D:3x4x5 D:3x4x6 D:3x4x2", false};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false, dense_args = true;   // reads the dense buffers (a sparse operand through its twin): no COO view needed
    static constexpr std::array library = {Term{"1"}, Term{"anumel"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 3e-3}, Term{"anumel", 3.5e-7}, Term{"cells", 1e-7}};
    static constexpr std::array sources = {Source{SourceKind::Literature, "factorised / aggregate push-down and loop fusion for sum-product queries", "Standard technique (e.g. Olteanu and Schleich, Factorized Databases, SIGMOD Record 45(2), 2016); only the Highway implementation is ours.", false}};
    static constexpr Complexity complexity = {"O(sum of operand cells)", "O(S*B) at most"};
};
struct DfstarAlg : DfstarTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_dfstar(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_dfstar(E, a, o); }
};
inline const AutoRegisterAlgorithm<DfstarAlg, 126> auto_register_dfstar{};
}  // namespace logds::AGREE::coo::routes::algo
