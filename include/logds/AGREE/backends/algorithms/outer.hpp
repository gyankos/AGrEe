// algorithms/outer.hpp - the algorithm(s) of the "outer" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Scanned by scripts/gen_algorithm_wiring.py into algorithms/wiring.hpp; nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/backends/algorithm.hpp"
#include "logds/AGREE/backends/algorithms.hpp"
#include "logds/AGREE/backends/algorithms/support.hpp"
#include "logds/AGREE/backends/outer.hpp"
namespace logds::AGREE::coo::routes::algo {

struct OuterEmitTraits {   // sparse outer product: nothing to accumulate; Kronecker product of the two sorted entry lists
    static constexpr std::string_view name = "outer.emit", family = "outer", inputs = "two sparse operands, no shared and no summed label; output = A's labels then B's (or B's then A's)";
    static constexpr std::string_view summary = "emits key(i,j) = keyA[i]*numel(B)+keyB[j], value valA[i]*valB[j] in order, written once and sequentially";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ab,cd->abcd", "S:6x6:0.3 S:6x6:0.3"};
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"out_stored"}, Term{"nA"}, Term{"nB"}};
    static constexpr std::array cold = {Term{"1", 1e-3}, Term{"out_stored", 1.5e-6}};
    static constexpr std::array sources = {Source{SourceKind::Own, "sorted Kronecker emit", "NOT a published algorithm: the Kronecker product of two sorted entry lists is already sorted, so it is emitted in order", true}};
    static constexpr Complexity complexity = {"O(nnzA * nnzB)", "O(nnzA * nnzB) (the output)"};
};

// ---- kernels and their self-registration (priority = registration order within the registry) ----
struct OuterEmitAlg : OuterEmitTraits {   // sparse outer product: nothing to accumulate; Kronecker product of the two sorted entry lists
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_outer(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_outer(E, a, o.coo)) return false; o.format = Format::Coo; o.dims = o.coo.dims; return true; }
};
inline const AutoRegisterAlgorithm<OuterEmitAlg, 170> auto_register_outer_emit{};
}  // namespace logds::AGREE::coo::routes::algo
