// algorithms/tape.hpp - the universal einsum tape (tape.hpp) as a route: the fallback tier. NOT automatic: the registry never ranks it against the specialised routes (the experiments' queries are all covered by those);
// it runs when no route applies (run_routed's last resort), or when forced by name. Registered in compiled_tape.cpp (object library logds_routes); nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
namespace logds::AGREE::coo::routes::algo {

struct TapeTraits {
    static constexpr auto equations = kEqAll;   // any equation
    static constexpr std::string_view name = "tape.compose", family = "tape";
    static constexpr std::string_view inputs = "any einsum without a repeated output label; every operand dense (a sparse one through its dense twin, else densified); up to 8 operands";
    static constexpr std::string_view summary = "compiled tape: private labels summed first (vector row reduce), operands left with one label sequence contracted by ONE fused Hadamard-reduce, the rest pairwise by a strided iterator (vectorised innermost axis, diagonals by summed strides) or, for a large GEMM-shaped pair, cache-sized packed tiles and an FMA micro-kernel";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"sbx,sby,sbz->s", "D:3x4x5 D:3x4x6 D:3x4x2", false};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = false, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"cells"}};
    static constexpr std::array cold = {Term{"1", 1e3}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: universal einsum tape", "Blueprint from the project owner: a compile-time planner (private-label factorisation, n-way Hadamard-reduce, greedy pairwise tree, dispatch to strided-iterator / tile-and-pack fallbacks, liveness arena). Related: the strided TensorIterator of dense array libraries; GotoBLAS-style packing (Goto and van de Geijn, TOMS 34(3), 2008).", false}};
    static constexpr Complexity complexity = {"O(product of all label extents) per pairwise step", "O(largest intermediate)"};
};
struct TapeAlg : TapeTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_tape(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_tape(E, a, o); }
};
}  // namespace logds::AGREE::coo::routes::algo
