// algorithms/star.hpp - the algorithm(s) of the "star" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Registered in star.cpp (object library logds_routes); nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star.hpp"
namespace logds::AGREE::coo::routes::algo {

template <bool Mirror, bool Bitmap> struct StarTraits {   // factorised star: private sums first, then galloping intersection of the sorted (shared-key, partial) lists
    static constexpr std::array equations = {EqId::Dot, EqId::Hadamard, EqId::Star2, EqId::Star3, EqId::Star4};   // the mirror variant too: its probe accepts these once an operand has a mirror (state-dependent: found by the full test run, not by dump_applicability)
    static constexpr std::string_view name = Mirror ? "star.mirror" : (Bitmap ? "star.bitmap" : "star.keys");
    static constexpr std::string_view family = "star", inputs = "all operands sparse; labels = shared prefix then private labels; output a prefix of the shared labels (e.g. sbx,sby,sbz->s)";
    static constexpr std::string_view summary = Mirror ? "reduce each operand over its private labels with its dense mirror (needs the mirror or allow_mirror), then intersect" : Bitmap ? "reduce over private labels, intersect the partial lists with a bitmap over the shared key space" : "reduce over private labels in one linear pass over the sorted keys, intersect by galloping from the shortest list";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"sa,sb,sc->s", "S:8x6:0.4 S:8x6:0.4 S:8x6:0.4", false, false, Mirror};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnz"}, Term{"red"}, Term{"tcells"}, Term{"nsh"}};
    static constexpr auto cold = [] {
        if constexpr (Mirror) return std::array{Term{"tcells", 4.1e-7}, Term{"red", 1.0e-5}};
        else if constexpr (Bitmap) return std::array{Term{"1", 1e-3}, Term{"nnz", 6.0e-7}, Term{"nsh", 3.0e-5}};
        else return std::array{Term{"1", 1.2e-3}, Term{"nnz", 1.48e-6}, Term{"red", 1.5e-5}};
    }();
    static constexpr std::array sources = {Source{SourceKind::Own, "factorised reduce-then-intersect", "NOT a published algorithm (own design). Related work: H. Q. Ngo, E. Porat, C. Re, A. Rudra, Worst-case optimal join algorithms, PODS 2012; T. L. Veldhuizen, Leapfrog Triejoin: a simple, worst-case optimal join algorithm, ICDT 2014; D. Olteanu, J. Zavodny, Factorised representations of query results: size bounds and readability, ICDT 2012", true}};
    static constexpr Complexity complexity = {"O(sum_i nnz_i + intersection of the reduced lists)", "O(sum_i reduced list sizes) + the output"};
};

// ---- kernels (their self-registration, with the priority = registration order, is in star.cpp) ----
template <bool Mirror, bool Bitmap> struct StarAlg : StarTraits<Mirror, Bitmap> {   // factorised star: private sums first, then galloping intersection of the sorted (shared-key, partial) lists
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) {
        if constexpr (Mirror) return kernels::probe_star(E, a, f) && (kernels::all_mirrors(a) || param("allow_mirror") > 0);
        else return kernels::probe_star(E, a, f);
    }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_star(E, a, o, Mirror, Bitmap); }
};
}  // namespace logds::AGREE::coo::routes::algo
