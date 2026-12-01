// algorithms/dfused.hpp - the fused DENSE star kernels (dense_fused.hpp) as a route: the engine's meta gate ran them as its "Dense" class, outside the registry, so the learned decision could not choose them.
// Registered in dfused.cpp (object library logds_routes); nothing else lists these algorithms.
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
    static constexpr std::array equations = {EqId::Star2, EqId::Star3, EqId::Star4};   // (the gradient einsums of a star input are other structures: undeclared, never prefiltered)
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

// ---- the forward star kernels, each as its own (non-automatic) route: the decision can be asked to run StarFused or StarPresum, and the fit prices each one; dfused.star.dense stays the kernel's own choice (and the only one for the gradient) ----
using DfstarBase = DfstarTraits;   // (an alias: the configure-time registration check reads every struct derived from a traits type as a kernel to register)
template <dense_fused::Kernel K> struct DfstarKernelTraits : DfstarBase {
    static_assert(K == dense_fused::Kernel::StarFused || K == dense_fused::Kernel::StarPresum);
    static constexpr std::string_view name = K == dense_fused::Kernel::StarFused ? "dfused.star.fused" : "dfused.star.presum";
    static constexpr std::string_view inputs = "forward star contraction sbx,sby,sbz->s (2..4 operands, dense; a sparse one through its dense twin)";
    static constexpr std::string_view summary = K == dense_fused::Kernel::StarFused ? "per (s,b) the row sums of every operand are multiplied at once while the operands stream once (star_fused)"
                                                                                  : "the row sums of every operand taken first into small [S*B] buffers, then multiplied and summed over b (star_presum; fits when those buffers stay in cache)";
    static constexpr bool automatic = false;   // dfused.star.dense (the kernel's own selector) is the automatic one
};
template <dense_fused::Kernel K> struct DfstarKernelAlg : DfstarKernelTraits<K> {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_dfstar_fwd(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { static const auto fn = kernels::run_dfstar_forced(K); return fn(E, a, o); }
};

// ---- dense chain3 "ab,bc,cd->ad": Y = X W1 W2, one route per fused kernel ----
template <dense_fused::Kernel K> struct DfchainTraits {
    static_assert(K == dense_fused::Kernel::ChainRowblock || K == dense_fused::Kernel::ChainAssoc || K == dense_fused::Kernel::ChainTile);
    static constexpr bool Row = K == dense_fused::Kernel::ChainRowblock, Assoc = K == dense_fused::Kernel::ChainAssoc;
    static constexpr std::string_view name = Row ? "dfused.chain3.rowblock" : Assoc ? "dfused.chain3.assoc" : "dfused.chain3.tile", family = "dfused";
    static constexpr std::string_view inputs = "dense chain ab,bc,cd->ad (three operands, canonical label order; a sparse operand through its dense twin)";
    static constexpr std::string_view summary = Row ? "row blocks of X: T = Xblk W1 stays in a small buffer (L1/L2), Yblk = T W2 straight after it; the A x C intermediate never reaches memory (two library GEMMs per block)"
                                              : Assoc ? "re-association: (W1 W2) first, then X (W1 W2); fewer flops when D < C and A is large (same value up to rounding)"
                                                      : "own Highway kernel: 4 rows x vector-wide column chunks of the intermediate in registers, the second product folded in, all-zero x groups skipped";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ab,bc,cd->ad", "D:6x5 D:5x4 D:4x3", false};
    static constexpr std::array equations = {EqId::Chain3};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = false, parallel = false, exploits_pattern = false, dense_args = true;   // not automatic: measured not to beat one large library GEMM (dense_fused.hpp); the decision may still be asked to try it
    static constexpr std::array library = {Term{"1"}, Term{"anumel"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array<Term, 0> cold = {};
    static constexpr std::array sources = {Source{SourceKind::Own, Row ? "row-blocked chain product" : Assoc ? "matrix-chain re-association" : "register-tiled fused chain", "Chain-order choice is textbook (Cormen et al., Introduction to Algorithms, matrix-chain multiplication); the fusion and the Highway kernels are own."}};
    static constexpr Complexity complexity = {Assoc ? "O(BCD + ABD)" : "O(ABC + ACD)", Row ? "O(block*C) + the output" : "the output (+ B x D for the re-association)"};
};
template <dense_fused::Kernel K> struct DfchainAlg : DfchainTraits<K> {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_dfchain(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { static const auto fn = kernels::run_dfchain(K); return fn(E, a, o); }
};

// every dense_fused kernel is run by a route (the gradient kernel by dfused.star.dense): a kernel added to the enum without a route does not compile
static_assert(all_kernels_routed(std::array{dense_fused::Kernel::None, dense_fused::Kernel::StarFused, dense_fused::Kernel::StarPresum, dense_fused::Kernel::StarBwd, dense_fused::Kernel::ChainRowblock, dense_fused::Kernel::ChainAssoc, dense_fused::Kernel::ChainTile},
                                std::array{dense_fused::Kernel::StarFused, dense_fused::Kernel::StarPresum, dense_fused::Kernel::StarBwd, dense_fused::Kernel::ChainRowblock, dense_fused::Kernel::ChainAssoc, dense_fused::Kernel::ChainTile}, dense_fused::Kernel::None));
}  // namespace logds::AGREE::coo::routes::algo
