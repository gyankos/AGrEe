// algorithms/sddmm.hpp - the algorithm(s) of the "sddmm" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Scanned by scripts/gen_algorithm_wiring.py into algorithms/wiring.hpp; nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/backends/algorithm.hpp"
#include "logds/AGREE/backends/algorithms.hpp"
#include "logds/AGREE/backends/algorithms/support.hpp"
#include "logds/AGREE/backends/sddmm.hpp"
namespace logds::AGREE::coo::routes::algo {

struct SddmmPatternTraits {   // the gradient of a fixed-mask sparse parameter: only the cells of the output pattern are computed
    static constexpr std::string_view name = "sddmm.pattern.dense", family = "sddmm";
    static constexpr std::string_view inputs = "dense operands (>= 2) + an output pattern (Request::out_pattern); result dense, zero outside the pattern";
    static constexpr std::string_view summary = "sampled dense-dense product generalised: out[c] = sum over contracted labels of the product of the operands at the stored cells; >= 3 operands: dense intermediate first, then one binary pattern product; contiguous contraction by SIMD dot rows";
    static constexpr std::string_view backward_of = "ndvec.einsum / batched.* (dP of a sparse parameter P whose mask is fixed: the gradient restricted to P's pattern)";
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = Witness{"ik,jk->ij", "D:16x8 D:12x8 O:16x12:0.2", true, true};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_work"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 3e-7}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Literature, "I. Nisa, A. Sukumaran-Rajam, S. E. Kurt, C. Hong, P. Sadayappan, Sampled Dense Matrix Multiplication for High-Performance Machine Learning, HiPC 2018, pp. 32-41", "SDDMM (a GPU/ML formulation); the generalisation to >= 3 operands with a dense intermediate, to strided contractions and to the CPU/Highway kernel is this repository's", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD): dot rows", "", true}};
    static constexpr Complexity complexity = {"O(nnz(pattern) * K) for two operands; O(T flops + nnz(pattern) * H) with a dense intermediate of T cells", "O(T cells) intermediate + the output"};
};

// ---- kernels and their self-registration (priority = registration order within the registry) ----
struct SddmmPatternAlg : SddmmPatternTraits {   // the gradient of a fixed-mask sparse parameter: only the cells of the output pattern are computed
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm(E, a, o); }
};
inline const AutoRegisterAlgorithm<SddmmPatternAlg, 110> auto_register_sddmm_pattern{};
}  // namespace logds::AGREE::coo::routes::algo
