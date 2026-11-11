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

// NEW (separate from sddmm.pattern.dense, which is unchanged): the same pattern product with a blocked dot kernel for the backward pass - four consecutive stored cells that share the A row (cells are sorted by
// output key) are computed together from one load of the A vector, and the B rows of the next cells are prefetched (random column indices defeat the hardware prefetcher).
struct SddmmBlockedTraits {
    static constexpr std::string_view name = "sddmm.blocked.dense", family = "sddmm.blocked";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "pattern-restricted einsum, blocked dot kernel: four stored cells sharing the A row per pass (one A load, four FMA chains), software prefetch of the next B rows; same results as sddmm.pattern.dense";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_work"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2e-7}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: four-cell register blocking with a shared A row and software prefetch over the stored-cell list of an SDDMM; the pattern product itself is the one of sddmm.pattern.dense", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD): dot rows, prefetch", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmBlockedAlg : SddmmBlockedTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_blocked(E, a, o); }
};
inline const AutoRegisterAlgorithm<SddmmBlockedAlg, 111> auto_register_sddmm_blocked{};

// NEW: row-panel GEMM. When every output label is in exactly one of the two operands (rows of A x rows of B, no batch label) the pattern product is C = A B^T sampled at the stored cells: C is computed one row panel at a
// time (panel x MB floats, ~1 MB in L2) with the vendor sgemm, and only the stored cells are gathered into the output. No full dense product is ever held, and the FMA work runs at GEMM rate; it pays when the pattern is
// dense enough that nnz*N dot products cost more than cells*N of GEMM (the cost term pat_dflops). Other equations fall back to the dot kernel.
struct SddmmTiledTraits {
    static constexpr std::string_view name = "sddmm.tiled.dense", family = "sddmm.tiled";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "pattern-restricted einsum, row-panel GEMM + gather of the stored cells (L2-sized panels, no full dense product); same results as sddmm.pattern.dense";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_dflops"}, Term{"pat_nnz"}, Term{"pat_work"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_dflops", 7e-8}, Term{"pat_nnz", 2e-6}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: row-panel (cache-blocked) GEMM followed by a gather of the stored cells; the sampled product itself is the one of sddmm.pattern.dense. Panel tiling of a masked GEMM as in Nisa et al. (HiPC 2018) and masked-GEMM work on tiles", "", true},
                                           Source{SourceKind::Library, "vendor BLAS sgemm (MKL / cblas)", "", true}};
    static constexpr Complexity complexity = {"O(cells * N) GEMM work + O(nnz) gather", "O(panel * MB) panel buffer (~1 MB) + the output"};
};
struct SddmmTiledAlg : SddmmTiledTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_tiled(E, a, o); }
};
inline const AutoRegisterAlgorithm<SddmmTiledAlg, 112> auto_register_sddmm_tiled{};

// NEW: cell-vectorised pattern product for short contractions: one SIMD lane per stored cell, a gather of both operands per contraction index and one FMA; no horizontal reduction per cell.
struct SddmmCellvecTraits {
    static constexpr std::string_view name = "sddmm.cellvec.dense", family = "sddmm.cellvec";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "pattern-restricted einsum, cell-vectorised gather-FMA (a vector of stored cells, one gather pair + FMA per contraction index, no per-cell reduction); same results as sddmm.pattern.dense up to summation order";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2.5e-7}, Term{"pat_nnz", 1e-6}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: lane-per-cell gather-FMA over the stored-cell list (the 'K-way' / multi-cell register blocking of the SDDMM literature, lanes as the cell block)", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD): GatherIndex, MulAdd", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmCellvecAlg : SddmmCellvecTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_cellvec(E, a, o); }
};
inline const AutoRegisterAlgorithm<SddmmCellvecAlg, 113> auto_register_sddmm_cellvec{};
}  // namespace logds::AGREE::coo::routes::algo
