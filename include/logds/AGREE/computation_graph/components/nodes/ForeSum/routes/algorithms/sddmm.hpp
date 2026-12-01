// algorithms/sddmm.hpp - the algorithm(s) of the "sddmm" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Registered in sddmm.cpp (object library logds_routes); nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
namespace logds::AGREE::coo::routes::algo {

struct SddmmPatternTraits {   // the gradient of a fixed-mask sparse parameter: only the cells of the output pattern are computed
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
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

// ---- kernels (their self-registration, with the priority = registration order, is in sddmm.cpp) ----
struct SddmmPatternAlg : SddmmPatternTraits {   // the gradient of a fixed-mask sparse parameter: only the cells of the output pattern are computed
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm(E, a, o); }
};

// NEW (separate from sddmm.pattern.dense, which is unchanged): the same pattern product with a blocked dot kernel for the backward pass - four consecutive stored cells that share the A row (cells are sorted by
// output key) are computed together from one load of the A vector, and the B rows of the next cells are prefetched (random column indices defeat the hardware prefetcher).
struct SddmmBlockedTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.blocked.dense", family = "sddmm.blocked";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "pattern-restricted einsum, blocked dot kernel: four stored cells sharing the A row per pass (one A load, four FMA chains), software prefetch of the next B rows; same results as sddmm.pattern.dense";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"1"}, Term{"pat_work"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2e-7}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: four-cell register blocking with a shared A row and software prefetch over the stored-cell list of an SDDMM; the pattern product itself is the one of sddmm.pattern.dense", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD): dot rows, prefetch", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmBlockedAlg : SddmmBlockedTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_blocked(E, a, o); }
};

// NEW: row-panel GEMM. When every output label is in exactly one of the two operands (rows of A x rows of B, no batch label) the pattern product is C = A B^T sampled at the stored cells: C is computed one row panel at a
// time (panel x MB floats, ~1 MB in L2) with the vendor sgemm, and only the stored cells are gathered into the output. No full dense product is ever held, and the FMA work runs at GEMM rate; it pays when the pattern is
// dense enough that nnz*N dot products cost more than cells*N of GEMM (the cost term pat_dflops). Other equations fall back to the dot kernel.
struct SddmmTiledTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.tiled.dense", family = "sddmm.tiled";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "pattern-restricted einsum, row-panel GEMM + gather of the stored cells (L2-sized panels, no full dense product); same results as sddmm.pattern.dense";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"1"}, Term{"pat_dflops"}, Term{"pat_nnz"}, Term{"pat_work"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_dflops", 7e-8}, Term{"pat_nnz", 2e-6}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: row-panel (cache-blocked) GEMM followed by a gather of the stored cells; the sampled product itself is the one of sddmm.pattern.dense. Panel tiling of a masked GEMM as in Nisa et al. (HiPC 2018) and masked-GEMM work on tiles", "", true},
                                           Source{SourceKind::Library, "vendor BLAS sgemm (MKL / cblas)", "", true}};
    static constexpr Complexity complexity = {"O(cells * N) GEMM work + O(nnz) gather", "O(panel * MB) panel buffer (~1 MB) + the output"};
};
struct SddmmTiledAlg : SddmmTiledTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_tiled(E, a, o); }
};

// NEW: cell-vectorised pattern product for short contractions: one SIMD lane per stored cell, a gather of both operands per contraction index and one FMA; no horizontal reduction per cell.
struct SddmmCellvecTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.cellvec.dense", family = "sddmm.cellvec";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "pattern-restricted einsum, cell-vectorised gather-FMA (a vector of stored cells, one gather pair + FMA per contraction index, no per-cell reduction); same results as sddmm.pattern.dense up to summation order";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2.5e-7}, Term{"pat_nnz", 1e-6}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: lane-per-cell gather-FMA over the stored-cell list (the 'K-way' / multi-cell register blocking of the SDDMM literature, lanes as the cell block)", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD): GatherIndex, MulAdd", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmCellvecAlg : SddmmCellvecTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_cellvec(E, a, o); }
};

// NEW route sddmm.pattern.coo: compact result (a Coo over the pattern's cells, native Coo): the dot kernel of sddmm.pattern.dense without the dense output (no zero-fill of rows*cols floats, no scatter)
struct SddmmCooTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.pattern.coo", family = "sddmm.coo";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "compact result (a Coo over the pattern's cells, native Coo): the dot kernel of sddmm.pattern.dense without the dense output (no zero-fill of rows*cols floats, no scatter)";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 3e-07}, Term{"pat_nnz", 1e-06}, Term{"pat_opcells", 7e-07}, Term{"pat_tflops", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: compact (nnz-sized) result of the SDDMM; the gradient of a sparse parameter with a fixed mask has exactly the stored cells", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmCooAlg : SddmmCooTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_coo(E, a, o); }
};

// NEW route sddmm.blocked.coo: compact (Coo) result with the blocked dot kernel (4 cells sharing the A row, prefetch)
struct SddmmBlockedCooTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.blocked.coo", family = "sddmm.blocked.coo";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "compact (Coo) result with the blocked dot kernel (4 cells sharing the A row, prefetch)";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2e-07}, Term{"pat_nnz", 1e-06}, Term{"pat_opcells", 7e-07}, Term{"pat_tflops", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: blocked dot kernel with a compact result", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmBlockedCooAlg : SddmmBlockedCooTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_blocked_coo(E, a, o); }
};

// NEW route sddmm.cellvec.coo: compact (Coo) result with the cell-vectorised gather-FMA kernel, which reads a strided contraction directly (no operand transposes)
struct SddmmCellvecCooTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.cellvec.coo", family = "sddmm.cellvec.coo";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "compact (Coo) result with the cell-vectorised gather-FMA kernel, which reads a strided contraction directly (no operand transposes)";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2.5e-07}, Term{"pat_nnz", 1e-06}, Term{"pat_opcells", 0}, Term{"pat_tflops", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: lane-per-cell gather-FMA with strides, compact result", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmCellvecCooAlg : SddmmCellvecCooTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_cellvec_coo(E, a, o); }
};

// NEW route sddmm.colsorted.dense: blocked dot kernel over the cells in B-row order (a B row stays hot, the A rows stream: the CSC counterpart of the blocked kernel), dense result
struct SddmmColsortedDenseTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.colsorted.dense", family = "sddmm.colsorted";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "blocked dot kernel over the cells in B-row order (a B row stays hot, the A rows stream: the CSC counterpart of the blocked kernel), dense result";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2e-07}, Term{"pat_nnz", 1.5e-06}, Term{"pat_opcells", 7e-07}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: asymmetric dual-format iteration (CSR order for A, CSC order for B) of the SDDMM", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmColsortedDenseAlg : SddmmColsortedDenseTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_colsorted(E, a, o); }
};

// NEW route sddmm.colsorted.coo: blocked dot kernel over the cells in B-row order, compact (Coo) result
struct SddmmColsortedCooTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.colsorted.coo", family = "sddmm.colsorted.coo";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "blocked dot kernel over the cells in B-row order, compact (Coo) result";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2e-07}, Term{"pat_nnz", 1.5e-06}, Term{"pat_opcells", 7e-07}, Term{"pat_tflops", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: CSC-order SDDMM with a compact result", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmColsortedCooAlg : SddmmColsortedCooTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_colsorted_coo(E, a, o); }
};

// NEW route sddmm.fused.dense: 3+ operands, no dense intermediate: every stored cell walks all contracted labels; dense result
struct SddmmFusedDenseTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.fused.dense", family = "sddmm.fused";
    static constexpr std::string_view inputs = "dense operands (>= 3) + an output pattern (Request::out_pattern); result dense, zero outside the pattern";
    static constexpr std::string_view summary = "3+ operands, no dense intermediate: every stored cell walks all contracted labels; dense result";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = Witness{"bk,hk,ih->bi", "D:9x6 D:5x6 D:23x5 O:9x23:0.2", true, true};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_fwork"}, Term{"pat_nnz"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_fwork", 7e-7}, Term{"pat_nnz", 1e-6}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: the >= 3-operand pattern product evaluated per stored cell without the dense intermediate (the 'merged chain' SDDMM of the discussion); pays when nnz * all contracted extents is below the intermediate's cost", "", true}};
    static constexpr Complexity complexity = {"O(nnz(pattern) * product of all contracted extents)", "O(1) beyond the output"};
};
struct SddmmFusedDenseAlg : SddmmFusedDenseTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm_fused(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_fused(E, a, o); }
};

// NEW route sddmm.fused.coo: 3+ operands, no dense intermediate, compact (Coo) result
struct SddmmFusedCooTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.fused.coo", family = "sddmm.fused.coo";
    static constexpr std::string_view inputs = "dense operands (>= 3) + an output pattern (Request::out_pattern); result a Coo over the pattern's cells";
    static constexpr std::string_view summary = "3+ operands, no dense intermediate, compact (Coo) result";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = Witness{"bk,hk,ih->bi", "D:9x6 D:5x6 D:23x5 O:9x23:0.2", true, true};
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_fwork"}, Term{"pat_nnz"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_fwork", 7e-7}, Term{"pat_nnz", 1e-6}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: the >= 3-operand pattern product evaluated per stored cell without the dense intermediate (the 'merged chain' SDDMM of the discussion); pays when nnz * all contracted extents is below the intermediate's cost", "", true}};
    static constexpr Complexity complexity = {"O(nnz(pattern) * product of all contracted extents)", "O(1) beyond the output"};
};
struct SddmmFusedCooAlg : SddmmFusedCooTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm_fused(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_fused_coo(E, a, o); }
};

// NEW route sddmm.strip.dense: blocked dot kernel over the contraction in chunks of 512 floats (long contractions stay in L1), dense result
struct SddmmStripDenseTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.strip.dense", family = "sddmm.strip";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "blocked dot kernel over the contraction in chunks of 512 floats (long contractions stay in L1), dense result";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"cells"}, Term{"out_far"}, Term{"cells_big"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2e-07}, Term{"pat_nnz", 1.5e-6}, Term{"pat_opcells", 7e-7}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: strip-mined (contraction-blocked) SDDMM", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmStripDenseAlg : SddmmStripDenseTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_strip(E, a, o); }
};

// NEW route sddmm.strip.coo: strip-mined blocked dot kernel, compact (Coo) result
struct SddmmStripCooTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.strip.coo", family = "sddmm.strip.coo";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "strip-mined blocked dot kernel, compact (Coo) result";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_work"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"pat_work_lo"}, Term{"pat_work_hi"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 2e-07}, Term{"pat_nnz", 1.5e-6}, Term{"pat_opcells", 7e-7}, Term{"pat_tflops", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: strip-mined SDDMM, compact result", "", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmStripCooAlg : SddmmStripCooTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_strip_coo(E, a, o); }
};

// NEW route sddmm.tilemask.dense: block-masked GEMM: only the 32x64 tiles that hold a stored cell are multiplied (sgemm per tile), the cells are gathered from the tile; dense result
struct SddmmTilemaskDenseTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.tilemask.dense", family = "sddmm.tilemask";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "block-masked GEMM: only the 32x64 tiles that hold a stored cell are multiplied (sgemm per tile), the cells are gathered from the tile; dense result";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_dflops"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"pat_work_lo"}, Term{"pat_work_hi"}, Term{"cells"}, Term{"out_far"}, Term{"cells_big"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_dflops", 7e-08}, Term{"pat_nnz", 1.5e-6}, Term{"pat_opcells", 7e-7}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: tile-occupancy (bitmask-level) masked GEMM for the sampled product", "", true},
                                           Source{SourceKind::Library, "vendor BLAS sgemm (MKL / cblas)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmTilemaskDenseAlg : SddmmTilemaskDenseTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_tilemask(E, a, o); }
};

// NEW route sddmm.tilemask.coo: block-masked GEMM, compact (Coo) result
struct SddmmTilemaskCooTraits {
    static constexpr auto equations = kEqNone;   // the gradient of a sparse parameter: undeclared structures only
    static constexpr std::string_view name = "sddmm.tilemask.coo", family = "sddmm.tilemask.coo";
    static constexpr std::string_view inputs = SddmmPatternTraits::inputs;
    static constexpr std::string_view summary = "block-masked GEMM, compact (Coo) result";
    static constexpr std::string_view backward_of = SddmmPatternTraits::backward_of;
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = SddmmPatternTraits::witness;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_dflops"}, Term{"pat_nnz"}, Term{"pat_opcells"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"pat_work_lo"}, Term{"pat_work_hi"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_dflops", 7e-08}, Term{"pat_nnz", 1.5e-6}, Term{"pat_opcells", 7e-7}, Term{"pat_tflops", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: tile-occupancy masked GEMM, compact result", "", true},
                                           Source{SourceKind::Library, "vendor BLAS sgemm (MKL / cblas)", "", true}};
    static constexpr Complexity complexity = SddmmPatternTraits::complexity;
};
struct SddmmTilemaskCooAlg : SddmmTilemaskCooTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return kernels::run_sddmm_tilemask_coo(E, a, o); }
};
}  // namespace logds::AGREE::coo::routes::algo
