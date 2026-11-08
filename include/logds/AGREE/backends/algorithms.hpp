// algorithms.hpp - the algorithms of the route registry as types: every decision-relevant property (family, phase, native format, automatic / parallel / exploits_pattern, cost-model terms, cold-start
// coefficients, sources, complexity) is a constexpr member of one traits struct. The kernels (probe / run) are the only part left in src/backends/routes_builtin.cpp: `struct XAlg : XTraits<...> { probe; run; }`.
//
// Used by:
//   - the registry:  register_algorithm<XAlg>() builds the runtime Route from the traits (algorithm.hpp);
//   - this file:     family_id / strategy_id for the numeric route features (the algorithms themselves are NOT listed here: each kernel registers itself, algorithm.hpp);
//   - the tables:    route_traits(route) -> the numeric r.* columns of table.csv (family, native format, phase, parallel, exploits pattern, automatic, planner strategy): what a CART / gate can use to tell routes apart;
//   - the tests:     the registry is walked (algorithm_entries()): every registered algorithm must exist as a route, declare a witness and pass it.
#pragma once
#include <array>
#include <string_view>
#include <type_traits>
#include <utility>
#include "algorithm.hpp"
#include "tspmm.hpp"
namespace logds::AGREE::coo::routes::algo {

// ---- the algorithms as types (algorithm.hpp): metadata, cost-model terms, sources and complexity next to the kernel they describe --------------------------------------------------------------------
// Sources: kind Literature = a published algorithm, Library = the routine of a library that is called, Own = designed in this repository (related work named in the note). Citations are given from the
// authors' publications as remembered when this was written and are to be checked against the originals before they are quoted elsewhere.

constexpr Source kGustavson{SourceKind::Literature, "F. G. Gustavson, Two fast algorithms for sparse matrices: multiplication and permuted transposition, ACM Transactions on Mathematical Software, 1978, doi:10.1145/355791.355796", "", true};
constexpr Source kMklSpmm{SourceKind::Library, "Intel oneMKL Sparse BLAS: mkl_sparse_s_create_csr + mkl_sparse_s_mm (row-major)", "", true};   // checked against the calls in batched.cpp


template <bool Mkl, bool Dense> struct BatchedTraits {   // C[b,p,:] = sum_q S[b,p,q] D[b,q,:] over the LIVE rows only; result RowSparse (live rows) or dense (calloc'd, live rows written)
    static constexpr std::string_view name = Mkl ? (Dense ? "batched.mkl.dense" : "batched.mkl.rowsparse") : (Dense ? "batched.own.dense" : "batched.own.rowsparse");
    static constexpr std::string_view family = "batched", inputs = "batched sparse S[b,m,k] (identity order) x dense D[b,k,n]; batch label shared";
    static constexpr std::string_view summary = Mkl ? "live rows compacted into one CSR, one MKL SpMM into a compact block (pattern arrays cached per pattern)" : "own row kernel over the live rows: register accumulator, SIMD over N, pattern arrays cached";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"bij,bjk->bik", "S:2x16x16:0.2 D:2x16x8"};
    static constexpr Format native = Dense ? Format::Dense : Format::RowSparse;
    static constexpr bool automatic = true, parallel = true, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"cells"}, Term{"touch"}, Term{"out_far"}, Term{"nnzN*inv_thr"}, Term{"liveN*inv_thr"}, Term{"cells*inv_thr"}, Term{"par"}};
    static constexpr auto cold = [] {
        if constexpr (!Mkl && !Dense) return std::array{Term{"1", 6.6e-4}, Term{"liveN", 1.8e-6}, Term{"nnzN", 1.62e-7}};
        else if constexpr (Mkl && !Dense) return std::array{Term{"1", 2.1e-3}, Term{"liveN", 4.7e-7}, Term{"nnzN", 1.35e-7}};
        else if constexpr (!Mkl && Dense) return std::array{Term{"cells", 1.34e-7}, Term{"liveN", 1.76e-6}, Term{"nnzN", 1.54e-7}};
        else return std::array{Term{"cells", 1.73e-7}, Term{"liveN", 7.4e-7}, Term{"nnzN", 1.37e-7}};
    }();
    static constexpr std::array sources = {Mkl ? kMklSpmm : Source{SourceKind::Own, "row-wise product over live rows", "NOT a published algorithm: the row-by-row formulation follows Gustavson 1978; the live-row restriction, the register-accumulator SIMD kernel and the delivery formats (RowSparse / calloc'd dense) are this repository's", true}, kGustavson};
    static constexpr Complexity complexity = {"O(nnz*N + live_rows*N)", "O(live_rows*N) (RowSparse) / O(Bt*M*N) virtual (dense: untouched pages are not written)"};
};
template <bool Mkl, bool Dense> struct BatchedStreamTraits {   // the same product consumed in bounded batches of live rows (bounded memory whatever the batch count)
    static constexpr std::string_view name = Mkl ? (Dense ? "batched.mkl.stream.dense" : "batched.mkl.stream.coo") : (Dense ? "batched.own.stream.dense" : "batched.own.stream.coo");
    static constexpr std::string_view family = "batched", inputs = "batched sparse S[b,m,k] x dense D[b,k,n]; result delivered after a streamed evaluation", summary = "bounded-memory variant of the batched product: live rows processed in blocks, the result assembled at the end";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"bij,bjk->bik", "S:2x16x16:0.2 D:2x16x8"};
    static constexpr Format native = Dense ? Format::Dense : Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnzN"}, Term{"liveN"}, Term{"cells"}, Term{"P4"}, Term{"H2"}, Term{"live"}, Term{"touch"}, Term{"nnzN*inv_thr"}, Term{"liveN*inv_thr"}, Term{"par"}, Term{"out_stored"}};
    static constexpr std::array<Term, 0> cold = {};
    static constexpr std::array sources = {Mkl ? kMklSpmm : Source{SourceKind::Own, "streamed live-row kernel", "NOT a published algorithm: the live-row kernel above evaluated in bounded blocks", true}};
    static constexpr Complexity complexity = {"O(nnz*N + live_rows*N)", "O(block*N) working set + the result"};
};
template <tspmm::Kernel K> struct TspmmTraits {   // out[b,c,:] = sum_r S[b,r,c] G[b,r,:]: the backward of a sparse input, dD = X^T g
    static constexpr bool L1 = K == tspmm::Kernel::L1Workspace;
    static constexpr std::string_view name = L1 ? "tspmm.l1ws.dense" : "tspmm.csc.dense";
    static constexpr std::string_view family = "tspmm", inputs = "transposed product: sparse S[b,r,c] (identity order, any stored order) x dense G[b,r,n] -> dense [b,c,n]";
    static constexpr std::string_view summary = L1 ? "scatter v*G[r,:] of every nonzero of a batch into an L1/L2-resident C x N workspace, one streaming copy to the output" : "loop inversion through a cached CSC index: every output row accumulated in registers and written once";
    static constexpr std::string_view backward_of = "batched.* / spgemm.* / ndvec.einsum (dD of Y = S.D, a sparse operand times a dense one)";
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Witness witness = Witness{"bij,bik->bjk", "S:2x16x12:0.2 D:2x16x8", true};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnzN"}, Term{"liveN"}, Term{"cells"}, Term{"out_far"}, Term{"ws_cells"}};
    static constexpr std::array<Term, 0> cold = {};
    static constexpr std::array sources = {L1 ? Source{SourceKind::Own, "L1 workspace outer-product scatter", "NOT a published algorithm (own design). Related work: A. Buluc, J. T. Fineman, M. Frigo, J. R. Gilbert, C. E. Leiserson, Parallel sparse matrix-vector and matrix-transpose-vector multiplication using compressed sparse blocks, SPAA 2009, pp. 233-244", true}
                                              : Source{SourceKind::Literature, "CSC loop inversion for the transposed product: standard technique (e.g. Y. Saad, Iterative Methods for Sparse Linear Systems, 2nd ed., SIAM 2003, ch. 3 on sparse storage and matrix-vector products)", "reference to be checked (textbook chapter from memory)", false}};
    static constexpr Complexity complexity = {"O(nnz*N)", L1 ? "O(C*N) workspace + the output" : "O(nnz) CSC index (cached per pattern) + the output"};
};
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
template <bool Mirror, bool Bitmap> struct StarTraits {   // factorised star: private sums first, then galloping intersection of the sorted (shared-key, partial) lists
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
struct SpgemmTwoPhaseTraits {   // C = A.B for two sparse matrices, Gustavson with a symbolic pass
    static constexpr std::string_view name = "spgemm.twophase", family = "spgemm", inputs = "two sparse matrices in identity level order, one contracted label";
    static constexpr std::string_view summary = "Gustavson row-by-row with a dense accumulator and a stamp array; a symbolic pass sizes every output row exactly, the numeric pass fills the result in place";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ij,jk->ik", "S:24x16:0.2 S:16x12:0.2"};
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"flops"}, Term{"out_nnz"}, Term{"rows_ne"}, Term{"nA"}};
    static constexpr std::array cold = {Term{"1", 5e-3}, Term{"flops", 4e-6}, Term{"out_nnz", 1.5e-5}};
    static constexpr std::array sources = {kGustavson, Source{SourceKind::Literature, "Y. Nagasaka, S. Matsuoka, A. Azad, A. Buluc, High-performance sparse matrix-matrix products on Intel KNL and multicore architectures, ICPP 2018, doi:10.1145/3229710.3229720", "two-phase (symbolic + numeric) organisation", true}};
    static constexpr Complexity complexity = {"O(flops + output emit), flops = sum over A[i,k] of nnz(B[k,:])", "O(N) accumulator + O(nnz(C))"};
};

// numeric identities for the table columns (the order is part of the data: new entries are appended)
inline constexpr std::array<std::string_view, 10> kFamilies = {"batched", "chain", "ndvec", "outer", "sddmm", "spgemm", "star", "stream", "tspmm", "other"};
// planner strategies in the order of the legacy planner's registration (plan.<family>.<strategy>.*); 0 in the table column = not a planner route, 1 = the legacy planner choosing by itself, 2.. = these, forced
inline constexpr std::array<std::string_view, 7> kStrategyNames = {"join", "dense_full", "dense_tiled", "mkl_spmm", "gemm", "pairwise", "chain_fused"};
constexpr int family_id(std::string_view f) { for (std::size_t i = 0; i + 1 < kFamilies.size(); ++i) if (kFamilies[i] == f) return static_cast<int>(i); return static_cast<int>(kFamilies.size()) - 1; }
constexpr int strategy_id(std::string_view route) {
    if (route.substr(0, 7) == "legacy.") return 1;
    if (route.substr(0, 5) != "plan.") return 0;
    for (std::size_t i = 0; i < kStrategyNames.size(); ++i) { const auto p = route.find(kStrategyNames[i]); if (p != std::string_view::npos && route[p - 1] == '.') return static_cast<int>(i) + 2; }
    return 0;
}
}  // namespace logds::AGREE::coo::routes::algo
