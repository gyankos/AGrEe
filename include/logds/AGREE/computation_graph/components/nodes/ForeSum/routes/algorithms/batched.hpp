// algorithms/batched.hpp - the algorithm(s) of the "batched" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Scanned by python/logds/AGREE/data_gen/gen_algorithm_wiring.py into algorithms/wiring.hpp; nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/batched/batched.hpp"
namespace logds::AGREE::coo::routes::algo {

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

// ---- kernels and their self-registration (priority = registration order within the registry) ----
template <bool Mkl, bool Dense> struct BatchedAlg : BatchedTraits<Mkl, Dense> {   // C[b,p,:] = sum_q S[b,p,q] D[b,q,:] over the LIVE rows only; result RowSparse (live rows) or dense (calloc'd, live rows written)
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_batched(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { static const auto f = kernels::run_batched(Mkl, Dense); return f(E, a, o); }
};
inline const AutoRegisterAlgorithm<BatchedAlg<false, false>, 10> auto_register_batched_own_rowsparse{};
inline const AutoRegisterAlgorithm<BatchedAlg<true, false>, 20> auto_register_batched_mkl_rowsparse{};
inline const AutoRegisterAlgorithm<BatchedAlg<false, true>, 30> auto_register_batched_own_dense{};
inline const AutoRegisterAlgorithm<BatchedAlg<true, true>, 40> auto_register_batched_mkl_dense{};
template <bool Mkl, bool Dense> struct BatchedStreamAlg : BatchedStreamTraits<Mkl, Dense> {   // the same product consumed in bounded batches of live rows (bounded memory whatever the batch count)
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_batched(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { static const auto f = kernels::run_batched_stream(Mkl, Dense); return f(E, a, o); }
};
inline const AutoRegisterAlgorithm<BatchedStreamAlg<false, false>, 50> auto_register_batched_stream_own_rowsparse{};
inline const AutoRegisterAlgorithm<BatchedStreamAlg<false, true>, 60> auto_register_batched_stream_own_dense{};
inline const AutoRegisterAlgorithm<BatchedStreamAlg<true, false>, 70> auto_register_batched_stream_mkl_rowsparse{};
inline const AutoRegisterAlgorithm<BatchedStreamAlg<true, true>, 80> auto_register_batched_stream_mkl_dense{};
}  // namespace logds::AGREE::coo::routes::algo
