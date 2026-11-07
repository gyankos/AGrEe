// routes_builtin.cpp - the built-in routes, registered exactly like a user route: probe (features from headers / cached statistics), model (default coefficients from the sweeps; tune.hpp refits
// them), run. Families: batched (live-row products), star (factorised reduce-then-intersect), outer (Kronecker emit), rows (RowSparse chain), spgemm (Gustavson), and a `legacy.<family>.<format>`
// route per family that runs the general planner (AutoOptions::routes = false) so that the specialised kernels and the planner are ranked by the same kind of model.
#include <atomic>
#include <fstream>
#include <map>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include "logds/AGREE/backends/algorithm.hpp"
#include "logds/AGREE/backends/batched.hpp"
#include "logds/AGREE/backends/tspmm.hpp"
#include "logds/AGREE/backends/sddmm.hpp"
#include "logds/AGREE/backends/learned_prior.hpp"
#include "logds/AGREE/backends/nd_vec.hpp"
#include "logds/AGREE/backends/outer.hpp"
#include "logds/AGREE/backends/routes.hpp"
#include "logds/AGREE/backends/row_sparse.hpp"
#include "logds/AGREE/backends/sparse_dispatch.hpp"
#include "logds/AGREE/backends/spgemm.hpp"
#include "logds/AGREE/backends/star.hpp"
namespace logds::AGREE::coo::routes {
namespace {
// cold-start models fitted by `tune_routes fit` + `tune_routes emit` on the dev box: the whole models file (term models, delivery models, training ranges, plan memory, parameters) as text;
// routes_defaults.inc is regenerated, never edited by hand
const char* const kDefaultModels =
#include "routes_defaults.inc"
;
using Probe = std::function<bool(const Equation&, const std::vector<Arg>&, Feat&)>;
std::string text_of(const Equation& E) { return std::string(E.text.data(), E.text_len); }
struct Ids { int out_cells = feature_id("out_cells"), out_stored = feature_id("out_stored"), nnz = feature_id("nnz"), N = feature_id("N"), live = feature_id("live"), cells = feature_id("cells"), P4 = feature_id("P4"), H2 = feature_id("H2"), touch = feature_id("touch"),
    nnzN = feature_id("nnzN"), liveN = feature_id("liveN"), k = feature_id("k"), nsh = feature_id("nsh"), red = feature_id("red"), tcells = feature_id("tcells"), flops = feature_id("flops"), out_nnz = feature_id("out_nnz"),
    rows_ne = feature_id("rows_ne"), rowsNZ = feature_id("rowsNZ"), rowsZ = feature_id("rowsZ"), nA = feature_id("nA"), nB = feature_id("nB"); };
const Ids& I() { static const Ids i; return i; }

// ---- probes -----------------------------------------------------------------------------------------------------------------------------------
bool probe_batched(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    batched::Shape sh;
    if (!E.valid || !batched::shape(text_of(E), a, sh) || sh.Bt <= 1) return false;
    const double rows = static_cast<double>(sh.Bt * sh.M), N = static_cast<double>(sh.N);
    const double live = static_cast<double>(batched::live_rows(*a[static_cast<std::size_t>(sh.si)].sparse, sh.M, sh.K)), nnz = static_cast<double>(a[static_cast<std::size_t>(sh.si)].sparse->nnz());
    const double P = std::max(1.0, rows * N * 4.0 / 4096.0), H = std::max(1.0, P / 512.0);
    f.v[I().nnz] = nnz; f.v[I().N] = N; f.v[I().live] = live; f.v[I().cells] = rows * N; f.v[I().nnzN] = nnz * N; f.v[I().liveN] = live * N;
    f.v[I().P4] = P * (1.0 - std::exp(-live / P)); f.v[I().H2] = H * (1.0 - std::exp(-live / H));
    f.v[I().out_cells] = rows * N; f.v[I().out_stored] = live * N; f.v[feature_id("out_rows")] = live;
    return true;
}
bool probe_tspmm(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    tspmm::Shape sh;
    if (!E.valid || !tspmm::shape(text_of(E), a, sh)) { if (std::getenv("LOGDS_DEBUG_TSPMM")) std::fprintf(stderr, "tspmm probe: no (%s)\n", text_of(E).c_str()); return false; }
    const double nnz = static_cast<double>(a[static_cast<std::size_t>(sh.si)].sparse->nnz()), N = static_cast<double>(sh.N), rows = static_cast<double>(sh.Bt) * static_cast<double>(sh.C);
    const double live = std::min(nnz, rows);
    f.v[I().nnz] = nnz; f.v[I().N] = N; f.v[I().nnzN] = nnz * N; f.v[I().live] = live; f.v[I().liveN] = live * N; f.v[I().cells] = rows * N;
    f.v[I().out_cells] = rows * N; f.v[I().out_stored] = live * N; f.v[feature_id("out_rows")] = live;
    f.v[feature_id("ws_cells")] = static_cast<double>(sh.C) * N;   // the L1Workspace block of one batch
    return true;
}
// pattern-restricted einsum (the gradient of a sparse parameter with a fixed mask): only for a request that carries an output pattern, all operands dense
std::vector<IntShape> dense_shapes(const std::vector<Arg>& a) { std::vector<IntShape> v; for (const Arg& x : a) v.emplace_back(x.dense_dims.begin(), x.dense_dims.end()); return v; }
bool probe_sddmm(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    const Coo* pat = request_pattern();
    if (!pat || !E.valid || a.size() < 2) return false;
    for (const Arg& x : a) if (x.sparse || !x.dense) return false;
    PatternCost pc; if (!pattern_cost(text_of(E), dense_shapes(a), *pat, pc)) return false;
    f.v[feature_id("pat_nnz")] = pc.nnz; f.v[feature_id("pat_work")] = pc.nnz * pc.contracted; f.v[feature_id("pat_tflops")] = pc.t_flops; f.v[feature_id("pat_tcells")] = pc.t_cells;
    f.v[I().cells] = pc.cells; f.v[I().out_cells] = pc.cells; f.v[I().out_stored] = pc.nnz;
    return true;
}
bool run_sddmm(const Equation& E, const std::vector<Arg>& a, Output& o) {
    const Coo* pat = request_pattern(); if (!pat) return false;
    std::vector<NdVec> ops;
    for (const Arg& x : a) { IntShape sh(x.dense_dims.begin(), x.dense_dims.end()); std::size_t n = 1; for (auto d : sh) n *= static_cast<std::size_t>(d); ops.emplace_back(sh, FloatBuf::view(x.dense, n, nullptr)); }
    NdVec r = einsum_at_pattern(text_of(E), ops, *pat);
    o.format = Format::Dense; o.dims = pat->dims; o.dense = r.values();
    return true;
}
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_tspmm(tspmm::Kernel k) {
    return [k](const Equation& E, const std::vector<Arg>& a, Output& o) {
        tspmm::Shape sh; const std::string eq = text_of(E);
        if (!tspmm::shape(eq, a, sh)) return false;
        o.dims = sh.out_dims; o.format = Format::Dense;
        const double rows = static_cast<double>(sh.Bt) * static_cast<double>(sh.C), N = static_cast<double>(sh.N);
        const double live = std::min(static_cast<double>(a[static_cast<std::size_t>(sh.si)].sparse->nnz()), rows);
        o.dense = FloatBuf::zeroed(static_cast<std::size_t>(rows * N), batched::prefer_huge(live, rows, N));
        return tspmm::run(eq, a, k, o.dense.data());
    };
}
bool probe_star(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    star::Shape sh;
    if (!E.valid || !star::shape(text_of(E), a, sh)) return false;
    f.v[I().k] = sh.k; f.v[I().nnz] = sh.nnz; f.v[I().tcells] = sh.cells; f.v[I().nsh] = sh.nsh; f.v[I().red] = sh.red_est;
    f.v[I().out_cells] = sh.outer; f.v[I().out_stored] = sh.outer;
    return true;
}
bool probe_outer(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    Dims od;
    if (!outer_shape(E, a, od)) return false;
    const double nA = static_cast<double>(a[0].sparse->nnz()), nB = static_cast<double>(a[1].sparse->nnz());
    double cells = 1; for (auto d : od) cells *= static_cast<double>(d);
    f.v[I().nA] = nA; f.v[I().nB] = nB; f.v[I().out_stored] = nA * nB; f.v[I().out_cells] = cells;
    return true;
}
bool probe_rows(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    RowsShape sh;
    if (!rows_probe(E, a, sh)) return false;
    f.v[I().nnz] = sh.nnz; f.v[I().N] = sh.N; f.v[I().nnzN] = sh.nnz * sh.N; f.v[I().rowsNZ] = sh.rows * sh.N * sh.Zn; f.v[I().rowsZ] = sh.rows * sh.Zn; f.v[I().live] = sh.rows;
    f.v[I().out_cells] = sh.out_cells; f.v[I().out_stored] = sh.rows * sh.Zn; f.v[feature_id("out_rows")] = sh.rows;
    return true;
}
bool probe_spgemm(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    if (!E.valid || E.nin != 2 || a.size() != 2) return false;
    for (const Arg& x : a) if (!x.sparse || x.derived || x.ones || x.nc_sparse) return false;
    PairCls R;
    if (!classify_pair(E, 0, 1, -1, a[0].sparse->dims, a[1].sparse->dims, R) || R.nb != 0 || !pair_out_matches(E, R)) return false;
    spgemm::Stats st;
    if (!spgemm::analyse(*a[0].sparse, R.M, R.K, *a[1].sparse, R.N, st)) return false;
    f.v[I().flops] = st.flops; f.v[I().out_nnz] = st.out_nnz; f.v[I().rows_ne] = st.rows_nonempty; f.v[I().nA] = static_cast<double>(a[0].sparse->nnz()); f.v[I().nB] = static_cast<double>(a[1].sparse->nnz());
    f.v[I().out_cells] = static_cast<double>(R.M) * static_cast<double>(R.N); f.v[I().out_stored] = st.out_nnz;
    return true;
}


// ---- the tape's own engine (NdVec::einsum: pairwise dense GEMM / CSF multiway join / factorised, picked by a measured density) as one more route ----
// Applicable when every operand is available as a dense buffer (a dense Arg, or a sparse one with a dense twin: what the tape holds). Its predictor is the engine's own header-only cost estimate
// (estimate_einsum_cost) scaled by a fitted coefficient, plus the scan of the operands; native output Dense.
static bool probe_ndvec_impl(const Equation& E, const std::vector<Arg>& a, Feat& f, bool need_twin) {
    if (!E.valid || a.empty() || a.size() > 8) return false;
    std::vector<IntShape> shapes; std::vector<double> rho; std::vector<bool> mask;
    for (const Arg& x : a) {
        if (x.derived || x.ones || x.nc_sparse) return false;
        const float* p = x.sparse ? x.twin : x.dense;
        if (!p && (need_twin || !x.sparse)) return false;   // the planner routes (legacy.* / plan.*) work from the COO: a sparse operand without a dense twin (e.g. a permuted view) is fine for them
        const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims;
        shapes.emplace_back(d.begin(), d.end());
        double n = 1; for (auto s : d) n *= static_cast<double>(s);
        const double r = (x.sparse && n > 0) ? static_cast<double>(x.sparse->nnz()) / n : 1.0;
        rho.push_back(r); mask.push_back(x.sparse != nullptr && r <= 0.5);
    }
    NdVec::EinsumCost c;
    try { c = NdVec::estimate_einsum_cost(text_of(E), shapes, rho, mask, false); } catch (...) { return false; }
    const double best = std::min({c.dense_ns, c.sparse_ns, c.factorised_ns});
    if (!(best < 1e299)) return false;
    static const int ie = feature_id("ndv_est"), id = feature_id("ndv_dense"), ic = feature_id("out_cells");
    f.v[ie] = best * 1e-6; f.v[id] = std::min(c.dense_ns, 1e299) * 1e-6; f.v[ic] = c.out_elems;
    return true;
}
bool probe_ndvec(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_ndvec_impl(E, a, f, false); }
bool probe_ndvec_twin(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_ndvec_impl(E, a, f, true); }
bool run_stream(const Equation& E, const std::vector<Arg>& a, Output& o) {   // the result consumed through the cursor, batch by batch, nothing kept (what a streaming consumer pays)
    try {
        auto cur = einsum_auto_stream(text_of(E), a);
        Batch b; std::size_t cells = 0; while (cur->next(b)) cells += b.n;
        o.format = Format::Coo; o.dims = cur->dims; (void)cells;
        return true;
    } catch (const std::exception&) { return false; }
}
bool run_ndvec(const Equation& E, const std::vector<Arg>& a, Output& o) {
    try {
        std::vector<NdVec> ops;
        for (const Arg& x : a) {
            const float* p = x.sparse ? x.twin : x.dense;
            const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims;
            IntShape sh(d.begin(), d.end()); std::size_t n = 1; for (auto q : sh) n *= static_cast<std::size_t>(q);
            ops.emplace_back(sh, FloatBuf::view(p, n, nullptr));
        }
        NdVec y = NdVec::einsum(text_of(E), ops, ~0u);
        o.format = Format::Dense; o.dims.assign(y.shape().begin(), y.shape().end()); o.dense = y.values();
        return true;
    } catch (const std::exception&) { return false; }
}

// ---- runs -------------------------------------------------------------------------------------------------------------------------------------
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_batched(bool mkl_kernel, bool dense) {
    return [=](const Equation& E, const std::vector<Arg>& a, Output& o) {
        batched::Shape sh; const std::string eq = text_of(E);
        if (!batched::shape(eq, a, sh)) return false;
        batched::Stats st;
        o.dims = sh.out_dims;
        if (!dense) { o.format = Format::RowSparse; return batched::run(eq, a, mkl_kernel, &o.rs, nullptr, &st, current_threads()); }
        const double rows = static_cast<double>(sh.Bt * sh.M), N = static_cast<double>(sh.N);
        const double live = static_cast<double>(batched::live_rows(*a[static_cast<std::size_t>(sh.si)].sparse, sh.M, sh.K));
        o.format = Format::Dense;
        o.dense = FloatBuf::zeroed(static_cast<std::size_t>(rows * N), batched::prefer_huge(live, rows, N));
        return batched::run(eq, a, mkl_kernel, nullptr, o.dense.data(), &st, current_threads());
    };
}
// stream routes: the product is produced block by block (cache-resident) and delivered straight into the exit - no RowSparse intermediate, no full-size compact buffer
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_batched_stream(bool mkl_kernel, bool dense) {
    return [=](const Equation& E, const std::vector<Arg>& a, Output& o) {
        batched::Shape sh; const std::string eq = text_of(E);
        if (!batched::shape(eq, a, sh)) return false;
        o.dims = sh.out_dims; const std::size_t N = static_cast<std::size_t>(sh.N);
        if (dense) {
            const double rows = static_cast<double>(sh.Bt * sh.M), live = static_cast<double>(batched::live_rows(*a[static_cast<std::size_t>(sh.si)].sparse, sh.M, sh.K));
            o.format = Format::Dense; o.dense = FloatBuf::zeroed(static_cast<std::size_t>(rows) * N, batched::prefer_huge(live, rows, static_cast<double>(N)));
            float* out = o.dense.data();
            return batched::run_stream(eq, a, mkl_kernel, [&](const std::uint64_t* rows_id, std::size_t nr, const float* blk) { for (std::size_t i = 0; i < nr; ++i) std::memcpy(out + static_cast<std::size_t>(rows_id[i]) * N, blk + i * N, N * sizeof(float)); });
        }
        std::vector<std::uint64_t> keys; std::vector<float> vals;
        const bool ok = batched::run_stream(eq, a, mkl_kernel, [&](const std::uint64_t* rows_id, std::size_t nr, const float* blk) {
            for (std::size_t i = 0; i < nr; ++i) { const std::uint64_t base = rows_id[i] * N; const float* row = blk + i * N; for (std::size_t n = 0; n < N; ++n) if (row[n] != 0.f) { keys.push_back(base + n); vals.push_back(row[n]); } }
        });
        if (!ok) return false;
        o.format = Format::Coo; o.coo = Coo::from_sorted_unique(o.dims, keys, vals);
        return true;
    };
}
bool run_star(const Equation& E, const std::vector<Arg>& a, Output& o, bool mirror, bool bitmap) {
    std::vector<float> y; std::vector<std::int64_t> od;
    if (!star::run(text_of(E), a, y, &od, nullptr, mirror, bitmap)) return false;
    o.format = Format::Dense; o.dims = od; o.dense = FloatBuf::adopt(std::move(y));
    return true;
}
bool all_mirrors(const std::vector<Arg>& a) { for (const Arg& x : a) if (!x.sparse || !x.sparse->has_dense_mirror()) return false; return true; }

// ---- the algorithms as types (algorithm.hpp): metadata, cost-model terms, sources and complexity next to the kernel they describe --------------------------------------------------------------------
// Sources: kind Literature = a published algorithm, Library = the routine of a library that is called, Own = designed in this repository (related work named in the note). Citations are given from the
// authors' publications as remembered when this was written and are to be checked against the originals before they are quoted elsewhere.
constexpr Source kGustavson{SourceKind::Literature, "F. G. Gustavson, Two fast algorithms for sparse matrices: multiplication and permuted transposition, ACM Transactions on Mathematical Software, 1978, doi:10.1145/355791.355796", "", true};
constexpr Source kMklSpmm{SourceKind::Library, "Intel oneMKL Sparse BLAS: mkl_sparse_s_create_csr + mkl_sparse_s_mm (row-major)", "", true};   // checked against the calls in batched.cpp

template <bool Mkl, bool Dense> struct BatchedAlg {   // C[b,p,:] = sum_q S[b,p,q] D[b,q,:] over the LIVE rows only; result RowSparse (live rows) or dense (calloc'd, live rows written)
    static constexpr std::string_view name = Mkl ? (Dense ? "batched.mkl.dense" : "batched.mkl.rowsparse") : (Dense ? "batched.own.dense" : "batched.own.rowsparse");
    static constexpr std::string_view family = "batched", inputs = "batched sparse S[b,m,k] (identity order) x dense D[b,k,n]; batch label shared";
    static constexpr std::string_view summary = Mkl ? "live rows compacted into one CSR, one MKL SpMM into a compact block (pattern arrays cached per pattern)" : "own row kernel over the live rows: register accumulator, SIMD over N, pattern arrays cached";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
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
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_batched(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { static const auto f = run_batched(Mkl, Dense); return f(E, a, o); }
};
template <bool Mkl, bool Dense> struct BatchedStreamAlg {   // the same product consumed in bounded batches of live rows (bounded memory whatever the batch count)
    static constexpr std::string_view name = Mkl ? (Dense ? "batched.mkl.stream.dense" : "batched.mkl.stream.coo") : (Dense ? "batched.own.stream.dense" : "batched.own.stream.coo");
    static constexpr std::string_view family = "batched", inputs = "batched sparse S[b,m,k] x dense D[b,k,n]; result delivered after a streamed evaluation", summary = "bounded-memory variant of the batched product: live rows processed in blocks, the result assembled at the end";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Format native = Dense ? Format::Dense : Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnzN"}, Term{"liveN"}, Term{"cells"}, Term{"P4"}, Term{"H2"}, Term{"live"}, Term{"touch"}, Term{"nnzN*inv_thr"}, Term{"liveN*inv_thr"}, Term{"par"}, Term{"out_stored"}};
    static constexpr std::array<Term, 0> cold = {};
    static constexpr std::array sources = {Mkl ? kMklSpmm : Source{SourceKind::Own, "streamed live-row kernel", "NOT a published algorithm: the live-row kernel above evaluated in bounded blocks", true}};
    static constexpr Complexity complexity = {"O(nnz*N + live_rows*N)", "O(block*N) working set + the result"};
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_batched(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { static const auto f = run_batched_stream(Mkl, Dense); return f(E, a, o); }
};
template <tspmm::Kernel K> struct TspmmAlg {   // out[b,c,:] = sum_r S[b,r,c] G[b,r,:]: the backward of a sparse input, dD = X^T g
    static constexpr bool L1 = K == tspmm::Kernel::L1Workspace;
    static constexpr std::string_view name = L1 ? "tspmm.l1ws.dense" : "tspmm.csc.dense";
    static constexpr std::string_view family = "tspmm", inputs = "transposed product: sparse S[b,r,c] (identity order, any stored order) x dense G[b,r,n] -> dense [b,c,n]";
    static constexpr std::string_view summary = L1 ? "scatter v*G[r,:] of every nonzero of a batch into an L1/L2-resident C x N workspace, one streaming copy to the output" : "loop inversion through a cached CSC index: every output row accumulated in registers and written once";
    static constexpr std::string_view backward_of = "batched.* / spgemm.* / ndvec.einsum (dD of Y = S.D, a sparse operand times a dense one)";
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnzN"}, Term{"liveN"}, Term{"cells"}, Term{"out_far"}, Term{"ws_cells"}};
    static constexpr std::array<Term, 0> cold = {};
    static constexpr std::array sources = {L1 ? Source{SourceKind::Own, "L1 workspace outer-product scatter", "NOT a published algorithm (own design). Related work: A. Buluc, J. T. Fineman, M. Frigo, J. R. Gilbert, C. E. Leiserson, Parallel sparse matrix-vector and matrix-transpose-vector multiplication using compressed sparse blocks, SPAA 2009, pp. 233-244", true}
                                              : Source{SourceKind::Literature, "CSC loop inversion for the transposed product: standard technique (e.g. Y. Saad, Iterative Methods for Sparse Linear Systems, 2nd ed., SIAM 2003, ch. 3 on sparse storage and matrix-vector products)", "reference to be checked (textbook chapter from memory)", false}};
    static constexpr Complexity complexity = {"O(nnz*N)", L1 ? "O(C*N) workspace + the output" : "O(nnz) CSC index (cached per pattern) + the output"};
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_tspmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { static const auto f = run_tspmm(K); return f(E, a, o); }
};
struct SddmmPatternAlg {   // the gradient of a fixed-mask sparse parameter: only the cells of the output pattern are computed
    static constexpr std::string_view name = "sddmm.pattern.dense", family = "sddmm";
    static constexpr std::string_view inputs = "dense operands (>= 2) + an output pattern (Request::out_pattern); result dense, zero outside the pattern";
    static constexpr std::string_view summary = "sampled dense-dense product generalised: out[c] = sum over contracted labels of the product of the operands at the stored cells; >= 3 operands: dense intermediate first, then one binary pattern product; contiguous contraction by SIMD dot rows";
    static constexpr std::string_view backward_of = "ndvec.einsum / batched.* (dP of a sparse parameter P whose mask is fixed: the gradient restricted to P's pattern)";
    static constexpr Phase phase = Phase::Bwd;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = true;
    static constexpr std::array library = {Term{"1"}, Term{"pat_work"}, Term{"pat_tflops"}, Term{"pat_tcells"}, Term{"cells"}, Term{"out_far"}};
    static constexpr std::array cold = {Term{"1", 4e-3}, Term{"pat_work", 3e-7}, Term{"pat_tflops", 1.5e-7}, Term{"cells", 1.5e-7}};
    static constexpr std::array sources = {Source{SourceKind::Literature, "I. Nisa, A. Sukumaran-Rajam, S. E. Kurt, C. Hong, P. Sadayappan, Sampled Dense Matrix Multiplication for High-Performance Machine Learning, HiPC 2018, pp. 32-41", "SDDMM (a GPU/ML formulation); the generalisation to >= 3 operands with a dense intermediate, to strided contractions and to the CPU/Highway kernel is this repository's", true},
                                           Source{SourceKind::Library, "Google Highway (portable SIMD): dot rows", "", true}};
    static constexpr Complexity complexity = {"O(nnz(pattern) * K) for two operands; O(T flops + nnz(pattern) * H) with a dense intermediate of T cells", "O(T cells) intermediate + the output"};
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_sddmm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm(E, a, o); }
};
struct NdvecEinsumAlg {   // the tape's dense/sparse einsum engine
    static constexpr std::string_view name = "ndvec.einsum", family = "ndvec", inputs = "any equation; operands dense (sparse ones through their dense twin)";
    static constexpr std::string_view summary = "NdVec::einsum: pairwise contraction with cache-blocked kernels over dense operands";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"ndv_est"}, Term{"ndv_dense"}, Term{"anumel"}, Term{"dflops"}, Term{"out_cells"}};
    static constexpr std::array cold = {Term{"1", 0.005}, Term{"ndv_est", 1.0}, Term{"anumel", 2e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "NdVec pairwise einsum", "NOT a published algorithm. Related work: D. G. A. Smith, J. Gray, opt_einsum - A Python package for optimizing contraction order for einsum-like expressions, JOSS 3(26), 2018; K. Goto, R. van de Geijn, Anatomy of high-performance matrix multiplication, ACM TOMS 34(3), 2008 (volume/issue not shown on the preprint; from memory)", true}};
    static constexpr Complexity complexity = {"O(product of the extents of all labels of the contraction path steps)", "O(largest intermediate)"};
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_ndvec_twin(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_ndvec(E, a, o); }
};
struct StreamAutoAlg {   // streamed delivery: the cursor consumed batch by batch, nothing kept
    static constexpr std::string_view name = "stream.auto", family = "stream", inputs = "any equation; operands sparse or dense";
    static constexpr std::string_view summary = "bounded-memory delivery of the planner's result as a cursor of batches (what a streaming consumer pays); not selected automatically";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = false, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"ndv_est"}, Term{"ndv_dense"}, Term{"out_cells"}};
    static constexpr std::array cold = {Term{"1", 0.05}, Term{"ndv_est", 0.5}, Term{"out_cells", 3e-7}};
    static constexpr std::array sources = {Source{SourceKind::Own, "einsum_auto_stream", "NOT a published algorithm: bounded-memory evaluation in batches of output rows", true}};
    static constexpr Complexity complexity = {"same as the planner's strategy for the query", "O(batch) + whatever the consumer keeps"};
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_ndvec(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_stream(E, a, o); }
};
template <bool Mirror, bool Bitmap> struct StarAlg {   // factorised star: private sums first, then galloping intersection of the sorted (shared-key, partial) lists
    static constexpr std::string_view name = Mirror ? "star.mirror" : (Bitmap ? "star.bitmap" : "star.keys");
    static constexpr std::string_view family = "star", inputs = "all operands sparse; labels = shared prefix then private labels; output a prefix of the shared labels (e.g. sbx,sby,sbz->s)";
    static constexpr std::string_view summary = Mirror ? "reduce each operand over its private labels with its dense mirror (needs the mirror or allow_mirror), then intersect" : Bitmap ? "reduce over private labels, intersect the partial lists with a bitmap over the shared key space" : "reduce over private labels in one linear pass over the sorted keys, intersect by galloping from the shortest list";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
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
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) {
        if constexpr (Mirror) return probe_star(E, a, f) && (all_mirrors(a) || param("allow_mirror") > 0);
        else return probe_star(E, a, f);
    }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_star(E, a, o, Mirror, Bitmap); }
};
struct OuterEmitAlg {   // sparse outer product: nothing to accumulate; Kronecker product of the two sorted entry lists
    static constexpr std::string_view name = "outer.emit", family = "outer", inputs = "two sparse operands, no shared and no summed label; output = A's labels then B's (or B's then A's)";
    static constexpr std::string_view summary = "emits key(i,j) = keyA[i]*numel(B)+keyB[j], value valA[i]*valB[j] in order, written once and sequentially";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"out_stored"}, Term{"nA"}, Term{"nB"}};
    static constexpr std::array cold = {Term{"1", 1e-3}, Term{"out_stored", 1.5e-6}};
    static constexpr std::array sources = {Source{SourceKind::Own, "sorted Kronecker emit", "NOT a published algorithm: the Kronecker product of two sorted entry lists is already sorted, so it is emitted in order", true}};
    static constexpr Complexity complexity = {"O(nnzA * nnzB)", "O(nnzA * nnzB) (the output)"};
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_outer(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_outer(E, a, o.coo)) return false; o.format = Format::Coo; o.dims = o.coo.dims; return true; }
};
struct RowsChainAlg {   // sparse x dense x dense ... chains whose result support is whole rows: RowSparse result
    static constexpr std::string_view name = "rows.chain", family = "chain", inputs = "a sparse operand times dense factors; every touched row of the result is a dense vector";
    static constexpr std::string_view summary = "row-wise chain into the RowSparse format (sparse prefix, dense tail): index and emit paid once per row, empty rows never written";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Format native = Format::RowSparse;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"nnzN"}, Term{"rowsNZ"}, Term{"rowsZ"}};
    static constexpr std::array cold = {Term{"1", 1.45e-5}, Term{"nnzN", 3.77e-7}, Term{"rowsNZ", 4.28e-7}, Term{"rowsZ", 1.03e-6}};
    static constexpr std::array sources = {Source{SourceKind::Own, "RowSparse chain", "NOT a published algorithm (own design). Related work: the format is an instance of the sparse-prefix/dense-tail level formats of F. Kjolstad, S. Kamil, S. Chou, D. Lugato, S. Amarasinghe, The tensor algebra compiler, Proc. ACM Program. Lang. (OOPSLA 2017), doi:10.1145/3133901; row-wise formulation after Gustavson 1978", true}, kGustavson};
    static constexpr Complexity complexity = {"O(sum over chain steps of nnz * N)", "O(stored rows * tail)"};
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_rows(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_rows(E, a, o.rs)) return false; o.format = Format::RowSparse; o.dims = o.rs.dims; return true; }
};
struct SpgemmTwoPhaseAlg {   // C = A.B for two sparse matrices, Gustavson with a symbolic pass
    static constexpr std::string_view name = "spgemm.twophase", family = "spgemm", inputs = "two sparse matrices in identity level order, one contracted label";
    static constexpr std::string_view summary = "Gustavson row-by-row with a dense accumulator and a stamp array; a symbolic pass sizes every output row exactly, the numeric pass fills the result in place";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"flops"}, Term{"out_nnz"}, Term{"rows_ne"}, Term{"nA"}};
    static constexpr std::array cold = {Term{"1", 5e-3}, Term{"flops", 4e-6}, Term{"out_nnz", 1.5e-5}};
    static constexpr std::array sources = {kGustavson, Source{SourceKind::Literature, "Y. Nagasaka, S. Matsuoka, A. Azad, A. Buluc, High-performance sparse matrix-matrix products on Intel KNL and multicore architectures, ICPP 2018, doi:10.1145/3229710.3229720", "two-phase (symbolic + numeric) organisation", true}};
    static constexpr Complexity complexity = {"O(flops + output emit), flops = sum over A[i,k] of nnz(B[k,:])", "O(N) accumulator + O(nnz(C))"};
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_spgemm(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_spgemm(E, a, o.coo, true)) return false; o.format = Format::Coo; o.dims = o.coo.dims; return true; }
};


// metadata of the planner routes (they are generated per family and per strategy, not one type each): what they do, where the strategy comes from, its complexity
struct StrategyDoc { const char* summary; const char* time; const char* space; std::vector<RouteMeta::Src> sources; };
StrategyDoc strategy_doc(const std::string& n) {
    if (n == "join") return {"multiway sparse join over CSF views: sorted-level intersection, one accumulation per output key", "O(sum of the level intersections) (worst-case-optimal join bound)", "O(nnz) CSF views + the output",
        {{"literature", "T. L. Veldhuizen, Leapfrog Triejoin: a simple, worst-case optimal join algorithm, ICDT 2014", "level-wise intersection", true}, {"literature", "H. Q. Ngo, E. Porat, C. Re, A. Rudra, Worst-case optimal join algorithms, PODS 2012", "", true},
         {"literature", "S. Smith, G. Karypis, Tensor-matrix products with a compressed sparse tensor, 5th Workshop on Irregular Applications: Architectures and Algorithms (IA^3), 2015", "compressed sparse fibers", true}}};
    if (n == "dense_full") return {"operands densified, one pass over every cell of the full label space", "O(product of all label extents)", "O(densified operands + output)", {{"own", "dense odometer einsum", "NOT a published algorithm", true}}};
    if (n == "dense_tiled") return {"operands densified, label space traversed in cache-sized tiles (Highway SIMD inner loop)", "O(product of all label extents)", "O(densified operands + output)",
        {{"own", "tiled dense einsum", "NOT a published algorithm; cache blocking as in K. Goto, R. van de Geijn, Anatomy of high-performance matrix multiplication, ACM TOMS 34(3), 2008", true}, {"library", "Google Highway (portable SIMD)", "", true}}};
    if (n == "mkl_spmm") return {"one sparse operand as CSR times a dense matrix by the vendor routine", "O(nnz * N)", "O(nnz) index + the output", {{"library", "Intel oneMKL Sparse BLAS: mkl_sparse_s_mm", "", true}}};
    if (n == "gemm") return {"the contraction recast as a dense matrix product (operands matricised, densified if sparse)", "O(M*N*K)", "O(matricised operands + output)",
        {{"library", "BLAS sgemm (Intel oneMKL cblas_sgemm)", "", true}, {"literature", "K. Goto, R. van de Geijn, Anatomy of high-performance matrix multiplication, ACM TOMS 34(3), 2008", "volume/issue from memory (the preprint carries placeholders)", false}}};
    if (n == "pairwise") return {"contraction path of binary products, each step by the best kernel for its operands", "O(sum over steps of the step cost)", "O(largest intermediate)",
        {{"literature", "D. G. A. Smith, J. Gray, opt_einsum - A Python package for optimizing contraction order for einsum-like expressions, JOSS 3(26), 2018, doi:10.21105/joss.00753", "pairwise path idea", true}, {"own", "pairwise chain with per-step kernel choice", "NOT a published algorithm", true}}};
    if (n == "chain_fused") return {"a chain of products evaluated tile by tile without materialising the intermediate", "O(flops of the chain)", "O(tile) instead of O(intermediate)", {{"own", "fused tiled chain", "NOT a published algorithm. Related work: kernel fusion in tensor compilers, e.g. F. Kjolstad et al., The tensor algebra compiler, OOPSLA 2017, doi:10.1145/3133901", true}}};
    return {"the general planner with the specialised routes disabled (AutoOptions::routes = false): picks a strategy by its own estimator (join / dense / MKL SpMM / GEMM / pairwise / fused chain)", "that of the strategy it picks (see the plan.* routes)", "that of the strategy it picks",
        {{"own", "einsum_auto planner", "NOT a published algorithm: strategy choice by cost estimate", true}}};
}
void set_strategy_meta(Route& r, const std::string& strat, const std::string& inputs) {
    const StrategyDoc d = strategy_doc(strat);
    r.meta.summary = d.summary; r.meta.time = d.time; r.meta.space = d.space; r.meta.sources = d.sources; r.meta.inputs = inputs;
}

void legacy(const std::string& family, Probe probe, Model dense_m, Model coo_m, std::vector<std::string> lib) {
    for (const char* x : {"dflops", "anumel"}) if (std::find(lib.begin(), lib.end(), x) == lib.end()) lib.push_back(x);   // header features: the dense strategies cost what the whole contraction / the densified operands cost
    Route d; d.name = "legacy." + family + ".dense"; d.family = family; d.native = Format::Dense; d.probe = probe; d.model = std::move(dense_m); d.library = lib;
    d.run = [](const Equation& E, const std::vector<Arg>& a, Output& o) { AutoOptions op; op.routes = false; NdVec y = einsum_auto_dense(E, a, nullptr, op); o.format = Format::Dense; o.dims = y.shape(); o.dense = y.values(); return true; };
    set_strategy_meta(d, "", "any equation of the " + family + " family; operands sparse or dense"); register_route(std::move(d));
    Route c; c.name = "legacy." + family + ".coo"; c.family = family; c.native = Format::Coo; c.probe = probe; c.model = std::move(coo_m); c.library = lib;
    c.run = [](const Equation& E, const std::vector<Arg>& a, Output& o) { AutoOptions op; op.routes = false; o.coo = einsum_auto(text_of(E), a, nullptr, op); o.format = Format::Coo; o.dims = o.coo.dims; return true; };
    set_strategy_meta(c, "", "any equation of the " + family + " family; operands sparse or dense"); register_route(std::move(c));
    // the planner's own strategies as separate routes: each one gets its own fitted model instead of hiding inside the legacy mixture. Forced through AutoOptions::force; a strategy that does not apply to the
    // query (or does not fit the memory budget) makes the run return false, so it simply has no measurement there.
    struct St { Strategy s; const char* n; };
    static const St sts[] = {{Strategy::SparseJoin, "join"}, {Strategy::DenseFull, "dense_full"}, {Strategy::DenseTiled, "dense_tiled"}, {Strategy::MklSpmm, "mkl_spmm"}, {Strategy::Gemm, "gemm"}, {Strategy::PairwiseChain, "pairwise"}, {Strategy::ChainFused, "chain_fused"}};
    for (const St& st : sts) for (int dense = 0; dense < 2; ++dense) {
        Route r; r.name = "plan." + family + "." + st.n + (dense ? ".dense" : ".coo"); r.family = family; r.native = dense ? Format::Dense : Format::Coo; r.probe = probe; r.library = lib;
        r.model = make_model({{"1", 1e3}});   // cold start: never chosen before it is fitted (replaced by the fit, or by feedback after exploration)
        const Strategy S = st.s;
        r.run = [S, dense](const Equation& E, const std::vector<Arg>& a, Output& o) {
            AutoOptions op; op.routes = false; op.force = static_cast<int>(S); PlanInfo pi;
            try {
                if (dense) { NdVec y = einsum_auto_dense(E, a, &pi, op); if (pi.strategy != S) { if (std::getenv("LOGDS_DEBUG_PLAN")) std::fprintf(stderr, "plan route: forced %s ran %s\n", strategy_name(S), strategy_name(pi.strategy)); return false; } o.format = Format::Dense; o.dims = y.shape(); o.dense = y.values(); }
                else { o.coo = einsum_auto(text_of(E), a, &pi, op); if (pi.strategy != S) return false; o.format = Format::Coo; o.dims = o.coo.dims; }
            } catch (const std::exception& ex) { if (std::getenv("LOGDS_DEBUG_PLAN")) std::fprintf(stderr, "plan route: %s\n", ex.what()); return false; }
            return true;
        };
        set_strategy_meta(r, st.n, "any equation of the " + family + " family the strategy applies to (otherwise it declines)"); register_route(std::move(r));
    }
}
}  // namespace

void ensure_builtin_routes() {
    static std::once_flag once;
    std::call_once(once, [] {
        const std::vector<std::string> blib = {"1", "nnzN", "liveN", "cells", "P4", "H2", "live", "touch", "nnzN*inv_thr", "liveN*inv_thr", "par"};   // (the library of the legacy planner route of the batched family)
        register_algorithm<BatchedAlg<false, false>>(); register_algorithm<BatchedAlg<true, false>>(); register_algorithm<BatchedAlg<false, true>>(); register_algorithm<BatchedAlg<true, true>>();
        register_algorithm<BatchedStreamAlg<false, false>>(); register_algorithm<BatchedStreamAlg<false, true>>(); register_algorithm<BatchedStreamAlg<true, false>>(); register_algorithm<BatchedStreamAlg<true, true>>();
        register_algorithm<TspmmAlg<tspmm::Kernel::L1Workspace>>(); register_algorithm<TspmmAlg<tspmm::Kernel::Csc>>();
        register_algorithm<SddmmPatternAlg>();
        legacy("batched", probe_batched, make_model({{"1", 0.02}, {"cells", 1.7e-7}, {"nnzN", 1.4e-7}}), make_model({{"1", 0.05}, {"cells", 4.0e-7}, {"nnzN", 1.4e-7}}), blib);
        register_algorithm<NdvecEinsumAlg>();
        register_algorithm<StreamAutoAlg>();
        legacy("ndvec", probe_ndvec, make_model({{"1", 0.03}, {"ndv_est", 0.3}, {"out_cells", 2e-7}}), make_model({{"1", 0.05}, {"ndv_est", 0.5}, {"out_cells", 4e-7}}), {"1", "ndv_est", "ndv_dense", "out_cells"});
        // star
        const std::vector<std::string> slib = {"1", "nnz", "red", "tcells", "nsh"};
        register_algorithm<StarAlg<false, false>>(); register_algorithm<StarAlg<true, false>>(); register_algorithm<StarAlg<false, true>>();
        legacy("star", probe_star, make_model({{"1", 0.01}, {"tcells", 4.0e-7}, {"nnz", 3.0e-6}}), make_model({{"1", 0.01}, {"tcells", 4.0e-7}, {"nnz", 3.0e-6}}), slib);
        // outer
        {
            register_algorithm<OuterEmitAlg>();
            legacy("outer", probe_outer, make_model({{"1", 0.01}, {"out_cells", 3e-7}}), make_model({{"1", 0.01}, {"out_stored", 5e-6}}), {"1", "out_stored", "out_cells", "nA", "nB"});
        }
        // rows (RowSparse chain)
        {
            register_algorithm<RowsChainAlg>();
            legacy("chain", probe_rows, make_model({{"1", 0.02}, {"nnzN", 3e-7}, {"out_cells", 3e-7}}), make_model({{"1", 0.02}, {"nnzN", 3e-7}, {"out_stored", 5e-6}}), {"1", "nnzN", "rowsNZ", "out_cells", "out_stored"});
        }
        // spgemm (Gustavson)
        {
            register_algorithm<SpgemmTwoPhaseAlg>();
            legacy("spgemm", probe_spgemm, make_model({{"1", 0.02}, {"flops", 1e-5}, {"out_nnz", 3e-5}}), make_model({{"1", 0.02}, {"flops", 1e-5}, {"out_nnz", 3e-5}}), {"1", "flops", "out_nnz", "rows_ne", "out_cells"});
        }
        for (const std::string& n : route_names()) if (Route* r = find_route(n)) if (r->probe_key.empty() && n != "star.mirror") r->probe_key = r->family;   // built-in routes of a family share their probe (star.mirror has its own: it adds the mirror condition)
        { std::string why; if (!load_models_text(kDefaultModels, &why) && std::getenv("LOGDS_DEBUG_ROUTES")) std::fprintf(stderr, "routes: compiled-in models: %s\n", why.c_str()); }   // compiled-in fitted defaults replace the hand-set guesses above; a models file (below) replaces them in turn
        std::string mpath; if (const char* e = std::getenv("LOGDS_MODELS")) mpath = e; else if (const char* pr = std::getenv("LOGDS_PROFILE")) { std::ifstream t(std::string(pr) + ".models"); if (t) mpath = std::string(pr) + ".models"; }
        if (!mpath.empty()) { std::string why; load_models_registered(mpath, &why); }
        if (const char* pe = std::getenv("LOGDS_PRIOR")) { std::string why; if (prior::load_file(pe, &why)) set_param("routes.prior", 1.0); else std::fprintf(stderr, "LOGDS_PRIOR: %s\n", why.c_str()); }   // a prior file switches the prior on
    });
}
}  // namespace logds::AGREE::coo::routes
