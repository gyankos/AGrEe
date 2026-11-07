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

void legacy(const std::string& family, Probe probe, Model dense_m, Model coo_m, std::vector<std::string> lib) {
    for (const char* x : {"dflops", "anumel"}) if (std::find(lib.begin(), lib.end(), x) == lib.end()) lib.push_back(x);   // header features: the dense strategies cost what the whole contraction / the densified operands cost
    Route d; d.name = "legacy." + family + ".dense"; d.family = family; d.native = Format::Dense; d.probe = probe; d.model = std::move(dense_m); d.library = lib;
    d.run = [](const Equation& E, const std::vector<Arg>& a, Output& o) { AutoOptions op; op.routes = false; NdVec y = einsum_auto_dense(E, a, nullptr, op); o.format = Format::Dense; o.dims = y.shape(); o.dense = y.values(); return true; };
    register_route(std::move(d));
    Route c; c.name = "legacy." + family + ".coo"; c.family = family; c.native = Format::Coo; c.probe = probe; c.model = std::move(coo_m); c.library = lib;
    c.run = [](const Equation& E, const std::vector<Arg>& a, Output& o) { AutoOptions op; op.routes = false; o.coo = einsum_auto(text_of(E), a, nullptr, op); o.format = Format::Coo; o.dims = o.coo.dims; return true; };
    register_route(std::move(c));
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
        register_route(std::move(r));
    }
}
}  // namespace

void ensure_builtin_routes() {
    static std::once_flag once;
    std::call_once(once, [] {
        const std::vector<std::string> blib = {"1", "nnzN", "liveN", "cells", "P4", "H2", "live", "touch", "nnzN*inv_thr", "liveN*inv_thr", "par"};   // *inv_thr: the part that divides by the thread count; par: the cost of starting threads
        // a parallel route's library has NO plain serial terms: what divides by the thread count is written *inv_thr (equal to the plain term at 1 thread), what does not (first touch of the output, page
        // faults, the fixed cost, thread start-up) stays plain - so the fit cannot hide a speed-up behind a collinear serial term
        const std::vector<std::string> plib = {"1", "cells", "touch", "out_far", "nnzN*inv_thr", "liveN*inv_thr", "cells*inv_thr", "par"};
        auto B = [&](const char* name, bool mkl, bool dense, Model m) {
            Route r; r.name = name; r.family = "batched"; r.native = dense ? Format::Dense : Format::RowSparse; r.probe = probe_batched; r.parallel = true; r.run = run_batched(mkl, dense); r.model = std::move(m); r.library = plib; register_route(std::move(r));
        };
        B("batched.own.rowsparse", false, false, make_model({{"1", 6.6e-4}, {"liveN", 1.8e-6}, {"nnzN", 1.62e-7}}));
        B("batched.mkl.rowsparse", true, false, make_model({{"1", 2.1e-3}, {"liveN", 4.7e-7}, {"nnzN", 1.35e-7}}));
        B("batched.own.dense", false, true, make_model({{"cells", 1.34e-7}, {"liveN", 1.76e-6}, {"nnzN", 1.54e-7}}));
        B("batched.mkl.dense", true, true, make_model({{"cells", 1.73e-7}, {"liveN", 7.4e-7}, {"nnzN", 1.37e-7}}));
        {   // sequential stream variants (in addition to the concrete ones above)
            auto SB = [&](const char* name, bool mkl, bool dense) { Route r; r.name = name; r.family = "batched"; r.native = dense ? Format::Dense : Format::Coo; r.probe = probe_batched; r.run = run_batched_stream(mkl, dense); r.model = make_model({{"1", 1e3}}); r.library = blib; r.library.push_back("out_stored"); register_route(std::move(r)); };
            SB("batched.own.stream.coo", false, false); SB("batched.own.stream.dense", false, true); SB("batched.mkl.stream.coo", true, false); SB("batched.mkl.stream.dense", true, true);
        }
        {   // transposed sparse x dense (the backward of a sparse input): scatter into an L1-resident workspace per batch / CSC loop inversion
            const std::vector<std::string> tlib = {"1", "nnzN", "liveN", "cells", "out_far", "ws_cells"};
            auto T = [&](const char* name, tspmm::Kernel k) { Route r; r.name = name; r.family = "tspmm"; r.native = Format::Dense; r.probe = probe_tspmm; r.run = run_tspmm(k); r.model = make_model({{"1", 1e3}}); r.library = tlib; register_route(std::move(r)); };
            T("tspmm.l1ws.dense", tspmm::Kernel::L1Workspace); T("tspmm.csc.dense", tspmm::Kernel::Csc);
            for (const char* n : {"tspmm.l1ws.dense", "tspmm.csc.dense"}) if (Route* r = find_route(n)) r->phase = "bwd";   // dD = X^T g: the backward of a sparse input
        }
        {   // pattern-restricted gradient (SDDMM; >= 3 operands: dense intermediate first): only for requests with an output pattern
            Route r; r.name = "sddmm.pattern.dense"; r.family = "sddmm"; r.native = Format::Dense; r.probe = probe_sddmm; r.run = run_sddmm; r.exploits_pattern = true; r.phase = "bwd";
            r.model = make_model({{"1", 4e-3}, {"pat_work", 3e-7}, {"pat_tflops", 1.5e-7}, {"cells", 1.5e-7}}); r.library = {"1", "pat_work", "pat_tflops", "pat_tcells", "cells", "out_far"};
            register_route(std::move(r));
        }
        legacy("batched", probe_batched, make_model({{"1", 0.02}, {"cells", 1.7e-7}, {"nnzN", 1.4e-7}}), make_model({{"1", 0.05}, {"cells", 4.0e-7}, {"nnzN", 1.4e-7}}), blib);
        {   // the tape's engine
            Route r; r.name = "ndvec.einsum"; r.family = "ndvec"; r.native = Format::Dense; r.probe = probe_ndvec_twin; r.run = run_ndvec;
            r.model = make_model({{"1", 0.005}, {"ndv_est", 1.0}, {"anumel", 2e-7}}); r.library = {"1", "ndv_est", "ndv_dense", "anumel", "dflops", "out_cells"};
            register_route(std::move(r));
            // the planner (pairwise spmm / GEMM building blocks, chain, join) competes as a ranked candidate: cold-start models (a fraction of the engine's own estimate), replaced by the fit / feedback
            {   // streamed delivery: bounded memory whatever the result size. Never automatic (the caller asks for a stream); measured and fitted like any route so its cost is known
                Route r; r.name = "stream.auto"; r.family = "stream"; r.native = Format::Coo; r.probe = probe_ndvec; r.run = run_stream; r.automatic = false;
                r.model = make_model({{"1", 0.05}, {"ndv_est", 0.5}, {"out_cells", 3e-7}}); r.library = {"1", "ndv_est", "ndv_dense", "out_cells"};
                register_route(std::move(r));
            }
            legacy("ndvec", probe_ndvec, make_model({{"1", 0.03}, {"ndv_est", 0.3}, {"out_cells", 2e-7}}), make_model({{"1", 0.05}, {"ndv_est", 0.5}, {"out_cells", 4e-7}}), {"1", "ndv_est", "ndv_dense", "out_cells"});
        }
        // star
        const std::vector<std::string> slib = {"1", "nnz", "red", "tcells", "nsh"};
        auto S = [&](const char* name, bool mirror, bool bitmap, Model m) {
            Route r; r.name = name; r.family = "star"; r.native = Format::Dense; r.probe = probe_star; r.model = std::move(m); r.library = slib;
            if (mirror) r.probe = [](const Equation& E, const std::vector<Arg>& a, Feat& f) { return probe_star(E, a, f) && (all_mirrors(a) || param("allow_mirror") > 0); };
            r.run = [mirror, bitmap](const Equation& E, const std::vector<Arg>& a, Output& o) { return run_star(E, a, o, mirror, bitmap); };
            register_route(std::move(r));
        };
        S("star.keys", false, false, make_model({{"1", 1.2e-3}, {"nnz", 1.48e-6}, {"red", 1.5e-5}}));
        S("star.mirror", true, false, make_model({{"tcells", 4.1e-7}, {"red", 1.0e-5}}));
        S("star.bitmap", false, true, make_model({{"1", 1e-3}, {"nnz", 6.0e-7}, {"nsh", 3.0e-5}}));
        legacy("star", probe_star, make_model({{"1", 0.01}, {"tcells", 4.0e-7}, {"nnz", 3.0e-6}}), make_model({{"1", 0.01}, {"tcells", 4.0e-7}, {"nnz", 3.0e-6}}), slib);
        // outer
        {
            Route r; r.name = "outer.emit"; r.family = "outer"; r.native = Format::Coo; r.probe = probe_outer; r.model = make_model({{"1", 1e-3}, {"out_stored", 1.5e-6}}); r.library = {"1", "out_stored", "nA", "nB"};
            r.run = [](const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_outer(E, a, o.coo)) return false; o.format = Format::Coo; o.dims = o.coo.dims; return true; };
            register_route(std::move(r));
            legacy("outer", probe_outer, make_model({{"1", 0.01}, {"out_cells", 3e-7}}), make_model({{"1", 0.01}, {"out_stored", 5e-6}}), {"1", "out_stored", "out_cells", "nA", "nB"});
        }
        // rows (RowSparse chain)
        {
            Route r; r.name = "rows.chain"; r.family = "chain"; r.native = Format::RowSparse; r.probe = probe_rows; r.library = {"1", "nnzN", "rowsNZ", "rowsZ"};
            r.model = make_model({{"1", 1.45e-5}, {"nnzN", 3.77e-7}, {"rowsNZ", 4.28e-7}, {"rowsZ", 1.03e-6}});
            r.run = [](const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_rows(E, a, o.rs)) return false; o.format = Format::RowSparse; o.dims = o.rs.dims; return true; };
            register_route(std::move(r));
            legacy("chain", probe_rows, make_model({{"1", 0.02}, {"nnzN", 3e-7}, {"out_cells", 3e-7}}), make_model({{"1", 0.02}, {"nnzN", 3e-7}, {"out_stored", 5e-6}}), {"1", "nnzN", "rowsNZ", "out_cells", "out_stored"});
        }
        // spgemm (Gustavson)
        {
            Route r; r.name = "spgemm.twophase"; r.family = "spgemm"; r.native = Format::Coo; r.probe = probe_spgemm; r.library = {"1", "flops", "out_nnz", "rows_ne", "nA"};
            r.model = make_model({{"1", 5e-3}, {"flops", 4e-6}, {"out_nnz", 1.5e-5}});
            r.run = [](const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_spgemm(E, a, o.coo, true)) return false; o.format = Format::Coo; o.dims = o.coo.dims; return true; };
            register_route(std::move(r));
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
