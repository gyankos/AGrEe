// kernel_support.cpp - the probes and run helpers the algorithm kernels call (declared in algorithms/support.hpp). Moved out of routes_builtin.cpp so the kernels can live in headers, one per family.
#include "logds/AGREE/hw/memory_budget.hpp"
#include <atomic>
#include <fstream>
#include <map>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/batched/batched.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/chainsp/chainsp.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/compiled/tape.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/learned_prior.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/outer/outer.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
namespace logds::AGREE::coo::routes::kernels {
std::string text_of(const Equation& E) { return std::string(E.text.data(), E.text_len); }
struct Ids { int out_cells = feature_id("out_cells"), out_stored = feature_id("out_stored"), nnz = feature_id("nnz"), N = feature_id("N"), live = feature_id("live"), cells = feature_id("cells"), P4 = feature_id("P4"), H2 = feature_id("H2"), touch = feature_id("touch"),
    nnzN = feature_id("nnzN"), liveN = feature_id("liveN"), k = feature_id("k"), nsh = feature_id("nsh"), red = feature_id("red"), tcells = feature_id("tcells"), flops = feature_id("flops"), out_nnz = feature_id("out_nnz"),
    rows_ne = feature_id("rows_ne"), rowsNZ = feature_id("rowsNZ"), rowsZ = feature_id("rowsZ"), nA = feature_id("nA"), nB = feature_id("nB"); };
const Ids& I() { static const Ids i; return i; }

// ---- probes -----------------------------------------------------------------------------------------------------------------------------------
bool probe_batched(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    batched::Shape sh;
    if (!E.valid || !batched::shape(E, a, sh) || sh.Bt <= 1) return false;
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
    if (!E.valid || !tspmm::shape(E, a, sh)) { if (std::getenv("LOGDS_DEBUG_TSPMM")) std::fprintf(stderr, "tspmm probe: no (%s)\n", text_of(E).c_str()); return false; }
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
    PatternCost pc; if (!pattern_cost(E, dense_shapes(a), *pat, pc)) return false;
    f.v[feature_id("pat_nnz")] = pc.nnz; f.v[feature_id("pat_work")] = pc.nnz * pc.contracted; f.v[feature_id("pat_fwork")] = pc.fused_work; f.v[feature_id("pat_tflops")] = pc.t_flops; f.v[feature_id("pat_tcells")] = pc.t_cells;
    { double oc = 0; for (const Arg& x : a) { double n = 1; for (auto d : x.dense_dims) n *= static_cast<double>(d); oc += n; } f.v[feature_id("pat_opcells")] = oc; }   // operand cells: what the operand transposes of the strided contraction copy
    f.v[feature_id("pat_dflops")] = pc.cells * pc.contracted;                       // work of the dense product of the binary stage (the tiled route does it per row panel)
    f.v[feature_id("pat_ratio")] = pc.cells > 0 ? pc.nnz / pc.cells : 0;
    { const double r = pc.cells > 0 ? pc.nnz / pc.cells : 0, w = pc.nnz * pc.contracted;   // hinge terms of the dual-threshold cost model: the work in the sparse / mid / dense fill regime, the output cells beyond the LLC regime
      f.v[feature_id("pat_work_lo")] = r < 0.02 ? w : 0; f.v[feature_id("pat_work_hi")] = r >= 0.2 ? w : 0; f.v[feature_id("cells_big")] = pc.cells > 4194304.0 ? pc.cells : 0; }            // fill of the pattern
    f.v[feature_id("pat_rows")] = pat->dims.empty() || pat->dims[0] == 0 ? 0 : pc.nnz / static_cast<double>(pat->dims[0]);   // stored cells per row of the first output label
    f.v[I().cells] = pc.cells; f.v[I().out_cells] = pc.cells; f.v[I().out_stored] = pc.nnz;
    return true;
}
bool run_sddmm(const Equation& E, const std::vector<Arg>& a, Output& o) {
    const Coo* pat = request_pattern(); if (!pat) return false;
    std::vector<NdVec> ops;
    for (const Arg& x : a) { IntShape sh(x.dense_dims.begin(), x.dense_dims.end()); std::size_t n = 1; for (auto d : sh) n *= static_cast<std::size_t>(d); ops.emplace_back(sh, FloatBuf::view(x.dense, n, nullptr)); }
    NdVec r = einsum_at_pattern(E, ops, *pat);
    o.format = Format::Dense; o.dims = pat->dims; o.dense = r.values();
    return true;
}
static bool run_sddmm_k(PatKernel k, const Equation& E, const std::vector<Arg>& a, Output& o) {
    const Coo* pat = request_pattern(); if (!pat) return false;
    std::vector<NdVec> ops;
    for (const Arg& x : a) { IntShape sh(x.dense_dims.begin(), x.dense_dims.end()); std::size_t n = 1; for (auto d : sh) n *= static_cast<std::size_t>(d); ops.emplace_back(sh, FloatBuf::view(x.dense, n, nullptr)); }
    NdVec r = einsum_at_pattern_kernel(k, E, ops, *pat);
    o.format = Format::Dense; o.dims = pat->dims; o.dense = r.values();
    return true;
}
static bool run_sddmm_c(PatKernel k, const Equation& E, const std::vector<Arg>& a, Output& o) {   // compact: the result is a Coo over the pattern's cells (no dense output)
    const Coo* pat = request_pattern(); if (!pat) return false;
    std::vector<NdVec> ops;
    for (const Arg& x : a) { IntShape sh(x.dense_dims.begin(), x.dense_dims.end()); std::size_t n = 1; for (auto d : sh) n *= static_cast<std::size_t>(d); ops.emplace_back(sh, FloatBuf::view(x.dense, n, nullptr)); }
    o.coo = einsum_at_pattern_compact(k, E, ops, *pat); o.format = Format::Coo; o.dims = pat->dims;
    return true;
}
bool run_sddmm_coo(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_c(PatKernel::Dot, E, a, o); }
bool run_sddmm_blocked_coo(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_c(PatKernel::Blocked, E, a, o); }
bool run_sddmm_cellvec_coo(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_c(PatKernel::CellVec, E, a, o); }
bool run_sddmm_colsorted_coo(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_c(PatKernel::ColSorted, E, a, o); }
bool run_sddmm_colsorted(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_k(PatKernel::ColSorted, E, a, o); }
bool probe_sddmm_fused(const Equation& E, const std::vector<Arg>& a, Feat& f) { return a.size() >= 3 && probe_sddmm(E, a, f); }
bool run_sddmm_fused(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_k(PatKernel::Fused, E, a, o); }
bool run_sddmm_fused_coo(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_c(PatKernel::Fused, E, a, o); }
bool run_sddmm_strip(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_k(PatKernel::Strip, E, a, o); }
bool run_sddmm_strip_coo(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_c(PatKernel::Strip, E, a, o); }
bool run_sddmm_tilemask(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_k(PatKernel::TileMask, E, a, o); }
bool run_sddmm_tilemask_coo(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_c(PatKernel::TileMask, E, a, o); }
bool run_sddmm_blocked(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_k(PatKernel::Blocked, E, a, o); }
bool run_sddmm_tiled(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_k(PatKernel::Tiled, E, a, o); }
bool run_sddmm_cellvec(const Equation& E, const std::vector<Arg>& a, Output& o) { return run_sddmm_k(PatKernel::CellVec, E, a, o); }
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_tspmm(tspmm::Kernel k) {
    return [k](const Equation& E, const std::vector<Arg>& a, Output& o) {
        tspmm::Shape sh;
        if (!tspmm::shape(E, a, sh)) return false;
        o.dims = sh.out_dims; o.format = Format::Dense;
        const double rows = static_cast<double>(sh.Bt) * static_cast<double>(sh.C), N = static_cast<double>(sh.N);
        const double live = std::min(static_cast<double>(a[static_cast<std::size_t>(sh.si)].sparse->nnz()), rows);
        o.dense = FloatBuf::zeroed(static_cast<std::size_t>(rows * N), batched::prefer_huge(live, rows, N));
        return tspmm::run(E, a, k, o.dense.data());
    };
}
// dense star (forward "sbx,sby,sbz->s" and the gradient of one star input): operands read from their dense buffers (a sparse operand through its dense twin), nothing of size S*B*X written
static bool dfstar_plan(const Equation& E, const std::vector<Arg>& a, std::vector<const float*>& p, std::vector<std::vector<std::int64_t>>& sh, dense_fused::Kernel& k, std::vector<std::int64_t>& os) {
    if (!E.valid || a.size() < 2 || a.size() > 5) return false;
    for (const Arg& x : a) { const float* q = x.sparse ? x.twin : x.dense; if (!q || x.ones) return false; p.push_back(q); const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims; sh.emplace_back(d.begin(), d.end()); }
    if (!dense_fused::plan(E, sh, k, os)) return false;
    return k == dense_fused::Kernel::StarFused || k == dense_fused::Kernel::StarPresum || k == dense_fused::Kernel::StarBwd;
}
bool probe_dfstar(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    std::vector<const float*> p; std::vector<std::vector<std::int64_t>> sh; dense_fused::Kernel k; std::vector<std::int64_t> os;
    if (!dfstar_plan(E, a, p, sh, k, os)) return false;
    double oc = 1; for (auto d : os) oc *= static_cast<double>(d);
    f.v[I().cells] = oc; f.v[I().out_cells] = oc; f.v[I().out_stored] = oc;
    return true;
}
bool run_dfstar(const Equation& E, const std::vector<Arg>& a, Output& o) {
    std::vector<const float*> p; std::vector<std::vector<std::int64_t>> sh; dense_fused::Kernel k; std::vector<std::int64_t> os;
    if (!dfstar_plan(E, a, p, sh, k, os)) return false;
    std::size_t n = 1; for (auto d : os) n *= static_cast<std::size_t>(d);
    o.format = Format::Dense; o.dims.assign(os.begin(), os.end()); o.dense = FloatBuf::uninitialised(n);
    dense_fused::run_into(k, E, sh, p.data(), o.dense.data());
    return true;
}
bool probe_dfstar_fwd(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    std::vector<const float*> p; std::vector<std::vector<std::int64_t>> sh; dense_fused::Kernel k; std::vector<std::int64_t> os;
    if (!dfstar_plan(E, a, p, sh, k, os) || k == dense_fused::Kernel::StarBwd) return false;
    return probe_dfstar(E, a, f);
}
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_dfstar_forced(dense_fused::Kernel forced) {
    return [forced](const Equation& E, const std::vector<Arg>& a, Output& o) {
        std::vector<const float*> p; std::vector<std::vector<std::int64_t>> sh; dense_fused::Kernel k; std::vector<std::int64_t> os;
        if (!dfstar_plan(E, a, p, sh, k, os) || k == dense_fused::Kernel::StarBwd) return false;
        std::size_t n = 1; for (auto d : os) n *= static_cast<std::size_t>(d);
        o.format = Format::Dense; o.dims.assign(os.begin(), os.end()); o.dense = FloatBuf::uninitialised(n);
        dense_fused::run_into(forced, E, sh, p.data(), o.dense.data());
        return true;
    };
}
// dense chain3 "ab,bc,cd->ad": the three fused kernels (row blocks / re-associated / register tile), each its own route so the decision can choose among them and the fit prices each one
static bool dfchain_plan(const Equation& E, const std::vector<Arg>& a, std::vector<const float*>& p, dense_fused::ChainShape& cs) {
    if (!E.valid || a.size() != 3) return false;
    std::vector<std::vector<std::int64_t>> sh;
    for (const Arg& x : a) { const float* q = x.sparse ? x.twin : x.dense; if (!q || x.ones) return false; p.push_back(q); const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims; sh.emplace_back(d.begin(), d.end()); }
    return dense_fused::parse_chain3(E, sh, cs);
}
bool probe_dfchain(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    std::vector<const float*> p; dense_fused::ChainShape cs;
    if (!dfchain_plan(E, a, p, cs)) return false;
    const double oc = static_cast<double>(cs.A) * static_cast<double>(cs.D);
    f.v[I().cells] = oc; f.v[I().out_cells] = oc; f.v[I().out_stored] = oc;
    return true;
}
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_dfchain(dense_fused::Kernel k) {
    return [k](const Equation& E, const std::vector<Arg>& a, Output& o) {
        std::vector<const float*> p; dense_fused::ChainShape cs;
        if (!dfchain_plan(E, a, p, cs)) return false;
        o.format = Format::Dense; o.dims = {static_cast<std::int64_t>(cs.A), static_cast<std::int64_t>(cs.D)}; o.dense = FloatBuf::uninitialised(cs.A * cs.D);
        std::vector<std::vector<std::int64_t>> sh; for (const Arg& x : a) { const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims; sh.emplace_back(d.begin(), d.end()); }
        dense_fused::run_into(k, E, sh, p.data(), o.dense.data());
        return true;
    };
}
// ---- the universal tape (tape.hpp): every operand through its dense buffer (a sparse one through its twin, else densified into a thread-local buffer) ----
namespace {
bool tape_dims(const std::vector<Arg>& a, std::vector<std::vector<std::int64_t>>& dims) {
    dims.clear();
    for (const Arg& x : a) { if (x.nc_sparse || x.derived || x.ones) return false; const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims; if (!x.sparse && !x.dense) return false; dims.emplace_back(d.begin(), d.end()); }
    return true;
}
struct TapeCacheEntry { std::uint32_t id; std::vector<std::vector<std::int64_t>> dims; std::shared_ptr<const tape::Tape> t; };
std::shared_ptr<const tape::Tape> tape_for(const Equation& E, const std::vector<std::vector<std::int64_t>>& dims) {   // compiled once per (interned equation, shapes), per thread
    thread_local std::vector<TapeCacheEntry> cache;
    if (E.cid != 0) for (const TapeCacheEntry& e : cache) if (e.id == E.cid && e.dims == dims) return e.t;
    auto t = std::make_shared<tape::Tape>();
    if (!tape::compile(E, dims, tape::Options{}, *t)) return nullptr;
    if (E.cid != 0) { if (cache.size() >= 64) cache.erase(cache.begin()); cache.push_back({E.cid, dims, t}); }
    return t;
}
}  // namespace
bool probe_tape(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    std::vector<std::vector<std::int64_t>> dims; if (!E.valid || a.size() != E.nin || !tape_dims(a, dims)) return false;
    const auto t = tape_for(E, dims); if (!t) return false;
    f.v[I().cells] = static_cast<double>(t->out_numel); f.v[I().out_cells] = static_cast<double>(t->out_numel); f.v[I().out_stored] = static_cast<double>(t->out_numel);
    return true;
}
bool run_tape(const Equation& E, const std::vector<Arg>& a, Output& o) {
    std::vector<std::vector<std::int64_t>> dims; if (!E.valid || a.size() != E.nin || !tape_dims(a, dims)) return false;
    const auto t = tape_for(E, dims); if (!t) return false;
    thread_local std::vector<std::vector<float>> dens; dens.resize(a.size());   // densified sparse operands without a twin
    {   // the budget covers what the tape materialises: the result, its arena and the operands it has to densify (OutOfBudget, never a SIGKILL)
        unsigned long long need = memory::dense_bytes(static_cast<unsigned long long>(t->out_numel)) + memory::dense_bytes(t->ws_floats), held = 0;
        for (const Arg& x : a) if (!x.dense && !x.twin) need += memory::dense_bytes(x.sparse->numel()); else if (x.sparse) held += x.sparse->bytes();
        memory::require(need, held, "tape.compose");
    }
    const float* p[coo::kEqMaxOps];
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (a[k].dense) p[k] = a[k].dense;
        else if (a[k].twin) p[k] = a[k].twin;
        else { const std::size_t n = a[k].sparse->numel(); dens[k].assign(n, 0.f); a[k].sparse->to_dense(dens[k].data()); p[k] = dens[k].data(); }
    }
    o.format = Format::Dense; o.dims.assign(t->out_dim, t->out_dim + t->out_rank); o.dense = FloatBuf::uninitialised(static_cast<std::size_t>(t->out_numel));
    return tape::run(*t, p, o.dense.data());
}
bool probe_chainsp(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    chainsp::Plan pl;
    if (!chainsp::plan(E, a, pl)) return false;
    const double nnz = static_cast<double>(a[static_cast<std::size_t>(pl.si)].sparse->nnz()); double oc = 1; for (auto d : pl.out_dims) oc *= static_cast<double>(d);
    f.v[I().nnz] = nnz; f.v[I().nnzN] = pl.sparse_flops; f.v[I().cells] = oc; f.v[I().out_cells] = oc; f.v[I().out_stored] = oc;
    f.v[feature_id("chain_dflops")] = pl.dense_flops; f.v[feature_id("chain_sflops")] = pl.sparse_flops;
    return true;
}
bool run_chainsp(const Equation& E, const std::vector<Arg>& a, Output& o) {
    chainsp::Plan pl;
    if (!chainsp::plan(E, a, pl)) return false;
    o.format = Format::Dense; o.dims = pl.out_dims;
    return chainsp::run(E, a, pl, o.dense);
}
bool probe_star(const Equation& E, const std::vector<Arg>& a, Feat& f) {
    star::Shape sh;
    if (!E.valid || !star::shape(E, a, sh)) return false;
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
        auto cur = einsum_auto_stream(E, a);
        Batch b; std::size_t cells = 0;
        if (param("stream_verify") > 0) {   // correctness check (witnesses): every batch is scattered into a dense result, which is then compared with the reference like any other route
            std::size_t n = 1; for (auto d : cur->dims) n *= static_cast<std::size_t>(d);
            std::vector<float> y(n, 0.f);
            while (cur->next(b)) for (std::size_t i = 0; i < b.n; ++i) y[static_cast<std::size_t>(b.keys[i])] += b.vals[i];
            o.format = Format::Dense; o.dims = cur->dims; o.dense = FloatBuf::adopt(std::move(y));
            return true;
        }
        while (cur->next(b)) cells += b.n;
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
        batched::Shape sh;
        if (!batched::shape(E, a, sh)) return false;
        batched::Stats st;
        o.dims = sh.out_dims;
        if (!dense) { o.format = Format::RowSparse; return batched::run(E, a, mkl_kernel, &o.rs, nullptr, &st, current_threads()); }
        const double rows = static_cast<double>(sh.Bt * sh.M), N = static_cast<double>(sh.N);
        const double live = static_cast<double>(batched::live_rows(*a[static_cast<std::size_t>(sh.si)].sparse, sh.M, sh.K));
        o.format = Format::Dense;
        o.dense = FloatBuf::zeroed(static_cast<std::size_t>(rows * N), batched::prefer_huge(live, rows, N));
        return batched::run(E, a, mkl_kernel, nullptr, o.dense.data(), &st, current_threads());
    };
}
// stream routes: the product is produced block by block (cache-resident) and delivered straight into the exit - no RowSparse intermediate, no full-size compact buffer
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_batched_stream(bool mkl_kernel, bool dense) {
    return [=](const Equation& E, const std::vector<Arg>& a, Output& o) {
        batched::Shape sh;
        if (!batched::shape(E, a, sh)) return false;
        o.dims = sh.out_dims; const std::size_t N = static_cast<std::size_t>(sh.N);
        if (dense) {
            const double rows = static_cast<double>(sh.Bt * sh.M), live = static_cast<double>(batched::live_rows(*a[static_cast<std::size_t>(sh.si)].sparse, sh.M, sh.K));
            o.format = Format::Dense; o.dense = FloatBuf::zeroed(static_cast<std::size_t>(rows) * N, batched::prefer_huge(live, rows, static_cast<double>(N)));
            float* out = o.dense.data();
            return batched::run_stream(E, a, mkl_kernel, [&](const std::uint64_t* rows_id, std::size_t nr, const float* blk) { for (std::size_t i = 0; i < nr; ++i) std::memcpy(out + static_cast<std::size_t>(rows_id[i]) * N, blk + i * N, N * sizeof(float)); });
        }
        std::vector<std::uint64_t> keys; std::vector<float> vals;
        const bool ok = batched::run_stream(E, a, mkl_kernel, [&](const std::uint64_t* rows_id, std::size_t nr, const float* blk) {
            for (std::size_t i = 0; i < nr; ++i) { const std::uint64_t base = rows_id[i] * N; const float* row = blk + i * N; for (std::size_t n = 0; n < N; ++n) if (row[n] != 0.f) { keys.push_back(base + n); vals.push_back(row[n]); } }
        });
        if (!ok) return false;
        o.format = Format::Coo; o.coo = Coo::from_sorted_unique(o.dims, keys, vals);
        return true;
    };
}
bool run_star(const Equation& E, const std::vector<Arg>& a, Output& o, bool mirror, bool bitmap) {
    std::vector<float> y; std::vector<std::int64_t> od;
    if (!star::run(E, a, y, &od, nullptr, mirror, bitmap)) return false;
    o.format = Format::Dense; o.dims = od; o.dense = FloatBuf::adopt(std::move(y));
    return true;
}
bool all_mirrors(const std::vector<Arg>& a) { for (const Arg& x : a) if (!x.sparse || !x.sparse->has_dense_mirror()) return false; return true; }
}  // namespace logds::AGREE::coo::routes::kernels
