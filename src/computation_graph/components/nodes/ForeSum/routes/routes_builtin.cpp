// routes_builtin.cpp - the built-in routes, registered exactly like a user route: probe (features from headers / cached statistics), model (default coefficients from the sweeps; tune.hpp refits
// them), run. Families: batched (live-row products), star (factorised reduce-then-intersect), outer (Kronecker emit), rows (RowSparse chain), spgemm (Gustavson), and a `legacy.<family>.<format>`
// route per family that runs the general planner (AutoOptions::routes = false) so that the specialised kernels and the planner are ranked by the same kind of model.
#include "logds/AGREE/sync.hpp"
#include <atomic>
#include <fstream>
#include <map>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/batched/batched.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/learned_prior.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/outer/outer.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star.hpp"
namespace logds::AGREE::coo::routes {
namespace {
// cold-start models fitted by `tune_routes fit` + `tune_routes emit` on the dev box: the whole models file (term models, delivery models, training ranges, plan memory, parameters) as text;
// routes_defaults.inc is regenerated, never edited by hand
const char* const kDefaultModels =
#include "routes_defaults.inc"
;
using Probe = std::function<bool(const Equation&, const std::vector<Arg>&, Feat&)>;

// The kernels themselves are in algorithms/<group>.hpp, each with its own traits and its own self-registration; the helpers they call are in kernel_support.cpp.
using namespace kernels;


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
void family_witness(Route& r, const std::string& family) {   // the planner routes run on the smallest query of their family
    if (family == "star") { r.meta.witness_eq = "sa,sb,sc->s"; r.meta.witness_ops = "S:8x6:0.4 S:8x6:0.4 S:8x6:0.4"; }
    else if (family == "batched") { r.meta.witness_eq = "bij,bjk->bik"; r.meta.witness_ops = "S:2x16x16:0.2 D:2x16x8"; }
    else if (family == "outer") { r.meta.witness_eq = "ab,cd->abcd"; r.meta.witness_ops = "S:6x6:0.3 S:6x6:0.3"; }
    else if (family == "chain") { r.meta.witness_eq = "bi,ia,ac->bc"; r.meta.witness_ops = "S:16x12:0.2 D:12x8 D:8x6"; }
    else if (family == "spgemm") { r.meta.witness_eq = "ij,jk->ik"; r.meta.witness_ops = "S:24x16:0.2 S:16x12:0.2"; }
    else { r.meta.witness_eq = "ij,jk->ik"; r.meta.witness_ops = "S:24x16:0.2 D:16x8"; }
}
void set_strategy_meta(Route& r, const std::string& strat, const std::string& inputs) {
    family_witness(r, r.family);
    const StrategyDoc d = strategy_doc(strat);
    r.meta.summary = d.summary; r.meta.time = d.time; r.meta.space = d.space; r.meta.sources = d.sources; r.meta.inputs = inputs;
}

void legacy(const std::string& family, Probe probe, Model dense_m, Model coo_m, std::vector<std::string> lib) {
    for (const char* x : {"dflops", "anumel"}) if (std::find(lib.begin(), lib.end(), x) == lib.end()) lib.push_back(x);   // header features: the dense strategies cost what the whole contraction / the densified operands cost
    Route d; d.name = "legacy." + family + ".dense"; d.family = family; d.native = Format::Dense; d.probe = probe; d.model = std::move(dense_m); d.library = lib;
    d.run = [](const Equation& E, const std::vector<Arg>& a, Output& o) { AutoOptions op; op.routes = false; PlanInfo pi; NdVec y = einsum_auto_dense(E, a, &pi, op); if (std::getenv("LOGDS_DEBUG_PLAN")) { std::fprintf(stderr, "legacy planner: %s ran %s (sparse args:", text_of(E).c_str(), strategy_name(pi.strategy)); for (const Arg& x : a) std::fprintf(stderr, " %d", x.sparse ? 1 : 0); std::fprintf(stderr, ")\n"); } o.format = Format::Dense; o.dims = y.shape(); o.dense = y.values(); return true; };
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

// No list of the algorithms exists: each kernel above publishes itself with one `inline const AutoRegisterAlgorithm<K>` (algorithm.hpp, the pattern of registry.hpp). The planner routes of a family are registered
// right after the family's own algorithms, which keeps the registration order (the first route that runs is the reference of `err`; ties go to the first).
void register_families(std::initializer_list<std::string_view> families) {
    sort_algorithm_entries();
    for (const AlgorithmEntry& e : algorithm_entries()) for (std::string_view f : families) if (e.family == f && !e.taken) { e.taken = true; register_route(e.make()); break; }
}

void ensure_builtin_routes() {
    static logds::sync::OnceFlag once;
    logds::sync::call_once(once, [] {
        std::stable_sort(algorithm_entries().begin(), algorithm_entries().end(), [](const AlgorithmEntry& a, const AlgorithmEntry& b) { return a.priority < b.priority; });   // by the priority template parameter: independent of the static-initialisation order
        const std::vector<std::string> blib = {"1", "nnzN", "liveN", "cells", "P4", "H2", "live", "touch", "nnzN*inv_thr", "liveN*inv_thr", "par"};   // (the library of the legacy planner route of the batched family)
        register_families({"batched", "tspmm", "sddmm"});
        legacy("batched", probe_batched, make_model({{"1", 0.02}, {"cells", 1.7e-7}, {"nnzN", 1.4e-7}}), make_model({{"1", 0.05}, {"cells", 4.0e-7}, {"nnzN", 1.4e-7}}), blib);
        register_families({"ndvec", "stream"});
        legacy("ndvec", probe_ndvec, make_model({{"1", 0.03}, {"ndv_est", 0.3}, {"out_cells", 2e-7}}), make_model({{"1", 0.05}, {"ndv_est", 0.5}, {"out_cells", 4e-7}}), {"1", "ndv_est", "ndv_dense", "out_cells"});
        // star
        const std::vector<std::string> slib = {"1", "nnz", "red", "tcells", "nsh"};
        register_families({"star"});
        legacy("star", probe_star, make_model({{"1", 0.01}, {"tcells", 4.0e-7}, {"nnz", 3.0e-6}}), make_model({{"1", 0.01}, {"tcells", 4.0e-7}, {"nnz", 3.0e-6}}), slib);
        // outer
        {
            register_families({"outer"});
            legacy("outer", probe_outer, make_model({{"1", 0.01}, {"out_cells", 3e-7}}), make_model({{"1", 0.01}, {"out_stored", 5e-6}}), {"1", "out_stored", "out_cells", "nA", "nB"});
        }
        // rows (RowSparse chain)
        {
            register_families({"chain"});
            legacy("chain", probe_rows, make_model({{"1", 0.02}, {"nnzN", 3e-7}, {"out_cells", 3e-7}}), make_model({{"1", 0.02}, {"nnzN", 3e-7}, {"out_stored", 5e-6}}), {"1", "nnzN", "rowsNZ", "out_cells", "out_stored"});
        }
        // spgemm (Gustavson)
        {
            register_families({"spgemm"});
            legacy("spgemm", probe_spgemm, make_model({{"1", 0.02}, {"flops", 1e-5}, {"out_nnz", 3e-5}}), make_model({{"1", 0.02}, {"flops", 1e-5}, {"out_nnz", 3e-5}}), {"1", "flops", "out_nnz", "rows_ne", "out_cells"});
        }
        for (const AlgorithmEntry& e : algorithm_entries()) if (!e.taken) { e.taken = true; register_route(e.make()); }   // an algorithm of a family not named above is registered last, never forgotten
        for (const std::string& n : route_names()) if (Route* r = find_route(n)) if (r->probe_key.empty() && n != "star.mirror") r->probe_key = r->family;   // built-in routes of a family share their probe (star.mirror has its own: it adds the mirror condition)
        { std::string why; if (!load_models_text(kDefaultModels, &why) && std::getenv("LOGDS_DEBUG_ROUTES")) std::fprintf(stderr, "routes: compiled-in models: %s\n", why.c_str()); }   // compiled-in fitted defaults replace the hand-set guesses above; a models file (below) replaces them in turn
        std::string mpath; if (const char* e = std::getenv("LOGDS_MODELS")) mpath = e; else if (const char* pr = std::getenv("LOGDS_PROFILE")) { std::ifstream t(std::string(pr) + ".models"); if (t) mpath = std::string(pr) + ".models"; }
        if (!mpath.empty()) { std::string why; load_models_registered(mpath, &why); }
        if (const char* xe = std::getenv("LOGDS_EXPERTS")) { if (const auto e = load_experts(xe); e != experts::LoadError::Ok) std::fprintf(stderr, "LOGDS_EXPERTS: %s\n", experts::to_string(e)); }   // the expert stack (experts.hpp)
        if (const char* ge = std::getenv("LOGDS_GBM")) { if (const auto e = load_gbm(ge); e != experts::LoadError::Ok) std::fprintf(stderr, "LOGDS_GBM: %s\n", experts::to_string(e)); }   // boosted experts: the verifier behind the student router (experts.router, experts.gbm)
        if (const char* se = std::getenv("LOGDS_STUDENT")) { if (const auto e = load_student(se); e != experts::LoadError::Ok) std::fprintf(stderr, "LOGDS_STUDENT: %s\n", experts::to_string(e)); }   // the ranking student (experts.hpp)
        if (const char* rf = std::getenv("LOGDS_RECORD")) set_record_file(rf);   // query recorder (routes.cpp)
        if (const char* se = std::getenv("LOGDS_STUDENT_BWD")) { if (const auto e = load_student(se, 1); e != experts::LoadError::Ok) std::fprintf(stderr, "LOGDS_STUDENT_BWD: %s\n", experts::to_string(e)); }   // the backward student: its own small model
        if (const char* ge = std::getenv("LOGDS_GATEWAY_BWD")) { if (const auto e = load_gateway(ge, 1); e != experts::LoadError::Ok) std::fprintf(stderr, "LOGDS_GATEWAY_BWD: %s\n", experts::to_string(e)); }
        if (const char* ge = std::getenv("LOGDS_GATEWAY")) { if (const auto e = load_gateway(ge); e != experts::LoadError::Ok) std::fprintf(stderr, "LOGDS_GATEWAY: %s\n", experts::to_string(e)); }   // the small-query gateway (gateway.hpp)
        if (const char* te = std::getenv("LOGDS_ROUTE_TREE")) { std::string why; if (!load_route_tree(te, &why)) std::fprintf(stderr, "LOGDS_ROUTE_TREE: %s\n", why.c_str()); }   // the table-driven route tree (tune_routes tree)
        if (const char* pe = std::getenv("LOGDS_PRIOR")) { std::string why; if (prior::load_file(pe, &why)) set_param("routes.prior", 1.0); else std::fprintf(stderr, "LOGDS_PRIOR: %s\n", why.c_str()); }   // a prior file switches the prior on
    });
}
}  // namespace logds::AGREE::coo::routes
