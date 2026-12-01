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
        register_families({"batched", "tspmm", "sddmm"});
        register_families({"ndvec", "stream"});
        // star
        register_families({"star"});
        // outer
        {
            register_families({"outer"});
        }
        // rows (RowSparse chain)
        {
            register_families({"chain"});
        }
        // spgemm (Gustavson)
        {
            register_families({"spgemm"});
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
