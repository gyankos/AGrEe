// dump_routes - the route catalogue in registration order, one line per route, plus the models file: the regression check of any change to how routes are registered (diff the output before / after).
//   dump_routes <out_prefix>   writes <out_prefix>.catalog (name, family, native, flags, library, witness, equations) and <out_prefix>.models (save_models)
#include <cstdio>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
using namespace logds::AGREE::coo;
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: dump_routes <out_prefix>\n"); return 1; }
    routes::ensure_builtin_routes();
    std::FILE* f = std::fopen((std::string(argv[1]) + ".catalog").c_str(), "w"); if (!f) return 1;
    for (const routes::Route* r : routes::route_order()) {
        std::string lib; for (const std::string& t : r->library) lib += t + ",";
        std::fprintf(f, "%u %s | %s | native=%d auto=%d par=%d legacy=%d bwd=%d pat=%d dense_args=%d phase=%s | any_eq=%d eq_mask=%u | lib=%s | w=%s [%s] bwd=%d\n", r->index, r->name.c_str(), r->family.c_str(), static_cast<int>(r->native),
                     r->automatic, r->parallel, r->legacy, 0, r->exploits_pattern, r->dense_args, r->phase.c_str(), r->any_eq, r->eq_mask, lib.c_str(), r->meta.witness_eq.c_str(), r->meta.witness_ops.c_str(), r->meta.witness_bwd);
    }
    std::fclose(f);
    std::string why; if (!routes::save_models(std::string(argv[1]) + ".models", &why)) { std::fprintf(stderr, "save_models: %s\n", why.c_str()); return 1; }
    return 0;
}
