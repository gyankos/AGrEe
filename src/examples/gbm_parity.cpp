// gbm_parity <gbm_experts.json> <parity.csv> [tol=1e-9]: replays the Python predictions (export_gbm.write_parity) through the C++ boosted experts; exit 0 when the largest difference <= tol.
#include <cstdio>
#include <cstdlib>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/gbm.hpp"
using namespace logds::AGREE::coo::routes::experts;
int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: gbm_parity model.json parity.csv [tol]\n"); return 2; }
    const double tol = argc > 3 ? std::atof(argv[3]) : 1e-9;
    GbmModel m; if (const LoadError e = m.load(argv[1]); e != LoadError::Ok) { std::fprintf(stderr, "load failed: %s\n", to_string(e)); return 2; }
    GbmParity p; if (!gbm_parity(m, argv[2], p)) { std::fprintf(stderr, "parity file unreadable or not of this model\n"); return 2; }
    std::printf("rows %zu  max|dq| %.3g  max|dpok| %.3g  tol %.3g  %s\n", p.rows, p.max_q, p.max_ok, tol, (p.max_q <= tol && p.max_ok <= tol) ? "PASS" : "FAIL");
    return (p.max_q <= tol && p.max_ok <= tol) ? 0 : 1;
}
