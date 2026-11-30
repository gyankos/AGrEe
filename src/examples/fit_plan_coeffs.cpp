// fit_plan_coeffs - measurement and file writer of the plan's cost coefficients (the regression is python/.../fit_plan_coeffs.py, the driver scripts/fit_plan_coeffs.sh).
//   fit_plan_coeffs measure <out.csv> [reps=7] [seed=1]   one row per case: time_ns (minimum over reps of a warm run of GeneralPlan) and the features f_i of the chosen program (ProgramCost::features), in kCoeffNames order
//   fit_plan_coeffs write <coeffs.txt> v0 ... v8           the coefficient file (plan_coeffs_io.hpp), stamped with this machine's fingerprint
//   fit_plan_coeffs show <coeffs.txt>                     what would be loaded (or why not)
// The timing is taken under the pinning of scripts/fit_plan_coeffs.sh (core of timing_core.py, nothing else running): this binary does not pin and never builds anything while measuring.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_coeffs_io.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_general.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
using namespace logds::AGREE;
namespace coo_ = logds::AGREE::coo;
namespace pl = logds::AGREE::coo::routes::plan;
namespace rt = logds::AGREE::coo::routes;

namespace {
// ns per vector FMA of a fixed, cache-resident loop (the clock reference of the protocol): measured before and after every case; the fit works in these units so a core-speed state change between sessions cancels
double clock_ref_ns() {
    static float a[1024], b[1024]; for (int i = 0; i < 1024; ++i) { a[i] = 1.0f + i * 1e-4f; b[i] = 0.5f; }
    double best = 1e300;
    for (int r = 0; r < 5; ++r) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 200; ++it) for (int i = 0; i < 1024; i += 8) for (int j = 0; j < 8; ++j) acc[j] += a[i + j] * b[i + j];
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        volatile float sink = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7]; (void)sink; best = std::min(best, ns / (200.0 * 1024.0 / 8.0));
    }
    return best;
}
struct Case { std::string eq; std::vector<std::vector<std::int64_t>> shapes; };
// the case set: sizes spanning cache-resident to beyond the last-level cache, and every equation shape the programs are made of (GEMM, batched, chains, Hadamard-reduce, private-label sums, outer products, permutations)
std::vector<Case> cases() {
    std::vector<Case> cs;
    for (std::int64_t n : {4, 8, 16, 32, 64, 128, 256, 512}) {
        cs.push_back({"ij,jk->ik", {{n, n}, {n, n}}});
        cs.push_back({"ij,jk,kl->il", {{n, n}, {n, n}, {n, n}}});
        cs.push_back({"ij,jk,kl,lm->im", {{n, n / 2 + 1}, {n / 2 + 1, n}, {n, n / 2 + 1}, {n / 2 + 1, n}}});
        cs.push_back({"ij,ij->", {{n, n}, {n, n}}});
        cs.push_back({"ij,ij->ij", {{n, n}, {n, n}}});
        cs.push_back({"ijk->ki", {{n / 4 + 1, n / 4 + 1, n / 4 + 1}}});
        cs.push_back({"ij->j", {{n, n}}});
        cs.push_back({"ij,kl->ijkl", {{n / 8 + 1, n / 8 + 1}, {n / 8 + 1, n / 8 + 1}}});
        cs.push_back({"sa,sb,sc->s", {{n * 4, 8}, {n * 4, 8}, {n * 4, 8}}});
        cs.push_back({"sbx,sby->s", {{n, 8, 8}, {n, 8, 8}}});
    }
    for (std::int64_t b : {2, 8, 32, 128}) for (std::int64_t n : {4, 8, 16, 32}) cs.push_back({"bij,bjk->bik", {{b, n, n}, {b, n, n}}});
    for (std::int64_t m : {1, 4, 64}) for (std::int64_t k : {64, 512, 2048}) cs.push_back({"ij,jk->ik", {{m, k}, {k, 32}}});
    return cs;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "write" && argc == 3 + static_cast<int>(pl::CostCoeffs::kCount)) {
        double v[pl::CostCoeffs::kCount]; for (std::size_t i = 0; i < pl::CostCoeffs::kCount; ++i) v[i] = std::atof(argv[3 + i]);
        const pl::CostCoeffs k = pl::CostCoeffs::from_array(v, pl::CostCoeffs::kCount);
        if (!pl::save_coeffs(argv[2], k)) { std::fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
        std::printf("wrote %s\n", argv[2]); return 0;
    }
    if (cmd == "defaults") { for (double v : pl::CostCoeffs{}.values()) std::printf("%.17g ", v); std::printf("\n"); return 0; }
    if (cmd == "show" && argc == 3) {
        pl::CostCoeffs k; const pl::CoeffsError e = pl::load_coeffs(argv[2], k);
        std::printf("%s: %s\n", argv[2], e == pl::CoeffsError::Ok ? "loads on this machine" : e == pl::CoeffsError::Machine ? "stamped for ANOTHER machine (refused)" : e == pl::CoeffsError::Open ? "cannot be opened" : e == pl::CoeffsError::Value ? "has an invalid value" : "malformed");
        return e == pl::CoeffsError::Ok ? 0 : 2;
    }
    if (cmd != "measure" || argc < 3) { std::fprintf(stderr, "usage: fit_plan_coeffs measure <out.csv> [reps] [seed] | write <file> v0..v%zu | show <file>\n", pl::CostCoeffs::kCount - 1); return 1; }
    const int reps = argc > 3 ? std::atoi(argv[3]) : 7; std::mt19937 g(argc > 4 ? static_cast<unsigned>(std::atoi(argv[4])) : 1u);
    std::FILE* out = std::fopen(argv[2], "w"); if (!out) return 1;
    std::fprintf(out, "eq,shapes,time_ns,clock_ns"); for (const char* n : pl::CostCoeffs::kCoeffNames) std::fprintf(out, ",f_%s", n); std::fprintf(out, "\n");
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (const Case& cs : cases()) {
        std::vector<NdVec> ops; std::vector<coo_::Arg> args;
        for (const auto& sh : cs.shapes) { IntShape s(sh.begin(), sh.end()); std::size_t n = 1; for (auto e : sh) n *= static_cast<std::size_t>(e); std::vector<float> v(n); for (auto& x : v) x = u(g); ops.emplace_back(s, std::move(v)); }
        for (const NdVec& o : ops) { coo_::Arg a; a.dense = o.values().data(); a.dense_dims.assign(o.shape().begin(), o.shape().end()); args.push_back(a); }
        const coo_::Equation E = coo_::parse_equation(cs.eq); if (!E.valid) continue;
        pl::Ctx c; if (!pl::Ctx::make(E, args, c)) continue;
        const pl::Program* p = pl::GeneralPlan::plan_for(c); if (!p) continue;
        double f[pl::CostCoeffs::kCount]; pl::ProgramCost::features(*p, c, pl::ProgramEnv::get(), f);
        rt::Output o; if (!pl::GeneralPlan::run(E, args, o)) continue;   // warm: plan cached, buffers touched
        const double ck0 = clock_ref_ns(); double best = 1e300;
        for (int r = 0; r < reps; ++r) { const auto t0 = std::chrono::steady_clock::now(); pl::GeneralPlan::run(E, args, o); best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count()); }
        std::string sh; for (const auto& s : cs.shapes) { if (!sh.empty()) sh += ';'; for (std::size_t i = 0; i < s.size(); ++i) sh += (i ? "x" : "") + std::to_string(s[i]); }
        const double clk = std::min(ck0, clock_ref_ns()); std::fprintf(out, "\"%s\",%s,%.1f,%.6g", cs.eq.c_str(), sh.c_str(), best, clk); for (std::size_t i = 0; i < pl::CostCoeffs::kCount; ++i) std::fprintf(out, ",%.6g", f[i]); std::fprintf(out, "\n");
    }
    std::fclose(out); return 0;
}
