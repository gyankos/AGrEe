// calibrate.hpp - fit the dispatcher's cost constants ON THIS MACHINE, from C++ only, and hand them to the planner.
//
//   calibrate(opt, &rep)   runs micro-experiments of OUR routes (forced MKL SpMM / GEMM / join on synthetic S[M,K]*D[K,N] products over a grid of sizes, densities and widths, cheapest
//                          cases first, stopping at the time budget), fits  t = alpha + sum_j beta_j * w_j  per route by weighted non-negative least squares, checks the fit by
//                          leave-one-size-group-out (fit without a group, predict it, does the model still pick the fastest route?), and -- only if the fit is sane -- writes the constants
//                          into dispatch_constants(). Nothing from any other library is timed or fitted.
//   save_profile(path)     then persists every constant by name (profile.hpp); load_profile(path) reads them back at start-up.
// Typical start-up:  if (!load_profile(p)) { calibrate(); save_profile(p); }
#pragma once
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace logds::AGREE::coo {

struct CalibrateOptions {
    double budget_s = 30.0;    // wall-clock cap for the experiments
    int reps = 7;              // repetitions per timing (median); reduced automatically for slow cases
    std::uint64_t seed = 1;
    bool apply = true;         // write the fitted constants into dispatch_constants() when the fit is accepted
    std::ostream* log = nullptr;
    std::string dump_csv;      // if set: every measured point (M,K,N,nnz, ns per route) is written here, for inspecting residuals
};
struct CalibrateReport {
    struct Fit { std::string route; std::vector<std::string> names; std::vector<double> coef; double rms_log = 0; std::size_t n = 0; std::string note; };
    std::vector<Fit> fits;
    std::size_t points = 0, held_out = 0, held_out_correct = 0;
    double regret_geo = 1, regret_worst = 1, seconds = 0;
    bool accepted = false;
    std::string note;
};
// Returns true when the fit was accepted (and applied if opt.apply).
bool calibrate(const CalibrateOptions& opt = {}, CalibrateReport* rep = nullptr);

}  // namespace logds::AGREE::coo
