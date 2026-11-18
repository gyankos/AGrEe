#pragma once
#include <cstdint>
// learned_prior.hpp - a data-driven PRIOR for the route ranking: per route a power law  log t_r = w_r . phi(x)  of purely structural features of the query (ranks, log2 extents padded to
// 8 dimensions, per-operand density, exact FLOP / nnz / byte counts, transposed flag - never a predicted time), fitted on MEASURED times by python/logds/AGREE/models/others/fit_route_learner.py (Huber ridge in log space).
// `choose` uses it for the routes it covers (param routes.prior = 1) instead of the hand-fitted cost model, with a risk term kappa * (training rms of the route) against the winner's curse; a measured
// time (feedback) still overrides it. The file is JSON (parsed with yaml-cpp); the compiled-in default is prior_default.inc (empty = no prior).
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
namespace logds::AGREE::coo::prior {
constexpr int kNumFeatures = 46;
// structural feature vector (kNumFeatures values) of a query; false when the equation is not of the form "a,b->c" with 1..8 operands
bool features(const Equation& E, const std::vector<Arg>& args, double* x);
bool load_text(const std::string& json, std::string* why = nullptr);
bool load_file(const std::string& path, std::string* why = nullptr);
bool loaded();
// prediction (ms, includes the conversion into a dense result) of route `name` for the feature vector, risk term included; false if the prior has no model of that route
bool predict_ms(std::uint64_t algorithm_id, const double* x, double* ms);   // algorithm_id = routes::alg_id of the base route name
void clear();
}  // namespace logds::AGREE::coo::prior
