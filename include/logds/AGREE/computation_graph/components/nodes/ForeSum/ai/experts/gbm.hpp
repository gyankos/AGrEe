#pragma once
// Boosted experts (LightGBM) for the decision: the C++ side of python/logds/AGREE/models/expert_stack/trees/gbm/export_gbm.py.
// One file ("gbm_experts 1", JSON) holds, for ONE model over every candidate row: the feature names (the inputs, in the order of the training matrix, the ROUTE code last), the route table
// (name -> categorical code), one booster per quantile level (smooth right-censored pinball objective, raw score + init, sorted along the quantile axis so they never cross) and the ok classifier.
// Every booster is LightGBM's own dump_model() tree structure; it is converted ONCE at load to flat vectors (no strings, no pointers, no allocation in predict). A route is a NUMBER: the file's route names
// are converted with alg_id() at load and the table is a sorted vector of (id, code).
// Semantics follow LightGBM's Tree::Decision exactly (numerical: missing types None/Zero/NaN with the default direction; categorical: category set, NaN/negative -> right), evaluated in double.
#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/DecisionModel.hpp"
namespace logds::AGREE::coo::routes::experts {

struct GbmBooster {
    std::vector<std::int32_t> root;                    // per tree: index of its first node; a tree that is a single leaf has feat = -1 there
    std::vector<std::int16_t> feat;                    // -1 = leaf
    std::vector<std::uint8_t> flag;                    // bit0 categorical, bit1 default_left, bits 2-3 missing type (0 None, 1 Zero, 2 NaN)
    std::vector<double> thr, val;                      // threshold (numerical) / leaf value
    std::vector<std::int32_t> left, right;             // global node indices
    std::vector<std::int32_t> cat_off;                 // per node: offset into cat_val (categorical nodes), cat_off[node + 1]-style ranges are kept in cat_end
    std::vector<std::int32_t> cat_end;
    std::vector<std::int32_t> cat_val;                 // sorted category values of the left branch
    bool empty() const { return root.empty(); }
    double raw(const double* x) const;                 // sum of the leaf values over the trees
};
struct GbmModel {
    std::vector<std::string> features;                 // the training matrix columns, WITHOUT the route column (which is last in the matrix)
    std::vector<int> special;                          // like Model::special: -1 a case feature, 0 thr 1 pin 2 legacy 3 dense_out 4 native_row 5 rep
    std::vector<int> order;                            // feature indices sorted by name (merge join with the sorted case features)
    std::vector<std::pair<Key, int>> routes;           // alg id of the route -> categorical code, sorted by id
    std::vector<double> taus, init;                    // quantile levels and their starting scores
    std::vector<GbmBooster> q;                         // one per tau
    int i25 = 0, i50 = 0, i75 = 0;                     // positions (in the sorted quantile output) of the levels nearest to .25 / .5 / .75, set at load
    GbmBooster ok; bool has_ok = false; double ok_const = 1.0;
    bool empty() const { return q.empty(); }
    LoadError load(const std::string& path);
    int code(Key route_id) const { const auto it = std::lower_bound(routes.begin(), routes.end(), route_id, [](const auto& a, Key v) { return a.first < v; }); return it != routes.end() && it->first == route_id ? it->second : -1; }
    // x: the matrix row (features..., route code) = features.size() + 1 values. Writes the (sorted) quantile predictions into qout[taus.size()] and returns P(ok).
    double predict(const double* x, double* qout) const;
};
// The veto (cascade_real.veto): candidates are in the student's order (0 = its top-1); keep the top-1 unless an alternative with pok >= min_ok has hi < lo_top1 - m, then take the qualifying one with the lowest mid.
// Returns the chosen index, or -1 when the top-1 fails its ok check (the caller falls back to the complete search). lo/mid/hi are the Q25 / Q50 / Q75 of ln(ms).
inline int gbm_veto(int n, const double* lo, const double* mid, const double* hi, const double* pok, double min_ok, double m) {
    if (n <= 0 || pok[0] < min_ok) return -1;
    int best = 0; double bm = 0;
    for (int i = 1; i < n; ++i) if (pok[i] >= min_ok && hi[i] < lo[0] - m && (best == 0 || mid[i] < bm)) { best = i; bm = mid[i]; }
    return best;
}
// Replays a parity file written by export_gbm.write_parity: the largest absolute difference between the C++ and the Python quantiles / P(ok). Returns false when the file cannot be read.
struct GbmParity { std::size_t rows = 0; double max_q = 0, max_ok = 0; };
bool gbm_parity(const GbmModel& m, const std::string& csv, GbmParity& out);
}  // namespace logds::AGREE::coo::routes::experts
