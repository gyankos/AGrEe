// experts.hpp - the CART forest EXPERTS (one model of the decision; see DecisionModel.hpp for the object that owns them): the expert stack as the dispatcher runs it: one expert per (algorithm, forward/backward), each a pair of random forests (the log of the delivered time, the probability of a correct run) over the
// pre-run case features + the delivery / configuration of the candidate. Trained by python/logds/AGREE/train_models/expert_stack/trees/cart/fit_expert_stack.py (model: models/expert_stack/trees/cart/cart_experts.py) (scikit-learn), exported to a text file, evaluated here without any library.
//
// File: "experts 1", "features <names>", then per expert "expert <algo|bwd> <rows>", the time model ("time <n>" + n trees | "consttime <v>" | "notime") and the ok model ("ok <n>" + n trees | "okconst <0|1>");
// a tree is "tree <nodes>" followed by one line per node "<feature> <threshold> <left> <right> <value>" (feature -1: a leaf, value = its prediction; children are indices inside the tree).
// A query goes left when (double)(float)x <= threshold, exactly scikit-learn's rule, so the predictions equal the Python ones (checked by `tune_routes experts-dump`).
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/model_common.hpp"
namespace logds::AGREE::coo::routes::experts {
struct Forest {
    std::vector<std::int32_t> root;                   // index of the first node of each tree
    std::vector<std::int16_t> feat;                   // -1 = leaf
    std::vector<double> thr, val;
    std::vector<std::int32_t> left, right;            // global node indices
    bool empty() const { return root.empty(); }
    void predict(const float* x, double& mean, double& sd) const;   // over the trees: mean of the leaf values and its (population) standard deviation
};
struct Expert {
    std::size_t rows = 0;
    Forest time, ok;
    bool has_const_time = false, has_okconst = false; double const_time = 0, okconst = 1;
};
struct Model {
    std::vector<std::string> features;
    std::vector<int> special;                         // per feature: -1 a case feature, else 0 thr 1 pin 2 legacy 3 dense_out 4 native_row 5 rep (the per-candidate inputs)
    std::vector<int> order;                           // feature indices sorted by name: a merge join with the (sorted) case features replaces one map lookup per feature
    std::vector<std::pair<Key, Expert>> list;         // sorted by key
    bool empty() const { return list.empty(); }
    LoadError load(const std::string& path);
    const Expert* find(Key k) const { const auto it = std::lower_bound(list.begin(), list.end(), k, [](const auto& a, Key v) { return a.first < v; }); return it != list.end() && it->first == k ? &it->second : nullptr; }
    const Expert* find(const std::string& name_bwd) const;   // "family|bwd" (tests, dumps)
};
// the expert key of a route and a direction: "family.strategy|bwd" ("legacy.ndvec.dense" -> "ndvec|0", "plan.batched.join.coo" -> "batched.join|0", other routes by their full name)
std::string expert_key(const std::string& route, int bwd);
inline std::uint64_t expert_family_id(const std::string& route) { const std::string k = expert_key(route, 0); return id52(std::string_view(k).substr(0, k.size() - 2)); }   // once per route (at registration)

}  // namespace logds::AGREE::coo::routes::experts
