// experts.hpp - the expert stack as the dispatcher runs it: one expert per (algorithm, forward/backward), each a pair of random forests (the log of the delivered time, the probability of a correct run) over the
// pre-run case features + the delivery / configuration of the candidate. Trained by scripts/expert_stack.py (scikit-learn), exported to a text file, evaluated here without any library.
//
// File: "experts 1", "features <names>", then per expert "expert <algo|bwd> <rows>", the time model ("time <n>" + n trees | "consttime <v>" | "notime") and the ok model ("ok <n>" + n trees | "okconst <0|1>");
// a tree is "tree <nodes>" followed by one line per node "<feature> <threshold> <left> <right> <value>" (feature -1: a leaf, value = its prediction; children are indices inside the tree).
// A query goes left when (double)(float)x <= threshold, exactly scikit-learn's rule, so the predictions equal the Python ones (checked by `tune_routes experts-dump`).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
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
    std::unordered_map<std::string, Expert> expert;
    bool empty() const { return expert.empty(); }
    bool load(const std::string& path, std::string* why);
    const Expert* find(const std::string& key) const { const auto it = expert.find(key); return it == expert.end() ? nullptr : &it->second; }
};
// the expert key of a route and a direction: "family.strategy|bwd" ("legacy.ndvec.dense" -> "ndvec|0", "plan.batched.join.coo" -> "batched.join|0", other routes by their full name)
std::string expert_key(const std::string& route, int bwd);

}  // namespace logds::AGREE::coo::routes::experts
