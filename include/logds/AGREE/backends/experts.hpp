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
#include <memory>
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
// The student: a tiny MLP (case features -> one score per route) trained with a ListNet loss on the measured times (scripts/student_stack.py). One pass ranks every route; the forests only verify the top K.
// File: "student 1", "features <names>", "mu ..", "sd ..", "tau t", "routes n" + n names ("route@threads"), then 3 x ("layer in out" + out rows of in weights + one line of out biases). Inputs: (sign(x)*log1p|x| - mu) / sd, SiLU between layers.
struct Student {
    std::vector<std::string> features; std::vector<double> mu, sd; double tau = 0.3;
    std::vector<std::string> routes; std::unordered_map<std::string, int> index;
    struct Layer { int in = 0, out = 0; std::vector<float> w, b; };
    std::vector<Layer> layer;
    bool empty() const { return layer.empty(); }
    bool load(const std::string& path, std::string* why);
    int find(const std::string& cand) const { const auto it = index.find(cand); return it == index.end() ? -1 : it->second; }
    void scores(const double* raw, std::vector<float>& out) const;   // raw = the feature values in the order of `features`
};
// the expert key of a route and a direction: "family.strategy|bwd" ("legacy.ndvec.dense" -> "ndvec|0", "plan.batched.join.coo" -> "batched.join|0", other routes by their full name)
std::string expert_key(const std::string& route, int bwd);

}  // namespace logds::AGREE::coo::routes::experts
