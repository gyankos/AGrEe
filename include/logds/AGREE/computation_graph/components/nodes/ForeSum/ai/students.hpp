// students.hpp - the STUDENT (one model of the decision): a tiny MLP over the case features that ranks every route in one pass; the experts verify its shortlist.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/model_common.hpp"
namespace logds::AGREE::coo::routes::experts {
// The student: a tiny MLP (case features -> one score per route) trained with a ListNet loss on the measured times (python/logds/AGREE/train_models/student/fit_student_stack.py (model: models/student/student_net.py)). One pass ranks every route; the forests only verify the top K.
// File: "student 1", "features <names>", "mu ..", "sd ..", "tau t", "routes n" + n names ("route@threads"), then 3 x ("layer in out" + out rows of in weights + one line of out biases). Inputs: (sign(x)*log1p|x| - mu) / sd, SiLU between layers.
struct Student {
    std::vector<std::string> features; std::vector<double> mu, sd; double tau = 0.3; std::vector<int> order;   // order: feature indices sorted by name (merge join with the case features)
    std::vector<std::string> routes; std::vector<std::pair<Key, int>> index;   // student_id(route, threads) -> output column, sorted
    struct Layer { int in = 0, out = 0; std::vector<float> w, b; };
    std::vector<Layer> layer;
    bool empty() const { return layer.empty(); }
    LoadError load(const std::string& path);
    int find(Key k) const { const auto it = std::lower_bound(index.begin(), index.end(), k, [](const auto& a, Key v) { return a.first < v; }); return it != index.end() && it->first == k ? it->second : -1; }
    int find(const std::string& cand) const;          // "route@threads" (tests, dumps)
    void scores(const double* raw, std::vector<float>& out) const;   // raw = the feature values in the order of `features`
    // Multi-head student (distilled from the boosted experts, python/logds/AGREE/models/student/student_distill.py): the layers above are trunk + utility head; "head valid" / "head surr" are two more linear layers on the SAME trunk
    // activation (P(valid) = sigmoid, surrogate = ln ms of the candidate), "router delta d pmin p ood o" are the escalation constants (margin, validity floor, OOD bound = max |z| of the standardised inputs).
    Layer hv, hs; bool has_heads = false; double delta = 1e300, p_min = 0.5, ood_tau = 1e300;
    void forward(const double* raw, std::vector<float>& u, std::vector<float>* valid, std::vector<float>* surr) const;   // valid / surr: nullptr = skip; need has_heads
    double ood(const double* raw) const;                                                                                  // max_i |z_i|: how far the query is from the training inputs (tens of ns)
};
}  // namespace logds::AGREE::coo::routes::experts
