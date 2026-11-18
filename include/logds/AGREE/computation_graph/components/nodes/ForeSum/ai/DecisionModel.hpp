// experts.hpp - the expert stack as the dispatcher runs it: one expert per (algorithm, forward/backward), each a pair of random forests (the log of the delivered time, the probability of a correct run) over the
// pre-run case features + the delivery / configuration of the candidate. Trained by python/logds/AGREE/models/expert_stack/trees/cart/expert_stack.py (scikit-learn), exported to a text file, evaluated here without any library.
//
// File: "experts 1", "features <names>", then per expert "expert <algo|bwd> <rows>", the time model ("time <n>" + n trees | "consttime <v>" | "notime") and the ok model ("ok <n>" + n trees | "okconst <0|1>");
// a tree is "tree <nodes>" followed by one line per node "<feature> <threshold> <left> <right> <value>" (feature -1: a leaf, value = its prediction; children are indices inside the tree).
// A query goes left when (double)(float)x <= threshold, exactly scikit-learn's rule, so the predictions equal the Python ones (checked by `tune_routes experts-dump`).
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <memory>
namespace logds::AGREE::coo::routes::experts {

// Keys are numbers, never strings, wherever a decision reads them: an algorithm is its 52-bit id (FNV-1a of its name, = routes::alg_id), a direction one bit, a thread count the bits above the id.
//   expert key  = (id of the expert's algorithm family << 1) | bwd                       (53 bits)
//   student key = id of the route | (threads << 52)                                       (62 bits)
// The tables are flat vectors filled in bulk, sorted once at load and only read afterwards (binary search).
constexpr std::uint64_t id52(std::string_view name) noexcept { std::uint64_t h = 14695981039346656037ULL; for (unsigned char c : name) { h ^= c; h *= 1099511628211ULL; } return h & ((1ULL << 52) - 1); }
using Key = std::uint64_t;
// why a file could not be loaded: an enum, never a message (to_string gives the text for logs)
enum class LoadError : std::uint8_t { Ok = 0, CannotOpen, NotExperts, NotStudent, BadFeatures, BadExpert, BadExpertKey, BadTimeModel, BadOkModel, BadTree, TruncatedTree, BadStudent, BadLayer, LayerMismatch, OutputWidth, ReadError, NotGateway, BadGateway, BadGatewayClass };
const char* to_string(LoadError e);
constexpr Key expert_id(std::uint64_t family_id, int bwd) noexcept { return (family_id << 1) | static_cast<Key>(bwd & 1); }
constexpr Key student_id(std::uint64_t route_id, int threads) noexcept { return route_id | (static_cast<Key>(threads < 1 ? 1 : threads > 1023 ? 1023 : threads) << 52); }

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
// The student: a tiny MLP (case features -> one score per route) trained with a ListNet loss on the measured times (python/logds/AGREE/models/student/student_stack.py). One pass ranks every route; the forests only verify the top K.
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
// The decision model: ONE process-wide instance that OWNS the experts and the student (unique_ptr), set up once at initialisation - before any query; the JIT pipeline initialises the infrastructure ahead of the queries,
// so loading is never part of a decision - and only read afterwards, by every auto node whatever its query. A read is a plain pointer load. Precondition: no auto node / pipeline runs while a model is (re)installed;
// between experiments the held model is simply replaced (the old one is destroyed), nobody uses it any more.
class Gateway;
struct GbmModel;   // gbm.hpp
class DecisionModel {
public:
    static DecisionModel& instance() noexcept;
    LoadError init(const std::string& experts_path, const std::string& student_path = "");   // load the experts and (optionally) the student; nothing is installed on an error
    LoadError load_experts(const std::string& path);
    LoadError load_gbm(const std::string& path);                                            // boosted experts (gbm.hpp); nothing is installed on an error
    void clear_gbm() noexcept;
    const GbmModel* gbm() const noexcept { return gb_.get(); }                              // nullptr: none installed
    // the student and the gateway exist PER DIRECTION (0 forward, 1 backward): two independent small models, trained on their own cases (a backward einsum is a different query from any forward one and the
    // two sets are not paired). A direction without its own model has none: it never borrows the other direction's.
    LoadError load_student(const std::string& path, int bwd = 0);
    void clear_experts() noexcept { e_.reset(); }
    void clear_student(int bwd = -1) noexcept { if (bwd < 0) { s_[0].reset(); s_[1].reset(); } else s_[bwd > 0].reset(); }   // -1: both
    const Model* experts() const noexcept { return e_.get(); }                               // nullptr: none installed
    const Student* student(int bwd = 0) const noexcept { return s_[bwd > 0].get(); }
    LoadError load_gateway(const std::string& path, int bwd = 0);
    void clear_gateway(int bwd = -1) noexcept;
    const Gateway* gateway(int bwd = 0) const noexcept { return g_[bwd > 0].get(); }                       // nullptr: none installed (gateway.hpp)
~DecisionModel();
private:
    DecisionModel();
    std::unique_ptr<Model> e_; std::unique_ptr<Student> s_[2]; std::unique_ptr<Gateway> g_[2]; std::unique_ptr<GbmModel> gb_;
};
// the expert key of a route and a direction: "family.strategy|bwd" ("legacy.ndvec.dense" -> "ndvec|0", "plan.batched.join.coo" -> "batched.join|0", other routes by their full name)
std::string expert_key(const std::string& route, int bwd);
inline std::uint64_t expert_family_id(const std::string& route) { const std::string k = expert_key(route, 0); return id52(std::string_view(k).substr(0, k.size() - 2)); }   // once per route (at registration)

}  // namespace logds::AGREE::coo::routes::experts
