// routes.hpp - the route registry: every way of evaluating an equation (a kernel + the format it delivers) is a `Route` with
//   probe  : cheap applicability test + the FEATURES the model needs (headers and cached ingest statistics only, never a speculative run),
//   model  : predicted milliseconds = sum of coefficient x product-of-features terms (data, not code: fitted, saved, loaded, swapped at run time),
//   run    : the kernel, delivering its native Output (dense buffer, COO or RowSparse).
// `choose` ranks the applicable routes by predicted time (+ the modelled cost of converting the native format into the requested one) and `run_routed` runs the winner. The built-in
// routes (routes_builtin.cpp) are registered like user routes: a new kernel is one `register_route` call, a new decision rule is a new Model - nothing else in the dispatcher changes.
// Retuning needs no Python: tune.hpp measures routes on cases, fits the models (term selection + non-negative least squares + leave-one-group-out validation) and saves them.
#pragma once
#include <cmath>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/DecisionModel.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gateway.hpp"
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/float_buf.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/route_tree.hpp"
namespace logds::AGREE::coo::routes {

// ---- features ---------------------------------------------------------------------------------------------------------------------------------
constexpr int kMaxFeat = 64;
struct Feat { double v[kMaxFeat] = {}; };
double llc_cells_cached();   // param("llc_cells") without the mutex+string lookup: re-read only when a parameter changed
int feature_id(std::string_view name);                    // interned, thread-safe; ids are stable within a process
int feature_id_if(std::string_view name);              // the id of a feature that some model or probe has already registered, -1 otherwise (never creates one: table-only columns such as the X.real stay outside the Feat vector)
const std::string& feature_name(int id);
int feature_count();
inline double& at(Feat& f, std::string_view name) { return f.v[feature_id(name)]; }

// header features every route may use, from the equation and the operand extents only (no data pass): dflops = product of the extents of every label (the work of the whole contraction as one dense
// product), anumel = sum of the operands' dense element counts (what densifying them costs). Set by `choose` and by the tuner for every candidate.
void header_features(const Equation& E, const std::vector<Arg>& args, Feat& f);
// derived features every route may use (computed from the probe's features): out_far = max(0, out_cells - llc_cells) - cells of a dense result beyond the last-level cache, where first touch is DRAM-bound
void finalize(Feat& f);
void derive(std::map<std::string, double>& f);

// ---- models -----------------------------------------------------------------------------------------------------------------------------------
// A term is a product of features written "nnz*N" ("1" = the constant). t_ms = sum coef[i] * prod(term i). Natural units: counts, no scaling (the fitter scales internally).
struct Model {
    std::vector<std::string> terms;
    std::vector<double> coef;
    std::vector<std::vector<int>> ids;                    // compiled terms (feature ids; empty = constant)
    void compile();                                       // after terms / coef are set
    double eval(const Feat& f) const;                     // ms
    std::string describe() const;                         // "0.47e-6*live*N + ..." (the short description of the chosen predictor)
    double cv_error = -1;                                 // leave-one-group-out mean |relative error| when fitted by tune::fit (-1 = hand-set / unknown)
};
Model make_model(std::vector<std::pair<std::string, double>> term_coef);

// ---- results ----------------------------------------------------------------------------------------------------------------------------------
enum class Format { Any, Dense, Coo, RowSparse };
const char* format_name(Format f);                        // "any", "dense", "coo", "rowsparse"
bool parse_format(std::string_view name, Format& f);      // inverse of format_name (case-insensitive); false when unknown
struct Output {
    Format format = Format::Dense;                        // the NATIVE format of the route that produced it
    Dims dims;                                            // output extents
    FloatBuf dense;                                       // Dense: prod(dims) floats
    Coo coo;                                              // Coo
    RowSparse rs;                                         // RowSparse
    void convert(Format to);                              // in place, to Dense / Coo (RowSparse is never a conversion target)
};
// modelled conversion cost (ms) of `cells` output cells, `stored` stored entries, from native `from` to `to` (named parameters: set_param / param)
double conversion_ms(Format from, Format to, double cells, double stored, double rows = 0);   // rows: stored ROWS of a RowSparse source (page-touch model of the dense target)

struct Request {
    Format want = Format::Any;                            // the format the consumer needs (Any: the cheapest native one)
    std::string force;                                    // run exactly this route (tuning, tests); empty = decide
    int explore_after = 8;                                // warm calls of the best route before the runner-up is measured (0 = never)
    bool allow_specialised = true;                        // false: never leave the legacy planner
    int threads = 0;                                      // 0: let `choose` weigh every thread count a parallel route supports (1..max_threads()); n >= 1: exactly n (serial routes always 1)
    // The result is needed ONLY at the stored cells of this pattern (the gradient of a sparse parameter with a fixed mask). Routes that exploit it (exploits_pattern) compute just those cells; every other
    // route computes its full result and the registry zeroes the rest, so all routes deliver the same thing and compete on time. nullptr = the full result.
    const Coo* out_pattern = nullptr;
    int phase = -1;                                       // 0 forward, 1 backward (the gradient einsum of an op); -1: the enclosing PhaseScope (default forward). A feature ("bwd") and part of the feedback key.
};
// The enclosing phase of requests that do not name one: EinsteinSumOp::backward opens a PhaseScope(1) around its gradient einsums.
int current_default_phase();   // the enclosing PhaseScope (0 forward, 1 backward): a feature of the pre-conversion gate
struct PhaseScope { explicit PhaseScope(int phase); ~PhaseScope(); PhaseScope(const PhaseScope&) = delete; PhaseScope& operator=(const PhaseScope&) = delete; int prev; };
// What the request being processed on this thread carries (valid inside choose / probe / run / run_routed / tune::measure): the output pattern (or nullptr) and the phase.
const Coo* request_pattern();
int request_phase();
// How the operands reach the route (structural features of the case, recorded with every measurement and available to the models / gate / prior): pinned = the operands are already in the form the route reads
// (a pinned COO parameter, a cached view; the default), unpinned = the caller converts per call (its cost is charged separately, Row feature "bind_ms"); stream = the result is consumed through a cursor.
struct BindScope { BindScope(bool pinned, bool stream); ~BindScope(); BindScope(const BindScope&) = delete; BindScope& operator=(const BindScope&) = delete; bool prev_pinned, prev_stream; };
bool request_pinned();
bool request_stream();
struct RequestScope { RequestScope(const Coo* pattern, int phase); ~RequestScope(); RequestScope(const RequestScope&) = delete; RequestScope& operator=(const RequestScope&) = delete; const Coo* prev_pat; int prev_phase; };
void apply_pattern_mask(Output& o);                // dense image zeroed outside request_pattern() (no-op without a pattern)

// documentation carried by every built-in route (see algorithm.hpp): what it does, what it takes, where it comes from, its complexity. `tune_routes docs` prints it.
struct RouteMeta {
    std::string summary, inputs, backward_of, time, space;
    std::string witness_eq, witness_ops; bool witness_bwd = false, witness_pattern = false, witness_mirror = false;   // the smallest query the route must run correctly on (algorithm.hpp: Witness)
    struct Src { std::string kind, cite, note; bool verified = false; };
    std::vector<Src> sources;
};
// the id of an algorithm: FNV-1a (64 bit) of its name, cut to 52 bits so it survives a double (the feature maps and the CSV); computed at compile time from the name, so it is a constant of the algorithm type.
// Uniqueness: checked at registration (and by the route-registry test) over the registered algorithms and again, with the name compared, whenever a route is registered or looked up by id.
constexpr std::uint64_t alg_id(std::string_view name) noexcept { std::uint64_t h = 14695981039346656037ULL; for (unsigned char c : name) { h ^= c; h *= 1099511628211ULL; } return h & ((1ULL << 52) - 1); }
// A route in a decision is a NUMBER: bits 0-51 its algorithm id (alg_id of the base name), bits 52-61 the thread count, bit 62 "run through a permuted view" (the canonical form of a transposed product). 0 = none.
// Names exist only at the edges: parse_route() turns a configured / tabulated name ("name", "name@T", "name@T@perm") into a key once, route_name() turns a key back into text for a dump, a CSV or a log.
using RouteKey = std::uint64_t;
constexpr RouteKey make_route_key(std::uint64_t id, int threads = 1, bool perm = false) noexcept { return (id & ((1ULL << 52) - 1)) | (static_cast<RouteKey>(threads < 1 ? 1 : threads > 1023 ? 1023 : threads) << 52) | (perm ? 1ULL << 62 : 0ULL); }
constexpr std::uint64_t key_id(RouteKey k) noexcept { return k & ((1ULL << 52) - 1); }
constexpr int key_threads(RouteKey k) noexcept { const int t = static_cast<int>((k >> 52) & 1023); return t < 1 ? 1 : t; }
constexpr bool key_perm(RouteKey k) noexcept { return (k >> 62) & 1; }
constexpr RouteKey key_base(RouteKey k) noexcept { return make_route_key(key_id(k), 1, false); }
RouteKey parse_route(std::string_view text);                         // 0 for ""
std::string route_name(RouteKey k, bool always_threads = false);      // "name", "name@T" (T > 1, or always), + "@perm"; "?<id>" for an id no route has
bool route_is_legacy(RouteKey k);                                     // the id of a registered route whose name starts with "legacy."
// ---- per-node decision cache ----------------------------------------------------------------------------------------------------------------
// An op node of the graph (EinsteinSumOp) owns one slot per einsum it runs (the forward one, the gradient of every input) and opens a DecisionScope around the call. The engine reuses the verdict of the last full decision
// for `node_memo` calls while the structure of the query (equation, shapes, mask) is the same - the parameters of a node keep their distribution from step to step - and then decides afresh (so a drifting density, a
// changed route model or new feedback is picked up). Everything here is a NUMBER (route keys, enums): the text of a route appears only when the graph is dumped (to_dot).
enum class Verdict : std::uint8_t { None = 0, Dense, Legacy, Planner, Routed };   // Dense: the dense library path; Legacy: the library engine with the candidate mask; Planner: the default planner; Routed: `route` of the registry
const char* verdict_name(Verdict v);
struct DecisionSlot {
    std::uint64_t key = 0;        // engine memo key of the decided query (equation, shapes, mask)
    Verdict verdict = Verdict::None;
    std::uint32_t cand_mask = 0;  // the operands that were sparse candidates
    RouteKey route = 0;           // Routed: the route that ran (bit 62: on the canonical form of the query)
    std::uint32_t age = 0;        // replays since the last full decision
    std::uint32_t decisions = 0, replays = 0;   // counters (the graph dump)
    bool replay = false;          // engine -> run_routed: run `route` without deciding
    Verdict out = Verdict::None;  // run_routed -> engine: what the call just decided / ran
    RouteKey out_route = 0;
};
DecisionSlot* current_decision_slot();
struct DecisionScope { explicit DecisionScope(DecisionSlot* s); ~DecisionScope(); DecisionScope(const DecisionScope&) = delete; DecisionScope& operator=(const DecisionScope&) = delete; DecisionSlot* prev; };
struct Route {
    RouteMeta meta;
    std::uint64_t id = 0;                                 // alg_id(name), set at registration (the table column alg.id; what a trained gate returns)
    bool legacy = false;                                  // the name starts with "legacy." (set at registration)
    std::uint32_t index = 0;                              // position in registration order (= the bit of the applicability mask), set at registration
    std::uint64_t probe_id = 0;                           // id52(probe_key): routes with the same non-zero id share ONE probe call per decision (0 = none), set at registration
    bool tspmm = false;                                   // the name starts with "tspmm." (set at registration)
    bool planner = false;                                 // the name starts with "plan.": one planner strategy, forced (set at registration)
    std::uint64_t xfam = 0;                               // id of the route's expert family (experts::expert_family_id(name)), set at registration
    std::string name;                                     // unique, e.g. "batched.mkl.rowsparse"
    std::string family;                                   // the shape class the route belongs to (groups of the cross-validation, reports)
    Format native = Format::Dense;
    std::function<bool(const Equation&, const std::vector<Arg>&, Feat&)> probe;
    std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run;   // false = could not run after all (the caller falls back)
    std::string probe_key;                                // routes with the same non-empty key share ONE probe call per `choose` (their probe is the same function): the probe is the expensive part of a decision
    Model model;                                          // current predictor of the NATIVE output
    struct Range { int id; double lo, hi; };               // training range of a feature the model uses (set by the fitter, persisted); outside it the prediction is an extrapolation
    std::vector<Range> range;
    std::map<Format, Model> into;                         // measured DELIVERY models: total ms (run + conversion + whatever the pair costs) when `want` is the key; used instead of model + conversion_ms when present
    std::vector<std::string> library;                     // candidate terms for tune::fit
    bool exploits_pattern = false;                        // computes only the cells of Request::out_pattern (otherwise the registry masks its full result)
    bool dense_args = false;                              // reads every operand through its dense buffer (a sparse one through its twin): needs no COO view, so a replayed node decision does not convert the operands (trait `dense_args`, set at registration)
    std::string phase = "any";                            // annotation: "fwd", "bwd" or "any" - the case the kernel was written for (documentation, reports, the learner's tags); not a restriction
    bool automatic = true;                                // eligible when the request does not name a route
    bool parallel = false;                                // the kernel honours current_threads(): `choose` offers it at 1 and at max_threads() threads (candidate "name@T")
    std::uint32_t eq_mask = 0;                            // the exact canonical equations the route is written for: bit EqId (equation_ids.hpp). Only meaningful when !any_eq
    bool any_eq = true;                                   // no declaration = a wildcard: a candidate for every equation (what every route was before the kernel index)
};
// The kernel index: the routes that can apply to a DECLARED canonical equation (an exact declaration or a wildcard), as positions in registration order. nullptr = the equation is not declared (EqId::Other / not compiled): every route is a
// candidate. A prefilter, never an authority: a candidate is still probed; a route outside the bucket must not apply (tests/test_route_index.cpp checks it on every declared equation).
const std::vector<std::uint32_t>* eq_candidates(const Equation& E);
bool route_admits_equation(const Route& r, std::uint32_t cid);
// the complete (slow) path behind the index: false = eq_candidates answers nullptr for every equation, so the gate probes every route (tests compare both; default true)
void set_equation_index(bool on);
bool equation_index_enabled();
// threads: usable cores of THIS process (param threads.max when > 0, else the scheduler affinity mask, so `taskset -c 0` means 1). The kernels of a parallel route read current_threads() (set by run_routed).
int max_threads();
int current_threads();
bool run_at_threads(const Route& r, const Equation& E, const std::vector<Arg>& args, Output& out, int threads);   // r.run with current_threads() == threads (tuning, tests)
// the routes that apply to the query (the compiled bitmask, built once per structural signature: equation, operand roles, backward, output pattern); gate_mismatches() counts the disagreements found with routes.gate_verify = 1
std::vector<std::string> applicable_routes(const Equation& E, const std::vector<Arg>& args, const Request& req);
std::uint64_t gate_mismatches();
void register_route(Route r);                             // replaces a route of the same name
Route* find_route(std::string_view name);
const std::vector<Route*>& route_order();                // every registered route in registration order: an immutable snapshot (lock-free read, valid for the life of the process)
Route* find_route_by_id(std::uint64_t id);               // the route whose alg_id is `id` (nullptr when none); ids are unique, registration refuses a clash between two different names
std::vector<std::string> route_names();
void set_model(std::string_view route, Model m);
void set_range(std::string_view route, std::string_view feature, double lo, double hi);
bool in_range(const Route& r, const Feat& f);             // every ranged feature within [lo / range.slack, hi * range.slack]; true when the route has no range (unknown = trusted)
void set_into_model(std::string_view route, Format want, Model m);   // delivery model of the (route, want) pair
double delivery_ms(const Route& r, Format want, const Feat& f, double* conversion = nullptr);   // what `choose` charges: the into model when there is one, else model + conversion_ms

// ---- named scalar parameters (conversion costs, thresholds): tunable and persisted like models ---------------------------------------------------
double param(std::string_view name);                      // registered default when unset
void set_param(std::string_view name, double v);
std::map<std::string, double> all_params();

// Header-only size of the query (no pass over any data): sum over the operands of nnz (sparse) or numel (dense). The registry is consulted only when this reaches param("routes.min_work"):
// below it the probes, statistics and ranking cost more than any kernel can save (the planner's own header-decided path handles those). Fitted by tune_routes gate from the measured overhead.
double header_work(const std::vector<Arg>& args);
// The work estimate the gate compares with routes.min_work: header_work, but for an equation that sums no label (outer products: the output has a cell for every combination) the product of the operand
// sizes, which is what the output costs although the inputs are tiny. Still header-only.
double gate_work(const Equation& E, const std::vector<Arg>& args);
// ---- feedback from real runs ------------------------------------------------------------------------------------------------------------------
// Every run is timed per (query, route); once a route has two warm measurements for a query (equation, shapes, operand patterns, requested format) the measured time REPLACES the model's prediction
// for that query (the model is only the cold-start prior). After `explore_after` warm calls of the best route the runner-up is tried twice, and the faster measured route wins from then on.
std::uint64_t query_key(const Equation& E, const std::vector<Arg>& args, Format want);
void record(std::uint64_t qkey, RouteKey route, double ms);   // for runs the registry did not execute itself (the planner run by the caller)
void clear_feedback();
void set_force_route(const std::string& name);   // every routed query runs exactly this route (empty = decide); a query it cannot run falls back to the legacy engine
void set_cold(bool on);   // cold start: no feedback is read or recorded and no route is explored; only the compiled-in models decide
bool cold();
std::size_t feedback_size();
// ---- plan memory: unseen equations are assimilated to the measured cases they resemble -------------------------------------------------------------
// plan_signature: the equation with indices renamed by first appearance + the sparse/dense role of every operand ("ab,bc->ac|SD"), so two strings with the same plan have the same signature.
// A MemEntry is one measured training case: its signature, three size coordinates (log10 header work, log10 output cells, log10 density of the sparse operands) and the native time of every route.
std::string plan_signature(const Equation& E, const std::vector<Arg>& args);
struct MemEntry { std::string name, sig; double lw = 0, lc = 0, ld = 0; std::map<RouteKey, double> ms; };   // ms: measured ms per BASE route key (key_base)
MemEntry make_mem_entry(const std::string& name, const Equation& E, const std::vector<Arg>& args, double out_cells, std::map<RouteKey, double> ms);
void add_memory(MemEntry e);                              // replaces the entry of the same name
void clear_memory();
std::vector<MemEntry> memory_snapshot();
std::size_t memory_size();
void remove_memory_like(const std::string& sig, const std::string& name);   // leave-one-out: drops the entry `name` and every entry with signature `sig`
// distance between two plans: 0 for the same signature, else grows with the structural difference (operand count, sparse operands, batch / contracted / free / output index counts)
double signature_distance(const std::string& a, const std::string& b);
// how a candidate's predicted time came about
enum class Basis : std::uint8_t { Model, Measured, Neighbour, Envelope, Extrapolated, Prior, Tree, Expert, Student };
const char* to_string(Basis b);
struct Candidate { const Route* rp = nullptr; RouteKey route = 0; Format native; double predicted_ms = 0, conversion_ms = 0; int threads = 1; bool measured = false, reliable = true; Basis basis = Basis::Model; double ratio_min = 0, ratio_mean = 0, ratio_max = 0, neighbour_dist = -1; Feat feat; double expert_mean = NAN, expert_sd = NAN, expert_pok = NAN; };   // reliable = false: the features lie outside the route's training range (a measured time is always reliable); such candidates rank behind the planner and are explored early
// basis: "model" (in training range) | "measured" (feedback) | "neighbour" (the model was out of range; the time of the nearest similar measured plans, scaled by work) | "envelope" (no near plan: the family's
// min / mean / max time ratio to the planner decides: a route that never lost is trusted at the mean ratio, one that sometimes lost stays unreliable and is explored early) | "extrapolated" (nothing to lean on)
// every automatic route whose probe accepts, ranked by predicted + conversion (ascending). `legacy_ms` > 0 adds the legacy planner as a candidate named "legacy".
std::vector<Candidate> choose(const Equation& E, const std::vector<Arg>& args, const Request& req);
// ---- the route tree (meta/route_tree.hpp): a regret CART over every pre-run column of the table (case_features.hpp), the routes as classes. Trained by `tune_routes tree`, loaded with LOGDS_ROUTE_TREE=<file>
// or load_route_tree(). While loaded and param("routes.tree") != 0, `choose` ranks the candidates the tree knows by the mean cost of their class in the leaf the query falls in (basis "tree"), the others
// behind them by their cost model; a measured time (feedback) still comes first.
void set_route_tree(std::shared_ptr<const meta::RouteTree> t);   // nullptr removes it
std::shared_ptr<const meta::RouteTree> route_tree();
bool load_route_tree(const std::string& path, std::string* why = nullptr);
// the row the tree reads for this query: one value per tree feature, in the tree's order (NaN for a feature the query does not define); the extra feature "want" is the requested delivery format
std::vector<double> tree_row(const meta::RouteTree& t, const Equation& E, const std::vector<Arg>& args, Format want);
// ---- the expert stack (experts.hpp): one expert per (algorithm, forward/backward); while loaded and param("routes.experts") != 0, `choose` ranks the candidates whose expert exists by the predicted time of the delivered result
// at experts.lambda standard deviations of the trees above the mean (basis "expert"), a candidate whose probability of a correct run is below experts.min_ok behind them; it replaces the route tree's scoring.
const experts::Model* expert_model();                 // the singleton's experts (experts::DecisionModel), nullptr when none; owned by the singleton
const experts::Student* student_model(int bwd = 0);               // the tiny ranking student in front of the experts, nullptr when none
experts::LoadError load_experts(const std::string& path);     // installs into the singleton: call once at initialisation, never inside a query
experts::LoadError load_gbm(const std::string& path);         // boosted experts (LOGDS_GBM): the verifier of the router, see experts.router / experts.gbm
experts::LoadError load_student(const std::string& path, int bwd = 0);   // per direction: 0 forward, 1 backward (LOGDS_STUDENT / LOGDS_STUDENT_BWD)
experts::LoadError load_gateway(const std::string& path, int bwd = 0);   // the piecewise-linear gateway for small queries (gateway.hpp); LOGDS_GATEWAY at registry start
void clear_gateway(int bwd = -1);
experts::LoadError init_decision_model(const std::string& experts_path, const std::string& student_path = "");   // both at once (the student optional)
void clear_experts();
void clear_student(int bwd = -1);
struct GatewayPick { RouteKey route; float score; };   // score = predicted log(ms) of the piecewise-linear gateway
// the applicable automatic routes of the query's gateway class, best first (tests, dumps, the verification against the Python fit); `modelled` = false when no gateway or no model for the class
std::vector<GatewayPick> gateway_scores(const Equation& E, const std::vector<Arg>& args, bool* modelled = nullptr);
void set_record_file(const char* path);   // LOGDS_RECORD: write every distinct query (direction, class, equation, pattern, operands) to the file; nullptr / empty: off
experts::QClass query_class_of(const Equation& E);   // the same as an enum (gateway.hpp): what code and tests branch on
const char* query_class_name(const Equation& E);   // the structure class the decision sees (outer2 batched chain3 star triangle other): the class a gateway table is keyed by
RouteKey gateway_decide(const Equation& E, const std::vector<Arg>& args);   // the gateway's pick for the query (no run); 0 = none
struct RouteInfo { RouteKey route = 0; double predicted_ms = 0, ran_ms = 0; bool specialised = false; bool explored = false, measured = false; std::uint64_t qkey = 0; std::vector<Candidate> ranked; };   // on a false return: route = the top-ranked route (a legacy.* one when the caller should run the planner and `record` its time under qkey)
// Runs the best candidate and delivers `req.want`. Returns false when the legacy planner should run instead (no specialised route applies / it ranked first / allow_specialised = false).
bool run_routed(const Equation& E, const std::vector<Arg>& args, const Request& req, Output& out, RouteInfo* info = nullptr);
// Output extents of an equation from the operand shapes (false: a label without extent).
bool output_dims(const Equation& E, const std::vector<Arg>& args, Dims& od);
// Destination reuse: an Output that the caller keeps between calls offers its previous `dense` buffer back. A route that overwrites every cell uses it in place when nobody else holds it (FloatBuf::shared() false), so
// its pages are already faulted in (400 MB: 73 -> 38 ms). Backward requests (phase 1) and output patterns drop the seed: the gradient buffers are never reused.

// ---- persistence (text, atomic, version-stamped, forward compatible; failures leave the defaults) ---------------------------------------------------
bool save_models(const std::string& path, std::string* why = nullptr);   // models of every route + named parameters
bool load_models(const std::string& path, std::string* why = nullptr);
bool load_models_text(const std::string& text, std::string* why = nullptr);   // the same format from memory (the compiled-in defaults); registration must be done
bool load_models_registered(const std::string& path, std::string* why = nullptr);   // load_models without the built-in registration (used while registering)
void ensure_builtin_routes();                             // idempotent; also reads LOGDS_MODELS=<path> once
}  // namespace logds::AGREE::coo::routes
