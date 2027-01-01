// tune.hpp - retuning the routes in C++ only: measure routes on cases (features come from the same probes the dispatcher uses, so the model is fitted on exactly what it will see at decision
// time), fit the predictor of each route (term selection from the route's library by forward selection, non-negative least squares on RELATIVE error, leave-one-group-out cross-validation),
// install and save it, and compare against any other table - e.g. a CSV written by a Python experiment. No Python is needed anywhere in the loop; CSV is only an exchange format.
#pragma once
#include <functional>
#include <memory>
#include <deque>
#include <map>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
namespace logds::AGREE::coo::tune {

// want: the format the time DELIVERS ("any" = the route'"'"'s native output, no conversion; "dense" / "coo" = run + conversion into it, measured end to end like run_routed does)
struct Row { std::string case_name, group, route, want = "any"; std::string status = "ok"; /* ok | skipped_mem (the memory gate refused: the estimate of the dense bytes does not fit) | oom (std::bad_alloc) | error (an exception) | killed (the process died: signal, OOM killer) | timeout */ double ms = 0, err = -1, est_ms = -1; /* est_ms: the installed cost model's estimate of ms (model + conversion for a delivery row); -1 = none */ std::map<std::string, double> feat; std::map<std::string, int> avail; /* per feature, how the value can be obtained: 3 = free at load time (shapes / nnz metadata), 2 = needs a counting pass over the operands, 1 = known only after the run (counted on the actual output), 4 = ESTIMATED from the measured time (cycles = ms x clock rate; derived from the label: never a model input), 5 = defined by the algorithm only (no case-level value: 0 where the route does not define it), 6 = a PREDICTED TIME of a cost model (touch, ndv_est, ndv_dense): usable by a route's own fit, never a structural input of the gate / prior. Columns `case.<f>` hold the canonical, route-independent definition of f; the plain column holds what the route's own probe computed */ };
/* availability class (3 or 2, see Row::avail) of a value the route's own probe computed for a feature of that name; unknown names count as 2 */
int feature_class(const std::string& name);
/* true for the features that only exist inside one algorithm (live rows, page counts, workspace blocks, estimator outputs): another route's value is not this route's value */
bool algorithm_dependent(const std::string& name);
/* the availability codes whose values a route's cost model may be fitted on (before the run, from the operands, or a cost-model estimate) */
inline bool fit_usable(int avail_code) { return avail_code == 2 || avail_code == 3 || avail_code == 6; }
struct Table {
    std::vector<Row> rows;
    void add(Row r) { rows.push_back(std::move(r)); }
    void dedupe();   // keeps the first row of each (case, route, want)
    std::vector<Row> of_route(const std::string& route, const std::string& want = "any") const;
    std::vector<std::string> wants() const;   // the distinct delivery formats present ("any" first)
    std::vector<std::string> route_names() const;
    // long format: case,group,route,want,ms,err,<feature columns...> (a file without the want column reads as "any"); features are the remaining columns (empty cell = absent)
    bool write_csv(const std::string& path, std::string* why = nullptr) const;
    /* keep_failed = false drops the rows whose status is not ok (the analyses: fit, prune, gate, estimate, report); true keeps them (merge, split, annotate) */
    bool read_csv(const std::string& path, std::string* why = nullptr, bool keep_failed = false);
    // adds `rows` to the CSV at `path` under an exclusive file lock (path + ".lock"): the file is re-read, the rows of `replace_cases` (case names; a case name also covers its "@..." bindings and ":bwd<i>" cases) are dropped,
    // the new rows are appended and the file is rewritten atomically (temp + rename). Safe from several processes at once; a kill between cases loses nothing already merged.
    static bool merge_into_file(const std::string& path, const std::vector<Row>& rows, const std::vector<std::string>& replace_cases = {}, std::string* why = nullptr);
    bool has_case(const std::string& name) const;   // any row of that case (or of its bindings / backward cases)
    // wide format (one row per case, <route>_ms and <route>_status columns, as written by the bench tools and the Python experiments): every route with status "ok" becomes a row.
    // `group_col` (optional, e.g. "family" or "rank") fills Row::group.
    bool read_wide(const std::string& path, const std::string& case_col = "case", const std::string& group_col = "", std::string* why = nullptr);
};

struct FitOptions {
    int max_terms = 4;            // largest model
    double min_gain = 0.03;       // a term is added only when the cross-validated error falls by this fraction
    bool nonneg = true;           // coefficients >= 0 (times are sums of costs)
    double abs_weight = 0.0;      // 0: every row weighs the same in RELATIVE error; 1: absolute error (big cases dominate); in between: row weight = y^(abs_weight-1). Decisions lose milliseconds on big cases, so ~0.5 is a good start
    double min_ms = 0.0;          // rows faster than this are dropped (timer noise)
};
struct FitResult { routes::Model model; double cv_error = -1, fit_error = -1, baseline_error = -1; std::size_t n = 0; std::vector<std::string> trace; };   // baseline_error (into fits): error of the model it competes with (native model + modelled conversion) on the same rows
FitResult fit(const std::vector<Row>& rows, const std::vector<std::string>& library, const FitOptions& opt = {});
// fits `route` from the table with its own library, installs the model when it improved on cv_error (or the route had none); returns the result
FitResult refit_route(const Table& t, const std::string& route, const FitOptions& opt = {}, bool install = true);
// fits the DELIVERY model of (route, want) from the rows measured with that want (library = the route's plus the output-size terms); installed as Route::into[want] only when its cross-validated error beats
// the native model + modelled conversion on the same rows by at least `min_gain` - otherwise the separable model stays (it needs no data for the pair)
FitResult refit_into(const Table& t, const std::string& route, routes::Format want, const FitOptions& opt = {}, bool install = true);

struct TuneCase { std::string name, group, equation; std::vector<Arg> args; const Coo* out_pattern = nullptr; int phase = 0; };   // out_pattern: only those output cells are wanted (pattern-restricted gradient); phase: 0 forward, 1 backward   // args borrowed: the caller keeps the operands alive
// how the operands of a case are bound: form native | dense | coo; fresh = the conversion is paid on every call (an unpinned operand), otherwise it was done once (pinned) and only recorded
struct BindSpec { std::string form = "native"; bool fresh = false; };
struct MeasureOptions {
    std::vector<BindSpec> binds;               // each case is measured once per binding (empty = native only); non-native cases are named <case>@<form>.<fresh|pinned>
    bool stream = false;                       // also time the streamed delivery (route "stream.auto": the cursor consumed batch by batch, nothing materialised)
    std::map<std::string, std::string> skip;   // "<case>|<route>|<want>" -> status: not run, a failure row with that status is recorded instead (set by the isolating parent after a crash)
    std::function<void(const std::string& key, bool begin)> counting;   // counting build (probegen/instrument.py): called around ONE more execution of exactly what is timed - same operands, binding and delivery - so counts and times describe the same call
    std::function<void(const std::string&)> marker;   // called with "<case>|<route>|<want>" before every run: the isolating child records what it is about to run
    double max_dense_cells = 3e7;              // never densify an operand beyond this (never OOM)
    int reps = 5;                              // warm repetitions (median); a route slower than 500 ms runs once
    bool rep_rows = false;                     // every timed repetition becomes its own row (ms = that run, feature rep_idx = its order); false = one row with the median
    int session = 0;                           // written to every row as the feature `session`: which measurement pass the row belongs to
    bool kept = false;                         // time the NATIVE rows on one Output kept between repetitions (a caller that reuses its result buffer: pages already faulted in) instead of a fresh Output per call; use a separate table for it
    std::vector<std::string> routes;           // empty = every registered route
    std::vector<int> threads;                  // thread counts to time parallel routes at, besides 1 (e.g. {2}); each becomes extra rows with feature "thr" set; empty = serial only
    std::vector<routes::Format> wants;         // formats to deliver besides the native one (Dense / Coo); each becomes extra rows with Row::want set; empty = native only
    bool verify = true;                        // compare each route's dense image with the first route measured (max relative difference in Row::err)
    double verify_max_cells = 5e7;
};
void measure(const std::vector<TuneCase>& cases, const MeasureOptions& opt, Table& out);
// cost (ms) of one `choose` call on a warm case: probes + statistics lookups + ranking. fit_gate: the header-work cut-off below which the registry is skipped, maximising
// sum over cases of (planner time - (best specialised time, never worse than the planner + overhead)) with the oracle best-specialised measurement (an upper bound of the gain).
double measure_overhead(const TuneCase& tc, int calls = 200);
double fit_gate(const Table& t, double overhead_ms, routes::Format want = routes::Format::Any);
// measures the format conversions on synthetic outputs and installs the "conv.*" parameters
void measure_conversions(int reps = 5);

// the decision quality of the registry against measurements: for every case, the route `choose` would pick vs the best measured route
struct DecisionReport { int cases = 0, regrets = 0; double chosen_ms = 0, best_ms = 0, worst_regret_ratio = 1; std::vector<std::string> regret_cases; };
// holdout: for every case the plan memory is first stripped of that case AND of every case with the same plan signature, so the decision is taken on a plan the memory has never seen (the honest test of
// assimilation; the fitted models are not refitted, their own generalisation is the leave-one-group-out error of the fit)
DecisionReport decision_report(const Table& measured, const std::vector<TuneCase>& cases, routes::Format want = routes::Format::Any, bool holdout = false);
// dominance pruning: the routes (planner routes always kept) that are needed to stay within `slack` (+ `abs_ms`) of the best measured delivery on every (case, want) item, by greedy set cover; the others are
// marked non-automatic (still measurable and forceable). Fewer candidates mean a cheaper `choose` and fewer chances for a noisy model to win by luck.
// A route is removed only on evidence: measured (ok) on at least `min_cases` distinct cases of the table; a route measured less often stays automatic.
std::vector<std::string> prune(const Table& t, double slack = 0.05, double abs_ms = 0.005, bool apply = true, int min_cases = 5);
// the slack is not a constant: the largest slack of a grid whose cross-validated regret (folds by base case, geomean best-in-kept / best-overall on the held-out fold) is within `tol`; none: nothing is pruned
struct PruneReport { double slack = 0; bool pruned = false; std::vector<std::pair<double, double>> regret_by_slack; std::vector<std::string> kept; };
PruneReport prune_select(const Table& t, double tol = 0.03, int folds = 5, double abs_ms = 0.005, int min_cases = 5, bool apply = true);
// stores the native times measured for `tc` (rows with want "any" in `t`) as a plan-memory entry
void memorise(const TuneCase& tc, const Table& t);

// ---- the route tree (meta/route_tree.hpp): trained on a measured table, evaluated per (case, want) sample --------------------------------------------------------------------------------------------------
// A sample is one (case, delivered format); its classes are the routes (a parallel route at T threads is its own class "name@T") that ran correctly on it. The inputs are the pre-run columns of the table
// (routes::tree_feature_names(), plus `want`); the cost of a class is its time relative to the best class of the sample, (ms + floor) / (best + floor) capped at `cap`, so a small case weighs as much as a big one
// (objective "ratio"), or the time itself (objective "ms": total milliseconds lost, big cases dominate).
struct TreeOptions { double floor_ms = 0.02, cap = 1000.0, max_err = 5e-3; bool ratio = true; bool automatic_only = true; bool log_cost = false; };   // log_cost: the leaf averages log(ratio) (with the cap): a route that is 500x slower weighs 6.2, not a capped 10
struct TreeData {
    std::vector<std::string> features, classes;                 // the tree's inputs (last: "want") and its classes
    std::vector<std::string> name, group;                       // per sample: "case|want"; the case it belongs to without binding / backward suffix (the unit of cross-validation folds)
    std::vector<std::vector<double>> x, ms, est;                // per sample: features; measured ms per class (inf = not run / failed / wrong); the installed cost model's estimate per class (inf = none)
    std::vector<std::string> notes;                             // data diagnostics (features that differ between the rows of one case, rows dropped)
};
TreeData tree_data(const Table& t, const TreeOptions& o = {});
struct TreeReport { std::size_t n = 0; double tree_ms = 0, oracle_ms = 0, const_ms = 0, mean_ratio = 0, exact = 0, within5 = 0; std::string constant; };   // exact / within5: share of samples where the pick is the best / within 5% (+ floor) of it
meta::RouteTree tree_train(const TreeData& d, const std::vector<std::size_t>& idx, const meta::TreeParams& p, const TreeOptions& o = {});
// the tree's pick (best leaf score among the classes that ran on the sample) against the measured times; `baseline` = the installed cost models' argmin instead (est), or the best single class
TreeReport tree_eval(const meta::RouteTree* tree, const TreeData& d, const std::vector<std::size_t>& idx, const TreeOptions& o = {});
TreeReport tree_cv(const TreeData& d, const meta::TreeParams& p, int folds, const TreeOptions& o = {});   // folds by case group (a case and its bindings / backward cases never straddle)

// ours-best vs another table's best (e.g. Python): per case the fastest row of each; counts and totals
struct Comparison { int cases = 0, wins = 0, losses = 0; double ours_total = 0, other_total = 0; std::vector<std::pair<std::string, double>> worst; };
Comparison compare_best(const Table& ours, const Table& other, const std::string& ours_prefix = "", const std::string& other_prefix = "");

// ---- witnesses: every registered route runs on the smallest query it must handle (RouteMeta::witness_*, declared by the algorithm type) and is compared with a brute-force dense reference ------------
struct WitnessCase {   // the operands of a witness query (owned) and the TuneCase that points at them
    std::deque<std::vector<float>> dense; std::deque<Coo> coos; Coo pattern; TuneCase tc;
};
std::unique_ptr<WitnessCase> build_witness(const std::string& equation, const std::string& operands, bool bwd, bool pattern, const std::string& name);
// the cases that make sure every registered algorithm is measured: the witness query of each distinct (equation, operands) scaled by every factor in `scales` (all extents) and with the sparse density multiplied by every factor in `densities`
// (names: cover.<first route of the witness>.s<scale>.d<density>). Every route whose probe accepts such a query runs on it, so an algorithm gets one case per (scale, density) at least.
std::vector<std::unique_ptr<WitnessCase>> cover_cases(const std::vector<int>& scales, const std::vector<double>& densities);
// one algorithm's witness query with its extents grown until the operands reach `target_bytes` (so that every family can be driven from L1 into DRAM). Null for a route with no witness, and
// - with `memory_budget` > 0 - for a case whose estimated footprint (operands AND output) would not fit: such a case is never started. `need` receives the estimate.
// `width` > 0 sets the extent the inner loops run over (the last axis of the first dense operand) and keeps it while the other axes grow; null if the witness has no dense
// operand or already has that extent.
std::unique_ptr<WitnessCase> sized_case(const std::string& route, std::size_t target_bytes, std::size_t memory_budget = 0, double* need = nullptr, std::size_t width = 0);
struct WitnessResult { std::string route, status, note; double err = -1; };   // status: ok | declined (ran, returned false) | rejected (probe refused the query) | wrong (error above tol) | error | no_witness
std::vector<WitnessResult> run_witnesses(const std::vector<std::string>& only = {}, double tol = 2e-4);
// per registered route, from a measured table: rows by status, distinct cases with an ok row, and whether the route is fittable / selectable (a route whose model is still the placeholder is never chosen by `auto`)
struct RouteCoverage { std::string route; int ok_rows = 0, failed_rows = 0, ok_cases = 0; bool placeholder_model = false; };
std::vector<RouteCoverage> coverage(const Table& t);
}  // namespace logds::AGREE::coo::tune
