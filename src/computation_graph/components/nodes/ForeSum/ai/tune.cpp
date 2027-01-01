#include <deque>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <cstdio>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/tune.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/case_features.hpp"
#include <algorithm>
#include "logds/AGREE/hw/memory_budget.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <cstdio>
#include <fstream>
#include <set>
#include <tuple>
#include <random>
#include <sstream>
namespace logds::AGREE::coo::tune {
namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> f(1); bool q = false;
    for (char c : line) { if (c == '"') q = !q; else if (c == ',' && !q) f.emplace_back(); else if (c != '\r') f.back() += c; }
    return f;
}
double term_value(const std::string& term, const std::map<std::string, double>& f, bool* ok) {
    double p = 1; std::size_t pos = 0;
    while (pos <= term.size()) {
        const auto q = term.find('*', pos);
        const std::string n = term.substr(pos, q == std::string::npos ? q : q - pos);
        if (!n.empty() && n != "1") { const auto it = f.find(n); if (it == f.end()) { *ok = false; return 0; } p *= it->second; }
        if (q == std::string::npos) break;
        pos = q + 1;
    }
    return p;
}
// Solves the normal equations of the columns in `cols` (Gaussian elimination, partial pivoting).
bool solve_ls(const std::vector<std::vector<double>>& A, const std::vector<double>& b, const std::vector<int>& cols, std::vector<double>& s) {
    const int k = static_cast<int>(cols.size());
    std::vector<std::vector<double>> M(static_cast<std::size_t>(k), std::vector<double>(static_cast<std::size_t>(k) + 1, 0.0));
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) { double v = 0; for (std::size_t r = 0; r < A.size(); ++r) v += A[r][static_cast<std::size_t>(cols[static_cast<std::size_t>(i)])] * A[r][static_cast<std::size_t>(cols[static_cast<std::size_t>(j)])]; M[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = v; }
        double v = 0; for (std::size_t r = 0; r < A.size(); ++r) v += A[r][static_cast<std::size_t>(cols[static_cast<std::size_t>(i)])] * b[r];
        M[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = v;
        M[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] += 1e-12 * (M[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] + 1e-30);   // ridge: collinear columns stay solvable
    }
    for (int c = 0; c < k; ++c) {
        int p = c; for (int r = c + 1; r < k; ++r) if (std::fabs(M[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)]) > std::fabs(M[static_cast<std::size_t>(p)][static_cast<std::size_t>(c)])) p = r;
        if (std::fabs(M[static_cast<std::size_t>(p)][static_cast<std::size_t>(c)]) < 1e-300) return false;
        std::swap(M[static_cast<std::size_t>(p)], M[static_cast<std::size_t>(c)]);
        for (int r = 0; r < k; ++r) if (r != c) { const double f = M[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] / M[static_cast<std::size_t>(c)][static_cast<std::size_t>(c)]; for (int j = c; j <= k; ++j) M[static_cast<std::size_t>(r)][static_cast<std::size_t>(j)] -= f * M[static_cast<std::size_t>(c)][static_cast<std::size_t>(j)]; }
    }
    s.assign(static_cast<std::size_t>(k), 0.0);
    for (int i = 0; i < k; ++i) s[static_cast<std::size_t>(i)] = M[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] / M[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
    return true;
}
// Lawson-Hanson non-negative least squares: min |A x - b|, x >= 0. A has `n` columns.
std::vector<double> nnls(const std::vector<std::vector<double>>& A, const std::vector<double>& b, int n, bool nonneg) {
    std::vector<double> x(static_cast<std::size_t>(n), 0.0);
    if (!nonneg) { std::vector<int> all(static_cast<std::size_t>(n)); for (int i = 0; i < n; ++i) all[static_cast<std::size_t>(i)] = i; solve_ls(A, b, all, x); return x; }
    std::vector<char> inP(static_cast<std::size_t>(n), 0);
    auto resid = [&]() { std::vector<double> r(b); for (std::size_t i = 0; i < A.size(); ++i) for (int j = 0; j < n; ++j) r[i] -= A[i][static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j)]; return r; };
    for (int iter = 0; iter < 3 * n + 10; ++iter) {
        const auto r = resid();
        int best = -1; double bw = 1e-12;
        for (int j = 0; j < n; ++j) { if (inP[static_cast<std::size_t>(j)]) continue; double w = 0; for (std::size_t i = 0; i < A.size(); ++i) w += A[i][static_cast<std::size_t>(j)] * r[i]; if (w > bw) { bw = w; best = j; } }
        if (best < 0) break;
        inP[static_cast<std::size_t>(best)] = 1;
        for (int inner = 0; inner < 3 * n + 10; ++inner) {
            std::vector<int> cols; for (int j = 0; j < n; ++j) if (inP[static_cast<std::size_t>(j)]) cols.push_back(j);
            std::vector<double> s; if (!solve_ls(A, b, cols, s)) { inP[static_cast<std::size_t>(best)] = 0; break; }
            double alpha = 1; bool neg = false;
            for (std::size_t i = 0; i < cols.size(); ++i) if (s[i] <= 0) { neg = true; const double xi = x[static_cast<std::size_t>(cols[i])]; alpha = std::min(alpha, xi / (xi - s[i] + 1e-300)); }
            if (!neg) { for (std::size_t i = 0; i < cols.size(); ++i) x[static_cast<std::size_t>(cols[i])] = s[i]; break; }
            for (std::size_t i = 0; i < cols.size(); ++i) { double& xi = x[static_cast<std::size_t>(cols[i])]; xi += alpha * (s[i] - xi); }
            for (int j : cols) if (x[static_cast<std::size_t>(j)] < 1e-14) { x[static_cast<std::size_t>(j)] = 0; inP[static_cast<std::size_t>(j)] = 0; }
        }
    }
    return x;
}
struct Design { std::vector<std::vector<double>> X; std::vector<double> y; std::vector<std::string> group; std::vector<std::string> terms; double aw = 0.0; };
// coefficient of term j in the original units from a fit on column-scaled, row-weighted (relative error) data
std::vector<double> fit_cols(const Design& D, const std::vector<int>& cols, const std::vector<std::size_t>& rows, bool nonneg) {
    std::vector<double> scale(cols.size(), 1e-300);
    auto wt = [&](std::size_t r) { return std::pow(D.y[r], D.aw - 1.0); };   // row weight: 1/y = relative error
    for (std::size_t c = 0; c < cols.size(); ++c) for (std::size_t r : rows) scale[c] = std::max(scale[c], std::fabs(D.X[r][static_cast<std::size_t>(cols[c])]) * wt(r));
    std::vector<std::vector<double>> A(rows.size(), std::vector<double>(cols.size())); std::vector<double> b(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) { b[i] = D.y[rows[i]] * wt(rows[i]); for (std::size_t c = 0; c < cols.size(); ++c) A[i][c] = D.X[rows[i]][static_cast<std::size_t>(cols[c])] * wt(rows[i]) / scale[c]; }
    auto x = nnls(A, b, static_cast<int>(cols.size()), nonneg);
    for (std::size_t c = 0; c < cols.size(); ++c) x[c] /= scale[c];
    return x;
}
double mean_rel_err(const Design& D, const std::vector<int>& cols, const std::vector<double>& coef, const std::vector<std::size_t>& rows) {
    double e = 0;
    for (std::size_t r : rows) { double p = 0; for (std::size_t c = 0; c < cols.size(); ++c) p += coef[c] * D.X[r][static_cast<std::size_t>(cols[c])]; e += std::fabs(p / D.y[r] - 1.0); }
    return rows.empty() ? 0.0 : e / static_cast<double>(rows.size());
}
}  // namespace

double cycles_per_ms() {   // clock ticks per millisecond of the core this process runs on: a chain of 3e8 dependent additions (one cycle each)
    static const double v = [] { if (const char* k = std::getenv("LOGDS_CYCLES_PER_MS")) return std::atof(k);   // a traced run (route_trace.py): the loop below would be most of the trace
        std::uint64_t x = 0; const auto a = clk::now(); for (std::uint64_t i = 0; i < 300000000ull; ++i) { x += 1; asm volatile("" : "+r"(x)); } const double ms = ms_since(a); return x > 0 && ms > 0 ? 3e8 / ms : 3e6; }();
    return v;
}
bool algorithm_dependent(const std::string& n) {
    static const std::set<std::string> a = {"live", "liveN", "P4", "H2", "touch", "ws_cells", "rowsZ", "rowsNZ", "red", "tcells", "nsh", "k", "pat_tflops", "pat_tcells", "ndv_est", "ndv_dense"};
    return a.count(n) > 0;
}
int feature_class(const std::string& n) {
    static const std::set<std::string> free_at_load = {"N", "nnz", "nA", "nB", "cA", "cB", "cells", "out_cells", "out_far", "anumel", "dflops", "k", "nsh", "tcells", "nnzN", "ws_cells", "pat_nnz", "pat_work", "pat_tflops", "pat_tcells",
        "nsp", "nde", "opat", "pin", "strm", "bwd", "thr", "inv_thr", "par", "work"};
    if (n == "bind_ms" || n == "conv_ms" || n == "out_conv_ms" || n == "rep_idx" || n == "session") return 1;   // measured costs of the input / output transformation; where the repetition was taken (never an input of a fit)
    if (n == "out_conv_est_ms") return 6;
    if (n == "touch" || n == "ndv_est" || n == "ndv_dense" || n == "case.touch" || n == "case.ndv_est" || n == "case.ndv_dense") return 6;   // predicted times of cost models
    if (n.rfind("q.", 0) == 0 || n.rfind("r.", 0) == 0) return 3;   // equation / route properties   // properties of the equation text
    if (n.rfind("case.", 0) == 0) return feature_class(n.substr(5));
    if (n.size() > 5 && n.compare(n.size() - 5, 5, ".real") == 0) return feature_class(n.substr(0, n.size() - 5));   // X.real: the exact value of X, whatever a route estimated
    return free_at_load.count(n) ? 3 : 2;   // live / liveN / P4 / H2 / touch / flops / rows_ne / out_nnz / out_rows / out_stored / rowsZ / rowsNZ / red: an extra counting pass over the operands (or a symbolic phase)
}
namespace {
// One measured (query, route, delivery) cell: by default ONE row holding the median of the repetitions (the historical table). With MeasureOptions::rep_rows every repetition is its own row (ms = that run, `rep_idx` = its position in
// the order the runs were taken): the spread, the outliers and the jitter are then derived by the consumer from the repeated rows, not pre-summarised here. A route too slow to repeat has no repetitions and stays one row.
void add_repetitions(Table& out, Row row, const std::vector<double>& chrono, const MeasureOptions& opt) {
    if (!opt.rep_rows || chrono.empty()) { out.add(std::move(row)); return; }
    for (std::size_t i = 0; i < chrono.size(); ++i) { Row r = row; r.ms = chrono[i]; r.feat["rep_idx"] = static_cast<double>(i); r.avail["rep_idx"] = 1; out.add(std::move(r)); }
}
}  // namespace
namespace {
// the feature columns a route's fit can use: the factors of every term of its library (and of its per-delivery models), with the derived features expanded to what they are computed from
std::set<std::string> required_set(const std::string& route, const std::string& want) {
    std::set<std::string> s; const routes::Route* r = routes::find_route(route); if (!r) return s;
    auto add = [&](const std::string& term) {
        std::size_t pos = 0;
        while (pos <= term.size()) {
            const auto q = term.find('*', pos); const std::string n = term.substr(pos, q == std::string::npos ? q : q - pos);
            if (!n.empty() && n != "1") { s.insert(n); if (n == "out_far") s.insert("out_cells"); else if (n == "touch") { s.insert("P4"); s.insert("H2"); } else if (n == "inv_thr" || n == "par") s.insert("thr"); }
            if (q == std::string::npos) break;
            pos = q + 1;
        }
    };
    for (const auto& t : r->library) add(t);
    for (const auto& t : r->model.terms) add(t);
    routes::Format w = routes::Format::Any; routes::parse_format(want, w);
    const auto it = r->into.find(w); if (it != r->into.end()) for (const auto& t : it->second.terms) add(t);
    return s;
}
}  // namespace
void Table::dedupe() { std::set<std::tuple<std::string, std::string, std::string>> seen; std::vector<Row> keep; for (Row& r : rows) if (seen.insert({r.case_name, r.route + (r.feat.count("thr") && r.feat.at("thr") > 1 ? "@" + std::to_string(static_cast<int>(r.feat.at("thr"))) : std::string()), r.want}).second) keep.push_back(std::move(r)); rows = std::move(keep); }
std::vector<Row> Table::of_route(const std::string& route, const std::string& want) const { std::vector<Row> v; for (const Row& r : rows) if (r.route == route && r.want == want) v.push_back(r); return v; }
std::vector<std::string> Table::wants() const { std::set<std::string> s; for (const Row& r : rows) s.insert(r.want); std::vector<std::string> v; if (s.erase("any")) v.push_back("any"); v.insert(v.end(), s.begin(), s.end()); return v; }
std::vector<std::string> Table::route_names() const { std::set<std::string> s; for (const Row& r : rows) s.insert(r.route); return {s.begin(), s.end()}; }
bool Table::write_csv(const std::string& path, std::string* why) const {
    std::set<std::string> fn; for (const Row& r : rows) for (auto& [k, v] : r.feat) fn.insert(k);
    fn.erase("cells");   // identical to out_cells in every row (the output cell count): one column; read_csv gives the models their `cells` back from out_cells
    std::ofstream f(path, std::ios::trunc);
    if (!f) { if (why) *why = "cannot open " + path; return false; }
    f << "case,group,route,alg.id,want,ms,est_ms,err,status"; for (auto& n : fn) f << ',' << n; for (auto& n : fn) f << ',' << n << ".avail"; for (auto& n : fn) f << ',' << n << ".required"; f << '\n';
    f.precision(10);
    for (const Row& r : rows) {
        f << r.case_name << ',' << r.group << ',' << r.route << ',' << static_cast<long long>(routes::alg_id(r.route)) << ',' << r.want << ',' << r.ms << ',' << r.est_ms << ',' << r.err << ',' << r.status;
        for (auto& n : fn) { const auto it = r.feat.find(n); const double v = it != r.feat.end() ? it->second : 0.0; if (n == "q.id") f << ',' << static_cast<long long>(v); else f << ',' << v; }   // the query id is a 52-bit integer: all digits   // every column is filled: 0 with avail 0 = not applicable to this row
        for (auto& n : fn) { const auto it = r.feat.find(n); const auto a = r.avail.find(n); f << ',' << (it == r.feat.end() ? 5 : (a != r.avail.end() ? a->second : feature_class(n))); }
        auto req = required_set(r.route, r.want); if (req.count("cells")) req.insert("out_cells"); for (auto& n : fn) f << ',' << (req.count(n) ? 1 : 0);
        f << '\n';
    }
    return static_cast<bool>(f);
}
bool Table::read_csv(const std::string& path, std::string* why, bool keep_failed) {
    std::ifstream f(path);
    if (!f) { if (why) *why = "cannot open " + path; return false; }
    std::string line; if (!std::getline(f, line)) { if (why) *why = "empty file"; return false; }
    const auto hdr = split_csv(line);
    auto col = [&](const char* n) { for (std::size_t i = 0; i < hdr.size(); ++i) if (hdr[i] == n) return static_cast<int>(i); return -1; };
    const int ci = col("case"), gi = col("group"), ri = col("route"), mi = col("ms"), ei = col("err"), si = col("est_ms"), sti = col("status"), wi = col("want");
    if (ci < 0 || ri < 0 || mi < 0) { if (why) *why = "missing case / route / ms column"; return false; }
    while (std::getline(f, line)) {
        const auto c = split_csv(line); if (c.size() < hdr.size()) continue;
        Row r; r.case_name = c[static_cast<std::size_t>(ci)]; r.route = c[static_cast<std::size_t>(ri)]; if (gi >= 0) r.group = c[static_cast<std::size_t>(gi)];
        if (wi >= 0 && !c[static_cast<std::size_t>(wi)].empty()) r.want = c[static_cast<std::size_t>(wi)];
        try { r.ms = std::stod(c[static_cast<std::size_t>(mi)]); if (sti >= 0 && !c[static_cast<std::size_t>(sti)].empty()) r.status = c[static_cast<std::size_t>(sti)]; if (si >= 0 && !c[static_cast<std::size_t>(si)].empty()) r.est_ms = std::stod(c[static_cast<std::size_t>(si)]); if (ei >= 0 && !c[static_cast<std::size_t>(ei)].empty()) r.err = std::stod(c[static_cast<std::size_t>(ei)]); } catch (...) { continue; }
        for (std::size_t i = 0; i < hdr.size(); ++i) {   // availability first: a feature with avail 0 is not applicable to the row = absent
            const std::string& h = hdr[i]; if (h.size() > 6 && h.compare(h.size() - 6, 6, ".avail") == 0 && !c[i].empty()) { try { r.avail[h.substr(0, h.size() - 6)] = static_cast<int>(std::lround(std::stod(c[i]))); } catch (...) {} }
        }
        for (std::size_t i = 0; i < hdr.size(); ++i) { if (hdr[i] == "alg.id") continue;   // derived from the route name, not a feature
            if (hdr[i].size() > 6 && (hdr[i].compare(hdr[i].size() - 6, 6, ".avail") == 0 || (hdr[i].size() > 9 && hdr[i].compare(hdr[i].size() - 9, 9, ".required") == 0))) continue; if (const auto a = r.avail.find(hdr[i]); a != r.avail.end() && a->second == 0) continue; if (static_cast<int>(i) == ci || static_cast<int>(i) == gi || static_cast<int>(i) == ri || static_cast<int>(i) == wi || static_cast<int>(i) == mi || static_cast<int>(i) == ei || static_cast<int>(i) == si || static_cast<int>(i) == sti || c[i].empty()) continue; try { r.feat[hdr[i]] = std::stod(c[i]); } catch (...) {} }
        if (!r.feat.count("cells") && r.feat.count("out_cells")) { r.feat["cells"] = r.feat["out_cells"]; if (r.avail.count("out_cells")) r.avail["cells"] = r.avail["out_cells"]; }   // the models' `cells` term is the output cell count
        if (!keep_failed && r.status != "ok") continue;
        rows.push_back(std::move(r));
    }
    return true;
}
bool Table::read_wide(const std::string& path, const std::string& case_col, const std::string& group_col, std::string* why) {
    std::ifstream f(path);
    if (!f) { if (why) *why = "cannot open " + path; return false; }
    std::string line; if (!std::getline(f, line)) { if (why) *why = "empty file"; return false; }
    const auto hdr = split_csv(line);
    int ci = -1, gi = -1; std::vector<std::pair<std::string, std::pair<int, int>>> routes;   // name -> (ms col, status col)
    for (std::size_t i = 0; i < hdr.size(); ++i) {
        if (hdr[i] == case_col) ci = static_cast<int>(i);
        if (!group_col.empty() && hdr[i] == group_col) gi = static_cast<int>(i);
        const std::string& h = hdr[i];
        if (h.size() > 3 && h.compare(h.size() - 3, 3, "_ms") == 0) {
            const std::string name = h.substr(0, h.size() - 3); int st = -1;
            for (std::size_t j = 0; j < hdr.size(); ++j) if (hdr[j] == name + "_status") st = static_cast<int>(j);
            routes.push_back({name, {static_cast<int>(i), st}});
        }
    }
    if (ci < 0) { if (why) *why = "no case column"; return false; }
    while (std::getline(f, line)) {
        const auto c = split_csv(line); if (c.size() < hdr.size()) continue;
        for (auto& [name, cols] : routes) {
            if (cols.second >= 0 && c[static_cast<std::size_t>(cols.second)] != "ok") continue;
            Row r; r.case_name = c[static_cast<std::size_t>(ci)]; r.route = name; if (gi >= 0) r.group = c[static_cast<std::size_t>(gi)];
            try { r.ms = std::stod(c[static_cast<std::size_t>(cols.first)]); } catch (...) { continue; }
            if (r.ms < 0) continue;
            rows.push_back(std::move(r));
        }
    }
    return true;
}

FitResult fit(const std::vector<Row>& rows, const std::vector<std::string>& library, const FitOptions& opt) {
    FitResult R;
    Design D; D.terms = library; D.aw = opt.abs_weight;
    for (const Row& r : rows) {
        if (r.ms <= opt.min_ms || r.ms <= 0) continue;
        std::vector<double> x(library.size()); bool ok = true;
        std::map<std::string, double> fm; for (auto& [k, v] : r.feat) { const auto a = r.avail.find(k); if (a == r.avail.end() || fit_usable(a->second)) fm[k] = v; }   // only values knowable before the run: classes 1 (counted on the output), 4 (derived from the time) and 5 (not defined for the route) are not predictors
        routes::derive(fm);
        for (std::size_t j = 0; j < library.size(); ++j) x[j] = term_value(library[j], fm, &ok);
        if (!ok) continue;
        D.X.push_back(std::move(x)); D.y.push_back(r.ms); D.group.push_back(r.group);
    }
    R.n = D.y.size();
    if (R.n < 3) { R.trace.push_back("too few rows"); return R; }
    std::vector<std::string> groups; for (auto& g : D.group) if (std::find(groups.begin(), groups.end(), g) == groups.end()) groups.push_back(g);
    std::vector<std::size_t> all(R.n); for (std::size_t i = 0; i < R.n; ++i) all[i] = i;
    auto cv = [&](const std::vector<int>& cols) {
        if (groups.size() < 2) { const auto c = fit_cols(D, cols, all, opt.nonneg); return mean_rel_err(D, cols, c, all); }
        double e = 0;
        for (const auto& g : groups) {
            std::vector<std::size_t> tr, te; for (std::size_t i = 0; i < R.n; ++i) (D.group[i] == g ? te : tr).push_back(i);
            if (tr.empty()) continue;
            const auto c = fit_cols(D, cols, tr, opt.nonneg); e += mean_rel_err(D, cols, c, te) * static_cast<double>(te.size());
        }
        return e / static_cast<double>(R.n);
    };
    std::vector<int> sel; double best = 1e300;
    for (int step = 0; step < opt.max_terms; ++step) {
        int pick = -1; double pe = 1e300;
        for (std::size_t j = 0; j < library.size(); ++j) {
            if (std::find(sel.begin(), sel.end(), static_cast<int>(j)) != sel.end()) continue;
            auto cols = sel; cols.push_back(static_cast<int>(j));
            const double e = cv(cols); if (e < pe) { pe = e; pick = static_cast<int>(j); }
        }
        if (pick < 0) break;
        if (!sel.empty() && pe > best * (1.0 - opt.min_gain)) { R.trace.push_back("stop: " + library[static_cast<std::size_t>(pick)] + " gains " + std::to_string(100.0 * (1 - pe / best)) + "%"); break; }
        sel.push_back(pick); best = pe; R.trace.push_back("add " + library[static_cast<std::size_t>(pick)] + " cv " + std::to_string(pe));
    }
    if (sel.empty()) return R;
    const auto coef = fit_cols(D, sel, all, opt.nonneg);
    R.model.terms.clear(); R.model.coef.clear();
    for (std::size_t i = 0; i < sel.size(); ++i) { R.model.terms.push_back(library[static_cast<std::size_t>(sel[i])]); R.model.coef.push_back(coef[i]); }
    R.model.compile();
    R.cv_error = best; R.fit_error = mean_rel_err(D, sel, coef, all); R.model.cv_error = best;
    return R;
}
FitResult refit_route(const Table& t, const std::string& route, const FitOptions& opt, bool install) {
    routes::Route* r = routes::find_route(route);
    if (!r) return {};
    FitResult f = fit(t.of_route(route), r->library, opt);
    if (install && f.cv_error >= 0 && (r->model.cv_error < 0 || f.cv_error <= r->model.cv_error * 1.05 || r->model.terms.empty())) {
        routes::set_model(route, f.model);
        // training range of every feature the installed model uses: outside it `choose` flags the prediction as an extrapolation
        std::set<std::string> used; for (const std::string& term : f.model.terms) { std::size_t p = 0; while (p <= term.size()) { const auto q = term.find('*', p); const std::string n = term.substr(p, q == std::string::npos ? q : q - p); if (!n.empty() && n != "1") used.insert(n); if (q == std::string::npos) break; p = q + 1; } }
        const auto rows = t.of_route(route);
        for (const std::string& n : used) {
            double lo = 1e300, hi = -1e300;
            for (const Row& row : rows) { std::map<std::string, double> fm = row.feat; routes::derive(fm); const auto it = fm.find(n); if (it == fm.end()) continue; lo = std::min(lo, it->second); hi = std::max(hi, it->second); }
            if (hi >= lo) routes::set_range(route, n, lo, hi);
        }
    }
    return f;
}
FitResult refit_into(const Table& t, const std::string& route, routes::Format want, const FitOptions& opt, bool install) {
    routes::Route* r = routes::find_route(route);
    if (!r || want == routes::Format::Any || want == r->native) return {};
    const std::vector<Row> rows = t.of_route(route, routes::format_name(want));
    std::vector<std::string> lib = r->library;
    for (const char* x : {"out_cells", "out_stored", "out_rows", "touch"}) {   // output-size terms - only those every row carries (a missing feature would drop the row)
        if (std::find(lib.begin(), lib.end(), x) != lib.end()) continue;
        bool all = !rows.empty(); for (const Row& row : rows) { std::map<std::string, double> fm = row.feat; routes::derive(fm); if (!fm.count(x)) { all = false; break; } }
        if (all) lib.push_back(x);
    }
    FitResult f = fit(rows, lib, opt);
    // the competitor: the route's native model + the modelled conversion, on the same rows
    double e = 0; std::size_t n = 0;
    for (const Row& row : rows) {
        if (row.ms <= 0) continue;
        std::map<std::string, double> fm = row.feat; routes::derive(fm);
        routes::Feat ft; bool ok = true;
        for (const auto& [k, v] : fm) { const int id = routes::feature_id_if(k); if (id >= 0) ft.v[id] = v; }   // only the features a model or a probe knows
        (void)ok;
        const double p = r->model.eval(ft) + routes::conversion_ms(r->native, want, fm["out_cells"], fm["out_stored"], fm.count("out_rows") ? fm["out_rows"] : 0.0);
        e += std::fabs(p / row.ms - 1.0); ++n;
    }
    f.baseline_error = n ? e / static_cast<double>(n) : -1;
    if (install && f.cv_error >= 0 && (f.baseline_error < 0 || f.cv_error <= f.baseline_error * (1.0 - opt.min_gain))) routes::set_into_model(route, want, f.model);
    return f;
}

namespace {
double conversion_cost_of(const Row& row) {
    const routes::Route* rt = routes::find_route(row.route); routes::Format w = routes::Format::Any; routes::parse_format(row.want, w);
    auto g = [&](const char* k) { const auto it = row.feat.find(k); return it == row.feat.end() ? 0.0 : it->second; };
    return rt ? routes::conversion_ms(rt->native, w, g("out_cells"), g("out_stored"), g("out_rows")) : 0.0;
}
// one case, operands as they are: every selected route is timed (the stream route only when asked for)
void measure_one(const TuneCase& tc, const MeasureOptions& opt, Table& out) {
    const auto names = opt.routes.empty() ? routes::route_names() : opt.routes;
    {
        const Equation* E = compile_equation(tc.equation);
        if (!E) return;
        routes::RequestScope rscope(tc.out_pattern, tc.phase);
        routes::BindScope bscope(true, false);
        routes::Output ref; bool have_ref = false;
        // maximum relative difference of an output (any format) from the reference route's dense result; -1 = not checked (no reference yet, streamed, or too many cells to densify)
        auto err_vs_ref = [&](routes::Output d, double ncells) -> double {
            if (!opt.verify || !have_ref || ncells > opt.verify_max_cells) return -1.0;
            d.convert(routes::Format::Dense);
            if (d.dense.size() != ref.dense.size()) return -1.0;
            const std::size_t m = ref.dense.size(); double e = 0, mag = 1e-30; const float* a = ref.dense.data(); const float* b = d.dense.data();
            for (std::size_t i = 0; i < m; ++i) mag = std::max(mag, static_cast<double>(std::fabs(a[i])));
            for (std::size_t i = 0; i < m; ++i) e = std::max(e, static_cast<double>(std::fabs(a[i] - b[i])));
            return e / mag;
        };
        double cells = 1; { routes::Feat f; }
        const std::size_t first_row = out.rows.size();
        std::map<std::string, std::map<std::string, double>> probes;   // route -> its own (non-zero) probe features on this case
        struct Actual { double nnz = -1, rows = -1, stored = -1; };
        std::map<std::string, Actual> actual;                          // route -> counts of its actual output
        for (const std::string& n : names) {
            routes::Route* r = routes::find_route(n);
            if (!r || !r->probe) continue;
            const bool is_stream = r->family == "stream";
            if (is_stream && !opt.stream && opt.routes.empty()) continue;
            routes::BindScope sc(true, is_stream);
            routes::Feat feat;
            if (!r->probe(*E, tc.args, feat)) continue;
            routes::Feat hf; routes::header_features(*E, tc.args, hf);
            feat.v[routes::feature_id("dflops")] = hf.v[routes::feature_id("dflops")]; feat.v[routes::feature_id("anumel")] = hf.v[routes::feature_id("anumel")];
            routes::finalize(feat);
            double conv0 = 0; const double est_native = routes::delivery_ms(*r, routes::Format::Any, feat, &conv0);
            auto est_for = [&](routes::Format w) { double cv = 0; const double m = routes::delivery_ms(*r, w, feat, &cv); return m + cv; };
            Row row; row.est_ms = est_native; row.case_name = tc.name; row.group = tc.group; row.route = n; row.feat["work"] = routes::header_work(tc.args);
            for (int i = 0; i < routes::feature_count(); ++i) if (feat.v[i] != 0.0) { row.feat[routes::feature_name(i)] = feat.v[i]; row.avail[routes::feature_name(i)] = feature_class(routes::feature_name(i)); }
            row.avail["work"] = 3; probes[n] = row.feat;
            {   // what the route is (algorithms.hpp): the traits that tell routes apart, as numbers a CART / gate can use
                auto set = [&](const char* k, double v) { row.feat[k] = v; row.avail[k] = 3; };
                set("r.family", routes::algo::family_id(r->family)); set("r.native", static_cast<double>(r->native));
                set("r.phase", r->phase == "fwd" ? 1 : r->phase == "bwd" ? 2 : 0); set("r.parallel", r->parallel ? 1 : 0); set("r.pattern", r->exploits_pattern ? 1 : 0);
                set("r.auto", r->automatic ? 1 : 0);
            }
            auto failed = [&](Row base, const std::string& want, const std::string& status) { base.want = want; base.ms = -1; base.err = -1; base.status = status; out.add(std::move(base)); };   // a recorded failure keeps the features of the probe
            if (const auto it = opt.skip.find(tc.name + "|" + n + "|any"); it != opt.skip.end()) { failed(row, "any", it->second); continue; }
            { static const int ioc = routes::feature_id("out_cells"); const double oc = feat.v[ioc];
              if (r->native == routes::Format::Dense && oc > 0 && !memory::fits(memory::dense_bytes(static_cast<unsigned long long>(oc)))) { failed(row, "any", "skipped_mem"); continue; } }   // the dense output alone does not fit the budget
            if (opt.marker) opt.marker(tc.name + "|" + n + "|any");
            std::vector<double> reps_native;
            try {
                routes::Output o;
                auto t0 = clk::now();
                if (!r->run(*E, tc.args, o)) continue;
                const double cold = ms_since(t0);
                std::vector<double> t;
                const int reps = cold > 500 ? 0 : opt.reps;
                for (int i = 0; i < reps; ++i) { routes::Output o2_; routes::Output& o2 = opt.kept ? o : o2_; const auto a = clk::now(); r->run(*E, tc.args, o2); t.push_back(ms_since(a)); }
                if (t.empty()) { routes::Output o2_; routes::Output& o2 = opt.kept ? o : o2_; const auto a = clk::now(); r->run(*E, tc.args, o2); row.ms = std::min(cold, ms_since(a)); }   // a slow route runs twice, the faster counts (the first call may include one-time library start-up)
                else { reps_native = t; std::sort(t.begin(), t.end()); row.ms = t[t.size() / 2]; }   // reps_native keeps the repetitions in the order they ran
                std::size_t numel = 1; for (auto d : o.dims) numel *= static_cast<std::size_t>(d); cells = static_cast<double>(numel);
                {   // counts of the actual output (untimed): non-zero cells, non-empty rows (slices of the last axis), stored entries
                    Actual ac; const std::size_t last = o.dims.empty() ? 1 : static_cast<std::size_t>(std::max<std::int64_t>(1, o.dims.back()));
                    if (o.format == routes::Format::Dense && numel <= 50000000ull && o.dense.size() == numel) {
                        const float* p = o.dense.data(); double nz = 0, nr = 0; for (std::size_t b = 0; b + last <= numel; b += last) { double c = 0; for (std::size_t j = 0; j < last; ++j) c += p[b + j] != 0.0f; nz += c; nr += c > 0; }
                        ac.nnz = nz; ac.rows = nr; ac.stored = nz;
                    } else if (o.format == routes::Format::Coo) {
                        ac.nnz = static_cast<double>(o.coo.nnz()); ac.stored = ac.nnz; ac.rows = -1;
                        const auto ord = o.coo.order(); bool ident = true; for (std::size_t q = 0; q < ord.size(); ++q) if (ord[q] != static_cast<int>(q)) ident = false;
                        if (ident && !o.coo.dims.empty() && o.coo.dims.back() > 0) { const std::uint64_t le = static_cast<std::uint64_t>(o.coo.dims.back()); double nr = 0; std::uint64_t prev = ~0ull; for (std::size_t q = 0; q < o.coo.key.size(); ++q) { const std::uint64_t rk = o.coo.key[q] / le; if (rk != prev) { ++nr; prev = rk; } } ac.rows = nr; }
                    }
                    else if (o.format == routes::Format::RowSparse) { ac.rows = static_cast<double>(o.rs.rows()); ac.stored = ac.rows * static_cast<double>(o.rs.tail); ac.nnz = ac.stored; }
                    if (!is_stream) actual[n] = ac;
                }
                if (opt.verify && !is_stream && cells <= opt.verify_max_cells) {
                    routes::Output d = std::move(o); d.convert(routes::Format::Dense);
                    if (!have_ref) { ref = std::move(d); have_ref = true; row.err = 0; }
                    else { double e = 0, mag = 1e-30; const float* a = ref.dense.data(); const float* b = d.dense.data(); for (std::size_t i = 0; i < numel; ++i) mag = std::max(mag, static_cast<double>(std::fabs(a[i]))); for (std::size_t i = 0; i < numel; ++i) e = std::max(e, static_cast<double>(std::fabs(a[i] - b[i]))); row.err = e / mag; }
                }
            } catch (const memory::OutOfBudget&) { failed(row, "any", "skipped_mem"); continue; }
            catch (const std::bad_alloc&) { failed(row, "any", "oom"); continue; }
            catch (const std::exception&) { failed(row, "any", "error"); continue; }
            const Row native_row = row;
            if (opt.counting) { routes::Output oc; opt.counting(tc.name + "|" + n + "|any", true); r->run(*E, tc.args, oc); opt.counting(tc.name + "|" + n + "|any", false); }
            add_repetitions(out, std::move(row), reps_native, opt);
            if (r->parallel) for (int T : opt.threads) {   // the same route at T threads: native output only (the conversions are serial)
                if (T <= 1) continue;
                try {
                    routes::Output o3; auto t0 = clk::now();
                    if (const auto it = opt.skip.find(tc.name + "|" + n + "|any#" + std::to_string(T)); it != opt.skip.end()) { Row fr = native_row; fr.feat["thr"] = T; failed(fr, "any", it->second); continue; }
                    if (opt.marker) opt.marker(tc.name + "|" + n + "|any#" + std::to_string(T));
                    if (!routes::run_at_threads(*r, *E, tc.args, o3, T)) continue;
                    const double cold = ms_since(t0);
                    const double terr = is_stream ? -1.0 : err_vs_ref(std::move(o3), cells);
                    std::vector<double> t;
                    for (int i = 0, reps = cold > 500 ? 0 : opt.reps; i < reps; ++i) { routes::Output o4; const auto a = clk::now(); routes::run_at_threads(*r, *E, tc.args, o4, T); t.push_back(ms_since(a)); }
                    Row tr = native_row; tr.feat["thr"] = T; tr.err = terr;
                    std::vector<double> chrono_t = t;
                    if (t.empty()) tr.ms = cold; else { std::sort(t.begin(), t.end()); tr.ms = t[t.size() / 2]; }
                    add_repetitions(out, std::move(tr), chrono_t, opt);
                    // delivery at T threads: the parallel kernel, then the (serial) conversion
                    for (routes::Format w : opt.wants) {
                        if (w == routes::Format::Any || w == r->native || routes::conversion_ms(r->native, w, 1, 1) >= 1e29) continue;
                        const double cw = native_row.feat.count("out_cells") ? native_row.feat.at("out_cells") : 0;
                        if (w == routes::Format::Dense && !memory::fits(memory::dense_bytes(static_cast<unsigned long long>(cw)))) continue;
                        routes::Output keep5;
                        auto once = [&]() { routes::Output o5; const auto a = clk::now(); if (!routes::run_at_threads(*r, *E, tc.args, o5, T)) return -1.0; o5.convert(w); const double ms = ms_since(a); keep5 = std::move(o5); return ms; };
                        const double c5 = once(); if (c5 < 0) continue;
                        std::vector<double> t5; for (int i = 0, reps = c5 > 500 ? 0 : opt.reps; i < reps; ++i) t5.push_back(once());
                        Row dr = native_row; dr.want = routes::format_name(w); dr.est_ms = est_for(w); dr.err = is_stream ? -1.0 : err_vs_ref(std::move(keep5), cells); dr.feat["thr"] = T;
                        const std::vector<double> chrono5 = t5;
                        if (t5.empty()) dr.ms = c5; else { std::sort(t5.begin(), t5.end()); dr.ms = t5[t5.size() / 2]; }
                        add_repetitions(out, std::move(dr), chrono5, opt);
                    }
                } catch (const memory::OutOfBudget&) { Row fr = native_row; fr.feat["thr"] = T; failed(fr, "any", "skipped_mem"); continue; }
                catch (const std::bad_alloc&) { Row fr = native_row; fr.feat["thr"] = T; failed(fr, "any", "oom"); continue; }
                catch (const std::exception&) { Row fr = native_row; fr.feat["thr"] = T; failed(fr, "any", "error"); continue; }
            }
            // delivery rows: run + convert into each requested format, timed end to end (what run_routed charges). Same repetition rule as the native row.
            for (routes::Format w : opt.wants) {
                if (w == routes::Format::Any || w == r->native) continue;
                if (routes::conversion_ms(r->native, w, 1, 1) >= 1e29) continue;
                const double cells_w = native_row.feat.count("out_cells") ? native_row.feat.at("out_cells") : 0;
                if (w == routes::Format::Dense && !memory::fits(memory::dense_bytes(static_cast<unsigned long long>(cells_w)))) { failed(native_row, routes::format_name(w), "skipped_mem"); continue; }
                if (const auto it = opt.skip.find(tc.name + "|" + n + "|" + routes::format_name(w)); it != opt.skip.end()) { failed(native_row, routes::format_name(w), it->second); continue; }
                if (opt.marker) opt.marker(tc.name + "|" + n + "|" + routes::format_name(w));
                try {
                    routes::Output keep;   // the delivered result of the last run: compared with the reference like a native row (checks the conversion too)
                    std::vector<double> convs;   // the conversion alone (native output -> delivered format), per repetition
                    auto once = [&]() { routes::Output o3; const auto a = clk::now(); if (!r->run(*E, tc.args, o3)) return -1.0; const auto b = clk::now(); o3.convert(w); convs.push_back(ms_since(b)); const double ms = ms_since(a); keep = std::move(o3); return ms; };
                    if (opt.counting) { opt.counting(tc.name + "|" + n + "|" + routes::format_name(w), true); once(); opt.counting(tc.name + "|" + n + "|" + routes::format_name(w), false); convs.clear(); }
                    const double cold = once(); if (cold < 0) continue;
                    std::vector<double> t;
                    for (int i = 0, reps = cold > 500 ? 0 : opt.reps; i < reps; ++i) t.push_back(once());
                    std::sort(convs.begin(), convs.end());
                    Row dr = native_row; dr.want = routes::format_name(w); dr.est_ms = est_for(w); dr.feat["out_conv_ms"] = convs[convs.size() / 2]; dr.avail["out_conv_ms"] = 1; dr.err = is_stream ? -1.0 : err_vs_ref(std::move(keep), cells);
                    const std::vector<double> chrono_d = t;
                    if (t.empty()) dr.ms = cold; else { std::sort(t.begin(), t.end()); dr.ms = t[t.size() / 2]; }
                    add_repetitions(out, std::move(dr), chrono_d, opt);
                } catch (const memory::OutOfBudget&) { failed(native_row, routes::format_name(w), "skipped_mem"); continue; }
                catch (const std::bad_alloc&) { failed(native_row, routes::format_name(w), "oom"); continue; }
                catch (const std::exception&) { failed(native_row, routes::format_name(w), "error"); continue; }
            }
        }
        // every feature column on every row: the route's own probe value; else (output counts) the counts of its actual output; else a case-level value another route's probe computed or one computed here from the
        // operands; flops from the measured time; the features that only exist inside one algorithm stay 0 (avail 5). Explicit zeros carry the class of the feature (the value is known to be 0).
        std::set<std::string> all; for (auto& [rn, pf] : probes) for (auto& [k, v] : pf) all.insert(k);
        for (const char* k : {"out_nnz", "out_rows", "out_stored", "rows_ne", "flops", "nnz", "nA", "nB", "cA", "cB", "N", "nnzN", "cells", "out_cells", "pat_nnz", "pat_work"}) all.insert(k);
        // the route-independent, exact case-level values come from routes::case_features (case_features.cpp): the one definition the decision (choose -> route tree) reads as well
        const routes::CaseFeatures CF = routes::case_features(*E, tc.args, true);
        auto cfv = [&](const std::string& k, double d = 0.0) { const auto it = CF.find(k); return it == CF.end() ? d : it->second.v; };
        auto cfa = [&](const std::string& k, int d = 3) { const auto it = CF.find(k); return it == CF.end() ? d : it->second.avail; };
        const double nnz_all = cfv("nnz"), nA = cfv("nA"), nB = cfv("nB"), cA = cfv("cA"), cB = cfv("cB"), Nw = cfv("N", 1.0);
        std::map<std::string, std::pair<double, int>> canon;   // the columns that hold the exact case-level value under their final name (X.real, q.*, case.touch): value, avail code
        for (const auto& [k, f] : CF) if (k.rfind("q.", 0) == 0 || (k.size() > 5 && k.compare(k.size() - 5, 5, ".real") == 0) || k == "case.touch") canon[k] = {f.v, f.avail};
        for (const char* k : {"ndv_est", "ndv_dense"}) for (auto& [rn, pf] : probes) { const auto it = pf.find(k); if (it != pf.end() && it->second > 0) { canon[std::string("case.") + k] = {it->second, 6}; break; } }
        const double cyc_ms = cycles_per_ms();
        for (std::size_t i = first_row; i < out.rows.size(); ++i) {
            Row& row = out.rows[i]; const auto ac = actual.find(row.route);
            for (const std::string& k : all) {
                if (row.feat.count(k)) continue;
                double v = 0; int cls = feature_class(k); bool have = false;
                if (k == "out_nnz" || k == "out_rows" || k == "out_stored" || k == "rows_ne") {
                    auto pick = [&](const Actual& q) { return k == "out_nnz" ? q.nnz : (k == "out_stored" ? q.stored : q.rows); };
                    double a = ac != actual.end() ? pick(ac->second) : -1;
                    if (a < 0) for (auto& [rn, q] : actual) if (pick(q) >= 0) { a = pick(q); break; }   // a route without its own count (streamed, too large to count): the case's output is the same
                    if (a >= 0) { v = a; have = true; cls = 1; }
                } else if (algorithm_dependent(k)) { continue; }
                else if (k == "flops") { if (row.ms > 0) { v = row.ms * cyc_ms; have = true; cls = 4; } }   // cycles of the measured time: no operation count exists for this route
                else {
                    const bool operand_level = k == "nnz" || k == "nA" || k == "nB" || k == "cA" || k == "cB" || k == "N" || k == "nnzN" || k == "pat_nnz";   // the same definition for every route: the true value from the operands (and the bound pattern)
                    if (!operand_level) for (auto& [rn, pf] : probes) { const auto it = pf.find(k); if (it != pf.end() && it->second > 0) { v = it->second; have = true; break; } }
                    if (!have) { if (k == "nnz") { v = nnz_all; have = true; cls = cfa("nnz"); } else if (k == "nA") { v = nA; have = true; cls = cfa("nA"); } else if (k == "nB") { v = nB; have = true; cls = cfa("nB"); }
                        else if (k == "cA") { v = cA; have = true; } else if (k == "cB") { v = cB; have = true; }
                        else if (k == "N") { v = Nw; have = true; } else if (k == "nnzN") { v = cfv("nnzN"); have = true; cls = cfa("nnzN"); }
                        else if (k == "cells" || k == "out_cells") { v = cells; have = true; } else if (k == "pat_nnz") { v = cfv(k); have = true; } else if (k == "pat_work") { v = 0; have = true; } }   // pat_nnz: the bound pattern (0 when none); pat_work is the sddmm probe's own value (pat_work.real is the exact one)
                }
                if (have) { row.feat[k] = v; row.avail[k] = cls; }
            }
            if (!row.feat.count("out_conv_ms")) {   // native rows convert nothing; a delivery row at T threads converts serially, like the one-thread delivery row of the same route
                double v = 0;
                if (row.want != "any") for (std::size_t j = first_row; j < out.rows.size(); ++j) { const Row& o = out.rows[j]; if (o.route == row.route && o.want == row.want && o.feat.count("out_conv_ms") && o.avail.count("out_conv_ms")) { v = o.feat.at("out_conv_ms"); break; } }
                row.feat["out_conv_ms"] = v; row.avail["out_conv_ms"] = 1;
            }
            if (!row.feat.count("out_conv_est_ms")) {   // the conversion cost model of the registry (code 6: a predicted time)
                double v = 0; const routes::Route* rt = routes::find_route(row.route); routes::Format w = routes::Format::Any; routes::parse_format(row.want, w);
                if (rt && w != routes::Format::Any && w != rt->native) v = std::min(conversion_cost_of(row), 1e29);
                row.feat["out_conv_est_ms"] = v; row.avail["out_conv_est_ms"] = 6;
            }
            // X.real: the exact value of X for this case, in every row, whatever a route's probe or model estimated for its own X (the CART trains on these; the plain X are what the route models use at decision time).
            // The canonical features that are exact keep their value under the name X.real; the predictions of a model (touch, ndv_est, ndv_dense) stay case.X. The output counts are the measured ones (avail 1).
            for (auto& [cn, vc] : canon) { row.feat[cn] = vc.first; row.avail[cn] = vc.second; }   // canon already holds the final column names (rowsZ = liveN by definition: only liveN.real is written)
            for (const char* k : {"out_nnz", "out_stored", "out_rows", "rows_ne"}) {
                auto pick = [&](const Actual& q) { return std::string(k) == "out_nnz" ? q.nnz : (std::string(k) == "out_stored" ? q.stored : q.rows); };
                double a = ac != actual.end() ? pick(ac->second) : -1;
                if (a < 0) for (auto& [rn, q] : actual) if (pick(q) >= 0) { a = pick(q); break; }
                row.feat[std::string(k) + ".real"] = a >= 0 ? a : 0.0; row.avail[std::string(k) + ".real"] = a >= 0 ? 1 : 5;
            }
            for (const char* k : {"bwd", "nsp", "nde", "opat", "pin", "strm"}) if (!row.feat.count(k)) { row.feat[k] = 0.0; row.avail[k] = 3; }
            if (!row.feat.count("rep_idx")) { row.feat["rep_idx"] = 0.0; row.avail["rep_idx"] = 1; }
            row.feat["session"] = static_cast<double>(opt.session); row.avail["session"] = 1;   // the measurement session (a between-session offset is jitter the model must see)
            for (const char* k : {"bind_ms", "conv_ms"}) if (!row.feat.count(k)) { row.feat[k] = 0.0; row.avail[k] = 1; }
            std::map<std::string, double> fm = row.feat; routes::derive(fm);
            if (!row.feat.count("out_far") && fm.count("out_far")) { row.feat["out_far"] = fm["out_far"]; row.avail["out_far"] = 3; }
        }
    }
}

// the operands of `tc` re-bound in another form: "dense" = every operand a dense buffer, "coo" = every operand a COO tensor, "native" = as given. The conversions are timed once (median of 3): charged per call when the
// binding is "fresh" (an unpinned operand: the tape converts each time), free when "pinned". Storage lives in `hold` for the duration of the measurement.
struct Held { std::deque<Coo> coos; std::deque<std::vector<float>> dense; };
bool bind_case(const TuneCase& tc, const BindSpec& b, Held& hold, TuneCase& out, double& charge_ms, double max_dense_cells, const std::function<void(const std::string&, bool)>& counting) {
    const std::string what = tc.name + "@" + b.form + (b.fresh ? ".fresh" : ".pinned") + "|bind.";
    out = tc; charge_ms = 0;
    if (b.form == "native") return true;
    auto med = [](auto&& f) { std::vector<double> t; for (int i = 0; i < 3; ++i) { const auto a = clk::now(); f(); t.push_back(ms_since(a)); } std::sort(t.begin(), t.end()); return t[1]; };
    // per-operand target role: "dense" = D everywhere, "coo" = S everywhere, or a string over {S, D, N} (N = keep) with one letter per operand
    auto role = [&](std::size_t k) -> char {
        if (b.form == "dense") return 'D';
        if (b.form == "coo") return 'S';
        return k < b.form.size() ? b.form[k] : 'N';
    };
    for (std::size_t k = 0; k < out.args.size(); ++k) {
        Arg& a = out.args[k];
        const char r = role(k);
        if (r == 'D' && a.sparse) {
            const double cells = static_cast<double>(a.sparse->numel());
            if (cells > max_dense_cells) return false;
            hold.dense.emplace_back(static_cast<std::size_t>(cells), 0.f);
            std::vector<float>& d = hold.dense.back();
            charge_ms += med([&] { std::fill(d.begin(), d.end(), 0.f); a.sparse->to_dense(d.data()); });
            if (counting) { counting(what + std::to_string(k) + "|dense", true); std::fill(d.begin(), d.end(), 0.f); a.sparse->to_dense(d.data()); counting(what + std::to_string(k) + "|dense", false); }
            Arg n; n.dense = d.data(); n.dense_dims = a.sparse->dims; a = std::move(n);
        } else if (r == 'S' && !a.sparse && !a.nc_sparse && a.dense) {
            hold.coos.push_back(Coo::from_dense(a.dense, a.dense_dims));
            charge_ms += med([&] { Coo x = Coo::from_dense(a.dense, a.dense_dims); (void)x; });
            if (counting) { counting(what + std::to_string(k) + "|coo", true); { Coo x = Coo::from_dense(a.dense, a.dense_dims); (void)x; } counting(what + std::to_string(k) + "|coo", false); }
            Arg n; n.sparse = &hold.coos.back(); n.twin = a.dense; a = std::move(n);
        }
    }
    return true;
}
}  // namespace

void measure(const std::vector<TuneCase>& cases, const MeasureOptions& opt, Table& out) {
    routes::ensure_builtin_routes();
    std::vector<BindSpec> binds = opt.binds; if (binds.empty()) binds.push_back({"native", false});
    for (const TuneCase& tc : cases) {
      std::vector<BindSpec> bs;
      for (const BindSpec& b : binds) {
          if (b.form != "all") { bs.push_back(b); continue; }
          const std::size_t n = tc.args.size(); if (n == 0 || n > 5) continue;   // every S/D assignment of the operands (2^n, at most 32)
          for (unsigned m = 0; m < (1u << n); ++m) { BindSpec x; x.form.clear(); x.fresh = b.fresh; for (std::size_t k = 0; k < n; ++k) x.form += (m >> k & 1u) ? 'S' : 'D'; bs.push_back(x); }
      }
      for (const BindSpec& b : bs) {
        Held hold; TuneCase tb; double charge = 0;
        if (!bind_case(tc, b, hold, tb, charge, opt.max_dense_cells, opt.counting)) continue;
        if (b.form != "native") tb.name = tc.name + "@" + b.form + (b.fresh ? ".fresh" : ".pinned");
        const std::size_t r0 = out.rows.size();
        measure_one(tb, opt, out);
        int nsp = 0; for (const Arg& a : tb.args) if (a.sparse || a.nc_sparse) ++nsp;
        for (std::size_t i = r0; i < out.rows.size(); ++i) {
            Row& r = out.rows[i];
            r.feat["bwd"] = tb.phase; r.feat["nsp"] = nsp; r.feat["nde"] = static_cast<double>(tb.args.size()) - nsp; r.feat["opat"] = tb.out_pattern ? 1.0 : 0.0;
            r.feat["pin"] = b.fresh ? 0.0 : 1.0; r.feat["strm"] = r.route.rfind("stream.", 0) == 0 ? 1.0 : 0.0;
            r.feat["bind_ms"] = b.fresh ? charge : 0.0;   // what an unpinned operand pays per call before any route runs (route-independent: total = ms + bind_ms)
        }
      }
    }
}
namespace {
bool covers(const std::string& name, const std::string& row_case) {   // row_case is `name`, `name@...` or `name:bwd<i>...`
    if (row_case.compare(0, name.size(), name) != 0) return false;
    return row_case.size() == name.size() || row_case[name.size()] == '@' || row_case.compare(name.size(), 4, ":bwd") == 0;
}
}
bool Table::has_case(const std::string& name) const { for (const Row& r : rows) if (covers(name, r.case_name)) return true; return false; }
bool Table::merge_into_file(const std::string& path, const std::vector<Row>& add, const std::vector<std::string>& replace_cases, std::string* why) {
    const int lk = ::open((path + ".lock").c_str(), O_CREAT | O_RDWR, 0644);
    if (lk < 0) { if (why) *why = "cannot create " + path + ".lock"; return false; }
    ::flock(lk, LOCK_EX);
    Table t; { std::ifstream e(path); if (e) { std::string w; if (!t.read_csv(path, &w, true)) { if (why) *why = w; ::close(lk); return false; } } }
    if (!replace_cases.empty()) {
        std::vector<Row> keep; for (Row& r : t.rows) { bool drop = false; for (const auto& c : replace_cases) if (covers(c, r.case_name)) { drop = true; break; } if (!drop) keep.push_back(std::move(r)); }
        t.rows = std::move(keep);
    }
    for (const Row& r : add) t.rows.push_back(r);
    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const bool ok = t.write_csv(tmp, why) && std::rename(tmp.c_str(), path.c_str()) == 0;
    ::flock(lk, LOCK_UN); ::close(lk);
    return ok;
}

void measure_conversions(int reps) {
    struct Pt { double cells, stored, ms; };
    auto best = [&](auto&& f) { std::vector<double> t; for (int i = 0; i < reps; ++i) { const auto a = clk::now(); f(); t.push_back(ms_since(a)); } std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
    std::vector<std::pair<double, double>> shapes = {{2e6, 2e4}, {2e6, 2e5}, {8e6, 8e4}, {8e6, 8e5}, {3e7, 3e5}};
    std::vector<Pt> d2c, c2d, r2d, r2c;
    for (auto [cells, stored] : shapes) {
        const std::size_t n = static_cast<std::size_t>(cells), s = static_cast<std::size_t>(stored);
        FloatBuf d = FloatBuf::zeroed(n); for (std::size_t i = 0; i < s; ++i) d.data()[(i * 2654435761ull) % n] = 1.f;
        const Dims dims{static_cast<std::int64_t>(n)};
        Coo c = Coo::from_dense(d.data(), dims);
        d2c.push_back({cells, static_cast<double>(c.nnz()), best([&] { Coo x = Coo::from_dense(d.data(), dims); (void)x; })});
        FloatBuf y = FloatBuf::uninitialised(n);
        c2d.push_back({cells, static_cast<double>(c.nnz()), best([&] { c.to_dense(y.data()); })});
        RowSparse rs; rs.dims = {static_cast<std::int64_t>(n / 16), 16}; rs.nprefix = 1; rs.tail = 16;
        const std::size_t rows = std::max<std::size_t>(1, s / 16);
        rs.row.resize(rows); for (std::size_t i = 0; i < rows; ++i) rs.row[i] = (i * (n / 16 / rows));
        rs.data = FloatBuf::filled(rows * 16, 1.f);
        r2d.push_back({cells, static_cast<double>(rows * 16), best([&] { rs.to_dense(y.data()); })});
        r2c.push_back({cells, static_cast<double>(rows * 16), best([&] { Coo x = rs.to_coo(); (void)x; })});
    }
    auto fit2 = [&](const std::vector<Pt>& pts, const char* a, const char* b, bool use_cells) {
        Design D; for (auto& p : pts) { D.X.push_back({use_cells ? p.cells : 0.0, p.stored}); D.y.push_back(p.ms * 1e6); D.group.push_back(""); }
        std::vector<std::size_t> rows(pts.size()); for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = i;
        const auto c = fit_cols(D, use_cells ? std::vector<int>{0, 1} : std::vector<int>{1}, rows, true);
        if (use_cells) { routes::set_param(a, c[0]); routes::set_param(b, c[1]); } else routes::set_param(b, c[0]);
    };
    fit2(d2c, "conv.dense_to_coo_cell", "conv.dense_to_coo_nnz", true);
    fit2(c2d, "conv.coo_to_dense_cell", "conv.coo_to_dense_nnz", true);
    fit2(r2d, "conv.rs_to_dense_cell", "conv.rs_to_dense_stored", true);
    fit2(r2c, "", "conv.rs_to_coo_stored", false);
}

double measure_overhead(const TuneCase& tc, int calls) {
    routes::ensure_builtin_routes();
    const Equation* E = compile_equation(tc.equation); if (!E) return 0;
    routes::Request rq; rq.force.clear();
    (void)routes::choose(*E, tc.args, rq);   // warm: statistics and caches built
    // the decision alone: probes (one per family), statistics lookups, model evaluation, ranking - median of 7 blocks of `calls` calls on a warm case
    std::vector<double> t;
    for (int i = 0; i < 7; ++i) { const auto a = clk::now(); for (int k = 0; k < calls; ++k) (void)routes::choose(*E, tc.args, rq); t.push_back(ms_since(a) / calls); }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
double fit_gate(const Table& t, double overhead_ms, routes::Format want) {
    // per case: the planner's best time vs the best specialised route (+ conversion) measured; below the cut-off the registry is skipped (planner time), above it the registry costs `overhead_ms` extra
    struct C { double work, legacy, spec; };
    std::map<std::string, C> cs; std::map<std::string, std::pair<double, double>> best;
    for (const Row& r : t.rows) {
        const routes::Route* rt = routes::find_route(r.route); if (!rt) continue;
        double ms = r.ms + routes::conversion_ms(rt->native, want, r.feat.count("out_cells") ? r.feat.at("out_cells") : 0, r.feat.count("out_stored") ? r.feat.at("out_stored") : 0, r.feat.count("out_rows") ? r.feat.at("out_rows") : 0);
        C& c = cs[r.case_name]; if (c.legacy == 0) { c.legacy = 1e300; c.spec = 1e300; }
        if (r.feat.count("work")) c.work = r.feat.at("work");
        if (r.route.rfind("legacy.", 0) == 0) c.legacy = std::min(c.legacy, ms); else c.spec = std::min(c.spec, ms);
    }
    std::vector<C> v; for (auto& [k, c] : cs) if (c.legacy < 1e299 && c.spec < 1e299) v.push_back(c);
    std::sort(v.begin(), v.end(), [](const C& a, const C& b) { return a.work < b.work; });
    double bestw = v.empty() ? 0 : v.front().work, bestgain = -1e300;
    for (std::size_t i = 0; i <= v.size(); ++i) {   // the cut-off sits just below v[i].work: cases i.. use the registry
        double gain = 0; for (std::size_t j = i; j < v.size(); ++j) gain += v[j].legacy - (std::min(v[j].legacy, v[j].spec) + overhead_ms);
        if (gain > bestgain) { bestgain = gain; bestw = i < v.size() ? v[i].work : v.back().work * 2; }
    }
    return bestw;
}
namespace {
// item = (case, want); delivered time of (route key, item): the row measured with that want, else the native row when the route's native format IS the want (or want "any")
using PruneItems = std::map<std::pair<std::string, std::string>, std::map<routes::RouteKey, double>>;
PruneItems prune_items(const Table& t) {
    PruneItems items;
    const char* ws[] = {"any", "dense", "coo"};
    for (const Row& r : t.rows) {
        const routes::Route* rt = routes::find_route(r.route); if (!rt || !rt->automatic) continue;   // only routes the decision may choose take part (a route declared non-automatic, e.g. ndvec.einsum, cannot cover an item)
        const int thr = r.feat.count("thr") ? static_cast<int>(r.feat.at("thr")) : 1;
        const routes::RouteKey key = routes::make_route_key(rt->id, thr);
        if (r.want == "any") { for (const char* w : ws) { routes::Format f; routes::parse_format(w, f); if (f == routes::Format::Any || f == rt->native) { auto& m = items[{r.case_name, w}]; if (!m.count(key)) m[key] = r.ms; } } }
        else items[{r.case_name, r.want}][key] = r.ms;
    }
    return items;
}
struct PruneResult { std::set<routes::RouteKey> keep, seen; };
// greedy set cover over the items of one table. A route is a candidate for removal only when the table GIVES EVIDENCE about it: measured (ok) on at least `min_cases` distinct cases. A route with less evidence
// can neither be shown dominated nor needed, so it stays automatic (the table never decides on what it did not measure).
PruneResult prune_keys(const Table& t, double slack, double abs_ms, int min_cases) {
    const PruneItems items = prune_items(t);
    PruneResult R;
    std::map<routes::RouteKey, std::set<std::string>> cases_of;
    for (const Row& r : t.rows) { const routes::Route* rt = routes::find_route(r.route); if (!rt || !rt->automatic) continue; const routes::RouteKey k = routes::make_route_key(rt->id); R.seen.insert(k); cases_of[k].insert(r.case_name); if (rt->legacy) R.keep.insert(k); }
    for (const auto& [k, cs] : cases_of) if (static_cast<int>(cs.size()) < min_cases) R.keep.insert(k);   // not enough evidence: kept
    std::map<std::pair<std::string, std::string>, double> best;
    for (auto& [it, m] : items) { double b = 1e300; for (auto& [k, v] : m) b = std::min(b, v); best[it] = b; }
    std::set<std::pair<std::string, std::string>> left;
    for (auto& [it, m] : items) {
        bool covered = false;
        for (auto& [k, v] : m) if (R.keep.count(routes::key_base(k)) && v <= best[it] * (1 + slack) + abs_ms) covered = true;
        if (!covered) left.insert(it);
    }
    while (!left.empty()) {
        std::map<routes::RouteKey, int> gain;
        for (const auto& it : left) for (auto& [k, v] : items.at(it)) if (v <= best[it] * (1 + slack) + abs_ms) ++gain[routes::key_base(k)];
        if (gain.empty()) break;
        auto top = std::max_element(gain.begin(), gain.end(), [](auto& a, auto& b) { return a.second < b.second; });
        R.keep.insert(top->first);
        for (auto i = left.begin(); i != left.end();) { bool cov = false; for (auto& [k, v] : items.at(*i)) if (routes::key_base(k) == top->first && v <= best[*i] * (1 + slack) + abs_ms) cov = true; if (cov) i = left.erase(i); else ++i; }
    }
    return R;
}
std::vector<std::string> prune_names(const std::set<routes::RouteKey>& keep) {
    std::vector<std::string> names;   // the report of the pruning: names at the edge
    for (const routes::RouteKey k : keep) names.push_back(routes::route_name(k));
    std::sort(names.begin(), names.end());
    return names;
}
void prune_apply(const PruneResult& R) { for (const routes::RouteKey k : R.seen) if (routes::Route* r = routes::find_route_by_id(routes::key_id(k))) if (!R.keep.count(k)) r->automatic = false; }   // pruning only ever switches OFF; a route the registration declared non-automatic stays so
}  // namespace

std::vector<std::string> prune(const Table& t, double slack, double abs_ms, bool apply, int min_cases) {
    const PruneResult R = prune_keys(t, slack, abs_ms, min_cases);
    if (apply) prune_apply(R);
    return prune_names(R.keep);
}

// The motivation of the pruning is a cheaper and less noisy `choose` WITHOUT losing the best routes: the criterion is therefore the held-out regret of the kept set, not a fixed slack.
// Folds by BASE case (a case and its backward / variants never straddle train and test, as in `split --by base`); for every slack of the grid the set is derived on the other folds and scored on the held one
// (geomean over the held-out items of best-in-kept / best-overall). The largest slack (= the strongest pruning) whose cross-validated regret is within `tol` wins; none within tol: nothing is pruned.
PruneReport prune_select(const Table& t, double tol, int folds, double abs_ms, int min_cases, bool apply) {
    PruneReport rep;
    folds = std::max(2, folds);
    auto fold_of = [&](const Row& r) { return static_cast<int>(routes::alg_id(r.case_name.substr(0, r.case_name.find_first_of("@:"))) % static_cast<std::uint64_t>(folds)); };
    const double grid[] = {0.02, 0.05, 0.10, 0.20, 0.50};
    double chosen = -1;
    for (const double slack : grid) {
        double sum_log = 0; long n = 0;
        for (int f = 0; f < folds; ++f) {
            Table tr, te;
            for (const Row& r : t.rows) (fold_of(r) == f ? te : tr).rows.push_back(r);
            if (tr.rows.empty() || te.rows.empty()) continue;
            const PruneResult R = prune_keys(tr, slack, abs_ms, min_cases);
            for (const auto& [it, m] : prune_items(te)) {
                double b = 1e300, bk = 1e300;
                for (const auto& [k, v] : m) { b = std::min(b, v); if (R.keep.count(routes::key_base(k)) || !R.seen.count(routes::key_base(k))) bk = std::min(bk, v); }   // a route the training folds never saw is not pruned
                if (b > 0 && bk < 1e299) { sum_log += std::log((bk + abs_ms) / (b + abs_ms)); ++n; }
            }
        }
        const double regret = n ? std::exp(sum_log / static_cast<double>(n)) : 1.0;
        rep.regret_by_slack.emplace_back(slack, regret);
        if (regret <= 1.0 + tol) chosen = slack;
    }
    if (chosen < 0) { for (const Row& r : t.rows) if (const routes::Route* rt = routes::find_route(r.route)) rep.kept.push_back(routes::route_name(routes::make_route_key(rt->id))); std::sort(rep.kept.begin(), rep.kept.end()); rep.kept.erase(std::unique(rep.kept.begin(), rep.kept.end()), rep.kept.end()); return rep; }   // nothing pruned: every flag stays as registered
    rep.pruned = true; rep.slack = chosen;
    const PruneResult R = prune_keys(t, chosen, abs_ms, min_cases);
    if (apply) prune_apply(R);
    rep.kept = prune_names(R.keep);
    return rep;
}

// ---- witnesses -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
std::vector<std::string> split_ws(const std::string& s) { std::vector<std::string> v; std::istringstream is(s); std::string t; while (is >> t) v.push_back(t); return v; }
Dims parse_dims(const std::string& s) { Dims d; std::size_t p = 0; while (p <= s.size()) { const auto q = s.find('x', p); d.push_back(std::atoll(s.substr(p, q == std::string::npos ? q : q - p).c_str())); if (q == std::string::npos) break; p = q + 1; } return d; }
// brute force: every assignment of the labels, accumulated in double
std::vector<float> naive_einsum(const std::string& eq, const std::vector<const float*>& in, const std::vector<Dims>& dims) {
    const auto arrow = eq.find("->"); std::vector<std::string> labs; { const std::string lhs = eq.substr(0, arrow); std::size_t p = 0; while (p <= lhs.size()) { const auto q = lhs.find(',', p); labs.push_back(lhs.substr(p, q == std::string::npos ? q : q - p)); if (q == std::string::npos) break; p = q + 1; } }
    const std::string outl = eq.substr(arrow + 2); std::map<char, std::int64_t> ext; std::string all;
    for (std::size_t k = 0; k < labs.size(); ++k) for (std::size_t i = 0; i < labs[k].size(); ++i) { if (!ext.count(labs[k][i])) all += labs[k][i]; ext[labs[k][i]] = dims[k][i]; }
    auto stride_of = [&](const std::string& l) { std::map<char, std::int64_t> st; std::int64_t s = 1; for (std::size_t i = l.size(); i-- > 0;) { st[l[i]] += s; s *= ext[l[i]]; } return st; };
    std::vector<std::map<char, std::int64_t>> sts; for (auto& l : labs) sts.push_back(stride_of(l)); const auto ost = stride_of(outl);
    std::int64_t ocells = 1; for (char c : outl) ocells *= ext[c]; std::vector<double> acc(static_cast<std::size_t>(ocells), 0.0);
    std::vector<std::int64_t> idx(all.size(), 0);
    for (;;) {
        double prod = 1; for (std::size_t k = 0; k < labs.size(); ++k) { std::int64_t off = 0; for (std::size_t j = 0; j < all.size(); ++j) { const auto it = sts[k].find(all[j]); if (it != sts[k].end()) off += idx[j] * it->second; } prod *= in[k][off]; }
        std::int64_t oo = 0; for (std::size_t j = 0; j < all.size(); ++j) { const auto it = ost.find(all[j]); if (it != ost.end()) oo += idx[j] * it->second; }
        acc[static_cast<std::size_t>(oo)] += prod;
        std::size_t j = 0; while (j < all.size()) { if (++idx[j] < ext[all[j]]) break; idx[j] = 0; ++j; } if (j == all.size()) break;
    }
    std::vector<float> r(acc.size()); for (std::size_t i = 0; i < acc.size(); ++i) r[i] = static_cast<float>(acc[i]); return r;
}
}  // namespace
std::unique_ptr<WitnessCase> build_witness(const std::string& equation, const std::string& operands, bool bwd, bool pattern, const std::string& name) {
    auto w = std::make_unique<WitnessCase>(); w->tc.name = name; w->tc.group = "witness"; w->tc.equation = equation; w->tc.phase = bwd ? 1 : 0;
    std::mt19937_64 rng(11); std::uniform_real_distribution<float> U(-1.f, 1.f), P(0.f, 1.f);
    for (const std::string& tok : split_ws(operands)) {
        const auto c1 = tok.find(':'), c2 = tok.find(':', c1 + 1); const char kind = tok[0]; const Dims dims = parse_dims(tok.substr(c1 + 1, c2 == std::string::npos ? c2 : c2 - c1 - 1));
        const double dens = c2 == std::string::npos ? 1.0 : std::atof(tok.substr(c2 + 1).c_str()); std::size_t n = 1; for (auto d : dims) n *= static_cast<std::size_t>(d);
        std::vector<float> v(n); for (float& x : v) x = (kind == 'D' || P(rng) < dens) ? U(rng) : 0.f; if (kind != 'D') v[0] = 0.5f;
        if (kind == 'O') { for (float& x : v) x = x != 0.f ? 1.f : 0.f; w->pattern = Coo::from_dense(v.data(), dims); continue; }
        w->dense.push_back(std::move(v)); Arg a;
        if (kind == 'S') { w->coos.push_back(Coo::from_dense(w->dense.back().data(), dims)); a.sparse = &w->coos.back(); a.twin = w->dense.back().data(); }
        else { a.dense = w->dense.back().data(); a.dense_dims = dims; }
        w->tc.args.push_back(a);
    }
    if (pattern) w->tc.out_pattern = &w->pattern;
    return w;
}
namespace {
// the witness operands with every extent times `sc` and the sparse density times `df`; bytes = what the operands then occupy as dense float arrays (a sparse operand has a dense twin)
std::string scaled_operands(const std::string& operands, std::size_t sc, double df, double* bytes = nullptr) {
    std::string ops; double b = 0;
    for (const std::string& tok : split_ws(operands)) {
        const auto c1 = tok.find(':'), c2 = tok.find(':', c1 + 1); const Dims dims = parse_dims(tok.substr(c1 + 1, c2 == std::string::npos ? c2 : c2 - c1 - 1));
        std::string t(1, tok[0]); t += ':'; double cells = 1; for (std::size_t i = 0; i < dims.size(); ++i) { t += (i ? "x" : "") + std::to_string(static_cast<std::size_t>(dims[i]) * sc); cells *= static_cast<double>(dims[i]) * static_cast<double>(sc); }
        if (c2 != std::string::npos) { char x[32]; std::snprintf(x, sizeof x, ":%.6g", std::min(0.95, std::atof(tok.substr(c2 + 1).c_str()) * df)); t += x; }
        if (tok[0] != 'O') b += 4 * cells;
        ops += (ops.empty() ? "" : " ") + t;
    }
    if (bytes) *bytes = b;
    return ops;
}
}  // namespace
// Extents are doubled one at a time - the shortest axis of the largest operand - until the operands reach the target. Scaling every index alike would make the work grow as a power of the size
// (a three-operand contraction never finishes at DRAM sizes); this way it grows about linearly with the bytes, and that operand keeps a balanced shape.
std::unique_ptr<WitnessCase> sized_case(const std::string& route, std::size_t target_bytes, std::size_t memory_budget, double* need, std::size_t width) {
    routes::ensure_builtin_routes();
    const routes::Route* r = routes::find_route(route); if (!r || r->meta.witness_eq.empty()) return nullptr;
    const std::string eq = r->meta.witness_eq; const auto arrow = eq.find("->");
    std::vector<std::string> terms(1); for (std::size_t i = 0; i < arrow; ++i) { if (eq[i] == ',') terms.emplace_back(); else if (eq[i] != ' ') terms.back() += eq[i]; }
    struct Operand { char kind; std::string letters, density; Dims dims; }; std::vector<Operand> operands; std::map<char, std::size_t> extent; std::size_t next = 0;
    for (const std::string& tok : split_ws(r->meta.witness_ops)) {
        const auto c1 = tok.find(':'), c2 = tok.find(':', c1 + 1); Operand o{tok[0], {}, c2 == std::string::npos ? "" : tok.substr(c2), parse_dims(tok.substr(c1 + 1, c2 == std::string::npos ? c2 : c2 - c1 - 1))};
        if (o.kind == 'O') o.letters = eq.substr(arrow + 2); else if (next < terms.size()) o.letters = terms[next++];
        if (o.letters.size() != o.dims.size()) return nullptr;
        for (std::size_t i = 0; i < o.dims.size(); ++i) extent[o.letters[i]] = static_cast<std::size_t>(o.dims[i]);
        operands.push_back(std::move(o));
    }
    char inner = 0;   // the pinned axis: what the kernels' innermost loops run over
    if (width) {
        for (const Operand& o : operands) if (o.kind == 'D' && !o.letters.empty()) { inner = o.letters.back(); break; }
        if (!inner || extent[inner] == width) return nullptr;
        extent[inner] = width;
    }
    const auto bytes = [&] { double b = 0; for (const Operand& o : operands) if (o.kind != 'O') { double c = 4; for (char l : o.letters) c *= static_cast<double>(extent[l]); b += c; } return b; };
    while (bytes() < static_cast<double>(target_bytes)) {
        const Operand* big = nullptr; double most = -1;
        for (const Operand& o : operands) if (o.kind != 'O') { double c = 1; for (char l : o.letters) c *= static_cast<double>(extent[l]); if (c > most) { most = c; big = &o; } }
        if (!big || big->letters.empty()) return nullptr;
        char best = 0; for (char l : big->letters) if (l != inner && (!best || extent[l] < extent[best])) best = l;
        if (!best) return nullptr;
        extent[best] *= 2;
    }
    std::string ops; for (const Operand& o : operands) { std::string t(1, o.kind); t += ':'; for (std::size_t i = 0; i < o.letters.size(); ++i) t += (i ? "x" : "") + std::to_string(extent[o.letters[i]]); ops += (ops.empty() ? "" : " ") + t + o.density; }
    // footprint: every operand and the result, 12 bytes a cell (values, packed keys, the dense twin of a sparse operand / the reference result of the output)
    double cells = bytes() / 4, result = 1; for (char l : eq.substr(arrow + 2)) if (extent.count(l)) result *= static_cast<double>(extent[l]); cells += result;
    if (need) *need = 12 * cells;
    if (memory_budget && 12 * cells > static_cast<double>(memory_budget)) return nullptr;
    char nm[160]; std::snprintf(nm, sizeof nm, "size.%s.b%zu", route.c_str(), target_bytes);
    auto w = build_witness(eq, ops, r->meta.witness_bwd, r->meta.witness_pattern, nm); w->tc.group = "size"; return w;
}
std::vector<std::unique_ptr<WitnessCase>> cover_cases(const std::vector<int>& scales, const std::vector<double>& densities) {
    routes::ensure_builtin_routes();
    std::vector<std::unique_ptr<WitnessCase>> out; std::set<std::string> seen;
    for (const std::string& n : routes::route_names()) {
        const routes::Route* r = routes::find_route(n); if (!r || r->meta.witness_eq.empty()) continue;
        const std::string key = r->meta.witness_eq + "|" + r->meta.witness_ops + "|" + std::to_string(r->meta.witness_bwd) + std::to_string(r->meta.witness_pattern);
        if (!seen.insert(key).second) continue;
        for (int sc : scales) for (double df : densities) {
            const std::string ops = scaled_operands(r->meta.witness_ops, static_cast<std::size_t>(sc), df);
            char nm[160]; std::snprintf(nm, sizeof nm, "cover.%s.s%d.d%.3g", n.c_str(), sc, df);
            auto w = build_witness(r->meta.witness_eq, ops, r->meta.witness_bwd, r->meta.witness_pattern, nm); w->tc.group = "cover"; out.push_back(std::move(w));
        }
    }
    return out;
}
std::vector<WitnessResult> run_witnesses(const std::vector<std::string>& only, double tol) {
    routes::ensure_builtin_routes(); routes::set_param("allow_mirror", 1.0);
    std::vector<WitnessResult> res;
    for (const std::string& n : routes::route_names()) {
        if (!only.empty() && std::find(only.begin(), only.end(), n) == only.end()) continue;
        routes::Route* r = routes::find_route(n); if (!r) continue;
        WitnessResult wr; wr.route = n;
        if (r->meta.witness_eq.empty()) { wr.status = "no_witness"; res.push_back(wr); continue; }
        auto w = build_witness(r->meta.witness_eq, r->meta.witness_ops, r->meta.witness_bwd, r->meta.witness_pattern, "witness:" + n);
        const Equation* E = compile_equation(w->tc.equation); if (!E) { wr.status = "error"; wr.note = "witness equation does not compile"; res.push_back(wr); continue; }
        routes::RequestScope rscope(w->tc.out_pattern, w->tc.phase); routes::BindScope bscope(true, r->family == "stream");
        try {
            routes::Feat f; if (!r->probe || !r->probe(*E, w->tc.args, f)) { wr.status = "rejected"; res.push_back(wr); continue; }
            routes::Output o; routes::set_param("stream_verify", r->family == "stream" ? 1.0 : 0.0);   // a streamed route scatters every batch into a dense result so that it is compared like the others
            const bool ran = r->run(*E, w->tc.args, o); routes::set_param("stream_verify", 0.0);
            if (!ran) { wr.status = "declined"; res.push_back(wr); continue; }
            o.convert(routes::Format::Dense);
            std::vector<const float*> in; std::vector<Dims> dims;
            for (const Arg& a : w->tc.args) { in.push_back(a.sparse ? a.twin : a.dense); dims.push_back(a.sparse ? a.sparse->dims : a.dense_dims); }
            std::vector<float> ref = naive_einsum(w->tc.equation, in, dims);
            std::vector<float> mask; if (w->tc.out_pattern) { mask.assign(ref.size(), 0.f); w->tc.out_pattern->to_dense(mask.data()); }
            if (o.dense.size() != ref.size()) { wr.status = "wrong"; wr.note = "output size " + std::to_string(o.dense.size()) + " != " + std::to_string(ref.size()); res.push_back(wr); continue; }
            double e = 0, mag = 1e-30; for (std::size_t i = 0; i < ref.size(); ++i) { if (!mask.empty() && mask[i] == 0.f) continue; mag = std::max(mag, static_cast<double>(std::fabs(ref[i]))); e = std::max(e, static_cast<double>(std::fabs(ref[i] - o.dense[i]))); }
            wr.err = e / mag; wr.status = wr.err <= tol ? "ok" : "wrong";
        } catch (const std::exception& ex) { wr.status = "error"; wr.note = ex.what(); }
        res.push_back(wr);
    }
    return res;
}
std::vector<RouteCoverage> coverage(const Table& t) {
    routes::ensure_builtin_routes(); std::map<std::string, RouteCoverage> m; std::map<std::string, std::set<std::string>> cases;
    for (const std::string& n : routes::route_names()) { RouteCoverage c; c.route = n; if (const routes::Route* r = routes::find_route(n)) { const auto& terms = r->model.terms; c.placeholder_model = terms.size() == 1 && terms[0] == "1" && r->model.coef.size() == 1 && r->model.coef[0] >= 999.0; } m[n] = c; }
    for (const Row& r : t.rows) { const std::string base = r.route.substr(0, r.route.find('@')); auto it = m.find(base); if (it == m.end()) continue; if (r.status == "ok") { ++it->second.ok_rows; cases[base].insert(r.case_name); } else ++it->second.failed_rows; }
    std::vector<RouteCoverage> v; for (auto& [n, c] : m) { c.ok_cases = static_cast<int>(cases[n].size()); v.push_back(c); } return v;
}
void memorise(const TuneCase& tc, const Table& t) {
    const Equation* E = compile_equation(tc.equation); if (!E) return;
    std::map<routes::RouteKey, double> ms; double cells = 0;
    for (const Row& r : t.rows) if (r.status == "ok" && r.case_name == tc.name && r.want == "any" && !(r.feat.count("thr") && r.feat.at("thr") > 1)) { ms[routes::key_base(routes::parse_route(r.route))] = r.ms; if (r.feat.count("out_cells")) cells = std::max(cells, r.feat.at("out_cells")); }
    if (ms.empty()) return;
    routes::add_memory(routes::make_mem_entry(tc.name, *E, tc.args, cells, std::move(ms)));
}
DecisionReport decision_report(const Table& measured, const std::vector<TuneCase>& cases, routes::Format want, bool holdout) {
    DecisionReport R;
    for (const TuneCase& tc : cases) {
        const Equation* E = compile_equation(tc.equation); if (!E) continue;
        std::vector<routes::MemEntry> saved;
        if (holdout) { saved = routes::memory_snapshot(); routes::remove_memory_like(routes::plan_signature(*E, tc.args), tc.name); }
        struct Restore { const std::vector<routes::MemEntry>& s; bool on; ~Restore() { if (on) { routes::clear_memory(); for (auto e : s) routes::add_memory(e); } } } restore{saved, holdout};
        // per route: the DELIVERED time measured with this `want` when the table has it, else the native time + the modelled conversion
        std::map<routes::RouteKey, double> ms, direct; double bestms = 1e300;
        const std::string wname = want == routes::Format::Any ? "any" : routes::format_name(want);
        for (const Row& r : measured.rows) if (r.case_name == tc.name) {
            const routes::Route* rt = routes::find_route(r.route); if (!rt) continue;
            const routes::RouteKey key = routes::make_route_key(rt->id, r.feat.count("thr") ? static_cast<int>(r.feat.at("thr")) : 1);
            if (r.want == wname) { direct[key] = r.ms; continue; }
            if (r.want != "any" || ms.count(key)) continue;
            const double cells = r.feat.count("out_cells") ? r.feat.at("out_cells") : 0, st = r.feat.count("out_stored") ? r.feat.at("out_stored") : 0;
            const double conv = routes::conversion_ms(rt->native, want, cells, st, r.feat.count("out_rows") ? r.feat.at("out_rows") : 0.0);
            if (conv < 1e29) ms[key] = r.ms + conv;
        }
        for (auto& [k, v] : direct) ms[k] = v;
        for (auto& [k, v] : ms) bestms = std::min(bestms, v);
        if (ms.empty()) continue;
        routes::Request req; req.want = want;
        routes::RouteKey pick = 0; for (const auto& c : routes::choose(*E, tc.args, req)) if (ms.count(c.route)) { pick = c.route; break; }
        if (pick == 0) continue;
        ++R.cases; R.chosen_ms += ms[pick]; R.best_ms += bestms;
        if (ms[pick] > bestms * 1.05) {
            ++R.regrets; R.worst_regret_ratio = std::max(R.worst_regret_ratio, ms[pick] / bestms);
            routes::RouteKey bestr = 0; for (auto& [n, t] : ms) if (t == bestms) bestr = n;
            double pred_pick = 0, pred_best = -1; for (const auto& c : routes::choose(*E, tc.args, routes::Request{want, "", true})) { if (c.route == pick) pred_pick = c.predicted_ms + c.conversion_ms; if (c.route == bestr) pred_best = c.predicted_ms + c.conversion_ms; }
            char b[320]; std::snprintf(b, sizeof b, "%s: chose %s (pred %.3g, meas %.3g ms) best %s (pred %.3g, meas %.3g ms) lost %.3g ms", tc.name.c_str(), routes::route_name(pick).c_str(), pred_pick, ms[pick], routes::route_name(bestr).c_str(), pred_best, bestms, ms[pick] - bestms);
            R.regret_cases.push_back(b);
        }
    }
    return R;
}
Comparison compare_best(const Table& ours, const Table& other, const std::string& op, const std::string& pp) {
    auto best = [](const Table& t, const std::string& pre) { std::map<std::string, double> b; for (const Row& r : t.rows) if (r.route.rfind(pre, 0) == 0) { auto it = b.find(r.case_name); if (it == b.end() || r.ms < it->second) b[r.case_name] = r.ms; } return b; };
    const auto a = best(ours, op), b = best(other, pp);
    Comparison C;
    for (auto& [k, v] : a) { const auto it = b.find(k); if (it == b.end()) continue; ++C.cases; C.ours_total += v; C.other_total += it->second; if (v < it->second) ++C.wins; else { ++C.losses; C.worst.push_back({k, v / it->second}); } }
    std::sort(C.worst.begin(), C.worst.end(), [](auto& x, auto& y) { return x.second > y.second; });
    if (C.worst.size() > 10) C.worst.resize(10);
    return C;
}
}  // namespace logds::AGREE::coo::tune

// ---- the route tree -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
namespace logds::AGREE::coo::tune {
namespace {
std::string base_case(const std::string& n) { return n.substr(0, n.find_first_of("@:")); }
double sample_cost(double ms, double best, const TreeOptions& o) { if (!o.ratio) return ms; const double r = std::min(o.cap, (ms + o.floor_ms) / (best + o.floor_ms)); return o.log_cost ? std::log(r) : r; }
}
TreeData tree_data(const Table& t, const TreeOptions& o) {
    TreeData d; d.features = routes::tree_feature_names(); d.features.push_back("want");
    std::map<std::string, std::size_t> cls_id, smp_id;
    std::map<std::pair<std::size_t, std::size_t>, std::pair<double, double>> cell;   // (sample, class) -> (ms, est)
    std::size_t dropped_err = 0, dropped_auto = 0, mismatch = 0;
    std::vector<std::map<std::string, double>> seen;                                  // per sample: the first value of every feature (to detect rows of one case that disagree)
    std::set<std::string> mismatch_names;
    for (const Row& r : t.rows) {
        if (r.status != "ok" || !(r.ms > 0)) continue;
        if (r.err > o.max_err) { ++dropped_err; continue; }
        const routes::Route* rt = routes::find_route(r.route); if (!rt) continue;
        if (o.automatic_only && !rt->automatic) { ++dropped_auto; continue; }
        const double thr = r.feat.count("thr") ? r.feat.at("thr") : 1.0;
        const std::string cls = routes::route_name(routes::make_route_key(rt->id, static_cast<int>(std::lround(thr))));   // the class name of the exported tree: text at the dump edge
        // a native row (want "any") also delivers the format it is natively in at no conversion cost: a COO-native route is a "coo" sample's class, a dense-native route a "dense" sample's (the table has delivery rows only for the other formats)
        std::vector<std::string> wants{r.want};
        if (r.want == "any") { if (rt->native == routes::Format::Dense) wants.push_back("dense"); else if (rt->native == routes::Format::Coo) wants.push_back("coo"); }
        for (const std::string& wn : wants) {
            const std::string sname = r.case_name + "|" + wn;
            auto si = smp_id.find(sname);
            if (si == smp_id.end()) {
                si = smp_id.emplace(sname, d.name.size()).first; d.name.push_back(sname); d.group.push_back(base_case(r.case_name));
                std::vector<double> x(d.features.size(), std::numeric_limits<double>::quiet_NaN());
                routes::Format w = routes::Format::Any; routes::parse_format(wn, w); x.back() = static_cast<double>(static_cast<int>(w));
                d.x.push_back(std::move(x)); seen.emplace_back();
            }
            const std::size_t s = si->second;
            for (std::size_t f = 0; f + 1 < d.features.size(); ++f) {
                const auto it = r.feat.find(d.features[f]); if (it == r.feat.end()) continue;
                auto& sv = seen[s]; const auto old = sv.find(d.features[f]);
                if (old == sv.end()) { sv[d.features[f]] = it->second; d.x[s][f] = it->second; }
                else if (std::fabs(old->second - it->second) > 1e-9 * std::max(1.0, std::fabs(old->second))) { ++mismatch; mismatch_names.insert(d.features[f]); }
            }
            auto ci = cls_id.find(cls); if (ci == cls_id.end()) { ci = cls_id.emplace(cls, d.classes.size()).first; d.classes.push_back(cls); }
            auto& c = cell[{s, ci->second}]; const double est = r.est_ms > 0 ? r.est_ms : std::numeric_limits<double>::infinity();
            if (c.first == 0.0 || r.ms < c.first) c = {r.ms, est};
        }
    }
    const double inf = std::numeric_limits<double>::infinity();
    d.ms.assign(d.name.size(), std::vector<double>(d.classes.size(), inf)); d.est = d.ms;
    for (const auto& [k, v] : cell) { d.ms[k.first][k.second] = v.first; d.est[k.first][k.second] = v.second; }
    // a sample with a single class has nothing to decide
    std::vector<std::size_t> keep; for (std::size_t s = 0; s < d.name.size(); ++s) { std::size_t k = 0; for (double v : d.ms[s]) k += std::isfinite(v); if (k >= 2) keep.push_back(s); }
    if (keep.size() != d.name.size()) {
        TreeData e; e.features = d.features; e.classes = d.classes;
        for (std::size_t s : keep) { e.name.push_back(d.name[s]); e.group.push_back(d.group[s]); e.x.push_back(d.x[s]); e.ms.push_back(d.ms[s]); e.est.push_back(d.est[s]); }
        d.notes = {};
        d.name = std::move(e.name); d.group = std::move(e.group); d.x = std::move(e.x); d.ms = std::move(e.ms); d.est = std::move(e.est);
    }
    d.notes.push_back(std::to_string(d.name.size()) + " samples, " + std::to_string(d.classes.size()) + " classes, " + std::to_string(d.features.size()) + " features");
    if (dropped_err) d.notes.push_back(std::to_string(dropped_err) + " rows dropped: result differs from the reference by more than " + std::to_string(o.max_err));
    if (dropped_auto) d.notes.push_back(std::to_string(dropped_auto) + " rows of non-automatic routes ignored");
    if (mismatch) { std::string n; for (const auto& m : mismatch_names) n += (n.empty() ? "" : " ") + m; d.notes.push_back(std::to_string(mismatch) + " feature values differ between the rows of one sample (first value kept): " + n); }
    return d;
}
meta::RouteTree tree_train(const TreeData& d, const std::vector<std::size_t>& idx, const meta::TreeParams& p, const TreeOptions& o) {
    meta::RouteTree tree; tree.features = d.features; tree.classes = d.classes;
    std::vector<meta::TreeSample> smp; smp.reserve(idx.size());
    for (std::size_t s : idx) {
        double best = std::numeric_limits<double>::infinity(); for (double v : d.ms[s]) best = std::min(best, v);
        meta::TreeSample m; m.x = d.x[s]; m.cost.resize(d.classes.size());
        for (std::size_t c = 0; c < d.classes.size(); ++c) m.cost[c] = std::isfinite(d.ms[s][c]) ? sample_cost(d.ms[s][c], best, o) : std::numeric_limits<double>::infinity();
        smp.push_back(std::move(m));
    }
    tree.train(smp, p);
    return tree;
}
TreeReport tree_eval(const meta::RouteTree* tree, const TreeData& d, const std::vector<std::size_t>& idx, const TreeOptions& o) {
    TreeReport R; R.n = idx.size(); std::vector<double> sums(d.classes.size(), 0.0); std::vector<std::size_t> cnt(d.classes.size(), 0);
    for (std::size_t s : idx) {
        std::vector<char> usable(d.classes.size(), 0); double best = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < d.classes.size(); ++c) if (std::isfinite(d.ms[s][c])) { usable[c] = 1; best = std::min(best, d.ms[s][c]); }
        int pick = -1;
        if (tree) pick = tree->pick(d.x[s], usable);
        else { double be = std::numeric_limits<double>::infinity(); for (std::size_t c = 0; c < d.classes.size(); ++c) if (usable[c] && d.est[s][c] < be) { be = d.est[s][c]; pick = static_cast<int>(c); } }   // the installed cost models' argmin
        if (pick < 0) for (std::size_t c = 0; c < d.classes.size(); ++c) if (usable[c]) { pick = static_cast<int>(c); break; }
        const double ms = d.ms[s][static_cast<std::size_t>(pick)];
        R.tree_ms += ms; R.oracle_ms += best; R.mean_ratio += (ms + o.floor_ms) / (best + o.floor_ms); R.exact += ms <= best * 1.0000001; R.within5 += (ms + o.floor_ms) <= 1.05 * (best + o.floor_ms);
        for (std::size_t c = 0; c < d.classes.size(); ++c) { sums[c] += std::isfinite(d.ms[s][c]) ? d.ms[s][c] : best * 10.0; cnt[c] += std::isfinite(d.ms[s][c]); }
    }
    if (R.n) { R.mean_ratio /= static_cast<double>(R.n); R.exact /= static_cast<double>(R.n); R.within5 /= static_cast<double>(R.n); }
    // the best single class (among those that ran on at least 90% of the samples)
    double bc = std::numeric_limits<double>::infinity();
    for (std::size_t c = 0; c < d.classes.size(); ++c) if (cnt[c] * 10 >= R.n * 9 && sums[c] < bc) { bc = sums[c]; R.constant = d.classes[c]; }
    R.const_ms = bc;
    return R;
}
TreeReport tree_cv(const TreeData& d, const meta::TreeParams& p, int folds, const TreeOptions& o) {
    std::map<std::string, int> fold; { std::vector<std::string> g; for (const auto& x : d.group) g.push_back(x); std::sort(g.begin(), g.end()); g.erase(std::unique(g.begin(), g.end()), g.end());
        std::mt19937 rng(12345); std::shuffle(g.begin(), g.end(), rng); for (std::size_t i = 0; i < g.size(); ++i) fold[g[i]] = static_cast<int>(i % static_cast<std::size_t>(folds)); }
    TreeReport tot;
    for (int f = 0; f < folds; ++f) {
        std::vector<std::size_t> tr, te; for (std::size_t s = 0; s < d.name.size(); ++s) (fold[d.group[s]] == f ? te : tr).push_back(s);
        if (tr.empty() || te.empty()) continue;
        const meta::RouteTree t = tree_train(d, tr, p, o); const TreeReport r = tree_eval(&t, d, te, o);
        tot.n += r.n; tot.tree_ms += r.tree_ms; tot.oracle_ms += r.oracle_ms; tot.mean_ratio += r.mean_ratio * static_cast<double>(r.n); tot.exact += r.exact * static_cast<double>(r.n); tot.within5 += r.within5 * static_cast<double>(r.n);
    }
    if (tot.n) { tot.mean_ratio /= static_cast<double>(tot.n); tot.exact /= static_cast<double>(tot.n); tot.within5 /= static_cast<double>(tot.n); }
    return tot;
}
}  // namespace logds::AGREE::coo::tune
