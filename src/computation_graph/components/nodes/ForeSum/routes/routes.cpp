#include "logds/AGREE/sync.hpp"
#include <stdexcept>
#include <atomic>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation_ids.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gateway.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/gbm.hpp"
#include "logds/AGREE/hw/machine.hpp"
#include <algorithm>
#include <chrono>
#include <cctype>
#include <sched.h>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include "logds/AGREE/hw/memory_budget.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/batched/batched.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/canon.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/learned_prior.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/case_features.hpp"
#include <cstring>
#include <unistd.h>
namespace { const double kPageBytes = sysconf(_SC_PAGESIZE) > 0 ? static_cast<double>(sysconf(_SC_PAGESIZE)) : 4096.0; constexpr double kHugeBytes = 2.0 * 1024 * 1024; }   // initialised before main: a plain load on the decision path
namespace logds::AGREE::coo::routes { namespace { thread_local const Coo* g_pat = nullptr; thread_local int g_phase = 0, g_phase_default = 0; thread_local bool g_pinned = true, g_stream = false; } }
namespace logds::AGREE::coo::routes {
namespace {
struct FeatTable { logds::sync::Mutex mu; std::unordered_map<std::string, int> id; std::vector<std::string> name; };
FeatTable& ft() { static FeatTable t; return t; }
// Immutable id-sorted view of the registered routes, republished (never edited) by register_route: readers on the decision path binary-search it with one atomic load, no lock.
struct IdSnap { std::vector<std::pair<std::uint64_t, Route*>> v; };
struct OrdSnap { std::vector<Route*> v; std::array<std::vector<std::uint32_t>, kEqDeclared + 1> by_eq; };   // the same routes in registration order
struct Reg { logds::sync::Mutex mu; std::vector<std::unique_ptr<Route>> routes; std::map<std::string, double> params; std::atomic<const IdSnap*> snap{nullptr}; std::atomic<const OrdSnap*> ord{nullptr}; std::vector<std::unique_ptr<IdSnap>> retired; std::vector<std::unique_ptr<OrdSnap>> retired_ord; };
Reg& reg() { static Reg r; return r; }
const std::map<std::string, double>& base_defaults() {
    // conversion costs (ns): named, tunable (tune::measure_conversions refits them), persisted with the models
    static const std::map<std::string, double> d = {
        {"conv.dense_to_coo_cell", 0.35}, {"conv.dense_to_coo_nnz", 4.0},      // scan of the dense image + emit of each non-zero
        {"conv.coo_to_dense_cell", 0.43}, {"conv.coo_to_dense_nnz", 2.0},      // zero / first touch of the image + scatter
        {"conv.rs_to_dense_cell", 0.43}, {"conv.rs_to_dense_stored", 0.3},
        {"conv.rs_to_coo_stored", 2.5},
        {"allow_mirror", 0.0}, {"routes.canon", 1.0}, {"routes.canon_legacy", 1.0}, {"routes.tape", 1.0}, {"routes.mask_ns_cell", 0.3}, {"routes.prior", 0.0}, {"routes.tree", 1.0}, {"routes.gate", 1.0}, {"routes.experts", 1.0}, {"experts.lambda", 1.0}, {"experts.min_ok", 0.5}, {"routes.student", 1.0}, {"routes.fast", 1.0}, {"routes.features", 1.0}, {"experts.topk", 1.0}, {"experts.router", 0.0}, {"experts.gbm", 0.0}, {"experts.kmax", 3.0}, {"experts.small_dflops", 1e6}, {"experts.veto_m", -0.1028}, {"routes.gate_verify", 0.0}, {"rank.risk", 0.0}, {"threads.max", 0.0}, {"mem.near", 0.6}, {"mem.k", 3.0}, {"mem.beta", 1.0}, {"range.slack", 4.0}, {"routes.explore_unreliable", 1.0}, {"routes.gateway", 1.0}, {"routes.min_work", 3e5}, {"rule.planner_density", 0.05}, {"routes.overhead_ms", 0.06}, {"llc_cells", 8e6}, {"hp4_us", 2.2}, {"hp2_us", 500.0},                                                  // 1: routes that need a dense mirror of a sparse operand may build it
    };
    return d;
}
// the defaults, with the machine constants from the machine configuration file (machine.hpp) - never from a models file
const std::map<std::string, double>& param_defaults() {
    static const std::map<std::string, double> d = [] {
        auto m = base_defaults(); const machine::Machine& mc = machine::current();
        m["llc_cells"] = mc.llc_cells; m["hp4_us"] = mc.hp4_us; m["hp2_us"] = mc.hp2_us; m["routes.min_dflops"] = mc.min_dflops; return m; }();
    return d;
}
}  // namespace

int feature_id(std::string_view name) {
    FeatTable& t = ft();
    logds::sync::Guard<logds::sync::Mutex> lk(t.mu);
    const std::string k(name);
    const auto it = t.id.find(k);
    if (it != t.id.end()) return it->second;
    const int id = static_cast<int>(t.name.size());
    if (id >= kMaxFeat) throw std::length_error("routes: too many features (kMaxFeat)");
    t.id[k] = id; t.name.push_back(k);
    return id;
}
int feature_id_if(std::string_view name) { FeatTable& t = ft(); logds::sync::Guard<logds::sync::Mutex> lk(t.mu); const auto it = t.id.find(std::string(name)); return it == t.id.end() ? -1 : it->second; }
const std::string& feature_name(int id) { FeatTable& t = ft(); logds::sync::Guard<logds::sync::Mutex> lk(t.mu); return t.name.at(static_cast<std::size_t>(id)); }
int feature_count() { FeatTable& t = ft(); logds::sync::Guard<logds::sync::Mutex> lk(t.mu); return static_cast<int>(t.name.size()); }

void Model::compile() {
    ids.clear();
    for (const std::string& t : terms) {
        std::vector<int> v;
        std::size_t p = 0;
        while (p <= t.size()) {
            const auto q = t.find('*', p);
            const std::string f = t.substr(p, q == std::string::npos ? q : q - p);
            if (!f.empty() && f != "1") v.push_back(feature_id(f));
            if (q == std::string::npos) break;
            p = q + 1;
        }
        ids.push_back(std::move(v));
    }
    if (coef.size() < terms.size()) coef.resize(terms.size(), 0.0);
}
double Model::eval(const Feat& f) const {
    double s = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) { double p = coef[i]; for (int id : ids[i]) p *= f.v[id]; s += p; }
    return s;
}
std::string Model::describe() const {
    std::string s;
    for (std::size_t i = 0; i < terms.size(); ++i) { if (coef[i] == 0.0) continue; char b[48]; std::snprintf(b, sizeof b, "%.4g", coef[i]); if (!s.empty()) s += " + "; s += b; if (terms[i] != "1") s += "*" + terms[i]; }
    return s.empty() ? "0" : s;
}
// touch = ms to first-touch the pages a lazily-zeroed dense result writes: min over 4 KiB pages (hp4_us each) and 2 MiB huge pages (hp2_us each), the choice batched::prefer_huge makes
struct HeaderNums { double dflops = 1, anumel = 0, out_cells = 1; bool summed = false; };
// header-only numbers of the query from the compiled equation (label ids, no text, no map, no allocation): dense flops = product of the label extents, anumel = sum of operand numels, out_cells = product over the kept labels
static HeaderNums header_nums(const Equation& E, const std::vector<Arg>& args) {
    double ext[kEqMaxLabels]; const int nl = std::min<int>(E.nlab, kEqMaxLabels); for (int l = 0; l < nl; ++l) ext[l] = 0;
    HeaderNums h; const std::size_t n = std::min<std::size_t>(args.size(), E.nin);
    for (std::size_t k = 0; k < n; ++k) {
        const Dims& d = args[k].sparse ? args[k].sparse->dims : args[k].dense_dims; double nn = 1;
        for (std::size_t a = 0; a < d.size() && a < E.rank[k]; ++a) { const int l = E.lab[k][a]; const double e = static_cast<double>(d[a]); if (l < nl && e > ext[l]) ext[l] = e; nn *= e; }
        h.anumel += nn;
    }
    for (int l = 0; l < nl; ++l) if (ext[l] > 0) { h.dflops *= ext[l]; if (E.kept(l)) h.out_cells *= ext[l]; else h.summed = true; }
    return h;
}
bool output_dims(const Equation& E, const std::vector<Arg>& args, Dims& od) {   // extents of the output labels (the same label bookkeeping as header_nums); false when a label has no extent
    double ext[kEqMaxLabels]; const int nl = std::min<int>(E.nlab, kEqMaxLabels); for (int l = 0; l < nl; ++l) ext[l] = 0;
    const std::size_t n = std::min<std::size_t>(args.size(), E.nin);
    for (std::size_t k = 0; k < n; ++k) { const Dims& d = args[k].sparse ? args[k].sparse->dims : args[k].dense_dims; for (std::size_t a = 0; a < d.size() && a < E.rank[k]; ++a) { const int l = E.lab[k][a]; if (l < nl && static_cast<double>(d[a]) > ext[l]) ext[l] = static_cast<double>(d[a]); } }
    od.clear();
    for (int i = 0; i < E.nout; ++i) { const int l = E.out[static_cast<std::size_t>(i)]; if (l >= nl || ext[l] <= 0) return false; od.push_back(static_cast<std::int64_t>(ext[l])); }
    return true;
}
void header_features(const Equation& E, const std::vector<Arg>& args, Feat& f) {
    static const int id_f = feature_id("dflops"), id_a = feature_id("anumel");
    const HeaderNums hn = header_nums(E, args); const double fl = hn.dflops, anumel = hn.anumel;
    f.v[id_f] = fl; f.v[id_a] = anumel; static const int id_b = feature_id("bwd"); f.v[id_b] = static_cast<double>(g_phase);
    // structural features of the case shared by every model: operand kinds, pattern-restricted output, how the operands are bound, streamed delivery
    static const int id_nsp = feature_id("nsp"), id_nde = feature_id("nde"), id_opat = feature_id("opat"), id_pin = feature_id("pin"), id_strm = feature_id("strm");
    int nsp = 0; for (const Arg& x : args) if (x.sparse || x.nc_sparse) ++nsp;
    f.v[id_nsp] = nsp; f.v[id_nde] = static_cast<double>(args.size()) - nsp; f.v[id_opat] = g_pat ? 1.0 : 0.0; f.v[id_pin] = g_pinned ? 1.0 : 0.0; f.v[id_strm] = g_stream ? 1.0 : 0.0;
}
int max_threads() {
    const int p = static_cast<int>(param("threads.max")); if (p > 0) return p;
    cpu_set_t set; CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) { const int n = CPU_COUNT(&set); if (n > 0) return n; }
    return std::max(1u, std::thread::hardware_concurrency());
}
static thread_local int g_threads = 1;
int current_threads() { return g_threads; }
bool run_at_threads(const Route& r, const Equation& E, const std::vector<Arg>& a, Output& o, int T) { g_threads = std::max(1, T); const bool ok = r.run(E, a, o); g_threads = 1; return ok; }
static std::atomic<std::uint64_t> g_param_version{1};   // bumped by every set_param: hot paths cache the values they read
RouteKey parse_route(std::string_view text) {
    if (text.empty()) return 0;
    const auto at = text.find('@'); const std::string_view name = text.substr(0, at); int t = 1; bool perm = false;
    for (std::size_t p = at; p != std::string_view::npos;) {
        const std::size_t q = text.find('@', p + 1); const std::string_view tok = text.substr(p + 1, q == std::string_view::npos ? std::string_view::npos : q - p - 1);
        if (tok == "perm") perm = true; else if (!tok.empty() && std::isdigit(static_cast<unsigned char>(tok[0]))) t = std::max(1, std::atoi(std::string(tok).c_str()));
        p = q;
    }
    return make_route_key(alg_id(name), t, perm);
}
std::string route_name(RouteKey k, bool always_threads) {
    if (k == 0) return "";
    const Route* r = find_route_by_id(key_id(k)); std::string n = r ? r->name : "?" + std::to_string(key_id(k));
    if (always_threads || key_threads(k) > 1) n += "@" + std::to_string(key_threads(k));
    if (key_perm(k)) n += "@perm";
    return n;
}
bool route_is_legacy(RouteKey k) { const Route* r = find_route_by_id(key_id(k)); return r && r->legacy; }
const char* to_string(Basis b) {
    switch (b) { case Basis::Model: return "model"; case Basis::Measured: return "measured"; case Basis::Neighbour: return "neighbour"; case Basis::Envelope: return "envelope"; case Basis::Extrapolated: return "extrapolated";
                 case Basis::Prior: return "prior"; case Basis::Tree: return "tree"; case Basis::Expert: return "expert"; case Basis::Student: return "student"; }
    return "?";
}
void finalize(Feat& f) {
    static const int ithr = feature_id("thr"), iinv = feature_id("inv_thr"), ipar = feature_id("par");
    if (f.v[ithr] < 1) f.v[ithr] = 1;
    f.v[iinv] = 1.0 / f.v[ithr]; f.v[ipar] = f.v[ithr] > 1 ? 1.0 : 0.0;
    static const int ic = feature_id("out_cells"), ifar = feature_id("out_far"), ip4 = feature_id("P4"), ih2 = feature_id("H2"), it = feature_id("touch");
    thread_local std::uint64_t ver = 0; thread_local double llc = 0, hp4 = 0, hp2 = 0;
    if (const std::uint64_t cur = g_param_version.load(std::memory_order_acquire); cur != ver) { llc = param("llc_cells"); hp4 = param("hp4_us"); hp2 = param("hp2_us"); ver = cur; }
    f.v[ifar] = std::max(0.0, f.v[ic] - llc);
    if (f.v[ip4] > 0) f.v[it] = std::min(f.v[ip4] * hp4, f.v[ih2] * hp2) * 1e-3;
}
double llc_cells_cached() { thread_local std::uint64_t ver = 0; thread_local double llc = 0; if (const std::uint64_t cur = g_param_version.load(std::memory_order_acquire); cur != ver) { llc = param("llc_cells"); ver = cur; } return llc; }
void derive(std::map<std::string, double>& f) {
    { double t = f.count("thr") ? f["thr"] : 1.0; if (t < 1) t = 1; f["thr"] = t; f["inv_thr"] = 1.0 / t; f["par"] = t > 1 ? 1.0 : 0.0; }
    const auto it = f.find("out_cells"); if (it != f.end()) f["out_far"] = std::max(0.0, it->second - param("llc_cells"));
    if (f.count("P4") && f.count("H2")) f["touch"] = std::min(f["P4"] * param("hp4_us"), f["H2"] * param("hp2_us")) * 1e-3;
}
Model make_model(std::vector<std::pair<std::string, double>> tc) {
    Model m;
    for (auto& [t, c] : tc) { m.terms.push_back(t); m.coef.push_back(c); }
    m.compile();
    return m;
}

const char* format_name(Format f) { switch (f) { case Format::Dense: return "dense"; case Format::Coo: return "coo"; case Format::RowSparse: return "rowsparse"; default: return "any"; } }
bool parse_format(std::string_view n, Format& f) {
    std::string l(n); for (char& c : l) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (l == "any" || l.empty()) f = Format::Any; else if (l == "dense") f = Format::Dense; else if (l == "coo") f = Format::Coo; else if (l == "rowsparse") f = Format::RowSparse; else return false;
    return true;
}
void Output::convert(Format to) {
    if (to == Format::Any || to == format) return;
    std::size_t cells = 1; for (auto d : dims) cells *= static_cast<std::size_t>(d);
    if (to == Format::Dense) {
        FloatBuf b;
        if (format == Format::RowSparse) {   // lazily zeroed (huge pages when most of the buffer is touched anyway), then only the stored rows are written
            const double rws = static_cast<double>(rs.rows()), tl = static_cast<double>(std::max<std::int64_t>(1, rs.tail));
            b = FloatBuf::zeroed(cells, batched::prefer_huge(rws, static_cast<double>(cells) / tl, tl));
            rs.scatter_into_zeroed(b.data());
        } else if (cells >= (std::size_t{1} << 18)) {   // a large dense target: lazily zeroed pages (calloc / mmap, like numpy.zeros), only the pages the stored entries touch are ever faulted
            const double nn = static_cast<double>(coo.key.size());
            b = FloatBuf::zeroed(cells, batched::prefer_huge(nn, static_cast<double>(cells), 1.0));
            coo.scatter_into_zeroed(b.data());
        } else { b = FloatBuf::uninitialised(cells); coo.to_dense(b.data()); }
        dense = std::move(b); coo = Coo(); rs = RowSparse();
    } else if (to == Format::Coo) {
        if (format == Format::Dense) coo = Coo::from_dense(dense.data(), dims);
        else if (format == Format::RowSparse) coo = rs.to_coo();
        dense = FloatBuf(); rs = RowSparse();
    } else throw std::invalid_argument("Output::convert: RowSparse is not a conversion target");
    format = to;
}
double conversion_ms(Format from, Format to, double cells, double stored, double rows) {
    if (to == Format::Any || from == to) return 0.0;
    auto P = [](const char* n) { return param(n); };
    double ns = 0;
    if (from == Format::Dense && to == Format::Coo) ns = P("conv.dense_to_coo_cell") * cells + P("conv.dense_to_coo_nnz") * stored;
    else if (from == Format::Coo && to == Format::Dense) ns = P("conv.coo_to_dense_cell") * cells + P("conv.coo_to_dense_nnz") * stored;
    else if (from == Format::RowSparse && to == Format::Dense) {   // lazily-zeroed target: only the pages the stored rows touch are faulted (4 KiB or 2 MiB pages, whichever is cheaper) + the row copies
        const double Pg = std::max(1.0, cells * 4.0 / kPageBytes), Hg = std::max(1.0, Pg / (kHugeBytes / kPageBytes)), r = rows > 0 ? rows : stored / 16.0;      // base page = the OS page size (4 KiB x86, 16/64 KiB on some ARM64), huge page 2 MiB
        const double touch_ms = std::min(Pg * (1.0 - std::exp(-r / Pg)) * param("hp4_us"), Hg * (1.0 - std::exp(-r / Hg)) * param("hp2_us")) * 1e-3;
        return touch_ms + P("conv.rs_to_dense_stored") * stored * 1e-6;
    }
    else if (from == Format::RowSparse && to == Format::Coo) ns = P("conv.rs_to_coo_stored") * stored;
    else return 1e30;   // nothing converts into RowSparse
    return ns * 1e-6;
}

double param(std::string_view name) {
    Reg& r = reg(); logds::sync::Guard<logds::sync::Mutex> lk(r.mu);
    const std::string k(name);
    const auto it = r.params.find(k);
    if (it != r.params.end()) return it->second;
    const auto d = param_defaults().find(k);
    return d == param_defaults().end() ? 0.0 : d->second;
}
// g_param_version (declared above) is bumped by every set_param: hot paths cache the values they read
void set_param(std::string_view name, double v) { Reg& r = reg(); { logds::sync::Guard<logds::sync::Mutex> lk(r.mu); r.params[std::string(name)] = v; } g_param_version.fetch_add(1, std::memory_order_release); }
std::map<std::string, double> all_params() { Reg& r = reg(); logds::sync::Guard<logds::sync::Mutex> lk(r.mu); auto m = param_defaults(); for (auto& [k, v] : r.params) m[k] = v; return m; }

void register_route(Route rt) {
    if (!rt.exploits_pattern && rt.run) { auto inner = rt.run; rt.run = [inner](const Equation& E, const std::vector<Arg>& a, Output& o) { if (!inner(E, a, o)) return false; if (g_pat) { if (o.format != Format::Dense && o.dims.size() != g_pat->dims.size()) return false; apply_pattern_mask(o); if (o.dims != g_pat->dims) return false; } return true; }; }
    rt.model.compile();
    if (std::find(rt.library.begin(), rt.library.end(), "out_far") == rt.library.end()) rt.library.push_back("out_far");
    rt.id = alg_id(rt.name); rt.xfam = experts::expert_family_id(rt.name); rt.legacy = rt.name.rfind("legacy.", 0) == 0; rt.tspmm = rt.name.rfind("tspmm.", 0) == 0; rt.planner = rt.name.rfind("plan.", 0) == 0;   // name -> number conversions happen here, once
    rt.probe_id = rt.probe_key.empty() ? 0 : experts::id52(rt.probe_key);
    Reg& r = reg(); logds::sync::Guard<logds::sync::Mutex> lk(r.mu);
    for (auto& p : r.routes) if (p->id == rt.id && p->name != rt.name) throw std::logic_error("routes: algorithm id clash between '" + p->name + "' and '" + rt.name + "'");
    bool replaced = false;
    for (std::size_t i = 0; i < r.routes.size(); ++i) if (r.routes[i]->name == rt.name) { rt.index = static_cast<std::uint32_t>(i); *r.routes[i] = std::move(rt); replaced = true; break; }   // the pointer and the position stay
    if (replaced) return;
    rt.index = static_cast<std::uint32_t>(r.routes.size());
    r.routes.push_back(std::make_unique<Route>(std::move(rt)));
    { auto on = std::make_unique<OrdSnap>(); for (auto& p : r.routes) on->v.push_back(p.get());
      for (std::uint32_t c = 1; c <= kEqDeclared; ++c) for (std::uint32_t i = 0; i < on->v.size(); ++i) if (route_admits_equation(*on->v[i], c)) on->by_eq[c].push_back(i);   // the kernel index: the bucket of every declared equation, in registration order
      r.ord.store(on.get(), std::memory_order_release); r.retired_ord.push_back(std::move(on)); }
    auto sn = std::make_unique<IdSnap>(); for (auto& p : r.routes) sn->v.emplace_back(p->id, p.get());
    std::sort(sn->v.begin(), sn->v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    r.snap.store(sn.get(), std::memory_order_release); r.retired.push_back(std::move(sn));   // old snapshots stay alive: a concurrent reader never dangles
}
bool route_admits_equation(const Route& r, std::uint32_t cid) { return r.any_eq || (cid < 32 && ((r.eq_mask >> cid) & 1u)); }
static std::atomic<bool> g_eq_index{true};
void set_equation_index(bool on) { g_eq_index.store(on, std::memory_order_relaxed); }
bool equation_index_enabled() { return g_eq_index.load(std::memory_order_relaxed); }
const std::vector<std::uint32_t>* eq_candidates(const Equation& E) {
    if (!g_eq_index.load(std::memory_order_relaxed)) return nullptr;
    const std::uint32_t c = E.cid; if (c == 0 || c > kEqDeclared) return nullptr;
    const OrdSnap* o = reg().ord.load(std::memory_order_acquire); return o ? &o->by_eq[c] : nullptr;
}
const std::vector<Route*>& route_order() { static const std::vector<Route*> none; const OrdSnap* o = reg().ord.load(std::memory_order_acquire); return o ? o->v : none; }
Route* find_route_by_id(std::uint64_t id) {
    const IdSnap* sn = reg().snap.load(std::memory_order_acquire); if (!sn) return nullptr;
    const auto it = std::lower_bound(sn->v.begin(), sn->v.end(), id, [](const auto& a, std::uint64_t k) { return a.first < k; });
    return it != sn->v.end() && it->first == id ? it->second : nullptr;
}
Route* find_route(std::string_view name) {
    Reg& r = reg(); logds::sync::Guard<logds::sync::Mutex> lk(r.mu);
    for (auto& p : r.routes) if (p->name == name) return p.get();
    return nullptr;
}
std::vector<std::string> route_names() { Reg& r = reg(); logds::sync::Guard<logds::sync::Mutex> lk(r.mu); std::vector<std::string> v; for (auto& p : r.routes) v.push_back(p->name); return v; }
void set_model(std::string_view route, Model m) { m.compile(); if (Route* r = find_route(route)) r->model = std::move(m); }
void set_range(std::string_view route, std::string_view feature, double lo, double hi) {
    Route* r = find_route(route); if (!r) return;
    const int id = feature_id(feature);
    for (auto& g : r->range) if (g.id == id) { g.lo = lo; g.hi = hi; return; }
    r->range.push_back({id, lo, hi});
}
bool in_range(const Route& r, const Feat& f) {
    const double sl = std::max(1.0, param("range.slack"));
    for (const auto& g : r.range) { const double v = f.v[g.id]; if (v > g.hi * sl) return false; if (v > 0 && g.lo > 0 && v < g.lo / sl) return false; }
    return true;
}
void set_into_model(std::string_view route, Format want, Model m) { m.compile(); if (Route* r = find_route(route)) { if (want == Format::Any || want == r->native) return; r->into[want] = std::move(m); } }
double delivery_ms(const Route& r, Format want, const Feat& f, double* conversion) {
    static const int ic = feature_id("out_cells"), is = feature_id("out_stored"), ir = feature_id("out_rows");
    if (want != Format::Any && want != r.native) { const auto it = r.into.find(want); if (it != r.into.end()) { if (conversion) *conversion = 0; return it->second.eval(f); } }
    const double conv = conversion_ms(r.native, want, f.v[ic], f.v[is], f.v[ir]);
    if (conversion) *conversion = conv;
    return r.model.eval(f);
}

double header_work(const std::vector<Arg>& args) {
    double w = 0;
    for (const Arg& a : args) {
        if (a.sparse) w += static_cast<double>(a.sparse->nnz());
        else if (a.dense) { double n = 1; for (auto d : a.dense_dims) n *= static_cast<double>(d); w += n; }
    }
    return w;
}
using experts::QClass;   // gateway.hpp
// the structure class of a query, from the compiled equation only (label masks, no text): decides which default-path cost the size threshold refers to
static QClass query_class(const Equation& E) { return coo::eq_class(E); }   // the table of the declared equations (equation_ids.hpp), the rule (qclass.hpp) for the rest
struct Cutoffs { bool by_class = true; double min_work = 0, min_out = 0, min_dflops = 0; double thr[static_cast<std::size_t>(QClass::kCount)] = {}; };
static const Cutoffs& cutoffs() {
    thread_local std::uint64_t ver = 0; thread_local Cutoffs c;
    if (const std::uint64_t cur = g_param_version.load(std::memory_order_acquire); cur != ver) {
        c.by_class = param("routes.by_class") != 0; c.min_work = param("routes.min_work"); c.min_out = param("routes.min_out_cells"); c.min_dflops = param("routes.min_dflops");
        c.thr[static_cast<std::size_t>(QClass::Outer)] = param("routes.thr.outer"); c.thr[static_cast<std::size_t>(QClass::Batched)] = param("routes.thr.batched");
        c.thr[static_cast<std::size_t>(QClass::Chain3)] = param("routes.thr.chain3"); c.thr[static_cast<std::size_t>(QClass::Star)] = param("routes.thr.star"); c.thr[static_cast<std::size_t>(QClass::Triangle)] = param("routes.thr.triangle");
        ver = cur;
    }
    return c;
}
// the decision's own parameters, read once per param version (thread-local copy): no mutex, no string, no map on the hot path
struct DecParams { double router, gbm, kmax, small_dflops, veto_m; double fast, gate, features, experts, student, prior, gate_verify, topk, lambda, min_ok, tree, risk, planner_density, explore_unreliable, canon, canon_legacy, tape, mask_ns_cell, gateway; };
static const DecParams& dp() {
    thread_local std::uint64_t ver = ~0ull; thread_local DecParams d{};
    if (const std::uint64_t cur = g_param_version.load(std::memory_order_acquire); cur != ver) {
        d.fast = param("routes.fast");
        d.gate = param("routes.gate");
        d.features = param("routes.features");
        d.experts = param("routes.experts");
        d.student = param("routes.student");
        d.prior = param("routes.prior");
        d.gate_verify = param("routes.gate_verify");
        d.topk = param("experts.topk"); d.router = param("experts.router"); d.gbm = param("experts.gbm"); d.kmax = param("experts.kmax"); d.small_dflops = param("experts.small_dflops"); d.veto_m = param("experts.veto_m");
        d.lambda = param("experts.lambda");
        d.min_ok = param("experts.min_ok");
        d.tree = param("routes.tree");
        d.risk = param("rank.risk");
        d.planner_density = param("rule.planner_density");
        d.explore_unreliable = param("routes.explore_unreliable");
        d.canon = param("routes.canon");
        d.canon_legacy = param("routes.canon_legacy"); d.tape = param("routes.tape");
        d.mask_ns_cell = param("routes.mask_ns_cell");
        d.gateway = param("routes.gateway");
        ver = cur;
    }
    return d;
}
double gate_work(const Equation& E, const std::vector<Arg>& args) {
    const double w = header_work(args);
    if (header_nums(E, args).summed) return w;   // a summed label: the inputs size the work
    double prod = 1; for (const Arg& a : args) prod *= a.sparse ? static_cast<double>(a.sparse->nnz()) : [&] { double n = 1; for (auto d : a.dense_dims) n *= static_cast<double>(d); return n; }();
    return std::max(w, prod);
}
namespace {
struct Fb { double ms = 0; int n = 0; };
// Feedback (measured times of the queries this thread ran) is per thread: the decision path reads and writes it without a lock. Auto nodes run one query at a time per thread; what another thread measured is not shared.
struct FbState { std::unordered_map<std::uint64_t, Fb> m; std::unordered_map<std::uint64_t, int> calls; std::unordered_set<std::uint64_t> queries; };   // queries: the query keys with any feedback (the fast path of choose needs none)
FbState& fb() { thread_local FbState s; return s; }
std::atomic<bool> g_cold{false};
std::string g_force;   // process-wide forced route name (benchmarks / dataset collection): applied by run_routed when the request names none
std::uint64_t mix(std::uint64_t h, std::uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); return h; }
std::uint64_t equation_hash(const Equation& E) { std::uint64_t h = 1469598103934665603ull; h = mix(h, E.nin); h = mix(h, E.nout); for (std::size_t q = 0; q < E.nin && q < E.rank.size(); ++q) { h = mix(h, 0x100 + E.rank[q]); for (std::size_t a = 0; a < E.rank[q]; ++a) h = mix(h, E.lab[q][a]); } for (std::size_t a = 0; a < E.nout && a < E.out.size(); ++a) h = mix(h, 0x200 + E.out[a]); return h; }   // structure as numbers (no text)
bool fb_get(std::uint64_t q, std::uint64_t route, double& ms) { if (g_cold.load()) return false; FbState& s = fb(); const auto it = s.m.find(mix(q, route)); if (it == s.m.end() || it->second.n < 2) return false; ms = it->second.ms; return true; }
}  // namespace
int current_default_phase() { return g_phase_default; }
PhaseScope::PhaseScope(int phase) : prev(g_phase_default) { g_phase_default = phase; }
PhaseScope::~PhaseScope() { g_phase_default = prev; }
RequestScope::RequestScope(const Coo* pattern, int phase) : prev_pat(g_pat), prev_phase(g_phase) { g_pat = pattern; g_phase = phase >= 0 ? phase : g_phase_default; }
BindScope::BindScope(bool pinned, bool stream) : prev_pinned(g_pinned), prev_stream(g_stream) { g_pinned = pinned; g_stream = stream; }
BindScope::~BindScope() { g_pinned = prev_pinned; g_stream = prev_stream; }
bool request_pinned() { return g_pinned; }
bool request_stream() { return g_stream; }
RequestScope::~RequestScope() { g_pat = prev_pat; g_phase = prev_phase; }
const Coo* request_pattern() { return g_pat; }
int request_phase() { return g_phase; }
void apply_pattern_mask(Output& o) {
    if (!g_pat) return;
    o.convert(Format::Dense);
    float* d = o.dense.data(); const std::size_t n = o.dense.size(), m = g_pat->nnz();
    std::vector<float> keep(m); std::vector<std::uint64_t> at(m);
    for (std::size_t e = 0; e < m; ++e) { at[e] = g_pat->original_key(e); keep[e] = at[e] < n ? d[at[e]] : 0.f; }
    std::memset(d, 0, n * sizeof(float));
    for (std::size_t e = 0; e < m; ++e) if (at[e] < n) d[at[e]] = keep[e];
}
std::uint64_t query_key(const Equation& E, const std::vector<Arg>& args, Format want) {
    std::uint64_t h = mix(0x1234, E.id ? E.id : equation_hash(E));
    for (const Arg& a : args) {
        if (a.sparse) { h = mix(h, a.sparse->pattern_hash()); h = mix(h, a.sparse->nnz()); }
        else { for (auto d : a.dense_dims) h = mix(h, static_cast<std::uint64_t>(d)); h = mix(h, 77); }
    }
    if (g_phase) h = mix(h, 0xB0B);                       // a backward einsum is a different case from the same string in the forward pass
    if (g_pat) { h = mix(h, g_pat->pattern_hash()); h = mix(h, 0x9A77); }
    return mix(h, static_cast<std::uint64_t>(want));
}
void record(std::uint64_t q, RouteKey route, double ms) {
    if (g_cold.load()) return;
    FbState& s = fb();
    s.queries.insert(q); Fb& f = s.m[mix(q, route)];
    if (f.n == 0) { f.ms = ms; f.n = 1; }                 // the first run is cold (statistics, page faults): kept only as a placeholder
    else if (f.n == 1) { f.ms = ms; f.n = 2; }            // the second run replaces it
    else { f.ms = 0.5 * f.ms + 0.5 * ms; ++f.n; }         // EMA of warm runs
}
void set_force_route(const std::string& name) { g_force = name; }
void set_cold(bool on) { g_cold.store(on); }
bool cold() { return g_cold.load(); }
void clear_feedback() { FbState& s = fb(); s.m.clear(); s.calls.clear(); s.queries.clear(); }
bool has_feedback(std::uint64_t q) { FbState& s = fb(); return s.queries.count(q) != 0; }
std::size_t feedback_size() { FbState& s = fb(); return s.m.size(); }

// ---- plan memory ------------------------------------------------------------------------------------------------------------------------------
namespace {
struct MemState { logds::sync::Mutex mu; std::vector<MemEntry> v; };
MemState& mem() { static MemState s; return s; }
struct Cls { int ops = 0, sparse = 0, batch = 0, contracted = 0, freeidx = 0, out = 0; };
Cls classify_sig_raw(const std::string& sig) {
    Cls c; const auto bar = sig.find('|'); const std::string eq = sig.substr(0, bar), roles = bar == std::string::npos ? "" : sig.substr(bar + 1);
    for (char r : roles) { ++c.ops; if (r == 'S') ++c.sparse; }
    const auto arrow = eq.find("->"); const std::string in = eq.substr(0, arrow), out = arrow == std::string::npos ? "" : eq.substr(arrow + 2);
    c.out = static_cast<int>(out.size());
    std::map<char, int> cnt; std::size_t p = 0;
    while (p <= in.size()) { const auto q = in.find(',', p); const std::string t = in.substr(p, q == std::string::npos ? q : q - p); std::set<char> u(t.begin(), t.end()); for (char ch : u) ++cnt[ch]; if (q == std::string::npos) break; p = q + 1; }
    for (auto& [ch, n] : cnt) { const bool inout = out.find(ch) != std::string::npos; if (!inout) ++c.contracted; else if (n >= 2) ++c.batch; else ++c.freeidx; }
    return c;
}
Cls classify_sig(const std::string& sig) {   // memoised: the plan memory holds a few hundred signatures and the neighbour search classified each of them for every candidate
    static thread_local std::unordered_map<std::string, Cls> memo;
    const auto it = memo.find(sig); if (it != memo.end()) return it->second;
    if (memo.size() > 4096) memo.clear();
    return memo.emplace(sig, classify_sig_raw(sig)).first->second;
}
}  // namespace
std::string plan_signature(const Equation& E, const std::vector<Arg>& args) {
    const std::string t(E.text.data(), E.text_len); std::map<char, char> ren; std::string o; char next = 'a';
    for (char ch : t) { if (std::isalpha(static_cast<unsigned char>(ch))) { auto it = ren.find(ch); if (it == ren.end()) it = ren.emplace(ch, next++).first; o += it->second; } else if (ch != ' ') o += ch; }
    o += '|'; for (const Arg& a : args) o += a.sparse ? 'S' : 'D';
    return o;
}
double signature_distance(const std::string& a, const std::string& b) {
    if (a == b) return 0.0;
    const Cls x = classify_sig(a), y = classify_sig(b);
    return 0.1 + 0.15 * (std::abs(x.ops - y.ops) + std::abs(x.sparse - y.sparse) + std::abs(x.batch - y.batch) + std::abs(x.contracted - y.contracted) + std::abs(x.freeidx - y.freeidx) + std::abs(x.out - y.out));
}
MemEntry make_mem_entry(const std::string& name, const Equation& E, const std::vector<Arg>& args, double out_cells, std::map<RouteKey, double> ms) {
    MemEntry e; e.name = name; e.sig = plan_signature(E, args); e.ms = std::move(ms);
    double nnz = 0, numel = 0; for (const Arg& a : args) if (a.sparse) { nnz += static_cast<double>(a.sparse->nnz()); double n = 1; for (auto d : a.sparse->dims) n *= static_cast<double>(d); numel += n; }
    e.lw = std::log10(1.0 + header_work(args)); e.lc = std::log10(1.0 + out_cells); e.ld = std::log10(std::max(1e-9, numel > 0 ? nnz / numel : 1.0));
    return e;
}
void add_memory(MemEntry e) { MemState& m = mem(); logds::sync::Guard<logds::sync::Mutex> lk(m.mu); for (auto& x : m.v) if (x.name == e.name) { x = std::move(e); return; } m.v.push_back(std::move(e)); }
void clear_memory() { MemState& m = mem(); logds::sync::Guard<logds::sync::Mutex> lk(m.mu); m.v.clear(); }
std::vector<MemEntry> memory_snapshot() { MemState& m = mem(); logds::sync::Guard<logds::sync::Mutex> lk(m.mu); return m.v; }
std::size_t memory_size() { MemState& m = mem(); logds::sync::Guard<logds::sync::Mutex> lk(m.mu); return m.v.size(); }
void remove_memory_like(const std::string& sig, const std::string& name) { MemState& m = mem(); logds::sync::Guard<logds::sync::Mutex> lk(m.mu); m.v.erase(std::remove_if(m.v.begin(), m.v.end(), [&](const MemEntry& e) { return e.name == name || e.sig == sig; }), m.v.end()); }
namespace {
// the model of a candidate is out of its training range: lean on the measured plans it resembles
void assimilate(const Equation& E, const std::vector<Arg>& args, std::vector<Candidate>& cs, double want_conv_unused) {
    (void)want_conv_unused;
    bool any = false; for (const Candidate& c : cs) if (!c.reliable && !c.measured && !(c.rp && c.rp->legacy)) { any = true; break; }
    if (!any) return;   // every model is inside its training range (the usual case): nothing to assimilate, and the memory is not even touched
    MemState& ms_ = mem(); logds::sync::Guard<logds::sync::Mutex> lk(ms_.mu);
    const std::vector<MemEntry>& M = ms_.v;
    if (M.empty()) return;
    static const int ic = feature_id("out_cells");
    double out_cells = 0; for (const Candidate& c : cs) out_cells = std::max(out_cells, c.feat.v[ic]);
    const MemEntry q = make_mem_entry("", E, args, out_cells, {});
    // the planner at this query (trusted): the reference of the envelope
    double plan_ms = 1e300; for (const Candidate& c : cs) if (c.rp && c.rp->legacy) plan_ms = std::min(plan_ms, c.predicted_ms + c.conversion_ms);
    const int K = std::max(1, static_cast<int>(param("mem.k"))); const double mem_near = param("mem.near"), mem_beta = param("mem.beta");
    for (Candidate& c : cs) {
        if (c.reliable || c.measured || (c.rp && c.rp->legacy)) continue;
        std::vector<std::pair<double, const MemEntry*>> nb;
        const RouteKey br = key_base(c.route);
        for (const MemEntry& e : M) { if (!e.ms.count(br)) continue; const double d = std::fabs(e.lw - q.lw) + std::fabs(e.lc - q.lc) + std::fabs(e.ld - q.ld) + signature_distance(e.sig, q.sig); nb.push_back({d, &e}); }
        if (nb.empty()) { c.basis = Basis::Extrapolated; continue; }
        std::sort(nb.begin(), nb.end(), [](auto& a, auto& b) { return a.first < b.first; });
        c.neighbour_dist = nb.front().first;
        if (nb.front().first <= mem_near) {   // a similar plan was measured: its time, scaled by work (median of the k nearest)
            std::vector<double> est;
            for (std::size_t i = 0; i < nb.size() && static_cast<int>(i) < K; ++i) { const MemEntry& e = *nb[i].second; est.push_back(e.ms.at(br) * std::pow(std::pow(10.0, q.lw - e.lw), mem_beta)); }
            std::sort(est.begin(), est.end());
            c.predicted_ms = est[est.size() / 2]; c.basis = Basis::Neighbour; c.reliable = true;
            continue;
        }
        // no near plan: min / mean / max of the route's time against the planner's over the family's measured plans
        std::vector<double> rr;
        for (const MemEntry& e : M) {
            if (!e.ms.count(br)) continue;
            double pl = 1e300; for (const auto& [n, t] : e.ms) if (route_is_legacy(n)) pl = std::min(pl, t);
            if (pl < 1e299 && pl > 0) rr.push_back(e.ms.at(br) / pl);
        }
        if (rr.empty()) { c.basis = Basis::Extrapolated; continue; }
        c.ratio_min = *std::min_element(rr.begin(), rr.end()); c.ratio_max = *std::max_element(rr.begin(), rr.end());
        double sum = 0; for (double r : rr) sum += r; c.ratio_mean = sum / static_cast<double>(rr.size());
        c.basis = Basis::Envelope;
        if (plan_ms < 1e299) { c.predicted_ms = plan_ms * c.ratio_mean - c.conversion_ms; if (c.predicted_ms < 0) c.predicted_ms = 0; }
        c.reliable = c.ratio_max <= 1.0;   // never lost to the planner on a plan of this family: trusted at its mean; otherwise it stays behind the planner and is explored early
    }
}
}  // namespace
namespace {
struct TreeHolder { logds::sync::Mutex mu; std::shared_ptr<const meta::RouteTree> t; };
TreeHolder& th() { static TreeHolder h; return h; }
}  // namespace
void set_route_tree(std::shared_ptr<const meta::RouteTree> t) { TreeHolder& h = th(); logds::sync::Guard<logds::sync::Mutex> lk(h.mu); h.t = std::move(t); }
std::shared_ptr<const meta::RouteTree> route_tree() { TreeHolder& h = th(); logds::sync::Guard<logds::sync::Mutex> lk(h.mu); return h.t; }
bool load_route_tree(const std::string& path, std::string* why) {
    try { auto t = std::make_shared<meta::RouteTree>(); t->load(path); set_route_tree(std::move(t)); return true; }
    catch (const std::exception& e) { if (why) *why = e.what(); return false; }
}
const experts::Model* expert_model() { return experts::DecisionModel::instance().experts(); }
const experts::Student* student_model(int bwd) { return experts::DecisionModel::instance().student(bwd); }
experts::LoadError load_experts(const std::string& path) { return experts::DecisionModel::instance().load_experts(path); }
experts::LoadError load_gbm(const std::string& path) { return experts::DecisionModel::instance().load_gbm(path); }
experts::LoadError load_student(const std::string& path, int bwd) { return experts::DecisionModel::instance().load_student(path, bwd); }
experts::LoadError load_gateway(const std::string& path, int bwd) { return experts::DecisionModel::instance().load_gateway(path, bwd); }
void clear_gateway(int bwd) { experts::DecisionModel::instance().clear_gateway(bwd); }
experts::LoadError init_decision_model(const std::string& e, const std::string& s) { return experts::DecisionModel::instance().init(e, s); }
void clear_experts() { experts::DecisionModel::instance().clear_experts(); }
void clear_student(int bwd) { experts::DecisionModel::instance().clear_student(bwd); }
std::vector<double> tree_row(const meta::RouteTree& t, const Equation& E, const std::vector<Arg>& args, Format want) {
    const CaseFeatures cf = case_features(E, args, true);
    std::vector<double> x(t.features.size(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < t.features.size(); ++i) {
        if (t.features[i] == "want") { x[i] = static_cast<double>(static_cast<int>(want)); continue; }
        const auto it = cf.find(t.features[i]); if (it != cf.end()) x[i] = it->second.v;
    }
    return x;
}
// ---- applicability gate -----------------------------------------------------------------------------------------------------------------------
// Whether a route applies to a query is a function of the query's STRUCTURE alone: the equation (labels renamed by first appearance), which operands are stored sparse, and the request (backward, output pattern).
// Verified on 4469 (route, signature) pairs of the measured table: none is mixed. So the probes are evaluated ONCE per signature and compiled into a bitmask over the registered routes; a decision tests a bit
// instead of calling the probe of a route that cannot apply. `routes.gate_verify` = 1 re-probes and counts the bits that disagree (gate_mismatches()).
namespace {
struct GateMask { std::size_t n = 0; std::vector<std::uint64_t> w; bool test(std::size_t i) const { return i < n && ((w[i >> 6] >> (i & 63)) & 1u); } };
std::atomic<std::uint64_t> g_gate_mismatch{0}, g_gate_hit{0}, g_gate_build{0};
// The structural signature of a query as a 128-bit number (two independent mixes of the same words): the equation as label ids (assigned by first appearance, so renaming-invariant), the operand roles, what the probes read about
// an operand besides its role (derived / ones / non-canonical-sparse flags, whether a dense buffer or the twin of a sparse one is there), and the request (backward, output pattern). No string, no allocation.
struct SigKey { std::uint64_t a = 0, b = 0; bool operator==(const SigKey& o) const { return a == o.a && b == o.b; } };
struct SigHash { std::size_t operator()(const SigKey& k) const { return static_cast<std::size_t>(k.a); } };
SigKey gate_key(const Equation& E, const std::vector<Arg>& args) {
    SigKey k{0x243F6A8885A308D3ull, 0x13198A2E03707344ull};
    auto put = [&k](std::uint64_t v) { k.a = mix(k.a, v); k.b = mix(k.b ^ 0xA4093822299F31D0ull, v * 0x9E3779B97F4A7C15ull + 1); };
    put(E.nin); put(E.nout); for (std::size_t q = 0; q < E.nin && q < E.rank.size(); ++q) { put(0x100 + E.rank[q]); for (std::size_t a = 0; a < E.rank[q]; ++a) put(E.lab[q][a]); }
    for (std::size_t a = 0; a < E.nout && a < E.out.size(); ++a) put(0x200 + E.out[a]);
    put(0x300 + args.size());
    for (const Arg& x : args) put(0x400 + (x.sparse ? 1 : 0) + (x.derived ? 2 : 0) + (x.ones ? 4 : 0) + (x.nc_sparse ? 8 : 0) + ((x.sparse ? x.twin != nullptr : x.dense != nullptr) ? 16 : 0));
    put(0x500 + static_cast<std::uint64_t>(g_phase) * 2 + (g_pat ? 1u : 0u));   // the request: backward phase, output pattern (what header_features records as bwd / opat)
    return k;
}
bool probe_applies(Route* r, const Equation& E, const std::vector<Arg>& args) {
    // each route's own probe: the routes of a family share a probe_key for speed, but not always the same probe function (ndvec.einsum needs the dense twin of a sparse operand, the planner routes of the family do not),
    // so the first route of a key must not answer for the others. One call per route, once per signature.
    if (!r->probe) return false;
    Feat f; return r->probe(E, args, f);
}
// The mask of the query's structure: a plain pointer into the per-thread cache (valid until the next gate_mask call on this thread: no reference count, no string, no allocation on a hit).
const GateMask* gate_mask(const Equation& E, const std::vector<Arg>& args, const std::vector<Route*>& rs) {
    thread_local std::unordered_map<SigKey, std::unique_ptr<GateMask>, SigHash> cache;
    const SigKey sig = gate_key(E, args);
    const auto it = cache.find(sig);
    if (it != cache.end() && it->second->n == rs.size()) { ++g_gate_hit; return it->second.get(); }
    auto m = std::make_unique<GateMask>(); m->n = rs.size(); m->w.assign((rs.size() + 63) / 64, 0);
    // cold path: the candidates of a declared equation (the kernel index), else every route; a route outside the candidates is not probed (its bit stays 0)
    const std::vector<std::uint32_t>* cand = (&rs == &route_order()) ? eq_candidates(E) : nullptr;
    if (cand) { for (const std::uint32_t i : *cand) if (probe_applies(rs[i], E, args)) m->w[i >> 6] |= std::uint64_t{1} << (i & 63); }
    else for (std::size_t i = 0; i < rs.size(); ++i) { const bool ap = probe_applies(rs[i], E, args); if (ap) m->w[i >> 6] |= std::uint64_t{1} << (i & 63); }
    ++g_gate_build;
    if (cache.size() > 4096) cache.clear();
    return (cache[sig] = std::move(m)).get();
}
}  // namespace
std::uint64_t gate_mismatches() { return g_gate_mismatch.load(); }
std::vector<std::string> applicable_routes(const Equation& E, const std::vector<Arg>& args, const Request& req) {
    RequestScope rs_(req.out_pattern, req.phase); ensure_builtin_routes();
    const std::vector<Route*>& rs = route_order();
    Feat hf; header_features(E, args, hf); const GateMask* m = gate_mask(E, args, rs);
    std::vector<std::string> v; for (std::size_t i = 0; i < rs.size(); ++i) if (m->test(i)) v.push_back(rs[i]->name); return v;
}
// the tree's class names (file text) as route keys, compiled once per loaded tree
static int tree_class(const meta::RouteTree& t, RouteKey k) {
    static thread_local const meta::RouteTree* cached = nullptr; static thread_local std::vector<std::pair<RouteKey, int>> keys;
    if (cached != &t) { keys.clear(); for (std::size_t c = 0; c < t.classes.size(); ++c) keys.push_back({parse_route(t.classes[c]), static_cast<int>(c)}); std::sort(keys.begin(), keys.end()); cached = &t; }
    const auto it = std::lower_bound(keys.begin(), keys.end(), std::make_pair(k, -1)); return it != keys.end() && it->first == k ? it->second : -1;
}
static bool debug_routes() { static const bool on = std::getenv("LOGDS_DEBUG_ROUTES") != nullptr; return on; }   // read once: getenv per decision cost ~10% of it
static std::vector<Candidate> choose_inner(const Equation& E, const std::vector<Arg>& args, const Request& req);
static std::vector<Candidate> choose_core(const Equation& E, const std::vector<Arg>& args, const Request& req, bool fast, bool* satisfied);
std::vector<Candidate> choose(const Equation& E, const std::vector<Arg>& args, const Request& req) {
    RequestScope rs(req.out_pattern, req.phase);
    std::vector<Candidate> v = choose_inner(E, args, req);
    if (g_pat) {   // routes that do not exploit the pattern pay the mask pass (zero + restore) on top of their native time
        const double mask = dp().mask_ns_cell * 1e-6 * static_cast<double>(g_pat->numel());
        for (Candidate& c : v) { const Route* r = c.rp; if (!r || !r->exploits_pattern) c.conversion_ms += mask; }
        std::stable_sort(v.begin(), v.end(), [](const Candidate& a, const Candidate& b) { return a.predicted_ms + a.conversion_ms < b.predicted_ms + b.conversion_ms; });
    }
    return v;
}
namespace {
struct StageT { double t[5] = {0, 0, 0, 0, 0}; double sub[4] = {0, 0, 0, 0}; double fp[4] = {0, 0, 0, 0}; long n = 0; ~StageT() { if (std::getenv("LOGDS_STAGE_TIMES") && n) std::fprintf(stderr, "fast prelude us: case_features %.2f raw-merge %.2f scores %.2f rank %.2f\n", fp[0] / n * 1e6, fp[1] / n * 1e6, fp[2] / n * 1e6, fp[3] / n * 1e6); if (std::getenv("LOGDS_STAGE_TIMES") && n) std::fprintf(stderr, "stage us/decision (n=%ld): header+gate %.2f  candidates %.2f  features+student/experts %.2f  rest %.2f  total %.2f | in candidates: probes %.2f  delivery_ms %.2f  feedback+range %.2f  fast-prelude %.2f  other %.2f\n", n, t[0] / n * 1e6, t[1] / n * 1e6, t[2] / n * 1e6, t[3] / n * 1e6, t[4] / n * 1e6, sub[0] / n * 1e6, sub[1] / n * 1e6, sub[2] / n * 1e6, sub[3] / n * 1e6, (t[1] - sub[0] - sub[1] - sub[2] - sub[3]) / n * 1e6); } };
StageT g_stage;
inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace
// The fast path (routes.fast): student ranking straight from the gate mask, only the top K routes are probed and built as candidates, the ok-forests verify them. Anything it cannot answer (feedback for the query, a risk or pattern
// request, no student, nobody passes the ok check) falls back to the complete path below, which is unchanged.
static std::vector<Candidate> choose_inner(const Equation& E, const std::vector<Arg>& args, const Request& req) {
    if (req.force.empty() && !g_pat && dp().fast != 0) { bool sat = false; std::vector<Candidate> v = choose_core(E, args, req, true, &sat); if (sat) return v; }
    return choose_core(E, args, req, false, nullptr);
}
static std::vector<Candidate> choose_core(const Equation& E, const std::vector<Arg>& args, const Request& req, bool fast, bool* satisfied) {
    const double t_0 = now_s(); ensure_builtin_routes();
    const std::vector<Route*>& rs = route_order();   // lock-free snapshot, no copy
    std::vector<Candidate> out;
    const std::uint64_t qk = query_key(E, args, req.want);
    struct PE { std::uint64_t key; bool ok; Feat f; };   // one probe call per probe id per decision (a handful of entries; the vector keeps its capacity)
    thread_local std::vector<PE> probed; probed.clear();
    const int maxT = max_threads();
    Feat hf; header_features(E, args, hf);
    const RouteKey force_key = req.force.empty() ? RouteKey{0} : parse_route(req.force); const std::uint64_t force_id = key_id(force_key); const int force_T = key_threads(force_key);
    const bool use_gate = dp().gate != 0;
    const GateMask* gm = use_gate ? gate_mask(E, args, rs) : nullptr;
    const double t_1 = now_s();
    CaseFeatures cf_store; bool have_cf = false; thread_local std::vector<float> fast_scores, fast_valid; double fast_ood = 0; bool fast_rt = false;   // reused across decisions (no allocation after the first)
    // features: the array form (numeric slots, no string, no map) unless routes.features = 0 (then the map form, the complete reference)
    CaseFeatArr cfa; bool have_arr = false; const bool feat_arr = dp().features != 0;
    auto ensure_feats = [&]() { if (have_cf || have_arr) return; if (feat_arr && case_features_fast(E, args, true, cfa)) have_arr = true; else { cf_store = case_features(E, args, true); have_cf = true; } };
    struct Slots { const void* owner = nullptr; std::vector<int> v; };   // model feature index -> array slot (-1 none, -2 the delivery code); built once per model per thread
    thread_local Slots sl_stu, sl_xm;
    auto slots_of = [](Slots& sc, const void* owner, const std::vector<std::string>& names) -> const std::vector<int>& {
        if (sc.owner != owner || sc.v.size() != names.size()) { sc.owner = owner; sc.v.assign(names.size(), -1); for (std::size_t i = 0; i < names.size(); ++i) sc.v[i] = names[i] == "dense_out" ? -2 : case_feature_id(names[i]); }
        return sc.v; };
    struct WL { std::pair<std::size_t, int> a[8]; int n = 0; const std::pair<std::size_t, int>* begin() const { return a; } const std::pair<std::size_t, int>* end() const { return a + n; } bool empty() const { return n == 0; } };
    WL whitelist;   // (route index, threads) of the top K (<= 8) by the student: a fixed array, no allocation
    const experts::Student* fstu = nullptr; const experts::Model* fxm = nullptr;
    const double fp0 = now_s();
    if (fast) {
        fxm = dp().experts != 0 ? experts::DecisionModel::instance().experts() : nullptr; fstu = dp().student != 0 ? experts::DecisionModel::instance().student(g_phase) : nullptr;   // the student of THIS direction
        if (!gm || !fxm || fxm->empty() || !fstu || fstu->empty() || dp().prior != 0 || has_feedback(qk)) { if (std::getenv("LOGDS_DEBUG_FAST")) std::fprintf(stderr, "fast: no (gm %d xm %d stu %d prior %g fb %d)\n", !!gm, !!fxm, !!fstu, dp().prior, (int)has_feedback(qk)); return {}; }
        try {
            const double q0 = now_s(); ensure_feats(); const double q1 = now_s(); g_stage.fp[0] += q1 - q0;
            thread_local std::vector<double> raw; raw.assign(fstu->features.size(), 0.0);
            if (have_arr) { const std::vector<int>& sl = slots_of(sl_stu, fstu, fstu->features); for (const int i : fstu->order) { const int k = sl[static_cast<std::size_t>(i)]; if (k == -2) raw[i] = static_cast<double>(static_cast<int>(req.want)); else if (k >= 0 && cfa.has(k)) raw[i] = cfa.v[k]; } }
            else { auto it = cf_store.begin(); for (const int i : fstu->order) { if (fstu->features[i] == "dense_out") { raw[i] = static_cast<double>(static_cast<int>(req.want)); continue; } while (it != cf_store.end() && it->first < fstu->features[i]) ++it; if (it == cf_store.end()) break; if (it->first == fstu->features[i]) raw[i] = it->second.v; } }
            const double q2 = now_s(); g_stage.fp[1] += q2 - q1;
            if (dp().router != 0 && fstu->has_heads) { fstu->forward(raw.data(), fast_scores, &fast_valid, nullptr); fast_ood = fstu->ood(raw.data()); fast_rt = true; } else fstu->scores(raw.data(), fast_scores);
            g_stage.fp[2] += now_s() - q2;
        } catch (const std::exception&) { return {}; }
        const double q3 = now_s();
        const std::size_t K = std::min<std::size_t>(8, static_cast<std::size_t>(std::max(1.0, fast_rt ? dp().kmax : dp().topk)));
        struct RK { float s; std::size_t ri; int T; int id; }; RK top[8]; std::size_t nt = 0;   // the K best by score, ties by registration order (what the stable sort gave): insertion into a fixed array
        thread_local struct { const void* stu = nullptr; std::size_t nr = 0; std::vector<int> id1; } sid;   // student output index of every route at 1 thread: built once per model
        if (sid.stu != fstu || sid.nr != rs.size()) { sid.stu = fstu; sid.nr = rs.size(); sid.id1.assign(rs.size(), -1); for (std::size_t ri = 0; ri < rs.size(); ++ri) sid.id1[ri] = fstu->find(experts::student_id(rs[ri]->id, 1)); }
        auto offer = [&](float sc, std::size_t ri, int T, int id) {
            std::size_t pos = nt; while (pos > 0 && top[pos - 1].s < sc) --pos;   // strict: an equal score stays behind the earlier one
            if (pos >= K) return;
            if (nt < K) ++nt;
            for (std::size_t m = nt - 1; m > pos; --m) top[m] = top[m - 1];
            top[pos] = RK{sc, ri, T, id};
        };
        for (std::size_t ri = 0; ri < rs.size(); ++ri) {
            const Route* r = rs[ri]; if (!r->automatic || !r->probe || !gm->test(ri)) continue;
            if (sid.id1[ri] >= 0 && (!r->parallel || (req.threads >= 1 ? std::min(req.threads, std::max(1, maxT)) == 1 : maxT <= 1))) offer(fast_scores[static_cast<std::size_t>(sid.id1[ri])], ri, 1, sid.id1[ri]);
            else {
                int Ts[2] = {1, 0}; int nT = 1;
                if (r->parallel) { if (req.threads >= 1) Ts[0] = std::min(req.threads, std::max(1, maxT)); else if (maxT > 1) { Ts[1] = maxT; nT = 2; } }
                for (int k = 0; k < nT; ++k) { const int id = fstu->find(experts::student_id(r->id, Ts[k])); if (id >= 0) offer(fast_scores[static_cast<std::size_t>(id)], ri, Ts[k], id); }
            }
        }
        if (fast_rt && nt > 0) {   // margin escalation: K = 1 (the student alone) on a clear win, a small query, an in-distribution query and a valid top-1; otherwise the top K go to the verifier
            static const int id_dfl = feature_id("dflops");
            const double margin = nt >= 2 ? static_cast<double>(top[0].s) - static_cast<double>(top[1].s) : 1e300;
            const bool k1 = hf.v[id_dfl] <= dp().small_dflops || (margin > fstu->delta && fast_ood <= fstu->ood_tau && fast_valid[static_cast<std::size_t>(top[0].id)] >= fstu->p_min);
            if (k1) nt = 1;
        }
        for (std::size_t i = 0; i < nt; ++i) whitelist.a[whitelist.n++] = {top[i].ri, top[i].T};
        g_stage.fp[3] += now_s() - q3;
        if (whitelist.empty()) return {};
        g_stage.sub[3] += now_s() - fp0;
    }
    const bool verify = use_gate && dp().gate_verify != 0;
    for (std::size_t ri = 0; ri < rs.size(); ++ri) {
        Route* r = rs[ri];
        if (!req.force.empty() ? r->id != force_id : !r->automatic) continue;
        if (fast && std::none_of(whitelist.begin(), whitelist.end(), [ri](const auto& w) { return w.first == ri; })) continue;
        Feat base; const double p0 = now_s();
        if (!r->probe) continue;
        if (gm && !gm->test(ri)) { if (verify && probe_applies(r, E, args)) ++g_gate_mismatch; continue; }   // the mask says the route does not apply: no probe call
        if (r->probe_id != 0) {   // one probe call per probe id per decision
            auto it = std::find_if(probed.begin(), probed.end(), [r](const PE& e) { return e.key == r->probe_id; });
            if (it == probed.end()) { probed.push_back(PE{r->probe_id, false, Feat{}}); it = probed.end() - 1; it->ok = r->probe(E, args, it->f); }
            if (!it->ok) { if (!gm || !r->probe(E, args, base)) continue; }   // the shared answer is the first route's: with the gate (which probed each route itself) the route's own probe decides
            else base = it->f;
        } else if (!r->probe(E, args, base)) continue;
        const double p1 = now_s(); g_stage.sub[0] += p1 - p0;
        static const int id_df = feature_id("dflops"), id_an = feature_id("anumel"), id_thr = feature_id("thr");
        base.v[id_df] = hf.v[id_df]; base.v[id_an] = hf.v[id_an];
        // thread counts offered: 1 always; a parallel route also at max_threads() (or exactly the requested count)
        std::vector<int> Ts{1};
        if (r->parallel) { const int want_t = !req.force.empty() ? force_T : req.threads; if (want_t >= 1) Ts = {std::min(want_t, std::max(1, maxT))}; else if (maxT > 1) Ts.push_back(maxT); }
        for (int T : Ts) {
            if (fast && std::none_of(whitelist.begin(), whitelist.end(), [ri, T](const auto& w) { return w.first == ri && w.second == T; })) continue;
            Candidate c; c.rp = r; c.route = make_route_key(r->id, T); c.threads = T; c.native = r->native; c.feat = base;
            c.feat.v[id_thr] = T;
            finalize(c.feat);
            static const int ic = feature_id("out_cells");
            const double cells = c.feat.v[ic];
            const double d0 = now_s(); c.predicted_ms = delivery_ms(*r, req.want, c.feat, &c.conversion_ms); g_stage.sub[1] += now_s() - d0;
            if (c.conversion_ms >= 1e29) continue;
            if ((r->native == Format::Dense || req.want == Format::Dense) && !memory::fits(memory::dense_bytes(static_cast<unsigned long long>(cells)))) continue;   // a dense result that does not fit is the planner's to refuse (OutOfBudget) or tile
            const double f0 = now_s();
            { double m; if (req.force.empty() && fb_get(qk, experts::student_id(r->id, T), m)) { c.predicted_ms = m; c.conversion_ms = 0; c.measured = true; } }   // measured includes the delivery conversion
            c.reliable = c.measured || r->legacy || in_range(*r, c.feat);   // the planner is structure-driven, not an extrapolating fit: always trusted
            c.basis = c.measured ? Basis::Measured : c.reliable ? Basis::Model : Basis::Extrapolated; g_stage.sub[2] += now_s() - f0;
            out.push_back(std::move(c));
        }
    }
    const double t_2 = now_s();
    const experts::Model* xm = (req.force.empty() && dp().experts != 0) ? experts::DecisionModel::instance().experts() : nullptr;
    const bool experts_on = xm && !xm->empty();
    const bool tree_on = experts_on || (req.force.empty() && dp().tree != 0 && route_tree() && !route_tree()->empty());
    if (!tree_on) assimilate(E, args, out, 0);   // with a route tree every candidate is scored by its leaf (known classes) or left unreliable (unknown ones): the neighbour search would be overwritten, so it is not run
    // learned prior (structural power law fitted on measured times): replaces the cost-model prediction of the routes it covers, for a dense delivery, single thread. A measured time still wins.
    if (dp().prior != 0 && req.force.empty() && req.want == Format::Dense && prior::loaded()) {
        double x[prior::kNumFeatures];
        if (prior::features(E, args, x))
            for (Candidate& c : out) {
                if (c.threads != 1 || c.measured) continue;
                double ms; if (prior::predict_ms(key_id(c.route), x, &ms)) { c.predicted_ms = ms; c.conversion_ms = 0; c.reliable = true; c.basis = Basis::Prior; }
            }
    }
    // route tree: every pre-run variable of the query decides which class of routes wins in its leaf. The candidates the tree knows take the leaf's mean cost of their class (a ratio to the best, not ms) and rank
    // by it; candidates it does not know rank behind them by their cost model; a measured time (feedback) is exact and stays first.
    bool tree_used = false, student_done = false;
    if (experts_on && !out.empty()) {
        // the expert stack: every pre-run variable of the query + the candidate's delivery / configuration -> the forests of its (algorithm, direction) expert
        try {
            ensure_feats();
            const CaseFeatures& cf = cf_store;
            const std::vector<std::string>& names = xm->features; std::vector<float> x(names.size(), 0.f); const std::vector<int>& special = xm->special;
            {   // merge join of the (sorted) case features with the model's sorted feature names
                if (have_arr) { const std::vector<int>& sl = slots_of(sl_xm, xm, names); for (const int i : xm->order) { if (special[i] >= 0) continue; const int k = sl[static_cast<std::size_t>(i)]; if (k >= 0 && cfa.has(k)) x[i] = static_cast<float>(cfa.v[k]); } }
                else { auto it = cf.begin(); for (const int i : xm->order) { if (special[i] >= 0) continue; while (it != cf.end() && it->first < names[i]) ++it; if (it == cf.end()) break; if (it->first == names[i]) x[i] = static_cast<float>(it->second.v); } }
            }
            const int bwd = static_cast<int>(hf.v[feature_id("bwd")]); const double pin = hf.v[feature_id("pin")];
            const double lam = dp().lambda, min_ok = dp().min_ok;
            // evaluates the expert of one candidate (need_time: also its time forest); false = no usable expert
            const auto eval = [&](Candidate& c, bool need_time) -> bool {
                const Route* r = c.rp; const experts::Expert* ex = r ? xm->find(experts::expert_id(r->xfam, bwd)) : nullptr;
                if (!ex) return false;
                for (std::size_t i = 0; i < names.size(); ++i) switch (special[i]) {
                    case 0: x[i] = static_cast<float>(c.threads); break;
                    case 1: x[i] = static_cast<float>(pin); break;
                    case 2: x[i] = r->legacy ? 1.f : 0.f; break;
                    case 3: x[i] = static_cast<float>(static_cast<int>(req.want)); break;
                    case 4: x[i] = (req.want != Format::Any && r->native == req.want) ? 1.f : 0.f; break;
                    case 5: x[i] = r->native == Format::Dense ? 0.f : 1.f; break;
                    default: break;
                }
                double mean = 0, sd = 0, pok = 1;
                if (need_time) { if (!ex->time.empty()) ex->time.predict(x.data(), mean, sd); else if (ex->has_const_time) mean = ex->const_time; else return false; }
                if (!ex->ok.empty()) { double s; ex->ok.predict(x.data(), pok, s); } else if (ex->has_okconst) pok = ex->okconst;
                c.expert_mean = need_time ? mean : NAN; c.expert_sd = need_time ? sd : NAN; c.expert_pok = pok;
                if (need_time) { c.predicted_ms = std::expm1(mean + lam * sd) * 1e-3 + (pok >= min_ok ? 0.0 : 1e9); c.conversion_ms = 0; c.reliable = true; c.basis = Basis::Expert; tree_used = true; }
                return true;
            };
            bool done = false; (void)done;
            // the student: one pass ranks every route; the forests verify (ok) the top K, the first that passes is the pick; none passing -> the full forest search below
            const experts::Student* stu = dp().student != 0 ? experts::DecisionModel::instance().student(g_phase) : nullptr;
            if (stu && !stu->empty() && std::none_of(out.begin(), out.end(), [](const Candidate& c) { return c.measured; })) {
                std::vector<double> raw(stu->features.size(), 0.0);
                if (have_arr) { const std::vector<int>& sl = slots_of(sl_stu, stu, stu->features); for (const int i : stu->order) { const int k = sl[static_cast<std::size_t>(i)]; if (k == -2) raw[i] = static_cast<double>(static_cast<int>(req.want)); else if (k >= 0 && cfa.has(k)) raw[i] = cfa.v[k]; } }
                else { auto it = cf.begin(); for (const int i : stu->order) { if (stu->features[i] == "dense_out") { raw[i] = static_cast<double>(static_cast<int>(req.want)); continue; } while (it != cf.end() && it->first < stu->features[i]) ++it; if (it == cf.end()) break; if (it->first == stu->features[i]) raw[i] = it->second.v; } }
                std::vector<float> sc, sval; const bool rt = dp().router != 0 && stu->has_heads;
                if (rt) stu->forward(raw.data(), sc, &sval, nullptr); else stu->scores(raw.data(), sc);
                std::vector<std::pair<float, std::size_t>> rk;
                for (std::size_t i = 0; i < out.size(); ++i) { const int id = stu->find(experts::student_id(key_id(out[i].route), out[i].threads)); if (id >= 0) rk.emplace_back(sc[id], i); }
                std::stable_sort(rk.begin(), rk.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                std::size_t K = std::min<std::size_t>(rk.size(), static_cast<std::size_t>(std::max(1.0, rt ? dp().kmax : dp().topk)));
                if (rt && !rk.empty()) {   // the same escalation rule as the fast path (deterministic: a whitelist of K candidates gives the same margin)
                    static const int id_dfl = feature_id("dflops");
                    const double margin = rk.size() >= 2 ? static_cast<double>(rk[0].first) - static_cast<double>(rk[1].first) : 1e300;
                    const int o1 = stu->find(experts::student_id(key_id(out[rk[0].second].route), out[rk[0].second].threads));
                    if (hf.v[id_dfl] <= dp().small_dflops || (margin > stu->delta && stu->ood(raw.data()) <= stu->ood_tau && (o1 < 0 || sval[static_cast<std::size_t>(o1)] >= stu->p_min))) K = 1;
                }
                const experts::GbmModel* gb = (K > 1 && dp().gbm != 0) ? experts::DecisionModel::instance().gbm() : nullptr;
                if (gb && !gb->empty()) {   // the boosted verifier on the top K: Q25 / Q50 / Q75 of ln(ms) and P(ok); the veto keeps the student's top-1 unless an alternative is clearly faster
                    thread_local std::vector<double> gx; thread_local Slots sl_gb; gx.assign(gb->features.size() + 1, 0.0);
                    if (have_arr) { const std::vector<int>& sl = slots_of(sl_gb, gb, gb->features); for (const int i : gb->order) { if (gb->special[i] >= 0) continue; const int k = sl[static_cast<std::size_t>(i)]; if (k >= 0 && cfa.has(k)) gx[i] = cfa.v[k]; } }
                    else { auto it = cf.begin(); for (const int i : gb->order) { if (gb->special[i] >= 0) continue; while (it != cf.end() && it->first < gb->features[i]) ++it; if (it == cf.end()) break; if (it->first == gb->features[i]) gx[i] = it->second.v; } }
                    double lo[8], mid[8], hi[8], pk[8], qv[8]; const std::size_t Kg = std::min<std::size_t>(K, 8); bool all = true;
                    for (std::size_t q = 0; q < Kg; ++q) {
                        const Candidate& c = out[rk[q].second]; const Route* r = c.rp; if (!r) { all = false; break; }
                        for (std::size_t i = 0; i < gb->features.size(); ++i) switch (gb->special[i]) {
                            case 0: gx[i] = c.threads; break; case 1: gx[i] = pin; break; case 2: gx[i] = r->legacy ? 1.0 : 0.0; break; case 3: gx[i] = static_cast<int>(req.want); break;
                            case 4: gx[i] = (req.want != Format::Any && r->native == req.want) ? 1.0 : 0.0; break; case 5: gx[i] = r->native == Format::Dense ? 0.0 : 1.0; break; default: break; }
                        gx[gb->features.size()] = gb->code(r->id);
                        pk[q] = gb->predict(gx.data(), qv); lo[q] = qv[gb->i25]; mid[q] = qv[gb->i50]; hi[q] = qv[gb->i75];
                    }
                    const int pick = all ? experts::gbm_veto(static_cast<int>(Kg), lo, mid, hi, pk, min_ok, dp().veto_m) : -1;
                    if (pick >= 0) {
                        for (std::size_t j = 0; j < rk.size(); ++j) { Candidate& d = out[rk[j].second]; d.predicted_ms = 1.0 + static_cast<double>(j); d.conversion_ms = 0; d.reliable = true; d.basis = Basis::Student; }
                        Candidate& c = out[rk[static_cast<std::size_t>(pick)].second]; c.predicted_ms = 0.0; c.expert_pok = pk[pick]; tree_used = true; done = true; student_done = true;
                    }
                    K = 0;   // verified (or refused) by the boosted experts: the CART ok loop below is skipped, a refusal falls to the complete search
                }
                for (std::size_t q = 0; q < K && !done; ++q) {
                    Candidate& c = out[rk[q].second];
                    if (!eval(c, false) || c.expert_pok < min_ok) continue;
                    for (std::size_t j = 0; j < rk.size(); ++j) { Candidate& d = out[rk[j].second]; d.predicted_ms = 1.0 + static_cast<double>(j); d.conversion_ms = 0; d.reliable = true; d.basis = Basis::Student; }
                    c.predicted_ms = 0.0; tree_used = true; done = true; student_done = true;
                }
            }
            if (!done) for (Candidate& c : out) {
                if (c.measured) continue;
                if (!eval(c, true)) { c.reliable = false; c.basis = Basis::Extrapolated; }
            }
        } catch (const std::exception&) {}
    }
    const double t_3 = now_s();
    if (!experts_on && req.force.empty() && dp().tree != 0) if (const auto tree = route_tree(); tree && !tree->empty() && !out.empty()) {
        try {
            const std::vector<double> x = tree_row(*tree, E, args, req.want);
            const meta::RouteTree::Node& leaf = tree->node(tree->leaf_of(x));
            for (Candidate& c : out) {
                if (c.measured) continue;
                const int k = tree_class(*tree, c.route); if (k < 0) { c.reliable = false; c.basis = Basis::Extrapolated; continue; }
                c.predicted_ms = leaf.score[static_cast<std::size_t>(k)]; c.conversion_ms = 0; c.reliable = true; c.basis = Basis::Tree; tree_used = true;
            }
        } catch (const std::exception&) {}
    }
    // unreliable (extrapolated) specialised routes rank behind everything trusted; within a group by predicted time inflated by the model's own cross-validated error (rank.risk x cv_error): the minimum over
    // many noisy predictions is biased low (winner's curse), so a route whose model is poor must look that much faster to win. A measured time is exact and is not inflated.
    const double risk = dp().risk;
    auto score = [&](const Candidate& c) {
        double infl = 1.0;
        if (risk > 0 && !c.measured && c.basis != Basis::Prior) { const Route* r = c.rp; const auto it = r ? r->into.find(req.want) : decltype(r->into.end()){}; double cv = r ? r->model.cv_error : -1; if (r && req.want != Format::Any && req.want != r->native && it != r->into.end()) cv = it->second.cv_error; infl += risk * (cv >= 0 ? cv : 0.5); }
        return (c.predicted_ms + c.conversion_ms) * infl;
    };
    if (tree_used) std::stable_sort(out.begin(), out.end(), [&](const Candidate& a, const Candidate& b) {
        if (a.measured != b.measured) return a.measured;                       // exact times first
        if (a.reliable != b.reliable) return a.reliable;
        return (a.predicted_ms + a.conversion_ms) < (b.predicted_ms + b.conversion_ms);   // ms among the measured, leaf cost among the tree's, ms among the rest
    });
    else std::stable_sort(out.begin(), out.end(), [&](const Candidate& a, const Candidate& b) { if (a.reliable != b.reliable) return a.reliable; return score(a) < score(b); });
    // post-fit rule (sparse x dense, pairwise): from density `rule.planner_density` up the planner's building blocks (MKL spmm, or the dense GEMM on the twin) are the reference and a fitted specialised route
    // has to have a MEASURED time to overtake them - the fits extrapolate badly there (spmm 8192 at d=0.1: registry route 21 ms against 15 ms for the planner's whole forward pass). 0 switches the rule off.
    if (!tree_used && req.force.empty() && out.size() > 1 && args.size() == 2 && dp().planner_density > 0 && !out.front().measured && out.front().basis != Basis::Prior && !(out.front().rp && out.front().rp->legacy)) {
        double dens = -1; int nsp = 0; for (const Arg& x : args) if (x.sparse) { ++nsp; double n = 1; for (auto d : x.sparse->dims) n *= static_cast<double>(d); if (n > 0) dens = std::max(dens, static_cast<double>(x.sparse->nnz()) / n); }
        if (nsp == 1 && dens >= dp().planner_density) {
            auto it = std::find_if(out.begin(), out.end(), [](const Candidate& c) { return c.rp && c.rp->legacy; });
            if (it != out.end() && it != out.begin()) std::rotate(out.begin(), it, it + 1);
        }
    }
    if (fast) { if (!student_done) return {}; *satisfied = true; }
    { const double t_4 = now_s(); g_stage.t[0] += t_1 - t_0; g_stage.t[1] += t_2 - t_1; g_stage.t[2] += t_3 - t_2; g_stage.t[3] += t_4 - t_3; g_stage.t[4] += t_4 - t_0; ++g_stage.n; }
    return out;
}
// The small-query path: below the size tier the ~17 us decision costs more than the computation, so the default planner ran. With a gateway installed (experts::Gateway) the route is picked by ONE SIMD scoring pass over the
// routes of the query's class (tens of nanoseconds) and run directly. Anything it cannot answer (no model for the class, no applicable route, the pick is the planner, a pick that fails) returns false: the planner runs
// as before (routes.gateway = 0 switches the path off). Forward, dense delivery, no output pattern only: that is what the gateway was trained on.
static experts::GatewayX gateway_inputs(const std::vector<Arg>& args, const HeaderNums& hn) {
    experts::GatewayX x; int ns = 0; double nnz = 0;
    for (const Arg& a : args) { if (a.sparse || a.nc_sparse) ++ns; if (a.sparse) nnz += static_cast<double>(a.sparse->nnz()); }
    x.d = std::log10(static_cast<float>(std::max(hn.dflops, 1.0))); x.oc = std::log10(static_cast<float>(std::max(hn.out_cells, 1.0)));
    x.de = std::log10(static_cast<float>(std::max(ns > 0 ? nnz / std::max(hn.anumel, 1.0) : 0.0, 1e-6))); x.ns = static_cast<float>(ns); x.nd = static_cast<float>(static_cast<int>(args.size()) - ns);
    return x;
}
struct GwRank { const experts::Gateway* gw = nullptr; const std::vector<const Route*>* rv = nullptr; const GateMask* gm = nullptr; std::size_t nr = 0; float* sc = nullptr; };
// scores every route of the class (one SIMD pass) into a per-thread buffer and returns what the masked argmin needs; false: no model for the class
static bool gateway_rank(const Equation& E, const std::vector<Arg>& args, QClass qc, const HeaderNums& hn, GwRank& g) {
    const experts::Gateway* gw = experts::DecisionModel::instance().gateway(g_phase); if (!gw) return false;   // the gateway of this request's direction
    const std::size_t nr = gw->routes(qc), np = gw->padded(qc); if (!nr) return false;
    constexpr std::size_t kMaxScores = 256; if (np > kMaxScores) return false;
    const experts::GatewayX x = gateway_inputs(args, hn);
    thread_local float sc[kMaxScores];
    gw->score(qc, x, sc);
    // the routes of every class as pointers, resolved once per (model, registry size) on this thread: keys are numbers, the lookup is a binary search over the id snapshot
    const std::vector<Route*>& order = route_order();
    thread_local struct Res { const experts::Gateway* gw = nullptr; std::size_t nreg = 0; std::vector<const Route*> r[experts::kQClasses]; } res;
    if (res.gw != gw || res.nreg != order.size()) {
        res.gw = gw; res.nreg = order.size();
        for (std::size_t q = 1; q < experts::kQClasses; ++q) { res.r[q].assign(gw->routes(static_cast<QClass>(q)), nullptr); for (std::size_t i = 0; i < res.r[q].size(); ++i) res.r[q][i] = find_route_by_id(key_id(gw->key(static_cast<QClass>(q), i))); }
    }
    g.gw = gw; g.rv = &res.r[static_cast<std::size_t>(qc)]; g.gm = gate_mask(E, args, order); g.nr = nr; g.sc = sc;
    return true;
}
// the masked argmin: the best-scoring automatic route the structure admits; nr when none
static std::size_t gateway_best(const GwRank& g) {
    std::size_t best = g.nr; float bs = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < g.nr; ++i) { const Route* r = (*g.rv)[i]; if (r && r->automatic && g.sc[i] < bs && g.gm->test(r->index)) { bs = g.sc[i]; best = i; } }
    return best;
}
RouteKey gateway_decide(const Equation& E, const std::vector<Arg>& args) {   // the decision alone (no run): the pick's key, 0 when the gateway does not answer (timing of the decision, tests)
    ensure_builtin_routes(); RequestScope rscope(nullptr, -1);
    const QClass qc = query_class(E); if (qc == QClass::Other) return 0;
    GwRank g; if (!gateway_rank(E, args, qc, header_nums(E, args), g)) return 0;
    const std::size_t b = gateway_best(g); return b == g.nr ? RouteKey{0} : g.gw->key(qc, b);
}
static bool gateway_run(const Equation& E, const std::vector<Arg>& args, QClass qc, const HeaderNums& hn, Output& out, RouteInfo* info) {
    GwRank g; if (!gateway_rank(E, args, qc, hn, g)) return false;
    const experts::Gateway* gw = g.gw; const std::size_t nr = g.nr; float* sc = g.sc; const std::vector<const Route*>& rv = *g.rv;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const std::size_t best = gateway_best(g); const float bs = best < nr ? sc[best] : 0.f;
        if (best == nr) return false;
        const Route* r = rv[best]; if (r->legacy) return false;   // the planner is the pick: the caller runs it
        const int T = std::max(1, key_threads(gw->key(qc, best)));
        FloatBuf seed = std::move(out.dense);   // destination reuse as in the registry path: the caller hands over a buffer it no longer needs (any phase; the result is overwritten in full)
        out = Output(); out.dense = std::move(seed);
        g_threads = T; const bool ok = const_cast<Route*>(r)->run(E, args, out); g_threads = 1;
        if (!ok) { sc[best] = std::numeric_limits<float>::infinity(); continue; }
        out.convert(Format::Dense);
        if (info) { info->route = make_route_key(r->id, T); info->predicted_ms = std::exp(static_cast<double>(bs)); info->ran_ms = 0; info->specialised = true; info->explored = false; info->measured = false; info->qkey = 0; }
        return true;
    }
    return false;
}
QClass query_class_of(const Equation& E) { return query_class(E); }
const char* query_class_name(const Equation& E) { static const char* n[] = {"other", "outer2", "batched", "chain3", "star", "triangle"}; return n[static_cast<std::size_t>(query_class(E))]; }
std::vector<GatewayPick> gateway_scores(const Equation& E, const std::vector<Arg>& args, bool* modelled) {
    std::vector<GatewayPick> v; if (modelled) *modelled = false;
    ensure_builtin_routes(); RequestScope rscope(nullptr, -1);
    const experts::Gateway* gw = experts::DecisionModel::instance().gateway(g_phase); const QClass qc = query_class(E); if (!gw || qc == QClass::Other || !gw->routes(qc)) return v;
    const HeaderNums hn = header_nums(E, args); const experts::GatewayX x = gateway_inputs(args, hn);
    std::vector<float> sc(gw->padded(qc)); gw->score(qc, x, sc.data()); if (modelled) *modelled = true;
    const std::vector<Route*>& order = route_order(); const GateMask* gm = gate_mask(E, args, order);
    for (std::size_t i = 0; i < gw->routes(qc); ++i) { const Route* r = find_route_by_id(key_id(gw->key(qc, i))); if (r && r->automatic && gm->test(r->index)) v.push_back({gw->key(qc, i), sc[i]}); }
    std::stable_sort(v.begin(), v.end(), [](const GatewayPick& a, const GatewayPick& b) { return a.score < b.score; });
    return v;
}
// ---- query recorder (LOGDS_RECORD=file, set once at registry start; off = one plain bool test): every DISTINCT query the registry is asked to run, with its direction, to compare the real backward queries of a
// training step with the ones the tuner generates. One line per query: phase, class, equation, pattern (nnz or 0), operands (S:dims:nnz[:flags] sparse, D:dims dense).
static bool g_record_on = false; static std::FILE* g_record_file = nullptr;
static void record_query(const Equation& E, const std::vector<Arg>& args, const Coo* pat) {
    static logds::sync::Mutex mu; static std::set<std::string> seen;
    std::string line = std::to_string(g_phase) + "\t" + query_class_name(E) + "\t" + std::string(E.text.data(), E.text_len) + "\t" + (pat ? std::to_string(pat->nnz()) : std::string("0")) + "\t";
    for (const Arg& a : args) {
        const Dims& d = a.sparse ? a.sparse->dims : a.dense_dims; std::string t = a.sparse ? "S:" : "D:";
        for (std::size_t i = 0; i < d.size(); ++i) { if (i) t += 'x'; t += std::to_string(d[i]); }
        if (a.sparse) { t += ":" + std::to_string(a.sparse->nnz()); if (a.ones) t += ":ones"; if (a.derived) t += ":derived"; }
        line += t + ";";
    }
    logds::sync::Guard<logds::sync::Mutex> lk(mu); if (seen.insert(line).second && g_record_file) { std::fprintf(g_record_file, "%s\n", line.c_str()); std::fflush(g_record_file); }
}
void set_record_file(const char* path) { if (g_record_file) { std::fclose(g_record_file); g_record_file = nullptr; } g_record_on = false; if (path && *path) { g_record_file = std::fopen(path, "w"); g_record_on = g_record_file != nullptr; } }
static bool run_routed_impl(const Equation& E, const std::vector<Arg>& args, const Request& req_in, Output& out, RouteInfo* info) {
    Request req = req_in; if (req.force.empty() && !g_force.empty()) req.force = g_force;
    RequestScope rscope(req.out_pattern, req.phase);
    if (g_record_on) record_query(E, args, req.out_pattern);
    if (info) *info = RouteInfo();
    if (!req.allow_specialised && req.force.empty()) return false;
    ensure_builtin_routes();   // the compiled-in parameters (routes.min_work ...) must be loaded BEFORE the gate reads them
    if (debug_routes()) std::fprintf(stderr, "routes: gate %.*s work=%.0f header=%.0f min=%.0f allow=%d\n", static_cast<int>(E.text_len), E.text.data(), gate_work(E, args), header_work(args), param("routes.min_work"), req.allow_specialised);
    if (req.force.empty()) {
        const Cutoffs& co = cutoffs();   // plain loads: the parameters are cached per parameter version
        const QClass qc = co.by_class ? query_class(E) : QClass::Other;
        bool small;   // is the decision worth its ~10 us? No: the default planner (or the gateway) runs
        if (qc != QClass::Other) {
            // that depends on what the DEFAULT path costs for this query structure (star / outer2: 40-140 us, batched / chain3 / triangle: 10-30 us), so the dense-flops
            // threshold is per structure class, fitted on the TRAIN split of the measured table (python/logds/AGREE/train_models/cost_model/fit_class_thresholds.py): decide iff dflops >= thr[class]
            small = header_nums(E, args).dflops < co.thr[static_cast<std::size_t>(qc)];
        } else {   // a class without measurements (or routes.by_class=0): the former two scalar cut-offs
            small = (gate_work(E, args) < co.min_work && (req.want != Format::Dense || header_nums(E, args).out_cells < co.min_out)) || (co.min_dflops > 0 && header_nums(E, args).dflops < co.min_dflops);   // too small for the registry to pay ... unless the DENSE result is large
        }
        if (small) {
            // small query: the gateway's pick (experts::Gateway, tens of ns) when one is installed, else the planner (the caller runs it)
            if (dp().gateway != 0 && req.want == Format::Dense && !req.out_pattern && experts::DecisionModel::instance().gateway(g_phase)) {
                const QClass qg = qc != QClass::Other ? qc : query_class(E);
                if (qg != QClass::Other && gateway_run(E, args, qg, header_nums(E, args), out, info)) return true;
            }
            return false;
        }
    }
    std::vector<Candidate> c = choose(E, args, req);
    if (debug_routes()) { std::fprintf(stderr, "routes: %.*s want=%s gate_work=%.0f candidates:", static_cast<int>(E.text_len), E.text.data(), format_name(req.want), gate_work(E, args)); for (const Candidate& k : c) std::fprintf(stderr, " %s(%.3g+%.3g%s)", route_name(k.route).c_str(), k.predicted_ms, k.conversion_ms, k.reliable ? "" : "?"); std::fprintf(stderr, "\n"); }
    if (c.empty()) {   // no route applies: the universal tape (never ranked against the specialised routes; a fallback tier before the default planner)
        if (req.force.empty() && dp().tape != 0 && !req.out_pattern) {
            static const std::uint64_t kTape = alg_id("tape.compose");
            const Route* tr = find_route_by_id(kTape); Output o; o.dense = FloatBuf();
            if (tr && tr->run && tr->run(E, args, o)) { o.convert(req.want); out = std::move(o); if (info) { info->route = make_route_key(kTape, 1, false); info->specialised = true; } return true; }
        }
        return false;
    }
    const std::uint64_t qk = query_key(E, args, req.want);
    std::size_t pick = 0; bool explored = false;
    if (req.force.empty() && req.explore_after > 0 && !g_cold.load() && c.size() > 1) {
        // the candidate to try: an extrapolated (unreliable) one early, otherwise the runner-up when it is within 3x of the best
        std::size_t ex = 0;
        for (std::size_t i = 1; i < c.size() && !ex; ++i) if (!c[i].measured && !c[i].reliable) ex = i;
        if (!ex && !c[1].measured && c[1].predicted_ms + c[1].conversion_ms <= 3.0 * (c[0].predicted_ms + c[0].conversion_ms)) ex = 1;
        if (ex) {
            const int after = c[ex].reliable ? req.explore_after : std::max(0, static_cast<int>(dp().explore_unreliable));
            FbState& s = fb(); int calls; { calls = ++s.calls[qk]; }
            if (calls == after + 1 || calls == after + 2) { pick = ex; explored = true; }   // twice: the first run is cold
        }
    }
    auto fill = [&](const Candidate& cand, double ran) { if (info) { info->route = cand.route; info->predicted_ms = cand.predicted_ms + cand.conversion_ms; info->ran_ms = ran; info->specialised = !(cand.rp && cand.rp->legacy); info->explored = explored; info->measured = cand.measured; info->qkey = qk; info->ranked = c; } };
    if (req.force.empty() && c[pick].rp && c[pick].rp->legacy) { fill(c[pick], 0); return false; }   // the planner is the cheapest (or being explored): the caller runs it directly and `record`s its time
    // A caller that keeps its Output between calls offers the previous dense buffer back (Output::dense seeded): a route that overwrites every cell reuses it in place when nobody else holds it (pages already faulted in:
    // 400 MB output 73 -> 38 ms). Never in a backward einsum (the tape / the gradients own those buffers) and never with an output pattern: the seed is dropped there, the route allocates its own.
    FloatBuf seed = std::move(out.dense);
    if (g_phase != 0 || req.out_pattern) seed = FloatBuf();   // g_phase: the request scope above (explicit phase, else the enclosing PhaseScope)
    for (std::size_t i = pick; i < c.size(); ++i) {
        const Candidate& cand = c[i];
        Route* r = const_cast<Route*>(cand.rp);
        if (!r) continue;
        if (req.force.empty() && r->legacy) { fill(cand, 0); return false; }
        const auto t0 = std::chrono::steady_clock::now();
        out = Output(); out.dense = std::move(seed);
        g_threads = cand.threads;
        const bool ok = r->run(E, args, out);
        g_threads = 1;
        if (!ok) { seed = std::move(out.dense); continue; }   // could not run after all: the next candidate (the seed goes back)
        out.convert(req.want);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        record(qk, cand.route, ms);
        fill(cand, ms);
        return true;
    }
    return false;
}

static bool run_routed_full(const Equation& E, const std::vector<Arg>& args, const Request& req_in, Output& out, RouteInfo* info) {
    // a transposed sparse product (the backward pass of a sparse input) is the forward product of a permuted view: route that one when the equation as written has no taker
    const std::string& frc = !req_in.force.empty() ? req_in.force : g_force;
    const bool forced_tspmm = !frc.empty() && [&] { const Route* fr = find_route_by_id(key_id(parse_route(frc))); return fr && fr->tspmm; }();   // a forced name is converted to a route once, here; unforced calls build no string
    if (dp().canon != 0 && !req_in.out_pattern && E.nin == 2 && args.size() == 2 && !forced_tspmm) {
        canon::Result cr; const bool cok = canon::canonicalise(E, args, cr);
        if (debug_routes()) std::fprintf(stderr, "routes: canon %.*s -> %s\n", static_cast<int>(E.text_len), E.text.data(), cok ? std::string(cr.eq->text.data(), cr.eq->text_len).c_str() : "none");
        if (cok) {
            Output o2; RouteInfo i2;
            if (run_routed_impl(*cr.eq, cr.args, req_in, o2, &i2) && i2.route != 0 && !route_is_legacy(i2.route)) { out = std::move(o2); if (info) { *info = i2; info->route = make_route_key(key_id(i2.route), key_threads(i2.route), true); } return true; }
            // the judged pick was the planner (legacy) of the CANONICAL form: that is the time the models learned, so it runs there (on the original form the planner may choose differently - for the backward of a sparse
            // input it chose sparse_join, 3-10x slower than the mkl_spmm it chooses on the canonical form), instead of being thrown away and re-decided on the form as written
            else if (req_in.force.empty() && i2.route != 0 && route_is_legacy(i2.route) && dp().canon_legacy != 0) {
                const Route* lr = find_route_by_id(key_id(i2.route)); Output o3; o3.dense = FloatBuf();
                if (lr && lr->run && lr->run(*cr.eq, cr.args, o3)) { o3.convert(req_in.want); out = std::move(o3); if (info) { *info = i2; info->route = make_route_key(key_id(i2.route), key_threads(i2.route), true); } return true; }
            }
        }
    }
    return run_routed_impl(E, args, req_in, out, info);
}

// ---- persistence ------------------------------------------------------------------------------------------------------------------------------
static std::string num(double v) { char b[40]; std::snprintf(b, sizeof b, "%.17g", v); return b; }
bool save_models(const std::string& path, std::string* why) {
    std::ostringstream o;
    o << "logds-models v1\n";
    { MemState& m = mem(); logds::sync::Guard<logds::sync::Mutex> lk(m.mu);
      for (const MemEntry& e : m.v) { o << "mem " << e.name << " " << e.sig << " " << num(e.lw) << " " << num(e.lc) << " " << num(e.ld) << " " << e.ms.size(); for (auto& [r, t] : e.ms) o << " " << route_name(r) << "=" << num(t); o << "\n"; } }
    for (const std::string& n : route_names()) {
        const Route* r = find_route(n);
        o << "route " << n << " cv " << num(r->model.cv_error) << " terms " << r->model.terms.size() << "\n";
        if (!r->automatic) o << "auto " << n << " 0\n";
        for (std::size_t i = 0; i < r->model.terms.size(); ++i) o << "  term " << r->model.terms[i] << " " << num(r->model.coef[i]) << "\n";
        for (const auto& g : r->range) o << "range " << n << " " << feature_name(g.id) << " " << num(g.lo) << " " << num(g.hi) << "\n";
        for (const auto& [w, m] : r->into) {   // delivery models of (route, want) pairs: "into" / "iterm" lines, ignored by older readers
            o << "into " << n << " " << format_name(w) << " cv " << num(m.cv_error) << " terms " << m.terms.size() << "\n";
            for (std::size_t i = 0; i < m.terms.size(); ++i) o << "  iterm " << m.terms[i] << " " << num(m.coef[i]) << "\n";
        }
    }
    for (auto& [k, v] : all_params()) if (!machine::is_machine_param(k)) o << "param " << k << " " << num(v) << "\n";   // the machine constants live in the machine file only
    const std::string tmp = path + ".tmp";
    { std::ofstream f(tmp, std::ios::trunc); if (!f) { if (why) *why = "cannot open " + tmp; return false; } f << o.str(); if (!f) { if (why) *why = "write failed"; return false; } }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { if (why) *why = "rename failed"; return false; }
    return true;
}
bool load_models_registered(const std::string& path, std::string* why);
bool load_models_stream(std::istream& f, std::string* why);
bool load_models(const std::string& path, std::string* why) { ensure_builtin_routes(); return load_models_registered(path, why); }
bool load_models_registered(const std::string& path, std::string* why) {
    std::ifstream f(path);
    if (!f) { if (why) *why = "cannot open " + path; return false; }
    return load_models_stream(f, why);
}
bool load_models_text(const std::string& text, std::string* why) { std::istringstream f(text); return load_models_stream(f, why); }
bool load_models_stream(std::istream& f, std::string* why) {
    std::string line;
    if (!std::getline(f, line) || line != "logds-models v1") { if (why) *why = "not a models file"; return false; }
    struct Pending { std::string name; double cv; std::vector<std::pair<std::string, double>> tc; Format want = Format::Any; bool into = false; };
    struct Rg { std::string route, feat; double lo, hi; };
    std::vector<Rg> ranges; std::vector<MemEntry> mems; std::vector<std::pair<std::string, bool>> autos;
    std::vector<Pending> routes; std::vector<std::pair<std::string, double>> params;
    while (std::getline(f, line)) {
        std::istringstream s(line); std::string kw; s >> kw;
        if (kw == "route") { Pending p; std::string cvw, tw; std::size_t n; s >> p.name >> cvw >> p.cv >> tw >> n; if (!s) { if (why) *why = "bad route line"; return false; } routes.push_back(std::move(p)); }
        else if (kw == "into") { Pending p; std::string wn, cvw, tw; std::size_t n; s >> p.name >> wn >> cvw >> p.cv >> tw >> n; if (!s || !parse_format(wn, p.want)) { if (why) *why = "bad into line"; return false; } p.into = true; routes.push_back(std::move(p)); }
        else if (kw == "auto") { std::string rn; int v; s >> rn >> v; if (!s) { if (why) *why = "bad auto line"; return false; } autos.push_back({rn, v != 0}); }
        else if (kw == "mem") { MemEntry e; std::size_t n; s >> e.name >> e.sig >> e.lw >> e.lc >> e.ld >> n; if (!s) { if (why) *why = "bad mem line"; return false; } for (std::size_t i = 0; i < n; ++i) { std::string kv; s >> kv; const auto eq = kv.rfind('='); if (eq == std::string::npos) break; e.ms[key_base(parse_route(std::string_view(kv).substr(0, eq)))] = std::atof(kv.c_str() + eq + 1); } mems.push_back(std::move(e)); }
        else if (kw == "range") { std::string rn, fn; double lo, hi; s >> rn >> fn >> lo >> hi; if (!s) { if (why) *why = "bad range line"; return false; } ranges.push_back({rn, fn, lo, hi}); }
        else if (kw == "term" || kw == "iterm") { std::string t; double c; s >> t >> c; if (!s || routes.empty()) { if (why) *why = "bad term line"; return false; } routes.back().tc.push_back({t, c}); }
        else if (kw == "param") { std::string k; double v; s >> k >> v; if (!s) { if (why) *why = "bad param line"; return false; } if (!machine::is_machine_param(k)) params.push_back({k, v}); }   // a models file never overrides the machine file
    }
    for (auto& p : routes) if (Route* r = find_route(p.name)) { if (p.into) { Model m = make_model(p.tc); m.cv_error = p.cv; set_into_model(p.name, p.want, std::move(m)); } else { r->model = make_model(p.tc); r->model.cv_error = p.cv; } }   // unknown routes are ignored (forward compatible)
    for (auto& g : ranges) set_range(g.route, g.feat, g.lo, g.hi);
    for (auto& a : autos) if (Route* r = find_route(a.first)) r->automatic = a.second;
    if (!mems.empty()) { clear_memory(); for (auto& e : mems) add_memory(std::move(e)); }
    for (auto& [k, v] : params) set_param(k, v);
    return true;
}

// ---- per-node decision cache (routes.hpp) ---------------------------------------------------------------------------------------------------------
namespace { thread_local DecisionSlot* t_slot = nullptr; }
const char* verdict_name(Verdict v) { switch (v) { case Verdict::Dense: return "dense"; case Verdict::Legacy: return "legacy"; case Verdict::Planner: return "planner"; case Verdict::Routed: return "routed"; default: return "none"; } }
DecisionSlot* current_decision_slot() { return t_slot; }
DecisionScope::DecisionScope(DecisionSlot* s) : prev(t_slot) { t_slot = s; }
DecisionScope::~DecisionScope() { t_slot = prev; }
// Run exactly the route a previous decision of this node picked (no choose, no probes, no student, no experts). false = it could not run (the caller decides afresh).
static bool replay_route(const Equation& E, const std::vector<Arg>& args, const Request& req, RouteKey rk, Output& out, RouteInfo* info) {
    const Route* r = find_route_by_id(key_id(rk)); if (!r || !r->run) return false;
    RequestScope rscope(req.out_pattern, req.phase);
    Output o; bool ok;
    g_threads = key_threads(rk);
    if (key_perm(rk)) { canon::Result cr; if (!canon::canonicalise(E, args, cr)) { g_threads = 1; return false; } ok = r->run(*cr.eq, cr.args, o); }
    else { if (g_phase == 0 && !req.out_pattern) o.dense = std::move(out.dense); ok = r->run(E, args, o); }   // the seed rule of run_routed_impl: never in a backward einsum, never with a pattern
    g_threads = 1;
    if (!ok) return false;
    o.convert(req.want); out = std::move(o);
    if (info) { *info = RouteInfo(); info->route = rk; info->specialised = !r->legacy; }
    return true;
}
bool run_routed(const Equation& E, const std::vector<Arg>& args, const Request& req_in, Output& out, RouteInfo* info) {
    DecisionSlot* sl = t_slot;
    if (!sl) return run_routed_full(E, args, req_in, out, info);
    t_slot = nullptr;   // the routes (and the planner they fall back to) run einsums of their own: those are not this node's
    struct Restore { DecisionSlot* s; ~Restore() { t_slot = s; } } restore{sl};
    RouteInfo local; RouteInfo* ip = info ? info : &local;
    sl->out = Verdict::None; sl->out_route = 0;
    if (sl->replay) {
        sl->replay = false;
        if (sl->route != 0 && req_in.force.empty() && !req_in.out_pattern && replay_route(E, args, req_in, sl->route, out, ip)) { sl->out = Verdict::Routed; sl->out_route = sl->route; return true; }
    }
    const bool ok = run_routed_full(E, args, req_in, out, ip);
    sl->out = ok ? (ip->route != 0 ? Verdict::Routed : Verdict::None) : Verdict::Planner; sl->out_route = ip->route;
    return ok;
}
}  // namespace logds::AGREE::coo::routes
