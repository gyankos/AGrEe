#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/learned_prior.hpp"
#include <cmath>
#include <string_view>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <yaml-cpp/yaml.h>
namespace logds::AGREE::coo::prior {
namespace {
struct Model { std::vector<double> w; double sig = 0; };   // w: one weight per selected feature, then the bias
constexpr std::uint64_t alg52(std::string_view name) noexcept { std::uint64_t h = 14695981039346656037ULL; for (unsigned char c : name) { h ^= c; h *= 1099511628211ULL; } return h & ((1ULL << 52) - 1); }   // = routes::alg_id
struct Prior { std::vector<int> feats; std::vector<double> mu, sd; double kappa = 0; std::map<std::uint64_t, Model> routes; bool ok = false; };   // routes: keyed by the 52-bit algorithm id of the route name
logds::sync::Mutex g_mu;
Prior g_prior;
double lg10(double v) { return std::log10(std::max(v, 1.0)); }
}  // namespace

bool features(const Equation& E, const std::vector<Arg>& args, double* x) {
    if (!E.valid) return false;
    const std::string eq(E.text.data(), E.text_len);
    const auto arrow = eq.find("->");
    if (arrow == std::string::npos || args.empty() || args.size() > 8) return false;
    std::vector<std::string> ins; { std::string cur; for (char c : eq.substr(0, arrow)) { if (c == ',') { ins.push_back(cur); cur.clear(); } else cur += c; } ins.push_back(cur); }
    const std::string out = eq.substr(arrow + 2);
    if (ins.size() != args.size()) return false;
    struct Op { bool sparse; std::vector<double> dims; double rho, nnz; };
    std::vector<Op> ops;
    for (std::size_t j = 0; j < args.size(); ++j) {
        Op o; const Arg& a = args[j];
        if (a.sparse) { o.sparse = true; for (auto d : a.sparse->dims) o.dims.push_back(static_cast<double>(d)); }
        else { o.sparse = false; for (auto d : a.dense_dims) o.dims.push_back(static_cast<double>(d)); }
        if (o.dims.size() != ins[j].size()) return false;
        double n = 1; for (double d : o.dims) n *= d;
        o.rho = o.sparse && n > 0 ? static_cast<double>(a.sparse->nnz()) / n : 1.0;
        o.nnz = n * o.rho; ops.push_back(std::move(o));
    }
    std::map<char, double> ext; std::map<char, int> cnt;
    for (std::size_t j = 0; j < ins.size(); ++j) for (std::size_t i = 0; i < ins[j].size(); ++i) ext[ins[j][i]] = ops[j].dims[i];
    for (auto& [c, e] : ext) { (void)e; int k = 0; for (auto& s : ins) if (s.find(c) != std::string::npos) ++k; cnt[c] = k; }
    int n_batch = 0, n_contr = 0; double flops = 1;
    for (auto& [c, e] : ext) { flops *= e; if (out.find(c) == std::string::npos) ++n_contr; else if (cnt[c] >= static_cast<int>(ins.size())) ++n_batch; }
    double outc = 1; for (char c : out) outc *= ext.count(c) ? ext[c] : 1.0;
    double sw = flops; for (auto& o : ops) if (o.sparse) sw *= o.rho;
    double trans = 0;
    for (std::size_t j = 0; j < ins.size(); ++j) {
        if (!ops[j].sparse) continue;
        int min_c = 1 << 30, max_o = -1;
        for (std::size_t i = 0; i < ins[j].size(); ++i) { const char c = ins[j][i]; if (out.find(c) == std::string::npos) min_c = std::min<int>(min_c, static_cast<int>(i)); else if (cnt[c] == 1) max_o = std::max<int>(max_o, static_cast<int>(i)); }
        if (min_c != (1 << 30) && max_o >= 0 && min_c < max_o) trans = 1;
    }
    int p = 0;
    for (int j = 0; j < 3; ++j) {
        if (j < static_cast<int>(ops.size())) {
            const Op& o = ops[static_cast<std::size_t>(j)];
            x[p++] = o.sparse ? 1.0 : 0.0; x[p++] = static_cast<double>(o.dims.size());
            for (int i = 0; i < 8; ++i) x[p++] = i < static_cast<int>(o.dims.size()) ? std::log2(o.dims[static_cast<std::size_t>(i)]) : 0.0;
            x[p++] = std::log10(o.rho);
        } else for (int i = 0; i < 11; ++i) x[p++] = 0.0;
    }
    x[p++] = static_cast<double>(ins.size()); x[p++] = n_batch; x[p++] = n_contr; x[p++] = static_cast<double>(out.size()) - n_batch; x[p++] = trans;
    x[p++] = std::log10(flops); x[p++] = lg10(sw); x[p++] = lg10(outc);
    double dcells = 0; for (auto& o : ops) if (!o.sparse) { double n = 1; for (double d : o.dims) n *= d; dcells += n; }
    x[p++] = lg10(dcells);
    double sn = 0; for (auto& o : ops) sn += lg10(o.nnz);
    x[p++] = sn;
    for (int j = 0; j < 3; ++j) x[p++] = j < static_cast<int>(ops.size()) ? lg10(ops[static_cast<std::size_t>(j)].nnz) : 0.0;
    return p == kNumFeatures;
}

bool load_text(const std::string& json, std::string* why) {
    try {
        const YAML::Node n = YAML::Load(json);
        Prior P;
        for (const auto& f : n["feats"]) P.feats.push_back(f.as<int>());
        for (const auto& v : n["mu"]) P.mu.push_back(v.as<double>());
        for (const auto& v : n["sd"]) P.sd.push_back(v.as<double>());
        P.kappa = n["kappa"].as<double>(0.0);
        if (P.feats.size() != P.mu.size() || P.feats.size() != P.sd.size()) { if (why) *why = "prior: feats/mu/sd sizes differ"; return false; }
        for (const auto& r : n["routes"]) {
            Model m; for (const auto& v : r.second["w"]) m.w.push_back(v.as<double>());
            m.sig = r.second["sig"].as<double>(0.0);
            if (m.w.size() != P.feats.size() + 1) { if (why) *why = "prior: weight count of " + r.first.as<std::string>(); return false; }
            P.routes[alg52(r.first.as<std::string>())] = std::move(m);
        }
        for (int f : P.feats) if (f < 0 || f >= kNumFeatures) { if (why) *why = "prior: feature index out of range"; return false; }
        P.ok = !P.routes.empty();
        logds::sync::Guard<logds::sync::Mutex> lk(g_mu); g_prior = std::move(P);
        return true;
    } catch (const std::exception& e) { if (why) *why = std::string("prior: ") + e.what(); return false; }
}
bool load_file(const std::string& path, std::string* why) {
    std::ifstream in(path); if (!in) { if (why) *why = "prior: cannot open " + path; return false; }
    std::stringstream ss; ss << in.rdbuf(); return load_text(ss.str(), why);
}
static const char* const kPriorDefault =
#include "prior_default.inc"
;
static void ensure_default() {   // the compiled-in prior (prior_default.inc: a raw-string JSON literal, "" = none) is parsed once, on first use, unless a file was loaded before
    static logds::sync::OnceFlag once;
    logds::sync::call_once(once, [] { bool have; { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); have = g_prior.ok; } if (!have && kPriorDefault[0] != '\0') load_text(kPriorDefault); });
}
bool loaded() { ensure_default(); logds::sync::Guard<logds::sync::Mutex> lk(g_mu); return g_prior.ok; }
void clear() { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); g_prior = Prior(); }
bool predict_ms(std::uint64_t id, const double* x, double* ms) {
    ensure_default();
    logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
    if (!g_prior.ok) return false;
    const auto it = g_prior.routes.find(id); if (it == g_prior.routes.end()) return false;
    const Model& m = it->second; double s = m.w.back();
    for (std::size_t k = 0; k < g_prior.feats.size(); ++k) s += m.w[k] * (x[g_prior.feats[k]] - g_prior.mu[k]) / g_prior.sd[k];
    s += g_prior.kappa * m.sig;
    *ms = std::exp(s);
    return std::isfinite(*ms);
}
}  // namespace logds::AGREE::coo::prior
