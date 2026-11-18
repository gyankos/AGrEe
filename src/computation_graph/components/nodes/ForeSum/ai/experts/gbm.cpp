#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/gbm.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
namespace logds::AGREE::coo::routes::experts {
using json = nlohmann::json;
namespace {
constexpr double kZero = 1e-35;
// flattens one tree (recursive dump) into the booster's arrays; returns false on a malformed node
bool flatten(GbmBooster& b, const json& n, std::int32_t& out) {
    const std::int32_t me = static_cast<std::int32_t>(b.feat.size()); out = me;
    b.feat.push_back(-1); b.flag.push_back(0); b.thr.push_back(0); b.val.push_back(0); b.left.push_back(-1); b.right.push_back(-1); b.cat_off.push_back(0); b.cat_end.push_back(0);
    if (n.contains("leaf_value")) { b.val[static_cast<std::size_t>(me)] = n.at("leaf_value").get<double>(); return true; }
    if (!n.contains("split_feature") || !n.contains("left_child") || !n.contains("right_child")) return false;
    const std::size_t k = static_cast<std::size_t>(me);
    b.feat[k] = static_cast<std::int16_t>(n.at("split_feature").get<int>());
    const std::string dt = n.at("decision_type").get<std::string>(); const std::string mt = n.value("missing_type", std::string("None"));
    std::uint8_t f = 0; if (n.value("default_left", false)) f |= 2; f |= static_cast<std::uint8_t>((mt == "Zero" ? 1 : mt == "NaN" ? 2 : 0) << 2);
    if (dt == "==") {
        f |= 1; const std::string s = n.at("threshold").get<std::string>(); b.cat_off[k] = static_cast<std::int32_t>(b.cat_val.size());
        std::size_t p = 0; while (p <= s.size()) { std::size_t q = s.find("||", p); if (q == std::string::npos) q = s.size(); if (q > p) b.cat_val.push_back(std::stoi(s.substr(p, q - p))); p = q + 2; }
        b.cat_end[k] = static_cast<std::int32_t>(b.cat_val.size()); std::sort(b.cat_val.begin() + b.cat_off[k], b.cat_val.begin() + b.cat_end[k]);
    } else if (dt == "<=") b.thr[k] = n.at("threshold").get<double>(); else return false;
    b.flag[k] = f;
    std::int32_t l = 0, r = 0; if (!flatten(b, n.at("left_child"), l) || !flatten(b, n.at("right_child"), r)) return false;
    b.left[k] = l; b.right[k] = r; return true;
}
bool load_booster(GbmBooster& b, const json& dump, std::size_t nfeat_total) {
    b = GbmBooster{};
    for (const json& t : dump.at("tree_info")) { std::int32_t r = 0; b.root.push_back(static_cast<std::int32_t>(b.feat.size())); if (!flatten(b, t.at("tree_structure"), r)) return false; }
    for (std::size_t i = 0; i < b.feat.size(); ++i) if (b.feat[i] >= 0 && static_cast<std::size_t>(b.feat[i]) >= nfeat_total) return false;
    return true;
}
}  // namespace

double GbmBooster::raw(const double* x) const {
    double s = 0;
    for (const std::int32_t r : root) {
        std::size_t i = static_cast<std::size_t>(r);
        while (feat[i] >= 0) {
            const double v = x[feat[i]]; const std::uint8_t f = flag[i]; bool go_left;
            if (f & 1) {   // categorical: NaN (missing type NaN) / negative -> right; NaN otherwise counts as category 0
                if (std::isnan(v) && ((f >> 2) & 3) == 2) go_left = false;
                else { const int c = std::isnan(v) ? 0 : static_cast<int>(v); go_left = c >= 0 && std::binary_search(cat_val.begin() + cat_off[i], cat_val.begin() + cat_end[i], c); }
            } else {
                const int mt = (f >> 2) & 3; double u = v; bool miss = false;
                if (std::isnan(u)) { if (mt != 2) u = 0.0; else miss = true; }
                if (!miss && mt == 1 && u >= -kZero && u <= kZero) miss = true;
                go_left = miss ? (f & 2) != 0 : u <= thr[i];
            }
            i = static_cast<std::size_t>(go_left ? left[i] : right[i]);
        }
        s += val[i];
    }
    return s;
}

double GbmModel::predict(const double* x, double* qout) const {
    const std::size_t n = q.size();
    for (std::size_t j = 0; j < n; ++j) qout[j] = q[j].raw(x) + init[j];
    std::sort(qout, qout + n);
    if (!has_ok) return ok_const;
    return 1.0 / (1.0 + std::exp(-ok.raw(x)));
}

LoadError GbmModel::load(const std::string& path) {
    std::ifstream f(path); if (!f) return LoadError::CannotOpen;
    json j; try { j = json::parse(f); } catch (...) { return LoadError::ReadError; }
    try {
        if (j.value("format", std::string()) != "gbm_experts 1") return LoadError::NotExperts;
        GbmModel m;
        for (const json& s : j.at("features")) m.features.push_back(s.get<std::string>());
        const std::size_t nt = m.features.size() + 1;       // + the route column
        static const char* sp[6] = {"thr", "pin", "legacy", "dense_out", "native_row", "rep"};
        m.special.assign(m.features.size(), -1); m.order.resize(m.features.size());
        for (std::size_t i = 0; i < m.features.size(); ++i) { m.order[i] = static_cast<int>(i); for (int k = 0; k < 6; ++k) if (m.features[i] == sp[k]) m.special[i] = k; }
        std::sort(m.order.begin(), m.order.end(), [&](int a, int b) { return m.features[a] < m.features[b]; });
        const json& rt = j.at("routes"); for (std::size_t i = 0; i < rt.size(); ++i) m.routes.emplace_back(id52(rt[i].get<std::string>()), static_cast<int>(i));   // the code is the position in the file
        std::sort(m.routes.begin(), m.routes.end());
        for (std::size_t i = 1; i < m.routes.size(); ++i) if (m.routes[i].first == m.routes[i - 1].first) return LoadError::BadExpertKey;   // two names with one id
        for (const json& t : j.at("taus")) m.taus.push_back(t.get<double>());
        for (const json& t : j.at("init")) m.init.push_back(t.get<double>());
        if (m.taus.empty() || m.taus.size() != m.init.size() || j.at("quantile").size() != m.taus.size()) return LoadError::BadTimeModel;
        for (const json& d : j.at("quantile")) { m.q.emplace_back(); if (!load_booster(m.q.back(), d, nt)) return LoadError::BadTree; }
        { auto near = [&](double t) { int b = 0; for (std::size_t i = 1; i < m.taus.size(); ++i) if (std::fabs(m.taus[i] - t) < std::fabs(m.taus[static_cast<std::size_t>(b)] - t)) b = static_cast<int>(i); return b; };
          m.i25 = near(0.25); m.i50 = near(0.5); m.i75 = near(0.75); }   // the taus are stored ascending, so the output order (sorted) is the tau order
        const json& ok = j.at("ok");
        if (ok.contains("model") && !ok.at("model").is_null()) { if (!load_booster(m.ok, ok.at("model"), nt)) return LoadError::BadOkModel; m.has_ok = true; }
        else m.ok_const = ok.value("const", 1.0);
        *this = std::move(m);
    } catch (...) { return LoadError::BadExpert; }
    return LoadError::Ok;
}

bool gbm_parity(const GbmModel& m, const std::string& csv, GbmParity& out) {
    std::ifstream f(csv); std::size_t n = 0, d = 0, k = 0; if (!(f >> n >> d >> k) || d != m.features.size() + 1 || k != m.taus.size()) return false;
    out = GbmParity{}; std::vector<double> x(d), q(k), qp(k); std::string tok;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c = 0; c < d; ++c) { if (!(f >> tok)) return false; x[c] = std::stod(tok); }
        if (!(f >> tok) || tok != "|") return false;
        for (std::size_t c = 0; c < k; ++c) { if (!(f >> tok)) return false; qp[c] = std::stod(tok); }
        if (!(f >> tok) || tok != "|" || !(f >> tok)) return false; const double pp = std::stod(tok);
        const double p = m.predict(x.data(), q.data());
        for (std::size_t c = 0; c < k; ++c) out.max_q = std::max(out.max_q, std::fabs(q[c] - qp[c]));
        out.max_ok = std::max(out.max_ok, std::fabs(p - pp)); ++out.rows;
    }
    return true;
}
}  // namespace logds::AGREE::coo::routes::experts
