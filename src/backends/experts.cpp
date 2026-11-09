#include "logds/AGREE/backends/experts.hpp"
#include <cmath>
#include <fstream>
#include <sstream>
namespace logds::AGREE::coo::routes::experts {

void Forest::predict(const float* x, double& mean, double& sd) const {
    double s = 0, s2 = 0; const std::size_t n = root.size();
    for (std::size_t t = 0; t < n; ++t) {
        std::int32_t i = root[t];
        while (feat[static_cast<std::size_t>(i)] >= 0) { const std::size_t k = static_cast<std::size_t>(i); i = static_cast<double>(x[feat[k]]) <= thr[k] ? left[k] : right[k]; }
        const double v = val[static_cast<std::size_t>(i)]; s += v; s2 += v * v;
    }
    mean = n ? s / static_cast<double>(n) : 0.0;
    sd = n ? std::sqrt(std::max(0.0, s2 / static_cast<double>(n) - mean * mean)) : 0.0;
}

std::string expert_key(const std::string& route, int bwd) {
    std::vector<std::string> p; std::size_t a = 0;
    for (;;) { const auto d = route.find('.', a); p.push_back(route.substr(a, d == std::string::npos ? d : d - a)); if (d == std::string::npos) break; a = d + 1; }
    std::string algo = route;
    if (route.rfind("legacy.", 0) == 0 && p.size() == 3) algo = p[1];
    else if (route.rfind("plan.", 0) == 0 && p.size() == 4) algo = p[1] + "." + p[2];
    return algo + "|" + std::to_string(bwd);
}

namespace {
bool read_forest(std::istream& in, std::size_t ntrees, Forest& F, std::string* why) {
    for (std::size_t t = 0; t < ntrees; ++t) {
        std::string kw; std::size_t n = 0;
        if (!(in >> kw >> n) || kw != "tree") { if (why) *why = "expected 'tree <nodes>'"; return false; }
        const std::int32_t base = static_cast<std::int32_t>(F.feat.size()); F.root.push_back(base);
        for (std::size_t i = 0; i < n; ++i) {
            int f, l, r; double th, v;
            if (!(in >> f >> th >> l >> r >> v)) { if (why) *why = "truncated tree"; return false; }
            F.feat.push_back(static_cast<std::int16_t>(f)); F.thr.push_back(th); F.val.push_back(v);
            F.left.push_back(f < 0 ? -1 : base + l); F.right.push_back(f < 0 ? -1 : base + r);
        }
    }
    return true;
}
}  // namespace

bool Model::load(const std::string& path, std::string* why) {
    std::ifstream in(path); if (!in) { if (why) *why = "cannot open " + path; return false; }
    Model m; std::string kw; int ver = 0;
    if (!(in >> kw >> ver) || kw != "experts" || ver != 1) { if (why) *why = "not an experts file"; return false; }
    std::string line; std::getline(in, line);
    if (!std::getline(in, line)) { if (why) *why = "no features"; return false; }
    { std::istringstream s(line); s >> kw; if (kw != "features") { if (why) *why = "expected 'features'"; return false; } std::string f; while (s >> f) m.features.push_back(f); }
    while (in >> kw) {
        if (kw != "expert") { if (why) *why = "expected 'expert', got " + kw; return false; }
        std::string key; std::size_t rows = 0; in >> key >> rows;
        Expert& e = m.expert[key]; e.rows = rows;
        std::size_t n = 0;
        if (!(in >> kw)) return false;
        if (kw == "time") { in >> n; if (!read_forest(in, n, e.time, why)) return false; }
        else if (kw == "consttime") { e.has_const_time = true; in >> e.const_time; }
        else if (kw != "notime") { if (why) *why = "expected the time model of " + key; return false; }
        if (!(in >> kw)) return false;
        if (kw == "ok") { in >> n; if (!read_forest(in, n, e.ok, why)) return false; }
        else if (kw == "okconst") { e.has_okconst = true; in >> e.okconst; }
        else { if (why) *why = "expected the ok model of " + key; return false; }
    }
    *this = std::move(m); return true;
}

}  // namespace logds::AGREE::coo::routes::experts
