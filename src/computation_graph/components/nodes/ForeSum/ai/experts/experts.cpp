#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/experts.hpp"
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
LoadError read_forest(std::istream& in, std::size_t ntrees, Forest& F) {
    for (std::size_t t = 0; t < ntrees; ++t) {
        std::string kw; std::size_t n = 0;
        if (!(in >> kw >> n) || kw != "tree") { return LoadError::BadTree; }
        const std::int32_t base = static_cast<std::int32_t>(F.feat.size()); F.root.push_back(base);
        for (std::size_t i = 0; i < n; ++i) {
            int f, l, r; double th, v;
            if (!(in >> f >> th >> l >> r >> v)) { return LoadError::TruncatedTree; }
            F.feat.push_back(static_cast<std::int16_t>(f)); F.thr.push_back(th); F.val.push_back(v);
            F.left.push_back(f < 0 ? -1 : base + l); F.right.push_back(f < 0 ? -1 : base + r);
        }
    }
    return LoadError::Ok;
}
}  // namespace

LoadError Model::load(const std::string& path) {
    char magic[8] = {};
    { std::ifstream probe(path, std::ios::binary); if (!probe) { return LoadError::CannotOpen; } probe.read(magic, 8); if (probe.gcount() == 8 && std::equal(magic, magic + 8, kBinaryMagic)) return load_binary(path); }
    return load_text(path);
}
LoadError Model::load_text(const std::string& path) {
    std::ifstream in(path); if (!in) { return LoadError::CannotOpen; }
    Model m; std::string kw; int ver = 0;
    if (!(in >> kw >> ver) || kw != "experts" || ver != 1) { return LoadError::NotExperts; }
    std::string line; std::getline(in, line);
    if (!std::getline(in, line)) { return LoadError::BadFeatures; }
    { std::istringstream s(line); s >> kw; if (kw != "features") { return LoadError::BadFeatures; } std::string f; while (s >> f) m.features.push_back(f); }
    while (in >> kw) {
        if (kw != "expert") { return LoadError::BadExpert; }
        std::string key; std::size_t rows = 0; in >> key >> rows;
        const auto bar = key.rfind('|'); if (bar == std::string::npos) { return LoadError::BadExpertKey; }
        m.list.emplace_back(expert_id(id52(std::string_view(key).substr(0, bar)), std::atoi(key.c_str() + bar + 1)), Expert{}); Expert& e = m.list.back().second; e.rows = rows;
        std::size_t n = 0;
        if (!(in >> kw)) return LoadError::ReadError;
        if (kw == "time") { in >> n; if (const LoadError er = read_forest(in, n, e.time); er != LoadError::Ok) return er; }
        else if (kw == "consttime") { e.has_const_time = true; in >> e.const_time; }
        else if (kw != "notime") { return LoadError::BadTimeModel; }
        if (!(in >> kw)) return LoadError::ReadError;
        if (kw == "ok") { in >> n; if (const LoadError er = read_forest(in, n, e.ok); er != LoadError::Ok) return er; }
        else if (kw == "okconst") { e.has_okconst = true; in >> e.okconst; }
        else { return LoadError::BadOkModel; }
    }
    std::sort(m.list.begin(), m.list.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    m.finalize();
    *this = std::move(m); return LoadError::Ok;
}
void Model::finalize() {
    static const char* sp[] = {"thr", "pin", "legacy", "dense_out", "native_row", "rep"};
    special.assign(features.size(), -1); order.resize(features.size());
    for (std::size_t i = 0; i < features.size(); ++i) { order[i] = static_cast<int>(i); for (int k = 0; k < 6; ++k) if (features[i] == sp[k]) special[i] = k; }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return features[a] < features[b]; });
}
const Expert* Model::find(const std::string& name_bwd) const {
    const auto bar = name_bwd.rfind('|'); if (bar == std::string::npos) return nullptr;
    return find(expert_id(id52(std::string_view(name_bwd).substr(0, bar)), std::atoi(name_bwd.c_str() + bar + 1)));
}
}  // namespace logds::AGREE::coo::routes::experts
