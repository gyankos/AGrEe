#include "logds/AGREE/backends/experts.hpp"
#include "logds/AGREE/backends/gateway.hpp"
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
    static const char* sp[] = {"thr", "pin", "legacy", "dense_out", "native_row", "rep"};
    m.special.assign(m.features.size(), -1); m.order.resize(m.features.size());
    for (std::size_t i = 0; i < m.features.size(); ++i) { m.order[i] = static_cast<int>(i); for (int k = 0; k < 6; ++k) if (m.features[i] == sp[k]) m.special[i] = k; }
    std::sort(m.order.begin(), m.order.end(), [&](int a, int b) { return m.features[a] < m.features[b]; });
    *this = std::move(m); return LoadError::Ok;
}
const Expert* Model::find(const std::string& name_bwd) const {
    const auto bar = name_bwd.rfind('|'); if (bar == std::string::npos) return nullptr;
    return find(expert_id(id52(std::string_view(name_bwd).substr(0, bar)), std::atoi(name_bwd.c_str() + bar + 1)));
}
int Student::find(const std::string& cand) const {
    const auto at = cand.rfind('@'); const int T = at == std::string::npos ? 1 : std::max(1, std::atoi(cand.c_str() + at + 1));
    return find(student_id(id52(std::string_view(cand).substr(0, at)), T));
}

LoadError Student::load(const std::string& path) {
    std::ifstream in(path); if (!in) { return LoadError::CannotOpen; }
    Student s; std::string kw, line; int nr = 0;
    if (!(in >> kw) || kw != "student") { return LoadError::NotStudent; }
    std::getline(in, line); in >> kw >> std::ws; if (kw != "features") { return LoadError::BadFeatures; }
    std::getline(in, line); { std::istringstream ss(line); std::string f; while (ss >> f) s.features.push_back(f); }
    const std::size_t nf = s.features.size();
    in >> kw; if (kw != "mu") return LoadError::BadStudent; s.mu.resize(nf); for (auto& v : s.mu) in >> v;
    in >> kw; if (kw != "sd") return LoadError::BadStudent; s.sd.resize(nf); for (auto& v : s.sd) in >> v;
    in >> kw >> s.tau; if (kw != "tau") return LoadError::BadStudent;
    in >> kw >> nr; if (kw != "routes" || nr <= 0) return LoadError::BadStudent;
    s.routes.resize(nr); s.index.reserve(nr);
    for (int i = 0; i < nr; ++i) { in >> s.routes[i]; const auto at = s.routes[i].rfind('@'); const int T = at == std::string::npos ? 1 : std::max(1, std::atoi(s.routes[i].c_str() + at + 1)); s.index.emplace_back(student_id(id52(std::string_view(s.routes[i]).substr(0, at)), T), i); }
    std::sort(s.index.begin(), s.index.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    s.order.resize(nf); for (std::size_t i = 0; i < nf; ++i) s.order[i] = static_cast<int>(i);
    std::sort(s.order.begin(), s.order.end(), [&](int a, int b) { return s.features[a] < s.features[b]; });
    int prev = static_cast<int>(nf);
    while (in >> kw) {
        if (kw != "layer") { return LoadError::BadLayer; }
        Layer L; in >> L.in >> L.out; if (L.in != prev) { return LoadError::LayerMismatch; }
        L.w.resize(static_cast<std::size_t>(L.in) * L.out); L.b.resize(L.out);
        for (auto& v : L.w) in >> v; for (auto& v : L.b) in >> v;
        prev = L.out; s.layer.push_back(std::move(L));
    }
    if (!in.eof() && in.fail() && !in.eof()) { return LoadError::ReadError; }
    if (s.layer.empty() || prev != nr) { return LoadError::OutputWidth; }
    *this = std::move(s); return LoadError::Ok;
}
void Student::scores(const double* raw, std::vector<float>& out) const {
    std::vector<float> a(features.size()), z;
    for (std::size_t i = 0; i < a.size(); ++i) { const double x = raw[i]; a[i] = static_cast<float>(((x < 0 ? -1.0 : x > 0 ? 1.0 : 0.0) * std::log1p(std::fabs(x)) - mu[i]) / sd[i]); }
    for (std::size_t k = 0; k < layer.size(); ++k) {
        const Layer& L = layer[k]; z.assign(L.out, 0.f);
        for (int o = 0; o < L.out; ++o) {
            const float* w = &L.w[static_cast<std::size_t>(o) * L.in]; float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; int i = 0;     // 8 independent partial sums: vectorises without -ffast-math
            for (; i + 8 <= L.in; i += 8) for (int j = 0; j < 8; ++j) acc[j] += w[i + j] * a[i + j];
            float s = L.b[o] + ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])); for (; i < L.in; ++i) s += w[i] * a[i];
            z[o] = (k + 1 < layer.size()) ? s / (1.f + std::exp(-s)) : s;
        }
        a.swap(z);
    }
    out = std::move(a);
}

const char* to_string(LoadError e) {
    switch (e) {
        case LoadError::Ok: return "ok"; case LoadError::CannotOpen: return "cannot open the file"; case LoadError::NotExperts: return "not an experts file"; case LoadError::NotStudent: return "not a student file";
        case LoadError::BadFeatures: return "bad feature line"; case LoadError::BadExpert: return "expected 'expert'"; case LoadError::BadExpertKey: return "bad expert key"; case LoadError::BadTimeModel: return "bad time model";
        case LoadError::BadOkModel: return "bad ok model"; case LoadError::BadTree: return "expected 'tree <nodes>'"; case LoadError::TruncatedTree: return "truncated tree"; case LoadError::BadStudent: return "bad student header";
        case LoadError::BadLayer: return "expected 'layer'"; case LoadError::LayerMismatch: return "layer size mismatch"; case LoadError::OutputWidth: return "output width is not the route count"; case LoadError::ReadError: return "read error"; case LoadError::NotGateway: return "not a gateway file"; case LoadError::BadGateway: return "bad gateway file"; case LoadError::BadGatewayClass: return "unknown gateway class";
    }
    return "?";
}

DecisionModel::DecisionModel() = default;
DecisionModel::~DecisionModel() = default;
void DecisionModel::clear_gateway(int bwd) noexcept { if (bwd < 0) { g_[0].reset(); g_[1].reset(); } else g_[bwd > 0].reset(); }
DecisionModel& DecisionModel::instance() noexcept { static DecisionModel d; return d; }
LoadError DecisionModel::load_gateway(const std::string& path, int bwd) { auto g = std::make_unique<Gateway>(); if (const LoadError e = g->load(path); e != LoadError::Ok) return e; g_[bwd > 0] = std::move(g); return LoadError::Ok; }
LoadError DecisionModel::load_experts(const std::string& path) { auto m = std::make_unique<Model>(); if (const LoadError e = m->load(path); e != LoadError::Ok) return e; e_ = std::move(m); return LoadError::Ok; }
LoadError DecisionModel::load_student(const std::string& path, int bwd) { auto s = std::make_unique<Student>(); if (const LoadError e = s->load(path); e != LoadError::Ok) return e; s_[bwd > 0] = std::move(s); return LoadError::Ok; }
LoadError DecisionModel::init(const std::string& experts_path, const std::string& student_path) {
    auto m = std::make_unique<Model>(); if (const LoadError e = m->load(experts_path); e != LoadError::Ok) return e;
    std::unique_ptr<Student> s; if (!student_path.empty()) { s = std::make_unique<Student>(); if (const LoadError e = s->load(student_path); e != LoadError::Ok) return e; }
    e_ = std::move(m); if (s) s_[0] = std::move(s); return LoadError::Ok;
}

}  // namespace logds::AGREE::coo::routes::experts
