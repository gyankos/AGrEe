#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/students.hpp"
#include <cmath>
#include <fstream>
#include <sstream>

namespace logds::AGREE::coo::routes::experts {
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
        if (kw == "head") {   // extra linear head on the trunk activation (the input width of the last-but-one layer's output)
            std::string nm; Layer L; in >> nm >> L.in >> L.out; if (nm != "valid" && nm != "surr") return LoadError::BadLayer;
            if (s.layer.size() < 2 || L.in != s.layer[s.layer.size() - 2].out || L.out != nr) return LoadError::LayerMismatch;
            L.w.resize(static_cast<std::size_t>(L.in) * L.out); L.b.resize(L.out); for (auto& v : L.w) in >> v; for (auto& v : L.b) in >> v;
            (nm == "valid" ? s.hv : s.hs) = std::move(L); continue;
        }
        if (kw == "router") { std::string k2; for (int i = 0; i < 3; ++i) { double v; in >> k2 >> v; if (k2 == "delta") s.delta = v; else if (k2 == "pmin") s.p_min = v; else if (k2 == "ood") s.ood_tau = v; else return LoadError::BadStudent; } continue; }
        if (kw != "layer") { return LoadError::BadLayer; }
        Layer L; in >> L.in >> L.out; if (L.in != prev) { return LoadError::LayerMismatch; }
        L.w.resize(static_cast<std::size_t>(L.in) * L.out); L.b.resize(L.out);
        for (auto& v : L.w) in >> v; for (auto& v : L.b) in >> v;
        prev = L.out; s.layer.push_back(std::move(L));
    }
    if (!in.eof() && in.fail() && !in.eof()) { return LoadError::ReadError; }
    if (s.layer.empty() || prev != nr) { return LoadError::OutputWidth; }
    if (!s.hv.w.empty() || !s.hs.w.empty()) { if (s.hv.w.empty() || s.hs.w.empty()) return LoadError::BadLayer; s.has_heads = true; }
    *this = std::move(s); return LoadError::Ok;
}
namespace {
inline void dense(const Student::Layer& L, const std::vector<float>& a, std::vector<float>& z, bool silu) {
    z.assign(L.out, 0.f);
    for (int o = 0; o < L.out; ++o) {
        const float* w = &L.w[static_cast<std::size_t>(o) * L.in]; float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; int i = 0;     // 8 independent partial sums: vectorises without -ffast-math
        for (; i + 8 <= L.in; i += 8) for (int j = 0; j < 8; ++j) acc[j] += w[i + j] * a[i + j];
        float s = L.b[o] + ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])); for (; i < L.in; ++i) s += w[i] * a[i];
        z[o] = silu ? s / (1.f + std::exp(-s)) : s;
    }
}
}  // namespace
double Student::ood(const double* raw) const {
    double m = 0; for (std::size_t i = 0; i < features.size(); ++i) { const double x = raw[i]; m = std::max(m, std::fabs(((x < 0 ? -1.0 : x > 0 ? 1.0 : 0.0) * std::log1p(std::fabs(x)) - mu[i]) / sd[i])); } return m;
}
void Student::forward(const double* raw, std::vector<float>& u, std::vector<float>* valid, std::vector<float>* surr) const {
    std::vector<float> a(features.size()), z;
    for (std::size_t i = 0; i < a.size(); ++i) { const double x = raw[i]; a[i] = static_cast<float>(((x < 0 ? -1.0 : x > 0 ? 1.0 : 0.0) * std::log1p(std::fabs(x)) - mu[i]) / sd[i]); }
    for (std::size_t k = 0; k + 1 < layer.size(); ++k) { dense(layer[k], a, z, true); a.swap(z); }   // trunk
    dense(layer.back(), a, u, false);
    if (valid && has_heads) { dense(hv, a, *valid, false); for (float& v : *valid) v = 1.f / (1.f + std::exp(-v)); }
    if (surr && has_heads) dense(hs, a, *surr, false);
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

}  // namespace logds::AGREE::coo::routes::experts
