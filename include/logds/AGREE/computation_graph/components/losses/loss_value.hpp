// loss_value.hpp - the VALUE of a loss, for the training curves. The engine only needs gradients (LossFunction::backward): this is the function each of them is the derivative of, evaluated on
// flattened values. For monitoring only (never on a training path); tests/test_language.cpp checks every one of them against backward() by finite differences.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include "logds/AGREE/utilities/params.hpp"

namespace logds::AGREE {

// pred and target: the cells in row-major order; classes: the size of the last axis; params: the resolved ones (LossFunction::effective_params). nullopt: a loss without a value here
inline std::optional<double> loss_value(std::string_view type, const LossParams& P, const std::vector<float>& pred, const std::vector<float>& target, std::size_t classes) {
    using Fn = double (*)(const LossParams&, const std::vector<float>&, const std::vector<float>&, std::size_t);
    static constexpr auto log_softmax = [](const std::vector<float>& x, std::size_t row, std::size_t k) {
        std::vector<double> r(x.begin() + static_cast<std::ptrdiff_t>(row * k), x.begin() + static_cast<std::ptrdiff_t>((row + 1) * k));
        const double m = *std::max_element(r.begin(), r.end()); double s = 0; for (double v : r) s += std::exp(v - m);
        for (double& v : r) v = v - m - std::log(s);
        return r;
    };
    static const std::map<std::string, std::pair<bool, Fn>, std::less<>> table = {      // name -> (needs a target, value)
        {"mae", {true, [](const LossParams&, const auto& p, const auto& t, std::size_t) { double s = 0; for (std::size_t i = 0; i < p.size(); ++i) s += std::fabs(double(p[i]) - t[i]); return s / double(p.size()); }}},
        {"huber", {true, [](const LossParams& P, const auto& p, const auto& t, std::size_t) {
            const double d = P.get_double("delta", 1.0); double s = 0; for (std::size_t i = 0; i < p.size(); ++i) { const double e = std::fabs(double(p[i]) - t[i]); s += e <= d ? 0.5 * e * e : d * (e - 0.5 * d); } return s / double(p.size()); }}},
        {"cross_entropy", {true, [](const LossParams&, const auto& p, const auto& t, std::size_t k) { double s = 0; const std::size_t n = p.size() / k; for (std::size_t r = 0; r < n; ++r) { const auto l = log_softmax(p, r, k); for (std::size_t c = 0; c < k; ++c) s -= t[r * k + c] * l[c]; } return s / double(n); }}},
        {"kl_divergence_logits", {true, [](const LossParams&, const auto& p, const auto& t, std::size_t k) { double s = 0; const std::size_t n = p.size() / k; for (std::size_t r = 0; r < n; ++r) { const auto l = log_softmax(p, r, k), q = log_softmax(t, r, k); for (std::size_t c = 0; c < k; ++c) s += std::exp(q[c]) * (q[c] - l[c]); } return s / double(n); }}},
        {"focal", {true, [](const LossParams& P, const auto& p, const auto& t, std::size_t) {
            const double g = P.get_double("gamma", 2.0), a = P.get_double("alpha", 0.25); double s = 0;
            for (std::size_t i = 0; i < p.size(); ++i) { const double x = std::clamp(double(p[i]), 1e-6, 1 - 1e-6); s -= t[i] * a * std::pow(1 - x, g) * std::log(x) + (1 - t[i]) * (1 - a) * std::pow(x, g) * std::log(1 - x); } return s / double(p.size()); }}},
        {"dice_f1", {true, [](const LossParams& P, const auto& p, const auto& t, std::size_t) { const double e = P.get_double("eps", 1e-6); double i = 0, s = 0; for (std::size_t k = 0; k < p.size(); ++k) { i += double(p[k]) * t[k]; s += double(p[k]) + t[k]; } return 1 - (2 * i + e) / (s + e); }}},
        {"fuzzy_hinge", {false, [](const LossParams& P, const auto& p, const auto&, std::size_t) { const double m = P.get_double("margin_threshold", 0.9); double s = 0; for (float x : p) s += std::max(0.0, m - x); return s / double(p.size()); }}},
        {"semantic_consistency", {false, [](const LossParams& P, const auto& p, const auto&, std::size_t) { const double e = P.get_double("eps", 1e-5); double s = 0; for (float x : p) s -= std::log(std::clamp(double(x), e, 1.0)); return s / double(p.size()); }}},
    };
    const auto f = table.find(type);
    if (f == table.end() || pred.empty() || classes == 0 || pred.size() % classes || (f->second.first && target.size() != pred.size())) return std::nullopt;
    return f->second.second(P, pred, target, classes);
}

}  // namespace logds::AGREE
