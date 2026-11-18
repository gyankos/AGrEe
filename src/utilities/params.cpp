#include "logds/AGREE/utilities/params.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace logds::AGREE {

namespace {
[[noreturn]] void type_error(std::string_view want, const ParamValue& v) {
    throw std::invalid_argument(std::format("Parametro di tipo errato: atteso {}, ricevuto '{}'", want, v.to_string()));
}
}  // namespace

double ParamValue::as_double() const {
    if (auto* d = std::get_if<double>(&v_)) return *d;
    if (auto* i = std::get_if<std::int64_t>(&v_)) return static_cast<double>(*i);
    type_error("numero", *this);
}
std::int64_t ParamValue::as_int() const {
    if (auto* i = std::get_if<std::int64_t>(&v_)) return *i;
    if (auto* d = std::get_if<double>(&v_); d && *d == static_cast<double>(static_cast<std::int64_t>(*d))) return static_cast<std::int64_t>(*d);
    type_error("intero", *this);
}
bool ParamValue::as_bool() const {
    if (auto* b = std::get_if<bool>(&v_)) return *b;
    type_error("bool", *this);
}
const std::string& ParamValue::as_string() const {
    if (auto* s = std::get_if<std::string>(&v_)) return *s;
    type_error("stringa", *this);
}
const std::vector<std::int64_t>& ParamValue::as_ints() const {
    if (auto* l = std::get_if<std::vector<std::int64_t>>(&v_)) return *l;
    type_error("lista di interi", *this);
}

std::string ParamValue::to_string() const {
    return std::visit(
        [](const auto& v) -> std::string {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::string>) return v;
            else if constexpr (std::is_same_v<T, bool>) return v ? "true" : "false";
            else if constexpr (std::is_same_v<T, std::vector<std::int64_t>>) {
                std::string s = "[";
                for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
                return s + "]";
            } else return std::format("{}", v);
        },
        v_);
}

ParamBag& ParamBag::set(std::string key, ParamValue v) {
    items_.insert_or_assign(std::move(key), std::move(v));
    return *this;
}
bool ParamBag::has(std::string_view key) const { return items_.find(key) != items_.end(); }
const ParamValue* ParamBag::find(std::string_view key) const {
    auto it = items_.find(key);
    return it == items_.end() ? nullptr : &it->second;
}
double ParamBag::get_double(std::string_view key, double def) const {
    auto* v = find(key);
    return v ? v->as_double() : def;
}
std::int64_t ParamBag::get_int(std::string_view key, std::int64_t def) const {
    auto* v = find(key);
    return v ? v->as_int() : def;
}
bool ParamBag::get_bool(std::string_view key, bool def) const {
    auto* v = find(key);
    return v ? v->as_bool() : def;
}
std::string ParamBag::get_string(std::string_view key, std::string def) const {
    auto* v = find(key);
    return v ? v->as_string() : std::move(def);
}
std::vector<std::int64_t> ParamBag::get_ints(std::string_view key, std::vector<std::int64_t> def) const {
    auto* v = find(key);
    return v ? v->as_ints() : std::move(def);
}
void ParamBag::require_only(std::span<const std::string_view> accepted, std::string_view who) const {
    for (auto& [n, _] : items_)
        if (std::find(accepted.begin(), accepted.end(), n) == accepted.end())
            throw std::invalid_argument(std::format("{}: parametro inatteso '{}'", who, n));
}

std::array<std::pair<std::string_view, std::optional<double>*>, OptimizerParams::kCount> OptimizerParams::named() {
    return {{{"lr", &lr}, {"weight_decay", &weight_decay}, {"momentum", &momentum}, {"alpha", &alpha}, {"beta1", &beta1},
             {"beta2", &beta2}, {"eps", &eps}, {"growth_rate", &growth_rate}, {"threshold", &threshold}, {"push_sign", &push_sign}}};
}
std::array<std::pair<std::string_view, const std::optional<double>*>, OptimizerParams::kCount> OptimizerParams::named() const {
    return {{{"lr", &lr}, {"weight_decay", &weight_decay}, {"momentum", &momentum}, {"alpha", &alpha}, {"beta1", &beta1},
             {"beta2", &beta2}, {"eps", &eps}, {"growth_rate", &growth_rate}, {"threshold", &threshold}, {"push_sign", &push_sign}}};
}

void set_param(OptimizerParams& p, std::string_view key, double value) {
    for (auto& [n, slot] : p.named())
        if (n == key) {
            *slot = value;
            return;
        }
    throw std::invalid_argument(std::format("Parametro sconosciuto '{}'", key));
}
std::map<std::string, double> params_to_map(const OptimizerParams& p) {
    std::map<std::string, double> m;
    for (auto& [n, slot] : p.named())
        if (*slot) m.emplace(std::string(n), **slot);
    return m;
}
void require_only(const OptimizerParams& p, std::span<const std::string_view> accepted, std::string_view who) {
    for (auto& [n, slot] : p.named()) {
        if (!*slot) continue;
        if (std::find(accepted.begin(), accepted.end(), n) == accepted.end())
            throw std::invalid_argument(std::format("{}: parametro inatteso '{}'", who, n));
    }
}

}  // namespace logds::AGREE
