// params.hpp - replacement for Python's **kwargs.
//
//  * ParamBag (aliased OpParams / LossParams): a typed, name-keyed bag for operator and loss
//    parameters. Values are double | int | bool | string | list-of-int. Each class declares the names it
//    accepts (kParams) and unknown names are rejected, exactly like Python's TypeError for an
//    unexpected keyword argument.
//        OpOptions{.parents = {"A"}, .params = {{"mode", "SUB"}, {"scalar", 1.0}, {"lhs", false}}}
//  * OptimizerParams: plain aggregate of std::optional<double> filled with C++20 designated
//    initialisers: OptimizerParams{.lr = 0.005, .weight_decay = 0.1} (declaration order matters).
//
// Non-template code lives in src/params.cpp.
#pragma once
#include <array>
#include <cstdint>
#include <concepts>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace logds::AGREE {

class ParamValue {
public:
    using Variant = std::variant<double, std::int64_t, bool, std::string, std::vector<std::int64_t>>;

    ParamValue() = default;
    ParamValue(bool v) : v_(v) {}
    template <std::integral T>
        requires(!std::same_as<T, bool>)
    ParamValue(T v) : v_(static_cast<std::int64_t>(v)) {}
    template <std::floating_point T>
    ParamValue(T v) : v_(static_cast<double>(v)) {}
    ParamValue(std::string v) : v_(std::move(v)) {}
    ParamValue(const char* v) : v_(std::string(v)) {}
    ParamValue(std::vector<std::int64_t> v) : v_(std::move(v)) {}
    ParamValue(std::initializer_list<std::int64_t> v) : v_(std::vector<std::int64_t>(v)) {}

    double as_double() const;
    std::int64_t as_int() const;
    bool as_bool() const;
    const std::string& as_string() const;
    const std::vector<std::int64_t>& as_ints() const;

    std::string to_string() const;  // human readable, used by .dot labels
    const Variant& variant() const { return v_; }
    bool operator==(const ParamValue&) const = default;

private:
    Variant v_;
};

class ParamBag {
public:
    ParamBag() = default;
    ParamBag(std::initializer_list<std::pair<const std::string, ParamValue>> init) : items_(init) {}

    ParamBag& set(std::string key, ParamValue v);
    bool has(std::string_view key) const;
    const ParamValue* find(std::string_view key) const;
    const std::map<std::string, ParamValue, std::less<>>& items() const { return items_; }
    bool empty() const { return items_.empty(); }

    // typed accessors with defaults (a missing key yields the default; a wrongly typed value throws)
    double get_double(std::string_view key, double def) const;
    std::int64_t get_int(std::string_view key, std::int64_t def) const;
    bool get_bool(std::string_view key, bool def) const;
    std::string get_string(std::string_view key, std::string def) const;
    std::vector<std::int64_t> get_ints(std::string_view key, std::vector<std::int64_t> def) const;

    // Python raises TypeError for an unexpected keyword argument; we mimic that.
    void require_only(std::span<const std::string_view> accepted, std::string_view who) const;

private:
    std::map<std::string, ParamValue, std::less<>> items_;
};

using OpParams   = ParamBag;
using LossParams = ParamBag;

struct OptimizerParams {
    std::optional<double> lr, weight_decay, momentum, alpha, beta1, beta2, eps, growth_rate, threshold, push_sign;

    static constexpr std::size_t kCount = 10;
    std::array<std::pair<std::string_view, std::optional<double>*>, kCount> named();
    std::array<std::pair<std::string_view, const std::optional<double>*>, kCount> named() const;
};

void set_param(OptimizerParams& p, std::string_view key, double value);
std::map<std::string, double> params_to_map(const OptimizerParams& p);
void require_only(const OptimizerParams& p, std::span<const std::string_view> accepted, std::string_view who);

// add_operation(...) named options: parent_op_names + **kwargs
struct OpOptions {
    std::vector<std::string> parents;
    OpParams params;
};
// register_parameter(..., requires_grad=True)
struct ParamOptions {
    bool requires_grad = true;
};

}  // namespace logds::AGREE
