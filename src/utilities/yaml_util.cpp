#include "logds/AGREE/utilities/yaml_util.hpp"

#include <algorithm>
#include <cctype>

namespace logds::AGREE::yaml {

YAML::Node shape_to_yaml(const Shape& s) {
    YAML::Node n(YAML::NodeType::Sequence);
    for (auto& d : s) {
        if (auto* sym = std::get_if<std::string>(&d)) n.push_back(*sym);
        else n.push_back(std::get<std::int64_t>(d));
    }
    n.SetStyle(YAML::EmitterStyle::Flow);
    return n;
}
Shape shape_from_yaml(const YAML::Node& n) {
    Shape s;
    for (auto&& e : n) {
        const std::string t = e.Scalar();
        const bool numeric = !t.empty() && std::all_of(t.begin(), t.end(), [](unsigned char c) { return std::isdigit(c); });
        if (numeric) s.emplace_back(static_cast<std::int64_t>(std::stoll(t)));
        else s.emplace_back(t);
    }
    return s;
}
IntShape int_shape_from_yaml(const YAML::Node& n) {
    IntShape s;
    for (auto&& e : n) s.push_back(e.as<std::int64_t>());
    return s;
}
YAML::Node floats_to_yaml(const std::vector<float>& v) {
    YAML::Node n(YAML::NodeType::Sequence);
    for (float f : v) n.push_back(f);  // yaml-cpp writes floats with max_digits10: bit-exact round trip
    n.SetStyle(YAML::EmitterStyle::Flow);
    return n;
}
YAML::Node map_to_yaml(const std::map<std::string, double>& m) {
    YAML::Node n(YAML::NodeType::Map);
    for (auto& [k, v] : m) n[k] = v;
    n.SetStyle(YAML::EmitterStyle::Flow);
    return n;
}

YAML::Node param_value_to_yaml(const ParamValue& v) {
    return std::visit(
        [](const auto& x) -> YAML::Node {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, std::vector<std::int64_t>>) {
                YAML::Node n(YAML::NodeType::Sequence);
                for (auto i : x) n.push_back(i);
                n.SetStyle(YAML::EmitterStyle::Flow);
                return n;
            } else if constexpr (std::is_same_v<T, std::string>) {
                YAML::Node n(x);
                n.SetTag("!");  // forces a quoted scalar so that "1" / ">" / "true" stay strings on reload
                return n;
            } else return YAML::Node(x);
        },
        v.variant());
}

ParamValue param_value_from_yaml(const YAML::Node& n) {
    if (n.IsSequence()) {
        std::vector<std::int64_t> v;
        for (auto&& e : n) v.push_back(e.as<std::int64_t>());
        return ParamValue(std::move(v));
    }
    const std::string& t = n.Scalar();
    if (n.Tag() == "!") return ParamValue(t);  // quoted scalar: always a string
    if (t == "true" || t == "false") return ParamValue(t == "true");
    try {
        std::size_t pos = 0;
        const long long i = std::stoll(t, &pos);
        if (pos == t.size()) return ParamValue(static_cast<std::int64_t>(i));
    } catch (...) {}
    try {
        std::size_t pos = 0;
        const double d = std::stod(t, &pos);
        if (pos == t.size()) return ParamValue(d);
    } catch (...) {}
    return ParamValue(t);
}

YAML::Node bag_to_yaml(const ParamBag& bag) {
    YAML::Node n(YAML::NodeType::Map);
    for (auto& [k, v] : bag.items()) n[k] = param_value_to_yaml(v);
    n.SetStyle(YAML::EmitterStyle::Flow);
    return n;
}
ParamBag bag_from_yaml(const YAML::Node& n) {
    ParamBag bag;
    if (n && n.IsMap())
        for (auto&& kv : n) bag.set(kv.first.as<std::string>(), param_value_from_yaml(kv.second));
    return bag;
}
void optimizer_params_from_yaml(const YAML::Node& n, OptimizerParams& out) {
    if (n && n.IsMap())
        for (auto&& kv : n) set_param(out, kv.first.as<std::string>(), kv.second.as<double>());
}

}  // namespace logds::AGREE::yaml
