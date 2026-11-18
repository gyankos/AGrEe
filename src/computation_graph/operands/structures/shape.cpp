#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

#include <format>
#include <type_traits>

namespace logds::AGREE {

Shape to_shape(const IntShape& s) {
    Shape r;
    r.reserve(s.size());
    for (auto d : s) r.emplace_back(d);
    return r;
}
bool is_int(const Dim& d) { return std::holds_alternative<std::int64_t>(d); }

std::string repr(const Dim& d) {
    return std::visit(
        [](const auto& v) -> std::string {
            if constexpr (std::is_same_v<std::decay_t<decltype(v)>, std::string>) return "'" + v + "'";
            else return std::to_string(v);
        },
        d);
}
std::string repr(const Shape& s) {
    std::string out = "(";
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (i) out += ", ";
        out += repr(s[i]);
    }
    if (s.size() == 1) out += ",";
    return out + ")";
}
std::string repr(const IntShape& s) { return repr(to_shape(s)); }

std::string plain(const Dim& d) {
    return std::visit(
        [](const auto& v) -> std::string {
            if constexpr (std::is_same_v<std::decay_t<decltype(v)>, std::string>) return v;
            else return std::to_string(v);
        },
        d);
}
std::string bracket(const Shape& s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (i) out += ", ";
        out += plain(s[i]);
    }
    return out + "]";
}

std::size_t element_count(const IntShape& s) {
    std::size_t n = 1;
    for (auto d : s) n *= static_cast<std::size_t>(d);
    return n;
}

int normalize_axis(int axis, int rank) {
    const int a = axis < 0 ? axis + rank : axis;
    if (a < 0 || a >= rank) throw std::invalid_argument(std::format("asse {} fuori range per rango {}", axis, rank));
    return a;
}

}  // namespace logds::AGREE
