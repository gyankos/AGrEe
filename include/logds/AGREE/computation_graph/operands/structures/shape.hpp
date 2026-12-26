// shape.hpp - shape prototypes (concrete sizes mixed with symbolic names), plus small utilities.
// Non-template code lives in src/shape.cpp.
#pragma once
#include <cstdint>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace logds::AGREE {

// A "shape prototype" mixes concrete sizes and symbolic names, e.g. ("B", 2).
using Dim      = std::variant<std::int64_t, std::string>;
using Shape    = std::vector<Dim>;
using IntShape = std::vector<std::int64_t>;

Shape to_shape(const IntShape& s);
bool is_int(const Dim& d);

// Python-like repr: ('B', 2)
std::string repr(const Dim& d);
std::string repr(const Shape& s);
std::string repr(const IntShape& s);
// Plain rendering (no quotes): B / 2
std::string plain(const Dim& d);
// "[B, 2]" - used by the .dot exporter
std::string bracket(const Shape& s);

// Shapes agree when they have the same rank and every pair of dimensions is equal OR at least one of the two is symbolic (a symbol such as "B" stands for a size
// that is only known when tensors arrive; the runtime shape checks of the backends settle it). DISCREPANCY: the Python original compared prototypes with ==.
inline bool dims_compatible(const Dim& a, const Dim& b) { return a == b || !std::holds_alternative<std::int64_t>(a) || !std::holds_alternative<std::int64_t>(b); }
inline bool shapes_compatible(const Shape& a, const Shape& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) if (!dims_compatible(a[i], b[i])) return false;
    return true;
}

struct ShapeValidationError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::size_t element_count(const IntShape& s);

// The one rule for a named size: the first tensor that has it fixes it, every other one must agree.
inline void bind_symbol(std::map<std::string, std::int64_t>& env, const std::string& sym, std::int64_t size) {
    const auto [it, fresh] = env.emplace(sym, size);
    if (!fresh && it->second != size) throw ShapeValidationError(std::format("Incoerenza sul parametro dinamico '{}': mappato a {} ma l'input richiede {}", sym, it->second, size));
}

// Normalises a possibly negative axis (NumPy semantics); throws std::invalid_argument when out of range.
int normalize_axis(int axis, int rank);

// True when `from` can be broadcast (NumPy rules, right-aligned) onto `to` WITHOUT changing `to` (an in-place update of `to` is valid).
inline bool broadcasts_into(const IntShape& from, const IntShape& to) {
    if (from.size() > to.size()) return false;
    const std::size_t off = to.size() - from.size();
    for (std::size_t k = 0; k < from.size(); ++k)
        if (from[k] != to[off + k] && from[k] != 1) return false;
    return true;
}

}  // namespace logds::AGREE
