#pragma once
// equation_ids.hpp - the DECLARED canonical equations as an enum. An algorithm names the equations it is written for by `EqId`; the kernel index (routes) is keyed by it.
//   * every enumerator has ONE canonical structure (equation.hpp: letters are only a spelling) and every structure has one enumerator: the bijection is a static_assert below;
//   * compile_equation pre-seeds its canonical table in this order, so `Equation::cid == static_cast<uint32_t>(EqId)` for a declared equation: hashing / equality of a compiled query is the
//     enum (an integer compare); an equation outside the enum gets a cid above kEqDeclared (still an integer, assigned once at interning by structural hash + same_structure) and EqId::Other;
//   * a non-interned Equation (cid == 0, e.g. a constexpr value) is looked up by its structural key: eq_id().
// Adding an equation: one enumerator and one line of kEqTable (same position); the build refuses a duplicate structure or a table of the wrong size.
#include <array>
#include <cstdint>
#include <string_view>
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/qclass.hpp"

namespace logds::AGREE::coo {

enum class EqId : std::uint32_t {
    None = 0,          // not interned / not a compiled equation
    Matmul,            // ab,bc->ac
    BatchedMatmul,     // abc,acd->abd
    Outer,             // a,b->ab
    OuterMat,          // ab,cd->abcd
    Dot,               // a,a->
    Hadamard,          // ab,ab->ab
    Star2,             // abc,abd->a
    Star3,             // abc,abd,abe->a
    Star4,             // abc,abd,abe,abf->a
    Chain3,            // ab,bc,cd->ad
    Chain4,            // ab,bc,cd,de->ae
    Triangle,          // ab,bc,ca->
    Mttkrp,            // abc,bd,cd->ad
    Ttmc,              // abc,bd,ce->ade
    Other              // any other structure (cid above kEqDeclared)
};
inline constexpr std::uint32_t kEqDeclared = static_cast<std::uint32_t>(EqId::Other) - 1;   // the last declared cid

// ready-made declarations (an algorithm's `equations`): none of the declared structures (written for undeclared ones: gradients, ...), or all of them
inline constexpr std::array<EqId, 0> kEqNone{};
inline constexpr std::array kEqAll = {EqId::Matmul, EqId::BatchedMatmul, EqId::Outer, EqId::OuterMat, EqId::Dot, EqId::Hadamard, EqId::Star2, EqId::Star3, EqId::Star4, EqId::Chain3, EqId::Chain4, EqId::Triangle, EqId::Mttkrp, EqId::Ttmc};
static_assert(kEqAll.size() == static_cast<std::size_t>(static_cast<std::uint32_t>(EqId::Other)) - 1);

// the structure of each enumerator, indexed by the enumerator's value (None and Other have none)
inline constexpr std::array<std::string_view, kEqDeclared> kEqText = {"ab,bc->ac", "abc,acd->abd", "a,b->ab", "ab,cd->abcd", "a,a->", "ab,ab->ab", "abc,abd->a", "abc,abd,abe->a", "abc,abd,abe,abf->a",
                                                                        "ab,bc,cd->ad", "ab,bc,cd,de->ae", "ab,bc,ca->", "abc,bd,cd->ad", "abc,bd,ce->ade"};
constexpr Equation eq_of(EqId id) { return parse_equation(kEqText[static_cast<std::size_t>(id) - 1]); }

constexpr bool eq_table_is_bijective() {
    if (magic_enum::enum_count<EqId>() != kEqDeclared + 2) return false;   // None + declared + Other
    for (std::size_t i = 0; i < kEqDeclared; ++i) {
        const Equation a = parse_equation(kEqText[i]); if (!a.valid) return false;
        for (std::size_t j = i + 1; j < kEqDeclared; ++j) if (same_structure(a, parse_equation(kEqText[j]))) return false;   // injective: no structure twice
    }
    return true;
}
// the structure class of every declared equation, computed from the rule at build time (no second table to keep in step): an integer lookup for a compiled equation
constexpr std::array<routes::experts::QClass, kEqDeclared> make_eq_class() {
    std::array<routes::experts::QClass, kEqDeclared> t{};
    for (std::size_t i = 0; i < kEqDeclared; ++i) t[i] = routes::experts::query_class_rule(parse_equation(kEqText[i]));
    return t;
}
inline constexpr auto kEqClass = make_eq_class();
static_assert(eq_table_is_bijective(), "EqId: the enumerators and kEqText must be in bijection with the canonical structures");

// the enumerator of a compiled equation: an integer test for an interned one, the structural key otherwise
inline EqId eq_id(const Equation& E) {
    if (E.cid != 0) return E.cid <= kEqDeclared ? static_cast<EqId>(E.cid) : EqId::Other;
    for (std::uint32_t i = 1; i <= kEqDeclared; ++i) { const Equation d = eq_of(static_cast<EqId>(i)); if (d.skey == E.skey && same_structure(d, E)) return static_cast<EqId>(i); }
    return EqId::Other;
}
// the class of a compiled equation: the table for a declared one (integer cid), the rule otherwise - the same answer either way
inline routes::experts::QClass eq_class(const Equation& E) { return (E.cid != 0 && E.cid <= kEqDeclared) ? kEqClass[E.cid - 1] : routes::experts::query_class_rule(E); }
constexpr std::string_view eq_name(EqId id) { return magic_enum::enum_name(id); }

}  // namespace logds::AGREE::coo
