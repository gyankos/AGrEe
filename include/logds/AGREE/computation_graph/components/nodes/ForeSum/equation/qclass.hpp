#pragma once
// qclass.hpp - the structure class of a query (the key of the gateway models, the thresholds routes.thr.<class> and the experiment tables) and the RULE that assigns it, constexpr and free of the routes headers.
// The rule is the single definition: a declared equation (equation_ids.hpp) gets its class from a table computed from this rule at build time, so the table cannot drift from the rule.
#include <cstddef>
#include <cstdint>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
namespace logds::AGREE::coo::routes::experts {
enum class QClass : std::uint8_t { Other, Outer, Batched, Chain3, Star, Triangle, kCount };
constexpr std::size_t kQClasses = static_cast<std::size_t>(QClass::kCount);
constexpr QClass query_class_rule(const Equation& E) {
    const std::uint64_t o = E.out_mask;
    if (E.nin == 2) {
        const std::uint64_t a = E.in_mask[0], b = E.in_mask[1], sh = a & b;
        if (!sh) return QClass::Outer;
        if (sh & o) return QClass::Batched;                       // a shared label that stays in the output (batch labels)
        return ((a & ~b) && (b & ~a)) ? QClass::Batched : QClass::Other;   // a contraction with a private label on each side (matmul "pq,qz->pz"); dot / a pure reduction stays Other
    }
    if (E.nin == 3) {
        const std::uint64_t a = E.in_mask[0], b = E.in_mask[1], c = E.in_mask[2];
        const std::uint64_t once = (a & ~b & ~c) | (b & ~a & ~c) | (c & ~a & ~b);   // labels of exactly one operand
        if (once & ~o) return QClass::Star;   // a summed label private to one operand
        return once ? QClass::Chain3 : QClass::Triangle;
    }
    return QClass::Other;
}
}  // namespace logds::AGREE::coo::routes::experts
