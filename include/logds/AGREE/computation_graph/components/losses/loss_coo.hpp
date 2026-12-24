// loss_coo.hpp - Coo-valued loss gradients. An elementwise loss with g(0, 0) = 0 (mae, huber: the gradient of a cell where prediction and target are both 0 is 0) has a gradient
// confined to the UNION of the prediction's and the target's stored cells: cells in neither are the literal pair (0, 0) and contribute exactly 0. Exact for any stored value (the scalar
// function is evaluated at the real values; nothing is multiplied by an absent cell), so the result equals the dense loss gradient bit for bit up to the division by N.
#pragma once
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"

namespace logds::AGREE::loss_coo {

// Declared input format of a loss: what it reads its prediction in. Coo = it has a kernel that reads a Coo prediction / target and emits a Coo gradient.
// Stream = the prediction may be delivered as a stream (a result that is re-generated on read instead of stored). No loss has a streaming kernel yet: a declared Stream is validated and the
// value is materialised before the loss runs (the same numbers as Dense).
enum class LossInput : std::uint8_t { Dense, Coo, Stream };

inline bool identity_order(const coo::Coo& c) {
    const auto o = c.order();
    for (std::size_t i = 0; i < o.size(); ++i) if (o[i] != static_cast<int>(i)) return false;
    return true;
}

// f(p, t) on the union of the two patterns (two-pointer merge of the sorted keys); an absent side is 0. Cells with f == 0 are dropped. nullptr when the dims differ or a pattern is not in
// the identity order (the caller runs the dense loss).
template <class F>
std::shared_ptr<coo::Coo> union_map(const coo::Coo& a, const coo::Coo& b, F&& f) {
    if (a.dims != b.dims || !identity_order(a) || !identity_order(b)) return nullptr;
    std::vector<std::uint64_t> keys; std::vector<float> vals;
    keys.reserve(a.nnz() + b.nnz()); vals.reserve(a.nnz() + b.nnz());
    std::size_t i = 0, j = 0; const std::size_t na = a.nnz(), nb = b.nnz();
    auto emit = [&](std::uint64_t k, float v) { if (v != 0.f) { keys.push_back(k); vals.push_back(v); } };
    while (i < na || j < nb) {
        if (j == nb || (i < na && a.key[i] < b.key[j])) { emit(a.key[i], f(a.val[i], 0.f)); ++i; }
        else if (i == na || b.key[j] < a.key[i]) { emit(b.key[j], f(0.f, b.val[j])); ++j; }
        else { emit(a.key[i], f(a.val[i], b.val[j])); ++i; ++j; }
    }
    return std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(a.dims, keys, vals));
}
}  // namespace logds::AGREE::loss_coo
