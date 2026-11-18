#pragma once
// canon.hpp - sparse operand axis canonicalisation for the routes: a product whose sparse operand is laid out the "wrong way round" for the batched/SpMM kernels
// (the sparse operand contracted over a LEADING axis, i.e. the transposed products of a backward pass:  dD = X^T g  =  'bij,bik->bkj') is the forward product of a PERMUTED view of X
// ('bij,bki->bkj'). `canonicalise` finds the axis permutation that makes the forward pattern  S = batch|M|K, D = batch|K|N, C = batch|M|N  hold, builds the permuted COO
// (keys re-encoded and sorted ONCE per pattern, values re-gathered on every call so they are never stale) and returns the rewritten equation. The output labels are untouched, so the
// result has the same layout. Provenance (ALGORITHMS.md): operand permutation to a canonical (batch, M, K) matricisation is the standard TTGT/BLAS lowering idea (Springer & Bientinesi
// 2018); applying it to a pinned COO with a pattern-keyed cache of the sorted permutation is ours.
#include <memory>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"

namespace logds::AGREE::coo::canon {

struct Result {
    const Equation* eq = nullptr;       // the rewritten equation (interned)
    std::vector<Arg> args;              // the arguments, the sparse one replaced by the permuted view
    std::shared_ptr<const Coo> hold;    // keeps the permuted COO alive for the call
    std::vector<int> perm;              // new axis a = original axis perm[a]
    double permute_ns = 0;              // modelled cost of building/refreshing the view (per-call part)
};
// True when the equation is two-operand with exactly one plain sparse operand, the forward kernels cannot take it as written and a permutation makes them fit.
bool canonicalise(const Equation& E, const std::vector<Arg>& args, Result& out);
// Permuted copy of `s` (new axis a = old axis perm[a]); `src_index[i]` = index into s.val of the i-th stored entry of the copy. Exposed for tests.
Coo permuted(const Coo& s, const std::vector<int>& perm, std::vector<std::uint32_t>& src_index);

}  // namespace logds::AGREE::coo::canon
