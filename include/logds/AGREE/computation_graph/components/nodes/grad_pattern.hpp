// grad_pattern.hpp - the stored pattern of a PARAMETER for this step, shared by EinsteinSumOp and the JIT's FusedMergedOp: a bound sparse tensor (OperandCache::pinned), else the COO view built in the
// current step epoch. nullptr = unknown (or not a parameter): the caller computes the full gradient. Activations are never restricted: their gradient must stay complete or everything upstream is wrong.
#pragma once
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/operands/operand_cache.hpp"
#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"
#include "logds/AGREE/computation_graph/operands/tensor.hpp"
namespace logds::AGREE {
template <class A>
const coo::Coo* grad_pattern_of(const Tensor<A>& t, const IntShape& shape) {
    if (t.kind != TensorKind::Parameter) return nullptr;
    const OperandCache* c = t.cache.get(); if (!c) return nullptr;
    const coo::Coo* p = c->pinned ? c->pinned.get() : (c->coo && c->coo_epoch == step_epoch() ? c->coo.get() : nullptr);
    if (!p || p->dims.size() != shape.size()) return nullptr;
    for (std::size_t a = 0; a < shape.size(); ++a) if (p->dims[a] != shape[a]) return nullptr;
    return p;
}
// the same pattern as a shared pointer (the compact gradient keeps it until the gradient is read, possibly after the step's COO view has been replaced)
template <class A>
std::shared_ptr<const coo::Coo> grad_pattern_sp(const Tensor<A>& t, const IntShape& shape) {
    if (!grad_pattern_of(t, shape)) return nullptr;
    const OperandCache* c = t.cache.get();
    return c->pinned ? std::shared_ptr<const coo::Coo>(c->pinned) : std::shared_ptr<const coo::Coo>(c->coo);
}
}  // namespace logds::AGREE
