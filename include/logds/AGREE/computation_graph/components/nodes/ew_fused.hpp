// ew_fused.hpp - single-pass, block-wise forward / backward of the n-ary element-wise operators (CellWiseSum, HadamardProduct, ProductAnd and
// the merged JIT operators) for backends with raw contiguous storage (std, NumCpp).
//
// The generic path costs one full pass over memory per binary step plus a copy of the first operand and an allocation per step; once the working
// set of a training step exceeds the cache, every pass runs at memory speed. These kernels read every operand once and keep the partial result
// of a block (1024 floats) in L1. The float operations and their order are those of the generic path, so results are bit-identical.
// Used only in JIT in-place mode, only when all operands have the output's shape; otherwise the caller falls back to the generic code.
#pragma once
#include <cmath>
#include <vector>

#include "logds/AGREE/computation_graph/operands/backends/backend.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/simd_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/tensor.hpp"

namespace logds::AGREE::ew {

// Are all `ins` raw-accessible with the same shape (and 2 <= k <= kMaxNary)?
template <class A>
bool same_shape_raw(const Backend<A>& b, const std::vector<const A*>& ins) {
    if (!b.inplace() || ins.size() < 2 || ins.size() > static_cast<std::size_t>(simd::kMaxNary)) return false;
    const IntShape s = b.shape(*ins[0]);
    for (auto* x : ins)
        if (b.raw(*x) == nullptr || b.shape(*x) != s) return false;
    return true;
}

// out = x0 (+|*) x1 (+|*) ... into the persistent output buffer
template <class A>
void nary_forward(const Backend<A>& b, A& out, const std::vector<const A*>& ins, bool product) {
    if (b.size(out) != b.size(*ins[0]) || b.shape(out) != b.shape(*ins[0]) || b.raw_out(out) == nullptr) out = b.zeros_like(*ins[0]);
    const float* p[simd::kMaxNary];
    for (std::size_t i = 0; i < ins.size(); ++i) p[i] = b.raw(*ins[i]);
    const std::size_t n = b.size(*ins[0]);
    if (product) simd::nary_prod(p, static_cast<int>(ins.size()), b.raw_out(out), n);
    else simd::nary_sum(p, static_cast<int>(ins.size()), b.raw_out(out), n);
}

// out = x + (f0 * f1 * ...) into the persistent output buffer. Returns false (nothing done) if the shapes / storage do not allow it.
template <class A>
bool sum_prod_forward(const Backend<A>& b, A& out, const A& x, const std::vector<const A*>& factors) {
    std::vector<const A*> all{&x};
    all.insert(all.end(), factors.begin(), factors.end());
    if (!b.inplace() || factors.size() < 2 || factors.size() > static_cast<std::size_t>(simd::kMaxNary) || !same_shape_raw(b, all)) return false;
    if (b.size(out) != b.size(x) || b.shape(out) != b.shape(x) || b.raw_out(out) == nullptr) out = b.zeros_like(x);
    const float* p[simd::kMaxNary];
    for (std::size_t i = 0; i < factors.size(); ++i) p[i] = b.raw(*factors[i]);
    simd::sum_prod(b.raw(x), p, static_cast<int>(factors.size()), b.raw_out(out), b.size(x));
    return true;
}

// grad_i += clip(up * prod_{j != i} x_j) for every input that requires a gradient (one pass each, no temporaries).
// `c` is the contribution clip (infinite = off). Returns false (nothing done) if the shapes do not allow it.
template <class A>
bool prod_backward(const Backend<A>& b, const std::vector<std::shared_ptr<Tensor<A>>>& in, const A& up, double c) {
    std::vector<const A*> ins;
    for (auto& t : in) ins.push_back(&value_of(*t, "input"));
    if (!same_shape_raw(b, ins) || b.raw(up) == nullptr || b.shape(up) != b.shape(*ins[0])) return false;
    const float* p[simd::kMaxNary];
    for (std::size_t i = 0; i < ins.size(); ++i) p[i] = b.raw(*ins[i]);
    const std::size_t n = b.size(up);
    float* g[simd::kMaxNary];
    bool ow[simd::kMaxNary] = {};
    for (std::size_t i = 0; i < in.size(); ++i) {
        auto& t = *in[i];
        g[i] = nullptr;
        if (!t.requires_grad) continue;
        if (t.has_grad() && b.shape(t.grad) != b.shape(*ins[0])) return false;  // a grad of another shape: the generic path raises / broadcasts as before
    }
    for (std::size_t i = 0; i < in.size(); ++i) {  // (allocation only after every check passed, so a fallback leaves the tensors untouched)
        auto& t = *in[i];
        if (!t.requires_grad) continue;
        if (!t.has_grad()) { t.set_grad(b.zeros_like(*ins[0])); t.grad_stale = false; }
        ow[i] = t.grad_stale;  // stale buffer: this is the first contribution, overwrite instead of add
        t.grad_stale = false;
        g[i] = b.raw_mut(t.grad);
    }
    // two inputs may be the same tensor (x * x): their gradient buffers coincide and are updated one after the other inside every block, as the generic path does
    simd::prod_grad_acc_all(b.raw(up), p, static_cast<int>(in.size()), g, ow, n, static_cast<float>(c), !std::isinf(c));
    return true;
}

}  // namespace logds::AGREE::ew
