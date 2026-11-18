// backend.hpp - Backend<A>: the computational "HAL". A is the concrete tensor representation
// (nc::NdArray<float>, torch::Tensor, NdVec, ...). Everything is value-semantic: no method
// mutates its arguments, so handle-like types (torch) are safe.
//
// Masks are float tensors holding 0.0 / 1.0 (Python used bool arrays; the arithmetic is identical).
#pragma once
#include "logds/AGREE/computation_graph/operands/operand_cache.hpp"
#include "logds/AGREE/computation_graph/operands/structures/slot.hpp"
#include "logds/AGREE/computation_graph/operands/structures/slot.hpp"
#include <limits>
#include <cmath>
#include <format>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

#include "logds/AGREE/utilities/numpy_random.hpp"
#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

namespace logds::AGREE {

namespace detail {
inline constexpr double kSqrt2OverPi = 0.7978845608028654;  // sqrt(2/pi), see GELU (P8)
}

template <class A>
class Backend {
public:
    using tensor_type = A;
    virtual ~Backend() = default;

    virtual std::string_view name() const = 0;

    // storage <-> flat row-major float buffers
    virtual A from_vector(std::span<const float> flat, const IntShape& shape) const = 0;
    // Zero-copy wrap of foreign row-major memory (a NumPy array, a caller's buffer). `owner` keeps the memory alive for as long as any
    // handle exists; the data is never written through (copy on write where the backend owns the storage, a read-only-by-contract
    // view for torch). Default: a copy.
    virtual A from_buffer(const float* data, const IntShape& shape, std::shared_ptr<const void> owner) const {
        (void)owner;
        return from_vector(std::span<const float>(data, element_count(shape)), shape);
    }
    virtual std::vector<float> to_vector(const A& x) const = 0;
    virtual IntShape shape(const A& x) const = 0;

    // element-wise, NumPy-style broadcasting
    virtual A add(const A& x, const A& y) const = 0;
    virtual A sub(const A& x, const A& y) const = 0;
    virtual A mul(const A& x, const A& y) const = 0;
    virtual A div(const A& x, const A& y) const = 0;
    virtual A adds(const A& x, double s) const = 0;   // x + s
    virtual A muls(const A& x, double s) const = 0;   // x * s
    virtual A divs(const A& x, double s) const = 0;   // x / s
    virtual A rsubs(double s, const A& x) const = 0;  // s - x
    virtual A rdivs(double s, const A& x) const = 0;  // s / x
    // comparisons -> 1.0/0.0 masks
    virtual A gt(const A& x, const A& y) const = 0;
    virtual A lt(const A& x, const A& y) const = 0;
    virtual A eq(const A& x, const A& y) const = 0;
    virtual A where(const A& cond, const A& x, const A& y) const = 0;

    virtual A dot(const A& x, const A& w) const = 0;
    virtual A transpose(const A& x) const = 0;  // x.T
    virtual A clip(const A& x, double lo, double hi) const = 0;
    virtual A exp(const A& x) const = 0;
    virtual A log(const A& x) const = 0;
    virtual A log1p(const A& x) const = 0;
    virtual A sqrt(const A& x) const = 0;
    virtual A tanh(const A& x) const = 0;
    virtual A max(const A& x, int axis, bool keepdims) const = 0;
    virtual A min(const A& x, int axis, bool keepdims) const = 0;
    virtual A sum(const A& x, int axis, bool keepdims) const = 0;
    virtual A prod(const A& x, int axis, bool keepdims) const = 0;
    virtual double sum_all(const A& x) const = 0;  // np.sum(x) -> scalar

    // structural operations (N-d capable backends only; the 2-D NumCpp backend rejects other ranks)
    virtual A permute(const A& x, const std::vector<int>& axes) const = 0;
    virtual A slice(const A& x, int dim, std::int64_t start, std::int64_t end) const = 0;
    virtual A squeeze(const A& x, int axis) const = 0;
    virtual A expand_dims(const A& x, int axis) const = 0;
    virtual A reshape(const A& x, const IntShape& new_shape) const = 0;
    virtual A stack(const std::vector<A>& xs, int axis) const = 0;
    virtual A concat(const std::vector<A>& xs, int axis) const = 0;  // join along an EXISTING axis
    virtual A one_hot(const A& x, std::int64_t depth) const = 0;
    virtual A gather_nd(const A& x, const A& indices) const = 0;
    // zeros_like(like) with `updates` scatter-ADDED at `indices` (np.add.at): duplicate indices accumulate.
    virtual A scatter_add_nd(const A& like, const A& indices, const A& updates) const = 0;
    virtual A einsum(std::string_view equation, const std::vector<A>& operands) const = 0;
    // Same value; `sparse_candidates` (bit k = operand k) tells a backend with a sparse engine which operands are worth measuring.
    // true if einsum() plans a multi-operand equation itself (pairwise GEMM plan / sparse multiway join); false: einsum_planned() plans for it
    virtual bool plans_einsum() const { return false; }
    virtual A einsum_hinted(std::string_view equation, const std::vector<A>& operands, std::uint32_t sparse_candidates) const {
        (void)sparse_candidates;
        return einsum(equation, operands);
    }
    // einsum_hinted with the per-operand caches of the tensors the values come from (nullptr = no cache for that operand; same length as `operands`): lets an engine count / convert a tensor once per step
    virtual A einsum_ctx(std::string_view equation, const std::vector<A>& operands, std::uint32_t sparse_candidates, const std::vector<OperandCache*>& caches) const {
        (void)caches;
        return einsum_hinted(equation, operands, sparse_candidates);
    }

    // Einsum evaluated ONLY at the stored cells of a sparse pattern (the gradient of a sparse parameter with a fixed mask): every other cell of the result is 0. Backends that do not
    // implement it report false and the caller computes the full einsum.
    virtual bool has_einsum_pattern() const { return false; }
    virtual A einsum_pattern(std::string_view equation, const std::vector<A>& operands, const coo::Coo& pattern) const {
        (void)equation; (void)operands; (void)pattern;
        throw std::logic_error("einsum_pattern: not implemented by this backend");
    }

    // COMPACT pattern gradient: the einsum values at the stored cells only (storage order of `pattern`), no dense result; a dense buffer is only built on request (scatter_pattern_add_).
    virtual bool has_einsum_pattern_values() const { return false; }
    virtual std::vector<float> einsum_pattern_values(std::string_view equation, const std::vector<A>& operands, const coo::Coo& pattern) const {
        (void)equation; (void)operands; (void)pattern;
        throw std::logic_error("einsum_pattern_values: not implemented by this backend");
    }
    virtual void scatter_pattern_add_(A& dense, const coo::Coo& pattern, const std::vector<float>& values) const {
        (void)dense; (void)pattern; (void)values;
        throw std::logic_error("scatter_pattern_add_: not implemented by this backend");
    }

    // ---------------------------------------------------------------------------------------------------------------
    // In-place / buffer-reuse layer (switched on by the JIT: build(optimize=true) calls set_inplace(true)).
    //
    // The primitives below mutate their first argument. Their DEFAULT implementations just assign the value-semantic result, so
    // a backend that does not override them stays correct (only without the saving). Three kinds of reuse are built on them:
    //   1. rvalue overloads (further down): `b.exp(b.neg(x))` -- the temporary returned by neg() is a value nobody else can see,
    //      so exp() overwrites it instead of allocating. This is safe by construction, forward and backward alike.
    //   2. persistent buffers: node outputs and gradients keep their allocation from one training step to the next
    //      (gradients are zeroed in place, gemm() writes straight into the destination).
    //   3. fused accumulation: add_clipped_(grad, contribution, c) is `grad += clip(contribution, -c, c)` in one pass.
    // Invariant: every in-place primitive yields exactly the value of its value-semantic twin.
    // ---------------------------------------------------------------------------------------------------------------
    bool inplace() const { return inplace_; }
    void set_inplace(bool on) const { inplace_ = on; }
    // May `x` be overwritten? False for handle types that can alias another live tensor (torch views / shared storage).
    virtual bool can_steal(const A&) const { return true; }

    virtual void add_(A& x, const A& y) const { x = add(x, y); }       // y broadcasts into x (broadcasts_into(shape(y), shape(x)))
    virtual void sub_(A& x, const A& y) const { x = sub(x, y); }
    virtual void mul_(A& x, const A& y) const { x = mul(x, y); }
    virtual void div_(A& x, const A& y) const { x = div(x, y); }
    virtual void adds_(A& x, double s) const { x = adds(x, s); }
    virtual void muls_(A& x, double s) const { x = muls(x, s); }
    virtual void divs_(A& x, double s) const { x = divs(x, s); }
    virtual void rsubs_(double s, A& x) const { x = rsubs(s, x); }     // x = s - x
    virtual void rdivs_(double s, A& x) const { x = rdivs(s, x); }     // x = s / x
    virtual void clip_(A& x, double lo, double hi) const { x = clip(x, lo, hi); }
    virtual void exp_(A& x) const { x = exp(x); }
    virtual void log_(A& x) const { x = log(x); }
    virtual void log1p_(A& x) const { x = log1p(x); }
    virtual void sqrt_(A& x) const { x = sqrt(x); }
    virtual void tanh_(A& x) const { x = tanh(x); }
    virtual void fill_zero_(A& x) const { x = zeros_like(x); }
    // grad += clip(contribution, -c, c) in one pass; an infinite c skips the clip. contribution broadcasts into grad.
    // overwrite = the buffer is logically zero (stale): the result is `0 + clip(contribution)` and the old content must not be read. The default
    // clears the buffer first; std / NumCpp override it with a single write pass.
    virtual void add_clipped_(A& grad, const A& contribution, double c, bool overwrite = false) const {
        if (overwrite) fill_zero_(grad);
        if (std::isinf(c)) add_(grad, contribution);
        else grad = add(grad, clip(contribution, -c, c));
    }
    // Raw access for block-wise fused kernels (ops/ew_fused.hpp): the contiguous row-major float storage of a tensor, or nullptr when the
    // backend has none (torch tensors may be views). Only the std / NumCpp backends provide it.
    virtual const float* raw(const A&) const { return nullptr; }
    virtual float* raw_mut(A&) const { return nullptr; }
    // writable pointer for a kernel that overwrites EVERY element: a shared / foreign buffer is replaced by a fresh one instead of being copied first
    virtual float* raw_out(A& x) const { return raw_mut(x); }
    // out = op(x) . op(w) + beta * out   (op = transpose when the flag is set). `out` is re-allocated when its shape does not fit.
    // beta == 0 never reads the old content of `out`.
    virtual void gemm(A& out, const A& x, const A& w, bool tx, bool tw, double beta) const {
        A r = dot(tx ? transpose(x) : x, tw ? transpose(w) : w);
        if (beta == 0.0 || shape(out) != shape(r)) out = std::move(r);
        else out = add(muls(out, beta), r);
    }
    // op(x) . op(w) without materialising the transposes
    A matmul_t(const A& x, const A& w, bool tx, bool tw) const {
        A out;
        gemm(out, x, w, tx, tw, 0.0);
        return out;
    }

    // ---- rvalue overloads: reuse the buffer of a temporary (only when inplace() is on and the result fits it) ----
    bool reusable(const A& x, const A& y) const { return inplace_ && can_steal(x) && broadcasts_into(shape(y), shape(x)); }
    bool reusable(const A& x) const { return inplace_ && can_steal(x); }
    A add(A&& x, const A& y) const { if (reusable(x, y)) { add_(x, y); return std::move(x); } return add(static_cast<const A&>(x), y); }
    A add(const A& x, A&& y) const { if (reusable(y, x)) { add_(y, x); return std::move(y); } return add(x, static_cast<const A&>(y)); }
    A add(A&& x, A&& y) const { if (reusable(x, y)) { add_(x, y); return std::move(x); } return add(std::move(y), static_cast<const A&>(x)); }
    A mul(A&& x, const A& y) const { if (reusable(x, y)) { mul_(x, y); return std::move(x); } return mul(static_cast<const A&>(x), y); }
    A mul(const A& x, A&& y) const { if (reusable(y, x)) { mul_(y, x); return std::move(y); } return mul(x, static_cast<const A&>(y)); }
    A mul(A&& x, A&& y) const { if (reusable(x, y)) { mul_(x, y); return std::move(x); } return mul(std::move(y), static_cast<const A&>(x)); }
    A sub(A&& x, const A& y) const { if (reusable(x, y)) { sub_(x, y); return std::move(x); } return sub(static_cast<const A&>(x), y); }
    A div(A&& x, const A& y) const { if (reusable(x, y)) { div_(x, y); return std::move(x); } return div(static_cast<const A&>(x), y); }
    A adds(A&& x, double s) const { if (reusable(x)) { adds_(x, s); return std::move(x); } return adds(static_cast<const A&>(x), s); }
    A muls(A&& x, double s) const { if (reusable(x)) { muls_(x, s); return std::move(x); } return muls(static_cast<const A&>(x), s); }
    A divs(A&& x, double s) const { if (reusable(x)) { divs_(x, s); return std::move(x); } return divs(static_cast<const A&>(x), s); }
    A rsubs(double s, A&& x) const { if (reusable(x)) { rsubs_(s, x); return std::move(x); } return rsubs(s, static_cast<const A&>(x)); }
    A rdivs(double s, A&& x) const { if (reusable(x)) { rdivs_(s, x); return std::move(x); } return rdivs(s, static_cast<const A&>(x)); }
    A clip(A&& x, double lo, double hi) const { if (reusable(x)) { clip_(x, lo, hi); return std::move(x); } return clip(static_cast<const A&>(x), lo, hi); }
    A exp(A&& x) const { if (reusable(x)) { exp_(x); return std::move(x); } return exp(static_cast<const A&>(x)); }
    A log(A&& x) const { if (reusable(x)) { log_(x); return std::move(x); } return log(static_cast<const A&>(x)); }
    A log1p(A&& x) const { if (reusable(x)) { log1p_(x); return std::move(x); } return log1p(static_cast<const A&>(x)); }
    A sqrt(A&& x) const { if (reusable(x)) { sqrt_(x); return std::move(x); } return sqrt(static_cast<const A&>(x)); }
    A tanh(A&& x) const { if (reusable(x)) { tanh_(x); return std::move(x); } return tanh(static_cast<const A&>(x)); }

    // ---------------------------------------------------------------------------------------------------------------
    // Fused activations. Each of these used to be a chain of 5-14 element-wise calls (one pass and one temporary per call) in the
    // operators. They are primitives now: the DEFAULT body is the very same chain (so a backend that does not override them is
    // unchanged); std / NumCpp override them with ONE loop of identical float operations (bitwise equal), torch with ATen's fused kernels.
    // ---------------------------------------------------------------------------------------------------------------
    // KEPT (anti-NaN): sigmoid(x) = 1 / (exp(-clip(x, -15, 15)) + 1)
    virtual A act_sigmoid(const A& x) const { return rdivs(1.0, adds(exp(neg(clip(x, -15.0, 15.0))), 1.0)); }
    virtual A act_sigmoid_grad(const A& y, const A& up) const { return mul(up, mul(y, rsubs(1.0, y))); }  // up * y * (1 - y)
    // tanh(x) = (e - 1) / (e + 1), e = exp(clip(2x, -15, 15))
    virtual A act_tanh(const A& x) const {
        A e = exp(clip(muls(x, 2.0), -15.0, 15.0));
        return div(adds(e, -1.0), adds(e, 1.0));
    }
    virtual A act_tanh_grad(const A& y, const A& up) const { return mul(up, rsubs(1.0, mul(y, y))); }  // up * (1 - y^2)
    // GELU (tanh form, P8): out = x * (t + 1) * 0.5 with t = tanh(clip(sqrt(2/pi) * (x + 0.044715 x^3), +-15)); `t` is returned for the backward
    virtual A act_gelu(const A& x, A& t) const {
        A x3 = mul(mul(x, x), x);
        A arg = muls(add(x, muls(x3, 0.044715)), detail::kSqrt2OverPi);
        t = tanh(clip(arg, -15.0, 15.0));
        return muls(mul(x, adds(t, 1.0)), 0.5);
    }
    virtual A act_gelu_grad(const A& x, const A& t, const A& up) const {
        A sech2 = rsubs(1.0, mul(t, t));
        A d_tanh = muls(mul(sech2, adds(muls(mul(x, x), 3.0 * 0.044715), 1.0)), detail::kSqrt2OverPi);
        A local = add(muls(adds(t, 1.0), 0.5), muls(mul(x, d_tanh), 0.5));
        return mul(up, local);
    }
    // ---- JIT in-place variants of the above (defaults = the composite forms, value semantics) ----
    // *_into: write the result into a persistent output buffer (re-allocated only if its shape does not fit).
    virtual void act_sigmoid_into(Slot<A>& out, const A& x) const { out = act_sigmoid(x); }
    virtual void act_tanh_into(Slot<A>& out, const A& x) const { out = act_tanh(x); }
    virtual void act_gelu_into(Slot<A>& out, const A& x, Slot<A>& t) const { A tt; out = act_gelu(x, tt); t = std::move(tt); }
    // Single-pass kernels for ReLU / LeakyReLU / Square / Exp (clipped to +-15) / SiLU (simd::UnaryKind). Only the raw-memory backends have them
    // (supports_unary()); the others keep the composite formulas of the operators. aux = sigmoid(x) for SiLU. grad (+)= clip(contribution).
    virtual bool supports_unary() const { return false; }
    virtual void unary_into([[maybe_unused]] int kind, [[maybe_unused]] Slot<A>& out, [[maybe_unused]] const A& x, [[maybe_unused]] double alpha,
                            [[maybe_unused]] Slot<A>* aux) const {}
    virtual void unary_grad_acc_([[maybe_unused]] int kind, [[maybe_unused]] A& grad, [[maybe_unused]] const A& x, [[maybe_unused]] const A* y, [[maybe_unused]] const A* aux,
                                 [[maybe_unused]] const A& up, [[maybe_unused]] double alpha, [[maybe_unused]] double c, [[maybe_unused]] bool overwrite) const {}
    // out = (x * m) + c into a persistent buffer (steps with m == 1 / c == 0 skipped); only where supports_unary().
    virtual void affine_into([[maybe_unused]] Slot<A>& out, [[maybe_unused]] const A& x, [[maybe_unused]] double m, [[maybe_unused]] double c) const {}
    // Epilogue fusion: out = act(pre + bias) in ONE sweep (pre = GEMM result [B, C], bias [1, C]). kind: 0 sigmoid, 1 tanh, 2 gelu (t = its tanh buffer).
    // For sigmoid / tanh `pre` is left WITHOUT the bias (their backward only needs the output); for gelu `pre` receives pre + bias (its backward needs
    // the pre-activation). Returns false when the backend has no such kernel; the caller then falls back to add_ + act_*_into. Bit-identical either way.
    virtual bool act_bias_into([[maybe_unused]] int kind, [[maybe_unused]] Slot<A>& out, [[maybe_unused]] A& pre, [[maybe_unused]] const A& bias,
                               [[maybe_unused]] Slot<A>* t) const { return false; }
    // *_grad_acc_: grad += clip(activation gradient, -c, c) in ONE pass, without the temporary tensor. grad, y/x and up must have the same shape.
    virtual void act_sigmoid_grad_acc_(A& grad, const A& y, const A& up, double c, bool overwrite = false) const { add_clipped_(grad, act_sigmoid_grad(y, up), c, overwrite); }
    virtual void act_tanh_grad_acc_(A& grad, const A& y, const A& up, double c, bool overwrite = false) const { add_clipped_(grad, act_tanh_grad(y, up), c, overwrite); }
    virtual void act_gelu_grad_acc_(A& grad, const A& x, const A& t, const A& up, double c, bool overwrite = false) const { add_clipped_(grad, act_gelu_grad(x, t, up), c, overwrite); }

    // ---- derived helpers (non-virtual) ----
    std::size_t size(const A& x) const { return element_count(shape(x)); }
    // Python: Backend.mean(x, axis=None, keepdims=False) (added in the checkpoint revision of backend.py).
    // Derived from the primitives so every backend gets it; axis may be negative.
    double mean_all(const A& x) const {
        const auto n = element_count(shape(x));
        return n == 0 ? std::numeric_limits<double>::quiet_NaN() : sum_all(x) / static_cast<double>(n);
    }
    A mean(const A& x, int axis, bool keepdims = false) const {
        const auto s = shape(x);
        const int ax = normalize_axis(axis, static_cast<int>(s.size()));
        return divs(sum(x, ax, keepdims), static_cast<double>(s[static_cast<std::size_t>(ax)]));
    }
    A zeros(const IntShape& s) const { return from_vector(std::vector<float>(element_count(s), 0.f), s); }
    A zeros_like(const A& x) const { return zeros(shape(x)); }
    A full_like(const A& x, double v) const {
        auto s = shape(x);
        return from_vector(std::vector<float>(element_count(s), static_cast<float>(v)), s);
    }
    A ones_like(const A& x) const { return full_like(x, 1.0); }
    A array(std::initializer_list<std::initializer_list<double>> rows) const {
        std::vector<float> flat;
        const std::int64_t r = static_cast<std::int64_t>(rows.size());
        const std::int64_t c = r ? static_cast<std::int64_t>(rows.begin()->size()) : 0;
        for (auto& row : rows) {
            if (static_cast<std::int64_t>(row.size()) != c) throw std::invalid_argument("array(): righe irregolari");
            for (double v : row) flat.push_back(static_cast<float>(v));
        }
        return from_vector(flat, {r, c});
    }
    A randn(const IntShape& s, std::optional<std::uint32_t> seed = std::nullopt) const {
        if (seed) rng_.seed(*seed);
        std::vector<float> flat(element_count(s));
        for (auto& v : flat) v = static_cast<float>(rng_.next());
        return from_vector(flat, s);
    }
    A neg(const A& x) const { return muls(x, -1.0); }
    A neg(A&& x) const { return muls(std::move(x), -1.0); }
    A subs(const A& x, double s) const { return adds(x, -s); }
    A square(const A& x) const { return mul(x, x); }
    A gts(const A& x, double s) const { return gt(x, full_like(x, s)); }
    A lts(const A& x, double s) const { return lt(x, full_like(x, s)); }
    A ge(const A& x, const A& y) const { return rsubs(1.0, lt(x, y)); }  // x >= y
    A le(const A& x, const A& y) const { return rsubs(1.0, gt(x, y)); }  // x <= y
    A ges(const A& x, double s) const { return rsubs(1.0, lts(x, s)); }
    A les(const A& x, double s) const { return rsubs(1.0, gts(x, s)); }
    A ne(const A& x, const A& y) const { return rsubs(1.0, eq(x, y)); }
    // where() with scalar branches
    A where(const A& c, const A& x, double y) const { return where(c, x, full_like(x, y)); }
    A where(const A& c, double x, const A& y) const { return where(c, full_like(y, x), y); }
    A where(const A& c, double x, double y) const { return where(c, full_like(c, x), full_like(c, y)); }
    // +1 where x >= 0, otherwise -1 (the sign convention used by Abs / Lion)
    A sign_pm(const A& x) const { return where(ges(x, 0.0), 1.0, -1.0); }
    // boolean algebra on 0/1 masks
    A logical_not(const A& a) const { return rsubs(1.0, a); }
    A logical_not(A&& a) const { return rsubs(1.0, std::move(a)); }
    A logical_and(const A& a, const A& b) const { return mul(a, b); }
    A logical_or(const A& a, const A& b) const { return where(a, 1.0, b); }

private:
    mutable NumpyLegacyRandn rng_;
    mutable bool inplace_ = false;
};

template <class A>
using LossFn = std::function<A(const A& pred, const std::optional<A>& target, const Backend<A>& backend)>;

}  // namespace logds::AGREE
