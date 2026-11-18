#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/std_backend.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"

#include <algorithm>
#include <cmath>

namespace logds::AGREE {

using A = NdVec;

A StdBackend::from_vector(std::span<const float> flat, const IntShape& shape) const {
    if (flat.size() != element_count(shape)) throw std::invalid_argument("StdBackend::from_vector: dati incoerenti con la forma");
    return A(shape, FloatBuf::copy_of(flat.data(), flat.size()));
}
A StdBackend::from_buffer(const float* data, const IntShape& shape, std::shared_ptr<const void> owner) const {
    return A(shape, FloatBuf::view(data, element_count(shape), std::move(owner)));  // zero copy; copy on write
}
std::vector<float> StdBackend::to_vector(const A& x) const { return x.values().to_vector(); }
IntShape StdBackend::shape(const A& x) const { return x.shape(); }

A StdBackend::add(const A& x, const A& y) const { return A::zip(x, y, [](float a, float b) { return a + b; }); }
A StdBackend::sub(const A& x, const A& y) const { return A::zip(x, y, [](float a, float b) { return a - b; }); }
A StdBackend::mul(const A& x, const A& y) const { return A::zip(x, y, [](float a, float b) { return a * b; }); }
A StdBackend::div(const A& x, const A& y) const { return A::zip(x, y, [](float a, float b) { return a / b; }); }
A StdBackend::adds(const A& x, double s) const { const float f = static_cast<float>(s); return x.map([f](float a) { return a + f; }); }
A StdBackend::muls(const A& x, double s) const { const float f = static_cast<float>(s); return x.map([f](float a) { return a * f; }); }
A StdBackend::divs(const A& x, double s) const { const float f = static_cast<float>(s); return x.map([f](float a) { return a / f; }); }
A StdBackend::rsubs(double s, const A& x) const { const float f = static_cast<float>(s); return x.map([f](float a) { return f - a; }); }
A StdBackend::rdivs(double s, const A& x) const { const float f = static_cast<float>(s); return x.map([f](float a) { return f / a; }); }

A StdBackend::gt(const A& x, const A& y) const { return A::zip(x, y, [](float a, float b) { return a > b ? 1.f : 0.f; }); }
A StdBackend::lt(const A& x, const A& y) const { return A::zip(x, y, [](float a, float b) { return a < b ? 1.f : 0.f; }); }
A StdBackend::eq(const A& x, const A& y) const { return A::zip(x, y, [](float a, float b) { return a == b ? 1.f : 0.f; }); }
A StdBackend::where(const A& c, const A& x, const A& y) const {
    return A::zip3(c, x, y, [](float k, float a, float b) { return k != 0.f ? a : b; });
}

A StdBackend::dot(const A& x, const A& w) const { return A::matmul(x, w); }
A StdBackend::transpose(const A& x) const { return x.transposed(); }
A StdBackend::clip(const A& x, double lo, double hi) const {
    const float l = static_cast<float>(lo), h = static_cast<float>(hi);
    return x.map([l, h](float a) { return std::min(std::max(a, l), h); });
}
A StdBackend::exp(const A& x) const { A o = A::uninitialised(x.shape()); simd::exp(x.values().data(), o.values().data(), x.size()); return o; }
A StdBackend::log(const A& x) const { A o = A::uninitialised(x.shape()); simd::log(x.values().data(), o.values().data(), x.size()); return o; }
A StdBackend::log1p(const A& x) const { return x.map([](float a) { return std::log1p(a); }); }
A StdBackend::sqrt(const A& x) const { return x.map([](float a) { return std::sqrt(a); }); }
A StdBackend::tanh(const A& x) const { return x.map([](float a) { return std::tanh(a); }); }
A StdBackend::max(const A& x, int axis, bool keepdims) const {
    return x.reduce(axis, keepdims, -std::numeric_limits<float>::infinity(), [](float acc, float v) { return v > acc ? v : acc; });
}
A StdBackend::min(const A& x, int axis, bool keepdims) const {
    return x.reduce(axis, keepdims, std::numeric_limits<float>::infinity(), [](float acc, float v) { return v < acc ? v : acc; });
}
A StdBackend::sum(const A& x, int axis, bool keepdims) const {
    if (x.rank() == 2 && normalize_axis(axis, 2) == 0) {  // column sums: one vectorised pass (same summation order as the textbook loop)
        A o = A::uninitialised(keepdims ? IntShape{1, x.shape()[1]} : IntShape{x.shape()[1]});
        simd::col_sum(x.values().data(), o.values().data(), static_cast<std::size_t>(x.shape()[0]), static_cast<std::size_t>(x.shape()[1]));
        return o;
    }
    return x.reduce(axis, keepdims, 0.f, [](float acc, float v) { return acc + v; });
}
A StdBackend::prod(const A& x, int axis, bool keepdims) const {
    return x.reduce(axis, keepdims, 1.f, [](float acc, float v) { return acc * v; });
}
double StdBackend::sum_all(const A& x) const {
    float acc = 0.f;
    for (float v : std::as_const(x.values())) acc += v;
    return acc;
}

A StdBackend::permute(const A& x, const std::vector<int>& axes) const { return x.permuted(axes); }
A StdBackend::slice(const A& x, int dim, std::int64_t start, std::int64_t end) const { return x.sliced(dim, start, end); }
A StdBackend::squeeze(const A& x, int axis) const { return x.squeezed(axis); }
A StdBackend::expand_dims(const A& x, int axis) const { return x.expanded(axis); }
A StdBackend::reshape(const A& x, const IntShape& new_shape) const { return x.reshaped(new_shape); }
A StdBackend::stack(const std::vector<A>& xs, int axis) const { return A::stacked(xs, axis); }
A StdBackend::concat(const std::vector<A>& xs, int axis) const { return A::concatenated(xs, axis); }
A StdBackend::one_hot(const A& x, std::int64_t depth) const { return x.one_hot(depth); }
A StdBackend::gather_nd(const A& x, const A& indices) const { return x.gather_nd(indices); }
A StdBackend::scatter_add_nd(const A& like, const A& indices, const A& updates) const { return A::scatter_add_nd(like, indices, updates); }
A StdBackend::einsum(std::string_view equation, const std::vector<A>& operands) const { return A::einsum(equation, operands); }
A StdBackend::einsum_hinted(std::string_view equation, const std::vector<A>& operands, std::uint32_t cand) const { return einsum_engine_run(equation, operands, cand); }
A StdBackend::einsum_ctx(std::string_view equation, const std::vector<A>& operands, std::uint32_t cand, const std::vector<OperandCache*>& caches) const { return einsum_engine_run(equation, operands, cand, &caches); }

std::vector<float> StdBackend::einsum_pattern_values(std::string_view equation, const std::vector<A>& operands, const coo::Coo& pattern) const { return coo::einsum_at_pattern_routed_values(equation, operands, pattern); }
void StdBackend::scatter_pattern_add_(A& dense, const coo::Coo& pattern, const std::vector<float>& values) const {
    float* d = dense.values().data(); const std::size_t n = dense.size();
    for (std::size_t e = 0; e < values.size(); ++e) { const std::uint64_t k = pattern.original_key(e); if (k < n) d[k] += values[e]; }
}
A StdBackend::einsum_pattern(std::string_view equation, const std::vector<A>& operands, const coo::Coo& pattern) const { return coo::einsum_at_pattern_routed(equation, operands, pattern); }

// ---------------------------------------------------------------------------------------------------------------------
// In-place layer
// ---------------------------------------------------------------------------------------------------------------------
namespace {
template <class F>
void bin_inplace(A& x, const A& y, F f) {
    if (kernels::binary_inplace(x.values().data(), x.shape(), y.values().data(), y.shape(), f)) return;
    auto bc = A::Bcast::make({&x.shape(), &y.shape()});  // general broadcast (e.g. (M,1) x (1,N) never reaches here: y must fit x)
    float* xv = x.values().data();
    const float* yv = y.values().data();
    bc.each([&](std::size_t, std::int64_t ix, std::int64_t iy, std::int64_t) { xv[ix] = f(xv[ix], yv[iy]); });
}
template <class F>
void un_inplace(A& x, F f, bool transcendental = false) {
    float* v = x.values().data();
    kernels::unary(v, v, x.values().size(), f, transcendental);
}
}  // namespace

void StdBackend::add_(A& x, const A& y) const { bin_inplace(x, y, [](float a, float b) { return a + b; }); }
void StdBackend::sub_(A& x, const A& y) const { bin_inplace(x, y, [](float a, float b) { return a - b; }); }
void StdBackend::mul_(A& x, const A& y) const { bin_inplace(x, y, [](float a, float b) { return a * b; }); }
void StdBackend::div_(A& x, const A& y) const { bin_inplace(x, y, [](float a, float b) { return a / b; }); }
void StdBackend::adds_(A& x, double s) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return a + f; }); }
void StdBackend::muls_(A& x, double s) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return a * f; }); }
void StdBackend::divs_(A& x, double s) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return a / f; }); }
void StdBackend::rsubs_(double s, A& x) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return f - a; }); }
void StdBackend::rdivs_(double s, A& x) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return f / a; }); }
void StdBackend::clip_(A& x, double lo, double hi) const {
    const float l = static_cast<float>(lo), h = static_cast<float>(hi);
    un_inplace(x, [l, h](float a) { return std::min(std::max(a, l), h); });
}
void StdBackend::exp_(A& x) const { simd::exp(x.values().data(), x.values().data(), x.size()); }
void StdBackend::log_(A& x) const { simd::log(x.values().data(), x.values().data(), x.size()); }
void StdBackend::log1p_(A& x) const { un_inplace(x, [](float a) { return std::log1p(a); }, true); }
void StdBackend::sqrt_(A& x) const { un_inplace(x, [](float a) { return std::sqrt(a); }, true); }
void StdBackend::tanh_(A& x) const { un_inplace(x, [](float a) { return std::tanh(a); }, true); }
void StdBackend::fill_zero_(A& x) const { { float* p = x.values().data_for_overwrite(); std::fill(p, p + x.size(), 0.f); }; }
void StdBackend::add_clipped_(A& grad, const A& c, double bound, bool overwrite) const {
    if (overwrite) {
        if (grad.shape() == c.shape()) {  // stale buffer, same shape: write 0 + clip(c) in ONE pass without reading the old content
            simd::copy_clipped(c.values().data(), grad.values().data(), c.values().size(), static_cast<float>(bound), !std::isinf(bound));
            return;
        }
        fill_zero_(grad);
    }
    if (std::isinf(bound)) return add_(grad, c);
    const float h = static_cast<float>(bound);
    bin_inplace(grad, c, [h](float g, float v) { return g + std::min(std::max(v, -h), h); });
}
void StdBackend::gemm(A& out, const A& x, const A& w, bool tx, bool tw, double beta) const {
    A::gemm(out, x, w, tx, tw, static_cast<float>(beta));
}

// ---- fused activations ----
A StdBackend::act_sigmoid(const A& x) const { A o = A::uninitialised(x.shape()); act::sigmoid(x.values().data(), o.values().data(), x.values().size()); return o; }
A StdBackend::act_sigmoid_grad(const A& y, const A& up) const {
    if (!(y.size() == up.size() && y.shape() == up.shape())) return Backend<A>::act_sigmoid_grad(y, up);
    A o = A::uninitialised(y.shape()); act::sigmoid_grad(y.values().data(), up.values().data(), o.values().data(), y.values().size()); return o;
}
A StdBackend::act_tanh(const A& x) const { A o = A::uninitialised(x.shape()); act::tanh_safe(x.values().data(), o.values().data(), x.values().size()); return o; }
A StdBackend::act_tanh_grad(const A& y, const A& up) const {
    if (!(y.size() == up.size() && y.shape() == up.shape())) return Backend<A>::act_tanh_grad(y, up);
    A o = A::uninitialised(y.shape()); act::tanh_grad(y.values().data(), up.values().data(), o.values().data(), y.values().size()); return o;
}
A StdBackend::act_gelu(const A& x, A& t) const {
    t = A::uninitialised(x.shape());
    A o = A::uninitialised(x.shape());
    act::gelu(x.values().data(), o.values().data(), t.values().data(), x.values().size());
    return o;
}
A StdBackend::act_gelu_grad(const A& x, const A& t, const A& up) const {
    if (!(x.size() == up.size() && x.shape() == up.shape())) return Backend<A>::act_gelu_grad(x, t, up);
    A o = A::uninitialised(x.shape()); act::gelu_grad(x.values().data(), t.values().data(), up.values().data(), o.values().data(), x.values().size()); return o;
}


// ---- JIT in-place activations: persistent outputs and one-pass gradient accumulation (no temporary tensors) ----
void StdBackend::act_sigmoid_into(A& out, const A& x) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.shape());
    act::sigmoid(x.values().data(), out.values().data_for_overwrite(), x.values().size());
}
void StdBackend::act_tanh_into(A& out, const A& x) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.shape());
    act::tanh_safe(x.values().data(), out.values().data_for_overwrite(), x.values().size());
}
void StdBackend::act_gelu_into(A& out, const A& x, A& t) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.shape());
    if (!(t.size() == x.size() && t.shape() == x.shape())) t = A::uninitialised(x.shape());
    act::gelu(x.values().data(), out.values().data_for_overwrite(), t.values().data_for_overwrite(), x.values().size());
}
void StdBackend::affine_into(A& out, const A& x, double m, double c) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.shape());
    simd::affine(x.values().data(), out.values().data_for_overwrite(), x.size(), static_cast<float>(m), static_cast<float>(c), m != 1.0, c != 0.0);
}
void StdBackend::unary_into(int kind, A& out, const A& x, double alpha, A* aux) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.shape());
    float* ap = nullptr;
    if (aux) {
        if (!((*aux).size() == x.size() && (*aux).shape() == x.shape())) *aux = A::uninitialised(x.shape());
        ap = (*aux).values().data_for_overwrite();
    }
    simd::unary(kind, x.values().data(), out.values().data_for_overwrite(), ap, x.size(), static_cast<float>(alpha));
}
void StdBackend::unary_grad_acc_(int kind, A& grad, const A& x, const A* y, const A* aux, const A& up, double alpha, double c, bool overwrite) const {
    simd::unary_grad_acc(kind, x.values().data(), y ? (*y).values().data() : nullptr, aux ? (*aux).values().data() : nullptr, up.values().data(), grad.values().data(), x.size(), static_cast<float>(alpha),
                         static_cast<float>(c), !std::isinf(c), overwrite);
}
bool StdBackend::act_bias_into(int kind, A& out, A& pre, const A& bias, A* t) const {
    if (!(pre.shape().size() == 2)) return false;
    const std::size_t rows = static_cast<std::size_t>(pre.shape()[0]), cols = static_cast<std::size_t>(pre.shape()[1]);
    if (rows * cols == 0 || bias.size() != cols) return false;
    if (!(out.size() == pre.size() && out.shape() == pre.shape())) out = A::uninitialised(pre.shape());
    float* const po = out.values().data_for_overwrite();  // hoisted: one detach, before the parallel region
    const float* const pb = bias.values().data();
    switch (kind) {
        case 0: { const float* pp = std::as_const(pre).values().data(); simd::rows_parallel(rows, cols, [&](std::size_t r, std::size_t m) { simd::sigmoid_bias_range(pp + r * cols, pb, po + r * cols, m, cols); }); return true; }
        case 1: { const float* pp = std::as_const(pre).values().data(); simd::rows_parallel(rows, cols, [&](std::size_t r, std::size_t m) { simd::tanh_bias_range(pp + r * cols, pb, po + r * cols, m, cols); }); return true; }
        case 2: {
            if (!t) return false;
            if (!((*t).size() == pre.size() && (*t).shape() == pre.shape())) *t = A::uninitialised(pre.shape());
            float* const pt = (*t).values().data_for_overwrite();
            float* const pz = pre.values().data();  // z = pre + bias is written back (the backward needs it)
            simd::rows_parallel(rows, cols, [&](std::size_t r, std::size_t m) { simd::gelu_bias_range(pz + r * cols, pb, po + r * cols, pt + r * cols, m, cols); });
            return true;
        }
        default: return false;
    }
}
void StdBackend::act_sigmoid_grad_acc_(A& grad, const A& y, const A& up, double c, bool overwrite) const {
    if (!(y.shape() == up.shape() && y.shape() == grad.shape())) return Backend<A>::act_sigmoid_grad_acc_(grad, y, up, c, overwrite);
    simd::sigmoid_grad_acc(y.values().data(), up.values().data(), grad.values().data(), y.values().size(), static_cast<float>(c), !std::isinf(c), overwrite);
}
void StdBackend::act_tanh_grad_acc_(A& grad, const A& y, const A& up, double c, bool overwrite) const {
    if (!(y.shape() == up.shape() && y.shape() == grad.shape())) return Backend<A>::act_tanh_grad_acc_(grad, y, up, c, overwrite);
    simd::tanh_grad_acc(y.values().data(), up.values().data(), grad.values().data(), y.values().size(), static_cast<float>(c), !std::isinf(c), overwrite);
}
void StdBackend::act_gelu_grad_acc_(A& grad, const A& x, const A& t, const A& up, double c, bool overwrite) const {
    if (!(x.shape() == up.shape() && x.shape() == grad.shape() && x.shape() == t.shape())) return Backend<A>::act_gelu_grad_acc_(grad, x, t, up, c, overwrite);
    simd::gelu_grad_acc(x.values().data(), t.values().data(), up.values().data(), grad.values().data(), x.values().size(), static_cast<float>(c), !std::isinf(c), overwrite);
}

}  // namespace logds::AGREE
