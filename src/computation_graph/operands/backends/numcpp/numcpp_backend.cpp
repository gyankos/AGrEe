#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
#include "logds/AGREE/computation_graph/operands/backends/numcpp/numcpp_backend.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"

#include <algorithm>
#include <cmath>

namespace logds::AGREE {

using A = NcArray;

namespace {
float at(const A& a, nc::uint32 r, nc::uint32 c) { return a(a.numRows() == 1 ? 0 : r, a.numCols() == 1 ? 0 : c); }

IntShape shp(const A& a) { return {static_cast<std::int64_t>(a.numRows()), static_cast<std::int64_t>(a.numCols())}; }

template <class F>
A map(const A& x, F&& f, bool transcendental = false) {
    A out = A::uninitialised(x.numRows(), x.numCols());
    kernels::unary(x.data(), out.data(), x.size(), f, transcendental);
    return out;
}

template <class F>
A zip(const A& x, const A& y, F&& f) {
    // fast paths: one operand already has the result shape -> copy it and apply the other one with the OpenMP broadcast patterns
    if (x.shape() == y.shape()) {
        A out = A::uninitialised(x.numRows(), x.numCols());
        float* o = out.data();
        const float *px = x.data(), *py = y.data();
        kernels::for_each_index(out.size(), [&](std::size_t i) { o[i] = f(px[i], py[i]); });
        return out;
    }
    if (broadcasts_into(shp(y), shp(x))) {
        A out(x);
        if (kernels::binary_inplace(out.data(), shp(out), y.data(), shp(y), f)) return out;
    } else if (broadcasts_into(shp(x), shp(y))) {
        A out(y);
        if (kernels::binary_inplace(out.data(), shp(out), x.data(), shp(x), f, /*swap=*/true)) return out;
    }
    const bool rows_ok = x.numRows() == y.numRows() || x.numRows() == 1 || y.numRows() == 1;
    const bool cols_ok = x.numCols() == y.numCols() || x.numCols() == 1 || y.numCols() == 1;
    if (!rows_ok || !cols_ok) throw std::invalid_argument("broadcast: forme incompatibili");
    A out = A::uninitialised(std::max(x.numRows(), y.numRows()), std::max(x.numCols(), y.numCols()));
    for (nc::uint32 r = 0; r < out.numRows(); ++r)
        for (nc::uint32 c = 0; c < out.numCols(); ++c) out(r, c) = f(at(x, r, c), at(y, r, c));
    return out;
}

enum class Red { Max, Min, Sum, Prod };
// axis 0 / -2 : collapse rows ; axis 1 / -1 : collapse columns
A reduce(const A& x, int axis, bool keepdims, Red kind) {
    axis = normalize_axis(axis, 2);
    if (kind == Red::Sum && axis == 0) {  // column sums: one vectorised pass (same summation order as the textbook loop)
        A r = A::uninitialised(1, x.numCols());
        simd::col_sum(x.data(), r.data(), x.numRows(), x.numCols());
        return r;
    }
    const auto ax = axis == 0 ? nc::Axis::ROW : nc::Axis::COL;
    A r;
    switch (kind) {
        case Red::Max: r = A::from_nc(nc::max(x.nc(), ax)); break;
        case Red::Min: r = A::from_nc(nc::min(x.nc(), ax)); break;
        case Red::Sum: r = A::from_nc(nc::sum(x.nc(), ax)); break;
        case Red::Prod: r = A::from_nc(nc::prod(x.nc(), ax)); break;
    }  // NumCpp returns a 1xN row for every kind
    if (keepdims && axis == 1) r.reshape(x.numRows(), 1);
    return r;  // without keepdims, (rows,) stays a 1 x rows row vector
}
}  // namespace

NdVec NumCppBackend::to_nd(const A& x) {  // shares the buffer (copy on write)
    return NdVec({static_cast<std::int64_t>(x.numRows()), static_cast<std::int64_t>(x.numCols())}, x.buffer());
}
A NumCppBackend::from_nd(const NdVec& x) {
    if (x.rank() == 0 || x.rank() > 2)
        throw std::invalid_argument("NumCppBackend: supporta solo tensori 1-D/2-D (risultato di rango " + std::to_string(x.rank()) + "); usare il backend std o torch");
    const auto rows = x.rank() == 2 ? x.shape()[0] : 1, cols = x.rank() == 2 ? x.shape()[1] : x.shape()[0];
    return A(static_cast<nc::uint32>(rows), static_cast<nc::uint32>(cols), x.values());  // shares the buffer
}

A NumCppBackend::from_vector(std::span<const float> flat, const IntShape& shape) const {
    if (shape.size() != 2) throw std::invalid_argument("NumCppBackend: supporta solo tensori 2-D");
    if (flat.size() != static_cast<std::size_t>(shape[0]) * static_cast<std::size_t>(shape[1])) throw std::invalid_argument("NumCppBackend::from_vector: dati incoerenti con la forma");
    return A(static_cast<nc::uint32>(shape[0]), static_cast<nc::uint32>(shape[1]), FloatBuf::copy_of(flat.data(), flat.size()));
}
A NumCppBackend::from_buffer(const float* data, const IntShape& shape, std::shared_ptr<const void> owner) const {
    if (shape.size() != 2) throw std::invalid_argument("NumCppBackend: supporta solo tensori 2-D");
    return A(static_cast<nc::uint32>(shape[0]), static_cast<nc::uint32>(shape[1]),
             FloatBuf::view(data, static_cast<std::size_t>(shape[0]) * static_cast<std::size_t>(shape[1]), std::move(owner)));
}
std::vector<float> NumCppBackend::to_vector(const A& x) const { return x.buffer().to_vector(); }
IntShape NumCppBackend::shape(const A& x) const { return {static_cast<std::int64_t>(x.numRows()), static_cast<std::int64_t>(x.numCols())}; }

A NumCppBackend::add(const A& x, const A& y) const { return zip(x, y, [](float a, float b) { return a + b; }); }
A NumCppBackend::sub(const A& x, const A& y) const { return zip(x, y, [](float a, float b) { return a - b; }); }
A NumCppBackend::mul(const A& x, const A& y) const { return zip(x, y, [](float a, float b) { return a * b; }); }
A NumCppBackend::div(const A& x, const A& y) const { return zip(x, y, [](float a, float b) { return a / b; }); }
A NumCppBackend::adds(const A& x, double s) const { const float f = static_cast<float>(s); return map(x, [f](float a) { return a + f; }); }
A NumCppBackend::muls(const A& x, double s) const { const float f = static_cast<float>(s); return map(x, [f](float a) { return a * f; }); }
A NumCppBackend::divs(const A& x, double s) const { const float f = static_cast<float>(s); return map(x, [f](float a) { return a / f; }); }
A NumCppBackend::rsubs(double s, const A& x) const { const float f = static_cast<float>(s); return map(x, [f](float a) { return f - a; }); }
A NumCppBackend::rdivs(double s, const A& x) const { const float f = static_cast<float>(s); return map(x, [f](float a) { return f / a; }); }

A NumCppBackend::gt(const A& x, const A& y) const { return zip(x, y, [](float a, float b) { return a > b ? 1.f : 0.f; }); }
A NumCppBackend::lt(const A& x, const A& y) const { return zip(x, y, [](float a, float b) { return a < b ? 1.f : 0.f; }); }
A NumCppBackend::eq(const A& x, const A& y) const { return zip(x, y, [](float a, float b) { return a == b ? 1.f : 0.f; }); }
A NumCppBackend::where(const A& c, const A& x, const A& y) const {
    const auto rows = std::max({c.numRows(), x.numRows(), y.numRows()});
    const auto cols = std::max({c.numCols(), x.numCols(), y.numCols()});
    A out(rows, cols);
    for (nc::uint32 r = 0; r < rows; ++r)
        for (nc::uint32 k = 0; k < cols; ++k) out(r, k) = at(c, r, k) != 0.f ? at(x, r, k) : at(y, r, k);
    return out;
}

A NumCppBackend::dot(const A& x, const A& w) const {
    A out;
    gemm(out, x, w, false, false, 0.0);
    return out;
}
A NumCppBackend::transpose(const A& x) const { return A::from_nc(nc::transpose(x.nc())); }
A NumCppBackend::clip(const A& x, double lo, double hi) const {
    const float l = static_cast<float>(lo), h = static_cast<float>(hi);
    return map(x, [l, h](float a) { return std::min(std::max(a, l), h); });
}
A NumCppBackend::exp(const A& x) const { A o = A::uninitialised(x.numRows(), x.numCols()); simd::exp(x.data(), o.data(), x.size()); return o; }
A NumCppBackend::log(const A& x) const { A o = A::uninitialised(x.numRows(), x.numCols()); simd::log(x.data(), o.data(), x.size()); return o; }
A NumCppBackend::log1p(const A& x) const { return map(x, [](float a) { return std::log1p(a); }, true); }
A NumCppBackend::sqrt(const A& x) const { return map(x, [](float a) { return std::sqrt(a); }, true); }
A NumCppBackend::tanh(const A& x) const { return map(x, [](float a) { return std::tanh(a); }, true); }
A NumCppBackend::max(const A& x, int axis, bool keepdims) const { return reduce(x, axis, keepdims, Red::Max); }
A NumCppBackend::min(const A& x, int axis, bool keepdims) const { return reduce(x, axis, keepdims, Red::Min); }
A NumCppBackend::sum(const A& x, int axis, bool keepdims) const { return reduce(x, axis, keepdims, Red::Sum); }
A NumCppBackend::prod(const A& x, int axis, bool keepdims) const { return reduce(x, axis, keepdims, Red::Prod); }
double NumCppBackend::sum_all(const A& x) const { return nc::sum(x.nc())[0]; }

// ---- structural operations: delegated to NdVec, result must fit a 2-D array ----
A NumCppBackend::permute(const A& x, const std::vector<int>& axes) const { return from_nd(to_nd(x).permuted(axes)); }
A NumCppBackend::slice(const A& x, int dim, std::int64_t s, std::int64_t e) const { return from_nd(to_nd(x).sliced(dim, s, e)); }
A NumCppBackend::squeeze(const A& x, int axis) const { return from_nd(to_nd(x).squeezed(axis)); }
A NumCppBackend::expand_dims(const A& x, int axis) const { return from_nd(to_nd(x).expanded(axis)); }
A NumCppBackend::reshape(const A& x, const IntShape& ns) const { return from_nd(to_nd(x).reshaped(ns)); }
A NumCppBackend::stack(const std::vector<A>& xs, int axis) const {
    std::vector<NdVec> v;
    for (auto& x : xs) v.push_back(to_nd(x));
    return from_nd(NdVec::stacked(v, axis));
}
A NumCppBackend::concat(const std::vector<A>& xs, int axis) const {
    std::vector<NdVec> v;
    for (auto& x : xs) v.push_back(to_nd(x));
    return from_nd(NdVec::concatenated(v, axis));
}
A NumCppBackend::one_hot(const A& x, std::int64_t depth) const { return from_nd(to_nd(x).one_hot(depth)); }
A NumCppBackend::gather_nd(const A& x, const A& idx) const { return from_nd(to_nd(x).gather_nd(to_nd(idx))); }
A NumCppBackend::scatter_add_nd(const A& like, const A& idx, const A& upd) const {
    return from_nd(NdVec::scatter_add_nd(to_nd(like), to_nd(idx), to_nd(upd)));
}
A NumCppBackend::einsum(std::string_view eq, const std::vector<A>& ops) const { return einsum_hinted(eq, ops, ~0u); }
A NumCppBackend::einsum_hinted(std::string_view eq, const std::vector<A>& ops, std::uint32_t cand) const {
    std::vector<NdVec> v;
    for (auto& x : ops) v.push_back(to_nd(x));  // shares the buffers
    return from_nd(einsum_engine_run(eq, v, cand));
}

A NumCppBackend::einsum_ctx(std::string_view eq, const std::vector<A>& ops, std::uint32_t cand, const std::vector<OperandCache*>& caches) const {
    std::vector<NdVec> v;
    for (auto& x : ops) v.push_back(to_nd(x));
    return from_nd(einsum_engine_run(eq, v, cand, &caches));
}

A NumCppBackend::einsum_pattern(std::string_view eq, const std::vector<A>& ops, const coo::Coo& pattern) const {
    std::vector<NdVec> v;
    for (auto& x : ops) v.push_back(to_nd(x));
    return from_nd(coo::einsum_at_pattern_routed(eq, v, pattern));
}

// ---------------------------------------------------------------------------------------------------------------------
// In-place layer: NcArray is a contiguous row-major float buffer, the same kernels as the std backend apply.
// ---------------------------------------------------------------------------------------------------------------------
namespace {
template <class F>
void bin_inplace(A& x, const A& y, F f) {
    if (kernels::binary_inplace(x.data(), shp(x), y.data(), shp(y), f)) return;
    const auto R = x.numRows(), C = x.numCols();  // Generic pattern cannot occur for 2-D operands that broadcast into x
    for (nc::uint32 r = 0; r < R; ++r)
        for (nc::uint32 c = 0; c < C; ++c) x(r, c) = f(x(r, c), y(y.numRows() == 1 ? 0 : r, y.numCols() == 1 ? 0 : c));
}
template <class F>
void un_inplace(A& x, F f, bool transcendental = false) {
    float* v = x.data();
    kernels::unary(v, v, x.size(), f, transcendental);
}
}  // namespace

void NumCppBackend::add_(A& x, const A& y) const { bin_inplace(x, y, [](float a, float b) { return a + b; }); }
void NumCppBackend::sub_(A& x, const A& y) const { bin_inplace(x, y, [](float a, float b) { return a - b; }); }
void NumCppBackend::mul_(A& x, const A& y) const { bin_inplace(x, y, [](float a, float b) { return a * b; }); }
void NumCppBackend::div_(A& x, const A& y) const { bin_inplace(x, y, [](float a, float b) { return a / b; }); }
void NumCppBackend::adds_(A& x, double s) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return a + f; }); }
void NumCppBackend::muls_(A& x, double s) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return a * f; }); }
void NumCppBackend::divs_(A& x, double s) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return a / f; }); }
void NumCppBackend::rsubs_(double s, A& x) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return f - a; }); }
void NumCppBackend::rdivs_(double s, A& x) const { const float f = static_cast<float>(s); un_inplace(x, [f](float a) { return f / a; }); }
void NumCppBackend::clip_(A& x, double lo, double hi) const {
    const float l = static_cast<float>(lo), h = static_cast<float>(hi);
    un_inplace(x, [l, h](float a) { return std::min(std::max(a, l), h); });
}
void NumCppBackend::exp_(A& x) const { simd::exp(x.data(), x.data(), x.size()); }
void NumCppBackend::log_(A& x) const { simd::log(x.data(), x.data(), x.size()); }
void NumCppBackend::log1p_(A& x) const { un_inplace(x, [](float a) { return std::log1p(a); }, true); }
void NumCppBackend::sqrt_(A& x) const { un_inplace(x, [](float a) { return std::sqrt(a); }, true); }
void NumCppBackend::tanh_(A& x) const { un_inplace(x, [](float a) { return std::tanh(a); }, true); }
void NumCppBackend::fill_zero_(A& x) const { float* p = x.data_for_overwrite(); std::fill(p, p + x.size(), 0.f); }
void NumCppBackend::add_clipped_(A& grad, const A& c, double bound, bool overwrite) const {
    if (overwrite) {
        if (grad.shape() == c.shape()) {  // stale buffer, same shape: write 0 + clip(c) in ONE pass without reading the old content
            simd::copy_clipped(c.data(), grad.data_for_overwrite(), c.size(), static_cast<float>(bound), !std::isinf(bound));
            return;
        }
        fill_zero_(grad);
    }
    if (std::isinf(bound)) return add_(grad, c);
    const float h = static_cast<float>(bound);
    bin_inplace(grad, c, [h](float g, float v) { return g + std::min(std::max(v, -h), h); });
}
void NumCppBackend::gemm(A& out, const A& x, const A& w, bool tx, bool tw, double beta) const {
    const std::size_t M = tx ? x.numCols() : x.numRows(), K = tx ? x.numRows() : x.numCols();
    const std::size_t K2 = tw ? w.numCols() : w.numRows(), N = tw ? w.numRows() : w.numCols();
    if (K != K2) throw std::invalid_argument("dot: forme non compatibili");
    float b = static_cast<float>(beta);
    if (out.numRows() != M || out.numCols() != N) {
        out = A::uninitialised(static_cast<nc::uint32>(M), static_cast<nc::uint32>(N));
        b = 0.f;
    }
    // beta == 0 overwrites every element: a shared (or foreign) output buffer is replaced instead of copied
    kernels::sgemm(tx, tw, M, N, K, x.data(), w.data(), b == 0.f ? out.data_for_overwrite() : out.data(), b);
}

// ---- fused activations ----
A NumCppBackend::act_sigmoid(const A& x) const { A o = A::uninitialised(x.numRows(), x.numCols()); act::sigmoid(x.data(), o.data(), x.size()); return o; }
A NumCppBackend::act_sigmoid_grad(const A& y, const A& up) const {
    if (!(y.size() == up.size() && y.shape() == up.shape())) return Backend<A>::act_sigmoid_grad(y, up);
    A o = A::uninitialised(y.numRows(), y.numCols()); act::sigmoid_grad(y.data(), up.data(), o.data(), y.size()); return o;
}
A NumCppBackend::act_tanh(const A& x) const { A o = A::uninitialised(x.numRows(), x.numCols()); act::tanh_safe(x.data(), o.data(), x.size()); return o; }
A NumCppBackend::act_tanh_grad(const A& y, const A& up) const {
    if (!(y.size() == up.size() && y.shape() == up.shape())) return Backend<A>::act_tanh_grad(y, up);
    A o = A::uninitialised(y.numRows(), y.numCols()); act::tanh_grad(y.data(), up.data(), o.data(), y.size()); return o;
}
A NumCppBackend::act_gelu(const A& x, A& t) const {
    t = A::uninitialised(x.numRows(), x.numCols());
    A o = A::uninitialised(x.numRows(), x.numCols());
    act::gelu(x.data(), o.data(), t.data(), x.size());
    return o;
}
A NumCppBackend::act_gelu_grad(const A& x, const A& t, const A& up) const {
    if (!(x.size() == up.size() && x.shape() == up.shape())) return Backend<A>::act_gelu_grad(x, t, up);
    A o = A::uninitialised(x.numRows(), x.numCols()); act::gelu_grad(x.data(), t.data(), up.data(), o.data(), x.size()); return o;
}


// ---- JIT in-place activations: persistent outputs and one-pass gradient accumulation (no temporary tensors) ----
void NumCppBackend::act_sigmoid_into(A& out, const A& x) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.numRows(), x.numCols());
    act::sigmoid(x.data(), out.data_for_overwrite(), x.size());
}
void NumCppBackend::act_tanh_into(A& out, const A& x) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.numRows(), x.numCols());
    act::tanh_safe(x.data(), out.data_for_overwrite(), x.size());
}
void NumCppBackend::act_gelu_into(A& out, const A& x, A& t) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.numRows(), x.numCols());
    if (!(t.size() == x.size() && t.shape() == x.shape())) t = A::uninitialised(x.numRows(), x.numCols());
    act::gelu(x.data(), out.data_for_overwrite(), t.data_for_overwrite(), x.size());
}
void NumCppBackend::affine_into(A& out, const A& x, double m, double c) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.numRows(), x.numCols());
    simd::affine(x.data(), out.data_for_overwrite(), x.size(), static_cast<float>(m), static_cast<float>(c), m != 1.0, c != 0.0);
}
void NumCppBackend::unary_into(int kind, A& out, const A& x, double alpha, A* aux) const {
    if (!(out.size() == x.size() && out.shape() == x.shape())) out = A::uninitialised(x.numRows(), x.numCols());
    float* ap = nullptr;
    if (aux) {
        if (!((*aux).size() == x.size() && (*aux).shape() == x.shape())) *aux = A::uninitialised(x.numRows(), x.numCols());
        ap = (*aux).data_for_overwrite();
    }
    simd::unary(kind, x.data(), out.data_for_overwrite(), ap, x.size(), static_cast<float>(alpha));
}
void NumCppBackend::unary_grad_acc_(int kind, A& grad, const A& x, const A* y, const A* aux, const A& up, double alpha, double c, bool overwrite) const {
    simd::unary_grad_acc(kind, x.data(), y ? (*y).data() : nullptr, aux ? (*aux).data() : nullptr, up.data(), grad.data(), x.size(), static_cast<float>(alpha),
                         static_cast<float>(c), !std::isinf(c), overwrite);
}
bool NumCppBackend::act_bias_into(int kind, A& out, A& pre, const A& bias, A* t) const {
    if (!(true)) return false;
    const std::size_t rows = pre.numRows(), cols = pre.numCols();
    if (rows * cols == 0 || bias.size() != cols) return false;
    if (!(out.size() == pre.size() && out.shape() == pre.shape())) out = A::uninitialised(pre.numRows(), pre.numCols());
    float* const po = out.data_for_overwrite();
    switch (kind) {
        case 0: { const float* pp = std::as_const(pre).data(); simd::rows_parallel(rows, cols, [&](std::size_t r, std::size_t m) { simd::sigmoid_bias_range(pp + r * cols, bias.data(), po + r * cols, m, cols); }); return true; }
        case 1: { const float* pp = std::as_const(pre).data(); simd::rows_parallel(rows, cols, [&](std::size_t r, std::size_t m) { simd::tanh_bias_range(pp + r * cols, bias.data(), po + r * cols, m, cols); }); return true; }
        case 2: {
            if (!t) return false;
            if (!((*t).size() == pre.size() && (*t).shape() == pre.shape())) *t = A::uninitialised(pre.numRows(), pre.numCols());
            float* const pt = (*t).data_for_overwrite();
            float* const pz = pre.data();  // z = pre + bias is written back (the backward needs it)
            simd::rows_parallel(rows, cols, [&](std::size_t r, std::size_t m) { simd::gelu_bias_range(pz + r * cols, bias.data(), po + r * cols, pt + r * cols, m, cols); });
            return true;
        }
        default: return false;
    }
}
void NumCppBackend::act_sigmoid_grad_acc_(A& grad, const A& y, const A& up, double c, bool overwrite) const {
    if (!(y.shape() == up.shape() && y.shape() == grad.shape())) return Backend<A>::act_sigmoid_grad_acc_(grad, y, up, c, overwrite);
    simd::sigmoid_grad_acc(y.data(), up.data(), grad.data(), y.size(), static_cast<float>(c), !std::isinf(c), overwrite);
}
void NumCppBackend::act_tanh_grad_acc_(A& grad, const A& y, const A& up, double c, bool overwrite) const {
    if (!(y.shape() == up.shape() && y.shape() == grad.shape())) return Backend<A>::act_tanh_grad_acc_(grad, y, up, c, overwrite);
    simd::tanh_grad_acc(y.data(), up.data(), grad.data(), y.size(), static_cast<float>(c), !std::isinf(c), overwrite);
}
void NumCppBackend::act_gelu_grad_acc_(A& grad, const A& x, const A& t, const A& up, double c, bool overwrite) const {
    if (!(x.shape() == up.shape() && x.shape() == grad.shape() && x.shape() == t.shape())) return Backend<A>::act_gelu_grad_acc_(grad, x, t, up, c, overwrite);
    simd::gelu_grad_acc(x.data(), t.data(), up.data(), grad.data(), x.size(), static_cast<float>(c), !std::isinf(c), overwrite);
}

}  // namespace logds::AGREE
