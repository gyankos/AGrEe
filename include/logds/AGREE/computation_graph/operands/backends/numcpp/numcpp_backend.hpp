// numcpp_backend.hpp - Backend<nc::NdArray<float>> on top of NumCpp (tensors of rank <= 2).
//
// NumCpp has no NumPy-style broadcasting between array/array operands, so the element-wise binary
// operations are broadcast in the .cpp. Structural operations that NumCpp lacks (einsum, gather_nd,
// stack, ...) are delegated to NdVec and converted back; anything that does not fit a 2-D array
// (rank >= 3) is rejected with a clear message. A rank-1 result is represented as a 1 x n row,
// the same convention used for non-keepdims reductions.
#pragma once
#ifndef NUMCPP_NO_USE_BOOST
#define NUMCPP_NO_USE_BOOST
#endif
#include "NumCpp.hpp"
#include "logds/AGREE/computation_graph/operands/backends/backend.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/float_buf.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/activations.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"

namespace logds::AGREE {

// NcArray: the tensor of the NumCpp backend (2-D, row-major). It keeps the interface of nc::NdArray<float> that the backend uses, but its storage is a
// shared copy-on-write FloatBuf (float_buf.hpp): copying a tensor copies a handle, reshape / squeeze / expand_dims alias, the tape's inputs and outputs
// are shared with the caller, and a NumPy array can be wrapped without a copy. NumCpp algorithms run on a non-owning nc::NdArray over the same bytes (nc()).
class NcArray {
public:
    struct Shape {
        nc::uint32 rows = 0, cols = 0;
        bool operator==(const Shape&) const = default;
    };
    NcArray() = default;
    NcArray(nc::uint32 rows, nc::uint32 cols) : rows_(rows), cols_(cols), buf_(FloatBuf::filled(static_cast<std::size_t>(rows) * cols, 0.f)) {}
    NcArray(nc::uint32 rows, nc::uint32 cols, FloatBuf buf) : rows_(rows), cols_(cols), buf_(std::move(buf)) {}
    static NcArray uninitialised(nc::uint32 rows, nc::uint32 cols) { return NcArray(rows, cols, FloatBuf::uninitialised(static_cast<std::size_t>(rows) * cols)); }
    // copy of a NumCpp array (results of nc:: algorithms)
    static NcArray from_nc(const nc::NdArray<float>& a) { return NcArray(a.numRows(), a.numCols(), FloatBuf::copy_of(a.data(), a.size())); }

    nc::uint32 numRows() const { return rows_; }
    nc::uint32 numCols() const { return cols_; }
    std::size_t size() const { return buf_.size(); }
    Shape shape() const { return {rows_, cols_}; }
    const float* data() const { return buf_.data(); }
    float* data() { return buf_.data(); }                          // mutable: private copy first if shared
    float* data_for_overwrite() { return buf_.data_for_overwrite(); }  // mutable, old content not needed
    const float* begin() const { return buf_.begin(); }
    const float* end() const { return buf_.end(); }
    float* begin() { return buf_.begin(); }
    float* end() { return buf_.end(); }
    float operator()(nc::uint32 r, nc::uint32 c) const { return buf_[static_cast<std::size_t>(r) * cols_ + c]; }
    float& operator()(nc::uint32 r, nc::uint32 c) { return buf_[static_cast<std::size_t>(r) * cols_ + c]; }
    void reshape(nc::uint32 rows, nc::uint32 cols) { rows_ = rows; cols_ = cols; }
    const FloatBuf& buffer() const { return buf_; }
    FloatBuf& buffer() { return buf_; }
    // non-owning NumCpp view for READING (algorithms of NumCpp); never write through it
    nc::NdArray<float> nc() const { return nc::NdArray<float>(const_cast<float*>(buf_.data()), rows_, cols_, nc::PointerPolicy::SHELL); }

private:
    nc::uint32 rows_ = 0, cols_ = 0;
    FloatBuf buf_;
};

class NumCppBackend final : public Backend<NcArray> {
public:
    using A = NcArray;
    static constexpr std::string_view kName = "numcpp";
    std::string_view name() const override { return kName; }

    A from_vector(std::span<const float> flat, const IntShape& shape) const override;
    A from_buffer(const float* data, const IntShape& shape, std::shared_ptr<const void> owner) const override;
    std::vector<float> to_vector(const A& x) const override;
    IntShape shape(const A& x) const override;
    A add(const A& x, const A& y) const override;
    A sub(const A& x, const A& y) const override;
    A mul(const A& x, const A& y) const override;
    A div(const A& x, const A& y) const override;
    A adds(const A& x, double s) const override;
    A muls(const A& x, double s) const override;
    A divs(const A& x, double s) const override;
    A rsubs(double s, const A& x) const override;
    A rdivs(double s, const A& x) const override;
    A gt(const A& x, const A& y) const override;
    A lt(const A& x, const A& y) const override;
    A eq(const A& x, const A& y) const override;
    A where(const A& c, const A& x, const A& y) const override;
    using Backend<A>::where;
    A dot(const A& x, const A& w) const override;
    A transpose(const A& x) const override;
    A clip(const A& x, double lo, double hi) const override;
    A exp(const A& x) const override;
    A log(const A& x) const override;
    A log1p(const A& x) const override;
    A sqrt(const A& x) const override;
    A tanh(const A& x) const override;
    A max(const A& x, int axis, bool keepdims) const override;
    A min(const A& x, int axis, bool keepdims) const override;
    A sum(const A& x, int axis, bool keepdims) const override;
    A prod(const A& x, int axis, bool keepdims) const override;
    double sum_all(const A& x) const override;
    A permute(const A& x, const std::vector<int>& axes) const override;
    A slice(const A& x, int dim, std::int64_t start, std::int64_t end) const override;
    A squeeze(const A& x, int axis) const override;
    A expand_dims(const A& x, int axis) const override;
    A reshape(const A& x, const IntShape& new_shape) const override;
    A stack(const std::vector<A>& xs, int axis) const override;
    A concat(const std::vector<A>& xs, int axis) const override;
    A one_hot(const A& x, std::int64_t depth) const override;
    A gather_nd(const A& x, const A& indices) const override;
    A scatter_add_nd(const A& like, const A& indices, const A& updates) const override;
    A einsum(std::string_view equation, const std::vector<A>& operands) const override;
    A einsum_hinted(std::string_view equation, const std::vector<A>& operands, std::uint32_t sparse_candidates) const override;
    A einsum_ctx(std::string_view equation, const std::vector<A>& operands, std::uint32_t sparse_candidates, const std::vector<OperandCache*>& caches) const override;
    bool plans_einsum() const override { return true; }
    bool has_einsum_pattern() const override { return true; }
    A einsum_pattern(std::string_view equation, const std::vector<A>& operands, const coo::Coo& pattern) const override;
    // ---- in-place layer (see Backend): OpenMP / SIMD kernels on the contiguous buffer ----
    void add_(A& x, const A& y) const override;
    void sub_(A& x, const A& y) const override;
    void mul_(A& x, const A& y) const override;
    void div_(A& x, const A& y) const override;
    void adds_(A& x, double s) const override;
    void muls_(A& x, double s) const override;
    void divs_(A& x, double s) const override;
    void rsubs_(double s, A& x) const override;
    void rdivs_(double s, A& x) const override;
    void clip_(A& x, double lo, double hi) const override;
    void exp_(A& x) const override;
    void log_(A& x) const override;
    void log1p_(A& x) const override;
    void sqrt_(A& x) const override;
    void tanh_(A& x) const override;
    void fill_zero_(A& x) const override;
    const float* raw(const A& x) const override { return x.data(); }
    float* raw_mut(A& x) const override { return x.data(); }
    float* raw_out(A& x) const override { return x.data_for_overwrite(); }
    void add_clipped_(A& grad, const A& contribution, double c, bool overwrite = false) const override;
    void gemm(A& out, const A& x, const A& w, bool tx, bool tw, double beta) const override;
    // ---- fused activations: one pass each (activations.hpp) ----
    A act_sigmoid(const A& x) const override;
    A act_sigmoid_grad(const A& y, const A& up) const override;
    A act_tanh(const A& x) const override;
    A act_tanh_grad(const A& y, const A& up) const override;
    void act_sigmoid_into(std::optional<A>& out, const A& x) const override;
    void act_tanh_into(std::optional<A>& out, const A& x) const override;
    void act_gelu_into(std::optional<A>& out, const A& x, std::optional<A>& t) const override;
    bool supports_unary() const override { return true; }
    void affine_into(std::optional<A>& out, const A& x, double m, double c) const override;
    void unary_into(int kind, std::optional<A>& out, const A& x, double alpha, std::optional<A>* aux) const override;
    void unary_grad_acc_(int kind, A& grad, const A& x, const A* y, const A* aux, const A& up, double alpha, double c, bool overwrite) const override;
    bool act_bias_into(int kind, std::optional<A>& out, A& pre, const A& bias, std::optional<A>* t) const override;
    void act_sigmoid_grad_acc_(A& grad, const A& y, const A& up, double c, bool overwrite = false) const override;
    void act_tanh_grad_acc_(A& grad, const A& y, const A& up, double c, bool overwrite = false) const override;
    void act_gelu_grad_acc_(A& grad, const A& x, const A& t, const A& up, double c, bool overwrite = false) const override;
    A act_gelu(const A& x, A& t) const override;
    A act_gelu_grad(const A& x, const A& t, const A& up) const override;
    using Backend<A>::add; using Backend<A>::sub; using Backend<A>::mul; using Backend<A>::div;
    using Backend<A>::adds; using Backend<A>::muls; using Backend<A>::divs; using Backend<A>::rsubs; using Backend<A>::rdivs;
    using Backend<A>::clip; using Backend<A>::exp; using Backend<A>::log; using Backend<A>::log1p; using Backend<A>::sqrt; using Backend<A>::tanh;

private:
    static NdVec to_nd(const A& x);
    static A from_nd(const NdVec& x);
};

}  // namespace logds::AGREE
