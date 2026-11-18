// std_backend.hpp - Backend<NdVec>: plain standard-library implementation (works for any rank).
// Method bodies are in src/backends/std_backend.cpp.
#pragma once
#include "logds/AGREE/computation_graph/operands/backends/backend.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/activations.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"

namespace logds::AGREE {

class StdBackend final : public Backend<NdVec> {
public:
    using A = NdVec;
    static constexpr std::string_view kName = "std";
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
    bool has_einsum_pattern_values() const override { return true; }
    std::vector<float> einsum_pattern_values(std::string_view equation, const std::vector<A>& operands, const coo::Coo& pattern) const override;
    void scatter_pattern_add_(A& dense, const coo::Coo& pattern, const std::vector<float>& values) const override;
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
    const float* raw(const A& x) const override { return x.values().data(); }
    float* raw_mut(A& x) const override { return x.values().data(); }
    float* raw_out(A& x) const override { return x.values().data_for_overwrite(); }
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
};

}  // namespace logds::AGREE
