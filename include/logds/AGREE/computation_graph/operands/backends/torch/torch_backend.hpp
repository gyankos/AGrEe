// torch_backend.hpp - Backend<torch::Tensor> on top of libTorch (any rank, float32).
// Compiled only when CMake finds Torch (MINI_WITH_TORCH is defined). Verified against libtorch 2.12.0+cpu (tests/test_torch_backend.cpp,
// gradcheck on both backends). CPU only: tensors live on the default device, CUDA placement is NOT implemented.
#pragma once
#ifdef MINI_WITH_TORCH
#include <torch/torch.h>

#include "logds/AGREE/computation_graph/operands/backends/backend.hpp"

namespace logds::AGREE {

class TorchBackend final : public Backend<torch::Tensor> {
public:
    using A = torch::Tensor;
    static constexpr std::string_view kName = "torch";

    // Device the tensors created by from_vector live on; every other operation follows its operands. The default comes from the
    // environment variable LOGDS_TORCH_DEVICE ("cpu", "cuda", "cuda:1", ...; unset = cpu). Needs a libtorch CUDA build for "cuda".
    explicit TorchBackend(torch::Device device = default_device()) : device_(device) {}
    static torch::Device default_device();
    const torch::Device& device() const { return device_; }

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

    // ---- in-place layer (see Backend). Handles are shallow, so every primitive first makes sure it owns its buffer
    // (copy-on-write): a tensor shared with a live view / another handle is cloned instead of being corrupted.
    bool can_steal(const A& x) const override;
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
    void add_clipped_(A& grad, const A& contribution, double c, bool overwrite = false) const override;
    void gemm(A& out, const A& x, const A& w, bool tx, bool tw, double beta) const override;
    // ---- fused activations: ATen's fused kernels instead of 5-14 separate calls (rounding may differ in the last ulp from the composite chain) ----
    A act_sigmoid(const A& x) const override;
    A act_sigmoid_grad(const A& y, const A& up) const override;
    A act_tanh(const A& x) const override;
    A act_tanh_grad(const A& y, const A& up) const override;
    A act_gelu(const A& x, A& t) const override;
    A act_gelu_grad(const A& x, const A& t, const A& up) const override;
    using Backend<A>::add; using Backend<A>::sub; using Backend<A>::mul; using Backend<A>::div;
    using Backend<A>::adds; using Backend<A>::muls; using Backend<A>::divs; using Backend<A>::rsubs; using Backend<A>::rdivs;
    using Backend<A>::clip; using Backend<A>::exp; using Backend<A>::log; using Backend<A>::log1p; using Backend<A>::sqrt; using Backend<A>::tanh;

private:
    torch::Device device_;
};

}  // namespace logds::AGREE
#endif
