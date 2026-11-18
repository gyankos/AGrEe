#include "logds/AGREE/computation_graph/operands/backends/torch/torch_backend.hpp"

#ifdef MINI_WITH_TORCH
namespace logds::AGREE {

using A = torch::Tensor;

torch::Device TorchBackend::default_device() {
    const char* env = std::getenv("LOGDS_TORCH_DEVICE");
    return torch::Device(env && *env ? std::string(env) : std::string("cpu"));
}

A TorchBackend::from_vector(std::span<const float> flat, const IntShape& shape) const {
    return torch::from_blob(const_cast<float*>(flat.data()), shape, torch::kFloat32).clone().to(device_);
}
// torch::from_blob shares the caller's memory (like torch.from_numpy): no copy on CPU. Torch has no copy on write, so writes
// through the tensor (in-place optimiser updates on a parameter) are visible to the caller - the usual libtorch contract.
A TorchBackend::from_buffer(const float* data, const IntShape& shape, std::shared_ptr<const void> owner) const {
    auto* keep = new std::shared_ptr<const void>(std::move(owner));
    A t = torch::from_blob(const_cast<float*>(data), shape, [keep](void*) { delete keep; }, torch::kFloat32);
    return device_.is_cpu() ? t : t.to(device_);
}
std::vector<float> TorchBackend::to_vector(const A& x) const {
    A c = x.detach().to(torch::kCPU).contiguous().to(torch::kFloat32);
    return std::vector<float>(c.data_ptr<float>(), c.data_ptr<float>() + c.numel());
}
IntShape TorchBackend::shape(const A& x) const {
    auto s = x.sizes();
    return IntShape(s.begin(), s.end());
}

A TorchBackend::add(const A& x, const A& y) const { return x + y; }
A TorchBackend::sub(const A& x, const A& y) const { return x - y; }
A TorchBackend::mul(const A& x, const A& y) const { return x * y; }
A TorchBackend::div(const A& x, const A& y) const { return x / y; }
A TorchBackend::adds(const A& x, double s) const { return x + s; }
A TorchBackend::muls(const A& x, double s) const { return x * s; }
A TorchBackend::divs(const A& x, double s) const { return x / s; }
A TorchBackend::rsubs(double s, const A& x) const { return s - x; }
A TorchBackend::rdivs(double s, const A& x) const { return s / x; }

A TorchBackend::gt(const A& x, const A& y) const { return (x > y).to(torch::kFloat32); }
A TorchBackend::lt(const A& x, const A& y) const { return (x < y).to(torch::kFloat32); }
A TorchBackend::eq(const A& x, const A& y) const { return (x == y).to(torch::kFloat32); }
A TorchBackend::where(const A& c, const A& x, const A& y) const { return torch::where(c != 0, x, y); }

A TorchBackend::dot(const A& x, const A& w) const { return torch::matmul(x, w); }
A TorchBackend::transpose(const A& x) const { return x.t(); }
A TorchBackend::clip(const A& x, double lo, double hi) const { return torch::clamp(x, lo, hi); }
A TorchBackend::exp(const A& x) const { return torch::exp(x); }
A TorchBackend::log(const A& x) const { return torch::log(x); }
A TorchBackend::log1p(const A& x) const { return torch::log1p(x); }
A TorchBackend::sqrt(const A& x) const { return torch::sqrt(x); }
A TorchBackend::tanh(const A& x) const { return torch::tanh(x); }
A TorchBackend::max(const A& x, int axis, bool keepdims) const { return std::get<0>(torch::max(x, axis, keepdims)); }
A TorchBackend::min(const A& x, int axis, bool keepdims) const { return std::get<0>(torch::min(x, axis, keepdims)); }
A TorchBackend::sum(const A& x, int axis, bool keepdims) const { return torch::sum(x, {axis}, keepdims); }
A TorchBackend::prod(const A& x, int axis, bool keepdims) const { return torch::prod(x, axis, keepdims); }
double TorchBackend::sum_all(const A& x) const { return torch::sum(x).item<double>(); }

A TorchBackend::permute(const A& x, const std::vector<int>& axes) const {
    return x.permute(std::vector<std::int64_t>(axes.begin(), axes.end()));
}
A TorchBackend::slice(const A& x, int dim, std::int64_t start, std::int64_t end) const { return x.slice(dim, start, end).clone(); }
A TorchBackend::squeeze(const A& x, int axis) const { return x.squeeze(axis); }
A TorchBackend::expand_dims(const A& x, int axis) const { return x.unsqueeze(axis); }
A TorchBackend::reshape(const A& x, const IntShape& ns) const { return x.reshape(ns); }
A TorchBackend::stack(const std::vector<A>& xs, int axis) const { return torch::stack(xs, axis); }
A TorchBackend::concat(const std::vector<A>& xs, int axis) const { return torch::cat(xs, axis); }
A TorchBackend::one_hot(const A& x, std::int64_t depth) const {
    return torch::nn::functional::one_hot(x.to(torch::kLong), depth).to(torch::kFloat32);
}
A TorchBackend::gather_nd(const A& x, const A& indices) const {
    const auto k = indices.size(-1);
    std::vector<torch::indexing::TensorIndex> idx;
    A li = indices.to(torch::kLong);
    for (std::int64_t i = 0; i < k; ++i) idx.emplace_back(li.select(-1, i));
    return x.index(idx);
}
A TorchBackend::scatter_add_nd(const A& like, const A& indices, const A& updates) const {
    const auto k = indices.size(-1);
    c10::List<std::optional<A>> idx;
    A li = indices.to(torch::kLong);
    for (std::int64_t i = 0; i < k; ++i) idx.push_back(li.select(-1, i));
    return torch::zeros_like(like).index_put_(idx, updates, /*accumulate=*/true);
}
A TorchBackend::einsum(std::string_view equation, const std::vector<A>& operands) const {
    return torch::einsum(std::string(equation), operands);
}

// ---------------------------------------------------------------------------------------------------------------------
// In-place layer
// ---------------------------------------------------------------------------------------------------------------------
namespace {
bool owned(const A& x) {
    if (!x.defined() || x.dtype() != torch::kFloat32 || !x.is_contiguous() || x.storage_offset() != 0) return false;
    auto* impl = x.unsafeGetTensorImpl();
    return x.use_count() == 1 && impl->unsafe_storage().use_count() == 1;
}
void own(A& x) {
    if (!owned(x)) x = x.to(torch::kFloat32).clone(at::MemoryFormat::Contiguous);
}
}  // namespace

bool TorchBackend::can_steal(const A& x) const { return owned(x); }
void TorchBackend::add_(A& x, const A& y) const { own(x); x.add_(y); }
void TorchBackend::sub_(A& x, const A& y) const { own(x); x.sub_(y); }
void TorchBackend::mul_(A& x, const A& y) const { own(x); x.mul_(y); }
void TorchBackend::div_(A& x, const A& y) const { own(x); x.div_(y); }
void TorchBackend::adds_(A& x, double s) const { own(x); x.add_(s); }
void TorchBackend::muls_(A& x, double s) const { own(x); x.mul_(s); }
void TorchBackend::divs_(A& x, double s) const { own(x); x.div_(s); }
void TorchBackend::rsubs_(double s, A& x) const { own(x); x.neg_().add_(s); }  // s - x == (-x) + s, exact in IEEE
void TorchBackend::rdivs_(double s, A& x) const { own(x); at::div_out(x, at::scalar_tensor(s, x.options()), x); }  // one rounding, like s / x
void TorchBackend::clip_(A& x, double lo, double hi) const { own(x); x.clamp_(lo, hi); }
void TorchBackend::exp_(A& x) const { own(x); x.exp_(); }
void TorchBackend::log_(A& x) const { own(x); x.log_(); }
void TorchBackend::log1p_(A& x) const { own(x); x.log1p_(); }
void TorchBackend::sqrt_(A& x) const { own(x); x.sqrt_(); }
void TorchBackend::tanh_(A& x) const { own(x); x.tanh_(); }
void TorchBackend::fill_zero_(A& x) const { own(x); x.zero_(); }
void TorchBackend::add_clipped_(A& grad, const A& c, double bound, bool overwrite) const {
    if (overwrite) {
        if (grad.sizes() == c.sizes()) {
            // Stale (logically zero) buffer and a contribution of the same shape: the gradient simply BECOMES the (clipped) contribution, no copy.
            // Sharing storage is safe: every in-place write goes through own(), which clones a tensor whose storage is shared (copy-on-write).
            grad = std::isinf(bound) ? c : at::clamp(c, -bound, bound);
            return;
        }
        own(grad);
        grad.zero_();
    }
    own(grad);
    if (std::isinf(bound)) grad.add_(c);
    else grad.add_(c.clamp(-bound, bound));
}
void TorchBackend::gemm(A& out, const A& x, const A& w, bool tx, bool tw, double beta) const {
    const A xx = tx ? x.t() : x, ww = tw ? w.t() : w;
    const bool fits = out.defined() && out.dim() == 2 && out.size(0) == xx.size(0) && out.size(1) == ww.size(1);
    if (!fits) {
        out = at::mm(xx, ww);
        return;
    }
    own(out);
    if (beta == 0.0) at::mm_out(out, xx, ww);
    else out.addmm_(xx, ww, beta, 1.0);
}

// ---- fused activations ----
A TorchBackend::act_sigmoid(const A& x) const { return at::sigmoid(x.clamp(-15.0, 15.0)); }  // KEPT: the exponent of the sigmoid is clipped to +-15
A TorchBackend::act_sigmoid_grad(const A& y, const A& up) const { return at::sigmoid_backward(up, y); }
// (e - 1)/(e + 1) with e = exp(clip(2x, +-15)) is tanh(clip(x, +-7.5))
A TorchBackend::act_tanh(const A& x) const { return at::tanh(x.clamp(-7.5, 7.5)); }
A TorchBackend::act_tanh_grad(const A& y, const A& up) const { return at::tanh_backward(up, y); }
// at::gelu("tanh") is the same formula; the +-15 clip of the tanh argument is the identity in float32 (tanh(9) already rounds to 1)
A TorchBackend::act_gelu(const A& x, A& t) const {
    t = A();  // not needed: gelu_backward recomputes the tanh from x inside its fused kernel
    return at::gelu(x, "tanh");
}
A TorchBackend::act_gelu_grad(const A& x, const A&, const A& up) const { return at::gelu_backward(up, x, "tanh"); }

}  // namespace logds::AGREE
#endif
