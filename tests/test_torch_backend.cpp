// test_torch_backend.cpp (Catch2) - Backend<torch::Tensor> against the reference StdBackend, and the JIT on libTorch tensors.
// Built only with -DLOGDS_WITH_TORCH=ON. The std backend is the reference: both start from the same float32 data.
#ifdef MINI_WITH_TORCH
#include <cmath>

#include "logds/AGREE/grad_engine/config.hpp"

// libTorch defines its own glog-style CHECK macro: include the library first, drop it, then let Catch2 define CHECK
#ifdef CHECK
#undef CHECK
#endif
#ifdef CHECK_FALSE
#undef CHECK_FALSE
#endif
#include <catch2/catch_test_macros.hpp>

using namespace logds::AGREE;
using TA = TorchBackend::tensor_type;
using SA = StdBackend::tensor_type;

namespace {
const TorchBackend tb;
const StdBackend sb;

std::vector<float> data(std::size_t n, std::uint32_t seed, double scale = 1.0, double shift = 0.0) {
    NumpyLegacyRandn r;
    r.seed(seed);
    std::vector<float> v(n);
    for (auto& x : v) x = static_cast<float>(r.next() * scale + shift);
    return v;
}
double rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30;
    double m = 0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(double(a[i]) - b[i]) / (1.0 + std::abs(double(b[i]))));
    return m;
}
// the same expression on both backends
template <class F>
void same(const std::string& label, F&& f, double tol = 1e-5) {
    INFO(label);
    const auto t = f(tb), s = f(sb);
    CHECK(rel_diff(t.first, s.first) <= tol);
    CHECK(t.second == s.second);  // shape
}
template <class B>
auto mk(const B& b, std::uint32_t seed, IntShape sh, double scale = 1.0, double shift = 0.0) {
    return b.from_vector(data(element_count(sh), seed, scale, shift), sh);
}
template <class B, class T>
std::pair<std::vector<float>, IntShape> out(const B& b, const T& x) { return {b.to_vector(x), b.shape(x)}; }
}  // namespace

TEST_CASE("torch backend: element-wise primitives equal the std backend", "[torch]") {
    same("add/sub/mul/div + broadcasting", [](const auto& b) {
        auto x = mk(b, 1, {3, 4}), y = mk(b, 2, {1, 4}, 1.0, 3.0);
        return out(b, b.div(b.mul(b.sub(b.add(x, y), y), y), y));
    });
    same("scalar ops", [](const auto& b) {
        auto x = mk(b, 3, {3, 4}, 1.0, 2.0);
        return out(b, b.rdivs(2.0, b.rsubs(1.0, b.divs(b.muls(b.adds(x, 0.5), 3.0), 2.0))));
    });
    same("comparisons + where", [](const auto& b) {
        auto x = mk(b, 4, {3, 4}), y = mk(b, 5, {3, 4});
        return out(b, b.where(b.gt(x, y), x, b.where(b.lt(x, y), y, b.eq(x, y))));
    });
    same("clip / exp / log / log1p / sqrt / tanh", [](const auto& b) {
        auto x = mk(b, 6, {3, 4}, 1.0, 3.0);
        return out(b, b.add(b.add(b.clip(x, -1.0, 2.0), b.exp(b.clip(x, -3.0, 3.0))), b.add(b.log(b.clip(x, 1e-3, 1e3)), b.add(b.log1p(b.clip(x, 0.0, 9.0)), b.add(b.sqrt(b.clip(x, 1e-6, 1e6)), b.tanh(x))))));
    });
    same("ge / le (derived)", [](const auto& b) {
        auto x = mk(b, 7, {3, 4}), y = b.clip(x, -0.2, 0.2);
        return out(b, b.add(b.ge(x, y), b.le(x, y)));
    });
}

TEST_CASE("torch backend: reductions and structure equal the std backend", "[torch]") {
    for (int axis : {0, 1, -1}) {
        same("max/min/sum/prod axis " + std::to_string(axis), [axis](const auto& b) {
            auto x = mk(b, 8, {3, 4}, 0.5, 1.0);
            return out(b, b.add(b.add(b.max(x, axis, false), b.min(x, axis, false)), b.add(b.sum(x, axis, false), b.prod(x, axis, false))));
        });
        same("keepdims axis " + std::to_string(axis), [axis](const auto& b) { return out(b, b.sum(mk(b, 9, {3, 4}), axis, true)); });
    }
    same("sum_all", [](const auto& b) { return std::pair{std::vector<float>{static_cast<float>(b.sum_all(mk(b, 10, {3, 4})))}, IntShape{}}; });
    same("dot / transpose", [](const auto& b) { return out(b, b.dot(b.transpose(mk(b, 11, {5, 3})), mk(b, 12, {5, 2}))); });
    same("permute / reshape / slice", [](const auto& b) {
        auto x = mk(b, 13, {2, 3, 4});
        return out(b, b.slice(b.reshape(b.permute(x, {2, 0, 1}), {4, 6}), 1, 1, 5));
    });
    same("squeeze / expand_dims", [](const auto& b) { return out(b, b.squeeze(b.expand_dims(mk(b, 14, {3, 4}), 1), 1)); });
    same("stack / concat", [](const auto& b) {
        auto x = mk(b, 15, {2, 3}), y = mk(b, 16, {2, 3});
        return out(b, b.concat({b.stack({x, y}, 0), b.stack({y, x}, 0)}, 2));
    });
    same("one_hot", [](const auto& b) { return out(b, b.one_hot(b.from_vector(std::vector<float>{0, 2, 1, 3}, {4}), 4)); });
    same("gather_nd / scatter_add_nd", [](const auto& b) {
        auto x = mk(b, 17, {4, 3});
        auto idx = b.from_vector(std::vector<float>{0, 1, 3, 2, 0, 1}, {3, 2});
        auto g = b.gather_nd(x, idx);
        return out(b, b.add(b.scatter_add_nd(x, idx, g), x));
    });
    same("einsum (matmul, batch, 3 operands, trace-like sum)", [](const auto& b) {
        auto a = mk(b, 18, {3, 4}), c = mk(b, 19, {4, 5}), d = mk(b, 20, {5, 2});
        auto e1 = b.einsum("ij,jk->ik", {a, c});
        auto e3 = b.einsum("ij,jk,kl->il", {a, c, d});
        auto t = b.einsum("ij->", {a});
        return out(b, b.concat({b.reshape(e1, {15}), b.reshape(e3, {6}), b.reshape(t, {1})}, 0));
    }, 1e-4);
}

namespace {
// the same graph on any backend: parameters from the same data; returns outputs and parameter gradients
template <class B>
struct GraphRun {
    std::map<std::string, std::vector<float>> out, grad;
    std::vector<std::string> log;
};
template <class B>
GraphRun<B> run_graph(const B& backend, bool optimize, const GradClip& clip) {
    using A = typename B::tensor_type;
    auto bp = std::make_shared<B>(backend);  // copy: keeps the device of the backend that was passed in
    TapeBuilder<A> bd(bp);
    bd.set_grad_clip(clip);
    bd.register_input("X", Shape{"B", 4});
    for (int i = 0; i < 3; ++i) {
        const std::string n(1, "abc"[i]);
        bd.register_parameter("W" + n, bp->from_vector(data(12, 30 + i, 0.5), {4, 3}), {.requires_grad = true});
        bd.register_parameter("B" + n, bp->from_vector(std::vector<float>(3, 0.1f), {1, 3}), {.requires_grad = true});
        bd.add_operation("Linear", n, {"X", "W" + n, "B" + n});
    }
    bd.add_operation("Sigmoid", "sa", {"a"}).add_operation("Tanh", "tb", {"sa"})
        .add_operation("CellWiseSum", "s1", {"b", "c"}).add_operation("CellWiseSum", "s2", {"s1", "tb"})
        .add_operation("HadamardProduct", "h1", {"a", "b"}).add_operation("HadamardProduct", "h2", {"h1", "c"})
        .add_operation("GoedelAnd", "m1", {"a", "b"}).add_operation("GoedelAnd", "m2", {"m1", "c"})
        .add_operation("ScalarAlgebra", "sc1", {"s2"}, {.params = {{"mode", "MUL"}, {"scalar", 2.0}}})
        .add_operation("ScalarAlgebra", "sc2", {"sc1"}, {.params = {{"mode", "ADD"}, {"scalar", 0.5}}});
    auto tape = bd.build(optimize);
    tape->set_verbose(false);
    auto outs = tape->transform({{"X", bp->from_vector(data(32 * 4, 42), {32, 4})}});
    std::map<std::string, A> ext;
    GraphRun<B> r;
    for (auto& [n, v] : outs) {
        r.out[n] = bp->to_vector(v);
        ext.emplace(n, bp->from_vector(std::vector<float>(r.out[n].size(), 1.f), bp->shape(v)));
    }
    tape->backward_with_multiple_external_grads(ext);
    for (const char* p : {"Wa", "Ba", "Wb", "Bb", "Wc", "Bc"}) r.grad[p] = tape->tensor(p).grad ? bp->to_vector(*tape->tensor(p).grad) : std::vector<float>{};
    r.log = tape->jit_report();
    return r;
}
double map_diff(const std::map<std::string, std::vector<float>>& a, const std::map<std::string, std::vector<float>>& b) {
    double m = 0;
    if (a.size() != b.size()) return 1e30;
    for (auto& [k, v] : a) m = std::max(m, rel_diff(v, b.at(k)));
    return m;
}
bool merged(const std::vector<std::string>& log) {
    for (auto& l : log) if (l.find("merge") != std::string::npos) return true;
    return false;
}
}  // namespace

TEST_CASE("torch backend: a graph gives the same forward values and gradients as the std backend", "[torch][graph]") {
    for (const GradClip& clip : {GradClip{}, GradClip::off()}) {
        const auto t = run_graph<TorchBackend>(tb, false, clip);
        const auto s = run_graph<StdBackend>(sb, false, clip);
        CHECK(map_diff(t.out, s.out) <= 1e-5);
        CHECK(map_diff(t.grad, s.grad) <= 1e-4);
    }
}

TEST_CASE("torch backend: the optimised tape equals the plain tape (chain / affine / merge)", "[torch][jit]") {
    for (const GradClip& clip : {GradClip{}, GradClip::off()}) {
        const auto plain = run_graph<TorchBackend>(tb, false, clip), fused = run_graph<TorchBackend>(tb, true, clip);
        INFO((clip.active() ? "clip 2/5" : "clip off"));
        CHECK(fused.log.size() > 1);
        CHECK(map_diff(plain.out, fused.out) <= 1e-5);
        CHECK(map_diff(plain.grad, fused.grad) <= 1e-5);
        // the Hadamard tree is merged only with clipping off; the Goedel / Sum trees always
        CHECK(merged(fused.log));
        bool had = false;
        for (auto& l : fused.log) had = had || l.find("merge[Prod]") != std::string::npos;
        CHECK(had == !clip.active());
    }
}
#endif

TEST_CASE("torch backend: device selection (default cpu, LOGDS_TORCH_DEVICE, explicit)", "[torch][device]") {
    unsetenv("LOGDS_TORCH_DEVICE");
    CHECK(TorchBackend::default_device().is_cpu());
    CHECK(TorchBackend().device().is_cpu());
    setenv("LOGDS_TORCH_DEVICE", "cpu", 1);
    CHECK(TorchBackend().device().is_cpu());
    unsetenv("LOGDS_TORCH_DEVICE");
    const TorchBackend cpu{torch::Device(torch::kCPU)};
    const auto x = cpu.from_vector(std::vector<float>{1, 2, 3, 4}, {2, 2});
    CHECK(x.device().is_cpu());
    CHECK(cpu.to_vector(cpu.add(x, x)) == std::vector<float>{2, 4, 6, 8});
}

// Runs only where libtorch was built with CUDA and a device exists (not in the sandbox this was developed in): the GPU results must equal the std backend.
TEST_CASE("torch backend on CUDA equals the std backend", "[torch][cuda]") {
    if (!torch::cuda::is_available()) SKIP("no CUDA device available");
    const TorchBackend gpu{torch::Device(torch::kCUDA)};
    auto x = gpu.from_vector(data(12, 1), {3, 4});
    CHECK(x.device().is_cuda());
    auto y = gpu.einsum("ij,kj->ik", {x, x});
    CHECK(y.device().is_cuda());
    auto sx = sb.from_vector(data(12, 1), {3, 4});
    CHECK(rel_diff(gpu.to_vector(y), sb.to_vector(sb.einsum("ij,kj->ik", {sx, sx}))) <= 1e-4);
    for (const GradClip& clip : {GradClip{}, GradClip::off()}) {
        const auto g = run_graph<TorchBackend>(gpu, true, clip);
        const auto s = run_graph<StdBackend>(sb, true, clip);
        CHECK(map_diff(g.out, s.out) <= 1e-4);
        CHECK(map_diff(g.grad, s.grad) <= 1e-3);
    }
}
