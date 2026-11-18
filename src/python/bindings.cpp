// bindings.cpp - nanobind module `logds.AGREE.pipeline._core`: the C++ engine (TapeBuilder, GradientTape, losses, optimisers, JIT)
// exposed to Python with the C++ backends only ("std", "numcpp" and, if compiled in, "torch").
//
// One set of classes is generated per compiled-in backend by bind_backend<B>() (names <Class>_<backend>); the Python
// package (python/logds/AGREE/pipeline/__init__.py) offers the user-facing factories TapeBuilder("std"), make_loss(...).
// Tensors cross the boundary as float32 NumPy arrays (copied: the C++ side owns its storage). Because the whole engine is
// templated on the tensor type, nothing of the C++ code had to change to be exported.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/grad_engine/config.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace logds::AGREE;

namespace {

using Arr = nb::ndarray<nb::numpy, const float, nb::c_contig>;
using Out = nb::ndarray<nb::numpy, float>;

// ---- Python values -> parameter bags --------------------------------------------------------------------------
ParamValue to_param(const nb::handle& v) {
    if (nb::isinstance<nb::bool_>(v)) return ParamValue(nb::cast<bool>(v));
    if (nb::isinstance<nb::int_>(v)) return ParamValue(nb::cast<std::int64_t>(v));
    if (nb::isinstance<nb::float_>(v)) return ParamValue(nb::cast<double>(v));
    if (nb::isinstance<nb::str>(v)) return ParamValue(nb::cast<std::string>(v));
    if (nb::isinstance<nb::list>(v) || nb::isinstance<nb::tuple>(v)) return ParamValue(nb::cast<std::vector<std::int64_t>>(v));
    throw nb::type_error("parametro non supportato: usare bool, int, float, str o liste di int");
}
ParamBag to_bag(const nb::kwargs& kw) {
    ParamBag p;
    for (auto [k, v] : kw) p.set(nb::cast<std::string>(k), to_param(v));
    return p;
}
OptimizerParams to_optimizer_params(const nb::kwargs& kw) {
    OptimizerParams p;
    for (auto [k, v] : kw) set_param(p, nb::cast<std::string>(k), nb::cast<double>(v));
    return p;
}
Shape to_shape_py(const std::vector<std::variant<std::int64_t, std::string>>& dims) {
    Shape s;
    for (auto& d : dims) s.push_back(d);
    return s;
}

template <class B>
void bind_backend(nb::module_& m) {
    using A = typename B::tensor_type;
    const std::string sfx = std::string(B::kName);
    auto backend = std::make_shared<B>();  // one backend instance (and RNG state) per module
    std::shared_ptr<const Backend<A>> cb = backend;

    // NumPy (or anything with the buffer / DLPack protocol) -> A. Containers of ndarrays are NOT used in signatures:
    // every array is converted explicitly (nb::cast converts dtype / layout to contiguous float32 if needed).
    auto to_A = [cb](nb::handle h) {
        Arr a = nb::cast<Arr>(h);
        IntShape sh(a.ndim());
        for (std::size_t i = 0; i < a.ndim(); ++i) sh[i] = static_cast<std::int64_t>(a.shape(i));
        // zero copy: the backend wraps the array's memory; the shared_ptr keeps the ndarray (and so the NumPy buffer) alive
        auto owner = std::make_shared<Arr>(a);
        return cb->from_buffer(owner->data(), sh, std::shared_ptr<const void>(owner));
    };
    auto to_np = [cb](const A& x) {
        auto* v = new std::vector<float>(cb->to_vector(x));
        const IntShape sh = cb->shape(x);
        std::vector<std::size_t> dims(sh.begin(), sh.end());
        nb::capsule owner(v, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
        return Out(v->data(), dims.size(), dims.data(), owner);
    };
    auto to_map = [=](const nb::dict& in) {
        std::map<std::string, A> out;
        for (auto [k, v] : in) out.emplace(nb::cast<std::string>(k), to_A(v));
        return out;
    };
    auto to_dict = [=](const std::map<std::string, A>& in) {
        nb::dict d;
        for (auto& [k, v] : in) d[k.c_str()] = nb::cast(to_np(v));
        return d;
    };

    using Builder = TapeBuilder<A>;
    using Tape = GradientTape<A>;
    using Opt = Optimizer<A>;

    struct PyLoss {
        std::shared_ptr<const LossFunction<A>> fn;
    };
    nb::class_<PyLoss>(m, ("Loss_" + sfx).c_str())
        .def_prop_ro("type_name", [](const PyLoss& l) { return std::string(l.fn->type_name()); })
        .def_prop_ro("needs_target", [](const PyLoss& l) { return l.fn->needs_target(); })
        .def("backward", [=](const PyLoss& l, nb::object pred, nb::object target) {
            A t{}; const bool has = !target.is_none();
            if (has) t = to_A(target);
            return to_np(l.fn->backward(to_A(pred), has ? &t : nullptr, *cb));
        }, "pred"_a, "target"_a = nb::none());
    m.def(("make_loss_" + sfx).c_str(), [](const std::string& name, nb::kwargs kw) {
        std::unique_ptr<LossFunction<A>> l = LossRegistry<A>::instance().create(name, to_bag(kw));
        if (!l) throw std::invalid_argument("loss sconosciuta: " + name);
        return PyLoss{std::shared_ptr<const LossFunction<A>>(std::move(l))};
    }, "name"_a, "kwargs"_a);

    nb::class_<Opt>(m, ("Optimizer_" + sfx).c_str())
        .def("step", &Opt::step)
        .def("clip_grad_and_step", &Opt::clip_grad_and_step, "max_norm"_a = nb::none())
        .def("clip_grad_norm", &Opt::clip_grad_norm, "max_norm"_a = 1.0)
        .def("get_total_grad_norm", &Opt::get_total_grad_norm)
        .def_prop_ro("type_name", [](const Opt& o) { return std::string(o.type_name()); });

    nb::class_<Tape>(m, ("GradientTape_" + sfx).c_str())
        .def("forward", [=](Tape& t, const nb::dict& in) { t.forward(to_map(in)); }, "inputs"_a)
        .def("transform", [=](Tape& t, const nb::dict& in) { return to_dict(t.transform(to_map(in))); }, "inputs"_a)
        .def("check_compliance_before_forward", [=](Tape& t, const nb::dict& in) { t.check_compliance_before_forward(to_map(in)); }, "inputs"_a)
        .def("add_loss", [=](Tape& t, const std::string& node, const PyLoss& l, nb::object target) {
            if (target.is_none()) t.add_loss(node, l.fn);
            else t.add_loss(node, l.fn, to_A(target));
        }, "node"_a, "loss"_a, "target"_a = nb::none())
        .def("backward", &Tape::backward)
        .def("backward_with_external_grad", [=](Tape& t, const std::string& node, nb::object g) { t.backward_with_external_grad(node, to_A(g)); }, "node"_a, "grad"_a)
        .def("backward_with_multiple_external_grads", [=](Tape& t, const nb::dict& g) { t.backward_with_multiple_external_grads(to_map(g)); }, "grads"_a)
        .def("create_optimizer", [](Tape& t, const std::string& name, nb::kwargs kw) { return t.create_optimizer(name, to_optimizer_params(kw)); }, "name"_a, "kwargs"_a)
        .def("tensor_data", [=](Tape& t, const std::string& n) -> nb::object {
            auto& x = t.tensor(n);
            return x.data ? nb::cast(to_np(x.data)) : nb::none();
        }, "name"_a)
        .def("tensor_grad", [=](Tape& t, const std::string& n) -> nb::object {
            t.materialize_grads();  // lazily reset gradients become real zeros before they are read
            auto& x = t.tensor(n);
            return x.grad ? nb::cast(to_np(x.grad)) : nb::none();
        }, "name"_a)
        .def("set_tensor_data", [=](Tape& t, const std::string& n, nb::object a) { t.tensor(n).set_data(to_A(a)); }, "name"_a, "value"_a)
        .def("set_verbose", &Tape::set_verbose, "verbose"_a)
        .def("zero_graph_grads", &Tape::zero_graph_grads)
        .def("jit_report", [](const Tape& t) { return t.jit_report(); })
        .def("to_dot", &Tape::to_dot, "graph_name"_a = "logds_agree");

    nb::class_<Builder>(m, ("TapeBuilder_" + sfx).c_str())
        .def("__init__", [backend](Builder* self) { new (self) Builder(backend); })
        .def("register_input", [](Builder& b, const std::string& n, const std::vector<std::variant<std::int64_t, std::string>>& dims) -> Builder& {
            return b.register_input(n, to_shape_py(dims));
        }, "name"_a, "shape"_a, nb::rv_policy::reference_internal)
        .def("register_parameter", [=](Builder& b, const std::string& n, nb::object data, bool requires_grad) -> Builder& {
            return b.register_parameter(n, to_A(data), {.requires_grad = requires_grad});
        }, "name"_a, "data"_a, "requires_grad"_a = true, nb::rv_policy::reference_internal)
        .def("add_operation", [](Builder& b, const std::string& type, const std::string& name, const std::vector<std::string>& inputs,
                                 const std::vector<std::string>& parents, nb::kwargs kw) -> Builder& {
            return b.add_operation(type, name, inputs, OpOptions{.parents = parents, .params = to_bag(kw)});
        }, "op_type"_a, "op_name"_a, "inputs"_a, "parents"_a = std::vector<std::string>{}, "kwargs"_a, nb::rv_policy::reference_internal)
        // gradient clipping policy; None = no clipping at that level. Must be set BEFORE build(). With both None the JIT may also
        // merge product / einsum trees (see grad_clip.hpp).
        .def("set_grad_clip", [](Builder& b, std::optional<double> contribution, std::optional<double> node) -> Builder& {
            const double inf = std::numeric_limits<double>::infinity();
            return b.set_grad_clip(GradClip{contribution.value_or(inf), node.value_or(inf)});
        }, "contribution"_a = 2.0, "node"_a = 5.0, nb::rv_policy::reference_internal)
        .def("build", [](Builder& b, bool optimize) { return b.build(optimize); }, "optimize"_a = false);

    // deterministic NumPy-compatible random numbers (np.random.seed(seed); np.random.randn(*shape))
    m.def(("randn_" + sfx).c_str(), [=](const std::vector<std::int64_t>& shape, std::optional<std::uint32_t> seed) { return to_np(cb->randn(shape, seed)); },
          "shape"_a, "seed"_a = nb::none());
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "logds.AGREE C++ engine (tape autodiff on a Lemon DAG, 43 operators, 8 losses, 7 optimisers, JIT fusion)";
    m.def("available_backends", [] { return available_backends(); });
    bind_backend<StdBackend>(m);
    bind_backend<NumCppBackend>(m);
    m.def("set_threads", [](int n) { logds::AGREE::kernels::set_threads(n); }, "n"_a, "threads of the std / NumCpp backends (OpenMP + BLAS), no effect on the torch backend");
    m.def("max_threads", [] { return logds::AGREE::kernels::max_threads(); });
    m.def("gemm_provider", [] { return std::string(logds::AGREE::kernels::gemm_provider()); }, "GEMM implementation behind the std / NumCpp backends");
#ifdef MINI_WITH_TORCH
    // The torch backend exchanges tensors through the same float32 NumPy interface (a copy through host memory).
    bind_backend<TorchBackend>(m);
    m.def("set_torch_threads", [](int n) { at::set_num_threads(n); }, "n"_a, "intra-op threads of the libTorch used by the torch backend (benchmarks)");
    m.def("torch_threads", [] { return at::get_num_threads(); });
#endif
}
