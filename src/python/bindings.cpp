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

#include <cstdlib>
#include <optional>
#include <set>
#include <sstream>

#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/pipeline/model.hpp"
#ifdef LOGDS_LANG
#include "logds/AGREE/language/checks.hpp"
#endif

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
            return x.has_value() ? nb::cast(to_np(value_of(x))) : nb::none();
        }, "name"_a)
        .def("tensor_grad", [=](Tape& t, const std::string& n) -> nb::object {
            t.materialize_grads();  // lazily reset gradients become real zeros before they are read
            auto& x = t.tensor(n);
            return x.has_grad() ? nb::cast(to_np(x.grad)) : nb::none();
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

// ---- whole models: pipeline/model.hpp as it is (load, hyperparameters, fit, weights, call), over the std tensor, dense or sparse -------------------------------------------------------------
// logds.AGREE.pipeline.model is the thin Python face of these classes; nothing of their behaviour is written a second time there.
namespace pl = logds::AGREE::pipeline;
template <class T> using In = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;
nb::object numpy_of(const std::vector<float>& x, const IntShape& sh) {
    auto* v = new std::vector<float>(x); std::vector<std::size_t> dims(sh.begin(), sh.end());
    nb::capsule owner(v, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
    return nb::cast(Out(v->data(), dims.size(), dims.data(), owner));
}
nb::list shape_list(const Shape& s) { nb::list l; for (auto& d : s) std::visit([&](const auto& x) { l.append(nb::cast(x)); }, d); return l; }
nb::list shape_list(const IntShape& s) { nb::list l; for (auto d : s) l.append(nb::cast(d)); return l; }
nb::object from_param(const ParamValue& v) { return std::visit([](const auto& x) { return nb::cast(x); }, v.variant()); }

pl::Hyperparameters to_hyper(const nb::dict& d) {
    pl::Hyperparameters h;
    for (auto [g, values] : d) for (auto [k, v] : nb::cast<nb::dict>(values)) h[nb::cast<std::string>(g)][nb::cast<std::string>(k)] = to_param(v);
    return h;
}

void bind_model(nb::module_& m) {
    nb::class_<pl::StdTensor>(m, "Tensor")
        .def_prop_ro("shape", [](const pl::StdTensor& t) { nb::list l = shape_list(pl::shape_of(t)); return nb::tuple(l); })
        .def_prop_ro("is_sparse", [](const pl::StdTensor& t) { return pl::is_sparse(t); })
        .def("numpy", [](const pl::StdTensor& t) { return numpy_of(pl::cells_of(t), pl::shape_of(t)); }, "the dense cells (a copy)")
        .def("coo", [](const pl::StdTensor& t) -> nb::object {      // (coords: nonzeros x rank, values) of a sparse tensor
            if (!pl::is_sparse(t)) return nb::none();
            const coo::Coo& c = *t.cache->pinned; const std::size_t n = c.nnz(), r = c.dims.size(); const auto dense = pl::cells_of(t);
            auto* co = new std::vector<std::int64_t>(); auto* va = new std::vector<float>(); co->reserve(n * r); va->reserve(n);
            std::vector<std::int64_t> at(r);
            for (std::size_t k = 0; k < dense.size(); ++k) if (dense[k] != 0.f) {
                std::size_t q = k; for (std::size_t a = r; a-- > 0;) { at[a] = static_cast<std::int64_t>(q % static_cast<std::size_t>(c.dims[a])); q /= static_cast<std::size_t>(c.dims[a]); }
                co->insert(co->end(), at.begin(), at.end()); va->push_back(dense[k]);
            }
            const std::size_t dims[2] = {va->size(), r}, one[1] = {va->size()};
            nb::capsule oc(co, [](void* p) noexcept { delete static_cast<std::vector<std::int64_t>*>(p); }), ov(va, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
            return nb::make_tuple(nb::ndarray<nb::numpy, std::int64_t>(co->data(), 2, dims, oc), Out(va->data(), 1, one, ov));
        });
    m.def("dense_tensor", [](In<float> a) { IntShape sh; for (std::size_t i = 0; i < a.ndim(); ++i) sh.push_back(static_cast<std::int64_t>(a.shape(i))); return pl::dense(sh, std::vector<float>(a.data(), a.data() + a.size())); }, "cells"_a);
    m.def("sparse_tensor", [](In<std::int64_t> coords, In<float> values, const std::vector<std::int64_t>& shape) {
        if (coords.ndim() != 2 || coords.shape(1) != shape.size() || coords.shape(0) != values.size()) throw std::invalid_argument("a sparse tensor needs one row of coordinates per value, one column per axis");
        return pl::sparse(shape, std::vector<std::int64_t>(coords.data(), coords.data() + coords.size()), std::vector<float>(values.data(), values.data() + values.size()));
    }, "coords"_a, "values"_a, "shape"_a);
    m.def("load_tensor", &pl::load_tensor, "path"_a, "rank"_a = 2);

    nb::class_<pl::Results>(m, "Results")
        .def("__getitem__", [](const pl::Results& r, const std::string& n) { try { return r[n]; } catch (const std::out_of_range& e) { throw nb::key_error(e.what()); } })
        .def("keys", [](const pl::Results& r) { std::vector<std::string> k; for (auto& [n, _] : r.outputs()) k.push_back(n); return k; })
        .def("__contains__", [](const pl::Results& r, const std::string& n) { return r.outputs().count(n) > 0; });

    nb::class_<pl::Fitted>(m, "Fitted")
        .def_prop_ro("weights", [](const pl::Fitted& f) { return f.weights.all(); })
        .def_prop_ro("step", [](const pl::Fitted& f) { return f.summary.step; })
        .def_prop_ro("stopped", [](const pl::Fitted& f) { return f.summary.stopped; })
        .def_prop_ro("ms_per_step", [](const pl::Fitted& f) { return f.summary.ms_per_step; })
        .def_prop_ro("routes", [](const pl::Fitted& f) { return f.summary.routes; })
        .def_prop_ro("log", [](const pl::Fitted& f) { return f.summary.log; })
        .def_prop_ro("outputs", &pl::Fitted::outputs)
        .def("call", [](const pl::Fitted& f, const pl::Tensors& in, const pl::Sizes_& sizes) { nb::gil_scoped_release free; return f(in, sizes); }, "inputs"_a, "sizes"_a)
        .def("save_weights", &pl::Fitted::save_weights, "path"_a);

    nb::class_<pl::Model>(m, "Model")
        .def("__init__", [](pl::Model* self, const std::shared_ptr<ModelConfig>& c, const std::string& folder) { new (self) pl::Model(std::make_shared<ModelConfig>(*c), pl::LoadOptions{.checkpoint_folder = folder}); }, "config"_a, "checkpoint_folder"_a = "")
        .def_prop_rw("hyperparameters", [](const pl::Model& s) { nb::dict d; for (auto& [g, values] : s.hyperparameters) { nb::dict x; for (auto& [k, v] : values) x[k.c_str()] = from_param(v); d[g.c_str()] = x; } return d; },
                     [](pl::Model& s, const nb::dict& d) { s.hyperparameters = to_hyper(d); })
        .def("set", [](pl::Model& s, const std::string& n, nb::handle v) { s.set(n, to_param(v)); }, "name"_a, "value"_a)
        .def("set_size", &pl::Model::set_size, "name"_a, "value"_a)
        .def("size_names", &pl::Model::size_names)
        .def_prop_ro("name", [](const pl::Model& s) { return s.config().name; })
        .def_prop_ro("inputs", [](const pl::Model& s) { nb::dict d; for (auto& i : s.config().inputs) d[i.name.c_str()] = shape_list(i.shape); return d; })
        .def_prop_ro("parameters", [](const pl::Model& s) { nb::dict d; for (auto& p : s.config().parameters) d[p.name.c_str()] = shape_list(p.declared.empty() ? to_shape(p.shape) : p.declared); return d; })
        .def_prop_ro("states", [](const pl::Model& s) { nb::dict d; for (auto& p : s.config().states) d[p.name.c_str()] = shape_list(p.declared.empty() ? to_shape(p.shape) : p.declared); return d; })
        .def_prop_ro("operations", [](const pl::Model& s) { nb::list l; for (auto& o : s.config().operations) l.append(nb::make_tuple(o.name, o.type, o.inputs)); return l; })
        .def_prop_ro("outputs", [](const pl::Model& s) { return s.config().outputs; })
        .def_prop_ro("checkpoint_folder", &pl::Model::checkpoint_folder)
        .def("to_yaml", [](const pl::Model& s) { return s.config().to_yaml(); })
        .def("fit", [](const pl::Model& s, const pl::Tensors& data, const pl::Sizes_& sizes, const nb::object& on_step) {
            pl::Observer observer;
            if (!on_step.is_none()) observer = [&](const pl::StepInfo& i) {
                nb::gil_scoped_acquire gil; nb::dict v, n;
                for (auto& [k, x] : i.losses) v[k.c_str()] = x; for (auto& [k, x] : i.norms) n[k.c_str()] = x;
                nb::object go = on_step(i.step, v, n, i.tracked); return !(nb::isinstance<nb::bool_>(go) && !nb::cast<bool>(go));
            };
            bool interrupted = false;      // Ctrl-C: the training ends in order (the checkpoint is written), then KeyboardInterrupt is raised
            auto stop = [&] { nb::gil_scoped_acquire gil; if (PyErr_CheckSignals()) { PyErr_Clear(); interrupted = true; } return interrupted; };
            std::optional<pl::Fitted> f;
            { nb::gil_scoped_release free; f = s.fit(data, sizes, observer, stop); }
            if (interrupted) { PyErr_SetNone(PyExc_KeyboardInterrupt); throw nb::python_error(); }
            return std::move(*f);
        }, "data"_a, "sizes"_a, "on_step"_a = nb::none())
        .def("load_weights", &pl::Model::load_weights, "path"_a);

    nb::class_<pl::Ide>(m, "Ide")
        .def_ro("url", &pl::Ide::url)
        .def("wait", [](pl::Ide& i) { nb::gil_scoped_release free; i.wait(); })
        .def("stop", &pl::Ide::stop);
    m.def("ide_on_browser", [](pl::Model& model, const std::string& ip, int port, const std::string& python, const std::string& server, const std::string& service, bool open) {
        return pl::ide_on_browser(model, ip, port, pl::IdeOptions{python, server, service, open});
    }, "model"_a, "ip"_a, "port"_a, "python"_a, "server"_a, "service"_a, "open"_a);

    m.def("from_yaml", [](const std::string& text) { return ModelConfig::from_yaml(text, Sizes::WithTheData); }, "text"_a);
    m.def("from_yaml_file", [](const std::string& path) { return ModelConfig::from_file(path, Sizes::WithTheData); }, "path"_a);
    nb::class_<ModelConfig>(m, "ModelConfig").def("to_yaml", &ModelConfig::to_yaml);
#ifdef LOGDS_LANG
    auto diagnostics = [](const std::vector<lang::Diagnostic>& ds) { nb::list l; for (auto& d : ds) l.append(nb::make_tuple(d.line, d.column, d.message, d.node)); return l; };
    m.def("compile_program", [=](const std::string& text) {       // -> (configuration or None, diagnostics)
        auto p = lang::compile(text, {}, Sizes::WithTheData); std::vector<lang::Diagnostic> d = p.diagnostics;
        if (p.ok()) d = lang::check(*p.config, p.lines);
        return nb::make_tuple(d.empty() && p.config ? nb::cast(p.config) : nb::none(), diagnostics(d));
    }, "text"_a);
    m.def("check_model", [=](const ModelConfig& c) { return diagnostics(lang::check(c)); }, "model"_a);
    m.def("to_program", [](const std::string& yaml) {                                                                // -> (source, warnings, renamed)
        ModelConfig x = *ModelConfig::from_yaml(yaml, Sizes::WithTheData); auto names = lang::camel_names(x); lang::fold_names(x); lang::sort_operations(x); auto e = lang::to_program(x); return nb::make_tuple(e.source, e.warnings, names);
    }, "yaml"_a);
    m.attr("has_language") = true;
#else
    m.attr("has_language") = false;      // built without submodules/antlr4: YAML models only
#endif
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "logds.AGREE C++ engine (tape autodiff on a Lemon DAG, 43 operators, 8 losses, 7 optimisers, JIT fusion)";
    m.def("available_backends", [] { return available_backends(); });
    bind_model(m);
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
