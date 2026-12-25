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

// ---- whole models: a program or a YAML file, trained or tested from Python ------------------------------------------------------------------------------------------------------
// The raw layer of logds.AGREE.pipeline.model (which documents it): a ModelConfig, its input tensors, and one call that runs it. The run releases the GIL; the callback takes it back.
template <class T> using In = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;
nb::object numpy_of(const std::vector<float>& x, const IntShape& sh) {
    auto* v = new std::vector<float>(x); std::vector<std::size_t> dims(sh.begin(), sh.end());
    nb::capsule owner(v, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
    return nb::cast(Out(v->data(), dims.size(), dims.data(), owner));
}
nb::list shape_list(const Shape& s) { nb::list l; for (auto& d : s) std::visit([&](const auto& x) { l.append(nb::cast(x)); }, d); return l; }
nb::list shape_list(const IntShape& s) { nb::list l; for (auto d : s) l.append(nb::cast(d)); return l; }

struct RunOptions { bool train = true, jit = true; std::optional<std::size_t> steps; std::size_t every = 0; std::string save, resume, engine; };

template <class B>
nb::dict run_model(const std::shared_ptr<ModelConfig>& model, const RunOptions& o, const nb::object& on_step) {
    using A = typename B::tensor_type;
    auto c = std::make_shared<ModelConfig>(*model);          // what this call changes (steps, outputs, files) is not left in the model
    c->training.progress = false; c->training.jit = o.jit; c->training.train = o.train; if (o.steps) c->training.steps = *o.steps;
    if (!o.save.empty()) c->save = o.save;
    if (!o.train) { c->save.clear(); drop_unavailable(*c); }
    if (!o.resume.empty()) { c->resume = o.resume; if (o.train && o.steps) c->training.steps += YAML::LoadFile(o.resume)["step"].as<std::size_t>(0); }    // `steps` FURTHER steps
    const std::set<std::string> asked(c->outputs.begin(), c->outputs.end()); const std::string dir = std::exchange(c->outputs_dir, "");
    for (auto& p : c->parameters) if (!asked.count(p.name)) c->outputs.push_back(p.name);                 // the trained parameters come back too
    std::ostringstream log; std::map<std::string, A> returned; bool stopped = false; std::exception_ptr failed;
#ifdef LOGDS_LANG
    const lang::LossCurves<B> curves(c); lang::StepClock clock;
#endif
    std::map<std::string, std::vector<std::pair<std::string, std::string>>> routes;
    std::vector<std::string> names; for (auto& p : c->optimizers) names.push_back(p.id()); if (names.empty()) names.push_back("AdamW");
    const std::size_t last = c->training.steps, every = std::max<std::size_t>(1, o.every);
    auto hook = [&](std::size_t step, GradientTape<A>& tape, const std::vector<double>& norms) {
#ifdef LOGDS_LANG
        clock.step_done(); const std::shared_ptr<void> again(nullptr, [&](void*) { clock.resume(); });
#endif
        if (step + 1 == last || !o.train) routes = tape.decisions();
        if (on_step.is_none() || (step % every && step + 1 != last)) return;
        nb::gil_scoped_acquire gil;
        nb::dict n, v, t; const auto& b = *tape.backend();
        for (std::size_t k = 0; k < norms.size() && k < names.size(); ++k) n[names[k].c_str()] = norms[k];
#ifdef LOGDS_LANG
        for (auto& [name, x] : curves(tape)) v[name.c_str()] = x;
#endif
        for (auto& name : c->tracked) { const auto& x = value_of(tape.tensor(name)); t[name.c_str()] = numpy_of(b.to_vector(x), b.shape(x)); }
        nb::object go = on_step(step, v, n, t); if (nb::isinstance<nb::bool_>(go) && !nb::cast<bool>(go)) stopped = true;      // False ends the run after this step
    };
    auto stop = [&] { if (stopped) return true; nb::gil_scoped_acquire gil; if (PyErr_CheckSignals()) throw nb::python_error(); return false; };        // Ctrl-C
    std::optional<EinsumEngineScope> decide;      // "": $LOGDS_EINSUM, else the route decision (the library's own default, legacy, multiplies a sparse input as a dense one)
    if (EinsumEngine e = EinsumEngine::Auto; !o.engine.empty()) { if (!parse_einsum_engine(o.engine, e)) throw std::invalid_argument("engine is auto or legacy, not '" + o.engine + "'"); decide.emplace(e); }
    else if (!std::getenv("LOGDS_EINSUM")) decide.emplace(e);
    { nb::gil_scoped_release free; try { returned = run_from_config<B>(c, log, hook, stop); } catch (...) { failed = std::current_exception(); } }
    if (failed) std::rethrow_exception(failed);
    B b; nb::dict outputs, parameters;
    for (auto& [name, x] : returned) {
        const auto cells = b.to_vector(x); const auto sh = b.shape(x);
        if (asked.count(name)) { outputs[name.c_str()] = numpy_of(cells, sh); if (!dir.empty()) save_tensor_file(dir + "/" + name + ".npy", sh, cells); }
        if (std::any_of(c->parameters.begin(), c->parameters.end(), [&](const ParamSpec& p) { return p.name == name; })) {
            parameters[name.c_str()] = numpy_of(cells, sh);
            if (o.train) model->tensors[name] = TensorValue{sh, cells, nullptr};      // the next run of this model starts from them
        }
    }
    nb::dict r; r["outputs"] = outputs; r["parameters"] = parameters; r["stopped"] = stopped; r["log"] = log.str();
    nb::dict chosen; for (auto& [n, notes] : routes) { nb::dict d; for (auto& [k, v] : notes) d[k.c_str()] = v; chosen[n.c_str()] = d; }
    r["routes"] = chosen; r["ms_per_step"] = nb::none();
#ifdef LOGDS_LANG
    if (clock.steps()) r["ms_per_step"] = clock.median_ms();
#endif
    return r;
}

void bind_model(nb::module_& m) {
    nb::class_<ModelConfig>(m, "ModelConfig")
        .def("to_yaml", &ModelConfig::to_yaml).def("to_json", &ModelConfig::to_json)
        .def_rw("name", &ModelConfig::name).def_rw("backend", &ModelConfig::backend)
        .def_rw("outputs", &ModelConfig::outputs).def_rw("tracked", &ModelConfig::tracked).def_rw("outputs_dir", &ModelConfig::outputs_dir)
        .def_rw("axes", &ModelConfig::axes)
        .def_prop_ro("inputs", [](const ModelConfig& c) { nb::dict d; for (auto& i : c.inputs) d[i.name.c_str()] = shape_list(i.shape); return d; })
        .def_prop_ro("parameters", [](const ModelConfig& c) { nb::dict d; for (auto& p : c.parameters) d[p.name.c_str()] = shape_list(p.shape); return d; })
        .def_prop_ro("states", [](const ModelConfig& c) { nb::dict d; for (auto& s : c.states) d[s.name.c_str()] = shape_list(s.shape); return d; })
        .def_prop_ro("operations", [](const ModelConfig& c) { nb::list l; for (auto& o : c.operations) l.append(nb::make_tuple(o.name, o.type, o.inputs)); return l; })
        .def_prop_ro("optimizers", [](const ModelConfig& c) { nb::dict d; for (auto& o : c.optimizers) d[o.id().c_str()] = nb::make_tuple(o.type, o.minimize); return d; })
        .def_prop_ro("steps", [](const ModelConfig& c) { return c.training.steps; })
        .def("set_dense", [](ModelConfig& c, const std::string& n, In<float> a) {
            TensorValue v; for (std::size_t i = 0; i < a.ndim(); ++i) v.shape.push_back(static_cast<std::int64_t>(a.shape(i)));
            v.dense.assign(a.data(), a.data() + a.size()); c.tensors[n] = std::move(v);
        }, "name"_a, "cells"_a)
        .def("set_sparse", [](ModelConfig& c, const std::string& n, In<std::int64_t> coords, In<float> vals, const std::vector<std::int64_t>& shape) {      // coords: nonzeros x rank
            if (coords.ndim() != 2 || coords.shape(1) != shape.size() || coords.shape(0) != vals.size()) throw std::invalid_argument("sparse tensor '" + n + "': one row of coordinates per value, one column per axis");
            TensorValue v; v.shape = shape; v.sparse = std::make_shared<coo::Coo>(coo::Coo::from_triplets(coo::Dims(shape.begin(), shape.end()), coords.data(), vals.data(), vals.size()));
            c.tensors[n] = std::move(v);
        }, "name"_a, "coords"_a, "values"_a, "shape"_a)
        .def("set_file", [](ModelConfig& c, const std::string& n, const std::string& path) { c.tensors.erase(n); c.files[n] = path; }, "name"_a, "path"_a)
        .def("unset", [](ModelConfig& c, const std::string& n) { return c.tensors.erase(n) > 0; }, "name"_a)
        .def("given", [](const ModelConfig& c) { std::set<std::string> s; for (auto& [n, _] : c.tensors) s.insert(n); for (auto& [n, _] : c.files) s.insert(n); for (auto& [n, _] : c.data) s.insert(n); return std::vector<std::string>(s.begin(), s.end()); })
        .def("graph", [](const std::shared_ptr<ModelConfig>& c) {      // the graph the JIT compiled: (dot, report)
            std::string dot; std::vector<std::string> report;
            if (!dispatch_backend(c->backend, [&]<class B>() { using A = typename B::tensor_type; auto b = std::make_shared<B>(); auto t = std::make_shared<TapeBuilder<A>>(b); auto tape = GraphLoader<A>(c, b, t).load(true); dot = tape->to_dot(c->name.empty() ? "model" : c->name); for (const auto& l : tape->jit_report()) report.push_back(l); }))
                throw std::invalid_argument("backend '" + c->backend + "' is not compiled in");
            return std::make_pair(dot, report);
        })
        .def("run", [](const std::shared_ptr<ModelConfig>& c, bool train, std::optional<std::size_t> steps, nb::object on_step, std::size_t every, const std::string& save, const std::string& resume, bool jit, const std::string& engine) {
            nb::dict r; const RunOptions o{train, jit, steps, every, save, resume, engine};
            if (!dispatch_backend(c->backend, [&]<class B>() { r = run_model<B>(c, o, on_step); })) throw std::invalid_argument("backend '" + c->backend + "' is not compiled in (" + available_backends() + ")");
            return r;
        }, "train"_a = true, "steps"_a = nb::none(), "on_step"_a = nb::none(), "every"_a = 1, "save"_a = "", "resume"_a = "", "jit"_a = true, "engine"_a = "");
    m.def("from_yaml", &ModelConfig::from_yaml, "text"_a);
    m.def("from_yaml_file", &ModelConfig::from_file, "path"_a);
#ifdef LOGDS_LANG
    auto diagnostics = [](const std::vector<lang::Diagnostic>& ds) { nb::list l; for (auto& d : ds) l.append(nb::make_tuple(d.line, d.column, d.message, d.node)); return l; };
    m.def("compile_program", [=](const std::string& text, const std::map<std::string, std::int64_t>& dims) {       // -> (model or None, diagnostics, lines)
        auto p = lang::compile(text, dims); std::vector<lang::Diagnostic> d = p.diagnostics;
        if (p.ok()) d = lang::check(*p.config, p.lines);
        return nb::make_tuple(d.empty() && p.config ? nb::cast(p.config) : nb::none(), diagnostics(d), p.lines);
    }, "text"_a, "dims"_a = std::map<std::string, std::int64_t>{});
    m.def("check_model", [=](const ModelConfig& c) { return diagnostics(lang::check(c)); }, "model"_a);
    m.def("to_program", [](const ModelConfig& c) {                                                                   // -> (source, warnings, renamed)
        ModelConfig x = c; auto names = lang::camel_names(x); lang::fold_names(x); lang::sort_operations(x); auto e = lang::to_program(x); return nb::make_tuple(e.source, e.warnings, names);
    }, "model"_a);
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
