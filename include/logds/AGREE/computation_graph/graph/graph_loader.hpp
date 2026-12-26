// graph_loader.hpp - populates a TapeBuilder from a ModelConfig by calling the very same methods a hand-written main uses.
#pragma once
#include "logds/AGREE/design_patterns/ioc.hpp"
#include "logds/AGREE/data/model_config.hpp"
#include "logds/AGREE/grad_engine/grad_engine.hpp"

namespace logds::AGREE {

template <class A>
class GraphLoader {
public:
    using Builder = TapeBuilder<A>;
    using Dependencies = ioc::Deps<ModelConfig, Backend<A>, TapeBuilder<A>>;
    GraphLoader(std::shared_ptr<ModelConfig> cfg, std::shared_ptr<Backend<A>> backend, std::shared_ptr<TapeBuilder<A>> builder)
        : cfg_(std::move(cfg)), b_(std::move(backend)), builder_(std::move(builder)) {}

    std::unique_ptr<GradientTape<A>> load(bool optimize = false) {
        bind_sizes();
        if (cfg_->grad_clip) builder_->set_grad_clip(*cfg_->grad_clip);   // before the operators: each one captures the policy when it is added
        for (auto& in : cfg_->inputs) {
            switch (in.kind) {
                case InputKind::Static: builder_->register_input(in.name, in.shape); break;
                case InputKind::Sequence: builder_->declare_sequence(in.name, in.shape, in.requires_grad); break;
            }
        }
        auto init_of = [&](const InitSpec& i, const IntShape& shape, const std::string& name) {
            if (i.type != "randn" && i.type != "zeros") throw std::invalid_argument(std::format("Inizializzazione '{}' sconosciuta per '{}'", i.type, name));
            return i.type == "randn" ? b_->muls(b_->randn(shape, i.seed), i.scale) : b_->zeros(shape);
        };
        auto first_value = [&](const InitSpec& i, const IntShape& shape, const std::string& name) {      // the values of the data section, else the initialisation
            if (const TensorValue* t = external(name, Shape(shape.begin(), shape.end()))) return b_->from_vector(t->values(), shape);
            const auto d = cfg_->data.find(name); if (d == cfg_->data.end()) return init_of(i, shape, name);
            std::vector<float> flat; for (auto& row : d->second) for (double v : row) flat.push_back(static_cast<float>(v));
            std::int64_t n = 1; for (auto k : shape) n *= k;
            if (static_cast<std::int64_t>(flat.size()) != n) throw std::invalid_argument(std::format("Dato '{}': {} valori per {} celle", name, flat.size(), n));
            return b_->from_vector(flat, shape);
        };
        // a tensor given as a sparse one is registered as one (the builder gets its own copy: the optimisers write into it)
        auto own_coo = [&](const std::string& name, const IntShape& shape) -> std::shared_ptr<coo::Coo> {
            if constexpr (std::is_same_v<A, NdVec>)
                if (const TensorValue* t = external(name, Shape(shape.begin(), shape.end()))) if (t->sparse) return std::make_shared<coo::Coo>(*t->sparse);
            return nullptr;
        };
        for (auto& st : cfg_->states) {
            if (auto c = own_coo(st.name, st.shape)) builder_->declare_sparse_state(st.name, std::move(c), st.requires_grad);
            else builder_->declare_state(st.name, first_value(st.init, st.shape, st.name), st.requires_grad);
        }
        for (auto& p : cfg_->parameters) {
            if (auto c = own_coo(p.name, p.shape)) { builder_->register_sparse_parameter(p.name, std::move(c), {.requires_grad = p.requires_grad}); continue; }
            A data = first_value(p.init, p.shape, p.name);
            builder_->register_parameter(p.name, std::move(data), {.requires_grad = p.requires_grad});
        }
        for (auto& o : cfg_->operations) builder_->add_operation(o.type, o.name, o.inputs, {.parents = o.parents, .params = o.params});
        for (auto& f : cfg_->feedbacks) builder_->feedback(f.state, f.producer, typename Builder::FeedbackOptions{f.delay, f.steps, f.tol, f.max_iter});
        if (cfg_->loop) builder_->set_loop({.mode = cfg_->loop->mode, .steps = cfg_->loop->steps, .tol = cfg_->loop->tol, .max_iter = cfg_->loop->max_iter, .throw_if_not_converged = cfg_->loop->throw_if_not_converged, .warm_start = cfg_->loop->warm_start});
        for (auto& r : cfg_->record) builder_->record_sequence(r);
        // what is named outside the graph stays observable when the JIT fuses it
        for (auto& l : cfg_->losses) builder_->keep(l.node);
        for (auto& o : cfg_->optimizers) for (auto& n : o.minimize) builder_->keep(n);
        for (auto* v : {&cfg_->outputs, &cfg_->tracked}) for (auto& n : *v) builder_->keep(n);
        if (!cfg_->training.watch.empty()) builder_->keep(cfg_->training.watch);
        return builder_->build(optimize);
    }
    // The named sizes of parameters and states that were left open (Sizes::WithTheData): taken from `axes` and from every tensor that has cells - inputs, and parameters that were given (weights) -
    // with the rule of the compliance check (bind_symbol). They are recorded in `axes`, so that the bound model serialises as a complete one.
    void bind_sizes() {
        auto open = [](const IntShape& s) { return std::find(s.begin(), s.end(), 0) != s.end(); };
        if (std::none_of(cfg_->parameters.begin(), cfg_->parameters.end(), [&](const ParamSpec& p) { return open(p.shape); }) && std::none_of(cfg_->states.begin(), cfg_->states.end(), [&](const StateSpec& s) { return open(s.shape); })) return;
        auto env = cfg_->axes;
        auto take = [&](const Shape& names, IntShape got, bool sequence) {
            if (sequence && !got.empty()) got.erase(got.begin());
            if (got.size() != names.size()) return;                      // a wrong rank is reported where the tensor is bound
            for (std::size_t i = 0; i < got.size(); ++i) if (auto* s = std::get_if<std::string>(&names[i])) bind_symbol(env, *s, got[i]);
        };
        auto look = [&](const std::string& name, const Shape& names, bool sequence) {
            Shape any = names; if (sequence) any.insert(any.begin(), Dim{std::string("T")});
            if (const TensorValue* t = external(name, Shape(any.size(), Dim{std::string("?")}))) take(names, t->shape, sequence);
            else if (const auto d = cfg_->data.find(name); d != cfg_->data.end() && names.size() == 2) take(names, {static_cast<std::int64_t>(d->second.size()), static_cast<std::int64_t>(d->second.empty() ? 0 : d->second[0].size())}, false);
        };
        for (auto& i : cfg_->inputs) look(i.name, i.declared.empty() ? i.shape : i.declared, i.kind == InputKind::Sequence);
        for (auto& p : cfg_->parameters) if (!p.declared.empty()) look(p.name, p.declared, false);
        for (auto& s : cfg_->states) if (!s.declared.empty()) look(s.name, s.declared, false);
        auto fill = [&](IntShape& shape, const Shape& declared, const std::string& who) {
            for (std::size_t i = 0; i < shape.size(); ++i) if (shape[i] == 0) {
                const auto& n = std::get<std::string>(declared.at(i)); const auto a = env.find(n);
                if (a == env.end()) throw std::invalid_argument("the size of the axis '" + n + "' of '" + who + "' is not known (give it in `axes`, or load a tensor that has it)");
                shape[i] = a->second;
            }
        };
        for (auto& p : cfg_->parameters) fill(p.shape, p.declared, p.name);
        for (auto& s : cfg_->states) fill(s.shape, s.declared, s.name);
        cfg_->axes = env;
    }
    // the value a tensor was given by the caller or by a file (nullptr: neither); a file is read once
    const TensorValue* external(const std::string& name, const Shape& declared) const {
        auto t = cfg_->tensors.find(name);
        if (t == cfg_->tensors.end()) { auto f = cfg_->files.find(name); if (f == cfg_->files.end()) return nullptr; t = cfg_->tensors.emplace(name, load_tensor_file(f->second, declared)).first; }
        const auto& got = t->second.shape; bool ok = got.size() == declared.size(); for (std::size_t i = 0; ok && i < got.size(); ++i) if (auto* n = std::get_if<std::int64_t>(&declared[i])) ok = *n == got[i];
        if (!ok) throw std::invalid_argument(std::format("Tensore '{}': forma {} incompatibile con quella dichiarata {}", name, repr(got), repr(declared)));
        return &t->second;
    }
    Shape declared_shape(const std::string& name) const {      // an input with its time axis; a loss target that is no input has any matrix shape
        for (auto& in : cfg_->inputs) if (in.name == name) { Shape s = in.shape; if (in.kind == InputKind::Sequence) s.insert(s.begin(), Dim{std::string("T")}); return s; }
        if (auto t = cfg_->tensors.find(name); t != cfg_->tensors.end()) return Shape(t->second.shape.begin(), t->second.shape.end());
        return Shape{std::string("rows"), std::string("columns")};
    }
    // the sparse form of an input, sequence or target that came as one, for backends that read it as it is (else nullptr)
    std::shared_ptr<coo::Coo> sparse(const std::string& name) const {
        if constexpr (std::is_same_v<A, NdVec>)
            if (const TensorValue* t = external(name, declared_shape(name))) return t->sparse;
        return nullptr;
    }
    bool has_value(const std::string& name) const { return cfg_->tensors.count(name) || cfg_->files.count(name) || cfg_->data.count(name); }
    A matrix(const std::string& name) const {
        if (const TensorValue* t = external(name, declared_shape(name))) return b_->from_vector(t->values(), t->shape);
        auto it = cfg_->data.find(name);
        if (it == cfg_->data.end()) throw std::invalid_argument(std::format("Dato '{}' non presente nella sezione data del YAML", name));
        std::vector<float> flat;
        for (auto& row : it->second)
            for (double v : row) flat.push_back(static_cast<float>(v));
        const auto n = static_cast<std::int64_t>(flat.size());
        IntShape shape{static_cast<std::int64_t>(it->second.size()), static_cast<std::int64_t>(it->second.empty() ? 0 : it->second[0].size())};
        for (auto& in : cfg_->inputs) if (in.name == name) {   // the data section holds matrices: an input declared with another rank reads the same values in its own shape
            const std::size_t rank = in.shape.size() + (in.kind == InputKind::Sequence ? 1 : 0);
            if (rank == 0 && n == 1) shape = {};
            else if (rank == 1) shape = {n};
            else if (rank > 2) {
                std::int64_t per = 1; IntShape tail;
                for (std::size_t k = in.kind == InputKind::Sequence ? 0 : 1; k < in.shape.size(); ++k) {
                    auto* d = std::get_if<std::int64_t>(&in.shape[k]);
                    if (!d) throw std::invalid_argument(std::format("Dato '{}': con {} assi solo il primo puo' essere simbolico", name, rank));
                    tail.push_back(*d); per *= *d;
                }
                if (per == 0 || n % per) throw std::invalid_argument(std::format("Dato '{}': {} valori non riempiono la forma dichiarata", name, n));
                shape = {n / per}; shape.insert(shape.end(), tail.begin(), tail.end());
            }
        }
        return b_->from_vector(flat, shape);
    }

private:
    std::shared_ptr<ModelConfig> cfg_;
    std::shared_ptr<Backend<A>> b_;
    std::shared_ptr<TapeBuilder<A>> builder_;
};

}  // namespace logds::AGREE
