// checkpoint.hpp - save / resume a trained model (YAML on disk).
//
// A checkpoint stores everything needed to continue the computation exactly where it stopped:
//   * every input / parameter tensor with its (parametric) shape, requires_grad flag and values
//   * every operation: type, name, input tensor names, parent links and ALL operator parameters
//   * the optimiser: name, hyper-parameters, step counter and all state slots (m, v, momentum, ...)
//   * the global training step
// Floats are written with max_digits10 precision, so a resumed run is bit-identical.
#pragma once
#include <fstream>
#include <iostream>

#include "logds/AGREE/grad_engine/grad_engine.hpp"
#include "logds/AGREE/utilities/yaml_util.hpp"

namespace logds::AGREE {

inline YAML::Node coords_to_yaml(const coo::Coo& c) {
    YAML::Node n(YAML::NodeType::Sequence);
    for (std::size_t j = 0; j < c.nnz(); ++j) for (auto x : c.coords_of(j)) n.push_back(x);
    n.SetStyle(YAML::EmitterStyle::Flow);
    return n;
}
// a tensor entry written with format: coo
inline std::shared_ptr<coo::Coo> coo_from_yaml(const YAML::Node& t) {
    const IntShape shape = yaml::int_shape_from_yaml(t["shape"]);
    const auto coords = t["coords"].as<std::vector<std::int64_t>>(); const auto values = t["data"].as<std::vector<float>>();
    if (coords.size() != values.size() * shape.size()) throw std::runtime_error("Tensore sparso del checkpoint: coordinate e valori non combaciano.");
    return std::make_shared<coo::Coo>(coo::Coo::from_triplets(coo::Dims(shape.begin(), shape.end()), coords.data(), values.data(), values.size()));
}

template <class A>
void save_checkpoint(const std::string& path, const GradientTape<A>& tape, const std::vector<std::pair<std::string, const Optimizer<A>*>>& optimizers, std::size_t step,   // (its name in the configuration, the optimizer)
                     const std::map<std::string, double>& metrics = {}) {
    using namespace yaml;
    auto& st = *tape.state();
    auto& b = *tape.backend();
    YAML::Node root;
    root["format"] = "mini-checkpoint/2";
    root["backend"] = std::string(b.name());
    root["step"] = step;
    if (!metrics.empty()) root["metrics"] = map_to_yaml(metrics);

    YAML::Node tensors(YAML::NodeType::Sequence);
    for (auto& [name, t] : st.tensors) {
        if (t->kind == TensorKind::Intermediate) continue;
        YAML::Node n;
        n["name"] = name;
        n["kind"] = t->kind == TensorKind::Input ? "input" : "parameter";
        n["requires_grad"] = t->requires_grad;
        n["shape"] = shape_to_yaml(t->shape_prototype);
        if (t->kind == TensorKind::Parameter) {
            if (t->stored_sparse()) {   // the stored cells only: their coordinates (one row per cell) and values
                const coo::Coo& c = *t->cache->pinned;
                n["format"] = "coo";
                n["coords"] = coords_to_yaml(c);
                n["data"] = floats_to_yaml(std::vector<float>(c.val.begin(), c.val.end()));
            } else n["data"] = floats_to_yaml(b.to_vector(value_of(*t, name)));
        }
        tensors.push_back(n);
    }
    root["tensors"] = tensors;

    YAML::Node ops(YAML::NodeType::Sequence);
    // Optimised (JIT) tapes are serialised un-fused: every fused node is expanded back into the original operators
    // (names in st.expansion_names), so the file can be loaded by a plain builder. Parents of expanded nodes are omitted
    // (they are inferred from the inputs, D24).
    for (auto node : st.nodes()) {
        auto& op = st.op_of[node];
        auto emit = [&](const std::string& name, const OpNode<A>& o, const std::unordered_map<const Tensor<A>*, std::string>& local, bool with_parents) {
            YAML::Node n;
            n["name"] = name;
            n["type"] = std::string(o.type_name());
            YAML::Node ins(YAML::NodeType::Sequence);
            for (auto& t : o.inputs()) {
                if (auto l = local.find(t.get()); l != local.end()) { ins.push_back(l->second); continue; }
                auto it = st.producer_of.find(t.get());
                ins.push_back(it != st.producer_of.end() ? st.name_of[it->second] : t->name);
            }
            ins.SetStyle(YAML::EmitterStyle::Flow);
            n["inputs"] = ins;
            YAML::Node parents(YAML::NodeType::Sequence);
            if (with_parents) for (auto arc : st.in_arcs(node)) parents.push_back(st.name_of[st.graph.source(arc)]);
            parents.SetStyle(YAML::EmitterStyle::Flow);
            n["parents"] = parents;
            n["output_shape"] = shape_to_yaml(o.output_shape());  // informative: re-derived at load time
            n["params"] = bag_to_yaml(o.effective_params());
            ops.push_back(n);
        };
        auto parts = op->expanded();
        if (parts.size() == 1 && parts[0] == op.get()) { emit(st.name_of[node], *op, {}, true); continue; }
        const auto& names = st.expansion_names.at(st.name_of[node]);
        std::unordered_map<const Tensor<A>*, std::string> local;
        for (std::size_t k = 0; k < parts.size(); ++k) local.emplace(parts[k]->output().get(), names[k]);
        for (std::size_t k = 0; k < parts.size(); ++k) emit(names[k], *parts[k], local, false);
    }
    root["operations"] = ops;

    auto optimizer_node = [&](const Optimizer<A>* optimizer) {
        YAML::Node o;
        o["name"] = std::string(optimizer->type_name());
        o["params"] = map_to_yaml(params_to_map(optimizer->effective_params()));
        o["scalars"] = map_to_yaml(optimizer->state_scalars());
        YAML::Node slots(YAML::NodeType::Map);
        for (auto& [key, value] : optimizer->state_tensors()) {
            YAML::Node s;
            s["shape"] = shape_to_yaml(to_shape(b.shape(value)));
            s["data"] = floats_to_yaml(b.to_vector(value));
            slots[key] = s;
        }
        o["tensors"] = slots;
        return o;
    };
    if (optimizers.size() == 1) root["optimizer"] = optimizer_node(optimizers[0].second);
    else for (auto& [id, opt] : optimizers) {   // several: each one has its own name and lists the parameters it updates
        YAML::Node o = optimizer_node(opt), names(YAML::NodeType::Sequence);
        for (auto& p : opt->parameters()) names.push_back(p->name);
        names.SetStyle(YAML::EmitterStyle::Flow);
        o["id"] = id; o["parameters"] = names; root["optimizers"].push_back(o);
    }
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Impossibile scrivere il checkpoint: " + path);
    f << root << "\n";
}

template <class A>
void save_checkpoint(const std::string& path, const GradientTape<A>& tape, const Optimizer<A>* optimizer, std::size_t step, const std::map<std::string, double>& metrics = {}) {
    save_checkpoint<A>(path, tape, optimizer ? std::vector<std::pair<std::string, const Optimizer<A>*>>{{std::string(optimizer->type_name()), optimizer}} : std::vector<std::pair<std::string, const Optimizer<A>*>>{}, step, metrics);
}

template <class A>
struct LoadedModel {
    std::unique_ptr<GradientTape<A>> tape;
    std::unique_ptr<Optimizer<A>> optimizer;  // null if the checkpoint had no optimiser (or several: `optimizers`)
    std::map<std::string, std::unique_ptr<Optimizer<A>>> optimizers;   // a checkpoint of several optimisers, by name
    std::size_t step = 0;
    std::map<std::string, double> metrics;
};

// The builder (and therefore the registries / backend) is injected by the caller.
template <class A>
LoadedModel<A> load_checkpoint(const std::string& path, TapeBuilder<A>& builder, const Backend<A>& b) {
    using namespace yaml;
    YAML::Node root = YAML::LoadFile(path);
    if (root["format"].as<std::string>("") != "mini-checkpoint/2") throw std::runtime_error("Formato di checkpoint non riconosciuto: " + path);

    for (auto&& t : root["tensors"]) {
        const std::string name = t["name"].as<std::string>();
        if (t["kind"].as<std::string>() == "input") {
            builder.register_input(name, shape_from_yaml(t["shape"]));
        } else if (t["format"]) {
            builder.register_sparse_parameter(name, coo_from_yaml(t), {.requires_grad = t["requires_grad"].as<bool>()});
        } else {
            auto flat = t["data"].as<std::vector<float>>();
            builder.register_parameter(name, b.from_vector(flat, int_shape_from_yaml(t["shape"])), {.requires_grad = t["requires_grad"].as<bool>()});
        }
    }
    for (auto&& o : root["operations"]) {
        OpOptions opt;
        for (auto&& p : o["parents"]) opt.parents.push_back(p.as<std::string>());
        opt.params = bag_from_yaml(o["params"]);
        std::vector<std::string> inputs;
        for (auto&& i : o["inputs"]) inputs.push_back(i.as<std::string>());
        builder.add_operation(o["type"].as<std::string>(), o["name"].as<std::string>(), inputs, opt);
    }
    LoadedModel<A> m;
    m.tape = builder.build();
    m.step = root["step"].as<std::size_t>(0);
    if (auto me = root["metrics"]) for (auto&& kv : me) m.metrics.emplace(kv.first.as<std::string>(), kv.second.as<double>());
    auto load_optimizer = [&](const YAML::Node& o) {
        OptimizerParams hp;
        optimizer_params_from_yaml(o["params"], hp);
        std::unique_ptr<Optimizer<A>> opt;
        if (o["parameters"]) {
            std::vector<std::shared_ptr<Tensor<A>>> ps;
            for (auto&& n : o["parameters"]) ps.push_back(m.tape->state()->tensors.at(n.as<std::string>()));
            opt = m.tape->create_optimizer(o["name"].as<std::string>(), hp, ps);
        } else opt = m.tape->create_optimizer(o["name"].as<std::string>(), hp);
        std::map<std::string, A> slots;
        for (auto&& kv : o["tensors"]) {
            auto flat = kv.second["data"].as<std::vector<float>>();
            slots.emplace(kv.first.as<std::string>(), b.from_vector(flat, int_shape_from_yaml(kv.second["shape"])));
        }
        std::map<std::string, double> scalars;
        for (auto&& kv : o["scalars"]) scalars.emplace(kv.first.as<std::string>(), kv.second.as<double>());
        opt->load_state(slots, scalars);
        return opt;
    };
    if (auto o = root["optimizer"]) m.optimizer = load_optimizer(o);
    for (auto&& o : root["optimizers"]) m.optimizers.emplace(o["id"].as<std::string>(), load_optimizer(o));
    return m;
}

// ---------------------------------------------------------------------------------------------
// Python: GradientTape.save_checkpoint / load_checkpoint  (parameters + optimiser state of an EXISTING tape)
// ---------------------------------------------------------------------------------------------
// DISCREPANCY[D38]: Python pickles the checkpoint (arbitrary code execution on load) and AdamW.get_state() exports only
// m and v: the step counter `t` used by the bias correction is lost, so a resumed AdamW run is NOT the continuation of the
// original one. Here the format is YAML (bit-exact floats), the optimiser scalars (t, ...) are part of the state, and a
// checkpoint written by another optimiser type is rejected (Python would fail with an obscure KeyError / ValueError or,
// when the buffer counts happen to match, silently load another algorithm's buffers).
template <class A>
std::size_t restore_checkpoint(const std::string& path, GradientTape<A>& tape, const std::vector<std::pair<std::string, Optimizer<A>*>>& optimizers, std::ostream& log = std::cout) {
    using namespace yaml;
    YAML::Node root = YAML::LoadFile(path);
    if (root["format"].as<std::string>("") != "mini-checkpoint/2") throw std::runtime_error("Formato di checkpoint non riconosciuto: " + path);
    auto& b = *tape.backend();
    auto& st = *tape.state();
    for (auto&& t : root["tensors"]) {
        if (t["kind"].as<std::string>() != "parameter") continue;
        const std::string name = t["name"].as<std::string>();
        if (!st.tensors.contains(name) || st.tensors.at(name)->kind != TensorKind::Parameter) {
            log << "[WARN] Parametro salvato '" << name << "' non trovato nel grafo corrente. Saltato.\n";
            continue;
        }
        const IntShape saved = int_shape_from_yaml(t["shape"]);
        auto& dst = *st.tensors.at(name);  // frozen (requires_grad=false) parameters are restored too
        if (dst.value_shape(b) != saved)
            throw ShapeValidationError(std::format("Il parametro '{}' ha forma {} nel checkpoint ma {} nel grafo.", name, repr(saved), repr(dst.value_shape(b))));
        if (t["format"]) {
            if constexpr (LayoutOps<A>::kSparse) { LayoutOps<A>::set_coo(dst, coo_from_yaml(t)); dst.fixed_mask = true; continue; }
            else throw std::runtime_error("Il parametro '" + name + "' e' sparso e questo backend non ha tensori sparsi.");
        }
        dst.fixed_mask = false;
        dst.set_data(b.from_vector(t["data"].as<std::vector<float>>(), saved));
    }
    for (auto& [id, optimizer] : optimizers) {                    // one: the file's only optimizer; several: by name
        YAML::Node o;
        if (root["optimizer"]) { if (optimizers.size() == 1) o.reset(root["optimizer"]); }
        else for (auto&& n : root["optimizers"]) if (n["id"].as<std::string>("") == id) o.reset(n);
        if (!o || !o.IsMap()) { if (root["optimizer"] || root["optimizers"]) throw std::invalid_argument(std::format("Il checkpoint non contiene l'ottimizzatore '{}'.", id)); continue; }
        if (o["name"].as<std::string>() != std::string(optimizer->type_name()))
            throw std::invalid_argument(std::format("Il checkpoint contiene lo stato di '{}' ma l'ottimizzatore fornito e' '{}'.", o["name"].as<std::string>(), optimizer->type_name()));
        std::map<std::string, A> slots;
        for (auto&& kv : o["tensors"]) slots.emplace(kv.first.as<std::string>(), b.from_vector(kv.second["data"].as<std::vector<float>>(), int_shape_from_yaml(kv.second["shape"])));
        std::map<std::string, double> scalars;
        for (auto&& kv : o["scalars"]) scalars.emplace(kv.first.as<std::string>(), kv.second.as<double>());
        optimizer->load_state(slots, scalars);
        log << "[CHECKPOINT] Stato dell'ottimizzatore '" << id << "' ripristinato.\n";
    }
    const auto step = root["step"].as<std::size_t>(0);
    log << "[CHECKPOINT] Caricamento completato. Ripristinato dall'epoca: " << step << "\n";
    return step;
}

template <class A>
std::size_t restore_checkpoint(const std::string& path, GradientTape<A>& tape, Optimizer<A>* optimizer = nullptr, std::ostream& log = std::cout) {
    return restore_checkpoint<A>(path, tape, optimizer ? std::vector<std::pair<std::string, Optimizer<A>*>>{{std::string(optimizer->type_name()), optimizer}} : std::vector<std::pair<std::string, Optimizer<A>*>>{}, log);
}

// Python: save_learned_model(filepath, tape, epoch, validation_metrics)  /  load_learned_model(filepath, backend)
// DISCREPANCY[D39]: the Python version stores only {type, name} plus a whitelist of attributes (dim, start, end, mode, ...)
// for each node, so the DAG cannot actually be rebuilt from the file (no inputs, no parameters of Aggregate/Stack/Einsum/...).
// The learned model here stores every operator with ALL its parameters, the input slots and the parametric shapes, so
// load_learned_model() really reconstructs the architecture; metrics are numbers (the Python driver stored whole arrays
// under the name "C1_mean"). The optimiser state is not part of a learned model.
template <class A>
void save_learned_model(const std::string& path, const GradientTape<A>& tape, std::size_t epoch = 0, const std::map<std::string, double>& metrics = {}) {
    save_checkpoint<A>(path, tape, nullptr, epoch, metrics);
    std::cout << "[MODEL ISOLATION] Modello salvato con successo in: " << path << " (Epoca: " << epoch << ")\n";
}
template <class A>
LoadedModel<A> load_learned_model(const std::string& path, TapeBuilder<A>& fresh_builder, const Backend<A>& b) {
    auto m = load_checkpoint<A>(path, fresh_builder, b);
    std::cout << "[MODEL ISOLATION] Modello caricato. Ripristinato dall'epoca: " << m.step << "\n";
    if (!m.metrics.empty()) {
        std::cout << " -> Metriche registrate:";
        for (auto& [k, v] : m.metrics) std::cout << " " << k << "=" << v;
        std::cout << "\n";
    }
    return m;
}

}  // namespace logds::AGREE
