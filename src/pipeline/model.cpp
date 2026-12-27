// model.cpp - see pipeline/model.hpp.
#include "logds/AGREE/pipeline/model.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <nlohmann/json.hpp>
#include <sched.h>
#include <set>
#include <spawn.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/language/checks.hpp"
#include "logds/AGREE/utilities/yaml_util.hpp"

extern char** environ;

namespace logds::AGREE::pipeline {
namespace {

namespace fs = std::filesystem;
using J = nlohmann::json;
constexpr std::string_view kTraining = "training", kLoop = "loop";

std::size_t cells_in(const IntShape& s) { std::size_t n = 1; for (auto d : s) n *= static_cast<std::size_t>(d); return n; }

TensorPtr make_dense(const IntShape& shape, NdVec data) { return std::make_shared<StdTensor>(std::move(data), "", false, to_shape(shape), TensorKind::Input); }
TensorPtr make_coo(std::shared_ptr<coo::Coo> c) {
    const IntShape shape(c->dims.begin(), c->dims.end());
    auto t = std::make_shared<StdTensor>(std::nullopt, "", false, to_shape(shape), TensorKind::Input);
    LayoutOps<NdVec>::set_coo(*t, std::move(c));
    return t;
}
TensorValue value_for(const StdTensor& t) {
    TensorValue v; v.shape = shape_of(t);
    if (is_sparse(t)) v.sparse = t.cache->pinned; else v.dense = StdBackend().to_vector(t.data);
    return v;
}
TensorPtr tensor_from(const TensorValue& v) { return v.sparse ? make_coo(v.sparse) : dense(v.shape, v.dense); }

// ---- hyperparameters ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
std::vector<OptimizerSpec> optimizers_of(const ModelConfig& c) {      // as the trainer does: losses without an optimizer get the default one
    auto s = c.optimizers; if (s.empty() && !c.losses.empty()) s.emplace_back();
    return s;
}
Hyperparameters defaults_of(const ModelConfig& c) {
    Hyperparameters h;
    auto& t = h[std::string(kTraining)];
    t["steps"] = c.training.steps; t["max_norm"] = c.training.max_norm; t["log_every"] = c.training.log_every; t["checkpoint_every"] = c.training.save_every; t["engine"] = std::getenv("LOGDS_EINSUM") && *std::getenv("LOGDS_EINSUM") ? std::getenv("LOGDS_EINSUM") : "auto"; t["jit"] = true;
    if (!c.feedbacks.empty()) { const LoopConfig l = c.loop.value_or(LoopConfig{}); auto& g = h[std::string(kLoop)]; g["steps"] = l.steps; g["tol"] = l.tol; g["max_iter"] = l.max_iter; }
    auto backend = std::make_shared<StdBackend>();
    for (auto& o : optimizers_of(c)) {                                 // every setting the optimizer takes, with the value it would have
        const auto made = OptimizerRegistry<NdVec>::instance().create(o.type, {}, backend, o.params);
        if (!made) throw std::invalid_argument("unknown optimizer '" + o.type + "'");
        for (auto& [k, v] : params_to_map(made->effective_params())) h[o.id()][k] = v;
    }
    for (auto& l : c.losses) {
        const auto fn = LossRegistry<NdVec>::instance().create(l.type, l.params);
        if (fn) for (auto& [k, v] : fn->effective_params().items()) h[l.node][k] = v;
    }
    return h;
}
std::string names_in(const Hyperparameters& h) { std::string s; for (auto& [g, m] : h) for (auto& [k, _] : m) s += (s.empty() ? "" : ", ") + g + "." + k; return s; }

double number(const ParamValue& v, const std::string& who) {
    if (auto* d = std::get_if<double>(&v.variant())) return *d;
    if (auto* i = std::get_if<std::int64_t>(&v.variant())) return static_cast<double>(*i);
    throw std::invalid_argument("hyperparameter " + who + ": a number is needed");
}
std::size_t count(const ParamValue& v, const std::string& who) {
    const double d = number(v, who); if (d < 0 || d != std::floor(d)) throw std::invalid_argument("hyperparameter " + who + ": a whole number >= 0 is needed");
    return static_cast<std::size_t>(d);
}
void apply(ModelConfig& c, const Hyperparameters& h, std::string& engine, bool& jit) {
    const Hyperparameters known = defaults_of(c);
    auto specs = optimizers_of(c);
    for (auto& entry : h) {      // named members, not a structured binding: the lambdas below capture them, which Clang rejects for a binding under OpenMP
        auto& group = entry.first; auto& values = entry.second;
        const auto g = known.find(group);
        for (auto& kv : values) {
            auto& k = kv.first; auto& v = kv.second;
            const std::string who = group + "." + k;
            const bool loss = std::any_of(c.losses.begin(), c.losses.end(), [&](const LossSpec& l) { return l.node == group; });
            if (g == known.end() || (!g->second.count(k) && !loss)) throw std::invalid_argument("the model has no hyperparameter " + who + " (it has: " + names_in(known) + ")");
            if (group == kTraining) {
                if (k == "steps") c.training.steps = count(v, who); else if (k == "max_norm") c.training.max_norm = number(v, who); else if (k == "log_every") c.training.log_every = count(v, who);
                else if (k == "checkpoint_every") c.training.save_every = count(v, who); else if (k == "engine") {
                    engine = v.as_string(); EinsumEngine e;
                    if (!engine.empty() && !parse_einsum_engine(engine, e)) throw std::invalid_argument("training.engine is auto or legacy, not '" + engine + "'");
                } else jit = v.as_bool();
            } else if (group == kLoop) {
                if (!c.loop) c.loop = LoopConfig{};
                if (k == "steps") c.loop->steps = static_cast<int>(number(v, who)); else if (k == "tol") c.loop->tol = number(v, who); else c.loop->max_iter = static_cast<int>(count(v, who));
            } else {
                for (auto& o : specs) if (o.id() == group) set_param(o.params, k, number(v, who));
                for (auto& l : c.losses) if (l.node == group && !std::any_of(specs.begin(), specs.end(), [&](const OptimizerSpec& o) { return o.id() == group; })) l.params.set(k, v);
            }
        }
    }
    c.optimizers = specs;
}

std::set<std::string> axes_of(const ModelConfig& c) {
    std::set<std::string> s; for (auto& [n, _] : c.axes) s.insert(n);
    auto add = [&](const Shape& shape) { for (auto& d : shape) if (auto* n = std::get_if<std::string>(&d)) s.insert(*n); };
    for (auto& i : c.inputs) { add(i.shape); add(i.declared); }
    for (auto& p : c.parameters) add(p.declared);
    for (auto& p : c.states) add(p.declared);
    return s;
}
void set_sizes(ModelConfig& c, const Sizes_& sizes) {
    const auto known = axes_of(c);
    for (auto& [n, v] : sizes) {
        if (!known.count(n)) throw std::invalid_argument("the model has no size called '" + n + "'");
        if (v < 1) throw std::invalid_argument("the size '" + n + "' must be at least 1");
        c.axes[n] = v;
    }
}
void give(ModelConfig& c, const Tensors& data) {
    for (auto& entry : data) {
        auto& name = entry.first; auto& t = entry.second;
        const bool known = std::any_of(c.inputs.begin(), c.inputs.end(), [&](const InputSpec& i) { return i.name == name; })
            || std::any_of(c.parameters.begin(), c.parameters.end(), [&](const ParamSpec& p) { return p.name == name; }) || std::any_of(c.states.begin(), c.states.end(), [&](const StateSpec& s) { return s.name == name; });
        if (!known) { std::string in; for (auto& i : c.inputs) in += (in.empty() ? "" : ", ") + i.name; throw std::invalid_argument("'" + name + "' is not a tensor of the model that can be given (inputs: " + in + ")"); }
        if (!t) throw std::invalid_argument("'" + name + "': no tensor");
        c.files.erase(name); c.tensors[name] = value_for(*t);
    }
}

// ---- weights on disk: the checkpoint format without the optimizer -------------------------------------------------------------------------------------------------------------------------------
Tensors read_weights(const ModelConfig& c, std::string path, Sizes_& bound) {
    if (fs::is_directory(path)) path = (fs::path(path) / "checkpoint.yaml").string();
    if (!fs::is_regular_file(path)) throw std::invalid_argument(path + ": no such file");
    const YAML::Node root = YAML::LoadFile(path);
    if (root["format"].as<std::string>("") != "mini-checkpoint/2") throw std::invalid_argument(path + ": not a weights file (format mini-checkpoint/2)");
    std::map<std::string, TensorPtr> have;
    for (auto&& t : root["tensors"]) if (t["kind"].as<std::string>() == "parameter")
        have[t["name"].as<std::string>()] = t["format"] ? make_coo(coo_from_yaml(t)) : dense(yaml::int_shape_from_yaml(t["shape"]), t["data"].as<std::vector<float>>());
    Tensors r; bound = c.axes;
    for (auto& p : c.parameters) {
        const auto w = have.find(p.name);
        if (w == have.end()) throw std::invalid_argument(path + ": no weights for the parameter '" + p.name + "' of the model");
        const IntShape shape = shape_of(*w->second); const Shape names = p.declared.empty() ? to_shape(p.shape) : p.declared;
        bool fits = shape.size() == names.size();
        for (std::size_t i = 0; fits && i < shape.size(); ++i) {
            if (auto* n = std::get_if<std::string>(&names[i])) { try { bind_symbol(bound, *n, shape[i]); } catch (const ShapeValidationError&) { fits = false; } }
            else fits = std::get<std::int64_t>(names[i]) == shape[i];
        }
        if (!fits) throw std::invalid_argument(path + ": '" + p.name + "' is " + repr(shape) + " in the file, the model declares " + repr(names));
        r[p.name] = w->second; have.erase(w);
    }
    if (!have.empty()) throw std::invalid_argument(path + ": the model has no parameter '" + have.begin()->first + "'");
    return r;
}

// ---- one run --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
J preview(const StdTensor& t) {      // the first cells, for the page: a sparse tensor is read, not expanded
    constexpr std::size_t kMax = 4096; const std::size_t all = cells_in(shape_of(t)), shown = std::min(all, kMax);
    std::vector<float> x(shown, 0.f);
    if (is_sparse(t)) { const coo::Coo& c = *t.cache->pinned; for (std::size_t j = 0; j < c.nnz(); ++j) if (const auto k = c.original_key(j); k < shown) x[k] = c.val[j]; }
    else { const auto all_cells = StdBackend().to_vector(t.data); std::copy_n(all_cells.begin(), shown, x.begin()); }
    J j; j["shape"] = shape_of(t); j["cut"] = all > kMax;
    j["data"] = J::array(); for (float f : x) { if (std::isfinite(f)) j["data"].push_back(f); else j["data"].push_back(nullptr); }
    return j;
}
TensorPtr snapshot(GradientTape<NdVec>& tape, const std::string& name) {      // a copy of a tensor of the tape, in the form it has there
    auto& t = tape.tensor(name);
    if ((t.is_sparse_layout() || t.stored_sparse()) && LayoutOps<NdVec>::as_coo(t)) return make_coo(std::make_shared<coo::Coo>(*t.cache->pinned));
    const NdVec& v = value_of(t); return make_dense(tape.backend()->shape(v), tape.backend()->muls(v, 1.0));
}
std::optional<EinsumEngineScope>& engine_scope(std::optional<EinsumEngineScope>& s, const std::string& engine) {
    EinsumEngine e = EinsumEngine::Auto;      // the route decision (the library's own default, legacy, multiplies a sparse tensor as a dense one); $LOGDS_EINSUM and training.engine decide otherwise
    if (!engine.empty()) { if (!parse_einsum_engine(engine, e)) throw std::invalid_argument("training.engine is auto or legacy, not '" + engine + "'"); s.emplace(e); }
    else if (!std::getenv("LOGDS_EINSUM")) s.emplace(e);
    return s;
}

}  // namespace

// ---- tensors ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
TensorPtr dense(const IntShape& shape, std::vector<float> cells) {
    if (cells.size() != cells_in(shape)) throw std::invalid_argument(std::format("a tensor of shape {} has {} cells, {} were given", repr(shape), cells_in(shape), cells.size()));
    return make_dense(shape, StdBackend().from_vector(cells, shape));
}
TensorPtr sparse(const IntShape& shape, const std::vector<std::int64_t>& coords, const std::vector<float>& values) {
    if (shape.empty() || coords.size() != values.size() * shape.size()) throw std::invalid_argument("a sparse tensor needs one row of coordinates per value, one column per axis");
    return make_coo(std::make_shared<coo::Coo>(coo::Coo::from_triplets(coo::Dims(shape.begin(), shape.end()), coords.data(), values.data(), values.size())));
}
TensorPtr load_tensor(const std::string& path, std::size_t rank) {
    if (!path.ends_with(".csv") && !path.ends_with(".txt"))      // these files say their own shape: take the rank they have
        for (std::size_t r = 0; r < 8; ++r) { try { return tensor_from(load_tensor_file(path, Shape(r, Dim{std::string("?")}))); } catch (const std::invalid_argument& e) { if (std::string(e.what()).find("does not fit") == std::string::npos) throw; } }
    return tensor_from(load_tensor_file(path, Shape(rank, Dim{std::string("?")})));
}
bool is_sparse(const StdTensor& t) { return t.is_sparse_layout(); }
IntShape shape_of(const StdTensor& t) { return LayoutOps<NdVec>::shape_of(t); }
std::vector<float> cells_of(const StdTensor& t) {
    if (!is_sparse(t)) return StdBackend().to_vector(t.data);
    const auto& c = *t.cache->pinned; std::vector<float> d(c.numel()); c.to_dense(d.data()); return d;
}
const TensorPtr& Weights::at(const std::string& name) const {
    const auto i = t_.find(name);
    if (i == t_.end()) { std::string s; for (auto& [n, _] : t_) s += (s.empty() ? "" : ", ") + n; throw std::out_of_range("no weights called '" + name + "' (" + s + ")"); }
    return i->second;
}
TensorPtr Results::operator[](const std::string& name) const {
    if (auto i = t_.find(name); i != t_.end()) return i->second;
    return t_[name] = other_(name);
}

// ---- the model --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Model::Model(std::shared_ptr<ModelConfig> config, LoadOptions options) : config_(std::move(config)), folder_(std::move(options.checkpoint_folder)) {
    set_sizes(*config_, options.sizes);
    hyperparameters = defaults_of(*config_);
    for (auto& [g, values] : options.hyperparameters) for (auto& [k, v] : values) hyperparameters[g][k] = v;
    if (!options.engine.empty()) hyperparameters[std::string(kTraining)]["engine"] = options.engine;
    if (options.jit) hyperparameters[std::string(kTraining)]["jit"] = *options.jit;
    std::string engine; bool jit = true; auto probe = *config_; apply(probe, hyperparameters, engine, jit);      // a wrong name is an error now, not at the first fit
}
void Model::set(const std::string& name, const ParamValue& value) {
    if (const auto dot = name.find('.'); dot != std::string::npos) { hyperparameters[name.substr(0, dot)][name.substr(dot + 1)] = value; return; }
    if (auto& t = hyperparameters[std::string(kTraining)]; t.count(name)) { t[name] = value; return; }
    bool found = false;
    for (auto& o : optimizers_of(*config_)) if (auto g = hyperparameters.find(o.id()); g != hyperparameters.end() && g->second.count(name)) { g->second[name] = value; found = true; }
    if (!found) throw std::invalid_argument("the model has no hyperparameter '" + name + "' (it has: " + names_in(hyperparameters) + ")");
}
void Model::set_size(const std::string& name, std::int64_t value) { set_sizes(*config_, {{name, value}}); }
std::vector<std::string> Model::size_names() const { const auto s = axes_of(*config_); return {s.begin(), s.end()}; }
std::shared_ptr<ModelConfig> Model::configured(const Sizes_& sizes) const {
    auto c = std::make_shared<ModelConfig>(*config_); set_sizes(*c, sizes); c->training.progress = false; return c;
}

Fitted Model::fit(const Tensors& data, const Sizes_& sizes, const Observer& observer, const std::function<bool()>& interrupted) const {
    auto c = configured(sizes); std::string engine; bool jit = true;
    apply(*c, hyperparameters, engine, jit);
    c->training.train = true; c->training.jit = jit; give(*c, data);
    if (!folder_.empty()) {
        fs::create_directories(folder_); c->save = (fs::path(folder_) / "checkpoint.yaml").string(); c->resume = fs::exists(c->save) ? c->save : "";
        if (!c->training.save_every) c->training.save_every = std::max<std::size_t>(1, c->training.steps / 10);
    }
    const std::vector<std::string> wanted = c->outputs; c->outputs_dir.clear(); c->outputs.clear();
    for (auto& p : c->parameters) c->outputs.push_back(p.name);
    for (auto& n : wanted) c->tracked.push_back(n);                        // the graph the JIT compiles keeps them
    const std::vector<std::string> shown(config_->tracked);

    Fitted f; f.engine_ = engine;
    const lang::LossCurves<StdBackend> curves(c); lang::StepClock clock;
    std::ofstream events; if (!events_.empty()) events.open(events_, std::ios::app);
    auto send = [&](const J& j) { if (events) events << j.dump() << '\n' << std::flush; };
    bool begun = false, stopped = false; std::chrono::steady_clock::time_point reported{};
    std::vector<std::string> names; for (auto& o : c->optimizers) names.push_back(o.id());
    const std::size_t last = c->training.steps;
    auto hook = [&](std::size_t step, GradientTape<NdVec>& tape, const std::vector<double>& norms) {
        clock.step_done(); const std::shared_ptr<void> again(nullptr, [&](void*) { clock.resume(); });
        f.summary.step = step + 1;
        if (step + 1 == last || stopped) for (auto& [n, notes] : tape.decisions()) for (auto& [k, v] : notes) f.summary.routes[n][k] = v;
        const auto now = std::chrono::steady_clock::now();
        const bool report = events && (!begun || step + 1 == last || now - reported > std::chrono::milliseconds(100));
        if (!observer && !report) return;
        StepInfo s; s.step = step; s.losses = curves(tape);
        for (std::size_t k = 0; k < norms.size() && k < names.size(); ++k) s.norms.emplace_back(names[k], norms[k]);
        for (auto& n : shown) s.tracked[n] = snapshot(tape, n);
        if (report) {
            if (!begun) {          // here the sizes are bound: the model the page shows is complete
                J cpus = J::array(); cpu_set_t set; if (sched_getaffinity(0, sizeof set, &set) == 0) for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &set)) cpus.push_back(i);
                auto shown_model = *c; shown_model.outputs = wanted; shown_model.tracked = config_->tracked; shown_model.save.clear(); shown_model.resume.clear();
                send({{"event", "begin"}, {"pid", static_cast<std::int64_t>(getpid())}, {"cpus", cpus}, {"name", c->name}, {"yaml", shown_model.to_yaml()}}); begun = true;
            }
            reported = now;
            J e{{"event", "step"}, {"step", step}, {"norms", norms}, {"optimizers", names}, {"values", J::object()}, {"tracked", J::object()}};
            for (auto& [n, v] : s.losses) { if (std::isfinite(v)) e["values"][n] = v; else e["values"][n] = nullptr; }
            for (auto& [n, t] : s.tracked) e["tracked"][n] = preview(*t);
            send(e);
        }
        if (observer && !observer(s)) stopped = true;
    };
    std::ostringstream log; std::map<std::string, NdVec> returned; Trainer<NdVec>::SparseOutputs sparse;
    std::optional<EinsumEngineScope> scope; engine_scope(scope, engine);
    try {
        returned = run_from_config<StdBackend>(c, log, hook, [&] { return stopped || (stopped = interrupted && interrupted()); }, &sparse);
    } catch (const std::exception& e) { send({{"event", "done"}, {"ok", false}, {"error", e.what()}}); throw; }
    Tensors w; const StdBackend b;
    for (auto& p : c->parameters) {
        if (const auto s = sparse.find(p.name); s != sparse.end()) { w[p.name] = make_coo(s->second); continue; }
        const auto& x = returned.at(p.name); w[p.name] = make_dense(b.shape(x), x);
    }
    f.weights = Weights(std::move(w));
    if (!c->resume.empty() && !f.summary.step) f.summary.step = YAML::LoadFile(c->resume)["step"].as<std::size_t>(0);      // already trained for that many steps
    f.summary.stopped = stopped; f.summary.log = log.str(); f.summary.ms_per_step = clock.steps() ? clock.median_ms() : 0;
    J routes = J::object(); for (auto& [n, m] : f.summary.routes) routes[n] = m;
    send({{"event", "done"}, {"ok", true}, {"trained", true}, {"stopped", stopped}, {"outputs", J::object()}, {"routes", routes}, {"log", f.summary.log},
          {"timing", {{"steps", clock.steps()}, {"first_ms", clock.first_ms()}, {"median_ms", clock.median_ms()}}}});
    c->outputs = wanted; c->tracked = config_->tracked; c->save.clear(); c->resume.clear(); c->tensors.clear(); c->files = config_->files;
    for (auto& [n, v] : config_->tensors) c->tensors[n] = v;
    f.config_ = c;
    return f;
}

Fitted Model::load_weights(const std::string& path) const {
    auto c = configured({}); std::string engine; bool jit = true; apply(*c, hyperparameters, engine, jit); c->training.jit = jit;
    Fitted f; f.engine_ = engine; Sizes_ bound; f.weights = Weights(read_weights(*c, path, bound));
    c->axes = bound; c->save.clear(); c->resume.clear(); c->outputs_dir.clear(); f.config_ = c;
    return f;
}

// ---- the trained model ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
std::vector<std::string> Fitted::outputs() const {
    if (!config_->outputs.empty()) return config_->outputs;
    if (config_->operations.empty()) return {};
    return {config_->operations.back().name};
}
namespace {
Tensors forward(const ModelConfig& base, const Weights& weights, const Tensors& inputs, const Sizes_& sizes, const std::vector<std::string>& wanted, const std::string& engine) {
    auto c = std::make_shared<ModelConfig>(base); set_sizes(*c, sizes);
    c->training.train = false; c->training.progress = false; c->save.clear(); c->resume.clear(); c->dot.clear();
    for (auto& i : c->inputs) if (inputs.count(i.name)) c->tensors.erase(i.name);
    give(*c, inputs);
    for (auto& [n, t] : weights.all()) { c->files.erase(n); c->tensors[n] = value_for(*t); }
    Tensors r; std::vector<std::string> computed;
    for (auto& n : wanted) {                                               // a tensor that is not computed (a weight, an input, a constant) is returned as it was given
        if (std::any_of(c->operations.begin(), c->operations.end(), [&](const OpSpec& o) { return o.name == n; })) { computed.push_back(n); continue; }
        if (auto w = weights.all().find(n); w != weights.all().end()) r[n] = w->second;
        else if (auto i = inputs.find(n); i != inputs.end()) r[n] = i->second;
        else if (auto d = c->data.find(n); d != c->data.end() && std::any_of(c->parameters.begin(), c->parameters.end(), [&](const ParamSpec& p) { return p.name == n; })) {
            std::vector<float> cells; for (auto& row : d->second) cells.insert(cells.end(), row.begin(), row.end());
            r[n] = dense(std::find_if(c->parameters.begin(), c->parameters.end(), [&](const ParamSpec& p) { return p.name == n; })->shape, std::move(cells));
        } else throw std::out_of_range("the model has no tensor called '" + n + "'");
    }
    if (computed.empty()) return r;
    c->outputs = computed; drop_unavailable(*c);                           // without a target: what reads it (the losses) is left out
    c->outputs.clear(); for (auto& n : computed) c->tracked.push_back(n);
    std::ostringstream log; std::optional<EinsumEngineScope> scope; engine_scope(scope, engine);
    Trainer<NdVec>::SparseOutputs keep;                                    // asking for them: a result an operator delivers sparse stays sparse
    run_from_config<StdBackend>(c, log, [&](std::size_t, GradientTape<NdVec>& tape, const std::vector<double>&) {
        for (auto& n : computed) r[n] = snapshot(tape, n);
    }, nullptr, &keep);
    return r;
}
}  // namespace
Results Fitted::operator()(const Tensors& inputs, const Sizes_& sizes) const {
    Tensors first = forward(*config_, weights, inputs, sizes, outputs(), engine_);
    return Results(std::move(first), [config = config_, w = weights, inputs, sizes, engine = engine_](const std::string& n) { return forward(*config, w, inputs, sizes, {n}, engine).at(n); });
}
void Fitted::save_weights(const std::string& path) const {
    YAML::Node root; root["format"] = "mini-checkpoint/2"; root["backend"] = "std"; root["step"] = summary.step;
    YAML::Node tensors(YAML::NodeType::Sequence);
    for (auto& [name, t] : weights.all()) {
        YAML::Node n; n["name"] = name; n["kind"] = "parameter"; n["shape"] = yaml::shape_to_yaml(to_shape(shape_of(*t)));
        if (is_sparse(*t)) {
            const coo::Coo& c = *t->cache->pinned;
            n["format"] = "coo"; n["coords"] = coords_to_yaml(c); n["data"] = yaml::floats_to_yaml(std::vector<float>(c.val.begin(), c.val.end()));
        } else n["data"] = yaml::floats_to_yaml(cells_of(*t));
        tensors.push_back(n);
    }
    root["tensors"] = tensors;
    if (const auto dir = fs::path(path).parent_path(); !dir.empty()) fs::create_directories(dir);
    const std::string part = path + ".part";
    { std::ofstream f(part); if (!(f << root << '\n')) throw std::runtime_error("cannot write " + path); }
    fs::rename(part, path);
}

// ---- the editor -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
std::string setting(const std::string& given, const char* env, const char* fallback) {
    if (!given.empty()) return given;
    const char* e = std::getenv(env); return e && *e ? e : fallback;
}
bool answering(const std::string& ip, int port) {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0); if (s < 0) return false;
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(static_cast<std::uint16_t>(port)); inet_pton(AF_INET, ip == "0.0.0.0" ? "127.0.0.1" : ip.c_str(), &a.sin_addr);
    const bool ok = ::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0; ::close(s); return ok;
}
}  // namespace
Ide ide_on_browser(Model& m, const std::string& ip, int port, IdeOptions o) {
    static constexpr int kRefused[] = {2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080};
    if (port < 1024 || port > 65535 || std::find(std::begin(kRefused), std::end(kRefused), port) != std::end(kRefused))
        throw std::invalid_argument(std::format("port {}: web browsers refuse to open it (or it is privileged); take another one, e.g. 8765", port));
    in_addr parsed{}; const std::string host = ip == "localhost" ? "127.0.0.1" : ip;
    if (inet_pton(AF_INET, host.c_str(), &parsed) != 1) throw std::invalid_argument("ip: an IPv4 address, not '" + ip + "'");
    if (answering(host, port)) throw std::invalid_argument(std::format("port {} is already in use", port));
#ifndef LOGDS_GUI_DIR
#define LOGDS_GUI_DIR "python/logds/AGREE/gui"
#endif
#ifndef LOGDS_AGREE_SERVICE
#define LOGDS_AGREE_SERVICE "agree_service"
#endif
    const std::string server = setting(o.server, "AGREE_GUI", LOGDS_GUI_DIR "/server.py");
    std::string pattern = (fs::temp_directory_path() / "agree_ide_XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot make a temporary folder");
    const std::string events = pattern + "/events.jsonl", model = pattern + "/" + (m.config().name.empty() ? "model" : m.config().name) + ".yaml";
    std::ofstream(events).flush();
    auto open_size = [](const auto& t) { return std::find(t.shape.begin(), t.shape.end(), 0) != t.shape.end(); };      // the page then shows the model when fit has bound its sizes
    const bool complete = std::none_of(m.config().parameters.begin(), m.config().parameters.end(), open_size) && std::none_of(m.config().states.begin(), m.config().states.end(), open_size);
    if (complete) std::ofstream(model) << m.config().to_yaml();
    std::vector<std::string> args{setting(o.python, "PYTHON", "python3"), "-I", server, "--service", setting(o.service, "AGREE_SERVICE", LOGDS_AGREE_SERVICE), "--host", host, "--port", std::to_string(port), "--follow", events};
    if (o.open) args.emplace_back("--open");
    if (complete) args.push_back(model);
    std::vector<char*> argv; for (auto& a : args) argv.push_back(a.data()); argv.push_back(nullptr);
    pid_t pid = -1;
    if (const int e = posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ)) throw std::runtime_error(std::format("cannot start {}: {}", args[0], std::strerror(e)));
    for (int i = 0; i < 200 && !answering(host, port); ++i) {
        int status = 0; if (waitpid(pid, &status, WNOHANG) == pid) throw std::runtime_error("the editor's server ended at start (its message is above)");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!answering(host, port)) { kill(pid, SIGTERM); waitpid(pid, nullptr, 0); throw std::runtime_error("the editor's server does not answer"); }
    m.set_events_file(events);
    Ide ide; ide.url = std::format("http://{}:{}", host == "0.0.0.0" ? "127.0.0.1" : host, port); ide.pid = pid;
    return ide;
}
void Ide::wait() { if (pid > 0) { waitpid(static_cast<pid_t>(pid), nullptr, 0); pid = -1; } }
void Ide::stop() { if (pid > 0) { kill(static_cast<pid_t>(pid), SIGTERM); wait(); } }

}  // namespace logds::AGREE::pipeline
