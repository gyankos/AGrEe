// agree_service - programs, YAML and graphs in one place. Two ways to use it:
//   agree_service --to-yaml FILE | --to-program FILE | --check FILE   [--dim h=4 ...]        convert or check a model file (*.agree is a program, anything else YAML)
//   agree_service                                                                            one JSON request per line on stdin, one JSON answer per line on stdout: what the GUI talks to
// Requests (`id` is echoed):
//   {"cmd":"program","text":...,"base":model?,"dims":{...}}   the program editor changed: -> model, yaml, lines, diagnostics
//   {"cmd":"model","model":{...}}  or  {"cmd":"yaml","text":...}   the graph editor changed / a YAML file was opened: -> model, yaml, program, lines, renamed, warnings, diagnostics
//   {"cmd":"compile","model":{...}}    -> dot (the graph the JIT compiled), report, constants (values of the tensors no optimizer changes)
//   {"cmd":"run","model":{...},"jit":bool}   -> one {"event":"step",...} per logged step with the tracked tensors, then the answer
//   {"cmd":"catalog"}
// A diagnostic is {line, column, message, node}: `line` for the program, `node` for the graph; both are given whenever both are known.
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include "logds/AGREE/computation_graph/components/losses/loss_value.hpp"
#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/language/program.hpp"

using namespace logds::AGREE;
using J = nlohmann::ordered_json;

namespace {

// The answers go to the original stdout; whatever the engine prints (std::cout) goes to stderr, so that stdout holds JSON lines only.
std::ostream& answers() { static std::ostream out(std::cout.rdbuf()); return out; }
void reply(const J& a) { answers() << a.dump(-1, ' ', false, J::error_handler_t::replace) << "\n" << std::flush; }

J diagnostic(int line, int column, const std::string& message, const std::string& node) { return J{{"line", line}, {"column", column}, {"message", message}, {"node", node}}; }

// the graph editor adds operations in any order: producers first, otherwise the order given. Returns the operations left in a cycle (a cycle is only closed by a state).
std::vector<std::string> sort_operations(ModelConfig& c) {
    std::set<std::string> pending; for (auto& o : c.operations) pending.insert(o.name);
    std::vector<OpSpec> done, todo = std::move(c.operations); bool moved = true;
    while (!todo.empty() && moved) {
        moved = false; std::vector<OpSpec> rest;
        for (auto& o : todo) {
            if (std::none_of(o.inputs.begin(), o.inputs.end(), [&](const std::string& i) { return pending.count(i) > 0; })) { pending.erase(o.name); done.push_back(std::move(o)); moved = true; }
            else rest.push_back(std::move(o));
        }
        todo = std::move(rest);
    }
    std::vector<std::string> cyc; for (auto& o : todo) { cyc.push_back(o.name); done.push_back(std::move(o)); }
    c.operations = std::move(done); return cyc;
}

// builds the graph operation by operation with the engine's own checks (operator exists, inputs exist, shapes agree): the first error of every operation, attributed to it
template <class A>
J check_graph(const ModelConfig& c, const std::shared_ptr<Backend<A>>& b, const std::map<std::string, int>& lines) {
    J out = J::array(); std::set<std::string> bad;
    auto at = [&](const std::string& n) { auto l = lines.find(n); return l == lines.end() ? 0 : l->second; };
    auto attempt = [&](const std::string& node, auto&& f) { try { f(); return true; } catch (const std::exception& e) { out.push_back(diagnostic(at(node), 0, e.what(), node)); bad.insert(node); return false; } };
    TapeBuilder<A> t(b);
    for (auto& i : c.inputs) attempt(i.name, [&] { if (i.kind == InputKind::Sequence) t.declare_sequence(i.name, i.shape, i.requires_grad); else t.register_input(i.name, i.shape); });
    for (auto& s : c.states) attempt(s.name, [&] { t.declare_state(s.name, b->zeros(s.shape), s.requires_grad); });
    for (auto& p : c.parameters) attempt(p.name, [&] { t.register_parameter(p.name, b->zeros(p.shape), {.requires_grad = p.requires_grad}); });
    for (auto& o : c.operations) {
        if (std::any_of(o.inputs.begin(), o.inputs.end(), [&](const std::string& i) { return bad.count(i) > 0; })) { bad.insert(o.name); continue; }      // reported once, where it starts
        attempt(o.name, [&] { t.add_operation(o.type, o.name, o.inputs, {.params = o.params}); });
    }
    if (!bad.empty()) return out;
    for (auto& f : c.feedbacks) attempt(f.producer, [&] { t.feedback(f.state, f.producer, typename TapeBuilder<A>::FeedbackOptions{f.delay, f.steps, f.tol, f.max_iter}); });
    const std::string first = c.feedbacks.empty() ? "" : c.feedbacks[0].producer;
    if (out.empty()) attempt(first, [&] {
        if (c.loop) t.set_loop({.mode = c.loop->mode, .steps = c.loop->steps, .tol = c.loop->tol, .max_iter = c.loop->max_iter, .throw_if_not_converged = c.loop->throw_if_not_converged, .warm_start = c.loop->warm_start});
        t.build();
    });
    for (auto& l : c.losses) if (!t.graph().node_by_name.contains(l.node)) out.push_back(diagnostic(at(l.node), 0, "the loss " + l.type + " needs a computed tensor: '" + l.node + "' is not one", l.node));
    for (auto& o : c.optimizers) for (auto& n : o.minimize) if (!t.graph().node_by_name.contains(n)) out.push_back(diagnostic(at(n), 0, o.id() + " minimises '" + n + "', which the graph does not compute", n));
    return out;
}
J check(const ModelConfig& c, const std::map<std::string, int>& lines) {
    J out = J::array();
    if (!dispatch_backend(c.backend, [&]<class B>() { using A = typename B::tensor_type; out = check_graph<A>(c, std::make_shared<B>(), lines); }))
        out.push_back(diagnostic(0, 0, "backend '" + c.backend + "' is not compiled in (" + available_backends() + ")", ""));
    return out;
}
std::map<std::string, std::int64_t> dims_of(const J& r) { std::map<std::string, std::int64_t> d; if (r.contains("dims")) for (auto& [k, v] : r["dims"].items()) d[k] = v.get<std::int64_t>(); return d; }

J from_program(const std::string& text, const std::map<std::string, std::int64_t>& dims, const ModelConfig* base) {
    std::map<std::string, std::int64_t> sizes = dims; if (base) for (auto& [k, v] : base->axes) sizes.emplace(k, v);
    lang::Program p = lang::compile(text, sizes); J a; a["diagnostics"] = J::array();
    for (auto& d : p.diagnostics) a["diagnostics"].push_back(diagnostic(d.line, d.column, d.message, d.node));
    if (p.ok()) {
        if (base) lang::carry_over(*base, *p.config);
        a["model"] = J::parse(p.config->to_json()); a["yaml"] = p.config->to_yaml(); a["lines"] = p.lines;
        for (auto& d : check(*p.config, p.lines)) a["diagnostics"].push_back(d);
    }
    a["ok"] = a["diagnostics"].empty(); return a;
}
J from_model(const std::string& text, bool opened) {
    J a; a["diagnostics"] = J::array(); std::shared_ptr<ModelConfig> c;
    try { c = ModelConfig::from_yaml(text); }
    catch (const YAML::Exception& e) { a["diagnostics"].push_back(diagnostic(e.mark.line + 1, std::max(0, e.mark.column), e.msg, "")); a["ok"] = false; return a; }
    catch (const std::exception& e) { a["diagnostics"].push_back(diagnostic(0, 0, e.what(), "")); a["ok"] = false; return a; }
    a["renamed"] = lang::camel_names(*c);
    if (opened) a["folded"] = lang::fold_names(*c);
    const auto cycle = sort_operations(*c);
    a["model"] = J::parse(c->to_json()); a["yaml"] = c->to_yaml();
    const auto e = lang::to_program(*c); a["program"] = e.source; a["warnings"] = e.warnings;
    const auto back = lang::compile(e.source, c->axes);                  // where every node is in the text (and what the language itself rejects)
    a["lines"] = back.lines;
    for (auto& n : cycle) a["diagnostics"].push_back(diagnostic(0, 0, "'" + n + "' is part of a cycle: a cycle is closed by a state (states: and `h[t] := ...` in a loop)", n));
    if (cycle.empty()) for (auto& d : check(*c, back.lines)) a["diagnostics"].push_back(d);
    if (a["diagnostics"].empty()) for (auto& d : back.diagnostics) a["diagnostics"].push_back(diagnostic(d.line, d.column, d.message, d.node));
    a["ok"] = a["diagnostics"].empty(); return a;
}

constexpr std::size_t kPreview = 4096;                          // cells of a tensor sent to the page (a larger one is cut, and says so)
template <class A> J tensor_json(const Backend<A>& b, const A& v) {
    std::vector<float> x = b.to_vector(v); J j; j["shape"] = b.shape(v); j["cut"] = x.size() > kPreview; if (x.size() > kPreview) x.resize(kPreview);
    J data = J::array(); for (float f : x) { if (std::isfinite(f)) data.push_back(f); else data.push_back(nullptr); }
    j["data"] = data; return j;
}

J compiled(const std::string& text) {
    auto c = ModelConfig::from_yaml(text); J a; std::string err;
    if (!dispatch_backend(c->backend, [&]<class B>() {
            using A = typename B::tensor_type; auto b = std::make_shared<B>(); auto builder = std::make_shared<TapeBuilder<A>>(b);
            GraphLoader<A> loader(c, b, builder); auto tape = loader.load(true);
            a["dot"] = tape->to_dot(c->name.empty() ? "model" : c->name); a["report"] = tape->jit_report(); a["constants"] = J::object();
            for (auto& p : c->parameters) if (!p.requires_grad) a["constants"][p.name] = tensor_json<A>(*b, tape->tensor(p.name).data);
            std::set<std::string> given; for (auto& [n, _] : c->data) given.insert(n);
            for (auto& [n, _] : c->files) given.insert(n);
            for (auto& p : c->parameters) given.erase(p.name);
            for (auto& s : c->states) given.erase(s.name);
            for (auto& n : given) a["constants"][n] = tensor_json<A>(*b, loader.matrix(n));
        })) err = "backend '" + c->backend + "' is not compiled in";
    if (!err.empty()) a["error"] = err;
    a["ok"] = err.empty(); return a;
}

std::atomic<bool> stop_asked{false};
// request: train (default true; false = the forward pass only), resume_from (a saved model: its parameters are used), more (continue: `steps` further steps), save_to (the trained model)
J run(const std::string& text, const J& r) {
    const J id = r.value("id", J());
    auto c = ModelConfig::from_yaml(text); c->training.progress = false; c->training.jit = true; J a;
    c->training.train = r.value("train", c->training.train);
    if (r.contains("resume_from")) c->resume = r["resume_from"].get<std::string>();
    const std::string own = c->save, keep = r.value("save_to", ""); if (!keep.empty()) c->save = keep;
    if (!c->training.train) c->save.clear(); else if (!c->training.save_every) c->training.save_every = std::max<std::size_t>(1, c->training.steps / 10);
    if (c->training.train && r.value("more", false) && !c->resume.empty()) c->training.steps += YAML::LoadFile(c->resume)["step"].as<std::size_t>(0); std::ostringstream log;
    const std::size_t every = std::max<std::size_t>(1, c->training.log_every ? c->training.log_every : 1), last = c->training.steps;
    std::chrono::steady_clock::time_point reported{};
    std::set<std::string> values; for (auto& o : c->optimizers) values.insert(o.minimize.begin(), o.minimize.end());
    for (auto& l : c->losses) values.erase(l.node);              // a prediction: its loss is reported, not the sum of its cells
    J names = J::array(); for (auto& o : c->optimizers) names.push_back(o.id()); if (names.empty()) names.push_back("AdamW");
    const bool ok = dispatch_backend(c->backend, [&]<class B>() {
        using A = typename B::tensor_type;
        struct Curve { std::string label; const LossSpec* spec; std::shared_ptr<const LossFunction<A>> fn; std::vector<float> target; };
        std::vector<Curve> curves;
        for (auto& l : c->losses) {
            if (l.target && !c->files.count(*l.target) && !c->data.count(*l.target)) continue;                // testing without the target: no loss value
            Curve k{l.type + "(" + l.node + (l.target ? ", " + *l.target : "") + ")", &l, LossRegistry<A>::instance().create(l.type, l.params), {}};
            if (l.target) if (auto d = c->data.find(*l.target); d != c->data.end() && !c->files.count(*l.target)) for (auto& row : d->second) for (double v : row) k.target.push_back(static_cast<float>(v));
            if (l.target) if (auto f = c->files.find(*l.target); f != c->files.end()) k.target = load_tensor_file(f->second, GraphLoader<A>(c, std::make_shared<B>(), nullptr).declared_shape(*l.target)).values();
            if (k.fn) curves.push_back(std::move(k));
        }
        const auto returned = run_from_config<B>(c, log, [&](std::size_t step, GradientTape<A>& tape, const std::vector<double>& norms) {
            if (step % every && step + 1 != last) return;
            const auto now = std::chrono::steady_clock::now();              // `logging every` is obeyed; without it the page gets at most ten reports a second
            if (!c->training.log_every && step && step + 1 != last && now - reported < std::chrono::milliseconds(100)) return;
            reported = now;
            J e{{"id", id}, {"event", "step"}, {"step", step}, {"norms", norms}, {"optimizers", names}, {"values", J::object()}, {"tracked", J::object()}};
            const auto& b = *tape.backend();
            for (auto& n : values) { const double v = b.sum_all(value_of(tape.tensor(n))); if (std::isfinite(v)) e["values"][n] = v; else e["values"][n] = nullptr; }
            for (auto& k : curves) {
                const auto& v = value_of(tape.tensor(k.spec->node)); const auto sh = b.shape(v);
                const auto x = loss_value(k.spec->type, k.fn->effective_params(), b.to_vector(v), k.target, sh.empty() ? 1 : static_cast<std::size_t>(sh.back()));
                if (x) { if (std::isfinite(*x)) e["values"][k.label] = *x; else e["values"][k.label] = nullptr; }
            }
            for (auto& n : c->tracked) e["tracked"][n] = tensor_json<A>(b, value_of(tape.tensor(n)));
            reply(e);
        }, [] { return stop_asked.load(); });
        if (c->training.train && !keep.empty() && !own.empty() && own != keep) std::filesystem::copy_file(keep, own, std::filesystem::copy_options::overwrite_existing);
        if (c->training.train && !c->save.empty()) a["saved_step"] = YAML::LoadFile(c->save)["step"].as<std::size_t>(0);
        a["stopped"] = stop_asked.load(); a["trained"] = c->training.train;
        B b; a["outputs"] = J::object(); for (auto& [n, v] : returned) a["outputs"][n] = tensor_json<A>(b, v);
    });
    a["log"] = log.str(); a["ok"] = ok; if (!ok) a["error"] = "backend '" + c->backend + "' is not compiled in"; return a;
}

J catalog() {
    J a; a["entries"] = J::array();
    for (auto& e : Catalog::instance().entries()) {
        J x{{"kind", e.kind == CatalogKind::Operator ? "operator" : e.kind == CatalogKind::Loss ? "loss" : "optimizer"}, {"name", e.name}, {"aliases", e.aliases}, {"params", J::array()}};
        for (auto& p : e.params) x["params"].push_back(J{{"name", p.name}, {"type", p.type == ParamType::Float ? "float" : p.type == ParamType::Int ? "int" : p.type == ParamType::Bool ? "bool" : p.type == ParamType::Text ? "text" : "int_list"}, {"default", p.default_text}, {"required", p.required}, {"choices", p.choices}});
        a["entries"].push_back(x);
    }
    a["ok"] = true; return a;
}

// what a file holds, before it is used: its shape and cells, or why it does not fit
J tensor_file(const J& r) {
    Shape declared; for (auto& d : r.at("shape")) { if (d.is_string()) declared.emplace_back(d.get<std::string>()); else declared.emplace_back(d.get<std::int64_t>()); }
    const TensorValue t = load_tensor_file(r.at("path").get<std::string>(), declared);
    J a; a["shape"] = t.shape; a["sparse"] = t.sparse != nullptr; if (t.sparse) a["nonzeros"] = t.sparse->nnz(); a["ok"] = true;
    std::vector<float> x; std::size_t n = 1; for (auto d : t.shape) n *= static_cast<std::size_t>(d);
    if (n <= (std::size_t{1} << 24)) x = t.values();           // a preview only: a larger sparse tensor is not made dense for it
    a["cut"] = n > kPreview; if (x.size() > kPreview) x.resize(kPreview);
    J data = J::array(); for (float f : x) { if (std::isfinite(f)) data.push_back(f); else data.push_back(nullptr); } a["data"] = data; return a;
}

J answer(const J& r) {
    const std::string cmd = r.value("cmd", "");
    auto model = [&] { return r.contains("model") ? r["model"].dump() : r.value("text", ""); };
    if (cmd == "program") { std::shared_ptr<ModelConfig> base; if (r.contains("base") && r["base"].is_object()) base = ModelConfig::from_yaml(r["base"].dump()); return from_program(r.value("text", ""), dims_of(r), base.get()); }
    if (cmd == "model" || cmd == "yaml") return from_model(model(), cmd == "yaml");
    if (cmd == "compile") return compiled(model());
    if (cmd == "run") return run(model(), r);
    if (cmd == "catalog") return catalog();
    if (cmd == "tensor") return tensor_file(r);
    throw std::invalid_argument("unknown request '" + cmd + "'");
}

int convert(const std::string& mode, const std::string& file, const std::map<std::string, std::int64_t>& dims) {
    auto c = lang::load_model(file, dims);
    if (mode == "--to-yaml") { std::cout << c->to_yaml(); return 0; }
    if (mode == "--to-program") { for (auto& [a, b] : lang::camel_names(*c)) std::cerr << a << " -> " << b << "\n"; lang::fold_names(*c); const auto e = lang::to_program(*c); for (auto& w : e.warnings) std::cerr << "warning: " << w << "\n"; std::cout << e.source; return 0; }
    const J d = check(*c, {}); for (auto& x : d) std::cerr << x["node"].get<std::string>() << ": " << x["message"].get<std::string>() << "\n";
    std::cout << (d.empty() ? "ok\n" : "errors\n"); return d.empty() ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode, file; std::map<std::string, std::int64_t> dims;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--dim" && i + 1 < argc) { const std::string d = argv[++i]; const auto e = d.find('='); dims[d.substr(0, e)] = std::stoll(d.substr(e + 1)); }
            else if ((a == "--to-yaml" || a == "--to-program" || a == "--check") && i + 1 < argc) { mode = a; file = argv[++i]; }
            else { std::cerr << "usage: agree_service [--to-yaml FILE | --to-program FILE | --check FILE] [--dim name=size ...]\n"; return 2; }
        }
        if (!mode.empty()) return convert(mode, file, dims);
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
    answers(); std::cout.rdbuf(std::cerr.rdbuf());
    std::signal(SIGTERM, [](int) { stop_asked = true; });        // a run ends after the current step; without a run the next end of input ends the process
    for (std::string line; std::getline(std::cin, line);) {
        if (line.empty()) continue;
        J r, a;
        try { r = J::parse(line); a = answer(r); } catch (const std::exception& e) { a = J{{"ok", false}, {"error", e.what()}}; }
        if (r.is_object() && r.contains("id")) a["id"] = r["id"];
        reply(a);
    }
    return 0;
}
