#include <magic_enum/magic_enum.hpp>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <limits>
#include <set>
#include <nlohmann/json.hpp>
#include "logds/AGREE/data/model_config.hpp"

#include "logds/AGREE/utilities/yaml_util.hpp"

namespace logds::AGREE {

namespace {
// an enumerator written in YAML (case-insensitive, underscores ignored: fixed_point == FixedPoint), parsed once here
template <class E>
E enum_from_yaml(const YAML::Node& n, const std::string& what) {
    std::string t = n.as<std::string>(); t.erase(std::remove(t.begin(), t.end(), '_'), t.end());
    const auto v = magic_enum::enum_cast<E>(t, magic_enum::case_insensitive);
    if (!v) throw std::invalid_argument(what + ": unknown value '" + n.as<std::string>() + "'");
    return *v;
}
// one bound of the clipping policy: a positive number, or off / inf / .inf (no clipping on that side)
double clip_bound(const YAML::Node& n, const char* what) {
    const std::string text = n.as<std::string>();
    if (text == "off" || text == "inf" || text == ".inf" || text == ".Inf" || text == "none") return std::numeric_limits<double>::infinity();
    double v = 0;
    try { v = n.as<double>(); } catch (const std::exception&) { throw std::invalid_argument(std::string("grad_clip.") + what + ": a positive number or off, got '" + text + "'"); }
    if (!(v > 0)) throw std::invalid_argument(std::string("grad_clip.") + what + " must be > 0 (or off), got '" + text + "'");
    return v;
}
// `grad_clip: off` | `grad_clip: {contribution: c, node: n}`; an omitted field keeps its default (GradClip{}), an omitted block leaves the tape's default
GradClip grad_clip_from_yaml(const YAML::Node& n) {
    GradClip c;
    if (n.IsScalar()) {
        if (n.as<std::string>() != "off") throw std::invalid_argument("grad_clip: expected `off` or a map {contribution, node}");
        return GradClip::off();
    }
    if (!n.IsMap()) throw std::invalid_argument("grad_clip: expected `off` or a map {contribution, node}");
    for (auto&& kv : n) {
        const std::string k = kv.first.as<std::string>();
        if (k != "contribution" && k != "node") throw std::invalid_argument("grad_clip: unknown field '" + k + "' (contribution | node)");
    }
    if (n["contribution"]) c.contribution = clip_bound(n["contribution"], "contribution");
    if (n["node"]) c.node = clip_bound(n["node"], "node");
    return c;
}
}  // namespace

namespace {
std::shared_ptr<ModelConfig> from_node(YAML::Node y, Sizes when);
// the shape as written -> with the sizes of the named axes; `declared` keeps the names when there are any that have a size
Shape resolve(const Shape& written, const std::map<std::string, std::int64_t>& axes, Shape& declared) {
    Shape r = written; bool named = false;
    for (auto& d : r) if (auto* s = std::get_if<std::string>(&d)) if (auto a = axes.find(*s); a != axes.end()) { d = a->second; named = true; }
    if (named) declared = written;
    return r;
}
IntShape sizes(const Shape& written, const std::map<std::string, std::int64_t>& axes, Shape& declared, const std::string& who, Sizes when) {
    IntShape r;
    for (auto& d : resolve(written, axes, declared)) { if (auto* s = std::get_if<std::string>(&d)) { if (when == Sizes::Now) throw std::invalid_argument("the size of the axis '" + *s + "' of '" + who + "' is not known (give it in `axes`)"); declared = written; r.push_back(0); continue; } r.push_back(std::get<std::int64_t>(d)); }
    return r;
}
OptimizerSpec optimizer_from_yaml(const YAML::Node& o) {
    OptimizerSpec s;
    const std::string name = o["name"].as<std::string>("");
    if (o["type"]) { s.type = o["type"].as<std::string>(); if (name != s.type) s.name = name; }
    else if (!name.empty()) s.type = name;                    // `name: AdamW`: called by its type
    yaml::optimizer_params_from_yaml(o["params"], s.params);
    for (auto&& n : o["minimize"]) s.minimize.push_back(n.as<std::string>());
    return s;
}
}  // namespace
std::shared_ptr<ModelConfig> ModelConfig::from_file(const std::string& path, Sizes when) {
    auto c = from_node(YAML::LoadFile(path), when);
    const auto dir = std::filesystem::path(path).parent_path();                // the files of a model are found next to it
    for (auto& [_, f] : c->files) if (std::filesystem::path(f).is_relative()) f = (dir / f).string();
    return c;
}
std::shared_ptr<ModelConfig> ModelConfig::from_yaml(const std::string& text, Sizes when) { return from_node(YAML::Load(text), when); }

namespace {
std::shared_ptr<ModelConfig> from_node(YAML::Node y, Sizes when) {
    auto c = std::make_shared<ModelConfig>();
    c->name = y["name"].as<std::string>("");
    c->backend = y["backend"].as<std::string>(c->backend);
    for (auto&& a : y["axes"]) { const auto v = a.second.as<std::int64_t>(); if (v < 1) throw std::invalid_argument("axes: the size of '" + a.first.as<std::string>() + "' must be at least 1"); c->axes[a.first.as<std::string>()] = v; }
    for (auto&& n : y["inputs"]) {
        InputSpec in{n["name"].as<std::string>(), {}}; in.shape = resolve(yaml::shape_from_yaml(n["shape"]), c->axes, in.declared);
        if (n["kind"]) in.kind = enum_from_yaml<InputKind>(n["kind"], "input '" + in.name + "' kind");
        in.requires_grad = n["requires_grad"].as<bool>(false);
        if (in.requires_grad && in.kind != InputKind::Sequence) throw std::invalid_argument("input '" + in.name + "': requires_grad is only for kind: sequence");
        c->inputs.push_back(std::move(in));
    }
    for (auto&& n : y["parameters"]) {
        ParamSpec p;
        p.name = n["name"].as<std::string>();
        p.shape = sizes(yaml::shape_from_yaml(n["shape"]), c->axes, p.declared, p.name, when);
        p.requires_grad = n["requires_grad"].as<bool>(true);
        if (auto i = n["init"]) {
            p.init.type = i["type"].as<std::string>("zeros");
            if (i["seed"]) p.init.seed = i["seed"].as<std::uint32_t>();
            p.init.scale = i["scale"].as<double>(1.0);
        }
        c->parameters.push_back(std::move(p));
    }
    for (auto&& n : y["states"]) {
        StateSpec st;
        st.name = n["name"].as<std::string>();
        st.shape = sizes(yaml::shape_from_yaml(n["shape"]), c->axes, st.declared, st.name, when);
        st.requires_grad = n["requires_grad"].as<bool>(false);
        if (auto i = n["init"]) {
            st.init.type = i["type"].as<std::string>("zeros");
            if (i["seed"]) st.init.seed = i["seed"].as<std::uint32_t>();
            st.init.scale = i["scale"].as<double>(1.0);
        }
        c->states.push_back(std::move(st));
    }
    for (auto&& n : y["operations"]) {
        OpSpec o;
        o.type = n["type"].as<std::string>();
        o.name = n["name"].as<std::string>();
        for (auto&& i : n["inputs"]) o.inputs.push_back(i.as<std::string>());
        for (auto&& p : n["parents"]) o.parents.push_back(p.as<std::string>());
        o.params = yaml::bag_from_yaml(n["params"]);
        c->operations.push_back(std::move(o));
    }
    for (auto&& n : y["feedback"]) {
        FeedbackSpec f;
        f.state = n["state"].as<std::string>(); f.producer = n["producer"].as<std::string>();
        f.delay = n["delay"].as<int>(-1); f.steps = n["steps"].as<int>(-1); f.tol = n["tol"].as<double>(-1); f.max_iter = n["max_iter"].as<int>(-1);
        if (f.delay < -1) throw std::invalid_argument("feedback '" + f.state + "': delay must be >= 0 (or absent)");
        c->feedbacks.push_back(std::move(f));
    }
    if (auto l = y["loop"]) {
        LoopConfig lc;
        if (l["mode"]) lc.mode = enum_from_yaml<LoopMode>(l["mode"], "loop mode");
        lc.steps = l["steps"].as<int>(lc.steps); lc.tol = l["tol"].as<double>(lc.tol); lc.max_iter = l["max_iter"].as<int>(lc.max_iter);
        lc.throw_if_not_converged = l["throw_if_not_converged"].as<bool>(true);
        lc.warm_start = l["warm_start"].as<bool>(false);
        if (!(lc.tol > 0) || lc.max_iter < 1) throw std::invalid_argument("loop: tol must be > 0 and max_iter >= 1");
        c->loop = lc;
    }
    for (auto&& n : y["record"]) c->record.push_back(n.as<std::string>());
    if (c->feedbacks.empty() && (c->loop || !c->states.empty() || !c->record.empty())) throw std::invalid_argument("states / loop / record declared without any feedback");
    for (auto&& n : y["losses"]) {
        LossSpec l;
        l.node = n["node"].as<std::string>();
        l.type = n["type"].as<std::string>();
        if (n["target"]) l.target = n["target"].as<std::string>();
        if (n["input"]) {
            const auto v = magic_enum::enum_cast<loss_coo::LossInput>(n["input"].as<std::string>(), magic_enum::case_insensitive);
            if (!v) throw std::invalid_argument("loss '" + l.type + "' on node '" + l.node + "': input must be dense, coo or stream");
            l.input = *v;
        }
        l.params = yaml::bag_from_yaml(n["params"]);
        c->losses.push_back(std::move(l));
    }
    if (y["optimizer"] && y["optimizers"]) throw std::invalid_argument("either `optimizer` (one) or `optimizers` (a list), not both");
    if (auto o = y["optimizer"]) c->optimizers.push_back(optimizer_from_yaml(o));
    for (auto&& o : y["optimizers"]) c->optimizers.push_back(optimizer_from_yaml(o));
    { std::set<std::string> ids; for (auto& o : c->optimizers) if (!ids.insert(o.id()).second) throw std::invalid_argument("two optimizers are called '" + o.id() + "': give each its own `name` (and its `type`)"); }
    for (auto&& n : y["outputs"]) c->outputs.push_back(n.as<std::string>());
    for (auto&& n : y["track"]) c->tracked.push_back(n.as<std::string>());
    if (auto g = y["grad_clip"]) c->grad_clip = grad_clip_from_yaml(g);
    if (auto t = y["training"]) {
        c->training.steps = t["steps"].as<std::size_t>(c->training.steps);
        c->training.log_every = t["log_every"].as<std::size_t>(0);
        c->training.max_norm = t["max_norm"].as<double>(c->training.max_norm);
        c->training.watch = t["watch"].as<std::string>("");
        c->training.progress = t["progress"].as<bool>(true);
        c->training.jit = t["jit"].as<bool>(false);
        c->training.train = t["train"].as<bool>(true);
    }
    for (auto&& kv : y["data"]) c->data.emplace(kv.first.as<std::string>(), kv.second.as<std::vector<std::vector<double>>>());
    for (auto&& kv : y["tensors"]) c->files.emplace(kv.first.as<std::string>(), kv.second.as<std::string>());
    c->outputs_dir = y["outputs_dir"].as<std::string>("");
    c->save = y["checkpoint"]["save"].as<std::string>("");
    c->resume = y["checkpoint"]["resume"].as<std::string>("");
    c->training.save_every = y["checkpoint"]["every"].as<std::size_t>(0);
    c->dot = y["dot"].as<std::string>("");
    return c;
}

// ---- serialisation: one ordered JSON document, printed as JSON or as YAML (one line per declaration, like the files in config/)
using J = nlohmann::ordered_json;
J bag(const ParamBag& b) { J j = J::object(); for (auto& kv : b.items()) std::visit([&](const auto& x) { j[kv.first] = x; }, kv.second.variant()); return j; }   // no structured binding: Clang cannot capture one under OpenMP
J shape(const Shape& s) { J j = J::array(); for (auto& d : s) std::visit([&](const auto& x) { j.push_back(x); }, d); return j; }
J init(const InitSpec& i) { J j; j["type"] = i.type; if (i.seed) j["seed"] = *i.seed; if (i.scale != 1.0) j["scale"] = i.scale; return j; }
std::string lower(std::string_view s) { std::string r(s); for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return r; }
J document(const ModelConfig& c) {
    J y = J::object();
    if (!c.name.empty()) y["name"] = c.name;
    y["backend"] = c.backend;
    if (!c.axes.empty()) y["axes"] = c.axes;
    auto ints = [](const IntShape& s) { return Shape(s.begin(), s.end()); };
    for (auto& i : c.inputs) {
        J n; n["name"] = i.name; n["shape"] = shape(i.declared.empty() ? i.shape : i.declared);
        if (i.kind != InputKind::Static) n["kind"] = lower(magic_enum::enum_name(i.kind));
        if (i.requires_grad) n["requires_grad"] = true;
        y["inputs"].push_back(n);
    }
    for (auto& p : c.parameters) { J n; n["name"] = p.name; n["shape"] = shape(p.declared.empty() ? ints(p.shape) : p.declared); n["init"] = init(p.init); if (!p.requires_grad) n["requires_grad"] = false; y["parameters"].push_back(n); }
    for (auto& p : c.states) { J n; n["name"] = p.name; n["shape"] = shape(p.declared.empty() ? ints(p.shape) : p.declared); n["init"] = init(p.init); if (p.requires_grad) n["requires_grad"] = true; y["states"].push_back(n); }
    for (auto& o : c.operations) {
        J n; n["type"] = o.type; n["name"] = o.name; n["inputs"] = o.inputs;
        if (!o.parents.empty()) n["parents"] = o.parents;
        if (!o.params.empty()) n["params"] = bag(o.params);
        y["operations"].push_back(n);
    }
    for (auto& f : c.feedbacks) {
        J n; n["state"] = f.state; n["producer"] = f.producer;
        if (f.delay != -1) n["delay"] = f.delay;
        if (f.steps != -1) n["steps"] = f.steps;
        if (f.tol != -1) n["tol"] = f.tol;
        if (f.max_iter != -1) n["max_iter"] = f.max_iter;
        y["feedback"].push_back(n);
    }
    if (c.loop) {
        const LoopConfig d; J n; n["mode"] = magic_enum::enum_name(c.loop->mode);
        if (c.loop->mode == LoopMode::Recurrence) n["steps"] = c.loop->steps;
        if (c.loop->tol != d.tol) n["tol"] = c.loop->tol;
        if (c.loop->max_iter != d.max_iter) n["max_iter"] = c.loop->max_iter;
        if (!c.loop->throw_if_not_converged) n["throw_if_not_converged"] = false;
        if (c.loop->warm_start) n["warm_start"] = true;
        y["loop"] = n;
    }
    if (!c.record.empty()) y["record"] = c.record;
    for (auto& l : c.losses) {
        J n; n["node"] = l.node; n["type"] = l.type;
        if (l.target) n["target"] = *l.target;
        if (l.input) n["input"] = lower(magic_enum::enum_name(*l.input));
        if (!l.params.empty()) n["params"] = bag(l.params);
        y["losses"].push_back(n);
    }
    auto opt = [](const OptimizerSpec& o) {
        J n; n["name"] = o.id(); if (!o.name.empty()) n["type"] = o.type; J p = J::object();
        for (auto& [k, v] : o.params.named()) if (*v) p[std::string(k)] = **v;
        if (!p.empty()) n["params"] = p;
        if (!o.minimize.empty()) n["minimize"] = o.minimize;
        return n;
    };
    if (c.optimizers.size() == 1) y["optimizer"] = opt(c.optimizers[0]);
    else for (auto& o : c.optimizers) y["optimizers"].push_back(opt(o));
    if (!c.outputs.empty()) y["outputs"] = c.outputs;
    if (!c.tracked.empty()) y["track"] = c.tracked;
    if (c.grad_clip) {
        auto side = [](double v) -> J { if (std::isinf(v)) return "off"; return v; };
        y["grad_clip"] = J::object({{"contribution", side(c.grad_clip->contribution)}, {"node", side(c.grad_clip->node)}});
    }
    { const TrainingSpec& t = c.training; J n; n["steps"] = t.steps; n["max_norm"] = t.max_norm; if (t.log_every) n["log_every"] = t.log_every; if (!t.watch.empty()) n["watch"] = t.watch; if (!t.progress) n["progress"] = false; if (t.jit) n["jit"] = true; if (!t.train) n["train"] = false; y["training"] = n; }
    if (!c.files.empty()) y["tensors"] = c.files;
    if (!c.outputs_dir.empty()) y["outputs_dir"] = c.outputs_dir;
    for (auto& [k, v] : c.data) y["data"][k] = v;
    if (!c.save.empty()) y["checkpoint"]["save"] = c.save;
    if (!c.resume.empty()) y["checkpoint"]["resume"] = c.resume;
    if (c.training.save_every) y["checkpoint"]["every"] = c.training.save_every;
    if (!c.dot.empty()) y["dot"] = c.dot;
    return y;
}
bool plain_scalar(const std::string& s) {   // may be written without quotes
    static const std::set<std::string> special = {"true", "false", "null", "yes", "no", "on", "~"};
    if (s.empty() || special.count(lower(s)) || !(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_' || (s[0] & 0x80))) return false;
    return std::all_of(s.begin(), s.end(), [](unsigned char ch) { return std::isalnum(ch) || ch == '_' || ch == '.' || (ch & 0x80); });
}
void flow(std::string& o, const J& j, bool quote) {   // quote: a parameter bag, whose strings are always quoted (they are never read back as a number or a flag)
    if (j.is_object()) { o += '{'; bool first = true; for (auto& [k, v] : j.items()) { if (!first) o += ", "; first = false; o += (plain_scalar(k) ? k : J(k).dump()) + ": "; flow(o, v, quote || k == "params"); } o += '}'; }
    else if (j.is_array()) { o += '['; bool first = true; for (auto& v : j) { if (!first) o += ", "; first = false; flow(o, v, quote); } o += ']'; }
    else if (j.is_string() && !quote && plain_scalar(j.get<std::string>())) o += j.get<std::string>();
    else o += j.dump();
}
}  // namespace

std::string ModelConfig::to_json() const { return document(*this).dump(); }
std::string ModelConfig::to_yaml() const {
    std::string o; const J doc = document(*this);
    for (auto& [k, v] : doc.items()) {
        o += k + ":";
        if (v.is_array() && !v.empty() && v[0].is_object()) { o += "\n"; for (auto& e : v) { o += "  - "; flow(o, e, false); o += "\n"; } }
        else if (k == "data") { o += "\n"; for (auto& [name, m] : v.items()) { o += "  " + (plain_scalar(name) ? name : J(name).dump()) + ": "; flow(o, m, false); o += "\n"; } }
        else { o += " "; flow(o, v, false); o += "\n"; }
    }
    return o;
}

void drop_unavailable(ModelConfig& c) {
    auto has = [&](const std::string& n) { return c.tensors.count(n) || c.files.count(n) || c.data.count(n); };
    std::map<std::string, std::string> gone;                        // tensor -> the input it cannot do without
    for (auto& i : c.inputs) if (!has(i.name)) gone.emplace(i.name, i.name);
    if (gone.empty()) return;
    for (bool more = true; more;) {
        more = false;
        for (auto& o : c.operations) if (!gone.count(o.name)) for (auto& i : o.inputs) if (auto g = gone.find(i); g != gone.end()) { gone.emplace(o.name, g->second); more = true; break; }
    }
    for (auto& f : c.feedbacks) if (gone.count(f.producer)) return;  // the loader then says which values are missing
    for (auto& n : c.outputs) if (auto g = gone.find(n); g != gone.end()) throw std::invalid_argument("the output '" + n + "' needs the input '" + g->second + "', which has no values");
    const std::size_t before = c.operations.size(); auto lost = [&](const std::string& n) { return gone.count(n) > 0; };
    if (static_cast<std::size_t>(std::count_if(c.operations.begin(), c.operations.end(), [&](const OpSpec& o) { return lost(o.name); })) == before) return;      // nothing would be left
    std::erase_if(c.operations, [&](const OpSpec& o) { return lost(o.name); });
    for (auto& o : c.operations) std::erase_if(o.parents, lost);
    std::erase_if(c.losses, [&](const LossSpec& l) { return lost(l.node); });
    for (auto& o : c.optimizers) std::erase_if(o.minimize, lost);
    std::erase_if(c.tracked, lost); std::erase_if(c.record, lost); if (lost(c.training.watch)) c.training.watch.clear();
    std::erase_if(c.inputs, [&](const InputSpec& i) { return lost(i.name); });
}

}  // namespace logds::AGREE
