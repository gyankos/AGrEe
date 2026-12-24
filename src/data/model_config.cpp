#include <magic_enum/magic_enum.hpp>
#include <algorithm>
#include <limits>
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

std::shared_ptr<ModelConfig> ModelConfig::from_file(const std::string& path) {
    YAML::Node y = YAML::LoadFile(path);
    auto c = std::make_shared<ModelConfig>();
    c->backend = y["backend"].as<std::string>(c->backend);
    for (auto&& n : y["inputs"]) {
        InputSpec in{n["name"].as<std::string>(), yaml::shape_from_yaml(n["shape"])};
        if (n["kind"]) in.kind = enum_from_yaml<InputKind>(n["kind"], "input '" + in.name + "' kind");
        in.requires_grad = n["requires_grad"].as<bool>(false);
        if (in.requires_grad && in.kind != InputKind::Sequence) throw std::invalid_argument("input '" + in.name + "': requires_grad is only for kind: sequence");
        c->inputs.push_back(std::move(in));
    }
    for (auto&& n : y["parameters"]) {
        ParamSpec p;
        p.name = n["name"].as<std::string>();
        p.shape = yaml::int_shape_from_yaml(n["shape"]);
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
        st.shape = yaml::int_shape_from_yaml(n["shape"]);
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
            if (!v) throw std::invalid_argument("loss '" + l.type + "' on node '" + l.node + "': input must be dense or coo");
            l.input = *v;
        }
        l.params = yaml::bag_from_yaml(n["params"]);
        c->losses.push_back(std::move(l));
    }
    if (auto o = y["optimizer"]) {
        c->optimizer.name = o["name"].as<std::string>(c->optimizer.name);
        yaml::optimizer_params_from_yaml(o["params"], c->optimizer.params);
    }
    if (auto g = y["grad_clip"]) c->grad_clip = grad_clip_from_yaml(g);
    if (auto t = y["training"]) {
        c->training.steps = t["steps"].as<std::size_t>(c->training.steps);
        c->training.log_every = t["log_every"].as<std::size_t>(0);
        c->training.max_norm = t["max_norm"].as<double>(c->training.max_norm);
        c->training.watch = t["watch"].as<std::string>("");
        c->training.progress = t["progress"].as<bool>(true);
    }
    for (auto&& kv : y["data"]) c->data.emplace(kv.first.as<std::string>(), kv.second.as<std::vector<std::vector<double>>>());
    c->save = y["checkpoint"]["save"].as<std::string>("");
    c->resume = y["checkpoint"]["resume"].as<std::string>("");
    c->dot = y["dot"].as<std::string>("");
    return c;
}

}  // namespace logds::AGREE
