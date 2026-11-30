#include <magic_enum/magic_enum.hpp>
#include <limits>
#include "logds/AGREE/data/model_config.hpp"

#include "logds/AGREE/utilities/yaml_util.hpp"

namespace logds::AGREE {

namespace {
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
    for (auto&& n : y["inputs"]) c->inputs.push_back({n["name"].as<std::string>(), yaml::shape_from_yaml(n["shape"])});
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
    for (auto&& n : y["operations"]) {
        OpSpec o;
        o.type = n["type"].as<std::string>();
        o.name = n["name"].as<std::string>();
        for (auto&& i : n["inputs"]) o.inputs.push_back(i.as<std::string>());
        for (auto&& p : n["parents"]) o.parents.push_back(p.as<std::string>());
        o.params = yaml::bag_from_yaml(n["params"]);
        c->operations.push_back(std::move(o));
    }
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
