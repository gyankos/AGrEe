// test_language_prereqs.cpp - the engine decisions the scripting language relies on: Aggregate without retained_axes reduces every axis; a loss input declared `stream` is accepted and gives the dense result.
#include "jit_harness.hpp"
#include <magic_enum/magic_enum.hpp>

TEST_CASE("Aggregate without retained_axes reduces every axis (a scalar); retained_axes still keeps the listed ones", "[language][aggregate]") {
    const std::vector<float> x = {1.f, -2.f, 3.f, 4.f, 0.5f, -1.f};   // [2, 3]
    struct Case { const char* mode; double expect; std::vector<float> grad; };
    const std::vector<Case> cases = {
        {"SUM", 5.5, {1, 1, 1, 1, 1, 1}},
        {"MAX", 4.0, {0, 0, 0, 1, 0, 0}},
        {"MIN", -2.0, {0, 1, 0, 0, 0, 0}},
        {"PRODUCT", 1.0 * -2 * 3 * 4 * 0.5 * -1, {}},
    };
    for (const auto& c : cases) {
        INFO(c.mode);
        Builder bd(b); bd.set_grad_clip(GradClip::off());
        bd.register_parameter("X", b->from_vector(x, {2, 3}), {.requires_grad = true});
        bd.add_operation("Aggregate", "r", {"X"}, {.params = {{"mode", std::string(c.mode)}}});
        auto t = bd.build(false); t->set_verbose(false);
        auto outs = t->transform({});
        const auto r = b->to_vector(outs.at("r"));
        REQUIRE(r.size() == 1);
        CHECK(std::abs(r[0] - c.expect) < 1e-5);
        t->backward_with_multiple_external_grads({{"r", b->from_vector(std::vector<float>{1.f}, b->shape(outs.at("r")))}});
        const auto g = b->to_vector(t->tensor("X").grad);
        if (!c.grad.empty()) { REQUIRE(g.size() == c.grad.size()); for (std::size_t i = 0; i < g.size(); ++i) CHECK(std::abs(g[i] - c.grad[i]) < 1e-6); }
        else for (std::size_t i = 0; i < g.size(); ++i) CHECK(std::abs(g[i] - c.expect / x[i]) < 1e-4);   // d prod / dx_i = prod / x_i
    }
    {   // an explicit list keeps those axes
        Builder bd(b);
        bd.register_parameter("X", b->from_vector(x, {2, 3}), {.requires_grad = true});
        bd.add_operation("Aggregate", "r", {"X"}, {.params = {{"mode", std::string("SUM")}, {"retained_axes", std::vector<std::int64_t>{1}}}});
        auto t = bd.build(false); t->set_verbose(false);
        const auto r = b->to_vector(t->transform({}).at("r"));
        REQUIRE(r.size() == 3); CHECK(std::abs(r[0] - 5.f) < 1e-6); CHECK(std::abs(r[1] - (-1.5f)) < 1e-6); CHECK(std::abs(r[2] - 2.f) < 1e-6);
    }
}

TEST_CASE("a loss input declared stream is parsed (case-insensitive) and runs with the dense result", "[language][loss]") {
    CHECK(magic_enum::enum_cast<loss_coo::LossInput>("stream", magic_enum::case_insensitive) == loss_coo::LossInput::Stream);
    auto run = [&](loss_coo::LossInput in) {
        Builder bd(b); bd.set_grad_clip(GradClip::off());
        bd.register_parameter("X", b->from_vector(std::vector<float>{0.3f, -0.4f, 0.8f, 0.1f, -0.9f, 0.5f}, {2, 3}), {.requires_grad = true});
        bd.add_operation("Tanh", "p", {"X"});
        auto t = bd.build(false); t->set_verbose(false);
        t->declare_loss_input("p", in);
        t->forward({});
        std::shared_ptr<const LossFunction<A>> fn = LossRegistry<A>::instance().create("mae", LossParams{});
        t->add_loss("p", fn, b->from_vector(std::vector<float>{0.f, 0.f, 1.f, 0.f, -1.f, 0.f}, {2, 3}));
        t->backward();
        return b->to_vector(t->tensor("X").grad);
    };
    const auto d = run(loss_coo::LossInput::Dense), s = run(loss_coo::LossInput::Stream);
    REQUIRE(d.size() == s.size());
    for (std::size_t i = 0; i < d.size(); ++i) CHECK(d[i] == s[i]);
}

#include "logds/AGREE/utilities/catalog.hpp"
TEST_CASE("the catalog lists every registered operator, loss and optimizer with its parameters and closed choices", "[language][catalog]") {
    std::map<std::string, CatalogEntry> ops, losses, opts;
    for (const auto& e : Catalog::instance().entries()) (e.kind == CatalogKind::Operator ? ops : e.kind == CatalogKind::Loss ? losses : opts)[e.name] = e;
    CHECK(ops.size() >= 40); CHECK(losses.size() == 8); CHECK(opts.size() == 7);
    const auto find = [](const CatalogEntry& e, std::string_view n) -> const ParamInfo* { for (const auto& p : e.params) if (p.name == n) return &p; return nullptr; };
    REQUIRE(ops.count("Aggregate")); REQUIRE(ops.count("EinsteinSum")); REQUIRE(ops.count("Filter"));
    REQUIRE(find(ops["Aggregate"], "mode")); CHECK(find(ops["Aggregate"], "mode")->choices == std::vector<std::string>{"SUM", "PRODUCT", "MAX", "MIN"});
    REQUIRE(find(ops["EinsteinSum"], "equation")); CHECK(find(ops["EinsteinSum"], "equation")->required);
    REQUIRE(find(ops["Filter"], "mode")); CHECK(find(ops["Filter"], "mode")->choices.size() == 6);
    CHECK(find(ops["Aggregate"], "retained_axes")->type == ParamType::IntList);
    REQUIRE(opts.count("AdamW")); CHECK(find(opts["AdamW"], "beta1")); CHECK(!find(opts["AdamW"], "momentum"));
    REQUIRE(opts.count("RMSprop")); CHECK(find(opts["RMSprop"], "momentum"));
    REQUIRE(losses.count("huber")); CHECK(losses["huber"].input == "coo"); CHECK(find(losses["huber"], "delta"));
    CHECK(losses["cross_entropy"].input == "dense");
    bool alias = false; for (const auto& [n, e] : ops) if (!e.aliases.empty()) alias = true;
    CHECK(alias);                                                       // CellWiseSum / NAndCellWiseSum
}
