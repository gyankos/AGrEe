// gradcheck.cpp - finite-difference check of the analytic backward of the smooth operators (std backend, any rank).
//
// For each case: L(theta) = sum(out(theta) * G) with a fixed random G; the analytic gradient comes from
// backward_with_external_grad(out, G), the numeric one from central differences (h = 1e-2, float32 model).
// Operators whose Python backward was fixed are marked in DISCREPANCIES.md; this program is their regression test.
#include <cmath>
#include <iostream>

#include "logds/AGREE/grad_engine/config.hpp"

using namespace logds::AGREE;

struct Case {
    std::string label, op;
    std::vector<IntShape> shapes;  // one parameter per entry: P0, P1, ...
    OpParams params;
    std::vector<float> lo_hi = {0.2f, 0.9f};
    std::vector<std::size_t> frozen = {};  // parameters excluded from the check (e.g. indices)
    std::vector<std::vector<float>> fixed = {};  // explicit data for some parameters (index -> data) aligned with shapes (empty = random)
};

static float lcg(std::uint32_t& s) { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) & 0xFFFF) / 65535.f; }

// the same checks on any backend (std: always; torch: when compiled in with -DLOGDS_WITH_TORCH=ON)
template <class B>
static int check_backend() {
    using A = typename B::tensor_type;
    auto b = std::make_shared<B>();
    std::cout << std::format("--- backend {}\n", B::kName);
    const std::vector<Case> cases = {
        {"Linear", "Linear", {{2, 3}, {3, 4}, {1, 4}}, {}},
        {"Sigmoid", "Sigmoid", {{2, 3}}, {}},
        {"Tanh", "Tanh", {{2, 3}}, {}},
        {"GELU", "GELU", {{2, 3}}, {}},
        {"SiLU", "SiLU", {{2, 3}}, {}},
        {"Softmax", "Softmax", {{2, 3}}, {}},
        {"Square", "Square", {{2, 3}}, {}},
        {"Sqrt", "Sqrt", {{2, 3}}, {}},
        {"Abs", "Abs", {{2, 3}}, {}},
        {"Exp", "Exp", {{2, 3}}, {}},
        {"Log", "Log", {{2, 3}}, {}},
        {"LeakyReLU", "LeakyReLU", {{2, 3}}, {}},
        {"ScalarAlgebra MUL", "ScalarAlgebra", {{2, 3}}, {{"mode", "MUL"}, {"scalar", 2.5}}},
        {"ScalarAlgebra 1-x", "ScalarAlgebra", {{2, 3}}, {{"mode", "SUB"}, {"scalar", 1.0}, {"lhs", false}}},
        {"HadamardProduct", "HadamardProduct", {{2, 3}, {2, 3}}, {}},
        {"CellWiseSum", "CellWiseSum", {{2, 3}, {2, 3}}, {}},
        {"ProductAnd", "ProductAnd", {{2, 3}, {2, 3}}, {}},
        {"ProductOr", "ProductOr", {{2, 3}, {2, 3}}, {}},
        {"Aggregate SUM", "Aggregate", {{2, 3}}, {{"mode", "SUM"}, {"retained_axes", std::vector<std::int64_t>{1}}}},
        {"Aggregate PRODUCT", "Aggregate", {{2, 3}}, {{"mode", "PRODUCT"}, {"retained_axes", std::vector<std::int64_t>{1}}}},
        {"Aggregate MAX", "Aggregate", {{2, 3}}, {{"mode", "MAX"}, {"retained_axes", std::vector<std::int64_t>{1}}}},
        {"Aggregate MIN", "Aggregate", {{2, 3}}, {{"mode", "MIN"}, {"retained_axes", std::vector<std::int64_t>{1}}}},
        {"Permute", "Permute", {{2, 3, 2}}, {{"permutation", std::vector<std::int64_t>{2, 0, 1}}}},
        {"Slice", "Slice", {{2, 3}}, {{"dim", 1}, {"start", 1}, {"end", 3}}},
        {"Reshape", "Reshape", {{2, 3}}, {{"new_shape", std::vector<std::int64_t>{3, 2}}}},
        {"Squeeze", "Squeeze", {{2, 1, 3}}, {{"axis", 1}}},
        {"Stack", "Stack", {{2, 3}, {2, 3}}, {{"axis", 0}}},
        {"EinsteinSum matmul", "EinsteinSum", {{2, 3}, {3, 2}}, {{"equation", "ij,jk->ik"}}},
        {"EinsteinSum reduce", "EinsteinSum", {{2, 3, 2}, {3}}, {{"equation", "ijk,j->ik"}}},
        {"GatherNd duplicates", "GatherNd", {{3, 2}, {4, 1}}, {}, {0.2f, 0.9f}, {1}, {{}, {0, 0, 2, 1}}},
    };

    int failures = 0;
    std::cout << std::format("{:<22} {:>10} {:>12}  {}\n", "operator", "max|a-n|", "max rel", "verdict");
    for (const auto& c : cases) {
        std::uint32_t seed = 12345;
        std::vector<std::vector<float>> data;
        std::vector<std::string> names;
        TapeBuilder<A> builder(b);
        for (std::size_t i = 0; i < c.shapes.size(); ++i) {
            std::vector<float> d(element_count(c.shapes[i]));
            if (i < c.fixed.size() && !c.fixed[i].empty()) d = c.fixed[i];
            else for (auto& v : d) v = c.lo_hi[0] + (c.lo_hi[1] - c.lo_hi[0]) * lcg(seed);
            const bool frozen = std::find(c.frozen.begin(), c.frozen.end(), i) != c.frozen.end();
            names.push_back("P" + std::to_string(i));
            builder.register_parameter(names.back(), b->from_vector(d, c.shapes[i]), {.requires_grad = !frozen});
            data.push_back(std::move(d));
        }
        try {
            auto tape = builder.add_operation(c.op, "out", names, {.params = c.params}).build();
            tape->set_verbose(false);
            auto set_params = [&] { for (std::size_t i = 0; i < names.size(); ++i) tape->tensor(names[i]).set_data(b->from_vector(data[i], c.shapes[i])); };
            auto run_forward = [&] { set_params(); tape->forward({}); return b->to_vector(tape->tensor("out").data); };
            const auto out0 = run_forward();
            std::vector<float> G(out0.size());
            for (auto& g : G) g = lcg(seed) - 0.5f;
            const IntShape out_shape = b->shape(tape->tensor("out").data);
            tape->backward_with_external_grad("out", b->from_vector(G, out_shape));
            std::vector<std::vector<float>> analytic_all;  // read BEFORE the perturbation forwards (forward() zeroes the grads)
            for (auto& n : names) analytic_all.push_back(tape->tensor(n).has_grad() ? b->to_vector(tape->tensor(n).grad) : std::vector<float>{});
            double max_abs = 0, max_rel = 0;
            for (std::size_t p = 0; p < names.size(); ++p) {
                if (std::find(c.frozen.begin(), c.frozen.end(), p) != c.frozen.end()) continue;
                const auto& analytic = analytic_all[p];
                for (std::size_t k = 0; k < data[p].size(); ++k) {
                    const float keep = data[p][k], h = 1e-2f;
                    auto loss = [&](float v) {
                        data[p][k] = v;
                        const auto o = run_forward();
                        double s = 0;
                        for (std::size_t i = 0; i < o.size(); ++i) s += static_cast<double>(o[i]) * G[i];
                        return s;
                    };
                    const double num = (loss(keep + h) - loss(keep - h)) / (2.0 * h);
                    data[p][k] = keep;
                    const double err = std::abs(analytic[k] - num);
                    max_abs = std::max(max_abs, err);
                    max_rel = std::max(max_rel, err / (1.0 + std::abs(num)));
                }
            }
            const bool ok = max_rel < 2e-2;
            failures += !ok;
            std::cout << std::format("{:<22} {:>10.2e} {:>12.2e}  {}\n", c.label, max_abs, max_rel, ok ? "OK" : "MISMATCH");
        } catch (const std::exception& e) {
            ++failures;
            std::cout << std::format("{:<22} ERROR: {}\n", c.label, e.what());
        }
    }
    return failures;
}

int main() {
    int failures = check_backend<StdBackend>();
#ifdef MINI_WITH_TORCH
    failures += check_backend<TorchBackend>();
#endif
    std::cout << (failures ? std::format("\n{} caso/i falliti\n", failures) : std::string("\nTutti i controlli di gradiente superati\n"));
    return failures ? 1 : 0;
}
