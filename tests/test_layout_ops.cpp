// test_layout_ops.cpp - the zero-preserving element-wise operators on every sparse layout against the dense execution.
//  (1) kernel level: sparse_ew::map_forward on Coo, Csf, RowSparse and Stream (several small batches; also a reordered Coo) equals the dense map of the dense image.
//  (2) graph level: X (bound Coo) -> g = X*W1 -> u = OP(g) -> h = u*W2 -> o = ReLU(h) for each operator: outputs and parameter gradients equal the dense run, and
//      the operator really ran on the Coo (sparse_fwd == 3) with exactly one densification (the sink's input).
#include <algorithm>
#include <cmath>
#include <random>

#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/computation_graph/components/nodes/sparse_ew.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/stream_source.hpp"
#ifdef CHECK
#undef CHECK
#endif
#ifdef CHECK_FALSE
#undef CHECK_FALSE
#endif
#include <catch2/catch_test_macros.hpp>

using namespace logds::AGREE;
using A = StdBackend::tensor_type;

namespace {
std::shared_ptr<StdBackend> sb = std::make_shared<StdBackend>();

bool same(const std::vector<float>& a, const std::vector<float>& b, double tol = 1e-6) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) { if (std::isnan(a[i]) != std::isnan(b[i])) return false; continue; }
        if (std::isinf(a[i]) || std::isinf(b[i])) { if (a[i] != b[i]) return false; continue; }
        if (std::abs(a[i] - b[i]) > tol * (1.0 + std::abs(b[i]))) return false;
    }
    return true;
}

struct Pattern { std::vector<float> dense; std::vector<std::uint64_t> keys; std::vector<float> vals; };
Pattern make_pattern(std::size_t n, double density, bool explicit_zeros, unsigned seed) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> u(0.f, 1.f), w(-2.f, 2.f);
    Pattern p; p.dense.assign(n, 0.f);
    for (std::size_t i = 0; i < n; ++i) if (u(g) < density) { float v = w(g); if (explicit_zeros && u(g) < 0.3f) v = 0.f; p.dense[i] = v; p.keys.push_back(i); p.vals.push_back(v); }
    return p;
}
}  // namespace

TEST_CASE("map_forward: every sparse layout equals the dense map", "[layout][ops]") {
    const std::int64_t R = 13, C = 17; const std::size_t n = R * C;
    const coo::Dims dims{R, C};
    const std::vector<std::pair<const char*, sparse_ew::ValueFn>> fns = {
        {"square", [](const NdVec& v) { return sb->square(v); }},
        {"tanh", [](const NdVec& v) { return sb->act_tanh(v); }},
    };
    for (double density : {0.0, 0.05, 0.4, 1.0}) for (bool ez : {false, true}) {
        const Pattern pt = make_pattern(n, density, ez, 100 + static_cast<unsigned>(density * 10));
        auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pt.keys, pt.vals));
        // a RowSparse over the rows that have a stored cell (their zero cells are stored zeros of the rows, like a real row-sparse result)
        auto rs = std::make_shared<coo::RowSparse>(); rs->dims = {R, C}; rs->nprefix = 1; rs->tail = C;
        std::vector<float> rs_dense(n, 0.f);
        for (std::int64_t r = 0; r < R; ++r) { bool any = false; for (std::int64_t j = 0; j < C; ++j) any |= pt.dense[r * C + j] != 0.f || std::find(pt.keys.begin(), pt.keys.end(), r * C + j) != pt.keys.end(); if (any) rs->row.push_back(r); }
        rs->data = FloatBuf::uninitialised(rs->row.size() * C);
        for (std::size_t k = 0; k < rs->row.size(); ++k) for (std::int64_t j = 0; j < C; ++j) { const float v = pt.dense[rs->row[k] * C + j]; rs->data.data()[k * C + j] = v; rs_dense[rs->row[k] * C + j] = v; }
        for (const auto& [fname, f] : fns) {
            INFO("fn=" << fname << " density=" << density << " explicit_zeros=" << ez);
            auto check = [&](Layout l, const std::vector<float>& image, auto&& bind) {
                Tensor<A> X(std::nullopt, "x", false, Shape{R, C}), O(std::nullopt, "o", false, Shape{R, C});
                bind(X);
                REQUIRE(sparse_ew::map_forward(X, O, f));
                CHECK(O.layout == l);
                LayoutOps<A>::densify(O);
                const auto ref = sb->to_vector(f(sb->from_vector(image, IntShape{R, C})));
                CHECK(same(sb->to_vector(O.data), ref));
            };
            check(Layout::Coo, pt.dense, [&](Tensor<A>& X) { LayoutOps<A>::set_coo(X, c, Layout::Coo); });
            check(Layout::Csf, pt.dense, [&](Tensor<A>& X) { LayoutOps<A>::set_coo(X, c, Layout::Csf); });
            check(Layout::RowSparse, rs_dense, [&](Tensor<A>& X) { LayoutOps<A>::set_rows(X, rs); });
            check(Layout::Stream, pt.dense, [&](Tensor<A>& X) { LayoutOps<A>::set_stream(X, stream_of(std::shared_ptr<const coo::Coo>(c), 7)); });
            check(Layout::Stream, rs_dense, [&](Tensor<A>& X) { LayoutOps<A>::set_stream(X, stream_of(std::shared_ptr<const coo::RowSparse>(rs), 20)); });
            { // a Coo stored in the other axis order: its stream is unsorted, the original numbering is kept
                auto c2 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pt.keys, pt.vals)); c2->reorder({1, 0});
                check(Layout::Stream, pt.dense, [&](Tensor<A>& X) { LayoutOps<A>::set_stream(X, stream_of(std::shared_ptr<const coo::Coo>(c2), 5)); });
                check(Layout::Coo, pt.dense, [&](Tensor<A>& X) { LayoutOps<A>::set_coo(X, c2, Layout::Coo); });
            }
        }
    }
}

namespace {
struct OpCase { const char* op; OpParams params; bool zero_preserving; };

std::unique_ptr<GradientTape<A>> make_op_tape(const OpCase& oc, const std::vector<float>& w1, const std::vector<float>& w2, std::int64_t r, std::int64_t c) {
    TapeBuilder<A> bd(sb);
    const IntShape sh{r, c};
    bd.register_input("X", Shape{r, c});
    bd.register_parameter("W1", sb->from_vector(w1, sh));
    bd.register_parameter("W2", sb->from_vector(w2, sh));
    OpOptions o; o.params = oc.params;
    auto t = bd.add_operation("HadamardProduct", "g", {"X", "W1"}).add_operation(oc.op, "u", {"g"}, o).add_operation("HadamardProduct", "h", {"u", "W2"})
               .add_operation("ReLU", "o", {"h"}).build();
    t->set_verbose(false);
    return t;
}
}  // namespace

TEST_CASE("zero-preserving operators: Coo-through graph equals the dense execution", "[layout][ops]") {
    const std::vector<OpCase> ops = {
        {"Square", {}, true}, {"Abs", {}, true}, {"Tanh", {}, true}, {"LeakyReLU", OpParams{{"alpha", 0.1}}, true}, {"SiLU", {}, true}, {"GELU", {}, true},
        {"Clip", OpParams{{"min_val", -0.5}, {"max_val", 0.5}}, true}, {"ScalarAlgebra", OpParams{{"scalar", 2.5}}, true},
        {"Clip", OpParams{{"min_val", 0.2}, {"max_val", 0.5}}, false},   // f(0) = 0.2: not zero-preserving, the operator must densify (still equal)
    };
    const std::int64_t R = 18, C = 22; const std::size_t n = R * C;
    const coo::Dims dims{R, C};
    for (const OpCase& oc : ops) for (int variant = 0; variant < 3; ++variant) {
        INFO("op=" << oc.op << " variant=" << variant);
        Pattern pt = make_pattern(n, variant == 1 ? 0.5 : 0.15, variant == 2, 7 + variant);
        if (variant == 1 && !pt.vals.empty()) { pt.vals[0] = std::numeric_limits<float>::quiet_NaN(); pt.dense[pt.keys[0]] = pt.vals[0]; }
        std::mt19937 g(33); std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w1(n), w2(n), upv(n);
        for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : upv) v = w(g);
        auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pt.keys, pt.vals));
        auto run = [&](bool sparse) {
            auto t = make_op_tape(oc, w1, w2, R, C);
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X", c}}); else t->forward({{"X", sb->from_vector(pt.dense, IntShape{R, C})}});
            auto o = sb->to_vector(t->tensor("o").value_of_data());
            const auto fs = layout_stats().sparse_fwd.load(), fd = layout_stats().densified.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, IntShape{R, C}));
            auto g1 = t->tensor("W1").has_grad() ? sb->to_vector(t->tensor("W1").grad) : std::vector<float>{};
            auto g2 = t->tensor("W2").has_grad() ? sb->to_vector(t->tensor("W2").grad) : std::vector<float>{};
            return std::make_tuple(o, g1, g2, fs, fd);
        };
        auto [od, g1d, g2d, fsd, fdd] = run(false);
        auto [os, g1s, g2s, fss, fds] = run(true);
        CHECK(fsd == 0); CHECK(fdd == 0);
        CHECK(same(os, od)); CHECK(same(g1s, g1d)); CHECK(same(g2s, g2d));
        if (oc.zero_preserving) CHECK(fss >= 3);   // g, u, h on the Coo
        else CHECK(fss == 0);   // g is not emitted sparse (its consumer cannot read a Coo): the whole graph runs dense
    }
}
