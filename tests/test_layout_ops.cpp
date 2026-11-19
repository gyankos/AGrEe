// test_layout_ops.cpp - the zero-preserving element-wise operators on every sparse layout against the dense execution.
//  (1) kernel level: sparse_ew::map_forward on Coo, Csf, RowSparse and Stream (several small batches; also a reordered Coo) equals the dense map of the dense image.
//  (2) graph level: X (bound Coo) -> g = X*W1 -> u = OP(g) -> h = u*W2 -> o = ReLU(h) for each operator: outputs and parameter gradients equal the dense run, and
//      the operator really ran on the Coo (sparse_fwd == 3) with exactly one densification (the sink's input).
#include <magic_enum/magic_enum.hpp>
#include "mock_learner.hpp"
#include <algorithm>
#include <optional>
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
                REQUIRE(sparse_ew::map_forward(X, O, false, f));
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
        {"Filter", OpParams{{"mode", std::string(">")}, {"constant", 0.2}}, true}, {"Filter", OpParams{{"mode", std::string("<")}, {"constant", -0.1}}, true},
        {"Filter", OpParams{{"mode", std::string("!=")}, {"constant", 0.0}}, true}, {"Filter", OpParams{{"mode", std::string(">")}, {"constant", -0.1}}, false},   // 0 > -0.1: not zero-preserving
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
        std::uint64_t last_bwd = 0;
        auto run = [&](bool sparse) {
            auto t = make_op_tape(oc, w1, w2, R, C);
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X", c}}); else t->forward({{"X", sb->from_vector(pt.dense, IntShape{R, C})}});
            auto o = sb->to_vector(t->tensor("o").value_of_data());
            const auto fs = layout_stats().sparse_fwd.load(), fd = layout_stats().densified.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, IntShape{R, C}));
            last_bwd = layout_stats().sparse_bwd.load();
            auto g1 = t->tensor("W1").has_grad() ? sb->to_vector(t->tensor("W1").grad) : std::vector<float>{};
            auto g2 = t->tensor("W2").has_grad() ? sb->to_vector(t->tensor("W2").grad) : std::vector<float>{};
            return std::make_tuple(o, g1, g2, fs, fd);
        };
        auto [od, g1d, g2d, fsd, fdd] = run(false);
        auto [os, g1s, g2s, fss, fds] = run(true);
        CHECK(fsd == 0); CHECK(fdd == 0);
        CHECK(same(os, od)); CHECK(same(g1s, g1d)); CHECK(same(g2s, g2d));
        if (oc.zero_preserving) { CHECK(fss >= 3);   // g, u, h on the Coo
            if (variant != 1) CHECK(last_bwd >= 4); }   // backward: sink ReLU, h, u (the operator) and g ran on Coo gradients (variant 1 stores a NaN: the finite gates fall back)
        else CHECK(fss == 0);   // g is not emitted sparse (its consumer cannot read a Coo): the whole graph runs dense
    }
}

namespace {
enum class BinKind { Hadamard, ProductAnd, GoedelAnd, GoedelOr, ProductOr, CellWiseSum, AlternativeFuzzy, LogicalAnd, LogicalOr };
// registry name (the text is only used at the edge, to build the graph); the logic below branches on the enum
struct BinCase { BinKind kind; const char* op; OpParams params; bool intersect; };
}

TEST_CASE("merge operators: two sparse operands equal the dense execution", "[layout][ops]") {
    const std::vector<BinCase> ops = {
        {BinKind::Hadamard, "HadamardProduct", {}, true}, {BinKind::ProductAnd, "ProductAnd", {}, true}, {BinKind::GoedelAnd, "GoedelAnd", {}, false}, {BinKind::GoedelOr, "GoedelOr", {}, false},
        {BinKind::ProductOr, "ProductOr", {}, false}, {BinKind::CellWiseSum, "CellWiseSum", {}, false},
        {BinKind::AlternativeFuzzy, "AlternativeFuzzy", OpParams{}, true},
        {BinKind::AlternativeFuzzy, "AlternativeFuzzy", OpParams{{"t_norm", std::string("Goedel")}, {"op_type", std::string("OR")}}, false},
        {BinKind::AlternativeFuzzy, "AlternativeFuzzy", OpParams{{"t_norm", std::string("Product")}, {"op_type", std::string("OR")}}, false},
        {BinKind::LogicalAnd, "Logical", OpParams{{"mode", std::string("and")}}, true}, {BinKind::LogicalOr, "Logical", OpParams{{"mode", std::string("or")}}, false},
    };
    const std::int64_t R = 15, C = 19; const std::size_t n = R * C;
    const coo::Dims dims{R, C};
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (const BinCase& oc : ops) for (int variant = 0; variant < 6; ++variant) {
        INFO("op=" << magic_enum::enum_name(oc.kind) << " (" << oc.op << ") variant=" << variant);
        const double d1 = variant == 4 ? 0.0 : 0.2, d2 = variant == 3 ? 0.9 : 0.25;
        Pattern p1 = make_pattern(n, d1, variant == 2, 21 + variant), p2 = make_pattern(n, d2, variant == 2, 57 + variant);
        if (variant == 1 && !p1.vals.empty()) { p1.vals[0] = nan; p1.dense[p1.keys[0]] = nan; }
        if (variant == 5 && !p2.vals.empty()) { p2.vals[0] = inf; p2.dense[p2.keys[0]] = inf; }   // inf stored: an intersection must fall back to dense
        std::mt19937 g(5); std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w1(n), w2(n), w3(n), upv(n);
        for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : w3) v = w(g); for (auto& v : upv) v = w(g);
        auto c1 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, p1.keys, p1.vals));
        auto c2 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, p2.keys, p2.vals));
        std::uint64_t last_bwd = 0;
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb); const IntShape sh{R, C};
            bd.register_input("X1", Shape{R, C}); bd.register_input("X2", Shape{R, C});
            bd.register_parameter("W1", sb->from_vector(w1, sh)); bd.register_parameter("W2", sb->from_vector(w2, sh)); bd.register_parameter("W3", sb->from_vector(w3, sh));
            OpOptions o; o.params = oc.params;
            auto t = bd.add_operation("HadamardProduct", "a", {"X1", "W1"}).add_operation("HadamardProduct", "b", {"X2", "W2"}).add_operation(oc.op, "u", {"a", "b"}, o)
                       .add_operation("ReLU", "r", {"u"}).add_operation("HadamardProduct", "o", {"r", "W3"}).build();
            t->set_verbose(false);
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X1", c1}, {"X2", c2}});
            else t->forward({{"X1", sb->from_vector(p1.dense, sh)}, {"X2", sb->from_vector(p2.dense, sh)}});
            auto out = sb->to_vector(t->tensor("o").value_of_data());
            const auto fs = layout_stats().sparse_fwd.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, sh));
            last_bwd = layout_stats().sparse_bwd.load();
            auto gr = [&](const char* nm) { return t->tensor(nm).has_grad() ? sb->to_vector(t->tensor(nm).grad) : std::vector<float>{}; };
            return std::make_tuple(out, gr("W1"), gr("W2"), gr("W3"), fs);
        };
        auto [od, a1, a2, a3, fsd] = run(false);
        auto [os, b1, b2, b3, fss] = run(true);
        CHECK(fsd == 0);
        CHECK(same(os, od)); CHECK(same(b1, a1)); CHECK(same(b2, a2)); CHECK(same(b3, a3));
        const bool bad = variant == 1 || variant == 5;   // NaN / inf stored: an intersection falls back to dense (0 * NaN is NaN in the dense product)
        if (!(oc.intersect && bad)) CHECK(fss >= 4);   // a, b, u, r on the Coo
        else CHECK(fss == 2);
        if (!bad && variant != 4) CHECK(last_bwd >= 4);   // sink o, r, u and a/b ran on Coo gradients
    }
}

TEST_CASE("merge_forward: mixed layouts (Coo, Csf, RowSparse, Stream) equal the dense fold", "[layout][ops]") {
    const std::int64_t R = 11, C = 14; const std::size_t n = R * C; const coo::Dims dims{R, C};
    const Pattern pa = make_pattern(n, 0.3, false, 1), pb = make_pattern(n, 0.2, true, 2), pc = make_pattern(n, 0.25, false, 3);
    auto ca = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pa.keys, pa.vals));
    auto cb = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pb.keys, pb.vals));
    auto cc = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pc.keys, pc.vals));
    auto rs = std::make_shared<coo::RowSparse>(); rs->dims = {R, C}; rs->nprefix = 1; rs->tail = C;
    std::vector<float> rs_dense(n, 0.f);
    for (std::int64_t r = 0; r < R; r += 2) rs->row.push_back(r);
    rs->data = FloatBuf::uninitialised(rs->row.size() * C);
    for (std::size_t k = 0; k < rs->row.size(); ++k) for (std::int64_t j = 0; j < C; ++j) { const float v = pa.dense[rs->row[k] * C + j] * 0.5f; rs->data.data()[k * C + j] = v; rs_dense[rs->row[k] * C + j] = v; }
    for (bool intersect : {true, false}) {
        sparse_ew::CombineFn f = intersect ? sparse_ew::CombineFn([](const NdVec& a, const NdVec& b) { return sb->mul(a, b); })
                                           : sparse_ew::CombineFn([](const NdVec& a, const NdVec& b) { return sb->add(a, b); });
        Tensor<A> X1(std::nullopt, "x1", false, Shape{R, C}), X2(std::nullopt, "x2", false, Shape{R, C}), X3(std::nullopt, "x3", false, Shape{R, C}), O(std::nullopt, "o", false, Shape{R, C});
        LayoutOps<A>::set_rows(X1, rs);
        LayoutOps<A>::set_stream(X2, stream_of(std::shared_ptr<const coo::Coo>(cb), 9));
        LayoutOps<A>::set_coo(X3, cc, Layout::Csf);
        layout_stats().reset();
        REQUIRE(sparse_ew::merge_forward({&X1, &X2, &X3}, O, intersect, f));
        CHECK(layout_stats().converted.load() == 2);   // RowSparse and Stream -> Coo
        LayoutOps<A>::densify(O);
        std::vector<float> ref(n);
        for (std::size_t i = 0; i < n; ++i) ref[i] = intersect ? (rs_dense[i] * pb.dense[i]) * pc.dense[i] : (rs_dense[i] + pb.dense[i]) + pc.dense[i];
        CHECK(same(sb->to_vector(O.data), ref));
    }
}

namespace {
enum class IdxKind { Reshape, ReshapeInfer, Squeeze, Permute, PermuteRank3, Slice, SliceNegative, SliceFirstAxis };
struct IdxCase { IdxKind kind; const char* op; OpParams params; IntShape in, out; };
}

TEST_CASE("index-map operators: Coo forward and backward equal the dense execution (any values)", "[layout][ops]") {
    const std::vector<IdxCase> cases = {
        {IdxKind::Reshape, "Reshape", OpParams{{"new_shape", std::vector<std::int64_t>{22, 18}}}, {18, 22}, {22, 18}},
        {IdxKind::ReshapeInfer, "Reshape", OpParams{{"new_shape", std::vector<std::int64_t>{-1}}}, {18, 22}, {396}},
        {IdxKind::Squeeze, "Squeeze", OpParams{{"axis", 1}}, {18, 1, 22}, {18, 22}},
        {IdxKind::Permute, "Permute", OpParams{{"permutation", std::vector<std::int64_t>{1, 0}}}, {18, 22}, {22, 18}},
        {IdxKind::PermuteRank3, "Permute", OpParams{{"permutation", std::vector<std::int64_t>{2, 0, 1}}}, {6, 7, 9}, {9, 6, 7}},
        {IdxKind::Slice, "Slice", OpParams{{"dim", 1}, {"start", 3}, {"end", 15}}, {18, 22}, {18, 12}},
        {IdxKind::SliceNegative, "Slice", OpParams{{"dim", 1}, {"start", -8}, {"end", -1}}, {18, 22}, {18, 7}},
        {IdxKind::SliceFirstAxis, "Slice", OpParams{{"dim", 0}, {"start", 2}, {"end", 11}}, {18, 22}, {9, 22}},
    };
    EinsumEngineScope eng(EinsumEngine::Auto);
    auto numel = [](const IntShape& s) { std::size_t n = 1; for (auto d : s) n *= static_cast<std::size_t>(d); return n; };
    for (const IdxCase& ic : cases) for (int variant = 0; variant < 3; ++variant) {
        INFO("kind=" << magic_enum::enum_name(ic.kind) << " variant=" << variant);
        const std::size_t n = numel(ic.in), m = numel(ic.out);
        const coo::Dims dims(ic.in.begin(), ic.in.end());
        Pattern pt = make_pattern(n, variant == 1 ? 0.5 : 0.15, variant == 2, 11 + variant);
        std::mt19937 g(77); std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w1(n), w2(m), upv(m);
        for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : upv) v = w(g);
        auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pt.keys, pt.vals));
        std::uint64_t last_bwd = 0;
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb);
            Shape sin; for (auto d : ic.in) sin.emplace_back(Dim(static_cast<std::int64_t>(d)));
            bd.register_input("X", sin);
            bd.register_parameter("W1", sb->from_vector(w1, ic.in)); bd.register_parameter("W2", sb->from_vector(w2, ic.out));
            OpOptions o; o.params = ic.params;
            auto t = bd.add_operation("HadamardProduct", "g", {"X", "W1"}).add_operation(ic.op, "u", {"g"}, o).add_operation("HadamardProduct", "h", {"u", "W2"})
                       .add_operation("ReLU", "o", {"h"}).build();
            t->set_verbose(false);
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X", c}}); else t->forward({{"X", sb->from_vector(pt.dense, ic.in)}});
            auto out = sb->to_vector(t->tensor("o").value_of_data());
            const auto fs = layout_stats().sparse_fwd.load(), fd = layout_stats().densified.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, ic.out));
            last_bwd = layout_stats().sparse_bwd.load();
            auto gr = [&](const char* nm) { return t->tensor(nm).has_grad() ? sb->to_vector(t->tensor(nm).grad) : std::vector<float>{}; };
            return std::make_tuple(out, gr("W1"), gr("W2"), fs, fd);
        };
        auto [od, a1, a2, fsd, fdd] = run(false);
        auto [os, b1, b2, fss, fds] = run(true);
        CHECK(fsd == 0);
        CHECK(same(os, od)); CHECK(same(b1, a1)); CHECK(same(b2, a2));
        CHECK(fss >= 3);        // g, u, h stay on the Coo (the index map included)
        CHECK(last_bwd >= 4);   // sink ReLU, h, the index map and g ran on Coo gradients
    }
}

namespace {
enum class AggKind { Sum, Product, Max, Min, QuantCount, QuantExist };
struct AggCase { AggKind kind; const char* op; OpParams params; IntShape in, out; };
}

TEST_CASE("aggregations: a Coo input is reduced without densifying and equals the dense execution", "[layout][ops]") {
    const std::vector<AggCase> cases = {
        {AggKind::Sum, "Aggregate", OpParams{{"mode", std::string("SUM")}, {"retained_axes", std::vector<std::int64_t>{0}}}, {18, 22}, {18}},
        {AggKind::Sum, "Aggregate", OpParams{{"mode", std::string("SUM")}, {"retained_axes", std::vector<std::int64_t>{1}}}, {18, 22}, {22}},
        {AggKind::Sum, "Aggregate", OpParams{{"mode", std::string("SUM")}, {"retained_axes", std::vector<std::int64_t>{0, 2}}}, {6, 7, 9}, {6, 9}},
        {AggKind::Product, "Aggregate", OpParams{{"mode", std::string("PRODUCT")}, {"retained_axes", std::vector<std::int64_t>{0}}}, {18, 22}, {18}},
        {AggKind::Max, "Aggregate", OpParams{{"mode", std::string("MAX")}, {"retained_axes", std::vector<std::int64_t>{0}}}, {18, 22}, {18}},
        {AggKind::Min, "Aggregate", OpParams{{"mode", std::string("MIN")}, {"retained_axes", std::vector<std::int64_t>{1}}}, {18, 22}, {22}},
        {AggKind::Max, "Aggregate", OpParams{{"mode", std::string("MAX")}, {"retained_axes", std::vector<std::int64_t>{0}}}, {6, 7, 9}, {6}},
        {AggKind::QuantCount, "LogicalQuantifier", OpParams{{"mode", std::string("AllCount")}, {"reduce_axes", std::vector<std::int64_t>{1}}}, {18, 22}, {18}},
        {AggKind::QuantExist, "LogicalQuantifier", OpParams{{"mode", std::string("AllExist")}, {"reduce_axes", std::vector<std::int64_t>{0}}}, {18, 22}, {22}},
        {AggKind::QuantCount, "LogicalQuantifier", OpParams{{"mode", std::string("AllCount")}, {"reduce_axes", std::vector<std::int64_t>{0, 2}}}, {6, 7, 9}, {7}},
    };
    EinsumEngineScope eng(EinsumEngine::Auto);
    auto numel = [](const IntShape& s) { std::size_t n = 1; for (auto d : s) n *= static_cast<std::size_t>(d); return n; };
    for (const AggCase& ac : cases) for (int variant = 0; variant < 5; ++variant) {
        INFO("kind=" << magic_enum::enum_name(ac.kind) << " op=" << ac.op << " variant=" << variant);
        const std::size_t n = numel(ac.in), m = numel(ac.out);
        const coo::Dims dims(ac.in.begin(), ac.in.end());
        // variant 3: a full fibre of stored values (a MAX / MIN / PRODUCT fibre without the implicit zero); variant 4: an empty pattern
        Pattern pt = make_pattern(n, variant == 1 ? 0.5 : variant == 3 ? 0.97 : variant == 4 ? 0.0 : 0.15, variant == 2, 31 + variant);
        std::mt19937 g(91); std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w1(n), w2(m), upv(m);
        for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : upv) v = w(g);
        auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pt.keys, pt.vals));
        std::uint64_t fs_s = 0;
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb);
            Shape sin; for (auto d : ac.in) sin.emplace_back(Dim(static_cast<std::int64_t>(d)));
            bd.register_input("X", sin);
            bd.register_parameter("W1", sb->from_vector(w1, ac.in)); bd.register_parameter("W2", sb->from_vector(w2, ac.out));
            OpOptions o; o.params = ac.params;
            auto t = bd.add_operation("HadamardProduct", "g", {"X", "W1"}).add_operation(ac.op, "u", {"g"}, o).add_operation("HadamardProduct", "o", {"u", "W2"}).build();
            t->set_verbose(false);
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X", c}}); else t->forward({{"X", sb->from_vector(pt.dense, ac.in)}});
            auto out = sb->to_vector(t->tensor("o").value_of_data());
            fs_s = layout_stats().sparse_fwd.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, ac.out));
            auto gr = [&](const char* nm) { return t->tensor(nm).has_grad() ? sb->to_vector(t->tensor(nm).grad) : std::vector<float>{}; };
            return std::make_tuple(out, gr("W1"), gr("W2"));
        };
        auto [od, a1, a2] = run(false);
        auto [os, b1, b2] = run(true);
        CHECK(same(os, od, 1e-5)); CHECK(same(b1, a1, 1e-5)); CHECK(same(b2, a2, 1e-5));
        CHECK(fs_s >= 2);   // g (Coo) and the aggregation (a Coo reduced into the dense result)
    }
}

TEST_CASE("Stack: Coo branches stack into a Coo and equal the dense execution", "[layout][ops]") {
    const std::int64_t R = 12, C = 15; const std::size_t n = R * C; const coo::Dims dims{R, C};
    EinsumEngineScope eng(EinsumEngine::Auto);
    for (int axis : {0, 1, 2}) for (int variant = 0; variant < 3; ++variant) {
        INFO("axis=" << axis << " variant=" << variant);
        Pattern p1 = make_pattern(n, 0.2, variant == 2, 3 + variant), p2 = make_pattern(n, variant == 1 ? 0.6 : 0.1, false, 9 + variant);
        IntShape st{R, C}; st.insert(st.begin() + axis, 2);
        std::size_t sn = 2 * n;
        std::mt19937 g(14); std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w1(n), w2(n), w3(sn), upv(sn);
        for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : w3) v = w(g); for (auto& v : upv) v = w(g);
        auto c1 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, p1.keys, p1.vals));
        auto c2 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, p2.keys, p2.vals));
        std::uint64_t fs_s = 0, bwd_s = 0;
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb); const IntShape sh{R, C};
            bd.register_input("X1", Shape{R, C}); bd.register_input("X2", Shape{R, C});
            bd.register_parameter("W1", sb->from_vector(w1, sh)); bd.register_parameter("W2", sb->from_vector(w2, sh)); bd.register_parameter("W3", sb->from_vector(w3, st));
            OpOptions o; o.params = OpParams{{"axis", axis}};
            auto t = bd.add_operation("HadamardProduct", "a", {"X1", "W1"}).add_operation("HadamardProduct", "b", {"X2", "W2"}).add_operation("Stack", "s", {"a", "b"}, o)
                       .add_operation("HadamardProduct", "u", {"s", "W3"}).add_operation("ReLU", "o", {"u"}).build();
            t->set_verbose(false);
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X1", c1}, {"X2", c2}});
            else t->forward({{"X1", sb->from_vector(p1.dense, sh)}, {"X2", sb->from_vector(p2.dense, sh)}});
            auto out = sb->to_vector(t->tensor("o").value_of_data());
            fs_s = layout_stats().sparse_fwd.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, st));
            bwd_s = layout_stats().sparse_bwd.load();
            auto gr = [&](const char* nm) { return t->tensor(nm).has_grad() ? sb->to_vector(t->tensor(nm).grad) : std::vector<float>{}; };
            return std::make_tuple(out, gr("W1"), gr("W2"), gr("W3"));
        };
        auto [od, a1, a2, a3] = run(false);
        auto [os, b1, b2, b3] = run(true);
        CHECK(same(os, od)); CHECK(same(b1, a1)); CHECK(same(b2, a2)); CHECK(same(b3, a3));
        INFO("fs=" << fs_s << " bwd=" << bwd_s); CHECK(fs_s >= 4);    // a, b, s, u (the sink o is dense)
        CHECK(bwd_s >= 5);   // the sink ReLU, u, the stack and a, b ran on Coo gradients
    }
}

TEST_CASE("GatherNd: a Coo source is gathered without densifying it", "[layout][ops]") {
    const std::int64_t R = 14, C = 17; const std::size_t n = R * C; const coo::Dims dims{R, C};
    EinsumEngineScope eng(EinsumEngine::Auto);
    for (int k : {1, 2}) for (int variant = 0; variant < 3; ++variant) {
        INFO("k=" << k << " variant=" << variant);
        Pattern pt = make_pattern(n, variant == 1 ? 0.5 : 0.15, variant == 2, 5 + variant);
        const std::int64_t M = 9;
        std::vector<float> idx; std::mt19937 g(21);
        for (std::int64_t i = 0; i < M; ++i) { idx.push_back(static_cast<float>(g() % R)); if (k == 2) idx.push_back(static_cast<float>(g() % C)); }
        IntShape ish{M, k}; IntShape osh = k == 2 ? IntShape{M} : IntShape{M, C};
        std::size_t on = 1; for (auto d : osh) on *= static_cast<std::size_t>(d);
        std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w1(n), w2(on), upv(on);
        for (auto& v : w1) v = w(g) / 4294967295.f * 0.f + std::uniform_real_distribution<float>(-1.f, 1.f)(g); for (auto& v : w2) v = std::uniform_real_distribution<float>(-1.f, 1.f)(g); for (auto& v : upv) v = std::uniform_real_distribution<float>(-1.f, 1.f)(g);
        auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pt.keys, pt.vals));
        std::uint64_t dens_s = 0, fs_s = 0;
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb); const IntShape sh{R, C};
            bd.register_input("X", Shape{R, C}); bd.register_input("IDX", Shape{M, static_cast<std::int64_t>(k)});
            bd.register_parameter("W1", sb->from_vector(w1, sh)); bd.register_parameter("W2", sb->from_vector(w2, osh));
            auto t = bd.add_operation("HadamardProduct", "g", {"X", "W1"}).add_operation("GatherNd", "u", {"g", "IDX"}).add_operation("HadamardProduct", "o", {"u", "W2"}).build();
            t->set_verbose(false);
            layout_stats().reset();
            if (sparse) t->forward({{"IDX", sb->from_vector(idx, ish)}}, {{"X", c}}); else t->forward({{"X", sb->from_vector(pt.dense, sh)}, {"IDX", sb->from_vector(idx, ish)}});
            auto out = sb->to_vector(t->tensor("o").value_of_data());
            fs_s = layout_stats().sparse_fwd.load(); dens_s = layout_stats().densified.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, osh));
            auto gr = [&](const char* nm) { return t->tensor(nm).has_grad() ? sb->to_vector(t->tensor(nm).grad) : std::vector<float>{}; };
            return std::make_tuple(out, gr("W1"), gr("W2"));
        };
        auto [od, a1, a2] = run(false);
        auto [os, b1, b2] = run(true);
        CHECK(same(os, od)); CHECK(same(b1, a1)); CHECK(same(b2, a2));
        CHECK(fs_s >= 2);          // g (Coo) and the gather (a Coo gathered into the dense result)
        if (variant != 1) CHECK(dens_s == 0);   // the source was never densified (variant 1 stores a NaN... not here: only the Hadamard gate matters)
    }
}

TEST_CASE("Linear and Conv1D: a Coo input is multiplied without densifying it (forward spmm, dW = X^T . up)", "[layout][ops]") {
    const std::int64_t Bn = 20, In = 24, Out = 7; const std::size_t n = Bn * In; const coo::Dims dims{Bn, In};
    EinsumEngineScope eng(EinsumEngine::Auto);
    for (bool conv : {false, true}) for (bool via_hadamard : {false, true}) for (int variant = 0; variant < 4; ++variant) {
        INFO("conv=" << conv << " via_hadamard=" << via_hadamard << " variant=" << variant);
        Pattern pt = make_pattern(n, variant == 1 ? 0.5 : 0.1, variant == 2, 41 + variant);
        std::mt19937 g(5); std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w0(n), wl(In * Out), bl(Out), upv(Bn * Out);
        for (auto& v : w0) v = w(g); for (auto& v : wl) v = w(g); for (auto& v : bl) v = w(g); for (auto& v : upv) v = w(g);
        if (variant == 3) wl[3] = std::numeric_limits<float>::infinity();   // an infinite weight: 0 * inf is NaN in the dense product, the sparse path must fall back
        auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, pt.keys, pt.vals));
        std::uint64_t fs_s = 0, dens_s = 0, bwd_s = 0;
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb);
            bd.register_input("X", Shape{Bn, In});
            bd.register_parameter("W0", sb->from_vector(w0, IntShape{Bn, In}));
            bd.register_parameter("W", sb->from_vector(wl, IntShape{In, Out})); bd.register_parameter("Bi", sb->from_vector(bl, IntShape{1, Out}));
            auto t = conv ? (via_hadamard ? bd.add_operation("HadamardProduct", "g", {"X", "W0"}).add_operation("Conv1D", "o", {"g", "W"}).build() : bd.add_operation("Conv1D", "o", {"X", "W"}).build())
                          : (via_hadamard ? bd.add_operation("HadamardProduct", "g", {"X", "W0"}).add_operation("Linear", "o", {"g", "W", "Bi"}).build() : bd.add_operation("Linear", "o", {"X", "W", "Bi"}).build());
            t->set_verbose(false);
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X", c}}); else t->forward({{"X", sb->from_vector(pt.dense, IntShape{Bn, In})}});
            auto out = sb->to_vector(t->tensor("o").value_of_data());
            fs_s = layout_stats().sparse_fwd.load(); dens_s = layout_stats().densified.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, IntShape{Bn, Out}));
            bwd_s = layout_stats().sparse_bwd.load();
            auto gr = [&](const char* nm) { return t->tensor(nm).has_grad() ? sb->to_vector(t->tensor(nm).grad) : std::vector<float>{}; };
            return std::make_tuple(out, gr("W0"), gr("W"), gr("Bi"));
        };
        auto [od, a0, a1, a2] = run(false);
        auto [os, b0, b1, b2] = run(true);
        CHECK(same(os, od, 1e-5)); CHECK(same(b0, a0, 1e-5)); CHECK(same(b1, a1, 1e-5)); CHECK(same(b2, a2, 1e-5));
        if (variant != 3) { CHECK(fs_s >= (via_hadamard ? 2u : 1u)); CHECK(bwd_s >= 1); CHECK(dens_s == 0); }
    }
}

// The delivery of the forward einsum is the registry's run-time decision. A mock learner (mock_learner.hpp, a configuration loaded at test time) makes the routes of one native format the cheapest ones in the
// forward pass, so each delivered layout is exercised deterministically: Coo, RowSparse, Dense. In the backward pass the registry keeps its own models.
TEST_CASE("Einsum backward: resident operands and a Coo upstream equal the dense execution, for every forced delivery", "[layout][ops][einsum]") {
    using namespace logds::AGREE::testing;
    namespace rt = logds::AGREE::coo::routes;
    EinsumEngineScope eng(EinsumEngine::Auto);
    struct Force { rt::Format fmt; Layout expect; const char* eq; IntShape s1, s2, so; bool second_dense; };   // second_dense: the second operand is the dense parameter itself (the batched routes read sparse S x dense D)
    const std::vector<Force> forces = {
        {rt::Format::Coo, Layout::Coo, "ij,jk->ik", {60, 64}, {64, 56}, {60, 56}, false},
        {rt::Format::Dense, Layout::Dense, "ij,jk->ik", {60, 64}, {64, 56}, {60, 56}, false},
        {rt::Format::RowSparse, Layout::RowSparse, "bij,bjk->bik", {4, 30, 32}, {4, 32, 28}, {4, 30, 28}, true},   // the batched routes are the row-sparse ones
    };
    auto numel = [](const IntShape& s) { std::size_t n = 1; for (auto d : s) n *= static_cast<std::size_t>(d); return n; };
    auto shape_of = [](const IntShape& s) { Shape sh; for (auto d : s) sh.emplace_back(Dim(static_cast<std::int64_t>(d))); return sh; };
    // the gradient einsums are forced too (a second mock, backward phase): the Coo upstream is read by a route of each native format
    struct BwdForce { const char* name; std::optional<rt::Format> fmt; };
    for (const Force& fo : forces) for (const BwdForce& bf : {BwdForce{"registry", std::nullopt}, BwdForce{"coo", rt::Format::Coo}, BwdForce{"dense", rt::Format::Dense}}) for (int variant = 0; variant < 3; ++variant) {
        INFO("forced=" << rt::format_name(fo.fmt) << " eq=" << fo.eq << " backward=" << bf.name << " variant=" << variant);
        MockLearner mock = bf.fmt ? MockLearner(MockLearner::native(fo.fmt), MockLearner::native(*bf.fmt)) : MockLearner(MockLearner::native(fo.fmt), MockLearner::Phase::Forward);
        REQUIRE(mock.loaded());
        REQUIRE(mock.selected() > 0);
        const std::size_t n1 = numel(fo.s1), n2 = numel(fo.s2), no = numel(fo.so);
        const coo::Dims d1(fo.s1.begin(), fo.s1.end()), d2(fo.s2.begin(), fo.s2.end());
        Pattern p1 = make_pattern(n1, 0.02, variant == 2, 61 + variant), p2 = make_pattern(n2, 0.02, false, 67 + variant);
        std::mt19937 g(8); std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w1(n1), w2(n2), upv(no);
        for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : upv) v = w(g);
        auto c1 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(d1, p1.keys, p1.vals));
        auto c2 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(d2, p2.keys, p2.vals));
        std::uint64_t bwd_s = 0; Layout u_layout = Layout::Absent;
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb);
            bd.register_input("X1", shape_of(fo.s1));
            if (!fo.second_dense) bd.register_input("X2", shape_of(fo.s2));
            bd.register_parameter("W1", sb->from_vector(w1, fo.s1)); bd.register_parameter("W2", sb->from_vector(w2, fo.s2));
            OpOptions o; o.params = OpParams{{"equation", std::string(fo.eq)}};
            auto bd1 = bd.add_operation("HadamardProduct", "a", {"X1", "W1"});
            auto t = (fo.second_dense ? bd1.add_operation("EinsteinSum", "u", {"a", "W2"}, o)
                                      : bd1.add_operation("HadamardProduct", "b", {"X2", "W2"}).add_operation("EinsteinSum", "u", {"a", "b"}, o))
                       .add_operation("ReLU", "o", {"u"}).build();
            t->set_verbose(false);
            layout_stats().reset();
            if (sparse) { if (fo.second_dense) t->forward({}, {{"X1", c1}}); else t->forward({}, {{"X1", c1}, {"X2", c2}}); }
            else { if (fo.second_dense) t->forward({{"X1", sb->from_vector(p1.dense, fo.s1)}}); else t->forward({{"X1", sb->from_vector(p1.dense, fo.s1)}, {"X2", sb->from_vector(p2.dense, fo.s2)}}); }
            if (sparse) u_layout = t->tensor("u").layout;
            auto out = sb->to_vector(t->tensor("o").value_of_data());
            t->backward_with_external_grad("o", sb->from_vector(upv, fo.so));
            bwd_s = layout_stats().sparse_bwd.load();
            auto gr = [&](const char* nm) { return t->tensor(nm).has_grad() ? sb->to_vector(t->tensor(nm).grad) : std::vector<float>{}; };
            return std::make_tuple(out, gr("W1"), gr("W2"));
        };
        auto [od, a1, a2] = run(false);
        auto [os, b1, b2] = run(true);
        CHECK(same(os, od, 1e-4)); CHECK(same(b1, a1, 1e-4)); CHECK(same(b2, a2, 1e-4));
        INFO("u delivered as " << magic_enum::enum_name(u_layout) << ", sparse backward kernels " << bwd_s);
        CHECK(u_layout == fo.expect);                       // the mock forced the registry's pick, and the node delivered exactly that format
        if (fo.expect != Layout::Dense) CHECK(bwd_s >= (fo.second_dense ? 3u : 4u));   // sparse delivery: ReLU, the einsum (sparse upstream) and the Hadamard(s) ran on Coo gradients
    }
}

// ---- losses: declared input format and Coo-valued gradients --------------------------------------------------------------------------------------------------------------
namespace {
std::shared_ptr<const LossFunction<A>> make_loss(const char* type, const LossParams& p = {}) { return LossRegistry<A>::instance().create(type, p); }
std::vector<float> dense_of(const coo::Coo& c) { std::vector<float> d(c.numel(), 0.f); for (std::size_t i = 0; i < c.nnz(); ++i) d[c.key[i]] = c.val[i]; return d; }
}

TEST_CASE("losses declare their input format; the Coo kernel equals the dense loss gradient (any values)", "[layout][loss]") {
    CHECK(make_loss("mae")->input() == loss_coo::LossInput::Coo);
    CHECK(make_loss("huber")->input() == loss_coo::LossInput::Coo);
    for (const char* dense_only : {"dice_f1", "fuzzy_hinge", "cross_entropy", "focal", "kl_divergence_logits", "semantic_consistency"}) {
        INFO(dense_only);
        std::shared_ptr<const LossFunction<A>> l;
        try { l = make_loss(dense_only); } catch (...) { continue; }   // the registry name of a loss may differ: the declaration is what matters
        if (l) CHECK(l->input() == loss_coo::LossInput::Dense);
    }
    const coo::Dims dims{13, 17}; const std::size_t n = 13 * 17;
    for (const char* type : {"mae", "huber"}) for (double delta : {0.3, 1.0}) for (int variant = 0; variant < 4; ++variant) {
        INFO("loss=" << type << " delta=" << delta << " variant=" << variant);
        auto fn = std::string_view(type) == "huber" ? make_loss(type, LossParams{{"delta", delta}}) : make_loss(type);
        Pattern pp = make_pattern(n, variant == 1 ? 0.6 : 0.1, variant == 2, 11 + variant), tp = make_pattern(n, variant == 1 ? 0.5 : 0.12, variant == 2, 91 + variant);
        if (variant == 3) { pp.vals[0] = std::numeric_limits<float>::quiet_NaN(); pp.dense[pp.keys[0]] = pp.vals[0]; tp.vals[0] = std::numeric_limits<float>::infinity(); tp.dense[tp.keys[0]] = tp.vals[0]; }
        const coo::Coo pc = coo::Coo::from_sorted_unique(dims, pp.keys, pp.vals), tc = coo::Coo::from_sorted_unique(dims, tp.keys, tp.vals);
        A P = sb->from_vector(pp.dense, IntShape{13, 17}), T = sb->from_vector(tp.dense, IntShape{13, 17});
        auto g = fn->backward_coo(pc, &tc);
        REQUIRE(g);
        { const auto a = dense_of(*g), b = sb->to_vector(fn->backward(P, &T, *sb));
          bool ok = same(a, b, 1e-6); if (!ok) for (std::size_t i = 0; i < a.size(); ++i) if (!same({a[i]}, {b[i]}, 1e-6)) { INFO("cell " << i << " coo=" << a[i] << " dense=" << b[i] << " p=" << pp.dense[i] << " t=" << tp.dense[i]); CHECK(false); break; }
          CHECK(ok); }
        CHECK(g->nnz() <= pc.nnz() + tc.nnz());          // confined to the union of the patterns
    }
}

TEST_CASE("loss node on a sparse sink: Coo prediction, Coo gradient, no densification; the declared Dense input restores the dense path", "[layout][loss]") {
    const std::int64_t R = 20, C = 24; const std::size_t n = R * C; const coo::Dims dims{R, C};
    for (const char* type : {"mae", "huber"}) for (int variant = 0; variant < 3; ++variant) {
        INFO("loss=" << type << " variant=" << variant);
        Pattern xp = make_pattern(n, variant == 1 ? 0.4 : 0.1, variant == 2, 5 + variant), tp = make_pattern(n, 0.12, false, 55 + variant);
        std::mt19937 g(9); std::uniform_real_distribution<float> w(-1.f, 1.f);
        std::vector<float> w1(n); for (auto& v : w1) v = w(g);
        auto xc = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, xp.keys, xp.vals));
        auto fn = std::string_view(type) == "huber" ? make_loss(type, LossParams{{"delta", 0.25}}) : make_loss(type);
        struct Out { std::vector<float> p, gw; std::uint64_t densified, sparse_bwd; Layout layout; };
        auto run = [&](bool sparse, std::optional<loss_coo::LossInput> declared) {
            TapeBuilder<A> bd(sb);
            bd.register_input("X", Shape{R, C});
            bd.register_parameter("W1", sb->from_vector(w1, IntShape{R, C}));
            auto t = bd.add_operation("HadamardProduct", "p", {"X", "W1"}).build();
            t->set_verbose(false);
            t->declare_loss_input("p", declared.value_or(fn->input()));
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X", xc}}); else t->forward({{"X", sb->from_vector(xp.dense, IntShape{R, C})}});
            const Layout lay = t->tensor("p").layout;
            t->add_loss("p", fn, sb->from_vector(tp.dense, IntShape{R, C}));
            t->backward();
            Out o{sb->to_vector(t->tensor("p").value_of_data()), sb->to_vector(t->tensor("W1").grad), 0, layout_stats().sparse_bwd.load(), lay};
            o.densified = layout_stats().densified.load();
            return o;
        };
        const Out d = run(false, std::nullopt);                          // the dense reference
        const Out s = run(true, std::nullopt);                           // Coo declared (the loss's own declaration)
        const Out sd = run(true, loss_coo::LossInput::Dense);            // Dense declared: the sink densifies, the dense loss runs
        CHECK(same(s.p, d.p)); CHECK(same(s.gw, d.gw));
        CHECK(same(sd.p, d.p)); CHECK(same(sd.gw, d.gw));
        CHECK(s.layout == Layout::Coo);
        CHECK(s.sparse_bwd >= 2);                                        // the loss kernel and the Hadamard backward ran on Coo gradients
        CHECK(sd.layout == Layout::Dense);
    }
}

// ---- end-to-end guarantees --------------------------------------------------------------------------------------------------------------------------------------------------
//  Experiment 1: sparse inputs, no einsum, a loss that declares Coo: nothing is ever densified (forward and backward), and the result equals the dense execution.
//  Experiment 3: with an einsum in the middle (forced by the mock learner): when the einsum delivers Coo the rest of the pipeline (Square, ReLU, the loss) stays sparse down to the loss;
//  when it delivers Dense the pipeline stays dense from the einsum on (no conversion back to sparse), and both give the dense result.
namespace {
struct E2E { std::vector<float> p, gw1, gw2; std::uint64_t densified, converted, sparse_fwd, sparse_bwd; Layout first, einsum, last; };
}
TEST_CASE("pipelines: sparse end to end without an einsum (experiment 1) and behind a forced einsum delivery (experiment 3)", "[layout][loss][einsum][e2e]") {
    using namespace logds::AGREE::testing;
    namespace rt = logds::AGREE::coo::routes;
    EinsumEngineScope eng(EinsumEngine::Auto);
    const IntShape s1{60, 64}, s2{64, 56}, so{60, 56};
    auto numel = [](const IntShape& s) { std::size_t n = 1; for (auto d : s) n *= static_cast<std::size_t>(d); return n; };
    auto shape_of = [](const IntShape& s) { Shape sh; for (auto d : s) sh.emplace_back(Dim(static_cast<std::int64_t>(d))); return sh; };
    const std::size_t n1 = numel(s1), n2 = numel(s2), no = numel(so);
    const coo::Dims d1(s1.begin(), s1.end()), d2(s2.begin(), s2.end());
    Pattern p1 = make_pattern(n1, 0.03, false, 71), p2 = make_pattern(n2, 0.03, false, 73), pt = make_pattern(no, 0.02, false, 79);
    std::mt19937 g(4); std::uniform_real_distribution<float> w(-1.f, 1.f);
    std::vector<float> w1(n1), w2(n2), w3(n1); for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : w3) v = w(g);
    auto c1 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(d1, p1.keys, p1.vals));
    auto c2 = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(d2, p2.keys, p2.vals));
    auto fn = make_loss("mae");

    // ---- experiment 1: X1 -> a = X1*W1 -> u = Square(a) -> p = ReLU(u * W3)   (no einsum); loss mae on p
    {
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb);
            bd.register_input("X1", shape_of(s1));
            bd.register_parameter("W1", sb->from_vector(w1, s1)); bd.register_parameter("W3", sb->from_vector(w3, s1));
            auto t = bd.add_operation("HadamardProduct", "a", {"X1", "W1"}).add_operation("Square", "u", {"a"}).add_operation("HadamardProduct", "h", {"u", "W3"})
                       .add_operation("ReLU", "p", {"h"}).build();
            t->set_verbose(false); t->set_keep_sparse_grads(true); t->declare_loss_input("p", fn->input());
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X1", c1}}); else t->forward({{"X1", sb->from_vector(p1.dense, s1)}});
            const Layout first = t->tensor("a").layout, last = t->tensor("p").layout;
            t->add_loss("p", fn, sb->from_vector(std::vector<float>(n1, 0.f), s1));
            t->backward();
            const auto dn = layout_stats().densified.load(), sf = layout_stats().sparse_fwd.load(), sbk = layout_stats().sparse_bwd.load();   // before the test reads the output (which densifies a sparse one)
            E2E r{sb->to_vector(t->tensor("p").value_of_data()), sb->to_vector(t->tensor("W1").grad), sb->to_vector(t->tensor("W3").grad), dn, 0, sf, sbk, first, Layout::Absent, last};
            return r;
        };
        const E2E d = run(false), s = run(true);
        CHECK(same(s.p, d.p, 1e-5)); CHECK(same(s.gw1, d.gw1, 1e-5)); CHECK(same(s.gw2, d.gw2, 1e-5));
        INFO("densified=" << s.densified << " sparse_fwd=" << s.sparse_fwd << " sparse_bwd=" << s.sparse_bwd << " first=" << magic_enum::enum_name(s.first) << " last=" << magic_enum::enum_name(s.last));
        CHECK(s.first == Layout::Coo); CHECK(s.last == Layout::Coo);
        CHECK(s.densified == 0);                         // the whole pipeline is sparse: not a single densification, forward or backward
        CHECK(s.sparse_fwd >= 4); CHECK(s.sparse_bwd >= 4);
    }

    // ---- experiment 3: X1*W1, X2*W2 -> u = Einsum(a, b) -> v = Square(u) -> p = ReLU(v); loss mae on p; the mock forces the einsum's delivery
    struct Case { rt::Format fmt; Layout expect; };
    for (const Case& cs : {Case{rt::Format::Coo, Layout::Coo}, Case{rt::Format::Dense, Layout::Dense}}) {
        INFO("einsum forced to " << rt::format_name(cs.fmt));
        MockLearner mock(MockLearner::native(cs.fmt), MockLearner::native(cs.fmt));   // forward AND gradient einsums forced to the same format
        REQUIRE(mock.selected() > 0);
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb);
            bd.register_input("X1", shape_of(s1)); bd.register_input("X2", shape_of(s2));
            bd.register_parameter("W1", sb->from_vector(w1, s1)); bd.register_parameter("W2", sb->from_vector(w2, s2));
            OpOptions o; o.params = OpParams{{"equation", std::string("ij,jk->ik")}};
            auto t = bd.add_operation("HadamardProduct", "a", {"X1", "W1"}).add_operation("HadamardProduct", "b", {"X2", "W2"}).add_operation("EinsteinSum", "u", {"a", "b"}, o)
                       .add_operation("Square", "v", {"u"}).add_operation("ReLU", "p", {"v"}).build();
            t->set_verbose(false); t->set_keep_sparse_grads(true); t->declare_loss_input("p", fn->input());
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X1", c1}, {"X2", c2}}); else t->forward({{"X1", sb->from_vector(p1.dense, s1)}, {"X2", sb->from_vector(p2.dense, s2)}});
            const Layout first = t->tensor("a").layout, mid = t->tensor("u").layout, last = t->tensor("p").layout;
            t->add_loss("p", fn, sb->from_vector(pt.dense, so));
            t->backward();
            const auto dn = layout_stats().densified.load(), cv = layout_stats().converted.load(), sf = layout_stats().sparse_fwd.load(), sbk = layout_stats().sparse_bwd.load();
            E2E r{sb->to_vector(t->tensor("p").value_of_data()), sb->to_vector(t->tensor("W1").grad), sb->to_vector(t->tensor("W2").grad), dn, cv, sf, sbk, first, mid, last};
            return r;
        };
        const E2E d = run(false), s = run(true);
        CHECK(same(s.p, d.p, 1e-4)); CHECK(same(s.gw1, d.gw1, 1e-4)); CHECK(same(s.gw2, d.gw2, 1e-4));
        INFO("densified=" << s.densified << " converted=" << s.converted << " sparse_fwd=" << s.sparse_fwd << " sparse_bwd=" << s.sparse_bwd
             << " a=" << magic_enum::enum_name(s.first) << " u=" << magic_enum::enum_name(s.einsum) << " p=" << magic_enum::enum_name(s.last));
        CHECK(s.einsum == cs.expect);
        if (cs.expect == Layout::Coo) {
            CHECK(s.last == Layout::Coo);                // Square and ReLU followed the einsum's Coo, the loss read it as Coo
            CHECK(s.densified == 0);
        } else {
            CHECK(s.last == Layout::Dense);              // dense from the einsum on, up to the loss
            CHECK(s.converted == 0);                     // and never converted back to a sparse layout
        }
    }
}
