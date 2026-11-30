// test_layouts.cpp - the Coo layout of a Tensor<NdVec> against the dense execution of the same graph.
// Graph:  X (input, bound as a COO)  ->  h1 = X * W1  ->  r = ReLU(h1)  ->  h2 = r * W2  ->  o = ReLU(h2)   (W1, W2 dense parameters; o is the sink, so it is dense).
// h1, r and h2 are emitted as Coo (each consumer reads a Coo); o reads the Coo of h2, so exactly one conversion (h2 -> dense) is expected, none for h1 and r.
// Every case is run twice, once with X bound sparse and once with X passed dense, and the outputs and the parameter gradients must agree (NaN-aware, the same
// formulas on the same values, so the tolerance is tiny). Patterns are random, with explicit zeros, and with NaN / inf in the values (the exactness gates must fall back to dense).
#include <cmath>
#include <random>

#include "logds/AGREE/grad_engine/config.hpp"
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

struct Case { std::size_t rows, cols; double density; bool explicit_zeros; float bad_in_x; float bad_in_w; bool bad_up; unsigned seed; };
struct Out { std::vector<float> o, gw1, gw2; };

std::unique_ptr<GradientTape<A>> make_tape(const std::vector<float>& w1, const std::vector<float>& w2, std::size_t r, std::size_t c) {
    TapeBuilder<A> bd(sb);
    const IntShape sh{static_cast<std::int64_t>(r), static_cast<std::int64_t>(c)};
    bd.register_input("X", Shape{static_cast<std::int64_t>(r), static_cast<std::int64_t>(c)});
    bd.register_parameter("W1", sb->from_vector(w1, sh));
    bd.register_parameter("W2", sb->from_vector(w2, sh));
    auto t = bd.add_operation("HadamardProduct", "h1", {"X", "W1"}).add_operation("ReLU", "r", {"h1"}).add_operation("HadamardProduct", "h2", {"r", "W2"})
               .add_operation("ReLU", "o", {"h2"}).build();
    t->set_verbose(false);
    return t;
}

bool same(const std::vector<float>& a, const std::vector<float>& b, double tol = 1e-6) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) { if (std::isnan(a[i]) != std::isnan(b[i])) return false; continue; }
        if (std::isinf(a[i]) || std::isinf(b[i])) { if (a[i] != b[i]) return false; continue; }
        if (std::abs(a[i] - b[i]) > tol * (1.0 + std::abs(b[i]))) return false;
    }
    return true;
}
}  // namespace

TEST_CASE("Coo layout: sparse-through graph equals the dense execution", "[layout][coo]") {
    const std::vector<Case> cases = {
        {16, 24, 0.30, false, 0.f, 0.f, false, 1}, {40, 33, 0.05, false, 0.f, 0.f, false, 2}, {8, 8, 0.9, false, 0.f, 0.f, false, 3},
        {25, 31, 0.15, true, 0.f, 0.f, false, 4},                                              // explicit zeros in the pattern
        {20, 20, 0.20, false, std::numeric_limits<float>::quiet_NaN(), 0.f, false, 5},          // NaN stored in X
        {20, 20, 0.20, false, std::numeric_limits<float>::infinity(), 0.f, false, 6},           // inf stored in X
        {20, 20, 0.20, false, 0.f, std::numeric_limits<float>::infinity(), false, 7},           // inf in a dense factor: the Hadamard gate must fall back
        {20, 20, 0.20, false, 0.f, std::numeric_limits<float>::quiet_NaN(), false, 8},
        {20, 20, 0.0, false, 0.f, 0.f, false, 9},                                                // empty pattern
    };
    for (const Case& cs : cases) {
        INFO("rows=" << cs.rows << " cols=" << cs.cols << " density=" << cs.density << " seed=" << cs.seed);
        std::mt19937 g(cs.seed); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
        const std::size_t n = cs.rows * cs.cols;
        std::vector<float> x(n, 0.f), w1(n), w2(n);
        std::vector<std::uint64_t> keys; std::vector<float> vals;
        for (std::size_t i = 0; i < n; ++i) {
            if (u(g) < cs.density) { x[i] = w(g); if (cs.explicit_zeros && u(g) < 0.3f) x[i] = 0.f; keys.push_back(i); vals.push_back(x[i]); }   // explicit zeros stay in the pattern
        }
        if (!vals.empty() && (std::isnan(cs.bad_in_x) || std::isinf(cs.bad_in_x))) { vals[0] = cs.bad_in_x; x[keys[0]] = cs.bad_in_x; }
        for (auto& v : w1) v = w(g);
        for (auto& v : w2) v = w(g);
        if (cs.bad_in_w != 0.f || std::isnan(cs.bad_in_w)) w1[n / 3] = cs.bad_in_w;
        const coo::Dims dims{static_cast<std::int64_t>(cs.rows), static_cast<std::int64_t>(cs.cols)};
        auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, keys, vals));
        const IntShape sh{static_cast<std::int64_t>(cs.rows), static_cast<std::int64_t>(cs.cols)};
        std::vector<float> upv(n); for (auto& v : upv) v = w(g);

        auto run = [&](bool sparse) {
            auto t = make_tape(w1, w2, cs.rows, cs.cols);
            layout_stats().reset();
            if (sparse) t->forward({}, {{"X", c}}); else t->forward({{"X", sb->from_vector(x, sh)}});
            Out r; r.o = sb->to_vector(t->tensor("o").value_of_data());
            const auto fwd_sparse = layout_stats().sparse_fwd.load(), fwd_dens = layout_stats().densified.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, sh));
            r.gw1 = t->tensor("W1").has_grad() ? sb->to_vector(t->tensor("W1").grad) : std::vector<float>{};
            r.gw2 = t->tensor("W2").has_grad() ? sb->to_vector(t->tensor("W2").grad) : std::vector<float>{};
            return std::make_tuple(r, fwd_sparse, fwd_dens, layout_stats().sparse_bwd.load());
        };
        auto [dense, ds, dd, db] = run(false);
        auto [sp, ss, sd, sbw] = run(true);
        CHECK(ds == 0); CHECK(dd == 0); CHECK(db == 0);                       // a dense run never touches the layout machinery
        CHECK(same(sp.o, dense.o)); CHECK(same(sp.gw1, dense.gw1)); CHECK(same(sp.gw2, dense.gw2));
        const bool w_finite = cs.bad_in_w == 0.f;
        if (w_finite) {
            CHECK(ss == 3);        // h1, r and h2 were computed on the Coo
            if (cs.bad_in_x == 0.f) CHECK(sbw >= 4);   // backward: sink ReLU, h2 / h1 Hadamard and r ReLU ran on Coo gradients (a stored NaN / inf in X makes the finite gates fall back, still equal)
            CHECK(sd == 1);        // only h2 -> dense (its consumer is the sink)
        } else {
            CHECK(ss < 3);         // a non-finite dense factor: the Hadamard gate refuses and the chain falls back to dense (still the same result)
        }
    }
}

TEST_CASE("Coo layout: dense-only graphs never see a Coo", "[layout]") {
    std::mt19937 g(11); std::uniform_real_distribution<float> w(-1.f, 1.f);
    const std::size_t r = 12, c = 9, n = r * c; std::vector<float> x(n), w1(n), w2(n);
    for (auto& v : x) v = w(g); for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g);
    auto t = make_tape(w1, w2, r, c);
    layout_stats().reset();
    t->forward({{"X", sb->from_vector(x, IntShape{static_cast<std::int64_t>(r), static_cast<std::int64_t>(c)})}});
    CHECK(layout_stats().sparse_fwd.load() == 0);
    CHECK(layout_stats().densified.load() == 0);
    for (const char* nm : {"h1", "r", "h2", "o"}) CHECK(t->tensor(nm).has_data());
}

TEST_CASE("Coo layout: a sink delivers the layout its reader asked for", "[layout]") {
    std::mt19937 g(21); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
    const std::size_t r = 14, cc = 10, n = r * cc; std::vector<float> x(n, 0.f), w1(n), w2(n);
    std::vector<std::uint64_t> keys; std::vector<float> vals;
    for (std::size_t i = 0; i < n; ++i) if (u(g) < 0.3f) { x[i] = w(g); keys.push_back(i); vals.push_back(x[i]); }
    for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g);
    const coo::Dims dims{static_cast<std::int64_t>(r), static_cast<std::int64_t>(cc)};
    auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(dims, keys, vals));
    auto dense_ref = [&] { auto t = make_tape(w1, w2, r, cc); t->forward({{"X", sb->from_vector(x, IntShape{static_cast<std::int64_t>(r), static_cast<std::int64_t>(cc)})}}); return sb->to_vector(t->tensor("o").value_of_data()); }();
    for (std::uint32_t mask : {kDenseOnly, layout_bit(Layout::Coo)}) {
        auto t = make_tape(w1, w2, r, cc);
        t->set_default_sink_layouts(mask);
        layout_stats().reset();
        t->forward({}, {{"X", c}});
        const bool sparse_sink = (mask & kAnySparse) != 0;
        CHECK((t->tensor("o").layout == Layout::Coo) == sparse_sink);
        CHECK(layout_stats().densified.load() == (sparse_sink ? 0u : 1u));   // dense sink: h2 -> dense; Coo sink: nothing is densified until the reader asks
        CHECK(same(sb->to_vector(t->tensor("o").value_of_data()), dense_ref));
    }
}

TEST_CASE("Layout inference: an Einsum blocks the requirement; the sink applies its format on arrival", "[layout]") {
    std::mt19937 g(5); std::uniform_real_distribution<float> w(-1.f, 1.f);
    const std::int64_t n = 9; std::vector<float> a(n * n), b(n * n);
    for (auto& v : a) v = w(g); for (auto& v : b) v = w(g);
    for (std::uint32_t mask : {kDenseOnly, layout_bit(Layout::Coo)}) {
        TapeBuilder<A> bd(sb); const IntShape sh{n, n};
        bd.register_input("A", Shape{n, n}); bd.register_parameter("B", sb->from_vector(b, sh));
        OpOptions o; o.params = OpParams{{"equation", std::string("ij,jk->ik")}};
        auto t = bd.add_operation("EinsteinSum", "e", {"A", "B"}, o).add_operation("ReLU", "o", {"e"}).build();
        t->set_verbose(false); t->set_default_sink_layouts(mask);
        layout_stats().reset();
        t->forward({{"A", sb->from_vector(a, sh)}});
        const bool want_coo = (mask & kAnySparse) != 0;
        CHECK((t->tensor("o").layout == Layout::Coo) == want_coo);
        CHECK(layout_stats().converted.load() == (want_coo ? 1u : 0u));   // dense einsum result -> the sink's Coo: one conversion; a dense sink needs none
        TapeBuilder<A> bd2(sb);
        bd2.register_input("A", Shape{n, n}); bd2.register_parameter("B", sb->from_vector(b, sh));
        auto t2 = bd2.add_operation("EinsteinSum", "e", {"A", "B"}, o).add_operation("ReLU", "o", {"e"}).build();
        t2->set_verbose(false); t2->forward({{"A", sb->from_vector(a, sh)}});
        CHECK(same(sb->to_vector(t->tensor("o").value_of_data()), sb->to_vector(t2->tensor("o").value_of_data())));
    }
}

TEST_CASE("Einsum reads a resident Coo operand: the engine's cost model decides sparse route or densification", "[layout][einsum]") {
    EinsumEngineScope auto_engine(EinsumEngine::Auto);   // the default engine is Legacy: the resident-operand reads and the native / stream deliveries are the Auto engine's
    for (double density : {0.02, 0.3, 0.9}) for (std::int64_t n : {24, 96}) {
        INFO("density=" << density << " n=" << n);
        std::mt19937 g(77); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
        const std::size_t nn = static_cast<std::size_t>(n * n);
        std::vector<float> x(nn, 0.f), w1(nn), w2(nn), upv(nn); std::vector<std::uint64_t> keys; std::vector<float> vals;
        for (std::size_t i = 0; i < nn; ++i) if (u(g) < density) { x[i] = w(g); keys.push_back(i); vals.push_back(x[i]); }
        for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : upv) v = w(g);
        auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(coo::Dims{n, n}, keys, vals));
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb); const IntShape sh{n, n};
            bd.register_input("X", Shape{n, n}); bd.register_parameter("W1", sb->from_vector(w1, sh)); bd.register_parameter("W2", sb->from_vector(w2, sh));
            OpOptions o; o.params = OpParams{{"equation", std::string("ij,jk->ik")}};
            auto t = bd.add_operation("HadamardProduct", "h", {"X", "W1"}).add_operation("EinsteinSum", "e", {"h", "W2"}, o).add_operation("ReLU", "o", {"e"}).build();
            t->set_verbose(false); layout_stats().reset();
            if (sparse) t->forward({}, {{"X", c}}); else t->forward({{"X", sb->from_vector(x, sh)}});
            auto out = sb->to_vector(t->tensor("o").value_of_data());
            const auto fs = layout_stats().sparse_fwd.load(), dens = layout_stats().densified.load();
            t->backward_with_external_grad("o", sb->from_vector(upv, sh));
            return std::make_tuple(out, sb->to_vector(t->tensor("W1").grad), sb->to_vector(t->tensor("W2").grad), fs, dens);
        };
        auto [od, a1, a2, fsd, dd] = run(false);
        auto [os, b1, b2, fss, ds] = run(true);
        CHECK(fsd == 0); CHECK(dd == 0);
        CHECK(same(os, od, 1e-4)); CHECK(same(b1, a1, 1e-4)); CHECK(same(b2, a2, 1e-4));
        CHECK(fss >= 1);   // h was computed on the Coo and the einsum read it as a resident operand
    }
}

TEST_CASE("Einsum reads an empty resident Coo operand: density 0, no NaN, result equals the dense execution", "[layout][einsum]") {
    EinsumEngineScope auto_engine(EinsumEngine::Auto);
    const std::int64_t m = 0, k = 4, n = 3;
    std::mt19937 g(5); std::uniform_real_distribution<float> w(-1.f, 1.f);
    std::vector<float> wv(static_cast<std::size_t>(k * n)); for (auto& v : wv) v = w(g);
    auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(coo::Dims{m, k}, {}, {}));
    auto run = [&](bool sparse) {
        TapeBuilder<A> bd(sb);
        bd.register_input("X", Shape{m, k}); bd.register_parameter("W", sb->from_vector(wv, IntShape{k, n}));
        OpOptions o; o.params = OpParams{{"equation", std::string("ij,jk->ik")}};
        auto t = bd.add_operation("EinsteinSum", "e", {"X", "W"}, o).build();
        t->set_verbose(false);
        if (sparse) t->forward({}, {{"X", c}}); else t->forward({{"X", sb->from_vector(std::vector<float>{}, IntShape{m, k})}});
        return sb->to_vector(t->tensor("e").value_of_data());
    };
    CHECK(run(true).size() == run(false).size());
    CHECK(run(true).empty());
}

TEST_CASE("Einsum -> ReLU -> Einsum: results delivered in the registry's native format equal the dense execution", "[layout][einsum]") {
    EinsumEngineScope auto_engine(EinsumEngine::Auto);   // the default engine is Legacy: the resident-operand reads and the native / stream deliveries are the Auto engine's
    for (double density : {0.01, 0.1, 0.6}) for (std::int64_t n : {32, 128}) {
        INFO("density=" << density << " n=" << n);
        std::mt19937 g(91); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
        const std::size_t nn = static_cast<std::size_t>(n * n);
        std::vector<float> a(nn, 0.f), b(nn), c(nn), upv(nn); std::vector<std::uint64_t> keys; std::vector<float> vals;
        for (std::size_t i = 0; i < nn; ++i) if (u(g) < density) { a[i] = w(g); keys.push_back(i); vals.push_back(a[i]); }
        for (auto& v : b) v = w(g); for (auto& v : c) v = w(g); for (auto& v : upv) v = w(g);
        auto coo = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(coo::Dims{n, n}, keys, vals));
        auto run = [&](bool sparse) {
            TapeBuilder<A> bd(sb); const IntShape sh{n, n};
            bd.register_input("A", Shape{n, n}); bd.register_parameter("B", sb->from_vector(b, sh)); bd.register_parameter("C", sb->from_vector(c, sh));
            OpOptions o; o.params = OpParams{{"equation", std::string("ij,jk->ik")}};
            auto t = bd.add_operation("EinsteinSum", "e1", {"A", "B"}, o).add_operation("ReLU", "r", {"e1"}).add_operation("EinsteinSum", "e2", {"r", "C"}, o).build();
            t->set_verbose(false); layout_stats().reset();
            if (sparse) t->forward({}, {{"A", coo}}); else t->forward({{"A", sb->from_vector(a, sh)}});
            auto out = sb->to_vector(t->tensor("e2").value_of_data());
            t->backward_with_external_grad("e2", sb->from_vector(upv, sh));
            return std::make_tuple(out, sb->to_vector(t->tensor("B").grad), sb->to_vector(t->tensor("C").grad));
        };
        auto [od, b1, c1] = run(false);
        auto [os, b2, c2] = run(true);
        CHECK(same(os, od, 1e-4)); CHECK(same(b2, b1, 1e-4)); CHECK(same(c2, c1, 1e-4));
    }
}

TEST_CASE("Stream delivery: Einsum -> ReLU -> Einsum with streams between the nodes equals the dense execution", "[layout][einsum][stream]") {
    EinsumEngineScope auto_engine(EinsumEngine::Auto);   // the default engine is Legacy: the resident-operand reads and the native / stream deliveries are the Auto engine's
    for (double density : {0.02, 0.2}) for (std::int64_t n : {32, 96}) {
        INFO("density=" << density << " n=" << n);
        std::mt19937 g(123); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
        const std::size_t nn = static_cast<std::size_t>(n * n);
        std::vector<float> a(nn, 0.f), b(nn), c(nn), upv(nn); std::vector<std::uint64_t> keys; std::vector<float> vals;
        for (std::size_t i = 0; i < nn; ++i) if (u(g) < density) { a[i] = w(g); keys.push_back(i); vals.push_back(a[i]); }
        for (auto& v : b) v = w(g); for (auto& v : c) v = w(g); for (auto& v : upv) v = w(g);
        auto coo = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(coo::Dims{n, n}, keys, vals));
        auto build = [&] {
            TapeBuilder<A> bd(sb); const IntShape sh{n, n};
            bd.register_input("A", Shape{n, n}); bd.register_parameter("B", sb->from_vector(b, sh)); bd.register_parameter("C", sb->from_vector(c, sh));
            OpOptions o; o.params = OpParams{{"equation", std::string("ij,jk->ik")}};
            auto t = bd.add_operation("EinsteinSum", "e1", {"A", "B"}, o).add_operation("ReLU", "r", {"e1"}).add_operation("EinsteinSum", "e2", {"r", "C"}, o).build();
            t->set_verbose(false); return t;
        };
        auto td = build(); td->forward({{"A", sb->from_vector(a, IntShape{n, n})}});
        const auto ref = sb->to_vector(td->tensor("e2").value_of_data());
        auto ts = build(); ts->set_stream_delivery(true); layout_stats().reset();
        ts->forward({}, {{"A", coo}});
        CHECK(ts->tensor("e1").layout == Layout::Stream);   // single consumer, a sparse operand: delivered as a stream
        CHECK(ts->tensor("r").layout == Layout::Stream);    // the ReLU maps the stream batch by batch
        CHECK(same(sb->to_vector(ts->tensor("e2").value_of_data()), ref, 1e-4));
        // training through the streams: the backward pass reads the values (drained / densified once, counted) and the gradients equal the dense ones
        td->backward_with_external_grad("e2", sb->from_vector(upv, IntShape{n, n}));
        ts->backward_with_external_grad("e2", sb->from_vector(upv, IntShape{n, n}));
        CHECK(same(sb->to_vector(ts->tensor("B").grad), sb->to_vector(td->tensor("B").grad), 1e-4));
        CHECK(same(sb->to_vector(ts->tensor("C").grad), sb->to_vector(td->tensor("C").grad), 1e-4));
    }
}
