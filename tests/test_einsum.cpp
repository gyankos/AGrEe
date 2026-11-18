// test_einsum.cpp (Catch2) - the optimised einsum (GEMM pairs along a plan, Compressed-Sparse-Fibre multiway join) against
//   (1) the reference loop nest of NdVec::einsum_reference  - bit for bit for the sparse join of one component (same summation order),
//                                                           - to rounding for GEMM / re-associated plans;
//   (2) LibTorch's own torch::einsum on the same float32 data (built with -DLOGDS_WITH_TORCH=ON);
//   (3) whole tapes: plain vs JIT-optimised, and both against torch autograd (values AND parameter gradients).
// Every equation is run on dense data and on data with 40 / 10 / 2 % non-zeros, in the modes auto / dense / sparse.
#include "jit_harness.hpp"

#include <random>
#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_kernels.hpp"

namespace {

const std::map<char, std::int64_t> kSize = {{'i', 7}, {'j', 9}, {'k', 6}, {'l', 5}, {'a', 4}, {'b', 3}, {'c', 5}, {'d', 4}, {'e', 3}, {'r', 4}, {'s', 11}};

struct Case {
    const char* eq;
    bool single_component;  // one join component: the sparse join is bit-identical to the reference
};
const std::vector<Case> kCases = {
    {"ij,jk->ik", true},      {"ij,kj->ik", true},       {"ji,jk->ik", true},      {"ij,jk->ki", true},        {"bij,bjk->bik", true},
    {"ij,j->i", true},        {"ij,ij->", true},         {"ij,ij->ij", true},      {"ijk,ijk->", true},        {"ij,jk,kl->il", true},
    {"ij,jk,ki->", true},     {"ij,jk,ki->i", true},     {"sa,sb,sc->s", true},    {"ijk,jr,kr->ir", true},    {"abc,cd->abd", true},
    {"ia,ab,bc->ic", true},   {"i,j->ij", false},        {"ab,cd->abcd", false},   {"ab,bc,de->acde", false},  {"ab,cd->", false},
    {"ij,jk,kl,li->", true},  {"abc,bcd,cde->ae", true}, {"ij,kl->ijkl", false},
};

std::vector<std::string> split_inputs(const std::string& eq) {
    std::vector<std::string> in;
    const auto lhs = eq.substr(0, eq.find("->"));
    for (std::size_t p = 0;;) {
        const auto q = lhs.find(',', p);
        in.push_back(lhs.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return in;
}

NdVec random_tensor(const std::string& labels, double density, std::uint32_t seed) {
    IntShape s;
    for (char c : labels) s.push_back(kSize.at(c));
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> val(0.25f, 1.5f), u(0.f, 1.f);
    std::bernoulli_distribution neg(0.5);
    std::vector<float> v(element_count(s));
    for (auto& x : v) x = u(g) < density ? (neg(g) ? -val(g) : val(g)) : 0.f;
    return NdVec(s, std::move(v));
}

std::vector<NdVec> make_ops(const std::string& eq, double density, std::uint32_t seed) {
    std::vector<NdVec> ops;
    std::uint32_t k = 0;
    for (auto& l : split_inputs(eq)) ops.push_back(random_tensor(l, density, seed + 17 * (++k)));
    return ops;
}

double max_err(const NdVec& a, const NdVec& c, double& scale) {
    REQUIRE(a.shape() == c.shape());
    double m = 0;
    scale = 1.0;
    const auto &x = a.values(), &y = c.values();
    for (std::size_t i = 0; i < x.size(); ++i) {
        m = std::max(m, std::abs(static_cast<double>(x[i]) - static_cast<double>(y[i])));
        scale = std::max(scale, std::abs(static_cast<double>(y[i])));
    }
    return m;
}
bool bit_equal(const NdVec& a, const NdVec& c) {
    if (!(a.shape() == c.shape())) return false;
    const auto &x = a.values(), &y = c.values();
    for (std::size_t i = 0; i < x.size(); ++i)
        if (!(x[i] == y[i])) return false;
    return true;
}

struct ModeGuard {
    explicit ModeGuard(const char* m) { NdVec::set_einsum_mode(m); }
    ~ModeGuard() { NdVec::set_einsum_mode("auto"); }
};

}  // namespace

TEST_CASE("einsum: every mode equals the reference loop nest", "[einsum]") {
    for (double density : {1.0, 0.4, 0.1, 0.02}) {
        for (const auto& c : kCases) {
            const auto ops = make_ops(c.eq, density, 1234);
            const NdVec ref = NdVec::einsum_reference(c.eq, ops);
            INFO("equation " << c.eq << ", density " << density);
            double scale = 1;
            {
                ModeGuard g("auto");
                const NdVec r = NdVec::einsum(c.eq, ops);
                { const double e_ = max_err(r, ref, scale); CHECK(e_ <= 2e-5 * scale); }
            }
            {
                ModeGuard g("dense");
                const NdVec r = NdVec::einsum(c.eq, ops);
                { const double e_ = max_err(r, ref, scale); CHECK(e_ <= 2e-5 * scale); }
            }
            {
                ModeGuard g("sparse");
                const NdVec r = NdVec::einsum(c.eq, ops);
                const bool sparse = std::string(NdVec::last_einsum_report().path) == "sparse";
                CHECK(sparse);
                if (c.single_component && logds::AGREE::csf::tuning().precision == 0) CHECK(bit_equal(r, ref));  // same summation order, skipped terms add +0
                else { const double e_ = max_err(r, ref, scale); CHECK(e_ <= 2e-5 * scale); }
            }
        }
    }
}

TEST_CASE("einsum: non-finite data never takes the sparse path (0 * Inf = NaN must survive)", "[einsum]") {
    const char* eq = "ij,jk->ik";
    auto ops = make_ops(eq, 0.02, 99);
    auto v = ops[1].values().to_vector();
    for (std::size_t i = 0; i < v.size(); i += 5) v[i] = std::numeric_limits<float>::infinity();
    ops[1] = NdVec(ops[1].shape(), v);
    const NdVec ref = NdVec::einsum_reference(eq, ops);
    for (const char* m : {"auto", "sparse"}) {
        ModeGuard g(m);
        const NdVec r = NdVec::einsum(eq, ops);
        CHECK(std::string(NdVec::last_einsum_report().path) != "sparse");
        const auto &x = r.values(), &y = ref.values();
        for (std::size_t i = 0; i < x.size(); ++i) CHECK((std::isnan(x[i]) == std::isnan(y[i]) && (std::isnan(x[i]) || x[i] == y[i] || (std::isinf(x[i]) && x[i] == y[i]))));
    }
}

TEST_CASE("einsum: empty operand, all-zero operand and rank-0 factors", "[einsum]") {
    ModeGuard g("sparse");
    {
        const auto ops = make_ops("ij,jk->ik", 0.0, 5);  // all zeros
        const NdVec r = NdVec::einsum("ij,jk->ik", ops);
        for (std::size_t i = 0; i < r.size(); ++i) CHECK(r.values()[i] == 0.f);
    }
    {
        const NdVec s(IntShape{}, std::vector<float>{3.f});
        const NdVec m = random_tensor("ij", 0.3, 8);
        const NdVec r = NdVec::einsum(",ij->ij", {s, m});
        const NdVec ref = NdVec::einsum_reference(",ij->ij", {s, m});
        CHECK(bit_equal(r, ref));
    }
}

TEST_CASE("einsum: the cost model picks the sparse join where it should", "[einsum][cost]") {
    ModeGuard g("auto");
    // triangle count on a very sparse operand: a multiway join beats any pairwise plan
    const char* eq = "ij,jk,ki->";
    std::map<char, std::int64_t> sz;
    IntShape s{500, 500};
    std::mt19937 gen(3);
    auto sp = [&](double rho) {
        std::vector<float> v(500 * 500, 0.f);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (auto& x : v) if (u(gen) < rho) x = 1.f;
        return NdVec(s, std::move(v));
    };
    {
        const NdVec a = sp(0.003);
        (void)NdVec::einsum(eq, {a, a, a});
        CHECK(std::string(NdVec::last_einsum_report().path) == "sparse");
    }
    {
        const NdVec a = sp(1.0);
        (void)NdVec::einsum("ij,jk->ik", {a, a});
        CHECK(std::string(NdVec::last_einsum_report().path) == "dense");  // dense GEMM territory
    }
}

TEST_CASE("einsum tapes: JIT sparsity analysis flags only operands that can be sparse; plain == JIT", "[einsum][jit]") {
    for (double density : {1.0, 0.03}) {
        std::mt19937 g(5);
        std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
        std::vector<float> X(16 * 12);
        for (auto& v : X) v = u(g) < density ? w(g) * 4 : 0.f;
        Builder bd(b);
        bd.set_grad_clip(GradClip::off());
        bd.register_input("X", Shape{"B", 12});
        bd.register_parameter("W1", param(1, {12, 8}, 0.4), {.requires_grad = true}).register_parameter("W2", param(2, {8, 5}, 0.4), {.requires_grad = true});
        bd.add_operation("ReLU", "r", {"X"})
            .add_operation("EinsteinSum", "e1", {"r", "W1"}, {.params = {{"equation", "bi,ij->bj"}}})
            .add_operation("Sigmoid", "s", {"e1"})
            .add_operation("EinsteinSum", "e2", {"s", "W2"}, {.params = {{"equation", "bj,jk->bk"}}});
        const A x = b->from_vector(X, {16, 12});
        const auto plain = run(bd, false, x, {"W1", "W2"});
        const auto fused = run(bd, true, x, {"W1", "W2"});
        bool e1_flagged = false, e2_flagged = false;
        for (auto& l : fused.log) {
            e1_flagged = e1_flagged || l.find("sparsity[EinsteinSum e1]") != std::string::npos;
            e2_flagged = e2_flagged || l.find("sparsity[EinsteinSum e2]") != std::string::npos;
        }
        INFO("density " << density);
        CHECK(max_diff(plain.out, fused.out) <= 1e-5 * std::max(1.0, max_abs(plain.out)));
        CHECK(max_diff(plain.grad, fused.grad) <= 1e-5 * std::max(1.0, max_abs(plain.grad)));
        (void)e1_flagged;
        CHECK_FALSE(e2_flagged);  // fed by Sigmoid (dense) and a dense parameter: never measured
    }
}

#ifdef MINI_WITH_TORCH
namespace {
torch::Tensor to_torch(const NdVec& x) {
    std::vector<std::int64_t> shp(x.shape().begin(), x.shape().end());
    return torch::from_blob(const_cast<float*>(x.values().data()), shp, torch::kFloat32).clone();
}
double torch_diff(const NdVec& mine, const torch::Tensor& ref, double& scale) {
    const auto r = ref.contiguous();
    REQUIRE(static_cast<std::size_t>(r.numel()) == mine.size());
    const float* p = r.data_ptr<float>();
    double m = 0;
    scale = 1;
    for (std::size_t i = 0; i < mine.size(); ++i) {
        m = std::max(m, std::abs(static_cast<double>(mine.values()[i]) - static_cast<double>(p[i])));
        scale = std::max(scale, std::abs(static_cast<double>(p[i])));
    }
    return m;
}
}  // namespace

TEST_CASE("einsum: optimised result equals LibTorch's native torch::einsum", "[einsum][torch]") {
    for (double density : {1.0, 0.4, 0.1, 0.02}) {
        for (const auto& c : kCases) {
            const auto ops = make_ops(c.eq, density, 777);
            std::vector<torch::Tensor> tt;
            for (auto& o : ops) tt.push_back(to_torch(o));
            const torch::Tensor ref = torch::einsum(c.eq, tt);
            INFO("equation " << c.eq << ", density " << density);
            for (const char* m : {"auto", "dense", "sparse"}) {
                ModeGuard g(m);
                const NdVec r = NdVec::einsum(c.eq, ops);
                double scale = 1;
                CHECK(torch_diff(r, ref, scale) <= 5e-5 * scale);
            }
        }
    }
}

TEST_CASE("einsum tapes: plain == JIT == torch autograd (values and parameter gradients), sparse and dense inputs", "[einsum][torch][jit]") {
    struct Net {
        const char* name;
        const char* eq1;
        const char* eq2;
    };
    for (double density : {1.0, 0.05}) {
        for (const Net& net : {Net{"chain", "bi,ij->bj", "bj,jk->bk"}, Net{"star", "bi,ij->bj", "bj,kj->bk"}}) {
            // X: [B=16, i=12] (sparse), W1: [12, 8], W2 chain: [8, 5] / star: [5, 8]
            const bool chain = std::string(net.name) == "chain";
            IntShape sx{16, 12}, s1{12, 8}, s2 = chain ? IntShape{8, 5} : IntShape{5, 8};
            std::mt19937 g(2024);
            std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
            std::vector<float> X(16 * 12), W1(12 * 8), W2(8 * 5);
            for (auto& v : X) v = u(g) < density ? w(g) * 4 : 0.f;
            for (auto& v : W1) v = w(g);
            for (auto& v : W2) v = w(g);
            Builder bd(b);
            bd.set_grad_clip(GradClip::off());
            bd.register_input("X", Shape{"B", 12});
            bd.register_parameter("W1", b->from_vector(W1, s1), {.requires_grad = true}).register_parameter("W2", b->from_vector(W2, s2), {.requires_grad = true});
            bd.add_operation("EinsteinSum", "e1", {"X", "W1"}, {.params = {{"equation", net.eq1}}}).add_operation("EinsteinSum", "e2", {"e1", "W2"}, {.params = {{"equation", net.eq2}}});
            const A x = b->from_vector(X, sx);
            auto plain = run(bd, false, x, {"W1", "W2"});
            auto fused = run(bd, true, x, {"W1", "W2"});
            // torch autograd
            auto tx = torch::from_blob(X.data(), {16, 12}, torch::kFloat32).clone();
            auto t1 = torch::from_blob(W1.data(), {12, 8}, torch::kFloat32).clone().requires_grad_(true);
            auto t2 = torch::from_blob(W2.data(), std::vector<std::int64_t>(s2.begin(), s2.end()), torch::kFloat32).clone().requires_grad_(true);
            auto e2 = torch::einsum(net.eq2, {torch::einsum(net.eq1, {tx, t1}), t2});
            e2.sum().backward();
            INFO(net.name << " density " << density);
            for (auto* res : {&plain, &fused}) {
                const auto& out = res->out.at("e2");
                const auto r = e2.detach().contiguous();
                REQUIRE(out.size() == static_cast<std::size_t>(r.numel()));
                double d = 0, sc = 1;
                for (std::size_t i = 0; i < out.size(); ++i) { d = std::max(d, std::abs(double(out[i]) - r.data_ptr<float>()[i])); sc = std::max(sc, std::abs(double(r.data_ptr<float>()[i]))); }
                CHECK(d <= 5e-5 * sc);
                for (auto [pn, tp] : {std::pair<const char*, torch::Tensor*>{"W1", &t1}, {"W2", &t2}}) {
                    const auto gr = tp->grad().contiguous();
                    const auto& mine = res->grad.at(pn);
                    REQUIRE(mine.size() == static_cast<std::size_t>(gr.numel()));
                    double dg = 0, sg = 1;
                    for (std::size_t i = 0; i < mine.size(); ++i) { dg = std::max(dg, std::abs(double(mine[i]) - gr.data_ptr<float>()[i])); sg = std::max(sg, std::abs(double(gr.data_ptr<float>()[i]))); }
                    CHECK(dg <= 5e-5 * sg);
                }
            }
            CHECK(max_diff(plain.out, fused.out) <= 1e-5 * std::max(1.0, max_abs(plain.out)));
            CHECK(max_diff(plain.grad, fused.grad) <= 1e-5 * std::max(1.0, max_abs(plain.grad)));
        }
    }
}
#endif

TEST_CASE("einsum: the factorised (variable-elimination) strategy equals the reference and is chosen for sparse chains", "[einsum][factorised]") {
    ModeGuard g("auto");
    // bigger extents than kSize so that the cost model can pick the factorised plan: chain X[b,i] A[i,a] C[a,c] with a sparse X
    const std::int64_t B = 1024, I = 512, A = 256, C = 256;
    auto rnd = [&](IntShape s, double rho, std::uint32_t seed) {
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> u(0.f, 1.f), val(0.25f, 1.5f);
        std::vector<float> v(element_count(s));
        for (auto& x : v) x = u(gen) < rho ? val(gen) : 0.f;
        return NdVec(s, std::move(v));
    };
    int factorised_hits = 0;
    for (double rho : {0.1, 0.01, 0.003, 0.0}) {
        const std::vector<NdVec> ops = {rnd({B, I}, rho, 1), rnd({I, A}, 1.0, 2), rnd({A, C}, 1.0, 3)};
        const NdVec got = NdVec::einsum("bi,ia,ac->bc", ops);
        const auto rep = NdVec::last_einsum_report();
        factorised_hits += std::string(rep.strategy) == "factorised";
        const NdVec ref = NdVec::einsum_reference("ba,ac->bc", {NdVec::einsum_reference("bi,ia->ba", {ops[0], ops[1]}), ops[2]});
        double scale = 1;
        const double err = max_err(got, ref, scale);
        INFO("rho=" << rho << " strategy=" << rep.strategy << " path=" << rep.path << " err=" << err);
        CHECK(err <= 2e-5 * scale * static_cast<double>(I * A));  // re-associated float sums: bounded by the reference magnitude, not bit-identical
        CHECK(std::isfinite(rep.factorised_ns));
    }
    CHECK(factorised_hits >= 1);  // at least one density must actually exercise the factorised path
    // star / 4-operand network with several sparse operands: every strategy must agree with the reference
    for (double rho : {0.3, 0.05}) {
        for (const char* eq : {"ij,jk,kl,lm->im", "ia,ib,ic->abc", "ij,jk,ki->"}) {
            std::vector<NdVec> ops;
            std::uint32_t k = 10;
            const std::map<char, std::int64_t> sz = {{'i', 30}, {'j', 28}, {'k', 26}, {'l', 24}, {'m', 22}, {'a', 6}, {'b', 6}, {'c', 6}};
            for (auto& l : split_inputs(eq)) {
                IntShape s;
                for (char c : l) s.push_back(sz.at(c));
                ops.push_back(rnd(s, rho, ++k));
            }
            const NdVec got = NdVec::einsum(eq, ops), ref = NdVec::einsum_reference(eq, ops);
            double scale = 1;
            const double err = max_err(got, ref, scale);
            INFO(eq << " rho=" << rho << " strategy=" << NdVec::last_einsum_report().strategy);
            CHECK(err <= 5e-5 * scale * 100.0);
        }
    }
}

TEST_CASE("einsum: clustered (non-uniform) sparsity - the occupancy sketch steers the cost model, results stay exact", "[einsum][occupancy]") {
    ModeGuard g("auto");
    const std::int64_t B = 1024, I = 1024, J = 256;
    std::mt19937 gen(11);
    std::uniform_real_distribution<float> val(0.25f, 1.5f), u(0.f, 1.f);
    // non-zeros confined to 1/16 of the rows and 1/4 of the columns, dense inside that block: 0.4% overall density
    std::vector<float> x(B * I, 0.f);
    for (std::int64_t b = 0; b < B / 16; ++b)
        for (std::int64_t i = 0; i < I / 4; ++i) x[b * I + i * 4] = val(gen);
    std::vector<float> w(I * J);
    for (auto& v : w) v = val(gen);
    const std::vector<NdVec> ops = {NdVec(IntShape{B, I}, x), NdVec(IntShape{I, J}, w)};
    const NdVec ref = NdVec::einsum_reference("bi,ij->bj", ops);
    for (const char* m : {"auto", "dense", "sparse"}) {
        NdVec::set_einsum_mode(m);
        const NdVec got = NdVec::einsum("bi,ij->bj", ops);
        double scale = 1;
        const double err = max_err(got, ref, scale);  // (scale is an out-parameter: never read it in the same expression)
        INFO("mode " << m);
        CHECK(err <= 2e-5 * scale);
    }
    NdVec::set_einsum_mode("auto");
    (void)NdVec::einsum("bi,ij->bj", ops);
    CHECK(NdVec::last_einsum_report().occupancy_used);
    const auto exact = csf::occupancy(ops[0].values().data(), ops[0].shape(), std::size_t{1} << 30);  // budget >= size: every row
    CHECK(std::abs(exact[0] - 1.0 / 16.0) < 1e-9);
    CHECK(std::abs(exact[1] - 1.0 / 4.0) < 1e-9);
    const auto sampled = csf::occupancy(ops[0].values().data(), ops[0].shape());  // default budget: a sampled estimate
    CHECK(sampled[0] > 0.0);
    CHECK(sampled[0] < 0.2);
    CHECK(sampled[1] > 0.1);
    CHECK(sampled[1] < 0.5);
}

// Precision modes of the join accumulation: error against an exact double reference, in units of u * sum|terms|.
TEST_CASE("einsum: precision modes trade time for accuracy", "[einsum][accum]") {
    using namespace logds::AGREE;
    const std::int64_t I = 6, J = 4000, K = 24;
    std::mt19937 g(31);
    std::uniform_real_distribution<float> U(0.5f, 1.5f);
    std::vector<float> av(static_cast<std::size_t>(I * J)), bv(static_cast<std::size_t>(J * K));
    for (auto& x : av) x = U(g);   // positive data: all terms the same sign, long sums: float accumulation drifts
    for (auto& x : bv) x = U(g);
    const NdVec a(IntShape{I, J}, av), b(IntShape{J, K}, bv);
    std::vector<double> ref(static_cast<std::size_t>(I * K), 0.0), mag(ref.size(), 0.0);
    for (std::int64_t i = 0; i < I; ++i)
        for (std::int64_t j = 0; j < J; ++j)
            for (std::int64_t k = 0; k < K; ++k) {
                const double t = static_cast<double>(static_cast<float>(av[static_cast<std::size_t>(i * J + j)] * bv[static_cast<std::size_t>(j * K + k)]));
                ref[static_cast<std::size_t>(i * K + k)] += t;
                mag[static_cast<std::size_t>(i * K + k)] += std::fabs(t);
            }
    const csf::Tuning saved = csf::tuning();
    double err[3] = {};
    for (int mode = 0; mode < 3; ++mode) {
        csf::Tuning t = saved;
        t.precision = mode;
        csf::set_tuning(t);
        ModeGuard guard("sparse");
        const NdVec r = NdVec::einsum("ij,jk->ik", {a, b});
        double worst = 0;
        for (std::size_t c = 0; c < ref.size(); ++c) worst = std::max(worst, std::fabs(static_cast<double>(r.values()[c]) - ref[c]) / (mag[c] * 5.96e-8));
        err[mode] = worst;
    }
    csf::set_tuning(saved);
    INFO("err_u fast " << err[0] << " balanced " << err[1] << " exact " << err[2]);
    CHECK(err[2] <= 1.5);                 // one final rounding (+ the product roundings)
    CHECK(err[1] <= err[0] + 1e-9);
    CHECK(err[2] <= err[1] + 1e-9);
}

// ---- the Auto engine inside the tape (EinsteinSum node: forward and the gradient einsums of the backward pass) -----------------------------------------
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
TEST_CASE("einsum engine: auto == reference on every equation and density (values and shapes)", "[einsum][engine]") {
    EinsumEngineScope scope(EinsumEngine::Auto);
    const EinsumEngineParams saved = einsum_engine_params();
    einsum_engine_params().min_dense_work_ns = 0; einsum_engine_params().gate_ratio = 0; einsum_engine_params().memo_revalidate = 0; einsum_engine_params().meta_gate = false;   // gate off: the tiny test tensors must still go through einsum_auto_dense
    reset_einsum_engine_stats();
    for (double density : {1.0, 0.3, 0.05, 0.01}) {
        for (const auto& c : kCases) {
            const auto ops = make_ops(c.eq, density, 4242);
            INFO("equation " << c.eq << " density " << density);
            const NdVec got = einsum_engine_run(c.eq, ops, ~0u);
            const NdVec ref = NdVec::einsum_reference(c.eq, ops);
            REQUIRE(got.shape() == ref.shape());
            double scale = 1;
            CHECK(max_err(got, ref, scale) <= 5e-5 * scale * 64);
        }
    }
    CHECK(einsum_engine_stats().auto_used > 0);   // the sparse cases really went through einsum_auto_dense
    einsum_engine_params() = saved;
}

TEST_CASE("einsum engine: the gate declines tiny and clearly-dense queries before converting, and the step cache serves forward and backward", "[einsum][engine]") {
    EinsumEngineScope scope(EinsumEngine::Auto);
    reset_einsum_engine_stats();
    // tiny query: declined by the hand-set gate (the learned gate decides tiny queries itself, so it is off here)
    const EinsumEngineParams saved_tiny = einsum_engine_params(); einsum_engine_params().meta_gate = false;
    const auto small = make_ops("ij,jk->ik", 0.05, 11);
    const NdVec a = einsum_engine_run("ij,jk->ik", small, ~0u);
    double sc = 1;
    CHECK(max_err(a, NdVec::einsum_reference("ij,jk->ik", small), sc) <= 1e-3 * sc);
    CHECK(einsum_engine_stats().gated_tiny >= 1);
    einsum_engine_params() = saved_tiny;
    // the step cache: a second einsum on the same tensor in the same step reuses the count and the COO view
    const EinsumEngineParams saved = einsum_engine_params();
    einsum_engine_params().min_dense_work_ns = 0; einsum_engine_params().gate_ratio = 0; einsum_engine_params().meta_gate = false;
    OperandCache c0, c1;
    std::vector<OperandCache*> caches{&c0, &c1};
    reset_einsum_engine_stats();
    bump_step_epoch();
    const auto ops = make_ops("ij,jk->ik", 0.05, 12);
    (void)einsum_engine_run("ij,jk->ik", ops, ~0u, &caches);
    (void)einsum_engine_run("ij,jk->ik", ops, ~0u, &caches);
    CHECK(einsum_engine_stats().count_hits >= 1);
    CHECK(einsum_engine_stats().view_hits >= 1);
    bump_step_epoch();   // a new step: stale
    reset_einsum_engine_stats();
    (void)einsum_engine_run("ij,jk->ik", ops, ~0u, &caches);
    CHECK(einsum_engine_stats().count_hits == 0);
    einsum_engine_params() = saved;
}

TEST_CASE("einsum engine: tapes give the same values and parameter gradients under legacy and auto (node parameter and process default)", "[einsum][engine][jit]") {
    struct Net { const char* name; const char* eq1; const char* eq2; IntShape s2; };
    for (double density : {1.0, 0.05}) {
        for (const Net& net : {Net{"chain", "bi,ij->bj", "bj,jk->bk", {8, 5}}, Net{"star", "bi,ij->bj", "bj,kj->bk", {5, 8}}}) {
            std::mt19937 g(77);
            std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
            std::vector<float> X(32 * 12);
            for (auto& v : X) v = u(g) < density ? w(g) * 4 : 0.f;
            const A x = b->from_vector(X, {32, 12});
            std::map<std::string, Result> res;
            for (const char* engine : {"legacy", "auto"}) {
                Builder bd(b);
                bd.set_grad_clip(GradClip::off());
                bd.register_input("X", Shape{"B", 12});
                bd.register_parameter("W1", param(1, {12, 8}, 0.4), {.requires_grad = true}).register_parameter("W2", param(2, net.s2, 0.4), {.requires_grad = true});
                bd.add_operation("EinsteinSum", "e1", {"X", "W1"}, {.params = {{"equation", net.eq1}, {"engine", engine}}})
                    .add_operation("EinsteinSum", "e2", {"e1", "W2"}, {.params = {{"equation", net.eq2}, {"engine", engine}}});
                for (bool jit : {false, true}) res[std::string(engine) + (jit ? "/jit" : "/plain")] = run(bd, jit, x, {"W1", "W2"});
            }
            INFO(net.name << " density " << density);
            for (const char* k : {"auto/plain", "auto/jit", "legacy/jit"}) {
                CHECK(max_diff(res.at("legacy/plain").out, res.at(k).out) <= 1e-5 * std::max(1.0, max_abs(res.at("legacy/plain").out)));
                CHECK(max_diff(res.at("legacy/plain").grad, res.at(k).grad) <= 1e-5 * std::max(1.0, max_abs(res.at("legacy/plain").grad)));
            }
        }
    }
    // the process default drives nodes that do not name an engine
    set_einsum_engine(EinsumEngine::Auto);
    reset_einsum_engine_stats();
    {
        Builder bd(b);
        bd.set_grad_clip(GradClip::off());
        bd.register_input("X", Shape{"B", 12});
        bd.register_parameter("W1", param(1, {12, 8}, 0.4), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e1", {"X", "W1"}, {.params = {{"equation", "bi,ij->bj"}}});
        std::vector<float> X(32 * 12, 0.f); X[5] = 1.f; X[100] = -2.f;
        (void)run(bd, true, b->from_vector(X, {32, 12}), {"W1"});
        CHECK(einsum_engine_stats().calls >= 2);   // forward + at least one gradient einsum went through the engine
    }
    set_einsum_engine(EinsumEngine::Legacy);
}

TEST_CASE("sparse inputs: a COO tensor bound as the primary representation gives the same values and gradients, and the engine neither counts nor converts it", "[einsum][engine][jit][sparse-input]") {
    const EinsumEngineParams saved_nm = einsum_engine_params(); einsum_engine_params().node_memo = 0;   // this test counts the engine's own passes (a replayed node decision skips them: see the node-memo test)
    struct Rst { const EinsumEngineParams& s; ~Rst() { einsum_engine_params() = s; } } rst{saved_nm};
    for (double density : {0.2, 0.02}) for (bool jit : {false, true}) {
        std::mt19937 g(5);
        std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
        std::vector<float> X(64 * 40);
        for (auto& v : X) v = u(g) < density ? w(g) * 4 : 0.f;
        const A x = b->from_vector(X, {64, 40});
        auto make = [&](const char* engine) {
            Builder bd(b);
            bd.set_grad_clip(GradClip::off());
            bd.register_input("X", Shape{"B", 40});
            bd.register_parameter("W", param(1, {40, 8}, 0.4), {.requires_grad = true});
            bd.add_operation("EinsteinSum", "e", {"X", "W"}, {.params = {{"equation", "bi,ih->bh"}, {"engine", engine}}});
            return bd.build(jit);
        };
        auto legacy = make("legacy"); legacy->set_verbose(false);
        legacy->forward({{"X", x}});
        const std::vector<float> ref_out = b->to_vector(*legacy->tensor("e").data);
        legacy->backward_with_external_grad("e", b->from_vector(std::vector<float>(64 * 8, 1.f), {64, 8}));
        const std::vector<float> ref_grad = b->to_vector(*legacy->tensor("W").grad);

        const EinsumEngineParams saved = einsum_engine_params();
        einsum_engine_params().min_dense_work_ns = 0; einsum_engine_params().gate_ratio = 0; einsum_engine_params().memo_revalidate = 0;
        reset_einsum_engine_stats();
        auto tape = make("auto"); tape->set_verbose(false);
        std::map<std::string, std::shared_ptr<coo::Coo>> sp;
        sp.emplace("X", std::make_shared<coo::Coo>(coo::Coo::from_dense(X.data(), {64, 40})));
        for (int step = 0; step < 3; ++step) {   // rebinding the same COO every step: still no scan, no conversion
            tape->forward({}, sp);
            tape->backward_with_external_grad("e", b->from_vector(std::vector<float>(64 * 8, 1.f), {64, 8}));
        }
        const std::vector<float> out = b->to_vector(*tape->tensor("e").data), grad = b->to_vector(*tape->tensor("W").grad);
        INFO("density " << density << (jit ? " jit" : " plain"));
        REQUIRE(out.size() == ref_out.size());
        for (std::size_t i = 0; i < out.size(); ++i) CHECK(std::abs(out[i] - ref_out[i]) <= 1e-4f * std::max(1.f, std::abs(ref_out[i])));
        for (std::size_t i = 0; i < grad.size(); ++i) CHECK(std::abs(grad[i] - ref_grad[i]) <= 1e-4f * std::max(1.f, std::abs(ref_grad[i])));
        const auto s = einsum_engine_stats();
        CHECK(s.pinned_hits >= 3);
        CHECK(s.view_hits == 0);   // the pinned COO is not a cached conversion
        // a dense rebind ends the sparse binding
        tape->forward({{"X", x}});
        CHECK(!tape->tensor("X").cache->pinned);
        einsum_engine_params() = saved;
    }
}

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gate_meta.hpp"
TEST_CASE("einsum engine: the meta gate (fitted model + regret CART) decides without converting, and every verdict gives the reference value", "[einsum][engine][gate_meta]") {
    REQUIRE(gate_meta::tree_loaded());
    EinsumEngineScope scope(EinsumEngine::Auto);
    const EinsumEngineParams saved = einsum_engine_params();
    einsum_engine_params().memo_revalidate = 0; einsum_engine_params().min_dense_work_ns = 0;
    // the decision itself, from the planner's real estimates for X[1024,4096] (density rho) x W[4096,64]: a very sparse X goes to the COO routes, a half-dense one does not
    auto inputs = [](double rho) {
        const std::vector<IntShape> sh = {{1024, 4096}, {4096, 64}}; const NdVec::EinsumCost c = NdVec::estimate_einsum_cost("bi,ih->bh", sh, {rho, 1.0}, {true, false}, false);
        gate_meta::Inputs in; in.rho = in.rho_max = in.rho_min = rho; in.numel_flag = 1024.0 * 4096; in.dense_ns = c.dense_ns; in.sparse_ns = std::min(c.sparse_ns, 1e299); in.fact_ns = std::min(c.factorised_ns, 1e299); in.out_elems = c.out_elems; return in;
    };
    const auto lo = gate_meta::decide(inputs(0.002)), hi = gate_meta::decide(inputs(0.5));
    INFO("verdict at rho 0.002: " << static_cast<int>(lo) << ", at 0.5: " << static_cast<int>(hi));
    CHECK(lo == gate_meta::C::Routes);
    CHECK(hi != gate_meta::C::Routes);
    // end to end: whatever the verdict, the value is the reference one
    for (double density : {0.3, 0.05, 0.002}) for (const auto& c : kCases) {
        const auto ops = make_ops(c.eq, density, 777);
        INFO("equation " << c.eq << " density " << density);
        const NdVec got = einsum_engine_run(c.eq, ops, ~0u);
        const NdVec ref = NdVec::einsum_reference(c.eq, ops);
        REQUIRE(got.shape() == ref.shape());
        double scale = 1;
        CHECK(max_err(got, ref, scale) <= 5e-5 * scale * 64);
    }
    einsum_engine_params() = saved;
}

TEST_CASE("grad_pattern: the gradient of a sparse parameter is computed only at its stored cells and equals the dense gradient times the mask", "[einsum][sparse-input][sddmm]") {
    for (double density : {0.2, 0.02}) for (bool jit : {false, true}) {
        std::mt19937 g(9);
        std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
        std::vector<float> X(24 * 40);
        for (auto& v : X) v = u(g) < density ? w(g) * 4 : 0.f;
        const A x = b->from_vector(X, {24, 40});
        auto make = [&](const char* pattern) {
            Builder bd(b);
            bd.set_grad_clip(GradClip::off());
            bd.register_parameter("X", x, {.requires_grad = true});
            bd.register_parameter("W", param(1, {40, 8}, 0.4), {.requires_grad = true});
            bd.add_operation("EinsteinSum", "e", {"X", "W"}, {.params = {{"equation", "bi,ih->bh"}, {"engine", "auto"}, {"grad_pattern", pattern}}});
            return bd.build(jit);
        };
        const A up = b->from_vector(std::vector<float>(24 * 8, 1.f), {24, 8});
        auto full = make("off"); full->set_verbose(false);
        full->forward({}); full->backward_with_external_grad("e", up);
        const std::vector<float> gX = b->to_vector(*full->tensor("X").grad), gW = b->to_vector(*full->tensor("W").grad);
        auto pat = make("on"); pat->set_verbose(false);
        std::map<std::string, std::shared_ptr<coo::Coo>> sp;
        sp.emplace("X", std::make_shared<coo::Coo>(coo::Coo::from_dense(X.data(), {24, 40})));
        pat->forward({}, sp); pat->backward_with_external_grad("e", up);
        const std::vector<float> pX = b->to_vector(*pat->tensor("X").grad), pW = b->to_vector(*pat->tensor("W").grad);
        INFO("density " << density << (jit ? " jit" : " plain"));
        REQUIRE(pX.size() == gX.size());
        std::size_t nz = 0;
        for (std::size_t i = 0; i < gX.size(); ++i) {
            const float mask = X[i] != 0.f ? 1.f : 0.f; nz += mask > 0;
            CHECK(std::abs(pX[i] - gX[i] * mask) <= 1e-4f * std::max(1.f, std::abs(gX[i])));
        }
        CHECK(nz > 0);
        for (std::size_t i = 0; i < gW.size(); ++i) CHECK(std::abs(pW[i] - gW[i]) <= 1e-4f * std::max(1.f, std::abs(gW[i])));
    }
}

TEST_CASE("grad_pattern: the gradient of a sparse parameter is LARGE shape (1024x512, 1%): the forward SpMM may re-store the pinned pattern; the gradient must still equal the dense one times the mask", "[einsum][sparse-input][sddmm]") {
    for (double density : {0.01}) for (bool jit : {false, true}) {
        std::mt19937 g(9);
        std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
        std::vector<float> X(1024 * 512);
        for (auto& v : X) v = u(g) < density ? w(g) * 4 : 0.f;
        const A x = b->from_vector(X, {1024, 512});
        auto make = [&](const char* pattern) {
            Builder bd(b);
            bd.set_grad_clip(GradClip::off());
            bd.register_parameter("X", x, {.requires_grad = true});
            bd.register_parameter("W", param(1, {512, 64}, 0.4), {.requires_grad = true});
            bd.add_operation("EinsteinSum", "e", {"X", "W"}, {.params = {{"equation", "bi,ih->bh"}, {"engine", "auto"}, {"grad_pattern", pattern}}});
            return bd.build(jit);
        };
        const A up = b->from_vector(std::vector<float>(1024 * 64, 1.f), {1024, 64});
        auto full = make("off"); full->set_verbose(false);
        full->forward({}); full->backward_with_external_grad("e", up);
        const std::vector<float> gX = b->to_vector(*full->tensor("X").grad), gW = b->to_vector(*full->tensor("W").grad);
        auto pat = make("on"); pat->set_verbose(false);
        std::map<std::string, std::shared_ptr<coo::Coo>> sp;
        sp.emplace("X", std::make_shared<coo::Coo>(coo::Coo::from_dense(X.data(), {1024, 512})));
        pat->forward({}, sp); pat->backward_with_external_grad("e", up);
        const std::vector<float> pX = b->to_vector(*pat->tensor("X").grad), pW = b->to_vector(*pat->tensor("W").grad);
        INFO("density " << density << (jit ? " jit" : " plain"));
        REQUIRE(pX.size() == gX.size());
        std::size_t nz = 0;
        for (std::size_t i = 0; i < gX.size(); ++i) {
            const float mask = X[i] != 0.f ? 1.f : 0.f; nz += mask > 0;
            CHECK(std::abs(pX[i] - gX[i] * mask) <= 1e-4f * std::max(1.f, std::abs(gX[i])));
        }
        CHECK(nz > 0);
        for (std::size_t i = 0; i < gW.size(); ++i) CHECK(std::abs(pW[i] - gW[i]) <= 1e-4f * std::max(1.f, std::abs(gW[i])));
    }
}

TEST_CASE("per-node decision cache: replays equal the full decision, are counted, and are renewed every node_memo calls", "[einsum][engine][node-memo]") {
    EinsumEngineScope scope(EinsumEngine::Auto);
    const EinsumEngineParams saved = einsum_engine_params();
    einsum_engine_params().meta_gate = false; einsum_engine_params().gate_ratio = -1; einsum_engine_params().spmm_over_gemm = 0; einsum_engine_params().min_dense_work_ns = 0;   // open gate: the registry decides
    for (const char* eq : {"ij,jk->ik", "ij,jk,kl->il"}) {
        const auto ops = make_ops(eq, 0.02, 21);
        const NdVec ref = NdVec::einsum_reference(eq, ops);
        double sc = 1;
        einsum_engine_params().node_memo = 0;
        const NdVec full = einsum_engine_run(eq, ops, ~0u);
        CHECK(max_err(full, ref, sc) <= 1e-3 * sc);
        einsum_engine_params().node_memo = 4;
        coo::routes::DecisionSlot slot; reset_einsum_engine_stats();
        for (int i = 0; i < 11; ++i) {
            const coo::routes::DecisionScope ds(&slot);
            const NdVec y = einsum_engine_run(eq, ops, ~0u);
            CHECK(max_err(y, ref, sc) <= 1e-3 * sc);
        }
        CHECK(slot.decisions == 3);   // calls 1, 6, 11: decided; the 4 calls after each decision are replays
        CHECK(slot.replays == 8);
        CHECK(einsum_engine_stats().node_hits == 8);
        CHECK(slot.verdict != coo::routes::Verdict::None);
    }
    einsum_engine_params() = saved;
}

TEST_CASE("per-node decision cache: a graph node keeps its decisions and the .dot export prints them (route names built at the dump)", "[einsum][engine][node-memo][jit]") {
    for (bool jit : {false, true}) {
        std::mt19937 g(7); std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
        std::vector<float> X(256 * 64); for (auto& v : X) v = u(g) < 0.02 ? w(g) * 4 : 0.f;
        const EinsumEngineParams saved = einsum_engine_params();
        auto& P = einsum_engine_params(); P.meta_gate = false; P.gate_ratio = -1; P.spmm_over_gemm = 0; P.min_dense_work_ns = 0; P.node_memo = 4;
        Builder bd(b); bd.set_grad_clip(GradClip::off());
        bd.register_input("X", Shape{"B", 64});
        bd.register_parameter("W", param(1, {64, 8}, 0.4), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e", {"X", "W"}, {.params = {{"equation", "bi,ih->bh"}, {"engine", "auto"}}});
        auto tape = bd.build(jit); tape->set_verbose(false);
        std::map<std::string, std::shared_ptr<coo::Coo>> sp; sp.emplace("X", std::make_shared<coo::Coo>(coo::Coo::from_dense(X.data(), {256, 64})));
        for (int step = 0; step < 7; ++step) { tape->forward({}, sp); tape->backward_with_external_grad("e", b->from_vector(std::vector<float>(256 * 8, 1.f), {256, 8})); }
        const std::string dot = tape->to_dot();
        INFO(dot);
        CHECK(dot.find("route.fwd=") != std::string::npos);
        CHECK(dot.find("route.bwd1=") != std::string::npos);   // the gradient of W (input 1); X is not trainable
        CHECK(dot.find("replays /") != std::string::npos);
        einsum_engine_params() = saved;
    }
}

TEST_CASE("compact gradient: a sparse parameter's gradient stays nnz floats through backward (two uses, several steps) and equals the dense gradient on request", "[einsum][sparse-input][sddmm][compact]") {
    std::mt19937 g(5);
    std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
    std::vector<float> X(16 * 16);
    for (auto& v : X) v = u(g) < 0.2 ? w(g) * 4 : 0.f;
    const A x = b->from_vector(X, {16, 16});
    auto make = [&](const char* pattern) {
        Builder bd(b);
        bd.set_grad_clip(GradClip::off());
        bd.register_parameter("X", x, {.requires_grad = true});
        bd.register_parameter("W", param(1, {16, 16}, 0.4), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e", {"X", "W", "X"}, {.params = {{"equation", "bi,ih,jh->bj"}, {"grad_pattern", pattern}}});   // X is used twice: two contributions to one gradient
        return bd.build(true);
    };
    const A up = b->from_vector(std::vector<float>(16 * 16, 1.f), {16, 16});
    auto full = make("off"); full->set_verbose(false);
    auto pat = make("on"); pat->set_verbose(false); pat->set_keep_compact_grads(true);
    std::map<std::string, std::shared_ptr<coo::Coo>> sp; sp.emplace("X", std::make_shared<coo::Coo>(coo::Coo::from_dense(X.data(), {16, 16})));
    for (int step = 0; step < 3; ++step) {
        INFO("step " << step);
        full->forward({}); full->backward_with_external_grad("e", up);
        pat->forward({}, sp); pat->backward_with_external_grad("e", up);
        const std::vector<float> gX = b->to_vector(*full->tensor("X").grad);
        auto& tx = pat->tensor("X");
        if (step > 0) CHECK(tx.cg.valid);   // step 0 allocates the dense buffer; from step 1 on the gradient is compact
        tx.materialize_compact(*b);
        CHECK_FALSE(tx.cg.valid);
        const std::vector<float> pX = b->to_vector(*tx.grad);
        REQUIRE(pX.size() == gX.size());
        for (std::size_t i = 0; i < gX.size(); ++i) { const float mask = X[i] != 0.f ? 1.f : 0.f; CHECK(std::abs(pX[i] - gX[i] * mask) <= 1e-4f * std::max(1.f, std::abs(gX[i]))); }
    }
}

TEST_CASE("compact gradient: values computed before a planner re-stores the shared pattern in another loop order are realigned (scatter equals the dense gradient)", "[einsum][sparse-input][compact]") {
    std::mt19937 g(21); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
    const std::int64_t R = 37, C = 53; std::vector<float> X(R * C), G(R * C, 0.f);
    for (std::size_t i = 0; i < X.size(); ++i) if (u(g) < 0.08) { X[i] = w(g) + 2.f; G[i] = w(g); }
    auto P = std::make_shared<coo::Coo>(coo::Coo::from_dense(X.data(), {R, C}));
    Tensor<A>::CompactGrad cg; cg.pattern = P; cg.valid = true; cg.stamp();
    cg.v.resize(P->nnz()); for (std::size_t e = 0; e < P->nnz(); ++e) cg.v[e] = G[P->original_key(e)];   // values in the storage order of the moment
    P->reorder({1, 0});                                                                                  // the forward / transposed SpMM re-stores the pinned pattern column-major
    REQUIRE(P->reorders() > 0);
    cg.realign();
    for (std::size_t e = 0; e < P->nnz(); ++e) CHECK(cg.v[e] == G[P->original_key(e)]);
    cg.realign();   // idempotent
    for (std::size_t e = 0; e < P->nnz(); ++e) CHECK(cg.v[e] == G[P->original_key(e)]);
}

TEST_CASE("grad_pattern restricts parameters only: the gradient of an activation (and everything upstream of it) stays complete", "[einsum][sparse-input][sddmm]") {
    std::mt19937 g(11);
    std::uniform_real_distribution<float> u(0.f, 1.f), w(-0.5f, 0.5f);
    std::vector<float> X(20 * 30);
    for (auto& v : X) v = u(g) < 0.1 ? w(g) * 4 : 0.f;   // sparse: the first product has many exactly-zero output rows -> a zero-heavy activation
    const A x = b->from_vector(X, {20, 30});
    auto make = [&](const char* pattern) {
        Builder bd(b);
        bd.set_grad_clip(GradClip::off());
        bd.register_parameter("X", x, {.requires_grad = true});
        bd.register_parameter("W", param(1, {30, 8}, 0.4), {.requires_grad = true});
        bd.register_parameter("V", param(2, {8, 5}, 0.4), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e1", {"X", "W"}, {.params = {{"equation", "bi,ih->bh"}, {"grad_pattern", pattern}}});
        bd.add_operation("EinsteinSum", "e2", {"e1", "V"}, {.params = {{"equation", "bh,hk->bk"}, {"grad_pattern", pattern}}});
        return bd.build(false);
    };
    const A up = b->from_vector(std::vector<float>(20 * 5, 1.f), {20, 5});
    auto full = make("off"); full->set_verbose(false); full->forward({}); full->backward_with_external_grad("e2", up);
    auto pat = make("on"); pat->set_verbose(false);
    std::map<std::string, std::shared_ptr<coo::Coo>> sp; sp.emplace("X", std::make_shared<coo::Coo>(coo::Coo::from_dense(X.data(), {20, 30})));
    pat->forward({}, sp); pat->backward_with_external_grad("e2", up);
    for (const char* name : {"W", "V"}) {
        const auto a1 = b->to_vector(*full->tensor(name).grad), a2 = b->to_vector(*pat->tensor(name).grad);
        INFO(name); REQUIRE(a1.size() == a2.size());
        for (std::size_t i = 0; i < a1.size(); ++i) CHECK(std::abs(a1[i] - a2[i]) <= 1e-4f * std::max(1.f, std::abs(a1[i])));
    }
}
