// fit_gate - measures the three ways to run an einsum whose operand may be sparse, fits the cost-model constants with regret weights, trains the regret CART on top of the model, validates on disjoint shapes.
//   routes:  Legacy = the library engine with the operand flagged sparse (NdVec::einsum mask)   Dense = densified/dense route, NO density scan (mask 0: dense_fused star kernels or the GEMM path)
//            Routes = the auto engine with its gate off (count, convert, COO routes)
//   fit_gate measure --grid train|val --index I --csv F        one grid point per process (taskset -c 0);  fit_gate measure --grid train --count
//   fit_gate train --train F --val F [--save tree.txt] [--max-depth 4]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_equation.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gate_meta.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/operands/operand_cache.hpp"
#include <memory>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/cart.hpp"
using namespace logds::AGREE; namespace meta = logds::AGREE::meta;
using clk = std::chrono::steady_clock;

struct Pt { std::string wl; int n; double rho; unsigned seed; int B; int bwd = -1; int bound = 0; };   // bound = 1: the flagged operands are bound sparse inputs (OperandCache::pinned), as in GradientTape::forward(dense, sparse)   // bwd >= 0: the gradient einsum of operand `bwd` (operands: upstream, the other inputs, ones) instead of the forward one
static std::vector<Pt> grid(const std::string& g) {
    std::vector<Pt> v;
    if (g == "trainstar") {   // EXTRA training points for the star family only (appended to the train set; the train grid itself is unchanged so its indices stay valid): sizes and densities that are NOT the experiments' cells (n 64/512/4096, d 0.01/0.1/0.3)
        unsigned seed = 300000;
        for (int S : {32, 96, 160, 256, 384}) for (double d : {0.03, 0.07, 0.12, 0.2, 0.25}) { v.push_back({"star", S, d, seed++, 8}); v.push_back({"star_mixed", S, d, seed++, 8}); }
        const std::size_t nf = v.size();
        for (std::size_t i = 0; i < nf; ++i) for (int w : {1, 2}) { Pt b = v[i]; b.bwd = w; b.seed += 5000; v.push_back(b); }
        const std::size_t nu = v.size();
        for (std::size_t i = 0; i < nu; ++i) { Pt b = v[i]; b.bound = 1; v.push_back(b); }
        return v;
    }
    const bool tr = g == "train";
    const std::vector<int> ns = tr ? std::vector<int>{64, 128, 256, 512, 1024, 2048, 4096, 6144} : std::vector<int>{96, 192, 384, 768, 1536, 3072, 5000};
    const std::vector<double> ds = tr ? std::vector<double>{0.002, 0.005, 0.02, 0.05, 0.15, 0.3} : std::vector<double>{0.003, 0.01, 0.03, 0.1, 0.2};
    const std::vector<int> Bs = tr ? std::vector<int>{64, 256, 1024, 4096} : std::vector<int>{128, 512, 2048};
    unsigned seed = tr ? 100 : 900;
    for (const char* w : {"spmm", "chain3"}) for (int n : ns) for (double d : ds) for (int B : Bs) v.push_back({w, n, d, seed++, B});
    for (int S : tr ? std::vector<int>{64, 512, 2048, 4096} : std::vector<int>{128, 1024, 3000}) for (double d : ds) { v.push_back({"star", S, d, seed++, 8}); v.push_back({"star_mixed", S, d, seed++, 8}); }
    for (int n : ns) for (double d : ds) for (int B : Bs) v.push_back({"batched", n, d, seed++, B});
    for (int n : tr ? std::vector<int>{256, 512, 1024, 2048, 4096} : std::vector<int>{384, 768, 1536, 3072}) for (double d : ds) for (int B : tr ? std::vector<int>{256, 1024} : std::vector<int>{512, 2048}) v.push_back({"batched_wide", n, d, seed++, B});   // few batches, many rows (the I axis = n)
    const std::size_t nf = v.size();   // the gradient einsums of the parameters (what the backward pass of the tape runs): same shapes, the equation of EinsumSpec::grad_plan
    for (std::size_t i = 0; i < nf; ++i) {
        const Pt q = v[i]; const bool star = q.wl.rfind("star", 0) == 0;
        (void)star;   // every batch size: the failing end-to-end case was a B=1024 chain3 gradient at low density
        const std::vector<int> which = (q.wl == "spmm" || q.wl == "batched" || q.wl == "batched_wide") ? std::vector<int>{1} : std::vector<int>{1, 2};
        for (int w : which) { Pt b = q; b.bwd = w; b.seed += 5000; v.push_back(b); }
    }
    const std::size_t nu = v.size();   // every point again with BOUND sparse inputs (no count, no conversion for the routes): what the engine sees when the caller binds COO tensors
    for (std::size_t i = 0; i < nu; ++i) { Pt b = v[i]; b.bound = 1; v.push_back(b); }
    return v;
}
template <class F> double med_ms(F&& f, double min_time) {
    f(); std::vector<double> t; const auto t0 = clk::now();
    do { const auto a = clk::now(); f(); t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count()); } while (t.size() < 7 || std::chrono::duration<double>(clk::now() - t0).count() < min_time);
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
static NdVec make(IntShape sh, double rho, unsigned seed) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> u(-1.f, 1.f); std::uniform_real_distribution<double> z(0, 1);
    std::size_t n = 1; for (auto d : sh) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n); for (auto& x : v) x = z(g) < rho ? u(g) : 0.f;
    return NdVec(sh, FloatBuf::copy_of(v.data(), v.size()));
}
static double maxrel(const NdVec& a, const NdVec& ref) {
    double m = 0, e = 0; for (std::size_t i = 0; i < ref.size(); ++i) m = std::max(m, (double)std::abs(ref.values().data()[i]));
    for (std::size_t i = 0; i < ref.size() && i < a.size(); ++i) e = std::max(e, (double)std::abs(a.values().data()[i] - ref.values().data()[i]));
    return e / std::max(m, 1e-6);
}
static int measure(const std::string& g, int index, const std::string& csv, double min_time) {
    const auto pts = grid(g);
    if (index < 0) { std::printf("%zu\n", pts.size()); return 0; }
    const Pt p = pts.at(static_cast<std::size_t>(index));
    coo::routes::set_cold(true); coo::routes::clear_feedback();   // exactly bench_yaml --cold: no feedback is read or recorded. Without it the dense/legacy timings leave feedback for the query and the routes timing falls to the complete (slow, ~300 us) decision instead of the fast path (~13 us): small points were labelled Dense by decision overhead alone
    const coo::routes::PhaseScope bwd_phase(p.bwd >= 0 ? 1 : 0);   // a gradient einsum is a backward case for the registry (backward student / experts / gate feature), exactly as in the tape
    std::string eq; std::vector<NdVec> ops; std::uint32_t mask = 0;
    if (p.wl == "spmm") { eq = "bi,ih->bh"; ops = {make({p.B, p.n}, p.rho, p.seed), make({p.n, 64}, 1, p.seed + 1)}; mask = 1; }
    else if (p.wl == "chain3") { eq = "bi,ih,hk->bk"; ops = {make({p.B, p.n}, p.rho, p.seed), make({p.n, 64}, 1, p.seed + 1), make({64, 32}, 1, p.seed + 2)}; mask = 1; }
    else if (p.wl == "batched") { const int Bb = p.B / 16, K = p.n / 8; eq = "bik,bkj->bij"; ops = {make({Bb, 64, K}, p.rho, p.seed), make({Bb, K, 32}, 1, p.seed + 1)}; mask = 1; }
    else if (p.wl == "batched_wide") { const int Bb = p.B / 64, K = p.n / 4; eq = "bik,bkj->bij"; ops = {make({Bb, p.n, K}, p.rho, p.seed), make({Bb, K, 32}, 1, p.seed + 1)}; mask = 1; }
    else if (p.wl == "star_mixed") { eq = "sbx,sby,sbz->s"; ops = {make({p.n, p.B, 16}, p.rho, p.seed), make({p.n, p.B, 16}, std::min(0.5, 3 * p.rho), p.seed + 1), make({p.n, p.B, 16}, 1.0, p.seed + 2)}; mask = 3; }   // one operand dense, two sparse with different densities
    else { eq = "sbx,sby,sbz->s"; for (int j = 0; j < 3; ++j) ops.push_back(make({p.n, p.B, 16}, p.rho, p.seed + j)); mask = 7; }
    std::string wlname = p.wl;
    if (p.bwd >= 0) {
        const NdVec fwd = NdVec::einsum(eq, ops, 0);
        const auto plan = EinsumSpec::parse(eq, ops.size()).grad_plan(static_cast<std::size_t>(p.bwd));
        std::vector<NdVec> gops{make(fwd.shape(), 1.0, p.seed + 77)}; for (std::size_t j = 0; j < ops.size(); ++j) if (static_cast<int>(j) != p.bwd) gops.push_back(ops[j]);
        for (char label : plan.ones_labels) { const std::size_t ax = EinsumSpec::parse(eq, ops.size()).inputs[static_cast<std::size_t>(p.bwd)].find(label); { const std::int64_t len = ops[static_cast<std::size_t>(p.bwd)].shape()[ax]; gops.push_back(NdVec(IntShape{len}, FloatBuf::filled(static_cast<std::size_t>(len), 1.f))); } }
        mask = einsum_grad_mask(mask, static_cast<std::size_t>(p.bwd), ops.size()); eq = plan.equation; ops = std::move(gops); wlname = p.wl + "_bwd";
    }
    std::vector<IntShape> shapes; std::vector<double> rho; std::vector<bool> cand; double numel_flag = 0, rho_flag = 0, rho_max = 0, rho_min = 1; int nflag = 0;
    for (std::size_t k = 0; k < ops.size(); ++k) {
        shapes.push_back(ops[k].shape()); std::size_t nz = 0; const float* d = ops[k].values().data(); for (std::size_t i = 0; i < ops[k].size(); ++i) nz += d[i] != 0.f;
        const bool f = (mask >> k) & 1u; rho.push_back(f ? double(nz) / double(ops[k].size()) : 1.0); cand.push_back(f && rho.back() <= einsum_engine_params().sparse_max_density);   // exactly the engine's candidate rule: a flagged operand denser than sparse_max_density stays dense and is not a feature
        if (f && rho.back() <= einsum_engine_params().sparse_max_density) { numel_flag += double(ops[k].size()); rho_flag += rho.back(); rho_max = std::max(rho_max, rho.back()); rho_min = std::min(rho_min, rho.back()); ++nflag; }
    }
    const NdVec::EinsumCost c = NdVec::estimate_einsum_cost(eq, shapes, rho, cand, false);
    auto& P = einsum_engine_params(); P.memo_revalidate = 0; P.meta_gate = false;   // the routes are measured with the gate OFF (and the hand-set gate cleared below), never through the tree under training
    NdVec ref, y1, y2;
    auto t_legacy = [&] { EinsumEngineScope s(EinsumEngine::Legacy); ref = einsum_engine_run(eq, ops, mask, nullptr); };
    auto t_dense = [&] { EinsumEngineScope s(EinsumEngine::Auto); y1 = einsum_engine_run(eq, ops, 0, nullptr); };
    std::vector<std::unique_ptr<OperandCache>> own; std::vector<OperandCache*> cptr;
    if (p.bound) for (std::size_t k = 0; k < ops.size(); ++k) {
        own.push_back(std::make_unique<OperandCache>()); cptr.push_back(own.back().get());
        if ((mask >> k) & 1u) { coo::Dims dims(ops[k].shape().begin(), ops[k].shape().end()); own.back()->pinned = std::make_shared<coo::Coo>(coo::Coo::from_dense(ops[k].values().data(), dims)); }
    }
    coo::routes::DecisionSlot node_slot;   // the graph node of the deployment: it replays its decision (node_memo calls out of node_memo+1), so that is the cost the label must carry
    auto t_routes = [&] { const coo::routes::DecisionScope node(&node_slot); EinsumEngineScope s(EinsumEngine::Auto); P.gate_ratio = -1; P.spmm_over_gemm = 0; P.min_dense_work_ns = 0;   /* exactly --open-gate: no hand-set pre-gate (the spmm_over_gemm one declined every batched / spmm point to dense, so "Routes" was a dense timing) */ y2 = einsum_engine_run(eq, ops, mask, p.bound ? &cptr : nullptr); };
    const double ml = med_ms(t_legacy, min_time), md = med_ms(t_dense, min_time);
    reset_einsum_engine_stats(); P.memo_revalidate = 0;
    const double mr = med_ms(t_routes, min_time);
    if (std::getenv("FIT_GATE_STATS")) { const auto st = einsum_engine_stats(); std::fprintf(stderr, "routes run: calls %llu auto_used %llu gated_dense %llu gated_legacy %llu gated_tiny %llu fallback_dense %llu fallback_other %llu memo_hits %llu\n", (unsigned long long)st.calls, (unsigned long long)st.auto_used, (unsigned long long)st.gated_dense, (unsigned long long)st.gated_legacy, (unsigned long long)st.gated_tiny, (unsigned long long)st.fallback_dense, (unsigned long long)st.fallback_other, (unsigned long long)st.memo_hits); }
    std::ofstream fo; std::ostream* os = &std::cout; bool fresh = false;
    if (!csv.empty()) { fresh = !std::ifstream(csv).good() || std::ifstream(csv).peek() == std::ifstream::traits_type::eof(); fo.open(csv, std::ios::app); os = &fo; }
    if (fresh) *os << "grid,wl,n,B,rho,rho_max,rho_min,nops,numel_flag,dense_ns,sparse_ns,fact_ns,out_elems,t_legacy,t_dense,t_routes,err_dense,err_routes,bound,bwd\n";
    *os << g << ',' << wlname << ',' << p.n << ',' << p.B << ',' << rho_flag / std::max(nflag, 1) << ',' << rho_max << ',' << rho_min << ',' << ops.size() << ',' << numel_flag << ',' << std::min(c.dense_ns, 1e299) << ',' << std::min(c.sparse_ns, 1e299) << ',' << std::min(c.factorised_ns, 1e299) << ',' << c.out_elems << ','
        << ml << ',' << md << ',' << mr << ',' << maxrel(y1, ref) << ',' << maxrel(y2, ref) << ',' << p.bound << ',' << (p.bwd >= 0 ? 1 : 0) << '\n';
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
namespace gm = logds::AGREE::gate_meta;
using gm::F; using gm::C;
using Smp = meta::Sample<F, C>;
struct Row { std::string wl; gm::Inputs in; double t[3]; };
static std::vector<Row> read(const std::string& path) {
    std::ifstream f(path); std::string line; std::vector<Row> v; std::getline(f, line);
    while (std::getline(f, line)) {
        std::stringstream ss(line); std::string c; std::vector<std::string> x; while (std::getline(ss, c, ',')) x.push_back(c);
        if (x.size() < 18) continue;
        Row r; r.wl = x[1]; r.in.rho = std::stod(x[4]); r.in.rho_max = std::stod(x[5]); r.in.rho_min = std::stod(x[6]); r.in.numel_flag = std::stod(x[8]); r.in.dense_ns = std::stod(x[9]); r.in.sparse_ns = std::stod(x[10]); r.in.fact_ns = std::stod(x[11]); r.in.out_elems = std::stod(x[12]);
        if (x.size() >= 20) { r.in.bound = std::stod(x[18]); r.in.bwd = std::stod(x[19]); } r.in.nops = std::stod(x[7]);
        r.in.star = r.wl == "star" || r.wl == "star_mixed"; r.t[0] = std::stod(x[13]); r.t[1] = std::stod(x[14]); r.t[2] = std::stod(x[15]); v.push_back(r);
    }
    return v;
}
// weighted least squares  y ~ sum_j beta_j * x_j   (normal equations, tiny)
static std::vector<double> wls(const std::vector<std::vector<double>>& X, const std::vector<double>& y, const std::vector<double>& w) {
    const std::size_t p = X.empty() ? 0 : X[0].size(); std::vector<std::vector<double>> A(p, std::vector<double>(p + 1, 0.0));
    for (std::size_t i = 0; i < X.size(); ++i) for (std::size_t a = 0; a < p; ++a) { for (std::size_t b = 0; b < p; ++b) A[a][b] += w[i] * X[i][a] * X[i][b]; A[a][p] += w[i] * X[i][a] * y[i]; }
    for (std::size_t a = 0; a < p; ++a) A[a][a] += 1e-12;
    for (std::size_t a = 0; a < p; ++a) { std::size_t m = a; for (std::size_t r = a + 1; r < p; ++r) if (std::abs(A[r][a]) > std::abs(A[m][a])) m = r; std::swap(A[a], A[m]);
        for (std::size_t r = 0; r < p; ++r) if (r != a) { const double f = A[r][a] / A[a][a]; for (std::size_t c = a; c <= p; ++c) A[r][c] -= f * A[a][c]; } }
    std::vector<double> b(p); for (std::size_t a = 0; a < p; ++a) b[a] = A[a][p] / A[a][a];
    for (double& v : b) v = std::max(v, 0.0);
    return b;
}
// star_dense = false reproduces the previous model (the dense time of a star predicted from the planner's dense estimate)
static gm::Model fit(const std::vector<Row>& rows, bool weighted, bool star_dense) {
    std::vector<std::vector<double>> Xl, Xd, Xr; std::vector<double> yl, yd, yr, wl, wd, wr;
    for (const Row& r : rows) {
        const double best = std::min({r.t[0], r.t[1], r.t[2]}); double second = 1e300; for (double t : r.t) if (t > best) second = std::min(second, t);
        const double boost = weighted ? 1.0 + 4.0 * std::exp(-2.0 * std::abs(std::log(std::min(second, 1e6) / best))) : 1.0;   // samples whose two best routes are close are where the regret is decided
        auto add = [&](std::vector<std::vector<double>>& X, std::vector<double>& y, std::vector<double>& w, std::vector<double> x, double t) { X.push_back(x); y.push_back(t); w.push_back(boost / (t * t)); };   // relative-error weights
        const auto& in = r.in; const bool st = in.star && star_dense;
        add(Xl, yl, wl, {std::min({in.dense_ns, in.sparse_ns, in.fact_ns}) * 1e-6, 1.0}, r.t[0]);
        add(Xd, yd, wd, {st ? 0.0 : in.dense_ns * 1e-6, st ? in.numel_flag * 1e-6 : 0.0, 1.0}, r.t[1]);
        add(Xr, yr, wr, {in.rho * in.dense_ns * 1e-6, in.numel_flag * 1e-6, 1.0}, r.t[2]);
    }
    gm::Model m; const auto bl = wls(Xl, yl, wl), bd = wls(Xd, yd, wd), br = wls(Xr, yr, wr);
    m.l[0] = bl[0]; m.l[1] = bl[1]; m.d[0] = bd[0]; m.d[1] = bd[1]; m.d[2] = bd[2]; m.r[0] = br[0]; m.r[1] = br[1]; m.r[2] = br[2];
    if (!star_dense) { gm::Model q = m; (void)q; }
    return m;
}
static Smp sample(const gm::Model& m, const Row& r, bool star_dense) {
    gm::Inputs in = r.in; if (!star_dense) in.star = false;
    Smp s; s.x = gm::features(m, in); for (int c = 0; c < 3; ++c) s.cost[c] = r.t[c]; return s;
}
static void report(const char* name, const std::vector<Row>& rows, const gm::Model& m, const meta::RegretTree<F, C>* tree, bool star_dense) {
    double orc = 0, mod = 0, cart = 0, oldgate = 0, fixed[3] = {0, 0, 0}, rel_err[3] = {0, 0, 0}; std::map<std::string, std::array<double, 5>> per;
    for (const Row& r : rows) {
        gm::Inputs in = r.in; if (!star_dense) in.star = false;
        const double best = *std::min_element(r.t, r.t + 3); orc += best; for (int c = 0; c < 3; ++c) fixed[c] += r.t[c];
        const double pm[3] = {gm::pred_legacy(m, in), gm::pred_dense(m, in), gm::pred_routes(m, in)}; const int am = int(std::min_element(pm, pm + 3) - pm); mod += r.t[am];
        for (int c = 0; c < 3; ++c) rel_err[c] += std::abs(pm[c] - r.t[c]) / r.t[c];
        {   // the gate the engine runs today (einsum_engine.cpp): Dense when the planner's dense estimate is <= ratio x its best sparse estimate, else the COO routes
            double sp = std::min(r.in.sparse_ns, r.in.fact_ns), ratio = 0.5;
            if (r.wl == "spmm" || r.wl == "batched") { const double q = 6.0 * r.in.rho * r.in.dense_ns + 0.6 * r.in.numel_flag; if (q < sp) { sp = q; ratio = 1.0; } }
            oldgate += r.in.dense_ns <= ratio * sp ? r.t[1] : r.t[2];
        }
        double ct = r.t[am]; if (tree) ct = r.t[meta::idx(tree->predict(sample(m, r, star_dense).x).choice)]; cart += ct;
        auto& a = per[r.wl]; a[0] += best; a[1] += r.t[am]; a[2] += ct; a[3] += r.t[0]; a[4] += r.t[2];
    }
    std::printf("[%s] %zu points | total ms: oracle %.1f | model-argmin %.1f (regret %+.1f%%) | model+CART %.1f (regret %+.1f%%) | TODAY'S GATE %+.1f%% | always Legacy %+.1f%% | always Dense %+.1f%%\n", name, rows.size(), orc, mod, 100 * (mod / orc - 1), cart, 100 * (cart / orc - 1), 100 * (oldgate / orc - 1), 100 * (fixed[0] / orc - 1), 100 * (fixed[1] / orc - 1));
    std::printf("    mean relative error of the model: legacy %.0f%%  dense %.0f%%  routes %.0f%%\n", 100 * rel_err[0] / rows.size(), 100 * rel_err[1] / rows.size(), 100 * rel_err[2] / rows.size());
    for (auto& [w, a] : per) std::printf("    %-11s oracle %8.2f | model %+7.1f%% | model+CART %+7.1f%% | always legacy %+7.1f%% | always routes %+7.1f%%\n", w.c_str(), a[0], 100 * (a[1] / a[0] - 1), 100 * (a[2] / a[0] - 1), 100 * (a[3] / a[0] - 1), 100 * (a[4] / a[0] - 1));
}
int main(int argc, char** argv) {
    std::map<std::string, std::string> o; std::string mode = argc > 1 ? argv[1] : "";
    for (int i = 2; i + 1 < argc; i += 2) o[argv[i]] = argv[i + 1];
    if (mode == "measure") return measure(o["--grid"], o.count("--count") ? -1 : (o.count("--index") ? std::stoi(o["--index"]) : -1), o["--csv"], o.count("--min-time") ? std::stod(o["--min-time"]) : 0.15);
    if (mode == "count") { std::printf("%zu\n", grid(o["--grid"]).size()); return 0; }
    if (mode == "train") {
        const auto tr = read(o["--train"]), va = read(o["--val"]); const int depth = o.count("--max-depth") ? std::stoi(o["--max-depth"]) : 4; const std::size_t ms = o.count("--min-samples") ? std::stoul(o["--min-samples"]) : 4;
        for (int variant = 0; variant < 2; ++variant) {   // 0: previous model (dense star from the planner estimate); 1: dense star = fused-kernel cost
            const bool sd = variant == 1;
            const gm::Model m = fit(tr, true, sd);
            std::printf("\n================ %s ================\nconstants (weighted fit):\n  legacy  t = %.3g * min_est_ms + %.3g\n  dense   t = %.3g * dense_est_ms[non-star] + %.3g * numel[M][star] + %.3g\n  routes  t = %.3g * rho*dense_est_ms + %.3g * numel[M] + %.3g\n",
                        sd ? "NEW: star dense = fused-kernel cost" : "OLD: star dense from the planner estimate", m.l[0], m.l[1], m.d[0], m.d[1], m.d[2], m.r[0], m.r[1], m.r[2]);
            std::vector<Smp> ts; for (const Row& r : tr) ts.push_back(sample(m, r, sd));
            meta::RegretTree<F, C> tree; tree.train(ts, {.max_depth = depth, .min_samples = ms});
            report("train", tr, m, &tree, sd); report("VALIDATION (disjoint shapes, densities, seeds)", va, m, &tree, sd);
            // cross-validation over train+val pooled, folds interleaved: how stable is the tree?
            std::vector<Smp> all = ts; for (const Row& r : va) all.push_back(sample(m, r, sd));
            const auto cv = meta::RegretTree<F, C>::cross_validate(all, 5, {.max_depth = depth, .min_samples = ms});
            std::printf("  5-fold CV over all %zu points: tree %.1f ms vs oracle %.1f (%+.1f%%), best constant %.1f (%+.1f%%)\n", all.size(), cv.tree, cv.oracle, 100 * (cv.tree / cv.oracle - 1), cv.best_constant, 100 * (cv.best_constant / cv.oracle - 1));
            if (sd) { std::printf("\n== tree ==\n%s", tree.rules().c_str()); if (o.count("--save")) std::ofstream(o["--save"]) << gm::dump_text(m, tree); }
        }
        return 0;
    }
    std::fprintf(stderr, "usage: fit_gate measure --grid train|val (--count | --index I) --csv F | train --train F --val F [--save F]\n"); return 2;
}
