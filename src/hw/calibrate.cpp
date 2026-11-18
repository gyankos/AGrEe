#include "logds/AGREE/hw/calibrate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <ostream>
#include <array>
#include <random>

#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"

namespace logds::AGREE::coo {
namespace {
using Clock = std::chrono::steady_clock;
double g_ridge = 1.0, g_llc = 8e6;   // N* of the GEMM kernel, chosen by variable projection on the bare-GEMM timings

// Weighted non-negative least squares for a handful of features: enumerate the active sets (2^p, p <= 4), solve the normal equations, keep the feasible one of least weighted SSE.
std::vector<double> nnls(const std::vector<std::vector<double>>& X, const std::vector<double>& y, const std::vector<double>& w) {
    const std::size_t p = X.empty() ? 0 : X[0].size();
    std::vector<double> best(p, 0.0);
    double best_sse = 1e300;
    for (unsigned mask = 1; mask < (1u << p); ++mask) {
        std::vector<std::size_t> idx;
        for (std::size_t j = 0; j < p; ++j) if (mask >> j & 1u) idx.push_back(j);
        const std::size_t q = idx.size();
        std::vector<std::vector<double>> A(q, std::vector<double>(q + 1, 0.0));
        for (std::size_t r = 0; r < X.size(); ++r)
            for (std::size_t a = 0; a < q; ++a) {
                for (std::size_t b = 0; b < q; ++b) A[a][b] += w[r] * w[r] * X[r][idx[a]] * X[r][idx[b]];
                A[a][q] += w[r] * w[r] * X[r][idx[a]] * y[r];
            }
        bool ok = true;   // Gaussian elimination with partial pivoting
        for (std::size_t c = 0; c < q && ok; ++c) {
            std::size_t piv = c;
            for (std::size_t r = c + 1; r < q; ++r) if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
            if (std::fabs(A[piv][c]) < 1e-300) { ok = false; break; }
            std::swap(A[c], A[piv]);
            for (std::size_t r = 0; r < q; ++r) if (r != c) { const double f = A[r][c] / A[c][c]; for (std::size_t k = c; k <= q; ++k) A[r][k] -= f * A[c][k]; }
        }
        if (!ok) continue;
        std::vector<double> c(p, 0.0);
        for (std::size_t a = 0; a < q; ++a) { c[idx[a]] = A[a][q] / A[a][a]; if (!(c[idx[a]] >= 0.0)) ok = false; }
        if (!ok) continue;
        double sse = 0;
        for (std::size_t r = 0; r < X.size(); ++r) { double f = 0; for (std::size_t j = 0; j < p; ++j) f += c[j] * X[r][j]; sse += w[r] * w[r] * (f - y[r]) * (f - y[r]); }
        if (sse < best_sse) { best_sse = sse; best = c; }
    }
    return best;
}
struct Point { double M, K, N, nnz; double t[3]; double bare; int group; };   // bare = sgemm on a prebuilt dense A (ns)   // t: mkl, gemm, join (ns); <0 = not measured
enum { kMkl = 0, kGemm = 1, kJoin = 2 };
std::vector<double> feats(int r, const Point& d) {
    if (r == kMkl) return {1.0, d.nnz * d.N, d.M, d.M * d.N};
    if (r == kGemm) return {1.0, d.M * d.K * std::max(d.N, g_ridge), d.K * d.N, d.M * d.N, d.nnz, d.M * d.K};
    return {1.0, d.nnz * d.N, d.M * d.N, d.M};
}
double dot(const std::vector<double>& a, const std::vector<double>& b) { double s = 0; for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s; }
}  // namespace

bool calibrate(const CalibrateOptions& opt, CalibrateReport* rep) {
    CalibrateReport R;
    g_ridge = 1.0; g_llc = 8e6;
    const auto T0 = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - T0).count(); };
    const bool have_mkl = mkl::available();
    struct Case { std::int64_t M, K, N; double dens; };
    std::vector<Case> cases;
    for (std::int64_t K : {16, 64, 256, 1024})
        for (std::int64_t M : {64, 256, 1024, 4096, 16384})
            for (std::int64_t N : {4, 32, 128})
                for (double d : {0.001, 0.01, 0.05, 0.2, 0.5}) {
                    const double nnz = static_cast<double>(M) * static_cast<double>(K) * d;
                    if (nnz < 1.0 || static_cast<double>(M) * static_cast<double>(K) > 4.5e6 || (N == 128 && static_cast<double>(M) * static_cast<double>(K) > 1.1e6)) continue;
                    cases.push_back({M, K, N, d});
                }
    std::sort(cases.begin(), cases.end(), [](const Case& a, const Case& b) { return static_cast<double>(a.M) * static_cast<double>(a.K) * static_cast<double>(a.N) < static_cast<double>(b.M) * static_cast<double>(b.K) * static_cast<double>(b.N); });
    // very large dense images (beyond the last-level cache): where fresh-page / DRAM cost of the conversion shows; skipped when the image would not fit comfortably in the budget
    for (std::int64_t K : {1000}) for (std::int64_t M : {8000, 20000, 50000}) {
        if (static_cast<double>(M) * static_cast<double>(K) * 8.0 > 0.4 * static_cast<double>(memory::budget_bytes())) continue;
        cases.push_back({M, K, 4, 0.001});
    }
    std::mt19937_64 g(opt.seed);
    std::uniform_real_distribution<float> uv(-1.f, 1.f), up(0.f, 1.f);
    std::vector<Point> pts;
    const DispatchConstants saved = dispatch_constants();
    const Strategy routes[3] = {Strategy::MklSpmm, Strategy::Gemm, Strategy::SparseJoin};
    for (const Case& c : cases) {
        if (elapsed() > opt.budget_s) { R.note = "time budget reached after " + std::to_string(pts.size()) + " cases"; break; }
        std::vector<std::int64_t> co; std::vector<float> va;
        for (std::int64_t i = 0; i < c.M; ++i) for (std::int64_t k = 0; k < c.K; ++k) if (up(g) < c.dens) { co.push_back(i); co.push_back(k); va.push_back(uv(g)); }
        if (va.empty()) continue;
        Coo A = Coo::from_triplets({c.M, c.K}, co.data(), va.data(), va.size());
        std::vector<float> B(static_cast<std::size_t>(c.K * c.N));
        for (auto& x : B) x = uv(g);
        std::vector<Arg> args(2);
        args[0].sparse = &A; args[1].dense = B.data(); args[1].dense_dims = {c.K, c.N};
        Point P{static_cast<double>(c.M), static_cast<double>(c.K), static_cast<double>(c.N), static_cast<double>(va.size()), {-1, -1, -1}, -1, 0};
        P.group = static_cast<int>(std::floor(std::log10(P.M * P.K)));   // size group = decade of M*K
        for (int r = 0; r < 3; ++r) {
            if (r == kMkl && !have_mkl) continue;
            AutoOptions o; o.force = static_cast<int>(routes[r]);
            try {
                (void)einsum_auto_dense("ij,jk->ik", args, nullptr, o);   // warm-up (also builds caches that a long-lived process would hold)
                const auto t1 = Clock::now(); (void)einsum_auto_dense("ij,jk->ik", args, nullptr, o);
                const double one = std::chrono::duration<double, std::nano>(Clock::now() - t1).count();
                const int reps = static_cast<int>(std::clamp(2e7 / std::max(one, 1.0), 3.0, static_cast<double>(opt.reps)));
                std::vector<double> ts;
                for (int i = 0; i < reps; ++i) { const auto a = Clock::now(); (void)einsum_auto_dense("ij,jk->ik", args, nullptr, o); ts.push_back(std::chrono::duration<double, std::nano>(Clock::now() - a).count()); }
                std::sort(ts.begin(), ts.end());
                P.t[r] = ts[ts.size() / 2];
            } catch (const std::exception&) { P.t[r] = -1; }
        }
        {   // bare GEMM on the dense image, no conversion: isolates  C0 + c_compute*MNK + c_pack*KN + c_scale*MN
            std::vector<float> Ad(static_cast<std::size_t>(c.M * c.K), 0.f), Cc(static_cast<std::size_t>(c.M * c.N));
            for (std::size_t i = 0; i < va.size(); ++i) Ad[static_cast<std::size_t>(co[2 * i] * c.K + co[2 * i + 1])] = va[i];
            kernels::sgemm(false, false, c.M, c.N, c.K, Ad.data(), B.data(), Cc.data(), 0.f);
            const auto t1 = Clock::now(); kernels::sgemm(false, false, c.M, c.N, c.K, Ad.data(), B.data(), Cc.data(), 0.f);
            const double one = std::chrono::duration<double, std::nano>(Clock::now() - t1).count();
            const int reps = static_cast<int>(std::clamp(2e7 / std::max(one, 1.0), 3.0, static_cast<double>(opt.reps)));
            std::vector<double> ts;
            for (int i = 0; i < reps; ++i) { const auto a = Clock::now(); kernels::sgemm(false, false, c.M, c.N, c.K, Ad.data(), B.data(), Cc.data(), 0.f); ts.push_back(std::chrono::duration<double, std::nano>(Clock::now() - a).count()); }
            std::sort(ts.begin(), ts.end()); P.bare = ts[ts.size() / 2];
        }
        pts.push_back(P);
        if (opt.log && pts.size() % 20 == 0) *opt.log << "calibrate: " << pts.size() << " cases, " << elapsed() << " s\n";
    }
    R.points = pts.size();
    if (!opt.dump_csv.empty()) { std::ofstream f(opt.dump_csv); f << "M,K,N,nnz,mkl_ns,gemm_ns,join_ns,bare_gemm_ns\n"; for (const Point& d : pts) f << d.M << ',' << d.K << ',' << d.N << ',' << d.nnz << ',' << d.t[0] << ',' << d.t[1] << ',' << d.t[2] << ',' << d.bare << '\n'; }
    // fits
    const char* rn[3] = {"mkl_spmm", "gemm", "sparse_join"};
    const std::vector<std::string> fn[3] = {{"fixed_ns", "per_nnz_col_ns", "per_row_ns", "per_out_cell_ns"}, {"fixed_ns", "per_mac_ns", "unused", "pack_per_B_elem_ns", "out_per_C_elem_ns", "scatter_per_nnz_ns", "zero_per_cell_ns"}, {"fixed_ns", "per_nnz_col_ns", "per_out_cell_ns", "per_row_ns"}};
    std::vector<double> coef[3];
    bool sane = pts.size() >= 12;
    for (int r = 0; r < 3; ++r) {
        if (r == kMkl && !have_mkl) continue;
        std::vector<std::vector<double>> X; std::vector<double> y, w;
        for (const Point& d : pts) if (d.t[r] > 0) { X.push_back(feats(r, d)); y.push_back(d.t[r]); w.push_back(1.0 / d.t[r]); }
        if (X.size() < 8) { sane = false; continue; }
        coef[r] = nnls(X, y, w);
        double s2 = 0;
        for (std::size_t i = 0; i < X.size(); ++i) { const double f = std::max(dot(coef[r], X[i]), 1e-9); const double l = std::log(f / y[i]); s2 += l * l; }
        CalibrateReport::Fit F; F.route = rn[r]; F.names = fn[r]; F.coef = coef[r]; F.n = X.size(); F.rms_log = std::sqrt(s2 / X.size());
        if (F.rms_log > 1.0) sane = false;   // a model that is off by more than e^1 on average is not a model of this machine
        R.fits.push_back(F);
    }
    // the GEMM route = bare GEMM + conversion: fit the bare part on its own timings, then the conversion on what is left of the route time
    std::vector<double> bare_c, conv_c;
    {
        std::vector<std::vector<double>> X, Z; std::vector<double> y, wy, r, wr;
        for (const Point& d : pts) if (d.bare > 0 && d.t[kGemm] > 0) {
            X.push_back({1.0, d.M * d.K * d.N, d.K * d.N, d.M * d.N}); y.push_back(d.bare); wy.push_back(1.0 / d.bare);
            Z.push_back({1.0, d.nnz, d.M * d.K, 0.0}); r.push_back(std::max(d.t[kGemm] - d.bare, 1.0)); wr.push_back(1.0 / d.t[kGemm]);
        }
        if (X.size() >= 8) {
            // variable projection: for each candidate ridge N* the model is linear (C0 + c*M*K*max(N,N*) + pack*K*N + scale*M*N); keep the N* of least weighted SSE
            std::vector<const Point*> used; for (const Point& d : pts) if (d.bare > 0 && d.t[kGemm] > 0) used.push_back(&d);
            double best_sse = 1e300;
            for (double ns : {1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 48.0, 64.0}) {
                for (std::size_t i = 0; i < X.size(); ++i) X[i][1] = used[i]->M * used[i]->K * std::max(used[i]->N, ns);
                const std::vector<double> c = nnls(X, y, wy); double sse = 0;
                for (std::size_t i = 0; i < X.size(); ++i) { const double e = (dot(c, X[i]) - y[i]) * wy[i]; sse += e * e; }
                if (sse < best_sse) { best_sse = sse; bare_c = c; g_ridge = ns; }
            }
            for (std::size_t i = 0; i < X.size(); ++i) X[i][1] = used[i]->M * used[i]->K * std::max(used[i]->N, g_ridge);
            {   // beyond-cache surcharge: Z[3] = max(0, M*K - C) for C scanned (variable projection), kept at the C of least weighted SSE
                double best2 = 1e300;
                for (double C : {1.25e5, 2.5e5, 5e5, 1e6, 2e6, 4e6, 8e6, 16e6, 32e6}) {
                    for (std::size_t i = 0; i < Z.size(); ++i) Z[i][3] = std::max(0.0, used[i]->M * used[i]->K - C);
                    const std::vector<double> c = nnls(Z, r, wr); double sse = 0;
                    for (std::size_t i = 0; i < Z.size(); ++i) { const double e = (dot(c, Z[i]) - r[i]) * wr[i]; sse += e * e; }
                    if (sse < best2) { best2 = sse; conv_c = c; g_llc = C; }
                }
            }
            double s2 = 0; for (std::size_t i = 0; i < X.size(); ++i) { const double l = std::log(std::max(dot(bare_c, X[i]), 1e-9) / y[i]); s2 += l * l; }
            CalibrateReport::Fit F; F.route = "bare_gemm"; F.names = {"C0_ns", "c_compute_ns_per_mac", "c_pack_ns_per_B_elem", "c_scale_ns_per_C_elem"}; F.note = "ridge N* = " + std::to_string(g_ridge); F.coef = bare_c; F.n = X.size(); F.rms_log = std::sqrt(s2 / X.size());
            if (F.rms_log > 1.0) sane = false;
            R.fits.push_back(F);
            CalibrateReport::Fit G; G.route = "conversion"; G.names = {"fixed_ns", "scatter_per_nnz_ns", "zero_per_cell_ns", "zero_far_ns_per_cell_beyond_C"}; G.coef = conv_c; G.note = "C = " + std::to_string(g_llc) + " cells"; G.n = Z.size(); R.fits.push_back(G);
        } else sane = false;
    }
    // leave-one-size-group-out: does the fit, made without a group, still choose the fastest route there?
    std::map<int, int> groups; for (const Point& d : pts) groups[d.group]++;
    double lg = 0; std::size_t nl = 0;
    for (const auto& [gr, cnt] : groups) {
        (void)cnt;
        std::vector<double> cf[3];
        for (int r = 0; r < 3; ++r) {
            if (r == kMkl && !have_mkl) continue;
            std::vector<std::vector<double>> X; std::vector<double> y, w;
            for (const Point& d : pts) if (d.group != gr && d.t[r] > 0) { X.push_back(feats(r, d)); y.push_back(d.t[r]); w.push_back(1.0 / d.t[r]); }
            if (X.size() >= 8) cf[r] = nnls(X, y, w);
        }
        for (const Point& d : pts) {
            if (d.group != gr) continue;
            int pick = -1, best = -1; double pp = 1e300, bb = 1e300; bool all = true;
            for (int r = 0; r < 3; ++r) {
                if (r == kMkl && !have_mkl) continue;
                if (cf[r].empty() || d.t[r] <= 0) { all = false; break; }
                const double f = dot(cf[r], feats(r, d));
                if (f < pp) { pp = f; pick = r; }
                if (d.t[r] < bb) { bb = d.t[r]; best = r; }
            }
            if (!all) continue;
            ++R.held_out; R.held_out_correct += pick == best; const double rg = d.t[pick] / d.t[best]; lg += std::log(rg); ++nl; R.regret_worst = std::max(R.regret_worst, rg);
        }
    }
    if (nl) R.regret_geo = std::exp(lg / nl);
    if (R.held_out && (R.regret_geo > 1.5)) sane = false;
    // ingest statistics: their cost against the load on this machine; stats_min_nnz = the smallest size where prefix_counts + axis_distinct cost <= 10% of from_keys
    double stats_min = 0;
    {
        CalibrateReport::Fit F; F.route = "ingest_stats"; F.names = {"nnz", "load_ns_per_nnz", "stats_ns_per_nnz"};
        for (std::size_t nnz : {20000ul, 50000ul, 100000ul, 200000ul, 500000ul, 1000000ul}) {
            const int ext = std::max(2, static_cast<int>(std::pow(50.0 * static_cast<double>(nnz), 0.25)));
            std::vector<std::uint64_t> keys(nnz); std::vector<float> vals(nnz, 1.f);
            const std::uint64_t numel = static_cast<std::uint64_t>(ext) * ext * ext * ext;
            for (auto& k : keys) k = g() % numel;
            std::vector<double> tl, ts;
            Coo c;
            for (int rep = 0; rep < 3; ++rep) {
                auto a = Clock::now(); c = Coo::from_keys({ext, ext, ext, ext}, keys, vals); tl.push_back(std::chrono::duration<double, std::nano>(Clock::now() - a).count());
                c.invalidate_csf();
                a = Clock::now(); (void)c.prefix_counts(); (void)c.axis_distinct(); ts.push_back(std::chrono::duration<double, std::nano>(Clock::now() - a).count());
            }
            std::sort(tl.begin(), tl.end()); std::sort(ts.begin(), ts.end());
            F.coef = {static_cast<double>(nnz), tl[1] / static_cast<double>(c.nnz()), ts[1] / static_cast<double>(c.nnz())};
            if (stats_min == 0 && ts[1] <= 0.10 * tl[1]) stats_min = static_cast<double>(nnz);
        }
        if (stats_min == 0) stats_min = 2e6;   // never within 10% in the tried range: use them only on large operands
        F.note = "stats_min_nnz = " + std::to_string(static_cast<long long>(stats_min)); R.fits.push_back(F);
    }
    // multi-factor inner row (MTTKRP: S[i,j,k] x D[j,r] x D[k,r]): the generic kernel pays one multiply and one strided load per dense factor and element, unlike the grouped SIMD
    // kernel of the one-dense-operand case. One constant, fitted on what is left of the join time after the per-step and per-visit terms: beta = argmin sum ((t - fixed - visit*V - beta*x)/t)^2, x = inner elements * dense factors.
    [[maybe_unused]] double mac_multi = -1;
    {
        double num = 0, den = 0;
        std::vector<std::array<double, 3>> pts3;   // t, x, rest
        for (std::int64_t n : {24, 48, 96})
            for (double d : {0.02, 0.1, 0.3})
                for (std::int64_t Rr : {8, 32}) {
                    if (elapsed() > 1.6 * opt.budget_s) break;
                    std::vector<std::int64_t> co; std::vector<float> va;
                    for (std::int64_t a = 0; a < n; ++a) for (std::int64_t b = 0; b < n; ++b) for (std::int64_t c = 0; c < n; ++c) if (up(g) < d) { co.push_back(a); co.push_back(b); co.push_back(c); va.push_back(uv(g)); }
                    if (va.size() < 50) continue;
                    Coo S = Coo::from_triplets({n, n, n}, co.data(), va.data(), va.size());
                    std::vector<float> D1(static_cast<std::size_t>(n * Rr)), D2(D1.size());
                    for (auto& x : D1) x = uv(g);
                    for (auto& x : D2) x = uv(g);
                    std::vector<Arg> args(3);
                    args[0].sparse = &S; args[1].dense = D1.data(); args[1].dense_dims = {n, Rr}; args[2].dense = D2.data(); args[2].dense_dims = {n, Rr};
                    AutoOptions o; o.force = static_cast<int>(Strategy::SparseJoin);
                    try {
                        (void)einsum_auto_dense("abc,bz,cz->az", args, nullptr, o);
                        std::vector<double> ts;
                        for (int i = 0; i < 5; ++i) { const auto a0 = Clock::now(); (void)einsum_auto_dense("abc,bz,cz->az", args, nullptr, o); ts.push_back(std::chrono::duration<double, std::nano>(Clock::now() - a0).count()); }
                        std::sort(ts.begin(), ts.end());
                        const double t = ts[ts.size() / 2];
                        const JoinPlan jp = plan_einsum("abc,bz,cz->az", args);
                        if (!jp.single || jp.inner_nd < 2) continue;
                        const double x = jp.inner * jp.inner_nd, rest = saved.join_fixed_us * 1e3 * jp.steps + saved.join_visit_ns * jp.visits + saved.dense_target * jp.out_elems;
                        pts3.push_back({t, x, rest});
                        num += (t - rest) * x / (t * t); den += x * x / (t * t);
                    } catch (const std::exception&) {}
                }
        if (pts3.size() >= 6 && den > 0 && num > 0) {
            const double beta = num / den;
            double s2 = 0;
            for (auto& q : pts3) s2 += std::pow(std::log(std::max(q[2] + beta * q[1], 1.0) / q[0]), 2);
            CalibrateReport::Fit F; F.route = "join_multi_factor"; F.names = {"mac_ns_per_element_and_factor"}; F.coef = {beta}; F.n = pts3.size(); F.rms_log = std::sqrt(s2 / static_cast<double>(pts3.size()));
            R.fits.push_back(F);
            if (F.rms_log <= 0.7) mac_multi = beta;
        }
    }
    // dense -> COO extraction (what the dense route pays to hand back a sparse result): per element  s + n*p + m*2p(1-p),  p = fraction of non-zeros; the last term is the
    // misprediction of the data-dependent branch. Measured beyond the last-level cache (1<<24 cells), where the large results live.
    std::vector<double> ext_c;
    {
        const std::size_t n = std::size_t(1) << 24;
        std::vector<std::vector<double>> X;
        std::vector<double> y, w;
        std::vector<float> x(n);
        std::uniform_real_distribution<float> U(0.f, 1.f);
        for (double d : {0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.9}) {
            for (auto& v : x) v = U(g) < d ? 1.f : 0.f;
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const auto a = Clock::now();
                const Coo c = Coo::from_dense(x.data(), {static_cast<std::int64_t>(n)});
                best = std::min(best, std::chrono::duration<double, std::nano>(Clock::now() - a).count() / static_cast<double>(n));
                if (c.nnz() == n + 1) std::puts("");
            }
            X.push_back({1.0, d, 2.0 * d * (1.0 - d)}); y.push_back(best); w.push_back(1.0 / (best * best));
        }
        ext_c = nnls(X, y, w);
        double s2 = 0;
        for (std::size_t i = 0; i < X.size(); ++i) { const double pr = ext_c[0] * X[i][0] + ext_c[1] * X[i][1] + ext_c[2] * X[i][2]; s2 += std::pow(std::log(std::max(pr, 1e-9) / y[i]), 2); }
        CalibrateReport::Fit F; F.route = "extraction"; F.names = {"scan_ns_per_cell", "per_nnz_ns", "mispredict_ns"}; F.coef = ext_c; F.n = X.size(); F.rms_log = std::sqrt(s2 / X.size());
        R.fits.push_back(F);
        if (F.rms_log > 0.5) ext_c.clear();   // poor fit: keep the current constants
    }
    R.accepted = sane;
    if (sane && opt.apply) {
        DispatchConstants& K = dispatch_constants();
        if (have_mkl) { K.mkl_fixed_us = coef[kMkl][0] * 1e-3; K.mkl_mac_ns = coef[kMkl][1]; K.mkl_row_ns = coef[kMkl][2]; K.mkl_cell_ns = coef[kMkl][3]; }
        K.gemm_call_ns = bare_c[0]; K.gemm_fixed_us = (bare_c[0] + conv_c[0]) * 1e-3; K.gemm_mac_ns = bare_c[1]; K.gemm_ridge_n = g_ridge; K.gemm_kn_ns = bare_c[2]; K.gemm_mn_ns = bare_c[3]; K.scatter = conv_c[1]; K.zero = conv_c[2]; K.zero_far = conv_c[3]; K.llc_cells = g_llc;
        // join_mac_multi_ns is reported but not applied: the fit (rms log ~0.5) gave 0.27 and routed mttkrp worse (5 bad, worst 2.8x) than the regression value 0.44 (2 bad, worst 1.9x)
        if (!ext_c.empty()) { K.extract_scan = ext_c[0]; K.extract_nnz = ext_c[1]; K.extract_mis = ext_c[2]; }
        K.stats_min_nnz = stats_min; K.join_mac_ns = coef[kJoin][1]; K.dense_target = coef[kJoin][2];
    } else if (!sane) { dispatch_constants() = saved; if (R.note.empty()) R.note = "fit rejected (too few points, poor fit, or poor held-out routing): constants unchanged"; }
    R.seconds = elapsed();
    if (opt.log) {
        for (const auto& F : R.fits) { *opt.log << "fit " << F.route << (F.note.empty() ? "" : " [" + F.note + "]") << " (n=" << F.n << ", rms log " << F.rms_log << "):"; for (std::size_t i = 0; i < F.coef.size(); ++i) *opt.log << ' ' << F.names[i] << '=' << F.coef[i]; *opt.log << '\n'; }
        *opt.log << "held-out routing: " << R.held_out_correct << '/' << R.held_out << ", regret geo " << R.regret_geo << ", worst " << R.regret_worst << (R.accepted ? " -> accepted" : " -> REJECTED") << '\n';
    }
    if (rep) *rep = R;
    return sane;
}

}  // namespace logds::AGREE::coo

// ---- opt-in start-up hook -----------------------------------------------------------------------------------------------
//   LOGDS_PROFILE=<path>        load the machine profile on the first einsum_auto* call (a missing / foreign / corrupt file changes nothing: the defaults are the cold-start values)
//   LOGDS_CALIBRATE=1           in addition, when that load fails, calibrate (LOGDS_CALIBRATE_BUDGET seconds, default 20) and write the profile to <path>
// Lazy, not a static initialiser: calibrating needs the rest of the library's globals, which a static constructor may run before. Other threads that call in while the
// first call is still calibrating run on the defaults.
#include <atomic>
#include <cstdlib>
#include <iostream>
#include "logds/AGREE/hw/machine_profile.hpp"
namespace logds::AGREE::coo {
void ensure_profile_loaded() {
    static std::atomic<int> tried{0};
    if (tried.load(std::memory_order_relaxed) || tried.exchange(1)) return;
    const char* path = std::getenv("LOGDS_PROFILE");
    if (!path || !*path) return;
    std::string why;
    if (load_profile(path, &why)) return;
    const char* c = std::getenv("LOGDS_CALIBRATE");
    if (!c || std::string(c) != "1") { std::cerr << "logds: profile " << path << " not loaded (" << why << "); using defaults\n"; return; }
    CalibrateOptions o;
    o.budget_s = 20.0;
    if (const char* b = std::getenv("LOGDS_CALIBRATE_BUDGET")) o.budget_s = std::atof(b);
    if (calibrate(o) && save_profile(path, &why)) std::cerr << "logds: calibrated and wrote " << path << "\n";
    else std::cerr << "logds: calibration not applied (" << why << ")\n";
}
}  // namespace logds::AGREE::coo
