// bench_workloads.cpp - the remaining workloads of the sweep (batched, chain3, star, triangle, outer2; manifest2.csv written by python/logds/AGREE/data_gen/gen_workloads.py) on the SAME files as
// python/logds/AGREE/experiments/exp1bc/scale_python2.py. Same CSV schema as bench_scale (the mkl / gemm columns are n/a: these equations are not a single matrix product).
// Routes: auto, auto without MKL, every strategy forced (sparse_join, dense_full). The error is checked against the sampled double reference stored with the case.
// Usage: bench_workloads <cases_dir> [--csv out.csv] [--reps N] [--only substring]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/batched/batched.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/outer/outer.hpp"
#include <map>

#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/hw/scratch.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
struct Route { std::string status = "n/a", strategy; double ms = -1, cold_ms = -1, err_u = -1, call_ms = -1; };   // call_ms: the einsum call alone (set by the route lambda); the error check against the reference is not timed
struct Ref { std::vector<std::int64_t> cells; std::vector<double> val, mag; };
static double err_dense(const Ref& r, const float* y) {
    double e = 0;
    for (std::size_t i = 0; i < r.cells.size(); ++i) e = std::max(e, std::fabs(y[r.cells[i]] - r.val[i]) / (r.mag[i] * 5.96e-8 + 1e-30));
    return e;
}
static double err_coo(const Ref& r, const coo::Coo& c) {
    double e = 0;
    for (std::size_t i = 0; i < r.cells.size(); ++i) {
        const auto* kb = c.key.data();
        const auto it = std::lower_bound(kb, kb + c.nnz(), static_cast<std::uint64_t>(r.cells[i]));
        const double got = (it != kb + c.nnz() && *it == static_cast<std::uint64_t>(r.cells[i])) ? c.val[static_cast<std::size_t>(it - kb)] : 0.0;
        e = std::max(e, std::fabs(got - r.val[i]) / (r.mag[i] * 5.96e-8 + 1e-30));
    }
    return e;
}
template <class F>
static void time_route(Route& R, int reps, F&& run) {
    try {
        const auto t0 = clk::now();
        R.err_u = run();
        R.cold_ms = ms_since(t0);
        std::vector<double> t;
        const int n = R.cold_ms > 5000 ? 0 : R.cold_ms > 500 ? 1 : reps;
        for (int i = 0; i < n; ++i) { const auto a = clk::now(); (void)run(); t.push_back(R.call_ms >= 0 ? R.call_ms : ms_since(a)); }
        if (t.empty()) R.ms = R.cold_ms; else { std::sort(t.begin(), t.end()); R.ms = t[t.size() / 2]; }
        R.status = "ok";
    } catch (const memory::OutOfBudget&) { R.status = "refused"; }
    catch (const std::bad_alloc&) { R.status = "oom"; }
    catch (const std::exception& e) { R.status = std::string("error: ") + e.what(); for (auto& c : R.status) if (c == ',' || c == '\n') c = ';'; }
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string dir = argv[1];
    std::string csv = "bench_workloads.csv", only;
    int reps = 5;
    bool feat_only = false;
    for (int i = 2; i < argc; ++i) { const std::string a = argv[i]; if (a == "--csv") csv = argv[++i]; else if (a == "--reps") reps = std::stoi(argv[++i]); else if (a == "--only") only = argv[++i]; else if (a == "--features") feat_only = true; }
    std::ifstream man(dir + "/manifest2.csv");
    std::string line;
    std::getline(man, line);
    std::ofstream out(csv);
    const char* names[] = {"auto", "auto_nomkl", "join", "dense", "mkl", "gemm", "dense_mirror", "auto_mirror", "auto_into", "chain", "rows", "spgemm", "spgemm1", "into_acc", "outer", "outer_stream", "outer_reuse", "bat_own_rs", "bat_mkl_rs", "bat_own_d", "bat_mkl_d", "star", "star_mirror", "star_bitmap"};
    out << "case,family,eq,rank,n,numel,density,nnz,R,f_steps,f_visits,f_leaf,f_inner,f_interm,f_out,f_elems,f_red_nnz,f_red_dense,f_scan,auto_cold_ms,auto_why";
    for (auto* n : names) out << ',' << n << "_status," << n << "_ms," << n << "_strategy," << n << "_err_u";
    out << "\n";
    while (std::getline(man, line)) {
        std::vector<std::string> f(1);
        bool quoted = false;
        for (char ch : line) { if (ch == '\r') continue; if (ch == '"') quoted = !quoted; else if (ch == ',' && !quoted) f.emplace_back(); else f.back() += ch; }
        // case,family,eq,rank,n,numel,density,nnz,R,roles,delivery
        const std::string name = f[0], fam = f[1], eq = f[2], roles = f[9], deliv = std::getenv("LOGDS_DELIVERY") ? std::string(std::getenv("LOGDS_DELIVERY")) : f[10];   // LOGDS_DELIVERY=sparse: COO delivery whatever the manifest says (best-native view)
        if (!only.empty() && name.find(only) == std::string::npos) continue;
        std::vector<coo::Coo> sp(roles.size());
        std::vector<std::vector<float>> dn(roles.size());
        std::vector<coo::Arg> args(roles.size());
        std::size_t nnz = 0;
        for (std::size_t k = 0; k < roles.size(); ++k) {
            const std::string pre = dir + "/" + name + ".o" + std::to_string(k);
            if (roles[k] == 'S') { sp[k] = coo::load_coo(pre); args[k].sparse = &sp[k]; if (k == 0) nnz = sp[k].nnz(); }
            else { coo::Dims d; dn[k] = coo::load_dense(pre + ".npy", d); args[k].dense = dn[k].data(); args[k].dense_dims = d; }
        }
        Ref ref;
        { const auto c = coo::load_npy(dir + "/" + name + ".ref.cells.npy"), v = coo::load_npy(dir + "/" + name + ".ref.val.npy"), m = coo::load_npy(dir + "/" + name + ".ref.mag.npy");
          ref.cells = c.i64; ref.val = v.f64; ref.mag = m.f64; }
        std::map<std::string, Route> rt;
        std::string why;
        coo::JoinPlan jpa;
        double red_nnz = 0, red_dense = 0;
        auto run_route = [&](const char* nm, coo::AutoOptions o) {
            Route& R_ = rt[nm];
            time_route(R_, reps, [&]() {
                coo::PlanInfo pi;
                double e;
                if (deliv == "dense") { const auto tc = clk::now(); NdVec y = coo::einsum_auto_dense(eq, args, &pi, o); R_.call_ms = ms_since(tc); e = err_dense(ref, y.values().data()); }
                else { const auto tc = clk::now(); coo::Coo c = coo::einsum_auto(eq, args, &pi, o); R_.call_ms = ms_since(tc); e = err_coo(ref, c); }
                R_.strategy = coo::strategy_name(pi.strategy);
                if (std::string(nm) == "auto") { jpa = pi.join_plan; red_nnz = pi.reduce_sparse_nnz; red_dense = pi.reduce_dense_elems; }
                if (std::string(nm) == "auto") why = pi.why + " [est sparse " + std::to_string(pi.est_sparse_ns * 1e-6) + " ms, dense " + std::to_string(pi.est_dense_ns * 1e-6) + " ms]";
                return e;
            });
        };
        const coo::JoinPlan jp = coo::plan_einsum(eq, args);
        if (feat_only) { out << name << ',' << fam << ",\"" << eq << "\"," << f[3] << ',' << f[4] << ',' << f[5] << ',' << f[6] << ',' << nnz << ',' << f[8] << ',' << jp.steps << ',' << jp.visits << ',' << jp.leaf << ',' << jp.inner << ',' << jp.interm_cells << ',' << jp.out_cells << ',' << jp.out_elems << ',' << deliv << "\n"; continue; }
        coo::AutoOptions o;
        run_route("auto", o);
        o.mkl = false; run_route("auto_nomkl", o); o.mkl = true;
        o.force = 0; run_route("join", o);
        o.force = 1; run_route("dense", o);
        // like-for-like with the Python routes, whose dense / CSR operands are built outside the timed region: a persistent dense mirror of the sparse operands (repeat calls skip the conversion)
        o.mirror = true; run_route("dense_mirror", o); o.force = -1; run_route("auto_mirror", o);
        if (deliv == "dense") { o.force = static_cast<int>(coo::Strategy::MklSpmm); run_route("mkl", o); o.force = static_cast<int>(coo::Strategy::Gemm); run_route("gemm", o); o.force = static_cast<int>(coo::Strategy::PairwiseChain); run_route("chain", o); o.force = -1; }   // the matrix-product routes forced (mirror on: conversion excluded, like the Python routes)
        o.mirror = false;
        if (deliv == "dense") {   // the result written into a reused scratch buffer (a node that owns its output): no fresh allocation, no first touch
            Route& R_ = rt["auto_into"];
            try {
                std::size_t on = 0;
                { NdVec y0 = coo::einsum_auto_dense(eq, args, nullptr, coo::AutoOptions{}); on = y0.size(); }
                float* sc = coo::scratch::acquire(on);
                time_route(R_, reps, [&]() {
                    coo::PlanInfo pi;
                    const auto tc = clk::now();
                    coo::einsum_auto_dense_into(eq, args, sc, on, false, &pi, coo::AutoOptions{});
                    R_.call_ms = ms_since(tc);
                    R_.strategy = coo::strategy_name(pi.strategy);
                    return err_dense(ref, sc);
                });
            } catch (const std::exception& ex) { R_.status = "error"; }
        }
        if (deliv != "dense") {   // RowSparse chain: touched rows only, dense tail (force-only experiment); the strategy column carries the model's predicted ms
            Route& R_ = rt["rows"];
            try {
                const coo::Equation* Eq = coo::compile_equation(eq);
                coo::RowSparse rs; double est = 0;
                if (!Eq || !coo::einsum_rows(*Eq, args, rs, &est)) R_.status = "n/a";
                else time_route(R_, reps, [&]() {
                    coo::RowSparse o2; double e2 = 0;
                    const auto tc = clk::now();
                    coo::einsum_rows(*Eq, args, o2, &e2);
                    R_.call_ms = ms_since(tc);
                    R_.strategy = "rows est=" + std::to_string(e2);
                    return err_coo(ref, o2.to_coo());
                });
            } catch (const std::exception& ex) { R_.status = "error"; }
        }
        if (deliv != "dense") {   // Gustavson sparse x sparse (force-only experiment): two-phase and one-phase; the strategy column carries the analysis (flops, expected out) and the phase times
            const coo::Equation* Eq = coo::compile_equation(eq);
            for (int tp = 1; tp >= 0; --tp) {
                Route& R_ = rt[tp ? "spgemm" : "spgemm1"];
                try {
                    coo::Coo probe; coo::spgemm::Stats an;
                    if (!Eq || !coo::einsum_spgemm(*Eq, args, probe, tp != 0, nullptr, &an)) { R_.status = "n/a"; continue; }
                    time_route(R_, reps, [&]() {
                        coo::Coo o2; coo::spgemm::Stats ms;
                        const auto tc = clk::now();
                        coo::einsum_spgemm(*Eq, args, o2, tp != 0, &ms, nullptr);
                        R_.call_ms = ms_since(tc);
                        char b[200]; std::snprintf(b, sizeof b, "f=%.0f;eo=%.0f;o=%.0f;r=%.0f;sym=%.4f;num=%.4f", an.flops, an.out_nnz, ms.out_nnz, an.rows_nonempty, ms.symbolic_ms, ms.numeric_ms); R_.strategy = b;
                        return err_coo(ref, o2);
                    });
                } catch (const std::exception& ex) { R_.status = "error"; }
            }
        }
        if (deliv == "dense") {   // beta = 1 into a zeroed, reused buffer: does MKL skip the rows without a non-zero? (the zeroing is outside the timed region)
            Route& R_ = rt["into_acc"];
            try {
                std::size_t on = 0;
                { NdVec y0 = coo::einsum_auto_dense(eq, args, nullptr, coo::AutoOptions{}); on = y0.size(); }
                float* sc = coo::scratch::acquire(on);
                time_route(R_, reps, [&]() {
                    std::fill(sc, sc + on, 0.f);
                    coo::PlanInfo pi;
                    const auto tc = clk::now();
                    coo::einsum_auto_dense_into(eq, args, sc, on, true, &pi, coo::AutoOptions{});
                    R_.call_ms = ms_since(tc);
                    R_.strategy = coo::strategy_name(pi.strategy);
                    return err_dense(ref, sc);
                });
            } catch (const std::exception& ex) { R_.status = "error"; }
        }
        if (deliv != "dense") {   // the reused result block and the pull-style stream (bounded blocks, never materialised; sink = a checksum so the work cannot be elided)
            const coo::Equation* Eq = coo::compile_equation(eq);
            { Route& R_ = rt["outer_reuse"];   // the result block is allocated and touched once, then rewritten (a node-owned buffer)
              try {
                  coo::Coo keep;
                  if (!Eq || !coo::einsum_outer(*Eq, args, keep)) R_.status = "n/a";
                  else time_route(R_, reps, [&]() { const auto tc = clk::now(); coo::einsum_outer(*Eq, args, keep); R_.call_ms = ms_since(tc); R_.strategy = "outer_reuse"; return err_coo(ref, keep); });
              } catch (const std::exception& ex) { R_.status = "error"; } }
            { Route& R_ = rt["outer_stream"];
              try {
                  coo::Dims od; const int sh = Eq ? coo::outer_shape(*Eq, args, od) : 0;
                  if (!sh) R_.status = "n/a";
                  else time_route(R_, reps, [&]() {
                      volatile double chk = 0; std::size_t cnt = 0;
                      const auto tc = clk::now();
                      cnt = coo::outer::stream(*args[sh == 1 ? 0 : 1].sparse, *args[sh == 1 ? 1 : 0].sparse, 1u << 16, [&](const std::uint64_t* k, const float* v, std::size_t n) { chk = chk + static_cast<double>(k[n - 1]) + static_cast<double>(v[n - 1]); });
                      R_.call_ms = ms_since(tc); R_.strategy = "outer_stream " + std::to_string(cnt);
                      return 0.0;
                  });
              } catch (const std::exception& ex) { R_.status = "error"; } }
        }
        if (fam == "batched") {   // A3a / A3b: live rows only; RowSparse delivery and dense delivery into a calloc'd (lazily zeroed) buffer
            double live0 = 0, rows0 = 0, N0 = 0;
            for (int variant = 0; variant < 4; ++variant) {
                const bool mk = variant & 1, dn = variant & 2;
                Route& R_ = rt[variant == 0 ? "bat_own_rs" : variant == 1 ? "bat_mkl_rs" : variant == 2 ? "bat_own_d" : "bat_mkl_d"];
                try {
                    std::size_t on = 1; { coo::batched::Stats z; coo::RowSparse p0; if (!coo::batched::run(eq, args, mk, &p0, nullptr, &z)) { R_.status = "n/a"; continue; } on = static_cast<std::size_t>(std::llround(z.rows_total * z.N)); live0 = z.live_rows; rows0 = z.rows_total; N0 = z.N; }
                    time_route(R_, reps, [&]() {
                        coo::batched::Stats z; double e;
                        const auto tc = clk::now();
                        if (dn) { FloatBuf y = FloatBuf::zeroed(on, coo::batched::prefer_huge(live0, rows0, N0)); coo::batched::run(eq, args, mk, nullptr, y.data(), &z); R_.call_ms = ms_since(tc); e = err_dense(ref, y.data()); }
                        else { coo::RowSparse r2; coo::batched::run(eq, args, mk, &r2, nullptr, &z); R_.call_ms = ms_since(tc); e = err_coo(ref, r2.to_coo()); }
                        char b[120]; std::snprintf(b, sizeof b, "live=%.0f;rows=%.0f;nnz=%.0f;N=%.0f", z.live_rows, z.rows_total, z.nnz, z.N); R_.strategy = b;
                        return e;
                    });
                } catch (const std::exception& ex) { R_.status = "error"; }
            }
        }
        if (fam == "star") {   // factorised star: private sums first (keys+values, or the dense mirror), then a galloping intersection of the reduced lists (dense vector out)
            for (int mir = 0; mir < 3; ++mir) {
                Route& R_ = rt[mir == 2 ? "star_bitmap" : mir ? "star_mirror" : "star"];
                try {
                    std::vector<float> y; coo::star::Stats z;
                    if (!coo::star::run(eq, args, y, nullptr, &z, mir == 1, mir == 2)) R_.status = "n/a";
                    else time_route(R_, reps, [&]() {
                        std::vector<float> y2; coo::star::Stats z2;
                        const auto tc = clk::now();
                        coo::star::run(eq, args, y2, nullptr, &z2, mir == 1, mir == 2);
                        R_.call_ms = ms_since(tc);
                        char b[160]; std::snprintf(b, sizeof b, "nnz=%.0f;red=%.0f;redmin=%.0f;m=%.0f;rd=%.4f;mg=%.4f", z2.nnz_total, z2.red_len_total, z2.red_len_min, z2.matches, z2.reduce_ms, z2.merge_ms); R_.strategy = b;
                        return err_dense(ref, y2.data());
                    });
                } catch (const std::exception& ex) { R_.status = "error"; }
            }
        }
        if (deliv != "dense") {   // direct Kronecker emit (force-only experiment)
            Route& R_ = rt["outer"];
            try {
                const coo::Equation* Eq = coo::compile_equation(eq);
                coo::Coo probe;
                if (!Eq || !coo::einsum_outer(*Eq, args, probe)) R_.status = "n/a";
                else { probe = coo::Coo(); time_route(R_, reps, [&]() { coo::Coo o2; const auto tc = clk::now(); coo::einsum_outer(*Eq, args, o2); R_.call_ms = ms_since(tc); R_.strategy = "outer"; return err_coo(ref, o2); }); }
            } catch (const std::exception& ex) { R_.status = "error"; }
        }
        out << name << ',' << fam << ",\"" << eq << "\"," << f[3] << ',' << f[4] << ',' << f[5] << ',' << f[6] << ',' << nnz << ',' << f[8] << ',' << jpa.steps << ',' << jpa.visits << ',' << jpa.leaf << ',' << jpa.inner << ',' << jpa.interm_cells << ',' << jpa.out_cells << ',' << jpa.out_elems << ',' << red_nnz << ',' << red_dense << ',' << jpa.scan << ',' << rt["auto"].cold_ms << ",\"" << why << "\"";
        for (auto* n : names) { const Route& r = rt[n]; out << ',' << r.status << ',' << r.ms << ',' << r.strategy << ',' << r.err_u; }
        out << "\n";
        out.flush();
        std::cerr << name << ": auto " << rt["auto"].ms << " ms (" << rt["auto"].strategy << ") join " << rt["join"].ms << " [" << rt["join"].status << "] dense " << rt["dense"].ms << " [" << rt["dense"].status << "] err " << rt["auto"].err_u << "\n";
    }
    return 0;
}
