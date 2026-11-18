// bench_mkl.cpp - Intel MKL sparse BLAS (inspector-executor CSR SpMM) against the join and the dense route, on matricised cases  C[M,N] = A[M,K] B[K,N]  (A sparse, B dense).
// Optional: built only when CMake is given -DLOGDS_MKL_ROOT=<prefix with include/mkl_spblas.h and lib/libmkl_rt.so>. One thread (mkl_set_num_threads(1)).
// Usage: bench_mkl [--reps N] [--csv file]
#include <mkl.h>
#include <mkl_spblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
template <class F>
static double med_ms(int reps, F&& f) {
    f();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) { const auto a = clk::now(); f(); t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count()); }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
int main(int argc, char** argv) {
    int reps = 11;
    std::string csv = "bench_mkl.csv";
    for (int i = 1; i < argc; ++i) { std::string a = argv[i]; if (a == "--reps") reps = std::stoi(argv[++i]); else if (a == "--csv") csv = argv[++i]; }
    mkl_set_num_threads(1);
    std::ofstream out(csv);
    out << "M,K,N,density,nnz,join_ms,auto_ms,auto_strategy,mkl_mm_ms,mkl_mm_noopt_ms,mkl_build_ms,mkl_optimize_ms,max_rel_diff_mkl_vs_auto,err_u_mkl,err_u_ours,dense_full_ms,dense_full_mirror_ms,bare_gemm_ms,gemm_route_ms,gemm_route_mirror_ms,auto_with_mirror_pick\n";
    struct Case { int M, K, N; double dens; };
    const std::vector<Case> cases = {{4096, 256, 32, 0.01}, {4096, 256, 32, 0.1}, {4096, 256, 32, 0.5}, {16384, 512, 8, 0.02}, {16384, 512, 64, 0.02}, {1024, 1024, 128, 0.05}, {65536, 64, 16, 0.1}, {2048, 2048, 4, 0.01}};
    for (const Case& c : cases) {
        std::mt19937_64 g(5);
        std::uniform_real_distribution<float> u(-1.f, 1.f), p(0.f, 1.f);
        std::vector<std::int64_t> co;
        std::vector<float> va;
        for (int i = 0; i < c.M; ++i) for (int k = 0; k < c.K; ++k) if (p(g) < c.dens) { co.push_back(i); co.push_back(k); va.push_back(u(g)); }
        const coo::Dims da{c.M, c.K}, db{c.K, c.N};
        coo::Coo A = coo::Coo::from_triplets(da, co.data(), va.data(), va.size());
        std::vector<float> B(static_cast<std::size_t>(c.K) * static_cast<std::size_t>(c.N));
        for (auto& x : B) x = u(g);
        std::vector<coo::Arg> args(2);
        args[0].sparse = &A; args[1].dense = B.data(); args[1].dense_dims = db;
        coo::PlanInfo pi;
        NdVec ref;
        const double t_auto = med_ms(reps, [&] { ref = coo::einsum_auto_dense("ij,jk->ik", args, &pi); });
        const double t_join = med_ms(reps, [&] { coo::AutoOptions o; o.force = static_cast<int>(coo::Strategy::SparseJoin); ref = coo::einsum_auto_dense("ij,jk->ik", args, nullptr, o); });
        // dense route anatomy: forced DenseFull (convert + GEMM), the same with a persistent mirror, and the bare GEMM on a prebuilt dense A
        double t_dense = 0, t_dense_mirror = 0, t_gemm = 0, t_gemm_route = 0, t_gemm_route_mirror = 0;
        std::string mirror_pick;
        {
            coo::AutoOptions o; o.force = static_cast<int>(coo::Strategy::DenseFull); o.mkl = false;
            t_dense = med_ms(reps, [&] { (void)coo::einsum_auto_dense("ij,jk->ik", args, nullptr, o); });
            o.mirror = true;
            t_dense_mirror = med_ms(reps, [&] { (void)coo::einsum_auto_dense("ij,jk->ik", args, nullptr, o); });
            { coo::AutoOptions g; g.force = static_cast<int>(coo::Strategy::Gemm); t_gemm_route = med_ms(reps, [&] { (void)coo::einsum_auto_dense("ij,jk->ik", args, nullptr, g); });
              g.mirror = true; A.dense_mirror(); t_gemm_route_mirror = med_ms(reps, [&] { (void)coo::einsum_auto_dense("ij,jk->ik", args, nullptr, g); });
              coo::PlanInfo pm; coo::AutoOptions a2; (void)coo::einsum_auto_dense("ij,jk->ik", args, &pm, a2); mirror_pick = coo::strategy_name(pm.strategy); }
            A.drop_dense_mirror();
            std::vector<float> Ad(static_cast<std::size_t>(c.M) * static_cast<std::size_t>(c.K)), Cg(static_cast<std::size_t>(c.M) * static_cast<std::size_t>(c.N));
            A.to_dense(Ad.data());
            t_gemm = med_ms(reps, [&] { kernels::sgemm(false, false, static_cast<std::size_t>(c.M), static_cast<std::size_t>(c.N), static_cast<std::size_t>(c.K), Ad.data(), B.data(), Cg.data(), 0.f); });
        }
        // MKL: CSR from the sorted keys (row-major identity order)
        const auto b0 = clk::now();
        std::vector<MKL_INT> rows(static_cast<std::size_t>(c.M) + 1, 0), cols(A.nnz());
        for (std::size_t i = 0; i < A.nnz(); ++i) { const std::uint64_t k = A.original_key(i); ++rows[k / static_cast<std::uint64_t>(c.K) + 1]; cols[i] = static_cast<MKL_INT>(k % static_cast<std::uint64_t>(c.K)); }
        for (int i = 0; i < c.M; ++i) rows[static_cast<std::size_t>(i) + 1] += rows[static_cast<std::size_t>(i)];
        std::vector<float> vals(A.nnz());
        for (std::size_t i = 0; i < A.nnz(); ++i) vals[i] = A.val[i];   // original_key order == stored order for the identity level order
        sparse_matrix_t m;
        mkl_sparse_s_create_csr(&m, SPARSE_INDEX_BASE_ZERO, c.M, c.K, rows.data(), rows.data() + 1, cols.data(), vals.data());
        const double build = std::chrono::duration<double, std::milli>(clk::now() - b0).count();
        std::vector<float> C0(static_cast<std::size_t>(c.M) * static_cast<std::size_t>(c.N));
        const matrix_descr d0{SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT};
        const double t_plain = med_ms(reps, [&] { mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.f, m, d0, SPARSE_LAYOUT_ROW_MAJOR, B.data(), c.N, c.N, 0.f, C0.data(), c.N); });
        const auto o0 = clk::now();
        mkl_sparse_set_mm_hint(m, SPARSE_OPERATION_NON_TRANSPOSE, matrix_descr{SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT}, SPARSE_LAYOUT_ROW_MAJOR, c.N, 1000);
        mkl_sparse_optimize(m);
        const double opt = std::chrono::duration<double, std::milli>(clk::now() - o0).count();
        std::vector<float> C(static_cast<std::size_t>(c.M) * static_cast<std::size_t>(c.N));
        const matrix_descr d{SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT};
        const double t_mkl = med_ms(reps, [&] { mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.f, m, d, SPARSE_LAYOUT_ROW_MAJOR, B.data(), c.N, c.N, 0.f, C.data(), c.N); });
        double worst = 0;
        const float* r = ref.values().data();
        for (std::size_t i = 0; i < C.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(C[i]) - r[i]) / (1.0 + std::fabs(static_cast<double>(r[i]))));
        // err_u of both results against a double reference on sampled cells, in units of u * sum|terms|
        double e_mkl = 0, e_ours = 0;
        for (int smp = 0; smp < 400; ++smp) {
            const std::size_t i = (static_cast<std::size_t>(smp) * 2654435761u) % static_cast<std::size_t>(c.M), j = (static_cast<std::size_t>(smp) * 40503u + 7) % static_cast<std::size_t>(c.N);
            double acc = 0, mag = 0;
            for (MKL_INT q = rows[i]; q < rows[i + 1]; ++q) { const double t = static_cast<double>(vals[static_cast<std::size_t>(q)]) * static_cast<double>(B[static_cast<std::size_t>(cols[static_cast<std::size_t>(q)]) * static_cast<std::size_t>(c.N) + j]); acc += t; mag += std::fabs(t); }
            if (mag == 0) continue;
            e_mkl = std::max(e_mkl, std::fabs(C[i * static_cast<std::size_t>(c.N) + j] - acc) / (mag * 5.96e-8));
            e_ours = std::max(e_ours, std::fabs(r[i * static_cast<std::size_t>(c.N) + j] - acc) / (mag * 5.96e-8));
        }
        mkl_sparse_destroy(m);
        out << c.M << ',' << c.K << ',' << c.N << ',' << c.dens << ',' << A.nnz() << ',' << t_join << ',' << t_auto << ',' << coo::strategy_name(pi.strategy) << ',' << t_mkl << ',' << t_plain << ',' << build << ',' << opt << ',' << worst << ',' << e_mkl << ',' << e_ours << ',' << t_dense << ',' << t_dense_mirror << ',' << t_gemm << ',' << t_gemm_route << ',' << t_gemm_route_mirror << ',' << mirror_pick << "\n";
        std::cerr << "M=" << c.M << " K=" << c.K << " N=" << c.N << " dens=" << c.dens << ": join " << t_join << " ms, auto " << t_auto << " ms (" << coo::strategy_name(pi.strategy) << "), MKL mm " << t_mkl << " ms, un-optimised " << t_plain << " ms (+build " << build << " +optimize " << opt << "), err_u mkl " << e_mkl << " join " << e_ours << ", dense_full " << t_dense << " (mirror " << t_dense_mirror << "), bare GEMM " << t_gemm << ", GEMM route " << t_gemm_route << " (mirror " << t_gemm_route_mirror << "; auto then picks " << mirror_pick << ")" << "\n";
    }
    return 0;
}
