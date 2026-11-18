// sddmm_routed.cpp - einsum restricted to a pattern, decided by the route registry (see sddmm.hpp)
#include <chrono>
#include <cstring>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
namespace logds::AGREE::coo {
NdVec einsum_at_pattern_routed(std::string_view equation, const std::vector<NdVec>& ops, const Coo& pattern) {
    routes::ensure_builtin_routes();
    const Equation* E = compile_equation(std::string(equation));
    if (!E) return einsum_at_pattern(equation, ops, pattern);
    std::vector<Arg> args(ops.size());
    for (std::size_t k = 0; k < ops.size(); ++k) { args[k].dense = ops[k].values().data(); args[k].dense_dims.assign(ops[k].shape().begin(), ops[k].shape().end()); }
    routes::Request rq; rq.want = routes::Format::Dense; rq.out_pattern = &pattern;
    routes::Output o; routes::RouteInfo info;
    if (routes::run_routed(*E, args, rq, o, &info)) { o.convert(routes::Format::Dense); return NdVec(IntShape(pattern.dims.begin(), pattern.dims.end()), o.dense); }
    if (routes::route_is_legacy(info.route)) {   // the dense engine is the cheapest (high density): full einsum, then keep the pattern cells
        const auto t0 = std::chrono::steady_clock::now();
        NdVec full = NdVec::einsum(equation, ops);
        float* d = full.values().data(); const std::size_t n = full.size(), m = pattern.nnz();
        std::vector<float> keep(m); std::vector<std::uint64_t> at(m);
        for (std::size_t e = 0; e < m; ++e) { at[e] = pattern.original_key(e); keep[e] = at[e] < n ? d[at[e]] : 0.f; }
        std::memset(d, 0, n * sizeof(float));
        for (std::size_t e = 0; e < m; ++e) if (at[e] < n) d[at[e]] = keep[e];
        routes::record(info.qkey, info.route, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());   // the planner's measured time competes with the pattern route's
        return full;
    }
    return einsum_at_pattern(equation, ops, pattern);
}
std::vector<float> einsum_at_pattern_routed_values(std::string_view equation, const std::vector<NdVec>& ops, const Coo& pattern) {
    routes::ensure_builtin_routes();
    const Equation* E = compile_equation(std::string(equation));
    auto gather_dense = [&](const float* d, std::size_t n) { std::vector<float> v(pattern.nnz()); for (std::size_t e = 0; e < v.size(); ++e) { const std::uint64_t k = pattern.original_key(e); v[e] = k < n ? d[k] : 0.f; } return v; };
    if (!E) return einsum_at_pattern_values(PatKernel::Dot, equation, ops, pattern);
    std::vector<Arg> args(ops.size());
    for (std::size_t k = 0; k < ops.size(); ++k) { args[k].dense = ops[k].values().data(); args[k].dense_dims.assign(ops[k].shape().begin(), ops[k].shape().end()); }
    routes::Request rq; rq.want = routes::Format::Coo; rq.out_pattern = &pattern;
    routes::Output o; routes::RouteInfo info;
    if (routes::run_routed(*E, args, rq, o, &info)) {
        if (o.format == routes::Format::Coo && o.coo.nnz() == pattern.nnz()) return std::vector<float>(o.coo.val.begin(), o.coo.val.end());   // a compact route: the cells of the pattern, in its storage order
        o.convert(routes::Format::Dense); return gather_dense(o.dense.data(), o.dense.size());
    }
    if (routes::route_is_legacy(info.route)) {   // the dense engine is the cheapest: full einsum, then the stored cells
        const auto t0 = std::chrono::steady_clock::now();
        NdVec full = NdVec::einsum(equation, ops); std::vector<float> v = gather_dense(full.values().data(), full.size());
        routes::record(info.qkey, info.route, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return v;
    }
    return einsum_at_pattern_values(PatKernel::Dot, equation, ops, pattern);
}
}  // namespace logds::AGREE::coo
