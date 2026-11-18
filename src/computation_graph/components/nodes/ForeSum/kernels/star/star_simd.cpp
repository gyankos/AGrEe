// star_simd.cpp - Highway kernels of the star reduction; compiled once per SIMD target (foreach_target.h) and dispatched at run time.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star_simd.hpp"
#include <algorithm>
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/kernels/star/star_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"
HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::coo::star_simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
HWY_INLINE float RunSum(const float* HWY_RESTRICT v, std::size_t S) {
    const hn::ScalableTag<float> d;
    const std::size_t L = hn::Lanes(d);
    auto a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d);
    std::size_t i = 0;
    for (; i + 4 * L <= S; i += 4 * L) {
        a0 = hn::Add(a0, hn::LoadU(d, v + i)); a1 = hn::Add(a1, hn::LoadU(d, v + i + L));
        a2 = hn::Add(a2, hn::LoadU(d, v + i + 2 * L)); a3 = hn::Add(a3, hn::LoadU(d, v + i + 3 * L));
    }
    for (; i + L <= S; i += L) a0 = hn::Add(a0, hn::LoadU(d, v + i));
    if (i < S) a1 = hn::Add(a1, hn::LoadN(d, v + i, S - i));   // masked tail: lanes beyond the run are zero, no scalar loop
    return hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
}
void DenseReduce(const float* HWY_RESTRICT v, std::size_t ngroups, std::size_t stride, double* HWY_RESTRICT out) {
    for (std::size_t g = 0; g < ngroups; ++g) out[g] = static_cast<double>(RunSum(v + g * stride, stride));
}
double SumRun(const float* v, std::size_t n) {
    double s = 0;
    for (std::size_t i = 0; i < n; i += (std::size_t{1} << 16)) s += static_cast<double>(RunSum(v + i, std::min<std::size_t>(n - i, std::size_t{1} << 16)));
    return s;
}
}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::coo::star_simd
HWY_AFTER_NAMESPACE();
#if HWY_ONCE
namespace logds::AGREE::coo::star_simd {
HWY_EXPORT(DenseReduce);
HWY_EXPORT(SumRun);
void dense_reduce(const float* v, std::size_t ngroups, std::size_t stride, double* out) { HWY_DYNAMIC_DISPATCH(DenseReduce)(v, ngroups, stride, out); }
double sum_run(const float* v, std::size_t n) { return HWY_DYNAMIC_DISPATCH(SumRun)(v, n); }
}  // namespace logds::AGREE::coo::star_simd
#endif
