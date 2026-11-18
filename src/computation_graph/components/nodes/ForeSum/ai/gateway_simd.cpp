// gateway_simd.cpp - the Highway scorer of the piecewise-linear gateway (compiled once per SIMD target, dispatched at run time).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gateway.hpp"
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "computation_graph/components/nodes/ForeSum/ai/gateway_simd.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"
HWY_BEFORE_NAMESPACE();
namespace logds::AGREE::coo::routes::experts::gateway_simd {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
// out[r] = slope[seg][r]*d + icpt[seg][r] + lin0[r]*de + lin1[r]*oc + lin2[r]*ns + lin3[r]*nd   for r in [0, np); np is a multiple of 16
void Score(const float* HWY_RESTRICT slope, const float* HWY_RESTRICT icpt, const float* HWY_RESTRICT lin, std::size_t np, int seg, const float* HWY_RESTRICT x, float* HWY_RESTRICT out) {
    const hn::ScalableTag<float> d;
    const std::size_t L = hn::Lanes(d);
    const auto vd = hn::Set(d, x[0]), vde = hn::Set(d, x[1]), voc = hn::Set(d, x[2]), vns = hn::Set(d, x[3]), vnd = hn::Set(d, x[4]);
    const float* s = slope + static_cast<std::size_t>(seg) * np; const float* b = icpt + static_cast<std::size_t>(seg) * np;
    for (std::size_t r = 0; r < np; r += L) {
        auto acc = hn::MulAdd(vd, hn::LoadU(d, s + r), hn::LoadU(d, b + r));
        acc = hn::MulAdd(vde, hn::LoadU(d, lin + r), acc);
        acc = hn::MulAdd(voc, hn::LoadU(d, lin + np + r), acc);
        acc = hn::MulAdd(vns, hn::LoadU(d, lin + 2 * np + r), acc);
        acc = hn::MulAdd(vnd, hn::LoadU(d, lin + 3 * np + r), acc);
        hn::StoreU(acc, d, out + r);
    }
}
}  // namespace HWY_NAMESPACE
}  // namespace logds::AGREE::coo::routes::experts::gateway_simd
HWY_AFTER_NAMESPACE();
#if HWY_ONCE
namespace logds::AGREE::coo::routes::experts::gateway_simd {
HWY_EXPORT(Score);
void score(const float* slope, const float* icpt, const float* lin, std::size_t np, int seg, const float* x, float* out) { HWY_DYNAMIC_DISPATCH(Score)(slope, icpt, lin, np, seg, x, out); }
}  // namespace logds::AGREE::coo::routes::experts::gateway_simd
#endif
