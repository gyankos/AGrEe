// star_simd.hpp - Highway reduction kernels of the factorised star (portable vector API, dispatched at run time like csf_simd): sums of contiguous float runs with four independent
// vector accumulators and a masked tail (22-25 GB/s on a 4 MB operand, the speed of torch's sum), lane partials added in float, results in double. LOGDS_SIMD caps the target (csf_simd).
#pragma once
#include <cstddef>
namespace logds::AGREE::coo::star_simd {
// out[g] = sum of v[g*stride .. (g+1)*stride) for g in [0, ngroups)
void dense_reduce(const float* v, std::size_t ngroups, std::size_t stride, double* out);
// sum of v[0..n) (float partials per 64K-cell block, blocks added in double)
double sum_run(const float* v, std::size_t n);
}  // namespace logds::AGREE::coo::star_simd
