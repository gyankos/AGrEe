// outer_simd.hpp - Highway kernel of the DENSE outer product out[i*nB + j] = a[i] * b[j]: every output cell is written exactly once (no pre-zero, no read-modify-write); dispatched at run time like dense_simd.
#pragma once
#include <cstddef>
namespace logds::AGREE::coo::outer_simd {
// `out` holds nA*nB UNINITIALISED floats. (Non-temporal stores were measured slower: 218 vs 153 us on the 4 MB case.)
void outer_rows(const float* a, std::size_t nA, const float* b, std::size_t nB, float* out);
}  // namespace logds::AGREE::coo::outer_simd
