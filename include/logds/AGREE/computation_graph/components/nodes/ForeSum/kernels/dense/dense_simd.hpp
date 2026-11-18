// dense_simd.hpp - Highway kernels that turn a dense float buffer into a sparse one (portable vector API, dispatched at run time like star_simd / csf_simd; LOGDS_SIMD caps the target).
#pragma once
#include <cstddef>
#include <cstdint>
namespace logds::AGREE::coo::dense_simd {
// number of non-zero entries of v[0..n) (NaN counts as non-zero, like `!= 0.f`)
std::size_t count_nonzero(const float* v, std::size_t n);
// the same, but stops as soon as the count exceeds `cap` (returns a value > cap then): the density test of "is this operand worth converting" without a full pass over a dense one
std::size_t count_nonzero_capped(const float* v, std::size_t n, std::size_t cap);
// writes the non-zeros in order: key[w] = flat index, val[w] = value; the caller sized both arrays with count_nonzero. Returns the number written.
std::size_t compact(const float* v, std::size_t n, std::uint64_t* key, float* val);
}  // namespace logds::AGREE::coo::dense_simd
