// sddmm_simd.hpp - Highway kernel of the pattern-restricted einsum (see sddmm.hpp); dispatched at run time like tspmm_simd.
#pragma once
#include <cstddef>
#include <cstdint>
namespace logds::AGREE::coo::sddmm_simd {
// out[e] = dot(A + offA[e], B + offB[e], n) for e in [0, nnz): one row dot product per stored cell of the pattern
void dot_rows(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, float* out);
}  // namespace logds::AGREE::coo::sddmm_simd
