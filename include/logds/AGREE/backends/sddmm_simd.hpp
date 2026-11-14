// sddmm_simd.hpp - Highway kernel of the pattern-restricted einsum (see sddmm.hpp); dispatched at run time like tspmm_simd.
#pragma once
#include <cstddef>
#include <cstdint>
namespace logds::AGREE::coo::sddmm_simd {
// out[e] = dot(A + offA[e], B + offB[e], n) for e in [0, nnz): one row dot product per stored cell of the pattern
void dot_rows(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, float* out);
// the same result, four consecutive cells that share the A row done together + prefetch of the next B rows (the route sddmm.blocked.dense; dot_rows above is untouched)
void dot_rows_blocked(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, float* out);
// cell-vectorised: one SIMD lane per stored cell, gather-FMA over the contraction index t (short contractions; offsets must fit in int32, caller checks)
void dot_cells_vec(const std::uint64_t* offA, const std::uint64_t* offB, std::size_t nnz, const float* A, const float* B, std::size_t n, std::uint64_t sA, std::uint64_t sB, float* out);   // sA, sB: stride of the contracted label in A, B (1 = contiguous); offsets + n*stride must fit int32
}  // namespace logds::AGREE::coo::sddmm_simd
