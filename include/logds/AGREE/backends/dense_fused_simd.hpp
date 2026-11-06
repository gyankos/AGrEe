// dense_fused_simd.hpp - the Highway (run-time dispatched) inner kernels of dense_fused.hpp. Not part of the public API.
#pragma once
#include <cstddef>
namespace logds::AGREE::dense_fused::simd {
void star_fused(int k, std::size_t S, std::size_t B, const std::size_t* n, const float* const* op, float* out);
void star_presum(int k, std::size_t S, std::size_t B, const std::size_t* n, const float* const* op, float* out, float* work);   // work: k * S * B floats
void star_bwd(int m, std::size_t S, std::size_t B, std::size_t ny, const std::size_t* n, const float* const* op, const float* g, const float* v, float* out, float* work);   // work: m * S * B floats
void star_bwd_rs(int m, std::size_t S, std::size_t B, std::size_t ny, const float* const* r, const float* g, const float* v, float* out);   // r[j]: the m row-sum arrays [S*B], already taken
void row_sums(const float* v, std::size_t rows, std::size_t n, float* r);
void dot_rows(int k, std::size_t S, std::size_t B, const float* const* r, float* out);
void chain_tile(std::size_t A, std::size_t B, std::size_t C, std::size_t D, const float* X, const float* W1, const float* W2, float* Y);
}  // namespace logds::AGREE::dense_fused::simd
