// tape_simd.hpp - the Highway (run-time dispatched) inner kernels of the einsum tape (tape.hpp). Not part of the public API.
#pragma once
#include <cstddef>
#include <cstdint>
namespace logds::AGREE::tape::simd {
// out[r] = sum_j in[r*inner + j] (row reduction of a contiguous [outer, inner] block): four vector accumulators, masked tail, ONE horizontal sum per row
void reduce_rows(const float* in, std::size_t outer, std::size_t inner, float* out);
// out[s] = sum_k op[0][s,k] * ... * op[nops-1][s,k]   (2..4 operands, contiguous [S, N] rows): vector partials per row (in chunks, the chunks added in double), one horizontal sum per chunk
void hadamard_reduce(int nops, const float* const* op, std::size_t S, std::size_t N, float* out);
// c[i*sc] += a[i*sa] * (b ? b[i*sb] : 1) for i < n; sc == 0 accumulates one value (a reduction). Vector paths when the strides are 0 / 1, a scalar loop otherwise.
void strided_inner(const float* a, std::int64_t sa, const float* b, std::int64_t sb, float* c, std::int64_t sc, std::int64_t n);
// C[m*nc + n] += sum_k Ap[m*kc + k] * Bp[k*nc + n]  (packed, contiguous tiles: mc x kc, kc x nc, mc x nc)
void gemm_tile(const float* Ap, const float* Bp, float* C, std::size_t mc, std::size_t nc, std::size_t kc);
}  // namespace logds::AGREE::tape::simd
