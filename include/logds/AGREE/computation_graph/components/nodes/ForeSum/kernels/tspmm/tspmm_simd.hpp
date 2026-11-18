// tspmm_simd.hpp - Highway kernels of the transposed sparse products (see tspmm.hpp); dispatched at run time like star_simd / csf_simd.
#pragma once
#include <cstddef>
#include <cstdint>
namespace logds::AGREE::coo::tspmm_simd {
// grow[i] = row of G (viewed Bt*R x N) of entry i, ccol[i] = output column c, bptr[b]..bptr[b+1] = entries of batch b. W: C*N floats of scratch. out: Bt*C*N, zeroed.
void l1_workspace(const std::uint32_t* grow, const std::uint32_t* ccol, const float* val, const std::size_t* bptr, std::size_t Bt, const float* G, std::size_t N, std::size_t C, float* W, float* out);
// CSC: output row orow[j] (= b*C + c) owns entries optr[j]..optr[j+1]; entry e reads value val[src[e]] and row grow[e] of G.
void csc(const std::uint64_t* orow, const std::uint32_t* optr, std::size_t nrows, const std::uint32_t* grow, const std::uint32_t* src, const float* val, const float* G, std::size_t N, float* out);
}  // namespace logds::AGREE::coo::tspmm_simd
