#pragma once
// fused_chain.hpp - candidate B for S*D1*D2 chains: ONE pass over the sparse rows with an O(N) dense workspace and no [M,N] intermediate (the TACO "workspace" transformation).
//   C[m,:] = ( sum_{k in row m} S[m,k] * D1[k,:] ) * D2        S: [M,K] sparse (row-major keys), D1: [K,N], D2: [N,Z], C: [M,Z]
// Rows without a non-zero are only zero-filled. beta = 0 overwrites C, 1 adds into it. The same row-workspace pattern with a SPARSE accumulator is the sparse x sparse kernel.
#include <cstdint>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
namespace logds::AGREE::coo::fused {
bool chain_rows(const Coo& S, std::int64_t M, std::int64_t K, const float* D1, std::int64_t N, const float* D2, std::int64_t Z, float* C, float beta = 0.f);
}  // namespace logds::AGREE::coo::fused
