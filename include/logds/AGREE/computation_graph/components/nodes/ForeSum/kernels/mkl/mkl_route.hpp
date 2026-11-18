// mkl_route.hpp - optional Intel MKL sparse-BLAS route of the dispatcher (built with -DLOGDS_MKL_ROOT=<prefix>, compile definition LOGDS_WITH_MKL).
// Applies to two-operand equations that are a plain matrix product after matricisation:  C[M..,N..] = S[M..,K..] * D[K..,N..]  (S a COO in its identity level order, D dense,
// no other labels): CSR row/column indices are built once per sparsity pattern and cached; the values are the COO's own values array (read live, no copy).
// Without the definition available() is false and nothing here is ever called.
#pragma once
#include <cstdint>
#include <string>

#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"

namespace logds::AGREE::coo::mkl {
bool available();
// C (M x N, row-major, written completely) = S (M x K, rows = leading labels) * B (K x N). false: not applicable (S not in identity order, indices do not fit 32 bits, ...).
bool spmm(const Coo& S, const float* B, std::int64_t M, std::int64_t K, std::int64_t N, float* C, std::int64_t batch = 1, float beta = 0.f);   // batch > 1: block-diagonal [batch*M, batch*K]
// Matricisation of "ls,ld->lo" (labels of the sparse operand, of the dense one, of the output): fills M, K, N and returns true when it is S[M,K] * D[K,N] -> C[M,N].
// batched form: S = batch|M|K, D = batch|K|N, C = batch|M|N (batch = labels shared by both and kept); Bt = 1 for a plain matrix product. `matricise` below accepts only Bt == 1.
bool matricise_batched(const std::string& ls, const std::string& ld, const std::string& lo, const Dims& ds, const Dims& dd, std::int64_t& Bt, std::int64_t& M, std::int64_t& K, std::int64_t& N);
bool matricise(const std::string& ls, const std::string& ld, const std::string& lo, const Dims& ds, const Dims& dd, std::int64_t& M, std::int64_t& K, std::int64_t& N);
}  // namespace logds::AGREE::coo::mkl
