#pragma once
// spgemm.hpp - sparse x sparse matrix product C[M,N] = A[M,K] * B[K,N] (Gustavson's row-by-row algorithm with a dense accumulator): for every row i of A, every non-zero A[i,k] scales
// row k of B into a workspace indexed by the column j (acc[j], a stamp array marking the touched columns); the touched columns are then emitted in order. Work = flops (one multiply-add
// per pair A[i,k] * B[k,j]) + the emit of the output; no [M,N] array is ever allocated.
//   two_phase = true : a symbolic pass counts the distinct columns of every row (exact output size, exact allocation, no copy), then the numeric pass fills the result in place.
//   two_phase = false: one pass into growing buffers, then one copy into the result block.
// The CSR index of an operand (row pointers + column indices, 32 bit) is built once per sparsity pattern and cached; values are read live from the COO. Both operands must be in identity
// level order (row-major keys over their original axes). The result is a canonical COO (sorted, unique keys; exact cancellations stay as explicit zeros).
#include <cstdint>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
namespace logds::AGREE::coo::spgemm {
struct Stats { double flops = 0, out_nnz = 0, rows_nonempty = 0; double symbolic_ms = 0, numeric_ms = 0; };
bool multiply(const Coo& A, std::int64_t M, std::int64_t K, const Coo& B, std::int64_t N, Coo& out, bool two_phase = true, Stats* st = nullptr);
// Exact flops, expected output size and non-empty rows from the two row structures (O(nnz(A)) walk, cached per pattern pair): flops = sum over nnz A[i,k] of nnz(B[k,:]);
// per row the distinct columns are N * (1 - exp(-flops_i / N)) in expectation (collisions). false when the operands are not in identity order.
bool analyse(const Coo& A, std::int64_t M, std::int64_t K, const Coo& B, std::int64_t N, Stats& st);
}  // namespace logds::AGREE::coo::spgemm
namespace logds::AGREE::coo {
// Equation-level entry (force-only, experimental): a two-operand equation that is a plain sparse x sparse matrix product after matricisation (no batch labels). false = not this shape.
bool einsum_spgemm(const Equation& E, const std::vector<Arg>& args, Coo& out, bool two_phase = true, spgemm::Stats* mult = nullptr, spgemm::Stats* ana = nullptr);
}  // namespace logds::AGREE::coo
