#pragma once
// row_sparse.hpp - RowSparse: the "sparse prefix, dense tail" result format (TACO: Compressed...Compressed, Dense). The leading `nprefix` axes are stored sparsely as ONE linear key per
// stored row (sorted, unique); every stored row carries `tail` dense cells (the product of the trailing extents). A result whose support is whole rows - a sparse factor times dense
// factors: every touched row is a dense vector of width R - pays the index and the emit cost once per ROW, not once per cell, and never allocates or zero-fills the empty rows.
// COO is the canonical interchange (to_coo); CSF views for joins are built from it on demand.
#include <cstdint>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/float_buf.hpp"
namespace logds::AGREE::coo {
struct RowSparse {
    std::vector<std::int64_t> dims;      // full extents (prefix axes first)
    int nprefix = 0;                     // number of leading sparse axes
    std::int64_t tail = 1;               // dense cells per stored row
    std::vector<std::uint64_t> row;      // linear prefix keys, ascending
    FloatBuf data;                       // row.size() * tail values (allocated uninitialised: the kernel writes every cell once)
    std::size_t rows() const { return row.size(); }
    std::size_t bytes() const { return row.size() * sizeof(std::uint64_t) + data.size() * sizeof(float); }
    // the dense image (row-major over dims): zero everywhere except the stored rows; `out` has prod(dims) floats
    void to_dense(float* out) const;
    // writes the stored rows into `out`, which must ALREADY be all zeros (a lazily-zeroed buffer, FloatBuf::zeroed): no fill pass, untouched pages stay untouched
    void scatter_into_zeroed(float* out) const;
    // COO of the entries that are not exactly zero
    Coo to_coo() const;
};
namespace fused {
// C[row,:] = (sum_k S[row,k] D1[k,:]) * D2  for the non-empty rows of S only, written compactly into `out` (dims/nprefix/tail are set by the caller). Same preconditions as chain_rows.
bool chain_rows_sparse(const Coo& S, std::int64_t K, const float* D1, std::int64_t N, const float* D2, std::int64_t Z, RowSparse& out);
}  // namespace fused
// Equation-level entry (experimental, force-only): a three-operand chain  S[M..,K] * D1[K,N] * D2[N,Z..] -> [M.., Z..]  with ONE sparse first-or-any operand; returns false when the
// equation / operands are not of this shape (the caller falls back). `est_ms` receives the time model's prediction.
bool einsum_rows(const struct Equation& E, const std::vector<Arg>& args, RowSparse& out, double* est_ms = nullptr);
// applicability + features of the chain: nnz of the sparse operand, N (contracted dense extent), expected non-empty rows, Zn (dense tail), output cells
struct RowsShape { double nnz = 0, N = 0, rows = 0, Zn = 0, out_cells = 0; };
bool rows_probe(const struct Equation& E, const std::vector<Arg>& args, RowsShape& sh);
}  // namespace logds::AGREE::coo
