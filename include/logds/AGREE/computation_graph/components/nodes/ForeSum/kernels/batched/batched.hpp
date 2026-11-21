#pragma once
// batched.hpp - batched sparse x dense products  C[b,p,:] = sum_q S[b,p,q] D[b,q,:]  (S = batch|M|K sparse, D = batch|K|N dense, C = batch|M|N) that touch only the LIVE rows of the
// block-diagonal matrix. A whole-matrix SpMM (MKL, scipy) writes every one of Bt*M*N output cells; at the sparsities where most (b,p) rows are empty the output pass dominates, so
// the work here is proportional to nnz*N + live_rows*N and the delivery chooses what to pay for the empty rows:
//   RowSparse - live rows only (no empty row is ever written),
//   dense     - a calloc'd buffer (zero pages are not touched), only the live rows are written.
// A3a: compact CSR over the live rows + ONE MKL SpMM into a compact block (pattern arrays cached per pattern). A3b: own row kernel (register accumulator, SIMD over N).
#include <functional>
#include <string_view>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
namespace logds::AGREE::coo::batched {
struct Shape { int si = 0; std::int64_t Bt = 1, M = 1, K = 1, N = 1; Dims out_dims; int nprefix = 0; };
// is eq a batched sparse x dense product of this shape (sparse operand in identity order)? fills the matricisation and the output extents
bool shape(const Equation& E, const std::vector<Arg>& args, Shape& sh);
// distinct live (b,p) rows of the sparse operand: exact, cached per pattern (ingest statistic)
std::size_t live_rows(const Coo& S, std::int64_t M, std::int64_t K);
struct Stats { double live_rows = 0, nnz = 0, N = 0, rows_total = 0; };
// eq "ls,ld->lo" with args[sparse_idx] sparse, the other dense. mkl_kernel: A3a, otherwise A3b. Exactly one of rs / dense_out is non-null (dense_out: Bt*M*N zeroed floats, e.g. FloatBuf::zeroed).
// false: not a batched sparse x dense product of this shape (nothing written).
// threads > 1: the live rows are split into contiguous chunks of equal nnz (disjoint output rows, no synchronisation); the MKL kernel uses mkl_set_num_threads_local(threads).
bool run(const Equation& E, const std::vector<Arg>& args, bool mkl_kernel, RowSparse* rs, float* dense_out, Stats* st = nullptr, int threads = 1);
// Sequential STREAM: the same product produced block by block. A block is `nrows` consecutive live rows computed into one small buffer that stays cache-resident (block_rows * N floats, ~128 KiB by
// default) and handed to `sink(rows, nrows, block)` (rows[i] = linear (b,p) id of block row i, block = nrows x N floats, valid until the sink returns); nothing larger than a block is ever materialised.
// The sink decides the exit: scatter into a dense buffer, append to a COO, feed the next contraction. block_rows = 0: automatic.
using BlockSink = std::function<void(const std::uint64_t* rows, std::size_t nrows, const float* block)>;
bool run_stream(const Equation& E, const std::vector<Arg>& args, bool mkl_kernel, const BlockSink& sink, Stats* st = nullptr, std::size_t block_rows = 0);
// edge adapters: compile (intern) the text once, then the Equation overloads; the kernels never see text
inline bool shape(std::string_view eq, const std::vector<Arg>& a, Shape& sh) { const Equation* E = compile_equation(eq); return E && shape(*E, a, sh); }
inline bool run(std::string_view eq, const std::vector<Arg>& a, bool mkl_kernel, RowSparse* rs, float* dense_out, Stats* st = nullptr, int threads = 1) { const Equation* E = compile_equation(eq); return E && run(*E, a, mkl_kernel, rs, dense_out, st, threads); }
inline bool run_stream(std::string_view eq, const std::vector<Arg>& a, bool mkl_kernel, const BlockSink& sink, Stats* st = nullptr, std::size_t block_rows = 0) { const Equation* E = compile_equation(eq); return E && run_stream(*E, a, mkl_kernel, sink, st, block_rows); }
// Page model of a lazily-zeroed dense result: the live rows land at (nearly) random places, a first touch costs ~hp4_us per 4 KiB page or ~hp2_us per 2 MiB huge page (the kernel zeroes
// the whole huge page). Huge pages win when most of the buffer is touched anyway (d >= ~1e-3 here), lose when few rows are live. The two costs come from the machine configuration file (machine.hpp), measured by `tune_routes measure` on first use.
bool prefer_huge(double live_rows, double rows_total, double N, double hp4_us = -1.0, double hp2_us = -1.0);   // < 0: the machine file (machine.hpp)
}  // namespace logds::AGREE::coo::batched
