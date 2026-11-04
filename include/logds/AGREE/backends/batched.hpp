#pragma once
// batched.hpp - batched sparse x dense products  C[b,p,:] = sum_q S[b,p,q] D[b,q,:]  (S = batch|M|K sparse, D = batch|K|N dense, C = batch|M|N) that touch only the LIVE rows of the
// block-diagonal matrix. A whole-matrix SpMM (MKL, scipy) writes every one of Bt*M*N output cells; at the sparsities where most (b,p) rows are empty the output pass dominates, so
// the work here is proportional to nnz*N + live_rows*N and the delivery chooses what to pay for the empty rows:
//   RowSparse - live rows only (no empty row is ever written),
//   dense     - a calloc'd buffer (zero pages are not touched), only the live rows are written.
// A3a: compact CSR over the live rows + ONE MKL SpMM into a compact block (pattern arrays cached per pattern). A3b: own row kernel (register accumulator, SIMD over N).
#include <string>
#include "row_sparse.hpp"
namespace logds::AGREE::coo::batched {
struct Stats { double live_rows = 0, nnz = 0, N = 0, rows_total = 0; };
// eq "ls,ld->lo" with args[sparse_idx] sparse, the other dense. mkl_kernel: A3a, otherwise A3b. Exactly one of rs / dense_out is non-null (dense_out: Bt*M*N zeroed floats, e.g. FloatBuf::zeroed).
// false: not a batched sparse x dense product of this shape (nothing written).
bool run(const std::string& eq, const std::vector<Arg>& args, bool mkl_kernel, RowSparse* rs, float* dense_out, Stats* st = nullptr);
// Page model of a lazily-zeroed dense result: the live rows land at (nearly) random places, a first touch costs ~hp4_us per 4 KiB page or ~hp2_us per 2 MiB huge page (the kernel zeroes
// the whole huge page). Huge pages win when most of the buffer is touched anyway (d >= ~1e-3 here), lose when few rows are live. Constants measured on the dev box (re-fit by the profile).
bool prefer_huge(double live_rows, double rows_total, double N, double hp4_us = 2.2, double hp2_us = 500.0);
}  // namespace logds::AGREE::coo::batched
