#pragma once
// star.hpp - factorised star contractions  out[o..] = sum_{shared} prod_i ( sum_{private_i} T_i[shared.., private_i..] )  where every operand is sparse, its labels are
// "shared labels (same order in all operands) then private labels" and the private labels appear nowhere else and not in the output (e.g. sbx,sby,sbz->s). The private sums are
// taken FIRST, in one linear pass over each operand's sorted keys (the distinct nnz*... join of the generic planner disappears), leaving sorted (shared-key, partial sum)
// lists that are intersected by galloping from the shortest list. Output labels must be a leading prefix of the shared labels. Reductions and the final sums accumulate in double.
#include <string_view>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
namespace logds::AGREE::coo::star {
struct Shape { int k = 0; double nsh = 0, outer = 0, nnz = 0, cells = 0, red_est = 0; std::vector<std::int64_t> out_dims; };
// is eq a factorised star of sparse operands? (header-only features; red_est = expected entries of the reduced lists, sum of nsh*(1-exp(-nnz_i/nsh)))
bool shape(const Equation& E, const std::vector<Arg>& args, Shape& sh);
inline bool shape(std::string_view eq, const std::vector<Arg>& args, Shape& sh) { const Equation* E = compile_equation(eq); return E && shape(*E, args, sh); }   // edge adapter: compiles (interns) once, no parsing here
struct Stats { double red_len_total = 0, red_len_min = 0, nnz_total = 0, matches = 0, reduce_ms = 0, merge_ms = 0; int k = 0; };
// out: dense, prod(out extents) floats, written completely. false: equation / operands not of this shape (nothing written).
bool run(const Equation& E, const std::vector<Arg>& args, std::vector<float>& out, std::vector<std::int64_t>* out_dims = nullptr, Stats* st = nullptr, bool dense_mirror = false, bool bitmap = false);
inline bool run(std::string_view eq, const std::vector<Arg>& args, std::vector<float>& out, std::vector<std::int64_t>* out_dims = nullptr, Stats* st = nullptr, bool dense_mirror = false, bool bitmap = false) { const Equation* E = compile_equation(eq); return E && run(*E, args, out, out_dims, st, dense_mirror, bitmap); }
// bitmap: the private sums read a pattern bitmap (1 bit per cell, cached per pattern) and the packed values only: group boundaries come from popcounts, no key is read.
// dense_mirror: the private sums read each operand's dense mirror (Coo::dense_mirror, built on first use and kept): contiguous float runs, 3x fewer bytes per cell than keys+values once density >~ 0.1.
}  // namespace logds::AGREE::coo::star
