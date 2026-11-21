#pragma once
// tspmm.hpp - TRANSPOSED sparse x dense products  out[b,c,:] = sum_r S[b,r,c] G[b,r,:]  (S = batch|R|C sparse in identity order, G = batch|R|N dense, out = batch|C|N dense). This is the
// backward of a sparse input X (dD = X^T g) and of a sparse-times-dense layer with no batch label (dW = X^T g, Bt = 1). Two kernels, both reading the COO in its stored order (no permuted copy):
//   L1Workspace - one batch at a time: a dense C x N workspace (L1/L2-resident) receives the scattered rows v*G[r,:] of every nonzero of the batch, then one streaming copy to the output.
//   Csc         - loop inversion: a cached CSC index (output row -> its entries) lets every output row be accumulated in registers and written ONCE (no read-modify-write on the output).
// The pattern arrays (row index into G, output column, batch and CSC pointers) are cached per sparsity pattern; the values are read live on every call.
#include <string_view>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
namespace logds::AGREE::coo::tspmm {
struct Shape { int si = 0; std::int64_t Bt = 1, R = 1, C = 1, N = 1; Dims out_dims; std::vector<int> axB, axR, axC; };   // ax*: axes of the sparse operand (original numbering) that form each group, in label order
enum class Kernel { L1Workspace, Csc };
// is eq "S,G->O" (either operand order) a transposed product of this shape? Any stored order of the COO is fine (a planner may have re-sorted it): the pattern cache decodes the keys by the stored order.
bool shape(const Equation& E, const std::vector<Arg>& args, Shape& sh);
inline bool shape(std::string_view eq, const std::vector<Arg>& args, Shape& sh) { const Equation* E = compile_equation(eq); return E && shape(*E, args, sh); }   // edge adapter
// out: Bt*C*N floats, ZEROED by the caller. false: not applicable (nothing written).
bool run(const Equation& E, const std::vector<Arg>& args, Kernel k, float* out);
inline bool run(std::string_view eq, const std::vector<Arg>& args, Kernel k, float* out) { const Equation* E = compile_equation(eq); return E && run(*E, args, k, out); }
}  // namespace logds::AGREE::coo::tspmm
