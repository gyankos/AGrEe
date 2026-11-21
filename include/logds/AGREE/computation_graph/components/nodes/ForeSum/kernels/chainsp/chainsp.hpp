#pragma once
// chainsp.hpp - einsum with ONE sparse operand and two or more dense ones (the chain  X W1 W2  and its gradients  dW1 = X^T (G W2^T),  dW2 = (X W1)^T G), executed without ever densifying the sparse operand.
// The dense operands are contracted into small dense intermediates (GEMM) and the sparse operand meets an intermediate in ONE sparse-times-dense product that reads its stored entries once
// (scatter of v * T[row of the shared labels, :] into the output row of the kept labels). Two plan shapes, the cheaper one by the work estimate:
//   dense-first   T = contraction of ALL dense operands (labels: the sparse operand's and the output's), then S x T            e.g.  dW1[i,h] = sum_b X[b,i] (G W2^T)[b,h]
//   sparse-first  U = S x d_j for one dense operand d_j (the sparse entries read once), then the rest densely               e.g.  dW2[h,k] = sum_b (X W1)[b,h] G[b,k]
// The per-entry offsets (output base, T base) are cached per pattern / stored order / label structure: a pattern whose stored order was changed by a planner never hits a stale entry.
#include <string_view>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/float_buf.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
namespace logds::AGREE::coo::chainsp {
struct Plan { bool ok = false; int si = 0; int first = -1; /* -1: dense-first, else the index of the dense operand paired with S first */ double dense_flops = 0, sparse_flops = 0, est_ns = 0; Dims out_dims; };
// applicable: >= 3 operands, exactly one sparse (plain COO, no 'ones' / derived view), the others dense, explicit output, no repeated labels. est_ns: 0.03 ns per dense flop + 0.3 ns per sparse multiply-add.
bool plan(const Equation& E, const std::vector<Arg>& args, Plan& p);
inline bool plan(std::string_view eq, const std::vector<Arg>& args, Plan& p) { const Equation* E = compile_equation(eq); return E && plan(*E, args, p); }   // edge adapter
// out: prod(out_dims) floats; the result is written (not accumulated).
bool run(const Equation& E, const std::vector<Arg>& args, const Plan& p, FloatBuf& out);
inline bool run(std::string_view eq, const std::vector<Arg>& args, const Plan& p, FloatBuf& out) { const Equation* E = compile_equation(eq); return E && run(*E, args, p, out); }
}  // namespace logds::AGREE::coo::chainsp
