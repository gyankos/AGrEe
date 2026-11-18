// sparse_ew.hpp - element-wise kernels on the Coo layout of a Tensor<NdVec> (the zero-preserving operators; see structures/layout.hpp and op_node.hpp).
// Exactness against the dense kernels (the Coo stands for the dense tensor whose absent cells are exactly 0):
//   * relu: f(0) = 0, so the absent cells stay 0 whatever the values are (NaN and inf included: where(x > 0, x, 0) is the same formula on the stored values).
//   * Hadamard Coo x Dense: 0 * d = 0 only when d is finite (0 * inf = NaN in the dense product), so the caller checks dense_finite() and falls back to the dense kernel otherwise.
//   * backward scatters (gradient confined to the pattern) are exact only when the upstream gradient is finite, for the same reason; the caller checks finite().
// Values the operator maps to 0 stay stored (explicit zeros): compaction is not done here (it costs a pass; the cost model of a consumer decides whether it pays).
#pragma once
#include <functional>
#include <memory>
#include "logds/AGREE/computation_graph/operands/tensor.hpp"

namespace logds::AGREE::sparse_ew {

std::shared_ptr<coo::Coo> relu_forward(const coo::Coo& x);                           // y = copy of x's pattern, values max(v, 0) with NaN -> 0
void relu_backward(const coo::Coo& x, const NdVec& up, NdVec& g);                     // g (zero-filled, shape of up) [cell] = up[cell] where the stored value > 0
std::shared_ptr<coo::Coo> mul_dense_forward(const coo::Coo& s, const NdVec& d);      // y = copy of s's pattern, values v * d[cell]
void mul_dense_backward(const coo::Coo& s, const NdVec& up, NdVec& g);                // g (zero-filled) [cell] = up[cell] * v      (the gradient of the DENSE factor)
// Zero-preserving element-wise map f (f(0) = 0, the absent cells stay 0) applied to the STORED values of X in whatever sparse layout it holds, delivering the SAME layout:
//   Coo / Csf (and a dense tensor with a sparse twin) -> Coo / Csf with the pattern copied; RowSparse -> RowSparse with the same rows; Stream -> Stream (a MapCursor: the values are mapped
//   batch by batch when the consumer pulls); force_coo delivers a Coo whatever the input layout. `f` is the operator's own dense formula applied to a 1-D array of the stored values, so it is bit-identical to the dense kernel.
// Returns false (nothing touched) when X holds no sparse representation.
using ValueFn = std::function<NdVec(const NdVec&)>;
bool map_forward(Tensor<NdVec>& X, Tensor<NdVec>& out, bool force_coo, const ValueFn& f);   // force_coo: read X as a Coo (RowSparse / Stream are converted, counted) and deliver a Coo
// N-ary merge of sparse operands of the SAME shape, folded left to right with the operator's own dense formula `f(acc, next)` applied to 1-D arrays of the aligned values
// (so each cell is computed by exactly the dense kernel's arithmetic, an absent operand cell being the literal 0 it stands for):
//   intersect = true : product-like operators (a cell absent in any operand is 0 * x = 0). Exact only if every stored value of every operand is finite (0 * inf = NaN in the dense
//                      product): otherwise returns false before computing anything.
//   intersect = false: union operators with f(0, 0) = 0 (sum, min, max, a + b - ab, ...): the result pattern is the union, exact for any values.
// Operands may be in any sparse layout (RowSparse / Stream are converted to Coo, counted in layout_stats().converted); returns false (nothing touched, nothing converted) when some operand has
// no sparse representation, the dims differ, or an operand is stored in a non-identity axis order (the caller then runs the dense kernel).
using CombineFn = std::function<NdVec(const NdVec&, const NdVec&)>;
bool merge_forward(const std::vector<Tensor<NdVec>*>& ins, Tensor<NdVec>& out, bool intersect, const CombineFn& f);
bool finite(const NdVec& x);                                                          // every element finite (one Highway pass)
bool dense_finite(Tensor<NdVec>& t);                                                  // same, cached in the tensor's OperandCache for the step

}  // namespace logds::AGREE::sparse_ew
