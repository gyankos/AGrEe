// sparse_ew.hpp - element-wise kernels on the Coo layout of a Tensor<NdVec> (the zero-preserving operators; see structures/layout.hpp and op_node.hpp).
// Exactness against the dense kernels (the Coo stands for the dense tensor whose absent cells are exactly 0):
//   * relu: f(0) = 0, so the absent cells stay 0 whatever the values are (NaN and inf included: where(x > 0, x, 0) is the same formula on the stored values).
//   * Hadamard Coo x Dense: 0 * d = 0 only when d is finite (0 * inf = NaN in the dense product), so the caller checks dense_finite() and falls back to the dense kernel otherwise.
//   * backward scatters (gradient confined to the pattern) are exact only when the upstream gradient is finite, for the same reason; the caller checks finite().
// Values the operator maps to 0 stay stored (explicit zeros): compaction is not done here (it costs a pass; the cost model of a consumer decides whether it pays).
#pragma once
#include <memory>
#include "logds/AGREE/computation_graph/operands/tensor.hpp"

namespace logds::AGREE::sparse_ew {

std::shared_ptr<coo::Coo> relu_forward(const coo::Coo& x);                           // y = copy of x's pattern, values max(v, 0) with NaN -> 0
void relu_backward(const coo::Coo& x, const NdVec& up, NdVec& g);                     // g (zero-filled, shape of up) [cell] = up[cell] where the stored value > 0
std::shared_ptr<coo::Coo> mul_dense_forward(const coo::Coo& s, const NdVec& d);      // y = copy of s's pattern, values v * d[cell]
void mul_dense_backward(const coo::Coo& s, const NdVec& up, NdVec& g);                // g (zero-filled) [cell] = up[cell] * v      (the gradient of the DENSE factor)
bool finite(const NdVec& x);                                                          // every element finite (one Highway pass)
bool dense_finite(Tensor<NdVec>& t);                                                  // same, cached in the tensor's OperandCache for the step

}  // namespace logds::AGREE::sparse_ew
