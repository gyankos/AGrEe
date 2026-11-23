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
// ---- Coo-valued gradients (the confined backward kernels; absent gradient cells are exactly 0). Every function returns nullptr when an operand is stored in a non-identity axis order (the caller then
// runs the dense backward). Exactness gates are the callers' (finite factors): see ReLUOp / NAndHadamardProductOp.
bool is_identity(const coo::Coo& c);                                                            // stored order = original row-major order (keys are the cells)
bool finite_vals(const coo::Coo& c);                                                            // every stored value finite
void clip_values(coo::Coo& c, double bound);                                                    // values clipped to [-bound, bound] (the absent zeros are untouched)
std::shared_ptr<coo::Coo> coo_add(const coo::Coo& a, const coo::Coo& b);                        // union sum
void scatter_add(NdVec& dense, const coo::Coo& g);                                              // dense[cell] += value
std::shared_ptr<coo::Coo> relu_grad_from_dense(const coo::Coo& x, const NdVec& up);             // gradient of relu(x) for a DENSE upstream: pattern = the stored cells with x > 0 (up finite: caller)
std::shared_ptr<coo::Coo> relu_grad_from_coo(const coo::Coo& up, Tensor<NdVec>& X);              // Coo upstream: the cells of up where x > 0 (x read from X's Coo or dense value)
std::shared_ptr<coo::Coo> mul_coo_intersect(const coo::Coo& up, const coo::Coo& s);             // values up * s on the cells both store (exact when s is finite)
bool x_finite(Tensor<NdVec>& X);                                                                // the value of X is finite everywhere (dense: cached pass; sparse: the stored values; the absent zeros are finite)
std::shared_ptr<NdVec> gather_at(const coo::Coo& pattern, Tensor<NdVec>& X);                    // x at the cells of `pattern` as a 1-D array (absent = 0); nullptr for a non-identity order
std::shared_ptr<coo::Coo> with_values(const coo::Coo& pattern, const NdVec& v);                  // the pattern of `pattern` carrying the values v (same order and keys)
// Stack of same-shape Coos along a new axis (exact for any values); all in the identity order, else nullptr. The gradient of input i is slice_coo(up, axis, i, i + 1) reshaped.
std::shared_ptr<coo::Coo> stack_coo(const std::vector<const coo::Coo*>& cs, int axis);
// gather_nd from a Coo source (identity order) with a dense index tensor into a DENSE result, without densifying the source: a binary search per index tuple. nullptr when an index is out of range
// or the order is not the identity (the dense path then runs, and raises its own error).
std::shared_ptr<NdVec> gather_nd_coo(const coo::Coo& src, const NdVec& indices);
// Sparse x dense products of a rank-2 Coo S [m, n] (identity order), dense results: spmm = S . W (W [n, k]) -> [m, k]; spmm_t = S^T . G (G [m, k]) -> [n, k]. Absent cells of S skip their rows of W / G:
// exact when the dense factor is finite (0 * inf is NaN in the dense product), so the caller gates on dense_finite / finite. nullptr: not applicable.
std::shared_ptr<NdVec> spmm(const coo::Coo& s, const NdVec& w);
std::shared_ptr<NdVec> spmm_t(const coo::Coo& s, const NdVec& g);
// Reduction of a Coo over the axes with drop[a] = true into a DENSE tensor of the retained axes (original order), without densifying the input. Absent cells are zeros: Sum is exact for any
// values; Prod / Max / Min need finite stored values (nullptr otherwise: the dense path runs) and include the implicit zero when the fibre is not full; CountGt / AnyGt count / test the cells > 0.5
// (a NaN is not > 0.5, as in the dense predicate). Identity order required (nullptr otherwise).
enum class ReduceKind : std::uint8_t { Sum, Prod, Max, Min, CountGt, AnyGt };
std::shared_ptr<NdVec> reduce_coo(const coo::Coo& c, const std::vector<bool>& drop, ReduceKind kind);
// Index maps (reshape / squeeze / permute / slice): exact key remappings, valid for ANY stored values (nothing is multiplied). They need the identity order (null otherwise).
std::shared_ptr<coo::Coo> reshape_coo(const coo::Coo& c, const coo::Dims& new_dims);              // same keys, new extents (row-major: the cell index does not change)
std::shared_ptr<coo::Coo> permute_coo(const coo::Coo& c, const std::vector<int>& perm);           // out axis k = in axis perm[k]
std::shared_ptr<coo::Coo> slice_coo(const coo::Coo& c, int dim, std::int64_t start, std::int64_t end);                    // the entries with start <= coord[dim] < end, coord shifted by start
std::shared_ptr<coo::Coo> unslice_coo(const coo::Coo& c, const coo::Dims& full, int dim, std::int64_t start);              // the inverse (the gradient of a slice): coord[dim] shifted by +start into `full`
void densify_grad(Tensor<NdVec>& t);                                                           // a Coo gradient -> the dense gradient (counted in layout_stats().densified)
bool finite(const NdVec& x);                                                          // every element finite (one Highway pass)
bool dense_finite(Tensor<NdVec>& t);                                                  // same, cached in the tensor's OperandCache for the step

}  // namespace logds::AGREE::sparse_ew
