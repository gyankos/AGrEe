#pragma once
// outer.hpp - sparse outer product C[a.., b..] = A[a..] * B[b..] (no shared label, no summed label): there is nothing to accumulate, so the result is the Kronecker product of the two
// sorted entry lists, emitted in order: key(i, j) = keyA[i] * numel(B) + keyB[j], value = valA[i] * valB[j]; nnzA * nnzB entries, written once, sequentially. Both operands must
// be in identity level order and the output labels must be A's labels then B's (or B's then A's); any other interleaving is the general planner's.
#include <functional>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/float_buf.hpp"
namespace logds::AGREE::coo {
// false = not this shape / does not fit (the caller falls back). `bytes_out` receives the size of the result block.
bool einsum_outer(const Equation& E, const std::vector<Arg>& args, Coo& out);
// operands + output label order check shared by the entry points; returns 1 (A then B), 2 (B then A) or 0 (not an outer product), `od` = the output dims
int outer_shape(const Equation& E, const std::vector<Arg>& args, Dims& od);
// the same product delivered DENSE: both operands are densified (small: numel(A) + numel(B)), then every output cell is written exactly once by a Highway broadcast kernel (outer_simd.hpp): no pre-zero, no read-modify-write.
bool einsum_outer_dense(const Equation& E, const std::vector<Arg>& args, FloatBuf& out, Dims& od);
namespace outer {
// `out` of the right size and dims is REUSED (a node-owned result buffer: no allocation, no first touch); otherwise it is (re)allocated.
bool product(const Coo& A, const Coo& B, Coo& out, const Dims& odims);
// Pull-style emit in bounded blocks: `sink(keys, vals, n)` is called for consecutive chunks of at most `block` entries (sorted, unique keys) that live in ONE reused buffer - the result is
// never materialised (memory = 12 * block bytes whatever nnzA * nnzB is). Returns the number of entries produced.
std::size_t stream(const Coo& A, const Coo& B, std::size_t block, const std::function<void(const std::uint64_t*, const float*, std::size_t)>& sink);
}
}  // namespace logds::AGREE::coo
