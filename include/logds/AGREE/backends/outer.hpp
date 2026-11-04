#pragma once
// outer.hpp - sparse outer product C[a.., b..] = A[a..] * B[b..] (no shared label, no summed label): there is nothing to accumulate, so the result is the Kronecker product of the two
// sorted entry lists, emitted in order: key(i, j) = keyA[i] * numel(B) + keyB[j], value = valA[i] * valB[j]; nnzA * nnzB entries, written once, sequentially. Both operands must
// be in identity level order and the output labels must be A's labels then B's (or B's then A's); any other interleaving is the general planner's.
#include <vector>
#include "sparse_coo.hpp"
#include "equation.hpp"
namespace logds::AGREE::coo {
// false = not this shape / does not fit (the caller falls back). `bytes_out` receives the size of the result block.
bool einsum_outer(const Equation& E, const std::vector<Arg>& args, Coo& out);
namespace outer { bool product(const Coo& A, const Coo& B, Coo& out, const Dims& odims); }
}  // namespace logds::AGREE::coo
