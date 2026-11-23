// dense_fused.hpp - fused kernels for DENSE star and chain3 contractions (row-major, contiguous, 64-byte aligned buffers are the fast case, any pointer is correct).
//
//   star   "sbx,sby,sbz->s" (k = 2..4 operands, shared labels [S,B], one private label each): out[s] = sum_b prod_i ( sum_x T_i[s,b,x] ). Nothing of size S*B*X is ever written.
//     star_fused    one pass: per (s,b) the k row sums are taken and multiplied at once, the b-sum accumulates in double          (no intermediate at all)
//     star_presum   k row-sum passes (four rows in flight, so the horizontal reductions overlap) into [S*B] arrays that stay in cache, then one vector dot-triple pass
//   chain3 "ab,bc,cd->ad": Y[A,D] = X[A,B] W1[B,C] W2[C,D]
//     chain3_rowblock  row blocks of X: T = Xblk W1 lives in a small buffer (L1/L2), Y blk = T W2 straight after it - the A x C intermediate never reaches memory (two library GEMMs per block)
//     chain3_assoc     (W1 W2) first, then X (W1 W2): fewer flops when D < C and A is large (a re-association, same value up to rounding)
//     chain3_tile      own Highway kernel: 4 rows x vector-wide column chunks of the intermediate in registers, the second product folded in, all-zero x groups skipped
// Every kernel is checked against a float64 reference in tests/test_dense_fused.cpp; the selection between them is made by the cost rules in `dense_fused::choose` (and registered as routes).
// Provenance (details in ALGORITHMS.md): the techniques are standard - factorised/aggregate push-down and loop fusion (star), back-to-back GEMM fusion (rowblock; cf. Bolt, MLSys 2022), matrix-chain ordering (assoc),
// register-blocked GEMM micro-kernels (tile). Only the Highway implementations are ours; we claim no novelty. Measured: star kernels win (2-3x vs NdVec::einsum), the chain3 kernels do not beat one large MKL GEMM.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"

namespace logds::AGREE::dense_fused {

struct StarShape { int k = 0; std::size_t S = 0, B = 0; std::size_t n[4] = {}; };
// gradient einsum of one star input, as the tape builds it (EinsumSpec::grad_plan): operands = [up (s), the other m star operands (sb?), the ones-vector of the differentiated input's private label (y)], output = s b y.
// out[s,b,y] = up[s] * prod_j ( sum_p T_j[s,b,p] ) * v[y]
struct StarBwdShape { int m = 0; std::size_t S = 0, B = 0, ny = 0; std::size_t n[3] = {}; };
bool parse_star_bwd(const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& shapes, StarBwdShape& out);
void star_bwd(const StarBwdShape& sh, const float* g, const float* const* op, const float* v, float* out);
// ---- row sums taken once per step (the engine keeps them in the tensor's OperandCache) -----------------------------------------------------------------
// The forward star and the gradient einsums of its inputs all need the same row sums of the same tensors (sum over the last axis, [S*B] floats). Taken once and shared, a training step reads each
// big operand once instead of 2-3 times.
void row_sums(const float* v, std::size_t rows, std::size_t n, float* r);
void star_from_rowsums(const StarShape& sh, const float* const* rs, float* out);                                  // forward: out[s] = sum_b prod_j rs_j[s*B+b]
void star_bwd_from_rowsums(const StarBwdShape& sh, const float* g, const float* const* rs, const float* v, float* out);   // backward, rs = the m other operands' row sums
struct ChainShape { std::size_t A = 0, B = 0, C = 0, D = 0; };

// recognise the equation (letters are arbitrary; labels must be in canonical order, no transposes) and read the extents from the operand shapes
bool parse_star(const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& shapes, StarShape& out);
bool parse_chain3(const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& shapes, ChainShape& out);

void star_fused(const StarShape& sh, const float* const* op, float* out);
void star_presum(const StarShape& sh, const float* const* op, float* out);

void chain3_rowblock(const ChainShape& sh, const float* X, const float* W1, const float* W2, float* Y);
void chain3_assoc(const ChainShape& sh, const float* X, const float* W1, const float* W2, float* Y);
void chain3_tile(const ChainShape& sh, const float* X, const float* W1, const float* W2, float* Y);

// ---- run-time selection ---------------------------------------------------------------------------------------------------------------------------
enum class Kernel { None, StarFused, StarPresum, StarBwd, ChainRowblock, ChainAssoc, ChainTile };
const char* kernel_name(Kernel k);
// Predicted ms of one kernel (header-only: shapes only). Constants are named parameters, set by calibrate_constants() or by hand; `0` = the kernel does not apply.
double predict_star(Kernel k, const StarShape& sh);
double predict_chain(Kernel k, const ChainShape& sh);
Kernel choose_star(const StarShape& sh);
Kernel choose_chain(const ChainShape& sh);

// one call for the engine: if `eq` over `shapes` is a dense star / chain3, run the chosen kernel into `out` (resized to the result) and return true
bool try_run(const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& shapes, const float* const* op, std::vector<float>& out, std::vector<std::int64_t>& out_shape, Kernel* used = nullptr);
bool run_kernel(Kernel k, const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& shapes, const float* const* op, std::vector<float>& out, std::vector<std::int64_t>& out_shape);

// two-step form for callers that own the output buffer (the engine allocates the result aligned): plan() recognises the equation, picks the kernel (None = leave it to the library) and gives the
// result extents; run_into() writes prod(out_shape) floats into `out`.
bool plan(const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& shapes, Kernel& k, std::vector<std::int64_t>& out_shape);
void run_into(Kernel k, const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& shapes, const float* const* op, float* out);

// ---- edge adapters: compile (intern) the text once, then the Equation overloads above; the kernels themselves never see text ----
inline bool parse_star(std::string_view eq, const std::vector<std::vector<std::int64_t>>& sh, StarShape& o) { const coo::Equation* E = coo::compile_equation(eq); return E && parse_star(*E, sh, o); }
inline bool parse_chain3(std::string_view eq, const std::vector<std::vector<std::int64_t>>& sh, ChainShape& o) { const coo::Equation* E = coo::compile_equation(eq); return E && parse_chain3(*E, sh, o); }
inline bool parse_star_bwd(std::string_view eq, const std::vector<std::vector<std::int64_t>>& sh, StarBwdShape& o) { const coo::Equation* E = coo::compile_equation(eq); return E && parse_star_bwd(*E, sh, o); }
inline bool try_run(std::string_view eq, const std::vector<std::vector<std::int64_t>>& sh, const float* const* op, std::vector<float>& out, std::vector<std::int64_t>& os, Kernel* used = nullptr) { const coo::Equation* E = coo::compile_equation(eq); return E && try_run(*E, sh, op, out, os, used); }
inline bool run_kernel(Kernel k, std::string_view eq, const std::vector<std::vector<std::int64_t>>& sh, const float* const* op, std::vector<float>& out, std::vector<std::int64_t>& os) { const coo::Equation* E = coo::compile_equation(eq); return E && run_kernel(k, *E, sh, op, out, os); }
inline bool plan(std::string_view eq, const std::vector<std::vector<std::int64_t>>& sh, Kernel& k, std::vector<std::int64_t>& os) { const coo::Equation* E = coo::compile_equation(eq); return E && plan(*E, sh, k, os); }
inline void run_into(Kernel k, std::string_view eq, const std::vector<std::vector<std::int64_t>>& sh, const float* const* op, float* out) { if (const coo::Equation* E = coo::compile_equation(eq)) run_into(k, *E, sh, op, out); }

struct Constants { double star_fused_ns_per_elem = 0.35, star_presum_ns_per_elem = 0.30, gemm_ns_per_flop = 0.012, tile_ns_per_flop = 0.02, call_ns = 3000, presum_max_bytes = 262144; bool chain_enabled = false; };
Constants& constants();

}  // namespace logds::AGREE::dense_fused
