// sddmm.hpp - einsum restricted to the stored cells of a sparse PATTERN (sampled dense-dense product, SDDMM, generalised to any equation).
// out[c] = sum over the labels absent from the output of prod_k operand_k[...]   only for the cells c stored in `pattern`; every other cell of the (dense) result is 0.
// Used for the gradient of a sparse parameter with a fixed mask: dX[i,k] = sum_n g[i,n] D[k,n] costs nnz*N instead of rows*cols*N.
// Cost = nnz * (product of the contracted extents); the equation is the gradient plan of EinsteinSumOp (upstream first, then the other operands).
#pragma once
#include <stdexcept>
#include <string_view>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
namespace logds::AGREE::coo {
// `pattern.dims` must equal the extents of the output labels, in output order. Repeated labels inside one operand are not supported (throws).
NdVec einsum_at_pattern(const Equation& E, const std::vector<NdVec>& operands, const Coo& pattern);
// the same result with another kernel for the binary pattern product (separate routes, einsum_at_pattern is unchanged): Blocked = four cells sharing the A row + prefetch (sddmm.blocked.dense);
// Tiled = row-panel GEMM then gather of the stored cells (sddmm.tiled.dense; falls back to Dot when an output label is in both operands); CellVec = cell-vectorised gather-FMA for a short contraction (sddmm.cellvec.dense)
// ColSorted = the blocked kernel over the cells in B-row order (a B row stays hot, the A rows stream: the CSC counterpart); CellVec also takes a strided contraction directly (no operand transposes)
// Fused = >= 3 operands walked per stored cell with no dense intermediate T (cost nnz * all contracted extents).
// The new kernels (every kernel but Dot) also drop all-ones 1-D operands whose label another operand carries (ones-vector elimination).
// Strip = the blocked kernel over the contraction in chunks of 512 (long contractions); TileMask = block-masked GEMM: only the 32x64 tiles that contain a stored cell are multiplied.
enum class PatKernel { Dot, Blocked, Tiled, CellVec, ColSorted, Fused, Strip, TileMask };
NdVec einsum_at_pattern_kernel(PatKernel k, const Equation& E, const std::vector<NdVec>& operands, const Coo& pattern);
// COMPACT result: only the stored values, as a Coo with the pattern's cells (no dense output: no zero fill of rows*cols floats, no scatter); the routes sddmm.*.coo (native format Coo). Same kernels as above.
// the values only, in the storage order of `pattern` (what the tape's compact gradient holds)
std::vector<float> einsum_at_pattern_values(PatKernel k, const Equation& E, const std::vector<NdVec>& operands, const Coo& pattern);
Coo einsum_at_pattern_compact(PatKernel k, const Equation& E, const std::vector<NdVec>& operands, const Coo& pattern);
// What the kernel will do, from the header only (route features): nnz of the pattern, the product of the contracted extents of the binary stage, and for >= 3 operands the dense
// intermediate T (cells, and the dense work of forming it).
struct PatternCost { double fused_work = 0, nnz = 0, cells = 0, contracted = 1, t_cells = 0, t_flops = 0; };
bool pattern_cost(const Equation& E, const std::vector<IntShape>& operand_shapes, const Coo& pattern, PatternCost& pc);
// ---- edge adapters: compile (intern) the text once, then the Equation overloads. The kernels never see text; a text that cannot be compiled throws like an unparsable one did. ----
namespace detail { inline const Equation& compiled(std::string_view eq) { const Equation* E = compile_equation(eq); if (!E) throw std::invalid_argument("einsum_at_pattern: the equation is not supported"); return *E; } }
inline NdVec einsum_at_pattern(std::string_view eq, const std::vector<NdVec>& o, const Coo& p) { return einsum_at_pattern(detail::compiled(eq), o, p); }
inline NdVec einsum_at_pattern_kernel(PatKernel k, std::string_view eq, const std::vector<NdVec>& o, const Coo& p) { return einsum_at_pattern_kernel(k, detail::compiled(eq), o, p); }
inline std::vector<float> einsum_at_pattern_values(PatKernel k, std::string_view eq, const std::vector<NdVec>& o, const Coo& p) { return einsum_at_pattern_values(k, detail::compiled(eq), o, p); }
inline Coo einsum_at_pattern_compact(PatKernel k, std::string_view eq, const std::vector<NdVec>& o, const Coo& p) { return einsum_at_pattern_compact(k, detail::compiled(eq), o, p); }
inline bool pattern_cost(std::string_view eq, const std::vector<IntShape>& s, const Coo& p, PatternCost& pc) { const Equation* E = compile_equation(eq); return E && pattern_cost(*E, s, p, pc); }
// The same result through the route registry: sddmm.pattern.dense or a full route (masked) - whichever the cost model / feedback ranks first (the legacy planner included). Falls back to einsum_at_pattern.
NdVec einsum_at_pattern_routed(const Equation& E, const std::vector<NdVec>& operands, const Coo& pattern);
// the same through the registry, delivering only the values at the stored cells (compact routes first; a dense route's result is gathered at the pattern)
std::vector<float> einsum_at_pattern_routed_values(const Equation& E, const std::vector<NdVec>& operands, const Coo& pattern);
inline NdVec einsum_at_pattern_routed(std::string_view eq, const std::vector<NdVec>& o, const Coo& p) { return einsum_at_pattern_routed(detail::compiled(eq), o, p); }
inline std::vector<float> einsum_at_pattern_routed_values(std::string_view eq, const std::vector<NdVec>& o, const Coo& p) { return einsum_at_pattern_routed_values(detail::compiled(eq), o, p); }
}  // namespace logds::AGREE::coo
