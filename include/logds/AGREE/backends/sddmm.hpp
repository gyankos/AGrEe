// sddmm.hpp - einsum restricted to the stored cells of a sparse PATTERN (sampled dense-dense product, SDDMM, generalised to any equation).
// out[c] = sum over the labels absent from the output of prod_k operand_k[...]   only for the cells c stored in `pattern`; every other cell of the (dense) result is 0.
// Used for the gradient of a sparse parameter with a fixed mask: dX[i,k] = sum_n g[i,n] D[k,n] costs nnz*N instead of rows*cols*N.
// Cost = nnz * (product of the contracted extents); the equation is the gradient plan of EinsteinSumOp (upstream first, then the other operands).
#pragma once
#include <string_view>
#include <vector>
#include "nd_vec.hpp"
#include "sparse_coo.hpp"
namespace logds::AGREE::coo {
// `pattern.dims` must equal the extents of the output labels, in output order. Repeated labels inside one operand are not supported (throws).
NdVec einsum_at_pattern(std::string_view equation, const std::vector<NdVec>& operands, const Coo& pattern);
// What the kernel will do, from the header only (route features): nnz of the pattern, the product of the contracted extents of the binary stage, and for >= 3 operands the dense
// intermediate T (cells, and the dense work of forming it).
struct PatternCost { double nnz = 0, cells = 0, contracted = 1, t_cells = 0, t_flops = 0; };
bool pattern_cost(std::string_view equation, const std::vector<IntShape>& operand_shapes, const Coo& pattern, PatternCost& pc);
// The same result through the route registry: sddmm.pattern.dense or a full route (masked) - whichever the cost model / feedback ranks first (the legacy planner included). Falls back to einsum_at_pattern.
NdVec einsum_at_pattern_routed(std::string_view equation, const std::vector<NdVec>& operands, const Coo& pattern);
}  // namespace logds::AGREE::coo
