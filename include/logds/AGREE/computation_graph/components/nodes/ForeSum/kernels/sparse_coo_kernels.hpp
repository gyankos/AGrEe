// sparse_coo_kernels.hpp - the OPERATIONS on COO tensors: the einsum on COO / dense operands (one worst-case-optimal multiway join or pairwise steps), its plan, the pull-driven stream,
// the row-compressed block result and the backward pass. The representation (Coo, NcCoo, lazy CSF views) is operands/intermediate/sparse_coo.hpp.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_kernels.hpp"

namespace logds::AGREE {
class NdVec;
}

namespace logds::AGREE::coo {

// ---- einsum on COO operands ------------------------------------------------------------------------------------------------------------------
// One operand: sparse (COO) or dense (row-major, `dims`).
struct Arg {
    const Coo* sparse = nullptr;
    const NcCoo* nc_sparse = nullptr;
    const float* dense = nullptr;
    Dims dense_dims;
    const float* twin = nullptr;   // sparse operands only: the same tensor as a dense row-major buffer (dims = sparse->dims), when the caller already holds it (the tape does). Only routes that want dense operands read it (ndvec.einsum); it never changes the meaning of `sparse`.
    bool derived = false;  // sparse: read through derived_view() (never reorders the tensor, values read live) - used by the backward pass
    bool ones = false;     // sparse: use only the PATTERN, every value is 1 (the indicator of Omega in the sparse backward)
};
struct EinsumStats {
    double convert_ms = 0;  // COO -> CSF views (re-pack, sort, boundary pass)
    double join_ms = 0;
    double finish_ms = 0;   // output sort (only when the output labels are not in loop order) / densify
    std::size_t visits = 0;
    std::size_t reorders = 0;   // in-place sorts triggered by this call (loop order vs stored order)
    std::size_t out_nnz = 0;
    bool out_sorted_for_free = true;
    std::size_t bitmap_fibres = 0, bitmap_bytes = 0;  // fibres that carry a bitmap / extra bytes of all bitmaps of the sparse operands
};
// Plan-only prediction for the single multiway join of an einsum (no views built, nothing executed): the loop order and the predicted visits (sum over depths of
// the tuple count), leaves and distinct output cells. `single` is false when the executor would run pairwise steps instead (then the numbers are zero).
// A loop order as label ids (uint8_t, the Equation's first-appearance numbering) + count; pos[] is the inverse (-1 = absent). No text: dump it with the Equation's chr table.
struct LabelOrder {
    std::array<std::uint8_t, kEqMaxLabels> a{};
    std::array<std::int8_t, kEqMaxLabels> pos;
    int n = 0;
    LabelOrder() { pos.fill(-1); }
    void push(std::uint8_t l) { pos[l] = static_cast<std::int8_t>(n); a[static_cast<std::size_t>(n++)] = l; }
    int find(std::uint8_t l) const { return pos[l]; }
    bool operator==(const LabelOrder& o) const { return n == o.n && std::equal(a.begin(), a.begin() + n, o.a.begin()); }
};
struct JoinPlan { bool single = false, pairwise = false; double scan = 0, visits = 0, leaves = 0, out_cells = 0, inner = 0, interm_cells = 0, leaf = 0, out_elems = 0; int steps = 0, inner_nd = 0; LabelOrder order; };   // inner: elements of dense inner rows (SIMD row kernel); interm_cells: cells of the pairwise intermediates
JoinPlan plan_einsum(const Equation& E, const std::vector<Arg>& args);
inline JoinPlan plan_einsum(std::string_view equation, const std::vector<Arg>& args) { const Equation* Ec = compile_equation(equation); if (!Ec || !Ec->valid) throw std::invalid_argument("coo::plan_einsum: unsupported equation"); return plan_einsum(*Ec, args); }   // edge adapter: compiles once
// Sparse-output einsum (explicit "->" or implicit output). All operands go through ONE worst-case-optimal multiway join; the result is a sorted
// unique COO whose pattern is the non-empty join cells. Repeated labels inside a sparse operand are not supported (throws).
// Row-compressed ("block") result: one key per non-empty ROW (the flat index of its first cell) and the dense row of `block` cells next to it. For a join whose
// trailing output labels belong to dense operands only (TTM, mode products, x dense factor) every reached prefix owns a full dense row, so the result costs
// ~4 bytes per cell instead of 12 and converts to a dense tensor by row copies. block == 1 is the plain cell list (no inner row block in the plan).
struct BlockCoo {
    Dims dims;
    std::size_t block = 1;
    std::vector<std::uint64_t> key;   // ascending, unique, multiples of `block`
    std::vector<float> val;           // key.size() * block
    std::size_t rows() const { return key.size(); }
    std::size_t cells() const { return val.size(); }
    std::size_t bytes() const { return key.size() * sizeof(std::uint64_t) + val.size() * sizeof(float); }
    void to_dense(float* out, std::size_t numel) const;   // `out` is zero-filled by the callee
    Coo to_coo() const;                                   // explicit zeros dropped
    static BlockCoo from_coo(const Coo& c);                // block = 1
};
BlockCoo einsum_blocks(const Equation& E, const std::vector<Arg>& args);
inline BlockCoo einsum_blocks(std::string_view equation, const std::vector<Arg>& args) { const Equation* Ec = compile_equation(equation); if (!Ec || !Ec->valid) throw std::invalid_argument("coo::einsum_blocks: unsupported equation"); return einsum_blocks(*Ec, args); }   // edge adapter: compiles once
Coo einsum(const Equation& E, const std::vector<Arg>& args, EinsumStats* stats = nullptr, SortAlgo algo = SortAlgo::InPlace);  // algo: re-store + output ordering (keys are unique there)
inline Coo einsum(std::string_view equation, const std::vector<Arg>& args, EinsumStats* stats = nullptr, SortAlgo algo = SortAlgo::InPlace) { const Equation* Ec = compile_equation(equation); if (!Ec || !Ec->valid) throw std::invalid_argument("coo::einsum: unsupported equation"); return einsum(*Ec, args, stats, algo); }   // edge adapter: compiles once
// Pull-driven result: the same query as einsum(), delivered in bounded batches. Pairwise plans materialise every step but the last (the choke points: their sparse
// intermediates are the build sides of the last join) and stream the last one. Cells come out unique and, when sorted() is true, in ascending key order; the free loop
// order is not used (it emits duplicate keys). Peak memory = operands + intermediates + one batch.
class EinsumStream {
public:
    ~EinsumStream();
    bool pull(csf::SparseOut& out, std::size_t cap);   // false once exhausted
    const Dims& dims() const;
    bool sorted() const;
    bool unique() const;   // false when partial sums were allowed and the free loop order was chosen: keys repeat, the consumer adds them up
    std::size_t peak_cells() const;
    std::size_t visits() const;
    std::size_t passes() const;   // slab passes (aggregating mode)
    struct Impl;
private:
    EinsumStream();
    std::unique_ptr<Impl> p_;
    friend std::unique_ptr<EinsumStream> einsum_stream(const Equation&, const std::vector<Arg>&, double, bool, std::size_t, bool);
};
std::unique_ptr<EinsumStream> einsum_stream(const Equation& E, const std::vector<Arg>& args, double expected_cells = 0, bool allow_partial_sums = false, std::size_t slab_leaves = std::size_t(1) << 20, bool runs = false);   // runs: force the lazy-sorted-runs + heap-merge plan when the equation has exactly one contracted label   // expected_cells: planner's estimate, used to split pieces before they overflow a batch
inline std::unique_ptr<EinsumStream> einsum_stream(std::string_view equation, const std::vector<Arg>& args, double expected_cells = 0, bool allow_partial_sums = false, std::size_t slab_leaves = std::size_t(1) << 20, bool runs = false) { const Equation* Ec = compile_equation(equation); if (!Ec || !Ec->valid) throw std::invalid_argument("coo::einsum_stream: unsupported equation"); return einsum_stream(*Ec, args, expected_cells, allow_partial_sums, slab_leaves); }   // edge adapter: compiles once
// Single-join plans only: accumulate the result straight into `out` (zero-filled, row-major over the output labels). Returns false (and writes nothing) when the plan needs
// pairwise steps with sparse intermediates; the caller then uses einsum() and scatters.
bool einsum_into(const Equation& E, const std::vector<Arg>& args, float* out, EinsumStats* stats = nullptr);
inline bool einsum_into(std::string_view equation, const std::vector<Arg>& args, float* out, EinsumStats* stats = nullptr) { const Equation* Ec = compile_equation(equation); if (!Ec || !Ec->valid) throw std::invalid_argument("coo::einsum_into: unsupported equation"); return einsum_into(*Ec, args, out, stats); }   // edge adapter: compiles once
// Same, returning the dense result (uses the sparse join, then scatters the COO into a zero-filled tensor).
NdVec einsum_dense_out(const Equation& E, const std::vector<Arg>& args, EinsumStats* stats = nullptr);
NdVec einsum_dense_out(std::string_view equation, const std::vector<Arg>& args, EinsumStats* stats = nullptr);   // edge adapter: compiles once (defined in the .cpp: NdVec is incomplete here)


// ---- backward --------------------------------------------------------------------------------------------------------------------------
// Gradients of L = <dY, einsum(operands)> (dY = upstream gradient, dense or COO; cells outside a COO dY count as 0).
//   * sparse operand k with pattern Omega_k (its stored positions, explicit zeros included): grad[k][i] = dL/dx_k at the i-th stored position
//     = the DENSE gradient restricted to Omega_k (orthogonal projection onto the parameters; exact, because the stored values are the parameters
//     and every other cell is a constant 0). It is computed as one sparse einsum  dY, (other operands), indicator(Omega_k) -> labels_k  (the SDDMM
//     generalisation): cells of Omega_k whose join is empty receive exactly 0. The vector is aligned with the stored (key) order of the operand.
//   * dense operand j: grad[j] is the full dense gradient, identical to dense autograd with the sparse operands densified.
//   * intermediates of a pairwise plan never enter: the leaf formulas are those of the whole einsum, so the plan (and its sparse intermediates)
//     cannot change a gradient - it only changes how fast the forward runs.
// Pattern growth (a gradient outside Omega_k, as in RigL) is a different, dense-gradient mode and is NOT provided here.
struct GradResult {
    std::vector<std::vector<float>> grad;  // per operand; empty when not requested
};
GradResult einsum_backward(const Equation& E, const std::vector<Arg>& args, const Arg& dY, const std::vector<bool>& need, EinsumStats* stats = nullptr);
inline GradResult einsum_backward(std::string_view equation, const std::vector<Arg>& args, const Arg& dY, const std::vector<bool>& need, EinsumStats* stats = nullptr) { const Equation* Ec = compile_equation(equation); if (!Ec || !Ec->valid) throw std::invalid_argument("coo::einsum_backward: unsupported equation"); return einsum_backward(*Ec, args, dY, need, stats); }   // edge adapter: compiles once

}  // namespace logds::AGREE::coo
