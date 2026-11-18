// sparse_coo.hpp - sorted packed-key COO tensors (std storage and NumCpp-only storage), their CSF views and the COO einsum.
//
// Representation. A sparse tensor of rank r is a SORTED, UNIQUE list of (key, value) pairs, key = the row-major linear index of the coordinate
// (one 64-bit word instead of r coordinates; numel must fit in 63 bits, there is no per-axis bit budget). Sorted unique keys ARE a CSF tree:
// the node boundaries of level l are exactly the positions where key / suffix_stride(l) changes, so the tree is a lazy view built by ONE linear
// pass over the keys (std) or by a handful of vectorised NumCpp primitives (NumCpp variant) - no second sort. When the join needs the axes in
// another order than they are stored, the keys are re-packed in that order and sorted once (radix or argsort); that is the only sort.
//
// Semantics. The stored positions are the PATTERN of the tensor, explicit zeros included: a pattern cell with value 0 stays a pattern cell
// (it is a parameter of a sparse layer that happens to be 0). Duplicate input coordinates are summed in input order (radix and std::stable_sort
// are stable; nc::argsort is stable too). The einsum below returns the structural result: a cell is in the output pattern iff the join of the
// operand patterns is non-empty for it; its value is the sum of the products, i.e. exactly the dense result at that cell, and every cell outside
// the output pattern is exactly 0 in the dense result (on finite data).
#pragma once
#include "logds/AGREE/computation_graph/operands/intermediate/float_buf.hpp"
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"

namespace logds::AGREE {
class NdVec;
}

#include <memory>
#include <span>

namespace logds::AGREE::coo {

using Dims = std::vector<std::int64_t>;

std::uint64_t numel_of(const Dims& dims);  // throws when it does not fit in 63 bits


// ---- std storage: ONE allocation ---------------------------------------------------------------------------------------------------
// Layout of the single block (carved by offsets, 64-byte aligned):   [ keys: n x u64 | vals: n x f32 | slack ]
// The slack holds the CSF index (idx / ptr arrays of every level, bounded by min(n, product of the largest extents)). The stable LSD radix sort of
// the ingest uses a TRANSIENT scratch (freed right after); the default re-store (reorder) is the in-place sort, which needs none. The CSF index is a function of the PATTERN and the LOOP ORDER only; the keys and values
// are stored in the order of the loop order the query plan chose (`order`), reordered ONCE, in place, by reorder(). Values move together with their
// keys, so the join reads them sequentially. A tensor whose pattern is fixed and whose values change (a parameter) keeps its index: nothing is
// rebuilt when the values are updated through val.
enum class SortAlgo {
    Radix,    // stable LSD radix, 11-bit digits, transient scratch of 12 bytes per entry (duplicates are summed in input order)
    InPlace,  // American-flag MSD radix on (key, value) pairs: no scratch; NOT stable (duplicates are summed in an unspecified order)
    Argsort,  // std::stable_sort of an index array (comparison baseline; allocates a temporary)
};
struct Coo {
    Dims dims;                          // extents of the ORIGINAL axes
    std::span<std::uint64_t> key;       // sorted ascending, unique; packed row-major over the LEVEL extents (dims[order[l]])
    std::span<float> val;               // values, in key order (writable: parameter updates keep the index valid)

    Coo() = default;
    Coo(const Coo& o) { copy_from(o); }
    Coo& operator=(const Coo& o) { if (this != &o) copy_from(o); return *this; }
    Coo(Coo&&) noexcept = default;
    Coo& operator=(Coo&&) noexcept = default;

    std::size_t nnz() const { return key.size(); }
    std::uint64_t numel() const { return numel_of(dims); }
    std::uint64_t dense_bytes() const;                            // bytes of the dense float32 tensor (saturating; compare with memory::budget_bytes())
    std::size_t bytes() const { return bytes_; }                  // the whole block
    std::size_t slack_bytes() const { return slack_bytes_; }
    std::size_t reorders() const { return reorders_; }            // in-place sorts performed after construction (0 = the plan's order was stored order)
    std::vector<int> order() const;                               // level l holds original axis order()[l]

    // Construction. All variants copy into the block and sort there; `coords` is nnz x rank, row-major. Out-of-range coordinates throw. Duplicates are
    // summed, explicit zeros are kept in the pattern. `reserve_scratch` = reserve the LSD scratch in the slack (needed by Radix).
    static Coo from_triplets(Dims dims, const std::int64_t* coords, const float* vals, std::size_t n, SortAlgo algo = SortAlgo::Radix);
    static Coo from_keys(Dims dims, const std::vector<std::uint64_t>& keys, const std::vector<float>& vals, SortAlgo algo = SortAlgo::Radix);
    static Coo from_keys(Dims dims, const std::uint64_t* keys, const float* vals, std::size_t n, SortAlgo algo = SortAlgo::Radix);
    static Coo from_sorted_unique(Dims dims, const std::vector<std::uint64_t>& keys, const std::vector<float>& vals);  // keys already sorted + unique: copy only
    static Coo uninitialised(Dims dims, std::size_t nnz);        // a result block of nnz entries (keys and values NOT initialised: the caller writes sorted, unique keys)
    static Coo from_dense(const float* data, const Dims& dims);   // non-zeros only (Highway count + compaction, dense_simd.hpp)
    static Coo from_dense_counted(const float* data, const Dims& dims, std::size_t nnz);   // the caller already counted the non-zeros (dense_simd::count_nonzero_capped): one pass fewer
    void to_dense(float* out) const;                              // original axis layout; `out` is zero-filled first
    void scatter_into_zeroed(float* out) const;                   // original axis layout; `out` is ALREADY zero (a lazily zeroed buffer): only the stored entries are written
    // Persistent dense MIRROR (original axis layout, float32): built once (zero-fill + scatter) and then shared with the dense engine as a copy-on-write FloatBuf, so a
    // dense route over this operand pays NO conversion (no zero-fill, no scatter, no copy). It costs numel*4 bytes of extra memory (checked against the budget:
    // OutOfBudget) and is NOT kept in step with val[] automatically: call refresh_dense_mirror() after editing values in place (a parameter update), drop_dense_mirror()
    // to give the memory back. Reordering keeps it (the layout is the original one); invalidate_csf() (keys edited) drops it; a copy of the Coo starts without.
    FloatBuf dense_mirror() const;
    bool has_dense_mirror() const { return mirror_ != nullptr; }
    void refresh_dense_mirror() const;
    void drop_dense_mirror() const { mirror_.reset(); }
    std::vector<std::int64_t> coords_of(std::size_t i) const;     // original-axis coordinates of the i-th stored entry
    std::uint64_t original_key(std::size_t i) const;              // row-major index over the original axes of the i-th stored entry

    // Re-store the entries in the order of the given levels (level_axis[l] = original axis at level l) : ONE in-place sort, values move with keys.
    // No-op when `order` already equals it. Counts in reorders(). The result is the same tensor.
    void reorder(const std::vector<int>& level_axis, SortAlgo algo = SortAlgo::InPlace) const;

    // CSF view of the CURRENT order, built into the slack and cached (no allocation, values = val, no copy). Pointers are recomputed per call, so
    // copies and moves stay valid. Not thread-safe (mutates the cache). invalidate_csf() after editing keys by hand (never needed for values).
    csf::View csf_view() const;
    bool index_cached() const { return csf_ready_; }   // the CSF index of the current order is built (a join on it pays no conversion)
    void invalidate_csf() const { csf_ready_ = false; bm_.reset(); phash_ = 0; mirror_.reset(); pc_ok_ = false; ad_ok_ = false; }
    // INGEST STATISTICS for the planner (statistics.md in DISCREPANCIES.md). prefix_counts()[l] = number of distinct prefixes of the first l+1 LEVELS of the stored order
    // (= the node count of CSF level l; the last entry is nnz). One linear pass over the sorted keys that tests each key against the cached next-boundary of every level
    // (a division only where a node boundary is crossed), cached until the keys or the stored order change. axis_distinct()[a] = estimated number of distinct values on
    // ORIGINAL axis a: exact up to 4096 entries, else a GEE estimate from a strided sample of 4096; computed on first use (the planner asks only for large problems).
    const std::vector<std::uint64_t>& prefix_counts() const;
    const std::vector<double>& axis_distinct() const;
    // 64-bit hash of the PATTERN (dims, stored order, keys; not the values), computed in one pass and cached until the keys change. Keys of the dispatcher's plan cache.
    std::uint64_t pattern_hash() const;
    // Per-fibre bitmaps (hybrid layout, csf::Tuning): built lazily from the cached CSF index for the fibres that are dense in their axis extent, cached with it
    // and dropped with it (reorder / invalidate_csf; a copy starts without). Returns the bytes held (0 = no fibre qualifies, or it would not fit the memory
    // budget). Extra memory on top of the block: counted by bitmap_bytes().
    std::size_t build_bitmaps() const;
    std::size_t bitmap_bytes() const;
    std::size_t bitmap_fibres() const;
    // Allocating CSF tree of an arbitrary axis order (a re-ordered copy; for tests and one-off use).
    csf::Tensor csf(const std::vector<int>& level_axis, SortAlgo algo = SortAlgo::Radix) const;

    // Read-only access in ANOTHER order without touching this tensor (the backward pass): keys re-packed and sorted once into a small derived
    // index (permutation + CSF index, ~(4 + 4) bytes per entry, cached per axis order, at most 4 orders); values are read LIVE through the permutation.
    csf::View derived_view(const std::vector<int>& level_axis, SortAlgo algo = SortAlgo::Radix) const;
    std::size_t derived_bytes() const;

private:
    struct Derived {
        std::vector<int> level_axis;
        std::vector<std::int32_t> perm, ints;
        std::int32_t root = 0;
    };
    std::shared_ptr<std::byte> mem_;
    std::size_t bytes_ = 0, slack_bytes_ = 0, cap_ = 0;
    bool has_scratch_ = false;
    mutable std::vector<int> order_;
    mutable std::size_t reorders_ = 0;
    mutable bool csf_ready_ = false;
    mutable std::uint64_t phash_ = 0;
    mutable std::int32_t csf_root_ = 0;
    mutable std::vector<std::shared_ptr<Derived>> derived_;
    struct Bitmaps;
    mutable std::shared_ptr<Bitmaps> bm_;
    mutable std::shared_ptr<FloatBuf> mirror_;
    mutable std::vector<std::uint64_t> pc_;
    mutable std::vector<double> ad_;
    mutable bool pc_ok_ = false, ad_ok_ = false;
    std::byte* slack() const { return mem_.get() + slack_off_; }
    std::size_t slack_off_ = 0;
    void copy_from(const Coo& o);
    void allocate(std::size_t n, bool scratch);     // one block for n entries (spans set to n)
    void finish_ingest(SortAlgo algo);               // validate range, sort and merge duplicates in the block
    static Coo blank(Dims dims, std::size_t n, bool scratch);
    static std::size_t csf_ints_bound(const Dims& dims, std::size_t n);
    friend struct CooAccess;
};

// ---- NumCpp-only storage ---------------------------------------------------------------------------------------------------------------
// Every array is a nc::NdArray (1 x n) and every step is a NumCpp primitive (argsort, take / fancy index, diff, flatnonzero, searchsorted,
// cumsum, arithmetic) - no std::vector, no std algorithm touches the data. The only scalar loop is the segment sum of duplicate values, for which
// NumCpp has no primitive (reduceat).
struct NcCoo;
struct NcCsf;
struct NcCooImpl;
struct NcCsfImpl;

struct NcCsf {
    std::shared_ptr<NcCsfImpl> impl;
    Dims dims;
    csf::View view() const;
    std::size_t nnz() const;
};

struct NcCoo {
    Dims dims;
    std::shared_ptr<NcCooImpl> impl;  // nc::NdArray<uint64_t> keys, nc::NdArray<float> vals
    std::size_t nnz() const;
    static NcCoo from_keys(Dims dims, const std::uint64_t* keys, const float* vals, std::size_t n);  // copies into NdArrays, then sorts/merges with NumCpp only
    static NcCoo from_coo(const Coo& c);
    Coo to_coo() const;  // (copy out; for tests and for feeding the shared output path)
    NcCsf csf(const std::vector<int>& level_axis) const;
};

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
struct JoinPlan { bool single = false, pairwise = false; double scan = 0, visits = 0, leaves = 0, out_cells = 0, inner = 0, interm_cells = 0, leaf = 0, out_elems = 0; int steps = 0, inner_nd = 0; std::string order; };   // inner: elements of dense inner rows (SIMD row kernel); interm_cells: cells of the pairwise intermediates
JoinPlan plan_einsum(std::string_view equation, const std::vector<Arg>& args);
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
BlockCoo einsum_blocks(std::string_view equation, const std::vector<Arg>& args);
Coo einsum(std::string_view equation, const std::vector<Arg>& args, EinsumStats* stats = nullptr, SortAlgo algo = SortAlgo::InPlace);  // algo: re-store + output ordering (keys are unique there)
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
    friend std::unique_ptr<EinsumStream> einsum_stream(std::string_view, const std::vector<Arg>&, double, bool, std::size_t, bool);
};
std::unique_ptr<EinsumStream> einsum_stream(std::string_view equation, const std::vector<Arg>& args, double expected_cells = 0, bool allow_partial_sums = false, std::size_t slab_leaves = std::size_t(1) << 20, bool runs = false);   // runs: force the lazy-sorted-runs + heap-merge plan when the equation has exactly one contracted label   // expected_cells: planner's estimate, used to split pieces before they overflow a batch
// Single-join plans only: accumulate the result straight into `out` (zero-filled, row-major over the output labels). Returns false (and writes nothing) when the plan needs
// pairwise steps with sparse intermediates; the caller then uses einsum() and scatters.
bool einsum_into(std::string_view equation, const std::vector<Arg>& args, float* out, EinsumStats* stats = nullptr);
// Same, returning the dense result (uses the sparse join, then scatters the COO into a zero-filled tensor).
NdVec einsum_dense_out(std::string_view equation, const std::vector<Arg>& args, EinsumStats* stats = nullptr);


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
GradResult einsum_backward(std::string_view equation, const std::vector<Arg>& args, const Arg& dY, const std::vector<bool>& need, EinsumStats* stats = nullptr);

}  // namespace logds::AGREE::coo
