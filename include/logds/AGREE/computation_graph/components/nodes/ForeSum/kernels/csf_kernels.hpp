// csf_kernels.hpp - the OPERATIONS on CSF trees: the dense scans that feed them, and the sort-merge multiway join (joins, sparse-output joins, the pull-driven JoinStream).
// The representation (Tensor, View, Tuning) is operands/intermediate/csf.hpp; the model of the join is described there.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

namespace logds::AGREE::csf {

void set_precision_override(int mode);   // -1 = none; 0/1/2 replace Tuning::precision for the joins that start after this call (process-wide, cleared by the caller)
int precision_threshold_terms();         // terms per output cell from which auto precision uses the balanced mode (LOGDS_PREC_TERMS, default 64)

std::size_t count_nonzero(const float* p, std::size_t n);
bool all_finite(const float* p, std::size_t n);
// One pass over the data: number of non-zeros AND whether every element is finite (the two pre-scans of the dispatcher, fused).
void scan(const float* p, std::size_t n, std::size_t& nnz, bool& finite);

// Marginal occupancy sketch of a dense row-major tensor, from a stratified sample of rows (<= `budget` elements; exact when the tensor is smaller): occ[a] = fraction of the slices along axis a that contain at least one non-zero
// (a one-pass, O(rank)-bits-per-axis histogram of the non-zero pattern; 1.0 for uniform-random data of moderate density, << 1 when the
// non-zeros are clustered in rows / columns / blocks). Used by the cost model, never by the numerics.
std::vector<double> occupancy(const float* p, const IntShape& shape, std::size_t budget = 1u << 16);

// One operand of the join. Exactly one of `sparse` / `dense` is set.
struct Operand {
    const View* sparse = nullptr;
    const float* dense = nullptr;
    std::vector<int> level_of_depth;           // sparse: level that owns the label at this depth, or -1 (levels are visited in increasing depth)
    std::vector<std::int64_t> stride_of_depth; // dense: element stride of the label at this depth (0 = the operand does not have the label)
};

// Evaluates out[o...] = sum prod over the join. `size` and `out_stride` are indexed by DEPTH (the position of the label in the loop nest);
// out_stride[d] != 0 marks an output label (its row-major stride in `out`), 0 a contracted one. Depths [0, n_outer) are OUTER output labels
// (distinct values write disjoint slices of `out`), then come the contracted labels, and any output labels AFTER them are INNER: they must
// be owned by no sparse operand and are run as dense multiply-accumulate loops (the SPLATT / TACO inner loop: out_row += x * dense_row).
// Whatever the placement of the output labels, every output element receives its terms in the lexicographic order of the contracted labels.
// `out` must be zero-filled (only elements with a non-empty join are written). Returns the number of join nodes visited.
// n_outer < 0 = FREE loop order: any order of the labels (contracted labels may come before output labels); every leaf term is added to out[key] (serial) or, in join_sparse, emitted
// as an unsorted (key, value) pair with duplicates (the caller sorts and sums them). All labels must be owned by a sparse operand or iterate densely.
std::size_t join(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, float* out);

// Sparse-output join: every output label must be OUTER (no inner labels). Appends one (key, value) pair per output cell whose join is non-empty
// (the structural pattern; a value that happens to sum to 0 stays in the pattern), key = row-major linear index with `out_stride`. When the output
// labels are in loop order the pairs come out sorted and unique with no sort, no dedup and no atomics (`sorted` reports it).
struct SparseOut {
    std::vector<std::uint64_t> keys;
    std::vector<float> vals;
    bool sorted = true;
    // block mode (set by the caller before the join; requires the trailing output labels to be the dense-owned inner ones, in output order => the row is contiguous in the output):
    // keys[i] = flat index of the row's first cell, vals[i*block .. (i+1)*block) = the dense row. 0 = one (key, value) per cell.
    std::size_t block = 0;
};
std::size_t join_sparse(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, SparseOut& out);
// Same, but a prefix that owns a dense row block (trailing dense-owned output labels) is delivered as ONE key + the dense row (out.block = row length after the call; 0 when the plan has no contiguous inner block: cells as in join_sparse).
std::size_t join_blocks(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, SparseOut& out);

// Pull-driven sparse-output join (class loop order: one (key, value) per output cell, no duplicates; n_outer < 0 = free loop order: one pair per term, keys repeat). pull() fills `out` with the cells of the next snapshots until at
// least `cap` cells are in it (a batch can exceed cap by the output of one snapshot; the cursor splits deeper when one snapshot alone overflows). Returns false once the join is
// exhausted and `out` is empty. The operands' views must outlive the stream. Peak memory = the operands + one batch.
// Aggregating stream: the join runs in a FREE loop order (n_outer < 0) restricted, pass by pass, to slabs of the leading output label (the label at `lead_depth`, -1 = scalar output);
// each slab's leaves are sorted and the duplicates summed in double, so the consumer sees sorted unique cells. Memory = one slab buffer (`slab_leaves` leaves) instead of the whole result.
struct StreamAgg {
    int lead_depth = -1;
    std::size_t slab_leaves = 1u << 20;
    bool merge_runs = false;   // precondition: the first loop label is the only contracted one, the output labels follow in output order: every value of it is a sorted unique run; runs are merged lazily by a min-heap
};
class JoinStream {
public:
    JoinStream(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, double expected_cells = 0, const StreamAgg* agg = nullptr);
    ~JoinStream();
    JoinStream(const JoinStream&) = delete;
    JoinStream& operator=(const JoinStream&) = delete;
    bool pull(SparseOut& out, std::size_t cap);
    bool sorted() const { return sorted_unique_; }   // keys come out in ascending order (otherwise unordered)
    bool unique() const { return !free_; }           // false for the free loop order: a key can repeat, within and across batches; the consumer adds the partial sums up
    std::size_t visits() const;
    std::size_t peak_cells() const;
    std::size_t passes() const;   // slab passes run so far (aggregating mode; repeats after an overflow count)
private:
    bool pull_agg(SparseOut& out, std::size_t cap);
    bool pull_merge(SparseOut& out, std::size_t cap);
public:
    struct Impl;   // (public only so the implementation's free helpers can name it)
private:
    std::unique_ptr<Impl> p_;
    bool sorted_unique_ = true, free_ = false;
};

}  // namespace logds::AGREE::csf
