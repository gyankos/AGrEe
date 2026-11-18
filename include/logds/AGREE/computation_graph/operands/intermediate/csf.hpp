// csf.hpp - Compressed Sparse Fibers (Smith et al., "SPLATT / KNL", 2017) and a sort-merge multiway join for einsum, in main memory.
//
// CSF layout. A tensor of order r is a tree of r levels. Level l stores the sorted coordinates `idx[l]` of its nodes; `ptr[l]`
// (CSR style) delimits the children of every node of level l inside level l+1; the nodes of the last level carry the values.
// The coordinates are therefore stored ONCE per shared prefix and every sibling list is sorted: a fibre is a sorted array.
//
// Relational view. An operand is a relation whose columns are its index labels, stored as a trie sorted lexicographically in the
// global label order. Evaluating   out[o...] = sum_c  prod_k  T_k[labels_k]   is a multiway natural join on the shared labels
// followed by a group-by on the output labels. The join is a nested loop over the labels in a fixed order (one level of the trie per
// label), and at every label the fibres of the operands that own it are INTERSECTED:
//   * the intersection is a sort-merge join with galloping (exponential + binary search) seeks, driven by the operand with the
//     smallest fibre (the one of smallest cardinality), i.e. the work is bounded by the smallest relation, not by the product;
//   * a product has a single-point merge lattice (every iterated operand must be present), so only the intersection case of the
//     TACO merge lattice is needed (unions appear for addition, which einsum does not contain);
//   * an operand that stays DENSE is not iterated: it is indexed (random access) by the coordinates the sparse operands produce;
//   * a label owned by no sparse operand is looped over its full range (dense co-iteration);
//   * operands that share no label form separate components: their joins are independent and are combined by a Cartesian product.
// Summation order. For every output element the contributing terms arrive in the lexicographic order of the contracted labels - the
// order of the reference loop nest of NdVec::einsum_reference - and a skipped term would have added +0, so on finite data the result is
// bit-identical to the dense reference.
#pragma once
#include <memory>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

namespace logds::AGREE::csf {

constexpr int kMaxOps = 8;
constexpr int kMaxDepth = 16;

struct Tensor {
    std::vector<std::int64_t> dims;                // extent of every LEVEL
    std::vector<std::vector<std::int32_t>> ptr;    // ptr[l] (l < order-1): children of node n of level l are [ptr[l][n], ptr[l][n+1]) in level l+1
    std::vector<std::vector<std::int32_t>> idx;    // idx[l][n]: coordinate of node n at level l
    std::vector<float> vals;                       // one value per node of the last level
    std::size_t order() const { return dims.size(); }
    std::size_t nnz() const { return vals.size(); }
    std::size_t bytes() const;
    void to_dense(float* out) const;               // `out` (row-major over the LEVEL order) is zero-filled first
};

// Non-owning view of a CSF tree: the join reads ONLY this, so any storage (std::vector, NumCpp NdArray, a GPU-style flat buffer) can feed it.
struct View {
    int order = 0;
    std::int32_t root = 0;                          // number of nodes of level 0
    std::size_t nnz = 0;
    const std::int32_t* ptr[kMaxDepth] = {};        // ptr[l] for l < order-1
    const std::int32_t* idx[kMaxDepth] = {};
    const float* vals = nullptr;
    const std::int32_t* perm = nullptr;             // optional: leaf q reads vals[perm[q]] (derived views); null = identity
    // Optional per-fibre bitmaps (hybrid layout, see Tuning): a fibre of level l is identified by its parent node (0 at the root level). A fibre that is
    // dense enough in its axis extent keeps one bit per coordinate plus a prefix popcount per word, so that membership AND the node position of a
    // coordinate (= fibre start + rank) are O(1). null bm_slot[l] = no bitmap at this level.
    const std::int32_t* bm_slot[kMaxDepth] = {};    // fibre id -> slot, or -1
    const std::uint64_t* bm_bits[kMaxDepth] = {};   // slot s: words [s*bm_words, (s+1)*bm_words)
    const std::uint32_t* bm_pre[kMaxDepth] = {};    // slot s: bm_words+1 prefix popcounts
    std::int32_t bm_words[kMaxDepth] = {};
};

// Hyper-parameters of the adaptive intersection and of the bitmap layout. Defaults are the values chosen by src/examples/bench_tune.cpp (one-at-a-time sweep,
// then combined candidates on a grid of axis extents x fibre fills x skews, confirmed on the benchmark workloads; see README); each can be overridden by the environment for tuning and A/B runs:
//   LOGDS_MERGE=gallop (adaptive off: galloping only)   LOGDS_BITMAP=off          LOGDS_T_RATIO  LOGDS_T_SIMD_MIN  LOGDS_T_BM_DIV  LOGDS_T_BM_MIN
struct Tuning {
    bool adaptive = true;   // choose the pair-intersection strategy per fibre pair (false = leapfrog galloping everywhere)
    bool bitmaps = true;    // build and use per-fibre bitmaps
    int ratio = 32;         // linear / SIMD merge while the longer fibre has at most `ratio` x the entries of the shorter one, else galloping
    int simd_min = 8;       // SIMD block merge when both fibres have at least this many entries
    int bm_div = 64;        // a fibre gets a bitmap iff len * bm_div >= extent (at the threshold the bitmap + rank is up to ~3x the array; budget-checked)
    int bm_min = 8;         // ... and len >= bm_min
    int flush = 16;         // balanced mode: float terms accumulated before a flush to the double row (error ~ (flush + n/flush) u instead of n u)
    bool group = true;      // block-hybrid row kernel: the last contracted fibre of a sparse x dense -> row join is consumed 4 non-zeros at a time with the output row kept in registers (same arithmetic order and rounding, fewer loads/stores of the row)
    bool fma = false;       // the block-hybrid row kernel uses fused multiply-add (LOGDS_FMA=1): faster and more accurate per term, but not bit-equal to the reference order
    int precision = 3;      // accumulation of the join: 0 fast (float rows, the reference's order), 1 balanced (float blocks of 64 terms flushed to double), 2 exact (double rows and scalars), 3 auto (default: balanced when the join sums >= 64 terms into an output cell, else fast; the caller sets the per-call choice with set_precision_override); LOGDS_PRECISION=fast|balanced|exact|auto
};
const Tuning& tuning();
void set_precision_override(int mode);   // -1 = none; 0/1/2 replace Tuning::precision for the joins that start after this call (process-wide, cleared by the caller)
int precision_threshold_terms();         // terms per output cell from which auto precision uses the balanced mode (LOGDS_PREC_TERMS, default 64)
void set_tuning(const Tuning& t);  // between runs only (not thread-safe against a running join)
View view_of(const Tensor& t);

// Builds the tree from a dense row-major tensor, skipping zeros. `level_axis[l]` = axis of the dense tensor stored at level l (a permutation).
Tensor from_dense(const float* data, const IntShape& shape, const std::vector<int>& level_axis, std::size_t nnz_hint = 0);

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
