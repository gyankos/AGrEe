// csf.hpp - the REPRESENTATION of Compressed Sparse Fibers (tree, non-owning view, layout tuning); the join and the dense scans are in ForeSum/kernels/csf_kernels.hpp.
// Compressed Sparse Fibers (Smith et al., "SPLATT / KNL", 2017) and a sort-merge multiway join for einsum, in main memory.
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
namespace detail { extern Tuning g_tuning; }   // the one process-wide instance (csf.cpp); the join kernels read it directly
inline const Tuning& tuning() { return detail::g_tuning; }
inline void set_tuning(const Tuning& t) { detail::g_tuning = t; }  // between runs only (not thread-safe against a running join)
View view_of(const Tensor& t);

// Builds the tree from a dense row-major tensor, skipping zeros. `level_axis[l]` = axis of the dense tensor stored at level l (a permutation).
Tensor from_dense(const float* data, const IntShape& shape, const std::vector<int>& level_axis, std::size_t nnz_hint = 0);

}  // namespace logds::AGREE::csf
