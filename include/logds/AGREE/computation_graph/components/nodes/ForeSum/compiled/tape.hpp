// tape.hpp - the einsum TAPE: a universal dense contraction compiled once per query structure into a flat list of kernel steps (no allocation, no decision at run time).
//
// Blueprint: a compile-time planner with three passes - (1) a label that is private to one operand (not in the output, in no other operand) is summed out first (row reduce), (2) the operands that
// are left with one identical label sequence are contracted by ONE fused Hadamard-reduce (out[s] = sum_k x[s,k] y[s,k] z[s,k]), (3) the rest is contracted pairwise in greedy order; every pair runs a
// vectorised strided iterator (loop reordering, innermost axis vectorised, no permute copies; repeated labels = diagonals by summing strides) or, for a large GEMM-shaped pair, a tile-and-pack escape hatch
// (cache-sized tiles packed contiguous, then the FMA micro-kernel). Intermediates live in one arena with static liveness.
//
// Identity is a number: labels are the ids of coo::Equation (lab / in_mask / out_mask), layouts keep the axis order of the tensor they describe (an intermediate is never silently reordered).
// The registry enters the tape only as a FALLBACK (no trained route applies, or it is forced by name); the experiments' queries are covered by the specialised routes.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"

namespace logds::AGREE::tape {
inline constexpr int kMaxRank = 16, kMaxSteps = 24, kMaxSlots = 32;
enum class Kind : std::uint8_t { RowReduce, Hadamard, Strided, TilePack };
struct Options {
    std::int64_t tile_min_bytes = 512 * 1024;   // tile-and-pack only when both operands together exceed this (they no longer fit the L2) ...
    double tile_min_intensity = 6.0;            // ... and flops per byte are above this
    bool hadamard = true, tilepack = true;
    bool force_tilepack = false, force_strided = false;   // tests: exercise one kernel
};
struct StridedPlan { std::uint8_t depth = 0; bool has_b = false; std::int64_t dim[kMaxRank]{}, sa[kMaxRank]{}, sb[kMaxRank]{}, sc[kMaxRank]{}; };   // loops outer -> inner
struct TilePlan {
    std::uint8_t bdepth = 0; std::int64_t bdim[kMaxRank]{}, bsa[kMaxRank]{}, bsb[kMaxRank]{}, bsc[kMaxRank]{};   // batch labels (odometer)
    std::int64_t M = 0, N = 0, K = 0, sAm = 0, sAk = 0, sBk = 0, sBn = 0, sCm = 0, sCn = 0;
};
struct Step {
    Kind kind = Kind::Strided; std::uint8_t nin = 0; std::int8_t in[4]{-1, -1, -1, -1}; std::int8_t out = -1;   // slots: < nin = an operand, -1 as `out` = the result
    std::int64_t out_numel = 0, outer = 0, inner = 0;   // RowReduce: outer x inner; Hadamard: S x N
    StridedPlan st; TilePlan tp;
};
struct Tape {
    std::uint8_t nin = 0, nsteps = 0; std::array<Step, kMaxSteps> steps{};
    std::array<std::size_t, kMaxSlots> slot_off{};   // arena offset (floats) of every intermediate slot
    std::size_t ws_floats = 0;
    std::uint8_t out_rank = 0; std::int64_t out_dim[kMaxRank]{}; std::int64_t out_numel = 1;
};
// false = the query is outside what the tape takes (dimension mismatch / empty extent, repeated labels in the output, too many steps): the caller falls back
bool compile(const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& dims, const Options& opt, Tape& t);
// `operands[i]`: dense row-major buffer of operand i; `out`: out_numel floats, row-major in output label order. Thread-safe (thread-local workspace).
bool run(const Tape& t, const float* const* operands, float* out);
}  // namespace logds::AGREE::tape
