// join_sketch.hpp - statistics of the product A (M x K, CSR rp/col) times B (K x N, CSR rp) that the cost model needs and a planner can obtain in O(kRows * row length) time, without running the multiply:
// for up to kRows evenly spaced rows of A: the row length a_i and the row's flops f_i = sum over its entries of the length of the B row they select (a join of A's column indices with B's row lengths).
//   flops()          estimated total flops: nnz_A * mean over kEnt evenly spaced ENTRIES of A of the length of the B row the entry selects (unbiased, independent of A's row skew; exact when every entry is sampled)
//   flops_rows()     the row sample's own estimate M * mean(f_i): biased low on heavy-tailed A (the sample misses the heaviest rows); the row sample is for the DISTRIBUTION, rescaled to flops() and nnz_A
//   nnz_c_upper(N)   WORST-CASE output size: no two products of a row collide          M * mean(min(f_i, N))   (the cost the planner might be forced to pay; the exact nnz_C is a computation outcome)
// The sample keeps the per-row distribution (the multiply picks its accumulator PER ROW: bitmap when N/64 < 8 f_i, list otherwise), which the mean alone cannot represent on skewed matrices.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace logds::AGREE::hw {

struct JoinSketch {
    static constexpr std::size_t kRows = 256, kEnt = 1024;
    std::size_t rows = 0, np = 0, nnz_a = 0; double flops_ent = 0.0;
    std::array<float, kRows> a{}, f{};

    template <class PtrT, class IdxT> static JoinSketch of(const PtrT* a_ptr, std::size_t M, const IdxT* a_col, const PtrT* b_ptr) {
        JoinSketch s; s.rows = M; s.nnz_a = M ? static_cast<std::size_t>(a_ptr[M] - a_ptr[0]) : 0; if (M == 0) return s;
        if (s.nnz_a) {                                                              // entry sample: a join of A's column indices with B's row lengths
            const std::size_t ne = std::min(kEnt, s.nnz_a); double t = 0.0;
            for (std::size_t j = 0; j < ne; ++j) { const auto k = static_cast<std::size_t>(a_col[static_cast<std::size_t>(a_ptr[0]) + j * s.nnz_a / ne]); t += static_cast<double>(b_ptr[k + 1] - b_ptr[k]); }
            s.flops_ent = t / static_cast<double>(ne) * static_cast<double>(s.nnz_a);
        }
        const std::size_t step = std::max<std::size_t>(1, M / kRows);
        for (std::size_t i = 0; i < M && s.np < kRows; i += step) {
            double fl = 0.0; for (PtrT p = a_ptr[i]; p < a_ptr[i + 1]; ++p) { const auto k = static_cast<std::size_t>(a_col[p]); fl += static_cast<double>(b_ptr[k + 1] - b_ptr[k]); }
            s.a[s.np] = static_cast<float>(a_ptr[i + 1] - a_ptr[i]); s.f[s.np] = static_cast<float>(fl); ++s.np;
        }
        return s;
    }
    double flops() const { return flops_ent; }
    double flops_rows() const { double t = 0; for (std::size_t i = 0; i < np; ++i) t += f[i]; return np ? t / static_cast<double>(np) * static_cast<double>(rows) : 0.0; }
    double nnz_c_upper(double N) const { double t = 0; for (std::size_t i = 0; i < np; ++i) t += std::min<double>(f[i], N); return np ? t / static_cast<double>(np) * static_cast<double>(rows) : 0.0; }
};

}  // namespace logds::AGREE::hw
