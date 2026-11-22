// index_sketch.hpp - locality sketch of an index array (row ids / element offsets that a kernel gathers through), measured once when the array is built or loaded.
//   range  : exact min / max (one streaming pass; the footprint of the array it indexes is (max * row stride + run), see python probegen/spans.py)
//   deltas : up to kPairs differences idx[i+1] - idx[i] at evenly spaced positions (fixed storage, no allocation; worst-case standard error of a fraction = 0.5 / sqrt(kPairs) = 0.016)
// The share of RANDOM run starts depends on how far an index moves in BYTES, so it is evaluated against the consumer's row stride, run length and the machine's measured sequential-start weights
// (machine.conf `seq_w_<span>_<gap>`, calibrate_window.py): a start that begins `gap` bytes AFTER the end of the previous run pays w(gap) of a random start (0 = streamed continuation, 1 = full random);
// a backward jump, or a gap past the largest measured one, weighs 1. A step function (`window`) is kept as the binary special case.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <cstdint>

namespace logds::AGREE::hw {

// machine-measured weight curve w(gap): points (gap bytes ascending, weight in [0,1]), log2-linear between points, linear from the first point (gap 0) to the second
struct SeqWeights {
    static constexpr std::size_t kMax = 16;
    std::array<double, kMax> gap{}, w{}; std::size_t n = 0;
    double operator()(double g) const {
        if (n == 0 || g < 0.0 || g > gap[n - 1]) return 1.0;
        for (std::size_t i = 1; i < n; ++i) {
            if (g > gap[i]) continue;
            const double f = gap[i - 1] <= 0.0 ? (g - gap[i - 1]) / (gap[i] - gap[i - 1]) : (std::log2(g > 0 ? g : 1.0) - std::log2(gap[i - 1])) / (std::log2(gap[i]) - std::log2(gap[i - 1]));
            return w[i - 1] + std::clamp(f, 0.0, 1.0) * (w[i] - w[i - 1]);
        }
        return w[n - 1];
    }
};

// the weight curves for several SPANS (size of the indexed array): what a random start costs relative to a continuation depends on the memory level the array lives in. Between two measured spans the weight is
// log2-linear in the span; below the first / above the last measured span the nearest curve is used.
struct SeqWeightsBySpan {
    static constexpr std::size_t kMax = 12;
    std::array<double, kMax> span{}; std::array<SeqWeights, kMax> curve{}; std::size_t n = 0;
    double operator()(double gap, double span_bytes) const {
        if (n == 0) return 1.0;
        if (span_bytes <= span[0]) return curve[0](gap);
        for (std::size_t i = 1; i < n; ++i) {
            if (span_bytes > span[i]) continue;
            const double f = (std::log2(span_bytes) - std::log2(span[i - 1])) / (std::log2(span[i]) - std::log2(span[i - 1]));
            return curve[i - 1](gap) + f * (curve[i](gap) - curve[i - 1](gap));
        }
        return curve[n - 1](gap);
    }
};

struct IndexSketch {
    static constexpr std::size_t kPairs = 1024;
    std::int64_t min = 0, max = 0;
    std::size_t n = 0, np = 0;
    std::array<std::int64_t, kPairs> delta{};

    template <class T> static IndexSketch of(const T* idx, std::size_t n) {
        IndexSketch s; s.n = n; if (n == 0) return s;
        std::int64_t lo = static_cast<std::int64_t>(idx[0]), hi = lo;
        for (std::size_t i = 1; i < n; ++i) { const auto v = static_cast<std::int64_t>(idx[i]); lo = std::min(lo, v); hi = std::max(hi, v); }
        s.min = lo; s.max = hi;
        const std::size_t step = n > 1 ? std::max<std::size_t>(1, (n - 1) / kPairs) : 1;
        for (std::size_t i = 0; i + 1 < n && s.np < kPairs; i += step) s.delta[s.np++] = static_cast<std::int64_t>(idx[i + 1]) - static_cast<std::int64_t>(idx[i]);
        return s;
    }

    // expected share of a random start paid per run start, from the machine's measured weights of the indexed array's span
    double random_fraction(double scale_bytes, double run_bytes, const SeqWeightsBySpan& sw, double span_bytes) const {
        if (np == 0) return 0.0;
        double r = 0.0; for (std::size_t k = 0; k < np; ++k) r += sw(static_cast<double>(delta[k]) * scale_bytes - run_bytes, span_bytes);
        return r / static_cast<double>(np);
    }
    // binary special case: share of run starts that are not a forward continuation within `window_bytes` of the previous run's end
    double random_fraction(double scale_bytes, double run_bytes, double window_bytes) const {
        if (np == 0) return 0.0;
        std::size_t r = 0;
        for (std::size_t k = 0; k < np; ++k) { const double gap = static_cast<double>(delta[k]) * scale_bytes - run_bytes; r += !(gap >= 0.0 && gap < window_bytes); }
        return static_cast<double>(r) / static_cast<double>(np);
    }
};

}  // namespace logds::AGREE::hw
