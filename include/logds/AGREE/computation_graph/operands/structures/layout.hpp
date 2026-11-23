#pragma once
#include <atomic>
#include <cstdint>

namespace logds::AGREE {

// How the value of a tensor is currently held. Decided at run time (tensors are loaded dynamically), like shape inference.
// Absent: no value (presence is encoded here, no separate flag).
// Dense : the backend's own array (NdVec / NdArray / torch::Tensor).
// Coo   : sorted packed keys + values (coo::Coo), exact dense semantics (absent = 0).
// Csf / RowSparse / Stream : ways a result can be delivered; kernels for them are used when efficient.
enum class Layout : std::uint8_t { Absent = 0, Dense = 1, Coo = 2, Csf = 3, RowSparse = 4, Stream = 5 };   // Absent: the tensor holds no value

constexpr std::uint32_t layout_bit(Layout l) { return 1u << static_cast<unsigned>(l); }
constexpr std::uint32_t kDenseOnly = layout_bit(Layout::Dense);
constexpr std::uint32_t kAnySparse = layout_bit(Layout::Coo) | layout_bit(Layout::Csf) | layout_bit(Layout::RowSparse) | layout_bit(Layout::Stream);

// Counters of the layout machinery (relaxed atomics, read by tests and by the benchmarks to see where a graph pays a conversion).
struct LayoutStats {
    std::atomic<std::uint64_t> densified{0};         // Coo -> dense conversions forced by a consumer that cannot read a Coo
    std::atomic<std::uint64_t> densified_elems{0};   // elements written by them
    std::atomic<std::uint64_t> converted{0};         // sparse -> another sparse layout (RowSparse / Stream -> Coo) for a consumer that reads Coo
    std::atomic<std::uint64_t> sparse_fwd{0};        // forward kernels that read / wrote a Coo
    std::atomic<std::uint64_t> sparse_bwd{0};        // backward kernels that were confined to the pattern
    void reset() { densified = 0; densified_elems = 0; converted = 0; sparse_fwd = 0; sparse_bwd = 0; }
};
inline LayoutStats& layout_stats() { static LayoutStats s; return s; }

// What a backend can do with the non-dense layouts of its tensor type (specialised for NdVec in backends/std/layout_std.hpp; the others stay dense-only).
template <class A> struct LayoutOps;

}  // namespace logds::AGREE
