#pragma once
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

}  // namespace logds::AGREE
