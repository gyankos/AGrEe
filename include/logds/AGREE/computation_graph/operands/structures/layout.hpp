#pragma once
#include <cstdint>

namespace logds::AGREE {

// How the value of a tensor is currently held. Decided at run time (tensors are loaded dynamically), like shape inference.
// Dense : the backend's own array (NdVec / NdArray / torch::Tensor).
// Coo   : sorted packed keys + values (coo::Coo), exact dense semantics (absent = 0).
// Csf / RowSparse / Stream : ways a result can be delivered; kernels for them are used when efficient.
enum class Layout : std::uint8_t { Dense = 0, Coo = 1, Csf = 2, RowSparse = 3, Stream = 4 };

constexpr std::uint32_t layout_bit(Layout l) { return 1u << static_cast<unsigned>(l); }
constexpr std::uint32_t kDenseOnly = layout_bit(Layout::Dense);

}  // namespace logds::AGREE
