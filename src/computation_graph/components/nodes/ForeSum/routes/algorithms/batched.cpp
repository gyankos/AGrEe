// batched.cpp - self-registration of the algorithms declared in batched.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/batched.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<BatchedAlg<false, false>, 10> auto_register_batched_own_rowsparse{};
[[maybe_unused]] const AutoRegisterAlgorithm<BatchedAlg<true, false>, 20> auto_register_batched_mkl_rowsparse{};
[[maybe_unused]] const AutoRegisterAlgorithm<BatchedAlg<false, true>, 30> auto_register_batched_own_dense{};
[[maybe_unused]] const AutoRegisterAlgorithm<BatchedAlg<true, true>, 40> auto_register_batched_mkl_dense{};
[[maybe_unused]] const AutoRegisterAlgorithm<BatchedStreamAlg<false, false>, 50> auto_register_batched_stream_own_rowsparse{};
[[maybe_unused]] const AutoRegisterAlgorithm<BatchedStreamAlg<false, true>, 60> auto_register_batched_stream_own_dense{};
[[maybe_unused]] const AutoRegisterAlgorithm<BatchedStreamAlg<true, false>, 70> auto_register_batched_stream_mkl_rowsparse{};
[[maybe_unused]] const AutoRegisterAlgorithm<BatchedStreamAlg<true, true>, 80> auto_register_batched_stream_mkl_dense{};
}  // namespace logds::AGREE::coo::routes::algo
