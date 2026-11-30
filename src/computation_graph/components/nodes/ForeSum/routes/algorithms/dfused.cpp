// dfused.cpp - self-registration of the algorithms declared in dfused.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/dfused.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<DfstarAlg, 126> auto_register_dfstar{};
[[maybe_unused]] const AutoRegisterAlgorithm<DfchainAlg<dense_fused::Kernel::ChainRowblock>, 128> auto_register_dfchain_rowblock{};
[[maybe_unused]] const AutoRegisterAlgorithm<DfchainAlg<dense_fused::Kernel::ChainAssoc>, 129> auto_register_dfchain_assoc{};
[[maybe_unused]] const AutoRegisterAlgorithm<DfchainAlg<dense_fused::Kernel::ChainTile>, 131> auto_register_dfchain_tile{};
[[maybe_unused]] const AutoRegisterAlgorithm<DfstarKernelAlg<dense_fused::Kernel::StarFused>, 1261> auto_register_dfstar_fused{};
[[maybe_unused]] const AutoRegisterAlgorithm<DfstarKernelAlg<dense_fused::Kernel::StarPresum>, 1262> auto_register_dfstar_presum{};
}  // namespace logds::AGREE::coo::routes::algo
