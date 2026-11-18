// tspmm.cpp - self-registration of the algorithms declared in tspmm.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/tspmm.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<TspmmAlg<tspmm::Kernel::L1Workspace>, 90> auto_register_tspmm_l1{};
[[maybe_unused]] const AutoRegisterAlgorithm<TspmmAlg<tspmm::Kernel::Csc>, 100> auto_register_tspmm_csc{};
}  // namespace logds::AGREE::coo::routes::algo
