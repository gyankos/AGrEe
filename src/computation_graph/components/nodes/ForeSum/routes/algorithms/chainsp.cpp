// chainsp.cpp - self-registration of the algorithms declared in chainsp.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/chainsp.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<ChainspAlg, 125> auto_register_chainsp{};
}  // namespace logds::AGREE::coo::routes::algo
