// dfused.cpp - self-registration of the algorithms declared in dfused.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/dfused.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<DfstarAlg, 126> auto_register_dfstar{};
}  // namespace logds::AGREE::coo::routes::algo
