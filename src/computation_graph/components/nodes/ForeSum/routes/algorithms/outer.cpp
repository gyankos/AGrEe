// outer.cpp - self-registration of the algorithms declared in outer.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/outer.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<OuterEmitAlg, 170> auto_register_outer_emit{};
[[maybe_unused]] const AutoRegisterAlgorithm<OuterDenseAlg, 171> auto_register_outer_dense{};
}  // namespace logds::AGREE::coo::routes::algo
