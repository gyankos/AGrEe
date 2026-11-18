// spgemm.cpp - self-registration of the algorithms declared in spgemm.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/spgemm.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<SpgemmTwoPhaseAlg, 190> auto_register_spgemm_twophase{};
}  // namespace logds::AGREE::coo::routes::algo
