// star.cpp - self-registration of the algorithms declared in star.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/star.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<StarAlg<false, false>, 140> auto_register_star_bitmapless{};
[[maybe_unused]] const AutoRegisterAlgorithm<StarAlg<true, false>, 150> auto_register_star_mirror{};
[[maybe_unused]] const AutoRegisterAlgorithm<StarAlg<false, true>, 160> auto_register_star_bitmap{};
}  // namespace logds::AGREE::coo::routes::algo
