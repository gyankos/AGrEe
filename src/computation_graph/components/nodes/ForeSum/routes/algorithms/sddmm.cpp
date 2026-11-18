// sddmm.cpp - self-registration of the algorithms declared in sddmm.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/sddmm.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmPatternAlg, 110> auto_register_sddmm_pattern{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmBlockedAlg, 111> auto_register_sddmm_blocked{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmTiledAlg, 112> auto_register_sddmm_tiled{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmCellvecAlg, 113> auto_register_sddmm_cellvec{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmCooAlg, 114> auto_register_sddmmcoo{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmBlockedCooAlg, 115> auto_register_sddmmblockedcoo{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmCellvecCooAlg, 116> auto_register_sddmmcellveccoo{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmColsortedDenseAlg, 117> auto_register_sddmmcolsorteddense{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmColsortedCooAlg, 118> auto_register_sddmmcolsortedcoo{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmFusedDenseAlg, 119> auto_register_sddmmfuseddense{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmFusedCooAlg, 120> auto_register_sddmmfusedcoo{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmStripDenseAlg, 121> auto_register_sddmmstripdense{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmStripCooAlg, 122> auto_register_sddmmstripcoo{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmTilemaskDenseAlg, 123> auto_register_sddmmtilemaskdense{};
[[maybe_unused]] const AutoRegisterAlgorithm<SddmmTilemaskCooAlg, 124> auto_register_sddmmtilemaskcoo{};
}  // namespace logds::AGREE::coo::routes::algo
