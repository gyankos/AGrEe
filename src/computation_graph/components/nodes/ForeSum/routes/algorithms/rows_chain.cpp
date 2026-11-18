// rows_chain.cpp - self-registration of the algorithms declared in rows_chain.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/rows_chain.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<RowsChainAlg, 180> auto_register_rows_chain{};
}  // namespace logds::AGREE::coo::routes::algo
