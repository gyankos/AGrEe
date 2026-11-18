// compiled_tape.cpp - self-registration of the algorithms declared in compiled_tape.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/compiled_tape.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<TapeAlg, 127> auto_register_tape{};
}  // namespace logds::AGREE::coo::routes::algo
