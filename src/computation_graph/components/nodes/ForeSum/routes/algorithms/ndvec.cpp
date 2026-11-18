// ndvec.cpp - self-registration of the algorithms declared in ndvec.hpp (traits + kernels live in the header; the registry sorts by priority, so the static-initialisation order of the translation units does not matter).
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/ndvec.hpp"
namespace logds::AGREE::coo::routes::algo {
[[maybe_unused]] const AutoRegisterAlgorithm<NdvecEinsumAlg, 120> auto_register_ndvec_einsum{};
[[maybe_unused]] const AutoRegisterAlgorithm<StreamAutoAlg, 130> auto_register_stream_auto{};
}  // namespace logds::AGREE::coo::routes::algo
