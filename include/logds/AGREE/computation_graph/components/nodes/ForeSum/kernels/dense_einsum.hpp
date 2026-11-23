#pragma once
// dense_einsum.hpp - the dense einsum engine (NdVec::einsum, einsum_exec.cpp) keys its compiled programs on the equation text, so a kernel that synthesises a sub-contraction from label ids
// (derive_equation) hands it the text the derived Equation carries in its own buffer: no std::string is built, parsed or compared by the kernel.
#include <string_view>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
namespace logds::AGREE::coo {
inline NdVec dense_einsum(const Equation& E, const std::vector<NdVec>& ops) { return NdVec::einsum(std::string_view(E.text.data(), E.text_len), ops); }
}  // namespace logds::AGREE::coo
