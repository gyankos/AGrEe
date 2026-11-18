// einsum_equation.hpp - parsing of Einstein-summation equations (non-template; see src/ops/einsum_equation.cpp).
//
// Used by EinsteinSumOp for (a) symbolic output-shape inference and (b) building the equation of each
// operand's gradient: d/dX_i einsum(S_1,..,S_n -> O) = einsum(O, S_j (j != i) -> S_i) contracted with
// the upstream gradient. Labels that occur only in S_i are summed out in the forward pass, so their
// gradient is the upstream value *broadcast* along them: they are re-introduced via all-ones operands.
#pragma once
#include <string>
#include <vector>

#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

namespace logds::AGREE {

struct EinsumSpec {
    std::vector<std::string> inputs;  // one label string per operand, e.g. {"ij", "jk"}
    std::string output;               // e.g. "ik"

    static EinsumSpec parse(const std::string& equation, std::size_t n_operands);  // throws ShapeValidationError
    // Symbolic output shape (integer dims are checked for consistency).
    Shape infer_shape(const std::vector<Shape>& operand_shapes) const;

    struct GradPlan {
        std::string equation;      // operands: upstream, the other inputs (in order), then one ones-vector per label in ones_labels
        std::string ones_labels;   // labels that need an all-ones operand
    };
    // Throws std::invalid_argument for repeated labels inside the differentiated operand (diagonal extraction).
    GradPlan grad_plan(std::size_t operand) const;
};

}  // namespace logds::AGREE
