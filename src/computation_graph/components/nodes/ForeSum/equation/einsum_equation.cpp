#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_equation.hpp"

#include <algorithm>
#include <format>
#include <map>

namespace logds::AGREE {

EinsumSpec EinsumSpec::parse(const std::string& equation, std::size_t n) {
    std::string eq;
    for (char c : equation)
        if (c != ' ') eq += c;
    if (eq.empty()) throw ShapeValidationError("EinsteinSum: parametro 'equation' mancante.");
    const auto arrow = eq.find("->");
    const std::string lhs = eq.substr(0, arrow);
    EinsumSpec spec;
    // zero operands: only the constant "->" (a scalar, no labels); the JIT rewrites such a node into a constant tensor
    if (n == 0) {
        if (arrow == std::string::npos || !lhs.empty() || eq.size() != 2)
            throw ShapeValidationError(std::format("EinsteinSum: un nodo senza operandi accetta solo l'equazione '->' (ricevuta '{}').", equation));
        return spec;
    }
    for (std::size_t p = 0;;) {
        const auto q = lhs.find(',', p);
        spec.inputs.push_back(lhs.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    if (spec.inputs.size() != n)
        throw ShapeValidationError(std::format("EinsteinSum: l'equazione '{}' descrive {} operandi ma il nodo ne ha {}.", equation, spec.inputs.size(), n));
    if (arrow == std::string::npos) {  // implicit mode: labels appearing once, alphabetically
        std::map<char, int> count;
        for (auto& s : spec.inputs)
            for (char c : s) ++count[c];
        for (auto& [c, k] : count)
            if (k == 1) spec.output += c;
    } else spec.output = eq.substr(arrow + 2);
    return spec;
}

Shape EinsumSpec::infer_shape(const std::vector<Shape>& shapes) const {
    // DISCREPANCY[D3]: Python returned (shapes[0][0], shapes[-1][-1]) whatever the equation was.
    std::map<char, Dim> dims;
    for (std::size_t o = 0; o < inputs.size(); ++o) {
        if (inputs[o].size() != shapes[o].size())
            throw ShapeValidationError(std::format("EinsteinSum: l'operando {} ha rango {} ma l'indice '{}' ne dichiara {}.", o, shapes[o].size(), inputs[o], inputs[o].size()));
        for (std::size_t k = 0; k < inputs[o].size(); ++k) {
            auto [it, fresh] = dims.emplace(inputs[o][k], shapes[o][k]);
            if (!fresh && it->second != shapes[o][k]) {
                if (is_int(it->second) && is_int(shapes[o][k]))
                    throw ShapeValidationError(std::format("EinsteinSum: dimensioni incoerenti per l'indice '{}': {} vs {}.", inputs[o][k], plain(it->second), plain(shapes[o][k])));
                if (!is_int(it->second)) continue;     // keep the symbolic name
                it->second = shapes[o][k];             // prefer the symbolic one over a concrete size
            }
        }
    }
    Shape out;
    for (char c : output) {
        auto it = dims.find(c);
        if (it == dims.end()) throw ShapeValidationError(std::format("EinsteinSum: l'indice di output '{}' non compare negli input.", c));
        out.push_back(it->second);
    }
    return out;
}

EinsumSpec::GradPlan EinsumSpec::grad_plan(std::size_t i) const {
    const std::string& target = inputs[i];
    for (std::size_t a = 0; a < target.size(); ++a)
        if (target.find(target[a], a + 1) != std::string::npos)
            throw std::invalid_argument(std::format("EinsteinSum: il backward non supporta indici ripetuti nello stesso operando ('{}').", target));
    std::string lhs = output;
    for (std::size_t j = 0; j < inputs.size(); ++j)
        if (j != i) lhs += "," + inputs[j];
    GradPlan plan;
    for (char c : target)
        if (lhs.find(c) == std::string::npos) plan.ones_labels += c;
    for (char c : plan.ones_labels) lhs += std::string(",") + c;
    plan.equation = lhs + "->" + target;
    return plan;
}

}  // namespace logds::AGREE
