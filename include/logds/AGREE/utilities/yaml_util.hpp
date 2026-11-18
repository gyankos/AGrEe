// yaml_util.hpp - YAML <-> shapes / floats / parameter bags (non-template; see src/yaml_util.cpp).
#pragma once
#include <yaml-cpp/yaml.h>

#include <map>

#include "logds/AGREE/utilities/params.hpp"
#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

namespace logds::AGREE::yaml {

YAML::Node shape_to_yaml(const Shape& s);
Shape shape_from_yaml(const YAML::Node& n);        // numeric entries become sizes, anything else a symbolic name
IntShape int_shape_from_yaml(const YAML::Node& n);
YAML::Node floats_to_yaml(const std::vector<float>& v);
YAML::Node map_to_yaml(const std::map<std::string, double>& m);

YAML::Node param_value_to_yaml(const ParamValue& v);
ParamValue param_value_from_yaml(const YAML::Node& n);   // bool | int | double | string | list of int
YAML::Node bag_to_yaml(const ParamBag& bag);
ParamBag bag_from_yaml(const YAML::Node& n);              // a missing/null node gives an empty bag
void optimizer_params_from_yaml(const YAML::Node& n, OptimizerParams& out);

}  // namespace logds::AGREE::yaml
