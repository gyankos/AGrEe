// tensor_file.hpp - a tensor of a model read from a file, in the formats the pipeline already uses (npy_io.hpp) and in ParaMoNeuR's text format:
//   NAME.npy                                             dense, NumPy (float32 / float64 / int64 / int32 / uint8)
//   NAME.dims.npy + NAME.vals.npy + NAME.keys|coords.npy sparse (COO); any of the files, or the common prefix, may be given
//   NAME.csv (.txt)                                      sparse, one cell per line: i,j,...,value (no header; absent cells are 0)
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

namespace logds::AGREE {

struct TensorValue {
    IntShape shape;
    std::vector<float> dense;            // row-major; empty when `sparse` is set
    std::shared_ptr<coo::Coo> sparse;
    std::vector<float> values() const;   // the dense cells of either form
};
// `declared`: the shape the model gives the tensor (names = any size). A CSV has no shape of its own: an axis with a declared size takes it, another one the largest coordinate + 1.
// Throws std::invalid_argument naming the file and what does not fit.
TensorValue load_tensor_file(const std::string& path, const Shape& declared);
void save_tensor_file(const std::string& path, const IntShape& shape, const std::vector<float>& cells);   // .npy, or .csv (cells other than 0)
bool is_tensor_file(const std::string& name);

}  // namespace logds::AGREE
