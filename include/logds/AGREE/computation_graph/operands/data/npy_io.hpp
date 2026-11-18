// npy_io.hpp - read/write NumPy .npy files (version 1.0/2.0, C order, little endian float32 / int64 / int32 / float64) and a COO tensor stored as three .npy files, so that the C++ engine and
// Python (NumPy / SciPy / PyTorch) benchmarks run on BYTE-IDENTICAL tensors.
//   <prefix>.dims.npy   int64 [rank]
//   <prefix>.coords.npy int64 [nnz, rank]   (row-major coordinates; need not be sorted, no duplicates)
//   or, compact: <prefix>.keys.npy int64 [nnz] (flat row-major index) instead of coords
//   <prefix>.vals.npy   float32 [nnz]
//   <prefix>.npy        float32 [dims...]   (a dense tensor)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"

namespace logds::AGREE::coo {
struct NpyArray {
    std::vector<std::int64_t> shape;
    std::vector<float> f32;           // filled for '<f4' (and converted from '<f8')
    std::vector<double> f64;          // filled for '<f8' (exact)
    std::vector<std::int64_t> i64;    // filled for '<i8' (and converted from '<i4')
};
NpyArray load_npy(const std::string& path);   // throws std::runtime_error (missing file, unsupported dtype / fortran order / malformed header)
void save_npy(const std::string& path, const std::vector<std::int64_t>& shape, const std::vector<float>& data);
void save_npy(const std::string& path, const std::vector<std::int64_t>& shape, const std::vector<std::int64_t>& data);
Coo load_coo(const std::string& prefix);                              // the three-file COO format above
void save_coo(const std::string& prefix, const Coo& c);
std::vector<float> load_dense(const std::string& path, Dims& dims);  // <prefix>.npy
}  // namespace logds::AGREE::coo
