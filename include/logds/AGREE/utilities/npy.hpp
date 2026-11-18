// npy.hpp - minimal NumPy .npy reader / writer (format 1.0-3.0, C order, '<f4' / '<f8' / '<i8' / '<i4' / '|u1' read as float32; float32 written).
// It exists so that the C++ and the Python benchmark runners load the SAME bytes (experiments/tensors/*.npy written by python/logds/AGREE/data_gen/gen_experiments.py).
// Everything returned lands in memory aligned for SIMD (AlignedVec, see aligned.hpp): the loader is the single entry point of external data.
#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "logds/AGREE/utilities/aligned.hpp"

namespace logds::AGREE::npy {

struct Array {
    std::vector<std::int64_t> shape;
    AlignedVec<float> data;
    std::size_t size() const { std::size_t n = 1; for (auto d : shape) n *= static_cast<std::size_t>(d); return n; }
};

inline Array read(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::format("npy: cannot open '{}'", path));
    char magic[6]; f.read(magic, 6);
    if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error(std::format("npy: '{}' is not a .npy file", path));
    unsigned char ver[2]; f.read(reinterpret_cast<char*>(ver), 2);
    std::uint32_t hlen = 0;
    if (ver[0] == 1) { std::uint16_t h; f.read(reinterpret_cast<char*>(&h), 2); hlen = h; }
    else { f.read(reinterpret_cast<char*>(&hlen), 4); }
    std::string header(hlen, '\0'); f.read(header.data(), hlen);
    auto field = [&](const std::string& key) {
        const auto p = header.find(key); if (p == std::string::npos) throw std::runtime_error(std::format("npy: '{}' has no '{}' in its header", path, key));
        return header.substr(p + key.size());
    };
    // descr
    std::string d = field("'descr':"); auto q1 = d.find('\''), q2 = d.find('\'', q1 + 1);
    const std::string descr = d.substr(q1 + 1, q2 - q1 - 1);
    if (field("'fortran_order':").find("True") < 4) throw std::runtime_error(std::format("npy: '{}' is Fortran ordered (save with np.ascontiguousarray)", path));
    std::string s = field("'shape':"); auto a = s.find('('), b = s.find(')');
    Array out; std::string t = s.substr(a + 1, b - a - 1);
    for (std::size_t i = 0; i < t.size();) {
        while (i < t.size() && (t[i] == ' ' || t[i] == ',')) ++i;
        if (i >= t.size()) break;
        std::size_t j = i; while (j < t.size() && std::isdigit(static_cast<unsigned char>(t[j]))) ++j;
        out.shape.push_back(std::stoll(t.substr(i, j - i))); i = j;
    }
    const std::size_t n = out.size();
    out.data.resize(n);
    auto load = [&](auto tag) {
        using T = decltype(tag);
        std::vector<T> buf(n); f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(T)));
        for (std::size_t i = 0; i < n; ++i) out.data[i] = static_cast<float>(buf[i]);
    };
    if (descr == "<f4" || descr == "=f4") { f.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(n * sizeof(float))); }
    else if (descr == "<f8") load(double{});
    else if (descr == "<i8") load(std::int64_t{});
    else if (descr == "<i4") load(std::int32_t{});
    else if (descr == "|u1") load(std::uint8_t{});
    else throw std::runtime_error(std::format("npy: '{}' has unsupported dtype {}", path, descr));
    if (!f) throw std::runtime_error(std::format("npy: '{}' is truncated", path));
    return out;
}

inline void write(const std::string& path, const std::vector<std::int64_t>& shape, const float* data) {
    std::string sh = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
    sh += ")";
    std::string header = std::format("{{'descr': '<f4', 'fortran_order': False, 'shape': {}, }}", sh);
    while ((10 + header.size() + 1) % 64 != 0) header += ' ';
    header += '\n';
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::format("npy: cannot write '{}'", path));
    f.write("\x93NUMPY\x01\x00", 8);
    const std::uint16_t hl = static_cast<std::uint16_t>(header.size());
    f.write(reinterpret_cast<const char*>(&hl), 2); f.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::size_t n = 1; for (auto d : shape) n *= static_cast<std::size_t>(d);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

}  // namespace logds::AGREE::npy
