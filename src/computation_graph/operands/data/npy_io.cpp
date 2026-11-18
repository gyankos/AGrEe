#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include <algorithm>

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace logds::AGREE::coo {
namespace {
std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npy: cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
void write_npy(const std::string& path, const std::vector<std::int64_t>& shape, const char* descr, const void* data, std::size_t bytes) {
    std::string dict = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
    for (std::size_t i = 0; i < shape.size(); ++i) dict += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "") + (i + 1 < shape.size() ? " " : "");
    dict += "), }";
    while ((10 + dict.size() + 1) % 64 != 0) dict += ' ';
    dict += '\n';
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npy: cannot write " + path);
    f.write("\x93NUMPY\x01\x00", 8);
    const std::uint16_t hl = static_cast<std::uint16_t>(dict.size());
    f.write(reinterpret_cast<const char*>(&hl), 2);
    f.write(dict.data(), static_cast<std::streamsize>(dict.size()));
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}
}  // namespace

NpyArray load_npy(const std::string& path) {
    const std::string buf = slurp(path);
    if (buf.size() < 10 || std::memcmp(buf.data(), "\x93NUMPY", 6) != 0) throw std::runtime_error("npy: not an .npy file: " + path);
    const unsigned major = static_cast<unsigned char>(buf[6]);
    std::size_t hlen, off;
    if (major == 1) { std::uint16_t h; std::memcpy(&h, buf.data() + 8, 2); hlen = h; off = 10; }
    else { std::uint32_t h; std::memcpy(&h, buf.data() + 8, 4); hlen = h; off = 12; }
    const std::string hdr = buf.substr(off, hlen);
    auto field = [&](const std::string& key) {
        const auto p = hdr.find(key);
        if (p == std::string::npos) throw std::runtime_error("npy: header without " + key + " in " + path);
        return p + key.size();
    };
    if (hdr.find("'fortran_order': False") == std::string::npos) throw std::runtime_error("npy: fortran order is not supported: " + path);
    std::size_t p = field("'descr':");
    p = hdr.find('\'', p) + 1;
    const std::string descr = hdr.substr(p, hdr.find('\'', p) - p);
    NpyArray a;
    p = hdr.find('(', field("'shape':")) + 1;
    const std::size_t q = hdr.find(')', p);
    std::stringstream ss(hdr.substr(p, q - p));
    std::string tok;
    while (std::getline(ss, tok, ',')) { tok.erase(std::remove(tok.begin(), tok.end(), ' '), tok.end()); if (!tok.empty()) a.shape.push_back(std::stoll(tok)); }
    std::size_t n = 1;
    for (auto d : a.shape) n *= static_cast<std::size_t>(d);
    const char* data = buf.data() + off + hlen;
    const std::size_t avail = buf.size() - off - hlen;
    auto need = [&](std::size_t w) { if (avail < n * w) throw std::runtime_error("npy: truncated data in " + path); };
    if (descr == "<f4") { need(4); a.f32.resize(n); std::memcpy(a.f32.data(), data, n * 4); }
    else if (descr == "<f8") { need(8); a.f64.resize(n); std::memcpy(a.f64.data(), data, n * 8); a.f32.resize(n); for (std::size_t i = 0; i < n; ++i) a.f32[i] = static_cast<float>(a.f64[i]); }
    else if (descr == "<i8") { need(8); a.i64.resize(n); std::memcpy(a.i64.data(), data, n * 8); }
    else if (descr == "<i4") { need(4); a.i64.resize(n); for (std::size_t i = 0; i < n; ++i) { std::int32_t v; std::memcpy(&v, data + 4 * i, 4); a.i64[i] = v; } }
    else throw std::runtime_error("npy: unsupported dtype " + descr + " in " + path);
    return a;
}
void save_npy(const std::string& path, const std::vector<std::int64_t>& shape, const std::vector<float>& d) { write_npy(path, shape, "<f4", d.data(), d.size() * 4); }
void save_npy(const std::string& path, const std::vector<std::int64_t>& shape, const std::vector<std::int64_t>& d) { write_npy(path, shape, "<i8", d.data(), d.size() * 8); }

Coo load_coo(const std::string& prefix) {
    if (std::ifstream(prefix + ".keys.npy").good()) {   // compact form: flat row-major indices instead of coordinates (rank x smaller)
        const NpyArray dm = load_npy(prefix + ".dims.npy"), ky = load_npy(prefix + ".keys.npy"), va = load_npy(prefix + ".vals.npy");
        Dims dims(dm.i64.begin(), dm.i64.end());
        if (ky.i64.size() != va.f32.size()) throw std::runtime_error("npy: keys/vals disagree for " + prefix);
        std::vector<std::uint64_t> keys(ky.i64.begin(), ky.i64.end());
        return Coo::from_keys(dims, keys.data(), va.f32.data(), keys.size());
    }
    const NpyArray dm = load_npy(prefix + ".dims.npy"), co = load_npy(prefix + ".coords.npy"), va = load_npy(prefix + ".vals.npy");
    Dims dims(dm.i64.begin(), dm.i64.end());
    const std::size_t nnz = va.f32.size();
    if (co.i64.size() != nnz * dims.size()) throw std::runtime_error("npy: coords/vals/dims disagree for " + prefix);
    return Coo::from_triplets(dims, co.i64.data(), va.f32.data(), nnz);
}
void save_coo(const std::string& prefix, const Coo& c) {
    std::vector<std::int64_t> co;
    std::vector<float> va;
    co.reserve(c.nnz() * c.dims.size());
    for (std::size_t i = 0; i < c.nnz(); ++i) { const auto x = c.coords_of(i); co.insert(co.end(), x.begin(), x.end()); va.push_back(c.val[i]); }
    save_npy(prefix + ".dims.npy", {static_cast<std::int64_t>(c.dims.size())}, std::vector<std::int64_t>(c.dims.begin(), c.dims.end()));
    save_npy(prefix + ".coords.npy", {static_cast<std::int64_t>(c.nnz()), static_cast<std::int64_t>(c.dims.size())}, co);
    save_npy(prefix + ".vals.npy", {static_cast<std::int64_t>(c.nnz())}, va);
}
std::vector<float> load_dense(const std::string& path, Dims& dims) {
    NpyArray a = load_npy(path);
    dims.assign(a.shape.begin(), a.shape.end());
    return std::move(a.f32);
}
}  // namespace logds::AGREE::coo
