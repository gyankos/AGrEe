#include "logds/AGREE/data/tensor_file.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/utilities/npy.hpp"

namespace logds::AGREE {
namespace {

namespace fs = std::filesystem;
[[noreturn]] void bad(const std::string& path, const std::string& what) { throw std::invalid_argument(path + ": " + what); }
std::string text(const Shape& s) { std::string r = "["; for (std::size_t i = 0; i < s.size(); ++i) { if (i) r += ", "; if (auto* n = std::get_if<std::string>(&s[i])) r += *n; else r += std::to_string(std::get<std::int64_t>(s[i])); } return r + "]"; }
void check(const std::string& path, const IntShape& got, const Shape& want) {
    bool ok = got.size() == want.size();
    for (std::size_t i = 0; ok && i < got.size(); ++i) if (auto* n = std::get_if<std::int64_t>(&want[i])) ok = *n == got[i];
    if (!ok) bad(path, "its shape " + text(Shape(got.begin(), got.end())) + " does not fit the declared " + text(want));
}
// NAME.keys.npy, NAME.dims.npy, ... -> NAME
std::string sparse_prefix(const std::string& path) {
    for (const char* e : {".dims.npy", ".keys.npy", ".coords.npy", ".vals.npy"}) if (path.ends_with(e)) return path.substr(0, path.size() - std::string(e).size());
    return fs::exists(path + ".dims.npy") ? path : "";
}
TensorValue read_csv(const std::string& path, const Shape& declared) {
    std::ifstream f(path); if (!f) bad(path, "cannot be read");
    const std::size_t rank = declared.size(); std::vector<std::int64_t> coords; std::vector<float> vals; IntShape shape(rank, 0); std::string line; std::size_t no = 0;
    while (std::getline(f, line)) {
        ++no; if (std::all_of(line.begin(), line.end(), [](unsigned char c) { return std::isspace(c); })) continue;
        const char* p = line.data(); const char* const end = p + line.size(); std::size_t field = 0;
        auto fail = [&] { bad(path, std::format("line {}: expected {} coordinates and a value (i,j,...,value)", no, rank)); };
        while (true) {
            while (p < end && (*p == ' ' || *p == '\t')) ++p;
            if (p < end && *p == '+') ++p;
            if (field < rank) { std::int64_t c = 0; const auto r = std::from_chars(p, end, c); if (r.ec != std::errc() || c < 0) fail(); coords.push_back(c); shape[field] = std::max(shape[field], c + 1); p = r.ptr; }
            else { double v = 0; const auto r = std::from_chars(p, end, v); if (r.ec != std::errc()) fail(); vals.push_back(static_cast<float>(v)); p = r.ptr; }
            while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
            if (field == rank) { if (p != end) fail(); break; }
            if (p == end || *p != ',') fail();
            ++p; ++field;
        }
    }
    if (vals.empty()) bad(path, "has no cells");
    std::size_t cells = 1;
    for (std::size_t i = 0; i < rank; ++i) {
        if (auto* n = std::get_if<std::int64_t>(&declared[i])) { if (shape[i] > *n) bad(path, std::format("coordinate {} on axis {} is outside the declared {}", shape[i] - 1, i, text(declared))); shape[i] = *n; }
        if (static_cast<std::size_t>(shape[i]) > std::numeric_limits<std::size_t>::max() / cells) bad(path, "its shape is too large");
        cells *= static_cast<std::size_t>(shape[i]);
    }
    TensorValue t; t.shape = shape;
    if (rank == 0) { t.dense = {vals.back()}; return t; }
    t.sparse = std::make_shared<coo::Coo>(coo::Coo::from_triplets(coo::Dims(shape.begin(), shape.end()), coords.data(), vals.data(), vals.size()));
    return t;
}

}  // namespace

std::vector<float> TensorValue::values() const {
    if (!sparse) return dense;
    std::vector<float> d(sparse->numel()); sparse->to_dense(d.data()); return d;
}
bool is_tensor_file(const std::string& n) { return n.ends_with(".npy") || n.ends_with(".csv") || n.ends_with(".txt"); }

TensorValue load_tensor_file(const std::string& path, const Shape& declared) {
    TensorValue t;
    try {
        if (path.ends_with(".csv") || path.ends_with(".txt")) t = read_csv(path, declared);
        else if (const std::string p = sparse_prefix(path); !p.empty()) { t.sparse = std::make_shared<coo::Coo>(coo::load_coo(p)); t.shape.assign(t.sparse->dims.begin(), t.sparse->dims.end()); }
        else {
            const std::string file = path.ends_with(".npy") ? path : path + ".npy"; if (!fs::is_regular_file(file)) bad(path, "is not a tensor file (.npy, .csv, or the .dims/.vals/.keys files of a sparse tensor)");
            const auto a = npy::read(file); t.shape = a.shape; t.dense.assign(a.data.begin(), a.data.end());
        }
    } catch (const std::invalid_argument&) { throw; } catch (const std::exception& e) { bad(path, e.what()); }
    check(path, t.shape, declared); return t;
}
void save_tensor_file(const std::string& path, const IntShape& shape, const std::vector<float>& cells) {
    if (const auto dir = fs::path(path).parent_path(); !dir.empty()) fs::create_directories(dir);
    if (!path.ends_with(".csv")) { npy::write(path, shape, cells.data()); return; }
    std::ofstream f(path); if (!f) bad(path, "cannot be written");
    for (std::size_t k = 0; k < cells.size(); ++k) {
        if (cells[k] == 0.f) continue;
        std::size_t r = k; std::vector<std::size_t> c(shape.size()); for (std::size_t a = shape.size(); a-- > 0;) { c[a] = r % static_cast<std::size_t>(shape[a]); r /= static_cast<std::size_t>(shape[a]); }
        for (auto x : c) f << x << ',';
        f << std::format("{}", cells[k]) << '\n';
    }
}

}  // namespace logds::AGREE
