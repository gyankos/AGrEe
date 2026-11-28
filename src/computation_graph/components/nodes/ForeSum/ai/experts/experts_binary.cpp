// experts_binary.cpp - Model::load_binary: the binary experts file (layout: experts.hpp, next to kBinaryMagic; writer: python/logds/AGREE/models/expert_stack/trees/cart/experts_io.py).
// Every variable-size collection is stored as count, prefix sums, coalesced elements, so nothing is parsed: each vector is sized from its count and filled by ONE buffered read. The file is validated as it is read (counts against the
// bytes left, prefix sums against the sizes they must give, node indices inside their tree and increasing so a walk terminates), so a corrupt or truncated file is a LoadError, never an out-of-range read in the decision.
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/experts.hpp"

namespace logds::AGREE::coo::routes::experts {
namespace {
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559, "the binary model file stores IEEE-754 doubles");
constexpr std::uint64_t pad8(std::uint64_t n) noexcept { return (n + 7u) & ~std::uint64_t{7}; }

struct Reader {
    std::FILE* f; std::uint64_t pos = 0, size = 0;
    bool raw(void* dst, std::uint64_t bytes) { if (bytes > size - pos) return false; if (bytes != 0 && std::fread(dst, 1, bytes, f) != bytes) return false; pos += bytes; return true; }
    bool skip_pad(std::uint64_t used) { char z[8]; return raw(z, pad8(used) - used); }
    template <class T> bool array(std::vector<T>& v, std::uint64_t n) {   // the vector is sized from the count (checked against the bytes left first), then filled by one read
        if (n > (size - pos) / sizeof(T)) return false;
        v.resize(static_cast<std::size_t>(n));
        return raw(v.data(), n * sizeof(T)) && skip_pad(n * sizeof(T));
    }
};

// one forest blob: u32 ntrees, u32 nnodes, root[ntrees], feat[], thr[], val[], left[], right[]
bool read_forest(Reader& R, Forest& F, std::uint64_t blob_bytes, std::uint64_t n_features, std::uint64_t& nodes_total, std::uint64_t& trees_total) {
    std::uint32_t h[2]; if (!R.raw(h, 8)) return false;
    const std::uint64_t nt = h[0], nn = h[1];
    if ((nt == 0) != (nn == 0) || nt > nn) return false;
    if (8 + pad8(nt * 4) + pad8(nn * 2) + 2 * pad8(nn * 8) + 2 * pad8(nn * 4) != blob_bytes) return false;   // the directory's prefix sums must give exactly the size these counts imply
    if (!R.array(F.root, nt) || !R.array(F.feat, nn) || !R.array(F.thr, nn) || !R.array(F.val, nn) || !R.array(F.left, nn) || !R.array(F.right, nn)) return false;
    nodes_total += nn; trees_total += nt;
    for (std::uint64_t t = 0; t < nt; ++t) {   // roots are the prefix sums of the tree sizes: 0, strictly increasing, inside the forest
        if (F.root[t] < 0 || (t == 0 && F.root[0] != 0)) return false;
        const std::uint64_t b = static_cast<std::uint64_t>(F.root[t]), e = t + 1 < nt ? static_cast<std::uint64_t>(static_cast<std::uint32_t>(F.root[t + 1])) : nn;   // a negative next root becomes huge and fails e > nn
        if (e <= b || e > nn) return false;
        for (std::uint64_t i = b; i < e; ++i) {
            const std::int16_t ft = F.feat[i]; const std::int32_t l = F.left[i], r = F.right[i];
            if (ft < 0) { if (ft != -1 || l != -1 || r != -1) return false; }
            else if (static_cast<std::uint64_t>(ft) >= n_features || l <= static_cast<std::int64_t>(i) || r <= static_cast<std::int64_t>(i) || static_cast<std::uint64_t>(l) >= e || static_cast<std::uint64_t>(r) >= e) return false;   // children: later nodes of the same tree
        }
    }
    return true;
}
}  // namespace

LoadError Model::load_binary(const std::string& path) {
    if constexpr (std::endian::native != std::endian::little) { return LoadError::BinaryVersion; }
    std::error_code ec; const std::uint64_t fsize = std::filesystem::file_size(path, ec); if (ec) return LoadError::CannotOpen;
    struct Closer { std::FILE* f; ~Closer() { if (f) std::fclose(f); } } file{std::fopen(path.c_str(), "rb")};
    if (!file.f) return LoadError::CannotOpen;
    std::setvbuf(file.f, nullptr, _IOFBF, std::size_t{1} << 20);
    Reader R{file.f, 0, fsize};
    struct { char magic[8]; std::uint32_t bom, version; std::uint64_t bytes, n_features, n_experts, nodes, trees, reserved; } h;
    static_assert(sizeof(h) == 64);
    if (!R.raw(&h, sizeof h) || std::memcmp(h.magic, kBinaryMagic, 8) != 0) return LoadError::NotExperts;
    if (h.bom != 0x01020304u || h.version != 1) return LoadError::BinaryVersion;
    if (h.bytes != fsize || h.n_features > fsize / 8 || h.n_experts > fsize / 8) return LoadError::BadBinary;

    Model m;
    {   // features: offsets (prefix sums of the name lengths), names coalesced
        std::vector<std::uint64_t> off; if (!R.array(off, h.n_features + 1) || off[0] != 0) return LoadError::BadBinary;
        for (std::size_t i = 0; i < h.n_features; ++i) if (off[i + 1] < off[i]) return LoadError::BadBinary;
        const std::uint64_t chars = off[h.n_features]; if (chars > fsize - R.pos) return LoadError::BadBinary;
        std::string blob(static_cast<std::size_t>(chars), '\0'); if (!R.raw(blob.data(), chars) || !R.skip_pad(chars)) return LoadError::BadBinary;
        m.features.reserve(h.n_features);
        for (std::size_t i = 0; i < h.n_features; ++i) m.features.emplace_back(blob, off[i], off[i + 1] - off[i]);
    }
    const std::size_t n = static_cast<std::size_t>(h.n_experts);
    std::vector<std::uint64_t> key, rows, dir; std::vector<double> ctime, okc; std::vector<std::uint8_t> flags;
    if (!R.array(key, n) || !R.array(rows, n) || !R.array(ctime, n) || !R.array(okc, n) || !R.array(flags, n) || !R.array(dir, 2 * h.n_experts + 1)) return LoadError::BadBinary;
    for (std::size_t i = 1; i < n; ++i) if (key[i] <= key[i - 1]) return LoadError::BadBinary;   // sorted: find() is a binary search
    if (dir[0] != 0 || dir[2 * n] != fsize - R.pos) return LoadError::BadBinary;
    for (std::size_t i = 0; i < 2 * n; ++i) if (dir[i + 1] < dir[i] + 8) return LoadError::BadBinary;

    m.list.resize(n);
    std::uint64_t nodes = 0, trees = 0;
    for (std::size_t i = 0; i < n; ++i) {
        auto& [k, e] = m.list[i];
        k = key[i]; e.rows = static_cast<std::size_t>(rows[i]); e.has_const_time = (flags[i] & 1) != 0; e.has_okconst = (flags[i] & 2) != 0; e.const_time = ctime[i]; e.okconst = okc[i];
        if (!read_forest(R, e.time, dir[2 * i + 1] - dir[2 * i], h.n_features, nodes, trees) || !read_forest(R, e.ok, dir[2 * i + 2] - dir[2 * i + 1], h.n_features, nodes, trees)) return LoadError::BadBinary;
    }
    if (R.pos != fsize || nodes != h.nodes || trees != h.trees) return LoadError::BadBinary;
    m.finalize();
    *this = std::move(m);
    return LoadError::Ok;
}
}  // namespace logds::AGREE::coo::routes::experts
