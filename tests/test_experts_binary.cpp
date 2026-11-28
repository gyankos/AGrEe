// The binary experts file: the same model as the text file (written by python/.../cart/experts_io.py pack, fixture tests/../parities/experts_mini.{txt,bin}), and a corrupt one is an error, never an out-of-range read.
#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/experts.hpp"
using namespace logds::AGREE::coo::routes::experts;
#ifndef LOGDS_TEST_DATA
#define LOGDS_TEST_DATA "python/logds/AGREE/parities"
#endif
namespace {
bool same(const Forest& a, const Forest& b) { return a.root == b.root && a.feat == b.feat && a.thr == b.thr && a.val == b.val && a.left == b.left && a.right == b.right; }
std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
LoadError load_bytes(const std::string& bytes, Model* out = nullptr) {
    const auto p = (std::filesystem::temp_directory_path() / "logds_experts_test.bin").string();
    { std::ofstream o(p, std::ios::binary); o << bytes; }
    Model m; const auto e = m.load(p); if (out) *out = std::move(m); return e;
}
template <class T> T get(const std::string& b, std::size_t off) { T v; std::memcpy(&v, b.data() + off, sizeof v); return v; }
template <class T> void put(std::string& b, std::size_t off, T v) { std::memcpy(b.data() + off, &v, sizeof v); }
// offset of the first non-empty forest blob, from the header counts and the directory (the layout of experts.hpp)
std::size_t first_forest(const std::string& b) {
    auto pad8 = [](std::size_t n) { return (n + 7) & ~std::size_t{7}; };
    const auto nf = get<std::uint64_t>(b, 24), n = get<std::uint64_t>(b, 32); std::size_t pos = 64;
    const auto chars = get<std::uint64_t>(b, pos + 8 * nf); pos += 8 * (nf + 1) + pad8(chars);
    pos += 8 * 4 * n + pad8(n); const std::size_t dir = pos; pos += 8 * (2 * n + 1);
    for (std::uint64_t k = 0; k < 2 * n; ++k) if (get<std::uint32_t>(b, pos + get<std::uint64_t>(b, dir + 8 * k)) > 0) return pos + get<std::uint64_t>(b, dir + 8 * k);   // the first forest that has trees
    return pos;
}
}  // namespace

TEST_CASE("binary experts file loads to the same model as the text file") {
    Model t, b;
    REQUIRE(t.load(LOGDS_TEST_DATA "/experts_mini.txt") == LoadError::Ok);
    REQUIRE(b.load(LOGDS_TEST_DATA "/experts_mini.bin") == LoadError::Ok);   // Model::load takes either: the first 8 bytes say which
    REQUIRE(t.features == b.features); REQUIRE(t.special == b.special); REQUIRE(t.order == b.order); REQUIRE(t.list.size() == b.list.size()); REQUIRE(t.list.size() == 5);
    for (std::size_t i = 0; i < t.list.size(); ++i) {
        const auto &x = t.list[i], &y = b.list[i];
        CHECK(x.first == y.first); CHECK(x.second.rows == y.second.rows);
        CHECK(x.second.has_const_time == y.second.has_const_time); CHECK(x.second.const_time == y.second.const_time); CHECK(x.second.has_okconst == y.second.has_okconst); CHECK(x.second.okconst == y.second.okconst);
        CHECK(same(x.second.time, y.second.time)); CHECK(same(x.second.ok, y.second.ok));
    }
    std::vector<float> q(t.features.size(), 0.37f);   // and the predictions agree
    for (std::size_t i = 0; i < t.list.size(); ++i) { double m1 = 0, s1 = 0, m2 = 0, s2 = 0; t.list[i].second.time.predict(q.data(), m1, s1); b.list[i].second.time.predict(q.data(), m2, s2); CHECK(m1 == m2); CHECK(s1 == s2); }
    REQUIRE(b.find("star.dense|0") != nullptr); REQUIRE(b.find("ndvec|0") != nullptr); CHECK(b.find("star.dense|1") == nullptr);   // lookups by the numeric key
    CHECK(b.find("ndvec|0")->okconst == 0.0); CHECK(b.find("chain.pairwise|0")->has_okconst);                                 // the constant models survive
}

TEST_CASE("binary experts file: a corrupt or truncated file is a LoadError") {
    const std::string good = slurp(LOGDS_TEST_DATA "/experts_mini.bin"); REQUIRE(good.size() > 200);
    CHECK(load_bytes(good) == LoadError::Ok);
    for (const std::size_t cut : {std::size_t{8}, std::size_t{40}, std::size_t{64}, std::size_t{100}, good.size() / 2, good.size() - 8, good.size() - 1}) CHECK(load_bytes(good.substr(0, cut)) != LoadError::Ok);   // truncated anywhere
    { std::string s = good; put<std::uint32_t>(s, 12, 99); CHECK(load_bytes(s) == LoadError::BinaryVersion); }                      // another version
    { std::string s = good; put<std::uint32_t>(s, 8, 0x04030201u); CHECK(load_bytes(s) == LoadError::BinaryVersion); }              // another byte order
    { std::string s = good; put<std::uint64_t>(s, 16, good.size() + 8); CHECK(load_bytes(s) == LoadError::BadBinary); }              // the recorded size disagrees with the file
    { std::string s = good; put<std::uint64_t>(s, 32, 1ull << 40); CHECK(load_bytes(s) == LoadError::BadBinary); }                  // an absurd expert count must not allocate
    { std::string s = good; const auto f = first_forest(s); put<std::uint32_t>(s, f + 4, get<std::uint32_t>(s, f + 4) + 1); CHECK(load_bytes(s) == LoadError::BadBinary); }   // node count vs the directory's prefix sums
    { std::string s = good; const auto f = first_forest(s); const auto nt = get<std::uint32_t>(s, f), nn = get<std::uint32_t>(s, f + 4); REQUIRE(nt >= 1);
      const std::size_t pad_root = ((std::size_t{nt} * 4 + 7) & ~std::size_t{7}), feat_off = f + 8 + pad_root, left_off = feat_off + ((std::size_t{nn} * 2 + 7) & ~std::size_t{7}) + 2 * 8 * nn;
      put<std::int32_t>(s, left_off, 0);                                                                                                  // the first node's left child is itself: a walk would never end
      CHECK(load_bytes(s) == LoadError::BadBinary); }
    { std::string s = good; s[0] = 'X'; CHECK(load_bytes(s) == LoadError::NotExperts); }                                              // not the magic: read as text, which it is not
    Model m; CHECK(m.load("/nonexistent/experts.bin") == LoadError::CannotOpen);
}
