#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
namespace logds::AGREE::coo {
namespace {
std::uint64_t fnv(std::string_view s) { std::uint64_t h = 1469598103934665603ull; for (char c : s) { h ^= static_cast<unsigned char>(c); h *= 1099511628211ull; } return h; }
struct Table {
    logds::sync::Mutex mu;
    std::vector<std::unique_ptr<Equation>> eqs;     // stable addresses, append only
    std::vector<std::pair<std::uint64_t, const Equation*>> index;   // small: a model has a few dozen equations
};
Table& table() { static Table t; return t; }
bool same(const Equation& e, std::string_view s) { return e.text_len == s.size() && std::memcmp(e.text.data(), s.data(), s.size()) == 0; }
}  // namespace
const Equation* compile_equation(std::string_view text) {
    struct Slot { std::uint64_t h = 0; const Equation* e = nullptr; };
    thread_local std::array<Slot, 32> tl;   // per-thread direct-mapped front: no lock on a hit
    const std::uint64_t h = fnv(text);
    Slot& sl = tl[h & 31];
    if (sl.e && sl.h == h && same(*sl.e, text)) return sl.e;
    Table& t = table();
    logds::sync::Guard<logds::sync::Mutex> lk(t.mu);
    for (const auto& [hh, e] : t.index) if (hh == h && same(*e, text)) { sl = {h, e}; return e; }
    Equation E = parse_equation(text);
    if (!E.valid) return nullptr;
    E.id = static_cast<std::uint32_t>(t.eqs.size() + 1);
    t.eqs.push_back(std::make_unique<Equation>(E));
    const Equation* p = t.eqs.back().get();
    t.index.emplace_back(h, p);
    sl = {h, p};
    return p;
}
}  // namespace logds::AGREE::coo
