// dump_applicability - for every registered route, the declared canonical equations (EqId) on which its probe accepts SOME operand binding (every sparse / dense assignment of the operands, two size scales,
// with and without the dense twin of a sparse operand). Output: "<route>\t<EqId>,<EqId>..." (empty list = accepts none of them: only undeclared structures). Used to write the exact `equations` of the
// algorithms (an exact declaration must contain this set; tests/test_route_index.cpp enforces the necessary condition) and to find stale declarations.
#include <cstdio>
#include <set>
#include <string>
#include <vector>
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation_ids.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
using namespace logds::AGREE::coo;
namespace R = logds::AGREE::coo::routes;
namespace {
struct Args { std::vector<std::vector<float>> data; std::vector<Coo> sp; std::vector<Arg> a; };
Args make(const Equation& E, unsigned sparse, int scale, bool twin) {
    Args r; r.data.resize(E.nin); r.sp.reserve(E.nin); r.a.resize(E.nin);
    for (std::size_t k = 0; k < E.nin; ++k) {
        Dims d; std::size_t n = 1; for (int x = 0; x < E.rank[k]; ++x) { const std::int64_t e = (2 + E.lab[k][static_cast<std::size_t>(x)] % 3) * scale; d.push_back(e); n *= static_cast<std::size_t>(e); }
        r.data[k].assign(n, 1.f); const bool s = (sparse >> k) & 1u; if (s) for (std::size_t i = 0; i < n; ++i) if (i % 7) r.data[k][i] = 0.f;   // ~14 % dense
        r.a[k].dense_dims = d;
        if (s) { r.sp.push_back(Coo::from_dense(r.data[k].data(), d)); r.a[k].sparse = &r.sp.back(); if (twin) r.a[k].twin = r.data[k].data(); } else r.a[k].dense = r.data[k].data();
    }
    return r;
}
}  // namespace
int main() {
    R::ensure_builtin_routes();
    const auto& order = R::route_order();
    std::vector<std::set<std::uint32_t>> acc(order.size());
    for (std::uint32_t c = 1; c <= kEqDeclared; ++c) {
        const Equation E = eq_of(static_cast<EqId>(c)); const Equation* I = compile_equation(std::string_view(E.text.data(), E.text_len)); if (!I) continue;
        for (int scale : {1, 6}) for (bool twin : {true, false}) for (unsigned sp = 0; sp < (1u << I->nin); ++sp) {
            Args g = make(*I, sp, scale, twin);
            for (std::uint32_t i = 0; i < order.size(); ++i) { const R::Route& r = *order[i]; if (!r.probe) continue; R::Feat f; bool ok = false; try { ok = r.probe(*I, g.a, f); } catch (...) {} if (ok) acc[i].insert(c); }
        }
    }
    for (std::uint32_t i = 0; i < order.size(); ++i) {
        std::string s; for (std::uint32_t c : acc[i]) { if (!s.empty()) s += ','; s += std::string(magic_enum::enum_name(static_cast<EqId>(c))); }
        std::printf("%s\t%s\n", order[i]->name.c_str(), s.c_str());
    }
}
