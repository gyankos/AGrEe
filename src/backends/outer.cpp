#include "logds/AGREE/backends/outer.hpp"
#include <algorithm>
namespace logds::AGREE::coo {
namespace outer {
namespace {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define LOGDS_CLONES3 __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define LOGDS_CLONES3
#endif
// one output row: nB entries from the fixed (ka, va) and the vector (kb, vb)
LOGDS_CLONES3 void emit_row(std::uint64_t* __restrict__ ok, float* __restrict__ ov, const std::uint64_t* __restrict__ kb, const float* __restrict__ vb, std::size_t nB, std::uint64_t base, float va) {
    for (std::size_t j = 0; j < nB; ++j) { ok[j] = base + kb[j]; ov[j] = va * vb[j]; }
}
}  // namespace
bool product(const Coo& A, const Coo& B, Coo& out, const Dims& odims) {
    std::vector<int> ia(A.dims.size()), ib(B.dims.size());
    for (std::size_t l = 0; l < ia.size(); ++l) ia[l] = static_cast<int>(l);
    for (std::size_t l = 0; l < ib.size(); ++l) ib[l] = static_cast<int>(l);
    A.reorder(ia); B.reorder(ib);
    const std::size_t nA = A.nnz(), nB = B.nnz();
    if (nA != 0 && nB > (std::size_t{1} << 62) / nA) return false;
    const std::uint64_t NB = B.numel();
    out = Coo::uninitialised(odims, nA * nB);
    std::uint64_t* ok = out.key.data(); float* ov = out.val.data();
    for (std::size_t i = 0; i < nA; ++i) emit_row(ok + i * nB, ov + i * nB, B.key.data(), B.val.data(), nB, A.key[i] * NB, A.val[i]);
    return true;
}
}  // namespace outer
bool einsum_outer(const Equation& E, const std::vector<Arg>& args, Coo& out) {
    if (!E.valid || E.nin != 2 || args.size() != 2 || E.has_repeat) return false;
    for (const Arg& a : args) if (!a.sparse || a.derived || a.ones || a.nc_sparse) return false;
    if (E.in_mask[0] & E.in_mask[1]) return false;                    // a shared label: a contraction, not an outer product
    if (E.out_mask != (E.in_mask[0] | E.in_mask[1])) return false;    // every label is kept (no private sum)
    const Coo& A = *args[0].sparse; const Coo& B = *args[1].sparse;
    // output order: A's labels then B's  (or B's then A's: the roles swap)
    auto matches = [&](int first, int second) {
        int o = 0;
        for (int a = 0; a < E.rank[static_cast<std::size_t>(first)]; ++a) if (o >= E.nout || E.out[static_cast<std::size_t>(o++)] != E.lab[static_cast<std::size_t>(first)][static_cast<std::size_t>(a)]) return false;
        for (int a = 0; a < E.rank[static_cast<std::size_t>(second)]; ++a) if (o >= E.nout || E.out[static_cast<std::size_t>(o++)] != E.lab[static_cast<std::size_t>(second)][static_cast<std::size_t>(a)]) return false;
        return o == E.nout;
    };
    const bool ab = matches(0, 1), ba = matches(1, 0);
    if (!ab && !ba) return false;
    Dims od;
    for (int i = 0; i < E.nout; ++i) { const int l = E.out[static_cast<std::size_t>(i)]; bool found = false; for (int k = 0; k < 2 && !found; ++k) for (int a = 0; a < E.rank[static_cast<std::size_t>(k)]; ++a) if (E.lab[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] == l) { od.push_back((k == 0 ? A : B).dims[static_cast<std::size_t>(a)]); found = true; break; } }
    return ab ? outer::product(A, B, out, od) : outer::product(B, A, out, od);
}
}  // namespace logds::AGREE::coo
