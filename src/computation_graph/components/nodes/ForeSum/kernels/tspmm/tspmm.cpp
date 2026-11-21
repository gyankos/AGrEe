#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm_simd.hpp"
namespace logds::AGREE::coo::tspmm {
namespace {
struct Pat {
    std::uint64_t hash = 0, k0 = 0, km = 0, k1 = 0; std::size_t nnz = 0; std::int64_t Bt = 0, R = 0, C = 0; std::vector<int> ord;
    std::vector<std::uint32_t> perm;                 // sorted position -> stored index (empty: the stored order already groups the entries by batch)
    std::vector<std::uint32_t> grow, ccol;           // per entry in batch-grouped order: row of G, output column
    std::vector<std::size_t> bptr;                   // entries of batch b: bptr[b]..bptr[b+1]
    bool has_csc = false; std::vector<std::uint64_t> orow; std::vector<std::uint32_t> optr, cgrow, csrc;   // CSC (built on demand); csrc indexes the STORED values
};
logds::sync::Mutex g_mu;
std::vector<std::shared_ptr<Pat>> g_cache;   // at most 8 patterns, most recently used LAST
std::shared_ptr<Pat> pattern(const Coo& S, const Shape& sh, bool need_csc) {
    const std::size_t nnz = S.nnz();
    const std::int64_t Bt = sh.Bt, R = sh.R, C = sh.C;
    const std::vector<int> ord = S.order();
    const std::uint64_t h = S.pattern_hash(), k0 = nnz ? S.key[0] : 0, km = nnz ? S.key[nnz / 2] : 0, k1 = nnz ? S.key[nnz - 1] : 0;
    std::shared_ptr<Pat> P;
    {
        logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
        for (auto it = g_cache.begin(); it != g_cache.end(); ++it)
            if ((*it)->hash == h && (*it)->nnz == nnz && (*it)->Bt == Bt && (*it)->R == R && (*it)->C == C && (*it)->ord == ord && (*it)->k0 == k0 && (*it)->km == km && (*it)->k1 == k1) { P = *it; std::rotate(it, it + 1, g_cache.end()); break; }
    }
    if (P && (!need_csc || P->has_csc)) return P;
    if (!P) {
        P = std::make_shared<Pat>(); P->hash = h; P->nnz = nnz; P->Bt = Bt; P->R = R; P->C = C; P->ord = ord; P->k0 = k0; P->km = km; P->k1 = k1;
        const std::size_t rk = S.dims.size();
        std::vector<std::uint64_t> ext(rk), stride(rk);   // level extents / strides of the packed key
        for (std::size_t l = 0; l < rk; ++l) ext[l] = static_cast<std::uint64_t>(S.dims[static_cast<std::size_t>(ord[l])]);
        { std::uint64_t st = 1; for (std::size_t l = rk; l-- > 0;) { stride[l] = st; st *= ext[l]; } }
        std::vector<std::size_t> levelOfAxis(rk); for (std::size_t l = 0; l < rk; ++l) levelOfAxis[static_cast<std::size_t>(ord[l])] = l;
        auto group = [&](const std::vector<int>& ax, std::uint64_t key) { std::uint64_t v = 0; for (int a : ax) { const std::size_t l = levelOfAxis[static_cast<std::size_t>(a)]; v = v * static_cast<std::uint64_t>(S.dims[static_cast<std::size_t>(a)]) + (key / stride[l]) % ext[l]; } return v; };
        std::vector<std::uint32_t> g(nnz), cc(nnz), bb(nnz);
        bool grouped = true;
        for (std::size_t i = 0; i < nnz; ++i) {
            const std::uint64_t k = S.key[i], b = group(sh.axB, k), r = group(sh.axR, k), c = group(sh.axC, k);
            bb[i] = static_cast<std::uint32_t>(b); g[i] = static_cast<std::uint32_t>(b * static_cast<std::uint64_t>(R) + r); cc[i] = static_cast<std::uint32_t>(c);
            if (i && bb[i] < bb[i - 1]) grouped = false;
        }
        P->bptr.assign(static_cast<std::size_t>(Bt) + 1, 0);
        for (std::size_t i = 0; i < nnz; ++i) ++P->bptr[bb[i] + 1];
        for (std::size_t b = 0; b < static_cast<std::size_t>(Bt); ++b) P->bptr[b + 1] += P->bptr[b];
        if (grouped) { P->grow = std::move(g); P->ccol = std::move(cc); }
        else {   // stable counting sort by batch
            P->perm.resize(nnz); P->grow.resize(nnz); P->ccol.resize(nnz);
            std::vector<std::size_t> pos(P->bptr.begin(), P->bptr.end() - 1);
            for (std::size_t i = 0; i < nnz; ++i) { const std::size_t p = pos[bb[i]]++; P->perm[p] = static_cast<std::uint32_t>(i); P->grow[p] = g[i]; P->ccol[p] = cc[i]; }
        }
    }
    if (need_csc && !P->has_csc) {
        // counting sort of the entries by output row (b*C + c); stable, so the entries of a row stay in (b,r) order
        const std::size_t nrows = static_cast<std::size_t>(Bt * C);
        std::vector<std::uint32_t> cnt(nrows + 1, 0), batch_of(nnz);
        for (std::size_t b = 0; b < static_cast<std::size_t>(Bt); ++b) for (std::size_t i = P->bptr[b]; i < P->bptr[b + 1]; ++i) batch_of[i] = static_cast<std::uint32_t>(b);
        auto orow_of = [&](std::size_t i) { return static_cast<std::uint64_t>(batch_of[i]) * static_cast<std::uint64_t>(C) + P->ccol[i]; };
        for (std::size_t i = 0; i < nnz; ++i) ++cnt[orow_of(i) + 1];
        for (std::size_t j = 0; j < nrows; ++j) cnt[j + 1] += cnt[j];
        P->cgrow.resize(nnz); P->csrc.resize(nnz);
        std::vector<std::uint32_t> pos(cnt.begin(), cnt.end() - 1);
        for (std::size_t i = 0; i < nnz; ++i) { const std::uint32_t p = pos[orow_of(i)]++; P->cgrow[p] = P->grow[i]; P->csrc[p] = P->perm.empty() ? static_cast<std::uint32_t>(i) : P->perm[i]; }
        P->orow.clear(); P->optr.clear();
        for (std::size_t j = 0; j < nrows; ++j) if (cnt[j + 1] > cnt[j]) { P->orow.push_back(j); P->optr.push_back(cnt[j]); }
        P->optr.push_back(static_cast<std::uint32_t>(nnz));
        P->has_csc = true;
    }
    logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
    for (auto it = g_cache.begin(); it != g_cache.end(); ++it) if (it->get() == P.get()) { std::rotate(it, it + 1, g_cache.end()); return P; }
    g_cache.push_back(P); if (g_cache.size() > 8) g_cache.erase(g_cache.begin());
    return P;
}
}  // namespace

namespace {
std::size_t axis_of(const Equation& E, int k, int l) { for (int a = 0; a < E.rank[static_cast<std::size_t>(k)]; ++a) if (E.lab[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] == l) return static_cast<std::size_t>(a); return 0; }
struct LabSeq { std::array<std::uint8_t, kEqMaxRank> v{}; int n = 0; void add(int l) { v[static_cast<std::size_t>(n++)] = static_cast<std::uint8_t>(l); } };
bool same(const LabSeq& a, const LabSeq& b) { if (a.n != b.n) return false; for (int i = 0; i < a.n; ++i) if (a.v[static_cast<std::size_t>(i)] != b.v[static_cast<std::size_t>(i)]) return false; return true; }
}  // namespace
// S[B R C] x G[B R N] -> O[B C N] (R contracted): the label classes and their axis order come from the compiled equation; the checks below are the former string comparisons as integer sequences
bool shape(const Equation& E, const std::vector<Arg>& args, Shape& sh) {
    static const bool dbg = std::getenv("LOGDS_DEBUG_TSPMM") != nullptr;   // read once
#define TFAIL(n) do { if (dbg) std::fprintf(stderr, "tspmm shape fail %d\n", n); return false; } while (0)
    if (args.size() != 2 || !E.valid || E.nin != 2) TFAIL(1);
    sh.si = args[0].sparse ? 0 : 1; const int di = 1 - sh.si; const auto S_ = static_cast<std::size_t>(sh.si), D_ = static_cast<std::size_t>(di);
    const Arg& sa = args[S_]; const Arg& da = args[D_];
    if (!sa.sparse || !da.dense || sa.derived || sa.ones || da.sparse) TFAIL(3);
    if (E.rank[S_] != sa.sparse->dims.size() || E.rank[D_] != da.dense_dims.size()) TFAIL(5);
    if (E.has_repeat) TFAIL(6);   // repeated labels
    LabSeq B, R, C, N, sB, sR, sC, dB, dR, dN, oB, oC, oN;
    int last = 0;
    for (int a = 0; a < E.rank[S_]; ++a) {
        const int l = E.lab[S_][static_cast<std::size_t>(a)]; const bool in_d = E.in(di, l), kept = E.kept(l);
        int c; if (in_d && kept) { c = 0; B.add(l); } else if (in_d) { c = 1; R.add(l); } else if (kept) { c = 2; C.add(l); } else TFAIL(7);
        if (c < last) TFAIL(10);   // S must be B | R | C
        last = c;
    }
    for (int a = 0; a < E.rank[D_]; ++a) { const int l = E.lab[D_][static_cast<std::size_t>(a)]; if (!E.in(sh.si, l)) { if (E.kept(l)) N.add(l); else TFAIL(8); } }
    if (R.n == 0 || C.n == 0 || N.n == 0) TFAIL(9);
    last = 0;   // D must be B | R | N with B, R in S's order
    for (int a = 0; a < E.rank[D_]; ++a) {
        const int l = E.lab[D_][static_cast<std::size_t>(a)]; int c;
        if (!E.in(sh.si, l)) { c = 2; dN.add(l); } else if (E.kept(l)) { c = 0; dB.add(l); } else { c = 1; dR.add(l); }
        if (c < last) TFAIL(10);
        last = c;
    }
    if (!same(B, dB) || !same(R, dR) || !same(N, dN)) TFAIL(10);
    last = 0;   // O must be B | C | N with B, C in S's order and N in D's order
    for (int a = 0; a < E.nout; ++a) {
        const int l = E.out[static_cast<std::size_t>(a)]; int c;
        if (E.in(sh.si, l) && E.in(di, l)) { c = 0; oB.add(l); } else if (E.in(sh.si, l)) { c = 1; oC.add(l); } else { c = 2; oN.add(l); }
        if (c < last) TFAIL(10);
        last = c;
    }
    if (!same(B, oB) || !same(C, oC) || !same(N, oN)) TFAIL(10);
    const auto ext = [&](const LabSeq& L, int k, const Dims& dims) { std::int64_t p = 1; for (int i = 0; i < L.n; ++i) p *= dims[axis_of(E, k, L.v[static_cast<std::size_t>(i)])]; return p; };
    sh.axB.clear(); sh.axR.clear(); sh.axC.clear();
    for (int i = 0; i < B.n; ++i) sh.axB.push_back(static_cast<int>(axis_of(E, sh.si, B.v[static_cast<std::size_t>(i)])));
    for (int i = 0; i < R.n; ++i) sh.axR.push_back(static_cast<int>(axis_of(E, sh.si, R.v[static_cast<std::size_t>(i)])));
    for (int i = 0; i < C.n; ++i) sh.axC.push_back(static_cast<int>(axis_of(E, sh.si, C.v[static_cast<std::size_t>(i)])));
    sh.Bt = ext(B, sh.si, sa.sparse->dims); sh.R = ext(R, sh.si, sa.sparse->dims); sh.C = ext(C, sh.si, sa.sparse->dims); sh.N = ext(N, di, da.dense_dims);
    for (const LabSeq* L : {&B, &R}) for (int i = 0; i < L->n; ++i) { const int l = L->v[static_cast<std::size_t>(i)]; if (sa.sparse->dims[axis_of(E, sh.si, l)] != da.dense_dims[axis_of(E, di, l)]) TFAIL(11); }
    if (static_cast<std::uint64_t>(sh.Bt) * sh.R * sh.C >= (std::uint64_t{1} << 40) || static_cast<std::uint64_t>(sh.Bt) * sh.R >= (std::uint64_t{1} << 32) || static_cast<std::uint64_t>(sh.Bt) * sh.C >= (std::uint64_t{1} << 32)) TFAIL(12);   // 32-bit pattern indices
    sh.out_dims.clear();
    for (int a = 0; a < E.nout; ++a) { const int l = E.out[static_cast<std::size_t>(a)]; sh.out_dims.push_back(E.in(sh.si, l) ? sa.sparse->dims[axis_of(E, sh.si, l)] : da.dense_dims[axis_of(E, di, l)]); }
    return true;
#undef TFAIL
}

bool run(const Equation& E, const std::vector<Arg>& args, Kernel k, float* out) {
    Shape sh;
    if (!shape(E, args, sh)) return false;
    const Coo& S = *args[static_cast<std::size_t>(sh.si)].sparse; const float* G = args[static_cast<std::size_t>(1 - sh.si)].dense;
    const std::size_t N = static_cast<std::size_t>(sh.N), C = static_cast<std::size_t>(sh.C);
    if (S.nnz() == 0) return true;
    auto P = pattern(S, sh, k == Kernel::Csc);
    if (k == Kernel::L1Workspace) {
        thread_local std::vector<float> W; if (W.size() < C * N) W.assign(C * N, 0.f);
        const float* v = S.val.data();
        thread_local std::vector<float> vb;
        if (!P->perm.empty()) { if (vb.size() < S.nnz()) vb.resize(S.nnz()); for (std::size_t p = 0; p < S.nnz(); ++p) vb[p] = S.val[P->perm[p]]; v = vb.data(); }
        tspmm_simd::l1_workspace(P->grow.data(), P->ccol.data(), v, P->bptr.data(), static_cast<std::size_t>(sh.Bt), G, N, C, W.data(), out);
    } else {
        tspmm_simd::csc(P->orow.data(), P->optr.data(), P->orow.size(), P->cgrow.data(), P->csrc.data(), S.val.data(), G, N, out);
    }
    return true;
}
}  // namespace logds::AGREE::coo::tspmm
