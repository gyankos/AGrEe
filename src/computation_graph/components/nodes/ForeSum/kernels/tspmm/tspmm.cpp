#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <list>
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
std::list<std::shared_ptr<Pat>> g_cache;   // most recently used first, at most 8 patterns
std::shared_ptr<Pat> pattern(const Coo& S, const Shape& sh, bool need_csc) {
    const std::size_t nnz = S.nnz();
    const std::int64_t Bt = sh.Bt, R = sh.R, C = sh.C;
    const std::vector<int> ord = S.order();
    const std::uint64_t h = S.pattern_hash(), k0 = nnz ? S.key[0] : 0, km = nnz ? S.key[nnz / 2] : 0, k1 = nnz ? S.key[nnz - 1] : 0;
    std::shared_ptr<Pat> P;
    {
        logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
        for (auto it = g_cache.begin(); it != g_cache.end(); ++it)
            if ((*it)->hash == h && (*it)->nnz == nnz && (*it)->Bt == Bt && (*it)->R == R && (*it)->C == C && (*it)->ord == ord && (*it)->k0 == k0 && (*it)->km == km && (*it)->k1 == k1) { P = *it; g_cache.splice(g_cache.begin(), g_cache, it); break; }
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
    for (auto it = g_cache.begin(); it != g_cache.end(); ++it) if (it->get() == P.get()) { g_cache.splice(g_cache.begin(), g_cache, it); return P; }
    g_cache.push_front(P); if (g_cache.size() > 8) g_cache.pop_back();
    return P;
}
}  // namespace

bool shape(const std::string& eq, const std::vector<Arg>& args, Shape& sh) {
    const bool dbg = std::getenv("LOGDS_DEBUG_TSPMM") != nullptr;
#define TFAIL(n) do { if (dbg) std::fprintf(stderr, "tspmm shape fail %d\n", n); return false; } while (0)
    if (args.size() != 2) TFAIL(1);
    const auto arrow = eq.find("->"), comma = eq.find(',');
    if (arrow == std::string::npos || comma == std::string::npos) TFAIL(2);
    sh.si = args[0].sparse ? 0 : 1;
    const Arg& sa = args[static_cast<std::size_t>(sh.si)]; const Arg& da = args[static_cast<std::size_t>(1 - sh.si)];
    if (!sa.sparse || !da.dense || sa.derived || sa.ones || da.sparse) TFAIL(3);
    const std::string l0 = eq.substr(0, comma), l1 = eq.substr(comma + 1, arrow - comma - 1), lo = eq.substr(arrow + 2);
    const std::string ls = sh.si == 0 ? l0 : l1, ld = sh.si == 0 ? l1 : l0;
    if (ls.size() != sa.sparse->dims.size() || ld.size() != da.dense_dims.size()) TFAIL(5);
    auto in = [](const std::string& s, char c) { return s.find(c) != std::string::npos; };
    for (const std::string* s : {&ls, &ld, &lo}) for (std::size_t i = 0; i < s->size(); ++i) if (s->find((*s)[i]) != i) TFAIL(6);   // repeated labels
    std::string B, Rl, Cl, Nl;
    for (char c : ls) { if (in(ld, c) && in(lo, c)) B += c; else if (in(ld, c) && !in(lo, c)) Rl += c; else if (!in(ld, c) && in(lo, c)) Cl += c; else TFAIL(7); }
    for (char c : ld) if (!in(ls, c)) { if (in(lo, c)) Nl += c; else TFAIL(8); }
    if (Rl.empty() || Cl.empty() || Nl.empty()) TFAIL(9);
    if (ls != B + Rl + Cl || ld != B + Rl + Nl || lo != B + Cl + Nl) TFAIL(10);
    auto ext = [&](const std::string& labs, const std::string& in_s, const Dims& dims) { std::int64_t p = 1; for (char c : labs) p *= dims[in_s.find(c)]; return p; };
    sh.axB.clear(); sh.axR.clear(); sh.axC.clear();
    for (char c : B) sh.axB.push_back(static_cast<int>(ls.find(c)));
    for (char c : Rl) sh.axR.push_back(static_cast<int>(ls.find(c)));
    for (char c : Cl) sh.axC.push_back(static_cast<int>(ls.find(c)));
    sh.Bt = ext(B, ls, sa.sparse->dims); sh.R = ext(Rl, ls, sa.sparse->dims); sh.C = ext(Cl, ls, sa.sparse->dims); sh.N = ext(Nl, ld, da.dense_dims);
    for (char c : B + Rl) if (sa.sparse->dims[ls.find(c)] != da.dense_dims[ld.find(c)]) TFAIL(11);
    if (static_cast<std::uint64_t>(sh.Bt) * sh.R * sh.C >= (std::uint64_t{1} << 40) || static_cast<std::uint64_t>(sh.Bt) * sh.R >= (std::uint64_t{1} << 32) || static_cast<std::uint64_t>(sh.Bt) * sh.C >= (std::uint64_t{1} << 32)) TFAIL(12);   // 32-bit pattern indices
    sh.out_dims.clear();
    for (char c : lo) sh.out_dims.push_back(in(ls, c) ? sa.sparse->dims[ls.find(c)] : da.dense_dims[ld.find(c)]);
    return true;
}

bool run(const std::string& eq, const std::vector<Arg>& args, Kernel k, float* out) {
    Shape sh;
    if (!shape(eq, args, sh)) return false;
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
