#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/canon.hpp"
#include <algorithm>
#include <list>
#include <mutex>
#include <numeric>
#include <cstdlib>
#include <cstdio>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"

namespace logds::AGREE::coo::canon {
namespace {
struct Entry { std::uint64_t hash = 0; std::size_t nnz = 0; std::vector<int> perm, src_order;   // src_order: stored loop order of the SOURCE when the gather was built (a planner may re-store the source in place: the gather is then stale)
    std::shared_ptr<Coo> view; std::shared_ptr<std::vector<std::uint32_t>> idx; };
thread_local std::list<Entry> g_cache;   // thread-local: the view's values are refreshed in place, which must not race with another thread's call
constexpr std::size_t kCacheMax = 8;
}  // namespace

Coo permuted(const Coo& s, const std::vector<int>& perm, std::vector<std::uint32_t>& src_index) {
    const std::size_t r = perm.size(), n = s.nnz();
    Dims nd(r); for (std::size_t a = 0; a < r; ++a) nd[a] = s.dims[static_cast<std::size_t>(perm[a])];
    std::vector<std::uint64_t> ostride(r, 1);   // original row-major strides
    for (std::size_t a = r; a-- > 1;) ostride[a - 1] = ostride[a] * static_cast<std::uint64_t>(s.dims[a]);
    std::vector<std::uint64_t> nstride(r, 1);   // strides of the permuted layout, indexed by ORIGINAL axis
    { std::vector<std::uint64_t> st(r, 1); for (std::size_t a = r; a-- > 1;) st[a - 1] = st[a] * static_cast<std::uint64_t>(nd[a]); for (std::size_t a = 0; a < r; ++a) nstride[static_cast<std::size_t>(perm[a])] = st[a]; }
    std::vector<std::pair<std::uint64_t, std::uint32_t>> kv(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t ok = s.original_key(i), nk = 0;
        for (std::size_t a = 0; a < r; ++a) { const std::uint64_t c = ok / ostride[a]; ok -= c * ostride[a]; nk += c * nstride[a]; }
        kv[i] = {nk, static_cast<std::uint32_t>(i)};
    }
    std::sort(kv.begin(), kv.end());
    std::vector<std::uint64_t> keys(n); std::vector<float> vals(n); src_index.resize(n);
    for (std::size_t i = 0; i < n; ++i) { keys[i] = kv[i].first; src_index[i] = kv[i].second; vals[i] = s.val[kv[i].second]; }
    return Coo::from_sorted_unique(std::move(nd), keys, vals);
}

bool canonicalise(const Equation& E, const std::vector<Arg>& args, Result& out) {
    if (!E.valid || E.nin != 2 || args.size() != 2 || E.has_repeat) return false;
    int si = -1;
    for (int k = 0; k < 2; ++k) if (args[static_cast<std::size_t>(k)].sparse) { if (si >= 0) return false; si = k; }
    if (si < 0) return false;
    const Arg& sa = args[static_cast<std::size_t>(si)]; const Arg& da = args[static_cast<std::size_t>(1 - si)];
    if (!da.dense || sa.derived || sa.ones || sa.nc_sparse) return false;
    const std::size_t r = sa.sparse->dims.size();
    if (r < 2 || r > 6) return false;
    auto lab = [&](int k) { std::string s; for (int a = 0; a < E.rank[static_cast<std::size_t>(k)]; ++a) s += E.chr[E.lab[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]]; return s; };
    std::string lo; for (int a = 0; a < E.nout; ++a) lo += E.chr[E.out[static_cast<std::size_t>(a)]];
    const std::string ls = lab(si), ld = lab(1 - si);
    if (ls.size() != r) return false;
    std::int64_t Bt, M, K, N;
    if (mkl::matricise_batched(ls, ld, lo, sa.sparse->dims, da.dense_dims, Bt, M, K, N)) return false;   // the forward kernels take it as written
    std::vector<int> perm(r); std::iota(perm.begin(), perm.end(), 0);
    bool found = false;
    do {
        std::string pl(r, ' '); Dims pd(r);
        for (std::size_t a = 0; a < r; ++a) { pl[a] = ls[static_cast<std::size_t>(perm[a])]; pd[a] = sa.sparse->dims[static_cast<std::size_t>(perm[a])]; }
        if (mkl::matricise_batched(pl, ld, lo, pd, da.dense_dims, Bt, M, K, N)) { found = true; break; }
    } while (std::next_permutation(perm.begin(), perm.end()));
    if (!found) return false;
    std::string pl(r, ' '); for (std::size_t a = 0; a < r; ++a) pl[a] = ls[static_cast<std::size_t>(perm[a])];
    const std::string text = si == 0 ? pl + "," + ld + "->" + lo : ld + "," + pl + "->" + lo;
    const Equation* E2 = compile_equation(text);
    if (!E2 || !E2->valid) return false;
    // the permuted view: sorted keys cached per (pattern, permutation); values re-gathered now
    const std::uint64_t h = sa.sparse->pattern_hash(); const std::size_t n = sa.sparse->nnz();
    const std::vector<int> sorder = sa.sparse->order();
    Entry* hit = nullptr;
    for (auto it = g_cache.begin(); it != g_cache.end(); ++it) if (it->hash == h && it->nnz == n && it->perm == perm && it->src_order == sorder) {
        if (it->view->reorders() != 0) { g_cache.erase(it); break; }   // a planner re-stored the view in another loop order: the cached gather no longer matches its entries
        hit = &*it; break;
    }
    if (!hit) {
        std::vector<std::uint32_t> idx; auto view = std::make_shared<Coo>(permuted(*sa.sparse, perm, idx));
        g_cache.push_front(Entry{h, n, perm, sorder, view, std::make_shared<std::vector<std::uint32_t>>(std::move(idx))});
        if (g_cache.size() > kCacheMax) g_cache.pop_back();
        hit = &g_cache.front();
    } else {
        { const std::uint32_t* ix = hit->idx->data(); float* dv = hit->view->val.data(); const float* sv = sa.sparse->val.data();
        for (std::size_t i = 0; i < n; ++i) dv[i] = sv[ix[i]]; }
    }
    out.eq = E2; out.args = args; out.hold = hit->view; out.perm = perm;
    out.args[static_cast<std::size_t>(si)].sparse = hit->view.get();
    out.args[static_cast<std::size_t>(si)].twin = nullptr;   // the dense twin has the ORIGINAL axis layout
    out.permute_ns = 12.0 * static_cast<double>(n);
    return true;
}

}  // namespace logds::AGREE::coo::canon
