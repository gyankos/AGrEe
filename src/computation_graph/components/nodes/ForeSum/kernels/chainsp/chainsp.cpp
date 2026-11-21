#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/chainsp/chainsp.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <array>
#include <bit>
#include <span>
#include <memory>
#include <mutex>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense_einsum.hpp"
namespace logds::AGREE::coo::chainsp {
namespace {
// Labels are the compiled equation's label ids; a label list is an ordered array of ids plus its bit mask. Nothing here builds or compares text.
struct Labs {
    std::array<std::uint8_t, kEqMaxLabels> v{}; std::uint8_t n = 0; std::uint64_t mask = 0;
    void add(int l) { v[n++] = static_cast<std::uint8_t>(l); mask |= std::uint64_t{1} << l; }
    bool has(int l) const { return (mask >> l) & 1u; }
    bool operator==(const Labs& o) const { if (n != o.n) return false; for (int i = 0; i < n; ++i) if (v[static_cast<std::size_t>(i)] != o.v[static_cast<std::size_t>(i)]) return false; return true; }
    LabelList list() const { return {v.data(), n}; }
};
Labs labs_in(const Equation& E, std::size_t k) { Labs L; for (int a = 0; a < E.rank[k]; ++a) L.add(E.lab[k][static_cast<std::size_t>(a)]); return L; }
Labs labs_out(const Equation& E) { Labs L; for (int a = 0; a < E.nout; ++a) L.add(E.out[static_cast<std::size_t>(a)]); return L; }
Labs concat(const Labs& a, const Labs& b) { Labs L = a; for (int i = 0; i < b.n; ++i) L.v[L.n++] = b.v[static_cast<std::size_t>(i)]; L.mask |= b.mask; return L; }   // callers guarantee disjoint
struct Ext { std::array<std::int64_t, kEqMaxLabels> e{}; std::uint64_t def = 0; std::int64_t operator[](int l) const { return e[static_cast<std::size_t>(l)]; } };
// extents of every label; false on a mismatch
bool extents(const Equation& E, const std::vector<Arg>& a, int si, Ext& ext) {
    for (std::size_t k = 0; k < E.nin; ++k) {
        const Dims& d = static_cast<int>(k) == si ? a[k].sparse->dims : a[k].dense_dims;
        if (d.size() != E.rank[k]) return false;
        for (std::size_t x = 0; x < d.size(); ++x) {
            const int l = E.lab[k][x];
            if ((ext.def >> l) & 1u) { if (ext.e[static_cast<std::size_t>(l)] != d[x]) return false; }
            else { ext.def |= std::uint64_t{1} << l; ext.e[static_cast<std::size_t>(l)] = d[x]; }
        }
    }
    return true;
}
double flops_of(std::uint64_t mask, const Ext& ext) { double f = 1; for (; mask; mask &= mask - 1) f *= static_cast<double>(ext[std::countr_zero(mask)]); return f; }
// the labels of every operand but `skip1`, `skip2`, in order of first appearance
Labs uniq_ops(const Equation& E, int skip1, int skip2) { Labs u; for (std::size_t k = 0; k < E.nin; ++k) { if (static_cast<int>(k) == skip1 || static_cast<int>(k) == skip2) continue; for (int a = 0; a < E.rank[k]; ++a) { const int l = E.lab[k][static_cast<std::size_t>(a)]; if (!u.has(l)) u.add(l); } } return u; }
struct Costs { double dense = 0, sparse = 0; };
// labels the pair output must keep: in the global output or in an operand outside the pair
Labs kept_labels(const Equation& E, std::size_t si, int j) {
    Labs kp;
    auto want = [&](int c) { if (E.kept(c)) return true; for (std::size_t k = 0; k < E.nin; ++k) if (k != si && static_cast<int>(k) != j && E.in(static_cast<int>(k), c)) return true; return false; };
    for (int a = 0; a < E.rank[si]; ++a) { const int c = E.lab[si][static_cast<std::size_t>(a)]; if (want(c) && !kp.has(c)) kp.add(c); }
    if (j >= 0) for (int a = 0; a < E.rank[static_cast<std::size_t>(j)]; ++a) { const int c = E.lab[static_cast<std::size_t>(j)][static_cast<std::size_t>(a)]; if (want(c) && !kp.has(c)) kp.add(c); }
    return kp;
}
Costs cost_of(const Equation& E, std::size_t si, int first, double nnz, const Ext& ext) {
    Costs c;
    const std::uint64_t ms = E.in_mask[si];
    if (first < 0) {   // dense-first
        const Labs u = uniq_ops(E, static_cast<int>(si), -1);
        const std::uint64_t t = u.mask & (ms | E.out_mask);
        c.dense = flops_of(u.mask, ext);                                   // one multiway contraction (upper bound)
        c.sparse = nnz * flops_of(t & ~ms, ext);
    } else {
        const std::uint64_t dj = E.in_mask[static_cast<std::size_t>(first)];
        c.sparse = nnz * flops_of(dj & ~ms, ext);
        std::uint64_t rest = kept_labels(E, si, first).mask;
        for (std::size_t k = 0; k < E.nin; ++k) if (k != si && static_cast<int>(k) != first) rest |= E.in_mask[k];
        c.dense = E.nin > 2 ? flops_of(rest, ext) : 0.0;
    }
    return c;
}
struct Item { Labs labels; NdVec v; };
bool contract(const Equation& parent, std::span<const LabelList> ins, const Labs& out, const std::vector<NdVec>& ops, NdVec& r) {
    Equation R; if (!derive_equation(parent, ins, out.list(), R)) return false;
    r = dense_einsum(R, ops); return true;
}
bool reshape_to(const Equation& E, const Item& it, const Labs& target, NdVec& r) {   // reduce / permute a dense item to `target` labels (target subset of item labels)
    if (it.labels == target) { r = it.v; return true; }
    const LabelList one[1] = {it.labels.list()}; return contract(E, one, target, {it.v}, r);
}
struct Offs { std::uint64_t key = 0; std::vector<std::uint64_t> ob, tb; };
logds::sync::Mutex g_mu; std::vector<std::shared_ptr<Offs>> g_cache;   // at most 4, most recently used LAST
std::uint64_t mixh(std::uint64_t h, std::uint64_t v) { return (h ^ v) * 0x100000001B3ull; }
// out[ob(e) + f] += v_e * T[tb(e) + f],  f over the contiguous free block
void spair(const Coo& S, const Labs& sl, const float* T, const Labs& tl_shared, std::int64_t F, const Ext& ext, const Labs& s_kept, float* out) {
    // strides: output (labels = s_kept then t_only), T (shared labels in `tl_shared` order, then the free block of F floats); 0 = the label is not on that side
    const std::size_t R = sl.n, nnz = S.nnz();
    std::array<std::uint64_t, kEqMaxLabels> ostride{}, tstride{};
    { std::uint64_t st = static_cast<std::uint64_t>(F); for (std::size_t x = s_kept.n; x-- > 0;) { const int l = s_kept.v[x]; ostride[static_cast<std::size_t>(l)] = st; st *= static_cast<std::uint64_t>(ext[l]); } }
    { std::uint64_t st = static_cast<std::uint64_t>(F); for (std::size_t x = tl_shared.n; x-- > 0;) { const int l = tl_shared.v[x]; tstride[static_cast<std::size_t>(l)] = st; st *= static_cast<std::uint64_t>(ext[l]); } }
    std::uint64_t key = 0xcbf29ce484222325ull; key = mixh(key, S.pattern_hash()); key = mixh(key, nnz); key = mixh(key, S.reorders());
    for (int lv : S.order()) key = mixh(key, static_cast<std::uint64_t>(lv + 1));
    for (std::size_t x = 0; x < R; ++x) { const std::size_t l = sl.v[x]; key = mixh(key, l); key = mixh(key, ostride[l]); key = mixh(key, tstride[l]); }
    std::shared_ptr<Offs> of;
    { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); for (auto it = g_cache.begin(); it != g_cache.end(); ++it) if ((*it)->key == key && (*it)->ob.size() == nnz) { of = *it; std::rotate(it, it + 1, g_cache.end()); break; } }
    if (!of) {
        of = std::make_shared<Offs>(); of->key = key; of->ob.resize(nnz); of->tb.resize(nnz);
        std::vector<std::uint64_t> os(R, 0), ts(R, 0);
        for (std::size_t x = 0; x < R; ++x) { os[x] = ostride[sl.v[x]]; ts[x] = tstride[sl.v[x]]; }
        for (std::size_t e = 0; e < nnz; ++e) {
            std::uint64_t k = S.original_key(e), ob = 0, tb = 0;
            for (std::size_t x = R; x-- > 0;) { const std::uint64_t c = k % static_cast<std::uint64_t>(S.dims[x]); k /= static_cast<std::uint64_t>(S.dims[x]); ob += c * os[x]; tb += c * ts[x]; }
            of->ob[e] = ob; of->tb[e] = tb;
        }
        logds::sync::Guard<logds::sync::Mutex> lk(g_mu); g_cache.push_back(of); if (g_cache.size() > 4) g_cache.erase(g_cache.begin());
    }
    const std::uint64_t* ob = of->ob.data(); const std::uint64_t* tb = of->tb.data(); const float* v = S.val.data(); const std::size_t Fz = static_cast<std::size_t>(F);
    for (std::size_t e = 0; e < nnz; ++e) {
        const float x = v[e]; float* __restrict o = out + ob[e]; const float* __restrict t = T + tb[e];
        for (std::size_t f = 0; f < Fz; ++f) o[f] += x * t[f];
    }
}
// S x T -> dense item with labels (s_kept + t_only). `t` has labels (shared in S-axis order, then t_only).
bool sparse_pair(const Equation& E, const Coo& S, const Labs& sl, const Item& t, const Labs& keep, const Ext& ext, Item& res) {
    Labs shared, t_only, s_kept;
    for (int x = 0; x < sl.n; ++x) { const int c = sl.v[static_cast<std::size_t>(x)]; if (t.labels.has(c)) shared.add(c); }          // shared labels in the sparse operand's axis order
    for (int x = 0; x < t.labels.n; ++x) { const int c = t.labels.v[static_cast<std::size_t>(x)]; if (!sl.has(c)) t_only.add(c); }   // the dense operand's free labels (all kept: the caller reduced the rest)
    for (int x = 0; x < sl.n; ++x) { const int c = sl.v[static_cast<std::size_t>(x)]; if (keep.has(c)) s_kept.add(c); }                // kept sparse labels (a shared label that is kept is a batch label: it indexes the output too)
    // T must be laid out [shared (S order) | t_only]; keep t_only in its order
    const Labs want = concat(shared, t_only);
    NdVec tv; if (!reshape_to(E, t, want, tv)) return false;
    std::int64_t F = 1; for (int x = 0; x < t_only.n; ++x) F *= ext[t_only.v[static_cast<std::size_t>(x)]];
    std::int64_t outn = F; for (int x = 0; x < s_kept.n; ++x) outn *= ext[s_kept.v[static_cast<std::size_t>(x)]];
    NdVec o(IntShape{outn}, 0.f);   // zeroed
    spair(S, sl, tv.values().data(), shared, F, ext, s_kept, o.values().data());
    res.labels = concat(s_kept, t_only);
    IntShape shp; for (int x = 0; x < res.labels.n; ++x) shp.push_back(ext[res.labels.v[static_cast<std::size_t>(x)]]);
    res.v = NdVec(shp, o.values());
    return true;
}
}  // namespace

bool plan(const Equation& E, const std::vector<Arg>& a, Plan& pl) {
    if (!E.valid || E.has_repeat || E.nin < 3 || E.nin != a.size()) return false;
    int si = -1;
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (a[k].sparse) { if (si >= 0 || a[k].ones || a[k].derived || a[k].nc_sparse) return false; si = static_cast<int>(k); }
        else if (!a[k].dense) return false;
    }
    if (si < 0) return false;
    Ext ext; if (!extents(E, a, si, ext)) return false;
    const double nnz = static_cast<double>(a[static_cast<std::size_t>(si)].sparse->nnz());
    double best = std::numeric_limits<double>::infinity(); Costs bc; int bf = -2;
    for (int first = -1; first < static_cast<int>(E.nin); ++first) {
        if (first == si) continue;
        const Costs c = cost_of(E, static_cast<std::size_t>(si), first, nnz, ext); const double ns = 0.03 * c.dense + 0.3 * c.sparse;
        if (ns < best) { best = ns; bc = c; bf = first; }
    }
    pl.ok = bf != -2; pl.si = si; pl.first = bf; pl.dense_flops = bc.dense; pl.sparse_flops = bc.sparse; pl.est_ns = best;
    pl.out_dims.clear(); for (int q = 0; q < E.nout; ++q) pl.out_dims.push_back(ext[E.out[static_cast<std::size_t>(q)]]);
    return pl.ok;
}

bool run(const Equation& E, const std::vector<Arg>& a, const Plan& pl, FloatBuf& out) {
    if (!E.valid || E.has_repeat || !pl.ok || E.nin != a.size()) return false;
    const std::size_t si = static_cast<std::size_t>(pl.si);
    Ext ext; if (!extents(E, a, pl.si, ext)) return false;
    const Coo& S = *a[si].sparse; const Labs sl = labs_in(E, si), olab = labs_out(E);
    auto dense_item = [&](std::size_t k) { IntShape sh(a[k].dense_dims.begin(), a[k].dense_dims.end()); std::size_t n = 1; for (auto d : sh) n *= static_cast<std::size_t>(d); return Item{labs_in(E, k), NdVec(sh, FloatBuf::view(a[k].dense, n, nullptr))}; };
    Item res;
    if (pl.first < 0) {   // dense-first: T over the labels the sparse operand and the output need
        std::vector<Item> d; for (std::size_t k = 0; k < a.size(); ++k) if (k != si) d.push_back(dense_item(k));
        Labs tl; { const Labs u = uniq_ops(E, static_cast<int>(si), -1); for (int x = 0; x < u.n; ++x) { const int c = u.v[static_cast<std::size_t>(x)]; if (sl.has(c) || olab.has(c)) tl.add(c); } }
        std::array<LabelList, kEqMaxOps> ins; std::vector<NdVec> ops; for (std::size_t q = 0; q < d.size(); ++q) { ins[q] = d[q].labels.list(); ops.push_back(d[q].v); }
        Item t{tl, {}}; if (!contract(E, std::span<const LabelList>(ins.data(), d.size()), tl, ops, t.v)) return false;
        if (!sparse_pair(E, S, sl, t, olab, ext, res)) return false;
    } else {              // sparse-first with dense operand `first`
        const std::size_t j = static_cast<std::size_t>(pl.first);
        const Labs kp = kept_labels(E, si, pl.first);
        Item dj = dense_item(j);
        Labs need; for (int x = 0; x < dj.labels.n; ++x) { const int c = dj.labels.v[static_cast<std::size_t>(x)]; if (sl.has(c) || kp.has(c)) need.add(c); }      // reduce dj to what the pair needs
        Item t{need, {}}; if (!reshape_to(E, dj, need, t.v)) return false;
        Item u; if (!sparse_pair(E, S, sl, t, kp, ext, u)) return false;
        std::vector<NdVec> ops{u.v}; std::array<LabelList, kEqMaxOps> ins; std::size_t n = 0; ins[n++] = u.labels.list();
        std::vector<Item> keep_alive; keep_alive.reserve(a.size());
        for (std::size_t k = 0; k < a.size(); ++k) if (k != si && k != j) { keep_alive.push_back(dense_item(k)); ins[n++] = keep_alive.back().labels.list(); ops.push_back(keep_alive.back().v); }
        if (ops.size() == 1) res = Item{u.labels, u.v};
        else { res.labels = olab; if (!contract(E, std::span<const LabelList>(ins.data(), n), olab, ops, res.v)) return false; }
    }
    NdVec fin; if (!reshape_to(E, res, olab, fin)) return false;
    out = fin.values(); return true;
}
}  // namespace logds::AGREE::coo::chainsp
