#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/chainsp/chainsp.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
namespace logds::AGREE::coo::chainsp {
namespace {
struct Parsed { std::vector<std::string> in; std::string out; bool ok = false; };
Parsed parse(const std::string& eq) {
    Parsed p; const auto arrow = eq.find("->"); if (arrow == std::string::npos) return p;
    p.out = eq.substr(arrow + 2); for (char& c : p.out) (void)c;
    std::string cur; for (char c : eq.substr(0, arrow)) { if (c == ',') { p.in.push_back(cur); cur.clear(); } else if (c != ' ') cur += c; }
    p.in.push_back(cur); p.ok = true; return p;
}
bool has(const std::string& s, char c) { return s.find(c) != std::string::npos; }
bool distinct(const std::string& s) { for (std::size_t i = 0; i < s.size(); ++i) if (s.find(s[i]) != i) return false; return true; }
// extents of every label; false on a mismatch
bool extents(const Parsed& P, const std::vector<Arg>& a, int si, std::map<char, std::int64_t>& ext) {
    for (std::size_t k = 0; k < P.in.size(); ++k) {
        const Dims& d = static_cast<int>(k) == si ? a[k].sparse->dims : a[k].dense_dims;
        if (d.size() != P.in[k].size()) return false;
        for (std::size_t x = 0; x < d.size(); ++x) { auto [it, ins] = ext.emplace(P.in[k][x], d[x]); if (!ins && it->second != d[x]) return false; }
    }
    return true;
}
double flops_of(const std::string& labels, const std::map<char, std::int64_t>& ext) { double f = 1; for (char c : labels) f *= static_cast<double>(ext.at(c)); return f; }
std::string uniq(const std::vector<std::string>& v) { std::string u; for (const auto& s : v) for (char c : s) if (!has(u, c)) u += c; return u; }
struct Costs { double dense = 0, sparse = 0; };
// labels the pair output must keep: in the global output or in an operand outside the pair
std::string kept_labels(const Parsed& P, std::size_t si, int j) {
    std::string kp;
    auto want = [&](char c) { if (has(P.out, c)) return true; for (std::size_t k = 0; k < P.in.size(); ++k) if (k != si && static_cast<int>(k) != j && has(P.in[k], c)) return true; return false; };
    for (char c : P.in[si]) if (want(c) && !has(kp, c)) kp += c;
    if (j >= 0) for (char c : P.in[static_cast<std::size_t>(j)]) if (want(c) && !has(kp, c)) kp += c;
    return kp;
}
// the pair product: free labels of the sparse operand first (its axis order), then the dense operand's own labels (its order)
struct PairLabels { std::string s_kept, t_only, shared_all; };
Costs cost_of(const Parsed& P, std::size_t si, int first, double nnz, const std::map<char, std::int64_t>& ext) {
    Costs c;
    const std::size_t K = P.in.size();
    if (first < 0) {   // dense-first
        std::vector<std::string> d; for (std::size_t k = 0; k < K; ++k) if (k != si) d.push_back(P.in[k]);
        std::string t; for (char ch : uniq(d)) if (has(P.in[si], ch) || has(P.out, ch)) t += ch;
        c.dense = flops_of(uniq(d), ext);                                  // one multiway contraction (upper bound)
        double F = 1; for (char ch : t) if (!has(P.in[si], ch)) F *= static_cast<double>(ext.at(ch));
        c.sparse = nnz * F;
    } else {
        const std::string& dj = P.in[static_cast<std::size_t>(first)];
        double F = 1; for (char ch : dj) if (!has(P.in[si], ch)) F *= static_cast<double>(ext.at(ch));
        c.sparse = nnz * F;
        const std::string kp = kept_labels(P, si, first);
        std::vector<std::string> rest{kp}; for (std::size_t k = 0; k < K; ++k) if (k != si && static_cast<int>(k) != first) rest.push_back(P.in[k]);
        c.dense = rest.size() > 1 ? flops_of(uniq(rest), ext) : 0.0;
    }
    return c;
}
struct Item { std::string labels; NdVec v; };
// reduce / permute a dense item to `target` labels (target subset of item labels)
NdVec reshape_to(const Item& it, const std::string& target) {
    if (it.labels == target) return it.v;
    return NdVec::einsum(it.labels + "->" + target, {it.v});
}
struct Offs { std::uint64_t key = 0; std::vector<std::uint64_t> ob, tb; };
logds::sync::Mutex g_mu; std::list<std::shared_ptr<Offs>> g_cache;
std::uint64_t mixh(std::uint64_t h, std::uint64_t v) { return (h ^ v) * 0x100000001B3ull; }
// out[ob(e) + f] += v_e * T[tb(e) + f],  f over the contiguous free block
void spair(const Coo& S, const std::string& sl, const float* T, const std::string& tl_shared, std::int64_t F,
           const std::map<char, std::int64_t>& ext, const std::string& s_kept, const std::string& out_labels, float* out) {
    // strides: output (labels = s_kept then t_only in the caller's order == out_labels), T (shared labels in `tl_shared` order, then the free block of F floats)
    const std::size_t R = sl.size(), nnz = S.nnz();
    std::map<char, std::uint64_t> ostride, tstride;
    { std::uint64_t st = static_cast<std::uint64_t>(F); for (std::size_t x = s_kept.size(); x-- > 0;) { ostride[s_kept[x]] = st; st *= static_cast<std::uint64_t>(ext.at(s_kept[x])); } }
    { std::uint64_t st = static_cast<std::uint64_t>(F); for (std::size_t x = tl_shared.size(); x-- > 0;) { tstride[tl_shared[x]] = st; st *= static_cast<std::uint64_t>(ext.at(tl_shared[x])); } }
    std::uint64_t key = 0xcbf29ce484222325ull; key = mixh(key, S.pattern_hash()); key = mixh(key, nnz); key = mixh(key, S.reorders());
    for (int lv : S.order()) key = mixh(key, static_cast<std::uint64_t>(lv + 1));
    for (char c : sl) { key = mixh(key, static_cast<unsigned char>(c)); key = mixh(key, ostride.count(c) ? ostride[c] : 0); key = mixh(key, tstride.count(c) ? tstride[c] : 0); }
    std::shared_ptr<Offs> of;
    { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); for (auto it = g_cache.begin(); it != g_cache.end(); ++it) if ((*it)->key == key && (*it)->ob.size() == nnz) { of = *it; g_cache.splice(g_cache.begin(), g_cache, it); break; } }
    if (!of) {
        of = std::make_shared<Offs>(); of->key = key; of->ob.resize(nnz); of->tb.resize(nnz);
        std::vector<std::uint64_t> os(R, 0), ts(R, 0);
        for (std::size_t x = 0; x < R; ++x) { auto o = ostride.find(sl[x]); if (o != ostride.end()) os[x] = o->second; auto t = tstride.find(sl[x]); if (t != tstride.end()) ts[x] = t->second; }
        for (std::size_t e = 0; e < nnz; ++e) {
            std::uint64_t k = S.original_key(e), ob = 0, tb = 0;
            for (std::size_t x = R; x-- > 0;) { const std::uint64_t c = k % static_cast<std::uint64_t>(S.dims[x]); k /= static_cast<std::uint64_t>(S.dims[x]); ob += c * os[x]; tb += c * ts[x]; }
            of->ob[e] = ob; of->tb[e] = tb;
        }
        logds::sync::Guard<logds::sync::Mutex> lk(g_mu); g_cache.push_front(of); while (g_cache.size() > 4) g_cache.pop_back();
    }
    const std::uint64_t* ob = of->ob.data(); const std::uint64_t* tb = of->tb.data(); const float* v = S.val.data(); const std::size_t Fz = static_cast<std::size_t>(F);
    for (std::size_t e = 0; e < nnz; ++e) {
        const float x = v[e]; float* __restrict o = out + ob[e]; const float* __restrict t = T + tb[e];
        for (std::size_t f = 0; f < Fz; ++f) o[f] += x * t[f];
    }
    (void)out_labels;
}
// S x T -> dense item with labels (s_kept + t_only). `t` has labels (shared in S-axis order, then t_only).
Item sparse_pair(const Coo& S, const std::string& sl, const Item& t, const std::string& keep, const std::map<char, std::int64_t>& ext) {
    std::string shared, t_only, s_kept;
    for (char c : sl) if (has(t.labels, c)) shared += c;                       // shared labels in the sparse operand's axis order
    for (char c : t.labels) if (!has(sl, c)) t_only += c;                        // the dense operand's free labels (all kept: the caller reduced the rest)
    for (char c : sl) if (has(keep, c)) s_kept += c;                              // kept sparse labels (a shared label that is kept is a batch label: it indexes the output too)
    // T must be laid out [shared (S order) | t_only]; keep t_only in its order
    const std::string want = shared + t_only;
    NdVec tv = t.labels == want ? t.v : NdVec::einsum(t.labels + "->" + want, {t.v});
    std::int64_t F = 1; for (char c : t_only) F *= ext.at(c);
    std::int64_t outn = F; for (char c : s_kept) outn *= ext.at(c);
    NdVec o(IntShape{outn}, 0.f);   // zeroed
    spair(S, sl, tv.values().data(), shared, F, ext, s_kept, s_kept + t_only, o.values().data());
    IntShape shp; for (char c : s_kept + t_only) shp.push_back(ext.at(c));
    return {s_kept + t_only, NdVec(shp, o.values())};
}
}  // namespace

bool plan(const std::string& eq, const std::vector<Arg>& a, Plan& pl) {
    const Parsed P = parse(eq); if (!P.ok || P.in.size() < 3 || P.in.size() != a.size() || !distinct(P.out)) return false;
    int si = -1;
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (!distinct(P.in[k])) return false;
        if (a[k].sparse) { if (si >= 0 || a[k].ones || a[k].derived || a[k].nc_sparse) return false; si = static_cast<int>(k); }
        else if (!a[k].dense) return false;
    }
    if (si < 0) return false;
    for (char c : P.out) { bool f = false; for (const auto& s : P.in) f = f || has(s, c); if (!f) return false; }
    std::map<char, std::int64_t> ext; if (!extents(P, a, si, ext)) return false;
    const double nnz = static_cast<double>(a[static_cast<std::size_t>(si)].sparse->nnz());
    double best = std::numeric_limits<double>::infinity(); Costs bc; int bf = -2;
    for (int first = -1; first < static_cast<int>(P.in.size()); ++first) {
        if (first == si) continue;
        const Costs c = cost_of(P, static_cast<std::size_t>(si), first, nnz, ext); const double ns = 0.03 * c.dense + 0.3 * c.sparse;
        if (ns < best) { best = ns; bc = c; bf = first; }
    }
    pl.ok = bf != -2; pl.si = si; pl.first = bf; pl.dense_flops = bc.dense; pl.sparse_flops = bc.sparse; pl.est_ns = best;
    pl.out_dims.clear(); for (char c : P.out) pl.out_dims.push_back(ext.at(c));
    return pl.ok;
}

bool run(const std::string& eq, const std::vector<Arg>& a, const Plan& pl, FloatBuf& out) {
    const Parsed P = parse(eq); if (!P.ok || !pl.ok) return false;
    const std::size_t si = static_cast<std::size_t>(pl.si);
    std::map<char, std::int64_t> ext; if (!extents(P, a, pl.si, ext)) return false;
    const Coo& S = *a[si].sparse; const std::string& sl = P.in[si];
    auto dense_item = [&](std::size_t k) { IntShape sh(a[k].dense_dims.begin(), a[k].dense_dims.end()); std::size_t n = 1; for (auto d : sh) n *= static_cast<std::size_t>(d); return Item{P.in[k], NdVec(sh, FloatBuf::view(a[k].dense, n, nullptr))}; };
    Item res;
    if (pl.first < 0) {   // dense-first: T over the labels the sparse operand and the output need
        std::vector<Item> d; std::vector<std::string> ls; for (std::size_t k = 0; k < a.size(); ++k) if (k != si) { d.push_back(dense_item(k)); ls.push_back(P.in[k]); }
        std::string tl; for (char c : uniq(ls)) if (has(sl, c) || has(P.out, c)) tl += c;
        std::string eqt; std::vector<NdVec> ops; for (std::size_t q = 0; q < d.size(); ++q) { if (q) eqt += ','; eqt += d[q].labels; ops.push_back(d[q].v); }
        Item t{tl, NdVec::einsum(eqt + "->" + tl, ops)};
        res = sparse_pair(S, sl, t, P.out, ext);
    } else {              // sparse-first with dense operand `first`
        const std::size_t j = static_cast<std::size_t>(pl.first);
        const std::string kp = kept_labels(P, si, pl.first);
        Item dj = dense_item(j);
        std::string need; for (char c : dj.labels) if (has(sl, c) || has(kp, c)) need += c;      // reduce dj to what the pair needs
        Item t{need, reshape_to(dj, need)};
        Item u = sparse_pair(S, sl, t, kp, ext);
        std::vector<NdVec> ops{u.v}; std::string eqr = u.labels;
        for (std::size_t k = 0; k < a.size(); ++k) if (k != si && k != j) { Item d = dense_item(k); eqr += "," + d.labels; ops.push_back(d.v); }
        res = ops.size() == 1 ? Item{u.labels, u.v} : Item{P.out, NdVec::einsum(eqr + "->" + P.out, ops)};
    }
    NdVec fin = res.labels == P.out ? res.v : NdVec::einsum(res.labels + "->" + P.out, {res.v});
    out = fin.values(); return true;
}
}  // namespace logds::AGREE::coo::chainsp
