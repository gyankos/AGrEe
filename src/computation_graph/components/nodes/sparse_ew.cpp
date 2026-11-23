#include "logds/AGREE/computation_graph/components/nodes/sparse_ew.hpp"
#include <limits>
#include <algorithm>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/stream_source.hpp"
#include <cstring>

namespace logds::AGREE::sparse_ew {
namespace {
// cell (row-major index over the ORIGINAL axes) of the i-th stored entry; the stored order is the original one in the common case (no reorder): then it is the packed key itself
struct Cells {
    const coo::Coo& c; bool identity;
    explicit Cells(const coo::Coo& x) : c(x), identity(true) { const auto o = x.order(); for (std::size_t l = 0; l < o.size(); ++l) if (o[l] != static_cast<int>(l)) identity = false; }
    std::uint64_t operator()(std::size_t i) const { return identity ? c.key[i] : c.original_key(i); }
};
}  // namespace

std::shared_ptr<coo::Coo> relu_forward(const coo::Coo& x) {
    auto y = std::make_shared<coo::Coo>(x);   // pattern and order are the same; the copy carries no mirror
    float* v = y->val.data(); const std::size_t n = y->nnz();
    for (std::size_t i = 0; i < n; ++i) v[i] = v[i] > 0.f ? v[i] : 0.f;   // branch-free select: vectorised by the compiler (NaN > 0 is false -> 0, as the dense where())
    return y;
}

void relu_backward(const coo::Coo& x, const NdVec& up, NdVec& g) {
    const Cells cell(x); const float* u = up.values().data(); float* o = g.values().data(); const float* v = x.val.data();
    for (std::size_t i = 0, n = x.nnz(); i < n; ++i) if (v[i] > 0.f) { const auto k = cell(i); o[k] = u[k]; }
}

std::shared_ptr<coo::Coo> mul_dense_forward(const coo::Coo& s, const NdVec& d) {
    auto y = std::make_shared<coo::Coo>(s);
    const Cells cell(s); const float* dv = d.values().data(); float* v = y->val.data();
    for (std::size_t i = 0, n = y->nnz(); i < n; ++i) v[i] *= dv[cell(i)];
    return y;
}

void mul_dense_backward(const coo::Coo& s, const NdVec& up, NdVec& g) {
    const Cells cell(s); const float* u = up.values().data(); float* o = g.values().data(); const float* v = s.val.data();
    for (std::size_t i = 0, n = s.nnz(); i < n; ++i) { const auto k = cell(i); o[k] = u[k] * v[i]; }
}

namespace {
// f over n floats: the 1-D array goes through the backend formula, the result is copied out (the copy is memory-bound, the formula is the backend's vectorised kernel)
void apply(const ValueFn& f, const float* in, float* out, std::size_t n) {
    if (!n) return;
    NdVec v = NdVec::uninitialised({static_cast<std::int64_t>(n)});
    std::memcpy(v.values().data(), in, n * sizeof(float));
    const NdVec r = f(v);
    std::memcpy(out, r.values().data(), n * sizeof(float));
}
}  // namespace

bool map_forward(Tensor<NdVec>& X, Tensor<NdVec>& out, bool force_coo, const ValueFn& f) {
    using L = LayoutOps<NdVec>;
    if (force_coo) {
        const coo::Coo* c = L::as_coo(X);
        if (!c) return false;
        auto y = std::make_shared<coo::Coo>(*c);
        apply(f, c->val.data(), y->val.data(), y->nnz());
        L::set_coo(out, std::move(y), Layout::Coo);
        return true;
    }
    if (X.layout == Layout::RowSparse && X.cache->rows) {
        const auto& r = *X.cache->rows;
        auto y = std::make_shared<coo::RowSparse>();
        y->dims = r.dims; y->nprefix = r.nprefix; y->tail = r.tail; y->row = r.row;
        y->data = FloatBuf::uninitialised(r.data.size());
        apply(f, r.data.data(), y->data.data(), r.data.size());
        L::set_rows(out, std::move(y));
        return true;
    }
    if (X.layout == Layout::Stream && X.cache->stream) {
        auto fn = f;
        L::set_stream(out, stream_map(X.cache->stream, [fn](const std::uint64_t*, const float* in, float* o, std::size_t n) { apply(fn, in, o, n); }));
        return true;
    }
    if (const coo::Coo* c = L::facet(X)) {
        auto y = std::make_shared<coo::Coo>(*c);   // same pattern and order, no mirror
        apply(f, c->val.data(), y->val.data(), y->nnz());
        L::set_coo(out, std::move(y), X.layout == Layout::Csf ? Layout::Csf : Layout::Coo);
        return true;
    }
    return false;
}

bool merge_forward(const std::vector<Tensor<NdVec>*>& ins, Tensor<NdVec>& out, bool intersect, const CombineFn& f) {
    using L = LayoutOps<NdVec>;
    if (ins.size() < 2) return false;
    for (auto* t : ins)   // every operand must already have a sparse representation (a dense operand makes the result dense: nothing to gain)
        if (!(t->layout == Layout::RowSparse || t->layout == Layout::Stream || L::facet(*t))) return false;
    std::vector<const coo::Coo*> cs;
    for (auto* t : ins) { const coo::Coo* c = L::as_coo(*t); if (!c) return false; cs.push_back(c); }
    for (const coo::Coo* c : cs) {
        if (c->dims != cs[0]->dims) return false;
        const auto o = c->order(); for (std::size_t l = 0; l < o.size(); ++l) if (o[l] != static_cast<int>(l)) return false;
    }
    if (intersect) for (const coo::Coo* c : cs) if (!csf::all_finite(c->val.data(), c->nnz())) return false;
    std::vector<std::uint64_t> key(cs[0]->key.data(), cs[0]->key.data() + cs[0]->nnz());
    std::vector<float> val(cs[0]->val.data(), cs[0]->val.data() + cs[0]->nnz());
    std::vector<std::uint64_t> k2; std::vector<float> va, vb;
    for (std::size_t q = 1; q < cs.size(); ++q) {
        const coo::Coo& c = *cs[q]; const std::uint64_t* ck = c.key.data(); const float* cv = c.val.data(); const std::size_t nb = c.nnz(), na = key.size();
        k2.clear(); va.clear(); vb.clear(); k2.reserve(intersect ? std::min(na, nb) : na + nb); va.reserve(k2.capacity()); vb.reserve(k2.capacity());
        std::size_t i = 0, j = 0;
        while (i < na && j < nb) {
            if (key[i] == ck[j]) { k2.push_back(key[i]); va.push_back(val[i]); vb.push_back(cv[j]); ++i; ++j; }
            else if (key[i] < ck[j]) { if (!intersect) { k2.push_back(key[i]); va.push_back(val[i]); vb.push_back(0.f); } ++i; }
            else { if (!intersect) { k2.push_back(ck[j]); va.push_back(0.f); vb.push_back(cv[j]); } ++j; }
        }
        if (!intersect) {
            for (; i < na; ++i) { k2.push_back(key[i]); va.push_back(val[i]); vb.push_back(0.f); }
            for (; j < nb; ++j) { k2.push_back(ck[j]); va.push_back(0.f); vb.push_back(cv[j]); }
        }
        const std::size_t n = k2.size();
        val.assign(n, 0.f);
        if (n) {
            NdVec A1 = NdVec::uninitialised({static_cast<std::int64_t>(n)}), B1 = NdVec::uninitialised({static_cast<std::int64_t>(n)});
            std::memcpy(A1.values().data(), va.data(), n * sizeof(float)); std::memcpy(B1.values().data(), vb.data(), n * sizeof(float));
            const NdVec r = f(A1, B1);
            std::memcpy(val.data(), r.values().data(), n * sizeof(float));
        }
        key.swap(k2);
    }
    L::set_coo(out, std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(cs[0]->dims, key, val)), Layout::Coo);
    return true;
}

bool is_identity(const coo::Coo& c) { const auto o = c.order(); for (std::size_t l = 0; l < o.size(); ++l) if (o[l] != static_cast<int>(l)) return false; return true; }
bool finite_vals(const coo::Coo& c) { return csf::all_finite(c.val.data(), c.nnz()); }
void clip_values(coo::Coo& c, double bound) {
    const float lo = static_cast<float>(-bound), hi = static_cast<float>(bound); float* v = c.val.data();
    for (std::size_t i = 0, n = c.nnz(); i < n; ++i) v[i] = std::min(std::max(v[i], lo), hi);   // same clamp as the dense clip (NaN stays NaN through min/max ordering as in the backend: not special-cased)
}
std::shared_ptr<coo::Coo> coo_add(const coo::Coo& a, const coo::Coo& b) {
    if (a.dims != b.dims || !is_identity(a) || !is_identity(b)) return nullptr;
    std::vector<std::uint64_t> k; std::vector<float> v; const std::size_t na = a.nnz(), nb = b.nnz(); k.reserve(na + nb); v.reserve(na + nb);
    std::size_t i = 0, j = 0;
    while (i < na && j < nb) {
        if (a.key[i] == b.key[j]) { k.push_back(a.key[i]); v.push_back(a.val[i] + b.val[j]); ++i; ++j; }
        else if (a.key[i] < b.key[j]) { k.push_back(a.key[i]); v.push_back(a.val[i] + 0.f); ++i; }
        else { k.push_back(b.key[j]); v.push_back(0.f + b.val[j]); ++j; }
    }
    for (; i < na; ++i) { k.push_back(a.key[i]); v.push_back(a.val[i] + 0.f); }
    for (; j < nb; ++j) { k.push_back(b.key[j]); v.push_back(0.f + b.val[j]); }
    return std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(a.dims, k, v));
}
void scatter_add(NdVec& dense, const coo::Coo& g) {
    const Cells cell(g); float* o = dense.values().data(); const float* v = g.val.data();
    for (std::size_t i = 0, n = g.nnz(); i < n; ++i) o[cell(i)] += v[i];
}
std::shared_ptr<coo::Coo> relu_grad_from_dense(const coo::Coo& x, const NdVec& up) {
    if (!is_identity(x)) return nullptr;
    std::vector<std::uint64_t> k; std::vector<float> v; const float* u = up.values().data(); const float* xv = x.val.data();
    for (std::size_t i = 0, n = x.nnz(); i < n; ++i) if (xv[i] > 0.f) { k.push_back(x.key[i]); v.push_back(u[x.key[i]]); }
    return std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(x.dims, k, v));
}
std::shared_ptr<coo::Coo> relu_grad_from_coo(const coo::Coo& up, Tensor<NdVec>& X) {
    if (!is_identity(up)) return nullptr;
    std::vector<std::uint64_t> k; std::vector<float> v; const std::size_t nu = up.nnz();
    if (X.layout == Layout::Dense) {   // a dense value (possibly with a sparse twin): read it at the cells of up
        const float* xd = X.data.values().data();
        for (std::size_t i = 0; i < nu; ++i) if (xd[up.key[i]] > 0.f) { k.push_back(up.key[i]); v.push_back(up.val[i]); }
    } else {
        const coo::Coo* c = LayoutOps<NdVec>::as_coo(X);
        if (!c || !is_identity(*c)) return nullptr;
        std::size_t i = 0, j = 0; const std::size_t nc = c->nnz();
        while (i < nu && j < nc) { if (up.key[i] == c->key[j]) { if (c->val[j] > 0.f) { k.push_back(up.key[i]); v.push_back(up.val[i]); } ++i; ++j; } else if (up.key[i] < c->key[j]) ++i; else ++j; }   // x absent = 0: not > 0
    }
    return std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(up.dims, k, v));
}
std::shared_ptr<coo::Coo> mul_coo_intersect(const coo::Coo& up, const coo::Coo& s) {
    if (up.dims != s.dims || !is_identity(up) || !is_identity(s)) return nullptr;
    std::vector<std::uint64_t> k; std::vector<float> v; std::size_t i = 0, j = 0; const std::size_t nu = up.nnz(), ns = s.nnz();
    while (i < nu && j < ns) { if (up.key[i] == s.key[j]) { k.push_back(up.key[i]); v.push_back(up.val[i] * s.val[j]); ++i; ++j; } else if (up.key[i] < s.key[j]) ++i; else ++j; }
    return std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(up.dims, k, v));
}
bool x_finite(Tensor<NdVec>& X) {
    if (X.layout == Layout::Dense && !X.cache->resident) return dense_finite(X);
    const coo::Coo* c = LayoutOps<NdVec>::as_coo(X);
    return c ? finite_vals(*c) : false;
}
std::shared_ptr<NdVec> gather_at(const coo::Coo& pat, Tensor<NdVec>& X) {
    if (!is_identity(pat)) return nullptr;
    const std::size_t n = pat.nnz();
    auto out = std::make_shared<NdVec>(NdVec::uninitialised({static_cast<std::int64_t>(n)}));
    float* o = out->values().data();
    if (X.layout == Layout::Dense) { const float* xd = X.data.values().data(); for (std::size_t i = 0; i < n; ++i) o[i] = xd[pat.key[i]]; return out; }
    const coo::Coo* c = LayoutOps<NdVec>::as_coo(X);
    if (!c || !is_identity(*c)) return nullptr;
    std::size_t i = 0, j = 0; const std::size_t nc = c->nnz();
    while (i < n) { while (j < nc && c->key[j] < pat.key[i]) ++j; o[i] = (j < nc && c->key[j] == pat.key[i]) ? c->val[j] : 0.f; ++i; }
    return out;
}
std::shared_ptr<coo::Coo> with_values(const coo::Coo& pat, const NdVec& v) {
    auto y = std::make_shared<coo::Coo>(pat);
    if (y->nnz()) std::memcpy(y->val.data(), v.values().data(), y->nnz() * sizeof(float));
    return y;
}
namespace {
std::vector<std::uint64_t> strides_of(const coo::Dims& d) { std::vector<std::uint64_t> s(d.size(), 1); for (std::size_t i = d.size(); i-- > 1;) s[i - 1] = s[i] * static_cast<std::uint64_t>(d[i]); return s; }
}
std::shared_ptr<NdVec> reduce_coo(const coo::Coo& c, const std::vector<bool>& drop, ReduceKind kind) {
    const std::size_t r = c.dims.size();
    if (!is_identity(c) || drop.size() != r) return nullptr;
    if ((kind == ReduceKind::Prod || kind == ReduceKind::Max || kind == ReduceKind::Min) && !finite_vals(c)) return nullptr;
    const auto si = strides_of(c.dims);
    IntShape od; std::vector<std::uint64_t> ostride(r, 0); std::uint64_t fibre = 1;
    for (std::size_t a = 0; a < r; ++a) if (!drop[a]) od.push_back(c.dims[a]); else fibre *= static_cast<std::uint64_t>(c.dims[a]);
    { std::uint64_t st = 1; for (std::size_t a = r; a-- > 0;) if (!drop[a]) { ostride[a] = st; st *= static_cast<std::uint64_t>(c.dims[a]); } }
    std::size_t m = 1; for (auto d : od) m *= static_cast<std::size_t>(d);
    const float init = kind == ReduceKind::Prod ? 1.f : kind == ReduceKind::Max ? -std::numeric_limits<float>::infinity() : kind == ReduceKind::Min ? std::numeric_limits<float>::infinity() : 0.f;
    auto out = std::make_shared<NdVec>(od, 0.f); float* o = out->values().data();
    std::vector<float> acc(m, init); std::vector<std::uint64_t> cnt(m, 0);
    for (std::size_t i = 0; i < c.nnz(); ++i) {
        std::uint64_t k = c.key[i], idx = 0;
        for (std::size_t a = 0; a < r; ++a) { const std::uint64_t q = k / si[a]; k %= si[a]; idx += q * ostride[a]; }
        const float v = c.val[i]; ++cnt[idx];
        switch (kind) {
            case ReduceKind::Sum: acc[idx] += v; break;
            case ReduceKind::Prod: acc[idx] *= v; break;
            case ReduceKind::Max: acc[idx] = std::max(acc[idx], v); break;
            case ReduceKind::Min: acc[idx] = std::min(acc[idx], v); break;
            case ReduceKind::CountGt: if (v > 0.5f) acc[idx] += 1.f; break;
            case ReduceKind::AnyGt: if (v > 0.5f) acc[idx] = 1.f; break;
        }
    }
    for (std::size_t j = 0; j < m; ++j) {
        const bool full = cnt[j] == fibre;
        switch (kind) {
            case ReduceKind::Prod: o[j] = full ? acc[j] : 0.f; break;                                  // an absent cell is a zero factor
            case ReduceKind::Max: o[j] = full ? acc[j] : std::max(acc[j], 0.f); break;                 // the implicit zero joins when the fibre is not full (empty: -inf -> 0)
            case ReduceKind::Min: o[j] = full ? acc[j] : std::min(acc[j], 0.f); break;
            default: o[j] = acc[j];
        }
    }
    return out;
}
std::shared_ptr<coo::Coo> stack_coo(const std::vector<const coo::Coo*>& cs, int axis) {
    if (cs.empty() || axis < 0 || static_cast<std::size_t>(axis) > cs[0]->dims.size()) return nullptr;
    const coo::Dims& d = cs[0]->dims; std::uint64_t suf = 1, nnz = 0;
    for (std::size_t a = static_cast<std::size_t>(axis); a < d.size(); ++a) suf *= static_cast<std::uint64_t>(d[a]);
    for (const coo::Coo* c : cs) { if (!is_identity(*c) || c->dims != d) return nullptr; nnz += c->nnz(); }
    coo::Dims nd = d; nd.insert(nd.begin() + axis, static_cast<std::int64_t>(cs.size()));
    std::vector<std::uint64_t> keys; std::vector<float> vals; keys.reserve(nnz); vals.reserve(nnz);
    for (std::size_t i = 0; i < cs.size(); ++i) for (std::size_t e = 0; e < cs[i]->nnz(); ++e) {
        const std::uint64_t k = cs[i]->key[e], hi = k / suf, lo = k % suf;
        keys.push_back((hi * cs.size() + i) * suf + lo); vals.push_back(cs[i]->val[e]);
    }
    return std::make_shared<coo::Coo>(coo::Coo::from_keys(nd, keys, vals));
}
std::shared_ptr<NdVec> gather_nd_coo(const coo::Coo& src, const NdVec& indices) {
    if (!is_identity(src) || indices.rank() < 1) return nullptr;
    const std::size_t k = static_cast<std::size_t>(indices.shape().back()), r = src.dims.size();
    if (k > r || k == 0) return nullptr;
    const auto st = strides_of(src.dims);
    std::uint64_t block = 1; for (std::size_t d = k; d < r; ++d) block *= static_cast<std::uint64_t>(src.dims[d]);
    IntShape os(indices.shape().begin(), indices.shape().end() - 1);
    for (std::size_t d = k; d < r; ++d) os.push_back(src.dims[d]);
    auto out = std::make_shared<NdVec>(os, 0.f); float* o = out->values().data();
    const std::size_t lead = indices.size() / k;
    const float* iv = indices.values().data();
    for (std::size_t n = 0; n < lead; ++n) {
        std::int64_t off = 0;
        for (std::size_t d = 0; d < k; ++d) {
            const auto cidx = static_cast<std::int64_t>(iv[n * k + d]);
            if (cidx < 0 || cidx >= src.dims[d]) return nullptr;
            off += cidx * static_cast<std::int64_t>(st[d]);
        }
        const std::uint64_t lo = static_cast<std::uint64_t>(off), hi = lo + block;
        for (std::size_t e = static_cast<std::size_t>(std::lower_bound(src.key.begin(), src.key.end(), lo) - src.key.begin()); e < src.nnz() && src.key[e] < hi; ++e)
            o[n * block + (src.key[e] - lo)] = src.val[e];
    }
    return out;
}
namespace {
template <bool Transposed>
std::shared_ptr<NdVec> spmm_impl(const coo::Coo& s, const NdVec& d) {
    if (!is_identity(s) || s.dims.size() != 2 || d.rank() != 2) return nullptr;
    const std::int64_t m = s.dims[0], n = s.dims[1];
    if (d.shape()[0] != (Transposed ? m : n)) return nullptr;
    const std::size_t k = static_cast<std::size_t>(d.shape()[1]);
    auto out = std::make_shared<NdVec>(IntShape{Transposed ? n : m, static_cast<std::int64_t>(k)}, 0.f);
    float* o = out->values().data(); const float* dv = d.values().data();
    for (std::size_t e = 0; e < s.nnz(); ++e) {
        const std::uint64_t i = s.key[e] / static_cast<std::uint64_t>(n), j = s.key[e] % static_cast<std::uint64_t>(n); const float v = s.val[e];
        float* orow = o + (Transposed ? j : i) * k; const float* drow = dv + (Transposed ? i : j) * k;
        for (std::size_t q = 0; q < k; ++q) orow[q] += v * drow[q];
    }
    return out;
}
}  // namespace
std::shared_ptr<NdVec> spmm(const coo::Coo& s, const NdVec& w) { return spmm_impl<false>(s, w); }
std::shared_ptr<NdVec> spmm_t(const coo::Coo& s, const NdVec& g) { return spmm_impl<true>(s, g); }
std::shared_ptr<coo::Coo> reshape_coo(const coo::Coo& c, const coo::Dims& nd) {
    if (!is_identity(c) || coo::numel_of(nd) != c.numel()) return nullptr;
    auto y = std::make_shared<coo::Coo>(coo::Coo::uninitialised(nd, c.nnz()));
    if (c.nnz()) { std::memcpy(y->key.data(), c.key.data(), c.nnz() * sizeof(std::uint64_t)); std::memcpy(y->val.data(), c.val.data(), c.nnz() * sizeof(float)); }
    return y;
}
std::shared_ptr<coo::Coo> permute_coo(const coo::Coo& c, const std::vector<int>& perm) {
    const std::size_t r = c.dims.size();
    if (!is_identity(c) || perm.size() != r) return nullptr;
    coo::Dims nd(r); for (std::size_t k = 0; k < r; ++k) nd[k] = c.dims[static_cast<std::size_t>(perm[k])];
    const auto si = strides_of(c.dims), so = strides_of(nd);
    std::vector<std::uint64_t> osc(r);   // the output stride of input axis a
    for (std::size_t k = 0; k < r; ++k) osc[static_cast<std::size_t>(perm[k])] = so[k];
    const std::size_t n = c.nnz();
    std::vector<std::uint64_t> keys(n); std::vector<float> vals(c.val.begin(), c.val.end());
    for (std::size_t i = 0; i < n; ++i) { std::uint64_t k = c.key[i], o = 0; for (std::size_t a = 0; a < r; ++a) { o += (k / si[a]) * osc[a]; k %= si[a]; } keys[i] = o; }
    return std::make_shared<coo::Coo>(coo::Coo::from_keys(nd, keys, vals));
}
std::shared_ptr<coo::Coo> slice_coo(const coo::Coo& c, int dim, std::int64_t start, std::int64_t end) {
    if (!is_identity(c) || dim < 0 || static_cast<std::size_t>(dim) >= c.dims.size()) return nullptr;
    const auto si = strides_of(c.dims); const std::uint64_t sd = si[static_cast<std::size_t>(dim)], ext = static_cast<std::uint64_t>(c.dims[static_cast<std::size_t>(dim)]);
    coo::Dims nd = c.dims; nd[static_cast<std::size_t>(dim)] = end - start;
    const std::uint64_t nsd = static_cast<std::uint64_t>(end - start);
    std::vector<std::uint64_t> keys; std::vector<float> vals;
    for (std::size_t i = 0; i < c.nnz(); ++i) {
        const std::uint64_t k = c.key[i], hi = k / (sd * ext), co = (k / sd) % ext, lo = k % sd;
        if (co < static_cast<std::uint64_t>(start) || co >= static_cast<std::uint64_t>(end)) continue;
        keys.push_back((hi * nsd + (co - static_cast<std::uint64_t>(start))) * sd + lo); vals.push_back(c.val[i]);
    }
    return std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(nd, keys, vals));   // the map is monotone: the order is kept
}
std::shared_ptr<coo::Coo> unslice_coo(const coo::Coo& c, const coo::Dims& full, int dim, std::int64_t start) {
    if (!is_identity(c) || dim < 0 || static_cast<std::size_t>(dim) >= c.dims.size() || full.size() != c.dims.size()) return nullptr;
    const auto si = strides_of(c.dims); const std::uint64_t sd = si[static_cast<std::size_t>(dim)], ext = static_cast<std::uint64_t>(c.dims[static_cast<std::size_t>(dim)]), fext = static_cast<std::uint64_t>(full[static_cast<std::size_t>(dim)]);
    std::vector<std::uint64_t> keys(c.nnz()); std::vector<float> vals(c.val.begin(), c.val.end());
    for (std::size_t i = 0; i < c.nnz(); ++i) { const std::uint64_t k = c.key[i], hi = k / (sd * ext), co = (k / sd) % ext, lo = k % sd; keys[i] = (hi * fext + co + static_cast<std::uint64_t>(start)) * sd + lo; }
    return std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(full, keys, vals));
}
void densify_grad(Tensor<NdVec>& t) {
    if (!t.has_grad_coo()) return;
    const std::shared_ptr<coo::Coo> hold = t.cache->gcoo;   // keeps the Coo alive past drop_grad_coo
    const coo::Coo& g = *hold;
    NdVec z(IntShape(g.dims.begin(), g.dims.end()), 0.f);
    scatter_add(z, g);
    const std::uint64_t numel = g.numel();
    t.set_grad(std::move(z)); t.grad_stale = false; t.drop_grad_coo();
    layout_stats().densified.fetch_add(1, std::memory_order_relaxed); layout_stats().densified_elems.fetch_add(numel, std::memory_order_relaxed);
}

bool finite(const NdVec& x) { return csf::all_finite(x.values().data(), x.size()); }

bool dense_finite(Tensor<NdVec>& t) {
    OperandCache& c = *t.cache; const std::uint64_t e = step_epoch();
    if (c.fin_epoch == e) return c.fin;
    c.fin = finite(value_of(t)); c.fin_epoch = e;
    return c.fin;
}

}  // namespace logds::AGREE::sparse_ew
