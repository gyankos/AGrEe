#include "logds/AGREE/computation_graph/components/nodes/sparse_ew.hpp"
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

bool finite(const NdVec& x) { return csf::all_finite(x.values().data(), x.size()); }

bool dense_finite(Tensor<NdVec>& t) {
    OperandCache& c = *t.cache; const std::uint64_t e = step_epoch();
    if (c.fin_epoch == e) return c.fin;
    c.fin = finite(value_of(t)); c.fin_epoch = e;
    return c.fin;
}

}  // namespace logds::AGREE::sparse_ew
