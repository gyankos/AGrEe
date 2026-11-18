// sparse_coo_numcpp.cpp - the COO / CSF construction written with NumCpp alone (nc::NdArray storage, NumCpp primitives only).
// Allowed here: argsort, fancy indexing, diff, flatnonzero, searchsorted, append, cumsum, arithmetic, astype. Not used: std::vector,
// std::sort, std::stable_sort, std::unique. One scalar loop remains (the segment sum of duplicate values: NumCpp has no reduceat).
#include <stdexcept>

#include "NumCpp.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"

namespace logds::AGREE::coo {

struct NcCooImpl {
    nc::NdArray<std::uint64_t> key;
    nc::NdArray<float> val;
};
struct NcCsfImpl {
    std::vector<nc::NdArray<std::int32_t>> idx, ptr;  // (the per-level list itself is a few elements; every ARRAY is a nc::NdArray)
    nc::NdArray<float> vals;
    csf::View view;
};

namespace {
using KeyArr = nc::NdArray<std::uint64_t>;
using IdxArr = nc::NdArray<nc::uint32>;

// positions where a new run of equal values starts in a sorted array (always includes 0)
IdxArr run_starts(const KeyArr& sorted) {
    const IdxArr zero = IdxArr{0u};
    if (sorted.size() < 2) return zero;
    const IdxArr change = nc::flatnonzero(nc::diff(sorted)) + 1u;
    return nc::append(zero, change);
}
}  // namespace

std::size_t NcCoo::nnz() const { return impl ? impl->key.size() : 0; }
std::size_t NcCsf::nnz() const { return impl ? impl->vals.size() : 0; }
csf::View NcCsf::view() const { return impl->view; }

NcCoo NcCoo::from_keys(Dims dims, const std::uint64_t* keys, const float* vals, std::size_t n) {
    const std::uint64_t N = numel_of(dims);
    NcCoo c;
    c.dims = std::move(dims);
    c.impl = std::make_shared<NcCooImpl>();
    if (n == 0) return c;
    KeyArr k(keys, n);
    nc::NdArray<float> v(vals, n);
    if (nc::max(k).item() >= N) throw std::out_of_range("nc coo: key out of range");
    const auto ord = k.argsort();  // stable
    k = k[ord];
    v = v[ord];
    const IdxArr st = run_starts(k);
    if (st.size() == k.size()) {
        c.impl->key = std::move(k);
        c.impl->val = std::move(v);
        return c;
    }
    // merge duplicates: sum each run (the single scalar loop; runs are in input order because the sort is stable)
    nc::NdArray<float> sv(1, st.size());
    for (nc::uint32 g = 0; g < st.size(); ++g) {
        const nc::uint32 lo = st[g], hi = g + 1 < st.size() ? st[g + 1] : static_cast<nc::uint32>(k.size());
        float acc = 0.f;
        for (nc::uint32 i = lo; i < hi; ++i) acc += v[i];
        sv[g] = acc;
    }
    c.impl->key = k[st];
    c.impl->val = std::move(sv);
    return c;
}

NcCoo NcCoo::from_coo(const Coo& c) {
    std::vector<std::uint64_t> k(c.nnz());  // keys over the ORIGINAL axes (the NumCpp storage has no order tag)
    for (std::size_t i = 0; i < k.size(); ++i) k[i] = c.original_key(i);
    return from_keys(c.dims, k.data(), c.val.data(), k.size());
}

Coo NcCoo::to_coo() const {
    const std::size_t n = nnz();
    return Coo::from_keys(dims, n ? impl->key.data() : nullptr, n ? impl->val.data() : nullptr, n, SortAlgo::Radix);
}

NcCsf NcCoo::csf(const std::vector<int>& level_axis) const {
    const std::size_t r = dims.size(), n = nnz();
    if (level_axis.size() != r) throw std::invalid_argument("nc coo: level_axis must be a permutation");
    NcCsf out;
    out.dims.resize(r);
    for (std::size_t l = 0; l < r; ++l) out.dims[l] = dims[static_cast<std::size_t>(level_axis[l])];
    out.impl = std::make_shared<NcCsfImpl>();
    NcCsfImpl& I = *out.impl;
    I.view.order = static_cast<int>(r);
    if (n == 0 || r == 0) {
        if (r == 0 && n == 1) { I.vals = impl->val; I.view.vals = I.vals.data(); I.view.nnz = 1; }
        return out;
    }
    bool identity = true;
    for (std::size_t l = 0; l < r; ++l) identity = identity && level_axis[l] == static_cast<int>(l);

    KeyArr key = impl->key;
    nc::NdArray<float> val = impl->val;
    if (!identity) {
        // re-pack: decode every stored axis with array arithmetic, recombine in level order, sort once
        std::vector<std::uint64_t> s_src(r), s_dst(r);  // (r scalars, not data)
        std::uint64_t s = 1;
        for (std::size_t a = r; a-- > 0;) { s_src[a] = s; s *= static_cast<std::uint64_t>(dims[a]); }
        s = 1;
        for (std::size_t l = r; l-- > 0;) { s_dst[l] = s; s *= static_cast<std::uint64_t>(out.dims[l]); }
        KeyArr nk = KeyArr(1, n);
        nk.zeros();
        for (std::size_t l = 0; l < r; ++l) {
            const std::size_t a = static_cast<std::size_t>(level_axis[l]);
            const KeyArr q = key / s_src[a];
            const KeyArr coord = q - (q / static_cast<std::uint64_t>(dims[a])) * static_cast<std::uint64_t>(dims[a]);
            nk += coord * s_dst[l];
        }
        const auto ord = nk.argsort();
        key = nk[ord];
        val = val[ord];
    }
    std::vector<std::uint64_t> stride(r);
    {
        std::uint64_t s = 1;
        for (std::size_t l = r; l-- > 0;) { stride[l] = s; s *= static_cast<std::uint64_t>(out.dims[l]); }
    }
    std::vector<IdxArr> starts(r);
    I.idx.resize(r);
    I.ptr.resize(r - 1);
    for (std::size_t l = 0; l < r; ++l) {
        const KeyArr prefix = key / stride[l];
        starts[l] = run_starts(prefix);
        const KeyArr p = prefix[starts[l]];
        const KeyArr coord = p - (p / static_cast<std::uint64_t>(out.dims[l])) * static_cast<std::uint64_t>(out.dims[l]);
        I.idx[l] = coord.astype<std::int32_t>();
    }
    for (std::size_t l = 0; l + 1 < r; ++l) {
        const auto first_child = nc::searchsorted(starts[l + 1], starts[l]).astype<std::int32_t>();
        I.ptr[l] = nc::append(first_child, nc::NdArray<std::int32_t>{static_cast<std::int32_t>(starts[l + 1].size())});
    }
    I.vals = std::move(val);
    I.view.root = static_cast<std::int32_t>(I.idx[0].size());
    I.view.nnz = n;
    I.view.vals = I.vals.data();
    for (std::size_t l = 0; l < r; ++l) I.view.idx[l] = I.idx[l].data();
    for (std::size_t l = 0; l + 1 < r; ++l) I.view.ptr[l] = I.ptr[l].data();
    return out;
}

namespace detail {
csf::View nc_view(const NcCoo& c, const std::vector<int>& level_axis, std::shared_ptr<void>& keepalive) {
    NcCsf t = c.csf(level_axis);
    keepalive = t.impl;
    return t.view();
}
}  // namespace detail

}  // namespace logds::AGREE::coo
