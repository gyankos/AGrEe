#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"

#include <algorithm>
#include <format>
#include <map>
#include <numeric>
#include <stdexcept>

namespace logds::AGREE {

NdVec::NdVec(IntShape shape, std::vector<float> data) : shape_(std::move(shape)), v_(FloatBuf::adopt(std::move(data))) {
    if (v_.size() != element_count(shape_)) throw std::invalid_argument("NdVec: dati incoerenti con la forma");
}

NdVec::Bcast NdVec::Bcast::make(std::initializer_list<const IntShape*> shapes) {
    Bcast b;
    std::size_t r = 0;
    for (auto* s : shapes) r = std::max(r, s->size());
    b.out.assign(r, 1);
    for (auto* s : shapes)
        for (std::size_t k = 0; k < s->size(); ++k) {
            auto& o = b.out[r - s->size() + k];
            auto d = (*s)[k];
            if (o != d && o != 1 && d != 1) throw std::invalid_argument("broadcast: forme incompatibili");
            o = std::max(o, d);
        }
    for (auto* s : shapes) {
        std::vector<std::int64_t> st(r, 0);
        std::int64_t acc = 1;
        for (std::size_t k = r; k-- > 0;) {
            if (k >= r - s->size()) {
                auto d = (*s)[k - (r - s->size())];
                st[k] = (d == 1) ? 0 : acc;
                acc *= d;
            }
        }
        b.strides.push_back(std::move(st));
    }
    return b;
}

NdVec NdVec::matmul(const NdVec& a, const NdVec& b) {
    NdVec o;
    gemm(o, a, b, false, false, 0.f);
    return o;
}

void NdVec::gemm(NdVec& out, const NdVec& a, const NdVec& b, bool ta, bool tb, float beta) {
    if (a.rank() != 2 || b.rank() != 2) throw std::invalid_argument("dot: forme non compatibili");
    const std::size_t M = static_cast<std::size_t>(a.shape_[ta ? 1 : 0]), K = static_cast<std::size_t>(a.shape_[ta ? 0 : 1]);
    const std::size_t K2 = static_cast<std::size_t>(b.shape_[tb ? 1 : 0]), N = static_cast<std::size_t>(b.shape_[tb ? 0 : 1]);
    if (K != K2) throw std::invalid_argument("dot: forme non compatibili");
    const IntShape want{static_cast<std::int64_t>(M), static_cast<std::int64_t>(N)};
    if (out.shape_ != want) {
        out = NdVec(want);  // zero-filled: beta is then irrelevant
        beta = 0.f;
    }
    // beta == 0 overwrites every element: a shared (or foreign) output buffer is replaced instead of copied
    float* po = beta == 0.f ? out.v_.data_for_overwrite() : out.v_.data();
    kernels::sgemm(ta, tb, M, N, K, a.v_.data(), b.v_.data(), po, beta);
}

NdVec NdVec::transposed() const {
    if (rank() < 2) return *this;
    if (rank() != 2) throw std::invalid_argument("transpose: supportato solo rango <= 2 (usare permute per N-d)");
    return permuted({1, 0});
}

namespace {
std::vector<std::int64_t> row_major_strides(const IntShape& s) {
    std::vector<std::int64_t> st(s.size(), 1);
    for (std::size_t k = s.size(); k-- > 1;) st[k - 1] = st[k] * s[k];
    return st;
}
}  // namespace

NdVec NdVec::permuted(const std::vector<int>& axes) const {
    const int r = static_cast<int>(rank());
    if (static_cast<int>(axes.size()) != r) throw std::invalid_argument("permute: numero di assi diverso dal rango");
    std::vector<bool> seen(r, false);
    IntShape os(r);
    const auto in_st = row_major_strides(shape_);
    std::vector<std::int64_t> st(r);
    for (int i = 0; i < r; ++i) {
        const int a = normalize_axis(axes[i], r);
        if (seen[a]) throw std::invalid_argument("permute: asse ripetuto");
        seen[a] = true;
        os[i] = shape_[a];
        st[i] = in_st[a];
    }
    NdVec o = uninitialised(os);
    std::vector<std::int64_t> idx(r, 0);
    std::int64_t off = 0;
    float* const po = o.v_.data();
    const float* const pv = v_.data();
    for (std::size_t n = 0; n < o.v_.size(); ++n) {
        po[n] = pv[off];
        for (int k = r; k-- > 0;) {
            ++idx[k];
            off += st[k];
            if (idx[k] < os[k]) break;
            off -= st[k] * os[k];
            idx[k] = 0;
        }
    }
    return o;
}

NdVec NdVec::sliced(int dim, std::int64_t start, std::int64_t end) const {
    const int r = static_cast<int>(rank());
    dim = normalize_axis(dim, r);
    const std::int64_t len = shape_[dim];
    if (start < 0) start += len;  // Python slicing semantics: negative counts from the end, then clamp
    if (end < 0) end += len;
    start = std::clamp<std::int64_t>(start, 0, len);
    end = std::clamp<std::int64_t>(end, start, len);
    std::size_t outer = 1, inner = 1;
    for (int k = 0; k < dim; ++k) outer *= shape_[k];
    for (int k = dim + 1; k < r; ++k) inner *= shape_[k];
    IntShape os = shape_;
    os[dim] = end - start;
    NdVec o = uninitialised(os);
    std::size_t w = 0;
    float* const po = o.v_.data();
    const float* const pv = v_.data();
    for (std::size_t a = 0; a < outer; ++a)
        for (std::int64_t k = start; k < end; ++k)
            for (std::size_t i = 0; i < inner; ++i) po[w++] = pv[(a * len + k) * inner + i];
    return o;
}

NdVec NdVec::squeezed(int axis) const {
    axis = normalize_axis(axis, static_cast<int>(rank()));
    if (shape_[axis] != 1) throw std::invalid_argument(std::format("squeeze: l'asse {} ha dimensione {} (!= 1)", axis, shape_[axis]));
    IntShape os = shape_;
    os.erase(os.begin() + axis);
    return NdVec(os, v_);
}
NdVec NdVec::expanded(int axis) const {
    axis = normalize_axis(axis, static_cast<int>(rank()) + 1);
    IntShape os(shape_.begin(), shape_.begin() + axis);   // (built piecewise: GCC 15 mis-reports -Warray-bounds on vector::insert at begin()+axis)
    os.push_back(1);
    os.insert(os.end(), shape_.begin() + axis, shape_.end());
    return NdVec(os, v_);
}
NdVec NdVec::reshaped(IntShape ns) const {
    std::int64_t known = 1;
    int unknown = -1;
    for (std::size_t i = 0; i < ns.size(); ++i) {
        if (ns[i] == -1) {
            if (unknown >= 0) throw std::invalid_argument("reshape: piu' di un -1");
            unknown = static_cast<int>(i);
        } else known *= ns[i];
    }
    if (unknown >= 0) {
        if (known == 0 || static_cast<std::int64_t>(v_.size()) % known) throw std::invalid_argument("reshape: dimensione non inferibile");
        ns[unknown] = static_cast<std::int64_t>(v_.size()) / known;
    }
    if (element_count(ns) != v_.size())
        throw std::invalid_argument(std::format("reshape: impossibile rimodellare {} in {}", repr(shape_), repr(ns)));
    return NdVec(std::move(ns), v_);
}

NdVec NdVec::stacked(const std::vector<NdVec>& xs, int axis) {
    if (xs.empty()) throw std::invalid_argument("stack: lista vuota");
    const int r = static_cast<int>(xs[0].rank());
    axis = normalize_axis(axis, r + 1);
    for (auto& x : xs)
        if (x.shape_ != xs[0].shape_) throw std::invalid_argument("stack: tutte le forme devono coincidere");
    std::size_t outer = 1, inner = 1;
    for (int k = 0; k < axis; ++k) outer *= xs[0].shape_[k];
    for (int k = axis; k < r; ++k) inner *= xs[0].shape_[k];
    IntShape os = xs[0].shape_;
    os.insert(os.begin() + axis, static_cast<std::int64_t>(xs.size()));
    NdVec o(os);
    std::size_t w = 0;
    float* const po = o.v_.data();
    for (std::size_t a = 0; a < outer; ++a)
        for (auto& x : xs) {
            const float* px = x.v_.data();
            for (std::size_t i = 0; i < inner; ++i) po[w++] = px[a * inner + i];
        }
    return o;
}

NdVec NdVec::concatenated(const std::vector<NdVec>& xs, int axis) {
    if (xs.empty()) throw std::invalid_argument("concat: lista vuota");
    const int r = static_cast<int>(xs[0].rank());
    axis = normalize_axis(axis, r);
    std::size_t outer = 1, inner = 1;
    for (int k = 0; k < axis; ++k) outer *= xs[0].shape_[k];
    for (int k = axis + 1; k < r; ++k) inner *= xs[0].shape_[k];
    std::int64_t total = 0;
    for (auto& x : xs) {
        if (static_cast<int>(x.rank()) != r) throw std::invalid_argument("concat: ranghi diversi");
        for (int k = 0; k < r; ++k)
            if (k != axis && x.shape_[k] != xs[0].shape_[k]) throw std::invalid_argument("concat: forme incompatibili");
        total += x.shape_[axis];
    }
    IntShape os = xs[0].shape_;
    os[axis] = total;
    NdVec o(os);
    std::size_t w = 0;
    for (std::size_t a = 0; a < outer; ++a)
        for (auto& x : xs) {
            const std::size_t block = static_cast<std::size_t>(x.shape_[axis]) * inner;
            std::copy_n(x.v_.begin() + a * block, block, o.v_.data() + w);
            w += block;
        }
    return o;
}

NdVec NdVec::one_hot(std::int64_t depth) const {
    IntShape os = shape_;
    os.push_back(depth);
    NdVec o(os);
    float* const po = o.v_.data();
    for (std::size_t i = 0; i < v_.size(); ++i) {
        const auto c = static_cast<std::int64_t>(v_[i]);
        if (c < 0 || c >= depth) throw std::invalid_argument(std::format("one_hot: indice {} fuori da [0, {})", c, depth));
        po[i * depth + c] = 1.f;
    }
    return o;
}

namespace {
// Shared walker of gather_nd / scatter_add_nd: calls f(update_block_index, source_block_offset).
template <class F>
void walk_nd_indices(const IntShape& src_shape, const NdVec& idx, std::size_t& block, F&& f) {
    if (idx.rank() < 1) throw std::invalid_argument("gather_nd: gli indici devono avere rango >= 1");
    const std::size_t k = static_cast<std::size_t>(idx.shape().back());
    if (k > src_shape.size()) throw std::invalid_argument("gather_nd: troppe coordinate per il rango del tensore");
    const auto st = row_major_strides(src_shape);
    block = 1;
    for (std::size_t d = k; d < src_shape.size(); ++d) block *= src_shape[d];
    const std::size_t lead = idx.size() / std::max<std::size_t>(k, 1);
    for (std::size_t n = 0; n < lead; ++n) {
        std::int64_t off = 0;
        for (std::size_t d = 0; d < k; ++d) {
            const auto c = static_cast<std::int64_t>(idx.values()[n * k + d]);
            if (c < 0 || c >= src_shape[d]) throw std::invalid_argument(std::format("gather_nd: indice {} fuori range sull'asse {}", c, d));
            off += c * st[d];
        }
        f(n, static_cast<std::size_t>(off));
    }
}
}  // namespace

NdVec NdVec::gather_nd(const NdVec& indices) const {
    std::size_t block = 0;
    IntShape os(indices.shape().begin(), indices.shape().end() - 1);
    const std::size_t k = static_cast<std::size_t>(indices.shape().back());
    os.insert(os.end(), shape_.begin() + k, shape_.end());
    NdVec o(os);
    walk_nd_indices(shape_, indices, block, [&](std::size_t n, std::size_t off) {
        std::copy_n(v_.begin() + off, block, o.v_.data() + n * block);
    });
    return o;
}

NdVec NdVec::scatter_add_nd(const NdVec& like, const NdVec& indices, const NdVec& updates) {
    NdVec o(like.shape_);
    std::size_t block = 0;
    if (updates.size() != indices.size() / std::max<std::size_t>(indices.shape().back(), 1) *
                              element_count(IntShape(like.shape_.begin() + indices.shape().back(), like.shape_.end())))
        throw std::invalid_argument("scatter_add_nd: forma degli aggiornamenti incoerente con indici e sorgente");
    float* const po = o.v_.data();
    const float* const pu = updates.v_.data();
    walk_nd_indices(like.shape_, indices, block, [&](std::size_t n, std::size_t off) {
        for (std::size_t i = 0; i < block; ++i) po[off + i] += pu[n * block + i];  // accumulates duplicates
    });
    return o;
}

NdVec NdVec::einsum_reference(std::string_view equation, const std::vector<NdVec>& ops) {
    std::string eq;
    for (char c : equation)
        if (c != ' ') eq += c;
    const auto arrow = eq.find("->");
    const std::string lhs = eq.substr(0, arrow);
    std::vector<std::string> subs;
    for (std::size_t p = 0;;) {
        const auto q = lhs.find(',', p);
        subs.push_back(lhs.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    if (subs.size() != ops.size()) throw std::invalid_argument(std::format("einsum: '{}' descrive {} operandi ma ne ho ricevuti {}", equation, subs.size(), ops.size()));

    std::map<char, std::int64_t> size;
    std::map<char, int> count;
    for (std::size_t o = 0; o < ops.size(); ++o) {
        if (subs[o].size() != ops[o].rank())
            throw std::invalid_argument(std::format("einsum: l'operando {} ha rango {} ma l'indice '{}' ne dichiara {}", o, ops[o].rank(), subs[o], subs[o].size()));
        for (std::size_t k = 0; k < subs[o].size(); ++k) {
            const char l = subs[o][k];
            const auto d = ops[o].shape_[k];
            auto [it, fresh] = size.emplace(l, d);
            if (!fresh && it->second != d) throw std::invalid_argument(std::format("einsum: dimensioni incoerenti per l'indice '{}': {} vs {}", l, it->second, d));
            ++count[l];
        }
    }
    std::string out;
    if (arrow == std::string::npos) {  // implicit mode: labels that appear once, alphabetically
        for (auto& [l, c] : count)
            if (c == 1) out += l;
    } else out = eq.substr(arrow + 2);
    for (char l : out)
        if (!size.contains(l)) throw std::invalid_argument(std::format("einsum: l'indice di output '{}' non compare negli input", l));

    std::string all = out;  // output labels first, then the contracted ones
    for (auto& [l, _] : size)
        if (out.find(l) == std::string::npos) all += l;

    IntShape os;
    for (char l : out) os.push_back(size[l]);
    NdVec res(os);

    auto strides_for = [&](const IntShape& shp, const std::string& sub) {
        const auto st = row_major_strides(shp);
        std::vector<std::int64_t> per_label(all.size(), 0);
        for (std::size_t k = 0; k < sub.size(); ++k) per_label[all.find(sub[k])] += st[k];  // repeated label = diagonal
        return per_label;
    };
    std::vector<std::vector<std::int64_t>> op_st;
    for (std::size_t o = 0; o < ops.size(); ++o) op_st.push_back(strides_for(ops[o].shape_, subs[o]));
    const auto out_st = strides_for(os, out);

    std::vector<std::int64_t> dims;
    for (char l : all) dims.push_back(size[l]);
    const std::size_t total = element_count(dims);
    std::vector<std::int64_t> idx(all.size(), 0), off(ops.size(), 0);
    std::int64_t ooff = 0;
    float* const pres = res.v_.data();
    std::vector<const float*> pops;
    for (auto& op : ops) pops.push_back(op.v_.data());
    for (std::size_t n = 0; n < total; ++n) {
        float prod = 1.f;
        for (std::size_t o = 0; o < ops.size(); ++o) prod *= pops[o][off[o]];
        pres[ooff] += prod;
        for (std::size_t k = all.size(); k-- > 0;) {  // odometer
            ++idx[k];
            for (std::size_t o = 0; o < ops.size(); ++o) off[o] += op_st[o][k];
            ooff += out_st[k];
            if (idx[k] < dims[k]) break;
            for (std::size_t o = 0; o < ops.size(); ++o) off[o] -= op_st[o][k] * dims[k];
            ooff -= out_st[k] * dims[k];
            idx[k] = 0;
        }
    }
    return res;
}

}  // namespace logds::AGREE
