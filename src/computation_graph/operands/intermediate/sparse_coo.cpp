// sparse_coo.cpp - std storage COO (single block, see sparse_coo.hpp) and the COO einsum driver (shared by the std and NumCpp storage).
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_simd.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>

#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"

namespace logds::AGREE::coo {
std::uint64_t numel_of(const Dims& dims) {
    unsigned __int128 n = 1;
    for (auto d : dims) {
        if (d < 0) throw std::invalid_argument("coo: negative extent");
        n *= static_cast<unsigned __int128>(d);
        if (n >= (static_cast<unsigned __int128>(1) << 63)) throw std::invalid_argument("coo: numel does not fit in 63 bits");
    }
    return static_cast<std::uint64_t>(n);
}

namespace {
constexpr std::size_t ro64(std::size_t x) { return (x + 63) & ~static_cast<std::size_t>(63); }

// ---- sorting of (key, payload) pairs ------------------------------------------------------------------------------------------------------
// Stable LSD radix (11-bit digits); k2 / p2 are scratch of the same length. Digit passes where every key has the same digit are skipped.
template <class P>
void lsd_radix(std::uint64_t* k, P* p, std::uint64_t* k2, P* p2, std::size_t n, std::uint64_t max_key) {
    if (n < 2) return;
    constexpr unsigned kBits = 11, kBuckets = 1u << kBits;
    const unsigned width = max_key == 0 ? 1 : static_cast<unsigned>(std::bit_width(max_key));
    std::uint64_t *ks = k, *kd = k2;
    P *ps = p, *pd = p2;
    bool swapped = false;
    std::vector<std::size_t> cnt(kBuckets + 1);
    for (unsigned shift = 0; shift < width; shift += kBits) {
        std::fill(cnt.begin(), cnt.end(), 0);
        for (std::size_t i = 0; i < n; ++i) ++cnt[((ks[i] >> shift) & (kBuckets - 1)) + 1];
        bool trivial = false;
        for (unsigned b = 1; b <= kBuckets; ++b)
            if (cnt[b] == n) { trivial = true; break; }
        if (trivial) continue;
        for (unsigned b = 0; b < kBuckets; ++b) cnt[b + 1] += cnt[b];
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t q = cnt[(ks[i] >> shift) & (kBuckets - 1)]++;
            kd[q] = ks[i];
            pd[q] = ps[i];
        }
        std::swap(ks, kd);
        std::swap(ps, pd);
        swapped = !swapped;
    }
    if (swapped) {
        std::memcpy(k, k2, n * sizeof(std::uint64_t));
        std::memcpy(p, p2, n * sizeof(P));
    }
}

// In-place MSD radix (American flag sort, 8-bit digits, no scratch): permutes cycles of elements into their bucket. Not stable.
template <class P>
void american_flag(std::uint64_t* k, P* p, std::size_t n, int shift) {
    if (n < 2) return;
    if (n <= 40) {  // insertion sort
        for (std::size_t i = 1; i < n; ++i) {
            const std::uint64_t kk = k[i];
            const P pp = p[i];
            std::size_t j = i;
            while (j > 0 && k[j - 1] > kk) { k[j] = k[j - 1]; p[j] = p[j - 1]; --j; }
            k[j] = kk;
            p[j] = pp;
        }
        return;
    }
    std::size_t cnt[256] = {}, next[256], end[256];
    auto digit = [&](std::uint64_t x) { return static_cast<unsigned>((x >> shift) & 255u); };
    for (std::size_t i = 0; i < n; ++i) ++cnt[digit(k[i])];
    std::size_t acc = 0;
    for (unsigned b = 0; b < 256; ++b) { next[b] = acc; acc += cnt[b]; end[b] = acc; }
    std::size_t start[256];
    std::copy(next, next + 256, start);
    for (unsigned b = 0; b < 256; ++b) {
        while (next[b] < end[b]) {
            std::uint64_t kk = k[next[b]];
            P pp = p[next[b]];
            unsigned d = digit(kk);
            if (d == b) { ++next[b]; continue; }
            do {
                const std::size_t q = next[d]++;
                std::swap(kk, k[q]);
                std::swap(pp, p[q]);
                d = digit(kk);
            } while (d != b);
            k[next[b]] = kk;
            p[next[b]] = pp;
            ++next[b];
        }
    }
    if (shift == 0) return;
    for (unsigned b = 0; b < 256; ++b)
        if (end[b] - start[b] > 1) american_flag(k + start[b], p + start[b], end[b] - start[b], shift - 8);
}

// Sorts (k, p) by key. `scratch` (may be null) = 12 bytes per entry for the LSD variant; without it Radix falls back to the in-place sort.
template <class P>
void sort_pairs(std::uint64_t* k, P* p, std::size_t n, std::uint64_t max_key, SortAlgo algo, std::byte* scratch) {
    if (n < 2) return;
    if (algo == SortAlgo::Argsort) {
        std::vector<std::uint32_t> ord(n);
        std::iota(ord.begin(), ord.end(), 0u);
        std::stable_sort(ord.begin(), ord.end(), [&](std::uint32_t a, std::uint32_t b) { return k[a] < k[b]; });
        std::vector<std::uint64_t> k2(n);
        std::vector<P> p2(n);
        for (std::size_t i = 0; i < n; ++i) { k2[i] = k[ord[i]]; p2[i] = p[ord[i]]; }
        std::memcpy(k, k2.data(), n * 8);
        std::memcpy(p, p2.data(), n * sizeof(P));
    } else if (algo == SortAlgo::Radix && scratch) {
        auto* k2 = reinterpret_cast<std::uint64_t*>(scratch);
        auto* p2 = reinterpret_cast<P*>(scratch + n * sizeof(std::uint64_t));
        lsd_radix(k, p, k2, p2, n, max_key);
    } else {
        const unsigned width = max_key == 0 ? 1 : static_cast<unsigned>(std::bit_width(max_key));
        american_flag(k, p, n, static_cast<int>(((width - 1) / 8) * 8));
    }
}

// per-level node bounds, independent of the order: level l has at most min(n, product of the (l+1) LARGEST extents) nodes
void level_bounds(const Dims& dims, std::size_t n, std::size_t* m, std::size_t* off_idx, std::size_t* off_ptr, std::size_t& total_ints) {
    Dims d = dims;
    std::sort(d.begin(), d.end(), std::greater<>());
    const std::size_t r = d.size();
    unsigned __int128 cap = 1;
    total_ints = 0;
    for (std::size_t l = 0; l < r; ++l) {
        cap *= static_cast<unsigned __int128>(d[l]);
        if (cap > n) cap = n;
        m[l] = static_cast<std::size_t>(cap);
        off_idx[l] = total_ints;
        total_ints += m[l];
        if (l + 1 < r) { off_ptr[l] = total_ints; total_ints += m[l] + 1; }
    }
}

// One pass over sorted keys (packed over `ldims`): writes idx / ptr of every level at the given offsets and returns the number of root nodes.
// Divisions only for NEW nodes: bound[l] = first key outside the current node of level l, base[l] = first key of that node.
std::int32_t build_csf(const std::uint64_t* key, std::size_t n, const Dims& ldims, std::int32_t* base_ptr, const std::size_t* off_idx, const std::size_t* off_ptr) {
    const std::size_t r = ldims.size();
    std::uint64_t stride[csf::kMaxDepth], bound[csf::kMaxDepth] = {}, base[csf::kMaxDepth] = {};
    std::size_t cnt[csf::kMaxDepth] = {};
    {
        std::uint64_t s = 1;
        for (std::size_t l = r; l-- > 0;) { stride[l] = s; s *= static_cast<std::uint64_t>(ldims[l]); }
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t k = key[i];
        std::size_t f = r - 1;
        while (f > 0 && k >= bound[f - 1]) --f;  // first level whose node changed (the first key has bound 0: all levels)
        for (std::size_t l = f; l < r; ++l) {
            const std::uint64_t node_base = l == 0 ? 0 : base[l - 1];
            const std::uint64_t q = l == r - 1 ? k - node_base : (k - node_base) / stride[l];
            base[l] = node_base + q * stride[l];
            bound[l] = base[l] + stride[l];
            if (l + 1 < r) base_ptr[off_ptr[l] + cnt[l]] = static_cast<std::int32_t>(cnt[l + 1]);
            base_ptr[off_idx[l] + cnt[l]++] = static_cast<std::int32_t>(q);
        }
    }
    for (std::size_t l = 0; l + 1 < r; ++l) base_ptr[off_ptr[l] + cnt[l]] = static_cast<std::int32_t>(cnt[l + 1]);
    return static_cast<std::int32_t>(cnt[0]);
}

bool is_identity(const std::vector<int>& p) {
    for (std::size_t i = 0; i < p.size(); ++i)
        if (p[i] != static_cast<int>(i)) return false;
    return true;
}
void check_perm(const std::vector<int>& p, std::size_t r) {
    std::vector<bool> seen(r, false);
    if (p.size() != r) throw std::invalid_argument("coo: level_axis must be a permutation");
    for (int a : p) {
        if (a < 0 || static_cast<std::size_t>(a) >= r || seen[static_cast<std::size_t>(a)]) throw std::invalid_argument("coo: level_axis must be a permutation");
        seen[static_cast<std::size_t>(a)] = true;
    }
}
Dims level_dims(const Dims& dims, const std::vector<int>& order) {
    Dims l(dims.size());
    for (std::size_t i = 0; i < dims.size(); ++i) l[i] = dims[static_cast<std::size_t>(order[i])];
    return l;
}
}  // namespace

std::size_t Coo::csf_ints_bound(const Dims& dims, std::size_t n) {
    if (dims.empty() || n == 0) return 0;
    std::size_t m[csf::kMaxDepth], oi[csf::kMaxDepth], op[csf::kMaxDepth], total = 0;
    level_bounds(dims, n, m, oi, op, total);
    return total;
}

std::vector<int> Coo::order() const {
    if (!order_.empty() || dims.empty()) return order_;
    std::vector<int> id(dims.size());
    std::iota(id.begin(), id.end(), 0);
    return id;
}

void Coo::allocate(std::size_t n, bool scratch) {
    cap_ = n;
    has_scratch_ = scratch;
    const std::size_t kb = ro64(n * 8), vb = ro64(n * 4);
    slack_off_ = kb + vb;
    slack_bytes_ = ro64(std::max<std::size_t>(scratch ? n * 12 : 0, csf_ints_bound(dims, n) * sizeof(std::int32_t)));
    bytes_ = slack_off_ + slack_bytes_;
    void* m = std::aligned_alloc(64, std::max<std::size_t>(bytes_, 64));
    if (!m) throw std::bad_alloc();
    mem_ = std::shared_ptr<std::byte>(static_cast<std::byte*>(m), [](std::byte* q) { std::free(q); });
    key = std::span<std::uint64_t>(reinterpret_cast<std::uint64_t*>(mem_.get()), n);
    val = std::span<float>(reinterpret_cast<float*>(mem_.get() + kb), n);
    csf_ready_ = false;
    phash_ = 0;
}

Coo Coo::blank(Dims dims, std::size_t n, bool scratch) {
    numel_of(dims);
    Coo c;
    c.dims = std::move(dims);
    c.allocate(n, scratch);
    return c;
}

FloatBuf Coo::dense_mirror() const {
    if (!mirror_) {
        const std::uint64_t n = numel();
        memory::require(n * 4ull, bytes_, "coo::dense_mirror");
        FloatBuf b = FloatBuf::uninitialised(static_cast<std::size_t>(n));
        to_dense(b.data());
        mirror_ = std::make_shared<FloatBuf>(std::move(b));
    }
    return *mirror_;
}
void Coo::refresh_dense_mirror() const {
    mirror_.reset();
    (void)dense_mirror();
}

void Coo::copy_from(const Coo& o) {
    dims = o.dims;
    order_ = o.order_;
    reorders_ = o.reorders_;
    derived_.clear();
    csf_ready_ = false;
    phash_ = 0;
    bm_.reset();
    mirror_.reset();
    pc_ = o.pc_; ad_ = o.ad_; pc_ok_ = o.pc_ok_; ad_ok_ = o.ad_ok_;   // identical keys and order
    if (!o.mem_) { mem_.reset(); key = {}; val = {}; bytes_ = slack_bytes_ = cap_ = 0; return; }
    allocate(o.key.size(), o.has_scratch_);
    std::memcpy(key.data(), o.key.data(), key.size() * 8);
    std::memcpy(val.data(), o.val.data(), val.size() * 4);
}

void Coo::finish_ingest(SortAlgo algo) {
    const std::uint64_t N = numel_of(dims);
    const std::size_t n = key.size();
    for (std::size_t i = 0; i < n; ++i)
        if (key[i] >= N) throw std::out_of_range("coo: key out of range");
    {   // the stable LSD scratch is TRANSIENT (freed right after the ingest sort): the resident block never carries it
        std::vector<std::byte> tmp;
        if (algo == SortAlgo::Radix) tmp.resize(n * (sizeof(std::uint64_t) + sizeof(float)));
        sort_pairs(key.data(), val.data(), n, N == 0 ? 0 : N - 1, algo, tmp.empty() ? nullptr : tmp.data());
    }
    std::size_t w = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (w > 0 && key[w - 1] == key[i]) val[w - 1] += val[i];
        else { key[w] = key[i]; val[w] = val[i]; ++w; }
    }
    key = key.first(w);
    val = val.first(w);
}

Coo Coo::from_keys(Dims dims, const std::uint64_t* keys, const float* vals, std::size_t n, SortAlgo algo) {
    Coo c = blank(std::move(dims), n, false);
    if (n) { std::memcpy(c.key.data(), keys, n * 8); std::memcpy(c.val.data(), vals, n * 4); }
    c.finish_ingest(algo);
    return c;
}
Coo Coo::from_keys(Dims dims, const std::vector<std::uint64_t>& keys, const std::vector<float>& vals, SortAlgo algo) {
    if (keys.size() != vals.size()) throw std::invalid_argument("coo: keys / values length mismatch");
    return from_keys(std::move(dims), keys.data(), vals.data(), keys.size(), algo);
}

Coo Coo::from_triplets(Dims dims, const std::int64_t* coords, const float* vals, std::size_t n, SortAlgo algo) {
    const std::size_t r = dims.size();
    Coo c = blank(std::move(dims), n, false);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t k = 0;
        for (std::size_t a = 0; a < r; ++a) {
            const std::int64_t x = coords[i * r + a];
            if (x < 0 || x >= c.dims[a]) throw std::out_of_range("coo: coordinate out of range");
            k = k * static_cast<std::uint64_t>(c.dims[a]) + static_cast<std::uint64_t>(x);
        }
        c.key[i] = k;
    }
    if (n) std::memcpy(c.val.data(), vals, n * 4);
    c.finish_ingest(algo);
    return c;
}

Coo Coo::from_sorted_unique(Dims dims, const std::vector<std::uint64_t>& keys, const std::vector<float>& vals) {
    if (keys.size() != vals.size()) throw std::invalid_argument("coo: keys / values length mismatch");
    Coo c = blank(std::move(dims), keys.size(), false);
    if (!keys.empty()) { std::memcpy(c.key.data(), keys.data(), keys.size() * 8); std::memcpy(c.val.data(), vals.data(), vals.size() * 4); }
    return c;
}

Coo Coo::uninitialised(Dims dims, std::size_t nnz) { return blank(std::move(dims), nnz, false); }

Coo Coo::from_dense(const float* data, const Dims& dims) {
    const std::uint64_t N = numel_of(dims);
    return from_dense_counted(data, dims, dense_simd::count_nonzero(data, N));
}
Coo Coo::from_dense_counted(const float* data, const Dims& dims, std::size_t nnz) {
    const std::uint64_t N = numel_of(dims);
    Coo c = blank(dims, nnz, false);
    const std::size_t w = dense_simd::compact(data, N, c.key.data(), c.val.data());
    if (w != nnz) throw std::invalid_argument("Coo::from_dense_counted: nnz does not match the buffer");
    return c;
}

std::uint64_t Coo::original_key(std::size_t i) const {
    if (order_.empty() || is_identity(order_)) return key[i];
    const std::size_t r = dims.size();
    const Dims ld = level_dims(dims, order_);
    std::int64_t coord[csf::kMaxDepth] = {};
    std::uint64_t k = key[i];
    for (std::size_t l = r; l-- > 0;) { coord[static_cast<std::size_t>(order_[l])] = static_cast<std::int64_t>(k % static_cast<std::uint64_t>(ld[l])); k /= static_cast<std::uint64_t>(ld[l]); }
    std::uint64_t o = 0;
    for (std::size_t a = 0; a < r; ++a) o = o * static_cast<std::uint64_t>(dims[a]) + static_cast<std::uint64_t>(coord[a]);
    return o;
}

std::vector<std::int64_t> Coo::coords_of(std::size_t i) const {
    std::vector<std::int64_t> c(dims.size());
    std::uint64_t k = original_key(i);
    for (std::size_t a = dims.size(); a-- > 0;) { c[a] = static_cast<std::int64_t>(k % static_cast<std::uint64_t>(dims[a])); k /= static_cast<std::uint64_t>(dims[a]); }
    return c;
}

std::uint64_t Coo::pattern_hash() const {
    if (phash_) return phash_;
    // O(1) fingerprint: dims, nnz and ~512 strided ORIGINAL keys. It only keys the dispatcher's plan cache, and a plan affects speed, never the result, so a
    // collision between two different patterns that agree on all of this costs at worst a suboptimal plan. Cached and carried through reorder() (the
    // pattern does not change), so it is computed once per tensor.
    auto mix = [](std::uint64_t v) { v ^= v >> 33; v *= 0xFF51AFD7ED558CCDull; v ^= v >> 33; v *= 0xC4CEB9FE1A85EC53ull; v ^= v >> 33; return v; };
    std::uint64_t h = 0x9E3779B97F4A7C15ull ^ mix(key.size());
    for (auto d : dims) h = mix(h ^ static_cast<std::uint64_t>(d));
    const std::size_t n = key.size(), step = std::max<std::size_t>(1, n / 512);
    std::uint64_t s = 0;
    const bool ident = order_.empty() || is_identity(order_);
    for (std::size_t i = 0; i < n; i += step) s += mix((ident ? key[i] : original_key(i)) + i / step);
    if (n) s += mix(ident ? key[n - 1] : original_key(n - 1));
    phash_ = mix(h ^ s);
    if (!phash_) phash_ = 1;
    return phash_;
}

std::uint64_t Coo::dense_bytes() const { return memory::dense_bytes(numel(), sizeof(float)); }

void Coo::scatter_into_zeroed(float* out) const { for (std::size_t i = 0; i < key.size(); ++i) out[original_key(i)] = val[i]; }
void Coo::to_dense(float* out) const {
    std::fill(out, out + numel(), 0.f);
    for (std::size_t i = 0; i < key.size(); ++i) out[original_key(i)] = val[i];
}

const std::vector<std::uint64_t>& Coo::prefix_counts() const {
    if (pc_ok_) return pc_;
    const std::size_t r = dims.size(), n = key.size();
    pc_.assign(r, 0);
    pc_ok_ = true;
    if (r == 0 || n == 0) return pc_;
    if (r == 1) { pc_[0] = n; return pc_; }
    const Dims ld = level_dims(dims, order());
    std::vector<std::uint64_t> ss(r), cnt(r, 0);
    { std::uint64_t t = 1; for (std::size_t l = r; l-- > 0;) { ss[l] = t; t *= static_cast<std::uint64_t>(ld[l]); } }
    auto boundary = [&](std::uint64_t k, std::size_t l) { const unsigned __int128 b = static_cast<unsigned __int128>(k / ss[l] + 1) * ss[l]; return b > ~0ull ? ~0ull : static_cast<std::uint64_t>(b); };
    const std::uint64_t* K = key.data();
    constexpr std::size_t kExactMax = 16384, kSample = 4096;
    if (n <= kExactMax) {   // exact: one pass, a division only where a node boundary is crossed
        std::vector<std::uint64_t> bound(r);
        for (std::size_t l = 0; l + 1 < r; ++l) bound[l] = boundary(K[0], l);
        for (std::size_t i = 1; i < n; ++i) {
            const std::uint64_t k = K[i];
            if (k < bound[r - 2]) { ++cnt[r - 1]; continue; }
            std::size_t ch = 0;
            while (k < bound[ch]) ++ch;   // coarsest level whose prefix changed (monotone: every finer level changed too)
            ++cnt[ch];
            for (std::size_t l = ch; l + 1 < r; ++l) bound[l] = boundary(k, l);
        }
        std::uint64_t run = 1;
        for (std::size_t l = 0; l < r; ++l) { run += cnt[l]; pc_[l] = run; }
        return pc_;
    }
    // large: fine levels (many nodes) are ESTIMATED from kSample adjacent pairs (stratified, fixed pseudo-random offsets): p_l = share of pairs whose level-l prefix differs, nodes ~ 1 + (n-1) p_l,
    // relative error <~ 1/sqrt(kSample * p_l); coarse levels (< n/32 nodes by that estimate) are COUNTED EXACTLY by galloping from boundary to boundary: cost ~ nodes * log(fibre).
    std::vector<std::size_t> hit(r, 0);
    {
        std::uint64_t rng = 0x9E3779B97F4A7C15ull;
        for (std::size_t j = 0; j < kSample; ++j) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            const std::size_t lo = 1 + (n - 1) * j / kSample, hi = 1 + (n - 1) * (j + 1) / kSample;
            const std::size_t i = lo + (hi > lo ? static_cast<std::size_t>((rng >> 33) % (hi - lo)) : 0);
            const std::uint64_t a = K[i - 1], b = K[i];
            std::size_t l = 0, h = r - 1;   // smallest level whose prefix differs; level r-1 (the full key) always does
            while (l < h) { const std::size_t m = (l + h) / 2; if (a / ss[m] != b / ss[m]) h = m; else l = m + 1; }
            ++hit[l];
        }
    }
    std::uint64_t run = 1;
    std::size_t cum = 0;
    for (std::size_t l = 0; l < r; ++l) {
        cum += hit[l];
        double est = 1.0 + static_cast<double>(n - 1) * static_cast<double>(cum) / static_cast<double>(kSample);
        if (l + 1 == r) est = static_cast<double>(n);
        if (est < static_cast<double>(n) / 32.0) {   // exact count by galloping
            std::uint64_t nodes = 1;
            std::size_t i = 0;
            while (true) {
                const std::uint64_t b = boundary(K[i], l);
                std::size_t step = 1, lo = i + 1, hi = i + 1;
                while (hi < n && K[hi] < b) { lo = hi + 1; hi += step; step <<= 1; }
                hi = std::min(hi, n);
                i = static_cast<std::size_t>(std::lower_bound(K + lo, K + hi, b) - K);
                if (i >= n) break;
                ++nodes;
            }
            run = nodes;
        } else run = static_cast<std::uint64_t>(est);
        pc_[l] = std::max<std::uint64_t>(pc_[l > 0 ? l - 1 : 0], std::min<std::uint64_t>(run, n));   // monotone, at most nnz
    }
    pc_[r - 1] = n;
    return pc_;
}
const std::vector<double>& Coo::axis_distinct() const {
    if (ad_ok_) return ad_;
    const std::size_t r = dims.size(), n = key.size();
    ad_.assign(r, 0.0);
    ad_ok_ = true;
    if (r == 0 || n == 0) return ad_;
    const std::vector<int> ord = order();
    const Dims ld = level_dims(dims, ord);
    std::vector<std::uint64_t> ss(r);
    { std::uint64_t t = 1; for (std::size_t l = r; l-- > 0;) { ss[l] = t; t *= static_cast<std::uint64_t>(ld[l]); } }
    constexpr std::size_t kSample = 4096;
    const std::size_t m = std::min(n, kSample), step = n / m;
    for (std::size_t l = 0; l < r; ++l) {
        const std::uint64_t ext = static_cast<std::uint64_t>(ld[l]);
        std::size_t f1 = 0, fr = 0;
        if (ext <= (1u << 22)) {
            std::vector<std::uint32_t> c(static_cast<std::size_t>(ext), 0);
            for (std::size_t j = 0; j < m; ++j) ++c[static_cast<std::size_t>(key[j * step] / ss[l] % ext)];
            for (std::uint32_t v : c) { f1 += v == 1; fr += v >= 2; }
        } else {
            std::map<std::uint64_t, std::uint32_t> c;
            for (std::size_t j = 0; j < m; ++j) ++c[key[j * step] / ss[l] % ext];
            for (auto& kv : c) { f1 += kv.second == 1; fr += kv.second >= 2; }
        }
        const double est = std::sqrt(static_cast<double>(n) / static_cast<double>(m)) * static_cast<double>(f1) + static_cast<double>(fr);   // GEE (exact when m == n)
        ad_[static_cast<std::size_t>(ord[l])] = std::min({est, static_cast<double>(ext), static_cast<double>(n)});
    }
    return ad_;
}

void Coo::reorder(const std::vector<int>& level_axis, SortAlgo algo) const {
    const std::size_t r = dims.size();
    check_perm(level_axis, r);
    if (level_axis == order()) return;
    auto* self = const_cast<Coo*>(this);  // a re-representation of the same tensor: logically const
    const std::size_t n = key.size();
    const Dims cur = level_dims(dims, order());
    const Dims nxt = level_dims(dims, level_axis);
    const std::vector<int> ord = order();
    std::vector<int> pos_in_new(r);  // original axis -> level in the new order
    for (std::size_t l = 0; l < r; ++l) pos_in_new[static_cast<std::size_t>(level_axis[l])] = static_cast<int>(l);
    std::uint64_t stride_new[csf::kMaxDepth];
    {
        std::uint64_t s = 1;
        for (std::size_t l = r; l-- > 0;) { stride_new[l] = s; s *= static_cast<std::uint64_t>(nxt[l]); }
    }
    for (std::size_t i = 0; i < n; ++i) {  // re-pack in place: slot i is read, then written
        std::uint64_t k = key[i], nk = 0;
        for (std::size_t l = r; l-- > 0;) {
            const std::uint64_t c = k % static_cast<std::uint64_t>(cur[l]);
            k /= static_cast<std::uint64_t>(cur[l]);
            nk += c * stride_new[static_cast<std::size_t>(pos_in_new[static_cast<std::size_t>(ord[l])])];
        }
        self->key[i] = nk;
    }
    // default for a re-store: the in-place sort (no scratch; keys are unique so stability is irrelevant). Radix = stable LSD with a transient scratch.
    {
        std::vector<std::byte> tmp;
        if (algo == SortAlgo::Radix) tmp.resize(n * (sizeof(std::uint64_t) + sizeof(float)));
        sort_pairs(self->key.data(), self->val.data(), n, numel() == 0 ? 0 : numel() - 1, algo, tmp.empty() ? nullptr : tmp.data());
    }
    order_ = level_axis;
    ++reorders_;
    pc_ok_ = false;       // prefix counts depend on the stored order (the per-axis estimate does not)
    csf_ready_ = false;   // phash_ stays: the pattern hash is independent of the stored order
    bm_.reset();
    derived_.clear();
}

struct Coo::Bitmaps {
    std::vector<int> order;
    std::vector<std::int32_t> slot[csf::kMaxDepth];
    std::vector<std::uint64_t> bits[csf::kMaxDepth];
    std::vector<std::uint32_t> pre[csf::kMaxDepth];
    std::int32_t words[csf::kMaxDepth] = {};
    std::size_t bytes = 0, fibres = 0;
};

// CSF view of the CURRENT order, built into the slack (shared in time with the sort scratch) and cached.
csf::View Coo::csf_view() const {
    const std::size_t r = dims.size(), n = key.size();
    csf::View v;
    v.order = static_cast<int>(r);
    v.nnz = n;
    v.vals = val.data();
    if (r > static_cast<std::size_t>(csf::kMaxDepth)) throw std::invalid_argument("coo: rank too large");
    if (n == 0 || r == 0) return v;
    std::size_t m[csf::kMaxDepth], oi[csf::kMaxDepth], op[csf::kMaxDepth], total = 0;
    level_bounds(dims, n, m, oi, op, total);
    if (total * sizeof(std::int32_t) > slack_bytes_) throw std::logic_error("coo: CSF index does not fit in the reserved slack");
    auto* base = reinterpret_cast<std::int32_t*>(slack());
    if (!csf_ready_) {
        csf_root_ = build_csf(key.data(), n, level_dims(dims, order()), base, oi, op);
        csf_ready_ = true;
    }
    v.root = csf_root_;
    for (std::size_t l = 0; l < r; ++l) v.idx[l] = base + oi[l];
    for (std::size_t l = 0; l + 1 < r; ++l) v.ptr[l] = base + op[l];
    if (bm_ && bm_->order == order())
        for (std::size_t l = 0; l < r; ++l)
            if (!bm_->slot[l].empty()) {
                v.bm_slot[l] = bm_->slot[l].data();
                v.bm_bits[l] = bm_->bits[l].data();
                v.bm_pre[l] = bm_->pre[l].data();
                v.bm_words[l] = bm_->words[l];
            }
    return v;
}


std::size_t Coo::bitmap_bytes() const { return bm_ ? bm_->bytes : 0; }
std::size_t Coo::bitmap_fibres() const { return bm_ ? bm_->fibres : 0; }

// A fibre [lo, hi) of level l with len entries in an axis of `extent` coordinates keeps a bitmap iff len >= bm_min and len * bm_div >= extent: then the bitmap
// (extent/8 bytes) plus the prefix popcounts (extent/16) are not larger than the sorted array (4 bytes per entry), and AND / membership / rank are O(extent/64)
// or O(1) instead of O(len log len). Measured crossover: bench_intersect, bm_rank.
std::size_t Coo::build_bitmaps() const {
    const csf::Tuning& T = csf::tuning();
    const std::size_t r = dims.size(), n = key.size();
    if (!T.bitmaps || n == 0 || r == 0) return 0;
    if (bm_ && bm_->order == order()) return bm_->bytes;
    const csf::View v = csf_view();  // makes sure the CSF index of the current order is built (bm_ is not set yet: no bitmap fields)
    const Dims ld = level_dims(dims, order());
    std::size_t nodes[csf::kMaxDepth];
    std::size_t qual[csf::kMaxDepth] = {}, bytes_est = 0;
    auto fibre_of = [&](std::size_t l, std::size_t f, std::int32_t& lo, std::int32_t& hi) {
        if (l == 0) { lo = 0; hi = v.root; } else { lo = v.ptr[l - 1][f]; hi = v.ptr[l - 1][f + 1]; }
    };
    for (std::size_t l = 0; l < r; ++l) {
        nodes[l] = l == 0 ? static_cast<std::size_t>(v.root) : static_cast<std::size_t>(v.ptr[l - 1][nodes[l - 1]]);
        const std::size_t nf = l == 0 ? 1 : nodes[l - 1];
        const std::int64_t extent = ld[l];
        for (std::size_t f = 0; f < nf; ++f) {
            std::int32_t lo, hi;
            fibre_of(l, f, lo, hi);
            const std::int64_t len = hi - lo;
            if (len >= T.bm_min && len * T.bm_div >= extent) ++qual[l];
        }
        if (qual[l]) {
            const std::size_t W = static_cast<std::size_t>((extent + 63) / 64);
            bytes_est += nf * sizeof(std::int32_t) + qual[l] * (W * 8 + (W + 1) * 4);
        }
    }
    auto bm = std::make_shared<Bitmaps>();
    bm->order = order();
    if (bytes_est && memory::fits(bytes_est, bytes())) {
        for (std::size_t l = 0; l < r; ++l) {
            if (!qual[l]) continue;
            const std::size_t nf = l == 0 ? 1 : nodes[l - 1];
            const std::int64_t extent = ld[l];
            const std::size_t W = static_cast<std::size_t>((extent + 63) / 64);
            bm->words[l] = static_cast<std::int32_t>(W);
            bm->slot[l].assign(nf, -1);
            bm->bits[l].assign(qual[l] * W, 0);
            bm->pre[l].assign(qual[l] * (W + 1), 0);
            std::int32_t next = 0;
            for (std::size_t f = 0; f < nf; ++f) {
                std::int32_t lo, hi;
                fibre_of(l, f, lo, hi);
                const std::int64_t len = hi - lo;
                if (!(len >= T.bm_min && len * T.bm_div >= extent)) continue;
                bm->slot[l][f] = next;
                std::uint64_t* B = bm->bits[l].data() + static_cast<std::size_t>(next) * W;
                std::uint32_t* P = bm->pre[l].data() + static_cast<std::size_t>(next) * (W + 1);
                for (std::int32_t q = lo; q < hi; ++q) { const std::uint32_t c = static_cast<std::uint32_t>(v.idx[l][q]); B[c >> 6] |= 1ull << (c & 63u); }
                for (std::size_t w = 0; w < W; ++w) P[w + 1] = P[w] + static_cast<std::uint32_t>(__builtin_popcountll(B[w]));
                ++next;
                ++bm->fibres;
            }
            bm->bytes += nf * sizeof(std::int32_t) + qual[l] * (W * 8 + (W + 1) * 4);
        }
    }
    bm_ = bm;
    return bm_->bytes;
}

csf::Tensor Coo::csf(const std::vector<int>& level_axis, SortAlgo algo) const {
    Coo tmp(*this);
    tmp.reorder(level_axis, algo);
    const std::size_t r = dims.size();
    csf::Tensor t;
    t.dims = level_dims(dims, level_axis);
    t.idx.assign(r, {});
    t.ptr.assign(r > 0 ? r - 1 : 0, {});
    if (key.empty()) return t;
    if (r == 0) { t.vals.assign(tmp.val.begin(), tmp.val.end()); return t; }
    const csf::View v = tmp.csf_view();
    std::size_t cnt = static_cast<std::size_t>(v.root);
    for (std::size_t l = 0; l < r; ++l) {
        t.idx[l].assign(v.idx[l], v.idx[l] + cnt);
        if (l + 1 < r) {
            t.ptr[l].assign(v.ptr[l], v.ptr[l] + cnt + 1);
            cnt = static_cast<std::size_t>(v.ptr[l][cnt]);
        }
    }
    t.vals.assign(tmp.val.begin(), tmp.val.end());
    return t;
}

// Read-only view in another order: derived index (permutation + CSF index), values read live through the permutation.
csf::View Coo::derived_view(const std::vector<int>& level_axis, SortAlgo algo) const {
    const std::size_t r = dims.size(), n = key.size();
    check_perm(level_axis, r);
    csf::View v;
    v.order = static_cast<int>(r);
    v.nnz = n;
    v.vals = val.data();
    if (n == 0 || r == 0) return v;
    std::shared_ptr<Derived> D;
    for (auto& d : derived_)
        if (d->level_axis == level_axis) D = d;
    if (!D) {
        D = std::make_shared<Derived>();
        D->level_axis = level_axis;
        const Dims nxt = level_dims(dims, level_axis);
        std::uint64_t stride_new[csf::kMaxDepth];
        {
            std::uint64_t s = 1;
            for (std::size_t l = r; l-- > 0;) { stride_new[l] = s; s *= static_cast<std::uint64_t>(nxt[l]); }
        }
        std::vector<int> pos_in_new(r);
        for (std::size_t l = 0; l < r; ++l) pos_in_new[static_cast<std::size_t>(level_axis[l])] = static_cast<int>(l);
        const Dims cur = level_dims(dims, order());
        const std::vector<int> ord = order();
        std::vector<std::uint64_t> k2(n);
        std::vector<std::int32_t> pos(n);
        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t k = key[i], nk = 0;
            for (std::size_t l = r; l-- > 0;) {
                const std::uint64_t c = k % static_cast<std::uint64_t>(cur[l]);
                k /= static_cast<std::uint64_t>(cur[l]);
                nk += c * stride_new[static_cast<std::size_t>(pos_in_new[static_cast<std::size_t>(ord[l])])];
            }
            k2[i] = nk;
            pos[i] = static_cast<std::int32_t>(i);
        }
        std::vector<std::byte> scratch;
        if (algo == SortAlgo::Radix) scratch.resize(n * 8 + n * 4);
        sort_pairs(k2.data(), pos.data(), n, numel() - 1, algo, scratch.empty() ? nullptr : scratch.data());
        std::size_t m[csf::kMaxDepth], oi[csf::kMaxDepth], op[csf::kMaxDepth], total = 0;
        level_bounds(dims, n, m, oi, op, total);
        D->ints.assign(total, 0);
        D->root = build_csf(k2.data(), n, nxt, D->ints.data(), oi, op);
        D->perm = std::move(pos);
        if (derived_.size() >= 4) derived_.erase(derived_.begin());
        derived_.push_back(D);
    }
    std::size_t m[csf::kMaxDepth], oi[csf::kMaxDepth], op[csf::kMaxDepth], total = 0;
    level_bounds(dims, n, m, oi, op, total);
    v.root = D->root;
    v.perm = D->perm.data();
    for (std::size_t l = 0; l < r; ++l) v.idx[l] = D->ints.data() + oi[l];
    for (std::size_t l = 0; l + 1 < r; ++l) v.ptr[l] = D->ints.data() + op[l];
    return v;
}

std::size_t Coo::derived_bytes() const {
    std::size_t b = 0;
    for (auto& d : derived_) b += (d->perm.size() + d->ints.size()) * sizeof(std::int32_t);
    return b;
}

}  // namespace logds::AGREE::coo
