#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star_simd.hpp"
namespace logds::AGREE::coo::star {
namespace {
}  // namespace
namespace {
struct Bits { std::vector<std::uint64_t> w; std::vector<std::uint32_t> pre; };   // pattern bitmap over the linear cell index; pre[i] = set bits in words [0,i)
logds::sync::Mutex g_bmu; std::map<std::tuple<std::uint64_t, std::size_t, std::uint64_t>, std::shared_ptr<Bits>> g_bits;
std::shared_ptr<Bits> bits_of(const Coo& S) {
    const auto key = std::make_tuple(S.pattern_hash(), S.nnz(), S.numel());
    { logds::sync::Guard<logds::sync::Mutex> lk(g_bmu); auto it = g_bits.find(key); if (it != g_bits.end()) return it->second; }
    auto b = std::make_shared<Bits>();
    const std::uint64_t nw = (S.numel() + 63) / 64;
    b->w.assign(nw + 1, 0); b->pre.assign(nw + 2, 0);
    for (std::size_t i = 0; i < S.nnz(); ++i) b->w[S.key[i] >> 6] |= std::uint64_t{1} << (S.key[i] & 63);
    for (std::uint64_t i = 0; i <= nw; ++i) b->pre[i + 1] = b->pre[i] + static_cast<std::uint32_t>(__builtin_popcountll(b->w[i]));
    logds::sync::Guard<logds::sync::Mutex> lk(g_bmu);
    if (g_bits.size() >= 16) g_bits.erase(g_bits.begin());
    g_bits[key] = b; return b;
}
inline std::uint64_t rank_of(const Bits& b, std::uint64_t pos) { return b.pre[pos >> 6] + static_cast<std::uint64_t>(__builtin_popcountll(b.w[pos >> 6] & ((std::uint64_t{1} << (pos & 63)) - 1))); }   // set bits below pos
using clk = std::chrono::steady_clock;
struct Red { std::vector<std::uint64_t> key; std::vector<double> val; };
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define LOGDS_CLONES4 __attribute__((target_clones("avx512f", "avx2,fma", "default")))
#else
#define LOGDS_CLONES4
#endif
inline std::size_t gallop(const std::uint64_t* a, std::size_t lo, std::size_t n, std::uint64_t t);
// float sum of v[0..n) in 16 independent lanes (the lane partials are added in double): the interior of a long group is read as values only, no key is touched
double sum_vals(const float* v, std::size_t n) { return star_simd::sum_run(v, n); }   // float lanes, double across blocks
// out[g] = sum of the g-th contiguous run of `stride` floats, for all g; 8 float lanes per run, the lane partials and the tail are added in double
void dense_reduce(const float* m, std::size_t ngroups, std::size_t stride, double* out) { star_simd::dense_reduce(m, ngroups, stride, out); }
// sum each group of `stride` consecutive key values (private suffix) -> (group id, sum). Long groups (expected length >= 12): the group end is found by galloping on the keys and the
// values are summed as one contiguous run; short groups: one linear scan.
void reduce(const Coo& S, std::uint64_t stride, Red& r) {
    const std::size_t nnz = S.nnz();
    r.key.clear(); r.val.clear(); r.key.reserve(std::min<std::size_t>(nnz, 1u << 22)); r.val.reserve(r.key.capacity());
    const std::uint64_t* k = S.key.data(); const float* v = S.val.data();
    const double expect = static_cast<double>(nnz) * static_cast<double>(stride) / std::max(1.0, static_cast<double>(S.numel()));
    std::size_t i = 0;
    if (expect >= 12.0) {
        while (i < nnz) {
            const std::uint64_t g = k[i] / stride, end = (g + 1) * stride;
            std::size_t j = i;   // group end: count the keys below `end` 32 at a time (branch-free, vectorised); a longer group takes more blocks
            for (;;) {
                const std::size_t m = std::min<std::size_t>(32, nnz - j);
                std::size_t c = 0; for (std::size_t t = 0; t < m; ++t) c += (k[j + t] < end);
                j += c;
                if (c < 32) break;
            }
            r.key.push_back(g); r.val.push_back(sum_vals(v + i, j - i));
            i = j;
        }
        return;
    }
    while (i < nnz) {
        const std::uint64_t g = k[i] / stride, end = (g + 1) * stride;
        double s = 0;
        for (; i < nnz && k[i] < end; ++i) s += v[i];
        r.key.push_back(g); r.val.push_back(s);
    }
}
inline std::size_t gallop(const std::uint64_t* a, std::size_t lo, std::size_t n, std::uint64_t t) {   // first index >= t in a[lo..n)
    if (lo >= n || a[lo] >= t) return lo;
    std::size_t step = 1, hi = lo + 1;
    while (hi < n && a[hi] < t) { lo = hi; step <<= 1; hi = lo + step; }
    return static_cast<std::size_t>(std::lower_bound(a + lo, a + std::min(hi + 1, n), t) - a);
}
}  // namespace
bool shape(const std::string& eq, const std::vector<Arg>& args, Shape& sh) {
    std::vector<float> out; std::vector<std::int64_t>* out_dims = &sh.out_dims;

    const auto arrow = eq.find("->");
    if (arrow == std::string::npos || args.size() < 2 || args.size() > 8) return false;
    std::vector<std::string> ls; { std::size_t p = 0; const std::string lhs = eq.substr(0, arrow); while (true) { const auto c = lhs.find(',', p); ls.push_back(lhs.substr(p, c == std::string::npos ? c : c - p)); if (c == std::string::npos) break; p = c + 1; } }
    const std::string lo = eq.substr(arrow + 2);
    if (ls.size() != args.size()) return false;
    for (const auto& a : args) if (!a.sparse) return false;
    // shared labels: in more than one operand; private: in exactly one and not in the output
    auto count = [&](char c) { int n = 0; for (const auto& l : ls) if (l.find(c) != std::string::npos) ++n; return n; };
    std::string shared; std::vector<std::int64_t> sdims;
    for (char c : ls[0]) if (count(c) > 1) { shared += c; sdims.push_back(args[0].sparse->dims[ls[0].find(c)]); }
    if (shared.empty()) return false;
    std::vector<std::uint64_t> stride(ls.size());
    for (std::size_t i = 0; i < ls.size(); ++i) {
        const std::string& l = ls[i]; const Coo& S = *args[i].sparse;
        const std::vector<int> ord = S.order(); for (std::size_t q = 0; q < ord.size(); ++q) if (ord[q] != static_cast<int>(q)) return false;
        std::string sh; std::uint64_t pr = 1; bool in_private = false;
        for (std::size_t q = 0; q < l.size(); ++q) {
            const char c = l[q];
            if (count(c) > 1) { if (in_private) return false; sh += c; if (S.dims[q] != sdims[shared.find(c)]) return false; }
            else { if (lo.find(c) != std::string::npos) return false; in_private = true; pr *= static_cast<std::uint64_t>(S.dims[q]); }
        }
        if (sh != shared) return false;   // same shared labels, same order, in every operand
        stride[i] = pr;
    }
    if (lo.size() > shared.size() || shared.compare(0, lo.size(), lo) != 0) return false;
    std::uint64_t outer = 1, inner = 1;   // shared key = out index * inner + rest
    for (std::size_t q = 0; q < shared.size(); ++q) (q < lo.size() ? outer : inner) *= static_cast<std::uint64_t>(sdims[q]);
    if (out_dims) { out_dims->assign(sdims.begin(), sdims.begin() + static_cast<std::ptrdiff_t>(lo.size())); }
    sh.k = static_cast<int>(ls.size()); sh.nsh = static_cast<double>(outer * inner); sh.outer = static_cast<double>(outer);
    sh.nnz = 0; sh.cells = 0; sh.red_est = 0;
    for (std::size_t i = 0; i < ls.size(); ++i) { const double n = static_cast<double>(args[i].sparse->nnz()); sh.nnz += n; sh.cells += static_cast<double>(args[i].sparse->numel()); sh.red_est += sh.nsh * (1.0 - std::exp(-n / sh.nsh)); }
    return true;
}
bool run(const std::string& eq, const std::vector<Arg>& args, std::vector<float>& out, std::vector<std::int64_t>* out_dims, Stats* st, bool dense_mirror, bool bitmap) {
    const auto arrow = eq.find("->");
    if (arrow == std::string::npos || args.size() < 2 || args.size() > 8) return false;
    std::vector<std::string> ls; { std::size_t p = 0; const std::string lhs = eq.substr(0, arrow); while (true) { const auto c = lhs.find(',', p); ls.push_back(lhs.substr(p, c == std::string::npos ? c : c - p)); if (c == std::string::npos) break; p = c + 1; } }
    const std::string lo = eq.substr(arrow + 2);
    if (ls.size() != args.size()) return false;
    for (const auto& a : args) if (!a.sparse) return false;
    // shared labels: in more than one operand; private: in exactly one and not in the output
    auto count = [&](char c) { int n = 0; for (const auto& l : ls) if (l.find(c) != std::string::npos) ++n; return n; };
    std::string shared; std::vector<std::int64_t> sdims;
    for (char c : ls[0]) if (count(c) > 1) { shared += c; sdims.push_back(args[0].sparse->dims[ls[0].find(c)]); }
    if (shared.empty()) return false;
    std::vector<std::uint64_t> stride(ls.size());
    for (std::size_t i = 0; i < ls.size(); ++i) {
        const std::string& l = ls[i]; const Coo& S = *args[i].sparse;
        const std::vector<int> ord = S.order(); for (std::size_t q = 0; q < ord.size(); ++q) if (ord[q] != static_cast<int>(q)) return false;
        std::string sh; std::uint64_t pr = 1; bool in_private = false;
        for (std::size_t q = 0; q < l.size(); ++q) {
            const char c = l[q];
            if (count(c) > 1) { if (in_private) return false; sh += c; if (S.dims[q] != sdims[shared.find(c)]) return false; }
            else { if (lo.find(c) != std::string::npos) return false; in_private = true; pr *= static_cast<std::uint64_t>(S.dims[q]); }
        }
        if (sh != shared) return false;   // same shared labels, same order, in every operand
        stride[i] = pr;
    }
    if (lo.size() > shared.size() || shared.compare(0, lo.size(), lo) != 0) return false;
    std::uint64_t outer = 1, inner = 1;   // shared key = out index * inner + rest
    for (std::size_t q = 0; q < shared.size(); ++q) (q < lo.size() ? outer : inner) *= static_cast<std::uint64_t>(sdims[q]);
    if (out_dims) { out_dims->assign(sdims.begin(), sdims.begin() + static_cast<std::ptrdiff_t>(lo.size())); }
    out.assign(static_cast<std::size_t>(outer), 0.f);
    const auto t0 = clk::now();
    const std::size_t k = ls.size();
    std::vector<Red> R(k);
    if (bitmap) {   // dense reduced vectors over the shared space, values read as contiguous packed runs
        const std::size_t nsh = static_cast<std::size_t>(outer * inner);
        std::vector<std::vector<double>> D(k, std::vector<double>(nsh));
        for (std::size_t i = 0; i < k; ++i) {
            const auto B = bits_of(*args[i].sparse); const float* v = args[i].sparse->val.data();
            std::uint64_t lo_r = 0;
            for (std::size_t g = 0; g < nsh; ++g) { const std::uint64_t hi_r = rank_of(*B, (g + 1) * stride[i]); D[i][g] = hi_r > lo_r ? sum_vals(v + lo_r, hi_r - lo_r) : 0.0; lo_r = hi_r; }
        }
        const auto t1m = clk::now();
        std::vector<double> acc(static_cast<std::size_t>(outer), 0.0);
        for (std::size_t o = 0; o < acc.size(); ++o) { double a = 0; for (std::size_t r = 0; r < inner; ++r) { double pr = 1; for (std::size_t i = 0; i < k; ++i) pr *= D[i][o * inner + r]; a += pr; } acc[o] = a; }
        for (std::size_t o = 0; o < acc.size(); ++o) out[o] = static_cast<float>(acc[o]);
        if (st) { const auto t2 = clk::now(); st->k = static_cast<int>(k); st->reduce_ms = std::chrono::duration<double, std::milli>(t1m - t0).count(); st->merge_ms = std::chrono::duration<double, std::milli>(t2 - t1m).count(); st->nnz_total = 0; for (std::size_t i = 0; i < k; ++i) st->nnz_total += static_cast<double>(args[i].sparse->nnz()); st->red_len_total = static_cast<double>(nsh * k); st->red_len_min = static_cast<double>(nsh); st->matches = static_cast<double>(nsh); }
        return true;
    }
    if (dense_mirror) {   // dense reduced vectors over the whole shared space (keys implicit): reduce = contiguous run sums
        const std::size_t nsh = static_cast<std::size_t>(outer * inner);
        std::vector<std::vector<double>> D(k, std::vector<double>(nsh));
        for (std::size_t i = 0; i < k; ++i) { const FloatBuf m = args[i].sparse->dense_mirror(); dense_reduce(m.data(), nsh, static_cast<std::size_t>(stride[i]), D[i].data()); }
        const auto t1m = clk::now();
        std::vector<double> acc(static_cast<std::size_t>(outer), 0.0);
        for (std::size_t o = 0; o < acc.size(); ++o) { double a = 0; for (std::size_t r = 0; r < inner; ++r) { double pr = 1; for (std::size_t i = 0; i < k; ++i) pr *= D[i][o * inner + r]; a += pr; } acc[o] = a; }
        for (std::size_t o = 0; o < acc.size(); ++o) out[o] = static_cast<float>(acc[o]);
        if (st) { const auto t2 = clk::now(); st->k = static_cast<int>(k); st->reduce_ms = std::chrono::duration<double, std::milli>(t1m - t0).count(); st->merge_ms = std::chrono::duration<double, std::milli>(t2 - t1m).count(); st->nnz_total = 0; for (std::size_t i = 0; i < k; ++i) st->nnz_total += static_cast<double>(args[i].sparse->nnz()); st->red_len_total = static_cast<double>(nsh * k); st->red_len_min = static_cast<double>(nsh); st->matches = static_cast<double>(nsh); }
        return true;
    }
    for (std::size_t i = 0; i < k; ++i) reduce(*args[i].sparse, stride[i], R[i]);
    const auto t1 = clk::now();
    // intersect, driving from the shortest list
    std::size_t drv = 0; for (std::size_t i = 1; i < k; ++i) if (R[i].key.size() < R[drv].key.size()) drv = i;
    std::vector<std::size_t> pos(k, 0);
    std::vector<double> acc(static_cast<std::size_t>(outer), 0.0);
    double matches = 0;
    for (std::size_t j = 0; j < R[drv].key.size(); ++j) {
        const std::uint64_t t = R[drv].key[j]; double prod = R[drv].val[j]; bool ok = true;
        for (std::size_t i = 0; i < k && ok; ++i) {
            if (i == drv) continue;
            pos[i] = gallop(R[i].key.data(), pos[i], R[i].key.size(), t);
            if (pos[i] >= R[i].key.size()) { j = R[drv].key.size(); ok = false; break; }
            if (R[i].key[pos[i]] != t) ok = false; else prod *= R[i].val[pos[i]];
        }
        if (ok) { acc[static_cast<std::size_t>(t / inner)] += prod; matches += 1; }
    }
    for (std::size_t o = 0; o < acc.size(); ++o) out[o] = static_cast<float>(acc[o]);
    if (st) {
        const auto t2 = clk::now();
        st->k = static_cast<int>(k); st->matches = matches; st->reduce_ms = std::chrono::duration<double, std::milli>(t1 - t0).count(); st->merge_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        st->red_len_total = 0; st->nnz_total = 0; st->red_len_min = 1e300;
        for (std::size_t i = 0; i < k; ++i) { st->red_len_total += static_cast<double>(R[i].key.size()); st->nnz_total += static_cast<double>(args[i].sparse->nnz()); st->red_len_min = std::min(st->red_len_min, static_cast<double>(R[i].key.size())); }
    }
    return true;
}
}  // namespace logds::AGREE::coo::star
