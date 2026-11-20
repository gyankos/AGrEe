#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>
namespace logds::AGREE::coo::spgemm {
namespace {
using Clock = std::chrono::steady_clock;
struct Csr { std::vector<std::uint32_t> rp, cols; };
logds::sync::Mutex g_mu;
using Key = std::tuple<std::uint64_t, std::int64_t, std::size_t>;
std::map<Key, std::shared_ptr<Csr>> g_csr; std::vector<Key> g_fifo;
std::map<std::tuple<Key, Key, std::int64_t>, Stats> g_an;
// the CSR index needs row-major keys over the original axes: restore that order if another query left the tensor in a different loop order (one in-place sort, then it stays)
bool identity(const Coo& S) { std::vector<int> id(S.dims.size()); for (std::size_t l = 0; l < id.size(); ++l) id[l] = static_cast<int>(l); S.reorder(id); return true; }
std::shared_ptr<Csr> csr_of(const Coo& S, std::int64_t rows, std::int64_t cols) {
    const Key key{S.pattern_hash(), cols, S.nnz()};
    { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); auto it = g_csr.find(key); if (it != g_csr.end() && static_cast<std::int64_t>(it->second->rp.size()) == rows + 1) return it->second; }
    auto c = std::make_shared<Csr>();
    c->rp.assign(static_cast<std::size_t>(rows) + 1, 0); c->cols.resize(S.nnz());
    const std::uint64_t uc = static_cast<std::uint64_t>(cols);
    for (std::size_t i = 0; i < S.nnz(); ++i) { const std::uint64_t k = S.key[i]; const std::uint64_t r = k / uc; ++c->rp[r + 1]; c->cols[i] = static_cast<std::uint32_t>(k - r * uc); }
    for (std::int64_t i = 0; i < rows; ++i) c->rp[static_cast<std::size_t>(i) + 1] += c->rp[static_cast<std::size_t>(i)];
    logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
    if (g_fifo.size() >= 16) { g_csr.erase(g_fifo.front()); g_fifo.erase(g_fifo.begin()); }
    g_csr[key] = c; g_fifo.push_back(key);
    return c;
}
bool fits(std::int64_t M, std::int64_t K, std::int64_t N, const Coo& A, const Coo& B) { return M < (1ll << 32) && K < (1ll << 32) && N < (1ll << 32) && A.nnz() < (1ull << 32) && B.nnz() < (1ull << 32); }
// emit the touched columns of one row in ascending order: sort the list when it is short against the width, otherwise sweep the stamp array
inline std::size_t emit_cols(std::uint32_t* list, std::size_t cnt, const std::uint32_t* mark, std::uint32_t stamp, std::int64_t N) {
    if (static_cast<double>(cnt) * (std::log2(static_cast<double>(cnt) + 1.0) + 1.0) * 6.0 < static_cast<double>(N)) { std::sort(list, list + cnt); return cnt; }
    std::size_t c = 0;
    for (std::int64_t j = 0; j < N; ++j) if (mark[j] == stamp) list[c++] = static_cast<std::uint32_t>(j);
    return c;
}
}  // namespace
bool analyse(const Coo& A, std::int64_t M, std::int64_t K, const Coo& B, std::int64_t N, Stats& st) {
    if (!identity(A) || !identity(B) || !fits(M, K, N, A, B)) return false;
    const std::tuple<Key, Key, std::int64_t> ck{Key{A.pattern_hash(), K, A.nnz()}, Key{B.pattern_hash(), N, B.nnz()}, M};
    { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); auto it = g_an.find(ck); if (it != g_an.end()) { st = it->second; return true; } }
    const auto ca = csr_of(A, M, K), cb = csr_of(B, K, N);
    double flops = 0, out = 0, rows = 0; const double dN = static_cast<double>(N);
    for (std::int64_t i = 0; i < M; ++i) {
        const std::uint32_t b = ca->rp[static_cast<std::size_t>(i)], e = ca->rp[static_cast<std::size_t>(i) + 1];
        if (b == e) continue;
        double f = 0;
        for (std::uint32_t p = b; p < e; ++p) { const std::uint32_t k = ca->cols[p]; f += cb->rp[k + 1] - cb->rp[k]; }
        flops += f; if (f > 0) { rows += 1; out += dN * (1.0 - std::exp(-f / dN)); }
    }
    st.flops = flops; st.out_nnz = out; st.rows_nonempty = rows;
    logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
    if (g_an.size() > 256) g_an.clear();
    g_an[ck] = st;
    return true;
}
// Per-row choice of accumulator bookkeeping. Rows whose flop count is small against the width N/64 keep a LIST of touched columns (stamp array, branchy first-touch test, sort at the end);
// all other rows set one bit per product in a touched-column BITMAP (unconditional, no branch) and emit by scanning its N/64 words with ctz: O(N/64 + out) and no misprediction (a
// fill of 10-50% mispredicts the per-column test of a plain scan about every other column).
inline bool use_bitmap(std::size_t flops_row, std::int64_t N) { return (static_cast<std::size_t>(N) >> 6) < 8 * flops_row; }
bool multiply(const Coo& A, std::int64_t M, std::int64_t K, const Coo& B, std::int64_t N, Coo& out, bool two_phase, Stats* stats) {
    if (!identity(A) || !identity(B) || !fits(M, K, N, A, B)) return false;
    const auto ca = csr_of(A, M, K), cb = csr_of(B, K, N);
    const std::uint32_t* arp = ca->rp.data(); const std::uint32_t* acol = ca->cols.data(); const std::uint32_t* brp = cb->rp.data(); const std::uint32_t* bcol = cb->cols.data();
    const float* av = A.val.data(); const float* bv = B.val.data();
    const std::size_t W = (static_cast<std::size_t>(N) + 63) >> 6;
    std::vector<std::uint32_t> mark(static_cast<std::size_t>(N), 0), list(static_cast<std::size_t>(N));
    std::vector<std::uint64_t> bits(W, 0);
    std::vector<float> acc(static_cast<std::size_t>(N), 0.f);   // invariant between rows: all zero
    std::uint32_t stamp = 0;
    const Dims odims{M, N};
    auto row_flops = [&](std::int64_t i) { std::size_t f = 0; for (std::uint32_t p = arp[i]; p < arp[i + 1]; ++p) { const std::uint32_t k = acol[p]; f += brp[k + 1] - brp[k]; } return f; };
    const auto t0 = Clock::now();
    // numeric pass for row i into (ok, ov) at offset o; returns the number of entries written
    auto numeric_row = [&](std::int64_t i, std::size_t f, std::uint64_t* ok, float* ov) -> std::size_t {
        const std::uint64_t base = static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(N);
        std::size_t c = 0;
        if (use_bitmap(f, N)) {
            for (std::uint32_t p = arp[i]; p < arp[i + 1]; ++p) {
                const std::uint32_t k = acol[p]; const float a = av[p];
                for (std::uint32_t q = brp[k]; q < brp[k + 1]; ++q) { const std::uint32_t j = bcol[q]; acc[j] += a * bv[q]; bits[j >> 6] |= std::uint64_t{1} << (j & 63); }
            }
            for (std::size_t w = 0; w < W; ++w) {
                std::uint64_t word = bits[w];
                if (!word) continue;
                bits[w] = 0;
                while (word) { const std::uint32_t j = static_cast<std::uint32_t>((w << 6) + static_cast<std::size_t>(__builtin_ctzll(word))); word &= word - 1; ok[c] = base + j; ov[c] = acc[j]; acc[j] = 0.f; ++c; }
            }
            return c;
        }
        ++stamp;
        for (std::uint32_t p = arp[i]; p < arp[i + 1]; ++p) {
            const std::uint32_t k = acol[p]; const float a = av[p];
            for (std::uint32_t q = brp[k]; q < brp[k + 1]; ++q) { const std::uint32_t j = bcol[q]; const float v = a * bv[q]; if (mark[j] != stamp) { mark[j] = stamp; acc[j] = v; list[c++] = j; } else acc[j] += v; }
        }
        std::sort(list.begin(), list.begin() + static_cast<std::ptrdiff_t>(c));
        for (std::size_t x = 0; x < c; ++x) { const std::uint32_t j = list[x]; ok[x] = base + j; ov[x] = acc[j]; acc[j] = 0.f; }
        return c;
    };
    if (two_phase) {
        std::vector<std::size_t> off(static_cast<std::size_t>(M) + 1, 0);
        for (std::int64_t i = 0; i < M; ++i) {   // symbolic: distinct columns per row
            const std::size_t f = row_flops(i); std::size_t cnt = 0;
            if (f == 0) { off[static_cast<std::size_t>(i) + 1] = off[static_cast<std::size_t>(i)]; continue; }
            if (use_bitmap(f, N)) {
                for (std::uint32_t p = arp[i]; p < arp[i + 1]; ++p) { const std::uint32_t k = acol[p]; for (std::uint32_t q = brp[k]; q < brp[k + 1]; ++q) { const std::uint32_t j = bcol[q]; bits[j >> 6] |= std::uint64_t{1} << (j & 63); } }
                for (std::size_t w = 0; w < W; ++w) { cnt += static_cast<std::size_t>(__builtin_popcountll(bits[w])); bits[w] = 0; }
            } else {
                ++stamp;
                for (std::uint32_t p = arp[i]; p < arp[i + 1]; ++p) { const std::uint32_t k = acol[p]; for (std::uint32_t q = brp[k]; q < brp[k + 1]; ++q) { const std::uint32_t j = bcol[q]; if (mark[j] != stamp) { mark[j] = stamp; ++cnt; } } }
            }
            off[static_cast<std::size_t>(i) + 1] = off[static_cast<std::size_t>(i)] + cnt;
        }
        const auto t1 = Clock::now();
        out = Coo::uninitialised(odims, off[static_cast<std::size_t>(M)]);
        std::uint64_t* ok = out.key.data(); float* ov = out.val.data();
        for (std::int64_t i = 0; i < M; ++i) {
            const std::size_t o = off[static_cast<std::size_t>(i)];
            if (off[static_cast<std::size_t>(i) + 1] == o) continue;
            numeric_row(i, row_flops(i), ok + o, ov + o);
        }
        if (stats) { stats->symbolic_ms = std::chrono::duration<double, std::milli>(t1 - t0).count(); stats->numeric_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count(); stats->out_nnz = static_cast<double>(off[static_cast<std::size_t>(M)]); }
        return true;
    }
    std::vector<std::uint64_t> keys; std::vector<float> vals;
    std::vector<std::uint64_t> rk(static_cast<std::size_t>(N)); std::vector<float> rv(static_cast<std::size_t>(N));
    for (std::int64_t i = 0; i < M; ++i) {
        const std::size_t f = row_flops(i);
        if (f == 0) continue;
        const std::size_t c = numeric_row(i, f, rk.data(), rv.data());
        keys.insert(keys.end(), rk.begin(), rk.begin() + static_cast<std::ptrdiff_t>(c)); vals.insert(vals.end(), rv.begin(), rv.begin() + static_cast<std::ptrdiff_t>(c));
    }
    out = Coo::from_sorted_unique(odims, keys, vals);
    if (stats) { stats->numeric_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); stats->out_nnz = static_cast<double>(keys.size()); }
    return true;
}
}  // namespace logds::AGREE::coo::spgemm
