// csf.cpp - Compressed Sparse Fibers and the sort-merge multiway join (see csf.hpp for the model).
#include "logds/AGREE/utilities/simd_pragma.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_simd.hpp"

#include <deque>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace logds::AGREE::csf {

std::size_t Tensor::bytes() const {
    std::size_t b = vals.size() * sizeof(float);
    for (auto& v : idx) b += v.size() * sizeof(std::int32_t);
    for (auto& v : ptr) b += v.size() * sizeof(std::int32_t);
    return b;
}

std::size_t count_nonzero(const float* p, std::size_t n) {
    std::size_t c = 0;
LOGDS_OMP_SIMD(reduction(+ : c))
    for (std::size_t i = 0; i < n; ++i) c += p[i] != 0.f;
    return c;
}

bool all_finite(const float* p, std::size_t n) {
    std::uint32_t bad = 0;
LOGDS_OMP_SIMD(reduction(| : bad))
    for (std::size_t i = 0; i < n; ++i) bad |= ((std::bit_cast<std::uint32_t>(p[i]) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    return bad == 0;
}

void scan(const float* p, std::size_t n, std::size_t& nnz, bool& finite) {
    std::size_t c = 0;
    std::uint32_t bad = 0;
LOGDS_OMP_SIMD(reduction(+ : c) reduction(| : bad))
    for (std::size_t i = 0; i < n; ++i) {
        c += p[i] != 0.f;
        bad |= ((std::bit_cast<std::uint32_t>(p[i]) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    }
    nnz = c;
    finite = bad == 0;
}

std::vector<double> occupancy(const float* data, const IntShape& shape, std::size_t budget) {
    const int R = static_cast<int>(shape.size());
    std::vector<double> occ(static_cast<std::size_t>(R), 1.0);
    std::size_t total = 1;
    for (auto d : shape) total *= static_cast<std::size_t>(d);
    if (R == 0 || total == 0) return occ;
    const std::int64_t inner = shape[static_cast<std::size_t>(R - 1)];
    const std::size_t rows = total / static_cast<std::size_t>(inner);
    // Stratified (systematic) sample of rows: all rows when the tensor fits the budget, otherwise `budget / inner` evenly spaced ones.
    const std::size_t want = std::max<std::size_t>(1, budget / static_cast<std::size_t>(inner));
    const std::size_t take = std::min(rows, want);
    const bool exact = take == rows;
    std::vector<std::vector<char>> seen(static_cast<std::size_t>(R)), covered(static_cast<std::size_t>(R));
    for (int a = 0; a < R; ++a) {
        seen[static_cast<std::size_t>(a)].assign(static_cast<std::size_t>(shape[static_cast<std::size_t>(a)]), 0);
        covered[static_cast<std::size_t>(a)].assign(static_cast<std::size_t>(shape[static_cast<std::size_t>(a)]), 0);
    }
    std::size_t nz_seen = 0, nonempty_rows = 0;
    std::vector<std::uint32_t> col_rows(static_cast<std::size_t>(inner), 0);  // in how many sampled rows each inner coordinate occurs (incidence counts)
    for (std::size_t t = 0; t < take; ++t) {
        const std::size_t r = exact ? t : static_cast<std::size_t>((static_cast<double>(t) + 0.5) * static_cast<double>(rows) / static_cast<double>(take));
        const float* row = data + r * static_cast<std::size_t>(inner);
        bool any = false;
        for (std::int64_t j = 0; j < inner; ++j) {
            if ((j & 15) == 0 && j + 16 <= inner) {  // skip a 64-byte all-zero block
                std::uint32_t bits[16], acc = 0;
                std::memcpy(bits, row + j, sizeof bits);
                for (int q = 0; q < 16; ++q) acc |= bits[q] << 1;
                if (acc == 0) { j += 15; continue; }
            }
            if (row[j] != 0.f) { seen[static_cast<std::size_t>(R - 1)][static_cast<std::size_t>(j)] = 1; ++col_rows[static_cast<std::size_t>(j)]; any = true; ++nz_seen; }
        }
        nonempty_rows += any ? 1 : 0;
        std::size_t rem = r;  // prefix coordinates of row r
        for (int a = R - 2; a >= 0; --a) {
            const std::size_t c = rem % static_cast<std::size_t>(shape[static_cast<std::size_t>(a)]);
            rem /= static_cast<std::size_t>(shape[static_cast<std::size_t>(a)]);
            covered[static_cast<std::size_t>(a)][c] = 1;
            if (any) seen[static_cast<std::size_t>(a)][c] = 1;
        }
    }
    if (nz_seen == 0) return occ;  // nothing observed: stay with the uniform model
    for (int a = 0; a + 1 < R; ++a) {  // prefix axes: non-empty slices among the slices the sample touched
        std::size_t cov = 0, ne = 0;
        for (std::size_t i = 0; i < seen[static_cast<std::size_t>(a)].size(); ++i) { cov += covered[static_cast<std::size_t>(a)][i]; ne += seen[static_cast<std::size_t>(a)][i]; }
        if (cov) occ[static_cast<std::size_t>(a)] = static_cast<double>(ne) / static_cast<double>(cov);
    }
    std::size_t cols = 0, f1 = 0, f2 = 0;
    for (auto c : col_rows) { cols += c > 0; f1 += c == 1; f2 += c == 2; }
    double est = static_cast<double>(cols);
    if (!exact && nonempty_rows >= 2) {  // Chao2 incidence estimator of the distinct inner coordinates over ALL rows: unseen ~ f1^2 / (2 f2)
        const double k = static_cast<double>(nonempty_rows), f = static_cast<double>(f1);
        est += (k - 1.0) / k * (f2 > 0 ? f * f / (2.0 * static_cast<double>(f2)) : f * (f - 1.0) / 2.0);
    }
    occ[static_cast<std::size_t>(R - 1)] = std::min(1.0, est / static_cast<double>(inner));
    return occ;
}

Tensor from_dense(const float* data, const IntShape& shape, const std::vector<int>& level_axis, std::size_t nnz_hint) {
    const int R = static_cast<int>(shape.size());
    if (R < 1 || level_axis.size() != shape.size()) throw std::invalid_argument("csf::from_dense: order must be >= 1 and level_axis a permutation");
    std::vector<std::int64_t> st(static_cast<std::size_t>(R), 1);
    for (int a = R - 2; a >= 0; --a) st[static_cast<std::size_t>(a)] = st[static_cast<std::size_t>(a) + 1] * shape[static_cast<std::size_t>(a) + 1];
    Tensor t;
    t.dims.resize(static_cast<std::size_t>(R));
    t.idx.resize(static_cast<std::size_t>(R));
    t.ptr.resize(static_cast<std::size_t>(R > 1 ? R - 1 : 0));
    std::vector<std::int64_t> sl(static_cast<std::size_t>(R));
    for (int l = 0; l < R; ++l) {
        t.dims[static_cast<std::size_t>(l)] = shape[static_cast<std::size_t>(level_axis[static_cast<std::size_t>(l)])];
        sl[static_cast<std::size_t>(l)] = st[static_cast<std::size_t>(level_axis[static_cast<std::size_t>(l)])];
    }
    for (auto d : t.dims)
        if (d == 0) {
            for (int l = 0; l + 1 < R; ++l) t.ptr[static_cast<std::size_t>(l)].push_back(0);
            return t;
        }
    const int P = R - 1;  // prefix levels
    if (nnz_hint) {       // every level has at most nnz nodes: one allocation instead of repeated growth
        t.vals.reserve(nnz_hint);
        for (int l = 0; l < R; ++l) t.idx[static_cast<std::size_t>(l)].reserve(nnz_hint);
        for (int l = 0; l < P; ++l) t.ptr[static_cast<std::size_t>(l)].reserve(nnz_hint + 1);
    }
    const std::int64_t inner = t.dims[static_cast<std::size_t>(R - 1)], istr = sl[static_cast<std::size_t>(R - 1)];
    std::vector<std::int64_t> c(static_cast<std::size_t>(P), 0), prev(static_cast<std::size_t>(P), -1);
    std::int64_t off = 0;
    bool emitted = false;
    for (;;) {
        const float* row = data + off;
        bool row_open = false;  // the prefix of this row has been emitted (decided once per row, not per non-zero)
        for (std::int64_t j = 0; j < inner; ++j) {
            if (istr == 1 && (j & 15) == 0 && j + 16 <= inner) {  // contiguous row: skip 16 zeros at a time
                std::uint32_t bits[16], acc = 0;  // a 64-byte block with every bit but the sign clear is all (+/-) zero
                std::memcpy(bits, row + j, sizeof bits);
                for (int q = 0; q < 16; ++q) acc |= bits[q] << 1;
                if (acc == 0) { j += 15; continue; }
            }
            const float v = row[j * istr];
            if (v == 0.f) continue;
            if (!row_open) {
                int first = P;  // first prefix level that differs from the last emitted prefix
                if (!emitted) first = 0;
                else
                    for (int l = 0; l < P; ++l)
                        if (c[static_cast<std::size_t>(l)] != prev[static_cast<std::size_t>(l)]) { first = l; break; }
                for (int l = first; l < P; ++l) {
                    t.idx[static_cast<std::size_t>(l)].push_back(static_cast<std::int32_t>(c[static_cast<std::size_t>(l)]));
                    t.ptr[static_cast<std::size_t>(l)].push_back(static_cast<std::int32_t>(t.idx[static_cast<std::size_t>(l) + 1].size()));
                    prev[static_cast<std::size_t>(l)] = c[static_cast<std::size_t>(l)];
                }
                emitted = true;
                row_open = true;
            }
            t.idx[static_cast<std::size_t>(R - 1)].push_back(static_cast<std::int32_t>(j));
            t.vals.push_back(v);
        }
        int l = P - 1;  // odometer over the prefix levels
        for (; l >= 0; --l) {
            ++c[static_cast<std::size_t>(l)];
            off += sl[static_cast<std::size_t>(l)];
            if (c[static_cast<std::size_t>(l)] < t.dims[static_cast<std::size_t>(l)]) break;
            off -= sl[static_cast<std::size_t>(l)] * t.dims[static_cast<std::size_t>(l)];
            c[static_cast<std::size_t>(l)] = 0;
        }
        if (l < 0) break;
    }
    for (int l = 0; l < P; ++l) t.ptr[static_cast<std::size_t>(l)].push_back(static_cast<std::int32_t>(t.idx[static_cast<std::size_t>(l) + 1].size()));
    return t;
}

void Tensor::to_dense(float* out) const {
    std::size_t total = 1;
    for (auto d : dims) total *= static_cast<std::size_t>(d);
    std::fill(out, out + total, 0.f);
    const int R = static_cast<int>(order());
    std::vector<std::int64_t> st(static_cast<std::size_t>(R), 1);
    for (int l = R - 2; l >= 0; --l) st[static_cast<std::size_t>(l)] = st[static_cast<std::size_t>(l) + 1] * dims[static_cast<std::size_t>(l) + 1];
    struct Rec {
        const Tensor& t; const std::vector<std::int64_t>& st; float* out;
        void go(int l, std::int32_t lo, std::int32_t hi, std::int64_t base) const {
            const int last = static_cast<int>(t.order()) - 1;
            for (std::int32_t n = lo; n < hi; ++n) {
                const std::int64_t o = base + t.idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(n)] * st[static_cast<std::size_t>(l)];
                if (l == last) out[o] = t.vals[static_cast<std::size_t>(n)];
                else go(l + 1, t.ptr[static_cast<std::size_t>(l)][static_cast<std::size_t>(n)], t.ptr[static_cast<std::size_t>(l)][static_cast<std::size_t>(n) + 1], o);
            }
        }
    };
    if (!idx.empty() && !idx[0].empty()) Rec{*this, st, out}.go(0, 0, static_cast<std::int32_t>(idx[0].size()), 0);
}

namespace {

// first position in [i, end) whose key is >= v (exponential search from i, then binary search)
inline std::int32_t gallop(const std::int32_t* a, std::int32_t i, std::int32_t end, std::int32_t v) {
    if (i >= end || a[i] >= v) return i;
    std::int32_t step = 1, lo = i;
    while (lo + step < end && a[lo + step] < v) {
        lo += step;
        step <<= 1;
    }
    std::int32_t hi = std::min<std::int32_t>(lo + step, end);  // a[lo] < v, answer in (lo, hi]
    ++lo;
    while (lo < hi) {
        const std::int32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

int env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return e && *e ? std::atoi(e) : dflt;
}
Tuning make_tuning() {
    Tuning t;
    if (const char* e = std::getenv("LOGDS_MERGE")) t.adaptive = std::string(e) != "gallop";
    if (const char* e = std::getenv("LOGDS_BITMAP")) t.bitmaps = std::string(e) != "off";
    t.ratio = env_int("LOGDS_T_RATIO", t.ratio);
    t.simd_min = env_int("LOGDS_T_SIMD_MIN", t.simd_min);
    t.bm_div = env_int("LOGDS_T_BM_DIV", t.bm_div);
    t.bm_min = env_int("LOGDS_T_BM_MIN", t.bm_min);
    t.flush = std::max(1, env_int("LOGDS_FLUSH", t.flush));
    if (const char* e = std::getenv("LOGDS_PRECISION")) { const std::string v(e); t.precision = v == "exact" ? 2 : v == "balanced" ? 1 : v == "auto" ? 3 : 0; }
    if (const char* e = std::getenv("LOGDS_GROUP")) t.group = std::string(e) != "0";
    if (const char* e = std::getenv("LOGDS_FMA")) t.fma = std::string(e) == "1";
    return t;
}
Tuning kT = make_tuning();  // mutable between runs (benchmarks compare variants in one process); never changed during a join

// Strategy for a pair of fibres at one label (la, lb = lengths; slot0/slot1 = bitmap slot or -1):
// 0 leapfrog galloping (skewed sizes), 1 contiguous run (offset jump), 2 tiny balanced (linear merge), 3 balanced and long (SIMD block merge),
// 4 both bitmaps (AND + rank), 5 fibre 0 is an array probing the bitmap of fibre 1, 6 the reverse.
inline int pair_strategy(const std::int32_t* const* ix, const std::int32_t* cur, const std::int32_t* end, int slot0, int slot1) {
    const std::int32_t la = end[0] - cur[0], lb = end[1] - cur[1];
    if (ix[0][end[0] - 1] - ix[0][cur[0]] == la - 1 || ix[1][end[1] - 1] - ix[1][cur[1]] == lb - 1) return 1;
    if (slot0 >= 0 && slot1 >= 0) return 4;
    if (slot1 >= 0) return 5;
    if (slot0 >= 0) return 6;
    const std::int32_t lo = std::min(la, lb), hi = std::max(la, lb);
    if (hi > static_cast<std::int64_t>(kT.ratio) * lo) return 0;
    return lo >= kT.simd_min ? 3 : 2;
}

std::atomic<int> g_prec_ovr{-1};
inline int prec() { const int o = g_prec_ovr.load(std::memory_order_relaxed); return o >= 0 ? o : (kT.precision == 3 ? 0 : kT.precision); }   // auto without a per-call decision = fast
struct Join {
    int D = 0, nops = 0, n_out = 0, n_contr_end = 0;  // depths [0,n_out) outer output labels, [n_out,n_contr_end) contracted, [n_contr_end,D) inner output labels
    const std::int64_t* size = nullptr;
    const Operand* ops = nullptr;
    float* out = nullptr;
    std::int64_t out_stride[kMaxDepth] = {};
    // per depth: which operands iterate (sparse) / index (dense) the label
    int ns[kMaxDepth] = {}, nd[kMaxDepth] = {};
    int sop[kMaxDepth][kMaxOps] = {}, dop[kMaxDepth][kMaxOps] = {};
    std::int64_t dstride[kMaxDepth][kMaxOps] = {};
    // per operand
    const float* vals[kMaxOps] = {};
    const std::int32_t* perm[kMaxOps] = {};
    const float* dense[kMaxOps] = {};
    int last_level[kMaxOps] = {};
    // state
    std::int32_t lo[kMaxOps] = {}, hi[kMaxOps] = {}, leaf[kMaxOps] = {}, fid[kMaxOps] = {};  // fid: id of the fibre [lo, hi) = its parent node (bitmap lookup)
    std::int64_t doff[kMaxOps] = {};
    int slot_[2] = {-1, -1}, strat_ = 0;  // scratch of the pair intersection (set per call of iterate)
    std::size_t visits = 0;
    SparseOut* so = nullptr;  // sparse-output mode: emit (key, value) for every output cell with a non-empty join
    bool hit = false;
    std::vector<float> scratch;           // sparse-output mode with inner (dense) output labels: one compact row block, flushed per outer prefix
    std::vector<std::uint64_t> cell_off;  // real key offset of every cell of the block
    // precision modes (one inner output label): the row is accumulated in a private buffer, float blocks of kFlush terms flushed to a double row (balanced) or straight into the double row (exact)
    // range restriction of one label (a slab of the leading output label): the fibres of the sparse owners are clipped to [rlo, rhi) before the label is iterated
    bool has_range[kMaxDepth] = {};
    std::int64_t rlo[kMaxDepth] = {}, rhi[kMaxDepth] = {};
    bool overflow_ = false;     // free-order sink reached hard_cap_: the pass unwinds (the caller re-runs it with a narrower slab)
    std::size_t hard_cap_ = 0;
    bool free_ = false;  // free loop order (contracted labels may precede output labels): every leaf adds (key, value) to the sink / to out[key]
    int rowmode_ = 0, rowcnt_ = 0;
    // block-hybrid row kernel (sparse A x dense B -> row): the last contracted fibre is consumed 4 non-zeros at a time, the output row stays in registers for the 4 updates
    bool grp_ok_ = false;
    int gs_ = 0, gt_ = 0;   // sparse operand / dense operand
    std::vector<float> frow;
    std::vector<double> drow;

    template <class F>
    inline void iterate(int d, F&& f) {
        const int S = ns[d], N = nd[d];
        std::int64_t dbase[kMaxOps];
        for (int k = 0; k < N; ++k) dbase[k] = doff[dop[d][k]];
        if (S == 0) {  // dense co-iteration over the full range of the label
            const std::int64_t n = has_range[d] ? std::min<std::int64_t>(size[d], rhi[d]) : size[d];
            for (std::int64_t v = has_range[d] ? rlo[d] : 0; v < n; ++v) {
                for (int k = 0; k < N; ++k) doff[dop[d][k]] = dbase[k] + v * dstride[d][k];
                ++visits;
                f(v);
            }
            for (int k = 0; k < N; ++k) doff[dop[d][k]] = dbase[k];
            return;
        }
        const std::int32_t* ix[kMaxOps];
        const std::int32_t* pp[kMaxOps];  // child pointers (null at the last level)
        std::int32_t cur[kMaxOps] = {}, end[kMaxOps] = {}, saved_lo[kMaxOps], saved_hi[kMaxOps], saved_fid[kMaxOps];
        int dr = 0;
        // the range of an operand's current level must survive the descent below this label (the same level is iterated again for the next
        // value of an outer label that the operand does not own), so it is restored on exit
        for (int k = 0; k < S; ++k) {
            const int op = sop[d][k];
            const int lv = ops[op].level_of_depth[static_cast<std::size_t>(d)];
            const View& t = *ops[op].sparse;
            ix[k] = t.idx[lv];
            pp[k] = lv == last_level[op] ? nullptr : t.ptr[lv];
            cur[k] = saved_lo[k] = lo[op];
            end[k] = saved_hi[k] = hi[op];
            saved_fid[k] = fid[op];
            if (has_range[d]) {   // clip the fibre to the slab [rlo, rhi) (binary search on the sorted coordinates)
                const std::int32_t* b = ix[k];
                cur[k] = static_cast<std::int32_t>(std::lower_bound(b + cur[k], b + end[k], static_cast<std::int32_t>(std::min<std::int64_t>(rlo[d], INT32_MAX))) - b);
                end[k] = static_cast<std::int32_t>(std::lower_bound(b + cur[k], b + end[k], static_cast<std::int32_t>(std::min<std::int64_t>(rhi[d], INT32_MAX))) - b);
            }
            if (end[k] - cur[k] < end[dr] - cur[dr]) dr = k;
        }
        auto take = [&](int k, std::int32_t q) {
            const int op = sop[d][k];
            if (pp[k]) { lo[op] = pp[k][q]; hi[op] = pp[k][q + 1]; fid[op] = q; }
            else leaf[op] = q;
        };
        if (S == 1) {
            for (std::int32_t q = cur[0]; q < end[0]; ++q) {
                const std::int64_t v = ix[0][q];
                take(0, q);
                for (int k = 0; k < N; ++k) doff[dop[d][k]] = dbase[k] + v * dstride[d][k];
                ++visits;
                f(v);
            }
        } else if (S == 2 && kT.adaptive && end[0] > cur[0] && end[1] > cur[1] &&
                   [&] {  // look up the bitmap slots of the two fibres, then pick the strategy
                       int sl[2] = {-1, -1};
                       if (kT.bitmaps)
                           for (int k = 0; k < 2; ++k) {
                               const int op = sop[d][k];
                               const View& t = *ops[op].sparse;
                               const int lv = ops[op].level_of_depth[static_cast<std::size_t>(d)];
                               if (t.bm_slot[lv]) sl[k] = t.bm_slot[lv][fid[op]];
                           }
                       slot_[0] = sl[0];
                       slot_[1] = sl[1];
                       strat_ = pair_strategy(ix, cur, end, sl[0], sl[1]);
                       return strat_ != 0;
                   }()) {
            const int strat = strat_;
            auto emit = [&](std::int32_t u, std::int32_t p0, std::int32_t p1) {
                take(0, p0);
                take(1, p1);
                for (int k = 0; k < N; ++k) doff[dop[d][k]] = dbase[k] + static_cast<std::int64_t>(u) * dstride[d][k];
                ++visits;
                f(static_cast<std::int64_t>(u));
            };
            if (strat == 1) {  // one fibre is a contiguous run of coordinates: position = coordinate - first, no search; the other fibre is clipped to the run
                const std::int32_t la = end[0] - cur[0], lb = end[1] - cur[1];
                const bool run0 = ix[0][end[0] - 1] - ix[0][cur[0]] == la - 1, run1 = ix[1][end[1] - 1] - ix[1][cur[1]] == lb - 1;
                const int drv = (run0 && !run1) ? 1 : (run1 && !run0) ? 0 : (la <= lb ? 0 : 1), oth = 1 - drv;
                const std::int32_t first = ix[oth][cur[oth]], last = ix[oth][end[oth] - 1];
                for (std::int32_t q = gallop(ix[drv], cur[drv], end[drv], first); q < end[drv] && ix[drv][q] <= last; ++q) {
                    const std::int32_t u = ix[drv][q], po = cur[oth] + (u - first);
                    if (drv == 0) emit(u, q, po); else emit(u, po, q);
                }
            } else if (strat == 4) {  // both bitmaps: word-parallel AND, positions = fibre start + rank
                const View& t0 = *ops[sop[d][0]].sparse;
                const View& t1 = *ops[sop[d][1]].sparse;
                const int l0 = ops[sop[d][0]].level_of_depth[static_cast<std::size_t>(d)], l1 = ops[sop[d][1]].level_of_depth[static_cast<std::size_t>(d)];
                const std::size_t W0 = static_cast<std::size_t>(t0.bm_words[l0]), W1 = static_cast<std::size_t>(t1.bm_words[l1]), W = std::min(W0, W1);
                const std::uint64_t* A = t0.bm_bits[l0] + static_cast<std::size_t>(slot_[0]) * W0;
                const std::uint64_t* B = t1.bm_bits[l1] + static_cast<std::size_t>(slot_[1]) * W1;
                const std::uint32_t* pA = t0.bm_pre[l0] + static_cast<std::size_t>(slot_[0]) * (W0 + 1);
                const std::uint32_t* pB = t1.bm_pre[l1] + static_cast<std::size_t>(slot_[1]) * (W1 + 1);
                std::size_t st[2] = {static_cast<std::size_t>(std::max(ix[0][cur[0]], ix[1][cur[1]]) >> 6), 0};  // words before the first common coordinate are empty
                const std::size_t w_end = std::min<std::size_t>(W, static_cast<std::size_t>(std::min(ix[0][end[0] - 1], ix[1][end[1] - 1]) >> 6) + 1);
                std::int32_t bu[256], ba[256], bb[256];
                while (st[0] < w_end) {
                    const std::size_t n = simd::bitmap_and_rank(A, pA, B, pB, st, w_end, bu, ba, bb, 256);
                    for (std::size_t m = 0; m < n; ++m) emit(bu[m], cur[0] + ba[m], cur[1] + bb[m]);
                    if (st[1]) break;
                }
            } else if (strat == 5 || strat == 6) {  // array probes the other fibre's bitmap: O(1) per entry of the array
                const int arr = strat == 5 ? 0 : 1, bm = 1 - arr;
                const View& tb = *ops[sop[d][bm]].sparse;
                const int lb_ = ops[sop[d][bm]].level_of_depth[static_cast<std::size_t>(d)];
                const std::size_t Wb = static_cast<std::size_t>(tb.bm_words[lb_]);
                const std::uint64_t* B = tb.bm_bits[lb_] + static_cast<std::size_t>(slot_[bm]) * Wb;
                const std::uint32_t* pB = tb.bm_pre[lb_] + static_cast<std::size_t>(slot_[bm]) * (Wb + 1);
                std::size_t st[2] = {0, 0};
                std::int32_t qa[256], rb[256];
                const std::int32_t* base = ix[arr] + cur[arr];
                const std::size_t na = static_cast<std::size_t>(end[arr] - cur[arr]);
                while (st[0] < na) {
                    const std::size_t n = simd::bitmap_probe(base, na, st, B, pB, qa, rb, 256);
                    for (std::size_t m = 0; m < n; ++m) {
                        const std::int32_t pa = cur[arr] + qa[m], pb = cur[bm] + rb[m];
                        if (arr == 0) emit(ix[0][pa], pa, pb); else emit(ix[1][pa], pb, pa);
                    }
                    if (st[1]) break;
                }
            } else {
                std::int32_t a = cur[0], b = cur[1];
                const std::int32_t *x = ix[0], *y = ix[1];
                if (strat == 3) {  // balanced, both >= simd_min entries: SIMD block merge (Highway), then a scalar tail
                    std::size_t ij[3] = {static_cast<std::size_t>(a), static_cast<std::size_t>(b), 0};
                    std::int32_t pa_[256], pb_[256];
                    for (;;) {
                        const std::size_t n = simd::intersect_blocks(x, static_cast<std::size_t>(end[0]), y, static_cast<std::size_t>(end[1]), ij, pa_, pb_, 248);
                        for (std::size_t m = 0; m < n; ++m) emit(x[pa_[m]], pa_[m], pb_[m]);
                        if (ij[2]) break;
                    }
                    a = static_cast<std::int32_t>(ij[0]);
                    b = static_cast<std::int32_t>(ij[1]);
                }
                while (a < end[0] && b < end[1]) {  // linear two-pointer merge (tiny balanced fibres, and the SIMD tail)
                    const std::int32_t u = x[a], w = y[b];
                    if (u < w) { ++a; continue; }
                    if (u > w) { ++b; continue; }
                    emit(u, a, b);
                    ++a;
                    ++b;
                }
            }
        } else {
            std::int32_t p = cur[dr];
            while (p < end[dr]) {
                const std::int32_t v = ix[dr][p];
                bool match = true;
                for (int k = 0; k < S; ++k) {
                    if (k == dr) continue;
                    cur[k] = gallop(ix[k], cur[k], end[k], v);
                    if (cur[k] == end[k]) goto done;
                    if (ix[k][cur[k]] != v) {  // leapfrog: the driver jumps to the other operand's key
                        p = gallop(ix[dr], p + 1, end[dr], ix[k][cur[k]]);
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                for (int k = 0; k < S; ++k) take(k, k == dr ? p : cur[k]);
                for (int k = 0; k < N; ++k) doff[dop[d][k]] = dbase[k] + static_cast<std::int64_t>(v) * dstride[d][k];
                ++visits;
                f(static_cast<std::int64_t>(v));
                ++p;
                for (int k = 0; k < S; ++k)
                    if (k != dr) ++cur[k];
            }
        }
    done:
        for (int k = 0; k < S; ++k) {
            const int op = sop[d][k];
            if (pp[k]) { lo[op] = saved_lo[k]; hi[op] = saved_hi[k]; fid[op] = saved_fid[k]; }
        }
        for (int k = 0; k < N; ++k) doff[dop[d][k]] = dbase[k];
    }

    inline float leafval(int k) const { return vals[k][perm[k] ? perm[k][leaf[k]] : leaf[k]]; }
    inline float finish() const {
        float prod = 1.f;
        for (int k = 0; k < nops; ++k) prod *= vals[k] ? leafval(k) : dense[k][doff[k]];
        return prod;
    }
    template <class T>
    void reduce(int d, T& acc) {  // contracted labels: terms are added one by one, in the order of the reference loop nest
        if (d == D) { acc += finish(); hit = true; return; }
        if (d == D - 1) iterate(d, [&](std::int64_t) { acc += finish(); hit = true; });
        else iterate(d, [&](std::int64_t) { reduce(d + 1, acc); });
    }
    // inner output labels (owned by no sparse operand): dense loops, the innermost one a vectorisable multiply-accumulate over the output row.
    // SC bit k = operand k is a scalar at this depth (a sparse leaf value or a dense operand that does not own the label): broadcast, no load per element.
    template <int N, unsigned SC>
    static void axpy_k(std::int64_t n, float* __restrict__ o, const float* const* p) {
        float c0 = 0, c1 = 0, c2 = 0;
        const float *q0 = nullptr, *q1 = nullptr, *q2 = nullptr;
        if constexpr (N >= 1) { if constexpr (SC & 1u) c0 = p[0][0]; else q0 = p[0]; }
        if constexpr (N >= 2) { if constexpr (SC & 2u) c1 = p[1][0]; else q1 = p[1]; }
        if constexpr (N >= 3) { if constexpr (SC & 4u) c2 = p[2][0]; else q2 = p[2]; }
LOGDS_OMP_SIMD()
        for (std::int64_t v = 0; v < n; ++v) {
            float prod = 1.f;
            if constexpr (N >= 1) prod *= (SC & 1u) ? c0 : q0[v];
            if constexpr (N >= 2) prod *= (SC & 2u) ? c1 : q1[v];
            if constexpr (N >= 3) prod *= (SC & 4u) ? c2 : q2[v];
            o[v] += prod;
        }
    }
    template <int N>
    static void axpy(std::int64_t n, std::int64_t os, float* o, const float* const* p, const std::int64_t* st) {
        bool unit = os == 1;
        unsigned sc = 0;
        for (int k = 0; k < N; ++k) {
            if (st[k] == 0) sc |= 1u << k;
            else if (st[k] != 1) unit = false;
        }
        if (unit) { simd::axpy_unit(N, sc, n, o, p); return; }
        for (std::int64_t v = 0; v < n; ++v) {
            float prod = 1.f;
            for (int k = 0; k < N; ++k) prod *= p[k][v * st[k]];
            o[v * os] += prod;
        }
    }
    void inner(int d, std::int64_t ooff) {
        if (d < D - 1) {
            iterate(d, [&](std::int64_t v) { inner(d + 1, ooff + v * out_stride[d]); });
            return;
        }
        // last depth: o[v] += prod_k x_k[v]  with the operands multiplied in operand order (1 * x_0 * x_1 ...), exactly like the reference
        float sval[kMaxOps];
        const float* p[kMaxOps];
        std::int64_t st[kMaxOps];
        for (int k = 0; k < nops; ++k) {
            if (vals[k]) { sval[k] = leafval(k); p[k] = &sval[k]; st[k] = 0; }
            else {
                p[k] = dense[k] + doff[k];
                st[k] = 0;
                for (int q = 0; q < nd[d]; ++q)
                    if (dop[d][q] == k) st[k] = dstride[d][q];
            }
        }
        const std::int64_t n = size[d];
        visits += static_cast<std::size_t>(n);
        hit = true;
        if (rowmode_) {
            if (rowmode_ == 2) {
                for (std::int64_t v = 0; v < n; ++v) {
                    float prod = 1.f;
                    for (int k = 0; k < nops; ++k) prod *= p[k][v * st[k]];
                    drow[static_cast<std::size_t>(v)] += static_cast<double>(prod);
                }
            } else {
                float* fr = frow.data();
                switch (nops) {
                    case 1: axpy<1>(n, 1, fr, p, st); break;
                    case 2: axpy<2>(n, 1, fr, p, st); break;
                    case 3: axpy<3>(n, 1, fr, p, st); break;
                    default:
                        for (std::int64_t v = 0; v < n; ++v) {
                            float prod = 1.f;
                            for (int k = 0; k < nops; ++k) prod *= p[k][v * st[k]];
                            fr[v] += prod;
                        }
                }
                if (++rowcnt_ >= kT.flush) flush_row(n);
            }
            return;
        }
        float* o = out + ooff;
        switch (nops) {
            case 1: axpy<1>(n, out_stride[d], o, p, st); break;
            case 2: axpy<2>(n, out_stride[d], o, p, st); break;
            case 3: axpy<3>(n, out_stride[d], o, p, st); break;
            default:
                for (std::int64_t v = 0; v < n; ++v) {
                    float prod = 1.f;
                    for (int k = 0; k < nops; ++k) prod *= p[k][v * st[k]];
                    o[v * out_stride[d]] += prod;
                }
        }
    }
    void flush_row(std::int64_t n) {
        for (std::int64_t v = 0; v < n; ++v) { drow[static_cast<std::size_t>(v)] += static_cast<double>(frow[static_cast<std::size_t>(v)]); frow[static_cast<std::size_t>(v)] = 0.f; }
        rowcnt_ = 0;
    }
    // runs the contracted labels of one outer prefix into the private row and returns it as floats via `put(v, value)`
    template <class Put>
    void scatter_precise(int d, Put&& put) {
        const std::int64_t n = size[D - 1];
        drow.assign(static_cast<std::size_t>(n), 0.0);
        rowmode_ = prec();
        if (rowmode_ == 1) { frow.assign(static_cast<std::size_t>(n), 0.f); rowcnt_ = 0; }
        scatter(d, 0);
        if (rowmode_ == 1) flush_row(n);
        rowmode_ = 0;
        for (std::int64_t v = 0; v < n; ++v) put(v, static_cast<float>(drow[static_cast<std::size_t>(v)]));
    }
    // o[v] += a_0*r_0[v]; o[v] += a_1*r_1[v]; ... in this order (no FMA: separate rounding exactly like the one-entry axpy) with ONE load and ONE store of o[v] per group
    static void axpy_group(std::int64_t n, float* __restrict__ o, int g, const float* a, const float* const* r) {
        switch (g) {
            case 4: {
                const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
                const float *r0 = r[0], *r1 = r[1], *r2 = r[2], *r3 = r[3];
LOGDS_OMP_SIMD()
                for (std::int64_t v = 0; v < n; ++v) { float t = o[v]; t += a0 * r0[v]; t += a1 * r1[v]; t += a2 * r2[v]; t += a3 * r3[v]; o[v] = t; }
                break;
            }
            case 3: {
                const float a0 = a[0], a1 = a[1], a2 = a[2];
                const float *r0 = r[0], *r1 = r[1], *r2 = r[2];
LOGDS_OMP_SIMD()
                for (std::int64_t v = 0; v < n; ++v) { float t = o[v]; t += a0 * r0[v]; t += a1 * r1[v]; t += a2 * r2[v]; o[v] = t; }
                break;
            }
            case 2: {
                const float a0 = a[0], a1 = a[1];
                const float *r0 = r[0], *r1 = r[1];
LOGDS_OMP_SIMD()
                for (std::int64_t v = 0; v < n; ++v) { float t = o[v]; t += a0 * r0[v]; t += a1 * r1[v]; o[v] = t; }
                break;
            }
            default: {
                const float a0 = a[0];
                const float* r0 = r[0];
LOGDS_OMP_SIMD()
                for (std::int64_t v = 0; v < n; ++v) o[v] += a0 * r0[v];
            }
        }
    }
    bool scatter_group(int d, std::int64_t ooff) {
        const int s = gs_, t = gt_;
        const int lv = ops[s].level_of_depth[static_cast<std::size_t>(d)];
        const View& tv = *ops[s].sparse;
        const std::int32_t* ixp = tv.idx[lv];
        const std::int32_t q0 = lo[s], q1 = hi[s];
        if (q0 >= q1) return true;
        float* o = out + ooff;
        const std::int64_t n = size[D - 1];
        const float* B = dense[t] + doff[t];
        const std::int64_t ds = dstride[d][0];
        const float* vv = vals[s];
        const std::int32_t* pm = perm[s];
        visits += static_cast<std::size_t>(q1 - q0) * static_cast<std::size_t>(n + 1);
        hit = true;
        std::int32_t q = q0;
        float a[4];
        const float* r[4];
        while (q < q1) {
            const int g = static_cast<int>(std::min<std::int32_t>(4, q1 - q));
            for (int j = 0; j < g; ++j) { a[j] = vv[pm ? pm[q + j] : q + j]; r[j] = B + static_cast<std::int64_t>(ixp[q + j]) * ds; }
            simd::axpy_group(n, o, g, a, r, kT.fma);
            q += g;
        }
        return true;
    }
    void scatter(int d, std::int64_t ooff) {  // contracted labels, then the inner output labels
        if (d == n_contr_end) { inner(d, ooff); return; }
        if (grp_ok_ && d == n_contr_end - 1 && rowmode_ == 0 && !has_range[d] && scatter_group(d, ooff)) return;
        iterate(d, [&](std::int64_t) { scatter(d + 1, ooff); });
    }
    void emit_all(int d, std::int64_t ooff) {
        if (overflow_) return;
        if (d == D) {
            hit = true;
            if (so) {
                if (hard_cap_ && so->keys.size() >= hard_cap_) { overflow_ = true; return; }
                so->keys.push_back(static_cast<std::uint64_t>(ooff)); so->vals.push_back(finish());
            }
            else out[ooff] += finish();
            return;
        }
        if (d == D - 1) { iterate(d, [&](std::int64_t v) { emit_all(D, ooff + v * out_stride[d]); }); return; }
        iterate(d, [&](std::int64_t v) { emit_all(d + 1, ooff + v * out_stride[d]); });
    }
    void emit(int d, std::int64_t ooff) {
        if (d == n_out) {
            if (n_contr_end < D) {
                if (so) {  // the inner labels are owned by dense operands only: a reached prefix owns the whole dense block
                    std::fill(scratch.begin(), scratch.end(), 0.f);
                    hit = false;
                    if (prec() && n_contr_end == D - 1) scatter_precise(d, [&](std::int64_t v, float x) { scratch[static_cast<std::size_t>(v * out_stride[D - 1])] = x; });
                    else scatter(d, 0);
                    if (hit) {
                        if (so->block) {   // one key (the row's first cell) + the dense row: 4 bytes per cell instead of 12
                            so->keys.push_back(static_cast<std::uint64_t>(ooff));
                            so->vals.insert(so->vals.end(), scratch.begin(), scratch.end());
                        } else
                            for (std::size_t c = 0; c < cell_off.size(); ++c) { so->keys.push_back(static_cast<std::uint64_t>(ooff) + cell_off[c]); so->vals.push_back(scratch[c]); }
                    }
                    return;
                }
                if (prec() && n_contr_end == D - 1) {
                    hit = false;
                    float* o = out + ooff;
                    const std::int64_t os = out_stride[D - 1];
                    scatter_precise(d, [&](std::int64_t v, float x) { o[v * os] += x; });
                    return;
                }
                scatter(d, ooff);
                return;
            }
            hit = false;
            if (so || prec()) {  // sparse-output path (or a precision mode): DOUBLE accumulator (sums of 1e6+ terms in one float lose ~1e-4 relative; the dense-output path keeps the reference's float order)
                double acc = 0.0;
                reduce(d, acc);
                if (so) { if (hit) { so->keys.push_back(static_cast<std::uint64_t>(ooff)); so->vals.push_back(static_cast<float>(acc)); } }
                else out[ooff] = static_cast<float>(acc);
            } else {
                float acc = 0.f;
                reduce(d, acc);
                out[ooff] = acc;
            }
            return;
        }
        iterate(d, [&](std::int64_t v) { emit(d + 1, ooff + v * out_stride[d]); });
    }
};

struct Snapshot {
    std::int32_t lo[kMaxOps], hi[kMaxOps], leaf[kMaxOps], fid[kMaxOps];
    std::int64_t doff[kMaxOps];
    std::int64_t ooff;
    int depth = 0;   // the snapshot is the state after binding the labels of depths [0, depth]
    double est = 0;  // expected output cells below this snapshot (0 = unknown)
};

}  // namespace

const Tuning& tuning() { return kT; }
void set_precision_override(int mode) { g_prec_ovr.store(mode, std::memory_order_relaxed); }
int precision_threshold_terms() { static const int v = [] { const char* e = std::getenv("LOGDS_PREC_TERMS"); return e ? std::max(1, std::atoi(e)) : 64; }(); return v; }
void set_tuning(const Tuning& t) { kT = t; }

View view_of(const Tensor& t) {
    View v;
    v.order = static_cast<int>(t.order());
    if (v.order > kMaxDepth) throw std::invalid_argument("csf::view_of: order too large");
    v.root = t.idx.empty() ? 0 : static_cast<std::int32_t>(t.idx[0].size());
    v.nnz = t.nnz();
    for (int l = 0; l < v.order; ++l) v.idx[l] = t.idx[static_cast<std::size_t>(l)].data();
    for (int l = 0; l + 1 < v.order; ++l) v.ptr[l] = t.ptr[static_cast<std::size_t>(l)].data();
    v.vals = t.vals.data();
    return v;
}

namespace {
bool setup_join(Join& J, const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, float* out, SparseOut* sink) {
    J.so = sink;
    J.D = static_cast<int>(size.size());
    J.nops = static_cast<int>(ops.size());
    const bool free_order = n_outer < 0;   // free loop order: the leaves are emitted one by one (duplicates are summed by the caller / by the dense target)
    if (free_order) n_outer = 0;
    J.free_ = free_order;
    J.n_out = n_outer;
    J.n_contr_end = J.D;
    while (!free_order && J.n_contr_end > n_outer && out_stride[static_cast<std::size_t>(J.n_contr_end) - 1] != 0) --J.n_contr_end;  // trailing output labels are the inner ones
    if (J.D > kMaxDepth || J.nops > kMaxOps) throw std::invalid_argument("csf::join: too many labels or operands");
    J.size = size.data();
    J.ops = ops.data();
    J.out = out;
    for (int d = 0; d < J.D; ++d) J.out_stride[d] = out_stride[static_cast<std::size_t>(d)];
    if (sink && J.n_contr_end >= J.D) sink->block = 0;
    if (sink && J.n_contr_end < J.D) {
        // compact row-major strides for the inner block, and the table mapping a block cell to its real key offset
        std::int64_t cells = 1;
        for (int d = J.n_contr_end; d < J.D; ++d) cells *= size[static_cast<std::size_t>(d)];
        std::int64_t st = 1;
        for (int d = J.D - 1; d >= J.n_contr_end; --d) { J.out_stride[d] = st; st *= size[static_cast<std::size_t>(d)]; }
        J.cell_off.assign(static_cast<std::size_t>(cells), 0);
        for (std::int64_t c = 0; c < cells; ++c) {
            std::int64_t rem = c;
            std::uint64_t off = 0;
            for (int d = J.D - 1; d >= J.n_contr_end; --d) {
                off += static_cast<std::uint64_t>(rem % size[static_cast<std::size_t>(d)]) * static_cast<std::uint64_t>(out_stride[static_cast<std::size_t>(d)]);
                rem /= size[static_cast<std::size_t>(d)];
            }
            J.cell_off[static_cast<std::size_t>(c)] = off;
        }
        J.scratch.assign(static_cast<std::size_t>(cells), 0.f);
        J.out = J.scratch.data();
        if (sink->block) {   // block mode needs the row contiguous in the output: the compact cell index must equal the real offset
            bool contiguous = true;
            for (std::int64_t c = 0; c < cells && contiguous; ++c) contiguous = J.cell_off[static_cast<std::size_t>(c)] == static_cast<std::uint64_t>(c);
            sink->block = contiguous ? static_cast<std::size_t>(cells) : 0;
        }
    }
    for (int k = 0; k < J.nops; ++k) {
        const Operand& o = ops[static_cast<std::size_t>(k)];
        if (o.sparse) {
            if (o.sparse->nnz == 0) return false;  // an empty relation: the join is empty
            J.vals[k] = o.sparse->vals;
            J.perm[k] = o.sparse->perm;
            J.last_level[k] = o.sparse->order - 1;
            J.lo[k] = 0;
            J.hi[k] = o.sparse->root;
            for (int d = 0; d < J.D; ++d)
                if (o.level_of_depth[static_cast<std::size_t>(d)] >= 0) {
                    if (d >= J.n_contr_end) throw std::invalid_argument("csf::join: an inner output label must not be owned by a sparse operand");
                    J.sop[d][J.ns[d]++] = k;
                }
        } else {
            J.dense[k] = o.dense;
            for (int d = 0; d < J.D; ++d)
                if (o.stride_of_depth[static_cast<std::size_t>(d)] != 0) {
                    J.dop[d][J.nd[d]] = k;
                    J.dstride[d][J.nd[d]++] = o.stride_of_depth[static_cast<std::size_t>(d)];
                }
        }
    }
    // block-hybrid row kernel: exactly one sparse x one dense operand, the last contracted label is the last level of the sparse one (a plain fibre of leaves),
    // one inner output label with unit strides in the dense operand and in the output row
    J.grp_ok_ = false;
    if (kT.group && J.nops == 2 && !J.free_ && J.n_contr_end > J.n_out && J.n_contr_end == J.D - 1 && J.out_stride[J.D - 1] == 1) {
        const int d = J.n_contr_end - 1, di = J.D - 1;
        if (J.ns[d] == 1 && J.nd[d] == 1 && J.ns[di] == 0 && J.nd[di] == 1) {
            const int s = J.sop[d][0], t = J.dop[d][0];
            const int lv = ops[static_cast<std::size_t>(s)].level_of_depth[static_cast<std::size_t>(d)];
            if (s != t && J.vals[s] && !J.vals[t] && J.dop[di][0] == t && J.dstride[di][0] == 1 && lv == J.last_level[s]) { J.grp_ok_ = true; J.gs_ = s; J.gt_ = t; }
        }
    }
    return true;
}

std::size_t join_impl(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, float* out, SparseOut* sink) {
    Join J;
    if (!setup_join(J, size, ops, out_stride, n_outer, out, sink)) return 0;
    const bool free_order = J.free_;
    const int n_out = J.n_out;
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    if (free_order) {
        if (sink && max_threads > 1) {   // depth-0 matches over the threads, one part per match; the caller sorts and sums the duplicates
            std::vector<Snapshot> work;
            J.iterate(0, [&](std::int64_t v) {
                Snapshot sn;
                std::copy(J.lo, J.lo + kMaxOps, sn.lo);
                std::copy(J.hi, J.hi + kMaxOps, sn.hi);
                std::copy(J.leaf, J.leaf + kMaxOps, sn.leaf);
                std::copy(J.fid, J.fid + kMaxOps, sn.fid);
                std::copy(J.doff, J.doff + kMaxOps, sn.doff);
                sn.ooff = v * J.out_stride[0];
                work.push_back(sn);
            });
            std::size_t visits = J.visits;
            std::vector<SparseOut> parts(work.size());
#ifdef _OPENMP
#pragma omp parallel reduction(+ : visits)
#endif
            {
                Join T = J;
                T.visits = 0;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (std::int64_t i = 0; i < static_cast<std::int64_t>(work.size()); ++i) {
                    const Snapshot& sn = work[static_cast<std::size_t>(i)];
                    std::copy(sn.lo, sn.lo + kMaxOps, T.lo);
                    std::copy(sn.hi, sn.hi + kMaxOps, T.hi);
                    std::copy(sn.leaf, sn.leaf + kMaxOps, T.leaf);
                    std::copy(sn.fid, sn.fid + kMaxOps, T.fid);
                    std::copy(sn.doff, sn.doff + kMaxOps, T.doff);
                    T.so = &parts[static_cast<std::size_t>(i)];
                    T.emit_all(1, sn.ooff);
                }
                visits += T.visits;
            }
            for (auto& p : parts) {
                sink->keys.insert(sink->keys.end(), p.keys.begin(), p.keys.end());
                sink->vals.insert(sink->vals.end(), p.vals.begin(), p.vals.end());
            }
            return visits;
        }
        J.emit_all(0, 0);
        return J.visits;
    }
    if (n_out > 0 && max_threads > 1) {
        // depth 0 is an output label: every value writes a disjoint slice of `out`, so the matches of depth 0 are distributed over the threads
        std::vector<Snapshot> work;
        J.iterate(0, [&](std::int64_t v) {
            Snapshot sn;
            std::copy(J.lo, J.lo + kMaxOps, sn.lo);
            std::copy(J.hi, J.hi + kMaxOps, sn.hi);
            std::copy(J.leaf, J.leaf + kMaxOps, sn.leaf);
            std::copy(J.fid, J.fid + kMaxOps, sn.fid);
            std::copy(J.doff, J.doff + kMaxOps, sn.doff);
            sn.ooff = v * J.out_stride[0];
            work.push_back(sn);
        });
        std::size_t visits = J.visits;
        std::vector<SparseOut> parts(sink ? work.size() : 0);
#ifdef _OPENMP
#pragma omp parallel reduction(+ : visits)
#endif
        {
            Join T = J;
            T.visits = 0;
            if (!T.scratch.empty()) T.out = T.scratch.data();
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(work.size()); ++i) {
                const Snapshot& sn = work[static_cast<std::size_t>(i)];
                std::copy(sn.lo, sn.lo + kMaxOps, T.lo);
                std::copy(sn.hi, sn.hi + kMaxOps, T.hi);
                std::copy(sn.leaf, sn.leaf + kMaxOps, T.leaf);
                std::copy(sn.fid, sn.fid + kMaxOps, T.fid);
                std::copy(sn.doff, sn.doff + kMaxOps, T.doff);
                if (sink) T.so = &parts[static_cast<std::size_t>(i)];
                T.emit(1, sn.ooff);
            }
            visits += T.visits;
        }
        if (sink)
            for (auto& p : parts) {
                sink->keys.insert(sink->keys.end(), p.keys.begin(), p.keys.end());
                sink->vals.insert(sink->vals.end(), p.vals.begin(), p.vals.end());
            }
        return visits;
    }
    J.emit(0, 0);
    return J.visits;
}
}  // namespace

// ---- pull-driven join: the work is a stack of snapshots (states after binding a prefix of the outer output labels); pull() runs snapshots until a batch is full ----------
struct JoinStream::Impl {
    std::vector<std::int64_t> size, out_stride;
    std::vector<Operand> ops;
    Join J;
    SparseOut sink;
    std::deque<Snapshot> todo;
    bool empty = false, started = false;
    // aggregating mode (free loop order, sorted unique result): slabs of the leading output label, each aggregated (stable radix sort, duplicates summed in double) in a bounded buffer
    bool agg = false;
    int lead = -1;
    std::int64_t slab_lo = 0, width = 1, extent = 0;
    std::size_t slab_leaves = 1u << 20, passes = 0;
    std::vector<std::uint64_t> agg_keys, tmp_keys;
    std::vector<float> agg_vals, tmp_vals;
    std::size_t agg_off = 0;
    // merge mode: one lazy sorted run per value of the single leading contracted label, k-way merged by a min-heap
    struct Run { std::deque<Snapshot> todo; std::vector<std::uint64_t> k; std::vector<float> v; std::size_t pos = 0; };
    bool merge = false;
    std::vector<Run> runs;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> heap;   // (current key, run) ; std::greater ordering
    std::size_t run_cap = 256, merged_pops = 0;
    double expected = 0;       // expected total output cells (0 = unknown): pieces expected to overflow a batch are split before they run
    int split_to = 1;          // snapshots shallower than this depth are expanded before they run (raised when one snapshot alone produces far more than a batch)
    std::size_t visits_done = 0, peak_cells = 0;

    static void save(const Join& J, Snapshot& sn) {
        std::copy(J.lo, J.lo + kMaxOps, sn.lo); std::copy(J.hi, J.hi + kMaxOps, sn.hi); std::copy(J.leaf, J.leaf + kMaxOps, sn.leaf);
        std::copy(J.fid, J.fid + kMaxOps, sn.fid); std::copy(J.doff, J.doff + kMaxOps, sn.doff);
    }
    void load(const Snapshot& sn) {
        std::copy(sn.lo, sn.lo + kMaxOps, J.lo); std::copy(sn.hi, sn.hi + kMaxOps, J.hi); std::copy(sn.leaf, sn.leaf + kMaxOps, J.leaf);
        std::copy(sn.fid, sn.fid + kMaxOps, J.fid); std::copy(sn.doff, sn.doff + kMaxOps, J.doff);
    }
};

JoinStream::JoinStream(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, double expected_cells, const StreamAgg* agg) : p_(new Impl) {
    p_->expected = expected_cells;
    p_->size = size; p_->ops = ops; p_->out_stride = out_stride;
    p_->empty = !setup_join(p_->J, p_->size, p_->ops, p_->out_stride, n_outer, nullptr, &p_->sink);
    free_ = p_->J.free_;
    sorted_unique_ = !free_;   // the free order repeats keys
    std::int64_t prev = -1;
    for (std::size_t d = 0; d < out_stride.size(); ++d)
        if (out_stride[d] != 0) { if (prev >= 0 && out_stride[d] > prev) sorted_unique_ = false; prev = out_stride[d]; }
    if (free_) sorted_unique_ = false;
    if (agg && agg->merge_runs && free_) {
        p_->merge = true;
        sorted_unique_ = true;
        free_ = false;
    } else
    if (agg && free_) {   // the free order, aggregated per slab of the leading output label: sorted and unique for the consumer
        Impl& I = *p_;
        I.agg = true;
        I.lead = agg->lead_depth;
        I.slab_leaves = std::max<std::size_t>(1024, agg->slab_leaves);
        sorted_unique_ = true;
        free_ = false;   // unique() is about what the consumer sees
        I.extent = I.lead >= 0 ? size[static_cast<std::size_t>(I.lead)] : 1;
        const double ex = I.expected;
        I.width = (ex > static_cast<double>(I.slab_leaves)) ? std::max<std::int64_t>(1, static_cast<std::int64_t>(static_cast<double>(I.extent) * static_cast<double>(I.slab_leaves) / ex)) : I.extent;
    }
}
JoinStream::~JoinStream() = default;
std::size_t JoinStream::visits() const { return p_->visits_done + p_->J.visits; }
std::size_t JoinStream::peak_cells() const { return p_->peak_cells; }
std::size_t JoinStream::passes() const { return p_->passes; }


// stable LSD radix sort of (key, value) by key over the bits that vary, then the duplicates are summed in DOUBLE and rounded once
static void radix_sort_sum(std::vector<std::uint64_t>& k, std::vector<float>& v, std::vector<std::uint64_t>& k2, std::vector<float>& v2) {
    const std::size_t n = k.size();
    if (n == 0) return;
    std::uint64_t mn = k[0], mx = k[0];
    for (std::size_t i = 1; i < n; ++i) { mn = std::min(mn, k[i]); mx = std::max(mx, k[i]); }
    const std::uint64_t span = mx - mn;
    int bits = 0;
    while (bits < 64 && (span >> bits) != 0) ++bits;
    k2.resize(n); v2.resize(n);
    constexpr int kDigit = 11;
    for (int shift = 0; shift < bits; shift += kDigit) {
        std::size_t cnt[1u << kDigit] = {};
        for (std::size_t i = 0; i < n; ++i) ++cnt[((k[i] - mn) >> shift) & ((1u << kDigit) - 1)];
        std::size_t sum = 0;
        for (std::size_t b = 0; b < (1u << kDigit); ++b) { const std::size_t c = cnt[b]; cnt[b] = sum; sum += c; }
        for (std::size_t i = 0; i < n; ++i) { const std::size_t pos = cnt[((k[i] - mn) >> shift) & ((1u << kDigit) - 1)]++; k2[pos] = k[i]; v2[pos] = v[i]; }
        k.swap(k2); v.swap(v2);
    }
    std::size_t w = 0;
    for (std::size_t i = 0; i < n;) {
        const std::uint64_t key = k[i];
        double acc = static_cast<double>(v[i]);
        std::size_t j = i + 1;
        while (j < n && k[j] == key) acc += static_cast<double>(v[j++]);
        k[w] = key; v[w] = static_cast<float>(acc); ++w;
        i = j;
    }
    k.resize(w); v.resize(w);
}

bool JoinStream::pull_agg(SparseOut& out, std::size_t cap) {
    Impl& I = *p_;
    Join& J = I.J;
    while (I.agg_off >= I.agg_keys.size()) {
        I.agg_keys.clear(); I.agg_vals.clear(); I.agg_off = 0;
        if (I.slab_lo >= I.extent) return false;
        // one slab pass: the free-order join restricted to the leading output label's [slab_lo, hi); on overflow the slab is halved and the pass repeated
        for (;;) {
            const std::int64_t w = I.width, hi = std::min(I.extent, I.slab_lo + w);
            I.sink.keys.clear(); I.sink.vals.clear();
            J.so = &I.sink;
            J.overflow_ = false;
            J.hard_cap_ = w > 1 ? 2 * I.slab_leaves : 0;
            if (I.lead >= 0) { J.has_range[I.lead] = true; J.rlo[I.lead] = I.slab_lo; J.rhi[I.lead] = hi; }
            J.emit_all(0, 0);
            ++I.passes;
            if (J.overflow_) { I.width = std::max<std::int64_t>(1, w / 2); continue; }
            I.slab_lo = hi;
            if (I.sink.keys.size() * 4 < I.slab_leaves && w < I.extent) I.width = std::min(I.extent, w * 2);   // small slab: widen
            break;
        }
        J.hard_cap_ = 0;
        I.peak_cells = std::max(I.peak_cells, I.sink.keys.size());
        I.agg_keys.swap(I.sink.keys);
        I.agg_vals.swap(I.sink.vals);
        radix_sort_sum(I.agg_keys, I.agg_vals, I.tmp_keys, I.tmp_vals);
    }
    const std::size_t n = std::min(cap, I.agg_keys.size() - I.agg_off);
    out.keys.assign(I.agg_keys.begin() + static_cast<std::ptrdiff_t>(I.agg_off), I.agg_keys.begin() + static_cast<std::ptrdiff_t>(I.agg_off + n));
    out.vals.assign(I.agg_vals.begin() + static_cast<std::ptrdiff_t>(I.agg_off), I.agg_vals.begin() + static_cast<std::ptrdiff_t>(I.agg_off + n));
    I.agg_off += n;
    return true;
}


// refill the buffer of one run: process its snapshots (expanding the ones that would overflow) until a piece of at most ~run_cap cells is ready
static bool refill_run(JoinStream::Impl& I, JoinStream::Impl::Run& R) {
    Join& J = I.J;
    R.k.clear(); R.v.clear(); R.pos = 0;
    I.sink.keys.clear(); I.sink.vals.clear();
    J.so = &I.sink;
    while (!R.todo.empty() && I.sink.keys.empty()) {
        Snapshot sn = R.todo.front();
        R.todo.pop_front();
        I.load(sn);
        const int next = sn.depth + 1;
        const int limit = J.D - 1;
        if (next < limit && next < I.split_to) {
            std::vector<Snapshot> kids;
            J.iterate(next, [&](std::int64_t v) { Snapshot k; JoinStream::Impl::save(J, k); k.ooff = sn.ooff + v * J.out_stride[next]; k.depth = next; kids.push_back(k); });
            R.todo.insert(R.todo.begin(), kids.begin(), kids.end());
            continue;
        }
        J.emit_all(next, sn.ooff);
        if (I.sink.keys.size() > 4 * I.run_cap && next < limit) I.split_to = std::max(I.split_to, next + 1);
    }
    I.peak_cells = std::max(I.peak_cells, I.sink.keys.size());
    R.k.swap(I.sink.keys); R.v.swap(I.sink.vals);
    return !R.k.empty();
}

bool JoinStream::pull_merge(SparseOut& out, std::size_t cap) {
    Impl& I = *p_;
    Join& J = I.J;
    using HE = std::pair<std::uint64_t, std::uint32_t>;
    auto cmp = [](const HE& a, const HE& b) { return a.first > b.first; };
    if (!I.started) {
        I.started = true;
        I.sink.keys.clear(); I.sink.vals.clear();
        J.so = &I.sink;
        std::vector<Snapshot> first;
        J.iterate(0, [&](std::int64_t v) { Snapshot sn; Impl::save(J, sn); sn.ooff = v * J.out_stride[0]; sn.depth = 0; first.push_back(sn); });
        I.runs.resize(first.size());
        I.run_cap = std::clamp<std::size_t>(I.slab_leaves / std::max<std::size_t>(1, first.size()), 16, 4096);
        for (std::size_t i = 0; i < first.size(); ++i) {
            I.runs[i].todo.push_back(first[i]);
            if (refill_run(I, I.runs[i])) I.heap.emplace_back(I.runs[i].k[0], static_cast<std::uint32_t>(i));
        }
        std::make_heap(I.heap.begin(), I.heap.end(), cmp);
    }
    while (out.keys.size() < cap && !I.heap.empty()) {
        const std::uint64_t key = I.heap.front().first;
        double acc = 0;
        while (!I.heap.empty() && I.heap.front().first == key) {
            std::pop_heap(I.heap.begin(), I.heap.end(), cmp);
            const std::uint32_t r = I.heap.back().second;
            I.heap.pop_back();
            Impl::Run& R = I.runs[r];
            acc += static_cast<double>(R.v[R.pos]);
            ++I.merged_pops;
            ++R.pos;
            if (R.pos >= R.k.size()) refill_run(I, R);
            if (R.pos < R.k.size()) { I.heap.emplace_back(R.k[R.pos], r); std::push_heap(I.heap.begin(), I.heap.end(), cmp); }
        }
        out.keys.push_back(key);
        out.vals.push_back(static_cast<float>(acc));
    }
    return !out.keys.empty() || !I.heap.empty();
}

bool JoinStream::pull(SparseOut& out, std::size_t cap) {
    Impl& I = *p_;
    out.keys.clear(); out.vals.clear();
    out.sorted = sorted_unique_;
    if (I.empty) return false;
    Join& J = I.J;
    if (I.agg) return pull_agg(out, cap);
    if (I.merge) return pull_merge(out, cap);
    J.so = &I.sink;
    I.sink.keys.clear(); I.sink.vals.clear();
    if (!I.started) {
        I.started = true;
        if (J.n_out == 0 && !free_) { Snapshot sn; Impl::save(J, sn); sn.ooff = 0; sn.depth = -1; I.todo.push_back(sn); }
        else {
            J.iterate(0, [&](std::int64_t v) { Snapshot sn; Impl::save(J, sn); sn.ooff = v * J.out_stride[0]; sn.depth = 0; I.todo.push_back(sn); });
            if (I.expected > 0 && !I.todo.empty()) for (auto& sn : I.todo) sn.est = I.expected / static_cast<double>(I.todo.size());
        }
    }
    while (!I.todo.empty() && I.sink.keys.size() < cap) {
        Snapshot sn = I.todo.front();
        I.todo.pop_front();
        I.load(sn);
        const int next = sn.depth + 1;
        const int limit = free_ ? J.D - 1 : J.n_out;   // snapshots can be split down to the last loop level (free order) / the last outer output label
        if (next < limit && (next < I.split_to || sn.est > 4.0 * static_cast<double>(cap))) {   // expand (a piece expected or seen to overflow a batch): the children replace the snapshot, in order
            std::vector<Snapshot> kids;
            J.iterate(next, [&](std::int64_t v) { Snapshot k; Impl::save(J, k); k.ooff = sn.ooff + v * J.out_stride[next]; k.depth = next; kids.push_back(k); });
            for (auto& k : kids) k.est = sn.est > 0 ? sn.est / static_cast<double>(kids.size()) : 0;
            I.todo.insert(I.todo.begin(), kids.begin(), kids.end());
            continue;
        }
        const std::size_t before = I.sink.keys.size();
        if (free_) J.emit_all(next, sn.ooff); else J.emit(next, sn.ooff);
        if (I.sink.keys.size() - before > 4 * cap && next < limit) I.split_to = std::max(I.split_to, next + 1);   // one snapshot alone overflowed the batch: split one level deeper from now on
    }
    I.visits_done += 0;
    I.peak_cells = std::max(I.peak_cells, I.sink.keys.size());
    out.keys.swap(I.sink.keys);
    out.vals.swap(I.sink.vals);
    return !out.keys.empty() || !I.todo.empty();
}

std::size_t join(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, float* out) {
    return join_impl(size, ops, out_stride, n_outer, out, nullptr);
}

std::size_t join_blocks(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, SparseOut& out) {
    out.block = 1;   // request; the join sets the real row length (0 = it could not: cells)
    return join_sparse(size, ops, out_stride, n_outer, out);
}

std::size_t join_sparse(const std::vector<std::int64_t>& size, const std::vector<Operand>& ops, const std::vector<std::int64_t>& out_stride, int n_outer, SparseOut& out) {
    const std::size_t want_block = out.block;
    out.keys.clear();
    out.vals.clear();
    out.block = want_block;
    out.sorted = true;
    if (n_outer < 0) out.sorted = false;   // free order: unsorted with duplicates
    else {
        std::int64_t prev = -1;  // the emitted keys are sorted iff the strides of the output labels, in loop order, strictly decrease
        for (std::size_t d = 0; d < out_stride.size(); ++d)
            if (out_stride[d] != 0) {
                if (prev >= 0 && out_stride[d] > prev) out.sorted = false;
                prev = out_stride[d];
            }
    }
    return join_impl(size, ops, out_stride, n_outer, nullptr, &out);
}

}  // namespace logds::AGREE::csf
