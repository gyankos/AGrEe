// csf.cpp - the representation of Compressed Sparse Fibers: tree, dense -> tree construction, view, layout tuning (the join is ForeSum/kernels/csf_kernels.cpp).
#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/utilities/simd_pragma.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"

#include <deque>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
#if defined(_OPENMP) && LOGDS_CONCURRENCY
#include <omp.h>
#endif

namespace logds::AGREE::csf {

std::size_t Tensor::bytes() const {
    std::size_t b = vals.size() * sizeof(float);
    for (auto& v : idx) b += v.size() * sizeof(std::int32_t);
    for (auto& v : ptr) b += v.size() * sizeof(std::int32_t);
    return b;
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
}  // namespace
namespace detail { Tuning g_tuning = make_tuning(); }  // mutable between runs (benchmarks compare variants in one process); never changed during a join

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

}  // namespace logds::AGREE::csf
