#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/hw/machine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/batched/batched.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"
#ifdef LOGDS_WITH_MKL
#include <mkl.h>
#include <mkl_spblas.h>
#endif
namespace logds::AGREE::coo::batched {
namespace {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define LOGDS_CLONES3 __attribute__((target_clones("avx512f", "avx2,fma", "default")))
#else
#define LOGDS_CLONES3
#endif
// Live-row index of a sparsity pattern: rows[r] = linear (b,p) id, ptr = CSR row pointers, col = global column (b*K+q) into D viewed as (Bt*K) x N.
struct Live {
    std::vector<std::uint64_t> rows; std::vector<std::int32_t> ptr, col;
#ifdef LOGDS_WITH_MKL
    std::vector<MKL_INT> mptr, mcol;   // the same indices in MKL's integer width, only when it is not 32 bit (ILP64 build: -DMKL_ILP64 + the ilp64 libraries)
    const MKL_INT* mkl_ptr() const { if constexpr (sizeof(MKL_INT) == sizeof(std::int32_t)) return reinterpret_cast<const MKL_INT*>(ptr.data()); else return mptr.data(); }
    const MKL_INT* mkl_col() const { if constexpr (sizeof(MKL_INT) == sizeof(std::int32_t)) return reinterpret_cast<const MKL_INT*>(col.data()); else return mcol.data(); }
#endif
};
logds::sync::Mutex g_mu;
std::map<std::tuple<std::uint64_t, std::int64_t, std::size_t>, std::shared_ptr<Live>> g_live;
std::vector<std::tuple<std::uint64_t, std::int64_t, std::size_t>> g_fifo;
std::shared_ptr<Live> live_of(const Coo& S, std::int64_t M, std::int64_t K, bool need_csr) {
    const auto key = std::make_tuple(S.pattern_hash(), K * 1000003 + M, S.nnz());
    { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); auto it = g_live.find(key); if (it != g_live.end() && (!need_csr || !it->second->col.empty())) return it->second; }
    auto L = std::make_shared<Live>();
    const std::uint64_t uK = static_cast<std::uint64_t>(K), uM = static_cast<std::uint64_t>(M);
    const std::size_t nnz = S.nnz();
    for (std::size_t i = 0; i < nnz;) { const std::uint64_t r = S.key[i] / uK; L->rows.push_back(r); L->ptr.push_back(static_cast<std::int32_t>(i)); const std::uint64_t end = (r + 1) * uK; while (i < nnz && S.key[i] < end) ++i; }
    L->ptr.push_back(static_cast<std::int32_t>(nnz));
    if (need_csr) { L->col.resize(nnz); for (std::size_t i = 0; i < nnz; ++i) { const std::uint64_t k = S.key[i]; L->col[i] = static_cast<std::int32_t>((k / (uM * uK)) * uK + k % uK); } }
#ifdef LOGDS_WITH_MKL
    if constexpr (sizeof(MKL_INT) != sizeof(std::int32_t)) { L->mptr.assign(L->ptr.begin(), L->ptr.end()); L->mcol.assign(L->col.begin(), L->col.end()); }
#endif
    logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
    if (g_fifo.size() >= 16) { g_live.erase(g_fifo.front()); g_fifo.erase(g_fifo.begin()); }
    g_live[key] = L; g_fifo.push_back(key);
    return L;
}
// A3b. dst(r) gives the output row of live row r (compact: data + r*N; dense: out + rows[r]*N).
LOGDS_CLONES3 void own_kernel(const std::uint64_t* key, const float* val, std::size_t nnz, std::uint64_t uK, std::uint64_t uM, const float* D, std::int64_t N, float* out, bool compact, std::uint64_t* rows_out) {
    std::size_t i = 0, r = 0;
    while (i < nnz) {
        const std::uint64_t row = key[i] / uK, base = row * uK, end = base + uK, b = row / uM;
        float* __restrict__ c = out + (compact ? r : static_cast<std::size_t>(row)) * static_cast<std::size_t>(N);
        const float* Db = D + b * uK * static_cast<std::size_t>(N);
        if (N == 16) {
            float acc[16] = {};
            for (; i < nnz && key[i] < end; ++i) { const float v = val[i]; const float* __restrict__ d = Db + static_cast<std::size_t>(key[i] - base) * 16; for (int n = 0; n < 16; ++n) acc[n] += v * d[n]; }
            for (int n = 0; n < 16; ++n) c[n] = acc[n];
        } else {
            for (std::int64_t n = 0; n < N; ++n) c[n] = 0.f;
            for (; i < nnz && key[i] < end; ++i) { const float v = val[i]; const float* __restrict__ d = Db + static_cast<std::size_t>(key[i] - base) * static_cast<std::size_t>(N); for (std::int64_t n = 0; n < N; ++n) c[n] += v * d[n]; }
        }
        if (rows_out) rows_out[r] = row;
        ++r;
    }
}
}  // namespace
bool shape(const std::string& eq, const std::vector<Arg>& args, Shape& sh) {
    if (args.size() != 2) return false;
    const auto arrow = eq.find("->"), comma = eq.find(',');
    if (arrow == std::string::npos || comma == std::string::npos) return false;
    sh.si = args[0].sparse ? 0 : 1;
    const Arg& sa = args[static_cast<std::size_t>(sh.si)]; const Arg& da = args[static_cast<std::size_t>(1 - sh.si)];
    if (!sa.sparse || !da.dense || sa.derived || sa.ones) return false;
    const std::string l0 = eq.substr(0, comma), l1 = eq.substr(comma + 1, arrow - comma - 1);
    sh.lo = eq.substr(arrow + 2); sh.ls = sh.si == 0 ? l0 : l1; sh.ld = sh.si == 0 ? l1 : l0;
    if (!mkl::matricise_batched(sh.ls, sh.ld, sh.lo, sa.sparse->dims, da.dense_dims, sh.Bt, sh.M, sh.K, sh.N)) return false;
    const std::vector<int> ord = sa.sparse->order();
    for (std::size_t l = 0; l < ord.size(); ++l) if (ord[l] != static_cast<int>(l)) return false;
    sh.out_dims.clear(); sh.nprefix = 0;
    for (char ch : sh.lo) { const auto ps = sh.ls.find(ch); if (ps != std::string::npos) { sh.out_dims.push_back(sa.sparse->dims[ps]); ++sh.nprefix; } else sh.out_dims.push_back(da.dense_dims[sh.ld.find(ch)]); }
    return true;
}
std::size_t live_rows(const Coo& S, std::int64_t M, std::int64_t K) { return live_of(S, M, K, false)->rows.size(); }
bool prefer_huge(double live, double rows, double N, double c4, double c2) {
    if (c4 < 0) c4 = machine::current().hp4_us;
    if (c2 < 0) c2 = machine::current().hp2_us;
    const double P = std::max(1.0, rows * N * 4.0 / 4096.0), H = std::max(1.0, P / 512.0);
    const double t4 = P * (1.0 - std::exp(-live / P)) * c4, t2 = H * (1.0 - std::exp(-live / H)) * c2;
    return t2 < t4;
}
bool run(const std::string& eq, const std::vector<Arg>& args, bool mkl_kernel, RowSparse* rs, float* dense_out, Stats* st, int threads) {
    if (args.size() != 2 || (rs == nullptr) == (dense_out == nullptr)) return false;
    const auto arrow = eq.find("->"), comma = eq.find(',');
    if (arrow == std::string::npos || comma == std::string::npos) return false;
    const int si = args[0].sparse ? 0 : 1;
    if (!args[static_cast<std::size_t>(si)].sparse || !args[static_cast<std::size_t>(1 - si)].dense) return false;
    const std::string l0 = eq.substr(0, comma), l1 = eq.substr(comma + 1, arrow - comma - 1), lo = eq.substr(arrow + 2);
    const Coo& S = *args[static_cast<std::size_t>(si)].sparse;
    std::int64_t Bt, M, K, N;
    if (!mkl::matricise_batched(si == 0 ? l0 : l1, si == 0 ? l1 : l0, lo, S.dims, args[static_cast<std::size_t>(1 - si)].dense_dims, Bt, M, K, N)) return false;
    const std::vector<int> ord = S.order();
    for (std::size_t l = 0; l < ord.size(); ++l) if (ord[l] != static_cast<int>(l)) return false;
    const float* D = args[static_cast<std::size_t>(1 - si)].dense;
    const std::size_t nnz = S.nnz(), uN = static_cast<std::size_t>(N);
    const std::uint64_t uK = static_cast<std::uint64_t>(K), uM = static_cast<std::uint64_t>(M);
    const auto L = live_of(S, M, K, mkl_kernel);
    const std::size_t nl = L->rows.size();
    if (st) { st->live_rows = static_cast<double>(nl); st->nnz = static_cast<double>(nnz); st->N = static_cast<double>(N); st->rows_total = static_cast<double>(Bt * M); }
    if (rs) {
        const std::string& lsp = si == 0 ? l0 : l1; const std::string& ldn = si == 0 ? l1 : l0;
        rs->dims.clear(); rs->nprefix = 0;
        for (char ch : lo) { const auto ps = lsp.find(ch); if (ps != std::string::npos) { rs->dims.push_back(S.dims[ps]); ++rs->nprefix; } else rs->dims.push_back(args[static_cast<std::size_t>(1 - si)].dense_dims[ldn.find(ch)]); }
        rs->tail = N; rs->row = L->rows;
        rs->data = FloatBuf::uninitialised(nl * uN);
    }
    float* const out = rs ? rs->data.data() : dense_out;
    if (nnz == 0) return true;
    if (!mkl_kernel) {
        const bool compact = rs != nullptr;
        if (threads <= 1 || nl < 2) { own_kernel(S.key.data(), S.val.data(), nnz, uK, uM, D, N, out, compact, nullptr); return true; }
        // contiguous chunks of equal nnz at live-row boundaries: disjoint output rows
        const int T = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(threads), nl));
        std::vector<std::size_t> cut(static_cast<std::size_t>(T) + 1, 0); cut[static_cast<std::size_t>(T)] = nl;
        for (int t = 1; t < T; ++t) cut[static_cast<std::size_t>(t)] = static_cast<std::size_t>(std::upper_bound(L->ptr.begin(), L->ptr.begin() + static_cast<std::ptrdiff_t>(nl) + 1, static_cast<std::int32_t>(nnz / static_cast<std::size_t>(T) * static_cast<std::size_t>(t))) - L->ptr.begin()) - 1;
        auto chunk = [&](int t) {
            const std::size_t r0 = cut[static_cast<std::size_t>(t)], r1 = std::max(r0, cut[static_cast<std::size_t>(t) + 1]);
            if (r1 <= r0) return;
            const std::size_t a = static_cast<std::size_t>(L->ptr[r0]), b = static_cast<std::size_t>(L->ptr[r1]);
            own_kernel(S.key.data() + a, S.val.data() + a, b - a, uK, uM, D, N, compact ? out + r0 * uN : out, compact, nullptr);
        };
#if LOGDS_CONCURRENCY
        std::vector<std::thread> th; for (int t = 1; t < T; ++t) th.emplace_back(chunk, t);
        chunk(0); for (auto& x : th) x.join();
#else
        for (int t = 0; t < T; ++t) chunk(t);   // single threaded: the same disjoint row chunks, one after the other
#endif
        return true;
    }
#ifdef LOGDS_WITH_MKL
    if (nl >= static_cast<std::size_t>(INT32_MAX) || Bt * K >= INT32_MAX || nnz >= static_cast<std::size_t>(INT32_MAX)) return false;
    float* c = out;
    FloatBuf tmp;
    if (!rs) { tmp = FloatBuf::uninitialised(nl * uN); c = tmp.data(); }
    sparse_matrix_t m;
    if (mkl_sparse_s_create_csr(&m, SPARSE_INDEX_BASE_ZERO, static_cast<MKL_INT>(nl), static_cast<MKL_INT>(Bt * K), const_cast<MKL_INT*>(L->mkl_ptr()), const_cast<MKL_INT*>(L->mkl_ptr()) + 1, const_cast<MKL_INT*>(L->mkl_col()), const_cast<float*>(S.val.data())) != SPARSE_STATUS_SUCCESS) return false;
    const matrix_descr d{SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT};
    const int mkl_prev = mkl_set_num_threads_local(std::max(1, threads));
    const auto stt = mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.f, m, d, SPARSE_LAYOUT_ROW_MAJOR, D, static_cast<MKL_INT>(N), static_cast<MKL_INT>(N), 0.f, c, static_cast<MKL_INT>(N));
    mkl_sparse_destroy(m);
    mkl_set_num_threads_local(mkl_prev);
    if (stt != SPARSE_STATUS_SUCCESS) return false;
    if (!rs) for (std::size_t r = 0; r < nl; ++r) std::memcpy(dense_out + static_cast<std::size_t>(L->rows[r]) * uN, c + r * uN, uN * sizeof(float));
    return true;
#else
    return false;
#endif
}
bool run_stream(const std::string& eq, const std::vector<Arg>& args, bool mkl_kernel, const BlockSink& sink, Stats* st, std::size_t block_rows) {
    Shape sh; if (!shape(eq, args, sh)) return false;
    const Coo& S = *args[static_cast<std::size_t>(sh.si)].sparse;
    const float* D = args[static_cast<std::size_t>(1 - sh.si)].dense;
    const std::size_t nnz = S.nnz(), uN = static_cast<std::size_t>(sh.N);
    const std::uint64_t uK = static_cast<std::uint64_t>(sh.K), uM = static_cast<std::uint64_t>(sh.M);
    const auto L = live_of(S, sh.M, sh.K, mkl_kernel);
    const std::size_t nl = L->rows.size();
    if (st) { st->live_rows = static_cast<double>(nl); st->nnz = static_cast<double>(nnz); st->N = static_cast<double>(sh.N); st->rows_total = static_cast<double>(sh.Bt * sh.M); }
    if (nnz == 0 || nl == 0) return true;
    if (block_rows == 0) block_rows = std::max<std::size_t>(1, (32u * 1024u) / std::max<std::size_t>(1, uN));   // 32K floats = 128 KiB: resident in L2
    block_rows = std::min(block_rows, nl);
    FloatBuf buf = FloatBuf::uninitialised(block_rows * uN);
#ifdef LOGDS_WITH_MKL
    if (mkl_kernel && (nl >= static_cast<std::size_t>(INT32_MAX) || sh.Bt * sh.K >= INT32_MAX || nnz >= static_cast<std::size_t>(INT32_MAX))) return false;
#else
    if (mkl_kernel) return false;
#endif
    for (std::size_t r0 = 0; r0 < nl; r0 += block_rows) {
        const std::size_t r1 = std::min(nl, r0 + block_rows), nb = r1 - r0;
        if (!mkl_kernel) {
            const std::size_t a = static_cast<std::size_t>(L->ptr[r0]), b = static_cast<std::size_t>(L->ptr[r1]);
            own_kernel(S.key.data() + a, S.val.data() + a, b - a, uK, uM, D, sh.N, buf.data(), true, nullptr);
        } else {
#ifdef LOGDS_WITH_MKL
            sparse_matrix_t m;
            // rows_start / rows_end point into the cached CSR of the whole operand: absolute offsets into col / val, so a block is a window of row pointers
            if (mkl_sparse_s_create_csr(&m, SPARSE_INDEX_BASE_ZERO, static_cast<MKL_INT>(nb), static_cast<MKL_INT>(sh.Bt * sh.K), const_cast<MKL_INT*>(L->mkl_ptr()) + r0, const_cast<MKL_INT*>(L->mkl_ptr()) + r0 + 1, const_cast<MKL_INT*>(L->mkl_col()), const_cast<float*>(S.val.data())) != SPARSE_STATUS_SUCCESS) return false;
            const matrix_descr d{SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT};
            const auto stt = mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.f, m, d, SPARSE_LAYOUT_ROW_MAJOR, D, static_cast<MKL_INT>(sh.N), static_cast<MKL_INT>(sh.N), 0.f, buf.data(), static_cast<MKL_INT>(sh.N));
            mkl_sparse_destroy(m);
            if (stt != SPARSE_STATUS_SUCCESS) return false;
#endif
        }
        sink(L->rows.data() + r0, nb, buf.data());
    }
    return true;
}
}  // namespace logds::AGREE::coo::batched
