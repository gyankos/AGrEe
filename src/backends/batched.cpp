#include "logds/AGREE/backends/batched.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include "logds/AGREE/backends/mkl_route.hpp"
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
struct Live { std::vector<std::uint64_t> rows; std::vector<std::int32_t> ptr, col; };
std::mutex g_mu;
std::map<std::tuple<std::uint64_t, std::int64_t, std::size_t>, std::shared_ptr<Live>> g_live;
std::vector<std::tuple<std::uint64_t, std::int64_t, std::size_t>> g_fifo;
std::shared_ptr<Live> live_of(const Coo& S, std::int64_t M, std::int64_t K, bool need_csr) {
    const auto key = std::make_tuple(S.pattern_hash(), K * 1000003 + M, S.nnz());
    { std::lock_guard<std::mutex> lk(g_mu); auto it = g_live.find(key); if (it != g_live.end() && (!need_csr || !it->second->col.empty())) return it->second; }
    auto L = std::make_shared<Live>();
    const std::uint64_t uK = static_cast<std::uint64_t>(K), uM = static_cast<std::uint64_t>(M);
    const std::size_t nnz = S.nnz();
    for (std::size_t i = 0; i < nnz;) { const std::uint64_t r = S.key[i] / uK; L->rows.push_back(r); L->ptr.push_back(static_cast<std::int32_t>(i)); const std::uint64_t end = (r + 1) * uK; while (i < nnz && S.key[i] < end) ++i; }
    L->ptr.push_back(static_cast<std::int32_t>(nnz));
    if (need_csr) { L->col.resize(nnz); for (std::size_t i = 0; i < nnz; ++i) { const std::uint64_t k = S.key[i]; L->col[i] = static_cast<std::int32_t>((k / (uM * uK)) * uK + k % uK); } }
    std::lock_guard<std::mutex> lk(g_mu);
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
bool prefer_huge(double live, double rows, double N, double c4, double c2) {
    const double P = std::max(1.0, rows * N * 4.0 / 4096.0), H = std::max(1.0, P / 512.0);
    const double t4 = P * (1.0 - std::exp(-live / P)) * c4, t2 = H * (1.0 - std::exp(-live / H)) * c2;
    return t2 < t4;
}
bool run(const std::string& eq, const std::vector<Arg>& args, bool mkl_kernel, RowSparse* rs, float* dense_out, Stats* st) {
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
    if (!mkl_kernel) { own_kernel(S.key.data(), S.val.data(), nnz, uK, uM, D, N, out, rs != nullptr, nullptr); return true; }
#ifdef LOGDS_WITH_MKL
    if (nl >= static_cast<std::size_t>(INT32_MAX) || Bt * K >= INT32_MAX || nnz >= static_cast<std::size_t>(INT32_MAX)) return false;
    float* c = out;
    FloatBuf tmp;
    if (!rs) { tmp = FloatBuf::uninitialised(nl * uN); c = tmp.data(); }
    sparse_matrix_t m;
    if (mkl_sparse_s_create_csr(&m, SPARSE_INDEX_BASE_ZERO, static_cast<MKL_INT>(nl), static_cast<MKL_INT>(Bt * K), const_cast<MKL_INT*>(reinterpret_cast<const MKL_INT*>(L->ptr.data())), const_cast<MKL_INT*>(reinterpret_cast<const MKL_INT*>(L->ptr.data())) + 1, const_cast<MKL_INT*>(reinterpret_cast<const MKL_INT*>(L->col.data())), const_cast<float*>(S.val.data())) != SPARSE_STATUS_SUCCESS) return false;
    const matrix_descr d{SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT};
    const auto stt = mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.f, m, d, SPARSE_LAYOUT_ROW_MAJOR, D, static_cast<MKL_INT>(N), static_cast<MKL_INT>(N), 0.f, c, static_cast<MKL_INT>(N));
    mkl_sparse_destroy(m);
    if (stt != SPARSE_STATUS_SUCCESS) return false;
    if (!rs) for (std::size_t r = 0; r < nl; ++r) std::memcpy(dense_out + static_cast<std::size_t>(L->rows[r]) * uN, c + r * uN, uN * sizeof(float));
    return true;
#else
    return false;
#endif
}
}  // namespace logds::AGREE::coo::batched
