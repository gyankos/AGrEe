#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#ifdef LOGDS_WITH_MKL
#include <mkl.h>
#include <mkl_spblas.h>
#endif

namespace logds::AGREE::coo::mkl {

bool matricise_batched(const std::string& ls, const std::string& ld, const std::string& lo, const Dims& ds, const Dims& dd, std::int64_t& Bt, std::int64_t& M, std::int64_t& K, std::int64_t& N) {
    auto has = [](const std::string& s, char c) { return s.find(c) != std::string::npos; };
    auto distinct = [](const std::string& s) { for (std::size_t i = 0; i < s.size(); ++i) for (std::size_t j = i + 1; j < s.size(); ++j) if (s[i] == s[j]) return false; return true; };
    if (ls.empty() || ld.empty() || !distinct(ls) || !distinct(ld) || !distinct(lo)) return false;
    std::string bb, kk, mm, nn;   // batch: shared and kept; K: shared and summed; M: sparse-only; N: dense-only
    for (char c : ls) { if (has(ld, c)) (has(lo, c) ? bb : kk) += c; else mm += c; }
    for (char c : ld) if (!has(ls, c)) nn += c;
    if (kk.empty()) return false;
    for (char c : lo) if (!has(ls, c) && !has(ld, c)) return false;
    // blocks contiguous and in this order in all three: S = batch|M|K, D = batch|K|N, C = batch|M|N. The batch block is then a block-diagonal sparse matrix over contiguous dense blocks.
    if (ls != bb + mm + kk || ld != bb + kk + nn || lo != bb + mm + nn) return false;
    auto prod = [&](const std::string& labs, const std::string& all, const Dims& dims) { std::int64_t p = 1; for (char c : labs) p *= dims[all.find(c)]; return p; };
    Bt = prod(bb, ls, ds); M = prod(mm, ls, ds); K = prod(kk, ls, ds); N = prod(nn, ld, dd);
    for (char c : bb + kk) if (ds[ls.find(c)] != dd[ld.find(c)]) return false;
    return Bt > 0 && M > 0 && K > 0 && N > 0;
}
bool matricise(const std::string& ls, const std::string& ld, const std::string& lo, const Dims& ds, const Dims& dd, std::int64_t& M, std::int64_t& K, std::int64_t& N) {
    std::int64_t Bt = 1;
    return matricise_batched(ls, ld, lo, ds, dd, Bt, M, K, N) && Bt == 1;   // a kept shared label is a batch label: not a plain matrix product
}

#ifdef LOGDS_WITH_MKL
namespace {
struct Csr {
    std::vector<MKL_INT> rows, cols;
};
logds::sync::Mutex g_mu;
std::map<std::tuple<std::uint64_t, std::int64_t, std::size_t>, std::shared_ptr<Csr>> g_csr;   // (pattern hash, K, nnz) -> indices; FIFO of 16
std::vector<std::tuple<std::uint64_t, std::int64_t, std::size_t>> g_fifo;
}  // namespace
bool available() { return true; }
bool spmm(const Coo& S, const float* B, std::int64_t M, std::int64_t K, std::int64_t N, float* C, std::int64_t batch, float beta) {   // beta: 0 overwrites C, 1 adds into it (a gradient accumulated in place). M, K: per batch block; the matrix is block-diagonal [batch*M, batch*K]
    const std::vector<int> ord = S.order();
    for (std::size_t l = 0; l < ord.size(); ++l) if (ord[l] != static_cast<int>(l)) return false;   // the stored keys must be row-major over the original axes
    const std::int64_t MR = batch * M, KC = batch * K;   // rows / columns of the block-diagonal matrix
    if (S.nnz() == 0) { if (beta == 0.f) std::fill(C, C + static_cast<std::size_t>(MR) * static_cast<std::size_t>(N), 0.f); else if (beta != 1.f) for (std::size_t i = 0; i < static_cast<std::size_t>(MR) * static_cast<std::size_t>(N); ++i) C[i] *= beta; return true; }
    if (MR >= INT32_MAX || KC >= INT32_MAX || N >= INT32_MAX || S.nnz() >= static_cast<std::size_t>(INT32_MAX)) return false;
    const auto key = std::make_tuple(S.pattern_hash(), K * 1000003 + batch * 7919 + M, S.nnz());
    std::shared_ptr<Csr> csr;
    {
        logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
        auto it = g_csr.find(key);
        if (it != g_csr.end()) csr = it->second;
    }
    if (!csr || static_cast<std::int64_t>(csr->rows.size()) != MR + 1) {
        csr = std::make_shared<Csr>();
        csr->rows.assign(static_cast<std::size_t>(MR) + 1, 0);
        csr->cols.resize(S.nnz());
        for (std::size_t i = 0; i < S.nnz(); ++i) { const std::uint64_t k = S.key[i]; ++csr->rows[k / static_cast<std::uint64_t>(K) + 1]; csr->cols[i] = static_cast<MKL_INT>((k / static_cast<std::uint64_t>(M * K)) * static_cast<std::uint64_t>(K) + k % static_cast<std::uint64_t>(K)); }
        for (std::int64_t i = 0; i < MR; ++i) csr->rows[static_cast<std::size_t>(i) + 1] += csr->rows[static_cast<std::size_t>(i)];
        logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
        if (g_fifo.size() >= 16) { g_csr.erase(g_fifo.front()); g_fifo.erase(g_fifo.begin()); }
        g_csr[key] = csr; g_fifo.push_back(key);
    }
    sparse_matrix_t m;
    if (mkl_sparse_s_create_csr(&m, SPARSE_INDEX_BASE_ZERO, static_cast<MKL_INT>(MR), static_cast<MKL_INT>(KC), csr->rows.data(), csr->rows.data() + 1, csr->cols.data(),
                                const_cast<float*>(S.val.data())) != SPARSE_STATUS_SUCCESS)
        return false;
    const matrix_descr d{SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT};
    const auto st = mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.f, m, d, SPARSE_LAYOUT_ROW_MAJOR, B, static_cast<MKL_INT>(N), static_cast<MKL_INT>(N), beta, C, static_cast<MKL_INT>(N));
    mkl_sparse_destroy(m);
    return st == SPARSE_STATUS_SUCCESS;
}
#else
bool available() { return false; }
bool spmm(const Coo&, const float*, std::int64_t, std::int64_t, std::int64_t, float*, std::int64_t, float) { return false; }
#endif
}  // namespace logds::AGREE::coo::mkl
