#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
#include <algorithm>
#include <cstring>
namespace logds::AGREE::coo {
void RowSparse::to_dense(float* out) const {
    std::size_t total = 1;
    for (auto d : dims) total *= static_cast<std::size_t>(d);
    std::fill(out, out + total, 0.f);
    for (std::size_t r = 0; r < row.size(); ++r) std::memcpy(out + static_cast<std::size_t>(row[r]) * static_cast<std::size_t>(tail), data.data() + r * static_cast<std::size_t>(tail), static_cast<std::size_t>(tail) * sizeof(float));
}
void RowSparse::scatter_into_zeroed(float* out) const {
    for (std::size_t r = 0; r < row.size(); ++r) std::memcpy(out + static_cast<std::size_t>(row[r]) * static_cast<std::size_t>(tail), data.data() + r * static_cast<std::size_t>(tail), static_cast<std::size_t>(tail) * sizeof(float));
}
Coo RowSparse::to_coo() const {
    std::vector<std::uint64_t> keys; std::vector<float> vals;
    keys.reserve(data.size()); vals.reserve(data.size());
    for (std::size_t r = 0; r < row.size(); ++r)
        for (std::int64_t t = 0; t < tail; ++t) { const float v = data[r * static_cast<std::size_t>(tail) + static_cast<std::size_t>(t)]; if (v != 0.f) { keys.push_back(row[r] * static_cast<std::uint64_t>(tail) + static_cast<std::uint64_t>(t)); vals.push_back(v); } }
    return Coo::from_sorted_unique(Dims(dims.begin(), dims.end()), keys, vals);
}
namespace fused {
namespace {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define LOGDS_CLONES2 __attribute__((target_clones("avx512f", "avx2,fma", "default")))
#else
#define LOGDS_CLONES2
#endif
LOGDS_CLONES2 void rows_compact(const std::uint64_t* key, const float* val, std::size_t nnz, std::uint64_t uK, const float* D1, std::int64_t N, const float* D2, std::int64_t Z, std::uint64_t* rows_out, float* data_out, float* tmp) {
    std::size_t i = 0, r = 0;
    float* __restrict__ t = tmp;
    while (i < nnz) {
        const std::uint64_t row = key[i] / uK;
        const std::uint64_t base = row * uK, end = base + uK;
        for (std::int64_t n = 0; n < N; ++n) t[n] = 0.f;
        for (; i < nnz && key[i] < end; ++i) {
            const float v = val[i];
            const float* __restrict__ d1 = D1 + static_cast<std::size_t>(key[i] - base) * static_cast<std::size_t>(N);
            for (std::int64_t n = 0; n < N; ++n) t[n] += v * d1[n];
        }
        rows_out[r] = row;
        float* __restrict__ c = data_out + r * static_cast<std::size_t>(Z);
        for (std::int64_t z = 0; z < Z; ++z) c[z] = 0.f;
        for (std::int64_t n = 0; n < N; ++n) {
            const float tv = t[n];
            const float* __restrict__ d2 = D2 + static_cast<std::size_t>(n) * static_cast<std::size_t>(Z);
            for (std::int64_t z = 0; z < Z; ++z) c[z] += tv * d2[z];
        }
        ++r;
    }
}
}  // namespace
bool chain_rows_sparse(const Coo& S, std::int64_t K, const float* D1, std::int64_t N, const float* D2, std::int64_t Z, RowSparse& out) {
    const std::vector<int> ord = S.order();
    for (std::size_t l = 0; l < ord.size(); ++l) if (ord[l] != static_cast<int>(l)) return false;
    const std::size_t nnz = S.nnz();
    const std::uint64_t uK = static_cast<std::uint64_t>(K);
    std::size_t nrows = 0;   // pass 1: distinct rows (keys are sorted: a row ends at the first key >= its end)
    for (std::size_t i = 0; i < nnz;) { const std::uint64_t end = (S.key[i] / uK + 1) * uK; ++nrows; while (i < nnz && S.key[i] < end) ++i; }
    out.tail = Z;
    out.row.resize(nrows);
    out.set_data(FloatBuf::uninitialised(nrows * static_cast<std::size_t>(Z)));
    if (nrows == 0) return true;
    std::vector<float> tmp(static_cast<std::size_t>(N));
    rows_compact(S.key.data(), S.val.data(), nnz, uK, D1, N, D2, Z, out.row.data(), out.data.data(), tmp.data());
    return true;
}
}  // namespace fused
}  // namespace logds::AGREE::coo
