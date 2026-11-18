#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/chainsp/fused_chain.hpp"
#include <algorithm>
#include <vector>
namespace logds::AGREE::coo::fused {
namespace {
// The build targets baseline x86-64 (portable binaries) while the hot loops want 256/512-bit vectors: GCC/Clang emit one clone per ISA and pick it once at load time.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define LOGDS_CLONES __attribute__((target_clones("avx512f", "avx2,fma", "default")))
#else
#define LOGDS_CLONES
#endif
LOGDS_CLONES void rows_kernel(const std::uint64_t* key, const float* val, std::size_t nnz, std::uint64_t uK, const float* D1, std::int64_t N, const float* D2, std::int64_t Z, float* C, float* tmp) {
    std::size_t i = 0;
    float* __restrict__ t = tmp;
    while (i < nnz) {
        const std::uint64_t row = key[i] / uK;                   // one division per ROW, none per non-zero
        const std::uint64_t base = row * uK, end = base + uK;    // the keys of this row are [base, end)
        for (std::int64_t n = 0; n < N; ++n) t[n] = 0.f;
        for (; i < nnz && key[i] < end; ++i) {                   // the row workspace: sum of val * D1[col, :]
            const float v = val[i];
            const float* __restrict__ d1 = D1 + static_cast<std::size_t>(key[i] - base) * static_cast<std::size_t>(N);
            for (std::int64_t n = 0; n < N; ++n) t[n] += v * d1[n];
        }
        float* __restrict__ c = C + static_cast<std::size_t>(row) * static_cast<std::size_t>(Z);
        for (std::int64_t n = 0; n < N; ++n) {                   // C[row,:] += tmp[n] * D2[n,:]
            const float tv = t[n];
            const float* __restrict__ d2 = D2 + static_cast<std::size_t>(n) * static_cast<std::size_t>(Z);
            for (std::int64_t z = 0; z < Z; ++z) c[z] += tv * d2[z];
        }
    }
}
}  // namespace
bool chain_rows(const Coo& S, std::int64_t M, std::int64_t K, const float* D1, std::int64_t N, const float* D2, std::int64_t Z, float* C, float beta) {
    const std::vector<int> ord = S.order();
    for (std::size_t l = 0; l < ord.size(); ++l) if (ord[l] != static_cast<int>(l)) return false;   // keys must be row-major over the original axes
    const std::size_t nnz = S.nnz();
    const std::size_t cells = static_cast<std::size_t>(M) * static_cast<std::size_t>(Z);
    if (beta == 0.f) std::fill(C, C + cells, 0.f);
    else if (beta != 1.f) for (std::size_t i = 0; i < cells; ++i) C[i] *= beta;
    if (nnz == 0) return true;
    std::vector<float> tmp(static_cast<std::size_t>(N));
    const std::uint64_t uK = static_cast<std::uint64_t>(K);
    rows_kernel(S.key.data(), S.val.data(), nnz, uK, D1, N, D2, Z, C, tmp.data());
    return true;
}
}  // namespace logds::AGREE::coo::fused
