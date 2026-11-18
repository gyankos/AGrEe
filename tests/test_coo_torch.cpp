// test_coo_torch.cpp (Catch2) - the COO einsum and its sparse backward against LibTorch (built with -DLOGDS_WITH_TORCH=ON):
//   * forward  : torch::einsum on the densified operands,
//   * backward : torch autograd on dense leaves; the gradient of a sparse operand must equal torch's dense gradient restricted to the pattern,
//                the gradient of a dense operand must equal torch's gradient exactly (up to rounding),
//   * sparse.mm: at::_sparse_mm(A_coo, B) with A requiring grad: its gradient has exactly the pattern of A and must equal ours,
//   * limits   : torch::einsum on a sparse COO operand throws (documented, so the benchmark's `unsupported` rows stay honest).
#ifdef MINI_WITH_TORCH
#include <torch/torch.h>
#ifdef CHECK
#undef CHECK
#endif
#ifdef CHECK_FALSE
#undef CHECK_FALSE
#endif
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <map>
#include <random>
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"

using namespace logds::AGREE;
using coo::Coo;
using coo::Dims;

namespace {
struct TCase { const char* eq; std::vector<Dims> dims; std::vector<bool> sparse; };
const std::vector<TCase> kT = {
    {"ij,jk->ik", {{12, 15}, {15, 9}}, {true, false}},   {"ij,jk->ik", {{12, 15}, {15, 9}}, {true, true}},   {"ij,jk->ik", {{12, 15}, {15, 9}}, {false, true}},
    {"bij,bjk->bik", {{3, 6, 7}, {3, 7, 5}}, {true, false}}, {"bi,ia,ac->bc", {{9, 8}, {8, 5}, {5, 6}}, {true, false, false}},
    {"sa,sb,sc->s", {{10, 6}, {10, 5}, {10, 4}}, {true, true, true}}, {"ij,jk,ki->", {{7, 8}, {8, 9}, {9, 7}}, {true, true, true}},
    {"ijk,jr,kr->ir", {{5, 6, 7}, {6, 4}, {7, 4}}, {true, false, false}}, {"abc,cd->abd", {{4, 5, 6}, {6, 3}}, {true, false}},
    {"i,j->ij", {{7}, {9}}, {true, true}},               {"ij,ij->", {{6, 7}, {6, 7}}, {true, true}},
};

struct Data {
    std::vector<Coo> coos;
    std::vector<std::vector<float>> dense;
};
Data make(const TCase& c, double density, std::uint32_t seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> U(-1.f, 1.f), P(0.f, 1.f);
    Data D;
    D.coos.resize(c.dims.size());
    D.dense.resize(c.dims.size());
    for (std::size_t k = 0; k < c.dims.size(); ++k) {
        std::size_t n = 1;
        for (auto d : c.dims[k]) n *= static_cast<std::size_t>(d);
        D.dense[k].assign(n, 0.f);
        std::vector<std::uint64_t> keys;
        std::vector<float> vals;
        for (std::size_t i = 0; i < n; ++i) {
            const float v = U(g);
            if (!c.sparse[k]) { D.dense[k][i] = v; continue; }
            if (P(g) < density) {
                const float x = P(g) < 0.1f ? 0.f : v;  // explicit zeros stay in the pattern
                keys.push_back(i);
                vals.push_back(x);
                D.dense[k][i] = x;
            }
        }
        if (c.sparse[k]) D.coos[k] = Coo::from_keys(c.dims[k], keys, vals);
    }
    return D;
}
torch::Tensor to_t(const std::vector<float>& v, const Dims& d) {
    std::vector<int64_t> s(d.begin(), d.end());
    return torch::from_blob(const_cast<float*>(v.data()), s, torch::kFloat32).clone();
}
bool close(float a, float b, float tol = 2e-5f) { return std::abs(a - b) <= tol * std::max(1.f, std::max(std::abs(a), std::abs(b))); }
}  // namespace

TEST_CASE("coo vs libtorch: forward and sparse backward", "[coo][torch]") {
    for (double density : {0.05, 0.3}) {
        for (const auto& c : kT) {
            const Data D = make(c, density, 21);
            std::vector<torch::Tensor> leaves;
            for (std::size_t k = 0; k < c.dims.size(); ++k) leaves.push_back(to_t(D.dense[k], c.dims[k]).set_requires_grad(true));
            const auto y = torch::einsum(c.eq, leaves);
            torch::manual_seed(1234 + static_cast<int>(density * 1000));
            auto G = torch::randn(y.sizes(), torch::TensorOptions().dtype(torch::kFloat32));
            (y * G).sum().backward();

            std::vector<coo::Arg> args(c.dims.size());
            for (std::size_t k = 0; k < c.dims.size(); ++k) {
                if (c.sparse[k]) args[k].sparse = &D.coos[k];
                else { args[k].dense = D.dense[k].data(); args[k].dense_dims = c.dims[k]; }
            }
            INFO(c.eq << " density " << density);
            const NdVec out = coo::einsum_dense_out(c.eq, args);
            const auto yc = y.contiguous();
            REQUIRE(static_cast<std::size_t>(yc.numel()) == out.size());
            for (std::size_t i = 0; i < out.size(); ++i) REQUIRE(close(out.values().data()[i], yc.data_ptr<float>()[i], 1e-4f));

            const auto Gc = G.contiguous();
            std::vector<float> Gv(Gc.data_ptr<float>(), Gc.data_ptr<float>() + Gc.numel());
            coo::Arg dY;
            dY.dense = Gv.data();
            dY.dense_dims = Dims(y.sizes().begin(), y.sizes().end());
            const auto R = coo::einsum_backward(c.eq, args, dY, std::vector<bool>(c.dims.size(), true));
            for (std::size_t k = 0; k < c.dims.size(); ++k) {
                const auto g = leaves[k].grad().contiguous();
                if (c.sparse[k]) {
                    REQUIRE(R.grad[k].size() == D.coos[k].nnz());
                    for (std::size_t i = 0; i < D.coos[k].nnz(); ++i) {
                        INFO("operand " << k << " entry " << i << " key " << D.coos[k].original_key(i) << " ours " << R.grad[k][i] << " torch " << g.data_ptr<float>()[D.coos[k].original_key(i)]);
                        REQUIRE(close(R.grad[k][i], g.data_ptr<float>()[D.coos[k].original_key(i)], 1e-4f));  // dense gradient restricted to the pattern
                    }
                } else {
                    REQUIRE(R.grad[k].size() == static_cast<std::size_t>(g.numel()));
                    for (std::size_t i = 0; i < R.grad[k].size(); ++i) REQUIRE(close(R.grad[k][i], g.data_ptr<float>()[i], 1e-4f));
                }
            }
        }
    }
}

TEST_CASE("coo vs libtorch: torch.sparse.mm gradient has exactly the pattern and the same values", "[coo][torch]") {
    const TCase c = {"ij,jk->ik", {{14, 11}, {11, 8}}, {true, false}};
    for (double density : {0.05, 0.3}) {
        const Data D = make(c, density, 5);
        const Coo& A = D.coos[0];
        // torch sparse COO with the same pattern (explicit zeros included)
        std::vector<int64_t> rows(A.nnz()), cols(A.nnz());
        std::vector<float> vals(A.val.begin(), A.val.end());
        for (std::size_t i = 0; i < A.nnz(); ++i) { const auto co = A.coords_of(i); rows[i] = co[0]; cols[i] = co[1]; }
        auto idx = torch::stack({torch::tensor(rows), torch::tensor(cols)});
        auto As = torch::sparse_coo_tensor(idx, torch::tensor(vals), {14, 11}).coalesce().set_requires_grad(true);
        auto B = to_t(D.dense[1], c.dims[1]).set_requires_grad(true);
        auto Cc = at::_sparse_mm(As, B);
        torch::manual_seed(99);
        auto G = torch::randn(Cc.sizes());
        (Cc * G).sum().backward();
        std::vector<coo::Arg> args(2);
        args[0].sparse = &D.coos[0];
        args[1].dense = D.dense[1].data();
        args[1].dense_dims = c.dims[1];
        const auto Gc = G.contiguous();
        std::vector<float> Gv(Gc.data_ptr<float>(), Gc.data_ptr<float>() + Gc.numel());
        coo::Arg dY;
        dY.dense = Gv.data();
        dY.dense_dims = {14, 8};
        const auto R = coo::einsum_backward("ij,jk->ik", args, dY, {true, true});
        const auto gA = As.grad().coalesce();
        // torch's gradient: same nnz as the input pattern, same order (both sorted row-major)
        REQUIRE(static_cast<std::size_t>(gA._nnz()) == A.nnz());
        const auto gv = gA.values().contiguous();
        for (std::size_t i = 0; i < A.nnz(); ++i) REQUIRE(close(R.grad[0][i], gv.data_ptr<float>()[i], 1e-4f));
        const auto gB = B.grad().contiguous();
        for (std::size_t i = 0; i < R.grad[1].size(); ++i) REQUIRE(close(R.grad[1][i], gB.data_ptr<float>()[i], 1e-4f));
    }
}

TEST_CASE("libtorch limits: torch::einsum does not accept sparse operands", "[coo][torch]") {
    auto a = torch::randn({6, 5}).relu().to_sparse();
    auto b = torch::randn({5, 4});
    REQUIRE_THROWS(torch::einsum("ij,jk->ik", {a, b}));
    auto acsr = torch::randn({6, 5}).relu().to_sparse_csr();
    REQUIRE_THROWS(torch::einsum("ij,jk->ik", {acsr, b}));
}
#endif
