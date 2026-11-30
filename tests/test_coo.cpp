// test_coo.cpp (Catch2) - sorted packed-key COO (std and NumCpp-only storage), its lazy CSF view and the COO einsum, against a dense reference.
// Inputs are deliberately awkward: unsorted triplets, duplicate coordinates (summed in input order), explicit zeros (kept in the pattern),
// empty tensors, rank 1..4, every axis permutation. The einsum result is compared with NdVec::einsum_reference on the densified operands, and the
// OUTPUT PATTERN is checked: every cell outside the pattern is exactly 0 in the reference (nothing is lost), every cell in it matches.
#include "jit_harness.hpp"

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <set>
#include <map>
#include <random>
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_simd.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/outer/outer.hpp"
#include "logds/AGREE/hw/scratch.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"
#include "logds/AGREE/hw/machine_profile.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/plan_hints.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/canon.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/chainsp/chainsp.hpp"
#include <fstream>
#include <sstream>
#include "logds/AGREE/hw/memory_budget.hpp"

namespace {
using namespace logds::AGREE;
using coo::Coo;
using coo::Dims;
using coo::NcCoo;

struct Triplets {
    Dims dims;
    std::vector<std::int64_t> coords;
    std::vector<float> vals;
    std::vector<float> dense;  // reference: input-order float accumulation
};

Triplets make_triplets(const Dims& dims, double density, double dup_frac, double zero_frac, std::uint32_t seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::uniform_real_distribution<double> P(0, 1);
    Triplets T;
    T.dims = dims;
    std::size_t N = 1;
    for (auto d : dims) N *= static_cast<std::size_t>(d);
    T.dense.assign(N, 0.f);
    auto push = [&](const std::vector<std::int64_t>& c) {
        const float v = P(g) < zero_frac ? 0.f : U(g);
        std::size_t lin = 0;
        for (std::size_t a = 0; a < dims.size(); ++a) { T.coords.push_back(c[a]); lin = lin * static_cast<std::size_t>(dims[a]) + static_cast<std::size_t>(c[a]); }
        T.vals.push_back(v);
        T.dense[lin] += v;
    };
    std::vector<std::int64_t> c(dims.size());
    for (std::size_t lin = 0; lin < N; ++lin) {
        if (P(g) >= density) continue;
        std::size_t r = lin;
        for (std::size_t a = dims.size(); a-- > 0;) { c[a] = static_cast<std::int64_t>(r % static_cast<std::size_t>(dims[a])); r /= static_cast<std::size_t>(dims[a]); }
        push(c);
        if (P(g) < dup_frac) push(c);  // a duplicate coordinate
    }
    // shuffle the triplets (the sum order of duplicates then differs from the generation order, so recompute the reference in the shuffled order)
    const std::size_t n = T.vals.size(), r = dims.size();
    std::vector<std::size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), g);
    std::vector<std::int64_t> c2(n * r);
    std::vector<float> v2(n);
    std::fill(T.dense.begin(), T.dense.end(), 0.f);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t lin = 0;
        for (std::size_t a = 0; a < r; ++a) { c2[i * r + a] = T.coords[perm[i] * r + a]; lin = lin * static_cast<std::size_t>(dims[a]) + static_cast<std::size_t>(c2[i * r + a]); }
        v2[i] = T.vals[perm[i]];
        T.dense[lin] += v2[i];
    }
    T.coords = std::move(c2);
    T.vals = std::move(v2);
    return T;
}

NdVec to_nd(const Dims& d, const std::vector<float>& v) { return NdVec(IntShape(d.begin(), d.end()), v); }

[[maybe_unused]] bool close(float a, float b, float tol = 1e-5f) { return std::abs(a - b) <= tol * std::max(1.f, std::max(std::abs(a), std::abs(b))); }

// ---- rounding-error bound: an exact (double) reference and a tolerance derived from the computation, not a fixed number ------------------------------
// Each product of k float factors carries <= (k-1) u, each pairwise-plan intermediate and the final result one more u, with u = 2^-24; the sparse path
// accumulates in double, so the summation itself adds nothing at float precision. The error of any output element is therefore bounded by
// (2*nops + 2) * u * sum|terms| whatever the number of terms. (A float accumulation of n terms would need n*u instead; that is what the old fixed 1e-5 hid.)
constexpr double kU = 5.9604644775390625e-8;  // 2^-24
struct Exact {
    std::vector<double> y, asum;  // exact value and sum of |term| per output element
};
Exact brute_forward(const std::string& eq, const std::vector<Dims>& dims, const std::vector<std::vector<float>>& x) {
    const auto arrow = eq.find("->");
    std::vector<std::string> in;
    for (std::size_t p = 0;;) {
        const auto q = eq.find(',', p);
        in.push_back(eq.substr(p, (q == std::string::npos ? arrow : q) - p));
        if (q == std::string::npos || q > arrow) break;
        p = q + 1;
    }
    const std::string out = eq.substr(arrow + 2);
    std::map<char, std::int64_t> size;
    for (std::size_t k = 0; k < in.size(); ++k)
        for (std::size_t a = 0; a < in[k].size(); ++a) size[in[k][a]] = dims[k][a];
    std::string labels;
    for (auto& [ch, n] : size) labels += ch;
    std::map<char, std::int64_t> cur;
    for (char ch : labels) cur[ch] = 0;
    auto lin = [&](const std::string& l, const std::vector<std::int64_t>* d) {
        std::size_t r = 0;
        for (std::size_t a = 0; a < l.size(); ++a) r = r * static_cast<std::size_t>(d ? (*d)[a] : size.at(l[a])) + static_cast<std::size_t>(cur[l[a]]);
        return r;
    };
    std::size_t on = 1;
    for (char ch : out) on *= static_cast<std::size_t>(size.at(ch));
    Exact E;
    E.y.assign(on, 0.0);
    E.asum.assign(on, 0.0);
    if (labels.empty()) return E;
    while (true) {
        double prod = 1.0;
        for (std::size_t k = 0; k < in.size(); ++k) prod *= static_cast<double>(x[k][lin(in[k], &dims[k])]);
        const std::size_t o = lin(out, nullptr);
        E.y[o] += prod;
        E.asum[o] += std::abs(prod);
        std::size_t i = labels.size();
        bool done = true;
        while (i-- > 0) {
            if (++cur[labels[i]] < size[labels[i]]) { done = false; break; }
            cur[labels[i]] = 0;
        }
        if (done) return E;
    }
}
double g_worst_ratio = 0;  // largest observed |error| / (u * sum|terms|) over the checks below (reported by the tests)
bool within(double got, double exact, double asum, std::size_t nops) {
    const double err = std::abs(got - exact), unit = kU * asum;
    if (unit > 0) g_worst_ratio = std::max(g_worst_ratio, err / unit);
    return err <= (2.0 * static_cast<double>(nops) + 2.0) * unit;
}
}  // namespace

TEST_CASE("coo: construction handles unsorted, duplicate, explicit-zero and empty input", "[coo]") {
    for (auto algo : {coo::SortAlgo::Radix, coo::SortAlgo::Argsort}) {
        for (const Dims& dims : std::vector<Dims>{{37}, {6, 7}, {5, 4, 6}, {3, 4, 2, 5}}) {
            for (double density : {0.0, 0.05, 0.3, 1.0}) {
                const auto T = make_triplets(dims, density, 0.3, 0.2, 11);
                const Coo c = Coo::from_triplets(dims, T.coords.data(), T.vals.data(), T.vals.size(), algo);
                REQUIRE(std::is_sorted(c.key.begin(), c.key.end()));
                REQUIRE(std::adjacent_find(c.key.begin(), c.key.end()) == c.key.end());  // unique
                std::vector<float> d(T.dense.size());
                c.to_dense(d.data());
                REQUIRE(d == T.dense);  // bit for bit: duplicates are summed in input order
                // the pattern holds every input coordinate, explicit zeros included
                std::set<std::uint64_t> seen;
                for (std::size_t i = 0; i < T.vals.size(); ++i) {
                    std::uint64_t k = 0;
                    for (std::size_t a = 0; a < dims.size(); ++a) k = k * static_cast<std::uint64_t>(dims[a]) + static_cast<std::uint64_t>(T.coords[i * dims.size() + a]);
                    seen.insert(k);
                }
                REQUIRE(c.nnz() == seen.size());
            }
        }
    }
    const Dims dims{4, 4};
    const std::int64_t bad[2] = {4, 0};
    const float v = 1.f;
    REQUIRE_THROWS(Coo::from_triplets(dims, bad, &v, 1));
}

TEST_CASE("coo: radix and argsort agree, NumCpp-only storage agrees with std", "[coo]") {
    for (const Dims& dims : std::vector<Dims>{{6, 7}, {5, 4, 6}, {3, 4, 2, 5}}) {
        const auto T = make_triplets(dims, 0.25, 0.3, 0.2, 5);
        const Coo a = Coo::from_triplets(dims, T.coords.data(), T.vals.data(), T.vals.size(), coo::SortAlgo::Radix);
        const Coo b = Coo::from_triplets(dims, T.coords.data(), T.vals.data(), T.vals.size(), coo::SortAlgo::Argsort);
        REQUIRE(std::equal(a.key.begin(), a.key.end(), b.key.begin(), b.key.end()));
        REQUIRE(std::equal(a.val.begin(), a.val.end(), b.val.begin(), b.val.end()));
        // NumCpp-only: feed the UNSORTED packed keys
        std::vector<std::uint64_t> keys(T.vals.size());
        for (std::size_t i = 0; i < keys.size(); ++i) {
            std::uint64_t k = 0;
            for (std::size_t q = 0; q < dims.size(); ++q) k = k * static_cast<std::uint64_t>(dims[q]) + static_cast<std::uint64_t>(T.coords[i * dims.size() + q]);
            keys[i] = k;
        }
        const NcCoo n = NcCoo::from_keys(dims, keys.data(), T.vals.data(), keys.size());
        const Coo m = n.to_coo();
        REQUIRE(std::equal(m.key.begin(), m.key.end(), a.key.begin(), a.key.end()));
        REQUIRE(std::equal(m.val.begin(), m.val.end(), a.val.begin(), a.val.end()));
    }
    const NcCoo e = NcCoo::from_keys({4, 4}, nullptr, nullptr, 0);
    REQUIRE(e.nnz() == 0);
}

TEST_CASE("coo: in-place cached CSF view equals the allocating tree, survives copies", "[coo]") {
    for (const Dims& dims : std::vector<Dims>{{37}, {6, 7}, {5, 4, 6}, {3, 4, 2, 5}}) {
        for (double density : {0.0, 0.05, 0.4, 1.0}) {
            const auto T = make_triplets(dims, density, 0.2, 0.1, 9);
            Coo c = Coo::from_triplets(dims, T.coords.data(), T.vals.data(), T.vals.size());
            std::vector<int> id(dims.size());
            std::iota(id.begin(), id.end(), 0);
            const csf::Tensor t = c.csf(id);
            for (int rep = 0; rep < 2; ++rep) {  // second call: cached
                const Coo cc = rep ? c : c;       // a copy must recompute its pointers from its own storage
                const csf::View v = cc.csf_view();
                REQUIRE(v.nnz == t.nnz());
                REQUIRE(v.vals == cc.val.data());  // values are shared, not copied
                if (t.nnz() == 0) continue;
                REQUIRE(v.root == static_cast<std::int32_t>(t.idx[0].size()));
                for (std::size_t l = 0; l < dims.size(); ++l)
                    for (std::size_t i = 0; i < t.idx[l].size(); ++i) REQUIRE(v.idx[l][i] == t.idx[l][i]);
                for (std::size_t l = 0; l + 1 < dims.size(); ++l)
                    for (std::size_t i = 0; i < t.ptr[l].size(); ++i) REQUIRE(v.ptr[l][i] == t.ptr[l][i]);
            }
        }
    }
}

TEST_CASE("coo: CSF view for every axis order, std single pass vs NumCpp primitives", "[coo]") {
    for (const Dims& dims : std::vector<Dims>{{6, 7}, {5, 4, 6}, {3, 4, 2, 5}}) {
        const auto T = make_triplets(dims, 0.2, 0.2, 0.1, 3);
        const Coo c = Coo::from_triplets(dims, T.coords.data(), T.vals.data(), T.vals.size());
        const NcCoo nc_c = NcCoo::from_coo(c);
        std::vector<int> perm(dims.size());
        std::iota(perm.begin(), perm.end(), 0);
        do {
            for (auto algo : {coo::SortAlgo::Radix, coo::SortAlgo::Argsort}) {
                const csf::Tensor t = c.csf(perm, algo);
                // reference: the CSF of the dense tensor in the same level order
                const IntShape shape(dims.begin(), dims.end());
                const csf::Tensor ref = csf::from_dense(c.val.empty() ? T.dense.data() : [&] { static std::vector<float> d; d.assign(T.dense.size(), 0.f); c.to_dense(d.data()); return d.data(); }(), shape, perm);
                // from_dense drops explicit zeros, the COO view keeps them: compare after removing zero leaves via densification
                std::vector<float> dt(static_cast<std::size_t>(c.numel()), 0.f), dr(dt.size(), 0.f);
                t.to_dense(dt.data());
                ref.to_dense(dr.data());
                REQUIRE(dt == dr);
                REQUIRE(t.nnz() == c.nnz());  // explicit zeros are pattern
            }
            const csf::Tensor t = c.csf(perm);
            const coo::NcCsf nt = nc_c.csf(perm);
            const csf::View v = nt.view();
            REQUIRE(v.nnz == t.nnz());
            REQUIRE(v.root == static_cast<std::int32_t>(t.idx[0].size()));
            for (std::size_t l = 0; l < dims.size(); ++l)
                for (std::size_t i = 0; i < t.idx[l].size(); ++i) REQUIRE(v.idx[l][i] == t.idx[l][i]);
            for (std::size_t l = 0; l + 1 < dims.size(); ++l)
                for (std::size_t i = 0; i < t.ptr[l].size(); ++i) REQUIRE(v.ptr[l][i] == t.ptr[l][i]);
            for (std::size_t i = 0; i < t.nnz(); ++i) REQUIRE(v.vals[i] == t.vals[i]);
        } while (std::next_permutation(perm.begin(), perm.end()));
    }
}

namespace {
struct EqCase { const char* eq; std::vector<Dims> dims; std::vector<bool> sparse; };
const std::vector<EqCase> kEq = {
    {"ij,jk->ik", {{9, 11}, {11, 8}}, {true, true}},   {"ij,jk->ik", {{9, 11}, {11, 8}}, {true, false}}, {"ij,jk->ik", {{9, 11}, {11, 8}}, {false, true}},
    {"ij,jk->ki", {{9, 11}, {11, 8}}, {true, true}},   {"ji,jk->ik", {{11, 9}, {11, 8}}, {true, true}},  {"bij,bjk->bik", {{3, 6, 7}, {3, 7, 5}}, {true, true}},
    {"ij,j->i", {{9, 11}, {11}}, {true, true}},        {"ij,ij->", {{9, 11}, {9, 11}}, {true, true}},    {"ij,ij->ij", {{9, 11}, {9, 11}}, {true, true}},
    {"ij,jk,kl->il", {{6, 7}, {7, 8}, {8, 5}}, {true, true, true}}, {"ij,jk,ki->", {{6, 7}, {7, 8}, {8, 6}}, {true, true, true}},
    {"ijk,jr,kr->ir", {{5, 6, 7}, {6, 4}, {7, 4}}, {true, false, false}}, {"ijk,jr,kr->ir", {{5, 6, 7}, {6, 4}, {7, 4}}, {true, true, true}},
    {"i,j->ij", {{7}, {9}}, {true, true}},             {"i,j->ij", {{7}, {9}}, {true, false}},          {"ab,cd->abcd", {{3, 4}, {5, 2}}, {true, true}},
    {"ij->ji", {{7, 9}}, {true}},                      {"ijk->j", {{4, 5, 6}}, {true}},                 {"ijk->", {{4, 5, 6}}, {true}},
    {"ij,jk->", {{9, 11}, {11, 8}}, {true, true}},
    // pairwise plans with sparse intermediates (a dense operand binds a contracted label no sparse operand owns)
    {"bi,ia,ac->bc", {{8, 7}, {7, 5}, {5, 6}}, {true, false, false}},   {"ij,jk,kl->il", {{6, 7}, {7, 8}, {8, 5}}, {false, true, false}},
    {"ij,jk,kl->il", {{6, 7}, {7, 8}, {8, 5}}, {true, false, true}},    {"ij,jk,kl,lm->im", {{6, 7}, {7, 8}, {8, 5}, {5, 4}}, {true, false, false, false}},
    {"ij,jk,kl,lm->im", {{6, 7}, {7, 8}, {8, 5}, {5, 4}}, {false, true, false, true}}, {"ij,jk,kl->", {{6, 7}, {7, 8}, {8, 6}}, {true, false, false}},     {"abc,cd->abd", {{4, 3, 5}, {5, 6}}, {true, true}},
};
}  // namespace

TEST_CASE("coo: einsum on COO operands equals the dense reference, pattern is exact", "[coo][einsum]") {
    for (double density : {0.0, 0.03, 0.2, 0.7}) {
        for (const auto& ec : kEq) {
            for (bool use_nc : {false, true}) {
                std::vector<Coo> coos(ec.dims.size());
                std::vector<NcCoo> ncs(ec.dims.size());
                std::vector<std::vector<float>> dense(ec.dims.size());
                std::vector<NdVec> nds;
                std::vector<coo::Arg> args(ec.dims.size());
                for (std::size_t k = 0; k < ec.dims.size(); ++k) {
                    const auto T = make_triplets(ec.dims[k], ec.sparse[k] ? density : 1.0, 0.2, 0.15, static_cast<std::uint32_t>(100 + k));
                    if (ec.sparse[k]) {
                        coos[k] = Coo::from_triplets(ec.dims[k], T.coords.data(), T.vals.data(), T.vals.size());
                        dense[k].assign(T.dense.size(), 0.f);
                        coos[k].to_dense(dense[k].data());
                        if (use_nc) { ncs[k] = NcCoo::from_coo(coos[k]); args[k].nc_sparse = &ncs[k]; }
                        else args[k].sparse = &coos[k];
                    } else {
                        dense[k] = T.dense;
                        args[k].dense = dense[k].data();
                        args[k].dense_dims = ec.dims[k];
                    }
                    nds.push_back(to_nd(ec.dims[k], dense[k]));
                }
                const NdVec ref = NdVec::einsum_reference(ec.eq, nds);
                const Exact ex = brute_forward(ec.eq, ec.dims, dense);
                coo::EinsumStats st;
                const Coo out = coo::einsum(ec.eq, args, &st);
                INFO(ec.eq << " density " << density << (use_nc ? " numcpp" : " std"));
                REQUIRE(std::is_sorted(out.key.begin(), out.key.end()));
                REQUIRE(std::adjacent_find(out.key.begin(), out.key.end()) == out.key.end());
                REQUIRE(static_cast<std::size_t>(out.numel()) == ref.size());
                std::vector<char> in_pat(ref.size(), 0);
                for (std::size_t i = 0; i < out.key.size(); ++i) {
                    in_pat[out.key[i]] = 1;
                    REQUIRE(within(out.val[i], ex.y[out.key[i]], ex.asum[out.key[i]], ec.dims.size()));
                }
                for (std::size_t i = 0; i < ref.size(); ++i)
                    if (!in_pat[i]) REQUIRE(ref.values().data()[i] == 0.f);  // nothing outside the pattern is lost
                const NdVec dn = coo::einsum_dense_out(ec.eq, args);
                for (std::size_t i = 0; i < ref.size(); ++i) REQUIRE(within(dn.values().data()[i], ex.y[i], ex.asum[i], ec.dims.size()));
            }
        }
    }
}

TEST_CASE("coo: einsum with an empty operand is empty; a dense-only equation works", "[coo][einsum]") {
    Coo e;
    e.dims = {5, 6};
    std::vector<float> B(6 * 4, 1.f);
    coo::Arg a, b;
    a.sparse = &e;
    b.dense = B.data();
    b.dense_dims = {6, 4};
    const Coo out = coo::einsum("ij,jk->ik", {a, b});
    REQUIRE(out.nnz() == 0);
    REQUIRE(out.dims == Dims({5, 4}));
}

// ---- backward: sparse gradients restricted to the pattern, against an independent double-precision brute force ---------------------------------
namespace {
struct Brute {
    std::vector<std::vector<double>> grad, asum;  // gradient and sum of |term| per entry
};
// grad_k[coords_k] += G[coords_out] * prod_{m != k} x_m[coords_m]  over every assignment of all labels (dense arrays, row-major)
Brute brute_grads(const std::string& eq, const std::vector<Dims>& dims, const std::vector<std::vector<float>>& x, const std::vector<float>& G) {
    const auto arrow = eq.find("->");
    std::vector<std::string> in;
    for (std::size_t p = 0;;) {
        const auto q = eq.find(',', p);
        in.push_back(eq.substr(p, (q == std::string::npos ? arrow : q) - p));
        if (q == std::string::npos || q > arrow) break;
        p = q + 1;
    }
    const std::string out = eq.substr(arrow + 2);
    std::map<char, std::int64_t> size;
    for (std::size_t k = 0; k < in.size(); ++k)
        for (std::size_t a = 0; a < in[k].size(); ++a) size[in[k][a]] = dims[k][a];
    std::string labels;
    for (auto& [c, n] : size) labels += c;
    std::map<char, std::int64_t> cur;
    for (char c : labels) cur[c] = 0;
    Brute B;
    for (auto& v : x) { B.grad.emplace_back(v.size(), 0.0); B.asum.emplace_back(v.size(), 0.0); }
    auto lin = [&](const std::string& l, const Dims& d) {
        std::size_t r = 0;
        for (std::size_t a = 0; a < l.size(); ++a) r = r * static_cast<std::size_t>(d[a]) + static_cast<std::size_t>(cur[l[a]]);
        return r;
    };
    std::map<char, std::int64_t> osz;
    Dims odims;
    for (char c : out) odims.push_back(size.at(c));
    while (true) {
        const double g = G[lin(out, odims)];
        std::vector<std::size_t> at(in.size());
        for (std::size_t k = 0; k < in.size(); ++k) at[k] = lin(in[k], dims[k]);
        for (std::size_t k = 0; k < in.size(); ++k) {
            double prod = g;
            for (std::size_t m = 0; m < in.size(); ++m)
                if (m != k) prod *= static_cast<double>(x[m][at[m]]);
            B.grad[k][at[k]] += prod;
            B.asum[k][at[k]] += std::abs(prod);
        }
        std::size_t i = labels.size();
        while (i-- > 0) {
            if (++cur[labels[i]] < size[labels[i]]) break;
            cur[labels[i]] = 0;
            if (i == 0) return B;
        }
        if (labels.empty()) return B;
    }
}
}  // namespace

TEST_CASE("coo: backward - sparse gradients are the dense gradient restricted to the pattern", "[coo][backward]") {
    for (double density : {0.0, 0.1, 0.4}) {
        for (const auto& ec : kEq) {
            for (int variant = 0; variant < 3; ++variant) {  // 0: dense dY, std storage   1: sparse dY (own pattern), std   2: dense dY, NumCpp storage
                const std::string eq = ec.eq;
                std::vector<Coo> coos(ec.dims.size());
                std::vector<NcCoo> ncs(ec.dims.size());
                std::vector<std::vector<float>> dense(ec.dims.size());
                std::vector<coo::Arg> args(ec.dims.size());
                std::vector<NdVec> nds;
                for (std::size_t k = 0; k < ec.dims.size(); ++k) {
                    const auto T = make_triplets(ec.dims[k], ec.sparse[k] ? density : 1.0, 0.2, 0.2, static_cast<std::uint32_t>(300 + k));
                    if (ec.sparse[k]) {
                        coos[k] = Coo::from_triplets(ec.dims[k], T.coords.data(), T.vals.data(), T.vals.size());
                        dense[k].assign(T.dense.size(), 0.f);
                        coos[k].to_dense(dense[k].data());
                        if (variant == 2) { ncs[k] = NcCoo::from_coo(coos[k]); args[k].nc_sparse = &ncs[k]; }
                        else args[k].sparse = &coos[k];
                    } else {
                        dense[k] = T.dense;
                        args[k].dense = dense[k].data();
                        args[k].dense_dims = ec.dims[k];
                    }
                    nds.push_back(to_nd(ec.dims[k], dense[k]));
                }
                const NdVec ref = NdVec::einsum_reference(eq, nds);
                Dims odims(ref.shape().begin(), ref.shape().end());
                std::vector<float> G(ref.size());
                {
                    std::mt19937 g(77);
                    std::uniform_real_distribution<float> U(-1.f, 1.f);
                    for (auto& v : G) v = U(g);
                }
                Coo gs;
                coo::Arg dY;
                std::vector<float> Geff = G;
                if (variant == 1) {  // upstream gradient with its own sparse pattern: cells outside count as 0
                    std::vector<std::uint64_t> keys;
                    std::vector<float> vals;
                    for (std::size_t i = 0; i < G.size(); i += 2) { keys.push_back(i); vals.push_back(G[i]); }
                    gs = Coo::from_keys(odims, keys, vals);
                    std::fill(Geff.begin(), Geff.end(), 0.f);
                    gs.to_dense(Geff.data());
                    dY.sparse = &gs;
                } else {
                    dY.dense = G.data();
                    dY.dense_dims = odims;
                }
                INFO(eq << " density " << density << " variant " << variant);
                const auto B = brute_grads(eq, ec.dims, dense, Geff);
                std::vector<bool> need(ec.dims.size(), true);
                const auto R = coo::einsum_backward(eq, args, dY, need);
                for (std::size_t k = 0; k < ec.dims.size(); ++k) {
                    if (ec.sparse[k]) {
                        REQUIRE(R.grad[k].size() == coos[k].nnz());  // exactly the pattern
                        for (std::size_t i = 0; i < coos[k].nnz(); ++i) REQUIRE(within(R.grad[k][i], B.grad[k][coos[k].key[i]], B.asum[k][coos[k].key[i]], ec.dims.size() + 2));
                    } else {
                        REQUIRE(R.grad[k].size() == dense[k].size());
                        for (std::size_t i = 0; i < dense[k].size(); ++i) REQUIRE(within(R.grad[k][i], B.grad[k][i], B.asum[k][i], ec.dims.size() + 2));
                    }
                }
            }
        }
    }
}

// ---- single block, order tag, in-place reorder, derived views ----------------------------------------------------------------------------------
TEST_CASE("coo: reorder is one in-place sort, round-trips, and all sort variants agree", "[coo][block]") {
    for (const Dims& dims : std::vector<Dims>{{6, 7}, {5, 4, 6}, {3, 4, 2, 5}}) {
        const auto T = make_triplets(dims, 0.3, 0.0, 0.1, 17);  // no duplicates: the unstable in-place variant must agree too
        for (auto algo : {coo::SortAlgo::Radix, coo::SortAlgo::InPlace, coo::SortAlgo::Argsort}) {
            Coo c = Coo::from_triplets(dims, T.coords.data(), T.vals.data(), T.vals.size(), algo);
            std::vector<float> d0(T.dense.size());
            c.to_dense(d0.data());
            REQUIRE(d0 == T.dense);
            const std::byte* block = reinterpret_cast<const std::byte*>(c.key.data());
            std::vector<int> perm(dims.size());
            std::iota(perm.begin(), perm.end(), 0);
            std::size_t expected_reorders = 0;
            do {
                const bool changes = perm != c.order();
                c.reorder(perm, algo);
                expected_reorders += changes;
                REQUIRE(c.order() == perm);
                REQUIRE(std::is_sorted(c.key.begin(), c.key.end()));
                REQUIRE(std::adjacent_find(c.key.begin(), c.key.end()) == c.key.end());
                std::vector<float> d(T.dense.size());
                c.to_dense(d.data());  // same tensor, whatever the stored order
                REQUIRE(d == T.dense);
                REQUIRE(reinterpret_cast<const std::byte*>(c.key.data()) == block);  // never reallocated: it is ONE block
                const csf::View v = c.csf_view();                                      // the index fits in the slack of the same block
                const auto* base = reinterpret_cast<const std::byte*>(v.idx[0]);
                REQUIRE(base >= block);
                REQUIRE(base < block + c.bytes());
            } while (std::next_permutation(perm.begin(), perm.end()));
            REQUIRE(c.reorders() == expected_reorders);
        }
    }
}

TEST_CASE("coo: derived (read-only) view equals the re-ordered tree, values read live, tensor untouched", "[coo][block]") {
    for (const Dims& dims : std::vector<Dims>{{6, 7}, {5, 4, 6}, {3, 4, 2, 5}}) {
        const auto T = make_triplets(dims, 0.3, 0.0, 0.1, 23);
        Coo c = Coo::from_triplets(dims, T.coords.data(), T.vals.data(), T.vals.size());
        std::vector<int> perm(dims.size());
        std::iota(perm.begin(), perm.end(), 0);
        do {
            const std::size_t before = c.reorders();
            const std::vector<std::uint64_t> keys_before(c.key.begin(), c.key.end());
            const csf::View dv = c.derived_view(perm);
            REQUIRE(c.reorders() == before);
            REQUIRE(std::equal(keys_before.begin(), keys_before.end(), c.key.begin(), c.key.end()));
            const csf::Tensor t = c.csf(perm);  // the allocating, re-ordered copy
            REQUIRE(dv.root == static_cast<std::int32_t>(t.idx[0].size()));
            for (std::size_t l = 0; l < dims.size(); ++l)
                for (std::size_t i = 0; i < t.idx[l].size(); ++i) REQUIRE(dv.idx[l][i] == t.idx[l][i]);
            for (std::size_t l = 0; l + 1 < dims.size(); ++l)
                for (std::size_t i = 0; i < t.ptr[l].size(); ++i) REQUIRE(dv.ptr[l][i] == t.ptr[l][i]);
            for (std::size_t q = 0; q < t.nnz(); ++q) REQUIRE(dv.vals[dv.perm[q]] == t.vals[q]);
            // values are read live: an update through val is visible without rebuilding anything
            if (c.nnz()) {
                const float old = c.val[0];
                c.val[0] = old + 1.f;
                const csf::View dv2 = c.derived_view(perm);
                bool seen = false;
                for (std::size_t q = 0; q < t.nnz(); ++q) seen = seen || dv2.vals[dv2.perm[q]] == old + 1.f;
                REQUIRE(seen);
                c.val[0] = old;
            }
        } while (std::next_permutation(perm.begin(), perm.end()));
    }
}

TEST_CASE("coo: einsum and backward do not depend on the stored order; backward never re-stores", "[coo][block][backward]") {
    for (const auto& ec : kEq) {
        if (ec.dims.size() > 3) continue;
        for (int mode = 0; mode < 2; ++mode) {  // 0: operands stored in reversed axis order   1: stored in the natural order
            const std::string eq = ec.eq;
            std::vector<Coo> coos(ec.dims.size());
            std::vector<std::vector<float>> dense(ec.dims.size());
            std::vector<coo::Arg> args(ec.dims.size());
            std::vector<NdVec> nds;
            for (std::size_t k = 0; k < ec.dims.size(); ++k) {
                const auto T = make_triplets(ec.dims[k], ec.sparse[k] ? 0.3 : 1.0, 0.0, 0.15, static_cast<std::uint32_t>(500 + k));
                if (ec.sparse[k]) {
                    coos[k] = Coo::from_triplets(ec.dims[k], T.coords.data(), T.vals.data(), T.vals.size());
                    if (mode == 0) { std::vector<int> rev(ec.dims[k].size()); std::iota(rev.rbegin(), rev.rend(), 0); coos[k].reorder(rev); }
                    dense[k].assign(T.dense.size(), 0.f);
                    coos[k].to_dense(dense[k].data());
                    args[k].sparse = &coos[k];
                } else {
                    dense[k] = T.dense;
                    args[k].dense = dense[k].data();
                    args[k].dense_dims = ec.dims[k];
                }
                nds.push_back(to_nd(ec.dims[k], dense[k]));
            }
            INFO(eq << " mode " << mode);
            const NdVec ref = NdVec::einsum_reference(eq, nds);
            const NdVec out = coo::einsum_dense_out(eq, args);
            { const Exact ex = brute_forward(eq, ec.dims, dense); for (std::size_t i = 0; i < ref.size(); ++i) REQUIRE(within(out.values().data()[i], ex.y[i], ex.asum[i], ec.dims.size())); }
            // backward: the stored orders (and values' positions) must not change; gradients are aligned with the stored order
            std::vector<std::vector<std::uint64_t>> keys_before;
            std::vector<std::size_t> re_before;
            for (auto& c : coos) { keys_before.emplace_back(c.key.begin(), c.key.end()); re_before.push_back(c.reorders()); }
            std::vector<float> G(ref.size());
            std::mt19937 g(5);
            std::uniform_real_distribution<float> U(-1.f, 1.f);
            for (auto& v : G) v = U(g);
            coo::Arg dY;
            dY.dense = G.data();
            dY.dense_dims = Dims(ref.shape().begin(), ref.shape().end());
            const auto B = brute_grads(eq, ec.dims, dense, G);
            const auto R = coo::einsum_backward(eq, args, dY, std::vector<bool>(ec.dims.size(), true));
            for (std::size_t k = 0; k < ec.dims.size(); ++k) {
                if (!ec.sparse[k]) {
                    for (std::size_t i = 0; i < dense[k].size(); ++i) REQUIRE(within(R.grad[k][i], B.grad[k][i], B.asum[k][i], ec.dims.size() + 2));
                    continue;
                }
                REQUIRE(std::equal(keys_before[k].begin(), keys_before[k].end(), coos[k].key.begin(), coos[k].key.end()));
                REQUIRE(coos[k].reorders() == re_before[k]);
                REQUIRE(R.grad[k].size() == coos[k].nnz());
                for (std::size_t i = 0; i < coos[k].nnz(); ++i) REQUIRE(within(R.grad[k][i], B.grad[k][coos[k].original_key(i)], B.asum[k][coos[k].original_key(i)], ec.dims.size() + 2));
            }
        }
    }
}

TEST_CASE("coo: a plan that follows the stored order re-stores nothing", "[coo][block]") {
    // matmul bi,ij->bj with A stored (b,i): the loop order b,i,(j) is the stored order -> zero reorders, also on repeated calls
    const Dims da{40, 30}, db{30, 8};
    const auto TA = make_triplets(da, 0.1, 0.0, 0.0, 1);
    Coo A = Coo::from_triplets(da, TA.coords.data(), TA.vals.data(), TA.vals.size());
    std::vector<float> B(240, 0.5f);
    coo::Arg a, b;
    a.sparse = &A;
    b.dense = B.data();
    b.dense_dims = db;
    coo::EinsumStats st;
    for (int rep = 0; rep < 3; ++rep) {
        coo::einsum("bi,ij->bj", {a, b}, &st);
        REQUIRE(st.reorders == 0);
    }
    // transposed storage: ONE reorder on the first call, none afterwards (the tensor now stores the plan's order)
    Coo At = A;
    At.reorder({1, 0});
    a.sparse = &At;
    coo::einsum("bi,ij->bj", {a, b}, &st);
    const std::size_t first = st.reorders;
    coo::einsum("bi,ij->bj", {a, b}, &st);
    REQUIRE(first <= 1);
    REQUIRE(st.reorders == 0);
}

#include "logds/AGREE/hw/memory_budget.hpp"
TEST_CASE("memory budget: probes, saturation and the dense-output guard", "[coo][memory]") {
    namespace mem = logds::AGREE::memory;
    using namespace logds::AGREE::coo;
    mem::set_budget_for_test(0);
    CHECK(mem::available_bytes() > 0);
    CHECK(mem::budget_bytes() > 0);
    CHECK(mem::budget_bytes() <= mem::available_bytes());
    // saturating arithmetic: 8 dims x 100 = 1e16 elements fit in 64 bits; 2^63 elements x 4 bytes would wrap
    CHECK(mem::dense_bytes(10000000000000000ull) == 40000000000000000ull);
    CHECK(mem::dense_bytes(1ull << 63) == std::numeric_limits<unsigned long long>::max());
    CHECK_FALSE(mem::fits(mem::dense_bytes(10000000000000000ull)));  // the 8-dimensional x 100 tensor never fits
    mem::set_budget_for_test(1000);
    CHECK(mem::fits(1000, 0));
    CHECK_FALSE(mem::fits(1001, 0));
    CHECK_FALSE(mem::fits(500, 600));  // resident bytes count against the budget
    CHECK_THROWS_AS(mem::require(2000, 0, "x"), mem::OutOfBudget);
    // einsum_dense_out refuses a result that would not fit, and the sparse result is still available
    const Dims d{64, 64};
    std::vector<std::int64_t> coords{1, 2, 3, 4};
    std::vector<float> vals{1.f, 2.f};
    Coo a = Coo::from_triplets(d, coords.data(), vals.data(), 2);
    std::vector<float> dense(64 * 64, 0.f);
    dense[5] = 3.f;
    Arg A;
    A.sparse = &a;
    Arg B;
    B.dense = dense.data();
    B.dense_dims = d;
    mem::set_budget_for_test(1024);  // the 64x64 float result needs 16 KiB
    CHECK_THROWS_AS(einsum_dense_out("ij,jk->ik", {A, B}), mem::OutOfBudget);
    CHECK_NOTHROW(einsum("ij,jk->ik", {A, B}));  // sparse output path unaffected
    mem::set_budget_for_test(0);
    CHECK_NOTHROW(einsum_dense_out("ij,jk->ik", {A, B}));
}

TEST_CASE("coo: adaptive intersection (SIMD block merge, contiguous-run offset jump, skewed galloping) equals the dense reference", "[coo][einsum][intersect]") {
    // Fibres are long enough to hit every strategy of the pair intersection: balanced >= 32 entries (SIMD), a full/banded fibre (offset jump), 1 vs many (gallop).
    struct Case { const char* name; std::int64_t I, J, K; double dA, dB; int band_a, band_b; };
    const Case cases[] = {
        {"balanced long fibres", 24, 400, 24, 0.5, 0.5, 0, 0},
        {"tiny balanced", 30, 40, 30, 0.2, 0.2, 0, 0},
        {"skewed", 16, 2000, 16, 0.01, 0.9, 0, 0},
        {"A banded (contiguous run), B random", 20, 300, 20, 0.0, 0.3, 1, 0},
        {"both banded", 12, 256, 12, 0.0, 0.0, 1, 1},
        {"full fibres", 8, 128, 8, 1.0, 1.0, 0, 0},
    };
    std::mt19937 g(5);
    for (const auto& c : cases) {
        auto build = [&](std::int64_t r, std::int64_t cdim, double dens, int band, std::vector<float>& dense) {
            std::vector<std::int64_t> coords;
            std::vector<float> vals;
            std::uniform_real_distribution<float> U(0.f, 1.f), V(-1.f, 1.f);
            for (std::int64_t i = 0; i < r; ++i)
                for (std::int64_t j = 0; j < cdim; ++j) {
                    const bool keep = band ? (j >= cdim / 8 && j < cdim - cdim / 8 && (j % 997) != 996) : U(g) < dens;
                    if (!keep) continue;
                    coords.push_back(i);
                    coords.push_back(j);
                    vals.push_back(V(g));
                }
            Coo t = Coo::from_triplets({r, cdim}, coords.data(), vals.data(), vals.size());
            dense.assign(static_cast<std::size_t>(r * cdim), 0.f);
            t.to_dense(dense.data());
            return t;
        };
        std::vector<float> da, db;
        Coo A = build(c.I, c.J, c.dA, c.band_a, da);
        Coo B = build(c.K, c.J, c.dB, c.band_b, db);  // B[k][j]: joined on j (second axis of both): "ij,kj->ik"
        std::vector<NdVec> nds{to_nd({c.I, c.J}, da), to_nd({c.K, c.J}, db)};
        const NdVec ref = NdVec::einsum_reference("ij,kj->ik", nds);
        coo::Arg a1, a2;
        a1.sparse = &A;
        a2.sparse = &B;
        INFO(c.name);
        const NdVec dn = coo::einsum_dense_out("ij,kj->ik", {a1, a2});
        REQUIRE(dn.size() == ref.size());
        { const Exact ex = brute_forward("ij,kj->ik", {{c.I, c.J}, {c.K, c.J}}, {da, db}); for (std::size_t i = 0; i < ref.size(); ++i) REQUIRE(within(dn.values().data()[i], ex.y[i], ex.asum[i], 2)); }
        // every strategy keeps the summation order: galloping only / adaptive without bitmaps / adaptive with bitmaps give BIT-IDENTICAL results
        const csf::Tuning saved = csf::tuning();
        for (int variant = 0; variant < 3; ++variant) {
            csf::Tuning t = saved;
            t.adaptive = variant != 0;
            t.bitmaps = variant == 2;
            csf::set_tuning(t);
            const NdVec v = coo::einsum_dense_out("ij,kj->ik", {a1, a2});
            REQUIRE(std::memcmp(v.values().data(), dn.values().data(), ref.size() * sizeof(float)) == 0);
        }
        csf::set_tuning(saved);
        if (c.dA >= 0.3 || c.band_a) CHECK((A.bitmap_fibres() + B.bitmap_fibres()) > 0);  // the long fibres of this case do carry bitmaps
    }
}

TEST_CASE("precision: observed errors are a few u * sum|terms|, independent of the number of terms", "[coo][precision]") {
    // Re-run representative equations with a LONG contraction (4096 terms per output): a float accumulation would show ~sqrt(n)..n * u, the double
    // accumulation of the sparse path must stay at a few u whatever n is.
    const Dims da{6, 4096}, db{4096, 5};
    std::mt19937 g(11);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<float> a(6 * 4096), b(4096 * 5);
    for (auto& v : a) v = U(g);
    for (auto& v : b) v = U(g);
    Coo A = Coo::from_triplets(da, [&] { static std::vector<std::int64_t> cc; cc.clear(); for (int i = 0; i < 6; ++i) for (int j = 0; j < 4096; ++j) { cc.push_back(i); cc.push_back(j); } return cc.data(); }(), a.data(), a.size());
    std::vector<std::int64_t> cb;
    for (int j = 0; j < 4096; ++j) for (int k = 0; k < 5; ++k) { cb.push_back(j); cb.push_back(k); }
    Coo B = Coo::from_triplets(db, cb.data(), b.data(), b.size());
    std::vector<float> da_dense(a.size()), db_dense(b.size());
    A.to_dense(da_dense.data());
    B.to_dense(db_dense.data());
    const Exact ex = brute_forward("ij,jk->ik", {da, db}, {da_dense, db_dense});
    coo::Arg x, y;
    x.sparse = &A;
    y.sparse = &B;
    g_worst_ratio = 0;
    const NdVec out = coo::einsum_dense_out("ij,jk->ik", {x, y});
    for (std::size_t i = 0; i < ex.y.size(); ++i) REQUIRE(within(out.values().data()[i], ex.y[i], ex.asum[i], 2));
    std::fprintf(stderr, "[precision] 4096-term contraction: worst |error| = %.2f u*sum|terms| (bound %d u*sum|terms|)\n", g_worst_ratio, 2 * 2 + 2);
    // the same contraction accumulated in FLOAT (what a float accumulator would give): shows what this check is able to detect
    double naive_worst = 0;
    for (int i = 0; i < 6; ++i)
        for (int k = 0; k < 5; ++k) {
            float acc = 0.f;
            for (int j = 0; j < 4096; ++j) acc += da_dense[static_cast<std::size_t>(i * 4096 + j)] * db_dense[static_cast<std::size_t>(j * 5 + k)];
            const std::size_t o = static_cast<std::size_t>(i * 5 + k);
            naive_worst = std::max(naive_worst, std::abs(static_cast<double>(acc) - ex.y[o]) / (kU * ex.asum[o]));
        }
    std::fprintf(stderr, "[precision] float accumulation of the same sums: worst |error| = %.2f u*sum|terms| (%.0fx the double-accumulated path)\n", naive_worst, naive_worst / std::max(g_worst_ratio, 1e-9));
    CHECK(g_worst_ratio < 0.5);  // far below the rigorous bound; a float accumulator or a lost term would exceed it
}


// ---- the dispatcher -------------------------------------------------------------------------------------------------------------------------
namespace {
struct DOp { Dims dims; bool sparse; double density; };
// builds the operands, runs einsum_auto under `opt`, and checks EVERY output cell against the exact (double) reference with the rounding bound of
// nops + 1 roundings (the pre-reduction rounds each reduced operand once)
void check_auto(const std::string& eq, const std::vector<DOp>& ops, const coo::AutoOptions& opt, coo::PlanInfo* info, std::uint32_t seed) {
    using namespace logds::AGREE::coo;
    std::vector<Coo> cs(ops.size());
    std::vector<std::vector<float>> dense(ops.size());
    std::vector<Dims> dims;
    std::vector<Arg> args(ops.size());
    for (std::size_t k = 0; k < ops.size(); ++k) {
        const Triplets T = make_triplets(ops[k].dims, ops[k].density, 0.0, 0.0, seed + static_cast<std::uint32_t>(k));
        dense[k] = T.dense;
        dims.push_back(ops[k].dims);
        if (ops[k].sparse) { cs[k] = Coo::from_triplets(ops[k].dims, T.coords.data(), T.vals.data(), T.vals.size()); args[k].sparse = &cs[k]; }
        else { args[k].dense = dense[k].data(); args[k].dense_dims = ops[k].dims; }
    }
    const Exact E = brute_forward(eq, dims, dense);
    Coo r = einsum_auto(eq, args, info, opt);
    std::vector<float> got(E.y.size(), 0.f);
    REQUIRE(r.numel() == E.y.size());
    r.to_dense(got.data());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) bad += !within(got[i], E.y[i], E.asum[i], ops.size() + 1);
    INFO(eq << " strategy=" << (info ? strategy_name(info->strategy) : "?"));
    CHECK(bad == 0);
}
}  // namespace

TEST_CASE("dispatcher: auto, join, dense and tiled dense all equal the exact reference", "[coo][dispatch]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"ij,jk->ik", {{{24, 30}, true, 0.15}, {{30, 20}, true, 0.15}}},
        {"ij,jk->ik", {{{24, 30}, true, 0.30}, {{30, 20}, false, 1.0}}},
        {"ij,jk,kl->il", {{{12, 14}, true, 0.3}, {{14, 10}, true, 0.3}, {{10, 9}, true, 0.3}}},
        {"sa,sb,sc->s", {{{20, 6}, false, 1.0}, {{20, 7}, true, 0.3}, {{20, 5}, true, 0.3}}},
        {"abc,cd->abd", {{{8, 9, 10}, true, 0.2}, {{10, 6}, false, 1.0}}},
        {"ijk,jr,kr->ir", {{{9, 8, 7}, true, 0.15}, {{8, 5}, false, 1.0}, {{7, 5}, false, 1.0}}},
        {"ij,jk,ki->ij", {{{12, 12}, true, 0.3}, {{12, 12}, true, 0.3}, {{12, 12}, true, 0.3}}},
    };
    std::uint32_t seed = 100;
    for (auto& c : cases) {
        seed += 17;
        for (int force : {-1, 0, 1, 2}) {
            AutoOptions o;
            o.force = force;
            o.tile_extent = 3;
            PlanInfo info;
            check_auto(c.eq, c.ops, o, &info, seed);
            if (force >= 0) CHECK(static_cast<int>(info.strategy) == force);
            if (force == 2) CHECK(info.tiles > 1);
        }
        AutoOptions off;   // no pre-reduction, no prefilter: same answer
        off.prereduce = false; off.prefilter = false;
        PlanInfo info;
        check_auto(c.eq, c.ops, off, &info, seed);
    }
}

TEST_CASE("dispatcher: batched matrix products (sparse x dense, shared kept label) equal the exact reference on every route", "[coo][dispatch][batched]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"bij,bjk->bik", {{{4, 12, 10}, true, 0.2}, {{4, 10, 7}, false, 1.0}}},
        {"abpq,abqz->abpz", {{{2, 3, 8, 6}, true, 0.3}, {{2, 3, 6, 5}, false, 1.0}}},
        {"bij,bjk->bik", {{{1, 9, 9}, true, 0.5}, {{1, 9, 4}, false, 1.0}}},
        {"ij,jk->ik", {{{6, 6}, true, 0.0}, {{6, 3}, false, 1.0}}},   // empty sparse operand: everything pruned
        {"bij,bjk->bik", {{{5, 6, 6}, true, 0.0}, {{5, 6, 3}, false, 1.0}}},
        {"bij,bjk->bik", {{{3, 20, 20}, true, 0.05}, {{3, 20, 8}, false, 1.0}}},
    };
    std::uint32_t seed = 900;
    for (auto& c : cases) {
        seed += 13;
        for (int force : {-1, 0, 1}) {
            AutoOptions o;
            o.force = force;
            PlanInfo info;
            check_auto(c.eq, c.ops, o, &info, seed);
        }
    }
}

TEST_CASE("mkl spmm writes every output cell, also the rows without a non-zero (beta = 0 on a dirty buffer)", "[coo][mkl][batched]") {
    using namespace logds::AGREE::coo;
    if (!mkl::available()) SUCCEED("no MKL");
    else for (const std::int64_t n : {6, 30, 120}) {
        const Dims da{n, n, n};   // batch | M | K  with density low enough for many empty rows
        const Triplets T = make_triplets(da, 0.0005, 0.0, 0.0, 5);
        Coo S = Coo::from_triplets(da, T.coords.data(), T.vals.data(), T.vals.size());
        std::vector<float> B(static_cast<std::size_t>(n * n * n), 1.f), C(static_cast<std::size_t>(n * n * n), 7.f);
        REQUIRE(mkl::spmm(S, B.data(), n, n, n, C.data(), n));
        std::vector<float> D(C.size(), 0.f);
        const std::size_t rows = static_cast<std::size_t>(n * n);
        std::vector<float> Sd(rows * static_cast<std::size_t>(n)); S.to_dense(Sd.data());
        for (std::size_t r = 0; r < rows; ++r) { float sum = 0; for (std::int64_t k = 0; k < n; ++k) sum += Sd[r * n + k]; for (std::int64_t j = 0; j < n; ++j) D[r * n + j] = sum; }
        std::size_t bad = 0;
        for (std::size_t i = 0; i < C.size(); ++i) bad += std::fabs(C[i] - D[i]) > 1e-3f;
        INFO("n=" << n);
        CHECK(bad == 0);
    }
}

TEST_CASE("einsum_auto_dense_into: overwrites or accumulates into a caller buffer, equals einsum_auto_dense on every route", "[coo][dispatch][into]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"ij,jk->ik", {{{24, 30}, true, 0.15}, {{30, 20}, false, 1.0}}},
        {"bij,bjk->bik", {{{4, 12, 10}, true, 0.2}, {{4, 10, 7}, false, 1.0}}},
        {"abpq,abqz->abpz", {{{2, 3, 8, 6}, true, 0.3}, {{2, 3, 6, 5}, false, 1.0}}},
        {"ij,jk->ik", {{{6, 6}, true, 0.0}, {{6, 3}, false, 1.0}}},
        {"ij,jk,kl->il", {{{12, 14}, true, 0.3}, {{14, 10}, false, 1.0}, {{10, 9}, false, 1.0}}},   // not a matrix product: general planner
    };
    std::uint32_t seed = 500;
    for (auto& c : cases) {
        seed += 11;
        std::vector<Coo> cs(c.ops.size()); std::vector<std::vector<float>> dn(c.ops.size()); std::vector<Arg> args(c.ops.size());
        for (std::size_t k = 0; k < c.ops.size(); ++k) {
            const Triplets T = make_triplets(c.ops[k].dims, c.ops[k].density, 0.0, 0.0, seed + static_cast<std::uint32_t>(k));
            dn[k] = T.dense;
            if (c.ops[k].sparse) { cs[k] = Coo::from_triplets(c.ops[k].dims, T.coords.data(), T.vals.data(), T.vals.size()); args[k].sparse = &cs[k]; }
            else { args[k].dense = dn[k].data(); args[k].dense_dims = c.ops[k].dims; }
        }
        for (int force : {-1, 0, 1}) {   // auto, MKL (when built), GEMM
            AutoOptions o; o.force = force == 0 ? static_cast<int>(Strategy::MklSpmm) : force == 1 ? static_cast<int>(Strategy::Gemm) : -1;
            NdVec ref;
            try { ref = einsum_auto_dense(c.eq, args, nullptr, o); } catch (const std::exception&) { continue; }
            const std::size_t n = ref.size();
            std::vector<float> out(n, 7.f);   // dirty
            einsum_auto_dense_into(c.eq, args, out.data(), n, false, nullptr, o);
            std::size_t bad = 0;
            for (std::size_t i = 0; i < n; ++i) bad += std::fabs(out[i] - ref.values().data()[i]) > 1e-4f * (1.f + std::fabs(ref.values().data()[i]));
            INFO(c.eq << " force=" << force);
            CHECK(bad == 0);
            std::vector<float> acc(n, 2.f);   // accumulate: 2 + result
            einsum_auto_dense_into(c.eq, args, acc.data(), n, true, nullptr, o);
            bad = 0;
            for (std::size_t i = 0; i < n; ++i) bad += std::fabs(acc[i] - (2.f + ref.values().data()[i])) > 1e-4f * (1.f + std::fabs(ref.values().data()[i]));
            CHECK(bad == 0);
            CHECK_THROWS_AS(einsum_auto_dense_into(c.eq, args, out.data(), n + 1, false, nullptr, o), std::invalid_argument);
        }
    }
    // an output inside an input is refused
    std::vector<float> d(40, 1.f);
    const Triplets T = make_triplets({5, 8}, 0.3, 0, 0, 3);
    Coo S = Coo::from_triplets({5, 8}, T.coords.data(), T.vals.data(), T.vals.size());
    std::vector<Arg> a(2); a[0].sparse = &S; a[1].dense = d.data(); a[1].dense_dims = {8, 5};
    CHECK_THROWS_AS(einsum_auto_dense_into("ij,jk->ik", a, d.data(), 25, false), std::invalid_argument);
}

TEST_CASE("compiled-equation overloads give the string API's result; the decision cache survives clear_plan_cache", "[coo][dispatch][equation]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    constexpr Equation kMat = "ij,jk->ik"_eq, kChain = "ab,by,yz->az"_eq;
    static_assert(kMat.valid && kChain.valid);
    const Triplets T = make_triplets({20, 24}, 0.1, 0.0, 0.0, 91);
    Coo S = Coo::from_triplets({20, 24}, T.coords.data(), T.vals.data(), T.vals.size());
    std::vector<float> D1(24 * 6), D2(6 * 5);
    for (std::size_t i = 0; i < D1.size(); ++i) D1[i] = 0.01f * static_cast<float>(i % 17) - 0.05f;
    for (std::size_t i = 0; i < D2.size(); ++i) D2[i] = 0.02f * static_cast<float>(i % 7) - 0.04f;
    std::vector<Arg> a2(2), a3(3);
    a2[0].sparse = &S; a2[1].dense = D1.data(); a2[1].dense_dims = {24, 6};
    a3[0].sparse = &S; a3[1].dense = D1.data(); a3[1].dense_dims = {24, 6}; a3[2].dense = D2.data(); a3[2].dense_dims = {6, 5};
    for (int round = 0; round < 3; ++round) {   // cold, warm, after a cache clear
        if (round == 2) clear_plan_cache();
        const NdVec r1 = einsum_auto_dense(kMat, a2), r2 = einsum_auto_dense("ij,jk->ik", a2);
        const NdVec c1 = einsum_auto_dense(kChain, a3), c2 = einsum_auto_dense("ab,by,yz->az", a3);
        REQUIRE(r1.size() == r2.size()); REQUIRE(c1.size() == c2.size());
        // two calls of the same query may be served by different routes (the registry explores the runner-up): equal up to float summation order
        auto close = [](float a, float b) { return std::fabs(a - b) <= 1e-5f * (1.f + std::fabs(a) + std::fabs(b)); };
        for (std::size_t i = 0; i < r1.size(); ++i) CHECK(close(r1.values().data()[i], r2.values().data()[i]));
        for (std::size_t i = 0; i < c1.size(); ++i) CHECK(close(c1.values().data()[i], c2.values().data()[i]));
        std::vector<float> o(c1.size(), 3.f);
        einsum_auto_dense_into(kChain, a3, o.data(), o.size(), true);
        for (std::size_t i = 0; i < o.size(); ++i) CHECK(std::fabs(o[i] - (3.f + c1.values().data()[i])) < 1e-4f);
    }
}

TEST_CASE("RowSparse chain (touched rows only) equals the dense reference; to_coo / to_dense agree", "[coo][dispatch][rows]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::int64_t> sd, d1, d2; double dens; };
    const std::vector<C> cases = {
        {"ab,by,yz->az", {20, 24}, {24, 6}, {6, 5}, 0.1},
        {"abc,cy,yz->abz", {5, 6, 8}, {8, 4}, {4, 3}, 0.2},
        {"abc,cy,yzw->abzw", {5, 6, 8}, {8, 4}, {4, 3, 2}, 0.05},
        {"ab,by,yz->az", {7, 9}, {9, 3}, {3, 4}, 0.0},   // empty sparse operand
    };
    for (const auto& c : cases) {
        const Triplets T = make_triplets(c.sd, c.dens, 0.0, 0.0, 77);
        Coo S = Coo::from_triplets(c.sd, T.coords.data(), T.vals.data(), T.vals.size());
        auto fill = [](std::vector<float>& v, int m) { for (std::size_t i = 0; i < v.size(); ++i) v[i] = 0.03f * static_cast<float>((i * 7 + m) % 13) - 0.1f; };
        std::size_t n1 = 1, n2 = 1; for (auto x : c.d1) n1 *= x; for (auto x : c.d2) n2 *= x;
        std::vector<float> D1(n1), D2(n2); fill(D1, 1); fill(D2, 2);
        std::vector<Arg> a(3);
        a[0].sparse = &S; a[1].dense = D1.data(); a[1].dense_dims = c.d1; a[2].dense = D2.data(); a[2].dense_dims = c.d2;
        const Equation* E = compile_equation(c.eq);
        REQUIRE(E != nullptr);
        RowSparse rs; double est = -1;
        REQUIRE(einsum_rows(*E, a, rs, &est));
        CHECK(est >= 0);
        const NdVec ref = einsum_auto_dense(*E, a);
        std::vector<float> dn(ref.size(), 9.f);
        std::size_t total = 1; for (auto x : rs.dims) total *= static_cast<std::size_t>(x);
        REQUIRE(total == ref.size());
        rs.to_dense(dn.data());
        for (std::size_t i = 0; i < dn.size(); ++i) CHECK(std::fabs(dn[i] - ref.values().data()[i]) <= 1e-4f * (1.f + std::fabs(ref.values().data()[i])));
        const Coo cc = rs.to_coo();
        std::vector<float> dc(ref.size(), 0.f); cc.to_dense(dc.data());
        for (std::size_t i = 0; i < dc.size(); ++i) CHECK(std::fabs(dc[i] - dn[i]) == 0.f);
    }
    // not this shape: two operands, or two sparse ones
    std::vector<Arg> two(2); RowSparse rs;
    CHECK_FALSE(einsum_rows(*compile_equation("ab,bc->ac"), two, rs));
}

TEST_CASE("Gustavson SpGEMM (both phases, list and bitmap rows) equals the dense reference", "[coo][dispatch][spgemm]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::int64_t> da, db; double dena, denb; };
    const std::vector<C> cases = {
        {"ik,kj->ij", {20, 30}, {30, 25}, 0.2, 0.2},          // dense-ish rows: bitmap path
        {"ik,kj->ij", {40, 50}, {50, 4000}, 0.02, 0.01},      // wide N, few products per row: list path
        {"ik,kj->ij", {30, 30}, {30, 30}, 0.0, 0.3},          // empty A
        {"ik,kj->ij", {30, 30}, {30, 30}, 0.3, 0.0},          // empty B
        {"abk,kj->abj", {3, 4, 6}, {6, 7}, 0.4, 0.4},         // two M labels
        {"ik,kj->ij", {1, 1}, {1, 1}, 1.0, 1.0},              // 1x1
    };
    std::uint32_t seed = 900;
    for (const auto& c : cases) {
        seed += 13;
        const Triplets Ta = make_triplets(c.da, c.dena, 0.0, 0.0, seed), Tb = make_triplets(c.db, c.denb, 0.0, 0.0, seed + 1);
        Coo A = Coo::from_triplets(c.da, Ta.coords.data(), Ta.vals.data(), Ta.vals.size()), B = Coo::from_triplets(c.db, Tb.coords.data(), Tb.vals.data(), Tb.vals.size());
        const std::int64_t K = c.db[0], N = c.db[1];
        std::int64_t M = 1; for (std::size_t q = 0; q + 1 < c.da.size(); ++q) M *= c.da[q];
        std::vector<double> ref(static_cast<std::size_t>(M * N), 0.0);
        for (std::int64_t i = 0; i < M; ++i) for (std::int64_t k = 0; k < K; ++k) for (std::int64_t j = 0; j < N; ++j) ref[static_cast<std::size_t>(i * N + j)] += static_cast<double>(Ta.dense[static_cast<std::size_t>(i * K + k)]) * static_cast<double>(Tb.dense[static_cast<std::size_t>(k * N + j)]);
        std::vector<Arg> a(2); a[0].sparse = &A; a[1].sparse = &B;
        const Equation* E = compile_equation(c.eq);
        REQUIRE(E != nullptr);
        for (int tp = 0; tp < 2; ++tp) {
            if (tp == 1 && c.da.size() == 2 && c.da[0] == 20) A.reorder({1, 0});   // an operand left in another loop order by an earlier query is restored (one in-place sort)
            Coo out; spgemm::Stats ana, mult;
            REQUIRE(einsum_spgemm(*E, a, out, tp == 0, &mult, &ana));
            CHECK(out.numel() == static_cast<std::uint64_t>(M * N));
            for (std::size_t i = 1; i < out.nnz(); ++i) REQUIRE(out.key[i - 1] < out.key[i]);   // canonical: sorted, unique
            std::vector<float> d(static_cast<std::size_t>(M * N), 0.f); out.to_dense(d.data());
            for (std::size_t i = 0; i < d.size(); ++i) CHECK(std::fabs(static_cast<double>(d[i]) - ref[i]) <= 1e-4 * (1.0 + std::fabs(ref[i])));
            CHECK(mult.out_nnz == static_cast<double>(out.nnz()));
            double fl = 0; for (std::int64_t i = 0; i < M; ++i) for (std::int64_t k = 0; k < K; ++k) if (Ta.dense[static_cast<std::size_t>(i * K + k)] != 0.f) for (std::int64_t j = 0; j < N; ++j) fl += Tb.dense[static_cast<std::size_t>(k * N + j)] != 0.f;
            CHECK(ana.flops == fl);   // the row-length walk counts the multiplications exactly
        }
    }
    std::vector<Arg> one(1); Coo o;
    CHECK_FALSE(einsum_spgemm(*compile_equation("ij->i"), one, o));
}

TEST_CASE("sparse outer product (direct Kronecker emit) equals the dense reference; other shapes are refused", "[coo][dispatch][outer]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::int64_t> da, db; double dena, denb; bool ok; };
    const std::vector<C> cases = {
        {"a,b->ab", {50}, {40}, 0.3, 0.3, true},
        {"ab,cd->abcd", {6, 7}, {5, 4}, 0.3, 0.4, true},
        {"ab,cd->cdab", {6, 7}, {5, 4}, 0.3, 0.4, true},       // B's labels first
        {"a,b->ab", {20}, {30}, 0.0, 0.5, true},               // empty A
        {"ab,cd->abcd", {5, 6}, {4, 8}, 0.3, 0.4, true},       // numel(B) = 32: whole vectors, no tail
        {"ab,cd->acbd", {6, 7}, {5, 4}, 0.3, 0.4, false},      // interleaved: the general planner's
        {"ab,bd->abd", {6, 7}, {7, 4}, 0.3, 0.4, false},       // shared label (kept): not an outer product
        {"ab,cd->ab", {6, 7}, {5, 4}, 0.3, 0.4, false},        // private sum
    };
    std::uint32_t seed = 1300;
    for (const auto& c : cases) {
        seed += 7;
        const Triplets Ta = make_triplets(c.da, c.dena, 0.0, 0.0, seed), Tb = make_triplets(c.db, c.denb, 0.0, 0.0, seed + 1);
        Coo A = Coo::from_triplets(c.da, Ta.coords.data(), Ta.vals.data(), Ta.vals.size()), B = Coo::from_triplets(c.db, Tb.coords.data(), Tb.vals.data(), Tb.vals.size());
        std::vector<Arg> a(2); a[0].sparse = &A; a[1].sparse = &B;
        const Equation* E = compile_equation(c.eq);
        REQUIRE(E != nullptr);
        Coo out;
        INFO(c.eq);
        REQUIRE(einsum_outer(*E, a, out) == c.ok);
        if (!c.ok) continue;
        for (std::size_t i = 1; i < out.nnz(); ++i) REQUIRE(out.key[i - 1] < out.key[i]);
        const bool swap = std::string(c.eq).find("->cd") != std::string::npos;
        const std::size_t na = Ta.dense.size(), nb = Tb.dense.size();
        std::vector<float> d(na * nb, 0.f); out.to_dense(d.data());
        for (std::size_t i = 0; i < na; ++i) for (std::size_t j = 0; j < nb; ++j) {
            const float ref = Ta.dense[i] * Tb.dense[j];
            CHECK(d[swap ? j * na + i : i * nb + j] == ref);
        }
        CHECK(out.nnz() == A.nnz() * B.nnz());
        {   // the dense delivery (write-once Highway kernel) gives the same cells
            FloatBuf fb; Dims od2;
            REQUIRE(einsum_outer_dense(*E, a, fb, od2));
            REQUIRE(fb.size() == d.size());
            for (std::size_t i = 0; i < d.size(); ++i) CHECK(fb.data()[i] == d[i]);
        }
        // reuse: the same block is rewritten in place (same storage), and the pull-style stream delivers the same entries in sorted order, in bounded blocks
        const std::uint64_t* kp = out.key.data();
        REQUIRE(einsum_outer(*E, a, out));
        CHECK(out.key.data() == kp);
        std::size_t seen = 0; std::uint64_t last = 0; bool sorted = true; double sum = 0, ref_sum = 0;
        const std::size_t total = outer::stream(swap ? B : A, swap ? A : B, 7, [&](const std::uint64_t* k, const float* v, std::size_t n) { CHECK(n <= 7); for (std::size_t q = 0; q < n; ++q) { sorted = sorted && (seen == 0 || k[q] > last); last = k[q]; sum += v[q]; ++seen; } });
        for (std::size_t i = 0; i < out.nnz(); ++i) ref_sum += out.val[i];
        CHECK(total == out.nnz()); CHECK(seen == out.nnz()); CHECK(sorted); CHECK(std::fabs(sum - ref_sum) < 1e-3 * (1.0 + std::fabs(ref_sum)));
    }
}

TEST_CASE("dispatcher: the pairwise chain route (S*D by MKL SpMM, then the dense engine) equals the dense reference", "[coo][dispatch][chain]") {
    using namespace logds::AGREE::coo;
    using logds::AGREE::NdVec;
    memory::set_budget_for_test(0);
    if (!mkl::available()) { SUCCEED("no MKL"); return; }
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"ab,by,yz->az", {{{40, 30}, true, 0.1}, {{30, 8}, false, 1.0}, {{8, 8}, false, 1.0}}},
        {"abc,cy,yz->abz", {{{6, 7, 9}, true, 0.2}, {{9, 5}, false, 1.0}, {{5, 4}, false, 1.0}}},
        {"bij,bjk,bkl->bil", {{{3, 8, 9}, true, 0.3}, {{3, 9, 5}, false, 1.0}, {{3, 5, 4}, false, 1.0}}},   // batch label shared with the third operand
        {"yz,ab,by->az", {{{8, 6}, false, 1.0}, {{12, 10}, true, 0.15}, {{10, 8}, false, 1.0}}},          // the sparse factor is not first
        {"ab,by,yz->az", {{{20, 15}, true, 0.0}, {{15, 4}, false, 1.0}, {{4, 3}, false, 1.0}}},           // empty sparse operand
        {"ab,by,yz->za", {{{14, 11}, true, 0.2}, {{11, 6}, false, 1.0}, {{6, 5}, false, 1.0}}},           // transposed output
    };
    std::uint32_t seed = 700;
    for (auto& c : cases) {
        seed += 17;
        std::vector<Coo> cs(c.ops.size()); std::vector<std::vector<float>> dn(c.ops.size()); std::vector<Arg> args(c.ops.size()); std::vector<NdVec> ref_in;
        for (std::size_t k = 0; k < c.ops.size(); ++k) {
            const Triplets T = make_triplets(c.ops[k].dims, c.ops[k].density, 0.0, 0.0, seed + static_cast<std::uint32_t>(k));
            dn[k] = T.dense;
            IntShape sh(c.ops[k].dims.begin(), c.ops[k].dims.end());
            ref_in.emplace_back(sh, logds::AGREE::FloatBuf::copy_of(T.dense.data(), T.dense.size()));
            if (c.ops[k].sparse) { cs[k] = Coo::from_triplets(c.ops[k].dims, T.coords.data(), T.vals.data(), T.vals.size()); args[k].sparse = &cs[k]; }
            else { args[k].dense = dn[k].data(); args[k].dense_dims = c.ops[k].dims; }
        }
        const NdVec ref = NdVec::einsum_reference(c.eq, ref_in);
      for (const Strategy forced : {Strategy::PairwiseChain, Strategy::ChainFused}) {
        AutoOptions o; o.force = static_cast<int>(forced);
        PlanInfo info;
        const NdVec got = einsum_auto_dense(c.eq, args, &info, o);
        INFO(c.eq << " force=" << strategy_name(forced) << " : " << info.why);
        REQUIRE(got.size() == ref.size());
        const std::string e = c.eq;
        const bool fused_shape = e == "ab,by,yz->az" || e == "abc,cy,yz->abz" || e == "yz,ab,by->az";   // plain S[M,K] * D1[K,N] * D2[N,Z]
        if (forced == Strategy::PairwiseChain) CHECK(info.strategy == Strategy::PairwiseChain);
        else if (fused_shape) CHECK(info.strategy == Strategy::ChainFused);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) bad += std::fabs(got.values().data()[i] - ref.values().data()[i]) > 1e-3f * (1.f + std::fabs(ref.values().data()[i]));
        CHECK(bad == 0);
        std::vector<float> acc(ref.size(), 3.f);   // _into: accumulate
        einsum_auto_dense_into(c.eq, args, acc.data(), acc.size(), true, nullptr, o);
        bad = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) bad += std::fabs(acc[i] - (3.f + ref.values().data()[i])) > 1e-3f * (1.f + std::fabs(ref.values().data()[i]));
        CHECK(bad == 0);
      }
        AutoOptions oa;   // the automatic choice must agree with the reference, whichever route it takes
        const NdVec got2 = einsum_auto_dense(c.eq, args, nullptr, oa);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) bad += std::fabs(got2.values().data()[i] - ref.values().data()[i]) > 1e-3f * (1.f + std::fabs(ref.values().data()[i]));
        CHECK(bad == 0);
    }
}

TEST_CASE("scratch: grows once, is reused, and obeys the memory budget", "[coo][scratch]") {
    using namespace logds::AGREE::coo;
    scratch::release();
    float* p = scratch::acquire(1000);
    REQUIRE(p != nullptr);
    CHECK(scratch::capacity() >= 1000);
    CHECK(scratch::acquire(500) == p);    // no regrowth
    CHECK(scratch::acquire(1000) == p);
    float* q = scratch::acquire(5000);
    CHECK(scratch::capacity() >= 5000);
    q[4999] = 1.f;
    memory::set_budget_for_test(1000);
    CHECK_THROWS_AS(scratch::acquire(1u << 24), memory::OutOfBudget);
    memory::set_budget_for_test(0);
    scratch::release();
    CHECK(scratch::capacity() == 0);
}

TEST_CASE("dispatcher: private labels are summed out first (star), within the bound", "[coo][dispatch]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    PlanInfo info;
    AutoOptions o;
    o.force = 0;   // even the join must not enumerate the product over a, b, c
    check_auto("sa,sb,sc->s", {{{300, 12}, false, 1.0}, {{300, 12}, true, 0.2}, {{300, 12}, true, 0.2}}, o, &info, 7);
    CHECK(info.prereduced_operands == 3);
    CHECK(info.equation == "s,s,s->s");
}

TEST_CASE("dispatcher: a dense plan that does not fit is tiled, never allocated; a forced dense plan throws", "[coo][dispatch][memory]") {
    using namespace logds::AGREE::coo;
    const std::vector<DOp> ops{{{96, 96}, true, 0.5}, {{96, 96}, true, 0.5}};
    // resident = the two COO blocks; leave room for roughly a third of the dense plan
    const Triplets T0 = make_triplets(ops[0].dims, ops[0].density, 0, 0, 1);
    Coo a = Coo::from_triplets(ops[0].dims, T0.coords.data(), T0.vals.data(), T0.vals.size());
    const unsigned long long resident = 2 * a.bytes() + 2 * a.bytes() / 8;   // operands + a little
    memory::set_budget_for_test(resident + 3 * 96 * 96 * 4);   // not even all densified operands fit, one slab does
    AutoOptions f;
    f.force = 1;
    PlanInfo info;
    CHECK_THROWS_AS(check_auto("ij,jk->ik", ops, f, &info, 5), memory::OutOfBudget);
    AutoOptions t;
    t.force = 2;
    check_auto("ij,jk->ik", ops, t, &info, 5);
    CHECK(info.tiles > 1);
    CHECK_FALSE(info.dense_fits);
    PlanInfo ia;   // auto: whatever it picks must be correct and must not be the full dense plan
    check_auto("ij,jk->ik", ops, AutoOptions{}, &ia, 5);
    CHECK(ia.strategy != Strategy::DenseFull);
    memory::set_budget_for_test(0);
}

TEST_CASE("dispatcher: the page prefilter prunes clustered sparsity exactly and prunes nothing on uniform data", "[coo][dispatch]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    // block structure: A has entries in rows [0,32) x cols [32,64); B in rows [32,64) x cols [0,32) of 128x128 matrices
    const Dims d{128, 128};
    std::mt19937 g(3);
    std::uniform_real_distribution<float> U(-1, 1);
    auto block = [&](int r0, int c0) {
        std::vector<std::int64_t> co; std::vector<float> v;
        for (int i = r0; i < r0 + 32; ++i) for (int j = c0; j < c0 + 32; ++j) if (g() % 3 == 0) { co.push_back(i); co.push_back(j); v.push_back(U(g)); }
        return Coo::from_triplets(d, co.data(), v.data(), v.size());
    };
    Coo A = block(0, 32), B = block(32, 0);
    std::vector<std::vector<float>> dense(2, std::vector<float>(128 * 128));
    A.to_dense(dense[0].data()); B.to_dense(dense[1].data());
    const Exact E = brute_forward("ij,jk->ik", {d, d}, dense);
    Arg a, b; a.sparse = &A; b.sparse = &B;
    AutoOptions o;
    o.force = 1; o.page = 16;
    PlanInfo info;
    Coo r = einsum_auto("ij,jk->ik", {a, b}, &info, o);
    std::vector<float> got(128 * 128, 0.f);
    r.to_dense(got.data());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) bad += !within(got[i], E.y[i], E.asum[i], 3);
    CHECK(bad == 0);
    CHECK(info.prefiltered);
    CHECK(info.kept_fraction < 0.1);   // rows 32 of 128, j 32 of 128 (in both), k 32 of 128: (1/4)^3 = 1/64
    // uniform random data of the same density: nothing to prune, and the answer says so
    PlanInfo iu;
    check_auto("ij,jk->ik", {{{128, 128}, true, 0.2}, {{128, 128}, true, 0.2}}, o, &iu, 9);
    CHECK(iu.prefiltered);
    CHECK(iu.kept_fraction == 1.0);
}

TEST_CASE("dispatcher: a 9-dimensional tensor of extent 100 is never densified; the join answers it", "[coo][dispatch][memory]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    // 100^9 = 1e18 cells (4e18 bytes): impossible to densify, trivial to join
    const Dims da(9, 100), db{100, 100, 100, 100, 100, 100, 100, 100, 100};
    std::mt19937 g(11);
    std::uniform_real_distribution<float> U(-1, 1);
    std::vector<std::int64_t> ca, cb;
    std::vector<float> va, vb;
    std::map<std::int64_t, std::vector<std::pair<std::int64_t, float>>> by_prefix_a, by_prefix_b;   // prefix hash -> (last coord, value)
    auto hash8 = [](const std::vector<std::int64_t>& c) { std::int64_t h = 0; for (int i = 0; i < 8; ++i) h = h * 100 + c[static_cast<std::size_t>(i)]; return h; };
    std::vector<std::vector<std::int64_t>> pool;
    for (int i = 0; i < 40; ++i) { std::vector<std::int64_t> c(9); for (auto& x : c) x = g() % 100; pool.push_back(c); }
    std::set<std::vector<std::int64_t>> seen_a, seen_b;
    for (int i = 0; i < 60; ++i) {   // overlapping prefixes so the join is non-empty
        std::vector<std::int64_t> c = pool[g() % pool.size()]; c[8] = g() % 100;
        if (!seen_a.insert(c).second) continue;
        ca.insert(ca.end(), c.begin(), c.end()); va.push_back(U(g)); by_prefix_a[hash8(c)].push_back({c[8], va.back()});
    }
    for (int i = 0; i < 60; ++i) {
        std::vector<std::int64_t> c = pool[g() % pool.size()]; c[8] = g() % 100;
        if (!seen_b.insert(c).second) continue;
        cb.insert(cb.end(), c.begin(), c.end()); vb.push_back(U(g)); by_prefix_b[hash8(c)].push_back({c[8], vb.back()});
    }
    Coo A = Coo::from_triplets(da, ca.data(), va.data(), va.size()), B = Coo::from_triplets(db, cb.data(), vb.data(), vb.size());
    std::vector<double> ex(100 * 100, 0.0);
    for (auto& [h, la] : by_prefix_a) { auto it = by_prefix_b.find(h); if (it == by_prefix_b.end()) continue; for (auto& [i, x] : la) for (auto& [j, y] : it->second) ex[static_cast<std::size_t>(i * 100 + j)] += static_cast<double>(x) * static_cast<double>(y); }
    Arg a, b; a.sparse = &A; b.sparse = &B;
    PlanInfo info;
    Coo r = einsum_auto("abcdefghi,abcdefghj->ij", {a, b}, &info);
    // two operands with a contracted label shared and a private one each are the batched (matmul) class, whose dflops (1e18 here) is above its size threshold: the registry answers (a join route, never a densified
    // one: the result below is exact and the dense strategies stay out of budget); a query the registry declined would be the planner's SparseJoin
    CHECK((info.strategy == Strategy::SparseJoin || info.strategy == Strategy::Routed));
    if (info.strategy == Strategy::SparseJoin) CHECK_FALSE(info.dense_fits);
    CHECK_THROWS_AS(([&] { AutoOptions f; f.force = 1; return einsum_auto("abcdefghi,abcdefghj->ij", {a, b}, nullptr, f); })(), memory::OutOfBudget);
    CHECK_THROWS_AS(([&] { AutoOptions f; f.force = 2; return einsum_auto("abcdefghi,abcdefghj->ij", {a, b}, nullptr, f); })(), memory::OutOfBudget);
    std::vector<float> got(100 * 100, 0.f);
    r.to_dense(got.data());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) bad += std::abs(got[i] - ex[i]) > 1e-5 * std::max(1.0, std::abs(ex[i]));
    CHECK(bad == 0);
}

TEST_CASE("dispatcher: plans are cached per pattern, survive value updates and reorders, and are priced for pre-reduction", "[coo][dispatch]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    clear_plan_cache();
    AutoOptions po; po.routes = false;   // this test is about the legacy planner's plan cache
    const Dims da{40, 30}, db{30, 20};
    const Triplets Ta = make_triplets(da, 0.2, 0, 0, 21), Tb = make_triplets(db, 0.2, 0, 0, 22);
    Coo a = Coo::from_triplets(da, Ta.coords.data(), Ta.vals.data(), Ta.vals.size());
    Coo b = Coo::from_triplets(db, Tb.coords.data(), Tb.vals.data(), Tb.vals.size());
    Arg A, B; A.sparse = &a; B.sparse = &b;
    PlanInfo i1, i2, i3;
    Coo r1 = einsum_auto("ij,jk->ik", {A, B}, &i1, po);
    CHECK_FALSE(i1.cache_hit);
    Coo r2 = einsum_auto("ij,jk->ik", {A, B}, &i2, po);   // the join re-stored an operand in between: same pattern, same plan
    CHECK(i2.cache_hit);
    for (auto& v : a.val) v *= 2.f;                    // a parameter update: values only
    Coo r3 = einsum_auto("ij,jk->ik", {A, B}, &i3, po);
    CHECK(i3.cache_hit);
    CHECK(i3.strategy == i2.strategy);
    CHECK(plan_cache_size() == 1);
    // another pattern, same shapes: a different plan entry
    const Triplets Tc = make_triplets(da, 0.2, 0, 0, 99);
    Coo c = Coo::from_triplets(da, Tc.coords.data(), Tc.vals.data(), Tc.vals.size());
    Arg C; C.sparse = &c;
    PlanInfo i4;
    einsum_auto("ij,jk->ik", {C, B}, &i4, po);
    CHECK_FALSE(i4.cache_hit);
    CHECK(plan_cache_size() == 2);
    // doubling one operand doubles the result exactly (power of two): cached path computes with the NEW values
    std::vector<float> d1(40 * 20, 0.f), d3(40 * 20, 0.f);
    r1.to_dense(d1.data()); r3.to_dense(d3.data());
    for (std::size_t i = 0; i < d1.size(); ++i) CHECK(d3[i] == 2.f * d1[i]);
    // measured feedback: after explore_after warm runs the alternative is tried; the plan stays exact throughout
    AutoOptions o; o.explore_after = 3; o.routes = false;
    clear_plan_cache();
    bool explored = false;
    for (int it = 0; it < 12; ++it) {
        PlanInfo ii;
        Coo r = einsum_auto("ij,jk->ik", {A, B}, &ii, o);
        explored = explored || ii.explored;
        std::vector<float> dd(40 * 20, 0.f);
        r.to_dense(dd.data());
        for (std::size_t i = 0; i < dd.size(); ++i) CHECK(std::abs(dd[i] - d3[i]) <= 1e-5f * (1.f + std::abs(d3[i])));   // strategies agree within the rounding bound, not bitwise
    }
    CHECK(explored);
}

TEST_CASE("dispatcher: dense output equals the exact reference for every strategy, and refuses a result that does not fit", "[coo][dispatch]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"ij,jk->ik", {{{24, 30}, true, 0.2}, {{30, 20}, true, 0.2}}},
        {"ij,jk->ik", {{{24, 30}, true, 0.3}, {{30, 20}, false, 1.0}}},
        {"sa,sb,sc->s", {{{20, 6}, false, 1.0}, {{20, 7}, true, 0.3}, {{20, 5}, true, 0.3}}},
        {"ijk,jr,kr->ir", {{{9, 8, 7}, true, 0.15}, {{8, 5}, false, 1.0}, {{7, 5}, false, 1.0}}},
    };
    std::uint32_t seed = 300;
    for (auto& c : cases) {
        seed += 11;
        for (int force : {-1, 0, 1, 2}) {
            std::vector<Coo> cs(c.ops.size());
            std::vector<std::vector<float>> dense(c.ops.size());
            std::vector<Dims> dims;
            std::vector<Arg> args(c.ops.size());
            for (std::size_t k = 0; k < c.ops.size(); ++k) {
                const Triplets T = make_triplets(c.ops[k].dims, c.ops[k].density, 0.0, 0.0, seed + static_cast<std::uint32_t>(k));
                dense[k] = T.dense; dims.push_back(c.ops[k].dims);
                if (c.ops[k].sparse) { cs[k] = Coo::from_triplets(c.ops[k].dims, T.coords.data(), T.vals.data(), T.vals.size()); args[k].sparse = &cs[k]; }
                else { args[k].dense = dense[k].data(); args[k].dense_dims = c.ops[k].dims; }
            }
            const Exact E = brute_forward(c.eq, dims, dense);
            AutoOptions o; o.force = force; o.tile_extent = 3;
            PlanInfo info;
            NdVec y = einsum_auto_dense(c.eq, args, &info, o);
            REQUIRE(y.size() == E.y.size());
            std::size_t bad = 0;
            for (std::size_t i = 0; i < E.y.size(); ++i) bad += !within(y.values().data()[i], E.y[i], E.asum[i], c.ops.size() + 1);
            INFO(c.eq << " force=" << force);
            CHECK(bad == 0);
        }
    }
    // a dense output that cannot fit is refused (the operands are tiny, the output is not)
    const Dims da{3000, 4}, db{4, 3000};
    const Triplets Ta = make_triplets(da, 0.5, 0, 0, 5), Tb = make_triplets(db, 0.5, 0, 0, 6);
    Coo a = Coo::from_triplets(da, Ta.coords.data(), Ta.vals.data(), Ta.vals.size()), b = Coo::from_triplets(db, Tb.coords.data(), Tb.vals.data(), Tb.vals.size());
    Arg A, B; A.sparse = &a; B.sparse = &b;
    memory::set_budget_for_test(a.bytes() + b.bytes() + (1u << 20));   // the 3000x3000 float result needs 36 MB
    CHECK_THROWS_AS(einsum_auto_dense("ij,jk->ik", {A, B}), memory::OutOfBudget);
    CHECK_NOTHROW(einsum_auto("ij,jk->ik", {A, B}));
    memory::set_budget_for_test(0);
}

// Free loop order: a sparse x sparse join whose contracted label is last in the class order is run with the contracted label first (the leaves are summed afterwards);
// the result must equal the exact reference, in both the sparse and the dense target, and the join must visit far fewer nodes than the class order would.
TEST_CASE("coo::einsum: free loop order equals the exact reference and avoids the enumeration blow-up", "[coo][order]") {
    using namespace logds::AGREE::coo;
    const Dims da{10, 10, 10, 10, 10, 20}, db{20, 10, 10};
    const Triplets Ta = make_triplets(da, 0.0, 0.0, 0.0, 3), Tb = make_triplets(db, 0.0, 0.0, 0.0, 4);
    (void)Ta; (void)Tb;
    std::mt19937 g(9);
    auto make = [&](const Dims& d, std::size_t nnz, std::vector<float>& dense) {
        std::uint64_t numel = 1;
        for (auto x : d) numel *= static_cast<std::uint64_t>(x);
        dense.assign(numel, 0.f);
        std::vector<std::int64_t> coords;
        std::vector<float> vals;
        for (std::size_t i = 0; i < nnz; ++i) {
            const std::uint64_t k = g() % numel;
            if (dense[k] != 0.f) continue;
            dense[k] = 0.25f + static_cast<float>(g() % 100) / 50.f;
            std::uint64_t r = k;
            std::vector<std::int64_t> c(d.size());
            for (std::size_t q = d.size(); q-- > 0;) { c[q] = static_cast<std::int64_t>(r % static_cast<std::uint64_t>(d[q])); r /= static_cast<std::uint64_t>(d[q]); }
            coords.insert(coords.end(), c.begin(), c.end());
            vals.push_back(dense[k]);
        }
        return Coo::from_triplets(d, coords.data(), vals.data(), vals.size());
    };
    std::vector<float> dA, dB;
    Coo A = make(da, 5000, dA), B = make(db, 100, dB);
    const std::string eq = "abcdef,fgh->abcdegh";
    const Exact E = brute_forward(eq, {da, db}, {dA, dB});
    Arg a, b;
    a.sparse = &A; b.sparse = &B;
    EinsumStats st;
    const Coo r = einsum(eq, {a, b}, &st);
    std::vector<float> got(E.y.size(), 0.f);
    r.to_dense(got.data());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < E.y.size(); ++i) bad += !within(got[i], E.y[i], E.asum[i], 3);
    CHECK(bad == 0);
    CHECK(st.visits < 400000);   // the class order enumerates ~ nnz(A) * nnz(B) / 1 nodes here (>= 2.5e6)
    std::vector<float> dense_target(E.y.size(), 0.f);
    CHECK(einsum_into(eq, {a, b}, dense_target.data()));
    bad = 0;
    for (std::size_t i = 0; i < E.y.size(); ++i) bad += !within(dense_target[i], E.y[i], E.asum[i], 3);
    CHECK(bad == 0);
}

// Persistence: the machine profile and the plan hints round-trip, and a corrupt / foreign file changes nothing.
TEST_CASE("profile: constants and plan hints persist, bad files are rejected", "[coo][profile]") {
    using namespace logds::AGREE;
    using namespace logds::AGREE::coo;
    const std::string path = "/tmp/logds_test_profile.txt";
    const auto model0 = NdVec::einsum_cost_constants();
    const DispatchConstants k0 = dispatch_constants();
    std::string why;
    REQUIRE(save_profile(path, &why));
    auto model1 = model0;
    model1[0] *= 3.0;
    NdVec::set_einsum_cost_constants(model1);
    dispatch_constants().out_cell = 99.0;
    REQUIRE(load_profile(path, &why));
    CHECK(NdVec::einsum_cost_constants() == model0);
    CHECK(dispatch_constants().out_cell == k0.out_cell);
    {   // a flipped byte fails the checksum and leaves the constants alone
        std::string s;
        { std::ifstream f(path); std::stringstream ss; ss << f.rdbuf(); s = ss.str(); }
        const auto p = s.find("dispatch ");
        s[p + 12] = (s[p + 12] == '1') ? '2' : '1';
        { std::ofstream f(path, std::ios::trunc); f << s; }
        dispatch_constants().out_cell = 77.0;
        CHECK_FALSE(load_profile(path, &why));
        CHECK(dispatch_constants().out_cell == 77.0);
        dispatch_constants().out_cell = k0.out_cell;
    }
    CHECK_FALSE(load_profile("/nonexistent/dir/profile.txt", &why));
    // plan hints: run a query twice so that a plan with measurements exists, save, clear, load, and the plan is rebuilt with the same strategy
    const Dims da{64, 64}, db{64, 32};
    const Triplets Ta = make_triplets(da, 0.05, 0, 0, 5);
    Coo a = Coo::from_triplets(da, Ta.coords.data(), Ta.vals.data(), Ta.vals.size());
    std::vector<float> w(64 * 32, 0.5f);
    Arg A, W;
    A.sparse = &a; W.dense = w.data(); W.dense_dims = db;
    clear_plan_cache();
    AutoOptions o;
    o.explore_after = 0;
    PlanInfo i1, i2;
    for (int r = 0; r < 4; ++r) (void)einsum_auto("ij,jk->ik", {A, W}, &i1, o);
    const std::string hp = "/tmp/logds_test_hints.txt";
    REQUIRE(save_plan_hints(hp, &why));
    clear_plan_cache();
    CHECK(load_plan_hints(hp, &why) >= 1);
    (void)einsum_auto("ij,jk->ik", {A, W}, &i2, o);
    CHECK(i2.strategy == i1.strategy);
    import_plan_hints({});
    std::remove(path.c_str());
    std::remove(hp.c_str());
}

// Streaming: the pulled batches are bounded, their cells unique (and ascending when `sorted`), and together equal the exact reference for every strategy.
TEST_CASE("dispatcher: einsum_auto_stream delivers the exact result in bounded batches", "[coo][dispatch][stream]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"ij,jk->ik", {{{40, 30}, true, 0.2}, {{30, 25}, true, 0.2}}},
        {"ij,jk->ik", {{{40, 30}, true, 0.3}, {{30, 25}, false, 1.0}}},
        {"ijk,jr,kr->ir", {{{9, 8, 7}, true, 0.15}, {{8, 5}, false, 1.0}, {{7, 5}, false, 1.0}}},
        {"bi,ia,ac->bc", {{{30, 24}, true, 0.1}, {{24, 8}, false, 1.0}, {{8, 6}, false, 1.0}}},            // pairwise plan: the last step streams
        {"abcd,de->abce", {{{6, 5, 4, 30}, true, 0.05}, {{30, 12}, false, 1.0}}},
    };
    std::uint32_t seed = 900;
    for (auto& c : cases) {
        seed += 13;
        for (int force : {-1, 0, 1, 2}) {
            std::vector<Coo> cs(c.ops.size());
            std::vector<std::vector<float>> dense(c.ops.size());
            std::vector<Dims> dims;
            std::vector<Arg> args(c.ops.size());
            for (std::size_t k = 0; k < c.ops.size(); ++k) {
                const Triplets T = make_triplets(c.ops[k].dims, c.ops[k].density, 0.0, 0.0, seed + static_cast<std::uint32_t>(k));
                dense[k] = T.dense; dims.push_back(c.ops[k].dims);
                if (c.ops[k].sparse) { cs[k] = Coo::from_triplets(c.ops[k].dims, T.coords.data(), T.vals.data(), T.vals.size()); args[k].sparse = &cs[k]; }
                else { args[k].dense = dense[k].data(); args[k].dense_dims = c.ops[k].dims; }
            }
            const Exact E = brute_forward(c.eq, dims, dense);
            AutoOptions o; o.force = force; o.tile_extent = 3;
            StreamOptions so; so.batch_cells = 16;
            std::unique_ptr<Cursor> cur;
            try { cur = einsum_auto_stream(c.eq, args, o, so); } catch (const memory::OutOfBudget&) { continue; }
            std::vector<float> got(E.y.size(), 0.f);
            std::set<std::uint64_t> seen;
            Batch b;
            std::uint64_t prev = 0;
            bool first = true, ascending = true;
            std::size_t batches = 0, biggest = 0;
            while (cur->next(b)) {
                ++batches;
                CHECK(b.n > 0);
                biggest = std::max(biggest, b.n);
                for (std::size_t i = 0; i < b.n; ++i) {
                    REQUIRE(b.keys[i] < got.size());
                    CHECK(seen.insert(b.keys[i]).second);   // unique
                    got[b.keys[i]] = b.vals[i];
                    if (!first && b.keys[i] <= prev) ascending = false;
                    prev = b.keys[i]; first = false;
                }
            }
            INFO(c.eq << " force=" << force << " strategy=" << strategy_name(cur->info.strategy) << " batches=" << batches << " biggest=" << biggest);
            if (cur->sorted) CHECK(ascending);
            std::size_t bad = 0;
            for (std::size_t i = 0; i < E.y.size(); ++i) bad += !within(got[i], E.y[i], E.asum[i], c.ops.size() + 1);
            CHECK(bad == 0);
            CHECK(cur->cells == seen.size());
            CHECK(cur->peak_batch_cells == biggest);
            if (seen.size() > 200 && cur->info.strategy == Strategy::SparseJoin) CHECK(biggest < seen.size() / 2);   // really batched, not one blob
            // draining equals the materialised path
            auto cur2 = einsum_auto_stream(c.eq, args, o, so);
            const Coo d = drain(*cur2);
            std::vector<float> dd(E.y.size(), 0.f);
            d.to_dense(dd.data());
            for (std::size_t i = 0; i < dd.size(); ++i) CHECK(std::abs(dd[i] - got[i]) <= 1e-6f * (1.f + std::abs(got[i])));
        }
    }
}

// Partial sums: the free-order stream repeats keys; summing them gives the exact reference, and on the late-contracted-label join it visits far fewer nodes than the sorted-unique stream.
TEST_CASE("dispatcher: partial-sum stream equals the exact reference", "[coo][dispatch][stream]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    const Dims da{10, 10, 10, 10, 10, 20}, db{20, 10, 10};
    std::mt19937 g(21);
    auto make = [&](const Dims& d, std::size_t nnz, std::vector<float>& dense) {
        std::uint64_t numel = 1;
        for (auto x : d) numel *= static_cast<std::uint64_t>(x);
        dense.assign(numel, 0.f);
        std::vector<std::int64_t> coords;
        std::vector<float> vals;
        for (std::size_t i = 0; i < nnz; ++i) {
            const std::uint64_t k = g() % numel;
            if (dense[k] != 0.f) continue;
            dense[k] = 0.25f + static_cast<float>(g() % 100) / 50.f;
            std::uint64_t r = k;
            std::vector<std::int64_t> c(d.size());
            for (std::size_t q = d.size(); q-- > 0;) { c[q] = static_cast<std::int64_t>(r % static_cast<std::uint64_t>(d[q])); r /= static_cast<std::uint64_t>(d[q]); }
            coords.insert(coords.end(), c.begin(), c.end());
            vals.push_back(dense[k]);
        }
        return Coo::from_triplets(d, coords.data(), vals.data(), vals.size());
    };
    std::vector<float> dA, dB;
    Coo A = make(da, 5000, dA), B = make(db, 100, dB);
    const std::string eq = "abcdef,fgh->abcdegh";
    const Exact E = brute_forward(eq, {da, db}, {dA, dB});
    Arg a, b;
    a.sparse = &A; b.sparse = &B;
    StreamOptions so;
    so.batch_cells = 1000;
    so.allow_partial_sums = true;
    auto cur = einsum_auto_stream(eq, {a, b}, {}, so);
    CHECK_FALSE(cur->unique);
    std::vector<float> got(E.y.size(), 0.f);
    std::size_t n_terms = 0, batches = 0;
    Batch bt;
    while (cur->next(bt)) { ++batches; for (std::size_t i = 0; i < bt.n; ++i) got[bt.keys[i]] += bt.vals[i]; n_terms += bt.n; }
    std::size_t bad = 0;
    for (std::size_t i = 0; i < E.y.size(); ++i) bad += !within(got[i], E.y[i], E.asum[i], 3);
    CHECK(bad == 0);
    CHECK(batches > 1);
    auto cur2 = einsum_auto_stream(eq, {a, b}, {}, so);
    const Coo d = drain(*cur2);   // drain sums the repeated keys
    std::vector<float> dd(E.y.size(), 0.f);
    d.to_dense(dd.data());
    bad = 0;
    for (std::size_t i = 0; i < E.y.size(); ++i) bad += !within(dd[i], E.y[i], E.asum[i], 3);
    CHECK(bad == 0);
    StreamOptions su;
    su.batch_cells = 1000;
    auto cur3 = einsum_auto_stream(eq, {a, b}, {}, su);
    CHECK(cur3->unique);
    (void)n_terms;
}

TEST_CASE("einsum_stream: aggregating slab stream is sorted, unique, exact and bounded", "[coo][stream][slab]") {
    using namespace logds::AGREE::coo;
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"abcd,cdef->abef", {{{12, 10, 14, 9}, true, 0.04}, {{14, 9, 11, 13}, true, 0.04}}},
        {"abcd,cdef->fbea", {{{12, 10, 14, 9}, true, 0.04}, {{14, 9, 11, 13}, true, 0.04}}},
        {"iajb,jbk->ika", {{{16, 8, 20, 6}, true, 0.05}, {{20, 6, 15}, true, 0.05}}},
    };
    std::uint32_t seed = 4100;
    std::size_t agg_cases = 0;
    for (auto& c : cases) {
        seed += 7;
        std::vector<Coo> cs(c.ops.size());
        std::vector<std::vector<float>> dense(c.ops.size());
        std::vector<Dims> dims;
        std::vector<Arg> args(c.ops.size());
        for (std::size_t k = 0; k < c.ops.size(); ++k) {
            const Triplets T = make_triplets(c.ops[k].dims, c.ops[k].density, 0.0, 0.0, seed + static_cast<std::uint32_t>(k));
            dense[k] = T.dense; dims.push_back(c.ops[k].dims);
            cs[k] = Coo::from_triplets(c.ops[k].dims, T.coords.data(), T.vals.data(), T.vals.size());
            args[k].sparse = &cs[k];
        }
        const Exact E = brute_forward(c.eq, dims, dense);
        for (std::size_t slab : {std::size_t(1) << 20, std::size_t(64), std::size_t(2048)}) {
            auto st = einsum_stream(c.eq, args, 0, false, slab);
            std::vector<float> got(E.y.size(), 0.f);
            csf::SparseOut b;
            std::uint64_t prev = 0;
            bool first = true;
            while (st->pull(b, 37)) {
                for (std::size_t i = 0; i < b.keys.size(); ++i) {
                    REQUIRE(b.keys[i] < got.size());
                    if (st->unique() && st->sorted()) { CHECK((first || b.keys[i] > prev)); }
                    prev = b.keys[i]; first = false;
                    got[b.keys[i]] += b.vals[i];
                }
            }
            if (st->passes() > 0) {
                ++agg_cases;
                CHECK(st->unique());
                CHECK(st->sorted());
            }
            for (std::size_t i = 0; i < got.size(); ++i) REQUIRE(std::fabs(got[i] - E.y[i]) <= 1e-4 * (1 + std::fabs(E.y[i])));
        }
    }
    WARN("aggregating cases: " << agg_cases);
}

TEST_CASE("einsum_stream: lazy sorted runs merged by a min-heap equal the exact reference", "[coo][stream][runs]") {
    using namespace logds::AGREE::coo;
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"ab,bc->ac", {{{30, 40}, true, 0.1}, {{40, 25}, true, 0.1}}},
        {"abd,dc->abc", {{{9, 8, 30}, true, 0.08}, {{30, 11}, true, 0.1}}},
        {"abcd,def->abcef", {{{5, 6, 4, 25}, true, 0.06}, {{25, 5, 6}, true, 0.08}}},
        {"ib,bk->ik", {{{20, 50}, true, 0.2}, {{50, 17}, false, 1.0}}},
    };
    std::uint32_t seed = 5200;
    std::size_t used = 0;
    for (auto& c : cases) {
        seed += 11;
        std::vector<Coo> cs(c.ops.size());
        std::vector<std::vector<float>> dense(c.ops.size());
        std::vector<Dims> dims;
        std::vector<Arg> args(c.ops.size());
        for (std::size_t k = 0; k < c.ops.size(); ++k) {
            const Triplets T = make_triplets(c.ops[k].dims, c.ops[k].density, 0.0, 0.0, seed + static_cast<std::uint32_t>(k));
            dense[k] = T.dense; dims.push_back(c.ops[k].dims);
            if (c.ops[k].sparse) { cs[k] = Coo::from_triplets(c.ops[k].dims, T.coords.data(), T.vals.data(), T.vals.size()); args[k].sparse = &cs[k]; }
            else { args[k].dense = dense[k].data(); args[k].dense_dims = c.ops[k].dims; }
        }
        const Exact E = brute_forward(c.eq, dims, dense);
        for (std::size_t slab : {std::size_t(1) << 20, std::size_t(512)}) {
            auto st = einsum_stream(c.eq, args, 0, false, slab, true);
            std::vector<float> got(E.y.size(), 0.f);
            csf::SparseOut b;
            std::uint64_t prev = 0;
            bool first = true;
            while (st->pull(b, 29)) {
                for (std::size_t i = 0; i < b.keys.size(); ++i) {
                    REQUIRE(b.keys[i] < got.size());
                    if (st->unique() && st->sorted()) { REQUIRE((first || b.keys[i] > prev)); }
                    prev = b.keys[i]; first = false;
                    got[b.keys[i]] += b.vals[i];
                }
            }
            if (st->unique() && st->sorted()) ++used;
            for (std::size_t i = 0; i < got.size(); ++i) REQUIRE(std::fabs(got[i] - E.y[i]) <= 1e-4 * (1 + std::fabs(E.y[i])));
        }
    }
    CHECK(used > 0);
}

TEST_CASE("einsum_blocks: row-compressed result equals the cell result", "[coo][blocks]") {
    using namespace logds::AGREE::coo;
    struct C { const char* eq; std::vector<DOp> ops; };
    const std::vector<C> cases = {
        {"ijk,kr->ijr", {{{9, 8, 20}, true, 0.08}, {{20, 7}, false, 1.0}}},
        {"ij,jk->ik", {{{30, 25}, true, 0.1}, {{25, 12}, false, 1.0}}},
        {"abc,cd->abd", {{{6, 7, 15}, true, 0.05}, {{15, 9}, false, 1.0}}},
        {"ij,jk->ik", {{{30, 25}, true, 0.1}, {{25, 12}, true, 0.2}}},   // no dense inner block: block == 1
    };
    std::uint32_t seed = 6300;
    std::size_t blocked = 0;
    for (auto& c : cases) {
        seed += 5;
        std::vector<Coo> cs(c.ops.size());
        std::vector<std::vector<float>> dense(c.ops.size());
        std::vector<Dims> dims;
        std::vector<Arg> args(c.ops.size());
        for (std::size_t k = 0; k < c.ops.size(); ++k) {
            const Triplets T = make_triplets(c.ops[k].dims, c.ops[k].density, 0.0, 0.0, seed + static_cast<std::uint32_t>(k));
            dense[k] = T.dense; dims.push_back(c.ops[k].dims);
            if (c.ops[k].sparse) { cs[k] = Coo::from_triplets(c.ops[k].dims, T.coords.data(), T.vals.data(), T.vals.size()); args[k].sparse = &cs[k]; }
            else { args[k].dense = dense[k].data(); args[k].dense_dims = c.ops[k].dims; }
        }
        const Exact E = brute_forward(c.eq, dims, dense);
        const BlockCoo B = einsum_blocks(c.eq, args);
        if (B.block > 1) ++blocked;
        std::vector<float> got(E.y.size(), 1.f);
        B.to_dense(got.data(), got.size());
        for (std::size_t i = 0; i < got.size(); ++i) REQUIRE(std::fabs(got[i] - E.y[i]) <= 1e-4 * (1 + std::fabs(E.y[i])));
        for (std::size_t r = 1; r < B.key.size(); ++r) REQUIRE(B.key[r] > B.key[r - 1]);
        const Coo viaCells = einsum(c.eq, args);
        const Coo viaBlocks = B.to_coo();
        std::vector<float> d1(E.y.size(), 0.f), d2(E.y.size(), 0.f);
        for (std::size_t i = 0; i < viaCells.key.size(); ++i) d1[viaCells.key[i]] = viaCells.val[i];
        for (std::size_t i = 0; i < viaBlocks.key.size(); ++i) d2[viaBlocks.key[i]] = viaBlocks.val[i];
        for (std::size_t i = 0; i < d1.size(); ++i) REQUIRE(std::fabs(d1[i] - d2[i]) <= 1e-5 * (1 + std::fabs(d1[i])));
        if (B.block > 1) CHECK(B.bytes() < viaCells.key.size() * 12);   // cheaper unless the plan is nearly empty
    }
    CHECK(blocked >= 2);
}

TEST_CASE("dense mirror: zero-copy dense route, same result, explicit refresh", "[coo][dispatch][mirror]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    const Dims da{14, 16, 12}, db{12, 9};
    const Triplets TA = make_triplets(da, 0.4, 0.0, 0.0, 7001), TB = make_triplets(db, 1.0, 0.0, 0.0, 7002);
    Coo A = Coo::from_triplets(da, TA.coords.data(), TA.vals.data(), TA.vals.size());
    std::vector<Arg> args(2);
    args[0].sparse = &A;
    args[1].dense = TB.dense.data(); args[1].dense_dims = db;
    const Exact E = brute_forward("ijk,kr->ijr", {da, db}, {TA.dense, TB.dense});
    AutoOptions o; o.force = static_cast<int>(Strategy::DenseFull); o.mirror = true; o.use_cache = false;
    CHECK(!A.has_dense_mirror());
    for (int rep = 0; rep < 3; ++rep) {
        NdVec y = einsum_auto_dense("ijk,kr->ijr", args, nullptr, o);
        REQUIRE(y.size() == E.y.size());
        for (std::size_t i = 0; i < E.y.size(); ++i) REQUIRE(std::fabs(y.values().data()[i] - E.y[i]) <= 1e-4 * (1 + std::fabs(E.y[i])));
        CHECK(A.has_dense_mirror());
    }
    // the mirror is a shared copy-on-write buffer: writing through a result never corrupts it
    NdVec y = einsum_auto_dense("ijk,kr->ijr", args, nullptr, o);
    (void)y.values().data();
    // values edited in place -> refresh
    for (std::size_t i = 0; i < A.val.size(); ++i) A.val[i] *= 2.f;
    A.refresh_dense_mirror();
    NdVec y2 = einsum_auto_dense("ijk,kr->ijr", args, nullptr, o);
    for (std::size_t i = 0; i < E.y.size(); ++i) REQUIRE(std::fabs(y2.values().data()[i] - 2.f * E.y[i]) <= 2e-4 * (1 + std::fabs(E.y[i])));
    Coo B = A;   // a copy starts without a mirror
    CHECK(!B.has_dense_mirror());
    A.drop_dense_mirror();
    CHECK(!A.has_dense_mirror());
}

TEST_CASE("mkl route: matricisation analysis and (when built) the sparse BLAS product equals the exact reference", "[coo][mkl]") {
    using namespace logds::AGREE::coo;
    std::int64_t M, K, N;
    CHECK(mkl::matricise("ijk", "kr", "ijr", {4, 5, 6}, {6, 7}, M, K, N));
    CHECK((M == 20 && K == 6 && N == 7));
    CHECK(mkl::matricise("ij", "jk", "ik", {4, 5}, {5, 7}, M, K, N));
    CHECK(!mkl::matricise("ij", "jk", "ki", {4, 5}, {5, 7}, M, K, N));        // output transposed
    CHECK(!mkl::matricise("ij", "ik", "jk", {4, 5}, {4, 7}, M, K, N));        // contracted label is the leading one of S
    CHECK(!mkl::matricise("bij", "bjk", "bik", {2, 4, 5}, {2, 5, 7}, M, K, N)); // batch label
    if (!mkl::available()) return;
    memory::set_budget_for_test(0);
    for (auto dens : {0.02, 0.3}) {
        const Dims da{40, 20, 60}, db{60, 13};
        const Triplets TA = make_triplets(da, dens, 0.0, 0.0, 8801), TB = make_triplets(db, 1.0, 0.0, 0.0, 8802);
        Coo A = Coo::from_triplets(da, TA.coords.data(), TA.vals.data(), TA.vals.size());
        std::vector<Arg> args(2);
        args[0].sparse = &A; args[1].dense = TB.dense.data(); args[1].dense_dims = db;
        const Exact E = brute_forward("ijk,kr->ijr", {da, db}, {TA.dense, TB.dense});
        PlanInfo pi;
        AutoOptions o;
        NdVec y = einsum_auto_dense("ijk,kr->ijr", args, &pi, o);
        CHECK(pi.strategy == Strategy::MklSpmm);
        for (std::size_t i = 0; i < E.y.size(); ++i) REQUIRE(std::fabs(y.values().data()[i] - E.y[i]) <= 1e-4 * (1 + std::fabs(E.y[i])));
        // values edited in place are seen without any refresh (the CSR holds only the pattern)
        for (std::size_t i = 0; i < A.val.size(); ++i) A.val[i] *= 3.f;
        NdVec y3 = einsum_auto_dense("ijk,kr->ijr", args, nullptr, o);
        for (std::size_t i = 0; i < E.y.size(); ++i) REQUIRE(std::fabs(y3.values().data()[i] - 3.f * E.y[i]) <= 3e-4 * (1 + std::fabs(E.y[i])));
        AutoOptions off; off.mkl = false;
        PlanInfo pj;
        (void)einsum_auto_dense("ijk,kr->ijr", args, &pj, off);
        CHECK(pj.strategy != Strategy::MklSpmm);
    }
}

TEST_CASE("profile round-trips every dispatch parameter by name", "[profile]") {
    using namespace logds::AGREE::coo;
    DispatchConstants& K = dispatch_constants();
    const DispatchConstants saved = K;
    double v = 1.25;
    for (const NamedParam& p : dispatch_params()) { K.*(p.field) = v; v += 0.5; }
    const std::string path = "/tmp/logds_profile_roundtrip.txt";
    std::string why;
    REQUIRE(save_profile(path, &why));
    for (const NamedParam& p : dispatch_params()) K.*(p.field) = 0.0;
    REQUIRE(load_profile(path, &why));
    v = 1.25;
    for (const NamedParam& p : dispatch_params()) { REQUIRE(K.*(p.field) == v); v += 0.5; }
    K = saved;
}

TEST_CASE("plan_einsum: plan-only prediction of the join agrees with the executed join", "[coo][plan]") {
    using namespace logds::AGREE::coo;
    std::mt19937 g(7);
    auto random_coo = [&](Dims dims, std::size_t nnz) {
        std::vector<std::int64_t> co;
        std::vector<float> v;
        for (std::size_t i = 0; i < nnz; ++i) { for (auto d : dims) co.push_back(static_cast<std::int64_t>(g() % static_cast<unsigned>(d))); v.push_back(1.0f + static_cast<float>(g() % 5)); }
        return Coo::from_triplets(dims, co.data(), v.data(), v.size(), SortAlgo::InPlace);
    };
    SECTION("sparse x sparse, a single multiway join") {
        Coo A = random_coo({40, 40, 40}, 3000), B = random_coo({40, 16}, 200);
        std::vector<Arg> args(2);
        args[0].sparse = &A; args[1].sparse = &B;
        const JoinPlan pl = plan_einsum("abc,cz->abz", args);
        REQUIRE(pl.single);
        REQUIRE(!pl.pairwise);
        EinsumStats st;
        (void)einsum("abc,cz->abz", args, &st);
        // the independence model with measured counts lands within a factor 2.5 on random data, and the distinct output cells never exceed the terms
        REQUIRE(pl.visits < 2.5 * static_cast<double>(st.visits));
        REQUIRE(pl.visits > static_cast<double>(st.visits) / 2.5);
        REQUIRE(pl.out_cells <= pl.leaves + 1e-9);
        REQUIRE(pl.out_cells < 2.5 * static_cast<double>(st.out_nnz));
        REQUIRE(pl.out_cells > static_cast<double>(st.out_nnz) / 2.5);
        REQUIRE(pl.out_elems == 40.0 * 40.0 * 16.0);
    }
    SECTION("a chain with dense factors that the executor runs pairwise") {
        Coo S = random_coo({60, 60}, 400);
        std::vector<float> D1(60 * 8, 1.f), D2(8 * 8, 1.f);
        std::vector<Arg> args(3);
        args[0].sparse = &S;
        args[1].dense = D1.data(); args[1].dense_dims = {60, 8};
        args[2].dense = D2.data(); args[2].dense_dims = {8, 8};
        const JoinPlan pl = plan_einsum("ag,gy,yz->az", args);
        REQUIRE(!pl.single);
        REQUIRE(pl.pairwise);
        REQUIRE(pl.steps == 2);
        REQUIRE(pl.visits > 0);
        REQUIRE(pl.interm_cells > 0);
    }
    SECTION("planning does not change the result of a later execution") {
        Coo A = random_coo({30, 30}, 300), B = random_coo({30, 30}, 300);
        std::vector<Arg> args(2);
        args[0].sparse = &A; args[1].sparse = &B;
        const Coo before = einsum("ab,bc->ac", args);
        (void)plan_einsum("ab,bc->ac", args);
        const Coo after = einsum("ab,bc->ac", args);
        REQUIRE(before.key.size() == after.key.size());
        REQUIRE(std::equal(before.key.begin(), before.key.end(), after.key.begin()));
        REQUIRE(std::equal(before.val.begin(), before.val.end(), after.val.begin()));
    }
}

TEST_CASE("plan cache: the header-only key never shares a pattern-specific plan", "[coo][plan][cache]") {
    using namespace logds::AGREE::coo;
    clear_plan_cache();
    std::mt19937 g(11);
    const std::int64_t n = 64;
    // A: block-diagonal pattern (the page prefilter prunes most pages); B: same header (dims, nnz) but scattered everywhere
    auto make = [&](bool blocky) {
        std::vector<std::int64_t> co;
        std::vector<float> v;
        std::set<std::pair<int, int>> seen;
        while (seen.size() < 300) {
            int a, b;
            if (blocky) { a = static_cast<int>(g() % 24); b = static_cast<int>(g() % 24); }
            else { a = static_cast<int>(g() % n); b = static_cast<int>(g() % n); }
            if (seen.insert({a, b}).second) { co.push_back(a); co.push_back(b); v.push_back(1.0f + static_cast<float>(g() % 7)); }
        }
        return Coo::from_triplets({n, n}, co.data(), v.data(), v.size(), SortAlgo::InPlace);
    };
    std::vector<float> D(n * 8);
    for (auto& x : D) x = static_cast<float>(static_cast<int>(g() % 9) - 4);
    auto run = [&](const Coo& S, int force, PlanInfo* pi) {
        std::vector<Arg> args(2);
        args[0].sparse = &S;
        args[1].dense = D.data(); args[1].dense_dims = {n, 8};
        AutoOptions o; o.force = force; o.page = 4;
        return einsum_auto("ab,bz->az", args, pi, o);
    };
    auto densify = [&](const Coo& x) {   // value comparison: the dense route drops cells that sum to exactly 0, the join keeps every structurally non-empty cell
        std::vector<float> d(static_cast<std::size_t>(n * 8), 0.f);
        for (std::size_t i = 0; i < x.nnz(); ++i) d[static_cast<std::size_t>(x.key[i])] += x.val[i];
        return d;
    };
    auto same = [&](const Coo& x, const Coo& y) {
        const std::vector<float> a = densify(x), b = densify(y);
        for (std::size_t i = 0; i < a.size(); ++i) REQUIRE(std::fabs(a[i] - b[i]) <= 1e-3f * (1.0f + std::fabs(b[i])));
    };
    const Coo A = make(true), B = make(false);
    REQUIRE(A.nnz() == B.nnz());
    PlanInfo pa, pb, pa2;
    const Coo ra = run(A, 1, &pa);   // forced dense: the prefilter runs and prunes pages for A
    same(ra, run(A, 0, nullptr));
    const Coo rb = run(B, 1, &pb);   // same header, other pattern: must be correct whatever plan it gets
    same(rb, run(B, 0, nullptr));
    const Coo ra2 = run(A, 1, &pa2); // and A again
    same(ra2, ra);
    REQUIRE(pa.prefiltered);
    // an unforced call on small data: second tensor with the same header hits the header key when the first plan had nothing pattern-specific
    clear_plan_cache();
    PlanInfo p1, p2;
    (void)run(A, -1, &p1);
    const Coo r2 = run(B, -1, &p2);
    same(r2, run(B, 0, nullptr));
    if (p1.prefiltered) REQUIRE(!p2.header_hit);   // a pruned-page plan is never served through the header key
    clear_plan_cache();
}

TEST_CASE("join precision: auto uses the balanced accumulation from 64 terms per output cell", "[coo][precision]") {
    using namespace logds::AGREE;
    std::mt19937 g(5);
    std::normal_distribution<float> N(0.f, 1.f);
    const int n = 100, R = 16;
    auto build = [&](std::size_t nnz, coo::Coo& S, std::vector<float>& D1, std::vector<float>& D2, std::vector<double>& ref, std::vector<double>& mag) {
        std::vector<std::int64_t> co;
        std::vector<float> v;
        for (std::size_t i = 0; i < nnz; ++i) { co.push_back(g() % n); co.push_back(g() % n); co.push_back(g() % n); v.push_back(N(g)); }
        S = coo::Coo::from_triplets({n, n, n}, co.data(), v.data(), v.size(), coo::SortAlgo::InPlace);
        D1.assign(static_cast<std::size_t>(n) * R, 0.f); D2 = D1;
        for (auto& x : D1) x = N(g);
        for (auto& x : D2) x = N(g);
        ref.assign(static_cast<std::size_t>(n) * R, 0.0); mag = ref;
        for (std::size_t i = 0; i < S.nnz(); ++i) {
            const std::uint64_t k = S.key[i];
            const int c = static_cast<int>(k % n), b = static_cast<int>((k / n) % n), a = static_cast<int>(k / n / n);
            for (int z = 0; z < R; ++z) { const double t = static_cast<double>(S.val[i]) * D1[b * R + z] * D2[c * R + z]; ref[a * R + z] += t; mag[a * R + z] += std::fabs(t); }
        }
    };
    auto max_err = [&](coo::Coo& S, std::vector<float>& D1, std::vector<float>& D2, const std::vector<double>& ref, const std::vector<double>& mag, int mode) {
        csf::Tuning t = csf::tuning(); const int saved = t.precision; t.precision = mode; csf::set_tuning(t);
        std::vector<coo::Arg> args(3);
        args[0].sparse = &S;
        args[1].dense = D1.data(); args[1].dense_dims = {n, R};
        args[2].dense = D2.data(); args[2].dense_dims = {n, R};
        NdVec y = coo::einsum_dense_out("abc,bz,cz->az", args);
        t.precision = saved; csf::set_tuning(t);
        double w = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) if (mag[i] > 0) w = std::max(w, std::fabs(y.values()[i] - ref[i]) / (mag[i] * 5.96e-8));
        return w;
    };
    SECTION("500 terms per cell: auto is as accurate as the balanced mode and far better than fast") {
        coo::Coo S; std::vector<float> D1, D2; std::vector<double> ref, mag;
        build(50000, S, D1, D2, ref, mag);
        const double fast = max_err(S, D1, D2, ref, mag, 0), bal = max_err(S, D1, D2, ref, mag, 1), aut = max_err(S, D1, D2, ref, mag, 3);
        REQUIRE(aut == bal);
        REQUIRE(bal < 1.0);
        REQUIRE(fast > 2.0 * bal);
    }
    SECTION("20 terms per cell: auto stays on the fast path") {
        coo::Coo S; std::vector<float> D1, D2; std::vector<double> ref, mag;
        build(2000, S, D1, D2, ref, mag);
        REQUIRE(max_err(S, D1, D2, ref, mag, 3) == max_err(S, D1, D2, ref, mag, 0));
    }
}

TEST_CASE("header fast path: a decision read from the headers matches the forced routes", "[coo][plan][header]") {
    using namespace logds::AGREE::coo;
    std::mt19937 g(5);
    int decided = 0;
    for (std::int64_t n : {8, 40, 200}) for (double dens : {0.0005, 0.02, 0.6}) {
        clear_plan_cache();
        std::vector<std::int64_t> co; std::vector<float> v;
        std::set<std::pair<int, int>> seen;
        const std::size_t want = std::max<std::size_t>(1, static_cast<std::size_t>(dens * double(n * n)));
        while (seen.size() < want) { int a = int(g() % n), b = int(g() % n); if (seen.insert({a, b}).second) { co.push_back(a); co.push_back(b); v.push_back(float(int(g() % 9) - 4) + 0.5f); } }
        const Coo S = Coo::from_triplets({n, n}, co.data(), v.data(), v.size(), SortAlgo::InPlace);
        std::vector<float> D(static_cast<std::size_t>(n * 6));
        for (auto& x : D) x = float(int(g() % 7) - 3);
        std::vector<Arg> args(2);
        args[0].sparse = &S; args[1].dense = D.data(); args[1].dense_dims = {n, 6};
        auto dens_of = [&](const Coo& x) { std::vector<float> d(static_cast<std::size_t>(n * 6), 0.f); for (std::size_t i = 0; i < x.nnz(); ++i) d[static_cast<std::size_t>(x.key[i])] += x.val[i]; return d; };
        PlanInfo pi;
        const Coo a = einsum_auto("ab,bz->az", args, &pi);
        if (pi.header_decided) ++decided;
        AutoOptions oj; oj.force = static_cast<int>(Strategy::SparseJoin);
        const Coo b = einsum_auto("ab,bz->az", args, nullptr, oj);
        const auto da = dens_of(a), db = dens_of(b);
        for (std::size_t i = 0; i < da.size(); ++i) REQUIRE(std::fabs(da[i] - db[i]) <= 1e-3f + 1e-4f * std::fabs(db[i]));
    }
    INFO("header-decided cases: " << decided);
    SUCCEED();
}

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/batched/batched.hpp"
TEST_CASE("batched live-row products (own kernel, MKL on compact CSR; RowSparse and dense delivery) equal the dense reference", "[coo][dispatch][batched]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::int64_t> sd, dd; double dens; };
    const std::vector<C> cases = {
        {"apq,aqz->apz", {6, 9, 7}, {6, 7, 16}, 0.05},
        {"apq,aqz->apz", {4, 8, 5}, {4, 5, 3}, 0.3},
        {"abpq,abqz->abpz", {3, 2, 6, 5}, {3, 2, 5, 16}, 0.02},
        {"apq,aqz->apz", {5, 7, 6}, {5, 6, 16}, 0.0},
    };
    for (const auto& c : cases) {
        const Triplets T = make_triplets(c.sd, c.dens, 0.0, 0.0, 91);
        Coo S = Coo::from_triplets(c.sd, T.coords.data(), T.vals.data(), T.vals.size());
        std::size_t n = 1; for (auto x : c.dd) n *= x;
        std::vector<float> D(n); for (std::size_t i = 0; i < n; ++i) D[i] = 0.03f * static_cast<float>((i * 7) % 13) - 0.1f;
        std::vector<Arg> a(2); a[0].sparse = &S; a[1].dense = D.data(); a[1].dense_dims = c.dd;
        const NdVec ref = einsum_auto_dense(c.eq, a);
        for (int mk = 0; mk < 2; ++mk) {
            RowSparse rs; batched::Stats st;
            if (!batched::run(c.eq, a, mk != 0, &rs, nullptr, &st)) { CHECK(mk == 1); continue; }   // only the MKL variant may be unavailable
            std::vector<float> dn(ref.size(), 9.f); rs.to_dense(dn.data());
            FloatBuf y = FloatBuf::zeroed(ref.size());
            REQUIRE(batched::run(c.eq, a, mk != 0, nullptr, y.data()));
            for (std::size_t i = 0; i < ref.size(); ++i) {
                const float r = ref.values().data()[i];
                CHECK(std::fabs(dn[i] - r) <= 1e-4f * (1.f + std::fabs(r)));
                CHECK(std::fabs(y.data()[i] - r) <= 1e-4f * (1.f + std::fabs(r)));
            }
            // stream: blocks of live rows through a sink (one block, many blocks, a block of 1 row) deliver the same dense image and the same COO
            for (std::size_t Bk : {std::size_t(1), std::size_t(3), std::size_t(1000)}) {
                std::vector<float> sd(ref.size(), 0.f); std::size_t blocks = 0;
                const std::int64_t Nn = c.dd.back();
                if (!batched::run_stream(c.eq, a, mk != 0, [&](const std::uint64_t* r, std::size_t n, const float* d) { ++blocks; CHECK(n <= Bk); for (std::size_t i = 0; i < n; ++i) std::memcpy(sd.data() + r[i] * static_cast<std::size_t>(Nn), d + i * static_cast<std::size_t>(Nn), static_cast<std::size_t>(Nn) * sizeof(float)); }, nullptr, Bk)) { CHECK(mk == 1); continue; }
                for (std::size_t i = 0; i < ref.size(); ++i) CHECK(sd[i] == dn[i]);
                if (Bk == 1 && st.live_rows > 1) CHECK(blocks == static_cast<std::size_t>(st.live_rows));
            }
            // threads: contiguous live-row chunks, disjoint outputs - the same bits for 2, 3 and 8 threads (more threads than live rows included)
            for (int th : {2, 3, 8}) {
                RowSparse rs2; if (!batched::run(c.eq, a, mk != 0, &rs2, nullptr, nullptr, th)) continue;
                std::vector<float> d2(ref.size(), 9.f); rs2.to_dense(d2.data());
                FloatBuf y2 = FloatBuf::zeroed(ref.size());
                REQUIRE(batched::run(c.eq, a, mk != 0, nullptr, y2.data(), nullptr, th));
                for (std::size_t i = 0; i < ref.size(); ++i) { CHECK(d2[i] == dn[i]); CHECK(y2.data()[i] == y.data()[i]); }
            }
        }
    }
    CHECK(batched::prefer_huge(1e6, 2.5e6, 16) == true);
    CHECK(batched::prefer_huge(1e3, 2.5e6, 16) == false);
}

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/star/star.hpp"
TEST_CASE("factorised star (private sums first, galloping intersection; keys or dense mirror) equals the dense reference; other shapes are refused", "[coo][dispatch][star]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::vector<std::int64_t>> d; double dens; };
    const std::vector<C> cases = {
        {"sbx,sby,sbz->s", {{7, 6, 9}, {7, 6, 5}, {7, 6, 8}}, 0.3},
        {"sbx,sby,sbz->s", {{9, 8, 20}, {9, 8, 30}, {9, 8, 25}}, 0.7},   // long groups: counting path
        {"sbx,sby->s", {{6, 5, 4}, {6, 5, 7}}, 0.1},
        {"sbx,sby,sbz->sb", {{4, 5, 3}, {4, 5, 3}, {4, 5, 3}}, 0.4},
        {"sbx,sby,sbz->s", {{5, 4, 6}, {5, 4, 6}, {5, 4, 6}}, 0.0},
    };
    for (const auto& c : cases) {
        std::vector<Coo> S; std::vector<std::vector<float>> Dn;
        for (std::size_t i = 0; i < c.d.size(); ++i) {
            const Triplets T = make_triplets(c.d[i], c.dens, 0.0, 0.0, 300 + static_cast<unsigned>(i));
            S.push_back(Coo::from_triplets(c.d[i], T.coords.data(), T.vals.data(), T.vals.size()));
        }
        std::vector<Arg> a(S.size()); for (std::size_t i = 0; i < S.size(); ++i) a[i].sparse = &S[i];
        // dense reference: densify and run the dense engine
        std::vector<Arg> ad(S.size());
        for (std::size_t i = 0; i < S.size(); ++i) { Dn.emplace_back(S[i].numel(), 0.f); S[i].to_dense(Dn.back().data()); ad[i].dense = Dn.back().data(); ad[i].dense_dims = c.d[i]; }
        const NdVec ref = einsum_auto_dense(c.eq, ad);
        for (int mir = 0; mir < 3; ++mir) {
            std::vector<float> y; REQUIRE(star::run(c.eq, a, y, nullptr, nullptr, mir == 1, mir == 2));
            REQUIRE(y.size() == ref.size());
            for (std::size_t i = 0; i < y.size(); ++i) CHECK(std::fabs(y[i] - ref.values().data()[i]) <= 1e-4f * (1.f + std::fabs(ref.values().data()[i])));
        }
    }
    std::vector<Arg> none(2); std::vector<float> y;
    CHECK_FALSE(star::run("ab,bc->ac", none, y));   // not sparse operands
}

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/tune.hpp"
TEST_CASE("route registry: models are data, ranking uses predicted + conversion, forced routes run, models persist", "[coo][dispatch][routes]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    routes::ensure_builtin_routes();
    // a user route registered like a built-in one: two operands, always applicable, delivers a dense vector of ones
    routes::Route r; r.name = "test.ones"; r.family = "test"; r.native = routes::Format::Dense;
    r.probe = [](const Equation& E, const std::vector<Arg>&, routes::Feat& f) { if (std::string(E.text.data(), E.text_len) != "zq,qw->zw") return false; f.v[routes::feature_id("out_cells")] = 6; f.v[routes::feature_id("out_stored")] = 6; f.v[routes::feature_id("unit")] = 1; return true; };
    r.run = [](const Equation&, const std::vector<Arg>&, routes::Output& o) { o.format = routes::Format::Dense; o.dims = {2, 3}; o.dense = FloatBuf::filled(6, 1.f); return true; };
    r.model = routes::make_model({{"unit", 1e-9}}); r.library = {"1", "unit"};
    routes::register_route(r);
    const Equation* E = compile_equation("zq,qw->zw");
    REQUIRE(E != nullptr);
    std::vector<Arg> a(2);
    auto ranked = routes::choose(*E, a, routes::Request{});
    REQUIRE(!ranked.empty());
    CHECK(ranked.front().route == routes::parse_route("test.ones"));
    routes::Request force; force.force = "test.ones"; force.want = routes::Format::Coo;
    routes::Output o; routes::RouteInfo ri;
    REQUIRE(routes::run_routed(*E, a, force, o, &ri));
    CHECK(o.format == routes::Format::Coo);
    CHECK(o.coo.nnz() == 6);
    CHECK(ri.route == routes::parse_route("test.ones"));
    // a slower model changes the decision of a competing route (the decision rule is data)
    routes::Route r2 = r; r2.name = "test.other"; r2.model = routes::make_model({{"unit", 5e-9}});
    routes::register_route(r2);
    CHECK(routes::choose(*E, a, routes::Request{}).front().route == routes::parse_route("test.ones"));
    routes::set_model("test.other", routes::make_model({{"unit", 1e-12}}));
    CHECK(routes::choose(*E, a, routes::Request{}).front().route == routes::parse_route("test.other"));
    // persistence
    const std::string path = "/tmp/logds_models_test.txt";
    routes::set_param("conv.coo_to_dense_cell", 0.77);
    std::string why;
    REQUIRE(routes::save_models(path, &why));
    routes::set_model("test.other", routes::make_model({{"unit", 9.0}})); routes::set_param("conv.coo_to_dense_cell", 0.1);
    REQUIRE(routes::load_models(path, &why));
    CHECK(std::fabs(routes::find_route("test.other")->model.coef[0] - 1e-12) < 1e-20);
    CHECK(std::fabs(routes::param("conv.coo_to_dense_cell") - 0.77) < 1e-12);
    routes::set_param("conv.coo_to_dense_cell", 0.43);
}

TEST_CASE("tune::fit selects terms by cross-validation and recovers the coefficients; CSV tables round-trip", "[coo][dispatch][tune]") {
    using namespace logds::AGREE::coo;
    tune::Table t;
    unsigned s = 12345;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (s >> 8) / 16777216.0; };
    for (int i = 0; i < 80; ++i) {
        tune::Row r; r.case_name = "c" + std::to_string(i); r.group = "g" + std::to_string(i % 4); r.route = "synthetic";
        const double nnz = 1e3 + 1e6 * rnd(), N = 4 + 60 * rnd(), junk = 1e5 * rnd();
        r.feat["nnz"] = nnz; r.feat["N"] = N; r.feat["junk"] = junk;
        r.ms = (0.01 + 2e-7 * nnz * N) * (1.0 + 0.02 * (rnd() - 0.5));
        t.add(r);
    }
    const auto f = tune::fit(t.rows, {"1", "nnz", "nnz*N", "junk", "N"});
    REQUIRE(f.cv_error >= 0);
    CHECK(f.cv_error < 0.05);
    bool has = false; for (std::size_t i = 0; i < f.model.terms.size(); ++i) if (f.model.terms[i] == "nnz*N") { has = true; CHECK(std::fabs(f.model.coef[i] / 2e-7 - 1.0) < 0.1); }
    CHECK(has);
    CHECK(f.model.terms.size() <= 3);
    const std::string path = "/tmp/logds_table_test.csv";
    REQUIRE(t.write_csv(path));
    tune::Table u; REQUIRE(u.read_csv(path));
    REQUIRE(u.rows.size() == t.rows.size());
    CHECK(std::fabs(u.rows[7].feat.at("nnz") / t.rows[7].feat.at("nnz") - 1.0) < 1e-6);
    CHECK(u.rows[7].group == t.rows[7].group);
    // comparison of two tables
    tune::Table other = t; for (auto& r : other.rows) { r.route = "py"; r.ms *= 2; }
    const auto cmp = tune::compare_best(t, other);
    CHECK(cmp.cases == 80); CHECK(cmp.wins == 80);
}

TEST_CASE("registry: delivery models, training ranges, plan signatures and memory, early exploration of extrapolated routes", "[coo][dispatch][routes]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    routes::ensure_builtin_routes();
    routes::clear_feedback();
    // two routes on a private equation: "fast" is trained on small sizes only (range), "slow" is trusted everywhere; a planner-like "legacy.t" stands for the structure-driven path
    auto mk = [](const char* name, double c, bool legacy) {
        routes::Route r; r.name = name; r.family = "t"; r.native = routes::Format::Dense;
        r.probe = [](const Equation& E, const std::vector<Arg>&, routes::Feat& f) { if (std::string(E.text.data(), E.text_len) != "mq,qn->mn") return false; f.v[routes::feature_id("out_cells")] = 6; f.v[routes::feature_id("out_stored")] = 6; f.v[routes::feature_id("unit")] = 100; return true; };
        r.run = [](const Equation&, const std::vector<Arg>&, routes::Output& o) { o.format = routes::Format::Dense; o.dims = {2, 3}; o.dense = FloatBuf::filled(6, 1.f); return true; };
        r.model = routes::make_model({{"unit", c}}); r.library = {"1", "unit"}; (void)legacy;
        return r;
    };
    routes::register_route(mk("t.fast", 1e-6, false)); routes::register_route(mk("t.slow", 5e-6, false)); routes::register_route(mk("legacy.t.dense", 2e-6, true));
    const Equation* E = compile_equation("mq,qn->mn"); REQUIRE(E != nullptr);
    std::vector<Arg> a(2);
    // 1. no range known: trusted, the cheapest wins
    CHECK(routes::choose(*E, a, routes::Request{}).front().route == routes::parse_route("t.fast"));
    // 2. t.fast was trained on unit in [1, 10]; this query has unit = 100 (x10, slack 4): its prediction is an extrapolation and ranks behind the trusted routes
    routes::set_range("t.fast", "unit", 1, 10);
    auto ranked = routes::choose(*E, a, routes::Request{});
    REQUIRE(ranked.size() >= 3);
    CHECK(ranked.front().route == routes::parse_route("legacy.t.dense"));
    CHECK_FALSE(routes::find_route("t.fast")->range.empty());
    bool saw = false; for (auto& c : ranked) if (c.route == routes::parse_route("t.fast")) { saw = true; CHECK_FALSE(c.reliable); CHECK(c.basis == routes::Basis::Extrapolated); }
    CHECK(saw);
    // 3. the extrapolated route is explored on the 2nd and 3rd call (explore_unreliable = 1), the planner is told to run on the 1st
    const double mw = routes::param("routes.min_work"); routes::set_param("routes.min_work", 0);   // the operands here are empty: no header work to gate on
    const double md = routes::param("routes.min_dflops"); routes::set_param("routes.min_dflops", 0);     // ... nor dense flops: the size tier would send this tiny query to the default path
    const double bc = routes::param("routes.by_class"); routes::set_param("routes.by_class", 0);          // ... and "mq,qn->mn" is the batched class, whose per-class threshold would send it there too
    routes::Request rq; rq.explore_after = 8;
    routes::Output o; routes::RouteInfo ri;
    CHECK_FALSE(routes::run_routed(*E, a, rq, o, &ri));   // call 1: the planner ranks first (the caller runs it)
    CHECK(ri.route == routes::parse_route("legacy.t.dense"));
    CHECK(routes::run_routed(*E, a, rq, o, &ri));          // call 2: t.fast is tried
    CHECK(ri.route == routes::parse_route("t.fast")); CHECK(ri.explored);
    // 4. plan memory: the same plan with renamed indices has the same signature; a different structure is farther
    const Equation* E2 = compile_equation("xy,yz->xz");
    CHECK(routes::plan_signature(*E, a) == routes::plan_signature(*E2, a));
    const Equation* E3 = compile_equation("bxy,byz->bxz"); REQUIRE(E3 != nullptr);
    CHECK(routes::signature_distance(routes::plan_signature(*E, a), routes::plan_signature(*E2, a)) == 0.0);
    CHECK(routes::signature_distance(routes::plan_signature(*E, a), routes::plan_signature(*E3, a)) > 0.0);
    // 5. a similar plan was measured: t.fast is out of range but its neighbour's time is used (basis "neighbour", trusted again)
    routes::clear_feedback();
    routes::clear_memory();
    routes::MemEntry me = routes::make_mem_entry("n1", *E, a, 6, {{routes::parse_route("t.fast"), 5e-5}, {routes::parse_route("t.slow"), 4e-4}, {routes::parse_route("legacy.t.dense"), 1e-4}});
    me.lw = std::log10(1.0 + routes::header_work(a));
    routes::add_memory(me);
    ranked = routes::choose(*E, a, routes::Request{});
    for (auto& c : ranked) if (c.route == routes::parse_route("t.fast")) { CHECK(c.basis == routes::Basis::Neighbour); CHECK(c.reliable); CHECK(std::fabs(c.predicted_ms - 5e-5) < 1e-12); }
    CHECK(ranked.front().route == routes::parse_route("t.fast"));
    // 6. only a far plan: the envelope of ratios to the planner; t.fast never lost (ratio 0.5 <= 1) so it is trusted at the mean ratio x the planner's predicted time
    routes::clear_memory();
    me.sig = "ab,bc,cd->ad|DDD"; me.lw = 30; me.lc = 30; me.ld = -9;   // a very different plan
    routes::add_memory(me);
    ranked = routes::choose(*E, a, routes::Request{});
    for (auto& c : ranked) if (c.route == routes::parse_route("t.fast")) { CHECK(c.basis == routes::Basis::Envelope); CHECK(c.reliable); CHECK(std::fabs(c.ratio_mean - 0.5) < 1e-9); CHECK(std::fabs(c.ratio_max - 0.5) < 1e-9); }
    // a route that sometimes lost stays unreliable
    me.ms[routes::parse_route("t.fast")] = 3e-4; routes::add_memory(me);
    for (auto& c : routes::choose(*E, a, routes::Request{})) if (c.route == routes::parse_route("t.fast")) { CHECK(c.basis == routes::Basis::Envelope); CHECK_FALSE(c.reliable); CHECK(c.ratio_max > 1.0); }
    // 7. delivery model of a (route, want) pair replaces native + conversion; both persist, with the range and the memory
    routes::clear_memory();
    routes::set_into_model("t.slow", routes::Format::Coo, routes::make_model({{"unit", 1e-9}}));
    ranked = routes::choose(*E, a, routes::Request{routes::Format::Coo, "", 8, true});
    for (auto& c : ranked) if (c.route == routes::parse_route("t.slow")) { CHECK(c.conversion_ms == 0.0); CHECK(std::fabs(c.predicted_ms - 1e-7) < 1e-12); }
    routes::add_memory(me);
    const std::string path = "/tmp/logds_models_test2.txt"; std::string why;
    REQUIRE(routes::save_models(path, &why));
    routes::find_route("t.slow")->into.clear(); routes::find_route("t.fast")->range.clear(); routes::clear_memory();
    REQUIRE(routes::load_models(path, &why));
    CHECK(routes::find_route("t.slow")->into.count(routes::Format::Coo) == 1);
    CHECK(routes::find_route("t.fast")->range.size() == 1);
    CHECK(routes::memory_size() == 1);
    routes::clear_memory(); routes::find_route("t.fast")->range.clear(); routes::find_route("t.slow")->into.clear();
    routes::clear_feedback(); routes::set_param("routes.min_work", mw); routes::set_param("routes.min_dflops", md); routes::set_param("routes.by_class", bc);
}
TEST_CASE("tune: delivery rows (want) round-trip through CSV and decision_report uses them", "[coo][dispatch][tune]") {
    using namespace logds::AGREE::coo;
    tune::Table t;
    tune::Row a; a.case_name = "c"; a.route = "x"; a.ms = 1; t.add(a);
    tune::Row b = a; b.want = "dense"; b.ms = 4; t.add(b);
    const std::string path = "/tmp/logds_table_want.csv";
    REQUIRE(t.write_csv(path));
    tune::Table u; REQUIRE(u.read_csv(path));
    REQUIRE(u.rows.size() == 2);
    CHECK(u.rows[0].want == "any"); CHECK(u.rows[1].want == "dense");
    CHECK(u.of_route("x", "dense").size() == 1);
    CHECK(u.wants().size() == 2);
    u.dedupe(); CHECK(u.rows.size() == 2);   // the same (case, route) with another want is not a duplicate
    routes::Format f; CHECK(routes::parse_format("Dense", f)); CHECK(f == routes::Format::Dense); CHECK_FALSE(routes::parse_format("nope", f));
}

TEST_CASE("einsum_auto with the route registry equals the legacy planner (batched, star, outer)", "[coo][dispatch][routes]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::vector<std::int64_t>> d; std::vector<bool> sparse; double dens; };
    const std::vector<C> cases = {
        {"apq,aqz->apz", {{12, 40, 30}, {12, 30, 16}}, {true, false}, 0.002},
        {"apq,aqz->apz", {{6, 9, 7}, {6, 7, 16}}, {true, false}, 0.4},
        {"sbx,sby,sbz->s", {{9, 8, 20}, {9, 8, 30}, {9, 8, 25}}, {true, true, true}, 0.3},
        {"ab,cd->abcd", {{7, 8}, {5, 6}}, {true, true}, 0.2},
    };
    for (const auto& c : cases) {
        std::vector<Coo> S(c.d.size()); std::vector<std::vector<float>> Dn(c.d.size()); std::vector<Arg> a(c.d.size());
        for (std::size_t i = 0; i < c.d.size(); ++i) {
            if (c.sparse[i]) { const Triplets T = make_triplets(c.d[i], c.dens, 0.0, 0.0, 500 + static_cast<unsigned>(i)); S[i] = Coo::from_triplets(c.d[i], T.coords.data(), T.vals.data(), T.vals.size()); a[i].sparse = &S[i]; }
            else { std::size_t n = 1; for (auto x : c.d[i]) n *= x; Dn[i].resize(n); for (std::size_t j = 0; j < n; ++j) Dn[i][j] = 0.03f * static_cast<float>((j * 7) % 13) - 0.1f; a[i].dense = Dn[i].data(); a[i].dense_dims = c.d[i]; }
        }
        AutoOptions off; off.routes = false;
        const NdVec ref = einsum_auto_dense(c.eq, a, nullptr, off);
        PlanInfo pi;
        const NdVec got = einsum_auto_dense(c.eq, a, &pi);
        REQUIRE(got.size() == ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) CHECK(std::fabs(got.values().data()[i] - ref.values().data()[i]) <= 2e-4f * (1.f + std::fabs(ref.values().data()[i])));
        const Coo rc = einsum_auto(c.eq, a, nullptr, off), gc = einsum_auto(c.eq, a);
        std::vector<float> x(ref.size(), 0.f), y(ref.size(), 0.f); rc.to_dense(x.data()); gc.to_dense(y.data());
        for (std::size_t i = 0; i < x.size(); ++i) CHECK(std::fabs(x[i] - y[i]) <= 2e-4f * (1.f + std::fabs(x[i])));
    }
}

TEST_CASE("dense_simd (Highway): count / capped count / compaction equal the scalar loop on every size, density and special value", "[coo][simd]") {
    using namespace logds::AGREE::coo;
    std::mt19937 g(5);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (std::size_t n : {0u, 1u, 3u, 15u, 16u, 17u, 63u, 64u, 65u, 255u, 1000u, 4099u, 100003u}) {
        for (double dens : {0.0, 0.001, 0.05, 0.5, 1.0}) {
            std::vector<float> v(n);
            for (auto& x : v) x = u(g) < dens ? (u(g) - 0.5f) * 8.f : 0.f;
            if (n > 10) { v[3] = -0.f; v[7] = std::numeric_limits<float>::quiet_NaN(); v[n - 1] = std::numeric_limits<float>::denorm_min(); }
            std::vector<std::uint64_t> rk; std::vector<float> rv;
            for (std::size_t i = 0; i < n; ++i) if (v[i] != 0.f) { rk.push_back(i); rv.push_back(v[i]); }
            INFO("n " << n << " density " << dens);
            REQUIRE(dense_simd::count_nonzero(v.data(), n) == rk.size());
            const std::size_t cap = rk.size() / 2;
            const std::size_t c = dense_simd::count_nonzero_capped(v.data(), n, cap);
            CHECK((rk.size() <= cap ? c == rk.size() : c > cap));
            std::vector<std::uint64_t> key(rk.size() + 1); std::vector<float> val(rk.size() + 1);
            REQUIRE(dense_simd::compact(v.data(), n, key.data(), val.data()) == rk.size());
            for (std::size_t i = 0; i < rk.size(); ++i) { CHECK(key[i] == rk[i]); CHECK(std::memcmp(&val[i], &rv[i], sizeof(float)) == 0); }
        }
    }
}

TEST_CASE("every buffer the library allocates is 64-byte aligned (FloatBuf, NdVec, Coo) and padded to whole cache lines", "[simd][aligned]") {
    for (std::size_t n : {1u, 3u, 15u, 16u, 17u, 1000u, 65537u, 300000u}) {
        CHECK(is_aligned(FloatBuf::uninitialised(n).data()));
        CHECK(is_aligned(FloatBuf::zeroed(n).data()));
        CHECK(is_aligned(FloatBuf::filled(n, 1.f).data()));
        const std::vector<float> v(n, 2.f);
        FloatBuf a = FloatBuf::adopt(std::vector<float>(v));   // a plain std::vector is generally NOT aligned: adopt() must copy then
        CHECK(a.aligned()); CHECK(a.size() == n); CHECK(a.data()[n - 1] == 2.f);
        FloatBuf z = FloatBuf::zeroed(n); CHECK(std::all_of(z.data(), z.data() + n, [](float x) { return x == 0.f; }));
    }
    NdVec x({7, 5}, std::vector<float>(35, 1.f)); CHECK(x.values().aligned());
    std::vector<float> d(64 * 40, 0.f); for (std::size_t i = 0; i < d.size(); i += 7) d[i] = 1.f;
    Coo c = Coo::from_dense(d.data(), {64, 40}); CHECK(is_aligned(c.key.data())); CHECK(is_aligned(c.val.data()));
}

TEST_CASE("transposed sparse products route through a permuted view and equal the dense reference (backward forms)", "[coo][routes][canon]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::vector<std::int64_t>> d; std::vector<bool> sparse; double dens; const char* route; };
    const std::vector<C> cases = {
        {"bij,bik->bkj", {{8, 40, 12}, {8, 40, 30}}, {false, true}, 0.01, "batched.mkl.rowsparse"},     // dD = X^T g of the batched product
        {"bij,bik->bkj", {{4, 25, 9}, {4, 25, 17}}, {false, true}, 0.3, "batched.own.rowsparse"},
        {"bik,bij->bkj", {{8, 40, 30}, {8, 40, 12}}, {true, false}, 0.02, "plan.batched.mkl_spmm.dense"},     // sparse first
        {"bh,bi->ih", {{50, 16}, {50, 70}}, {false, true}, 0.01, "plan.ndvec.mkl_spmm.dense"},               // dW = X^T g of a plain product
        {"bh,bi->ih", {{60, 8}, {60, 33}}, {false, true}, 0.2, "plan.ndvec.dense_full.dense"},
    };
    for (const auto& c : cases) {
        std::vector<Coo> S(c.d.size()); std::vector<std::vector<float>> Dn(c.d.size()); std::vector<Arg> a(c.d.size());
        for (std::size_t i = 0; i < c.d.size(); ++i) {
            if (c.sparse[i]) { const Triplets T = make_triplets(c.d[i], c.dens, 0.0, 0.0, 700 + static_cast<unsigned>(i)); S[i] = Coo::from_triplets(c.d[i], T.coords.data(), T.vals.data(), T.vals.size()); a[i].sparse = &S[i]; }
            else { std::size_t n = 1; for (auto x : c.d[i]) n *= x; Dn[i].resize(n); for (std::size_t j = 0; j < n; ++j) Dn[i][j] = 0.03f * static_cast<float>((j * 7) % 13) - 0.1f; a[i].dense = Dn[i].data(); a[i].dense_dims = c.d[i]; }
        }
        const Equation* E = compile_equation(c.eq); REQUIRE(E);
        canon::Result cr; REQUIRE(canon::canonicalise(*E, a, cr));
        for (int pass = 0; pass < 2; ++pass) {   // pass 1: the values change in place (a parameter update): the cached permuted view must follow
            if (pass == 1) for (auto& si : S) for (std::size_t j = 0; j < si.val.size(); ++j) si.val[j] *= -0.5f;
            AutoOptions off; off.routes = false;
            const NdVec ref = einsum_auto_dense(c.eq, a, nullptr, off);
            routes::Request rq; rq.want = routes::Format::Dense; rq.force = c.route; routes::Output o; INFO(c.eq << " via " << c.route << " pass " << pass); routes::RouteInfo ri;
            const bool ran = routes::run_routed(*E, a, rq, o, &ri);
            REQUIRE(ran);
            CHECK(routes::key_perm(ri.route));
            REQUIRE(o.dense.size() == ref.size());
            for (std::size_t i = 0; i < ref.size(); ++i) CHECK(std::fabs(o.dense.data()[i] - ref.values().data()[i]) <= 2e-4f * (1.f + std::fabs(ref.values().data()[i])));
        }
    }
}

TEST_CASE("tspmm routes (L1 workspace, CSC loop inversion) equal the dense reference, including after an in-place value update", "[coo][routes][tspmm]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::vector<std::int64_t>> d; std::vector<bool> sparse; double dens; };
    const std::vector<C> cases = {
        {"bij,bik->bkj", {{8, 40, 12}, {8, 40, 30}}, {false, true}, 0.01},
        {"bij,bik->bkj", {{4, 25, 9}, {4, 25, 17}}, {false, true}, 0.3},
        {"bik,bij->bkj", {{8, 40, 30}, {8, 40, 12}}, {true, false}, 0.02},
        {"bh,bi->ih", {{50, 16}, {50, 70}}, {false, true}, 0.01},
        {"bh,bi->ih", {{61, 37}, {61, 5}}, {false, true}, 0.2},   // N not a multiple of the vector width
        {"bi,bh->ih", {{3, 64}, {3, 130}}, {true, false}, 0.5},
    };
    for (const auto& c : cases) {
        std::vector<Coo> S(c.d.size()); std::vector<std::vector<float>> Dn(c.d.size()); std::vector<Arg> a(c.d.size());
        for (std::size_t i = 0; i < c.d.size(); ++i) {
            if (c.sparse[i]) { const Triplets T = make_triplets(c.d[i], c.dens, 0.0, 0.0, 900 + static_cast<unsigned>(i)); S[i] = Coo::from_triplets(c.d[i], T.coords.data(), T.vals.data(), T.vals.size()); a[i].sparse = &S[i]; }
            else { std::size_t n = 1; for (auto x : c.d[i]) n *= x; Dn[i].resize(n); for (std::size_t j = 0; j < n; ++j) Dn[i][j] = 0.03f * static_cast<float>((j * 7) % 13) - 0.1f; a[i].dense = Dn[i].data(); a[i].dense_dims = c.d[i]; }
        }
        const Equation* E = compile_equation(c.eq); REQUIRE(E);
        for (const char* route : {"tspmm.l1ws.dense", "tspmm.csc.dense"}) for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) for (auto& si : S) for (std::size_t j = 0; j < si.val.size(); ++j) si.val[j] *= -0.5f;   // values change, the pattern is cached
            AutoOptions off; off.routes = false;
            const NdVec ref = einsum_auto_dense(c.eq, a, nullptr, off);
            routes::Request rq; rq.want = routes::Format::Dense; rq.force = route; routes::Output o; INFO(c.eq << " via " << route << " pass " << pass); routes::RouteInfo ri;
            REQUIRE(routes::run_routed(*E, a, rq, o, &ri));
            CHECK(ri.route == routes::parse_route(route));
            REQUIRE(o.dense.size() == ref.size());
            for (std::size_t i = 0; i < ref.size(); ++i) CHECK(std::fabs(o.dense.data()[i] - ref.values().data()[i]) <= 2e-4f * (1.f + std::fabs(ref.values().data()[i])));
        }
    }
}

TEST_CASE("einsum_at_pattern (SDDMM) equals the dense einsum restricted to the stored cells", "[coo][sddmm]") {
    using namespace logds::AGREE::coo;
    struct C { const char* eq; std::vector<std::vector<std::int64_t>> d; std::vector<std::int64_t> pat; double dens; };
    const std::vector<C> cases = {
        {"bn,kn->bk", {{9, 37}, {50, 37}}, {9, 50}, 0.1},              // dX = g D^T : contiguous contracted label -> Highway dot
        {"bn,kn->bk", {{4, 8}, {6, 8}}, {4, 6}, 1.0},                  // full pattern
        {"bh,bk->kh", {{12, 20}, {12, 33}}, {33, 20}, 0.05},           // dP of the memory block: strided contracted label
        {"bij,bjk->bik", {{3, 5, 7}, {3, 7, 4}}, {3, 5, 4}, 0.4},      // batched
        {"bn,kn,n->bk", {{5, 11}, {7, 11}, {11}}, {5, 7}, 0.3},        // three operands: general odometer
        {"ab,cd->abcd", {{3, 4}, {2, 5}}, {3, 4, 2, 5}, 0.2},          // no contracted label
        {"abc,cd->abd", {{2, 3, 6}, {6, 5}}, {2, 3, 5}, 0.5},
        {"bk,hk,ih->bi", {{9, 6}, {5, 6}, {23, 5}}, {9, 23}, 0.2},      // gradient of a chain b i,i h,h k -> b k w.r.t. X: decomposed into T[b,h] = g W2^T, then dot with W1
        {"bk,hk,ih,i->bi", {{4, 3}, {5, 3}, {8, 5}, {8}}, {4, 8}, 0.5}, // four operands
        {"bh,bk,k->kh", {{12, 20}, {12, 33}, {33}}, {33, 20}, 0.1},     // a broadcast factor on the output label
        {"bn,kn->bk", {{700, 8}, {900, 8}}, {700, 900}, 0.02},         // several row panels of the tiled route, short contraction for cellvec
        {"bn,kn->bk", {{40, 19}, {300, 19}}, {40, 300}, 0.3},          // contraction not a multiple of the SIMD width
        {"bn,kn->bk", {{12, 1100}, {9, 1100}}, {12, 9}, 0.4},          // contraction longer than the strip of 512
        {"bn,kn->bk", {{5, 3}, {4, 3}}, {5, 4}, 0.05},                 // fewer cells than lanes
        {"bh,ih->bi", {{1024, 64}, {512, 64}}, {1024, 512}, 0.01},     // dX of a sparse parameter X[B,I] in bi,ih->bh (experiment 3, sparse-parameter suite)
        {"bk,hk,ih,i->bi", {{4, 3}, {5, 3}, {8, 5}, {8}}, {4, 8}, 0.51},   // density 0.51: the 1-D operand is all ones (ones-vector elimination in the new kernels)
    };
    int ci = 0;
    for (const auto& c : cases) {
        std::vector<NdVec> ops;
        for (std::size_t i = 0; i < c.d.size(); ++i) {
            std::size_t n = 1; for (auto x : c.d[i]) n *= static_cast<std::size_t>(x);
            std::vector<float> v(n); for (std::size_t j = 0; j < n; ++j) v[j] = 0.05f * static_cast<float>((j * 7 + i * 3 + static_cast<std::size_t>(ci)) % 17) - 0.4f;
            if (c.dens == 0.51 && c.d[i].size() == 1) std::fill(v.begin(), v.end(), 1.f);
            ops.emplace_back(IntShape(c.d[i].begin(), c.d[i].end()), v);
        }
        const Triplets T = make_triplets(c.pat, c.dens, 0.0, 0.0, 4000 + static_cast<unsigned>(ci));
        const Coo P = Coo::from_triplets(c.pat, T.coords.data(), T.vals.data(), T.vals.size());
        std::size_t cells = 1; for (auto x : c.pat) cells *= static_cast<std::size_t>(x);
        std::vector<float> mask(cells, 0.f); { std::vector<float> ones(P.nnz(), 1.f); Coo M = P; for (auto& x : M.val) x = 1.f; M.to_dense(mask.data()); }
        INFO(c.eq);
        const NdVec ref = NdVec::einsum(c.eq, ops);
        const NdVec got = einsum_at_pattern(c.eq, ops, P);
        REQUIRE(got.size() == cells); REQUIRE(ref.size() == cells);
        for (std::size_t i = 0; i < cells; ++i) CHECK(std::fabs(got.values().data()[i] - ref.values().data()[i] * mask[i]) <= 1e-4f * (1.f + std::fabs(ref.values().data()[i])));
        for (PatKernel k : {PatKernel::Blocked, PatKernel::Tiled, PatKernel::CellVec, PatKernel::ColSorted, PatKernel::Fused, PatKernel::Strip, PatKernel::TileMask}) {   // the new kernels (separate routes) equal the dense reference restricted to the pattern
            const NdVec g2 = einsum_at_pattern_kernel(k, c.eq, ops, P);
            INFO("kernel " << static_cast<int>(k));
            REQUIRE(g2.size() == cells);
            for (std::size_t i = 0; i < cells; ++i) CHECK(std::fabs(g2.values().data()[i] - ref.values().data()[i] * mask[i]) <= 1e-4f * (1.f + std::fabs(ref.values().data()[i])));
            const Coo cc = einsum_at_pattern_compact(k, c.eq, ops, P);   // the compact (Coo) result holds the same cells
            std::vector<float> dd(cells, 0.f); { Coo cp = cc; cp.to_dense(dd.data()); }
            for (std::size_t i = 0; i < cells; ++i) CHECK(std::fabs(dd[i] - ref.values().data()[i] * mask[i]) <= 1e-4f * (1.f + std::fabs(ref.values().data()[i])));
        }
        ++ci;
    }
}

TEST_CASE("sddmm timing (dX = g D^T at the stored cells vs the full dense einsum)", "[.][sddmm_bench]") {
    using namespace logds::AGREE::coo;
    using clk = std::chrono::steady_clock;
    for (std::int64_t n : {2048, 8192, 32768}) for (double dens : {0.001, 0.01, 0.1}) {
        const std::int64_t B = 64, H = 128;
        std::vector<float> gv(B * H), dv(n * H); for (std::size_t i = 0; i < gv.size(); ++i) gv[i] = 0.01f * static_cast<float>(i % 17);
        for (std::size_t i = 0; i < dv.size(); ++i) dv[i] = 0.01f * static_cast<float>(i % 13);
        std::vector<NdVec> ops; ops.emplace_back(IntShape{B, H}, gv); ops.emplace_back(IntShape{n, H}, dv);
        const Triplets T = make_triplets({B, n}, dens, 0.0, 0.0, 77);
        const Coo P = Coo::from_triplets({B, n}, T.coords.data(), T.vals.data(), T.vals.size());
        auto med = [&](auto f) { std::vector<double> t; for (int r = 0; r < 9; ++r) { const auto a = clk::now(); auto o = f(); (void)o; t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count()); } std::sort(t.begin(), t.end()); return t[4]; };
        const double td = med([&] { return NdVec::einsum("bh,nh->bn", ops); });
        const double tp = med([&] { return einsum_at_pattern("bh,nh->bn", ops, P); });
        std::printf("n=%6lld dens=%.3f nnz=%7zu  dense %.3f ms   pattern %.3f ms   x%.1f\n", static_cast<long long>(n), dens, P.nnz(), td, tp, td / tp);
    }
}

TEST_CASE("sddmm chain timing (dX of bi,ih,hk->bk at the stored cells vs the full dense einsum)", "[.][sddmm_bench2]") {
    using namespace logds::AGREE::coo;
    using clk = std::chrono::steady_clock;
    for (std::int64_t n : {2048, 8192, 32768}) for (double dens : {0.001, 0.01, 0.1}) {
        const std::int64_t B = 64, H = 64, K = 32;
        auto mk = [&](IntShape s) { std::size_t m = 1; for (auto x : s) m *= x; std::vector<float> v(m); for (std::size_t i = 0; i < m; ++i) v[i] = 0.01f * static_cast<float>(i % 13); return NdVec(s, v); };
        std::vector<NdVec> ops{mk({B, K}), mk({H, K}), mk({n, H})};
        const Triplets T = make_triplets({B, n}, dens, 0.0, 0.0, 78);
        const Coo P = Coo::from_triplets({B, n}, T.coords.data(), T.vals.data(), T.vals.size());
        auto med = [&](auto f) { std::vector<double> t; for (int r = 0; r < 7; ++r) { const auto a = clk::now(); auto o = f(); (void)o; t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count()); } std::sort(t.begin(), t.end()); return t[3]; };
        const double td = med([&] { return NdVec::einsum("bk,hk,ih->bi", ops); });
        const double tp = med([&] { return einsum_at_pattern("bk,hk,ih->bi", ops, P); });
        std::printf("n=%6lld dens=%.3f nnz=%7zu  dense %.3f ms   pattern %.3f ms   x%.1f\n", static_cast<long long>(n), dens, P.nnz(), td, tp, td / tp);
    }
}

TEST_CASE("pattern requests: the SDDMM route and the masked full routes deliver the same cells, and choose ranks them", "[coo][routes][sddmm]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    struct C { const char* eq; std::vector<std::vector<std::int64_t>> d; std::vector<std::int64_t> pat; double dens; };
    const std::vector<C> cases = {
        {"bn,kn->bk", {{9, 37}, {50, 37}}, {9, 50}, 0.1},
        {"bh,bk->kh", {{12, 20}, {12, 33}}, {33, 20}, 0.05},
        {"bk,hk,ih->bi", {{9, 6}, {5, 6}, {23, 5}}, {9, 23}, 0.2},
    };
    int ci = 0;
    for (const auto& c : cases) {
        std::vector<std::vector<float>> Dn(c.d.size()); std::vector<Arg> a(c.d.size()); std::vector<NdVec> ops;
        for (std::size_t i = 0; i < c.d.size(); ++i) {
            std::size_t n = 1; for (auto x : c.d[i]) n *= static_cast<std::size_t>(x);
            Dn[i].resize(n); for (std::size_t j = 0; j < n; ++j) Dn[i][j] = 0.05f * static_cast<float>((j * 7 + i * 3 + static_cast<std::size_t>(ci)) % 17) - 0.4f;
            a[i].dense = Dn[i].data(); a[i].dense_dims = c.d[i]; ops.emplace_back(IntShape(c.d[i].begin(), c.d[i].end()), Dn[i]);
        }
        const Triplets T = make_triplets(c.pat, c.dens, 0.0, 0.0, 5000 + static_cast<unsigned>(ci));
        const Coo P = Coo::from_triplets(c.pat, T.coords.data(), T.vals.data(), T.vals.size());
        std::size_t cells = 1; for (auto x : c.pat) cells *= static_cast<std::size_t>(x);
        std::vector<float> mask(cells, 0.f); { Coo M = P; for (auto& x : M.val) x = 1.f; M.to_dense(mask.data()); }
        const NdVec full = NdVec::einsum(c.eq, ops);
        const Equation* E = compile_equation(c.eq); REQUIRE(E);
        for (const char* route : {"sddmm.pattern.dense", "plan.ndvec.dense_full.dense", "plan.ndvec.gemm.dense", "ndvec.einsum"}) {
            routes::Request rq; rq.want = routes::Format::Dense; rq.force = route; rq.out_pattern = &P; rq.phase = 1;
            routes::Output o; routes::RouteInfo ri; INFO(c.eq << " via " << route);
            if (!routes::run_routed(*E, a, rq, o, &ri)) continue;   // a route that does not take this equation is skipped
            CHECK(ri.route == routes::parse_route(route));
            REQUIRE(o.dense.size() == cells);
            for (std::size_t i = 0; i < cells; ++i) CHECK(std::fabs(o.dense.data()[i] - full.values().data()[i] * mask[i]) <= 1e-4f * (1.f + std::fabs(full.values().data()[i])));
        }
        routes::Request rq; rq.want = routes::Format::Dense; rq.out_pattern = &P;
        const auto ranked = routes::choose(*E, a, rq);
        bool has = false; for (const auto& k : ranked) has |= k.route == routes::parse_route("sddmm.pattern.dense");
        CHECK(has);                                         // offered whenever the request carries a pattern
        routes::Request nop; nop.want = routes::Format::Dense;
        for (const auto& k : routes::choose(*E, a, nop)) CHECK(k.route != routes::parse_route("sddmm.pattern.dense"));   // and never otherwise
        ++ci;
    }
}

TEST_CASE("one sparse operand bound twice in a multiway equation (merged memory block)", "[coo][twice]") {
    using namespace logds::AGREE::coo;
    const std::vector<std::int64_t> pd{16384, 64};
    const Triplets T = make_triplets(pd, 0.02, 0.0, 0.0, 77);
    const Coo P = Coo::from_triplets(pd, T.coords.data(), T.vals.data(), T.vals.size());
    std::vector<float> dp(16384 * 64, 0.f); P.to_dense(dp.data());
    std::vector<float> g(32 * 64); for (std::size_t i = 0; i < g.size(); ++i) g[i] = 0.1f * static_cast<float>(i % 11) - 0.3f;
    for (const char* eq : {"ba,ka,kh->bh", "bh,kh,kh->bh"}) {
        INFO(eq);
        std::vector<NdVec> ops{NdVec(IntShape{32, 64}, g), NdVec(IntShape{16384, 64}, dp), NdVec(IntShape{16384, 64}, dp)};
        const NdVec ref = NdVec::einsum(eq, ops);
        std::vector<Arg> args(3);
        args[0].dense = g.data(); args[0].dense_dims = {32, 64};
        for (int k = 1; k < 3; ++k) { args[k].sparse = &P; args[k].twin = dp.data(); }   // the SAME Coo bound to two operands
        const NdVec got = einsum_auto_dense(eq, args);
        REQUIRE(got.size() == ref.size());
        for (std::size_t i = 0; i < got.size(); ++i) CHECK(std::fabs(got.values().data()[i] - ref.values().data()[i]) <= 1e-3f * (1.f + std::fabs(ref.values().data()[i])));
    }
}

TEST_CASE("dense 3-operand dP timing (legacy NdVec::einsum vs pairwise)", "[.][dp3_bench]") {
    using namespace logds::AGREE;
    auto mk = [](std::vector<std::int64_t> d) { std::size_t n = 1; for (auto x : d) n *= static_cast<std::size_t>(x); std::vector<float> v(n); for (std::size_t j = 0; j < n; ++j) v[j] = 0.01f * static_cast<float>(j % 13); return NdVec(IntShape(d.begin(), d.end()), v); };
    const NdVec g = mk({32, 64}), a = mk({32, 64}), P = mk({16384, 64});
    auto t = [&](auto&& f) { f(); double best = 1e9; for (int i = 0; i < 5; ++i) { auto t0 = std::chrono::steady_clock::now(); f(); best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); } return best; };
    std::printf("3-op einsum bh,ba,kh->ka: %.3f ms\n", t([&] { auto r = NdVec::einsum("bh,ba,kh->ka", {g, a, P}); (void)r; }));
    std::printf("pairwise (bh,ba->ha ; ha,kh->ka): %.3f ms\n", t([&] { auto T = NdVec::einsum("bh,ba->ha", {g, a}); auto r = NdVec::einsum("ha,kh->ka", {T, P}); (void)r; }));
}

TEST_CASE("tune::measure with rep_rows: one row per repetition (ms, rep_idx in run order), the session on every row; without it one median row", "[coo][tune][reps]") {
    using namespace logds::AGREE::coo;
    const std::vector<std::int64_t> ad{40, 40};
    const Triplets T = make_triplets(ad, 0.1, 0.0, 0.0, 5);
    const Coo A = Coo::from_triplets(ad, T.coords.data(), T.vals.data(), T.vals.size());
    std::vector<float> B(40 * 8, 0.5f);
    tune::TuneCase tc; tc.name = "t"; tc.group = "g"; tc.equation = "ab,bc->ac";
    Arg a0; a0.sparse = &A; tc.args.push_back(a0);
    Arg a1; a1.dense = B.data(); a1.dense_dims = {40, 8}; tc.args.push_back(a1);
    tune::MeasureOptions one; one.reps = 4; one.session = 3;
    tune::Table t1; tune::measure({tc}, one, t1);
    tune::MeasureOptions many = one; many.rep_rows = true;
    tune::Table t4; tune::measure({tc}, many, t4);
    REQUIRE(!t1.rows.empty());
    std::map<std::string, int> n1, n4; std::map<std::string, std::set<int>> idx;
    for (const auto& r : t1.rows) { if (r.status == "ok") ++n1[r.route + "|" + r.want]; CHECK(r.feat.at("session") == 3.0); CHECK(r.feat.at("rep_idx") == 0.0); CHECK(r.feat.count("ms_q25") == 0); }
    for (const auto& r : t4.rows) { if (r.status != "ok") continue; ++n4[r.route + "|" + r.want]; idx[r.route + "|" + r.want].insert(static_cast<int>(r.feat.at("rep_idx"))); CHECK(r.feat.at("session") == 3.0); CHECK(r.ms > 0); }
    for (const auto& [k, c] : n1) CHECK(c == 1);
    int repeated = 0; for (const auto& [k, c] : n4) { CHECK(c >= 1); if (c == 4) { ++repeated; CHECK(idx[k] == std::set<int>({0, 1, 2, 3})); } }
    CHECK(repeated > 0);
}

TEST_CASE("tune::measure re-binds operands (all S/D assignments, fresh/pinned) and records the structural features", "[coo][tune][bind]") {
    using namespace logds::AGREE::coo;
    const std::vector<std::int64_t> ad{40, 40};
    const Triplets T = make_triplets(ad, 0.1, 0.0, 0.0, 5);
    const Coo A = Coo::from_triplets(ad, T.coords.data(), T.vals.data(), T.vals.size());
    std::vector<float> B(40 * 8, 0.5f);
    tune::TuneCase tc; tc.name = "t"; tc.group = "g"; tc.equation = "ab,bc->ac";
    Arg a0; a0.sparse = &A; tc.args.push_back(a0);
    Arg a1; a1.dense = B.data(); a1.dense_dims = {40, 8}; tc.args.push_back(a1);
    tune::MeasureOptions mo; mo.reps = 1; mo.binds = {{"all", true}, {"native", false}};
    tune::Table t; tune::measure({tc}, mo, t);
    std::set<std::string> names; for (const auto& r : t.rows) names.insert(r.case_name);
    for (const char* n : {"t@DD.fresh", "t@DS.fresh", "t@SD.fresh", "t@SS.fresh", "t"}) CHECK(names.count(n) == 1);
    bool saw_fresh_cost = false;
    for (const auto& r : t.rows) {
        REQUIRE(r.feat.count("nsp")); REQUIRE(r.feat.count("pin")); REQUIRE(r.feat.count("bwd"));
        if (r.case_name == "t@DD.fresh") { CHECK(r.feat.at("nsp") == 0.0); CHECK(r.feat.at("pin") == 0.0); if (r.feat.at("bind_ms") > 0) saw_fresh_cost = true; }
        if (r.case_name == "t") { CHECK(r.feat.at("pin") == 1.0); CHECK(r.feat.at("bind_ms") == 0.0); }
    }
    CHECK(saw_fresh_cost);   // the sparse operand was densified: the conversion has a measured cost
}

TEST_CASE("every registered route documents itself and has a cost model", "[coo][routes][meta]") {
    using namespace logds::AGREE::coo::routes;
    ensure_builtin_routes();
    const std::set<std::string> builtin_families{"batched", "tspmm", "sddmm", "ndvec", "stream", "star", "outer", "chain", "spgemm"};   // other tests register ad-hoc routes in the same process
    std::size_t checked = 0;
    for (const std::string& n : route_names()) {
        const Route* r = find_route(n); REQUIRE(r);
        if (!builtin_families.count(r->family)) continue;
        ++checked;
        INFO(n);
        CHECK(!r->meta.summary.empty()); CHECK(!r->meta.inputs.empty()); CHECK(!r->meta.time.empty()); CHECK(!r->meta.space.empty());
        CHECK(!r->meta.sources.empty()); CHECK(!r->library.empty()); CHECK(!r->model.terms.empty()); CHECK(!r->family.empty());
        for (const auto& s : r->meta.sources) { CHECK(!s.kind.empty()); CHECK(!s.cite.empty()); }
    }
    CHECK(checked >= 100);
}

// every algorithm that publishes itself (AutoRegisterAlgorithm, no central list) is a route, declares a witness query, and runs correctly on it (checked against a brute-force dense einsum)
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
TEST_CASE("every self-registered algorithm is a route and correct on its witness", "[coo][routes][coverage]") {
    namespace R = logds::AGREE::coo::routes;
    R::ensure_builtin_routes();
    std::set<std::string> names;
    for (const auto& e : R::algorithm_entries()) {
        INFO(e.name); CHECK(names.insert(std::string(e.name)).second);   // names are unique
        const R::Route* r = R::find_route(std::string(e.name)); REQUIRE(r != nullptr); CHECK(r->family == e.family); CHECK(!r->meta.witness_eq.empty()); CHECK(e.taken); CHECK(r->id == R::alg_id(e.name)); const R::Route* by_id = R::find_route_by_id(r->id); REQUIRE(by_id != nullptr); CHECK(by_id->name == e.name);
    }
    // the reverse: a route of a built-in family that is neither a planner route nor registered by an algorithm
    for (const std::string& n : R::route_names()) {
        if (n.rfind("legacy.", 0) == 0 || n.rfind("plan.", 0) == 0) continue;
        const R::Route* r = R::find_route(n); bool builtin = false; for (std::size_t i = 0; i + 1 < R::algo::kFamilies.size(); ++i) if (R::algo::kFamilies[i] == r->family) builtin = true;
        if (builtin) { INFO(n); CHECK(names.count(n) == 1); }
    }
    int ran = 0;
    for (const auto& w : logds::AGREE::coo::tune::run_witnesses()) {
        if (w.route.rfind("plan.", 0) == 0 && (w.status == "declined" || w.status == "rejected")) continue;   // a forced planner strategy may not apply to the family's smallest query
        if (w.status == "no_witness" && names.count(w.route) == 0) continue;   // a route another test registered (no algorithm behind it)
        INFO(w.route << " " << w.status << " " << w.note << " err=" << w.err);
        CHECK(w.status == "ok"); ++ran;
    }
    CHECK(ran >= 100);
}

// the machine constants come from one configuration file: parse, round trip through calibrate_machine, and a models file can neither carry them nor override them
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/catch_approx.hpp>
#include "logds/AGREE/hw/machine.hpp"
TEST_CASE("machine constants: configuration file", "[coo][machine]") {
    namespace M = logds::AGREE::coo::machine;
    M::Machine m; REQUIRE(M::parse_text("# c\nparam hp4_us 3.5\nparam llc_cells 1e6 # x\nparam other 9\n", m));
    CHECK(m.hp4_us == 3.5); CHECK(m.llc_cells == 1e6); CHECK(m.hp2_us == M::Machine().hp2_us);
    CHECK(!M::parse_text("nothing here\n", m));
    const std::string path = "/tmp/logds_machine_test.conf"; std::remove(path.c_str());
    std::string note; const M::Machine c = M::calibrate_machine(path, &note);
    CHECK(c.hp4_us > 0); CHECK(c.hp2_us > 0); CHECK(c.llc_cells > 0);
    M::Machine back; REQUIRE(M::load(path, back)); CHECK_THAT(back.hp4_us, Catch::Matchers::WithinRel(c.hp4_us, 1e-4)); CHECK_THAT(back.hp2_us, Catch::Matchers::WithinRel(c.hp2_us, 1e-4));
    CHECK(M::is_machine_param("hp4_us")); CHECK(!M::is_machine_param("conv.dense_to_coo_cell"));
    std::remove(path.c_str());
}

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/case_features.hpp"
TEST_CASE("case features: exact, route-independent, the numbers the table and the route tree share", "[coo][routes][casefeat]") {
    using namespace logds::AGREE::coo;
    routes::ensure_builtin_routes();
    const Equation* E = compile_equation("bij,bjk->bik");
    REQUIRE(E != nullptr);
    const std::vector<float> Sd = {1, 0, 0, 2,  0, 0, 3, 0,  0, 0, 0, 0,   0, 4, 0, 0,  0, 0, 0, 0,  5, 0, 6, 0};   // 6 non-zeros; live (b,i) rows: (0,0) (0,1) (1,0) (1,2)
    Coo S = Coo::from_dense(Sd.data(), Dims{2, 3, 4});
    std::vector<float> D(2 * 4 * 5, 1.f);
    std::vector<Arg> a(2); a[0].sparse = &S; a[1].dense = D.data(); a[1].dense_dims = {2, 4, 5};
    const routes::CaseFeatures f = routes::case_features(*E, a, true);
    CHECK(f.at("nnz").v == 6);  CHECK(f.at("nnz").avail == 3);
    CHECK(f.at("nA").v == 6);   CHECK(f.at("nA").avail == 3);
    CHECK(f.at("nB").v == 40);  CHECK(f.at("nB").avail == 2);      // a dense operand is scanned: not free at load
    CHECK(f.at("cA").v == 24);  CHECK(f.at("cB").v == 40);
    CHECK(f.at("out_cells").v == 2 * 3 * 5);
    CHECK(f.at("N").v == 5);    CHECK(f.at("nnzN").v == 30);
    CHECK(f.at("live.real").v == 4);  CHECK(f.at("live.real").avail == 2);
    CHECK(f.at("q.nops").v == 2); CHECK(f.at("q.ncontr").v == 1); CHECK(f.at("q.nbatch").v == 1);
    CHECK(f.at("pat_nnz").v == 0); CHECK(f.at("opat").v == 0);
    // without the data passes only what is free at load remains
    const routes::CaseFeatures g = routes::case_features(*E, a, false);
    CHECK(g.count("live.real") == 0); CHECK(g.count("nB") == 0); CHECK(g.at("nA").v == 6);
    // every name the tree reads is produced (or is deliberately absent for this query)
    for (const std::string& n : routes::tree_feature_names()) if (n != "pat_work.real") CHECK(f.count(n) == 1);
}
TEST_CASE("case features: the operand layout tells the two gradients of an outer product apart (array form == map form)", "[coo][routes][casefeat]") {
    using namespace logds::AGREE::coo;
    routes::ensure_builtin_routes();
    // forward ab,cd->abcd with a (2,3) and a (4,5) operand: the gradient of operand 0 is abcd,cd->ab, of operand 1 abcd,ab->cd. Every aggregated count is the same when the shapes are equal; here the layout differs.
    std::vector<float> G(2 * 3 * 4 * 5, 1.f), X(4 * 5, 1.f), Y(2 * 3, 1.f);
    const std::vector<float> Sd = {1, 0, 0, 0, 2,  0, 0, 0, 0, 0,  0, 3, 0, 0, 0,  0, 0, 0, 0, 0};
    Coo S = Coo::from_dense(Sd.data(), Dims{4, 5});
    auto feats = [&](const char* eq, std::vector<Arg> a) {
        const Equation* E = compile_equation(eq); REQUIRE(E != nullptr);
        const routes::CaseFeatures m = routes::case_features(*E, a, false); routes::CaseFeatArr arr; REQUIRE(routes::case_features_fast(*E, a, false, arr));
        for (int i = routes::kQS0; i <= routes::kQBig; ++i) { REQUIRE(arr.has(i)); REQUIRE(m.count(routes::case_feature_name(i)) == 1); CHECK(m.at(routes::case_feature_name(i)).v == arr.v[i]); CHECK(m.at(routes::case_feature_name(i)).avail == 3); }
        return m; };
    std::vector<Arg> a0(2); a0[0].dense = G.data(); a0[0].dense_dims = {2, 3, 4, 5}; a0[1].sparse = &S;
    const auto f0 = feats("abcd,cd->ab", a0);
    CHECK(f0.at("q.s0").v == 0); CHECK(f0.at("q.s1").v == 1); CHECK(f0.at("q.z0").v == 120); CHECK(f0.at("q.z1").v == 3);
    CHECK(f0.at("q.nc0").v == 2); CHECK(f0.at("q.cl0").v == 0); CHECK(f0.at("q.ct0").v == 2); CHECK(f0.at("q.in0").v == 20); CHECK(f0.at("q.ord0").v == 1);
    CHECK(f0.at("q.nc1").v == 2); CHECK(f0.at("q.cl1").v == 2); CHECK(f0.at("q.ct1").v == 2); CHECK(f0.at("q.in1").v == 20);
    CHECK(f0.at("q.s2").v == 0); CHECK(f0.at("q.z2").v == 0); CHECK(f0.at("q.in2").v == 0); CHECK(f0.at("q.c2").v == 0); CHECK(f0.at("q.big").v == 0);
    std::vector<Arg> a1(2); a1[0].dense = G.data(); a1[0].dense_dims = {2, 3, 4, 5}; a1[1].dense = Y.data(); a1[1].dense_dims = {2, 3};
    const auto f1 = feats("abcd,ab->cd", a1);
    CHECK(f1.at("q.cl0").v == 2); CHECK(f1.at("q.ct0").v == 0); CHECK(f1.at("q.in0").v == 1); CHECK(f1.at("q.s1").v == 0); CHECK(f1.at("q.z1").v == 6);
    // kept labels out of the output's order, a third operand, the largest operand not first
    std::vector<float> A(3 * 2, 1.f), B(2 * 4, 1.f), C(4 * 5 * 6, 1.f);
    std::vector<Arg> a2(3); a2[0].dense = A.data(); a2[0].dense_dims = {3, 2}; a2[1].dense = B.data(); a2[1].dense_dims = {2, 4}; a2[2].dense = C.data(); a2[2].dense_dims = {4, 5, 6};
    const auto f2 = feats("ji,ik,klm->jml", a2);
    CHECK(f2.at("q.ord0").v == 1); CHECK(f2.at("q.ord2").v == 0); CHECK(f2.at("q.c2").v == 120); CHECK(f2.at("q.big").v == 2);
    CHECK(f2.at("q.nc2").v == 1); CHECK(f2.at("q.cl2").v == 1); CHECK(f2.at("q.ct2").v == 0); CHECK(f2.at("q.ct0").v == 1); CHECK(f2.at("q.in0").v == 2);
    (void)X;
}
TEST_CASE("route tree in choose: the leaf's class costs rank the candidates; off by param; unknown candidates rank behind", "[coo][routes][tree]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    routes::ensure_builtin_routes();
    routes::Route r; r.name = "tt.fast"; r.family = "test"; r.native = routes::Format::Dense;
    r.probe = [](const Equation& E, const std::vector<Arg>&, routes::Feat& f) { if (std::string(E.text.data(), E.text_len) != "zr,rw->zw") return false; f.v[routes::feature_id("out_cells")] = 6; f.v[routes::feature_id("unit")] = 1e6; return true; };
    r.run = [](const Equation&, const std::vector<Arg>&, routes::Output& o) { o.format = routes::Format::Dense; o.dims = {2, 3}; o.dense = FloatBuf::filled(6, 1.f); return true; };
    r.model = routes::make_model({{"unit", 1e-9}}); r.library = {"1", "unit"};
    routes::register_route(r);
    routes::Route r2 = r; r2.name = "tt.slow"; r2.model = routes::make_model({{"unit", 1e-12}});   // the cost model prefers tt.slow
    routes::register_route(r2);
    routes::Route r3 = r; r3.name = "tt.unknown"; r3.model = routes::make_model({{"unit", 1e-15}});   // the cost model prefers it most, the tree has never seen it
    routes::register_route(r3);
    const Equation* E = compile_equation("zr,rw->zw");
    REQUIRE(E != nullptr);
    std::vector<Arg> a(2);
    const auto without = routes::choose(*E, a, routes::Request{});
    REQUIRE(!without.empty());
    CHECK(without.front().route == routes::parse_route("tt.unknown"));
    // a one-leaf tree that knows tt.fast (cost 1) and tt.slow (cost 3)
    auto tree = std::make_shared<meta::RouteTree>();
    tree->features = {"nnz", "want"}; tree->classes = {"tt.fast", "tt.slow"};
    tree->deserialize("features nnz want\nclasses tt.fast tt.slow\nL 10 1 3\n");
    routes::set_route_tree(tree);
    auto with = routes::choose(*E, a, routes::Request{});
    REQUIRE(with.size() >= 3);
    std::size_t pf = 99, ps = 99, pu = 99; for (std::size_t i = 0; i < with.size(); ++i) { if (with[i].route == routes::parse_route("tt.fast")) pf = i; if (with[i].route == routes::parse_route("tt.slow")) ps = i; if (with[i].route == routes::parse_route("tt.unknown")) pu = i; }
    CHECK(pf < ps);                  // the tree's ranking, against the cost model's
    CHECK(pf < pu);                  // a route the tree has never seen ranks behind the ones it knows
    CHECK(with[pf].basis == routes::Basis::Tree);
    routes::set_param("routes.tree", 0.0);
    CHECK(routes::choose(*E, a, routes::Request{}).front().route == routes::parse_route("tt.unknown"));   // switched off: the cost models decide again
    routes::set_param("routes.tree", 1.0);
    routes::set_route_tree(nullptr);
    CHECK(routes::choose(*E, a, routes::Request{}).front().route == routes::parse_route("tt.unknown"));
}

TEST_CASE("applicability gate: the probes are compiled into a mask once per structural signature; a masked-out route is not probed", "[coo][routes][gate]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    routes::ensure_builtin_routes();
    static std::atomic<int> calls_yes{0}, calls_no{0};
    calls_yes = 0; calls_no = 0;
    routes::Route y; y.name = "gt.yes"; y.family = "test"; y.native = routes::Format::Dense;
    y.probe = [](const Equation& E, const std::vector<Arg>&, routes::Feat& f) { ++calls_yes; if (std::string(E.text.data(), E.text_len) != "gq,qh->gh") return false; f.v[routes::feature_id("out_cells")] = 6; f.v[routes::feature_id("unit")] = 1e6; return true; };
    y.run = [](const Equation&, const std::vector<Arg>&, routes::Output& o) { o.format = routes::Format::Dense; o.dims = {2, 3}; o.dense = FloatBuf::filled(6, 1.f); return true; };
    y.model = routes::make_model({{"unit", 1e-9}}); y.library = {"1", "unit"};
    routes::register_route(y);
    routes::Route n = y; n.name = "gt.no"; n.probe = [](const Equation&, const std::vector<Arg>&, routes::Feat&) { ++calls_no; return false; };
    routes::register_route(n);
    const Equation* E = compile_equation("gq,qh->gh");
    const Equation* E2 = compile_equation("xa,ay->xy");   // the same structure with other labels: the same signature
    REQUIRE(E != nullptr); REQUIRE(E2 != nullptr);
    std::vector<Arg> a(2);
    const auto app = routes::applicable_routes(*E, a, routes::Request{});
    CHECK(std::find(app.begin(), app.end(), "gt.yes") != app.end());
    CHECK(std::find(app.begin(), app.end(), "gt.no") == app.end());
    const int no_after_build = calls_no;
    for (int i = 0; i < 5; ++i) (void)routes::choose(*E, a, routes::Request{});
    CHECK(calls_no == no_after_build);          // the mask says "no": the probe of gt.no is never called again
    routes::set_param("routes.gate", 0.0);
    (void)routes::choose(*E, a, routes::Request{});
    CHECK(calls_no > no_after_build);           // gate off: every route is probed again
    routes::set_param("routes.gate", 1.0);
    // the same structure with other labels shares the mask (the key is the canonical equation) ...
    const auto app2 = routes::applicable_routes(*E2, a, routes::Request{});
    CHECK(std::find(app2.begin(), app2.end(), "gt.yes") != app2.end());
    // ... and an operand the probes see differently (a dense buffer present) is another signature
    std::vector<float> buf(4, 1.f); std::vector<Arg> b(2); b[0].dense = buf.data(); b[0].dense_dims = {2, 2}; b[1].dense = buf.data(); b[1].dense_dims = {2, 2};
    const int before = calls_no; (void)routes::applicable_routes(*E, b, routes::Request{});
    CHECK(calls_no > before);
}

TEST_CASE("size tier: below routes.min_dflops the registry is not consulted (the default path runs); 0 switches it off", "[coo][routes][tier]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    routes::ensure_builtin_routes();
    routes::Route r; r.name = "st.yes"; r.family = "test"; r.native = routes::Format::Dense;
    r.probe = [](const Equation& E, const std::vector<Arg>&, routes::Feat& f) { if (std::string(E.text.data(), E.text_len) != "tq,qs->ts") return false; f.v[routes::feature_id("out_cells")] = 6; f.v[routes::feature_id("unit")] = 1e6; return true; };
    r.run = [](const Equation&, const std::vector<Arg>&, routes::Output& o) { o.format = routes::Format::Dense; o.dims = {2, 3}; o.dense = FloatBuf::filled(6, 1.f); return true; };
    r.model = routes::make_model({{"unit", 1e-9}}); r.library = {"1", "unit"};
    routes::register_route(r);
    const Equation* E = compile_equation("tq,qs->ts"); REQUIRE(E != nullptr);
    std::vector<float> A(4 * 4, 1.f); std::vector<Arg> a(2); for (auto& x : a) { x.dense = A.data(); x.dense_dims = {4, 4}; }   // 4*4*4 = 64 dense flops
    routes::set_param("routes.min_work", 0.0);
    routes::Request rq; rq.want = routes::Format::Dense; rq.allow_specialised = true; routes::Output o;
    const double saved_tier = routes::param("routes.min_dflops"), saved_bc = routes::param("routes.by_class");
    routes::set_param("routes.by_class", 0.0);   // "tq,qs->ts" is a class without a fitted threshold anyway: the scalar tier
    routes::set_param("routes.min_dflops", 0.0);
    CHECK(routes::run_routed(*E, a, rq, o));                       // tier off: the registry runs
    routes::set_param("routes.min_dflops", 1e7);
    CHECK_FALSE(routes::run_routed(*E, a, rq, o));                 // 64 flops < 1e7: the default path
    rq.force = "st.yes";
    CHECK(routes::run_routed(*E, a, rq, o));                       // a forced route is never skipped
    routes::set_param("routes.min_dflops", saved_tier); routes::set_param("routes.by_class", saved_bc); routes::set_param("routes.min_work", 3e5);
}

TEST_CASE("machine file: routes.min_dflops is read, stored in place and never taken from a models file", "[coo][machine][tier]") {
    using namespace logds::AGREE::coo;
    machine::Machine m; CHECK(machine::parse_text("param llc_cells 1e6\nparam routes.min_dflops 2.5e6\n", m)); CHECK(m.min_dflops == 2.5e6); CHECK(m.llc_cells == 1e6);
    const std::string path = (std::filesystem::temp_directory_path() / "logds_machine_tier_test.conf").string();
    { std::ofstream f(path); f << "# comment\nparam llc_cells 1e6\nparam hp4_us 2\n"; }
    REQUIRE(machine::store(path, "routes.min_dflops", 4e6));            // added
    REQUIRE(machine::store(path, "routes.min_dflops", 8e6));            // replaced, the other lines kept
    machine::Machine r; REQUIRE(machine::load(path, r)); CHECK(r.min_dflops == 8e6); CHECK(r.llc_cells == 1e6); CHECK(r.hp4_us == 2.0);
    std::ifstream in(path); std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()); CHECK(all.find("# comment") != std::string::npos);
    std::size_t n = 0; for (std::size_t p = all.find("routes.min_dflops"); p != std::string::npos; p = all.find("routes.min_dflops", p + 1)) ++n; CHECK(n == 1);
    CHECK(machine::is_machine_param("routes.min_dflops"));
    std::filesystem::remove(path);
}

TEST_CASE("expert stack: file format, forest rule (float cast, <=), key mapping, constants", "[coo][experts]") {
    using namespace logds::AGREE::coo::routes::experts;
    const std::string path = (std::filesystem::temp_directory_path() / "logds_experts_test.txt").string();
    {   // expert a|0: two trees on feature 0 (split at 0.5 / 1.5), ok forest constant; expert b|1: constant time, constant ok = 0
        std::ofstream f(path);
        f << "experts 1\nfeatures x y\nexpert a|0 10\ntime 2\ntree 3\n0 0.5 1 2 0\n-1 0 -1 -1 1\n-1 0 -1 -1 3\ntree 3\n0 1.5 1 2 0\n-1 0 -1 -1 2\n-1 0 -1 -1 6\nokconst 1\n"
          << "expert b|1 4\nconsttime 2.5\nokconst 0\n";
    }
    Model m; REQUIRE(m.load(path) == LoadError::Ok); CHECK(m.features.size() == 2);
    const Expert* a = m.find("a|0"); REQUIRE(a != nullptr); CHECK(a->rows == 10);
    double mean, sd; float x[2] = {0.4f, 0};
    a->time.predict(x, mean, sd); CHECK(mean == Catch::Approx(1.5)); CHECK(sd == Catch::Approx(0.5));      // leaves 1 and 2
    x[0] = 1.0f; a->time.predict(x, mean, sd); CHECK(mean == Catch::Approx(2.5));                           // leaves 3 and 2
    x[0] = 2.0f; a->time.predict(x, mean, sd); CHECK(mean == Catch::Approx(4.5)); CHECK(sd == Catch::Approx(1.5));
    x[0] = 0.5f; a->time.predict(x, mean, sd); CHECK(mean == Catch::Approx(1.5));                           // x <= thr goes left
    const Expert* b = m.find("b|1"); REQUIRE(b != nullptr); CHECK(b->has_const_time); CHECK(b->const_time == 2.5); CHECK(b->okconst == 0);
    CHECK(m.find("c|0") == nullptr);
    CHECK(expert_key("legacy.ndvec.dense", 0) == "ndvec|0"); CHECK(expert_key("plan.batched.join.coo", 1) == "batched.join|1");
    { std::ofstream f(path); f << "not an experts file\n"; }
    Model bad; CHECK(bad.load(path) == LoadError::NotExperts); CHECK(Model{}.load(path + ".missing") == LoadError::CannotOpen);
    std::filesystem::remove(path);
}

TEST_CASE("student: file format, normalisation, SiLU layers and route lookup", "[coo][experts][student]") {
    using namespace logds::AGREE::coo::routes::experts;
    const std::string path = (std::filesystem::temp_directory_path() / "logds_student_test.txt").string();
    {   // 1 feature -> hidden 1 -> 2 routes; mu 0, sd 1; layer 1: w=1 b=0; layer 2: weights {2},{-1}, bias {0, 0.5}; the last layer has no activation
        std::ofstream f(path);
        f << "student 1\nfeatures x\nmu 0\nsd 1\ntau 0.3\nroutes 2\nr.a@1\nr.b@1\nlayer 1 1\n1\n0\nlayer 1 2\n2\n-1\n0 0.5\n";
    }
    { std::ofstream f(path, std::ios::app); }
    Student s;
    // two-layer file is a loadable student only when the last layer width equals the route count (1 hidden layer here: in 1 -> 1 (SiLU) -> 2)
    // the file above has the layers "1 1" and "1 2": a hidden SiLU layer then the output layer
    REQUIRE(s.load(path) == LoadError::Ok); CHECK(s.routes.size() == 2); CHECK(s.find("r.b@1") == 1); CHECK(s.find("zzz") == -1);
    const double x = std::exp(1.0) - 1.0;                       // sign*log1p|x| = 1 -> hidden = silu(1)
    std::vector<float> sc; s.scores(&x, sc); REQUIRE(sc.size() == 2);
    const double h = 1.0 / (1.0 + std::exp(-1.0));
    CHECK(sc[0] == Catch::Approx(2 * h).margin(1e-5)); CHECK(sc[1] == Catch::Approx(-h + 0.5).margin(1e-5));
    { std::ofstream f(path); f << "student 1\nfeatures x\nmu 0\nsd 1\ntau 0.3\nroutes 3\na@1\nb@1\nc@1\nlayer 1 2\n1\n1\n0 0\n"; }
    Student bad; CHECK(bad.load(path) == LoadError::OutputWidth);       // the output width 2 is not the route count 3
    std::filesystem::remove(path);
}

TEST_CASE("expert / student keys are numbers: ids, bit packing, sorted tables", "[coo][experts][keys]") {
    using namespace logds::AGREE::coo::routes;
    static_assert(experts::id52("batched.mkl.rowsparse") == alg_id("batched.mkl.rowsparse"));
    const auto k0 = experts::expert_id(experts::id52("ndvec"), 0), k1 = experts::expert_id(experts::id52("ndvec"), 1);
    CHECK(k0 != k1); CHECK((k1 >> 1) == experts::id52("ndvec")); CHECK((k1 & 1) == 1);
    CHECK(experts::expert_family_id("legacy.ndvec.dense") == experts::id52("ndvec")); CHECK(experts::expert_family_id("plan.batched.join.coo") == experts::id52("batched.join"));
    CHECK(experts::student_id(alg_id("x"), 1) != experts::student_id(alg_id("x"), 8)); CHECK((experts::student_id(alg_id("x"), 8) & ((1ULL << 52) - 1)) == alg_id("x"));
    ensure_builtin_routes();
    for (const auto& n : route_names()) { const Route* r = find_route(n); REQUIRE(r != nullptr); CHECK(r->xfam == experts::expert_family_id(n)); CHECK(r->legacy == (n.rfind("legacy.", 0) == 0)); }
}

TEST_CASE("decision model singleton: one owner, init once, a failed load keeps the held model, clear removes", "[coo][experts][singleton]") {
    using namespace logds::AGREE::coo::routes::experts;
    DecisionModel& dm = DecisionModel::instance();
    CHECK(&dm == &DecisionModel::instance());
    const Model* e0 = dm.experts(); const Student* s0 = dm.student();      // whatever the process had loaded (env): restored at the end is not possible, so remember and only compare
    const auto dir = std::filesystem::temp_directory_path();
    const std::string ep = (dir / "logds_dm_experts.txt").string(), sp = (dir / "logds_dm_student.txt").string();
    { std::ofstream f(ep); f << "experts 1\nfeatures x\nexpert a|0 4\nconsttime 1\nokconst 1\n"; }
    { std::ofstream f(sp); f << "student 1\nfeatures x\nmu 0\nsd 1\ntau 0.3\nroutes 1\nr@1\nlayer 1 1\n1\n0\n"; }
    REQUIRE(dm.init(ep, sp) == LoadError::Ok);
    REQUIRE(dm.experts() != nullptr); REQUIRE(dm.student() != nullptr);
    CHECK(dm.experts()->find("a|0") != nullptr); CHECK(dm.student()->routes.size() == 1);
    const Model* held = dm.experts();
    CHECK(dm.init(ep + ".missing", sp) == LoadError::CannotOpen);           // nothing installed on an error
    CHECK(dm.experts() == held);
    CHECK(dm.load_student(ep) == LoadError::NotStudent); CHECK(dm.student() != nullptr);
    dm.clear_student(); CHECK(dm.student() == nullptr); CHECK(dm.experts() == held);
    dm.clear_experts(); CHECK(dm.experts() == nullptr);
    std::filesystem::remove(ep); std::filesystem::remove(sp);
    (void)e0; (void)s0;
}

TEST_CASE("route keys: parse_route / route_name round trip, threads, permuted variant, legacy flag", "[coo][routes][key]") {
    using namespace logds::AGREE::coo::routes;
    ensure_builtin_routes();
    const RouteKey a = parse_route("legacy.ndvec.dense"), b = parse_route("legacy.ndvec.dense@4"), c = parse_route("legacy.ndvec.dense@4@perm");
    CHECK(a != 0); CHECK(key_id(a) == alg_id("legacy.ndvec.dense")); CHECK(key_id(a) == key_id(b)); CHECK(key_id(b) == key_id(c));
    CHECK(key_threads(a) == 1); CHECK(key_threads(b) == 4); CHECK_FALSE(key_perm(b)); CHECK(key_perm(c));
    CHECK(key_base(c) == a);
    CHECK(route_name(a) == "legacy.ndvec.dense"); CHECK(route_name(b) == "legacy.ndvec.dense@4"); CHECK(route_name(c) == "legacy.ndvec.dense@4@perm"); CHECK(route_name(a, true) == "legacy.ndvec.dense@1");
    CHECK(parse_route("") == 0); CHECK(route_name(0).empty());
    CHECK(route_is_legacy(a)); CHECK_FALSE(route_is_legacy(parse_route("plan.ndvec.gemm.dense")));
    CHECK(route_name(make_route_key(alg_id("no.such.route"))).rfind("?", 0) == 0);          // an id no route has
    CHECK(make_route_key(key_id(a), 1) == experts::student_id(key_id(a), 1));                // the student's keys are route keys
    CHECK(std::string(to_string(Basis::Expert)) == "expert");
}

TEST_CASE("bench: outer.dense on a reused result buffer (hidden, timing only)", "[.bench_outer]") {
    using namespace logds::AGREE::coo;
    const Dims da{10, 10, 10, 10};
    const Triplets Ta = make_triplets(da, 0.2, 0.0, 0.0, 11), Tb = make_triplets(da, 0.2, 0.0, 0.0, 12);
    Coo A = Coo::from_triplets(da, Ta.coords.data(), Ta.vals.data(), Ta.vals.size()), B = Coo::from_triplets(da, Tb.coords.data(), Tb.vals.data(), Tb.vals.size());
    std::vector<Arg> a(2); a[0].sparse = &A; a[1].sparse = &B;
    const Equation* E = compile_equation("abcd,efgh->abcdefgh");
    REQUIRE(E != nullptr);
    auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    Dims od; double fresh = 0, reuse = 1e30;
    { FloatBuf f; const double t0 = now(); REQUIRE(einsum_outer_dense(*E, a, f, od)); fresh = now() - t0; }
    FloatBuf f; REQUIRE(einsum_outer_dense(*E, a, f, od));
    for (int r = 0; r < 10; ++r) { const double t0 = now(); REQUIRE(einsum_outer_dense(*E, a, f, od)); reuse = std::min(reuse, now() - t0); }
    std::printf("outer.dense 400 MB: fresh buffer %.1f ms | reused buffer (best of 10) %.1f ms\n", fresh, reuse);
    for (const char* route : {"outer.dense", "legacy.outer.dense", "plan.outer.gemm.dense", "plan.outer.chain_fused.dense"}) {   // through the router: fresh Output per call vs one Output kept between calls (seeded)
        routes::Request rq; rq.want = routes::Format::Dense; rq.force = route;
        double tf = 1e30, tr = 1e30;
        for (int r = 0; r < 4; ++r) { routes::Output o; const double t0 = now(); if (!routes::run_routed(*E, a, rq, o)) { tf = -1; break; } tf = std::min(tf, now() - t0); }
        routes::Output keep; if (tf >= 0 && routes::run_routed(*E, a, rq, keep)) for (int r = 0; r < 6; ++r) { const double t0 = now(); routes::run_routed(*E, a, rq, keep); tr = std::min(tr, now() - t0); }
        std::printf("  via router %-30s fresh Output %8.1f ms | kept Output %8.1f ms\n", route, tf, tr);
    }
}

TEST_CASE("destination reuse: a seeded dense buffer is rewritten in place when unshared, never when held (tape), and gives the same values", "[coo][routes][reuse]") {
    using namespace logds::AGREE::coo;
    const Dims da{14, 14}, db{12, 12};
    const Triplets Ta = make_triplets(da, 0.3, 0.0, 0.0, 21), Tb = make_triplets(db, 0.4, 0.0, 0.0, 22);
    Coo A = Coo::from_triplets(da, Ta.coords.data(), Ta.vals.data(), Ta.vals.size()), B = Coo::from_triplets(db, Tb.coords.data(), Tb.vals.data(), Tb.vals.size());
    std::vector<Arg> a(2); a[0].sparse = &A; a[1].sparse = &B;
    const Equation* E = compile_equation("ab,cd->abcd");
    REQUIRE(E != nullptr);
    for (const char* route : {"outer.dense", "legacy.outer.dense"}) {
        INFO(route);
        routes::Request rq; rq.want = routes::Format::Dense; rq.force = route;
        routes::Output o; REQUIRE(routes::run_routed(*E, a, rq, o));
        const std::vector<float> ref(o.dense.data(), o.dense.data() + o.dense.size());
        const float* p = o.dense.data();
        REQUIRE(routes::run_routed(*E, a, rq, o));                         // seeded, unshared: in place
        if (std::string(route) == "outer.dense") CHECK(o.dense.data() == p);   // the write-once kernel reuses; the planner routes allocate their own (the _into copy path measured slower)
        for (std::size_t i = 0; i < ref.size(); ++i) REQUIRE(o.dense.data()[i] == ref[i]);
        FloatBuf held = o.dense;                                          // a handle the tape would keep: must stay untouched
        REQUIRE(routes::run_routed(*E, a, rq, o));
        CHECK(o.dense.data() != held.data());
        for (std::size_t i = 0; i < ref.size(); ++i) { REQUIRE(held.data()[i] == ref[i]); REQUIRE(o.dense.data()[i] == ref[i]); }
        routes::Request bw = rq; bw.phase = 1;                            // backward: the seed is dropped, the result is still right
        routes::Output ob; REQUIRE(routes::run_routed(*E, a, rq, ob));
        REQUIRE(routes::run_routed(*E, a, bw, ob));
        for (std::size_t i = 0; i < ref.size(); ++i) REQUIRE(ob.dense.data()[i] == ref[i]);
    }
    FloatBuf scratch; AutoOptions opt;
    NdVec r1 = einsum_auto_dense_reuse(*E, a, scratch, nullptr, opt);
    const std::vector<float> v1(r1.values().begin(), r1.values().end());
    NdVec r2 = einsum_auto_dense_reuse(*E, a, scratch, nullptr, opt);        // r1 still alive: shares scratch, so r2 gets another buffer and r1 is intact
    for (std::size_t i = 0; i < v1.size(); ++i) { REQUIRE(r1.values()[i] == v1[i]); REQUIRE(r2.values()[i] == v1[i]); }
}

TEST_CASE("chainsp: one sparse operand x dense operands equals the dense reference for every plan (dense-first and each sparse-first), also after the pattern was re-stored", "[coo][chainsp]") {
    using namespace logds::AGREE::coo;
    struct C { const char* eq; int si; std::vector<std::vector<std::int64_t>> d; double dens; };
    const std::vector<C> cases = {
        {"bk,bi,hk->ih", 1, {{40, 7}, {40, 30}, {9, 7}}, 0.1},              // dW1 of the chain X W1 W2
        {"bk,bi,ih->hk", 1, {{40, 7}, {40, 30}, {30, 9}}, 0.1},             // dW2
        {"bi,ih,hk->bk", 0, {{40, 30}, {30, 9}, {9, 7}}, 0.1},              // the forward chain
        {"bi,ih,hk->bk", 0, {{40, 30}, {30, 9}, {9, 7}}, 0.9},              // dense-ish sparse operand
        {"ab,bc,cd->ad", 1, {{6, 11}, {11, 13}, {13, 5}}, 0.2},             // the sparse operand in the middle
        {"sbx,sby,sbz->s", 0, {{4, 6, 8}, {4, 6, 5}, {4, 6, 3}}, 0.2},    // star: a label of the sparse operand that is summed only there
        {"bik,bkj,jl->bil", 0, {{3, 10, 12}, {3, 12, 5}, {5, 4}}, 0.15},   // batched label shared and kept
        {"bi,ih,hk,kl->bl", 0, {{20, 15}, {15, 6}, {6, 7}, {7, 3}}, 0.1},  // four operands
    };
    int ci = 0;
    for (const auto& c : cases) {
        std::vector<NdVec> ops; std::vector<std::vector<float>> store(c.d.size());
        for (std::size_t i = 0; i < c.d.size(); ++i) {
            std::size_t n = 1; for (auto x : c.d[i]) n *= static_cast<std::size_t>(x);
            store[i].resize(n);
            for (std::size_t j = 0; j < n; ++j) { const bool z = static_cast<int>(i) == c.si && ((j * 2654435761u + static_cast<unsigned>(ci) * 97u) % 1000) >= static_cast<unsigned>(c.dens * 1000); store[i][j] = z ? 0.f : 0.05f * static_cast<float>((j * 7 + i * 3 + static_cast<std::size_t>(ci)) % 17) - 0.4f; }
            ops.emplace_back(IntShape(c.d[i].begin(), c.d[i].end()), store[i]);
        }
        const NdVec ref = NdVec::einsum_reference(c.eq, ops);
        auto S = std::make_shared<Coo>(Coo::from_dense(store[static_cast<std::size_t>(c.si)].data(), Dims(c.d[static_cast<std::size_t>(c.si)].begin(), c.d[static_cast<std::size_t>(c.si)].end())));
        for (int reordered = 0; reordered < 2; ++reordered) {
            if (reordered) { std::vector<int> o(S->dims.size()); for (std::size_t a = 0; a < o.size(); ++a) o[a] = static_cast<int>(o.size() - 1 - a); S->reorder(o); }
            std::vector<Arg> args(c.d.size());
            for (std::size_t i = 0; i < c.d.size(); ++i) { if (static_cast<int>(i) == c.si) args[i].sparse = S.get(); else { args[i].dense = store[i].data(); args[i].dense_dims = Dims(c.d[i].begin(), c.d[i].end()); } }
            chainsp::Plan pl; REQUIRE(chainsp::plan(c.eq, args, pl));
            for (int first = -1; first < static_cast<int>(c.d.size()); ++first) {
                if (first == c.si) continue;
                chainsp::Plan q = pl; q.first = first; FloatBuf out;
                INFO(c.eq << " first=" << first << " reordered=" << reordered);
                REQUIRE(chainsp::run(c.eq, args, q, out));
                REQUIRE(out.size() == ref.size());
                for (std::size_t i = 0; i < ref.size(); ++i) CHECK(std::fabs(out.data()[i] - ref.values().data()[i]) <= 1e-4f * (1.f + std::fabs(ref.values().data()[i])));
            }
        }
        ++ci;
    }
}

// Not run by default: the planner's join estimate against the measured time for the same contraction written with the dense-only label leading (b h, k h -> b k: strided inner loop) and trailing
// (h b, k h -> k b: contiguous inner loop). Used to calibrate the estimate (tests/ ... [.plan_layout]).
TEST_CASE("planner join estimate vs measured time by operand layout", "[.plan_layout]") {
    using namespace logds::AGREE::coo;
    memory::set_budget_for_test(0);
    const std::int64_t K = 16384, H = 128, B = std::getenv("LOGDS_PLAN_B") ? std::atoll(std::getenv("LOGDS_PLAN_B")) : 128;
    for (const char* eq : {"bh,kh->bk", "hb,kh->kb", "bh,kh->kb", "hb,kh->bk"}) {
        const bool xb_first = eq[0] == 'b';
        Dims dp{K, H}, dx = xb_first ? Dims{B, H} : Dims{H, B};
        const Triplets TP = make_triplets(dp, 0.02, 0.0, 0.0, 5), TX = make_triplets(dx, 1.0, 0.0, 0.0, 6);
        Coo P = Coo::from_triplets(dp, TP.coords.data(), TP.vals.data(), TP.vals.size());
        std::vector<Arg> args(2); args[0].dense = TX.dense.data(); args[0].dense_dims = dx; args[1].sparse = &P;
        for (Strategy st : {Strategy::SparseJoin, Strategy::MklSpmm, Strategy::DenseFull}) {
            AutoOptions o; o.routes = false; o.force = static_cast<int>(st); PlanInfo pi;
            try {
                (void)einsum_auto_dense(eq, args, &pi, o);   // warm
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 3; ++r) (void)einsum_auto_dense(eq, args, &pi, o);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3;
                std::printf("PLAN %-10s %-11s measured=%8.3f ms   est_sparse=%7.3f ms est_dense=%7.3f ms\n", eq, strategy_name(st), ms, pi.est_sparse_ns * 1e-6, pi.est_dense_ns * 1e-6);
            } catch (const std::exception& e) { std::printf("PLAN %-10s %-11s n/a (%s)\n", eq, strategy_name(st), e.what()); }
        }
    }
}
