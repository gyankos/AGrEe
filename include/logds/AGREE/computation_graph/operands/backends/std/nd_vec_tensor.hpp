// nd_vec.hpp - NdVec: a rank-agnostic dense tensor on std::vector<float>. It is the "intermediate
// class" that gives plain stdlib the dimension-independent interface that NumCpp / libTorch already
// have. Template helpers (broadcast / map / reduce) stay in the header, everything else is in
// src/backends/nd_vec.cpp.
#pragma once
#include <array>
#include <limits>
#include <string_view>
#include <vector>

#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/float_buf.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"

namespace logds::AGREE {
namespace coo { struct Equation; }   // the compiled einsum (ForeSum/equation/equation.hpp)

class NdVec {
public:
    NdVec() = default;
    explicit NdVec(IntShape shape, float fill = 0.f) : shape_(std::move(shape)), v_(FloatBuf::filled(element_count(shape_), fill)) {}
    NdVec(IntShape shape, std::vector<float> data);
    // shares the buffer (copy on write): reshape / squeeze / expand_dims and every external handle are free
    NdVec(IntShape shape, FloatBuf buf) : shape_(std::move(shape)), v_(std::move(buf)) {}
    // uninitialised result of the given shape (the caller overwrites every element)
    static NdVec uninitialised(IntShape shape) { const auto n = element_count(shape); return NdVec(std::move(shape), FloatBuf::uninitialised(n)); }

    const IntShape& shape() const { return shape_; }
    std::size_t rank() const { return shape_.size(); }
    std::size_t size() const { return v_.size(); }
    // the storage handle: const access never copies, mutable access (data(), operator[], begin()) copies first if the buffer is shared
    FloatBuf& values() { return v_; }
    const FloatBuf& values() const { return v_; }

    // ---- broadcasting machinery (up to 3 operands) ----
    struct Bcast {
        IntShape out;
        std::vector<std::vector<std::int64_t>> strides;

        static Bcast make(std::initializer_list<const IntShape*> shapes);

        template <class F>
        void each(F&& f) const {
            const std::size_t r = out.size();
            const std::size_t nops = strides.size();
            const std::size_t total = element_count(out);
            std::vector<std::int64_t> idx(r, 0);
            std::array<std::int64_t, 3> off{0, 0, 0};
            for (std::size_t n = 0; n < total; ++n) {
                f(n, off[0], off[1], off[2]);
                for (std::size_t k = r; k-- > 0;) {
                    ++idx[k];
                    for (std::size_t j = 0; j < nops; ++j) off[j] += strides[j][k];
                    if (idx[k] < out[k]) break;
                    for (std::size_t j = 0; j < nops; ++j) off[j] -= strides[j][k] * out[k];
                    idx[k] = 0;
                }
            }
        }
    };

    template <class F>
    static NdVec zip(const NdVec& a, const NdVec& b, F&& f) {
        if (a.shape_ == b.shape_) {
            NdVec o = uninitialised(a.shape_);
            float* po = o.v_.data();
            const float *pa = a.v_.data(), *pb = b.v_.data();
            kernels::for_each_index(a.v_.size(), [&](std::size_t i) { po[i] = f(pa[i], pb[i]); });
            return o;
        }
        // one operand carries the full result shape: copy it and apply the other one with the fast broadcast patterns
        if (broadcasts_into(b.shape_, a.shape_)) {
            NdVec o(a);  // shares a's buffer; the first write below copies it
            if (kernels::binary_inplace(o.v_.data(), o.shape_, b.v_.data(), b.shape_, f)) return o;
        } else if (broadcasts_into(a.shape_, b.shape_)) {
            NdVec o(b);
            if (kernels::binary_inplace(o.v_.data(), o.shape_, a.v_.data(), a.shape_, f, /*swap=*/true)) return o;
        }
        auto bc = Bcast::make({&a.shape_, &b.shape_});
        NdVec o = uninitialised(bc.out);
        float* po = o.v_.data();
        const float *pa = a.v_.data(), *pb = b.v_.data();
        bc.each([&](std::size_t n, std::int64_t ia, std::int64_t ib, std::int64_t) { po[n] = f(pa[ia], pb[ib]); });
        return o;
    }
    template <class F>
    static NdVec zip3(const NdVec& c, const NdVec& a, const NdVec& b, F&& f) {
        auto bc = Bcast::make({&c.shape_, &a.shape_, &b.shape_});
        NdVec o = uninitialised(bc.out);
        float* po = o.v_.data();
        const float *pc = c.v_.data(), *pa = a.v_.data(), *pb = b.v_.data();
        bc.each([&](std::size_t n, std::int64_t ic, std::int64_t ia, std::int64_t ib) { po[n] = f(pc[ic], pa[ia], pb[ib]); });
        return o;
    }
    template <class F>
    NdVec map(F&& f) const {
        NdVec o = uninitialised(shape_);
        float* po = o.v_.data();
        const float* pv = v_.data();
        kernels::for_each_index(v_.size(), [&](std::size_t i) { po[i] = f(pv[i]); });
        return o;
    }
    template <class F>
    NdVec reduce(int axis, bool keepdims, float init, F&& f) const {
        axis = normalize_axis(axis, static_cast<int>(rank()));
        const int r = static_cast<int>(rank());
        std::size_t outer = 1, inner = 1;
        for (int k = 0; k < axis; ++k) outer *= shape_[k];
        for (int k = axis + 1; k < r; ++k) inner *= shape_[k];
        const std::size_t len = shape_[axis];
        IntShape os = shape_;
        if (keepdims) os[axis] = 1;
        else os.erase(os.begin() + axis);
        NdVec o = uninitialised(os);
        float* po = o.v_.data();
        const float* pv = v_.data();
        for (std::size_t a = 0; a < outer; ++a)
            for (std::size_t i = 0; i < inner; ++i) {
                float acc = init;
                for (std::size_t k = 0; k < len; ++k) acc = f(acc, pv[(a * len + k) * inner + i]);
                po[a * inner + i] = acc;
            }
        return o;
    }

    // ---- non-template operations (nd_vec.cpp) ----
    static NdVec matmul(const NdVec& a, const NdVec& b);
    // out = op(a) . op(b) + beta * out through kernels::sgemm; `out` is re-shaped (and zero-filled) when it does not fit
    static void gemm(NdVec& out, const NdVec& a, const NdVec& b, bool ta, bool tb, float beta);
    NdVec transposed() const;
    NdVec permuted(const std::vector<int>& axes) const;
    NdVec sliced(int dim, std::int64_t start, std::int64_t end) const;
    NdVec squeezed(int axis) const;
    NdVec expanded(int axis) const;
    NdVec reshaped(IntShape new_shape) const;  // one -1 is inferred
    static NdVec stacked(const std::vector<NdVec>& xs, int axis);
    static NdVec concatenated(const std::vector<NdVec>& xs, int axis);
    NdVec one_hot(std::int64_t depth) const;
    NdVec gather_nd(const NdVec& indices) const;
    // zeros(like.shape) with `updates` scatter-added at `indices` (np.add.at semantics)
    static NdVec scatter_add_nd(const NdVec& like, const NdVec& indices, const NdVec& updates);
    // Reference einsum: ONE loop nest over every label (output labels first, then the contracted ones alphabetically), the contributions of an
    // output element arriving in that order. Slow (no GEMM, no sparsity) but the definition the other paths are checked against.
    static NdVec einsum_reference(std::string_view equation, const std::vector<NdVec>& operands);
    // Planned einsum (backends/einsum_exec.cpp): pairwise contractions through GEMM in the order of the join planner, or - when the measured
    // density and the cost model say so - a sort-merge multiway join over Compressed Sparse Fibers. `sparse_candidates` is a bit mask of the
    // operands that may be sparsified (the JIT clears the bits of operands it knows to be dense); the default allows every operand.
    static NdVec einsum(std::string_view equation, const std::vector<NdVec>& operands, std::uint32_t sparse_candidates = ~0u);
    // The compiled form: no text is parsed or compared; the dense program cache is keyed by the equation's numeric structure hash and the shapes.
    static NdVec einsum(const coo::Equation& equation, const std::vector<NdVec>& operands, std::uint32_t sparse_candidates = ~0u);
    struct EinsumReport {  // what the last einsum() of this thread did (tests, benchmarks)
        const char* path = "reference";   // "reference" | "dense" | "sparse"
        const char* strategy = "reference"; // "dense" | "multiway" (one CSF join over all operands) | "factorised" (pairwise tree, dense or CSF per step)
        double dense_ns = 0, sparse_ns = 0, factorised_ns = 0; // cost-model estimates
        std::size_t visits = 0;           // join nodes visited by the sparse path
        int sparse_operands = 0;
        bool occupancy_used = false;      // the cost model used the measured marginal occupancy sketch (clustering-aware)
    };
    static const EinsumReport& last_einsum_report();
    // Cost-model access (backends/einsum_exec.cpp) for callers that already KNOW the densities (the COO dispatcher): no data is touched.
    // `sparse_mask[k]` = operand k would be iterated as a sparse tree (its density is density[k]); the others are dense. All times are model
    // estimates in ns. With `coo` the conversion term scales with nnz (the sorted COO is the tree's source) instead of the dense element count.
    struct EinsumCost {
        double dense_ns = 0;        // pairwise GEMM plan on dense operands
        double sparse_ns = 0;       // one multiway CSF join per connected component (1e300 when no operand is sparse)
        double factorised_ns = 0;   // pairwise tree, each step dense or CSF (1e300 when not applicable)
        double dense_peak_elems = 0;// elements alive at once in the dense plan: every operand densified + the largest intermediate + the output
        double out_elems = 1;
        double out_cells = 0;       // output cells the sparse path writes (expected number with a non-empty join)
        double sparse_numel = 0;    // elements of the operands that would be densified (sparse_mask) -- the zero-fill of a densify
        double sparse_nnz = 0;      // their non-zeros -- the scatter of a densify
    };
    static EinsumCost estimate_einsum_cost(const coo::Equation& equation, const std::vector<IntShape>& shapes, const std::vector<double>& density, const std::vector<bool>& sparse_mask, bool coo, const std::vector<bool>& indexed = {});
    static EinsumCost estimate_einsum_cost(std::string_view equation, const std::vector<IntShape>& shapes, const std::vector<double>& density, const std::vector<bool>& sparse_mask, bool coo, const std::vector<bool>& indexed = {});  // indexed[k]: operand k's CSF index is already built (its conversion costs nothing)
    // mac, copy, scan, node_sparse, node_dense, inner, seek, term (ns). Linear in these, which is how they are fitted to measurements.
    static std::vector<double> einsum_cost_constants();
    static void set_einsum_cost_constants(const std::vector<double>& c);
    // price of the dense route's pairwise sgemm nodes (same formula as the standalone GEMM route); the dispatcher pushes its DispatchConstants here before estimating
    static void set_dense_gemm_model(double call_ns, double mac_ns, double kn_ns, double mn_ns, double ridge_n, double naive_ns, double perm_ns, double alloc_ns, double alloc_far_ns, double llc_cells, double node_model);
    static void set_dense_program(bool on);   // compiled, cached dense program for calls without sparse candidates (default on)
    // work counters of the dense plan {calls, mac, kn, mn, naive, perm, alloc, alloc_far} for the calibration probe
    static std::vector<double> dense_work_features(std::string_view equation, const std::vector<IntShape>& shapes);
    // "auto" | "dense" | "sparse" | "reference" (process-wide; the default comes from LOGDS_EINSUM). For tests and benchmarks.
    static void set_einsum_mode(const char* mode);

private:
    IntShape shape_;
    FloatBuf v_;
};

}  // namespace logds::AGREE
