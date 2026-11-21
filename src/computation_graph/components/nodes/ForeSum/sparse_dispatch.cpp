#include "logds/AGREE/sync.hpp"
#include <atomic>
#include <deque>
#include <functional>
#include <numeric>
#include <cstdio>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/hw/machine_profile.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/chainsp/fused_chain.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/spgemm/spgemm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"

#include <array>
#include <algorithm>
#include <chrono>
#include <bit>
#include <cmath>
#include <span>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <set>
#include <stdexcept>

#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"

namespace logds::AGREE::coo {
// Ingest statistics are consulted only for operands with at least dispatch_constants().stats_min_nnz non-zeros (the whole join takes microseconds below that).
// LOGDS_STATS_MIN=<n> overrides (a huge value switches the statistics off).
std::size_t stats_min_nnz() {
    static const char* e = std::getenv("LOGDS_STATS_MIN");
    return e ? static_cast<std::size_t>(std::strtoull(e, nullptr, 10)) : static_cast<std::size_t>(dispatch_constants().stats_min_nnz);
}

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
constexpr double kInf = 1e300;

using Label = std::uint8_t;   // a label is the Equation's id (first appearance), never a char
using Ext = std::array<std::int64_t, kEqMaxLabels>;   // extent by label id
struct Op {
    LabSeq lab;                    // label ids of the (parent) equation, in axis order
    const Coo* sp = nullptr;       // sparse operand (borrowed or own.get())
    std::unique_ptr<Coo> own;
    const float* dn = nullptr;     // dense operand (borrowed or own_dn)
    std::vector<float> own_dn;
    Dims dims;
    bool is_sparse() const { return sp != nullptr; }
};
inline bool same_labels(const LabSeq& x, const LabSeq& y) { return x.n == y.n && std::equal(x.v.begin(), x.v.begin() + x.n, y.v.begin()); }

// key -> coordinates of the ORIGINAL axes (keys are packed over the level order of the tensor)
struct Dec {
    int r = 0;
    std::int64_t ld[csf::kMaxDepth];
    int axis[csf::kMaxDepth];
    explicit Dec(const Coo& c) {
        r = static_cast<int>(c.dims.size());
        const std::vector<int> o = c.order();
        for (int l = 0; l < r; ++l) { axis[l] = o.empty() ? l : o[static_cast<std::size_t>(l)]; ld[l] = c.dims[static_cast<std::size_t>(axis[l])]; }
    }
    void operator()(std::uint64_t k, std::int64_t* co) const {
        for (int l = r; l-- > 0;) { const auto d = static_cast<std::uint64_t>(ld[l]); co[axis[l]] = static_cast<std::int64_t>(k % d); k /= d; }
    }
};

// Kept coordinates of one label (ascending). ident = all of [0, E).
struct Kept {
    std::int64_t E = 0;
    bool ident = true;
    std::vector<std::int32_t> list;   // new -> old
    std::vector<std::int32_t> inv;    // old -> new (-1 = pruned)
    std::int64_t size() const { return ident ? E : static_cast<std::int64_t>(list.size()); }
    std::int64_t old_of(std::int64_t n) const { return ident ? n : list[static_cast<std::size_t>(n)]; }
    std::int64_t new_of(std::int64_t o) const { return ident ? o : inv[static_cast<std::size_t>(o)]; }
};

using KeptTab = std::array<Kept, kEqMaxLabels>;   // by label id

std::vector<IntShape> shapes_of(const std::vector<Op>& ops, const Ext& ext) {
    std::vector<IntShape> sh;
    for (auto& o : ops) { IntShape s; for (int q = 0; q < o.lab.n; ++q) s.push_back(ext[o.lab.v[static_cast<std::size_t>(q)]]); sh.push_back(std::move(s)); }
    return sh;
}

// ---- private-label pre-reduction -----------------------------------------------------------------------------------------------------------
// sparse: one-operand join; dense: double accumulation. Returns true when the operand shrank.
bool prereduce_op(Op& o, const LabSeq& keep, const Equation& red) {   // red: the one-operand equation lab -> keep (derived once, at the plan)
    if (same_labels(keep, o.lab) || keep.n == 0) return false;
    Dims nd;
    for (std::size_t a = 0; a < static_cast<std::size_t>(o.lab.n); ++a) if (keep.has(o.lab.v[a])) nd.push_back(o.dims[a]);
    if (o.sp) {
        Arg a;
        a.sparse = o.sp;
        o.own = std::make_unique<Coo>(einsum(red, {a}));
        o.sp = o.own.get();
    } else {
        std::vector<std::int64_t> dstride(static_cast<std::size_t>(o.lab.n), 0);
        std::int64_t s = 1;
        for (std::size_t a = static_cast<std::size_t>(o.lab.n); a-- > 0;) {
            // destination stride follows the order of `keep` (== the order of the kept labels in o.lab)
            if (keep.has(o.lab.v[a])) { dstride[a] = s; s *= o.dims[a]; }
        }
        std::vector<double> acc(static_cast<std::size_t>(s), 0.0);
        std::vector<std::int64_t> ix(static_cast<std::size_t>(o.lab.n), 0);
        std::int64_t dst = 0;
        std::uint64_t N = 1;
        for (auto d : o.dims) N *= static_cast<std::uint64_t>(d);
        for (std::uint64_t f = 0; f < N; ++f) {
            acc[static_cast<std::size_t>(dst)] += o.dn[f];
            for (std::size_t a = static_cast<std::size_t>(o.lab.n); a-- > 0;) {
                ++ix[a]; dst += dstride[a];
                if (ix[a] < o.dims[a]) break;
                dst -= dstride[a] * o.dims[a]; ix[a] = 0;
            }
        }
        o.own_dn.assign(acc.begin(), acc.end());
        o.dn = o.own_dn.data();
    }
    o.lab = keep;
    o.dims = nd;
    return true;
}

// ---- the dense engine -----------------------------------------------------------------------------------------------------------------------
struct DenseRun {
    const std::vector<Op>& ops;
    const LabSeq& out;
    const KeptTab& kept;
    const Equation& eq;       // the dense contraction (derived when the operands were pre-reduced)
    int tile = -1;            // label id of the tiled label, -1 = no tiling
    std::int64_t chunk = 0;   // kept coordinates per slab of the tile label (0 = no tiling)
    bool mirror = false;      // AutoOptions::mirror: build (and keep) a dense mirror of every sparse operand the dense engine reads whole

    // local extent of a label in the slab [c0, c1) of the tile label
    std::int64_t extent(int c, std::int64_t c0, std::int64_t c1) const { return c == tile ? c1 - c0 : kept[static_cast<std::size_t>(c)].size(); }
    std::size_t nout() const { return static_cast<std::size_t>(out.n); }

    NdVec densify(const Op& o, std::int64_t c0, std::int64_t c1) const {
        const std::size_t r = static_cast<std::size_t>(o.lab.n);
        IntShape sh;
        for (std::size_t a = 0; a < r; ++a) sh.push_back(extent(o.lab.v[a], c0, c1));
        bool plain = true;   // nothing pruned, no slab: positions are the original ones
        for (std::size_t a = 0; a < r; ++a) { const int l = o.lab.v[a]; plain = plain && kept[static_cast<std::size_t>(l)].ident && l != tile; }
        if (plain && o.sp && (mirror || o.sp->has_dense_mirror())) return NdVec(sh, o.sp->dense_mirror());   // zero-copy: shared copy-on-write buffer (decided BEFORE allocating: a zero-filled image of this size is ~1 ns per cell)
        NdVec x(sh);
        float* px = x.values().data();
        std::vector<std::int64_t> ns(r);   // strides of the new tensor
        { std::int64_t s = 1; for (std::size_t a = r; a-- > 0;) { ns[a] = s; s *= sh[a]; } }
        if (plain && !o.sp) { std::memcpy(px, o.dn, x.size() * sizeof(float)); return x; }
        if (plain && o.sp) {
            const Coo& c = *o.sp;
            const std::vector<int> ord = c.order();
            bool identity = true;
            for (std::size_t l = 0; l < ord.size(); ++l) identity = identity && ord[l] == static_cast<int>(l);
            if (identity) { for (std::size_t i = 0; i < c.key.size(); ++i) px[c.key[i]] = c.val[i]; return x; }
        }
        if (o.sp) {
            const Coo& c = *o.sp;
            const Dec dec(c);
            std::size_t lo = 0, hi = c.key.size();
            // slab of the tile label: contiguous key range when that label is the leading level of the stored order
            if (tile >= 0) {
                const int pos = o.lab.find(tile);
                const std::vector<int> ord = c.order();
                const int lead = ord.empty() ? 0 : ord[0];
                if (pos >= 0 && pos == lead) {
                    const Kept& K = kept[static_cast<std::size_t>(tile)];
                    const std::uint64_t S = c.numel() / static_cast<std::uint64_t>(c.dims[static_cast<std::size_t>(pos)]);
                    const std::uint64_t klo = static_cast<std::uint64_t>(K.old_of(c0)) * S, khi = (static_cast<std::uint64_t>(K.old_of(c1 - 1)) + 1) * S;
                    lo = static_cast<std::size_t>(std::lower_bound(c.key.begin(), c.key.end(), klo) - c.key.begin());
                    hi = static_cast<std::size_t>(std::lower_bound(c.key.begin(), c.key.end(), khi) - c.key.begin());
                }
            }
            std::int64_t co[csf::kMaxDepth];
            for (std::size_t i = lo; i < hi; ++i) {
                dec(c.key[i], co);
                std::int64_t off = 0;
                bool ok = true;
                for (std::size_t a = 0; a < r && ok; ++a) {
                    const int l = o.lab.v[a];
                    std::int64_t n = kept[static_cast<std::size_t>(l)].new_of(co[a]);
                    if (l == tile) n -= c0;
                    if (n < 0 || n >= sh[a]) ok = false; else off += n * ns[a];
                }
                if (ok) px[off] = c.val[i];
            }
        } else {
            // gather the kept slice of a dense operand
            std::vector<std::int64_t> os(r);
            { std::int64_t s = 1; for (std::size_t a = r; a-- > 0;) { os[a] = s; s *= o.dims[a]; } }
            std::vector<std::vector<std::int64_t>> contrib(r);
            for (std::size_t a = 0; a < r; ++a) {
                const int l = o.lab.v[a];
                const Kept& K = kept[static_cast<std::size_t>(l)];
                contrib[a].resize(static_cast<std::size_t>(sh[a]));
                for (std::int64_t n = 0; n < sh[a]; ++n) contrib[a][static_cast<std::size_t>(n)] = K.old_of(l == tile ? n + c0 : n) * os[a];
            }
            if (x.size() == 0) return x;   // everything pruned along some label: nothing to gather
            std::vector<std::int64_t> ix(r, 0);
            std::int64_t src = 0;
            for (std::size_t a = 0; a < r; ++a) src += contrib[a][0];
            const std::size_t N = x.size();
            for (std::size_t f = 0; f < N; ++f) {
                px[f] = o.dn[src];
                for (std::size_t a = r; a-- > 0;) {
                    const auto& cv = contrib[a];
                    const std::int64_t prev = cv[static_cast<std::size_t>(ix[a])];
                    ++ix[a];
                    if (ix[a] < sh[a]) { src += cv[static_cast<std::size_t>(ix[a])] - prev; break; }
                    src += cv[0] - prev; ix[a] = 0;
                }
            }
        }
        return x;
    }

    // Slab-wise execution: run() = all slabs; the cursor calls step() once per pull. A slab appends the non-zero cells of its part of the result (original coordinates, keys in
    // the output's row-major order within the slab); dense_out != null: the result is delivered as a dense tensor (no extraction pass).
    struct State {
        std::int64_t c0 = 0;
        bool done = false, init = false;
        std::vector<NdVec> cache;
        std::vector<bool> cached;
        std::vector<std::uint64_t> ostride;
    };
    bool step(State& st, std::vector<std::uint64_t>& keys, std::vector<float>& vals, const Ext& ext, NdVec* dense_out = nullptr) const {
        const std::int64_t total = tile >= 0 ? kept[static_cast<std::size_t>(tile)].size() : 1;
        const std::int64_t stp = tile >= 0 ? std::max<std::int64_t>(1, chunk) : 1;
        if (!st.init) {
            st.init = true;
            st.cache.assign(ops.size(), NdVec());
            st.cached.assign(ops.size(), false);
            st.ostride.assign(nout(), 0);
            std::uint64_t s = 1;
            for (std::size_t a = nout(); a-- > 0;) { st.ostride[a] = s; s *= static_cast<std::uint64_t>(ext[out.v[a]]); }
        }
        if (st.done || !(st.c0 < total || (st.c0 == 0 && total == 0))) { st.done = true; return false; }
        const std::int64_t c0 = st.c0;
        const std::int64_t c1 = tile >= 0 ? std::min(total, c0 + stp) : total;
        auto& cache = st.cache;
        auto& cached = st.cached;
        const auto& ostride = st.ostride;
        std::vector<NdVec> ins;
        ins.reserve(ops.size());
        for (std::size_t k = 0; k < ops.size(); ++k) {
            const bool has_tile = tile >= 0 && ops[k].lab.has(tile);
            if (has_tile) ins.push_back(densify(ops[k], c0, c1));
            else {
                if (!cached[k]) { cache[k] = densify(ops[k], 0, 0); cached[k] = true; }
                if (tile >= 0) ins.push_back(cache[k]); else ins.push_back(std::move(cache[k]));   // one slab = one use
            }
        }
        NdVec y = ops.size() == 1 ? NdVec::einsum(eq, ins) : NdVec::einsum(eq, ins, 0u);
        if (dense_out) {
            bool whole = tile < 0;
            for (std::size_t a = 0; a < nout(); ++a) whole = whole && kept[out.v[a]].ident;
            if (whole) { *dense_out = std::move(y); st.done = true; return true; }   // the dense result IS the output: nothing is copied
            if (dense_out->size() == 0) { IntShape osh; for (std::size_t a = 0; a < nout(); ++a) osh.push_back(ext[out.v[a]]); *dense_out = NdVec(osh); }
        }
        const float* py = y.values().data();
        const std::size_t N = y.size();
        std::vector<std::int64_t> sz(nout());
        for (std::size_t a = 0; a < nout(); ++a) sz[a] = extent(out.v[a], c0, c1);
        // scatter back to the original coordinates: the key of a cell is the sum of one precomputed offset per output label (kept-position -> original coordinate * output stride),
        // so the inner loop along the last label is a gather-add, with no map lookups per element
        const std::size_t R = nout();
        float* pd = dense_out ? dense_out->values().data() : nullptr;
        auto emit = [&](std::uint64_t key, float v) { if (pd) pd[key] = v; else if (v != 0.f) { keys.push_back(key); vals.push_back(v); } };
        if (R == 0) { if (N > 0) emit(0, py[0]); }
        else {
            std::vector<std::vector<std::uint64_t>> contrib(R);
            for (std::size_t a = 0; a < R; ++a) {
                const int l = out.v[a];
                const Kept& Kl = kept[static_cast<std::size_t>(l)];
                contrib[a].resize(static_cast<std::size_t>(sz[a]));
                for (std::int64_t i = 0; i < sz[a]; ++i) contrib[a][static_cast<std::size_t>(i)] = static_cast<std::uint64_t>(Kl.old_of(l == tile ? i + c0 : i)) * ostride[a];
            }
            const std::vector<std::uint64_t>& last = contrib[R - 1];
            const std::size_t inner = static_cast<std::size_t>(sz[R - 1]);
            std::vector<std::int64_t> ix(R, 0);
            std::size_t f = 0;
            while (f < N) {
                std::uint64_t base = 0;
                for (std::size_t a = 0; a + 1 < R; ++a) base += contrib[a][static_cast<std::size_t>(ix[a])];
                if (pd) for (std::size_t i = 0; i < inner; ++i) pd[base + last[i]] = py[f + i];
                else for (std::size_t i = 0; i < inner; ++i) { const float v = py[f + i]; if (v != 0.f) { keys.push_back(base + last[i]); vals.push_back(v); } }
                f += inner;
                for (std::size_t a = R - 1; a-- > 0;) { if (++ix[a] < sz[a]) break; ix[a] = 0; }
            }
        }
        st.c0 += stp;
        if (tile < 0) st.done = true;
        return true;
    }
    void run(std::vector<std::uint64_t>& keys, std::vector<float>& vals, const Ext& ext, NdVec* dense_out = nullptr) const {
        State st;
        while (step(st, keys, vals, ext, dense_out)) {}
    }
};

}  // namespace

const char* strategy_name(Strategy s) { return s == Strategy::SparseJoin ? "sparse_join" : s == Strategy::DenseFull ? "dense_full" : s == Strategy::DenseTiled ? "dense_tiled" : s == Strategy::MklSpmm ? "mkl_spmm" : s == Strategy::PairwiseChain ? "pairwise_chain" : s == Strategy::ChainFused ? "chain_fused" : s == Strategy::Routed ? "routed" : "gemm"; }
DispatchConstants& dispatch_constants() { static DispatchConstants c; return c; }
const std::vector<NamedParam>& dispatch_params() {
#define LOGDS_P(f) {#f, &DispatchConstants::f}
    static const std::vector<NamedParam> t = {LOGDS_P(rows_fixed_us), LOGDS_P(rows_nnzN_ns), LOGDS_P(rows_rowNZ_ns), LOGDS_P(rows_row_ns), LOGDS_P(rows_far_ns), LOGDS_P(fused_fixed_us), LOGDS_P(fused_mac_ns), LOGDS_P(fused_row_ns), LOGDS_P(fused_cell_ns), LOGDS_P(zero), LOGDS_P(scatter), LOGDS_P(dense_target), LOGDS_P(dense_target_far), LOGDS_P(out_cell), LOGDS_P(extract_scan), LOGDS_P(extract_nnz), LOGDS_P(extract_mis), LOGDS_P(tile_overhead),
        LOGDS_P(reduce_dense_ns), LOGDS_P(reduce_sparse_ns), LOGDS_P(inner_visit_ns), LOGDS_P(mkl_fixed_us), LOGDS_P(mkl_mac_ns), LOGDS_P(mkl_row_ns), LOGDS_P(mkl_cell_ns), LOGDS_P(gemm_fixed_us), LOGDS_P(gemm_mac_ns), LOGDS_P(gemm_kn_ns), LOGDS_P(gemm_ridge_n), LOGDS_P(gemm_mn_ns), LOGDS_P(gemm_call_ns), LOGDS_P(gemm_naive_ns), LOGDS_P(dense_perm_ns), LOGDS_P(dense_node_model), LOGDS_P(dense_kn_ns), LOGDS_P(dense_alloc_ns), LOGDS_P(dense_alloc_far_ns),
        LOGDS_P(zero_far), LOGDS_P(llc_cells), LOGDS_P(stats_min_nnz), LOGDS_P(join_fixed_us), LOGDS_P(join_visit_ns), LOGDS_P(join_cell_ns), LOGDS_P(join_mac_ns), LOGDS_P(join_mac_multi_ns), LOGDS_P(merge_sorted), LOGDS_P(heap_visit), LOGDS_P(dense_gate)};
#undef LOGDS_P
    return t;
}

namespace {
// ---- cursors ------------------------------------------------------------------------------------------------------------------------------------
struct JoinCursor final : Cursor {   // the join streams; `ops` keeps the pre-reduced operands alive
    std::vector<Op> ops;
    std::unique_ptr<EinsumStream> es;
    csf::SparseOut buf;
    std::size_t cap = 65536;
    bool next(Batch& b) override {
        while (es->pull(buf, cap)) {
            if (buf.keys.empty()) continue;
            b.keys = buf.keys.data(); b.vals = buf.vals.data(); b.n = buf.keys.size();
            cells += b.n; peak_batch_cells = std::max(peak_batch_cells, b.n);
            return true;
        }
        return false;
    }
};
struct DenseCursor final : Cursor {  // slab by slab (DenseTiled) or one slab (DenseFull), delivered in chunks of at most `cap` cells
    std::vector<Op> ops;
    LabSeq out;
    Equation eq;              // the dense contraction (a copy: the cursor outlives the call)
    KeptTab kept;
    Ext ext{};
    int tile = -1;
    std::int64_t chunk = 0;
    DenseRun::State st;
    bool mirror = false;
    std::vector<std::uint64_t> keys;
    std::vector<float> vals;
    std::size_t off = 0, cap = 65536;
    bool next(Batch& b) override {
        while (off >= keys.size()) {
            keys.clear(); vals.clear(); off = 0;
            DenseRun R{ops, out, kept, eq};
            R.mirror = mirror;
            R.tile = tile; R.chunk = chunk;
            if (!R.step(st, keys, vals, ext)) return false;
        }
        const std::size_t n = std::min(cap, keys.size() - off);
        b.keys = keys.data() + off; b.vals = vals.data() + off; b.n = n;
        off += n; cells += n; peak_batch_cells = std::max(peak_batch_cells, n);
        return true;
    }
};
struct CooCursor final : Cursor {    // a materialised result (small special cases) in chunks
    Coo coo;
    std::size_t off = 0, cap = 65536;
    bool next(Batch& b) override {
        if (off >= coo.key.size()) return false;
        const std::size_t n = std::min(cap, coo.key.size() - off);
        b.keys = coo.key.data() + off; b.vals = coo.val.data() + off; b.n = n;
        off += n; cells += n; peak_batch_cells = std::max(peak_batch_cells, n);
        return true;
    }
};

// A decided plan. Everything in it is a function of (equation, shapes, operand PATTERNS, options, memory-budget bucket): the values never enter, so
// it stays valid while a sparse layer trains. Execution measures itself and the plan corrects its choice from those measurements (see explore_after).
static double dense_numel_of(const Op& o) { double m = 1; for (auto d : o.dims) m *= static_cast<double>(d); return m; }
struct Plan {
    Strategy strat = Strategy::SparseJoin, alt = Strategy::SparseJoin;
    bool has_alt = false;
    std::vector<LabSeq> keep;          // labels of every operand after the pre-reduction (== its labels when it is not reduced)
    std::vector<Equation> red_eq;      // per operand: the one-operand reduction lab -> keep (derived once; used on every hit)
    KeptTab kept;                      // pruned labels only (the rest is identity)
    std::uint64_t kept_mask = 0;       // which entries of `kept` are pruned
    int tile_l = -1;
    std::int64_t chunk = 0;
    long tiles = 1;
    std::string why;
    Equation eq_used;                  // the contraction of the (pre-reduced) operands; == the caller's equation when nothing was reduced
    coo::JoinPlan jplan;
    double red_sparse_nnz = 0, red_dense_elems = 0;
    double est_sparse = 0, est_dense = 0, est_dense_unf = 0, peak = 0, kept_fraction = 1, est_out_cells = 0;
    bool dense_fits = true, prefiltered = false;
    int prereduced = 0;
    double red_ns = 0;                 // cost of the pre-reduction itself (common to every route; part of the estimates)
    double meas[3] = {0, 0, 0};        // ms, EMA of warm runs
    int runs[3] = {0, 0, 0};
    unsigned long long budget_bucket = 0;
};
logds::sync::Mutex g_mu;
struct KeyHash { std::size_t operator()(const std::pair<std::uint64_t, std::uint64_t>& k) const { return static_cast<std::size_t>(k.first ^ (k.second * 0x9E3779B97F4A7C15ull)); } };
std::unordered_map<std::pair<std::uint64_t, std::uint64_t>, std::shared_ptr<Plan>, KeyHash> g_cache;
constexpr std::size_t kCacheCap = 4096;
}  // namespace

static std::unordered_map<std::pair<std::uint64_t, std::uint64_t>, std::array<double, 3>, KeyHash> g_hints;   // persisted measurements, guarded by g_mu
std::vector<PlanHint> export_plan_hints() {
    logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
    std::vector<PlanHint> v;
    for (auto& [k, pl] : g_cache) {
        if (pl->meas[0] <= 0 && pl->meas[1] <= 0 && pl->meas[2] <= 0) continue;
        PlanHint h;
        h.k0 = k.first; h.k1 = k.second;
        for (int i = 0; i < 3; ++i) h.meas_ms[i] = pl->meas[i];
        v.push_back(h);
    }
    return v;
}
void import_plan_hints(const std::vector<PlanHint>& hints) {
    logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
    g_hints.clear();
    for (auto& h : hints) g_hints[{h.k0, h.k1}] = {h.meas_ms[0], h.meas_ms[1], h.meas_ms[2]};
}
static std::atomic<unsigned> g_route_gen{1};   // bumped by clear_plan_cache(): the per-thread route decision caches miss afterwards
void clear_plan_cache() { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); g_cache.clear(); g_route_gen.fetch_add(1, std::memory_order_relaxed); }
std::size_t plan_cache_size() {   // distinct plans: a pattern-independent plan is reachable through two keys (full and header-only)
    logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
    std::set<const void*> u;
    for (auto& [k, pl] : g_cache) u.insert(pl.get());
    return u.size();
}

namespace {
struct AutoResult { Coo coo; NdVec dense; std::unique_ptr<Cursor> cursor; };
struct StreamCfg { std::size_t cap = 65536; bool partial = false; };
AutoResult run_auto(const Equation& E, const std::vector<Arg>& args, PlanInfo* info, const AutoOptions& opt, const StreamCfg* sc = nullptr);
}  // namespace
Coo einsum_auto(std::string_view equation, const std::vector<Arg>& args, PlanInfo* info, const AutoOptions& opt) {
    const Equation* Ec = compile_equation(equation);   // compiled ONCE at the edge: everything below takes the Equation
    if (!Ec || !Ec->valid) throw std::invalid_argument("einsum_auto: unsupported equation");
    return einsum_auto(*Ec, args, info, opt);
}
Coo einsum_auto(const Equation& E, const std::vector<Arg>& args, PlanInfo* info, const AutoOptions& opt) {
    ensure_profile_loaded();
    AutoOptions o = opt; o.dense_out = false;
    const Equation* Ec = &E;
    if (!E.valid) throw std::invalid_argument("einsum_auto: unsupported equation");
    if (opt.routes && opt.force < 0) {   // the route registry: a specialised kernel when its modelled time (+ the conversion to COO) beats the planner's
        {
            routes::Output ro; routes::Request rq; rq.want = routes::Format::Coo; routes::RouteInfo ri;
            if (routes::run_routed(*Ec, args, rq, ro, &ri)) { if (info) { *info = PlanInfo{}; info->strategy = Strategy::Routed; info->route = ri.route; info->equation = std::string(E.text.data(), E.text_len); info->exec_ms = ri.ran_ms; info->why = "route " + routes::route_name(ri.route); } return std::move(ro.coo); }
            if (ri.route != 0) {   // the registry ranked the planner first (or is exploring it): run it and feed its measured time back
                const auto t0 = std::chrono::steady_clock::now();
                try { Coo r = std::move(run_auto(*Ec, args, info, o).coo); routes::record(ri.qkey, ri.route, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); return r; }
                catch (const std::bad_alloc&) { throw memory::OutOfBudget("einsum_auto: the allocation for the result failed (the estimate undershot); consume the result with einsum_auto_stream"); }
            }
        }
    }
    try { return std::move(run_auto(*Ec, args, info, o).coo); }
    catch (const std::bad_alloc&) {   // an estimate can undershoot: report the failed allocation as what it is, with the way out
        throw memory::OutOfBudget("einsum_auto: the allocation for the result failed (the estimate undershot); consume the result with einsum_auto_stream");
    }
}
// ---- the matrix-product routes, on the compiled Equation (no string handling on the warm path) ---------------------------------------------------------
static inline int axis_of(const Equation& E, int k, int l) { for (int a = 0; a < E.rank[static_cast<std::size_t>(k)]; ++a) if (E.lab[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] == l) return a; return -1; }
static inline std::string_view eq_text(const Equation& E) { return std::string_view(E.text.data(), E.text_len); }
static inline std::string labels_of(const Equation& E, const std::uint8_t* ids, int n) { std::string s; for (int i = 0; i < n; ++i) s += E.chr[ids[i]]; return s; }

// ext == nullptr: the result is returned in `ret`; otherwise it is written into ext (ext_n floats), added to what is there when `acc`. Returns false when the equation is not one of these.
static bool dense_mp(const Equation& E, const std::vector<Arg>& args, PlanInfo* info, const AutoOptions& opt, float* ext, std::size_t ext_n, bool acc, NdVec& ret) {
    ensure_profile_loaded();
    if (opt.mkl && (opt.force < 0 || opt.force == static_cast<int>(Strategy::MklSpmm) || opt.force == static_cast<int>(Strategy::Gemm)) && args.size() == 2 && E.nin == 2) {
        // S[M,K] * D[K,N] -> dense C, batch labels folded into a block-diagonal sparse matrix over contiguous dense blocks. Candidates: MKL sparse BLAS (cost ~ nnz*N) and a direct
        // dense GEMM on the operand's dense image (cost ~ M*K*N, plus the conversion unless a mirror exists); the cheaper one runs.
        const DispatchConstants& Kc = dispatch_constants();
        for (int s = 0; s < 2; ++s) {
            const Arg& a = args[static_cast<std::size_t>(s)];
            const Arg& b = args[static_cast<std::size_t>(1 - s)];
            if (!a.sparse || a.derived || a.ones || a.nc_sparse || !b.dense || b.derived || b.ones) continue;
            PairCls R;
            if (!classify_pair(E, s, 1 - s, -1, a.sparse->dims, b.dense_dims, R) || !pair_out_matches(E, R)) continue;
            const std::int64_t Bt = R.Bt, M = R.M, K = R.K, N = R.N;
            const double nnz = static_cast<double>(a.sparse->nnz()), dN = static_cast<double>(N), dB = static_cast<double>(Bt);
            const double mk = dB * static_cast<double>(M) * static_cast<double>(K);
            const bool mirrored = a.sparse->has_dense_mirror();
            const double conv_ns = mirrored ? 0.0 : Kc.zero * mk + Kc.zero_far * std::max(0.0, mk - Kc.llc_cells) + Kc.scatter * nnz;
            const double t_sp = mkl::available() ? Kc.mkl_fixed_us * 1e3 + Kc.mkl_mac_ns * nnz * dN + Kc.mkl_row_ns * dB * static_cast<double>(M) + Kc.mkl_cell_ns * dB * static_cast<double>(M) * dN : Kc.join_mac_ns * nnz * dN;
            const double t_ge = Kc.gemm_fixed_us * 1e3 + Kc.gemm_mac_ns * mk * std::max(dN, Kc.gemm_ridge_n) + Kc.gemm_kn_ns * dB * static_cast<double>(K) * dN + Kc.gemm_mn_ns * dB * static_cast<double>(M) * dN + (dB - 1.0) * Kc.gemm_call_ns + conv_ns;
            bool use_gemm = t_ge < t_sp;
            if (opt.force == static_cast<int>(Strategy::MklSpmm)) use_gemm = false;
            if (opt.force == static_cast<int>(Strategy::Gemm)) use_gemm = true;
            if (!use_gemm && !mkl::available()) continue;
            IntShape sh;
            for (int i = 0; i < E.nout; ++i) { const int l = E.out[static_cast<std::size_t>(i)]; const int pos = axis_of(E, s, l); sh.push_back(pos >= 0 ? a.sparse->dims[static_cast<std::size_t>(pos)] : b.dense_dims[static_cast<std::size_t>(axis_of(E, 1 - s, l))]); }
            const unsigned long long out_bytes = static_cast<unsigned long long>(Bt) * static_cast<unsigned long long>(M) * static_cast<unsigned long long>(N) * 4ull;
            const auto t0 = Clock::now();
            if (use_gemm) {
                const unsigned long long a_bytes = mirrored || opt.mirror ? 0ull : static_cast<unsigned long long>(mk) * 4ull;
                try { memory::require(out_bytes + a_bytes, a.sparse->bytes(), "einsum_auto_dense (gemm)"); }
                catch (const memory::OutOfBudget&) { if (opt.force == static_cast<int>(Strategy::Gemm)) throw; continue; }
                if (ext && ext_n != static_cast<std::size_t>(Bt * M * N)) throw std::invalid_argument("einsum_auto_dense_into: the output buffer has the wrong size");
                NdVec y = ext ? NdVec() : NdVec::uninitialised(sh);
                float* const yp = ext ? ext : y.values().data();
                const float beta = acc ? 1.f : 0.f;
                auto blocks = [&](const float* Ad) { for (std::int64_t q = 0; q < Bt; ++q) kernels::sgemm(false, false, static_cast<std::size_t>(M), static_cast<std::size_t>(N), static_cast<std::size_t>(K), Ad + q * M * K, b.dense + q * K * N, yp + q * M * N, beta); };
                if (mirrored || opt.mirror) { const FloatBuf Ad = a.sparse->dense_mirror(); blocks(Ad.data()); }
                else { std::vector<float> Ad(static_cast<std::size_t>(mk)); a.sparse->to_dense(Ad.data()); blocks(Ad.data()); }
                if (info) { *info = PlanInfo{}; info->strategy = Strategy::Gemm; info->equation = std::string(eq_text(E)); info->why = "direct GEMM on the dense image (matricised S[M,K] * D[K,N]); predicted " + std::to_string(t_ge * 1e-6) + " ms vs sparse " + std::to_string(t_sp * 1e-6) + " ms"; info->exec_ms = ms_since(t0); }
                ret = std::move(y);
                return true;
            }
            if (ext && ext_n != static_cast<std::size_t>(Bt * M * N)) throw std::invalid_argument("einsum_auto_dense_into: the output buffer has the wrong size");
            if (!ext) memory::require(out_bytes, a.sparse->bytes(), "einsum_auto_dense (mkl)");
            NdVec y = ext ? NdVec() : NdVec::uninitialised(sh);
            if (!mkl::spmm(*a.sparse, b.dense, M, K, N, ext ? ext : y.values().data(), Bt, acc ? 1.f : 0.f)) continue;
            if (info) { *info = PlanInfo{}; info->strategy = Strategy::MklSpmm; info->equation = std::string(eq_text(E)); info->why = "MKL sparse BLAS (matricised S[M,K] * D[K,N]); predicted " + std::to_string(t_sp * 1e-6) + " ms vs gemm " + std::to_string(t_ge * 1e-6) + " ms"; info->exec_ms = ms_since(t0); }
            ret = std::move(y);
            return true;
        }
    }
    return false;
}

// The pairwise route for three operands with ONE sparse factor S and two dense ones (a chain S*D*D', a star with a sparse centre ...): contract S with the dense factor it shares a
// summed label with by MKL SpMM into a dense intermediate I (batch | M | N), then run the dense engine on I and the third operand. The cost is nnz*N for the first step plus the dense
// engine's own node model for the second - against the three-way join's nnz*Ry*Rz. The decision is a function of the equation id, the shapes, nnz, the mirror flag, the force option
// and the constants generation: cached per thread together with everything the execution needs (intermediate shape, second-step equation), so a warm call does no string work and no
// cost estimate. Memory is checked at execution time, never cached.
namespace {
struct ChainDec {
    std::vector<std::int64_t> key;   // [eq id, gen, nnz, mirror, force, then -1 + dims of each operand]
    int kind = 0, d = -1;            // kind: 0 = not this route, 1 = pairwise, 2 = fused
    std::int64_t Bt = 1, M = 1, K = 1, N = 1, Zn = 1;
    IntShape shI;                    // intermediate (batch | M | N)
    std::string eq2, li;             // second-step equation  "li,l3->out"  and the intermediate's labels
    double t_pair = 0, t_fused = 0;
};
}
static bool chain_route(const Equation& E, const std::vector<Arg>& args, PlanInfo* info, const AutoOptions& opt, float* ext, std::size_t ext_n, bool acc, NdVec& ret) {
    if (!opt.chain || args.size() != 3 || E.nin != 3 || !mkl::available()) return false;
    if (opt.force >= 0 && opt.force != static_cast<int>(Strategy::PairwiseChain) && opt.force != static_cast<int>(Strategy::ChainFused)) return false;
    const bool allow_pair = opt.force < 0 || opt.force == static_cast<int>(Strategy::PairwiseChain), allow_fused = opt.force == static_cast<int>(Strategy::ChainFused);
    ensure_profile_loaded();
    int s = -1;
    for (int k = 0; k < 3; ++k) {
        const Arg& a = args[static_cast<std::size_t>(k)];
        if (a.sparse) { if (s >= 0 || a.derived || a.ones || a.nc_sparse) return false; s = k; }
        else if (!a.dense || a.derived || a.ones) return false;
    }
    if (s < 0) return false;
    const Coo& S = *args[static_cast<std::size_t>(s)].sparse;
    thread_local std::deque<ChainDec> dcache;   // deque: pointers stay valid while we push
    thread_local std::vector<std::int64_t> skey;
    skey.clear();
    skey.push_back(E.id); skey.push_back(g_route_gen.load(std::memory_order_relaxed)); skey.push_back(static_cast<std::int64_t>(S.nnz())); skey.push_back(S.has_dense_mirror() ? 1 : 0); skey.push_back(opt.force);
    for (const Arg& a : args) { skey.push_back(-1); if (a.sparse) skey.insert(skey.end(), a.sparse->dims.begin(), a.sparse->dims.end()); else skey.insert(skey.end(), a.dense_dims.begin(), a.dense_dims.end()); }
    const ChainDec* dec = nullptr;
    for (const ChainDec& c : dcache) if (c.key == skey) { dec = &c; break; }
    if (!dec) {
        ChainDec c; c.key = skey;
        const DispatchConstants& Kc = dispatch_constants();
        const double nnz = static_cast<double>(S.nnz());
        for (int d = 0; d < 3 && c.kind == 0; ++d) {   // the dense factor to contract first: the one S shares a summed label with
            if (d == s) continue;
            const int t = 3 - s - d;
            const Arg& D = args[static_cast<std::size_t>(d)];
            const Arg& T = args[static_cast<std::size_t>(t)];
            PairCls R;
            if (!classify_pair(E, s, d, t, S.dims, D.dense_dims, R) || R.nn == 0) continue;
            std::uint8_t li_ids[3 * kEqMaxRank]; int nli = 0;
            for (int i = 0; i < R.nb; ++i) li_ids[nli++] = R.b[static_cast<std::size_t>(i)];
            for (int i = 0; i < R.nm; ++i) li_ids[nli++] = R.m[static_cast<std::size_t>(i)];
            for (int i = 0; i < R.nn; ++i) li_ids[nli++] = R.n[static_cast<std::size_t>(i)];
            IntShape shI;
            for (int i = 0; i < nli; ++i) { const int l = li_ids[i]; const int ps = axis_of(E, s, l); shI.push_back(ps >= 0 ? S.dims[static_cast<std::size_t>(ps)] : D.dense_dims[static_cast<std::size_t>(axis_of(E, d, l))]); }
            const std::string li = labels_of(E, li_ids, nli);
            const std::string l3 = labels_of(E, E.lab[static_cast<std::size_t>(t)].data(), E.rank[static_cast<std::size_t>(t)]);
            const std::string lo = labels_of(E, E.out.data(), E.nout);
            const std::string eq2 = li + "," + l3 + "->" + lo;
            IntShape sh3(T.dense_dims.begin(), T.dense_dims.end());
            // candidate B (fused row workspace): plain S[M,K] * D1[K,N] * D2[N,Z] -> [M,Z]; no batch, third operand [N,Z], output = M labels then Z labels
            bool fused_ok = allow_fused && R.Bt == 1 && R.nb == 0 && E.rank[static_cast<std::size_t>(t)] > R.nn;
            std::int64_t Zn = 1;
            if (fused_ok) {
                for (int i = 0; i < R.nn; ++i) fused_ok = fused_ok && E.lab[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)] == R.n[static_cast<std::size_t>(i)];
                int o = 0;
                for (int i = 0; fused_ok && i < R.nm; ++i) fused_ok = E.out[static_cast<std::size_t>(o++)] == R.m[static_cast<std::size_t>(i)];
                for (int q = R.nn; fused_ok && q < E.rank[static_cast<std::size_t>(t)]; ++q) { fused_ok = o < E.nout && E.out[static_cast<std::size_t>(o++)] == E.lab[static_cast<std::size_t>(t)][static_cast<std::size_t>(q)]; Zn *= T.dense_dims[static_cast<std::size_t>(q)]; }
                fused_ok = fused_ok && o == E.nout;
            }
            const double dN = static_cast<double>(R.N), dB = static_cast<double>(R.Bt);
            const double icells = dB * static_cast<double>(R.M) * dN;
            NdVec::set_dense_gemm_model(Kc.gemm_call_ns, Kc.gemm_mac_ns, Kc.dense_kn_ns, 0.0, Kc.gemm_ridge_n, Kc.gemm_naive_ns, Kc.dense_perm_ns, Kc.dense_alloc_ns, Kc.dense_alloc_far_ns, Kc.llc_cells, Kc.dense_node_model);
            const double step1 = Kc.mkl_fixed_us * 1e3 + Kc.mkl_mac_ns * nnz * dN + Kc.mkl_row_ns * dB * static_cast<double>(R.M) + Kc.mkl_cell_ns * icells + Kc.dense_alloc_ns * icells + Kc.dense_alloc_far_ns * std::max(0.0, icells - Kc.llc_cells);
            const NdVec::EinsumCost c2 = NdVec::estimate_einsum_cost(eq2, {shI, sh3}, std::vector<double>{1.0, 1.0}, std::vector<bool>{false, false}, true);
            const double t_pair = allow_pair ? step1 + c2.dense_ns : kInf;
            const double ocells = static_cast<double>(R.M) * static_cast<double>(Zn);
            const double t_fused = fused_ok ? Kc.fused_fixed_us * 1e3 + Kc.fused_mac_ns * nnz * dN + Kc.fused_row_ns * std::min(static_cast<double>(R.M), nnz) * dN * static_cast<double>(Zn) + Kc.fused_cell_ns * ocells + (ext ? 0.0 : Kc.dense_alloc_ns * ocells + Kc.dense_alloc_far_ns * std::max(0.0, ocells - Kc.llc_cells)) : kInf;
            const bool use_fused = t_fused < t_pair;
            if (!use_fused && !allow_pair) continue;
            if (opt.force < 0) {   // against the best of the other two engines, by the density model (header-only inputs: dims and nnz)
                std::vector<IntShape> sh3all(3);
                std::vector<double> rho(3, 1.0);
                std::vector<bool> mask(3, false);
                for (std::size_t k = 0; k < 3; ++k) {
                    const Arg& a = args[k];
                    if (a.sparse) { sh3all[k].assign(a.sparse->dims.begin(), a.sparse->dims.end()); double nm = 1; for (auto x : sh3all[k]) nm *= static_cast<double>(x); rho[k] = nm > 0 ? nnz / nm : 0; mask[k] = true; }
                    else sh3all[k].assign(a.dense_dims.begin(), a.dense_dims.end());
                }
                const NdVec::EinsumCost e = NdVec::estimate_einsum_cost(eq_text(E), sh3all, rho, mask, true);
                double snm = 1; for (auto x : S.dims) snm *= static_cast<double>(x);
                const double conv = S.has_dense_mirror() ? 0.0 : Kc.zero * snm + Kc.scatter * nnz;
                const double t_join = e.sparse_ns >= 1e299 ? kInf : e.sparse_ns + Kc.dense_target * e.out_elems + Kc.dense_target_far * std::max(0.0, e.out_elems - Kc.llc_cells);
                const double t_dense = e.dense_ns + conv;
                if (!(std::min(t_pair, t_fused) < std::min(t_join, t_dense))) continue;
            }
            c.kind = use_fused ? 2 : 1; c.d = d; c.Bt = R.Bt; c.M = R.M; c.K = R.K; c.N = R.N; c.Zn = Zn; c.shI = std::move(shI); c.eq2 = eq2; c.li = li; c.t_pair = t_pair; c.t_fused = t_fused;
        }
        if (dcache.size() >= 64) dcache.pop_front();
        dcache.push_back(std::move(c));
        dec = &dcache.back();
    }
    if (dec->kind == 0) return false;
    const int d = dec->d, t = 3 - s - d;
    const Arg& D = args[static_cast<std::size_t>(d)];
    const Arg& T = args[static_cast<std::size_t>(t)];
    const std::int64_t Bt = dec->Bt, M = dec->M, K = dec->K, N = dec->N;
    if (dec->kind == 2) {
        const double ocells = static_cast<double>(M) * static_cast<double>(dec->Zn);
        const unsigned long long fneed = static_cast<unsigned long long>(ocells) * 4ull;
        try { if (!ext) memory::require(fneed, S.bytes(), "einsum_auto_dense (chain fused)"); }
        catch (const memory::OutOfBudget&) { if (opt.force == static_cast<int>(Strategy::ChainFused)) throw; return false; }
        if (ext && ext_n != static_cast<std::size_t>(ocells)) throw std::invalid_argument("einsum_auto_dense_into: the output buffer has the wrong size");
        const auto tf = Clock::now();
        IntShape osh;
        for (int i = 0; i < E.nout; ++i) { const int l = E.out[static_cast<std::size_t>(i)]; const int ps = axis_of(E, s, l); osh.push_back(ps >= 0 ? S.dims[static_cast<std::size_t>(ps)] : T.dense_dims[static_cast<std::size_t>(axis_of(E, t, l))]); }
        NdVec y = ext ? NdVec() : NdVec::uninitialised(osh);
        if (!fused::chain_rows(S, M, K, D.dense, N, T.dense, dec->Zn, ext ? ext : y.values().data(), acc ? 1.f : 0.f)) return false;
        if (!ext) ret = std::move(y);
        if (info) { *info = PlanInfo{}; info->strategy = Strategy::ChainFused; info->equation = std::string(eq_text(E)); info->exec_ms = std::chrono::duration<double, std::milli>(Clock::now() - tf).count(); info->why = "fused row workspace " + std::string(eq_text(E)) + "; predicted " + std::to_string(dec->t_fused * 1e-6) + " ms vs pairwise " + std::to_string(dec->t_pair * 1e-6) + " ms"; }
        return true;
    }
    const double icells = static_cast<double>(Bt) * static_cast<double>(M) * static_cast<double>(N);
    try { memory::require(static_cast<unsigned long long>(icells) * 4ull, S.bytes(), "einsum_auto_dense (chain)"); }
    catch (const memory::OutOfBudget&) { if (opt.force == static_cast<int>(Strategy::PairwiseChain)) throw; return false; }
    const auto t0 = Clock::now();
    NdVec I = NdVec::uninitialised(dec->shI);
    if (!mkl::spmm(S, D.dense, M, K, N, I.values().data(), Bt, 0.f)) return false;
    const std::size_t tn = static_cast<std::size_t>(std::accumulate(T.dense_dims.begin(), T.dense_dims.end(), std::int64_t{1}, std::multiplies<>{}));
    NdVec T3(IntShape(T.dense_dims.begin(), T.dense_dims.end()), FloatBuf::view(T.dense, tn, nullptr));
    NdVec y = NdVec::einsum(dec->eq2, std::vector<NdVec>{std::move(I), std::move(T3)}, 0u);
    if (ext) {
        if (y.size() != ext_n) throw std::invalid_argument("einsum_auto_dense_into: the output buffer has the wrong size");
        const float* yv = y.values().data();
        if (acc) for (std::size_t i = 0; i < ext_n; ++i) ext[i] += yv[i]; else std::memcpy(ext, yv, ext_n * sizeof(float));
    } else ret = std::move(y);
    if (info) { *info = PlanInfo{}; info->strategy = Strategy::PairwiseChain; info->equation = std::string(eq_text(E)); info->exec_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); info->why = "pairwise: MKL SpMM into " + dec->li + ", then dense " + dec->eq2 + "; predicted " + std::to_string(dec->t_pair * 1e-6) + " ms"; }
    return true;
}

// ---- RowSparse chain (experimental, force-only): S[M..,K] * D1[K,N] * D2[N,Z..] -> RowSparse [M.. | Z..], touched rows only ---------------------------------------------------
// Time model (header inputs only): rows ~ expected distinct non-empty rows of S for nnz uniformly placed in M rows;  t = fixed + nnzN*nnz*N + rowNZ*rows*N*Z + row*rows.
static bool rows_impl(const Equation& E, const std::vector<Arg>& args, RowSparse* out_p, double* est_ms, RowsShape* shp) {
    if (!E.valid || E.nin != 3 || args.size() != 3) return false;
    int s = -1;
    for (int k = 0; k < 3; ++k) {
        const Arg& a = args[static_cast<std::size_t>(k)];
        if (a.sparse) { if (s >= 0 || a.derived || a.ones || a.nc_sparse) return false; s = k; }
        else if (!a.dense || a.derived || a.ones) return false;
    }
    if (s < 0) return false;
    const Coo& S = *args[static_cast<std::size_t>(s)].sparse;
    for (int d = 0; d < 3; ++d) {
        if (d == s) continue;
        const int t = 3 - s - d;
        const Arg& D = args[static_cast<std::size_t>(d)];
        const Arg& T = args[static_cast<std::size_t>(t)];
        PairCls R;
        if (!classify_pair(E, s, d, t, S.dims, D.dense_dims, R) || R.nn == 0 || R.nb != 0 || E.rank[static_cast<std::size_t>(t)] <= R.nn) continue;
        bool ok = true;
        for (int i = 0; i < R.nn; ++i) ok = ok && E.lab[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)] == R.n[static_cast<std::size_t>(i)];
        int o = 0; std::int64_t Zn = 1;
        for (int i = 0; ok && i < R.nm; ++i) ok = E.out[static_cast<std::size_t>(o++)] == R.m[static_cast<std::size_t>(i)];
        for (int q = R.nn; ok && q < E.rank[static_cast<std::size_t>(t)]; ++q) { ok = o < E.nout && E.out[static_cast<std::size_t>(o++)] == E.lab[static_cast<std::size_t>(t)][static_cast<std::size_t>(q)]; Zn *= T.dense_dims[static_cast<std::size_t>(q)]; }
        if (!ok || o != E.nout) continue;
        const DispatchConstants& Kc = dispatch_constants();
        const double M = static_cast<double>(R.M), nnz = static_cast<double>(S.nnz());
        const double rows = M > 0 ? M * (1.0 - std::exp(-nnz / M)) : 0.0;
        if (est_ms) *est_ms = (Kc.rows_fixed_us * 1e3 + Kc.rows_nnzN_ns * nnz * static_cast<double>(R.N) + Kc.rows_rowNZ_ns * rows * static_cast<double>(R.N) * static_cast<double>(Zn) + Kc.rows_row_ns * rows + Kc.rows_far_ns * std::max(0.0, rows * static_cast<double>(Zn) - Kc.llc_cells)) * 1e-6;
        if (shp) { shp->nnz = nnz; shp->N = static_cast<double>(R.N); shp->rows = rows; shp->Zn = static_cast<double>(Zn); shp->out_cells = M * static_cast<double>(Zn); }
        if (!out_p) return true;
        RowSparse& out = *out_p;
        out = RowSparse{};
        for (int i = 0; i < E.nout; ++i) { const int l = E.out[static_cast<std::size_t>(i)]; const int ps = axis_of(E, s, l); out.dims.push_back(ps >= 0 ? S.dims[static_cast<std::size_t>(ps)] : T.dense_dims[static_cast<std::size_t>(axis_of(E, t, l))]); }
        out.nprefix = R.nm;
        return fused::chain_rows_sparse(S, R.K, D.dense, R.N, T.dense, Zn, out);
    }
    return false;
}

bool einsum_rows(const Equation& E, const std::vector<Arg>& args, RowSparse& out, double* est_ms) { return rows_impl(E, args, &out, est_ms, nullptr); }
bool rows_probe(const Equation& E, const std::vector<Arg>& args, RowsShape& sh) { return rows_impl(E, args, nullptr, nullptr, &sh); }
bool einsum_spgemm(const Equation& E, const std::vector<Arg>& args, Coo& out, bool two_phase, spgemm::Stats* mult, spgemm::Stats* ana) {
    if (!E.valid || E.nin != 2 || args.size() != 2) return false;
    for (const Arg& a : args) if (!a.sparse || a.derived || a.ones || a.nc_sparse) return false;
    const Coo& A = *args[0].sparse; const Coo& B = *args[1].sparse;
    PairCls R;
    if (!classify_pair(E, 0, 1, -1, A.dims, B.dims, R) || R.nb != 0 || !pair_out_matches(E, R)) return false;
    if (ana && !spgemm::analyse(A, R.M, R.K, B, R.N, *ana)) return false;
    if (!spgemm::multiply(A, R.M, R.K, B, R.N, out, two_phase, mult)) return false;
    Dims od;
    for (int i = 0; i < E.nout; ++i) { const int l = E.out[static_cast<std::size_t>(i)]; const int pa = axis_of(E, 0, l); od.push_back(pa >= 0 ? A.dims[static_cast<std::size_t>(pa)] : B.dims[static_cast<std::size_t>(axis_of(E, 1, l))]); }
    out.dims = std::move(od);
    return true;
}

NdVec einsum_auto_dense_reuse(const Equation& E, const std::vector<Arg>& args, FloatBuf& scratch, PlanInfo* info, const AutoOptions& opt) {
    if (opt.routes && opt.force < 0 && E.valid) {
        routes::Output ro; routes::Request rq; rq.want = routes::Format::Dense; routes::RouteInfo ri; ro.dense = std::move(scratch);
        if (routes::run_routed(E, args, rq, ro, &ri)) {
            if (info) { *info = PlanInfo{}; info->strategy = Strategy::Routed; info->route = ri.route; info->equation = std::string(eq_text(E)); info->exec_ms = ri.ran_ms; info->why = "route " + routes::route_name(ri.route); }
            scratch = ro.dense;   // the caller's handle and the result share one buffer
            return NdVec(IntShape(ro.dims.begin(), ro.dims.end()), std::move(ro.dense));
        }
        scratch = std::move(ro.dense);   // not routed: the seed goes back untouched
    }
    return einsum_auto_dense(E, args, info, opt);
}
NdVec einsum_auto_dense(const Equation& E, const std::vector<Arg>& args, PlanInfo* info, const AutoOptions& opt) {
    NdVec r;
    if (opt.routes && opt.force < 0 && E.valid) {
        routes::Output ro; routes::Request rq; rq.want = routes::Format::Dense; routes::RouteInfo ri;
        if (routes::run_routed(E, args, rq, ro, &ri)) { if (info) { *info = PlanInfo{}; info->strategy = Strategy::Routed; info->route = ri.route; info->equation = std::string(eq_text(E)); info->exec_ms = ri.ran_ms; info->why = "route " + routes::route_name(ri.route); } return NdVec(IntShape(ro.dims.begin(), ro.dims.end()), std::move(ro.dense)); }
        if (ri.route != 0) {   // the planner ranked first (or is explored): run it, feed its time back
            const auto t0 = std::chrono::steady_clock::now();
            if (dense_mp(E, args, info, opt, nullptr, 0, false, r) || chain_route(E, args, info, opt, nullptr, 0, false, r)) { routes::record(ri.qkey, ri.route, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); return r; }
            AutoOptions o = opt; o.dense_out = true;
            NdVec y = std::move(run_auto(E, args, info, o).dense);
            routes::record(ri.qkey, ri.route, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            return y;
        }
    }
    if (E.valid && dense_mp(E, args, info, opt, nullptr, 0, false, r)) return r;
    if (E.valid && chain_route(E, args, info, opt, nullptr, 0, false, r)) return r;
    AutoOptions o = opt; o.dense_out = true;
    return std::move(run_auto(E, args, info, o).dense);
}
NdVec einsum_auto_dense(std::string_view equation, const std::vector<Arg>& args, PlanInfo* info, const AutoOptions& opt) {
    const Equation* E = compile_equation(equation);
    if (!E || !E->valid) throw std::invalid_argument("einsum_auto: unsupported equation");
    return einsum_auto_dense(*E, args, info, opt);
}
void einsum_auto_dense_into(const Equation& E, const std::vector<Arg>& args, float* out, std::size_t out_n, bool accumulate, PlanInfo* info, const AutoOptions& opt) {
    if (!out) throw std::invalid_argument("einsum_auto_dense_into: null output");
    for (const Arg& a : args) {   // the output must not overlap an input (the routes write while they read)
        auto overlaps = [&](const float* p, std::size_t n) { return p && p < out + out_n && out < p + n; };
        if (a.dense && overlaps(a.dense, static_cast<std::size_t>(std::accumulate(a.dense_dims.begin(), a.dense_dims.end(), std::int64_t{1}, std::multiplies<>{})))) throw std::invalid_argument("einsum_auto_dense_into: the output overlaps an input");
        if (a.sparse && overlaps(a.sparse->val.data(), a.sparse->val.size())) throw std::invalid_argument("einsum_auto_dense_into: the output overlaps an input");
    }
    NdVec r;
    if (E.valid && dense_mp(E, args, info, opt, out, out_n, accumulate, r)) return;
    if (E.valid && chain_route(E, args, info, opt, out, out_n, accumulate, r)) return;
    NdVec y = einsum_auto_dense(E, args, info, opt);   // general planner: its result is copied (or added) into the caller's buffer
    if (y.size() != out_n) throw std::invalid_argument("einsum_auto_dense_into: the output buffer has the wrong size");
    const float* yv = y.values().data();
    if (accumulate) for (std::size_t i = 0; i < out_n; ++i) out[i] += yv[i]; else std::memcpy(out, yv, out_n * sizeof(float));
}
void einsum_auto_dense_into(std::string_view equation, const std::vector<Arg>& args, float* out, std::size_t out_n, bool accumulate, PlanInfo* info, const AutoOptions& opt) {
    const Equation* E = compile_equation(equation);
    if (!E || !E->valid) throw std::invalid_argument("einsum_auto: unsupported equation");
    einsum_auto_dense_into(*E, args, out, out_n, accumulate, info, opt);
}
namespace {
AutoResult run_auto(const Equation& E, const std::vector<Arg>& args, PlanInfo* info, const AutoOptions& opt, const StreamCfg* sc) {
    const std::string_view equation = eq_text(E);   // text only for the dumps (PlanInfo) and the join edge
    PlanInfo local;
    PlanInfo& I = info ? *info : local;
    I = PlanInfo{};
    const DispatchConstants& K = dispatch_constants();
    if (!E.valid || E.nin != args.size()) throw std::invalid_argument("einsum_auto: operand count does not match the equation");
    const LabSeq outl = labels_of_output(E);   // label ids, no text: every label below is the equation's id
    const std::size_t n = args.size();
    if (n == 0 || n > static_cast<std::size_t>(csf::kMaxOps)) throw std::invalid_argument("einsum_auto: unsupported operand count");
    auto t_an = Clock::now();

    std::vector<Op> ops(n);
    Ext ext{};                          // extent by label id; ext_mask = the known ones. Filled by fill_ext(): at a plan miss and before a dense execution (a hit on the join needs none of it)
    std::uint64_t ext_mask = 0;
    bool any_sparse = false;
    for (std::size_t k = 0; k < n; ++k) {
        const Arg& a = args[k];
        if (a.derived || a.ones) throw std::invalid_argument("einsum_auto: derived / ones operands belong to the backward pass");
        Op& o = ops[k];
        o.lab = labels_of_operand(E, k);
        if (a.sparse) { o.sp = a.sparse; o.dims = a.sparse->dims; }
        else if (a.nc_sparse) { o.own = std::make_unique<Coo>(a.nc_sparse->to_coo()); o.sp = o.own.get(); o.dims = o.own->dims; }
        else if (a.dense) { o.dn = a.dense; o.dims = a.dense_dims; }
        else throw std::invalid_argument("einsum_auto: empty operand");
        if (o.dims.size() != static_cast<std::size_t>(o.lab.n)) throw std::invalid_argument("einsum_auto: operand rank does not match its labels");
        any_sparse = any_sparse || o.sp;
        if (std::popcount(o.lab.mask) != o.lab.n) {   // a repeated label inside one operand is outside the dense-plan machinery: the join (or its error) handles it as before
                    I.strategy = Strategy::SparseJoin; I.equation = std::string(equation); I.why = "repeated label inside an operand: join only";
                    auto t = Clock::now();
                    AutoResult ar;
                    ar.coo = einsum(E, args);
                    I.exec_ms = ms_since(t);
                    if (opt.dense_out) { IntShape osh(ar.coo.dims.begin(), ar.coo.dims.end()); ar.dense = NdVec(osh); for (std::size_t i = 0; i < ar.coo.key.size(); ++i) ar.dense.values().data()[ar.coo.key[i]] = ar.coo.val[i]; }
                    return ar;
                }
    }
    bool ext_done = false;
    auto fill_ext = [&]() {
        if (ext_done) return;
        ext_done = true;
        for (auto& o : ops)
            for (std::size_t q = 0; q < static_cast<std::size_t>(o.lab.n); ++q) {
                const std::size_t l = o.lab.v[q];
                if (!((ext_mask >> l) & 1u)) { ext_mask |= std::uint64_t{1} << l; ext[l] = o.dims[q]; }
                else if (ext[l] != o.dims[q]) throw std::invalid_argument("einsum_auto: label extent mismatch");
            }
        if (outl.mask & ~ext_mask) throw std::invalid_argument("einsum_auto: output label not in any operand");
    };

    // ---- plan cache lookup (the pattern hash of a sparse operand is cached in the tensor: one pass at the first call, then free) ----
    const unsigned long long budget0 = memory::budget_bytes();
    unsigned long long bucket = 0;
    for (unsigned long long b = budget0; b > 1; b >>= 1) ++bucket;   // log2: a budget that moves by < 2x keeps its plans
    // 128-bit key from two independent mixes of the same fields (no allocation on the hot path)
    std::uint64_t h1 = 0x9E3779B97F4A7C15ull, h2 = 0xC2B2AE3D27D4EB4Full;
    auto feed = [&](std::uint64_t v) { h1 = (h1 ^ v) * 0xFF51AFD7ED558CCDull; h1 ^= h1 >> 29; h2 = (h2 + v + 0x165667B19E3779F9ull) * 0xC4CEB9FE1A85EC53ull; h2 ^= h2 >> 31; };
    feed(E.id ? E.id : structure_hash(E));
    feed(static_cast<std::uint64_t>(opt.force + 2)); feed(opt.prereduce); feed(opt.prefilter); feed(static_cast<std::uint64_t>(opt.page));
    feed(static_cast<std::uint64_t>(opt.tile_extent)); feed(bucket); feed(static_cast<std::uint64_t>(opt.explore_after)); feed(opt.dense_out); feed(opt.mirror);
    // ---- header key: everything the cost model reads below the statistics threshold is in the tensors' HEADERS (dims, nnz, stored order, mirror), so a small problem is keyed
    // without the O(nnz) pattern hash. A plan is stored under it only when it carries nothing pattern-specific (no pruned pages), see below.
    const DispatchConstants& Kh = dispatch_constants();
    bool small = true;
    for (auto& o : ops) {
        if (o.sp) { if (static_cast<double>(o.sp->nnz()) >= Kh.stats_min_nnz) small = false; }
        else if (dense_numel_of(o) > 4e6) small = false;
    }
    for (auto& o : ops) {
        feed(o.sp ? 1 : 2);
        for (auto d : o.dims) feed(static_cast<std::uint64_t>(d));
        if (o.sp) { feed(o.sp->nnz()); for (int a : o.sp->order()) feed(static_cast<std::uint64_t>(a) + 77); feed(o.sp->has_dense_mirror()); }
    }
    const std::pair<std::uint64_t, std::uint64_t> hkey{h1 ^ 0xA5A5A5A5A5A5A5A5ull, h2 + 0x5A5A5A5A5A5A5A5Aull};
    std::shared_ptr<Plan> plan;
    bool header_hit = false;
    if (opt.use_cache && small) { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); auto it = g_cache.find(hkey); if (it != g_cache.end()) { plan = it->second; header_hit = true; } }
    std::pair<std::uint64_t, std::uint64_t> key = hkey;
    if (!plan) {   // full key: the header fields above plus the pattern hash of every sparse operand (one pass at the first call, then cached in the tensor)
        for (auto& o : ops) if (o.sp) feed(o.sp->pattern_hash());
        key = {h1, h2};
        if (opt.use_cache) { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); auto it = g_cache.find(key); if (it != g_cache.end()) plan = it->second; }
    }
    const bool hit = plan != nullptr;
    I.cache_hit = hit;
    I.header_hit = header_hit;

    auto dense_numel = [&](const Op& o) { double m = 1; for (auto d : o.dims) m *= static_cast<double>(d); return m; };
    auto reduce_ops = [&](const std::vector<LabSeq>& keep, const std::vector<Equation>& red_eq) {
        const auto t = Clock::now();
        int cnt = 0;
        for (std::size_t k = 0; k < n; ++k) if (prereduce_op(ops[k], keep[k], red_eq[k])) ++cnt;
        I.prereduce_ms = ms_since(t);
        return cnt;
    };

    if (hit) {
        reduce_ops(plan->keep, plan->red_eq);   // values changed since the plan was made: the reduced operands are recomputed, their pattern is the same
        I.prereduced_operands = plan->prereduced;
    } else {
        fill_ext();
        plan = std::make_shared<Plan>();
        plan->budget_bucket = bucket;
        // ---- 0. private labels: PRICED, not always applied ----
        plan->keep.resize(n);
        plan->red_eq.resize(n);
        for (std::size_t k = 0; k < n; ++k) plan->keep[k] = ops[k].lab;
        if (opt.prereduce && n >= 2 && any_sparse) {
            std::array<int, kEqMaxLabels> cnt{};
            for (auto& o : ops) for (int q = 0; q < o.lab.n; ++q) ++cnt[o.lab.v[static_cast<std::size_t>(q)]];
            std::vector<LabSeq> cand(n);
            bool any_priv = false;
            for (std::size_t k = 0; k < n; ++k) {
                for (int q = 0; q < ops[k].lab.n; ++q) { const int c = ops[k].lab.v[static_cast<std::size_t>(q)]; if (cnt[static_cast<std::size_t>(c)] > 1 || outl.has(c)) cand[k].add(c); }
                any_priv = any_priv || (!same_labels(cand[k], ops[k].lab) && cand[k].n > 0);
            }
            if (any_priv) {
                std::vector<IntShape> sh0;
                std::vector<double> rho0(n, 1.0);
                std::vector<bool> mask0(n, false);
                for (std::size_t k = 0; k < n; ++k) {
                    IntShape s;
                    for (auto d : ops[k].dims) s.push_back(d);
                    sh0.push_back(s);
                    if (ops[k].sp) { mask0[k] = true; const double nm = dense_numel(ops[k]); rho0[k] = nm > 0 ? static_cast<double>(ops[k].sp->nnz()) / nm : 0; }
                }
                const NdVec::EinsumCost e0 = NdVec::estimate_einsum_cost(E, sh0, rho0, mask0, true);   // the operands still carry the equation's own labels here
                for (std::size_t k = 0; k < n; ++k) {
                    if (same_labels(cand[k], ops[k].lab) || cand[k].n == 0) continue;
                    double kn = 1, priv = 1;
                    for (std::size_t a = 0; a < static_cast<std::size_t>(ops[k].lab.n); ++a) (cand[k].has(ops[k].lab.v[a]) ? kn : priv) *= static_cast<double>(ops[k].dims[a]);
                    bool red;
                    if (ops[k].sp) {   // multiplicity of the private fibres: nnz / expected distinct kept coordinates (uniform occupancy)
                        const double nz = static_cast<double>(ops[k].sp->nnz());
                        const double distinct = kn * (1.0 - std::exp(-nz / std::max(1.0, kn)));
                        red = nz >= 1.5 * std::max(1.0, distinct);
                    } else {           // O(numel) pass against the join's own enumeration of the private label for the rows it visits
                        const double rows = std::min(kn, std::max(1.0, e0.out_cells));
                        red = dense_numel(ops[k]) * K.reduce_dense_ns < rows * priv * K.inner_visit_ns;
                    }
                    if (red) {
                        plan->keep[k] = cand[k];
                        const LabelList in1[1] = {ops[k].lab.list()};
                        if (!derive_equation(E, in1, cand[k].list(), plan->red_eq[k])) throw std::invalid_argument("einsum_auto: reduction equation too large");
                        plan->red_ns += ops[k].sp ? static_cast<double>(ops[k].sp->nnz()) * K.reduce_sparse_ns : dense_numel(ops[k]) * K.reduce_dense_ns;   // measured: star
                        if (ops[k].sp) plan->red_sparse_nnz += static_cast<double>(ops[k].sp->nnz()); else plan->red_dense_elems += dense_numel(ops[k]);
                    }
                }
            }
        }
        plan->prereduced = reduce_ops(plan->keep, plan->red_eq);
        I.prereduced_operands = plan->prereduced;
    }
    // the contraction of the (pre-reduced) operands: the caller's own Equation, or the one derived from the reduced label lists (once, at the plan; no text is built per call)
    if (!hit && plan->prereduced) {
        LabSeq ls[kEqMaxOps]; LabelList lists[kEqMaxOps];
        for (std::size_t k = 0; k < n; ++k) { ls[k] = ops[k].lab; lists[k] = ls[k].list(); }
        if (!derive_equation(E, std::span<const LabelList>(lists, n), outl.list(), plan->eq_used)) throw std::invalid_argument("einsum_auto: reduced equation too large");
    }
    const Equation& Eu = plan->prereduced ? plan->eq_used : E;
    I.equation.assign(Eu.text.data(), Eu.text_len);

    std::vector<IntShape> sh;
    unsigned long long resident = 0;
    for (auto& o : ops) {
        IntShape s;
        for (auto d : o.dims) s.push_back(d);
        sh.push_back(std::move(s));
        resident += o.sp ? o.sp->bytes() : memory::dense_bytes(static_cast<unsigned long long>(dense_numel(o)), 4);
    }
    I.budget_bytes = budget0;
    if (opt.dense_out) {   // the caller asked for a dense result: it must fit (the sparse result stays available through einsum_auto)
        double on = 1;
        fill_ext();
        for (int q = 0; q < outl.n; ++q) on *= static_cast<double>(ext[outl.v[static_cast<std::size_t>(q)]]);
        memory::require(memory::dense_bytes(static_cast<unsigned long long>(std::min(on, 1.8e19)), 4), resident, "einsum_auto_dense");
    }

    auto full_kept = [&](const Plan& pl) {
        KeptTab kp;
        for (std::size_t c = 0; c < static_cast<std::size_t>(kEqMaxLabels); ++c) {
            if ((pl.kept_mask >> c) & 1u) kp[c] = pl.kept[c];
            else if ((ext_mask >> c) & 1u) kp[c].E = ext[c];
        }
        return kp;
    };

    if (!hit) {
        Plan& pl = *plan;
        std::vector<double> rho(n, 1.0);
        std::vector<bool> mask(n, false);
        for (std::size_t k = 0; k < n; ++k) if (ops[k].sp) { mask[k] = true; const double nm = dense_numel(ops[k]); rho[k] = nm > 0 ? static_cast<double>(ops[k].sp->nnz()) / nm : 0; }
        auto sparse_total = [&](const NdVec::EinsumCost& e) { return e.sparse_ns >= 1e299 ? kInf : e.sparse_ns + (opt.dense_out ? K.dense_target * e.out_elems + K.dense_target_far * std::max(0.0, e.out_elems - K.llc_cells) : K.out_cell * e.out_cells); };
        auto dense_total = [&](const NdVec::EinsumCost& e) {
            double conv = K.zero * e.sparse_numel + K.scatter * e.sparse_nnz;   // densify of the sparse operands ...
            for (std::size_t k = 0; k < n; ++k)
                if (ops[k].sp) conv += K.zero_far * std::max(0.0, dense_numel(ops[k]) - K.llc_cells);   // ... plus the beyond-cache surcharge of a large image
            for (std::size_t k = 0; k < n; ++k)                                  // ... except the ones that already have (or will keep) a dense mirror: they cost nothing on a repeat call
                if (ops[k].sp && ops[k].sp->has_dense_mirror()) conv -= K.zero * dense_numel(ops[k]) + K.zero_far * std::max(0.0, dense_numel(ops[k]) - K.llc_cells) + K.scatter * static_cast<double>(ops[k].sp->nnz());
            return e.dense_ns + std::max(0.0, conv) + (opt.dense_out ? 0.0 : K.extract_scan * e.out_elems + K.extract_nnz * std::min(e.out_cells, e.out_elems) + K.extract_mis * 2.0 * [&] { const double p = e.out_elems > 0 ? std::min(1.0, e.out_cells / e.out_elems) : 0.0; return p * (1.0 - p) * e.out_elems; }());
        };
        std::vector<bool> idxd(n, false);
        for (std::size_t k = 0; k < n; ++k) idxd[k] = ops[k].sp && ops[k].sp->index_cached();
        NdVec::set_dense_gemm_model(K.gemm_call_ns, K.gemm_mac_ns, K.dense_kn_ns, 0.0, K.gemm_ridge_n, K.gemm_naive_ns, K.dense_perm_ns, K.dense_alloc_ns, K.dense_alloc_far_ns, K.llc_cells, K.dense_node_model);
        NdVec::EinsumCost est = NdVec::estimate_einsum_cost(Eu, sh, rho, mask, true, idxd);
        // header-only bound: a join pays at least one step of fixed cost, whatever the data. If the density-model dense route (header-only inputs: dims, nnz) is already
        // below that floor, the data-driven plan cannot change the decision, so it is skipped (cost first; exact, no margin needed because the floor is a lower bound)
        bool header_decided = false, header_join = false;
        if (small && any_sparse && opt.force < 0) {
            const double d_hdr = dense_total(est);
            const double floor_ns = K.join_fixed_us * 1e3;
            if (d_hdr < floor_ns) header_decided = true;
            else if (n == 2 && K.join_visit_ns > 0) {
                // one sparse x one dense operand: the join's leaves are exactly nnz and its inner work exactly nnz * (extent of the dense-only labels), both read from the headers;
                // the visits lie between nnz (last depth) and rank * nnz (every depth distinct). That makes the join cost an interval; the dense estimate must clear it by a margin
                // (held-out rms log error of the dense model ~0.25 => 1.5x) before the data-driven plan is skipped.
                const Op* sp = ops[0].sp ? &ops[0] : (ops[1].sp ? &ops[1] : nullptr);
                const Op* dn = (sp == &ops[0]) ? &ops[1] : &ops[0];
                if (sp && !dn->sp) {
                    double rin = 1;
                    for (std::size_t q = 0; q < static_cast<std::size_t>(dn->lab.n); ++q) if (sp->lab.find(dn->lab.v[q]) == std::string::npos) rin *= static_cast<double>(dn->dims[q]);
                    const double nz = static_cast<double>(sp->sp->nnz());
                    const double outs = [&] { double v = 1; fill_ext(); for (int q = 0; q < outl.n; ++q) v *= static_cast<double>(ext[outl.v[static_cast<std::size_t>(q)]]); return v; }();
                    const double out_hi = std::min(outs, nz * rin), mac = K.join_mac_ns * nz * rin;
                    const double out_term_hi = opt.dense_out ? K.dense_target * outs + K.dense_target_far * std::max(0.0, outs - K.llc_cells) : K.out_cell * out_hi;
                    const double s_lo = floor_ns + K.join_visit_ns * nz + mac;
                    const double s_hi = floor_ns + K.join_visit_ns * nz * static_cast<double>(static_cast<std::size_t>(sp->lab.n)) + mac + out_term_hi;
                    constexpr double kMargin = 1.5;
                    if (d_hdr * kMargin < s_lo) header_decided = true;                 // dense decisive
                    else if (s_hi * kMargin < d_hdr) { header_decided = true; header_join = true; }   // join decisive
                }
            }
        }
        I.header_decided = header_decided;
        if (any_sparse && K.join_visit_ns > 0 && !header_decided) {   // data-driven join estimate: the executor's own loop order and tuple counts (measured prefix counts), no density model
            try {
                std::vector<coo::Arg> ar(n);
                for (std::size_t k = 0; k < n; ++k) { if (ops[k].sp) ar[k].sparse = ops[k].sp; else { ar[k].dense = ops[k].dn; ar[k].dense_dims = ops[k].dims; } }
                const coo::JoinPlan jp = coo::plan_einsum(Eu, ar);
                pl.jplan = jp;
                if (jp.single || jp.pairwise) {   // t = alpha*steps + beta_v*visits + beta_m*inner elements + beta_c*intermediate cells (the output term is added by sparse_total)
                    est.sparse_ns = K.join_fixed_us * 1e3 * jp.steps + K.join_visit_ns * jp.visits + (jp.inner_nd >= 2 ? K.join_mac_multi_ns * jp.inner_nd : K.join_mac_ns) * jp.inner + K.join_cell_ns * jp.interm_cells;   // >= 2 dense factors in the inner row: generic multi-factor kernel, one multiply and one strided load per factor and element
                    est.out_cells = std::min(est.out_cells, jp.out_cells);
                }
            } catch (const std::exception&) {}   // planning failure: keep the density estimate
        }
        const double s_ns = (any_sparse && (!header_decided || header_join)) ? sparse_total(est) : kInf;
        double d_ns = header_join ? kInf : dense_total(est);
        pl.est_out_cells = est.out_cells;
        pl.est_sparse = s_ns + pl.red_ns; pl.est_dense_unf = d_ns + pl.red_ns;

        // ---- 1. lossy page prefilter, only when dense is a contender ----
        KeptTab kept = full_kept(pl);
        NdVec::EinsumCost est_d = est;
        std::vector<IntShape> sh_d = sh;
        const bool contender = opt.force == 1 || opt.force == 2 || !any_sparse || d_ns < K.dense_gate * s_ns;
        bool worth_filtering = true;
        if (opt.prefilter && any_sparse && contender && opt.force != 0) {   // a strided sample first: if it already fills every page of every label, nothing will be pruned
            const std::int64_t pg0 = std::max(1, opt.page);
            worth_filtering = false;
            for (auto& o : ops) {
                if (!o.sp || worth_filtering) continue;
                const Dec dec(*o.sp);
                const std::size_t m = o.sp->key.size();
                std::vector<std::vector<std::uint8_t>> bits(static_cast<std::size_t>(o.lab.n));
                std::size_t max_pages = 1;
                for (std::size_t a = 0; a < static_cast<std::size_t>(o.lab.n); ++a) {
                    bits[a].assign(static_cast<std::size_t>((ext[o.lab.v[a]] + pg0 - 1) / pg0), 0);
                    max_pages = std::max(max_pages, bits[a].size());
                }
                // pseudo-random positions (a fixed stride aliases with power-of-two extents: stride 256 over a row of 512 sees two columns and never fills the label's pages, so the exact pass ran
                // for nothing - 11 ms on a 1M-entry tensor). A sample that fills every page proves that nothing is prunable; one that does not only triggers the exact pass.
                auto smix = [](std::uint64_t v) { v += 0x9E3779B97F4A7C15ull; v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull; v = (v ^ (v >> 27)) * 0x94D049BB133111EBull; return v ^ (v >> 31); };   // splitmix64: a multiplicative stride is correlated with extents that share its factors
                const std::size_t ns = std::min<std::size_t>(m, std::min<std::size_t>(1u << 16, std::max<std::size_t>(4096, 16 * max_pages)));
                std::int64_t co[csf::kMaxDepth];
                for (std::size_t j = 0; j < ns; ++j) {
                    const std::size_t i = ns == m ? j : static_cast<std::size_t>(smix(j + 1) % m);
                    dec(o.sp->key[i], co);
                    for (std::size_t a = 0; a < static_cast<std::size_t>(o.lab.n); ++a) bits[a][static_cast<std::size_t>(co[a] / pg0)] = 1;
                }
                for (auto& b : bits) for (auto x : b) if (!x) { worth_filtering = true; break; }
            }
        }
        if (opt.prefilter && any_sparse && contender && opt.force != 0 && (worth_filtering || opt.force >= 0)) {
            const auto t = Clock::now();
            const std::int64_t pg = std::max(1, opt.page);
            std::array<std::vector<std::uint8_t>, kEqMaxLabels> allowed;   // by label id; 1 = page may hold a join cell
            for (std::size_t c = 0; c < static_cast<std::size_t>(kEqMaxLabels); ++c) if ((ext_mask >> c) & 1u) allowed[c].assign(static_cast<std::size_t>((ext[c] + pg - 1) / pg), 1);
            for (auto& o : ops) {
                if (!o.sp) continue;
                const Dec dec(*o.sp);
                std::vector<std::vector<std::uint8_t>> bits(static_cast<std::size_t>(o.lab.n));
                for (std::size_t a = 0; a < static_cast<std::size_t>(o.lab.n); ++a) bits[a].assign(allowed[o.lab.v[a]].size(), 0);
                std::int64_t co[csf::kMaxDepth];
                for (std::size_t i = 0; i < o.sp->key.size(); ++i) {
                    dec(o.sp->key[i], co);
                    for (std::size_t a = 0; a < static_cast<std::size_t>(o.lab.n); ++a) bits[a][static_cast<std::size_t>(co[a] / pg)] = 1;
                }
                for (std::size_t a = 0; a < static_cast<std::size_t>(o.lab.n); ++a) {
                    auto& al = allowed[o.lab.v[a]];
                    for (std::size_t q = 0; q < al.size(); ++q) al[q] &= bits[a][q];
                }
            }
            double frac = 1;
            bool pruned = false;
            for (std::size_t c = 0; c < static_cast<std::size_t>(kEqMaxLabels); ++c) {
                if (!((ext_mask >> c) & 1u)) continue;
                const std::int64_t e = ext[c];
                const auto& al = allowed[c];
                std::int64_t cntk = 0;
                for (std::int64_t x = 0; x < e; ++x) cntk += al[static_cast<std::size_t>(x / pg)];
                if (cntk == e) continue;
                pruned = true;
                Kept& kk = kept[c];
                kk.ident = false;
                kk.inv.assign(static_cast<std::size_t>(e), -1);
                for (std::int64_t x = 0; x < e; ++x)
                    if (al[static_cast<std::size_t>(x / pg)]) { kk.inv[static_cast<std::size_t>(x)] = static_cast<std::int32_t>(kk.list.size()); kk.list.push_back(static_cast<std::int32_t>(x)); }
                frac *= e > 0 ? static_cast<double>(cntk) / static_cast<double>(e) : 1.0;
                pl.kept[c] = kk;
                pl.kept_mask |= std::uint64_t{1} << c;
            }
            pl.prefiltered = true; pl.kept_fraction = frac;
            if (pruned) {
                Ext ext2{};
                for (std::size_t c = 0; c < static_cast<std::size_t>(kEqMaxLabels); ++c) if ((ext_mask >> c) & 1u) ext2[c] = kept[c].size();
                sh_d = shapes_of(ops, ext2);
                std::vector<double> rho2(n, 1.0);
                for (std::size_t k = 0; k < n; ++k) {
                    if (!ops[k].sp) continue;
                    const Dec dec(*ops[k].sp);
                    std::int64_t co[csf::kMaxDepth];
                    std::size_t surv = 0;
                    for (std::size_t i = 0; i < ops[k].sp->key.size(); ++i) {
                        dec(ops[k].sp->key[i], co);
                        bool ok = true;
                        for (std::size_t a = 0; a < static_cast<std::size_t>(ops[k].lab.n) && ok; ++a) ok = kept[ops[k].lab.v[a]].new_of(co[a]) >= 0;
                        surv += ok;
                    }
                    double numel = 1;
                    for (auto s : sh_d[k]) numel *= static_cast<double>(s);
                    rho2[k] = numel > 0 ? static_cast<double>(surv) / numel : 0;
                }
                est_d = NdVec::estimate_einsum_cost(Eu, sh_d, rho2, mask, true, idxd);
                d_ns = dense_total(est_d);
                for (std::size_t k = 0; k < n; ++k) if (!ops[k].sp) {   // gather of a dense operand's kept slice
                    double nm = 1;
                    for (auto s : sh_d[k]) nm *= static_cast<double>(s);
                    d_ns += 1.0 * nm;
                }
            }
            I.prefilter_ms = ms_since(t);
        }
        pl.est_dense = d_ns + pl.red_ns;
        const double peak_bytes = 4.0 * est_d.dense_peak_elems;
        pl.peak = peak_bytes;
        pl.dense_fits = memory::fits(static_cast<unsigned long long>(std::min(peak_bytes, 1.8e19)), resident);

        // ---- 2. tile plan: the largest slab of an output label whose dense plan fits ----
        bool tiles_done = false, tiles_ok = false;
        auto plan_tiles = [&]() {
            if (tiles_done) return tiles_ok;
            tiles_done = true;
            for (int qo = 0; qo < outl.n; ++qo) {
                const int l = outl.v[static_cast<std::size_t>(qo)];
                const std::int64_t Ex = kept[static_cast<std::size_t>(l)].size();
                if (Ex <= 0) continue;
                auto peak_for = [&](std::int64_t t) {
                    std::vector<IntShape> s2 = sh_d;
                    for (std::size_t k = 0; k < n; ++k) for (std::size_t a = 0; a < static_cast<std::size_t>(ops[k].lab.n); ++a) if (ops[k].lab.v[a] == l) s2[k][a] = t;
                    return 4.0 * NdVec::estimate_einsum_cost(Eu, s2, std::vector<double>(n, 1.0), std::vector<bool>(n, false), true).dense_peak_elems;
                };
                auto fits_t = [&](std::int64_t t) { return memory::fits(static_cast<unsigned long long>(std::min(peak_for(t), 1.8e19)), resident); };
                if (!fits_t(1)) continue;
                std::int64_t lo = 1, hi = Ex;
                while (lo < hi) { const std::int64_t mid = (lo + hi + 1) / 2; if (fits_t(mid)) lo = mid; else hi = mid - 1; }
                pl.tile_l = l; pl.chunk = lo; pl.tiles = (Ex + lo - 1) / lo;
                tiles_ok = true;
                return true;
            }
            return false;
        };
        Strategy strat = Strategy::SparseJoin;
        if (opt.force >= 0) {
            strat = static_cast<Strategy>(opt.force);
            pl.why = "forced";
            if (strat == Strategy::DenseFull && !pl.dense_fits) throw memory::OutOfBudget("einsum_auto: forced DenseFull does not fit in the memory budget");
            if (strat == Strategy::DenseTiled && !plan_tiles()) throw memory::OutOfBudget("einsum_auto: no slab of any output label fits in the memory budget");
            if (strat == Strategy::SparseJoin && !any_sparse) throw std::invalid_argument("einsum_auto: no sparse operand for the join");
            if (strat == Strategy::DenseTiled && opt.tile_extent > 0) { pl.chunk = std::min(opt.tile_extent, kept[pl.tile_l].size()); pl.tiles = (kept[pl.tile_l].size() + pl.chunk - 1) / pl.chunk; }
        } else if (!any_sparse) {
            if (pl.dense_fits) { strat = Strategy::DenseFull; pl.why = "no sparse operand"; }
            else if (plan_tiles()) { strat = Strategy::DenseTiled; pl.why = "no sparse operand; tiled to fit memory"; }
            else throw memory::OutOfBudget("einsum_auto: dense problem does not fit and cannot be tiled");
        } else if (pl.dense_fits) {
            if (d_ns < s_ns) { strat = Strategy::DenseFull; pl.why = "dense estimate below sparse estimate"; }
            else pl.why = "sparse estimate below dense estimate";
        } else {
            if (plan_tiles() && d_ns + static_cast<double>(pl.tiles) * K.tile_overhead < s_ns) { strat = Strategy::DenseTiled; pl.why = "dense does not fit; tiled dense still beats the join"; }
            else { pl.why = "dense does not fit in the budget; the join needs no dense tensor"; }
        }
        pl.strat = strat;
        // the alternative that execution feedback may switch to (exact either way): the join <-> the dense form that fits
        if (opt.force < 0 && any_sparse) {
            if (strat == Strategy::SparseJoin) {
                if (pl.dense_fits) { pl.alt = Strategy::DenseFull; pl.has_alt = true; }
                else if (plan_tiles()) { pl.alt = Strategy::DenseTiled; pl.has_alt = true; }
            } else { pl.alt = Strategy::SparseJoin; pl.has_alt = true; }
        }
        if (strat != Strategy::DenseTiled && !(pl.has_alt && pl.alt == Strategy::DenseTiled)) { pl.tile_l = -1; pl.chunk = 0; pl.tiles = 1; }
        if (opt.use_cache && opt.force < 0 && pl.has_alt) {   // persisted measurements of an earlier run refine the choice (they never replace the model: no hint = the model's plan)
            logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
            auto hit = g_hints.find(key);
            if (hit != g_hints.end()) {
                const auto& m = hit->second;
                const int s = static_cast<int>(pl.strat), a = static_cast<int>(pl.alt);
                pl.meas[0] = m[0]; pl.meas[1] = m[1]; pl.meas[2] = m[2];
                if (m[s] > 0 && m[a] > 0 && m[a] < 0.9 * m[s]) { std::swap(pl.strat, pl.alt); pl.why += "; persisted measurements prefer the alternative"; }
            }
        }
        if (opt.use_cache) { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); if (g_cache.size() >= kCacheCap) g_cache.clear(); g_cache[key] = plan; if (small && plan->kept_mask == 0) g_cache[hkey] = plan; }   // nothing pattern-specific in the plan: valid for every pattern with this header
    }
    Plan& pl = *plan;

    // ---- which strategy runs this time: the plan's, or its alternative while the plan is still measuring ----
    Strategy run = pl.strat;
    bool explored = false;
    if (opt.force < 0 && pl.has_alt && opt.explore_after > 0 && !routes::cold()) {
        const int s = static_cast<int>(pl.strat), a = static_cast<int>(pl.alt);
        if (pl.runs[a] < 2 && pl.runs[s] >= opt.explore_after) { run = pl.alt; explored = true; }
    }
    I.strategy = run; I.explored = explored;
    I.join_plan = pl.jplan;
    I.reduce_sparse_nnz = pl.red_sparse_nnz; I.reduce_dense_elems = pl.red_dense_elems;
    I.est_sparse_ns = pl.est_sparse; I.est_dense_ns = pl.est_dense; I.est_dense_unfiltered_ns = pl.est_dense_unf;
    I.est_out_cells = pl.est_out_cells; I.dense_peak_bytes = pl.peak; I.dense_fits = pl.dense_fits; I.prefiltered = pl.prefiltered; I.kept_fraction = pl.kept_fraction; I.why = pl.why;
    I.analyse_ms = ms_since(t_an) - I.prereduce_ms - I.prefilter_ms;

    // ---- 3. execute ----
    const auto t_ex = Clock::now();
    AutoResult result;
    if (run == Strategy::SparseJoin) {
        // never SIGKILL: a sparse result of E cells needs ~ (key + value) x E twice over (per-thread parts, then the merged block); refuse it up front when it cannot fit
        // (the result is what the caller asked for, so the test is against the free physical memory, not against the 70% budget of the temporaries)
        if (!sc && !opt.dense_out && pl.est_out_cells > 0 && memory::available_bytes() > 0 && pl.est_out_cells * 48.0 > static_cast<double>(memory::available_bytes()))
            throw memory::OutOfBudget("einsum_auto: the sparse result (~" + std::to_string(static_cast<unsigned long long>(pl.est_out_cells)) + " cells, ~" + std::to_string(static_cast<unsigned long long>(pl.est_out_cells * 48.0 / 1e6)) +
                                      " MB with the sink, its growth and the merged block) does not fit in the free memory (" + std::to_string(memory::available_bytes() / 1000000) + " MB); consume it with einsum_auto_stream, or contract more labels");
        std::vector<Arg> ar(n);
        for (std::size_t k = 0; k < n; ++k) {
            if (ops[k].sp) ar[k].sparse = ops[k].sp;
            else { ar[k].dense = ops[k].dn; ar[k].dense_dims = ops[k].dims; }
        }
        if (sc) {   // streaming: the join runs lazily, pulled by the consumer
            auto jc = std::make_unique<JoinCursor>();
            jc->es = einsum_stream(Eu, ar, pl.est_out_cells, sc->partial);
            jc->ops = std::move(ops);
            jc->cap = sc->cap;
            jc->dims = jc->es->dims();
            jc->sorted = jc->es->sorted();
            jc->unique = jc->es->unique();
            I.exec_ms = ms_since(t_ex);
            AutoResult r;
            r.cursor = std::move(jc);
            return r;
        }
        bool done = false;
        if (opt.dense_out) {   // accumulate straight into the dense output (single-join plans)
            fill_ext();
            IntShape osh;
            for (int q = 0; q < outl.n; ++q) osh.push_back(ext[outl.v[static_cast<std::size_t>(q)]]);
            NdVec y(osh);
            if (einsum_into(Eu, ar, y.values().data())) { result.dense = std::move(y); done = true; }
        }
        if (!done) result.coo = einsum(Eu, ar);
        if (opt.dense_out && !done) {
            IntShape osh(result.coo.dims.begin(), result.coo.dims.end());
            result.dense = NdVec(osh);
            float* po = result.dense.values().data();
            for (std::size_t i = 0; i < result.coo.key.size(); ++i) po[result.coo.key[i]] = result.coo.val[i];
            result.coo = Coo();
        }
    } else {
        fill_ext();
        const KeptTab kept = full_kept(pl);
        if (sc) {   // streaming: one slab per pull
            auto dc = std::make_unique<DenseCursor>();
            dc->ops = std::move(ops);
            dc->out = outl; dc->eq = Eu; dc->kept = kept; dc->ext = ext; dc->cap = sc->cap; dc->mirror = opt.mirror;
            if (run == Strategy::DenseTiled) { dc->tile = pl.tile_l; dc->chunk = pl.chunk; I.tile_label = E.chr[static_cast<std::size_t>(pl.tile_l)]; I.tile_extent = pl.chunk; I.tiles = pl.tiles; }
            for (int q = 0; q < outl.n; ++q) dc->dims.push_back(ext[outl.v[static_cast<std::size_t>(q)]]);
            dc->sorted = run != Strategy::DenseTiled || outl.n == 0 || pl.tile_l == outl.v[0];
            I.exec_ms = ms_since(t_ex);
            AutoResult r;
            r.cursor = std::move(dc);
            return r;
        }
        DenseRun R{ops, outl, kept, Eu};
        R.mirror = opt.mirror;
        if (run == Strategy::DenseTiled) { R.tile = pl.tile_l; R.chunk = pl.chunk; I.tile_label = E.chr[static_cast<std::size_t>(pl.tile_l)]; I.tile_extent = pl.chunk; I.tiles = pl.tiles; }
        std::vector<std::uint64_t> keys;
        std::vector<float> vals;
        R.run(keys, vals, ext, opt.dense_out ? &result.dense : nullptr);
        Dims od;
        for (int q = 0; q < outl.n; ++q) od.push_back(ext[outl.v[static_cast<std::size_t>(q)]]);
        if (run == Strategy::DenseTiled && outl.n > 0 && pl.tile_l != outl.v[0]) {   // slabs of a non-leading label interleave: sort once
            std::vector<std::size_t> ord(keys.size());
            for (std::size_t i = 0; i < ord.size(); ++i) ord[i] = i;
            std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) { return keys[a] < keys[b]; });
            std::vector<std::uint64_t> k2(keys.size());
            std::vector<float> v2(keys.size());
            for (std::size_t i = 0; i < ord.size(); ++i) { k2[i] = keys[ord[i]]; v2[i] = vals[ord[i]]; }
            keys.swap(k2); vals.swap(v2);
        }
        if (!opt.dense_out) result.coo = Coo::from_sorted_unique(od, keys, vals);
    }
    I.exec_ms = ms_since(t_ex);

    // ---- feedback: warm runs only (the first run of a strategy pays one-off conversions), EMA; switch to the measured winner when it is clearly faster ----
    if (opt.use_cache && opt.force < 0) {
        logds::sync::Guard<logds::sync::Mutex> lk(g_mu);
        const int r = static_cast<int>(run);
        if (pl.runs[r]++ > 0) pl.meas[r] = pl.meas[r] == 0 ? I.exec_ms : 0.7 * pl.meas[r] + 0.3 * I.exec_ms;
        if (pl.has_alt) {
            const int s = static_cast<int>(pl.strat), a = static_cast<int>(pl.alt);
            if (pl.meas[s] > 0 && pl.meas[a] > 0 && pl.meas[a] < 0.9 * pl.meas[s]) { std::swap(pl.strat, pl.alt); I.why += "; switched by measurement"; }
        }
    }
    I.meas_ms_sparse = pl.meas[0];
    I.meas_ms_dense = pl.meas[static_cast<int>(pl.has_alt && pl.alt != Strategy::SparseJoin ? pl.alt : pl.strat)];
    return result;
}
}  // namespace

std::unique_ptr<Cursor> einsum_auto_stream(std::string_view equation, const std::vector<Arg>& args, const AutoOptions& opt, const StreamOptions& sopt) {
    const Equation* Ec = compile_equation(equation);   // once, at the edge
    if (!Ec || !Ec->valid) throw std::invalid_argument("einsum_auto_stream: unsupported equation");
    return einsum_auto_stream(*Ec, args, opt, sopt);
}
std::unique_ptr<Cursor> einsum_auto_stream(const Equation& E, const std::vector<Arg>& args, const AutoOptions& opt, const StreamOptions& sopt) {
    ensure_profile_loaded();
    if (!E.valid) throw std::invalid_argument("einsum_auto_stream: unsupported equation");
    AutoOptions o = opt; o.dense_out = false;
    StreamCfg sc;
    sc.cap = std::max<std::size_t>(1, sopt.batch_cells);
    sc.partial = sopt.allow_partial_sums;
    PlanInfo info;
    AutoResult r = run_auto(E, args, &info, o, &sc);
    std::unique_ptr<Cursor> c = std::move(r.cursor);
    if (!c) {   // a materialised special case (repeated label inside an operand): chunk it
        auto cc = std::make_unique<CooCursor>();
        cc->coo = std::move(r.coo);
        cc->cap = sc.cap;
        for (auto d : cc->coo.dims) cc->dims.push_back(d);
        cc->sorted = true;
        c = std::move(cc);
    }
    c->info = info;
    return c;
}

Coo drain(Cursor& c) {
    std::vector<std::uint64_t> keys;
    std::vector<float> vals;
    Batch b;
    while (c.next(b)) {
        // the measured size, not an estimate: stop when what has been collected (twice, for the final sort / copy) would leave no room
        const unsigned long long have = (keys.size() + b.n) * 12ull * 2ull, avail = memory::available_bytes();
        if (avail > 0 && have > avail)
            throw memory::OutOfBudget("coo::drain: " + std::to_string(keys.size() + b.n) + " result cells collected so far need " + std::to_string(have / 1000000) +
                                      " MB with the final copy, more than the free memory (" + std::to_string(avail / 1000000) + " MB); consume the result with einsum_auto_stream instead");
        keys.insert(keys.end(), b.keys, b.keys + b.n);
        vals.insert(vals.end(), b.vals, b.vals + b.n);
    }
    if (c.sorted && c.unique) return Coo::from_sorted_unique(c.dims, keys, vals);
    return Coo::from_keys(c.dims, keys, vals);   // sorts; repeated keys (partial sums) are added up
}

}  // namespace logds::AGREE::coo
