// sddmm.cpp - einsum restricted to a sparse pattern (see sddmm.hpp). Per stored cell the output coordinates fix a base offset in every operand; the contracted labels are walked
// with per-operand strides. The common shape, two operands that share ONE contracted label which is contiguous in both (g[i,n] D[k,n]), goes to a Highway dot-product kernel.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm.hpp"
#include <algorithm>
#include <stdexcept>
#include <array>
#include <span>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense_einsum.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sddmm/sddmm_simd.hpp"
namespace logds::AGREE::coo {
namespace {
constexpr std::size_t kMaxOps = 16;
struct Decomp { std::size_t carrier = 0; LabSeq t_labels; double t_cells = 0; double t_flops = 0; };
// K >= 3: the carrier is the operand left for the binary pattern stage; the others are contracted into T first. T keeps the labels the others share with the output or the carrier, output labels first
// (output order), the label shared with the carrier but not in the output LAST so the binary stage reads it contiguously. The carrier is the one that makes T smallest.
Decomp plan_decomposition(const Equation& E, const std::vector<IntShape>& shapes) {
    const std::size_t K = E.nin; Decomp best; best.t_cells = 1e300;
    auto ext = [&](int l, std::size_t skip) { for (std::size_t k = 0; k < K; ++k) if (k != skip) for (int a = 0; a < E.rank[k]; ++a) if (E.lab[k][static_cast<std::size_t>(a)] == l) return static_cast<double>(shapes[k][static_cast<std::size_t>(a)]); return 1.0; };
    for (std::size_t c = 0; c < K; ++c) {
        LabSeq tl;
        for (std::size_t k = 0; k < K; ++k) if (k != c) for (int a = 0; a < E.rank[k]; ++a) { const int ch = E.lab[k][static_cast<std::size_t>(a)]; if (!tl.has(ch) && (E.kept(ch) || E.in(static_cast<int>(c), ch))) tl.add(ch); }
        LabSeq ord; for (int q = 0; q < E.nout; ++q) { const int ch = E.out[static_cast<std::size_t>(q)]; if (tl.has(ch)) ord.add(ch); }
        for (int i = 0; i < tl.n; ++i) { const int ch = tl.v[static_cast<std::size_t>(i)]; if (!ord.has(ch)) ord.add(ch); }
        double cells = 1; for (int i = 0; i < ord.n; ++i) cells *= ext(ord.v[static_cast<std::size_t>(i)], c);
        LabSeq all; double flops = 1;                    // the dense work of forming T: product of the extents of every label of the other operands
        for (std::size_t k = 0; k < K; ++k) if (k != c) for (int a = 0; a < E.rank[k]; ++a) { const int ch = E.lab[k][static_cast<std::size_t>(a)]; if (!all.has(ch)) { all.add(ch); flops *= ext(ch, c); } }
        if (cells < best.t_cells) { best.carrier = c; best.t_labels = ord; best.t_cells = cells; best.t_flops = flops; }
    }
    return best;
}
// copy of `v` (labels `lab`) with `label` moved to the last axis; `lab` is updated. The tensor is viewed as [A, L, Bq] (A = axes before the label, Bq = axes after it) and every [L, Bq] slab is transposed
// in 16x16 tiles, so the copy streams instead of gathering.
NdVec move_last(const NdVec& v, LabSeq& lab, int label) {
    const std::size_t r = static_cast<std::size_t>(lab.n), pos = static_cast<std::size_t>(lab.find(label));
    std::size_t A = 1, Bq = 1; const std::size_t L = static_cast<std::size_t>(v.shape()[pos]);
    for (std::size_t a = 0; a < pos; ++a) A *= static_cast<std::size_t>(v.shape()[a]);
    for (std::size_t a = pos + 1; a < r; ++a) Bq *= static_cast<std::size_t>(v.shape()[a]);
    IntShape ns; for (std::size_t a = 0; a < r; ++a) if (a != pos) ns.push_back(v.shape()[a]); ns.push_back(v.shape()[pos]);
    NdVec out = NdVec::uninitialised(ns); float* o = out.values().data(); const float* in = v.values().data();
    constexpr std::size_t T = 16;
    for (std::size_t a = 0; a < A; ++a) {
        const float* src = in + a * L * Bq; float* dst = o + a * L * Bq;                 // src[l * Bq + q] -> dst[q * L + l]
        for (std::size_t l0 = 0; l0 < L; l0 += T) for (std::size_t q0 = 0; q0 < Bq; q0 += T) {
            const std::size_t l1 = std::min(L, l0 + T), q1 = std::min(Bq, q0 + T);
            for (std::size_t l = l0; l < l1; ++l) for (std::size_t q = q0; q < q1; ++q) dst[q * L + l] = src[l * Bq + q];
        }
    }
    LabSeq nl; for (std::size_t a = 0; a < r; ++a) if (a != pos) nl.add(lab.v[a]); nl.add(lab.v[pos]); lab = nl;
    return out;
}
}  // namespace

static NdVec einsum_at_pattern_impl(const Equation& E, const std::vector<NdVec>& ops, const Coo& pattern, PatKernel kern, std::vector<float>* cv, std::vector<std::uint64_t>* ckeys) {
    if (!E.valid) throw std::invalid_argument("einsum_at_pattern: the equation is not supported");
    if (E.nin != ops.size()) throw std::invalid_argument("einsum_at_pattern: operand count does not match the equation");
    const std::size_t K = ops.size(), R = E.nout;
    if (K > kMaxOps) throw std::invalid_argument("einsum_at_pattern: too many operands");
    if (E.has_repeat) throw std::invalid_argument("einsum_at_pattern: repeated labels inside one operand are not supported");
    if (kern != PatKernel::Dot && K >= 3) {   // ones-vector elimination (the new kernels only): a 1-D operand that is all ones and whose label is carried by another operand or the output multiplies by 1 - drop it (the star backward carries one per summed label)
        for (std::size_t k = 0; k < K; ++k) {
            if (ops[k].shape().size() != 1) continue;
            const int lab = E.lab[k][0]; bool carried = E.kept(lab);
            for (std::size_t q = 0; q < K && !carried; ++q) if (q != k && E.in(static_cast<int>(q), lab)) carried = true;
            if (!carried) continue;
            const float* v = ops[k].values().data(); const std::size_t n = ops[k].size(); bool ones = true; for (std::size_t i = 0; i < n && ones; ++i) ones = v[i] == 1.f;
            if (!ones) continue;
            std::array<LabSeq, kEqMaxOps> keep; std::array<LabelList, kEqMaxOps> ins; std::size_t m = 0; std::vector<NdVec> rest;
            for (std::size_t q = 0; q < K; ++q) if (q != k) { keep[m] = labels_of_operand(E, q); ins[m] = keep[m].list(); ++m; rest.push_back(ops[q]); }
            const LabSeq ol = labels_of_output(E); Equation R2;
            if (!derive_equation(E, std::span<const LabelList>(ins.data(), m), ol.list(), R2)) throw std::invalid_argument("einsum_at_pattern: derived equation not representable");
            return einsum_at_pattern_impl(R2, rest, pattern, kern, cv, ckeys);
        }
    }
    if (K >= 3 && kern != PatKernel::Fused) {   // decompose: contract the dense operands into one dense intermediate T first, then one binary pattern product (SDDMM) with the remaining "carrier" operand
        std::vector<IntShape> shapes; for (const NdVec& o : ops) shapes.push_back(o.shape());
        const Decomp D = plan_decomposition(E, shapes);
        std::array<LabSeq, kEqMaxOps> keep; std::array<LabelList, kEqMaxOps> ins; std::size_t m = 0; std::vector<NdVec> others;
        for (std::size_t k = 0; k < K; ++k) if (k != D.carrier) { keep[m] = labels_of_operand(E, k); ins[m] = keep[m].list(); ++m; others.push_back(ops[k]); }
        Equation Rt; if (!derive_equation(E, std::span<const LabelList>(ins.data(), m), D.t_labels.list(), Rt)) throw std::invalid_argument("einsum_at_pattern: derived equation not representable");
        const NdVec T = dense_einsum(Rt, others);
        const LabSeq cl = labels_of_operand(E, D.carrier), ol = labels_of_output(E); const LabelList two[2] = {cl.list(), D.t_labels.list()}; Equation R2;
        if (!derive_equation(E, two, ol.list(), R2)) throw std::invalid_argument("einsum_at_pattern: derived equation not representable");
        return einsum_at_pattern_impl(R2, {ops[D.carrier], T}, pattern, kern, cv, ckeys);
    }
    if (pattern.dims.size() != R) throw std::invalid_argument("einsum_at_pattern: pattern rank does not match the output labels");
    LabSeq labels = labels_of_output(E);                        // output labels first, then the contracted ones
    std::vector<std::int64_t> ext(R); for (std::size_t a = 0; a < R; ++a) ext[a] = pattern.dims[a];
    for (std::size_t k = 0; k < K; ++k) {
        if (static_cast<std::size_t>(E.rank[k]) != ops[k].shape().size()) throw std::invalid_argument("einsum_at_pattern: operand rank does not match its labels");
        for (std::size_t a = 0; a < static_cast<std::size_t>(E.rank[k]); ++a) {
            const int c = E.lab[k][a]; const std::int64_t e = ops[k].shape()[a];
            const int pos = labels.find(c);
            if (pos < 0) { labels.add(c); ext.push_back(e); }
            else if (ext[static_cast<std::size_t>(pos)] != e) throw std::invalid_argument(std::string("einsum_at_pattern: extent mismatch on label ") + E.chr[static_cast<std::size_t>(c)]);
        }
    }
    const std::size_t Lb = static_cast<std::size_t>(labels.n), C = Lb - R;            // C contracted labels
    std::array<std::uint8_t, kEqMaxLabels> posof{}; for (int i = 0; i < labels.n; ++i) posof[labels.v[static_cast<std::size_t>(i)]] = static_cast<std::uint8_t>(i);
    std::vector<std::vector<std::uint64_t>> stride(K, std::vector<std::uint64_t>(Lb, 0));   // 0 = the operand does not carry the label
    std::vector<std::vector<bool>> has(K, std::vector<bool>(Lb, false));
    for (std::size_t k = 0; k < K; ++k) {
        std::uint64_t s = 1;
        for (std::size_t a = E.rank[k]; a-- > 0;) { const std::size_t pos = posof[E.lab[k][a]]; stride[k][pos] = s; has[k][pos] = true; s *= static_cast<std::uint64_t>(ops[k].shape()[a]); }
    }
    IntShape oshape(pattern.dims.begin(), pattern.dims.end());
    // cv != nullptr: COMPACT output - only the stored values (in storage order) go to *cv, and the original keys to *ckeys; no dense result, no zero fill, no scatter
    NdVec result = cv ? NdVec() : NdVec(oshape, FloatBuf::zeroed(static_cast<std::size_t>(pattern.numel()), pattern.numel() * 4 >= (1u << 21)));
    float* out = cv ? nullptr : result.values().data();
    const std::size_t nnz = pattern.nnz();
    if (cv) cv->assign(nnz, 0.f);
    if (nnz == 0) return result;
    std::vector<const float*> base(K); for (std::size_t k = 0; k < K; ++k) base[k] = ops[k].values().data();
    // offsets of every stored cell in every operand (output-label part) and the flat output index: they depend only on the pattern, the equation and the operand shapes, so the backward pass of a
    // step (and every later step) reuses what the first call built (a per-thread cache keyed by the pattern hash; ~100 ns per stored cell of div/mod otherwise)
    struct Struct { std::uint64_t key = 0; std::vector<std::vector<std::uint64_t>> off; std::vector<std::uint64_t> flat; std::uint64_t used = 0;
                    std::vector<std::uint32_t> t_row, t_col; std::vector<std::uint64_t> t_flat, t_ptr, t_e; bool t_ready = false;
                    std::vector<std::uint64_t> c_a, c_b, c_e; bool c_ready = false; };   // c_*: the cells in B-row order (sddmm.colsorted.*): the two offsets and the storage index   // t_*: the cells sorted by A row (sddmm.tiled.dense), built on first use
    thread_local std::vector<Struct> cache; thread_local std::uint64_t tick = 0;
    std::uint64_t ck = pattern.pattern_hash() * 0x9E3779B97F4A7C15ull ^ nnz; ck = (ck ^ structure_hash(E)) * 0x100000001B3ull;
    // pattern_hash() is independent of the stored order (it is carried through reorder()), but the offsets below are indexed by STORAGE position and the compact result is delivered in storage order:
    // a planner that re-stored the same pattern in another loop order (the forward SpMM of a pinned parameter) must not hit an entry built for the old order
    ck = (ck ^ static_cast<std::uint64_t>(pattern.reorders())) * 0x100000001B3ull;
    for (int lv : pattern.order()) ck = (ck ^ static_cast<std::uint64_t>(lv + 1)) * 0x100000001B3ull;
    for (const NdVec& o : ops) for (auto d : o.shape()) ck = (ck ^ static_cast<std::uint64_t>(d)) * 0x100000001B3ull;
    Struct* hit = nullptr; for (Struct& c : cache) if (c.key == ck && c.flat.size() == nnz) { hit = &c; break; }
    if (!hit) {
        constexpr std::size_t kBudgetCells = std::size_t{1} << 25;   // 32M indices (256 MB) over the whole cache
        std::size_t held = 0; for (const Struct& c : cache) held += c.flat.size() * (K + 1);
        while (!cache.empty() && (cache.size() >= 8 || held + nnz * (K + 1) > kBudgetCells)) {   // evict the least recently used
            std::size_t v = 0; for (std::size_t q = 1; q < cache.size(); ++q) if (cache[q].used < cache[v].used) v = q;
            held -= cache[v].flat.size() * (K + 1); cache.erase(cache.begin() + static_cast<std::ptrdiff_t>(v));
        }
        Struct st; st.key = ck; st.off.assign(K, std::vector<std::uint64_t>(nnz)); st.flat.resize(nnz);
        for (std::size_t e = 0; e < nnz; ++e) {
            std::uint64_t key = pattern.original_key(e); st.flat[e] = key;
            std::uint64_t o[kMaxOps] = {};
            for (std::size_t a = R; a-- > 0;) {
                const std::uint64_t c = key % static_cast<std::uint64_t>(ext[a]); key /= static_cast<std::uint64_t>(ext[a]);
                for (std::size_t k = 0; k < K; ++k) o[k] += c * stride[k][a];
            }
            for (std::size_t k = 0; k < K; ++k) st.off[k][e] = o[k];
        }
        cache.push_back(std::move(st)); hit = &cache.back();
    }
    hit->used = ++tick;
    const std::vector<std::vector<std::uint64_t>>& off = hit->off; const std::vector<std::uint64_t>& flat = hit->flat;
    auto emit = [&](std::size_t e, float v) { if (cv) (*cv)[e] = v; else out[hit->flat[e]] = v; };
    if (C == 0) {                                                // pure scatter of a product of elements
        for (std::size_t e = 0; e < nnz; ++e) { float v = 1.f; for (std::size_t k = 0; k < K; ++k) v *= base[k][off[k][e]]; if (cv) (*cv)[e] = v; else out[flat[e]] = v; }
        if (ckeys) *ckeys = flat;
        return result;
    }
    if (kern == PatKernel::CellVec && K == 2 && C == 1 && has[0][R] && has[1][R] && ops[0].size() + 1 < (std::size_t{1} << 31) && ops[1].size() + 1 < (std::size_t{1} << 31)) {   // lane per cell, strided gather: no operand transposes at all
        std::vector<float> tmp; std::vector<float>& vals = cv ? *cv : tmp; if (!cv) tmp.resize(nnz);
        sddmm_simd::dot_cells_vec(off[0].data(), off[1].data(), nnz, base[0], base[1], static_cast<std::size_t>(ext[R]), stride[0][R], stride[1][R], vals.data());
        if (cv) { if (ckeys) *ckeys = flat; } else for (std::size_t e = 0; e < nnz; ++e) out[flat[e]] = vals[e];
        return result;
    }
    if (K == 2 && C == 1 && (stride[0][R] != 1 || stride[1][R] != 1) && has[0][R] && has[1][R]) {   // strided contraction (bh,bk->kh): one copy of each operand puts the label last
        const double work = static_cast<double>(nnz) * static_cast<double>(ext[R]);
        if (static_cast<double>(ops[0].size() + ops[1].size()) <= work) {
            LabSeq l0 = labels_of_operand(E, 0), l1 = labels_of_operand(E, 1); const int lab = labels.v[R];
            NdVec a = stride[0][R] == 1 ? ops[0] : move_last(ops[0], l0, lab), b = stride[1][R] == 1 ? ops[1] : move_last(ops[1], l1, lab);
            const LabelList two[2] = {l0.list(), l1.list()}; const LabSeq ol = labels_of_output(E); Equation R2;
            if (!derive_equation(E, two, ol.list(), R2)) throw std::invalid_argument("einsum_at_pattern: derived equation not representable");
            return einsum_at_pattern_impl(R2, {a, b}, pattern, kern, cv, ckeys);
        }
    }
    if (K == 2 && C == 1 && stride[0][R] == 1 && stride[1][R] == 1) {   // g[.., n] D[.., n]: a dot product per stored cell
        const std::size_t N = static_cast<std::size_t>(ext[R]);
        if ((kern == PatKernel::Tiled || kern == PatKernel::TileMask) && K == 2) {   // row-panel GEMM + gather of the stored cells; needs every output label in exactly one operand (no batch label)
            bool ok = N > 0 && ops[0].size() % N == 0 && ops[1].size() % N == 0;
            for (std::size_t a = 0; a < R && ok; ++a) ok = has[0][a] != has[1][a];
            const std::size_t MA = ok ? ops[0].size() / N : 0, MB = ok ? ops[1].size() / N : 0;
            if (ok && MA < (std::size_t{1} << 32) && MB < (std::size_t{1} << 32)) {
                if (!hit->t_ready) {
                    std::vector<std::uint64_t> cnt(MA + 1, 0);
                    for (std::size_t e = 0; e < nnz; ++e) ++cnt[static_cast<std::size_t>(off[0][e] / N) + 1];
                    for (std::size_t r = 0; r < MA; ++r) cnt[r + 1] += cnt[r];
                    hit->t_ptr = cnt; hit->t_row.resize(nnz); hit->t_col.resize(nnz); hit->t_flat.resize(nnz); hit->t_e.resize(nnz);
                    for (std::size_t e = 0; e < nnz; ++e) { const std::size_t r = static_cast<std::size_t>(off[0][e] / N); const std::uint64_t j = cnt[r]++; hit->t_row[j] = static_cast<std::uint32_t>(r); hit->t_col[j] = static_cast<std::uint32_t>(off[1][e] / N); hit->t_flat[j] = flat[e]; hit->t_e[j] = e; }
                    hit->t_ready = true;
                }
                const std::vector<std::uint64_t>& ptr = hit->t_ptr;   // ptr[r] = start of row r in the sorted list (ptr[MA] = nnz)
                auto start = [&](std::size_t r) -> std::uint64_t { return ptr[r]; };
                if (kern == PatKernel::TileMask) {   // block-masked GEMM: only the (RT x CT) tiles that hold a stored cell are multiplied (the mask is the tile occupancy), the cells are gathered from the tile
                    constexpr std::size_t RT = 32, CT = 64;
                    const std::size_t ncol = (MB + CT - 1) / CT;
                    std::vector<std::uint32_t> cnt(ncol + 1), ord; std::vector<float> tile(RT * CT);
                    for (std::size_t r0 = 0; r0 < MA; r0 += RT) {
                        const std::size_t r1 = std::min(MA, r0 + RT); const std::uint64_t j0 = start(r0), j1 = start(r1);
                        if (j0 == j1) continue;
                        std::fill(cnt.begin(), cnt.end(), 0u);
                        for (std::uint64_t j = j0; j < j1; ++j) ++cnt[hit->t_col[j] / CT + 1];
                        for (std::size_t c = 0; c < ncol; ++c) cnt[c + 1] += cnt[c];
                        ord.resize(j1 - j0); { std::vector<std::uint32_t> pos(cnt.begin(), cnt.end() - 1); for (std::uint64_t j = j0; j < j1; ++j) ord[pos[hit->t_col[j] / CT]++] = static_cast<std::uint32_t>(j - j0); }
                        for (std::size_t c = 0; c < ncol; ++c) {
                            if (cnt[c] == cnt[c + 1]) continue;   // empty tile: skipped
                            const std::size_t c0 = c * CT, cw = std::min(CT, MB - c0);
                            kernels::sgemm(false, true, r1 - r0, cw, N, base[0] + r0 * N, base[1] + c0 * N, tile.data(), 0.f);
                            for (std::uint32_t q = cnt[c]; q < cnt[c + 1]; ++q) { const std::uint64_t j = j0 + ord[q]; emit(hit->t_e[j], tile[(hit->t_row[j] - r0) * cw + (hit->t_col[j] - c0)]); }
                        }
                    }
                    return result;
                }
                const std::size_t panel = std::max<std::size_t>(1, std::min<std::size_t>(MA, (std::size_t{1} << 18) / std::max<std::size_t>(1, MB)));   // panel x MB floats ~ 1 MB (L2)
                std::vector<float> cbuf(panel * MB);
                for (std::size_t r0 = 0; r0 < MA; r0 += panel) {
                    const std::size_t r1 = std::min(MA, r0 + panel);
                    const std::uint64_t j0 = start(r0), j1 = start(r1);
                    if (j0 == j1) continue;
                    std::size_t lo = r0, hi = r1; while (lo < hi && start(lo) == start(lo + 1)) ++lo; while (hi > lo && start(hi - 1) == start(hi)) --hi;   // trim empty rows at both ends
                    kernels::sgemm(false, true, hi - lo, MB, N, base[0] + lo * N, base[1], cbuf.data(), 0.f);
                    if (cv) for (std::uint64_t j = j0; j < j1; ++j) (*cv)[hit->t_e[j]] = cbuf[(hit->t_row[j] - lo) * MB + hit->t_col[j]];
                    else for (std::uint64_t j = j0; j < j1; ++j) out[hit->t_flat[j]] = cbuf[(hit->t_row[j] - lo) * MB + hit->t_col[j]];
                }
                if (cv && ckeys) *ckeys = flat;
                return result;
            }
        }
        std::vector<float> vals(nnz);
        bool done = false;
        if (kern == PatKernel::ColSorted && N > 0 && ops[1].size() % N == 0) {   // the cells in B-row order: one B row stays hot while the A rows stream (the CSC counterpart of the blocked kernel)
            const std::size_t MB = ops[1].size() / N;
            if (!hit->c_ready) {
                std::vector<std::uint64_t> cnt(MB + 1, 0);
                for (std::size_t e = 0; e < nnz; ++e) ++cnt[static_cast<std::size_t>(off[1][e] / N) + 1];
                for (std::size_t r = 0; r < MB; ++r) cnt[r + 1] += cnt[r];
                hit->c_a.resize(nnz); hit->c_b.resize(nnz); hit->c_e.resize(nnz);
                for (std::size_t e = 0; e < nnz; ++e) { const std::uint64_t j = cnt[static_cast<std::size_t>(off[1][e] / N)]++; hit->c_a[j] = off[0][e]; hit->c_b[j] = off[1][e]; hit->c_e[j] = e; }
                hit->c_ready = true;
            }
            std::vector<float> tmp(nnz);
            sddmm_simd::dot_rows_blocked(hit->c_b.data(), hit->c_a.data(), nnz, base[1], base[0], N, tmp.data());   // roles swapped: runs of cells that share the B row share one vector load
            for (std::size_t j = 0; j < nnz; ++j) vals[hit->c_e[j]] = tmp[j];
            done = true;
        }
        if (kern == PatKernel::Strip && N > 0) {   // strip-mined contraction: chunks of 512 floats so the A/B rows of a pass stay in L1 for long contractions
            constexpr std::size_t CH = 512; std::vector<float> tmp(nnz); std::fill(vals.begin(), vals.end(), 0.f);
            for (std::size_t c0 = 0; c0 < N; c0 += CH) {
                const std::size_t len = std::min(CH, N - c0);
                sddmm_simd::dot_rows_blocked(off[0].data(), off[1].data(), nnz, base[0] + c0, base[1] + c0, len, tmp.data());
                for (std::size_t e = 0; e < nnz; ++e) vals[e] += tmp[e];
            }
            done = true;
        }
        if (!done) switch (kern) {
            case PatKernel::Blocked: sddmm_simd::dot_rows_blocked(off[0].data(), off[1].data(), nnz, base[0], base[1], N, vals.data()); break;
            default: sddmm_simd::dot_rows(off[0].data(), off[1].data(), nnz, base[0], base[1], N, vals.data());
        }
        if (cv) { *cv = std::move(vals); if (ckeys) *ckeys = flat; } else for (std::size_t e = 0; e < nnz; ++e) out[flat[e]] = vals[e];
        return result;
    }
    // general case: walk the contracted labels with an odometer; the innermost one is the label with most unit strides
    std::size_t inner = R; int best = -1;
    for (std::size_t l = R; l < Lb; ++l) { int u = 0; for (std::size_t k = 0; k < K; ++k) u += (stride[k][l] == 1); if (u > best) { best = u; inner = l; } }
    std::vector<std::size_t> outer; for (std::size_t l = R; l < Lb; ++l) if (l != inner) outer.push_back(l);
    const std::int64_t nin = ext[inner];
    std::vector<std::int64_t> idx(outer.size());
    for (std::size_t e = 0; e < nnz; ++e) {
        std::fill(idx.begin(), idx.end(), 0);
        std::uint64_t o[kMaxOps]; for (std::size_t k = 0; k < K; ++k) o[k] = off[k][e];
        float acc = 0.f;
        for (;;) {
            for (std::int64_t t = 0; t < nin; ++t) { float v = 1.f; for (std::size_t k = 0; k < K; ++k) v *= base[k][o[k] + static_cast<std::uint64_t>(t) * stride[k][inner]]; acc += v; }
            std::size_t j = outer.size();
            while (j-- > 0) {                                    // advance the odometer
                ++idx[j]; for (std::size_t k = 0; k < K; ++k) o[k] += stride[k][outer[j]];
                if (idx[j] < ext[outer[j]]) break;
                for (std::size_t k = 0; k < K; ++k) o[k] -= static_cast<std::uint64_t>(ext[outer[j]]) * stride[k][outer[j]];
                idx[j] = 0;
            }
            if (j == static_cast<std::size_t>(-1) || outer.empty()) break;
        }
        if (cv) (*cv)[e] = acc; else out[flat[e]] = acc;
    }
    if (cv && ckeys) *ckeys = flat;
    return result;
}

NdVec einsum_at_pattern(const Equation& E, const std::vector<NdVec>& ops, const Coo& pattern) { return einsum_at_pattern_impl(E, ops, pattern, PatKernel::Dot, nullptr, nullptr); }
NdVec einsum_at_pattern_kernel(PatKernel k, const Equation& E, const std::vector<NdVec>& ops, const Coo& pattern) { return einsum_at_pattern_impl(E, ops, pattern, k, nullptr, nullptr); }
Coo einsum_at_pattern_compact(PatKernel k, const Equation& E, const std::vector<NdVec>& ops, const Coo& pattern) {
    std::vector<float> vals; std::vector<std::uint64_t> keys;
    einsum_at_pattern_impl(E, ops, pattern, k, &vals, &keys);
    Coo r(pattern);                                   // same keys, same storage order (the values below are indexed by storage position)
    std::copy(vals.begin(), vals.end(), r.val.begin());
    return r;
}
std::vector<float> einsum_at_pattern_values(PatKernel k, const Equation& E, const std::vector<NdVec>& ops, const Coo& pattern) {
    std::vector<float> vals; einsum_at_pattern_impl(E, ops, pattern, k, &vals, nullptr); return vals;
}

bool pattern_cost(const Equation& E, const std::vector<IntShape>& shapes, const Coo& pattern, PatternCost& pc) {
    if (!E.valid || E.has_repeat) return false;
    const std::size_t K = E.nin;
    if (K != shapes.size() || K < 2 || static_cast<std::size_t>(E.nout) != pattern.dims.size()) return false;
    LabSeq labels = labels_of_output(E); std::vector<std::int64_t> ext(pattern.dims.begin(), pattern.dims.end());
    for (std::size_t k = 0; k < K; ++k) {
        if (static_cast<std::size_t>(E.rank[k]) != shapes[k].size()) return false;
        for (std::size_t a = 0; a < shapes[k].size(); ++a) { const int c = E.lab[k][a]; const int pos = labels.find(c); if (pos < 0) { labels.add(c); ext.push_back(shapes[k][a]); } else if (ext[static_cast<std::size_t>(pos)] != shapes[k][a]) return false; }
    }
    double kc = 1; for (int l = E.nout; l < labels.n; ++l) kc *= static_cast<double>(ext[static_cast<std::size_t>(l)]);
    pc.fused_work = static_cast<double>(pattern.nnz()) * kc;   // all contracted extents: the work of the fused walk (no dense intermediate)
    pc.nnz = static_cast<double>(pattern.nnz()); pc.cells = static_cast<double>(pattern.numel()); pc.contracted = kc; pc.t_flops = 0; pc.t_cells = 0;
    if (K >= 3) { const Decomp D = plan_decomposition(E, shapes); pc.t_flops = D.t_flops; pc.t_cells = D.t_cells; pc.contracted = 1; for (int a = 0; a < E.rank[D.carrier]; ++a) { const int ch = E.lab[D.carrier][static_cast<std::size_t>(a)]; if (!E.kept(ch)) pc.contracted *= static_cast<double>(ext[static_cast<std::size_t>(labels.find(ch))]); } }
    return true;
}
}  // namespace logds::AGREE::coo
