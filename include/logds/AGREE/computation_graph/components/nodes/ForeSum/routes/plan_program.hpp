// plan_program.hpp - P1/P3/P4 of the generalised fallback: a DENSE PAIRWISE PROGRAM as a plan (nothing here is registered; no route and no decision changes).
//
// One program type (`Program` = BasicPlan<ProgPay>) and one executor (`ProgKernels`) serve every dense fallback of the engine:
//   * the einsum tape (compiled/tape.hpp)       : RowReduce / Hadamard / Strided / TilePack steps, greedy pair order        (P1: plan_tape.hpp translates tape::compile; P4: ProgramDecompose<GreedyOrder, TapeRule>)
//   * the dense program of NdVec::einsum        : pairwise contractions through batched GEMM in the order of a Selinger DP    (P3: ProgramDecompose<SelingerOrder, GemmRule>)
//   * the fused dense star kernel               : one FusedStar step                                                          (P2: plan_star.hpp)
// The strategies of the planner are POLICIES of the Decompose stage, resolved at compile time:
//   Order policy  `next(active tensors, out mask, extents) -> (i, j)`   : GreedyOrder (the tape's), SelingerOrder (DP over operand subsets, multiply-adds, ties by intermediate size), LeftFoldOrder
//   Rule policy   `choose(A, B, C, labels, extents, ctx) -> StepKind`   : TapeRule (the tape's thresholds), GemmRule (GEMM whenever the pair is GEMM-shaped), CostRule (analytic cost from HwFeatures + CostCoeffs)
// The cost input is generic: the compiled equation, the operand headers (both in `Ctx`), `HwFeatures` and `CostCoeffs` - the last two are plain numbers a hardware analysis (hw.py) can fill.
//
// Identity is a number: labels are the ids of coo::Equation, StepKind is an enum class, no string is built or compared on the decision path.
#pragma once
#include <algorithm>
#include <bit>
#include <cstring>
#include <numeric>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/compiled/tape.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/tape_simd.hpp"
#include "logds/AGREE/hw/machine.hpp"

namespace logds::AGREE::coo::routes::plan {

inline constexpr int kRank = kEqMaxRank;   // == tape::kMaxRank

// ---- the generic cost input -------------------------------------------------------------------------------------------------------------------------------------------------------------------
// Hardware features: plain numbers. Defaults are the built-in guesses of hw/machine.hpp; `from_machine()` reads the profile of the machine; a hw.py analysis can fill any field.
struct HwFeatures {
    double l1_bytes = 32.0 * 1024, l2_bytes = 512.0 * 1024, l3_bytes = 16.0 * 1024 * 1024, simd_f32_lanes = 4, llc_cells = 8e6;
    static HwFeatures from_machine() {
        const machine::Machine& m = machine::current(); HwFeatures h;
        h.l1_bytes = m.l1_bytes; h.l2_bytes = m.l2_bytes; h.l3_bytes = m.l3_bytes; h.simd_f32_lanes = m.simd_f32_lanes; h.llc_cells = m.llc_cells;
        return h;
    }
};
// Cost coefficients (ns): ONE flat array of numbers, in the order of `kCoeffNames`, so that a fitted vector (from hw.py or from measurements) is loaded with no code change. A missing tail keeps the defaults.
// The defaults are NOT fitted: gemm_mac_ns / call_ns are those of DispatchConstants (fitted there), the others are order-of-magnitude guesses to be replaced by the fit.
struct CostCoeffs {
    double call_ns = 79.0, gemm_mac_ns = 0.0146, strided_mac_ns = 0.25, tile_mac_ns = 0.05, perm_byte_ns = 0.15, reduce_byte_ns = 0.08, hadamard_mac_ns = 0.12, fused_byte_ns = 0.08, far_byte_ns = 0.6,
           step_ns = 40.0, run_ns = 150.0;   // step_ns: fixed cost of any step (dispatch, loop set-up), run_ns: fixed cost of a run (plan lookup, output allocation) - without them a tiny query is priced ~0
    static constexpr std::size_t kCount = 11;
    static constexpr std::array<const char*, kCount> kCoeffNames = {"call_ns", "gemm_mac_ns", "strided_mac_ns", "tile_mac_ns", "perm_byte_ns", "reduce_byte_ns", "hadamard_mac_ns", "fused_byte_ns", "far_byte_ns", "step_ns", "run_ns"};
    // the ONE list of the fields, in kCoeffNames order: from_array, the file I/O, the cost and the fit all go through it
    std::array<double*, kCount> fields() { return {&call_ns, &gemm_mac_ns, &strided_mac_ns, &tile_mac_ns, &perm_byte_ns, &reduce_byte_ns, &hadamard_mac_ns, &fused_byte_ns, &far_byte_ns, &step_ns, &run_ns}; }
    std::array<double, kCount> values() const { CostCoeffs c = *this; std::array<double, kCount> v{}; const auto f = c.fields(); for (std::size_t i = 0; i < kCount; ++i) v[i] = *f[i]; return v; }
    static CostCoeffs from_array(const double* v, std::size_t n) {
        CostCoeffs c; const auto f = c.fields();
        for (std::size_t i = 0; i < kCount && i < n; ++i) if (std::isfinite(v[i]) && v[i] >= 0) *f[i] = v[i];
        return c;
    }
};
struct PlanOptions {
    bool hadamard = true, tilepack = true, kernels = false;   // kernels: a pair with a sparse original operand may be run by a registered route (a Kernel step), chosen through the route ranking; off by default
    std::int64_t tile_min_bytes = 512 * 1024; double tile_min_intensity = 6.0;   // the tape's thresholds
    std::uint32_t bits() const { return (hadamard ? 1u : 0u) | (tilepack ? 2u : 0u) | (kernels ? 4u : 0u); }
};
// everything a cost / rule needs besides the query: hardware, coefficients, options (read-only, set before the queries run)
struct CostEnv { HwFeatures hw; CostCoeffs k; PlanOptions opt; std::uint32_t version = 1; };

// ---- program payloads --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
struct StepPay {
    tape::StridedPlan st;                  // Strided
    tape::TilePlan tp;                     // TilePack
    std::int64_t outer = 0, inner = 0;     // RowReduce [outer, inner]; Hadamard [S, N]
    std::int64_t batch = 1, M = 0, N = 0, K = 0;   // Gemm: [batch, M, K] x [batch, K, N] -> [batch, M, N], contiguous
    std::uint64_t route_id = 0;            // Kernel: alg_id of the registered route that runs the pair (numeric identity; the name never appears here)
    const Equation* sub = nullptr;         // Kernel: the interned pair equation the route is run on (its output labels are the output slot's axes)
    double kernel_ns = 0;                  // Kernel: the route ranking's predicted time (ms) in ns, priced into ProgramCost (not a coefficient: the route models are fitted by tune_routes)
};
struct FusedPay {                          // FusedStar: the dense_fused kernel and the operand shapes it needs
    dense_fused::Kernel kernel = dense_fused::Kernel::None;
    std::uint8_t n = 0; std::array<std::uint8_t, kEqMaxOps> rank{}; std::array<std::array<std::int64_t, kRank>, kEqMaxOps> dim{};
};
struct ProgPay {
    std::array<StepPay, kMaxSteps> s{};
    FusedPay fused;
    std::array<std::size_t, kMaxSlots> tape_off{};   // P1: the arena offsets the tape compiler chose (TapeOrder copies them)
    std::size_t tape_ws = 0;
    std::uint8_t policy = 0;                          // which decomposition policy built the program (plan_general.hpp: Policy)
};
using Program = BasicPlan<ProgPay>;

// ---- executors (the tape's, replicated over the same Highway kernels: the same floating-point operations in the same order) -------------------------------------------------------------------------
namespace detail {
inline void run_strided(const tape::StridedPlan& p, const float* a, const float* b, float* c) {
    if (p.depth == 0) { tape::simd::strided_inner(a, 0, b, 0, c, 0, 1); return; }
    const int in = p.depth - 1; std::int64_t idx[kRank]{}; std::int64_t oa = 0, ob = 0, oc = 0;
    for (;;) {
        tape::simd::strided_inner(a + oa, p.sa[in], b ? b + ob : nullptr, p.sb[in], c + oc, p.sc[in], p.dim[in]);
        int l = in - 1;
        for (; l >= 0; --l) {
            ++idx[l]; oa += p.sa[l]; ob += p.sb[l]; oc += p.sc[l];
            if (idx[l] < p.dim[l]) break;
            oa -= p.sa[l] * p.dim[l]; ob -= p.sb[l] * p.dim[l]; oc -= p.sc[l] * p.dim[l]; idx[l] = 0;
        }
        if (l < 0) break;
    }
}
inline void run_tile(const tape::TilePlan& tp, const float* a, const float* b, float* c) {
    constexpr std::int64_t MT = 64, NT = 64, KT = 64;
    thread_local std::vector<float> Ap(MT * KT), Bp(KT * NT), Cb(MT * NT);
    std::int64_t idx[kRank]{}; std::int64_t oa = 0, ob = 0, oc = 0;
    for (;;) {
        for (std::int64_t m0 = 0; m0 < tp.M; m0 += MT) {
            const std::int64_t mc = std::min(MT, tp.M - m0);
            for (std::int64_t n0 = 0; n0 < tp.N; n0 += NT) {
                const std::int64_t nc = std::min(NT, tp.N - n0);
                std::fill(Cb.begin(), Cb.begin() + mc * nc, 0.f);
                for (std::int64_t k0 = 0; k0 < tp.K; k0 += KT) {
                    const std::int64_t kc = std::min(KT, tp.K - k0);
                    for (std::int64_t m = 0; m < mc; ++m) for (std::int64_t k = 0; k < kc; ++k) Ap[static_cast<std::size_t>(m * kc + k)] = a[oa + (m0 + m) * tp.sAm + (k0 + k) * tp.sAk];
                    for (std::int64_t k = 0; k < kc; ++k) for (std::int64_t n = 0; n < nc; ++n) Bp[static_cast<std::size_t>(k * nc + n)] = b[ob + (k0 + k) * tp.sBk + (n0 + n) * tp.sBn];
                    tape::simd::gemm_tile(Ap.data(), Bp.data(), Cb.data(), static_cast<std::size_t>(mc), static_cast<std::size_t>(nc), static_cast<std::size_t>(kc));
                }
                for (std::int64_t m = 0; m < mc; ++m) for (std::int64_t n = 0; n < nc; ++n) c[oc + (m0 + m) * tp.sCm + (n0 + n) * tp.sCn] += Cb[static_cast<std::size_t>(m * nc + n)];
            }
        }
        int l = static_cast<int>(tp.bdepth) - 1;
        for (; l >= 0; --l) {
            ++idx[l]; oa += tp.bsa[l]; ob += tp.bsb[l]; oc += tp.bsc[l];
            if (idx[l] < tp.bdim[l]) break;
            oa -= tp.bsa[l] * tp.bdim[l]; ob -= tp.bsb[l] * tp.bdim[l]; oc -= tp.bsc[l] * tp.bdim[l]; idx[l] = 0;
        }
        if (l < 0) break;
    }
}
}  // namespace detail

struct ProgKernels {
    static bool run_step([[maybe_unused]] const Ctx& c, const Program& p, int i, const Workspace& w) {
        const Step& st = p.steps[static_cast<std::size_t>(i)]; const StepPay& sp = p.pay.s[static_cast<std::size_t>(i)];
        float* o = w.write(p, st.out); const std::int64_t on = p.slots[static_cast<std::size_t>(st.out)].numel;
        switch (st.kind) {
            case StepKind::RowReduce: tape::simd::reduce_rows(w.read(p, st.in[0]), static_cast<std::size_t>(sp.outer), static_cast<std::size_t>(sp.inner), o); return true;
            case StepKind::Hadamard: { const float* q[4]; for (int j = 0; j < st.nin && j < 4; ++j) q[j] = w.read(p, st.in[static_cast<std::size_t>(j)]); tape::simd::hadamard_reduce(st.nin, q, static_cast<std::size_t>(sp.outer), static_cast<std::size_t>(sp.inner), o); return true; }
            case StepKind::Strided: std::memset(o, 0, static_cast<std::size_t>(on) * sizeof(float)); detail::run_strided(sp.st, w.read(p, st.in[0]), st.nin == 2 ? w.read(p, st.in[1]) : nullptr, o); return true;
            case StepKind::TilePack: std::memset(o, 0, static_cast<std::size_t>(on) * sizeof(float)); detail::run_tile(sp.tp, w.read(p, st.in[0]), w.read(p, st.in[1]), o); return true;
            case StepKind::Gemm: {
                const float* A = w.read(p, st.in[0]); const float* B = w.read(p, st.in[1]);
                for (std::int64_t b = 0; b < sp.batch; ++b)
                    kernels::sgemm(false, false, static_cast<std::size_t>(sp.M), static_cast<std::size_t>(sp.N), static_cast<std::size_t>(sp.K), A + b * sp.M * sp.K, B + b * sp.K * sp.N, o + b * sp.M * sp.N, 0.f);
                return true;
            }
            case StepKind::Kernel: {
                const Route* r = find_route_by_id(sp.route_id); if (!r || !sp.sub || !r->run) return false;
                std::vector<Arg> ar; ar.reserve(st.nin);
                for (int j = 0; j < st.nin; ++j) {
                    const int sl = st.in[static_cast<std::size_t>(j)];
                    if (sl < c.nin) ar.push_back((*c.args)[static_cast<std::size_t>(sl)]);   // an original operand keeps its own storage (sparse, twin, dense)
                    else { const Slot& s = p.slots[static_cast<std::size_t>(sl)]; Arg a; a.dense = w.read(p, sl); a.dense_dims.assign(s.dim.begin(), s.dim.begin() + s.rank); ar.push_back(std::move(a)); }   // an intermediate: dense
                }
                Output out; if (!r->run(*sp.sub, ar, out)) return false;
                if (out.format != Format::Dense) out.convert(Format::Dense);
                if (static_cast<std::int64_t>(out.dense.size()) != on) return false;
                std::memcpy(o, out.dense.data(), static_cast<std::size_t>(on) * sizeof(float)); return true;
            }
            case StepKind::FusedStar: {
                thread_local std::vector<std::vector<std::int64_t>> shapes;
                const FusedPay& f = p.pay.fused; shapes.resize(f.n);
                const float* q[kEqMaxOps];
                for (std::size_t k = 0; k < f.n; ++k) { shapes[k].assign(f.dim[k].begin(), f.dim[k].begin() + f.rank[k]); q[k] = w.read(p, st.in[k]); }
                dense_fused::run_into(f.kernel, *c.E, shapes, q, o);
                return true;
            }
            default: return false;
        }
    }
};

// Order: first-fit arena with static liveness (the tape's allocator): an intermediate is released after its last reader; the result is never released.
struct FirstFitOrder {
    template <class P> static bool order(const Ctx& c, P& p) {
        std::array<int, kMaxSlots> last; last.fill(-1);
        for (int s = 0; s < p.nsteps; ++s) for (int k = 0; k < p.steps[static_cast<std::size_t>(s)].nin; ++k) { const int in = p.steps[static_cast<std::size_t>(s)].in[static_cast<std::size_t>(k)]; if (in >= c.nin) last[static_cast<std::size_t>(in)] = s; }
        if (p.result >= 0) last[static_cast<std::size_t>(p.result)] = 1 << 20;
        struct Blk { std::size_t off, size; };
        std::array<Blk, kMaxSlots> freeb{}; int nf = 0; std::size_t high = 0; std::array<std::size_t, kMaxSlots> alloc{};
        auto a16 = [](std::size_t n) { return (n + 15) & ~std::size_t{15}; };
        std::array<bool, kMaxSlots> placed{};
        for (int s = 0; s < p.nsteps; ++s) {
            const Step& st = p.steps[static_cast<std::size_t>(s)];
            if (st.out >= c.nin && !placed[static_cast<std::size_t>(st.out)]) {
                const std::size_t req = a16(static_cast<std::size_t>(p.slots[static_cast<std::size_t>(st.out)].numel)); std::size_t chosen = high, bsz = req; bool reused = false;
                for (int f = 0; f < nf; ++f) if (freeb[static_cast<std::size_t>(f)].size >= req) { chosen = freeb[static_cast<std::size_t>(f)].off; bsz = freeb[static_cast<std::size_t>(f)].size; freeb[static_cast<std::size_t>(f)] = freeb[static_cast<std::size_t>(--nf)]; reused = true; break; }
                if (!reused) high += req;
                p.slots[static_cast<std::size_t>(st.out)].off = chosen; alloc[static_cast<std::size_t>(st.out)] = bsz; placed[static_cast<std::size_t>(st.out)] = true;
            }
            for (int k = 0; k < st.nin; ++k) { const int in = st.in[static_cast<std::size_t>(k)]; if (in >= c.nin && last[static_cast<std::size_t>(in)] == s && nf < kMaxSlots) freeb[static_cast<std::size_t>(nf++)] = {p.slots[static_cast<std::size_t>(in)].off, alloc[static_cast<std::size_t>(in)]}; }
        }
        p.ws_floats = high;
        return true;
    }
};

// ---- tensor descriptors of the builder (a tensor as it lies in memory) ---------------------------------------------------------------------------------------------------------------------------
struct Desc {
    std::uint8_t rank = 0; std::uint8_t lab[kRank]{}; std::int64_t dim[kRank]{}, stride[kRank]{}; std::uint64_t mask = 0; bool repeat = false; int slot = -1;
};
namespace detail {
inline std::int64_t numel(const Desc& L) { std::int64_t n = 1; for (int a = 0; a < L.rank; ++a) n *= L.dim[a]; return n; }
inline std::int64_t label_stride(const Desc& L, int l) { std::int64_t s = 0; for (int a = 0; a < L.rank; ++a) if (L.lab[a] == l) s += L.stride[a]; return s; }
inline Desc contiguous(const std::uint8_t* seq, int n, const std::int64_t* gdim) {
    Desc L; L.rank = static_cast<std::uint8_t>(n);
    for (int a = 0; a < n; ++a) { L.lab[a] = seq[a]; L.dim[a] = gdim[seq[a]]; if ((L.mask >> seq[a]) & 1u) L.repeat = true; L.mask |= std::uint64_t{1} << seq[a]; }
    std::int64_t st = 1; for (int a = n - 1; a >= 0; --a) { L.stride[a] = st; st *= L.dim[a]; }
    return L;
}
inline std::int64_t mask_size(std::uint64_t m, const std::int64_t* gdim) { std::int64_t p = 1; while (m) { p *= gdim[std::countr_zero(m)]; m &= m - 1; } return p; }
// the loop nest of one strided step (the tape's make_strided: the innermost loop is the one the vector kernel likes best, adjacent loops that are one progression merge)
inline tape::StridedPlan make_strided(const Desc& A, const Desc* B, const Desc& C, const std::int64_t* gdim) {
    struct Lp { std::int64_t dim, sa, sb, sc; };
    std::array<Lp, kEqMaxLabels> lp{}; std::size_t nlp = 0; const std::uint64_t all = A.mask | C.mask | (B ? B->mask : 0);
    for (std::uint64_t m = all; m; m &= m - 1) { const int l = std::countr_zero(m); lp[nlp++] = {gdim[l], label_stride(A, l), B ? label_stride(*B, l) : 0, label_stride(C, l)}; }
    auto score = [&](const Lp& x) { return (x.sc == 1 ? 4 : 0) + ((x.sa == 0 || x.sa == 1) ? 1 : 0) + ((!B || x.sb == 0 || x.sb == 1) ? 1 : 0) + ((x.sc == 0 && x.sa == 1 && (!B || x.sb == 1)) ? 6 : 0) + (x.dim >= 8 ? 1 : 0); };
    if (nlp > 0) {
        std::size_t bi = 0; for (std::size_t i = 1; i < nlp; ++i) if (score(lp[i]) > score(lp[bi])) bi = i;
        std::swap(lp[bi], lp[nlp - 1]);
        std::sort(lp.begin(), lp.begin() + static_cast<std::ptrdiff_t>(nlp - 1), [](const Lp& x, const Lp& y) { return x.sc != y.sc ? x.sc > y.sc : x.sa != y.sa ? x.sa > y.sa : x.sb > y.sb; });
    }
    for (std::size_t i = nlp; i-- > 1;) {
        if (lp[i - 1].sa == lp[i].sa * lp[i].dim && lp[i - 1].sb == lp[i].sb * lp[i].dim && lp[i - 1].sc == lp[i].sc * lp[i].dim) {
            lp[i].dim *= lp[i - 1].dim;
            for (std::size_t j = i - 1; j + 1 < nlp; ++j) lp[j] = lp[j + 1];
            --nlp;
        }
    }
    tape::StridedPlan p; p.has_b = B != nullptr;
    for (std::size_t i = 0; i < nlp; ++i) if (lp[i].dim != 1) { const int d = p.depth++; p.dim[d] = lp[i].dim; p.sa[d] = lp[i].sa; p.sb[d] = lp[i].sb; p.sc[d] = lp[i].sc; }
    return p;
}
inline bool coalesce(const Desc& L, std::uint64_t group, std::uint8_t* seq, int& n, std::int64_t& dim, std::int64_t& stride) {
    int first = -1; n = 0; dim = 1;
    for (int a = 0; a < L.rank; ++a) if ((group >> L.lab[a]) & 1u) { if (first < 0) first = a; else if (a != first + n) return false; seq[n++] = L.lab[a]; dim *= L.dim[a]; stride = L.stride[a]; }
    return n > 0;
}
inline bool make_tile(const Desc& A, const Desc& B, const Desc& C, std::uint64_t inter, const std::int64_t* gdim, tape::TilePlan& tp) {
    if (A.repeat || B.repeat || C.repeat) return false;
    const std::uint64_t Bm = A.mask & B.mask & inter, Km = A.mask & B.mask & ~inter, Mm = A.mask & ~B.mask, Nm = B.mask & ~A.mask;
    if (!Km || !Mm || !Nm) return false;
    std::uint8_t sAm[kRank], sCm[kRank], sBn[kRank], sCn[kRank], sAk[kRank], sBk[kRank]; int nAm, nCm, nBn, nCn, nAk, nBk; std::int64_t dM, dM2, dN, dN2, dK, dK2;
    if (!coalesce(A, Mm, sAm, nAm, dM, tp.sAm) || !coalesce(C, Mm, sCm, nCm, dM2, tp.sCm) || nAm != nCm || !std::equal(sAm, sAm + nAm, sCm)) return false;
    if (!coalesce(B, Nm, sBn, nBn, dN, tp.sBn) || !coalesce(C, Nm, sCn, nCn, dN2, tp.sCn) || nBn != nCn || !std::equal(sBn, sBn + nBn, sCn)) return false;
    if (!coalesce(A, Km, sAk, nAk, dK, tp.sAk) || !coalesce(B, Km, sBk, nBk, dK2, tp.sBk) || nAk != nBk || !std::equal(sAk, sAk + nAk, sBk)) return false;
    tp.M = dM; tp.N = dN; tp.K = dK; tp.bdepth = 0;
    for (std::uint64_t m = Bm; m; m &= m - 1) { const int l = std::countr_zero(m), d = tp.bdepth++; tp.bdim[d] = gdim[l]; tp.bsa[d] = label_stride(A, l); tp.bsb[d] = label_stride(B, l); tp.bsc[d] = label_stride(C, l); }
    return true;
}
// A pair with a sparse ORIGINAL operand may be run by a registered route: the pair equation is derived from the label ids (no text), interned (its canonical id keys the kernel index), and the route ranking
// (`choose`: the experts / student / models of the registry) ranks the routes that apply to it; the best that is not the planner itself (legacy.* / plan.*: it would recurse) is the step. Plan-time only (the
// plan is cached per signature); the run re-validates (a route that declines makes the program fail and the caller falls back).
struct KernelPick { std::uint64_t route_id = 0; const Equation* sub = nullptr; double ns = 0; };
inline bool kernel_pick(const Ctx& c, const Desc* D, int n, const Desc& C, double own_ns, KernelPick& kp) {
    const auto sparse_original = [&](const Desc& L) { return L.slot < c.nin && (*c.args)[static_cast<std::size_t>(L.slot)].sparse != nullptr; };
    LabelList ins[3]; if (n < 2 || n > 3) return false;
    bool any_sparse = false; for (int i = 0; i < n; ++i) { ins[i] = LabelList{D[i].lab, D[i].rank}; any_sparse |= sparse_original(D[i]); }
    Equation R;
    if (!derive_equation(*c.E, std::span<const LabelList>(ins, static_cast<std::size_t>(n)), LabelList{C.lab, C.rank}, R)) return false;
    const Equation* sub = intern_equation(R); if (!sub) return false;
    if (n == 3 && (any_sparse || sub->cid != static_cast<std::uint32_t>(EqId::Chain3))) return false;   // the three-operand step is the fused chain3 kernels (dense, canonical ab,bc,cd->ad)
    static const float dummy = 0.f;   // an intermediate does not exist at plan time: a dense operand of the right shape (the probes read headers, never the cells)
    std::vector<Arg> ar; ar.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const Desc& L = D[i];
        if (sparse_original(L)) { ar.push_back((*c.args)[static_cast<std::size_t>(L.slot)]); continue; }
        Arg a; if (L.slot < c.nin) { a.dense = (*c.args)[static_cast<std::size_t>(L.slot)].dense; if (!a.dense) a.dense = (*c.args)[static_cast<std::size_t>(L.slot)].twin; } else a.dense = &dummy;
        a.dense_dims.assign(L.dim, L.dim + L.rank); ar.push_back(std::move(a));
    }
    Request req; req.want = Format::Dense;
    for (const Candidate& cd : choose(*sub, ar, req)) {
        if (!cd.rp || cd.rp->legacy || cd.rp->planner) continue;
        kp = {cd.rp->id, sub, (cd.predicted_ms + cd.conversion_ms) * 1e6};
        // a sparse original operand has no plan step of its own (the Kernel step IS the way to run it); a dense pair / the chain3 triple must beat the plan's own steps (own_ns) under the same ranking
        return any_sparse || kp.ns < own_ns;
    }
    return false;
}
// the plan's own price of a dense pair (Gemm / TilePack / Strided step: the multiply-adds over the union of the labels at the fitted rates, plus the step and call overheads; permutation passes are not
// counted, which favours the plan's own step: a registered route has to be clearly cheaper)
inline double own_pair_ns(const Desc& A, const Desc& B, StepKind k, const std::int64_t* gdim, const CostCoeffs& cf) {
    double macs = 1; for (std::uint64_t m = A.mask | B.mask; m; m &= m - 1) macs *= static_cast<double>(gdim[std::countr_zero(m)]);
    const double rate = k == StepKind::Gemm ? cf.gemm_mac_ns : k == StepKind::TilePack ? cf.tile_mac_ns : cf.strided_mac_ns;
    return macs * rate + cf.step_ns + cf.call_ns;
}
}  // namespace detail

// ---- Order policies: which pair of the active tensors is contracted next -----------------------------------------------------------------------------------------------------------------------
// next(act, n, out_mask, gdim, bi, bj): bi < bj indexes `act`.
struct GreedyOrder {   // the tape's: cheapest pair by (output elements * contracted extent + a quarter of the bytes moved)
    static void next(const Desc* act, int n, std::uint64_t out_mask, const std::int64_t* gdim, int& bi, int& bj) {
        bi = 0; bj = 1; double best = 1e300;
        for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
            std::uint64_t ext = out_mask; for (int k = 0; k < n; ++k) if (k != i && k != j) ext |= act[k].mask;
            const Desc &A = act[i], &Bj = act[j];
            const std::uint64_t inter = (A.mask | Bj.mask) & ext, contr = (A.mask & Bj.mask) & ~ext;
            const double oe = static_cast<double>(detail::mask_size(inter, gdim)), ke = static_cast<double>(detail::mask_size(contr, gdim));
            const double cost = oe * std::max(1.0, ke) + 0.25 * (static_cast<double>(detail::numel(A)) + static_cast<double>(detail::numel(Bj)) + oe);
            if (cost < best) { best = cost; bi = i; bj = j; }
        }
    }
};
struct LeftFoldOrder {   // operands in the order written: ((t0 t1) t2) ...
    static void next(const Desc*, int, std::uint64_t, const std::int64_t*, int& bi, int& bj) { bi = 0; bj = 1; }
};
struct SelingerOrder {   // DP over subsets of the active tensors: minimise the multiply-adds of the tree, ties by the sum of intermediate sizes; the first merge of two leaves of the best tree is taken
    static void next(const Desc* act, int n, std::uint64_t out_mask, const std::int64_t* gdim, int& bi, int& bj) {
        if (n <= 2) { bi = 0; bj = 1; return; }
        const unsigned full = (1u << n) - 1u;
        std::array<std::uint64_t, 256> lab{}; std::array<double, 256> f{}, im{}; std::array<unsigned, 256> split{};
        for (unsigned S = 1; S <= full; ++S) { std::uint64_t m = 0; for (int i = 0; i < n; ++i) if ((S >> i) & 1u) m |= act[i].mask; lab[S] = m; }
        auto keep = [&](unsigned S) { std::uint64_t outside = out_mask; for (int i = 0; i < n; ++i) if (!((S >> i) & 1u)) outside |= act[i].mask; return lab[S] & outside; };
        for (unsigned S = 1; S <= full; ++S) {
            if (std::popcount(S) < 2) { f[S] = 0; im[S] = 0; continue; }
            double bf = 1e300, bm = 1e300; unsigned bs = 0; const unsigned low = S & (~S + 1u);
            for (unsigned A = (S - 1) & S; A; A = (A - 1) & S) {
                if (!(A & low)) continue;   // each unordered split once: A holds the lowest member
                const unsigned B = S ^ A; if (!B) continue;
                const double cost = f[A] + f[B] + static_cast<double>(detail::mask_size(lab[A] | lab[B], gdim));
                const double mem = im[A] + im[B] + static_cast<double>(detail::mask_size(keep(S), gdim));
                if (cost < bf || (cost == bf && mem < bm)) { bf = cost; bm = mem; bs = A; }
            }
            f[S] = bf; im[S] = bm; split[S] = bs;
        }
        // descend from the full set to a node whose two children are leaves
        unsigned S = full;
        for (;;) {
            const unsigned A = split[S], B = S ^ A;
            if (std::popcount(A) >= 2) { S = A; continue; }
            if (std::popcount(B) >= 2) { S = B; continue; }
            bi = std::countr_zero(A); bj = std::countr_zero(B); if (bi > bj) std::swap(bi, bj);
            return;
        }
    }
};

// ---- Rule policies: how a pair runs ---------------------------------------------------------------------------------------------------------------------------------------------------------------
struct Pick { StepKind kind = StepKind::Strided; tape::TilePlan tp; };
namespace detail {
// GEMM applies to a pair with a contracted label group, no repeated label, and (any) batch / M / N groups
inline bool gemm_shaped(const Desc& A, const Desc& B, std::uint64_t inter) { return !A.repeat && !B.repeat && (A.mask & B.mask & ~inter) != 0; }
}  // namespace detail
struct TapeRule {   // the tape's thresholds: tile-and-pack for a big, compute-bound GEMM-shaped pair, else the strided iterator
    static Pick choose(const Desc& A, const Desc& B, const Desc& C, std::uint64_t inter, const std::int64_t* gdim, const CostEnv& env) {
        Pick pk; const double bytes = 4.0 * (static_cast<double>(detail::numel(A)) + static_cast<double>(detail::numel(B)) + static_cast<double>(detail::numel(C)));
        const double flops = 2.0 * static_cast<double>(detail::mask_size(inter | (A.mask & B.mask), gdim));
        if (env.opt.tilepack && 4.0 * static_cast<double>(detail::numel(A) + detail::numel(B)) > static_cast<double>(env.opt.tile_min_bytes) && flops / std::max(1.0, bytes) > env.opt.tile_min_intensity
            && detail::make_tile(A, B, C, inter, gdim, pk.tp)) pk.kind = StepKind::TilePack;
        return pk;
    }
};
struct GemmRule {   // GEMM (transpose - batched GEMM - transpose) whenever the pair is GEMM-shaped, the strided iterator otherwise
    static Pick choose(const Desc& A, const Desc& B, const Desc&, std::uint64_t inter, const std::int64_t*, const CostEnv&) {
        Pick pk; if (detail::gemm_shaped(A, B, inter)) pk.kind = StepKind::Gemm; return pk;
    }
};
struct CostRule {   // the cheapest of the applicable strategies by the analytic cost of CostCoeffs over HwFeatures
    static Pick choose(const Desc& A, const Desc& B, const Desc& C, std::uint64_t inter, const std::int64_t* gdim, const CostEnv& env) {
        const CostCoeffs& k = env.k;
        const double macs = static_cast<double>(detail::mask_size(A.mask | B.mask, gdim)), bytes = 4.0 * (static_cast<double>(detail::numel(A)) + static_cast<double>(detail::numel(B)) + static_cast<double>(detail::numel(C)));
        const double far = bytes > env.hw.l3_bytes ? bytes * k.far_byte_ns : 0.0;
        Pick best; double bc = macs * k.strided_mac_ns + far;
        tape::TilePlan tp;
        if (env.opt.tilepack && detail::make_tile(A, B, C, inter, gdim, tp)) { const double c = macs * k.tile_mac_ns + bytes * k.perm_byte_ns + far; if (c < bc) { bc = c; best.kind = StepKind::TilePack; best.tp = tp; } }
        if (detail::gemm_shaped(A, B, inter)) { const double c = k.call_ns + macs * k.gemm_mac_ns + 2.0 * bytes * k.perm_byte_ns + far; if (c < bc) { bc = c; best.kind = StepKind::Gemm; } }
        return best;
    }
};

// ---- the Decompose stage: a pairwise program under an Order policy and a Rule policy -------------------------------------------------------------------------------------------------------------------
// Passes: (1) a label private to one operand is summed out first; (2) operands left with one identical label sequence are contracted by one fused Hadamard-reduce; (3) the rest pairwise (Order picks the pair,
// Rule the kernel); the last tensor is emitted in output order. Returns false when the query is outside what a dense program takes (an operand without a dense buffer, an empty or broadcast extent, a repeated
// output label, too many steps / slots). The environment is read through `ProgramEnv::get()` (set once before the queries: hardware, coefficients, options).
struct ProgramEnv {
    static CostEnv& get() { static CostEnv e = [] { CostEnv x; if (const double l3 = machine::current().plan_l3_bytes; l3 > 0) x.hw.l3_bytes = l3; return x; }(); return e; }
};
template <class Order, class Rule> struct ProgramDecompose {
    static bool decompose(const Ctx& c, Program& p) { return build(c, p, ProgramEnv::get()); }
    static bool build(const Ctx& c, Program& p, const CostEnv& env) {
        using namespace detail;
        const Equation& E = *c.E; const PlanOptions& opt = env.opt;
        if (E.nin < 1 || E.nin > kEqMaxOps) return false;
        std::int64_t gdim[kEqMaxLabels]{};
        std::array<Desc, kMaxSlots> pool{};
        int nslots = 0;
        auto new_slot = [&](const Desc& L) -> int {
            if (nslots >= kMaxSlots) return -1;
            Desc d = L; d.slot = nslots; pool[static_cast<std::size_t>(nslots)] = d;
            Slot s; s.layout = Layout::Dense; s.rank = L.rank; s.numel = numel(L); for (int a = 0; a < L.rank; ++a) s.dim[static_cast<std::size_t>(a)] = L.dim[a];
            return p.add_slot(s) < 0 ? -1 : nslots++;
        };
        for (std::size_t k = 0; k < E.nin; ++k) {
            const Arg& x = (*c.args)[k];
            if (!c.dense_ok[k] || x.nc_sparse || x.derived || x.ones) return false;
            const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims;
            if (d.size() != E.rank[k] || E.rank[k] > kRank) return false;
            Desc L; L.rank = E.rank[k];
            for (int a = 0; a < L.rank; ++a) {
                const int l = E.lab[k][static_cast<std::size_t>(a)]; const std::int64_t e = static_cast<std::int64_t>(d[static_cast<std::size_t>(a)]);
                if (e <= 0 || (gdim[l] != 0 && gdim[l] != e)) return false;
                gdim[l] = e; L.lab[a] = static_cast<std::uint8_t>(l); L.dim[a] = e; if ((L.mask >> l) & 1u) L.repeat = true; L.mask |= std::uint64_t{1} << l;
            }
            std::int64_t st = 1; for (int a = L.rank - 1; a >= 0; --a) { L.stride[a] = st; st *= L.dim[a]; }
            if (new_slot(L) < 0) return false;
        }
        const std::uint64_t out_mask = E.out_mask; std::uint8_t outseq[kRank]; const int nout = E.nout;
        { std::uint64_t seen = 0; for (int a = 0; a < nout; ++a) { outseq[a] = E.out[static_cast<std::size_t>(a)]; if ((seen >> outseq[a]) & 1u) return false; seen |= std::uint64_t{1} << outseq[a]; if (gdim[outseq[a]] == 0) return false; } }
        const Desc outL = contiguous(outseq, nout, gdim);
        auto add_step = [&](StepKind kind, int nin, int in0, int in1, int out, StepPay*& sp) -> bool {
            if (p.nsteps >= kMaxSteps) return false;
            sp = &p.pay.s[p.nsteps]; *sp = StepPay{}; Step& st = p.steps[p.nsteps]; st = Step{}; ++p.nsteps;
            st.kind = kind; st.nin = static_cast<std::uint8_t>(nin); st.in[0] = static_cast<std::int8_t>(in0); if (nin > 1) st.in[1] = static_cast<std::int8_t>(in1); st.out = static_cast<std::int8_t>(out); st.payload = static_cast<std::uint16_t>(p.nsteps - 1);
            return true;
        };
        int active[kEqMaxOps]; int na = static_cast<int>(E.nin); for (int i = 0; i < na; ++i) active[i] = i;
        auto others_mask = [&](int skip) { std::uint64_t m = out_mask; for (int j = 0; j < na; ++j) if (j != skip) m |= pool[static_cast<std::size_t>(active[j])].mask; return m; };

        // pass 1: private labels
        for (int i = 0; i < na; ++i) {
            const Desc L = pool[static_cast<std::size_t>(active[i])]; const std::uint64_t Pm = L.mask & ~others_mask(i);
            if (!Pm) continue;
            std::uint8_t kseq[kRank]; int nk = 0; std::uint64_t kept = 0;
            for (int a = 0; a < L.rank; ++a) if (!((Pm >> L.lab[a]) & 1u) && !((kept >> L.lab[a]) & 1u)) { kseq[nk++] = L.lab[a]; kept |= std::uint64_t{1} << L.lab[a]; }
            const Desc NL = contiguous(kseq, nk, gdim); const int ns = new_slot(NL); if (ns < 0) return false;
            int nP = 0; for (int a = 0; a < L.rank; ++a) nP += (Pm >> L.lab[a]) & 1u;
            bool trailing = !L.repeat; for (int a = 0; a < L.rank && trailing; ++a) trailing = (((Pm >> L.lab[a]) & 1u) != 0) == (a >= L.rank - nP);
            StepPay* sp;
            if (trailing) { if (!add_step(StepKind::RowReduce, 1, L.slot, -1, ns, sp)) return false; sp->outer = numel(NL); sp->inner = mask_size(Pm, gdim); }
            else { if (!add_step(StepKind::Strided, 1, L.slot, -1, ns, sp)) return false; sp->st = make_strided(L, nullptr, NL, gdim); }
            active[i] = ns;
        }
        // pass 2: one fused Hadamard-reduce over operands with one identical label sequence
        if (opt.hadamard && na >= 2 && na <= 4) {
            const Desc& A0 = pool[static_cast<std::size_t>(active[0])]; bool same = !A0.repeat && nout <= A0.rank;
            for (int j = 1; j < na && same; ++j) { const Desc& Lj = pool[static_cast<std::size_t>(active[j])]; same = Lj.rank == A0.rank && !Lj.repeat && std::equal(Lj.lab, Lj.lab + Lj.rank, A0.lab); }
            for (int a = 0; a < nout && same; ++a) same = A0.lab[a] == outseq[a];
            if (same) {
                std::int64_t S = 1, N = 1; for (int a = 0; a < A0.rank; ++a) (a < nout ? S : N) *= A0.dim[a];
                const int rs = new_slot(outL); if (rs < 0) return false;
                StepPay* sp; if (!add_step(StepKind::Hadamard, na, active[0], -1, rs, sp)) return false;
                p.steps[static_cast<std::size_t>(p.nsteps - 1)].nin = static_cast<std::uint8_t>(na);
                for (int j = 0; j < na && j < kMaxStepIn; ++j) p.steps[static_cast<std::size_t>(p.nsteps - 1)].in[static_cast<std::size_t>(j)] = static_cast<std::int8_t>(active[j]);
                sp->outer = S; sp->inner = N; p.result = static_cast<std::int8_t>(rs); na = 0;
            }
        }
        // pass 3: pairwise
        while (na >= 2) {
            Desc act[kEqMaxOps]; for (int i = 0; i < na; ++i) act[i] = pool[static_cast<std::size_t>(active[i])];
            if (opt.kernels && na == 3) {   // the last three operands as ONE fused chain3 kernel (a registered route; dense, canonical ab,bc,cd->ad)
                detail::KernelPick k3;
                if (detail::kernel_pick(c, act, 3, outL, std::numeric_limits<double>::infinity(), k3)) {
                    const int rs = new_slot(outL); if (rs < 0) return false;
                    StepPay* sp3; if (!add_step(StepKind::Kernel, 3, act[0].slot, act[1].slot, rs, sp3)) return false;
                    p.steps[static_cast<std::size_t>(p.nsteps - 1)].in[2] = static_cast<std::int8_t>(act[2].slot);
                    sp3->route_id = k3.route_id; sp3->sub = k3.sub; sp3->kernel_ns = k3.ns; p.result = static_cast<std::int8_t>(rs); na = 0; break;
                }
            }
            int bi = 0, bj = 1; Order::next(act, na, out_mask, gdim, bi, bj);
            const bool final_step = na == 2;
            std::uint64_t ext = out_mask; for (int k = 0; k < na; ++k) if (k != bi && k != bj) ext |= act[k].mask;
            const Desc A = act[bi], Bj = act[bj]; const std::uint64_t inter = (A.mask | Bj.mask) & ext;
            Desc C;
            if (final_step) C = outL;
            else {
                std::uint8_t seq[kRank]; int n = 0; std::uint64_t got = 0;
                for (int a = 0; a < A.rank; ++a) if (((inter >> A.lab[a]) & 1u) && !((got >> A.lab[a]) & 1u)) { seq[n++] = A.lab[a]; got |= std::uint64_t{1} << A.lab[a]; }
                for (int a = 0; a < Bj.rank; ++a) if (((inter >> Bj.lab[a]) & 1u) && !((got >> Bj.lab[a]) & 1u)) { seq[n++] = Bj.lab[a]; got |= std::uint64_t{1} << Bj.lab[a]; }
                C = contiguous(seq, n, gdim);
            }
            const Pick pk = Rule::choose(A, Bj, C, inter, gdim, env);
            detail::KernelPick kp; const bool kern = opt.kernels && detail::kernel_pick(c, std::array<Desc, 2>{A, Bj}.data(), 2, C, detail::own_pair_ns(A, Bj, pk.kind, gdim, env.k), kp);   // a registered route for a pair with a sparse original operand
            int produced = -1; StepPay* sp;
            if (kern) {
                const int cs = new_slot(C); if (cs < 0) return false; produced = cs;
                if (!add_step(StepKind::Kernel, 2, A.slot, Bj.slot, cs, sp)) return false;
                sp->route_id = kp.route_id; sp->sub = kp.sub; sp->kernel_ns = kp.ns;
            } else if (pk.kind == StepKind::Gemm) {
                // groups in ascending label id: batch (in both and still needed), M (A only), K (in both, contracted), N (B only)
                const std::uint64_t Bm = A.mask & Bj.mask & inter, Km = A.mask & Bj.mask & ~inter, Mm = A.mask & ~Bj.mask, Nm = Bj.mask & ~A.mask;
                std::uint8_t sA[kRank], sB[kRank], sC[kRank]; int nA = 0, nB = 0, nC = 0;
                auto put = [](std::uint8_t* s, int& n, std::uint64_t m) { for (; m; m &= m - 1) s[n++] = static_cast<std::uint8_t>(std::countr_zero(m)); };
                put(sA, nA, Bm); put(sA, nA, Mm); put(sA, nA, Km);          // A -> [batch, M, K]
                put(sB, nB, Bm); put(sB, nB, Km); put(sB, nB, Nm);          // B -> [batch, K, N]
                put(sC, nC, Bm); put(sC, nC, Mm); put(sC, nC, Nm);          // C -> [batch, M, N]
                auto same_seq = [](const Desc& L, const std::uint8_t* s, int n) { return L.rank == n && std::equal(L.lab, L.lab + n, s); };
                int ia = A.slot, ib = Bj.slot;
                if (!same_seq(A, sA, nA)) { const Desc PA = contiguous(sA, nA, gdim); ia = new_slot(PA); if (ia < 0 || !add_step(StepKind::Strided, 1, A.slot, -1, ia, sp)) return false; sp->st = make_strided(A, nullptr, PA, gdim); }
                if (!same_seq(Bj, sB, nB)) { const Desc PB = contiguous(sB, nB, gdim); ib = new_slot(PB); if (ib < 0 || !add_step(StepKind::Strided, 1, Bj.slot, -1, ib, sp)) return false; sp->st = make_strided(Bj, nullptr, PB, gdim); }
                const Desc G = contiguous(sC, nC, gdim);
                const bool direct = !final_step || same_seq(outL, sC, nC);   // an intermediate keeps the GEMM order; the result must be in output order
                const int gs = new_slot(direct && final_step ? outL : G); if (gs < 0) return false;
                if (!add_step(StepKind::Gemm, 2, ia, ib, gs, sp)) return false;
                sp->batch = mask_size(Bm, gdim); sp->M = mask_size(Mm, gdim); sp->N = mask_size(Nm, gdim); sp->K = mask_size(Km, gdim);
                produced = gs;
                if (final_step && !direct) {
                    const int rs = new_slot(outL); if (rs < 0 || !add_step(StepKind::Strided, 1, gs, -1, rs, sp)) return false;
                    sp->st = make_strided(G, nullptr, outL, gdim); produced = rs;
                }
            } else {
                const int cs = new_slot(C); if (cs < 0) return false; produced = cs;
                if (!add_step(pk.kind, 2, A.slot, Bj.slot, cs, sp)) return false;
                if (pk.kind == StepKind::TilePack) sp->tp = pk.tp; else sp->st = make_strided(A, &Bj, C, gdim);
            }
            if (final_step) { p.result = static_cast<std::int8_t>(produced); na = 0; }
            else { for (int j = bj; j + 1 < na; ++j) active[j] = active[j + 1]; --na; active[bi] = produced; }
        }
        if (na == 1) {   // one tensor left (a single operand, or what the private-label pass produced): it must reach the result slot in output order
            const Desc L = pool[static_cast<std::size_t>(active[0])];
            bool same = L.rank == nout; for (int a = 0; same && a < nout; ++a) same = L.lab[a] == outseq[a];
            if (same && L.slot >= static_cast<int>(E.nin)) p.result = static_cast<std::int8_t>(L.slot);
            else { const int rs = new_slot(outL); StepPay* sp; if (rs < 0 || !add_step(StepKind::Strided, 1, L.slot, -1, rs, sp)) return false; sp->st = make_strided(L, nullptr, outL, gdim); p.result = static_cast<std::int8_t>(rs); }
        }
        return p.result >= 0;
    }
};

// ---- the cost of a program (generic: the plan, the hardware features and the coefficients) ----------------------------------------------------------------------------------------------------------
struct ProgramCost {
    // The cost is LINEAR in the coefficients: ns = sum_i f[i] * k[i]. `features` returns the f (what each coefficient is multiplied by), so the fit regresses measured times on them
    // (scripts/fit_plan_coeffs.sh) and `of` is the dot product: ONE definition of the cost for the decision and for the fit.
    static void features(const Program& p, const Ctx& c, const CostEnv& env, double* f) {
        for (std::size_t i = 0; i < CostCoeffs::kCount; ++i) f[i] = 0;
        enum { kCall, kGemm, kStrided, kTile, kPerm, kReduce, kHad, kFused, kFar, kStep, kRun };   // = kCoeffNames order
        f[kRun] = 1;
        for (int i = 0; i < p.nsteps; ++i) {
            const Step& st = p.steps[static_cast<std::size_t>(i)]; const StepPay& sp = p.pay.s[static_cast<std::size_t>(i)];
            const double out_bytes = 4.0 * static_cast<double>(p.slots[static_cast<std::size_t>(st.out)].numel);
            f[kStep] += 1;
            switch (st.kind) {
                case StepKind::RowReduce: f[kReduce] += 4.0 * static_cast<double>(sp.outer) * static_cast<double>(sp.inner); break;
                case StepKind::Hadamard: f[kHad] += static_cast<double>(sp.outer) * static_cast<double>(sp.inner) * st.nin; break;
                case StepKind::Strided: { double m = 1; for (int d = 0; d < sp.st.depth; ++d) m *= static_cast<double>(sp.st.dim[d]); if (st.nin == 2) f[kStrided] += m; else f[kPerm] += m * 4.0; break; }
                case StepKind::TilePack: { double m = static_cast<double>(sp.tp.M) * static_cast<double>(sp.tp.N) * static_cast<double>(sp.tp.K); for (int d = 0; d < sp.tp.bdepth; ++d) m *= static_cast<double>(sp.tp.bdim[d]); f[kTile] += m; break; }
                case StepKind::Gemm: f[kCall] += static_cast<double>(sp.batch); f[kGemm] += static_cast<double>(sp.batch) * static_cast<double>(sp.M) * static_cast<double>(sp.N) * static_cast<double>(sp.K); break;
                case StepKind::FusedStar: f[kFused] += 4.0 * c.anumel; break;
                default: break;   // Kernel: priced by `of` (the route ranking), not by a coefficient
            }
            if (out_bytes > env.hw.l3_bytes) f[kFar] += out_bytes;   // an intermediate that no longer fits the last-level cache is written far
        }
    }
    static double of(const Program& p, const Ctx& c, const CostEnv& env) {
        double f[CostCoeffs::kCount]; features(p, c, env, f); const CostCoeffs& k = env.k;
        const auto kv = k.values();
        double ns = 0; for (std::size_t i = 0; i < CostCoeffs::kCount; ++i) ns += f[i] * kv[i];
        for (int i = 0; i < p.nsteps; ++i) if (p.steps[static_cast<std::size_t>(i)].kind == StepKind::Kernel) ns += p.pay.s[static_cast<std::size_t>(i)].kernel_ns;
        return ns;
    }
};

}  // namespace logds::AGREE::coo::routes::plan
