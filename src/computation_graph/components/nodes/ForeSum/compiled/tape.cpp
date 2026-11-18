// tape.cpp - compiler (three passes + arena) and executor of the einsum tape (tape.hpp). Labels are Equation ids; every mask is a uint64 over those ids.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/compiled/tape.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/tape_simd.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace logds::AGREE::tape {
namespace {
using coo::kEqMaxLabels;
struct Layout {   // a tensor as it lies in memory: axis a carries label lab[a], extent dim[a], element stride stride[a]
    std::uint8_t rank = 0; std::uint8_t lab[kMaxRank]{}; std::int64_t dim[kMaxRank]{}, stride[kMaxRank]{}; std::uint64_t mask = 0; bool repeat = false;
};
std::int64_t numel(const Layout& L) { std::int64_t n = 1; for (int a = 0; a < L.rank; ++a) n *= L.dim[a]; return n; }
std::int64_t label_stride(const Layout& L, int l) { std::int64_t s = 0; for (int a = 0; a < L.rank; ++a) if (L.lab[a] == l) s += L.stride[a]; return s; }   // a repeated label walks the diagonal: strides add
Layout contiguous(const std::uint8_t* seq, int n, const std::int64_t* gdim) {
    Layout L; L.rank = static_cast<std::uint8_t>(n);
    for (int a = 0; a < n; ++a) { L.lab[a] = seq[a]; L.dim[a] = gdim[seq[a]]; if ((L.mask >> seq[a]) & 1u) L.repeat = true; L.mask |= std::uint64_t{1} << seq[a]; }
    std::int64_t st = 1; for (int a = n - 1; a >= 0; --a) { L.stride[a] = st; st *= L.dim[a]; }
    return L;
}
std::int64_t mask_size(std::uint64_t m, const std::int64_t* gdim) { std::int64_t p = 1; while (m) { p *= gdim[std::countr_zero(m)]; m &= m - 1; } return p; }

// loop nest of one strided step: every label of A, B and C is a loop; the innermost is the one the vector kernel likes best, the rest are ordered by the output stride; adjacent loops that are one
// progression in every tensor are merged (a contiguous elementwise product becomes ONE loop)
StridedPlan make_strided(const Layout& A, const Layout* B, const Layout& C, const std::int64_t* gdim) {
    struct Lp { std::int64_t dim, sa, sb, sc; };
    std::vector<Lp> lp; std::uint64_t all = A.mask | C.mask | (B ? B->mask : 0);
    for (std::uint64_t m = all; m; m &= m - 1) { const int l = std::countr_zero(m); lp.push_back({gdim[l], label_stride(A, l), B ? label_stride(*B, l) : 0, label_stride(C, l)}); }
    auto score = [&](const Lp& x) { return (x.sc == 1 ? 4 : 0) + ((x.sa == 0 || x.sa == 1) ? 1 : 0) + ((!B || x.sb == 0 || x.sb == 1) ? 1 : 0) + ((x.sc == 0 && x.sa == 1 && (!B || x.sb == 1)) ? 6 : 0) + (x.dim >= 8 ? 1 : 0); };
    if (!lp.empty()) {
        std::size_t bi = 0; for (std::size_t i = 1; i < lp.size(); ++i) if (score(lp[i]) > score(lp[bi])) bi = i;
        std::swap(lp[bi], lp.back());
        std::sort(lp.begin(), lp.end() - 1, [](const Lp& x, const Lp& y) { return x.sc != y.sc ? x.sc > y.sc : x.sa != y.sa ? x.sa > y.sa : x.sb > y.sb; });
    }
    for (std::size_t i = lp.size(); i-- > 1;) {   // merge loop i-1 (outer) into loop i (inner)
        if (lp[i - 1].sa == lp[i].sa * lp[i].dim && lp[i - 1].sb == lp[i].sb * lp[i].dim && lp[i - 1].sc == lp[i].sc * lp[i].dim) { lp[i].dim *= lp[i - 1].dim; lp.erase(lp.begin() + static_cast<std::ptrdiff_t>(i - 1)); }
    }
    StridedPlan p; p.has_b = B != nullptr;
    for (const Lp& x : lp) if (x.dim != 1) { const int d = p.depth++; p.dim[d] = x.dim; p.sa[d] = x.sa; p.sb[d] = x.sb; p.sc[d] = x.sc; }
    return p;
}
// the labels of `group` as one run of consecutive axes of L: its sequence, extent and the stride of its last axis (false: not one progression)
bool coalesce(const Layout& L, std::uint64_t group, std::uint8_t* seq, int& n, std::int64_t& dim, std::int64_t& stride) {
    int first = -1; n = 0; dim = 1;
    for (int a = 0; a < L.rank; ++a) if ((group >> L.lab[a]) & 1u) { if (first < 0) first = a; else if (a != first + n) return false; seq[n++] = L.lab[a]; dim *= L.dim[a]; stride = L.stride[a]; }
    return n > 0;
}
bool make_tile(const Layout& A, const Layout& B, const Layout& C, std::uint64_t inter, const std::int64_t* gdim, TilePlan& tp) {
    if (A.repeat || B.repeat || C.repeat) return false;
    const std::uint64_t Bm = A.mask & B.mask & inter, Km = A.mask & B.mask & ~inter, Mm = A.mask & ~B.mask, Nm = B.mask & ~A.mask;
    if (!Km || !Mm || !Nm) return false;
    std::uint8_t sAm[kMaxRank], sCm[kMaxRank], sBn[kMaxRank], sCn[kMaxRank], sAk[kMaxRank], sBk[kMaxRank]; int nAm, nCm, nBn, nCn, nAk, nBk; std::int64_t dM, dM2, dN, dN2, dK, dK2;
    if (!coalesce(A, Mm, sAm, nAm, dM, tp.sAm) || !coalesce(C, Mm, sCm, nCm, dM2, tp.sCm) || nAm != nCm || !std::equal(sAm, sAm + nAm, sCm)) return false;
    if (!coalesce(B, Nm, sBn, nBn, dN, tp.sBn) || !coalesce(C, Nm, sCn, nCn, dN2, tp.sCn) || nBn != nCn || !std::equal(sBn, sBn + nBn, sCn)) return false;
    if (!coalesce(A, Km, sAk, nAk, dK, tp.sAk) || !coalesce(B, Km, sBk, nBk, dK2, tp.sBk) || nAk != nBk || !std::equal(sAk, sAk + nAk, sBk)) return false;
    tp.M = dM; tp.N = dN; tp.K = dK; tp.bdepth = 0;
    for (std::uint64_t m = Bm; m; m &= m - 1) { const int l = std::countr_zero(m), d = tp.bdepth++; tp.bdim[d] = gdim[l]; tp.bsa[d] = label_stride(A, l); tp.bsb[d] = label_stride(B, l); tp.bsc[d] = label_stride(C, l); }
    (void)gdim; return true;
}

struct Builder {
    Tape& T; const std::int64_t* gdim; Layout slot[kMaxSlots]; int nslots = 0;
    bool add(Step*& s) { if (T.nsteps >= kMaxSteps) return false; s = &T.steps[T.nsteps++]; *s = Step{}; return true; }
};
}  // namespace

bool compile(const coo::Equation& E, const std::vector<std::vector<std::int64_t>>& dims, const Options& opt, Tape& T) {
    T = Tape{};
    if (!E.valid || E.nin < 1 || E.nin > coo::kEqMaxOps || dims.size() != E.nin) return false;
    std::int64_t gdim[kEqMaxLabels]{};
    Builder B{T, gdim, {}, 0}; T.nin = E.nin;
    for (int k = 0; k < E.nin; ++k) {
        if (dims[static_cast<std::size_t>(k)].size() != E.rank[static_cast<std::size_t>(k)] || E.rank[static_cast<std::size_t>(k)] > kMaxRank) return false;
        Layout L; L.rank = E.rank[static_cast<std::size_t>(k)];
        for (int a = 0; a < L.rank; ++a) {
            const int l = E.lab[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]; const std::int64_t d = dims[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
            if (d <= 0 || (gdim[l] != 0 && gdim[l] != d)) return false;   // empty or broadcast extents: outside the tape
            gdim[l] = d; L.lab[a] = static_cast<std::uint8_t>(l); L.dim[a] = d; if ((L.mask >> l) & 1u) L.repeat = true; L.mask |= std::uint64_t{1} << l;
        }
        std::int64_t st = 1; for (int a = L.rank - 1; a >= 0; --a) { L.stride[a] = st; st *= L.dim[a]; }
        B.slot[B.nslots++] = L;
    }
    const std::uint64_t out_mask = E.out_mask; std::uint8_t outseq[kMaxRank]; const int nout = E.nout;
    { std::uint64_t seen = 0; for (int a = 0; a < nout; ++a) { outseq[a] = E.out[static_cast<std::size_t>(a)]; if ((seen >> outseq[a]) & 1u) return false; seen |= std::uint64_t{1} << outseq[a]; if (gdim[outseq[a]] == 0) return false; } }
    const Layout outL = contiguous(outseq, nout, gdim);
    T.out_rank = static_cast<std::uint8_t>(nout); T.out_numel = numel(outL); for (int a = 0; a < nout; ++a) T.out_dim[a] = outL.dim[a];

    std::vector<int> active(E.nin); std::iota(active.begin(), active.end(), 0);
    auto others_mask = [&](std::size_t skip) { std::uint64_t m = out_mask; for (std::size_t j = 0; j < active.size(); ++j) if (j != skip) m |= B.slot[active[j]].mask; return m; };

    // ---- pass 1: a label private to one operand is summed out first ----
    for (std::size_t i = 0; i < active.size(); ++i) {
        const Layout L = B.slot[active[i]]; const std::uint64_t P = L.mask & ~others_mask(i);
        if (!P) continue;
        std::uint8_t kseq[kMaxRank]; int nk = 0; std::uint64_t kept = 0;
        for (int a = 0; a < L.rank; ++a) if (!((P >> L.lab[a]) & 1u) && !((kept >> L.lab[a]) & 1u)) { kseq[nk++] = L.lab[a]; kept |= std::uint64_t{1} << L.lab[a]; }
        const Layout NL = contiguous(kseq, nk, gdim); Step* s; if (!B.add(s)) return false;
        int nP = 0; for (int a = 0; a < L.rank; ++a) nP += (P >> L.lab[a]) & 1u;
        bool trailing = !L.repeat; for (int a = 0; a < L.rank && trailing; ++a) trailing = (((P >> L.lab[a]) & 1u) != 0) == (a >= L.rank - nP);
        s->nin = 1; s->in[0] = static_cast<std::int8_t>(active[i]); s->out_numel = numel(NL);
        if (trailing) { s->kind = Kind::RowReduce; s->outer = numel(NL); s->inner = mask_size(P, gdim); }
        else { s->kind = Kind::Strided; s->st = make_strided(L, nullptr, NL, gdim); }
        if (B.nslots >= kMaxSlots) return false;
        s->out = static_cast<std::int8_t>(B.nslots); B.slot[B.nslots] = NL; active[i] = B.nslots++;
    }

    auto emit_final_copy = [&](int sl) -> bool {   // the one operand left must reach the output buffer in output order
        const Layout& L = B.slot[sl];
        if (sl >= E.nin && T.nsteps > 0 && T.steps[T.nsteps - 1].out == sl) {   // produced by the last step, same layout as the output: that step writes the result directly
            bool same = L.rank == nout; for (int a = 0; same && a < nout; ++a) same = L.lab[a] == outseq[a];
            if (same) { T.steps[T.nsteps - 1].out = -1; return true; }
        }
        Step* s; if (!B.add(s)) return false;
        s->kind = Kind::Strided; s->nin = 1; s->in[0] = static_cast<std::int8_t>(sl); s->out = -1; s->out_numel = numel(outL); s->st = make_strided(L, nullptr, outL, gdim);
        return true;
    };

    // ---- pass 2: operands left with one identical label sequence -> ONE fused Hadamard-reduce ----
    if (opt.hadamard && !opt.force_strided && active.size() >= 2 && active.size() <= 4) {
        const Layout& A0 = B.slot[active[0]]; bool same = !A0.repeat && nout <= A0.rank;
        for (std::size_t j = 1; j < active.size() && same; ++j) { const Layout& Lj = B.slot[active[j]]; same = Lj.rank == A0.rank && !Lj.repeat && std::equal(Lj.lab, Lj.lab + Lj.rank, A0.lab); }
        for (int a = 0; a < nout && same; ++a) same = A0.lab[a] == outseq[a];   // the output labels are the leading axes, in output order
        if (same) {
            std::int64_t S = 1, N = 1; for (int a = 0; a < A0.rank; ++a) (a < nout ? S : N) *= A0.dim[a];
            Step* s; if (!B.add(s)) return false;
            s->kind = Kind::Hadamard; s->nin = static_cast<std::uint8_t>(active.size()); for (std::size_t j = 0; j < active.size(); ++j) s->in[j] = static_cast<std::int8_t>(active[j]);
            s->out = -1; s->outer = S; s->inner = N; s->out_numel = S; active.clear();
        }
    }

    // ---- pass 3: greedy pairwise contraction ----
    while (active.size() >= 2) {
        std::size_t bi = 0, bj = 1; double best = 1e300;
        for (std::size_t i = 0; i < active.size(); ++i) for (std::size_t j = i + 1; j < active.size(); ++j) {
            std::uint64_t ext = out_mask; for (std::size_t k = 0; k < active.size(); ++k) if (k != i && k != j) ext |= B.slot[active[k]].mask;
            const Layout &A = B.slot[active[i]], &Bj = B.slot[active[j]];
            const std::uint64_t inter = (A.mask | Bj.mask) & ext, contr = (A.mask & Bj.mask) & ~ext;
            const double oe = static_cast<double>(mask_size(inter, gdim)), ke = static_cast<double>(mask_size(contr, gdim));
            const double cost = oe * std::max(1.0, ke) + 0.25 * (static_cast<double>(numel(A)) + static_cast<double>(numel(Bj)) + oe);
            if (cost < best) { best = cost; bi = i; bj = j; }
        }
        const bool final_step = active.size() == 2;
        std::uint64_t ext = out_mask; for (std::size_t k = 0; k < active.size(); ++k) if (k != bi && k != bj) ext |= B.slot[active[k]].mask;
        const Layout A = B.slot[active[bi]], Bj = B.slot[active[bj]]; const std::uint64_t inter = (A.mask | Bj.mask) & ext;
        Layout C;
        if (final_step) C = outL;
        else { std::uint8_t seq[kMaxRank]; int n = 0; std::uint64_t got = 0;
            for (int a = 0; a < A.rank; ++a) if (((inter >> A.lab[a]) & 1u) && !((got >> A.lab[a]) & 1u)) { seq[n++] = A.lab[a]; got |= std::uint64_t{1} << A.lab[a]; }
            for (int a = 0; a < Bj.rank; ++a) if (((inter >> Bj.lab[a]) & 1u) && !((got >> Bj.lab[a]) & 1u)) { seq[n++] = Bj.lab[a]; got |= std::uint64_t{1} << Bj.lab[a]; }
            C = contiguous(seq, n, gdim); }
        Step* s; if (!B.add(s)) return false;
        s->nin = 2; s->in[0] = static_cast<std::int8_t>(active[bi]); s->in[1] = static_cast<std::int8_t>(active[bj]); s->out_numel = numel(C);
        const double bytes = 4.0 * (static_cast<double>(numel(A)) + static_cast<double>(numel(Bj)) + static_cast<double>(numel(C))); const double flops = 2.0 * static_cast<double>(mask_size(inter | (A.mask & Bj.mask), gdim));
        bool tiled = false;
        if (opt.tilepack && !opt.force_strided && (opt.force_tilepack || (4.0 * static_cast<double>(numel(A) + numel(Bj)) > static_cast<double>(opt.tile_min_bytes) && flops / std::max(1.0, bytes) > opt.tile_min_intensity)))
            tiled = make_tile(A, Bj, C, inter, gdim, s->tp);
        if (tiled) s->kind = Kind::TilePack; else { s->kind = Kind::Strided; s->st = make_strided(A, &Bj, C, gdim); }
        if (final_step) { s->out = -1; active.clear(); }
        else { if (B.nslots >= kMaxSlots) return false; s->out = static_cast<std::int8_t>(B.nslots); B.slot[B.nslots] = C; const int ns = B.nslots++; active.erase(active.begin() + static_cast<std::ptrdiff_t>(bj)); active[bi] = ns; }
    }
    if (active.size() == 1 && !emit_final_copy(active[0])) return false;

    // ---- arena: static liveness, first fit ----
    std::int8_t last_use[kMaxSlots]; std::fill(std::begin(last_use), std::end(last_use), static_cast<std::int8_t>(-1));
    for (int s = 0; s < T.nsteps; ++s) for (int k = 0; k < T.steps[static_cast<std::size_t>(s)].nin; ++k) { const int in = T.steps[static_cast<std::size_t>(s)].in[k]; if (in >= E.nin) last_use[in] = static_cast<std::int8_t>(s); }
    struct Blk { std::size_t off, size; }; std::vector<Blk> freeb; std::size_t high = 0; std::size_t alloc[kMaxSlots]{};
    auto align16 = [](std::size_t n) { return (n + 15) & ~std::size_t{15}; };
    for (int s = 0; s < T.nsteps; ++s) {
        const int out = T.steps[static_cast<std::size_t>(s)].out;
        if (out >= E.nin) {
            const std::size_t req = align16(static_cast<std::size_t>(numel(B.slot[out]))); std::size_t chosen = high, bsz = req; bool reused = false;
            for (std::size_t f = 0; f < freeb.size(); ++f) if (freeb[f].size >= req) { chosen = freeb[f].off; bsz = freeb[f].size; freeb.erase(freeb.begin() + static_cast<std::ptrdiff_t>(f)); reused = true; break; }
            if (!reused) high += req;
            T.slot_off[static_cast<std::size_t>(out)] = chosen; alloc[out] = bsz;
        }
        for (int k = 0; k < T.steps[static_cast<std::size_t>(s)].nin; ++k) { const int in = T.steps[static_cast<std::size_t>(s)].in[k]; if (in >= E.nin && last_use[in] == s) freeb.push_back({T.slot_off[static_cast<std::size_t>(in)], alloc[in]}); }
    }
    T.ws_floats = high;
    return true;
}

namespace {
void run_strided(const StridedPlan& p, const float* a, const float* b, float* c) {
    if (p.depth == 0) { simd::strided_inner(a, 0, b, 0, c, 0, 1); return; }
    const int in = p.depth - 1; std::int64_t idx[kMaxRank]{}; std::int64_t oa = 0, ob = 0, oc = 0;
    for (;;) {
        simd::strided_inner(a + oa, p.sa[in], b ? b + ob : nullptr, p.sb[in], c + oc, p.sc[in], p.dim[in]);
        int l = in - 1;
        for (; l >= 0; --l) {
            ++idx[l]; oa += p.sa[l]; ob += p.sb[l]; oc += p.sc[l];
            if (idx[l] < p.dim[l]) break;
            oa -= p.sa[l] * p.dim[l]; ob -= p.sb[l] * p.dim[l]; oc -= p.sc[l] * p.dim[l]; idx[l] = 0;
        }
        if (l < 0) break;
    }
}
void run_tile(const TilePlan& tp, const float* a, const float* b, float* c) {
    constexpr std::int64_t MT = 64, NT = 64, KT = 64;
    thread_local std::vector<float> Ap(MT * KT), Bp(KT * NT), Cb(MT * NT);
    std::int64_t idx[kMaxRank]{}; std::int64_t oa = 0, ob = 0, oc = 0;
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
                    simd::gemm_tile(Ap.data(), Bp.data(), Cb.data(), static_cast<std::size_t>(mc), static_cast<std::size_t>(nc), static_cast<std::size_t>(kc));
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
}  // namespace

bool run(const Tape& T, const float* const* operands, float* out) {
    thread_local std::vector<float> ws; if (ws.size() < T.ws_floats) ws.resize(T.ws_floats);
    auto in_ptr = [&](int sl) -> const float* { return sl < T.nin ? operands[sl] : ws.data() + T.slot_off[static_cast<std::size_t>(sl)]; };
    for (int s = 0; s < T.nsteps; ++s) {
        const Step& st = T.steps[static_cast<std::size_t>(s)];
        float* o = st.out < 0 ? out : ws.data() + T.slot_off[static_cast<std::size_t>(st.out)];
        switch (st.kind) {
            case Kind::RowReduce: simd::reduce_rows(in_ptr(st.in[0]), static_cast<std::size_t>(st.outer), static_cast<std::size_t>(st.inner), o); break;
            case Kind::Hadamard: { const float* p[4]; for (int j = 0; j < st.nin; ++j) p[j] = in_ptr(st.in[j]); simd::hadamard_reduce(st.nin, p, static_cast<std::size_t>(st.outer), static_cast<std::size_t>(st.inner), o); break; }
            case Kind::Strided: std::memset(o, 0, static_cast<std::size_t>(st.out_numel) * sizeof(float)); run_strided(st.st, in_ptr(st.in[0]), st.nin == 2 ? in_ptr(st.in[1]) : nullptr, o); break;
            case Kind::TilePack: std::memset(o, 0, static_cast<std::size_t>(st.out_numel) * sizeof(float)); run_tile(st.tp, in_ptr(st.in[0]), in_ptr(st.in[1]), o); break;
        }
    }
    return true;
}
}  // namespace logds::AGREE::tape
