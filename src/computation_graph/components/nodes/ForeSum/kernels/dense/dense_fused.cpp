// dense_fused.cpp - see dense_fused.hpp.
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "logds/AGREE/utilities/aligned.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused_simd.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"

namespace logds::AGREE::dense_fused {

Constants& constants() { static Constants c; return c; }

namespace {
// split "ab,bc->ac" into operand label strings and the output; false when there is no "->" or a label is not a letter
bool split_eq(const std::string& eq, std::vector<std::string>& in, std::string& out) {
    const auto arrow = eq.find("->"); if (arrow == std::string::npos) return false;
    out = eq.substr(arrow + 2);
    std::string cur;
    for (std::size_t i = 0; i <= arrow; ++i) { if (i == arrow || eq[i] == ',') { in.push_back(cur); cur.clear(); } else if (std::isalpha(static_cast<unsigned char>(eq[i]))) cur += eq[i]; else if (eq[i] != ' ') return false; }
    for (char c : out) if (!std::isalpha(static_cast<unsigned char>(c))) return false;
    return true;
}
std::size_t ext(std::int64_t v) { return v < 0 ? 0 : static_cast<std::size_t>(v); }
}  // namespace

bool parse_star(const std::string& eq, const std::vector<std::vector<std::int64_t>>& shapes, StarShape& sh) {
    std::vector<std::string> in; std::string out;
    if (!split_eq(eq, in, out) || in.size() < 2 || in.size() > 4 || shapes.size() != in.size() || out.size() != 1) return false;
    for (const auto& l : in) if (l.size() != 3) return false;
    const char s = in[0][0], b = in[0][1];
    if (out[0] != s || s == b) return false;
    std::string priv;
    for (std::size_t j = 0; j < in.size(); ++j) {
        if (in[j][0] != s || in[j][1] != b) return false;
        const char p = in[j][2]; if (p == s || p == b || priv.find(p) != std::string::npos) return false;
        priv += p;
        if (shapes[j].size() != 3 || shapes[j][0] != shapes[0][0] || shapes[j][1] != shapes[0][1]) return false;
    }
    sh.k = static_cast<int>(in.size()); sh.S = ext(shapes[0][0]); sh.B = ext(shapes[0][1]);
    for (std::size_t j = 0; j < in.size(); ++j) sh.n[j] = ext(shapes[j][2]);
    return true;
}
bool parse_chain3(const std::string& eq, const std::vector<std::vector<std::int64_t>>& shapes, ChainShape& sh) {
    std::vector<std::string> in; std::string out;
    if (!split_eq(eq, in, out) || in.size() != 3 || shapes.size() != 3 || out.size() != 2) return false;
    for (const auto& l : in) if (l.size() != 2) return false;
    const char a = in[0][0], b = in[0][1], c = in[1][1], d = in[2][1];
    if (in[1][0] != b || in[2][0] != c || out[0] != a || out[1] != d) return false;
    const char L[4] = {a, b, c, d};
    for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) if (L[i] == L[j]) return false;
    for (const auto& s : shapes) if (s.size() != 2) return false;
    if (shapes[0][1] != shapes[1][0] || shapes[1][1] != shapes[2][0]) return false;
    sh.A = ext(shapes[0][0]); sh.B = ext(shapes[0][1]); sh.C = ext(shapes[1][1]); sh.D = ext(shapes[2][1]);
    return true;
}

bool parse_star_bwd(const std::string& eq, const std::vector<std::vector<std::int64_t>>& shapes, StarBwdShape& sh) {
    std::vector<std::string> in; std::string out;
    if (!split_eq(eq, in, out) || in.size() < 3 || in.size() > 5 || shapes.size() != in.size() || out.size() != 3) return false;
    const char s = out[0], b = out[1], y = out[2];
    if (in[0].size() != 1 || in[0][0] != s || in.back().size() != 1 || in.back()[0] != y || s == b || s == y || b == y) return false;
    const int m = static_cast<int>(in.size()) - 2;
    std::string priv;
    for (int j = 0; j < m; ++j) {
        const std::string& l = in[static_cast<std::size_t>(j) + 1]; const auto& d = shapes[static_cast<std::size_t>(j) + 1];
        if (l.size() != 3 || l[0] != s || l[1] != b || l[2] == s || l[2] == b || l[2] == y || priv.find(l[2]) != std::string::npos || d.size() != 3 || d[0] != shapes[0][0] || d[1] != shapes[1][1]) return false;
        priv += l[2];
    }
    if (shapes[0].size() != 1 || shapes.back().size() != 1) return false;
    sh.m = m; sh.S = ext(shapes[0][0]); sh.B = ext(shapes[1][1]); sh.ny = ext(shapes.back()[0]);
    for (int j = 0; j < m; ++j) sh.n[j] = ext(shapes[static_cast<std::size_t>(j) + 1][2]);
    return true;
}
void star_bwd(const StarBwdShape& sh, const float* g, const float* const* op, const float* v, float* out) {
    if (sh.S == 0 || sh.B == 0 || sh.ny == 0) return;
    thread_local AlignedVec<float> work;
    const std::size_t need = static_cast<std::size_t>(sh.m) * sh.S * sh.B;
    if (work.size() < need) work.resize(need);
    simd::star_bwd(sh.m, sh.S, sh.B, sh.ny, sh.n, op, g, v, out, work.data());
}
void row_sums(const float* v, std::size_t rows, std::size_t n, float* r) { simd::row_sums(v, rows, n, r); }
void star_from_rowsums(const StarShape& sh, const float* const* rs, float* out) { if (sh.S) simd::dot_rows(sh.k, sh.S, sh.B, rs, out); }
void star_bwd_from_rowsums(const StarBwdShape& sh, const float* g, const float* const* rs, const float* v, float* out) { if (sh.S && sh.B && sh.ny) simd::star_bwd_rs(sh.m, sh.S, sh.B, sh.ny, rs, g, v, out); }
void star_fused(const StarShape& sh, const float* const* op, float* out) { simd::star_fused(sh.k, sh.S, sh.B, sh.n, op, out); }
void star_presum(const StarShape& sh, const float* const* op, float* out) {
    thread_local AlignedVec<float> work;
    const std::size_t need = static_cast<std::size_t>(sh.k) * sh.S * sh.B;
    if (work.size() < need) work.resize(need);
    simd::star_presum(sh.k, sh.S, sh.B, sh.n, op, out, work.data());
}

void chain3_rowblock(const ChainShape& sh, const float* X, const float* W1, const float* W2, float* Y) {
    if (sh.A == 0 || sh.D == 0) return;
    if (sh.B == 0 || sh.C == 0) { std::fill(Y, Y + sh.A * sh.D, 0.f); return; }
    // rows per block: the T block (R x C floats) plus the Y block stay in L1/L2
    const std::size_t R = std::clamp<std::size_t>(24576 / (sh.C * sizeof(float)), 8, 256);
    thread_local AlignedVec<float> T;
    if (T.size() < R * sh.C) T.resize(R * sh.C);
    for (std::size_t a = 0; a < sh.A; a += R) {
        const std::size_t r = std::min(R, sh.A - a);
        kernels::sgemm(false, false, r, sh.C, sh.B, X + a * sh.B, W1, T.data(), 0.f);
        kernels::sgemm(false, false, r, sh.D, sh.C, T.data(), W2, Y + a * sh.D, 0.f);
    }
}
void chain3_assoc(const ChainShape& sh, const float* X, const float* W1, const float* W2, float* Y) {
    if (sh.A == 0 || sh.D == 0) return;
    if (sh.B == 0 || sh.C == 0) { std::fill(Y, Y + sh.A * sh.D, 0.f); return; }
    thread_local AlignedVec<float> W12;
    if (W12.size() < sh.B * sh.D) W12.resize(sh.B * sh.D);
    kernels::sgemm(false, false, sh.B, sh.D, sh.C, W1, W2, W12.data(), 0.f);
    kernels::sgemm(false, false, sh.A, sh.D, sh.B, X, W12.data(), Y, 0.f);
}
void chain3_tile(const ChainShape& sh, const float* X, const float* W1, const float* W2, float* Y) {
    if (sh.A == 0 || sh.D == 0) return;
    if (sh.B == 0 || sh.C == 0) { std::fill(Y, Y + sh.A * sh.D, 0.f); return; }
    simd::chain_tile(sh.A, sh.B, sh.C, sh.D, X, W1, W2, Y);
}

const char* kernel_name(Kernel k) {
    switch (k) { case Kernel::StarFused: return "dense.star.fused"; case Kernel::StarPresum: return "dense.star.presum"; case Kernel::StarBwd: return "dense.star.bwd"; case Kernel::ChainRowblock: return "dense.chain3.rowblock";
                 case Kernel::ChainAssoc: return "dense.chain3.assoc"; case Kernel::ChainTile: return "dense.chain3.tile"; default: return "none"; }
}

double predict_star(Kernel k, const StarShape& sh) {
    const Constants& c = constants(); double elems = 0; for (int j = 0; j < sh.k; ++j) elems += static_cast<double>(sh.S) * static_cast<double>(sh.B) * static_cast<double>(sh.n[j]);
    if (k == Kernel::StarFused) return (c.call_ns + elems * c.star_fused_ns_per_elem) * 1e-6;
    if (k == Kernel::StarPresum) return (c.call_ns + elems * c.star_presum_ns_per_elem) * 1e-6;
    return 0;
}
double predict_chain(Kernel k, const ChainShape& sh) {
    const Constants& c = constants(); const double A = static_cast<double>(sh.A), B = static_cast<double>(sh.B), C = static_cast<double>(sh.C), D = static_cast<double>(sh.D);
    const double left = 2 * A * B * C + 2 * A * C * D, right = 2 * B * C * D + 2 * A * B * D;
    switch (k) {
        case Kernel::ChainRowblock: return (c.call_ns + left * c.gemm_ns_per_flop + std::ceil(A / 64.0) * c.call_ns * 0.5) * 1e-6;
        case Kernel::ChainAssoc: return (c.call_ns + right * c.gemm_ns_per_flop) * 1e-6;
        case Kernel::ChainTile: return (c.call_ns + left * c.tile_ns_per_flop) * 1e-6;
        default: return 0;
    }
}
// measured (bench_dense_fused, taskset core 0): the row-sum arrays of star_presum (k*S*B floats) are cheap while they stay in L2 (presum 1.1-1.5x faster up to ~50 KB, a tie around 400 KB) and a loss
// beyond it (S=16384: 4.4 vs 3.7 ms), so the choice is a threshold on that working set, not on the element count.
Kernel choose_star(const StarShape& sh) { return static_cast<double>(sh.k) * static_cast<double>(sh.S) * static_cast<double>(sh.B) * 4.0 <= constants().presum_max_bytes ? Kernel::StarPresum : Kernel::StarFused; }
// Measured against the library path (NdVec::einsum, which already associates (W1 W2) first and calls one big GEMM per product): rowblock is 1.3-2.3x SLOWER (small GEMMs run at a lower rate than one
// large one), tile 4-5x slower even with 99% zeros, assoc equals the library (same plan, same bits). So no chain3 kernel is selected by default; they stay registered/forceable for the tuner.
Kernel choose_chain(const ChainShape& sh) {
    if (!constants().chain_enabled) return Kernel::None;
    Kernel best = Kernel::ChainRowblock; double bm = predict_chain(best, sh);
    for (Kernel k : {Kernel::ChainAssoc, Kernel::ChainTile}) { const double m = predict_chain(k, sh); if (m < bm) { bm = m; best = k; } }
    return best;
}

bool run_kernel(Kernel k, const std::string& eq, const std::vector<std::vector<std::int64_t>>& shapes, const float* const* op, std::vector<float>& out, std::vector<std::int64_t>& out_shape) {
    StarShape ss; ChainShape cs;
    if (k == Kernel::StarFused || k == Kernel::StarPresum) {
        if (!parse_star(eq, shapes, ss)) return false;
        out.assign(ss.S, 0.f); out_shape = {static_cast<std::int64_t>(ss.S)};
        if (ss.S == 0) return true;
        (k == Kernel::StarFused ? star_fused : star_presum)(ss, op, out.data()); return true;
    }
    if (k == Kernel::ChainRowblock || k == Kernel::ChainAssoc || k == Kernel::ChainTile) {
        if (!parse_chain3(eq, shapes, cs)) return false;
        out.assign(cs.A * cs.D, 0.f); out_shape = {static_cast<std::int64_t>(cs.A), static_cast<std::int64_t>(cs.D)};
        (k == Kernel::ChainRowblock ? chain3_rowblock : k == Kernel::ChainAssoc ? chain3_assoc : chain3_tile)(cs, op[0], op[1], op[2], out.data()); return true;
    }
    return false;
}
bool plan(const std::string& eq, const std::vector<std::vector<std::int64_t>>& shapes, Kernel& k, std::vector<std::int64_t>& out_shape) {
    StarShape ss; ChainShape cs;
    if (parse_star(eq, shapes, ss)) { k = choose_star(ss); out_shape = {static_cast<std::int64_t>(ss.S)}; return true; }
    StarBwdShape bs;
    if (parse_star_bwd(eq, shapes, bs)) { k = Kernel::StarBwd; out_shape = {static_cast<std::int64_t>(bs.S), static_cast<std::int64_t>(bs.B), static_cast<std::int64_t>(bs.ny)}; return true; }
    if (parse_chain3(eq, shapes, cs)) { k = choose_chain(cs); out_shape = {static_cast<std::int64_t>(cs.A), static_cast<std::int64_t>(cs.D)}; return true; }
    return false;
}
void run_into(Kernel k, const std::string& eq, const std::vector<std::vector<std::int64_t>>& shapes, const float* const* op, float* out) {
    StarShape ss; ChainShape cs; StarBwdShape bs;
    if (k == Kernel::StarBwd) { if (parse_star_bwd(eq, shapes, bs)) star_bwd(bs, op[0], op + 1, op[bs.m + 1], out); return; }
    if (k == Kernel::StarFused || k == Kernel::StarPresum) { if (parse_star(eq, shapes, ss) && ss.S) (k == Kernel::StarFused ? star_fused : star_presum)(ss, op, out); return; }
    if (parse_chain3(eq, shapes, cs)) (k == Kernel::ChainRowblock ? chain3_rowblock : k == Kernel::ChainAssoc ? chain3_assoc : chain3_tile)(cs, op[0], op[1], op[2], out);
}
bool try_run(const std::string& eq, const std::vector<std::vector<std::int64_t>>& shapes, const float* const* op, std::vector<float>& out, std::vector<std::int64_t>& out_shape, Kernel* used) {
    StarShape ss; ChainShape cs; Kernel k = Kernel::None;
    if (parse_star(eq, shapes, ss)) k = choose_star(ss); else if (parse_chain3(eq, shapes, cs)) k = choose_chain(cs); else return false;
    if (used) *used = k;
    if (k == Kernel::None) return false;   // the library path runs
    return run_kernel(k, eq, shapes, op, out, out_shape);
}

}  // namespace logds::AGREE::dense_fused
