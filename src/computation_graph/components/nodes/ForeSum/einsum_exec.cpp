// einsum_exec.cpp - optimised einsum for the std / NumCpp backends.
//
//   dense   : the operands are contracted pairwise in the order of the join planner (jit/einsum_path.hpp); every pair is a (batched) GEMM
//             after a transposition to [batch, M, K] x [batch, K, N] (labels in both operands and the output = batch, in both and summed =
//             K, in one operand only = M / N).
//   sparse  : Compressed Sparse Fibers + sort-merge multiway join (csf.hpp). Chosen when the density MEASURED on the candidate operands and
//             the cost model say that it is cheaper. Operands that do not share a label form independent components: each is joined on its
//             own, and the (small) component results are combined by a Cartesian product, smallest first.
//   reference: NdVec::einsum_reference, one loop nest over every label (also the fallback for diagonals / malformed equations, which throw there).
//
// Decision inputs: the equation, the label sizes, the number of non-zeros of every candidate operand (one pass) and a finite-ness check
// (the sparse path skips the terms with a zero factor, which equals the dense result only if no factor is Inf / NaN).
// Environment: LOGDS_EINSUM = auto (default) | dense | sparse | reference; LOGDS_EINSUM_COST = "mac,copy,scan,node_sparse,node_dense" (ns).
#include "logds/AGREE/sync.hpp"
#include <unordered_map>
#include <memory>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <string>

#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"

namespace logds::AGREE {
namespace {

thread_local NdVec::EinsumReport g_report;
std::atomic<bool> g_dense_program{true};   // compiled-program fast path (switch for A/B timing)

bool no_occupancy_env() {  // LOGDS_EINSUM_NO_OCC=1: uniform-random model only (ablation)
    static const bool v = std::getenv("LOGDS_EINSUM_NO_OCC") != nullptr;
    return v;
}

struct CostModel {
    double mac = 0.02;          // ns per multiply-add inside a GEMM
    double copy = 0.1;          // ns per element moved (transposition, allocation) around a pairwise contraction
    double scan = 1.5;          // ns per element of an operand that is converted to CSF (count + build)
    double node_sparse = 6.0;   // ns per join node of a level that intersects / iterates a sparse fibre
    double node_dense = 1.5;    // ns per join node of a level looped over densely
    double inner = 0.4;         // ns per element of an inner dense multiply-accumulate loop (output row = x * dense row)
    double seek = 2.5;          // ns per fibre element walked by a multiway intersection (galloping seeks into the other operands)
    double term = 1.0;          // ns per multiplied operand at a leaf of the join
    double row = 10.0;          // ns fixed cost of starting one inner row (loop setup, the dense rows' addresses, the output row) -- the row-axpy model: rows*(row + inner*len*streams)
    double max_density = 0.5;   // an operand denser than this is never converted
};
CostModel& cost_model() {
    static CostModel c = [] {
        CostModel m;
        if (const char* s = std::getenv("LOGDS_EINSUM_COST")) {
            std::stringstream ss(s);
            double* f[] = {&m.mac, &m.copy, &m.scan, &m.node_sparse, &m.node_dense};
            std::string tok;
            for (double* p : f)
                if (std::getline(ss, tok, ',') && !tok.empty()) *p = std::atof(tok.c_str());
        }
        return m;
    }();
    return c;
}

// Constants of the COO dispatcher, FITTED to measurements of the tuned CSF join (python/logds/AGREE/train_models/cost_model/fit_cost.py on bench_coo + cost_probe, AVX2-capped; leave-one-workload-out
// validated). Kept apart from the legacy model above, which prices the older dense-input path. Order: mac, copy, scan, node_sparse, node_dense, inner, seek, term.
CostModel& coo_model() {
    static CostModel m = [] {
        CostModel c;
        c.mac = 0.003847; c.copy = 0.544; c.scan = 20.95; c.node_sparse = 0.0; c.node_dense = 18.24; c.inner = 0.0; c.seek = 0.5718; c.term = 2.107; c.row = 0.0;   // refit on cold-start stage timings (python/logds/AGREE/train_models/cost_model/fit_cost.py)
        return c;
    }();
    return m;
}
logds::sync::Mutex& cost_mutex() { static logds::sync::Mutex m; return m; }

enum class Mode { Auto, Dense, Sparse, Reference };
Mode parse_mode(const char* s) {
    if (!s) return Mode::Auto;
    const std::string v = s;
    if (v == "dense") return Mode::Dense;
    if (v == "sparse") return Mode::Sparse;
    if (v == "reference") return Mode::Reference;
    return Mode::Auto;
}
Mode& mode_ref() {
    static Mode m = parse_mode(std::getenv("LOGDS_EINSUM"));
    return m;
}
Mode mode() { return mode_ref(); }

struct Parsed {
    std::vector<std::string> in;
    std::string out;
    std::map<char, std::int64_t> size;
    bool ok = false;
};

Parsed parse(std::string_view equation, const std::vector<NdVec>& ops) {
    Parsed P;
    std::string eq;
    for (char c : equation)
        if (c != ' ') eq += c;
    const auto arrow = eq.find("->");
    const std::string lhs = eq.substr(0, arrow);
    for (std::size_t p = 0;;) {
        const auto q = lhs.find(',', p);
        P.in.push_back(lhs.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    if (P.in.size() != ops.size()) return P;
    std::map<char, int> count;
    for (std::size_t o = 0; o < ops.size(); ++o) {
        if (P.in[o].size() != ops[o].rank()) return P;
        for (std::size_t k = 0; k < P.in[o].size(); ++k) {
            const char l = P.in[o][k];
            if (!std::isalpha(static_cast<unsigned char>(l)) || P.in[o].find(l, k + 1) != std::string::npos) return P;  // diagonals -> reference
            auto [it, fresh] = P.size.emplace(l, ops[o].shape()[k]);
            if (!fresh && it->second != ops[o].shape()[k]) return P;
            ++count[l];
        }
    }
    if (arrow == std::string::npos) {
        for (auto& [l, c] : count)
            if (c == 1) P.out += l;
    } else P.out = eq.substr(arrow + 2);
    for (std::size_t k = 0; k < P.out.size(); ++k)
        if (!P.size.contains(P.out[k]) || P.out.find(P.out[k], k + 1) != std::string::npos) return P;
    P.ok = true;
    return P;
}

double numel(const NdVec& x) { return static_cast<double>(x.size()); }

// ---- transposition into contiguous row-major order (axis i of the result = axis axes[i] of x) ----------------------------------
NdVec permute_fast(const NdVec& x, const std::vector<int>& axes) {
    const int r = static_cast<int>(axes.size());
    bool identity = true;
    for (int i = 0; i < r; ++i) identity = identity && axes[static_cast<std::size_t>(i)] == i;
    if (identity) return x;  // shares the buffer
    const auto& xs = x.shape();
    std::vector<std::int64_t> in_st(static_cast<std::size_t>(r), 1);
    for (int a = r - 2; a >= 0; --a) in_st[static_cast<std::size_t>(a)] = in_st[static_cast<std::size_t>(a) + 1] * xs[static_cast<std::size_t>(a) + 1];
    IntShape os(static_cast<std::size_t>(r));
    std::vector<std::int64_t> dims, str;  // result axes with the input stride of each, adjacent contiguous axes coalesced
    for (int i = 0; i < r; ++i) {
        const auto a = static_cast<std::size_t>(axes[static_cast<std::size_t>(i)]);
        os[static_cast<std::size_t>(i)] = xs[a];
        if (!dims.empty() && str.back() == in_st[a] * xs[a]) { dims.back() *= xs[a]; str.back() = in_st[a]; }
        else { dims.push_back(xs[a]); str.push_back(in_st[a]); }
    }
    NdVec o = NdVec::uninitialised(os);
    float* po = o.values().data_for_overwrite();
    const float* pv = x.values().data();
    const std::size_t nd = dims.size();
    const std::int64_t inner = dims.back(), istr = str.back();
    std::int64_t outer = 1;
    for (std::size_t k = 0; k + 1 < nd; ++k) outer *= dims[k];
#if defined(_OPENMP) && LOGDS_CONCURRENCY
#pragma omp parallel for schedule(static) if (outer * inner > (1 << 16))
#endif
    for (std::int64_t ro = 0; ro < outer; ++ro) {
        std::int64_t rem = ro, off = 0;
        for (std::size_t k = nd - 1; k-- > 0;) { off += (rem % dims[k]) * str[k]; rem /= dims[k]; }
        float* dst = po + ro * inner;
        const float* src = pv + off;
        if (istr == 1) std::copy(src, src + inner, dst);
        else for (std::int64_t j = 0; j < inner; ++j) dst[j] = src[j * istr];
    }
    return o;
}

// ---- unary einsum (sum out some labels, optionally transpose): contiguous reductions instead of the generic loop nest -----------------
// `target` lists the kept labels in the wanted order; every other label of `l` is summed.
NdVec unary_fast(const std::string& l, const NdVec& X, const std::string& target) {
    std::string summed;
    for (char c : l)
        if (target.find(c) == std::string::npos) summed += c;
    for (char c : target)
        if (l.find(c) == std::string::npos) return NdVec::einsum_reference(l + "->" + target, {X});
    std::vector<int> ax;
    for (char c : target) ax.push_back(static_cast<int>(l.find(c)));
    if (summed.empty()) return permute_fast(X, ax);
    // leading summed block with the kept labels after it in their original order: out += row (vectorises over the kept cells)
    const bool leading = l.compare(0, summed.size(), summed) == 0 && l.compare(summed.size(), std::string::npos, target) == 0;
    IntShape os;
    for (char c : target) os.push_back(X.shape()[l.find(c)]);
    NdVec out = NdVec::uninitialised(os);
    float* po = out.values().data_for_overwrite();
    const std::size_t on = out.size();
    std::int64_t red = 1;
    for (char c : summed) red *= X.shape()[l.find(c)];
    if (on == 0) return out;
    if (leading) {
        const float* px = X.values().data();
        std::fill(po, po + on, 0.f);
        for (std::int64_t r = 0; r < red; ++r) {
            const float* row = px + static_cast<std::size_t>(r) * on;
            for (std::size_t j = 0; j < on; ++j) po[j] += row[j];
        }
        return out;
    }
    std::vector<int> perm = ax;  // kept labels first, summed ones after (contiguous reduction axis)
    for (char c : summed) perm.push_back(static_cast<int>(l.find(c)));
    const NdVec Xp = permute_fast(X, perm);
    const float* px = Xp.values().data();
#if defined(_OPENMP) && LOGDS_CONCURRENCY
#pragma omp parallel for schedule(static) if (static_cast<std::int64_t>(on) * red > (1 << 18))
#endif
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(on); ++i) {
        const float* row = px + i * red;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        std::int64_t j = 0;
        for (; j + 4 <= red; j += 4) { a0 += row[j]; a1 += row[j + 1]; a2 += row[j + 2]; a3 += row[j + 3]; }
        for (; j < red; ++j) a0 += row[j];
        po[i] = (a0 + a1) + (a2 + a3);
    }
    return out;
}

std::int64_t prod_of(const std::string& labels, const std::map<char, std::int64_t>& size) {
    std::int64_t p = 1;
    for (char c : labels) p *= size.at(c);
    return p;
}

// ---- one pairwise contraction as a batched GEMM ---------------------------------------------------------------------------------
NdVec pair_dense(std::string la, NdVec A, std::string lb, NdVec B, const std::string& lo) {
    auto strip = [&](std::string& l, NdVec& X, const std::string& other) {  // labels private to one operand and not wanted: summed out first
        std::string keep;
        for (char c : l)
            if (lo.find(c) != std::string::npos || other.find(c) != std::string::npos) keep += c;
        if (keep != l) { X = unary_fast(l, X, keep); l = keep; }
    };
    strip(la, A, lb);
    strip(lb, B, la);
    std::map<char, std::int64_t> size;
    for (std::size_t k = 0; k < la.size(); ++k) size[la[k]] = A.shape()[k];
    for (std::size_t k = 0; k < lb.size(); ++k) size[lb[k]] = B.shape()[k];
    std::string batch, M, N, K;
    for (char c : la) {
        const bool inb = lb.find(c) != std::string::npos, ino = lo.find(c) != std::string::npos;
        if (inb && ino) batch += c; else if (inb) K += c; else M += c;
    }
    for (char c : lb)
        if (la.find(c) == std::string::npos) N += c;
    const std::int64_t nb = prod_of(batch, size), m = prod_of(M, size), n = prod_of(N, size), k = prod_of(K, size);
    // Fast path (no transposition): the two operands END in the same run of labels, all of them kept in the output (then the output ends in that run too: an element-wise multiply-add over
    // the contiguous run, vectorised) or all of them summed (a dot product over the run). The remaining labels are walked by an odometer with precomputed strides. A tiny batched
    // contraction (the batch axes last, as in ijcde,jkcde->ikcde) then costs one pass over the data instead of three permutations and a scalar loop.
    if (nb * m * n * k > 0 && !la.empty() && !lb.empty()) {
        std::size_t t = 0;
        while (t < la.size() && t < lb.size() && la[la.size() - 1 - t] == lb[lb.size() - 1 - t]) ++t;
        const bool kept = t > 0 && lo.find(la.back()) != std::string::npos;
        std::size_t u = 0;
        while (u < t && (lo.find(la[la.size() - 1 - u]) != std::string::npos) == kept) ++u;
        bool ok = u > 0 && lo.size() <= 15;
        if (ok && kept) { if (u > lo.size()) ok = false; else for (std::size_t i = 0; i < u; ++i) if (lo[lo.size() - 1 - i] != la[la.size() - 1 - i]) ok = false; }
        std::int64_t R = 1;
        if (ok) { for (std::size_t i = 0; i < u; ++i) R *= size.at(la[la.size() - 1 - i]); for (char c : lo) if (!size.count(c)) ok = false; }
        // A summed run with a real matrix structure (m, n > 1) is a GEMM: the per-cell dot product below is only for pure batched dots or tiny work (measured: 2x slower than the GEMM path at H >= 32).
        if (ok && R >= 16 && (kept || m * n == 1 || nb * m * n * k <= 4096)) {
            std::array<std::int64_t, 128> sa{}, sb{}, sc{};
            { std::int64_t s = 1; for (std::size_t i = la.size(); i-- > 0;) { sa[static_cast<unsigned char>(la[i])] = s; s *= A.shape()[i]; } }
            { std::int64_t s = 1; for (std::size_t i = lb.size(); i-- > 0;) { sb[static_cast<unsigned char>(lb[i])] = s; s *= B.shape()[i]; } }
            IntShape os; for (char c : lo) os.push_back(size.at(c));
            { std::int64_t s = 1; for (std::size_t i = lo.size(); i-- > 0;) { sc[static_cast<unsigned char>(lo[i])] = s; s *= os[i]; } }
            std::array<unsigned char, 32> ol{}; std::array<std::int64_t, 32> ext{}; int no = 0;
            auto add = [&](char c) { for (int i = 0; i < no; ++i) if (ol[static_cast<std::size_t>(i)] == static_cast<unsigned char>(c)) return; ol[static_cast<std::size_t>(no)] = static_cast<unsigned char>(c); ext[static_cast<std::size_t>(no++)] = size.at(c); };
            for (std::size_t i = 0; i + u < la.size(); ++i) add(la[i]);
            for (std::size_t i = 0; i + u < lb.size(); ++i) add(lb[i]);
            if (no <= 30) {
                NdVec C = NdVec::uninitialised(os);
                float* __restrict pc = C.values().data_for_overwrite();
                std::fill(pc, pc + C.size(), 0.f);
                const float* __restrict pa = A.values().data();
                const float* __restrict pb = B.values().data();
                std::array<std::int64_t, 32> idx{};
                std::int64_t oa = 0, ob = 0, oc = 0;
                for (;;) {
                    const float* a = pa + oa; const float* b = pb + ob;
                    if (kept) { float* c = pc + oc; for (std::int64_t r = 0; r < R; ++r) c[r] += a[r] * b[r]; }
                    else {
                        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; std::int64_t r = 0;
                        for (; r + 8 <= R; r += 8) for (int j = 0; j < 8; ++j) acc[j] += a[r + j] * b[r + j];
                        float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
                        for (; r < R; ++r) s += a[r] * b[r];
                        pc[oc] += s;
                    }
                    int d = no - 1;
                    for (; d >= 0; --d) {
                        const std::size_t dd = static_cast<std::size_t>(d); const unsigned char l = ol[dd];
                        ++idx[dd]; oa += sa[l]; ob += sb[l]; oc += sc[l];
                        if (idx[dd] < ext[dd]) break;
                        oa -= sa[l] * ext[dd]; ob -= sb[l] * ext[dd]; oc -= sc[l] * ext[dd]; idx[dd] = 0;
                    }
                    if (d < 0) break;
                }
                return C;
            }
        }
    }
    IntShape cs;
    const std::string lc = batch + M + N;
    for (char c : lc) cs.push_back(size.at(c));
    NdVec C = NdVec::uninitialised(cs);
    float* pc = C.values().data_for_overwrite();
    if (nb * m * n == 0) { std::fill(pc, pc + C.size(), 0.f); }
    else if (k == 0) { std::fill(pc, pc + C.size(), 0.f); }
    else {
        auto axes_of = [](const std::string& labels, const std::string& want) {
            std::vector<int> ax;
            for (char c : want) ax.push_back(static_cast<int>(labels.find(c)));
            return ax;
        };
        // an operand already laid out as [batch, K, M] (A) / [batch, N, K] (B) goes to the GEMM as its transpose: no physical permutation (a 2M-cell weight matrix cost ~10 ms per call to transpose)
        const bool tiny = nb > 1 && m * n * k <= 512;
        const bool ta = !tiny && la != batch + M + K && la == batch + K + M, tb = !tiny && lb != batch + K + N && lb == batch + N + K;
        const NdVec Ap = ta ? A : permute_fast(A, axes_of(la, batch + M + K));
        const NdVec Bp = tb ? B : permute_fast(B, axes_of(lb, batch + K + N));
        const float* pa = Ap.values().data();
        const float* pb = Bp.values().data();
        if (tiny) {  // many tiny problems (Hadamard products, small batched matmuls): a library call per batch would dominate
#if defined(_OPENMP) && LOGDS_CONCURRENCY
#pragma omp parallel for schedule(static) if (nb * m * n * k > (1 << 18))
#endif
            for (std::int64_t b = 0; b < nb; ++b) {
                const float *A_ = pa + b * m * k, *B_ = pb + b * k * n;
                float* C_ = pc + b * m * n;
                std::fill(C_, C_ + m * n, 0.f);
                for (std::int64_t i = 0; i < m; ++i)
                    for (std::int64_t kk = 0; kk < k; ++kk) {
                        const float a = A_[i * k + kk];
                        for (std::int64_t j = 0; j < n; ++j) C_[i * n + j] += a * B_[kk * n + j];
                    }
            }
        } else
            for (std::int64_t b = 0; b < nb; ++b)
                kernels::sgemm(ta, tb, static_cast<std::size_t>(m), static_cast<std::size_t>(n), static_cast<std::size_t>(k), pa + b * m * k, pb + b * k * n, pc + b * m * n, 0.f);
    }
    std::vector<int> ax;
    for (char c : lo) ax.push_back(static_cast<int>(lc.find(c)));
    return permute_fast(C, ax);
}

// ---- dense evaluation along the planner's tree --------------------------------------------------------------------------------
NdVec dense_eval(const std::vector<std::string>& in, const std::string& out, const std::vector<NdVec>& ops, const std::map<char, std::int64_t>& size, EinsumPlan* plan_out = nullptr) {
    if (ops.size() == 1) return unary_fast(in[0], ops[0], out);
    std::map<char, double> sz;
    for (auto& [c, s] : size) sz[c] = static_cast<double>(s);
    const EinsumPlan plan = EinsumPlanner::plan(in, out, sz);
    if (plan_out) *plan_out = plan;
    std::vector<NdVec> value(plan.nodes.size());
    // the label ORDER of an intermediate is free (only the root's is the equation's): lay it out as [labels private to it | labels shared with its sibling, in the sibling's order], so that the pair
    // that consumes it finds the shared labels as a common trailing run (pair_dense then needs no transposition)
    std::vector<std::string> labs(plan.nodes.size());
    for (std::size_t i = 0; i < plan.nodes.size(); ++i) labs[i] = plan.nodes[i].labels;
    for (std::size_t i = plan.nodes.size(); i-- > 0;) {
        const auto& nd = plan.nodes[i];
        if (nd.leaf >= 0 || nd.right < 0) continue;
        for (int side = 0; side < 2; ++side) {
            const std::size_t c = static_cast<std::size_t>(side ? nd.right : nd.left), o = static_cast<std::size_t>(side ? nd.left : nd.right);
            if (plan.nodes[c].leaf >= 0 || plan.nodes[c].right < 0) continue;   // leaves keep their layout; unary nodes are rare
            const std::string& other = plan.nodes[o].labels; std::string priv, shared;
            for (char ch : plan.nodes[c].labels) if (other.find(ch) == std::string::npos) priv += ch;
            for (char ch : other) if (plan.nodes[c].labels.find(ch) != std::string::npos) shared += ch;
            labs[c] = priv + shared;
        }
    }
    for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
        const auto& nd = plan.nodes[i];
        if (nd.leaf >= 0) { value[i] = ops[static_cast<std::size_t>(nd.leaf)]; continue; }
        if (nd.right < 0) {
            value[i] = unary_fast(labs[static_cast<std::size_t>(nd.left)], value[static_cast<std::size_t>(nd.left)], labs[i]);
            continue;
        }
        value[i] = pair_dense(labs[static_cast<std::size_t>(nd.left)], value[static_cast<std::size_t>(nd.left)], labs[static_cast<std::size_t>(nd.right)], value[static_cast<std::size_t>(nd.right)], labs[i]);
    }
    return value.back();
}

// ---- compiled dense program --------------------------------------------------------------------------------------------------
// Parsing the equation, planning the contraction tree and classifying every node into batch/M/N/K labels with its permutation axes depends only on (equation, shapes).
// It is done once and cached; a call then only runs the permutes and the sgemm calls (measured: parse + two plans + estimate cost 3-8 us per call, the whole
// call is 10-60 us for small tensors).
struct PairPlan {
    std::string la, lb;                 // labels after the private-label reductions
    std::string keepA, keepB;           // non-empty when operand A / B needs a reduction first (labels to keep)
    std::string origA, origB;           // labels before the reduction
    std::vector<int> axA, axB, axC;     // permutation axes (empty = identity)
    std::int64_t nb = 1, m = 1, n = 1, k = 1;
    IntShape cs;                        // shape of C in batch+M+N order
    bool naive = false;
    bool ta = false, tb = false;        // operand already [batch,K,M] / [batch,N,K]: handed to the GEMM transposed, no permutation
};
struct DenseProg {
    struct Node { int leaf = -1, left = -1, right = -1; std::string labels, left_labels; PairPlan pp; };
    std::vector<Node> nodes;
    std::vector<std::string> in;
    std::string out;
    std::map<char, std::int64_t> size;
    std::vector<double> numels;
    bool unary = false;
};

std::shared_ptr<const DenseProg> compile_dense(const Parsed& P, const std::vector<NdVec>& ops) {
    auto prog = std::make_shared<DenseProg>();
    prog->in = P.in; prog->out = P.out; prog->size = P.size;
    for (auto& x : ops) prog->numels.push_back(numel(x));
    if (ops.size() == 1) { prog->unary = true; return prog; }
    std::map<char, double> sz;
    for (auto& [c, v] : P.size) sz[c] = static_cast<double>(v);
    const EinsumPlan plan = EinsumPlanner::plan(P.in, P.out, sz);
    auto prod = [&](const std::string& l, const std::map<char, std::int64_t>& S) { std::int64_t q = 1; for (char c : l) q *= S.at(c); return q; };
    for (const auto& nd : plan.nodes) {
        DenseProg::Node N;
        N.leaf = nd.leaf; N.left = nd.left; N.right = nd.right; N.labels = nd.labels;
        if (nd.leaf < 0 && nd.right < 0) N.left_labels = plan.nodes[static_cast<std::size_t>(nd.left)].labels;
        if (nd.leaf < 0 && nd.right >= 0) {
            PairPlan& q = N.pp;
            q.origA = plan.nodes[static_cast<std::size_t>(nd.left)].labels; q.origB = plan.nodes[static_cast<std::size_t>(nd.right)].labels;
            const std::string& lo = nd.labels;
            q.la = q.origA; q.lb = q.origB;
            auto strip = [&](std::string& l, std::string& keep_out, const std::string& other) {
                std::string keep;
                for (char c : l) if (lo.find(c) != std::string::npos || other.find(c) != std::string::npos) keep += c;
                if (keep != l) { keep_out = keep; l = keep; }
            };
            strip(q.la, q.keepA, q.lb);
            strip(q.lb, q.keepB, q.la);
            std::map<char, std::int64_t> S;
            for (char c : q.la) S[c] = P.size.at(c);
            for (char c : q.lb) S[c] = P.size.at(c);
            std::string batch, M, Nn, K;
            for (char c : q.la) {
                const bool inb = q.lb.find(c) != std::string::npos, ino = lo.find(c) != std::string::npos;
                if (inb && ino) batch += c; else if (inb) K += c; else M += c;
            }
            for (char c : q.lb) if (q.la.find(c) == std::string::npos) Nn += c;
            q.nb = prod(batch, S); q.m = prod(M, S); q.n = prod(Nn, S); q.k = prod(K, S);
            const std::string lc = batch + M + Nn;
            for (char c : lc) q.cs.push_back(S.at(c));
            auto axes_of = [](const std::string& labels, const std::string& want) {
                std::vector<int> ax; bool id = true;
                for (std::size_t i = 0; i < want.size(); ++i) { ax.push_back(static_cast<int>(labels.find(want[i]))); id = id && ax.back() == static_cast<int>(i); }
                return id ? std::vector<int>{} : ax;
            };
            q.axA = axes_of(q.la, batch + M + K); q.axB = axes_of(q.lb, batch + K + Nn); q.axC = axes_of(lc, lo);
            q.naive = q.nb > 1 && q.m * q.n * q.k <= 512;
            if (!q.naive) {
                if (!q.axA.empty() && q.la == batch + K + M) { q.ta = true; q.axA.clear(); }
                if (!q.axB.empty() && q.lb == batch + Nn + K) { q.tb = true; q.axB.clear(); }
            }
        }
        prog->nodes.push_back(std::move(N));
    }
    return prog;
}

NdVec exec_pair(const PairPlan& q, NdVec A, NdVec B) {
    if (!q.keepA.empty()) A = unary_fast(q.origA, A, q.keepA);
    if (!q.keepB.empty()) B = unary_fast(q.origB, B, q.keepB);
    NdVec C = NdVec::uninitialised(q.cs);
    float* pc = C.values().data_for_overwrite();
    if (q.nb * q.m * q.n == 0 || q.k == 0) std::fill(pc, pc + C.size(), 0.f);
    else {
        const NdVec Ap = q.axA.empty() ? A : permute_fast(A, q.axA);
        const NdVec Bp = q.axB.empty() ? B : permute_fast(B, q.axB);
        const float* pa = Ap.values().data();
        const float* pb = Bp.values().data();
        const std::int64_t nb = q.nb, m = q.m, n = q.n, k = q.k;
        if (q.naive) {
#if defined(_OPENMP) && LOGDS_CONCURRENCY
#pragma omp parallel for schedule(static) if (nb * m * n * k > (1 << 18))
#endif
            for (std::int64_t b = 0; b < nb; ++b) {
                const float *A_ = pa + b * m * k, *B_ = pb + b * k * n;
                float* C_ = pc + b * m * n;
                std::fill(C_, C_ + m * n, 0.f);
                for (std::int64_t i = 0; i < m; ++i)
                    for (std::int64_t kk = 0; kk < k; ++kk) {
                        const float a = A_[i * k + kk];
                        for (std::int64_t j = 0; j < n; ++j) C_[i * n + j] += a * B_[kk * n + j];
                    }
            }
        } else
            for (std::int64_t b = 0; b < nb; ++b)
                kernels::sgemm(q.ta, q.tb, static_cast<std::size_t>(m), static_cast<std::size_t>(n), static_cast<std::size_t>(k), pa + b * m * k, pb + b * k * n, pc + b * m * n, 0.f);
    }
    return q.axC.empty() ? C : permute_fast(C, q.axC);
}

NdVec exec_dense(const DenseProg& prog, const std::vector<NdVec>& ops) {
    if (prog.unary) return unary_fast(prog.in[0], ops[0], prog.out);
    std::vector<NdVec> value(prog.nodes.size());
    for (std::size_t i = 0; i < prog.nodes.size(); ++i) {
        const auto& nd = prog.nodes[i];
        if (nd.leaf >= 0) { value[i] = ops[static_cast<std::size_t>(nd.leaf)]; continue; }
        if (nd.right < 0) { value[i] = unary_fast(nd.left_labels, value[static_cast<std::size_t>(nd.left)], nd.labels); continue; }
        value[i] = exec_pair(nd.pp, value[static_cast<std::size_t>(nd.left)], value[static_cast<std::size_t>(nd.right)]);
    }
    return value.back();
}

// cache keyed by (equation, shapes); bounded, thread-safe
std::shared_ptr<const DenseProg> dense_prog(std::string_view equation, const std::vector<NdVec>& ops, const Parsed* known = nullptr) {
    static logds::sync::Mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<const DenseProg>> cache;
    std::string key(equation);
    for (const auto& x : ops) { key += '|'; for (auto d : x.shape()) { key += std::to_string(d); key += ','; } }
    {
        logds::sync::Guard<logds::sync::Mutex> g(mu);
        const auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    Parsed local;
    if (!known) { local = parse(equation, ops); known = &local; }
    if (!known->ok) return nullptr;
    auto prog = compile_dense(*known, ops);
    logds::sync::Guard<logds::sync::Mutex> g(mu);
    if (cache.size() > 1024) cache.clear();
    cache.emplace(std::move(key), prog);
    return prog;
}

// The dense route prices every pairwise node with the SAME formula the standalone GEMM route uses (it calls the same kernels::sgemm):
//   per batch   call + mac * m * k * max(n, ridge) + kn * k * n + mn * m * n          (Goto/packing model: compute, pack B, write back C; one call overhead)
//   tiny batch  naive * m * n * k  when nb > 1 and m*n*k <= 512 (pair_dense takes the scalar loop instead of a library call per batch)
// plus perm * elements for every operand/result permutation that is not the identity and for every private-label reduction. The constants are DispatchConstants
// (gemm_call_ns, gemm_mac_ns, gemm_kn_ns, gemm_mn_ns, gemm_ridge_n, gemm_naive_ns, dense_perm_ns), pushed here by the dispatcher through set_dense_gemm_model().
struct DenseGemmModel { std::atomic<double> call{74.0}, mac{0.0146}, kn{0.0}, mn{0.0}, ridge{1.0}, naive{0.25}, perm{0.5}, alloc{0.0}, alloc_far{0.0}, llc{8e6}, node_model{1.0}; };
DenseGemmModel& dense_gemm_model() { static DenseGemmModel m; return m; }

// Work counters of the dense plan (what the formula above multiplies by the constants); exposed for the calibration probe.
struct DenseWork { double calls = 0, mac = 0, kn = 0, mn = 0, naive = 0, perm = 0, alloc = 0, alloc_far = 0; };
DenseWork dense_work(const std::vector<std::string>& in, const std::string& out, const std::vector<double>& op_numel, const std::map<char, std::int64_t>& size) {
    const DenseGemmModel& G = dense_gemm_model();
    const double ridge = G.ridge, llc = G.llc;
    DenseWork W;
    std::map<char, double> sz;
    for (auto& [c, s] : size) sz[c] = static_cast<double>(s);
    if (in.size() == 1) { W.perm = op_numel[0]; return W; }   // one pass: transposition / reduction
    const EinsumPlan plan = EinsumPlanner::plan(in, out, sz);
    auto prod = [&](const std::string& l) { double p = 1; for (char c : l) p *= sz.at(c); return p; };
    auto fresh = [&](double e) { W.alloc += e; W.alloc_far += std::max(0.0, e - llc); };   // a produced dense tensor: fresh pages
    for (const auto& nd : plan.nodes) {
        if (nd.leaf >= 0) continue;
        const auto& l = plan.nodes[static_cast<std::size_t>(nd.left)];
        if (nd.right < 0) { W.perm += prod(l.labels); fresh(prod(nd.labels)); continue; }
        const auto& r = plan.nodes[static_cast<std::size_t>(nd.right)];
        std::string la = l.labels, lb = r.labels;
        const std::string& lo = nd.labels;
        auto strip = [&](std::string& x, const std::string& other) {
            std::string keep;
            for (char c : x) if (lo.find(c) != std::string::npos || other.find(c) != std::string::npos) keep += c;
            if (keep != x) { W.perm += prod(x); fresh(prod(keep)); x = keep; }
        };
        strip(la, lb);
        strip(lb, la);
        std::string batch, M, N, K;
        for (char c : la) {
            const bool inb = lb.find(c) != std::string::npos, ino = lo.find(c) != std::string::npos;
            if (inb && ino) batch += c; else if (inb) K += c; else M += c;
        }
        for (char c : lb) if (la.find(c) == std::string::npos) N += c;
        const double nb = prod(batch), m = prod(M), n = prod(N), k = prod(K);
        if (nb * m * n == 0 || k == 0) continue;
        if (la != batch + M + K) { W.perm += nb * m * k; fresh(nb * m * k); }
        if (lb != batch + K + N) { W.perm += nb * k * n; fresh(nb * k * n); }
        fresh(nb * m * n);   // the product C (and its permuted copy below)
        if (batch + M + N != lo) { W.perm += nb * m * n; fresh(nb * m * n); }
        if (nb > 1 && m * n * k <= 512) W.naive += nb * m * n * k;
        else { W.calls += nb; W.mac += nb * m * k * std::max(n, ridge); W.kn += nb * k * n; W.mn += nb * m * n; }
    }
    return W;
}

double dense_cost_ns(const std::vector<std::string>& in, const std::string& out, const std::vector<double>& op_numel, const std::map<char, std::int64_t>& size) {
    const DenseGemmModel& G = dense_gemm_model();
    if (G.node_model < 0.5) {   // legacy: total multiply-adds * mac + total elements moved * copy (two constants, no fixed cost, no per-node structure)
        std::map<char, double> sz;
        for (auto& [c, s] : size) sz[c] = static_cast<double>(s);
        const EinsumPlan plan = in.size() == 1 ? EinsumPlan{} : EinsumPlanner::plan(in, out, sz);
        double moved = 0;
        for (double n : op_numel) moved += n;
        for (auto& nd : plan.nodes) { double e = 1; for (char c : nd.labels) e *= sz.at(c); moved += e; }
        double flops = in.size() == 1 ? [&] { double f = 1; for (auto& [c, s] : sz) f *= s; return f; }() : plan.flops;
        return flops * cost_model().mac + moved * cost_model().copy;
    }
    const DenseWork W = dense_work(in, out, op_numel, size);
    return G.call * W.calls + G.mac * W.mac + G.kn * W.kn + G.mn * W.mn + G.naive * W.naive + G.perm * W.perm + G.alloc * W.alloc + G.alloc_far * W.alloc_far;
}

// ---- sparse evaluation -------------------------------------------------------------------------------------------------------
struct CompLayout {
    std::string order;                    // labels by depth: OUTER output labels, contracted ones (alphabetically), INNER output labels
    int n_outer = 0;                      // output labels owned by a sparse operand come first (in output order)
    std::vector<std::int64_t> out_stride; // per depth, 0 for contracted labels
};

// `occ[m]` (optional, nullptr = uniform) holds the measured marginal occupancy of operand m: for every axis, the fraction of non-empty slices
// (a one-axis histogram / sketch of the non-zero pattern). The expected join size then follows an Erdos-Renyi model INSIDE the support box
// (product of the occupied slices): P[a tuple of the bound labels has a non-zero below it] = prod(occ of the bound labels) * (1 - exp(-cells_below * rho_box)).
// With occ = 1 everywhere this is the uniform-random model.
using OccVec = std::vector<const std::vector<double>*>;
double sparse_cost_ns(const Parsed& P, const std::vector<int>& members, const std::string& comp_out, const std::vector<double>& rho, const std::vector<bool>& sp,
                      const std::vector<double>& op_numel, CompLayout& lay, const OccVec* occ = nullptr, double* out_cells = nullptr) {
    const auto& M = cost_model();
    std::set<char> rest;
    for (int m : members)
        for (char c : P.in[static_cast<std::size_t>(m)])
            if (comp_out.find(c) == std::string::npos) rest.insert(c);
    auto owned_by_sparse = [&](char c) {
        for (int m : members)
            if (sp[static_cast<std::size_t>(m)] && P.in[static_cast<std::size_t>(m)].find(c) != std::string::npos) return true;
        return false;
    };
    // output labels owned by a sparse operand are looped first; the others become INNER dense multiply-accumulate loops after the contraction
    std::string outer, inner_lbl;
    for (char c : comp_out) (owned_by_sparse(c) ? outer : inner_lbl) += c;
    lay.order = outer + std::string(rest.begin(), rest.end()) + inner_lbl;
    lay.n_outer = static_cast<int>(outer.size());
    {
        std::vector<std::int64_t> ostr(comp_out.size(), 1);
        for (std::size_t k = comp_out.size(); k-- > 1;) ostr[k - 1] = ostr[k] * P.size.at(comp_out[k]);
        lay.out_stride.assign(lay.order.size(), 0);
        for (std::size_t k = 0; k < comp_out.size(); ++k) lay.out_stride[lay.order.find(comp_out[k])] = ostr[k];
    }
    const int inner_begin = static_cast<int>(outer.size() + rest.size());
    const int D = static_cast<int>(lay.order.size());
    double total = 0, prefix = 1, e = 1, prev_e = 1, e_outer = 1, e_rows = 1;
    for (int m : members)
        if (sp[static_cast<std::size_t>(m)]) total += op_numel[static_cast<std::size_t>(m)] * M.scan;
    for (int d = 0; d < D; ++d) {
        prefix *= static_cast<double>(P.size.at(lay.order[static_cast<std::size_t>(d)]));
        e = prefix;
        bool owned = false;
        int owners = 0;
        double minlen = 1e300;
        for (int m : members) {
            if (!sp[static_cast<std::size_t>(m)]) continue;
            const std::string& l = P.in[static_cast<std::size_t>(m)];
            const std::vector<double>* ov = occ && static_cast<std::size_t>(m) < occ->size() ? (*occ)[static_cast<std::size_t>(m)] : nullptr;
            double R = 1, occ_bound = 1, occ_all = 1, occ_d = 1;  // R: cells of the support box below this prefix; occ_bound: occupancy of the bound labels
            bool has = false;
            for (std::size_t q = 0; q < l.size(); ++q) {
                const char c = l[q];
                const double oc = ov ? std::clamp((*ov)[q], 1e-9, 1.0) : 1.0;
                occ_all *= oc;
                const auto dc = lay.order.find(c);
                if (static_cast<int>(dc) > d) R *= static_cast<double>(P.size.at(c)) * oc;
                else occ_bound *= oc;
                if (static_cast<int>(dc) == d) { has = true; owned = true; occ_d = oc; }
            }
            const double rho_box = std::min(1.0, rho[static_cast<std::size_t>(m)] / occ_all);
            const double below = -std::expm1(-R * rho_box);
            const double pm = occ_bound * below;  // probability that a tuple of the bound labels has a non-zero below it
            if (has) { ++owners; minlen = std::min(minlen, static_cast<double>(P.size.at(lay.order[static_cast<std::size_t>(d)])) * occ_d * below); }
            e *= pm;
        }
        if (owners >= 2) total += prev_e * minlen * M.seek;  // the driver walks its whole fibre and gallops in the others, matched or not
        prev_e = e;
        if (d == lay.n_outer - 1) e_outer = e;  // outer output tuples whose join is (expected) non-empty
        if (d == inner_begin - 1) e_rows = e;
        if (d < inner_begin) total += e * (owned ? M.node_sparse : M.node_dense);
    }
    if (inner_begin < D) {  // row-axpy model of the inner dense block: one setup per row, then len elements over `streams` memory streams (output row + each dense operand row)
        double len = 1;
        for (int d = inner_begin; d < D; ++d) len *= static_cast<double>(P.size.at(lay.order[static_cast<std::size_t>(d)]));
        int streams = 1;
        for (int m : members) {
            if (sp[static_cast<std::size_t>(m)]) continue;
            for (int d = inner_begin; d < D; ++d) if (P.in[static_cast<std::size_t>(m)].find(lay.order[static_cast<std::size_t>(d)]) != std::string::npos) { ++streams; break; }
        }
        total += e_rows * (M.row + M.inner * len * streams);
    }
    if (out_cells) {  // output cells the sparse path writes: non-empty outer tuples x the dense block of the inner output labels
        double blk = 1;
        for (int d = inner_begin; d < D; ++d) blk *= static_cast<double>(P.size.at(lay.order[static_cast<std::size_t>(d)]));
        // cells with at least one term: a cell has  lambda = prod(extents of the contracted labels) * prod(densities of the sparse operands)  terms in expectation
        // (independent positions), so it is non-empty with probability 1 - exp(-lambda). The per-prefix occupancy product above treats the operands' contracted
        // coordinates as unrelated and overestimates sparse x sparse joins by orders of magnitude (rank-6 x rank-3: 34x); the smaller bound is taken.
        double outer_elems = 1, lambda = 1;
        for (int d = 0; d < lay.n_outer; ++d) outer_elems *= static_cast<double>(P.size.at(lay.order[static_cast<std::size_t>(d)]));
        for (char c : rest) lambda *= static_cast<double>(P.size.at(c));
        for (int m : members) if (sp[static_cast<std::size_t>(m)]) lambda *= std::min(1.0, rho[static_cast<std::size_t>(m)]);
        *out_cells = std::min(e_outer, outer_elems * (-std::expm1(-lambda))) * blk;
    }
    if (inner_begin >= D) total += e * static_cast<double>(members.size()) * M.term;
    return total;
}

NdVec sparse_component(const Parsed& P, const std::vector<NdVec>& ops, const std::vector<int>& members, const std::string& comp_out, const std::vector<bool>& sp,
                       const CompLayout& lay, std::size_t& visits, const std::vector<double>& rho_of) {
    const int D = static_cast<int>(lay.order.size());
    std::vector<std::int64_t> size(static_cast<std::size_t>(D));
    for (int d = 0; d < D; ++d) size[static_cast<std::size_t>(d)] = P.size.at(lay.order[static_cast<std::size_t>(d)]);
    IntShape os;
    for (char c : comp_out) os.push_back(P.size.at(c));
    NdVec out(os);  // zero-filled
    std::vector<csf::Tensor> trees;
    trees.reserve(members.size());
    std::vector<csf::View> views(members.size());
    std::size_t vi = 0;
    std::vector<csf::Operand> jo;
    for (int m : members) {
        const std::string& l = P.in[static_cast<std::size_t>(m)];
        const NdVec& x = ops[static_cast<std::size_t>(m)];
        csf::Operand o;
        if (sp[static_cast<std::size_t>(m)]) {
            std::vector<int> level_axis(l.size());
            std::iota(level_axis.begin(), level_axis.end(), 0);
            std::sort(level_axis.begin(), level_axis.end(), [&](int a, int b) { return lay.order.find(l[static_cast<std::size_t>(a)]) < lay.order.find(l[static_cast<std::size_t>(b)]); });
            trees.push_back(csf::from_dense(x.values().data(), x.shape(), level_axis, static_cast<std::size_t>(std::max(1.0, rho_of[static_cast<std::size_t>(m)] * static_cast<double>(x.size())) * 1.05) + 16));
            views[vi] = csf::view_of(trees.back());
            o.sparse = &views[vi++];
            o.level_of_depth.assign(static_cast<std::size_t>(D), -1);
            for (std::size_t lv = 0; lv < level_axis.size(); ++lv)
                o.level_of_depth[lay.order.find(l[static_cast<std::size_t>(level_axis[lv])])] = static_cast<int>(lv);
        } else {
            o.dense = x.values().data();
            o.stride_of_depth.assign(static_cast<std::size_t>(D), 0);
            std::int64_t st = 1;
            for (std::size_t k = l.size(); k-- > 0;) {
                o.stride_of_depth[lay.order.find(l[k])] = st;
                st *= x.shape()[k];
            }
        }
        jo.push_back(std::move(o));
    }
    visits += csf::join(size, jo, lay.out_stride, lay.n_outer, out.values().data());
    return out;
}

// ---- factorised evaluation (variable elimination, FAQ / InsideOut) ---------------------------------------------------------------
// The planner's pairwise tree is evaluated bottom-up; every step is a two-operand einsum that goes through the same dispatcher, i.e. it is a
// dense GEMM or a CSF join according to the density MEASURED on its inputs. A sparse step yields a (dense-stored) intermediate whose density
// is measured again at the next step, so a sparse intermediate is exploited without ever being carried in a sparse format. The estimate below
// predicts the choice (intermediate density ~ 1-(1-rho_a rho_b)^K for K summed cells, independence assumption).
double factorised_cost_ns(const Parsed& P, const EinsumPlan& plan, const std::vector<double>& rho_leaf, const std::vector<bool>& cand_leaf, const std::vector<double>& numels, const OccVec& leaf_occ) {
    const auto& M = cost_model();
    const std::size_t N = plan.nodes.size();
    std::vector<double> rho(N, 1.0), num(N, 1.0);
    std::vector<bool> cand(N, true);
    std::vector<const std::vector<double>*> nocc(N, nullptr);
    double total = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const auto& nd = plan.nodes[i];
        if (nd.leaf >= 0) {
            nocc[i] = static_cast<std::size_t>(nd.leaf) < leaf_occ.size() ? leaf_occ[static_cast<std::size_t>(nd.leaf)] : nullptr;
            rho[i] = rho_leaf[static_cast<std::size_t>(nd.leaf)];
            num[i] = numels[static_cast<std::size_t>(nd.leaf)];
            cand[i] = cand_leaf[static_cast<std::size_t>(nd.leaf)];
            continue;
        }
        num[i] = 1;
        for (char c : nd.labels) num[i] *= static_cast<double>(P.size.at(c));
        const auto li = static_cast<std::size_t>(nd.left);
        if (nd.right < 0) {
            rho[i] = std::min(1.0, rho[li] * num[li] / std::max(1.0, num[i]));
            total += num[li] * M.copy;
            continue;
        }
        const auto ri = static_cast<std::size_t>(nd.right);
        Parsed Q;
        Q.in = {plan.nodes[li].labels, plan.nodes[ri].labels};
        Q.out = nd.labels;
        Q.size = P.size;
        double best = dense_cost_ns(Q.in, Q.out, {num[li], num[ri]}, Q.size);
        const std::vector<double> rr{rho[li], rho[ri]};
        const std::vector<bool> sp{cand[li] && !Q.in[0].empty() && rho[li] <= M.max_density, cand[ri] && !Q.in[1].empty() && rho[ri] <= M.max_density};
        if (sp[0] || sp[1]) {
            CompLayout lay;
            const OccVec qocc = {nocc[li], nocc[ri]};
            best = std::min(best, sparse_cost_ns(Q, {0, 1}, Q.out, rr, sp, {num[li], num[ri]}, lay, &qocc) + num[i] * M.copy * 0.5);
        }
        total += best;
        double K = 1;
        for (char c : Q.in[0])
            if (Q.in[1].find(c) != std::string::npos && nd.labels.find(c) == std::string::npos) K *= static_cast<double>(P.size.at(c));
        const double pr = rho[li] * rho[ri];
        rho[i] = pr >= 1.0 ? 1.0 : -std::expm1(K * std::log1p(-pr));
    }
    return total;
}

NdVec factorised_eval(const EinsumPlan& plan, const std::vector<NdVec>& ops, std::uint32_t cand, bool& any_sparse, std::size_t& visits, int& nsp) {
    std::vector<NdVec> value(plan.nodes.size());
    auto bit = [&](int node) -> std::uint32_t {
        const auto& nd = plan.nodes[static_cast<std::size_t>(node)];
        return nd.leaf >= 0 ? ((nd.leaf < 32 ? (cand >> nd.leaf) & 1u : 0u)) : 1u;
    };
    for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
        const auto& nd = plan.nodes[i];
        if (nd.leaf >= 0) { value[i] = ops[static_cast<std::size_t>(nd.leaf)]; continue; }
        const auto& l = plan.nodes[static_cast<std::size_t>(nd.left)];
        if (nd.right < 0) { value[i] = unary_fast(l.labels, value[static_cast<std::size_t>(nd.left)], nd.labels); continue; }
        const auto& r = plan.nodes[static_cast<std::size_t>(nd.right)];
        const std::uint32_t mask = bit(nd.left) | (bit(nd.right) << 1);
        value[i] = NdVec::einsum(l.labels + "," + r.labels + "->" + nd.labels, {value[static_cast<std::size_t>(nd.left)], value[static_cast<std::size_t>(nd.right)]}, mask);
        const auto& rep = NdVec::last_einsum_report();
        if (std::string_view(rep.path) == "sparse") { any_sparse = true; visits += rep.visits; nsp += rep.sparse_operands; }
    }
    return value.back();
}

}  // namespace

const NdVec::EinsumReport& NdVec::last_einsum_report() { return g_report; }
void NdVec::set_einsum_mode(const char* m) { mode_ref() = parse_mode(m); }


// ---- cost estimates without data (the COO dispatcher knows nnz exactly) ------------------------------------------------------------------
namespace {
Parsed parse_shapes(std::string_view equation, const std::vector<IntShape>& shapes) {
    Parsed P;
    std::string eq;
    for (char c : equation)
        if (c != ' ') eq += c;
    const auto arrow = eq.find("->");
    const std::string lhs = eq.substr(0, arrow);
    for (std::size_t p = 0;;) {
        const auto q = lhs.find(',', p);
        P.in.push_back(lhs.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    if (P.in.size() != shapes.size()) return P;
    std::map<char, int> count;
    for (std::size_t o = 0; o < shapes.size(); ++o) {
        if (P.in[o].size() != shapes[o].size()) return P;
        for (std::size_t k = 0; k < P.in[o].size(); ++k) {
            const char l = P.in[o][k];
            if (!std::isalpha(static_cast<unsigned char>(l)) || P.in[o].find(l, k + 1) != std::string::npos) return P;
            auto [it, fresh] = P.size.emplace(l, shapes[o][k]);
            if (!fresh && it->second != shapes[o][k]) return P;
            ++count[l];
        }
    }
    if (arrow == std::string::npos) {
        for (auto& [l, cnt] : count)
            if (cnt == 1) P.out += l;
    } else P.out = eq.substr(arrow + 2);
    for (std::size_t k = 0; k < P.out.size(); ++k)
        if (!P.size.contains(P.out[k]) || P.out.find(P.out[k], k + 1) != std::string::npos) return P;
    P.ok = true;
    return P;
}
}  // namespace

std::vector<double> NdVec::einsum_cost_constants() {
    const auto& m = coo_model();
    return {m.mac, m.copy, m.scan, m.node_sparse, m.node_dense, m.inner, m.seek, m.term, m.row};
}
void NdVec::set_dense_program(bool on) { g_dense_program = on; }
void NdVec::set_dense_gemm_model(double call, double mac, double kn, double mn, double ridge, double naive, double perm, double alloc, double alloc_far, double llc_cells, double node_model) {
    DenseGemmModel& g = dense_gemm_model();
    g.call = call; g.mac = mac; g.kn = kn; g.mn = mn; g.ridge = ridge; g.naive = naive; g.perm = perm; g.alloc = alloc; g.alloc_far = alloc_far; g.llc = llc_cells; g.node_model = node_model;
}
std::vector<double> NdVec::dense_work_features(std::string_view equation, const std::vector<IntShape>& shapes) {
    const Parsed P = parse_shapes(equation, shapes);
    if (!P.ok) return {};
    std::vector<double> numels(shapes.size(), 1.0);
    for (std::size_t k = 0; k < shapes.size(); ++k) for (auto d : shapes[k]) numels[k] *= static_cast<double>(d);
    const DenseWork W = dense_work(P.in, P.out, numels, P.size);
    return {W.calls, W.mac, W.kn, W.mn, W.naive, W.perm, W.alloc, W.alloc_far};
}
void NdVec::set_einsum_cost_constants(const std::vector<double>& c) {
    logds::sync::Guard<logds::sync::Mutex> lk(cost_mutex());
    auto& m = coo_model();
    double* f[] = {&m.mac, &m.copy, &m.scan, &m.node_sparse, &m.node_dense, &m.inner, &m.seek, &m.term, &m.row};
    for (std::size_t i = 0; i < c.size() && i < 9; ++i) *f[i] = c[i];
}

static NdVec::EinsumCost estimate_parsed(const Parsed& Pin, const std::vector<IntShape>& shapes, const std::vector<double>& density, const std::vector<bool>& sparse_mask, bool coo, const std::vector<bool>& indexed) {
    NdVec::EinsumCost R;
    R.sparse_ns = R.factorised_ns = 1e300;
    logds::sync::Guard<logds::sync::Mutex> lk(cost_mutex());
    struct Swap {  // price this estimate with the COO model, then put the legacy constants back
        CostModel saved;
        bool on;
        Swap(bool use) : saved(cost_model()), on(use) { if (on) cost_model() = coo_model(); }
        ~Swap() { if (on) cost_model() = saved; }
    } swap(coo);
    const Parsed& P = Pin;
    if (!P.ok) { R.dense_ns = 1e300; return R; }
    const std::size_t n = shapes.size();
    std::vector<double> numels(n, 1.0), rho(density), scan_numel(n, 1.0);
    std::vector<bool> sp(n, false);
    for (std::size_t k = 0; k < n; ++k) {
        for (auto s : shapes[k]) numels[k] *= static_cast<double>(s);
        sp[k] = sparse_mask[k] && shapes[k].size() != 0;
        scan_numel[k] = coo ? numels[k] * rho[k] : numels[k];
        if (k < indexed.size() && indexed[k]) scan_numel[k] = 0;   // the CSF index of this operand is already built: no conversion to pay
    }
    R.dense_ns = n == 1 ? 0 : dense_cost_ns(P.in, P.out, numels, P.size);
    R.out_elems = 1;
    for (char c : P.out) R.out_elems *= static_cast<double>(P.size.at(c));
    // peak of the dense plan
    {
        double sum = 0, big = 0;
        for (std::size_t k = 0; k < n; ++k) sum += numels[k];
        if (n >= 2) {
            std::map<char, double> sz;
            for (auto& [c, s] : P.size) sz[c] = static_cast<double>(s);
            const EinsumPlan plan = EinsumPlanner::plan(P.in, P.out, sz);
            for (auto& nd : plan.nodes) {
                double e = 1;
                for (char c : nd.labels) e *= sz.at(c);
                big = std::max(big, e);
            }
        }
        R.dense_peak_elems = sum + big + R.out_elems;
    }
    bool any = false;
    for (std::size_t k = 0; k < n; ++k) any = any || sp[k];
    if (!any) return R;
    // connected components, sparse (multiway) cost per component
    std::vector<int> comp(n);
    std::iota(comp.begin(), comp.end(), 0);
    std::function<int(int)> find = [&](int a) { return comp[static_cast<std::size_t>(a)] == a ? a : comp[static_cast<std::size_t>(a)] = find(comp[static_cast<std::size_t>(a)]); };
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a + 1; b < n; ++b)
            for (char c : P.in[a])
                if (P.in[b].find(c) != std::string::npos) { comp[static_cast<std::size_t>(find(static_cast<int>(a)))] = find(static_cast<int>(b)); break; }
    std::map<int, std::vector<int>> groups;
    for (std::size_t a = 0; a < n; ++a) groups[find(static_cast<int>(a))].push_back(static_cast<int>(a));
    double total = 0, cells_prod = 1;
    for (std::size_t k = 0; k < n; ++k) if (sp[k]) { R.sparse_numel += numels[k]; R.sparse_nnz += numels[k] * rho[k]; }
    for (auto& [root, mem] : groups) {
        std::string out;
        for (char c : P.out)
            for (int m : mem)
                if (P.in[static_cast<std::size_t>(m)].find(c) != std::string::npos) { out += c; break; }
        bool has_sp = false;
        std::vector<std::string> sin;
        std::vector<double> sn;
        for (int m : mem) { has_sp = has_sp || sp[static_cast<std::size_t>(m)]; sin.push_back(P.in[static_cast<std::size_t>(m)]); sn.push_back(numels[static_cast<std::size_t>(m)]); }
        CompLayout lay;
        double cells = 0;
        total += has_sp ? sparse_cost_ns(P, mem, out, rho, sp, scan_numel, lay, nullptr, &cells) : dense_cost_ns(sin, out, sn, P.size);
        if (has_sp) cells_prod *= std::max(1.0, cells);
    }
    R.out_cells = std::min(cells_prod, R.out_elems);
    if (groups.size() > 1) total += R.out_cells * (cost_model().copy + cost_model().mac);   // the product of the components' results is written per output CELL (sparse result), not per element of the dense output
    R.sparse_ns = total;
    if (n >= 3 && groups.size() == 1) {
        std::map<char, double> sz;
        for (auto& [c, s] : P.size) sz[c] = static_cast<double>(s);
        const EinsumPlan plan = EinsumPlanner::plan(P.in, P.out, sz);
        std::vector<bool> cl(n);
        for (std::size_t k = 0; k < n; ++k) cl[k] = sp[k];
        R.factorised_ns = factorised_cost_ns(P, plan, rho, cl, numels, OccVec(n, nullptr));
    }
    return R;
}

NdVec::EinsumCost NdVec::estimate_einsum_cost(std::string_view equation, const std::vector<IntShape>& shapes, const std::vector<double>& density, const std::vector<bool>& sparse_mask, bool coo, const std::vector<bool>& indexed) {
    return estimate_parsed(parse_shapes(equation, shapes), shapes, density, sparse_mask, coo, indexed);
}

NdVec NdVec::einsum(std::string_view equation, const std::vector<NdVec>& ops, std::uint32_t cand) {
    g_report = EinsumReport{};
    // no sparse candidates: the decision below always ends in the dense evaluation, so skip parse / plan / estimate and run the cached compiled program
    if (cand == 0 && ops.size() >= 2 && g_dense_program.load(std::memory_order_relaxed) && mode() != Mode::Reference && mode() != Mode::Sparse) {
        if (const auto prog = dense_prog(equation, ops)) {
            g_report.path = "dense"; g_report.strategy = "dense";
            return exec_dense(*prog, ops);
        }
    }
    const Parsed P = parse(equation, ops);
    if (P.ok && ops.size() == 1 && mode() != Mode::Reference) { g_report.strategy = "dense"; return unary_fast(P.in[0], ops[0], P.out); }
    if (!P.ok || ops.size() < 2 || mode() == Mode::Reference) return einsum_reference(equation, ops);
    const std::size_t n = ops.size();
    std::vector<double> numels;
    for (auto& x : ops) numels.push_back(numel(x));
    g_report.path = "dense";
    g_report.strategy = "dense";
    const double dense_ns = dense_cost_ns(P.in, P.out, numels, P.size);
    g_report.dense_ns = dense_ns;
    auto run_dense = [&] { return dense_eval(P.in, P.out, ops, P.size); };
    if (mode() == Mode::Dense || n > static_cast<std::size_t>(csf::kMaxOps)) return run_dense();

    // ---- measure the candidates (one pass each); a tiny problem is not worth measuring ----
    const bool force = mode() == Mode::Sparse;
    if (!force && dense_ns < 2000.0) return run_dense();
    // Lower bound: every sparse plan pays at least the conversion scan of its candidate operands. If even that exceeds the dense estimate, the
    // analysis (sampling, scanning, planning) could only cost time - stay dense without touching the data.
    if (!force) {
        double scan_floor = 0;
        for (std::size_t k = 0; k < n && k < 32; ++k)
            if ((cand >> k & 1u) && ops[k].rank() != 0) scan_floor += numels[k] * cost_model().scan;
        if (scan_floor >= 0.75 * dense_ns) return run_dense();
    }
    // Cheap pre-check (a strided sample of ~1k elements per candidate): operands that are clearly dense are never worth a full pass. It only
    // steers the performance decision - the dense path is always exact - so a misjudged sample costs time, never correctness.
    if (!force) {
        bool maybe_sparse = false;
        for (std::size_t k = 0; k < n && k < 32 && !maybe_sparse; ++k) {
            if (!(cand >> k & 1u) || ops[k].size() == 0 || ops[k].rank() == 0) continue;
            const float* p = ops[k].values().data();
            const std::size_t sz = ops[k].size(), step = std::max<std::size_t>(1, sz / 1024);
            std::size_t nz = 0, cnt = 0;
            for (std::size_t i = 0; i < sz; i += step, ++cnt) nz += p[i] != 0.f;
            if (static_cast<double>(nz) <= 0.8 * cost_model().max_density * static_cast<double>(cnt) + 3.0 * std::sqrt(0.25 * static_cast<double>(cnt))) maybe_sparse = true;
        }
        if (!maybe_sparse) return run_dense();
    }
    std::vector<double> rho(n, 1.0);
    std::vector<bool> sp(n, false);
    bool any = false;
    std::vector<bool> scanned(n, false);  // operands whose finite-ness the fused scan has already checked
    for (std::size_t k = 0; k < n && k < 32; ++k) {
        if (!(cand >> k & 1u) || ops[k].size() == 0 || ops[k].rank() == 0) continue;  // a scalar is not a tree
        std::size_t nnz = 0;
        bool fin = true;
        csf::scan(ops[k].values().data(), ops[k].size(), nnz, fin);
        if (!fin) return run_dense();  // 0 * Inf = NaN is a term the sparse path would skip
        scanned[k] = true;
        const double d = static_cast<double>(nnz) / numels[k];
        rho[k] = d;
        if (d <= cost_model().max_density) { sp[k] = true; any = true; }
    }
    if (!any && force)  // forced sparse on dense data (tests): every candidate is converted
        for (std::size_t k = 0; k < n && k < 32; ++k)
            if ((cand >> k & 1u) && ops[k].size() != 0 && ops[k].rank() != 0) { sp[k] = true; any = true; }
    if (!any) return run_dense();
    for (std::size_t k = 0; k < n; ++k)
        if (!scanned[k] && !csf::all_finite(ops[k].values().data(), ops[k].size())) return run_dense();

    // ---- measured sketch of the non-zero pattern (marginal occupancy per axis) of the operands that may be converted ----
    std::vector<std::vector<double>> occ_store(n);
    OccVec occ_ptr(n, nullptr);
    for (std::size_t k = 0; k < n; ++k)
        if (sp[k] && !no_occupancy_env()) {
            occ_store[k] = csf::occupancy(ops[k].values().data(), ops[k].shape());
            occ_ptr[k] = &occ_store[k];
        }
    g_report.occupancy_used = false;
    for (auto* o : occ_ptr) g_report.occupancy_used = g_report.occupancy_used || o != nullptr;

    // ---- connected components of the join graph (operands linked by a shared label) ----
    std::vector<int> comp(n);
    std::iota(comp.begin(), comp.end(), 0);
    std::function<int(int)> find = [&](int a) { return comp[static_cast<std::size_t>(a)] == a ? a : comp[static_cast<std::size_t>(a)] = find(comp[static_cast<std::size_t>(a)]); };
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a + 1; b < n; ++b)
            for (char c : P.in[a])
                if (P.in[b].find(c) != std::string::npos) { comp[static_cast<std::size_t>(find(static_cast<int>(a)))] = find(static_cast<int>(b)); break; }
    std::map<int, std::vector<int>> groups;
    for (std::size_t a = 0; a < n; ++a) groups[find(static_cast<int>(a))].push_back(static_cast<int>(a));

    struct Comp {
        std::vector<int> members;
        std::string out;
        bool use_sparse = false;
        CompLayout lay;
        double sparse_ns = 0, dense_ns = 0;
        double out_numel = 1;
    };
    std::vector<Comp> comps;
    double sparse_total = 0;
    for (auto& [root, mem] : groups) {
        Comp C;
        C.members = mem;
        for (char c : P.out) {
            for (int m : mem)
                if (P.in[static_cast<std::size_t>(m)].find(c) != std::string::npos) { C.out += c; break; }
        }
        std::vector<std::string> sin;
        std::vector<double> sn;
        for (int m : mem) { sin.push_back(P.in[static_cast<std::size_t>(m)]); sn.push_back(numels[static_cast<std::size_t>(m)]); }
        bool has_sp = false;
        for (int m : mem) has_sp = has_sp || sp[static_cast<std::size_t>(m)];
        C.dense_ns = dense_cost_ns(sin, C.out, sn, P.size);
        C.sparse_ns = has_sp ? sparse_cost_ns(P, mem, C.out, rho, sp, numels, C.lay, &occ_ptr) : 1e300;
        C.use_sparse = has_sp && (force || C.sparse_ns < C.dense_ns);
        for (char c : C.out) C.out_numel *= static_cast<double>(P.size.at(c));
        sparse_total += C.use_sparse ? C.sparse_ns : C.dense_ns;
        comps.push_back(std::move(C));
    }
    if (comps.size() > 1) {  // Cartesian product of the component results: the full output is written once
        double t = 1;
        for (char c : P.out) t *= static_cast<double>(P.size.at(c));
        sparse_total += t * (cost_model().copy + cost_model().mac);
    }
    g_report.sparse_ns = sparse_total;
    bool any_sparse = false;
    for (auto& c : comps) any_sparse = any_sparse || c.use_sparse;
    // ---- third candidate: the factorised (pairwise, per-step dense / CSF) evaluation of the planner's tree ----
    if (!force && mode() == Mode::Auto && n >= 3 && groups.size() == 1) {
        std::map<char, double> sz;
        for (auto& [c, s] : P.size) sz[c] = static_cast<double>(s);
        const EinsumPlan plan = EinsumPlanner::plan(P.in, P.out, sz);
        std::vector<bool> cl(n);
        for (std::size_t k = 0; k < n; ++k) cl[k] = k < 32 && (cand >> k & 1u) && ops[k].rank() != 0;
        const double fact_ns = factorised_cost_ns(P, plan, rho, cl, numels, occ_ptr);
        g_report.factorised_ns = fact_ns;
        const double multiway_ns = any_sparse ? sparse_total : 1e300;
        if (fact_ns < dense_ns * 0.75 && fact_ns < multiway_ns) {
            bool any_step = false;
            std::size_t visits = 0;
            int nsp = 0;
            NdVec r = factorised_eval(plan, ops, cand, any_step, visits, nsp);
            g_report = EinsumReport{.path = any_step ? "sparse" : "dense", .strategy = "factorised", .dense_ns = dense_ns, .sparse_ns = sparse_total, .factorised_ns = fact_ns, .visits = visits, .sparse_operands = nsp, .occupancy_used = true};
            return r;
        }
    }
    if (!any_sparse || (!force && sparse_total >= dense_ns * 0.75)) return run_dense();
    g_report.strategy = "multiway";

    // ---- sparse path: join every component, then the Cartesian product of the component results ----
    g_report.path = "sparse";
    std::size_t visits = 0;
    int nsp = 0;
    std::vector<std::pair<std::string, NdVec>> results;
    for (auto& C : comps) {
        std::vector<bool> spc(n, false);
        if (C.use_sparse)
            for (int m : C.members) { spc[static_cast<std::size_t>(m)] = sp[static_cast<std::size_t>(m)]; nsp += sp[static_cast<std::size_t>(m)] ? 1 : 0; }
        if (C.use_sparse) results.emplace_back(C.out, sparse_component(P, ops, C.members, C.out, spc, C.lay, visits, rho));
        else {
            std::vector<std::string> sin;
            std::vector<NdVec> sops;
            for (int m : C.members) { sin.push_back(P.in[static_cast<std::size_t>(m)]); sops.push_back(ops[static_cast<std::size_t>(m)]); }
            results.emplace_back(C.out, dense_eval(sin, C.out, sops, P.size));
        }
    }
    g_report.visits = visits;
    g_report.sparse_operands = nsp;
    std::sort(results.begin(), results.end(), [](auto& a, auto& b) { return a.second.size() < b.second.size(); });  // ascending cardinality
    std::string labels = results[0].first;
    NdVec acc = results[0].second;
    for (std::size_t i = 1; i < results.size(); ++i) {
        const bool last = i + 1 == results.size();
        const std::string lo = last ? P.out : labels + results[i].first;
        acc = pair_dense(labels, acc, results[i].first, results[i].second, lo);
        labels = lo;
    }
    if (results.size() == 1 && labels != P.out) {
        std::vector<int> ax;
        for (char c : P.out) ax.push_back(static_cast<int>(labels.find(c)));
        acc = permute_fast(acc, ax);
    }
    return acc;
}


// ---- the compiled-Equation entry points ----------------------------------------------------------------------------------------------------------
// No equation text is parsed, hashed or compared: the label tables come from the Equation, the program cache is keyed by two numeric hashes (the equation's STRUCTURE - ranks,
// label numbering, output - and the shapes; letters do not matter to a contraction), and a hit executes the cached program straight away.
namespace {
template <class ShapeOf>
Parsed parsed_from(const coo::Equation& E, std::size_t nops, ShapeOf shape_of) {
    Parsed P;
    if (!E.valid || E.nin != nops || E.has_repeat) return P;   // diagonals / repeated output labels -> reference
    std::array<std::int64_t, coo::kEqMaxLabels> sz{};
    std::array<bool, coo::kEqMaxLabels> known{};
    P.in.resize(nops);
    for (std::size_t o = 0; o < nops; ++o) {
        const IntShape& sh = shape_of(o);
        if (sh.size() != E.rank[o]) { P.in.clear(); return P; }
        for (std::size_t a = 0; a < sh.size(); ++a) {
            const std::size_t l = E.lab[o][a];
            P.in[o] += E.chr[l];
            if (!known[l]) { known[l] = true; sz[l] = sh[a]; P.size.emplace(E.chr[l], sh[a]); }
            else if (sz[l] != sh[a]) { P.in.clear(); return P; }
        }
    }
    for (int a = 0; a < E.nout; ++a) { if (!known[E.out[static_cast<std::size_t>(a)]]) { P.in.clear(); return P; } P.out += E.chr[E.out[static_cast<std::size_t>(a)]]; }
    P.ok = true;
    return P;
}
struct ProgKey { std::uint64_t a, b; bool operator==(const ProgKey& o) const { return a == o.a && b == o.b; } };
struct ProgKeyHash { std::size_t operator()(const ProgKey& k) const { return static_cast<std::size_t>(k.a ^ (k.b * 0x9E3779B97F4A7C15ull)); } };
std::shared_ptr<const DenseProg> dense_prog(const coo::Equation& E, const std::vector<NdVec>& ops) {
    static logds::sync::Mutex mu;
    static std::unordered_map<ProgKey, std::shared_ptr<const DenseProg>, ProgKeyHash> cache;
    ProgKey key{coo::structure_hash(E), 0x9E3779B97F4A7C15ull};
    for (const auto& x : ops) {
        key.b = (key.b ^ x.rank()) * 0xFF51AFD7ED558CCDull; key.b ^= key.b >> 29;
        for (auto d : x.shape()) { key.a = (key.a ^ static_cast<std::uint64_t>(d)) * 0x100000001B3ull; key.b = (key.b + static_cast<std::uint64_t>(d) + 0x165667B19E3779F9ull) * 0xC4CEB9FE1A85EC53ull; key.b ^= key.b >> 31; }
    }
    {
        logds::sync::Guard<logds::sync::Mutex> g(mu);
        const auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    const Parsed P = parsed_from(E, ops.size(), [&](std::size_t o) -> const IntShape& { return ops[o].shape(); });
    if (!P.ok) return nullptr;
    auto prog = compile_dense(P, ops);
    logds::sync::Guard<logds::sync::Mutex> g(mu);
    if (cache.size() > 1024) cache.clear();
    cache.emplace(key, prog);
    return prog;
}
}  // namespace

NdVec NdVec::einsum(const coo::Equation& E, const std::vector<NdVec>& ops, std::uint32_t cand) {
    g_report = EinsumReport{};
    if (cand == 0 && ops.size() >= 2 && g_dense_program.load(std::memory_order_relaxed) && mode() != Mode::Reference && mode() != Mode::Sparse) {
        if (const auto prog = dense_prog(E, ops)) {
            g_report.path = "dense"; g_report.strategy = "dense";
            return exec_dense(*prog, ops);
        }
    }
    if (ops.size() == 1 && mode() != Mode::Reference) {
        const Parsed P = parsed_from(E, 1, [&](std::size_t o) -> const IntShape& { return ops[o].shape(); });
        if (P.ok) { g_report.strategy = "dense"; return unary_fast(P.in[0], ops[0], P.out); }
    }
    return einsum(std::string_view(E.text.data(), E.text_len), ops, cand);   // the measuring / reference paths of the text API (sparse candidates, diagonals)
}
NdVec::EinsumCost NdVec::estimate_einsum_cost(const coo::Equation& E, const std::vector<IntShape>& shapes, const std::vector<double>& density, const std::vector<bool>& sparse_mask, bool coo_model_on, const std::vector<bool>& indexed) {
    return estimate_parsed(parsed_from(E, shapes.size(), [&](std::size_t o) -> const IntShape& { return shapes[o]; }), shapes, density, sparse_mask, coo_model_on, indexed);
}

}  // namespace logds::AGREE
