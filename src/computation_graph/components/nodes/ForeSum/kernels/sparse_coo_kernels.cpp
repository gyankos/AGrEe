// sparse_coo_kernels.cpp - the COO einsum driver (shared by the std and NumCpp storage); the representation is operands/intermediate/sparse_coo.cpp.
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_simd.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>

#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"

namespace logds::AGREE::coo {
// ---- einsum driver -----------------------------------------------------------------------------------------------------------------------
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct ParsedEq {
    std::vector<std::string> in;
    std::string out;
};
// The label strings of the compiled Equation (letters of the interned label ids): no text, commas or arrow are parsed; cached per thread by the interned id.
// Entries are never moved or evicted (interned equations are immutable and bounded), so a reference stays valid across the nested einsums of the backward pass.
// `own` holds the strings of an un-interned equation (id 0).
const ParsedEq& parsed(const Equation& E, std::size_t nargs, ParsedEq& own) {
    if (!E.valid) throw std::invalid_argument("coo::einsum: unsupported equation");
    if (E.nin != nargs) throw std::invalid_argument("coo::einsum: operand count does not match the equation");
    thread_local std::vector<std::uint32_t> ids;
    thread_local std::vector<std::unique_ptr<ParsedEq>> store;
    if (E.id) for (std::size_t i = 0; i < ids.size(); ++i) if (ids[i] == E.id) return *store[i];
    ParsedEq fresh;
    fresh.in.assign(E.nin, std::string());
    for (int k = 0; k < E.nin; ++k) for (int a = 0; a < E.rank[static_cast<std::size_t>(k)]; ++a) fresh.in[static_cast<std::size_t>(k)] += E.chr[E.lab[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]];
    for (int a = 0; a < E.nout; ++a) fresh.out += E.chr[E.out[static_cast<std::size_t>(a)]];
    if (!E.id) { own = std::move(fresh); return own; }
    ids.push_back(E.id);
    store.push_back(std::make_unique<ParsedEq>(std::move(fresh)));
    return *store.back();
}
}  // namespace

namespace detail {
// implemented in sparse_coo_numcpp.cpp
csf::View nc_view(const NcCoo& c, const std::vector<int>& level_axis, std::shared_ptr<void>& keepalive);
}

namespace {
// One multiway join over the given operands (the building block of every plan).
// Everything a join needs after planning and conversion (views of the sparse operands, the loop nest, the output strides); filled instead of running the join when a streaming
// cursor takes over. The vectors are moved, not copied: the addresses the operands point to stay valid.
struct JoinPrep {
    std::vector<std::shared_ptr<void>> keep;
    std::vector<std::vector<float>> ones_store;
    std::vector<csf::View> views;
    std::vector<csf::Operand> jo;
    std::vector<std::int64_t> sz, ostride;
    Dims odims;
    int n_outer = 0;
    double convert_ms = 0;
    bool want_runs = false; // in: order = the single contracted label, then the output labels in output order (lazy sorted runs merged by a heap)
    bool runs_ok = false;   // out: the plan has that shape
    bool partial = false;   // in: the consumer sums repeated keys itself (no sort cost in the free-order choice)
    int lead = -1;          // out: depth of the leading output label (slab axis of the aggregating stream)
    bool single = false;    // out (dry runs): the executor would use one multiway join
    bool no_runs = false;   // in: do not consider the lazy sorted-runs order (the eager executor does not use it)
    bool dry = false;       // in: plan only (loop order and predictions), execute nothing, mutate nothing but the statistics caches
    double pred_scan = 0, pred_visits = 0, pred_leaves = 0, pred_out_cells = 0, pred_inner = 0, pred_leaf_sp = 0;
    int pred_inner_nd = 0;   // out: dense operands that carry the inner row (1 = grouped SIMD kernel, >= 2 = generic multi-factor kernel)   // out: predicted visits (sum over depths of the tuple count), leaves, distinct output cells
    std::string order;      // out: the loop order used
};

Coo join_once(const ParsedEq& P, const std::vector<Arg>& args, EinsumStats* stats, SortAlgo algo, float* dense_out = nullptr, JoinPrep* prep = nullptr, bool allow_free = true) {
    const std::size_t nops = args.size();
    if (nops == 0 || nops > static_cast<std::size_t>(csf::kMaxOps)) throw std::invalid_argument("coo::einsum: unsupported operand count");
    std::map<char, std::int64_t> size;
    auto dims_of = [&](const Arg& a) -> const Dims& { return a.sparse ? a.sparse->dims : a.nc_sparse ? a.nc_sparse->dims : a.dense_dims; };
    for (std::size_t k = 0; k < nops; ++k) {
        const Dims& d = dims_of(args[k]);
        if (d.size() != P.in[k].size()) throw std::invalid_argument("coo::einsum: operand rank does not match its labels");
        for (std::size_t a = 0; a < d.size(); ++a) {
            auto [it, fresh] = size.emplace(P.in[k][a], d[a]);
            if (!fresh && it->second != d[a]) throw std::invalid_argument("coo::einsum: inconsistent extent for a label");
        }
    }
    for (char ch : P.out)
        if (!size.count(ch)) throw std::invalid_argument("coo::einsum: output label not in any input");
    std::set<char> outset(P.out.begin(), P.out.end());
    if (outset.size() != P.out.size()) throw std::invalid_argument("coo::einsum: repeated output label");

    // ---- loop order ------------------------------------------------------------------------------------------------------------------
    // Classes (fixed by the join): OUTER = output labels owned by a sparse operand, then the contracted labels, then INNER = output labels owned by
    // dense operands only. Inside a class the order follows the STORED orders of the sparse operands (largest first), so that as few tensors as possible
    // have to be re-stored; the alternative that lists the outer labels in OUTPUT order (the join then emits sorted keys) is taken when it costs no
    // in-place sort of an operand. No copies are ever made: a conflict is resolved by one in-place reorder() of that tensor.
    std::set<char> sparse_owned;
    for (std::size_t k = 0; k < nops; ++k)
        if (args[k].sparse || args[k].nc_sparse) sparse_owned.insert(P.in[k].begin(), P.in[k].end());
    std::map<char, int> rank;
    {
        std::vector<std::size_t> idx;
        for (std::size_t k = 0; k < nops; ++k)
            if (args[k].sparse) idx.push_back(k);
        std::stable_sort(idx.begin(), idx.end(), [&](std::size_t x, std::size_t y) {
            if (args[x].derived != args[y].derived) return !args[x].derived;  // operands that will be reordered in place decide first
            return args[x].sparse->nnz() > args[y].sparse->nnz();
        });
        for (std::size_t k : idx) {
            const auto ord = args[k].sparse->order();
            for (std::size_t l = 0; l < ord.size(); ++l) rank.emplace(P.in[k][static_cast<std::size_t>(ord[l])], static_cast<int>(rank.size()));
        }
    }
    auto rk = [&](char ch, int fallback) { auto it = rank.find(ch); return it == rank.end() ? 1000 + fallback : it->second; };
    std::set<char> contr_set;
    for (auto& t : P.in)
        for (char ch : t)
            if (!outset.count(ch)) contr_set.insert(ch);
    auto make_order = [&](bool outer_by_output, int& n_outer_out) {
        std::string A, Bc, I;
        for (std::size_t i = 0; i < P.out.size(); ++i) (sparse_owned.count(P.out[i]) ? A : I) += P.out[i];
        if (!outer_by_output) std::stable_sort(A.begin(), A.end(), [&](char x, char y) { return rk(x, 0) < rk(y, 0); });
        for (char ch : contr_set) Bc += ch;
        std::stable_sort(Bc.begin(), Bc.end(), [&](char x, char y) { return rk(x, 0) < rk(y, 0); });
        n_outer_out = static_cast<int>(A.size());
        return A + Bc + I;
    };
    auto plan_cost = [&](const std::string& ord) {
        double c = 0;
        for (std::size_t k = 0; k < nops; ++k) {
            if (!args[k].sparse) continue;
            const std::string& l = P.in[k];
            std::vector<int> la(l.size());
            std::iota(la.begin(), la.end(), 0);
            std::sort(la.begin(), la.end(), [&](int x, int y) { return ord.find(l[static_cast<std::size_t>(x)]) < ord.find(l[static_cast<std::size_t>(y)]); });
            if (la != args[k].sparse->order()) c += args[k].derived ? 3 : 10;
        }
        std::int64_t prev = -1, st = 1;  // is the emitted key order the output's row-major order?
        std::map<char, std::int64_t> os;
        for (std::size_t i = P.out.size(); i-- > 0;) { os[P.out[i]] = st; st *= size.at(P.out[i]); }
        for (char ch : ord)
            if (outset.count(ch)) { if (prev >= 0 && os[ch] > prev) { c += 1; break; } prev = os[ch]; }
        return c;
    };
    int n_outer = 0, n_outer_b = 0;
    std::string order = make_order(true, n_outer);
    {
        const std::string alt = make_order(false, n_outer_b);
        if (plan_cost(alt) < plan_cost(order)) { order = alt; n_outer = n_outer_b; }
    }
    // ---- free loop order (worst-case-optimal variable ordering) -----------------------------------------------------------------------
    // The class order above (output labels, then contracted, then inner) is optimal when the contracted labels are cheap to enumerate AFTER the output
    // prefix. For sparse x sparse joins it can be catastrophic (rank-6 x rank-3, contracted label last: the whole second tensor is enumerated per row of
    // the first). The tuple count at depth d under independence is  T(L) = prod_{l in L} ext_l * prod_k min(1, nnz_k / prod_{l in L, l in k} ext_l)  (the
    // fraction of occupied projections of operand k onto the labels bound so far); the work of an order is  sum_d T(first d labels).  A greedy order that binds
    // the label with the smallest T first is compared with the class order; the free order pays one sort + sum of its leaves (output keys come out unsorted with
    // duplicates), so it is taken only when it is clearly cheaper. Everything is exact either way (the duplicates are summed).
    // tuple count T(L) of a set of bound labels (independence model, with measured prefix counts / distinct counts for large operands); Sum_d T(first d labels) predicts the visits
    auto tuples = [&](const std::set<char>& L) {
        double t = 1;
        for (char ch : L) t *= static_cast<double>(size.at(ch));
        for (std::size_t k = 0; k < nops; ++k) {
            if (!args[k].sparse) continue;
            double cells = 1;
            bool any = false;
            std::vector<int> axes;   // axes of operand k bound so far
            for (std::size_t a = 0; a < P.in[k].size(); ++a) if (L.count(P.in[k][a])) { cells *= static_cast<double>(size.at(P.in[k][a])); any = true; axes.push_back(static_cast<int>(a)); }
            if (!any) continue;
            const Coo& S = *args[k].sparse;
            double occ = std::min(cells, static_cast<double>(S.nnz()));   // independence bound: occupied projections <= min(cells, nnz)
            if (S.nnz() >= stats_min_nnz()) {   // statistics pay back only above this size (the ingest pass costs ~1 ns/nnz, see bench_stats)
                const std::vector<int> ord = S.order();
                bool prefix = axes.size() <= ord.size();
                for (std::size_t q = 0; prefix && q < axes.size(); ++q) prefix = std::find(axes.begin(), axes.end(), ord[q]) != axes.end();
                if (prefix) occ = static_cast<double>(S.prefix_counts()[axes.size() - 1]);   // measured: the node count of CSF level |S|-1 of the stored order
                else {                                                                         // product of the per-axis distinct counts, capped by nnz
                    const std::vector<double>& d = S.axis_distinct();
                    double prod = 1;
                    for (int a : axes) prod *= d[static_cast<std::size_t>(a)];
                    occ = std::min(occ, prod);
                }
            }
            t *= std::min(1.0, occ / cells);
        }
        return t;
    };
    [[maybe_unused]] bool free_order = false;
    if (allow_free) {
        bool ok = !order.empty() && !contr_set.empty();
        std::size_t nsp = 0;
        for (std::size_t k = 0; k < nops; ++k) {
            if (args[k].nc_sparse) ok = false;
            if (args[k].sparse) { ++nsp; if (args[k].derived || args[k].ones) ok = false; }
        }
        for (char ch : order) if (!sparse_owned.count(ch)) ok = false;   // dense-only labels use the inner-row kernels of the class order
        if (ok && nsp >= 1) {
            auto work = [&](const std::string& ord, double& leaves) {
                std::set<char> L;
                double w = 0;
                for (char ch : ord) { L.insert(ch); leaves = tuples(L); w += leaves; }
                return w;
            };
            auto reorder_cost = [&](const std::string& ord) {   // visit-equivalents of the in-place re-stores the order triggers
                double c = 0;
                for (std::size_t k = 0; k < nops; ++k) {
                    if (!args[k].sparse) continue;
                    const std::string& l = P.in[k];
                    std::vector<int> la(l.size());
                    std::iota(la.begin(), la.end(), 0);
                    std::sort(la.begin(), la.end(), [&](int x, int y) { return ord.find(l[static_cast<std::size_t>(x)]) < ord.find(l[static_cast<std::size_t>(y)]); });
                    if (la != args[k].sparse->order()) c += 4.0 * static_cast<double>(args[k].sparse->nnz());
                }
                return c;
            };
            std::string g;   // greedy: bind the label that keeps the tuple count smallest; ties follow the stored order
            {
                std::set<char> L, rest(order.begin(), order.end());
                while (!rest.empty()) {
                    char best = 0;
                    double bt = 0;
                    for (char ch : rest) {
                        auto L2 = L;
                        L2.insert(ch);
                        const double t = tuples(L2);
                        if (!best || t < bt * (1 - 1e-9) || (t <= bt * (1 + 1e-9) && rk(ch, 0) < rk(best, 0))) { best = ch; bt = t; }
                    }
                    g.push_back(best);
                    L.insert(best);
                    rest.erase(best);
                }
            }
            double leaves_c = 0, leaves_f = 0;
            const double w_class = work(order, leaves_c) + reorder_cost(order);
            const double merge = (dense_out != nullptr || (prep != nullptr && prep->partial)) ? 1.0 : dispatch_constants().merge_sorted;   // a stream pays no sort here: the consumer adds the partial sums   // visit-equivalents per leaf of the sort + sum (radix) / of the scatter-add
            const double w_free = work(g, leaves_f) + merge * leaves_f + reorder_cost(g);
            // the class order's own emission cost is its (sorted) output; the free order's leaves are all terms
            if (g != order && 1.5 * w_free < w_class) { free_order = true; order = g; n_outer = -1; }
            if (prep != nullptr && !prep->partial && !prep->no_runs && contr_set.size() == 1 && !P.out.empty()) {   // sorted unique stream: lazy sorted runs (single contracted label first, outputs in output order) merged by a heap
                const std::string ro = std::string(1, *contr_set.begin()) + std::string(P.out.begin(), P.out.end());
                double leaves_r = 0;
                const double kHeap = dispatch_constants().heap_visit;   // visit-equivalents per leaf of the heap merge: fitted on hd6_x_sparse and hd6_huge (class order 27 ns, runs 21 ns per visit incl. the merge); the visit COUNT model is exact there (786M/286M predicted = measured)
                const double w_r = work(ro, leaves_r) + kHeap * leaves_r + reorder_cost(ro);
                if (std::getenv("LOGDS_DEBUG_PLAN")) std::fprintf(stderr, "plan: w_class %.4g w_free %.4g w_runs %.4g (leaves_r %.4g)\n", w_class, w_free, w_r, leaves_r);
                if (1.5 * w_r < std::min(w_class, w_free)) prep->want_runs = true;
            }
        }
    }
    if (prep && prep->want_runs && contr_set.size() == 1 && !P.out.empty()) {
        order = std::string(1, *contr_set.begin()) + std::string(P.out.begin(), P.out.end());
        n_outer = -1; free_order = true; prep->runs_ok = true;
    }
    if (prep != nullptr) {
        std::set<char> L;
        double w = 0, lv = 0, lv_sp = 1;
        std::size_t n_in = order.size();   // trailing labels owned by no sparse operand: dense inner rows (SIMD row kernel), priced per element and not per visit
        while (n_in > 0 && !sparse_owned.count(order[n_in - 1])) --n_in;
        double inner = 1;
        for (std::size_t q = 0; q < order.size(); ++q) {
            L.insert(order[q]); lv = tuples(L);
            if (q < n_in) { w += lv; lv_sp = lv; } else inner *= static_cast<double>(size.at(order[q]));
        }
        if (n_in == order.size()) inner = 1;
        {
            int nd = 0;
            for (std::size_t k = 0; k < nops; ++k) {
                if (args[k].sparse || args[k].nc_sparse) continue;
                bool touches = false;
                for (std::size_t q = n_in; q < order.size(); ++q) if (P.in[k].find(order[q]) != std::string::npos) touches = true;
                nd += touches ? 1 : 0;
            }
            prep->pred_inner_nd = nd;
        }
        {   // per-depth candidates at depths where >= 2 sparse operands own the label: the intersection iterates the shortest fibre (per parent) and probes/merges the others, so the
            // candidates scanned are  N_d * min_k f_k  with f_k = occupied(k, L_{d+1}) / occupied(k, L_d); matched ones are already in `visits`, the rest is priced by join_scan_ns
            auto proj = [&](std::size_t k, const std::set<char>& Ls) {
                double cells = 1;
                std::vector<int> axes;
                for (std::size_t a = 0; a < P.in[k].size(); ++a) if (Ls.count(P.in[k][a])) { cells *= static_cast<double>(size.at(P.in[k][a])); axes.push_back(static_cast<int>(a)); }
                if (axes.empty()) return 1.0;
                const Coo& S = *args[k].sparse;
                double occ = std::min(cells, static_cast<double>(S.nnz()));
                if (S.nnz() >= stats_min_nnz()) {
                    const std::vector<int> ord = S.order();
                    bool prefix = axes.size() <= ord.size();
                    for (std::size_t q = 0; prefix && q < axes.size(); ++q) prefix = std::find(axes.begin(), axes.end(), ord[q]) != axes.end();
                    if (prefix) occ = static_cast<double>(S.prefix_counts()[axes.size() - 1]);
                    else { const std::vector<double>& d = S.axis_distinct(); double prod = 1; for (int a : axes) prod *= d[static_cast<std::size_t>(a)]; occ = std::min(occ, prod); }
                }
                return std::max(1.0, occ);
            };
            std::set<char> Lp;
            double scan = 0;
            for (std::size_t q = 0; q < n_in; ++q) {
                std::set<char> Ln = Lp; Ln.insert(order[q]);
                int owners = 0;
                double fmin = 1e300;
                for (std::size_t k = 0; k < nops; ++k) {
                    if (!args[k].sparse || P.in[k].find(order[q]) == std::string::npos) continue;
                    ++owners;
                    fmin = std::min(fmin, proj(k, Ln) / proj(k, Lp));
                }
                if (owners >= 2) scan += std::max(0.0, tuples(Lp) * fmin - tuples(Ln));
                Lp = Ln;
            }
            prep->pred_scan = scan;
        }
        prep->pred_leaf_sp = lv_sp; prep->pred_visits = w; prep->pred_leaves = lv; prep->pred_inner = n_in == order.size() ? 0 : lv_sp * inner; prep->order = order;
        double oc = 1;
        for (char ch : outset) oc *= static_cast<double>(size.at(ch));
        prep->pred_out_cells = std::min({oc, tuples(outset), lv});   // distinct cells <= terms (leaves)
        if (prep->dry) return Coo();
    }
    const int D = static_cast<int>(order.size());
    if (D > csf::kMaxDepth) throw std::invalid_argument("coo::einsum: too many labels");
    std::vector<std::int64_t> sz(static_cast<std::size_t>(D));
    for (int d = 0; d < D; ++d) sz[static_cast<std::size_t>(d)] = size.at(order[static_cast<std::size_t>(d)]);
    std::vector<std::int64_t> ostride(static_cast<std::size_t>(D), 0);
    Dims odims;
    {
        std::int64_t st = 1;
        for (std::size_t i = P.out.size(); i-- > 0;) { ostride[order.find(P.out[i])] = st; st *= size.at(P.out[i]); }
        for (char ch : P.out) odims.push_back(size.at(ch));
    }

    // automatic accumulation precision: fast float rows keep the error proportional to the sum of |terms| (it does NOT shrink with the number of terms, unlike a blocked/double
    // accumulation), so from ~64 terms per output cell the balanced mode (float blocks flushed to double, ~+12% on MTTKRP) is more accurate than a float GEMM; below that fast is as accurate.
    struct PrecGuard { bool on = false; ~PrecGuard() { if (on) csf::set_precision_override(-1); } } prec_guard;
    if (csf::tuning().precision == 3) {
        std::set<char> all(order.begin(), order.end());
        const double leaves = tuples(all);
        double oc = 1;
        for (char ch : outset) oc *= static_cast<double>(size.at(ch));
        const double cells = std::max(1.0, std::min({oc, tuples(outset), leaves}));
        csf::set_precision_override(leaves / cells >= static_cast<double>(csf::precision_threshold_terms()) ? 1 : 0);
        prec_guard.on = true;
    }
    const auto t0 = Clock::now();
    std::vector<std::shared_ptr<void>> keep(nops);
    std::vector<std::vector<float>> ones_store;
    ones_store.reserve(nops);
    std::vector<csf::View> views(nops);
    std::vector<csf::Operand> jo(nops);
    std::size_t reorders_before = 0, reorders_after = 0, n_sparse = 0, bm_fibres = 0, bm_bytes = 0;
    for (const Arg& a : args) n_sparse += (a.sparse || a.nc_sparse) ? 1 : 0;
    for (std::size_t k = 0; k < nops; ++k)
        if (args[k].sparse) reorders_before += args[k].sparse->reorders();
    std::vector<const Coo*> seen_coo;
    for (std::size_t k = 0; k < nops; ++k) {
        const std::string& l = P.in[k];
        const Arg& a = args[k];
        if (a.sparse || a.nc_sparse) {
            std::set<char> uniq(l.begin(), l.end());
            if (uniq.size() != l.size()) throw std::invalid_argument("coo::einsum: repeated label inside a sparse operand is not supported");
            std::vector<int> level_axis(l.size());
            std::iota(level_axis.begin(), level_axis.end(), 0);
            std::sort(level_axis.begin(), level_axis.end(), [&](int x, int y) { return order.find(l[static_cast<std::size_t>(x)]) < order.find(l[static_cast<std::size_t>(y)]); });
            if (a.sparse) {
                const Coo& C = *a.sparse;
                // the same tensor bound to two operands (a fixed-mask parameter used twice in one merged equation): the first operand may re-store it in place, a later one
                // needing another level order must not (that would invalidate the first operand's view, which points into the shared index block): it reads a derived index
                const bool shared_again = std::find(seen_coo.begin(), seen_coo.end(), &C) != seen_coo.end();
                seen_coo.push_back(&C);
                if (a.derived || a.ones || shared_again) {
                    // read-only access (backward): the tensor is never re-stored; another order is served by the derived index (values read live)
                    if (n_sparse >= 2 && level_axis == C.order()) C.build_bitmaps();
                    views[k] = level_axis == C.order() ? C.csf_view() : C.derived_view(level_axis, algo);
                    if (a.ones) {
                        ones_store.emplace_back(C.nnz(), 1.f);
                        views[k].vals = ones_store.back().data();
                        views[k].perm = nullptr;
                    }
                } else {
                    C.reorder(level_axis, algo);  // no-op when the plan's order is the stored order; otherwise ONE in-place sort
                    if (n_sparse >= 2) C.build_bitmaps();  // fibres that are dense in their axis get a bitmap + rank (a join needs >= 2 sparse operands to intersect)
                    views[k] = C.csf_view();     // index built into the block's slack, cached
                }
            } else {
                views[k] = detail::nc_view(*a.nc_sparse, level_axis, keep[k]);
            }
            jo[k].sparse = &views[k];
            jo[k].level_of_depth.assign(static_cast<std::size_t>(D), -1);
            for (std::size_t lv = 0; lv < level_axis.size(); ++lv) jo[k].level_of_depth[order.find(l[static_cast<std::size_t>(level_axis[lv])])] = static_cast<int>(lv);
        } else {
            jo[k].dense = a.dense;
            jo[k].stride_of_depth.assign(static_cast<std::size_t>(D), 0);
            std::int64_t st = 1;
            for (std::size_t q = l.size(); q-- > 0;) {
                jo[k].stride_of_depth[order.find(l[q])] += st;  // a repeated label in a dense operand reads its diagonal
                st *= a.dense_dims[q];
            }
        }
    }
    for (std::size_t k = 0; k < nops; ++k)
        if (args[k].sparse) { reorders_after += args[k].sparse->reorders(); bm_fibres += args[k].sparse->bitmap_fibres(); bm_bytes += args[k].sparse->bitmap_bytes(); }
    const double convert_ms = ms_since(t0);
    if (prep) {   // a cursor runs the join: hand over the plan
        prep->keep = std::move(keep); prep->ones_store = std::move(ones_store); prep->views = std::move(views); prep->jo = std::move(jo);
        prep->sz = std::move(sz); prep->ostride = std::move(ostride); prep->odims = std::move(odims); prep->n_outer = n_outer; prep->convert_ms = convert_ms;
        prep->lead = P.out.empty() ? -1 : static_cast<int>(order.find(P.out[0]));
        return Coo();
    }

    const auto t1 = Clock::now();
    if (dense_out) {   // dense target: the join accumulates straight into the zero-filled output (the SpMM / MTTKRP inner loops write rows in place; no key, no emission pass)
        const std::size_t visits_d = csf::join(sz, jo, ostride, n_outer, dense_out);
        if (stats) {
            stats->reorders = reorders_after - reorders_before;
            stats->convert_ms = convert_ms;
            stats->join_ms = ms_since(t1);
            stats->finish_ms = 0;
            stats->visits = visits_d;
            stats->out_nnz = 0;
            stats->out_sorted_for_free = true;
            stats->bitmap_fibres = bm_fibres;
            stats->bitmap_bytes = bm_bytes;
        }
        return Coo();
    }
    csf::SparseOut so;
    const std::size_t visits = csf::join_sparse(sz, jo, ostride, n_outer, so);
    const double join_ms = ms_since(t1);

    const auto t2 = Clock::now();
    Coo out = so.sorted ? Coo::from_sorted_unique(odims, so.keys, so.vals) : Coo::from_keys(odims, so.keys, so.vals, algo);  // unique keys: the sort only reorders
    if (stats) {
        stats->reorders = reorders_after - reorders_before;
        stats->convert_ms = convert_ms;
        stats->join_ms = join_ms;
        stats->finish_ms = ms_since(t2);
        stats->visits = visits;
        if (std::getenv("LOGDS_TRACE_ORDER")) std::fprintf(stderr, "order %s visits %zu\n", order.c_str(), visits);
        stats->out_nnz = out.key.size();
        stats->out_sorted_for_free = so.sorted;
        stats->bitmap_fibres = bm_fibres;
        stats->bitmap_bytes = bm_bytes;
    }
    return out;
}

}  // namespace

namespace {
// ---- planning: a single multiway join when it is the right tool, otherwise pairwise steps whose intermediates stay COO ---------------------------
struct Item {
    std::string labels;
    Dims dims;
    const Coo* sparse = nullptr;
    const NcCoo* nc_sparse = nullptr;
    const float* dense = nullptr;
    std::shared_ptr<Coo> own_sparse;            // sparse intermediate
    std::shared_ptr<std::vector<float>> own_dense;  // dense intermediate
    bool derived = false, ones = false;
    bool is_sparse() const { return sparse || nc_sparse; }
    Arg arg() const {
        Arg a;
        a.derived = derived;
        a.ones = ones;
        a.sparse = sparse;
        a.nc_sparse = nc_sparse;
        a.dense = dense;
        a.dense_dims = dims;
        return a;
    }
};
}  // namespace

namespace {
Coo einsum_core(const Equation& E, const std::vector<Arg>& args, EinsumStats* stats, SortAlgo algo, JoinPrep* last_prep, std::vector<Item>* keepalive, bool allow_free_last = false) {
    ParsedEq own_P; const ParsedEq& P = parsed(E, args.size(), own_P);
    const std::size_t nops = args.size();
    if (nops == 0 || nops > static_cast<std::size_t>(csf::kMaxOps)) throw std::invalid_argument("coo::einsum: unsupported operand count");
    std::size_t n_sparse = 0;
    for (auto& a : args) n_sparse += (a.sparse || a.nc_sparse) ? 1 : 0;
    if (n_sparse == 0) throw std::invalid_argument("coo::einsum: at least one operand must be sparse (use the dense einsum otherwise)");
    // one join: <= 2 operands, or every operand sparse (worst-case-optimal multiway join: star, triangle, ...), or every dense operand only
    // carries labels that a sparse operand owns or that are output labels (MTTKRP / SPLATT: the dense factors are indexed, never looped over a
    // contracted label the sparse operands do not bind - such a label would multiply the work by its extent, e.g. the "ac" of bi,ia,ac->bc)
    {
        std::set<char> sparse_owned, outset(P.out.begin(), P.out.end());
        for (std::size_t k = 0; k < nops; ++k)
            if (args[k].sparse || args[k].nc_sparse) sparse_owned.insert(P.in[k].begin(), P.in[k].end());
        bool single = nops <= 2 || n_sparse == nops;
        if (!single) {
            single = true;
            for (std::size_t k = 0; k < nops; ++k)
                if (!(args[k].sparse || args[k].nc_sparse))
                    for (char ch : P.in[k])
                        if (!sparse_owned.count(ch) && !outset.count(ch)) single = false;
        }
        if (single) {
            if (last_prep != nullptr && last_prep->dry) last_prep->single = true;
            return join_once(P, args, stats, algo, nullptr, last_prep, last_prep == nullptr || allow_free_last);
        }
    }
    if (last_prep != nullptr && last_prep->dry) return Coo();

    std::vector<Item> items(nops);
    std::map<char, std::int64_t> size;
    for (std::size_t k = 0; k < nops; ++k) {
        items[k].labels = P.in[k];
        items[k].sparse = args[k].sparse;
        items[k].nc_sparse = args[k].nc_sparse;
        items[k].dense = args[k].dense;
        items[k].derived = args[k].derived;
        items[k].ones = args[k].ones;
        items[k].dims = args[k].sparse ? args[k].sparse->dims : args[k].nc_sparse ? args[k].nc_sparse->dims : args[k].dense_dims;
        for (std::size_t a = 0; a < items[k].dims.size(); ++a) size[P.in[k][a]] = items[k].dims[a];
    }
    EinsumStats acc;
    while (items.size() > 1) {
        // pick the pair: it must contain a sparse item and share a label when possible; cheapest = smallest result block
        int bi = -1, bj = -1;
        double best = 1e300;
        for (std::size_t i = 0; i < items.size(); ++i)
            for (std::size_t j = i + 1; j < items.size(); ++j) {
                if (!items[i].is_sparse() && !items[j].is_sparse()) continue;  // dense x dense pairs wait until a sparse item has been absorbed
                bool shared = false;
                for (char ch : items[i].labels) shared = shared || items[j].labels.find(ch) != std::string::npos;
                std::set<char> keep_all(P.out.begin(), P.out.end());
                for (std::size_t q = 0; q < items.size(); ++q)
                    if (q != i && q != j) keep_all.insert(items[q].labels.begin(), items[q].labels.end());
                std::set<char> uni(items[i].labels.begin(), items[i].labels.end());
                uni.insert(items[j].labels.begin(), items[j].labels.end());
                double res = 1;
                for (char ch : uni)
                    if (keep_all.count(ch)) res *= static_cast<double>(size.at(ch));
                const double score = res * (shared ? 1.0 : 1e6) * ((items[i].is_sparse() || items[j].is_sparse()) ? 1.0 : 4.0);
                if (score < best) { best = score; bi = static_cast<int>(i); bj = static_cast<int>(j); }
            }
        const Item A = items[static_cast<std::size_t>(bi)], B = items[static_cast<std::size_t>(bj)];
        const bool last = items.size() == 2;
        std::set<char> keep(P.out.begin(), P.out.end());
        for (std::size_t q = 0; q < items.size(); ++q)
            if (static_cast<int>(q) != bi && static_cast<int>(q) != bj) keep.insert(items[q].labels.begin(), items[q].labels.end());
        std::string out_labels;
        if (last) out_labels = P.out;
        else {
            for (char ch : P.out)
                if ((A.labels.find(ch) != std::string::npos || B.labels.find(ch) != std::string::npos) && out_labels.find(ch) == std::string::npos) out_labels += ch;
            std::set<char> rest;
            for (char ch : A.labels + B.labels)
                if (keep.count(ch) && out_labels.find(ch) == std::string::npos) rest.insert(ch);
            out_labels.append(rest.begin(), rest.end());
        }
        Item R;
        R.labels = out_labels;
        for (char ch : out_labels) R.dims.push_back(size.at(ch));
        EinsumStats st;
        if (last && last_prep) {   // the last step is handed to a cursor; the intermediates it reads are kept alive with it
            join_once(ParsedEq{{A.labels, B.labels}, out_labels}, {A.arg(), B.arg()}, &st, algo, nullptr, last_prep, allow_free_last);
            keepalive->push_back(A);
            keepalive->push_back(B);
            return Coo();
        }
        R.own_sparse = std::make_shared<Coo>(join_once(ParsedEq{{A.labels, B.labels}, out_labels}, {A.arg(), B.arg()}, &st, algo));
        R.sparse = R.own_sparse.get();
        acc.convert_ms += st.convert_ms;
        acc.join_ms += st.join_ms;
        acc.finish_ms += st.finish_ms;
        acc.visits += st.visits;
        acc.out_nnz = st.out_nnz;
        acc.out_sorted_for_free = acc.out_sorted_for_free && st.out_sorted_for_free;
        std::vector<Item> next;
        for (std::size_t q = 0; q < items.size(); ++q)
            if (static_cast<int>(q) != bi && static_cast<int>(q) != bj) next.push_back(items[q]);
        next.push_back(std::move(R));
        items = std::move(next);
    }
    if (stats) *stats = acc;
    return std::move(*items[0].own_sparse);
}
}  // namespace

namespace {
// Virtual operand of the pairwise predictor: a real input (statistics from the Coo) or an intermediate (only its label set and an expected nnz).
struct VItem { std::string labels; bool sparse = false; double nnz = 0; const Coo* real = nullptr; };
// Visits / inner-row elements / output cells of one two-operand step under the executor's class order (sparse-owned labels, output labels first; dense-only labels last
// as inner rows), independence model; real operands above stats_min_nnz use the measured per-axis distinct counts.
struct StepPred { double visits = 0, inner = 0, cells = 0, nnz = 0, leaf = 0; std::string labels; };
StepPred predict_step(const VItem& A, const VItem& B, const std::string& out_labels, const std::map<char, std::int64_t>& size) {
    const VItem* it[2] = {&A, &B};
    std::set<char> outset(out_labels.begin(), out_labels.end()), owned;
    for (const VItem* v : it) if (v->sparse) owned.insert(v->labels.begin(), v->labels.end());
    std::string uni;
    for (const VItem* v : it) for (char ch : v->labels) if (uni.find(ch) == std::string::npos) uni += ch;
    std::string order;   // sparse-owned output labels, then sparse-owned contracted labels, then the dense-only (inner) ones
    for (char ch : out_labels) if (owned.count(ch) && order.find(ch) == std::string::npos) order += ch;
    for (char ch : uni) if (owned.count(ch) && order.find(ch) == std::string::npos) order += ch;
    const std::size_t n_sp = order.size();
    for (char ch : out_labels) if (order.find(ch) == std::string::npos) order += ch;
    for (char ch : uni) if (order.find(ch) == std::string::npos) order += ch;
    auto tuples = [&](const std::set<char>& L) {
        double t = 1;
        for (char ch : L) t *= static_cast<double>(size.at(ch));
        for (const VItem* v : it) {
            if (!v->sparse) continue;
            double cells = 1, dprod = 1;
            bool any = false;
            for (std::size_t a = 0; a < v->labels.size(); ++a)
                if (L.count(v->labels[a])) {
                    const double e = static_cast<double>(size.at(v->labels[a]));
                    cells *= e; any = true;
                    if (v->real && v->real->nnz() >= static_cast<std::size_t>(stats_min_nnz())) dprod *= std::min(e, v->real->axis_distinct()[a]);
                    else dprod *= e;
                }
            if (!any) continue;
            t *= std::min(1.0, std::min({cells, v->nnz, dprod}) / cells);
        }
        return t;
    };
    StepPred r;
    std::set<char> L;
    double lv_sp = 1, lv = 1;
    for (std::size_t q = 0; q < order.size(); ++q) {
        L.insert(order[q]);
        lv = tuples(L);
        if (q < n_sp) { r.visits += lv; lv_sp = lv; }
    }
    if (n_sp == 0) lv_sp = 1;
    r.leaf = lv_sp;
    double inner_ext = 1;
    for (std::size_t q = n_sp; q < order.size(); ++q) inner_ext *= static_cast<double>(size.at(order[q]));
    r.inner = order.size() > n_sp ? lv_sp * inner_ext : 0;
    // distinct output rows (sparse-owned output labels): occupancy of the leaves over the row space; the inner output labels are dense rows
    double rows_space = 1, inner_out = 1;
    for (char ch : out_labels) { if (owned.count(ch)) rows_space *= static_cast<double>(size.at(ch)); else inner_out *= static_cast<double>(size.at(ch)); }
    const double rows = rows_space * (1.0 - std::exp(-lv_sp / std::max(1.0, rows_space)));
    r.cells = rows * inner_out;
    r.nnz = r.cells;
    r.labels = out_labels;
    return r;
}
}  // namespace

JoinPlan plan_einsum(const Equation& E, const std::vector<Arg>& args) {
    JoinPlan r;
    {   // dense image of the output (what a dense delivery zero-fills): product of the output extents
        ParsedEq own_P0; const ParsedEq& P0 = parsed(E, args.size(), own_P0);
        std::map<char, double> ext;
        for (std::size_t k = 0; k < args.size(); ++k) {
            const Dims& dims = args[k].sparse ? args[k].sparse->dims : args[k].nc_sparse ? args[k].nc_sparse->dims : args[k].dense_dims;
            for (std::size_t a = 0; a < dims.size() && a < P0.in[k].size(); ++a) ext[P0.in[k][a]] = static_cast<double>(dims[a]);
        }
        double e = 1;
        for (char ch : P0.out) e *= ext.count(ch) ? ext[ch] : 1.0;
        r.out_elems = e;
    }
    {
        JoinPrep prep; prep.dry = true; prep.no_runs = true;
        (void)einsum_core(E, args, nullptr, SortAlgo::InPlace, &prep, nullptr, true);
        r.single = prep.single;
        if (prep.single) { r.visits = prep.pred_visits; r.scan = prep.pred_scan; r.leaves = prep.pred_leaves; r.out_cells = prep.pred_out_cells; r.inner = prep.pred_inner; r.inner_nd = prep.pred_inner_nd; r.leaf = prep.pred_leaf_sp; r.order = prep.order; r.steps = 1; return r; }
    }
    // pairwise: mirror the executor's greedy loop on virtual items
    ParsedEq own_P; const ParsedEq& P = parsed(E, args.size(), own_P);
    std::vector<VItem> items(args.size());
    std::map<char, std::int64_t> size;
    for (std::size_t k = 0; k < args.size(); ++k) {
        items[k].labels = P.in[k];
        const Dims& dims = args[k].sparse ? args[k].sparse->dims : args[k].nc_sparse ? args[k].nc_sparse->dims : args[k].dense_dims;
        if (args[k].nc_sparse) return r;   // not modelled
        items[k].sparse = args[k].sparse != nullptr;
        items[k].real = args[k].sparse;
        items[k].nnz = args[k].sparse ? static_cast<double>(args[k].sparse->nnz()) : 0;
        for (std::size_t a = 0; a < dims.size(); ++a) size[P.in[k][a]] = dims[a];
    }
    while (items.size() > 1) {
        int bi = -1, bj = -1;
        double best = 1e300;
        for (std::size_t i = 0; i < items.size(); ++i)
            for (std::size_t j = i + 1; j < items.size(); ++j) {
                if (!items[i].sparse && !items[j].sparse) continue;
                bool shared = false;
                for (char ch : items[i].labels) shared = shared || items[j].labels.find(ch) != std::string::npos;
                std::set<char> keep_all(P.out.begin(), P.out.end());
                for (std::size_t q = 0; q < items.size(); ++q) if (q != i && q != j) keep_all.insert(items[q].labels.begin(), items[q].labels.end());
                std::set<char> uni(items[i].labels.begin(), items[i].labels.end());
                uni.insert(items[j].labels.begin(), items[j].labels.end());
                double res = 1;
                for (char ch : uni) if (keep_all.count(ch)) res *= static_cast<double>(size.at(ch));
                const double score = res * (shared ? 1.0 : 1e6) * ((items[i].sparse || items[j].sparse) ? 1.0 : 4.0);
                if (score < best) { best = score; bi = static_cast<int>(i); bj = static_cast<int>(j); }
            }
        if (bi < 0) return r;
        const VItem A = items[static_cast<std::size_t>(bi)], B = items[static_cast<std::size_t>(bj)];
        const bool last = items.size() == 2;
        std::set<char> keep(P.out.begin(), P.out.end());
        for (std::size_t q = 0; q < items.size(); ++q) if (static_cast<int>(q) != bi && static_cast<int>(q) != bj) keep.insert(items[q].labels.begin(), items[q].labels.end());
        std::string out_labels;
        if (last) out_labels = P.out;
        else {
            for (char ch : P.out) if ((A.labels.find(ch) != std::string::npos || B.labels.find(ch) != std::string::npos) && out_labels.find(ch) == std::string::npos) out_labels += ch;
            std::set<char> rest;
            for (char ch : A.labels + B.labels) if (keep.count(ch) && out_labels.find(ch) == std::string::npos) rest.insert(ch);
            out_labels.append(rest.begin(), rest.end());
        }
        const StepPred sp = predict_step(A, B, out_labels, size);
        r.visits += sp.visits; r.inner += sp.inner; r.leaf += sp.leaf; if (sp.inner > 0) r.inner_nd = std::max(r.inner_nd, 1); ++r.steps;
        if (last) r.out_cells = sp.cells; else r.interm_cells += sp.cells;
        VItem R; R.labels = out_labels; R.sparse = true; R.nnz = std::max(1.0, sp.nnz);
        std::vector<VItem> next;
        for (std::size_t q = 0; q < items.size(); ++q) if (static_cast<int>(q) != bi && static_cast<int>(q) != bj) next.push_back(items[q]);
        next.push_back(R);
        items = std::move(next);
    }
    r.pairwise = true;
    return r;
}
Coo einsum(const Equation& E, const std::vector<Arg>& args, EinsumStats* stats, SortAlgo algo) { return einsum_core(E, args, stats, algo, nullptr, nullptr); }


void BlockCoo::to_dense(float* out, std::size_t numel) const {
    std::fill(out, out + numel, 0.f);
    for (std::size_t r = 0; r < key.size(); ++r) std::copy(val.begin() + static_cast<std::ptrdiff_t>(r * block), val.begin() + static_cast<std::ptrdiff_t>((r + 1) * block), out + key[r]);
}
Coo BlockCoo::to_coo() const {
    std::vector<std::uint64_t> k;
    std::vector<float> v;
    k.reserve(val.size()); v.reserve(val.size());
    for (std::size_t r = 0; r < key.size(); ++r)
        for (std::size_t j = 0; j < block; ++j) {
            const float x = val[r * block + j];
            if (x != 0.f) { k.push_back(key[r] + j); v.push_back(x); }
        }
    return Coo::from_sorted_unique(dims, k, v);
}
BlockCoo BlockCoo::from_coo(const Coo& c) {
    BlockCoo b;
    b.dims = c.dims; b.block = 1;
    b.key.resize(c.key.size()); b.val.assign(c.val.begin(), c.val.end());
    for (std::size_t i = 0; i < c.key.size(); ++i) b.key[i] = c.key[i];
    return b;
}

BlockCoo einsum_blocks(const Equation& E, const std::vector<Arg>& args) {
    bool any_dense = false;
    for (const Arg& a : args) if (!a.sparse && !a.nc_sparse) any_dense = true;
    if (!any_dense) return BlockCoo::from_coo(einsum(E, args));   // no dense operand: no dense row block in the plan
    JoinPrep prep;
    std::vector<Item> keepalive;
    einsum_core(E, args, nullptr, SortAlgo::InPlace, &prep, &keepalive, false);   // class order: sorted unique rows
    csf::SparseOut so;
    csf::join_blocks(prep.sz, prep.jo, prep.ostride, prep.n_outer, so);
    BlockCoo b;
    b.dims = prep.odims;
    b.block = so.block ? so.block : 1;
    if (so.sorted) { b.key = std::move(so.keys); b.val = std::move(so.vals); return b; }
    // rows in a non-output loop order: sort the rows by key (a permutation of whole rows)
    std::vector<std::size_t> idx(so.keys.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](std::size_t x, std::size_t y) { return so.keys[x] < so.keys[y]; });
    b.key.resize(idx.size()); b.val.resize(so.vals.size());
    for (std::size_t i = 0; i < idx.size(); ++i) {
        b.key[i] = so.keys[idx[i]];
        std::copy(so.vals.begin() + static_cast<std::ptrdiff_t>(idx[i] * b.block), so.vals.begin() + static_cast<std::ptrdiff_t>((idx[i] + 1) * b.block), b.val.begin() + static_cast<std::ptrdiff_t>(i * b.block));
    }
    return b;
}

struct EinsumStream::Impl {
    JoinPrep prep;
    std::vector<Item> keepalive;
    std::unique_ptr<csf::JoinStream> js;
    Dims dims;
};
EinsumStream::EinsumStream() : p_(new Impl) {}
EinsumStream::~EinsumStream() = default;
bool EinsumStream::pull(csf::SparseOut& out, std::size_t cap) { return p_->js->pull(out, cap); }
const Dims& EinsumStream::dims() const { return p_->dims; }
bool EinsumStream::sorted() const { return p_->js->sorted(); }
bool EinsumStream::unique() const { return p_->js->unique(); }
std::size_t EinsumStream::peak_cells() const { return p_->js->peak_cells(); }
std::size_t EinsumStream::visits() const { return p_->js->visits(); }
std::size_t EinsumStream::passes() const { return p_->js->passes(); }

std::unique_ptr<EinsumStream> einsum_stream(const Equation& E, const std::vector<Arg>& args, double expected_cells, bool allow_partial_sums, std::size_t slab_leaves, bool runs) {
    std::unique_ptr<EinsumStream> st(new EinsumStream);
    auto& I = *st->p_;
    I.prep.partial = allow_partial_sums;
    I.prep.want_runs = runs && !allow_partial_sums;
    einsum_core(E, args, nullptr, SortAlgo::InPlace, &I.prep, &I.keepalive, true);
    I.dims = I.prep.odims;
    csf::StreamAgg agg;
    agg.lead_depth = I.prep.lead;
    agg.slab_leaves = slab_leaves;
    agg.merge_runs = I.prep.runs_ok;
    I.js.reset(new csf::JoinStream(I.prep.sz, I.prep.jo, I.prep.ostride, I.prep.n_outer, expected_cells, (!allow_partial_sums && I.prep.n_outer < 0) ? &agg : nullptr));
    return st;
}

bool einsum_into(const Equation& E, const std::vector<Arg>& args, float* out, EinsumStats* stats) {
    ParsedEq own_P; const ParsedEq& P = parsed(E, args.size(), own_P);
    const std::size_t nops = args.size();
    if (nops == 0 || nops > static_cast<std::size_t>(csf::kMaxOps)) return false;
    std::size_t n_sparse = 0;
    std::set<char> sparse_owned, outset(P.out.begin(), P.out.end());
    for (std::size_t k = 0; k < nops; ++k) {
        if (args[k].derived || args[k].ones || args[k].nc_sparse) return false;
        if (args[k].sparse) { ++n_sparse; sparse_owned.insert(P.in[k].begin(), P.in[k].end()); }
    }
    if (n_sparse == 0) return false;
    bool single = nops <= 2 || n_sparse == nops;
    if (!single) {
        single = true;
        for (std::size_t k = 0; k < nops; ++k)
            if (!args[k].sparse)
                for (char ch : P.in[k])
                    if (!sparse_owned.count(ch) && !outset.count(ch)) single = false;
    }
    if (!single) return false;   // a pairwise plan has sparse intermediates: the caller takes the COO path and scatters
    join_once(P, args, stats, SortAlgo::InPlace, out);
    return true;
}

NdVec einsum_dense_out(std::string_view equation, const std::vector<Arg>& args, EinsumStats* stats) { const Equation* Ec = compile_equation(equation); if (!Ec || !Ec->valid) throw std::invalid_argument("coo::einsum_dense_out: unsupported equation"); return einsum_dense_out(*Ec, args, stats); }
NdVec einsum_dense_out(const Equation& E, const std::vector<Arg>& args, EinsumStats* stats) {
    Coo c = einsum(E, args, stats);
    IntShape sh(c.dims.begin(), c.dims.end());
    // refuse (OutOfBudget) rather than let the allocation take the machine down; the sparse result `c` is still available through coo::einsum
    memory::require(c.dense_bytes(), c.bytes(), "coo::einsum_dense_out");
    NdVec out(sh);
    const auto t0 = Clock::now();
    float* po = out.values().data();
    for (std::size_t i = 0; i < c.key.size(); ++i) po[c.key[i]] = c.val[i];
    if (stats) stats->finish_ms += ms_since(t0);
    return out;
}


GradResult einsum_backward(const Equation& E, const std::vector<Arg>& args, const Arg& dY, const std::vector<bool>& need, EinsumStats* stats) {
    ParsedEq own_P; const ParsedEq& P = parsed(E, args.size(), own_P);
    const std::size_t nops = args.size();
    if (need.size() != nops) throw std::invalid_argument("coo::einsum_backward: `need` must have one flag per operand");
    GradResult R;
    R.grad.resize(nops);
    auto sparse_of = [&](const Arg& a, Coo& tmp) -> const Coo* {
        if (a.sparse) return a.sparse;
        if (a.nc_sparse) { tmp = a.nc_sparse->to_coo(); return &tmp; }
        return nullptr;
    };
    auto dims_of = [&](const Arg& a) -> const Dims& { return a.sparse ? a.sparse->dims : a.nc_sparse ? a.nc_sparse->dims : a.dense_dims; };
    std::map<char, std::int64_t> size;
    for (std::size_t k = 0; k < nops; ++k)
        for (std::size_t a = 0; a < dims_of(args[k]).size(); ++a) size[P.in[k][a]] = dims_of(args[k])[a];
    EinsumStats acc;
    for (std::size_t k = 0; k < nops; ++k) {
        if (!need[k]) continue;
        std::vector<std::string> in;
        std::vector<Arg> ar;
        in.push_back(P.out);
        {
            Arg d = dY;
            if (d.sparse) d.derived = true;  // the backward never re-stores a tensor of the forward pass
            ar.push_back(d);
        }
        for (std::size_t m = 0; m < nops; ++m)
            if (m != k) {
                Arg a = args[m];
                if (a.sparse) a.derived = true;
                in.push_back(P.in[m]);
                ar.push_back(a);
            }
        Coo tmp;
        const Coo* own = sparse_of(args[k], tmp);
        std::vector<std::vector<float>> ones_store;
        const std::string& lk = P.in[k];
        if (own) {
            in.push_back(lk);  // the indicator of Omega_k: its pattern with every value 1 (no copy of the keys)
            Arg a;
            a.sparse = own;
            a.derived = true;
            a.ones = true;
            ar.push_back(a);
        } else {
            std::set<char> uniq(lk.begin(), lk.end());
            if (uniq.size() != lk.size()) throw std::invalid_argument("coo::einsum_backward: repeated label in a dense operand is not supported");
            // labels that occur nowhere else get a vector of ones (the gradient is broadcast along them)
            for (char ch : lk) {
                bool elsewhere = P.out.find(ch) != std::string::npos;
                for (std::size_t m = 0; m < nops && !elsewhere; ++m)
                    if (m != k && P.in[m].find(ch) != std::string::npos) elsewhere = true;
                if (!elsewhere) {
                    ones_store.emplace_back(static_cast<std::size_t>(size.at(ch)), 1.f);
                    in.push_back(std::string(1, ch));
                    Arg a;
                    a.dense = ones_store.back().data();
                    a.dense_dims = {size.at(ch)};
                    ar.push_back(a);
                }
            }
        }
        std::string eq;
        for (std::size_t i = 0; i < in.size(); ++i) eq += (i ? "," : "") + in[i];
        eq += "->" + lk;
        // (ones_store reallocation would invalidate earlier pointers: the vectors above were pushed whole, their buffers do not move)
        EinsumStats st;
        const Coo res = einsum(eq, ar, &st);
        acc.convert_ms += st.convert_ms; acc.join_ms += st.join_ms; acc.finish_ms += st.finish_ms; acc.visits += st.visits;
        if (own) {
            // `res` is sorted over the ORIGINAL axes of operand k; the gradient is returned aligned with the STORED order of the tensor
            R.grad[k].assign(own->key.size(), 0.f);
            for (std::size_t i = 0; i < own->key.size(); ++i) {
                const std::uint64_t ok = own->original_key(i);
                const auto it = std::lower_bound(res.key.begin(), res.key.end(), ok);
                if (it != res.key.end() && *it == ok) R.grad[k][i] = res.val[static_cast<std::size_t>(it - res.key.begin())];
            }
        } else {
            R.grad[k].assign(static_cast<std::size_t>(res.numel()), 0.f);
            for (std::size_t i = 0; i < res.key.size(); ++i) R.grad[k][res.key[i]] = res.val[i];
        }
    }
    if (stats) *stats = acc;
    return R;
}

}  // namespace logds::AGREE::coo
