#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gate_meta.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#ifdef LOGDS_PLAN_FALLBACK
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_general.hpp"
#endif
#include "logds/AGREE/computation_graph/operands/structures/layout.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_simd.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#ifdef LOGDS_PLAN_FALLBACK
namespace logds::AGREE { namespace { bool plan_args_run(std::string_view equation, const std::vector<coo::Arg>& args, NdVec& out); } }
#endif
namespace logds::AGREE {
static bool debug_plan() { static const bool on = std::getenv("LOGDS_DEBUG_PLAN") != nullptr; return on; }   // read once
namespace {
std::atomic<int> g_default{-1};                       // -1: not read yet
thread_local int t_override = -1;
logds::sync::Mutex g_smu; EinsumEngineStats g_stats;
int default_engine() {
    int d = g_default.load();
    if (d >= 0) return d;
    int v = 0;
    if (const char* e = std::getenv("LOGDS_EINSUM")) { EinsumEngine x; if (parse_einsum_engine(e, x)) v = static_cast<int>(x); }
    int exp = -1; g_default.compare_exchange_strong(exp, v);
    return g_default.load();
}
// Pre-decision memo (the meta-model that runs BEFORE any scan): the verdict "legacy" reached by the gate for a (equation, shapes, flagged mask) is remembered; the next calls of the same signature go straight to the
// legacy engine - no density count, no cost estimate - and every `memo_revalidate`-th call is judged afresh (density drifts: ReLU activations, pruning). It only ever changes speed, never the result.
logds::sync::Mutex g_mmu; std::unordered_map<std::uint64_t, int> g_memo;   // signature -> calls since the verdict
std::uint64_t memo_key(std::string_view eq, const std::vector<NdVec>& ops, std::uint32_t mask) {
    std::uint64_t h = std::hash<std::string_view>{}(eq) ^ (0x9e3779b97f4a7c15ull * (mask + 1));
    for (const NdVec& x : ops) { for (auto d : x.shape()) h = (h ^ static_cast<std::uint64_t>(d)) * 1099511628211ull; h = (h ^ 0xff) * 1099511628211ull; }
    return h;
}
bool memo_skip(std::uint64_t key, int every) {
    if (every <= 0) return false;
    logds::sync::Guard<logds::sync::Mutex> lk(g_mmu);
    auto it = g_memo.find(key); if (it == g_memo.end()) return false;
    if (++it->second >= every) { g_memo.erase(it); return false; }   // due: judge again
    return true;
}
void memo_put(std::uint64_t key) { logds::sync::Guard<logds::sync::Mutex> lk(g_mmu); if (g_memo.size() > 4096) g_memo.clear(); g_memo[key] = 0; }
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
}  // namespace

EinsumEngine einsum_engine() { return static_cast<EinsumEngine>(t_override >= 0 ? t_override : default_engine()); }
void set_einsum_engine(EinsumEngine e) { g_default.store(static_cast<int>(e)); }
const char* einsum_engine_name(EinsumEngine e) { return e == EinsumEngine::Auto ? "auto" : "legacy"; }
bool parse_einsum_engine(std::string_view s, EinsumEngine& e) {
    std::string t(s); std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return std::tolower(c); });
    if (t == "auto") { e = EinsumEngine::Auto; return true; }
    if (t == "legacy") { e = EinsumEngine::Legacy; return true; }
    return false;
}
EinsumEngineScope::EinsumEngineScope(EinsumEngine e) : prev_(t_override) { t_override = static_cast<int>(e); }
EinsumEngineScope::~EinsumEngineScope() { t_override = prev_; }
EinsumEngineParams& einsum_engine_params() { static EinsumEngineParams p; return p; }
EinsumEngineStats einsum_engine_stats() { logds::sync::Guard<logds::sync::Mutex> lk(g_smu); return g_stats; }
void reset_einsum_engine_stats() { { logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats = {}; } logds::sync::Guard<logds::sync::Mutex> lm(g_mmu); g_memo.clear(); }   // also forgets the pre-decision memo

bool einsum_auto_nd(std::string_view equation, const std::vector<NdVec>& ops, std::uint32_t mask, NdVec& out, std::uint32_t* legacy_mask, const std::vector<OperandCache*>* caches, EinsumDelivery* delivery) {
    const auto& P = einsum_engine_params();
    if (legacy_mask) *legacy_mask = mask;
    if (ops.empty() || ops.size() > static_cast<std::size_t>(csf::kMaxOps)) return false;
    const std::uint64_t mkey = memo_key(equation, ops, mask);
    if (memo_skip(mkey, P.memo_revalidate)) { if (legacy_mask) *legacy_mask = 0; logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.memo_hits++; return false; }
    coo::routes::DecisionSlot* slot = P.node_memo > 0 ? coo::routes::current_decision_slot() : nullptr;
    auto store = [&](coo::routes::Verdict v, std::uint32_t m, coo::routes::RouteKey r) { if (!slot) return; slot->key = mkey; slot->verdict = v; slot->cand_mask = m; slot->route = r; slot->age = 0; slot->decisions++; };
    bool replayed = false; std::uint32_t replay_mask = 0;
    if (slot && slot->verdict != coo::routes::Verdict::None && slot->key == mkey && slot->age < static_cast<std::uint32_t>(P.node_memo)) {   // the node's last decision holds for this query structure
        const coo::routes::Verdict v = slot->verdict; ++slot->age; ++slot->replays;
        if (v == coo::routes::Verdict::Dense) { if (legacy_mask) *legacy_mask = 0; logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.node_hits++; return false; }
        if (v == coo::routes::Verdict::Legacy) { if (legacy_mask) *legacy_mask = slot->cand_mask; logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.node_hits++; return false; }
        replayed = true; replay_mask = slot->cand_mask; if (v == coo::routes::Verdict::Routed) slot->replay = true;
        { logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.node_hits++; }
    }
    const auto t0 = clk::now();
    const std::uint64_t epoch = step_epoch();
    auto cache_of = [&](std::size_t k) -> OperandCache* { return caches && k < caches->size() ? (*caches)[k] : nullptr; };
    // an operand that holds NO dense array (OperandCache::resident: a Coo / Csf / RowSparse / Stream value, read through its pinned Coo): its numel is the shape's, it can only be used through its view
    auto resident = [&](std::size_t k) { OperandCache* c = cache_of(k); return c && c->resident && c->pinned; };
    auto numel_of = [&](std::size_t k) { return resident(k) ? cache_of(k)->pinned->numel() : ops[k].size(); };
    // the einsums sharing an operand run one after the other (the routes may re-sort a shared COO view in place); locks taken in address order
    std::vector<OperandCache*> locked;
    for (std::size_t k = 0; k < ops.size(); ++k) if (OperandCache* c = cache_of(k)) if (std::find(locked.begin(), locked.end(), c) == locked.end()) locked.push_back(c);
    std::sort(locked.begin(), locked.end());
    struct Unlock { std::vector<OperandCache*>& v; ~Unlock() { for (auto it = v.rbegin(); it != v.rend(); ++it) (*it)->mu.unlock(); } };
    for (OperandCache* c : locked) c->mu.lock();
    Unlock unlock{locked};
    // pass 1 (Highway count): which flagged operands are sparse enough to be worth a COO view
    std::vector<IntShape> shapes; std::vector<double> rho(ops.size(), 1.0); std::vector<bool> cand(ops.size(), false);
    std::size_t ncand = 0; std::uint32_t cmask = 0;
    if (replayed) for (std::size_t k = 0; k < ops.size() && k < 32; ++k) if (((replay_mask >> k) & 1u) || resident(k)) { cand[k] = true; ++ncand; cmask |= 1u << k; }   // the node's decision names the candidates: no count, no estimate, no gate
    if (!replayed) {
    for (std::size_t k = 0; k < ops.size(); ++k) {
        const NdVec& x = ops[k];
        shapes.push_back(x.shape());
        const bool may = k >= 32 || ((mask >> k) & 1u);
        const std::size_t n = numel_of(k);
        if (!resident(k) && (!may || n == 0 || n < P.min_numel)) continue;
        std::size_t nz;
        if (OperandCache* c = cache_of(k); c && c->pinned && c->pinned->numel() == n) { nz = c->pinned->nnz(); logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.pinned_hits++; }   // bound sparse input: its nnz is known
        else if (c && c->stats_epoch == epoch && c->n == n) { nz = c->nz; logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.count_hits++; }
        else { nz = coo::dense_simd::count_nonzero(x.values().data(), n); if (c) { c->stats_epoch = epoch; c->n = n; c->nz = nz; } }
        rho[k] = n ? static_cast<double>(nz) / static_cast<double>(n) : 0.0;   // an empty operand has density 0 (never NaN)
        if (!(rho[k] <= P.sparse_max_density)) continue;
        cand[k] = true; ++ncand;
    }
    for (std::size_t k = 0; k < ops.size() && k < 32; ++k) if (cand[k]) cmask |= 1u << k;
    if (legacy_mask) *legacy_mask = cmask;
    if (ncand == 0) { store(coo::routes::Verdict::Dense, 0, 0); memo_put(mkey); logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.fallback_dense++; g_stats.convert_ms += ms_since(t0); return false; }
    // economics, from the legacy cost model (header-only): too small to route, or the dense plan clearly beats every sparse plan -> do not convert
    try {
        const NdVec::EinsumCost c = NdVec::estimate_einsum_cost(equation, shapes, rho, cand, false);
        double sparse_ns = std::min(c.sparse_ns, c.factorised_ns);
        // the planner's building block for a pairwise sparse x dense contraction is MKL spmm (or a GEMM on the twin): it costs ~spmm_over_gemm x the dense GEMM work scaled by the density, plus the
        // conversion of the sparse operand (the legacy join estimate knows neither, so it declined sparse plans that are 10x faster than the dense GEMM)
        double ratio = P.gate_ratio;
        if (ops.size() == 2 && ncand == 1 && P.spmm_over_gemm > 0) for (std::size_t k = 0; k < ops.size(); ++k) if (cand[k]) {
            const double sp = P.spmm_over_gemm * rho[k] * c.dense_ns + (resident(k) ? 0.0 : P.convert_ns_per_elem * static_cast<double>(ops[k].size()));
            if (sp < sparse_ns) { sparse_ns = sp; ratio = std::max(ratio, 1.0); }   // a calibrated estimate (not the join model's guess): no extra margin in favour of the sparse plan
        }
        logds::sync::Guard<logds::sync::Mutex> lk(g_smu);
        bool meta_decided = false;   // the learned gate said Routes: the hand-set ratio below must not overrule it (it charged the conversion even to bound operands)
        if (P.meta_gate && gate_meta::tree_loaded()) {   // the learned gate decides every query, tiny ones included (its grid covers them); min_dense_work_ns is only the fallback of the hand gate
            gate_meta::Inputs in; in.rho = 0; in.rho_max = 0; in.rho_min = 1; int nf = 0;
            for (std::size_t k = 0; k < ops.size(); ++k) if (cand[k]) { in.rho += rho[k]; in.rho_max = std::max(in.rho_max, rho[k]); in.rho_min = std::min(in.rho_min, rho[k]); in.numel_flag += static_cast<double>(numel_of(k)); ++nf; }
            in.rho /= std::max(nf, 1); in.dense_ns = std::min(c.dense_ns, 1e299); in.sparse_ns = std::min(c.sparse_ns, 1e299); in.fact_ns = std::min(c.factorised_ns, 1e299); in.out_elems = c.out_elems; in.nops = static_cast<double>(ops.size()); in.bwd = coo::routes::current_default_phase() == 1 ? 1.0 : 0.0; for (std::size_t k = 0; k < ops.size(); ++k) if (cand[k]) if (OperandCache* c2 = cache_of(k); c2 && c2->pinned && c2->pinned->numel() == numel_of(k)) in.bound = 1.0;
            { std::vector<std::vector<std::int64_t>> sh; for (const auto& s2 : shapes) sh.emplace_back(s2.begin(), s2.end()); dense_fused::StarShape ss; const coo::Equation* Es = coo::compile_equation(equation); in.star = Es && dense_fused::parse_star(*Es, sh, ss); }
            double gmargin = 0; const gate_meta::C d = gate_meta::decide(in, &gmargin);
            static const bool dbg = std::getenv("LOGDS_DEBUG_GATE") != nullptr;   // read once, never on the decision path afterwards
            if (dbg) std::fprintf(stderr, "gate: %.*s rho=%.4g numel=%.3g dense_ms=%.4g sparse_ms=%.4g fact_ms=%.4g out=%.3g nops=%g bwd=%g bound=%g star=%d -> %s (margin %.3g)\n", static_cast<int>(equation.size()), equation.data(), in.rho, in.numel_flag, in.dense_ns * 1e-6, in.sparse_ns * 1e-6, in.fact_ns * 1e-6, in.out_elems, in.nops, in.bwd, in.bound, in.star ? 1 : 0, d == gate_meta::C::Dense ? "DENSE" : d == gate_meta::C::Legacy ? "LEGACY" : "ROUTES", gmargin);
            if (d == gate_meta::C::Dense) { store(coo::routes::Verdict::Dense, 0, 0); g_stats.gated_dense++; g_stats.convert_ms += ms_since(t0); if (legacy_mask) *legacy_mask = 0; memo_put(mkey); return false; }
            if (d == gate_meta::C::Legacy) { store(coo::routes::Verdict::Legacy, cmask, 0); g_stats.gated_legacy++; g_stats.convert_ms += ms_since(t0); return false; }   // legacy_mask keeps the candidates: the library engine plans its own sparse/dense mixture
            meta_decided = true;
        } else
        if (c.dense_ns < P.min_dense_work_ns && sparse_ns < P.min_dense_work_ns) { store(coo::routes::Verdict::Dense, 0, 0); g_stats.gated_tiny++; if (legacy_mask) *legacy_mask = 0; memo_put(mkey); return false; }
        if (!meta_decided && c.dense_ns <= ratio * sparse_ns) { store(coo::routes::Verdict::Dense, 0, 0); g_stats.gated_dense++; g_stats.convert_ms += ms_since(t0); if (legacy_mask) *legacy_mask = 0; memo_put(mkey); return false; }
    } catch (const std::exception&) {}
    }   // !replayed
    // pass 2: convert the candidates (the counted nnz is reused: two passes over a dense operand in all)
    std::vector<coo::Coo> store_coo; store_coo.reserve(ops.size());
    // a replayed decision whose route reads dense buffers only (dfused.star.dense ...): the operands stay dense, nothing is converted to COO (the conversion of the sparse-ish parameters was most of the call)
    bool keep_dense = false;
    if (replayed && slot->verdict == coo::routes::Verdict::Routed) if (const coo::routes::Route* rr = coo::routes::find_route_by_id(coo::routes::key_id(slot->route))) keep_dense = rr->dense_args;
    std::vector<coo::Arg> args(ops.size());
    for (std::size_t k = 0; k < ops.size(); ++k) {
        const NdVec& x = ops[k];
        coo::Dims dims(x.shape().begin(), x.shape().end());
        const bool res = resident(k);
        args[k].dense = res ? nullptr : x.values().data(); args[k].dense_dims = dims;
        if (!cand[k] || (keep_dense && !res)) continue;
        const float* v = res ? nullptr : x.values().data();   // a resident operand has no dense twin: a route that wants dense operands builds the image itself (kernel_support.cpp)
        const coo::Coo* view = nullptr;
        if (OperandCache* c = cache_of(k); c && c->pinned && c->pinned->numel() == numel_of(k)) view = c->pinned.get();   // bound / resident sparse value: used as it is
        else if (OperandCache* c = cache_of(k); c && c->coo && c->coo_epoch == epoch && c->coo->numel() == x.size()) { view = c->coo.get(); logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.view_hits++; }
        else {
            const std::size_t nz = static_cast<std::size_t>(rho[k] * static_cast<double>(x.size()) + 0.5);   // (a replayed decision has no count: from_dense counts itself)
            if (c) { c->coo = std::make_shared<coo::Coo>(replayed ? coo::Coo::from_dense(v, dims) : coo::Coo::from_dense_counted(v, dims, nz)); c->coo_epoch = epoch; view = c->coo.get(); }
            else { store_coo.push_back(replayed ? coo::Coo::from_dense(v, dims) : coo::Coo::from_dense_counted(v, dims, nz)); view = &store_coo.back(); }
        }
        args[k].dense = nullptr; args[k].dense_dims.clear(); args[k].sparse = view; args[k].twin = v;   // the tape's dense buffer doubles as the twin: routes that want dense operands use it for free
    }
    const double conv = ms_since(t0);
    const auto t1 = clk::now();
    try {
        if (slot) { slot->out = coo::routes::Verdict::None; slot->out_route = 0; }
        if (replayed && slot->verdict == coo::routes::Verdict::Planner) {
#ifdef LOGDS_PLAN_FALLBACK
            if (!plan_args_run(equation, args, out))
#endif
            { coo::AutoOptions o; o.routes = false; out = coo::einsum_auto_dense(equation, args, nullptr, o); } }   // the node's decision was the default planner: no registry decision
        else {
            bool delivered = false, ri_planner_first = false; std::uint64_t ri_qkey = 0; coo::routes::RouteKey ri_route = 0;
            if (delivery && (delivery->allowed & kAnySparse) && !(replayed && slot->verdict == coo::routes::Verdict::Planner))
                if (const coo::Equation* Ec = coo::compile_equation(equation); Ec && Ec->valid) {
                    // the registry prices every route in its native format (dense GEMM, Coo join, RowSparse chain ...) and the cheapest one wins; a native format the consumers cannot read is converted
                    coo::routes::Output ro; coo::routes::Request rq; rq.want = coo::routes::Format::Any; coo::routes::RouteInfo ri;
                    if (coo::routes::run_routed(*Ec, args, rq, ro, &ri)) {
                        using F = coo::routes::Format; const std::uint32_t al = delivery->allowed;
                        if (ro.format == F::RowSparse && !(al & layout_bit(Layout::RowSparse))) ro.convert((al & layout_bit(Layout::Coo)) ? F::Coo : F::Dense);
                        if (ro.format == F::Coo && !(al & (layout_bit(Layout::Coo) | layout_bit(Layout::Csf)))) ro.convert(F::Dense);
                        delivery->format = ro.format;
                        if (ro.format == F::Dense) out = NdVec(IntShape(ro.dims.begin(), ro.dims.end()), std::move(ro.dense));
                        else if (ro.format == F::Coo) delivery->coo = std::move(ro.coo);
                        else delivery->rows = std::move(ro.rs);
                        delivered = true;
                    } else if (ri.route != 0) { ri_planner_first = true; ri_qkey = ri.qkey; ri_route = ri.route; }
                }
            if (!delivered && delivery && (delivery->allowed & kAnySparse) && ri_planner_first) {
                // the registry ranked the planner first: run it WITHOUT asking the registry again, and feed its measured time back
                const auto t0 = clk::now(); coo::AutoOptions o; o.routes = false; coo::PlanInfo pinfo;
#ifdef LOGDS_PLAN_FALLBACK
                if (!plan_args_run(equation, args, out))
#endif
                out = coo::einsum_auto_dense(equation, args, debug_plan() ? &pinfo : nullptr, o);
                coo::routes::record(ri_qkey, ri_route, ms_since(t0));
                if (debug_plan()) std::fprintf(stderr, "planner: %.*s strategy=%s est_sparse=%.3gms est_dense=%.3gms ran=%.3gms (registry predicted %.3gms) why=%s\n", static_cast<int>(equation.size()), equation.data(), coo::strategy_name(pinfo.strategy), pinfo.est_sparse_ns * 1e-6, pinfo.est_dense_ns * 1e-6, ms_since(t0), 0.0, pinfo.why.c_str());
                delivered = true;
            }
            if (!delivered) out = coo::einsum_auto_dense(equation, args);
        }
        if (slot && !(replayed && slot->verdict == coo::routes::Verdict::Planner)) {
            constexpr std::uint64_t kDfstar = coo::routes::alg_id("dfused.star.dense");
            if (slot->out == coo::routes::Verdict::Routed && coo::routes::key_id(slot->out_route) == kDfstar) store(coo::routes::Verdict::Dense, 0, 0);   // the same fused dense kernels, through the engine's dense path: forward and gradient einsums of a step share the operands' row sums (share_rowsums) instead of recomputing them
            else if (slot->out == coo::routes::Verdict::Routed) { if (!(replayed && slot->verdict == coo::routes::Verdict::Routed && slot->route == slot->out_route)) store(coo::routes::Verdict::Routed, cmask, slot->out_route); }
            else if (slot->out == coo::routes::Verdict::Planner) store(coo::routes::Verdict::Planner, cmask, 0);
            else slot->verdict = coo::routes::Verdict::None;
        }
    } catch (const std::exception&) {
        logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.fallback_other++; g_stats.convert_ms += conv; return false;
    }
    const double run = ms_since(t1);
    logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.auto_used++; g_stats.convert_ms += conv; g_stats.auto_ms += run;
    return true;
}
namespace {
// The row sums of operand `x` (sum over its last axis, `rows` x `n`), computed once per step and kept in the tensor's cache; without a cache they are computed into `own`.
const float* cached_rowsums(const NdVec& x, std::size_t rows, std::size_t n, OperandCache* c, std::shared_ptr<std::vector<float>>& hold) {
    if (c) {
        logds::sync::Guard<logds::sync::Mutex> lk(c->mu); const std::uint64_t epoch = step_epoch();
        if (c->rs && c->rs_epoch == epoch && c->rs_rows == rows && c->rs_n == n) { hold = c->rs; return hold->data(); }
        auto v = std::make_shared<std::vector<float>>(rows);
        dense_fused::row_sums(x.values().data(), rows, n, v->data());
        c->rs = v; c->rs_epoch = epoch; c->rs_rows = rows; c->rs_n = n; hold = v; return v->data();
    }
    hold = std::make_shared<std::vector<float>>(rows);
    dense_fused::row_sums(x.values().data(), rows, n, hold->data()); return hold->data();
}
bool dense_fused_run(std::string_view equation, const std::vector<NdVec>& ops, NdVec& out, const std::vector<OperandCache*>* caches) {
    if (!einsum_engine_params().dense_fused || ops.size() < 2 || ops.size() > 5) return false;
    std::vector<std::vector<std::int64_t>> shapes; const float* p[5];
    for (std::size_t i = 0; i < ops.size(); ++i) { shapes.emplace_back(ops[i].shape().begin(), ops[i].shape().end()); p[i] = ops[i].values().data(); }
    const coo::Equation* Eq = coo::compile_equation(equation); if (!Eq) return false;
    dense_fused::Kernel k = dense_fused::Kernel::None; std::vector<std::int64_t> os;
    if (!dense_fused::plan(*Eq, shapes, k, os) || k == dense_fused::Kernel::None) return false;
    out = NdVec::uninitialised(IntShape(os.begin(), os.end()));
    auto cache_of = [&](std::size_t i) -> OperandCache* { return caches && i < caches->size() ? (*caches)[i] : nullptr; };
    bool shared = false;
    if (einsum_engine_params().share_rowsums && caches) {
        std::shared_ptr<std::vector<float>> hold[4]; const float* rs[4];
        if (k == dense_fused::Kernel::StarBwd) {
            dense_fused::StarBwdShape bs;
            if (dense_fused::parse_star_bwd(*Eq, shapes, bs)) {
                for (int j = 0; j < bs.m; ++j) rs[j] = cached_rowsums(ops[static_cast<std::size_t>(j) + 1], bs.S * bs.B, bs.n[j], cache_of(static_cast<std::size_t>(j) + 1), hold[j]);
                dense_fused::star_bwd_from_rowsums(bs, p[0], rs, p[bs.m + 1], out.values().data_for_overwrite()); shared = true;
            }
        } else if (k == dense_fused::Kernel::StarFused || k == dense_fused::Kernel::StarPresum) {
            dense_fused::StarShape ss;
            if (dense_fused::parse_star(*Eq, shapes, ss) && ss.S) {
                for (int j = 0; j < ss.k; ++j) rs[j] = cached_rowsums(ops[static_cast<std::size_t>(j)], ss.S * ss.B, ss.n[j], cache_of(static_cast<std::size_t>(j)), hold[j]);
                dense_fused::star_from_rowsums(ss, rs, out.values().data_for_overwrite()); shared = true;
            }
        }
    }
    if (!shared) dense_fused::run_into(k, *Eq, shapes, p, out.values().data_for_overwrite());
    logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.dense_fused++;
    return true;
}
#ifdef LOGDS_PLAN_FALLBACK
// LOGDS_PLAN_FALLBACK (CMake option, off by default): the fallbacks of the engine (the fused star / library path, the default planner replay and "planner ranked first", more operands than the sparse machinery
// handles, the candidate-mask path) are replaced by the generalised plan (plan.general: every policy of the dense program priced by the generic cost, with the registered routes as Kernel steps for a pair
// that has a sparse operand or that a route runs cheaper than the plan's own step). A query the plan declines (more operands than it holds, diagonals ...) falls through to the old path.
bool plan_args_run(std::string_view equation, const std::vector<coo::Arg>& args, NdVec& out) {
    const coo::Equation* Eq = coo::compile_equation(equation); if (!Eq || !Eq->valid || args.empty()) return false;
    coo::routes::Output r;
    auto& opt = coo::routes::plan::ProgramEnv::get().opt; const bool was = opt.kernels; opt.kernels = true;   // the plan may use ANY registered kernel for a pair / the chain3 triple when the route ranking prices it below its own steps
    bool ok = false; try { ok = coo::routes::plan::GeneralPlan::run(*Eq, args, r); } catch (const std::exception&) { ok = false; }
    opt.kernels = was;
    if (!ok) return false;
    if (r.format != coo::routes::Format::Dense) r.convert(coo::routes::Format::Dense);
    out = NdVec::uninitialised(IntShape(r.dims.begin(), r.dims.end()));
    if (static_cast<std::size_t>(out.size()) != r.dense.size()) return false;
    std::memcpy(out.values().data_for_overwrite(), r.dense.data(), r.dense.size() * sizeof(float)); return true;
}
// dense operands; bit k of `mask` = the caller judged operand k sparse-able (the legacy engine's candidate mask): it gets a COO view with its dense array as twin
bool plan_fallback_run(std::string_view equation, const std::vector<NdVec>& ops, std::uint32_t mask, NdVec& out) {
    if (ops.empty() || ops.size() > 32) return false;
    std::vector<coo::Coo> views; views.reserve(ops.size());
    std::vector<coo::Arg> args; args.reserve(ops.size());
    for (std::size_t k = 0; k < ops.size(); ++k) {
        const NdVec& o = ops[k]; if (!o.values().data()) return false;
        coo::Arg a; a.dense_dims.assign(o.shape().begin(), o.shape().end());
        if ((mask >> k) & 1u) { views.push_back(coo::Coo::from_dense(o.values().data(), a.dense_dims)); a.sparse = &views.back(); a.twin = o.values().data(); }
        else a.dense = o.values().data();
        args.push_back(std::move(a));
    }
    return plan_args_run(equation, args, out);
}
#endif
}  // namespace
NdVec einsum_engine_run(std::string_view equation, const std::vector<NdVec>& operands, std::uint32_t mask, const std::vector<OperandCache*>* caches, EinsumDelivery* delivery) {
    // operands that hold no dense array (resident sparse values): only the Auto engine can read them through their views; when it declines (its cost model picked a dense route, the query is
    // too small, ...) or another engine runs, they are densified HERE, once (counted in layout_stats().densified) - the cost-based densification
    std::vector<NdVec> dense_copy; const std::vector<NdVec>* ops = &operands;
    auto densify_resident = [&]() {
        if (ops != &operands) return;
        dense_copy = operands;
        for (std::size_t k = 0; k < operands.size(); ++k) {
            OperandCache* c = caches && k < caches->size() ? (*caches)[k] : nullptr;
            if (!(c && c->resident && c->pinned)) continue;
            NdVec d = NdVec::uninitialised(operands[k].shape());
            c->pinned->to_dense(d.values().data());
            layout_stats().densified.fetch_add(1, std::memory_order_relaxed); layout_stats().densified_elems.fetch_add(c->pinned->numel(), std::memory_order_relaxed);
            dense_copy[k] = std::move(d);
        }
        ops = &dense_copy;
    };
    bool any_resident = false;
    if (caches) for (OperandCache* c : *caches) any_resident = any_resident || (c && c->resident && c->pinned);
    // more operands than the sparse machinery handles (csf::kMaxOps, the same cap the JIT keeps when it merges einsums): no decision, the library (NdVec::einsum, dense plan) runs
    if (operands.size() > static_cast<std::size_t>(csf::kMaxOps)) {
        if (any_resident) densify_resident();
#ifdef LOGDS_PLAN_FALLBACK
        { NdVec po; if (plan_fallback_run(equation, *ops, mask, po)) return po; }
#endif
        return NdVec::einsum(equation, *ops, mask);
    }
    if (einsum_engine() == EinsumEngine::Auto) {
        { logds::sync::Guard<logds::sync::Mutex> lk(g_smu); g_stats.calls++; }
        NdVec out; std::uint32_t lm = mask;
        if (einsum_auto_nd(equation, operands, mask, out, &lm, caches, delivery)) return out;
        if (any_resident) densify_resident();
#ifdef LOGDS_PLAN_FALLBACK
        if (plan_fallback_run(equation, *ops, lm, out)) return out;   // lm == 0: dense operands; else the candidate mask's operands as COO views
#endif
        if (lm == 0 && dense_fused_run(equation, *ops, out, caches)) return out;   // the operands are dense: fused star kernels (backends/dense_fused.hpp) before the library path
        return NdVec::einsum(equation, *ops, lm);   // declined: the legacy engine, without re-scanning the operands the gate already judged
    }
    if (any_resident) densify_resident();
    return NdVec::einsum(equation, *ops, mask);
}

namespace {
// keeps the operands (shared buffers, pinned views) and the Args that point into them alive as long as a cursor over them exists
struct StreamHold { std::string eq; std::vector<NdVec> ops; std::vector<std::shared_ptr<coo::Coo>> views; std::vector<coo::Arg> args; };
class HoldCursor final : public coo::Cursor {
public:
    HoldCursor(std::shared_ptr<StreamHold> h, std::unique_ptr<coo::Cursor> in) : h_(std::move(h)), in_(std::move(in)) { dims = in_->dims; sorted = in_->sorted; unique = in_->unique; }
    bool next(coo::Batch& b) override { const bool r = in_->next(b); cells = in_->cells; peak_batch_cells = in_->peak_batch_cells; sorted = in_->sorted; unique = in_->unique; return r; }
private:
    std::shared_ptr<StreamHold> h_; std::unique_ptr<coo::Cursor> in_;
};
}  // namespace

std::shared_ptr<StreamSource> einsum_engine_stream(std::string_view equation, const std::vector<NdVec>& operands, const std::vector<OperandCache*>* caches, const coo::Dims& out_dims, std::size_t batch) {
    if (operands.empty() || operands.size() > static_cast<std::size_t>(csf::kMaxOps)) return nullptr;
    auto h = std::make_shared<StreamHold>(); h->eq = std::string(equation); h->ops = operands; h->args.resize(operands.size());
    bool any_sparse = false;
    for (std::size_t k = 0; k < operands.size(); ++k) {
        OperandCache* c = caches && k < caches->size() ? (*caches)[k] : nullptr;
        const bool res = c && c->resident && c->pinned;
        coo::Dims dims(operands[k].shape().begin(), operands[k].shape().end());
        coo::Arg& a = h->args[k];
        if (c && c->pinned && (res || c->pinned->numel() == h->ops[k].size())) {   // a resident value, or a bound sparse input: its view as it is
            h->views.push_back(c->pinned); a.sparse = c->pinned.get(); if (!res) a.twin = h->ops[k].values().data(); any_sparse = true;
        } else if (res) return nullptr;
        else { a.dense = h->ops[k].values().data(); a.dense_dims = dims; }
    }
    if (!any_sparse) return nullptr;   // an all-dense query is a dense route's job: streaming its result would only add an extraction pass
    auto src = std::make_shared<StreamSource>();
    src->dims = out_dims; src->sorted = false;
    coo::StreamOptions so; so.batch_cells = batch;
    src->open = [h, so] { return std::unique_ptr<coo::Cursor>(new HoldCursor(h, coo::einsum_auto_stream(h->eq, h->args, coo::AutoOptions{}, so))); };
    return src;
}
}  // namespace logds::AGREE
