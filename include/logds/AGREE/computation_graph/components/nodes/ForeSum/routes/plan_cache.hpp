// plan_cache.hpp - the plan CACHE per query signature and the composition of the five stages WITH it (nothing registered; no route and no decision changes).
//
// The signature is NUMERIC: two independent 64-bit mixes (a 128-bit key, as the gate mask) over the compiled equation (rank, label ids, output), the extent of every axis, how every operand is held, the plan options and
// the cost-environment version. A hit costs the hash of those few integers and one array probe: no string, no lock, no allocation, no reference count. A declined query is cached too (a null plan).
// The cache is per thread (the auto nodes run sequentially), direct-mapped with a small associativity; a miss builds the plan once (Decompose, Order) and stores it.
#pragma once
#include <memory>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_program.hpp"

namespace logds::AGREE::coo::routes::plan {

struct Signature {
    std::uint64_t h1 = 0, h2 = 0;
    bool operator==(const Signature&) const = default;
};
// a query's signature; `tag` separates algorithms / policies that share a cache type
inline Signature signature(const Ctx& c, std::uint32_t option_bits, std::uint32_t env_version, std::uint32_t tag) {
    auto mix1 = [](std::uint64_t h, std::uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); return h; };
    auto mix2 = [](std::uint64_t h, std::uint64_t v) { h ^= v; h *= 0x100000001b3ULL; h ^= h >> 29; return h; };
    Signature s; s.h1 = 0xcbf29ce484222325ULL; s.h2 = 0x84222325cbf29ce4ULL;
    auto put = [&](std::uint64_t v) { s.h1 = mix1(s.h1, v); s.h2 = mix2(s.h2, v); };
    const Equation& E = *c.E;
    put(tag); put(option_bits); put(env_version); put(E.nin); put(E.nout);
    for (std::size_t k = 0; k < E.nin; ++k) {
        put(E.rank[k]); put(static_cast<std::uint64_t>(c.layout[k]) | (c.dense_ok[k] ? 16u : 0u));
        for (std::size_t a = 0; a < E.rank[k]; ++a) put(E.lab[k][a]);
        const Arg& x = (*c.args)[k]; const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims;
        for (std::size_t a = 0; a < d.size(); ++a) put(static_cast<std::uint64_t>(d[a]));
        put((x.ones ? 1u : 0u) | (x.derived ? 2u : 0u) | (x.nc_sparse ? 4u : 0u));
    }
    for (int i = 0; i < E.nout; ++i) put(E.out[static_cast<std::size_t>(i)]);
    return s;
}

template <class P, std::size_t N = 64> struct PlanCache {
    struct Entry { Signature sig; std::unique_ptr<P> plan; bool valid = false; };
    std::array<Entry, N> e{};
    std::uint64_t hits = 0, misses = 0;
    // nullptr: not cached; otherwise the entry (its plan may be null: the query was declined)
    const Entry* find(const Signature& s) {
        const Entry& x = e[static_cast<std::size_t>(s.h1 % N)];
        if (x.valid && x.sig == s) { ++hits; return &x; }
        ++misses; return nullptr;
    }
    const P* insert(const Signature& s, std::unique_ptr<P> p) { Entry& x = e[static_cast<std::size_t>(s.h1 % N)]; x.sig = s; x.plan = std::move(p); x.valid = true; return x.plan.get(); }
    void clear() { for (Entry& x : e) { x.plan.reset(); x.valid = false; } hits = misses = 0; }
};

// The composition with the cache: an `Algorithm` whose plan is built once per signature and then only executed. `Tag` separates the signatures of different instances in one cache type (they have their own cache anyway).
// Cost is the analytic cost of the PLAN under the environment (HwFeatures + CostCoeffs): the query descriptors, the einsum structure and the hardware numbers are its only inputs.
template <class Traits, class Decompose, class Order, class Kernels, class Emit, class P = Program, std::uint32_t Tag = 0>
struct PlannedCached : Traits {
    static_assert(DecomposeStage<Decompose, P> && OrderStage<Order, P> && KernelStage<Kernels, P> && EmitStage<Emit, P>);
    using plan_type = P;
    static PlanCache<P>& cache() { thread_local PlanCache<P> c; return c; }
    // the plan of a query (built and cached on a miss); nullptr = declined
    static const P* plan_for(const Ctx& c) {
        const CostEnv& env = ProgramEnv::get();
        const Signature s = signature(c, env.opt.bits(), env.version, Tag);
        PlanCache<P>& ch = cache();
        if (const auto* hit = ch.find(s)) return hit->plan.get();
        auto q = std::make_unique<P>(); q->clear();
        const bool ok = Decompose::decompose(c, *q) && Order::order(c, *q);
        return ch.insert(s, ok ? std::move(q) : nullptr);
    }
    static double estimate(const Equation& E, const std::vector<Arg>& a) {
        Ctx c; if (!Ctx::make(E, a, c)) return std::numeric_limits<double>::infinity();
        const P* p = plan_for(c); return p ? ProgramCost::of(*p, c, ProgramEnv::get()) : std::numeric_limits<double>::infinity();
    }
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) {
        if (!std::isfinite(estimate(E, a))) return false;
        header_features(E, a, f); return true;
    }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) {
        Ctx c; if (!Ctx::make(E, a, c)) return false;
        const P* p = plan_for(c); if (!p) return false;
        {   // the arena (intermediates and the result) must fit the budget: OutOfBudget, never a SIGKILL. The message string is built only on failure.
            unsigned long long held = 0; for (std::size_t k = 0; k < c.nin; ++k) if (a[k].sparse) held += a[k].sparse->bytes();
            const unsigned long long need = logds::AGREE::memory::dense_bytes(p->ws_floats);
            if (!logds::AGREE::memory::fits(need, held)) logds::AGREE::memory::require(need, held, std::string(Traits::name));
        }
        thread_local std::vector<float> arena; if (arena.size() < p->ws_floats) arena.resize(p->ws_floats);
        Workspace w; w.arena = arena.data(); w.p_nin = c.nin;
        for (std::size_t k = 0; k < c.nin; ++k) w.in[k] = a[k].dense ? a[k].dense : a[k].twin;
        for (int i = 0; i < p->nsteps; ++i) if (!Kernels::run_step(c, *p, i, w)) return false;
        return Emit::emit(c, *p, w, o);
    }
};

}  // namespace logds::AGREE::coo::routes::plan
