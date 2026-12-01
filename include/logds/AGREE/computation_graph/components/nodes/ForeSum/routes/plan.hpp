// plan.hpp - an einsum plan as five compile-time stages (P0 of the generalised fallback; nothing here is registered, no route and no decision changes).
//
// Every way of running a query that is not "one specialised kernel" has the same five parts:
//   1. Cost       : a number (ns) from the query's descriptors; +inf = not applicable. The analytic heuristic; the learned models take it as a feature (hw.py will provide its coefficients).
//   2. Decompose  : the query as a list of steps (a fixed-capacity POD, no allocation): private-label reduce, n-way Hadamard, pairwise product, one n-ary star kernel, a join ...
//   3. Order      : which slot holds what: arena offsets with liveness, in-place or new intermediate, the layout of every slot.
//   4. Kernels    : how one step runs (a switch over the closed enum StepKind: different steps of one plan may use different strategies).
//   5. Emit       : the result in the delivered format.
// A stage is a stateless type with static functions (or any type with the same functions): the composition is resolved at compile time and inlined, so a planned algorithm costs what its stages cost
// and nothing for the framework. `PlannedAlgorithm` composes five stages and a traits struct (the metadata of algorithm.hpp) into a type that satisfies `Algorithm`, i.e. into a route.
//
// Identity is a number: labels are the ids of coo::Equation, layouts and step kinds are enum classes, no string is built or compared. The per-query descriptors (`Ctx`) are computed ONCE per decision
// from the compiled equation and the operand headers and read by every stage.
#pragma once
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"

namespace logds::AGREE::coo::routes::plan {

inline constexpr int kMaxSteps = 24, kMaxSlots = 32, kMaxStepIn = kEqMaxOps;   // the capacities of the tape (compiled/tape.hpp); a step reads up to 8 slots (the n-ary star kernel)

// how a tensor is held; a slot carries one, so intermediate and result formats are part of the plan
enum class Layout : std::uint8_t { Dense, Coo, Csf, RowSparse, Stream };
// the closed set of step strategies; `Naive` is the reference loop nest (tests, the last resort), the others are the kernels the fallbacks use
enum class StepKind : std::uint8_t { Naive, RowReduce, Hadamard, Strided, TilePack, Gemm, SpMM, SparseJoin, FusedStar, Kernel };   // Kernel: a registered route (any kernel of the registry) merges two operands into one dense intermediate

// The descriptors of ONE query, computed once per decision. The numbers are those of header_features (dflops = product of the label extents, ...).
struct Ctx {
    const Equation* E = nullptr;
    const std::vector<Arg>* args = nullptr;
    std::uint8_t nin = 0, nlab = 0;
    std::array<double, kEqMaxLabels> ext{};   // extent of every label (max over the operands that carry it); 0 = none
    std::array<Layout, kEqMaxOps> layout{};   // how every operand is held
    std::array<bool, kEqMaxOps> dense_ok{};   // the operand can be read as a dense row-major buffer (a dense one, or a sparse one that comes with its twin)
    double dflops = 1, anumel = 0, out_cells = 1;
    bool summed = false;                      // some label is not kept
    // false: the query cannot be described (invalid equation, fewer arguments than operands, an output label without extent)
    static bool make(const Equation& E, const std::vector<Arg>& args, Ctx& c) {
        if (!E.valid || args.size() < E.nin) return false;
        c = Ctx{}; c.E = &E; c.args = &args; c.nin = E.nin; c.nlab = E.nlab;
        const int nl = std::min<int>(E.nlab, kEqMaxLabels);
        for (std::size_t k = 0; k < E.nin; ++k) {
            const Arg& x = args[k];
            c.layout[k] = (x.sparse || x.nc_sparse) ? Layout::Coo : Layout::Dense;
            c.dense_ok[k] = x.dense != nullptr || x.twin != nullptr;
            if (!x.sparse && !x.dense && !x.twin) return false;   // an operand with no storage at all
            const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims; double nn = 1;
            for (std::size_t a = 0; a < d.size() && a < E.rank[k]; ++a) {
                const int l = E.lab[k][a]; const double e = static_cast<double>(d[a]);
                if (l < nl && e > c.ext[static_cast<std::size_t>(l)]) c.ext[static_cast<std::size_t>(l)] = e;
                nn *= e;
            }
            c.anumel += nn;
        }
        for (int l = 0; l < nl; ++l) if (c.ext[static_cast<std::size_t>(l)] > 0) { c.dflops *= c.ext[static_cast<std::size_t>(l)]; if (E.kept(l)) c.out_cells *= c.ext[static_cast<std::size_t>(l)]; else c.summed = true; }
        for (int i = 0; i < E.nout; ++i) if (c.ext[E.out[static_cast<std::size_t>(i)]] <= 0) return false;
        return true;
    }
};

struct Slot {
    Layout layout = Layout::Dense;
    std::uint8_t rank = 0;
    bool inplace = false;                       // written over the input it replaces (set by the Order stage)
    std::int64_t numel = 0;
    std::size_t off = 0;                        // intermediate slots: offset (floats) in the arena
    std::array<std::int64_t, kEqMaxRank> dim{};
};
struct Step {
    StepKind kind = StepKind::Naive;
    std::uint8_t nin = 0;
    std::array<std::int8_t, kMaxStepIn> in = [] { std::array<std::int8_t, kMaxStepIn> a{}; a.fill(-1); return a; }();   // slot ids; slots < nin are the operands
    std::int8_t out = -1;
    std::uint16_t payload = 0;                  // index into the algorithm's own payload tables (a join plan, slab bounds); 0 when unused
};
struct NoPayload {};
// A plan: fixed capacity, no allocation. `Payloads` is the algorithm's own per-kind data (e.g. a JoinPlan for SparseJoin steps); algorithms without any pay nothing for it.
template <class Payloads = NoPayload> struct BasicPlan {
    std::uint8_t nsteps = 0, nslots = 0;
    std::int8_t result = -1;                    // the slot that holds the result
    std::size_t ws_floats = 0;                  // arena size (intermediates and the result)
    std::array<Step, kMaxSteps> steps{};
    std::array<Slot, kMaxSlots> slots{};
    [[no_unique_address]] Payloads pay{};
    void clear() { nsteps = 0; nslots = 0; result = -1; ws_floats = 0; }
    // append a slot / a step; false when the capacity is exceeded
    int add_slot(const Slot& s) { if (nslots >= kMaxSlots) return -1; slots[nslots] = s; return nslots++; }
    bool add_step(const Step& s) { if (nsteps >= kMaxSteps) return false; steps[nsteps++] = s; return true; }
};
using Plan = BasicPlan<>;

// The memory of a run: the arena of the intermediates and the dense read pointers of the operands (nullptr when an operand is not readable as dense).
struct Workspace {
    float* arena = nullptr;
    std::array<const float*, kEqMaxOps> in{};
    std::uint8_t p_nin = 0;   // slots below this are the operands
    template <class P> const float* read(const P& p, int s) const { return s < p_nin ? in[static_cast<std::size_t>(s)] : arena + p.slots[static_cast<std::size_t>(s)].off; }
    template <class P> float* write(const P& p, int s) const { return arena + p.slots[static_cast<std::size_t>(s)].off; }   // intermediates and the result only
};

// ---- the stage concepts ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
template <class S> concept CostStage = requires(const Ctx& c) { { S::cost(c) } -> std::convertible_to<double>; };
template <class S, class P> concept DecomposeStage = requires(const Ctx& c, P& p) { { S::decompose(c, p) } -> std::same_as<bool>; };
template <class S, class P> concept OrderStage = requires(const Ctx& c, P& p) { { S::order(c, p) } -> std::same_as<bool>; };
template <class S, class P> concept KernelStage = requires(const Ctx& c, const P& p, const Workspace& w) { { S::run_step(c, p, 0, w) } -> std::same_as<bool>; };
template <class S, class P> concept EmitStage = requires(const Ctx& c, const P& p, const Workspace& w, Output& o) { { S::emit(c, p, w, o) } -> std::same_as<bool>; };

// ---- default stages --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// Order: every intermediate and the result get their own arena range, in slot order (no reuse yet: liveness-based reuse is a better Order stage, not a change of the framework).
struct BumpOrder {
    template <class P> static bool order(const Ctx& c, P& p) {
        std::size_t off = 0;
        for (int s = c.nin; s < p.nslots; ++s) {
            Slot& sl = p.slots[static_cast<std::size_t>(s)];
            if (sl.layout != Layout::Dense) return false;   // the bump order places dense slots only
            sl.off = off; off += static_cast<std::size_t>(sl.numel);
        }
        p.ws_floats = off;
        return true;
    }
};
// Emit: the result slot as a dense output.
struct DenseEmit {
    template <class P> static bool emit(const Ctx& c, const P& p, const Workspace& w, Output& o) {
        if (p.result < 0 || p.result >= p.nslots) return false;
        const Slot& sl = p.slots[static_cast<std::size_t>(p.result)];
        if (sl.layout != Layout::Dense) return false;
        o.format = Format::Dense; o.dims.assign(sl.dim.begin(), sl.dim.begin() + sl.rank);
        o.dense = FloatBuf::uninitialised(static_cast<std::size_t>(sl.numel));
        const float* src = p.result < static_cast<int>(c.nin) ? w.in[static_cast<std::size_t>(p.result)] : w.arena + sl.off;
        if (!src) return false;
        std::copy(src, src + sl.numel, o.dense.data());
        return true;
    }
};

// ---- the composition -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// Traits: the metadata of algorithm.hpp (name, family, summary, inputs, phase, native, automatic, ..., witness). The result is an `Algorithm`.
template <class Traits, class Cost, class Decompose, class Order, class Kernels, class Emit, class P = Plan>
struct PlannedAlgorithm : Traits {
    static_assert(CostStage<Cost>, "Cost: static double cost(const Ctx&)");
    static_assert(DecomposeStage<Decompose, P>, "Decompose: static bool decompose(const Ctx&, Plan&)");
    static_assert(OrderStage<Order, P>, "Order: static bool order(const Ctx&, Plan&)");
    static_assert(KernelStage<Kernels, P>, "Kernels: static bool run_step(const Ctx&, const Plan&, int step, const Workspace&)");
    static_assert(EmitStage<Emit, P>, "Emit: static bool emit(const Ctx&, const Plan&, const Workspace&, Output&)");
    using plan_type = P;

    // the analytic estimate (ns) of the query; +inf when the algorithm does not apply
    static double estimate(const Equation& E, const std::vector<Arg>& a) {
        Ctx c; if (!Ctx::make(E, a, c)) return std::numeric_limits<double>::infinity();
        thread_local P p; p.clear();
        return Decompose::decompose(c, p) ? static_cast<double>(Cost::cost(c)) : std::numeric_limits<double>::infinity();
    }
    // applicability + the header features the models read
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) {
        if (!std::isfinite(estimate(E, a))) return false;
        header_features(E, a, f);
        return true;
    }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) {
        Ctx c; if (!Ctx::make(E, a, c)) return false;
        thread_local P p; p.clear();
        if (!Decompose::decompose(c, p) || !Order::order(c, p)) return false;
        {   // the budget covers the arena (intermediates and the result): OutOfBudget, never a SIGKILL
            unsigned long long held = 0; for (std::size_t k = 0; k < c.nin; ++k) if (a[k].sparse) held += a[k].sparse->bytes();
            logds::AGREE::memory::require(logds::AGREE::memory::dense_bytes(p.ws_floats), held, std::string(Traits::name));
        }
        thread_local std::vector<float> arena; if (arena.size() < p.ws_floats) arena.resize(p.ws_floats);   // grows once, then reused: no allocation on a warm call
        Workspace w; w.arena = arena.data(); w.p_nin = c.nin;
        for (std::size_t k = 0; k < c.nin; ++k) w.in[k] = a[k].dense ? a[k].dense : a[k].twin;
        for (int i = 0; i < p.nsteps; ++i) if (!Kernels::run_step(c, p, i, w)) return false;
        return Emit::emit(c, p, w, o);
    }
};

}  // namespace logds::AGREE::coo::routes::plan
