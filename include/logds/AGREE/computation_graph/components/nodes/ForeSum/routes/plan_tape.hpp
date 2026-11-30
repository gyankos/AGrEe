// plan_tape.hpp - P1: the einsum TAPE (compiled/tape.hpp, the route "tape.compose") as an instance of the plan stages. Nothing is registered.
//   Decompose : the tape compiler's own output (tape::compile) translated into plan steps; the result gets a slot of its own (the tape writes it straight into the output buffer)
//   Order     : the arena offsets the tape compiler chose (static liveness, first fit), the result placed after the arena
//   Kernels   : ProgKernels (the tape's executors over the same Highway kernels): the same floating-point operations in the same order, so the result is BIT-IDENTICAL to tape::run
//   Emit      : DenseEmit
// What the plan adds over the tape: it is cached per signature, priced by the generic cost (ProgramCost), and its steps / slots are data that other policies can rewrite.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_cache.hpp"

namespace logds::AGREE::coo::routes::plan {

struct TapeDecompose {
    static bool decompose(const Ctx& c, Program& p) {
        const Equation& E = *c.E; std::vector<std::vector<std::int64_t>> dims;
        for (std::size_t k = 0; k < E.nin; ++k) {
            const Arg& x = (*c.args)[k];
            if (x.nc_sparse || x.derived || x.ones || !c.dense_ok[k]) return false;   // what the tape route itself declines (a sparse operand without a twin it would densify: a plan declines it instead)
            const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims; dims.emplace_back(d.begin(), d.end());
        }
        thread_local tape::Tape T;
        tape::Options o; o.tile_min_bytes = ProgramEnv::get().opt.tile_min_bytes; o.tile_min_intensity = ProgramEnv::get().opt.tile_min_intensity; o.hadamard = ProgramEnv::get().opt.hadamard; o.tilepack = ProgramEnv::get().opt.tilepack;
        if (!tape::compile(E, dims, o, T)) return false;
        // operand slots
        for (std::size_t k = 0; k < E.nin; ++k) {
            Slot s; s.layout = Layout::Dense; s.rank = E.rank[k]; s.numel = 1;
            for (std::size_t a = 0; a < dims[k].size(); ++a) { s.dim[a] = dims[k][a]; s.numel *= dims[k][a]; }
            if (p.add_slot(s) < 0) return false;
        }
        int max_id = static_cast<int>(E.nin) - 1;
        for (int i = 0; i < T.nsteps; ++i) max_id = std::max<int>(max_id, T.steps[static_cast<std::size_t>(i)].out);
        for (int id = static_cast<int>(E.nin); id <= max_id; ++id) { Slot s; s.layout = Layout::Dense; if (p.add_slot(s) < 0) return false; }   // numel set by the producer below (0 when the tape left the id unused)
        Slot r; r.layout = Layout::Dense; r.rank = T.out_rank; r.numel = T.out_numel; for (int a = 0; a < T.out_rank; ++a) r.dim[static_cast<std::size_t>(a)] = T.out_dim[a];
        const int rid = p.add_slot(r); if (rid < 0) return false;
        for (int i = 0; i < T.nsteps; ++i) {
            const tape::Step& ts = T.steps[static_cast<std::size_t>(i)];
            Step st; st.nin = ts.nin; st.out = static_cast<std::int8_t>(ts.out < 0 ? rid : ts.out); st.payload = static_cast<std::uint16_t>(i);
            for (int j = 0; j < ts.nin; ++j) st.in[static_cast<std::size_t>(j)] = ts.in[j];
            switch (ts.kind) { case tape::Kind::RowReduce: st.kind = StepKind::RowReduce; break; case tape::Kind::Hadamard: st.kind = StepKind::Hadamard; break; case tape::Kind::Strided: st.kind = StepKind::Strided; break; case tape::Kind::TilePack: st.kind = StepKind::TilePack; break; }
            if (ts.out >= 0) p.slots[static_cast<std::size_t>(ts.out)].numel = ts.out_numel;
            StepPay& sp = p.pay.s[static_cast<std::size_t>(i)]; sp = StepPay{}; sp.st = ts.st; sp.tp = ts.tp; sp.outer = ts.outer; sp.inner = ts.inner;
            if (!p.add_step(st)) return false;
        }
        p.result = static_cast<std::int8_t>(rid); p.pay.tape_off = T.slot_off; p.pay.tape_ws = T.ws_floats;
        return true;
    }
};
struct TapeOrder {
    template <class P> static bool order(const Ctx& c, P& p) {
        for (int s = c.nin; s < p.nslots; ++s) p.slots[static_cast<std::size_t>(s)].off = p.pay.tape_off[static_cast<std::size_t>(s)];
        const std::size_t base = (p.pay.tape_ws + 15) & ~std::size_t{15};
        p.slots[static_cast<std::size_t>(p.result)].off = base;
        p.ws_floats = base + static_cast<std::size_t>(p.slots[static_cast<std::size_t>(p.result)].numel);
        return true;
    }
};
struct TapePlanTraits {
    static constexpr std::string_view name = "plan.tape", family = "plan", backward_of = "", summary = "the einsum tape as a plan: tape::compile translated into plan steps, run by the program executor", inputs = "any einsum without a repeated output label; dense operands (a sparse one through its twin); up to 8 operands";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"sbx,sby,sbz->s", "D:3x4x5 D:3x4x6 D:3x4x2", false};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = false, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"cells"}};
    static constexpr std::array cold = {Term{"1", 1e3}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: the einsum tape expressed in the plan stages"}};
    static constexpr Complexity complexity = {"O(product of all label extents) per pairwise step", "O(largest intermediate)"};
};
using TapePlan = PlannedCached<TapePlanTraits, TapeDecompose, TapeOrder, ProgKernels, DenseEmit, Program, 1>;
static_assert(Algorithm<TapePlan>);

}  // namespace logds::AGREE::coo::routes::plan
