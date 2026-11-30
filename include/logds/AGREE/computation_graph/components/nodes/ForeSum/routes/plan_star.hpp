// plan_star.hpp - P2: the fused DENSE star kernels (dense_fused.hpp, the route "dfused.star.dense") as a ONE-STEP plan. Nothing is registered.
//   Decompose : dense_fused::plan recognises the equation (sbx,sby,... -> s, or the gradient of one star input) and picks the kernel; the plan is one FusedStar step over all operands
//   Order     : the result slot (the arena holds nothing else)
//   Kernels   : ProgKernels::FusedStar calls dense_fused::run_into: the SAME kernel as the route, so the result is BIT-IDENTICAL
// The point of the one-step form: the fused star is no longer an exit of the engine but a plan that a cost can rank against the pairwise programs (plan_general.hpp).
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_cache.hpp"

namespace logds::AGREE::coo::routes::plan {

struct StarDecompose {
    static bool decompose(const Ctx& c, Program& p) {
        const Equation& E = *c.E;
        if (!E.valid || E.nin < 2 || E.nin > 5) return false;
        thread_local std::vector<std::vector<std::int64_t>> sh; sh.clear();
        FusedPay& f = p.pay.fused; f = FusedPay{}; f.n = E.nin;
        for (std::size_t k = 0; k < E.nin; ++k) {
            const Arg& x = (*c.args)[k];
            if (!c.dense_ok[k] || x.ones || x.nc_sparse || x.derived) return false;
            const Dims& d = x.sparse ? x.sparse->dims : x.dense_dims;
            if (d.size() > static_cast<std::size_t>(kRank)) return false;
            sh.emplace_back(d.begin(), d.end());
            Slot s; s.layout = Layout::Dense; s.rank = static_cast<std::uint8_t>(d.size()); s.numel = 1; for (std::size_t a = 0; a < d.size(); ++a) { s.dim[a] = static_cast<std::int64_t>(d[a]); s.numel *= s.dim[a]; f.dim[k][a] = s.dim[a]; }
            f.rank[k] = s.rank; if (p.add_slot(s) < 0) return false;
        }
        dense_fused::Kernel k; std::vector<std::int64_t> os;
        if (!dense_fused::plan(E, sh, k, os)) return false;
        if (k != dense_fused::Kernel::StarFused && k != dense_fused::Kernel::StarPresum && k != dense_fused::Kernel::StarBwd) return false;
        f.kernel = k;
        Slot r; r.layout = Layout::Dense; r.rank = static_cast<std::uint8_t>(os.size()); r.numel = 1; for (std::size_t a = 0; a < os.size(); ++a) { r.dim[a] = os[a]; r.numel *= os[a]; }
        const int rid = p.add_slot(r); if (rid < 0) return false;
        Step st; st.kind = StepKind::FusedStar; st.nin = E.nin; st.out = static_cast<std::int8_t>(rid); for (std::size_t j = 0; j < E.nin; ++j) st.in[j] = static_cast<std::int8_t>(j);
        p.result = static_cast<std::int8_t>(rid);
        return p.add_step(st);
    }
};
struct StarPlanTraits {
    static constexpr std::string_view name = "plan.star", family = "plan", backward_of = "", summary = "the fused dense star kernels as a one-step plan", inputs = "star contraction sbx,sby,sbz->s (2..5 operands) or the gradient of one star input; dense operands (a sparse one through its twin)";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"sbx,sby,sbz->s", "D:3x4x5 D:3x4x6 D:3x4x2", false};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = false, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"anumel"}};
    static constexpr std::array cold = {Term{"1", 3e-3}};
    static constexpr std::array sources = {Source{SourceKind::Own, "own: the fused dense star as a plan step"}};
    static constexpr Complexity complexity = {"O(sum of operand cells)", "O(S*B) at most"};
};
using StarPlan = PlannedCached<StarPlanTraits, StarDecompose, FirstFitOrder, ProgKernels, DenseEmit, Program, 2>;
static_assert(Algorithm<StarPlan>);

}  // namespace logds::AGREE::coo::routes::plan
