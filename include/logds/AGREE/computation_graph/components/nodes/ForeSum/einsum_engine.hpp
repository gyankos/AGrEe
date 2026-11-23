// einsum_engine.hpp - which engine evaluates an EinsteinSum node of the tape (forward AND the gradient einsums of the backward pass).
//   Legacy : NdVec::einsum (the engine the tape always used; it measures the operands flagged by the JIT's sparsity analysis itself).
//   Auto   : the query planner / route registry (sparse_dispatch.hpp, routes.hpp): flagged operands that are really sparse are converted to COO and
//            the equation runs through einsum_auto_dense; the dense result is returned to the tape. Falls back to Legacy (never throws) when auto cannot
//            take the query (no operand is sparse enough, an equation the compiler cannot represent, memory budget).
// Process default: set_einsum_engine / env LOGDS_EINSUM=auto|legacy (read once). A node can override it with the op parameter  engine: auto|legacy|default.
// Auto never changes a value beyond float summation order (tests compare with Legacy and with the dense reference).
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/operand_cache.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/stream_source.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
namespace logds::AGREE {

enum class EinsumEngine { Legacy, Auto };
EinsumEngine einsum_engine();                         // effective engine of this thread (scope override, else process default)
void set_einsum_engine(EinsumEngine e);               // process default
bool parse_einsum_engine(std::string_view s, EinsumEngine& e);   // "auto" / "legacy" (case-insensitive); false for anything else ("default" included)
const char* einsum_engine_name(EinsumEngine e);
struct EinsumEngineScope {                            // thread-local override for the duration of a call (used by the op's `engine` parameter)
    explicit EinsumEngineScope(EinsumEngine e);
    ~EinsumEngineScope();
    EinsumEngineScope(const EinsumEngineScope&) = delete;
    EinsumEngineScope& operator=(const EinsumEngineScope&) = delete;
private:
    int prev_;
};

struct EinsumEngineParams {
    double sparse_max_density = 0.5;                  // a flagged operand denser than this stays dense (converting it costs a pass and the sparse routes lose above it)
    std::size_t min_numel = 0;                        // operands smaller than this are never converted (0 = no floor; the registry gate already skips tiny queries)
    double gate_ratio = 0.5;                          // after the density count and BEFORE any conversion: when the legacy cost model prices the dense plan at <= gate_ratio x its best sparse plan, dense wins even against our faster sparse routes and the conversion is skipped (the tape's own engine runs, told not to scan)
    double spmm_over_gemm = 6.0;                      // cost of one MKL-spmm multiply-add per stored value relative to one dense-GEMM multiply-add (measured: 0.14 ns against 0.023 ns); 0 = ignore the planner's spmm in the gate
    double convert_ns_per_elem = 0.6;                 // dense -> COO conversion (Highway count + compaction), per dense element
    bool meta_gate = true;                            // the economics decision is made by gate_meta (fitted model + regret CART, backends/gate_meta.hpp) instead of the hand-set gate_ratio rules
    bool share_rowsums = true;                        // the dense star kernels keep the row sums of an operand in its step cache: forward and gradient einsums read each big tensor once
    bool dense_fused = true;                          // dense operands: star equations run the fused kernels of dense_fused.hpp (measured 2-3x faster than the library path)
    int node_memo = 32;                               // per-node decision cache (routes::DecisionSlot): a node reuses the verdict of its last full decision for this many calls while (equation, shapes, mask) are unchanged, then decides afresh; 0 = off (every call decides)
    int memo_revalidate = 16;                         // a "legacy" verdict is reused (no scan at all) for this many calls of the same (equation, shapes, mask), then judged afresh; 0 = off
    double min_dense_work_ns = 2e5;                   // queries whose dense plan is estimated below this are not worth routing at all (conversion + decision cost more than any saving)
};
EinsumEngineParams& einsum_engine_params();

struct EinsumEngineStats {                            // counters since the last reset (benchmarks, tests)
    std::uint64_t calls = 0, auto_used = 0, fallback_dense = 0, fallback_other = 0, gated_dense = 0, gated_tiny = 0, count_hits = 0, view_hits = 0, memo_hits = 0, node_hits = 0, pinned_hits = 0, dense_fused = 0, gated_legacy = 0;   // gated_*: declined before converting (dense plan clearly cheaper / query too small)
    double convert_ms = 0, auto_ms = 0;               // dense -> COO conversion (incl. density scan) and the einsum_auto_dense call
};
EinsumEngineStats einsum_engine_stats();
void reset_einsum_engine_stats();

// The Auto engine on dense NdVec operands. `sparse_candidates`: bit k = operand k may be sparse (same meaning as NdVec::einsum). Returns false when the caller must run Legacy.
// `legacy_mask` (optional) receives the candidate mask the Legacy engine should use when this returns false (operands the gate found too dense or too small to sparsify are cleared: Legacy then does not scan them again).
// `caches` (optional, one per operand, nullptr entries allowed): the tensors' step caches - the non-zero count and the COO view are taken from / stored there instead of being recomputed.
// Delivery of the result in the layout the route registry finds cheapest (Format::Any: each route is priced in its NATIVE format, conversions only when a consumer cannot read it). `allowed` = layout_bit
// mask of what the consumers of this tensor read (Dense is always possible); the result arrives in `dense` (the function's return value / `out`), or here as `coo` / `rows` with `format` saying which.
struct EinsumDelivery {
    std::uint32_t allowed = 0;                         // 0: dense only (the usual call)
    coo::routes::Format format = coo::routes::Format::Dense;
    coo::Coo coo;
    coo::RowSparse rows;
};
bool einsum_auto_nd(std::string_view equation, const std::vector<NdVec>& operands, std::uint32_t sparse_candidates, NdVec& out, std::uint32_t* legacy_mask = nullptr, const std::vector<OperandCache*>* caches = nullptr, EinsumDelivery* delivery = nullptr);
// What a backend's einsum_hinted does: Auto when the engine says so and it accepts, else NdVec::einsum.
NdVec einsum_engine_run(std::string_view equation, const std::vector<NdVec>& operands, std::uint32_t sparse_candidates, const std::vector<OperandCache*>* caches = nullptr, EinsumDelivery* delivery = nullptr);
// The result as a pull-driven stream (a re-openable recipe: every open() re-runs the dispatcher's streaming plan over the SAME operands, which the recipe keeps alive). Only when at least one operand is
// sparse (a resident value or a bound sparse input): an all-dense query returns nullptr (a dense route is the right one). out_dims: the result's extents.
std::shared_ptr<StreamSource> einsum_engine_stream(std::string_view equation, const std::vector<NdVec>& operands, const std::vector<OperandCache*>* caches, const coo::Dims& out_dims, std::size_t batch = 65536);
}  // namespace logds::AGREE
