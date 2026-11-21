// sparse_dispatch.hpp - the query plan for COO einsum: which engine runs it, decided from a fitted cost model and the memory budget.
//
// einsum_auto(equation, args) returns the same tensor as the dense reference (cell by cell, within the rounding bound of the number of operands
// + 1 roundings); it only chooses HOW to compute it:
//
//   0. private-label pre-reduction (exact factorisation): a label that occurs in ONE operand and not in the output is summed out of that operand
//      alone before anything is joined (sum_a x[s,a] * y[s,b] = (sum_a x[s,a]) * y[s,b]). It removes the Cartesian product the join would otherwise
//      enumerate (the "star" workload: 2000x). Sparse operands are reduced by a one-operand join (double accumulation), dense ones in double.
//   1. SparseJoin   - one worst-case-optimal CSF join over the (reduced) operands (coo::einsum). Cost  ~ nnz and the join work; never needs more
//                     memory than the operands and the output.
//   2. DenseFull    - densify the sparse operands, run the dense GEMM plan, extract the non-zeros. Cost ~ numel of the densified tensors.
//   3. DenseTiled   - the same over slabs of one output label when the dense plan does not fit in memory.budget_bytes(): every slab is densified,
//                     contracted and extracted on its own, so the peak is one slab. "Slower rather than failing."
//   Both dense strategies run on a prefiltered label domain: one bit per PAGE of `page` coordinates per label and sparse operand (lossy: a set bit
//   only says "something in this page"). Pages that some operand sharing the label (or the only sparse operand holding it) leaves empty are
//   dropped from the dense problem (exact: every term with a coordinate there has a zero factor); the dense engine then refines exactly on the
//   surviving pages. With uniformly random sparsity nothing is pruned (the plan says so); with clustered / block structure it prunes a lot.
//
// The choice uses  sparse = est.sparse_ns + out_cell * out_cells   and   dense = est.dense_ns + zero * numel + scatter * nnz + extraction  (COO in,
// COO out; constants fitted by python/logds/AGREE/train_models/cost_model/fit_cost.py, see NdVec::set_einsum_cost_constants and dispatch_constants()).
// The dense strategies keep only NON-ZERO cells; the sparse join keeps the structural pattern (cells with an empty join are absent in both; cells
// whose terms cancel to exactly 0 are present in the join result and absent in the extracted one). Compare as dense tensors.
#pragma once
#include "logds/AGREE/hw/machine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"

namespace logds::AGREE::coo {

enum class Strategy { SparseJoin = 0, DenseFull = 1, DenseTiled = 2, MklSpmm = 3, Gemm = 4, PairwiseChain = 5, ChainFused = 6, Routed = 7 };   // Routed: a specialised kernel of the route registry (PlanInfo::route names it)
const char* strategy_name(Strategy s);

struct DispatchConstants {   // ns; zero / scatter / out_cell fitted, extract_* measured (cost_probe --measure-extract)
    double fused_fixed_us = 0.3, fused_mac_ns = 0.12, fused_row_ns = 0.10, fused_cell_ns = 0.25;   // ChainFused (to be calibrated): t = fixed + mac*nnz*N + row*min(M,nnz)*N*Z + cell*M*Z
    double rows_fixed_us = 0.0145, rows_nnzN_ns = 0.377, rows_rowNZ_ns = 0.428, rows_row_ns = 0.0, rows_far_ns = 1.03;   // RowSparse chain (einsum_rows): t = fixed + nnzN*nnz*N + rowNZ*rows*N*Z + row*rows + far*max(0, rows*Z - llc_cells). NNLS fit on the 141 chain3 cases, relative error: rms log 0.17, worst 1.8x, same on a 2-fold split
    double zero = 0.0;           // zero-fill of the densified tensor, per element
    double scatter = 0.7068;         // scatter of one non-zero into it
    double dense_target = 0.15;     // join accumulating into a dense output: zero-fill + row write-back, per output element (to be calibrated)
    double dense_target_far = 1.2;  // ... extra per output element beyond llc_cells: the join zero-fills a fresh DRAM-resident output (a second pass over pages already faulted) where a GEMM overwrites it (chain3 sweep: join 3.6 ns/cell vs ~2.4 for the dense route at 40-120M cells)
    double out_cell = 3.81;         // one output cell written by the join
    double extract_scan = 1.41;     // dense result -> COO, per element scanned (beyond the last-level cache; cost_probe --measure-extract)
    double extract_nnz = 3.16;      // ... per non-zero kept
    double extract_mis = 7.64;      // ... branch misprediction: per element times 2p(1-p), p = fraction of non-zeros (a random data-dependent branch)
    double tile_overhead = 20000;   // per slab: planning, allocation
    double reduce_dense_ns = 1.0;   // O(numel) double-accumulating pass over a dense operand with a private label (priced against the join's enumeration of it)
    double reduce_sparse_ns = 7.0;  // pre-reduction of a sparse operand, per non-zero (one-operand join; measured on star)
    double inner_visit_ns = 1.5;    // the join's cost per dense-element visit
    // matrix-product route (dense output, S[M,K] * D[K,N]): t = fixed + per_mac * work. Measured on bench_mkl (1 thread, Sapphire Rapids container); persisted/refit with the rest.
    double mkl_fixed_us = 3.0;      // MKL SpMM: handle + dispatch, per call
    double mkl_mac_ns = 0.034;      // ... per (non-zero x output column), 0.027-0.045 over density 0.01-0.5
    double mkl_row_ns = 0.0;        // ... per row of the matricised operand (CSR row pointers)
    double mkl_cell_ns = 0.0;       // ... per output cell (zero-fill + write-back of the dense result)
    double gemm_fixed_us = 8.0;     // dense GEMM: call + output allocation
    double gemm_mac_ns = 0.0146;    // ... per multiply-add of the dense M*K*N product (MKL/OpenBLAS sgemm at these sizes)
    double gemm_kn_ns = 0.0;        // ... per element of the dense right operand (packing)
    double gemm_mn_ns = 0.0;        // ... per element of the output (beta-scaling / write-back)
    double gemm_ridge_n = 1.0;      // ... GEMM work is M*K*max(N, ridge): below the ridge the micro-kernel is bound by a per-A-element floor, not by the MACs (measured ~0.25 ns/A element, ridge ~ 18)
    double gemm_call_ns = 79.0;     // one sgemm call of the dense einsum route (bare_gemm fit C0); the dense route prices each pairwise node with gemm_call/mac/kn/mn/ridge
    double gemm_naive_ns = 0.30;    // scalar loop of many tiny batched products (pair_dense: nb > 1, m*n*k <= 512), per multiply-add
    double dense_perm_ns = 0.28;     // dense route: per element of a non-identity permutation copy or a private-label reduction pass
    double dense_node_model = 1.0;  // 1: dense route priced per pairwise sgemm node with the GEMM formula (+ permute / allocation terms); 0: legacy flops*mac + moved*copy
    double dense_kn_ns = 0.398;     // dense route: per element of the right operand of each pairwise sgemm node (fit over 448 dense shapes; differs from gemm_kn_ns of the standalone route)
    double dense_alloc_ns = 0.194;    // dense route: per element of every dense tensor it produces (densified copy, GEMM product, permuted copy): fresh pages, first touch
    double dense_alloc_far_ns = 0.419;   // ... extra per element beyond llc_cells of one tensor (DRAM / page-fault bound)
    double zero_far = 0.0;          // extra ns per cell of a dense image beyond llc_cells (fresh pages / DRAM: a 400 MB image cost ~2x the in-cache estimate)
    double llc_cells = machine::current().llc_cells;         // ... the image size (cells) above which zero_far applies; fitted by calibrate()
    double stats_min_nnz = 20000;   // ingest statistics (prefix_counts / axis_distinct) are consulted by the join planner only for operands with at least this many non-zeros; calibrate(): smallest size where they cost <= 10% of the load
    double join_fixed_us = 2.0;     // multiway join: fixed cost per call (plan, view lookup, output set-up)
    double join_visit_ns = 6.0;     // multiway join, per visited node (9 -> 6: routing-regret grid search over the 448 workload cases, see DISCREPANCIES.md) (sum over depths of the tuple count; plan_einsum predicts it from the operands' statistics)
    double join_cell_ns = 6.0;      // multiway join: per cell of a pairwise intermediate (written, re-sorted and re-read)
    double join_mac_multi_ns = 0.44;   // multiway join with >= 2 dense factors in the inner row (MTTKRP): per inner element and dense factor (mttkrp family, rms log 0.18)
    double join_mac_ns = 0.15;      // our join, per (non-zero x output column): only used to rank the GEMM route against the join when MKL sparse is absent
    double merge_sorted = 6.0;      // join planner: visit-equivalents per leaf of the sort + sum when a sorted unique stream/COO is materialised (1.0 for a dense target or partial sums)
    double heap_visit = 0.5;        // join planner: visit-equivalents per leaf of the lazy-runs heap merge (fitted on hd6_x_sparse, hd6_huge)
    double dense_gate = 4.0;        // run the (cheap) page prefilter only when dense is within this factor of the sparse estimate
};
DispatchConstants& dispatch_constants();
// Every field of DispatchConstants by NAME: the profile file (save_profile / load_profile) and the calibration (calibrate.hpp) go through this table, so a constant added to the struct
// and to the table is persisted, reloaded and calibratable without touching the file format. Names are stable identifiers; unknown names in a file are ignored (forward compatible).
struct NamedParam { const char* name; double DispatchConstants::*field; };
const std::vector<NamedParam>& dispatch_params();

struct AutoOptions {
    int force = -1;            // -1 = decide; otherwise a Strategy value (a forced dense strategy still obeys the memory budget: OutOfBudget)
    bool prereduce = true;
    bool prefilter = true;
    int page = 16;             // coordinates per prefilter bit
    std::int64_t tile_extent = 0;   // tests: force this many (kept) coordinates per slab (0 = as many as fit)
    bool dense_out = false;    // internal: set by einsum_auto_dense
    bool chain = true;         // allow the pairwise route for S,D,D' equations: S*D by MKL SpMM into a dense intermediate, then the dense engine with D' (PairwiseChain)
    bool mkl = true;           // allow the optional MKL sparse-BLAS route (built with LOGDS_MKL_ROOT) and the direct GEMM route for dense-output matrix products S[M,K] * D[K,N]
    bool mirror = false;       // keep a persistent dense mirror (Coo::dense_mirror) of the sparse operands the dense engine reads whole: repeat dense calls skip the sparse-to-dense conversion; costs numel*4 bytes per operand, refresh after in-place value edits
    bool routes = true;        // let the route registry (routes.hpp) pick a specialised kernel (live-row batched, factorised star, outer emit, Gustavson, RowSparse chain) when its predicted time wins; false: the legacy planner only
    bool use_cache = true;     // plans are cached per (equation, shapes, operand pattern hashes, options, budget bucket)
    int explore_after = 8;     // after this many warm runs of the chosen strategy, run the alternative twice (one warm-up) and keep the measured winner; 0 = never
};

struct PlanInfo {
    Strategy strategy = Strategy::SparseJoin;
    std::string equation;            // after pre-reduction
    int prereduced_operands = 0;     // operands that lost a private label
    double reduce_sparse_nnz = 0, reduce_dense_elems = 0;   // pre-reduction work the plan includes (non-zeros of reduced sparse operands / elements of reduced dense ones)
    coo::JoinPlan join_plan;                      // the join prediction the choice used (after pre-reduction); steps == 0 when none was made
    double est_sparse_ns = 0, est_dense_ns = 0;   // full-pipeline estimates the choice compared (dense after prefiltering)
    double est_dense_unfiltered_ns = 0;
    double est_out_cells = 0;        // estimated number of cells of the sparse result (before the memory check)
    double dense_peak_bytes = 0;     // of the dense plan that was priced
    unsigned long long budget_bytes = 0;
    bool dense_fits = true;
    bool prefiltered = false;        // the page prefilter ran
    double kept_fraction = 1;        // product over labels of kept / extent (1 = nothing pruned)
    long tiles = 1;
    char tile_label = 0;
    std::int64_t tile_extent = 0;
    double prereduce_ms = 0, analyse_ms = 0, prefilter_ms = 0, exec_ms = 0;
    bool cache_hit = false, explored = false;
    bool header_decided = false;     // decided from the headers alone: the dense estimate was below the join's fixed-cost floor, the data-driven join plan was skipped
    bool header_hit = false;         // the plan came from the header-only key (no pattern hash computed, no planning)
    double meas_ms_sparse = 0, meas_ms_dense = 0;   // EMA of warm runs recorded by the plan (0 = not measured yet)
    std::uint64_t route = 0;         // Strategy::Routed: the registry route that ran, as a routes::RouteKey (routes::route_name() for text)
    std::string why;
};

// Persisted measurements (see profile.hpp): the EMA of warm run times per strategy [sparse_join, dense_full, dense_tiled] of every cached plan, by plan key.
struct PlanHint { unsigned long long k0 = 0, k1 = 0; double meas_ms[3] = {0, 0, 0}; };
std::vector<PlanHint> export_plan_hints();
void import_plan_hints(const std::vector<PlanHint>& hints);   // replaces the previous hints; they are consulted when a plan is built
void clear_plan_cache();
std::size_t plan_cache_size();

// Operands as in coo::einsum (sparse, NumCpp sparse or dense; `derived` / `ones` are for the backward pass and are rejected here).
Coo einsum_auto(const Equation& E, const std::vector<Arg>& args, PlanInfo* info = nullptr, const AutoOptions& opt = {});   // the compiled form (no text handled)
Coo einsum_auto(std::string_view equation, const std::vector<Arg>& args, PlanInfo* info = nullptr, const AutoOptions& opt = {});   // edge adapter: compiles once

// Same query, the result delivered as a DENSE tensor (the right format when the next consumer is dense, or the result is dense anyway): the dense routes skip the
// extraction pass (a GEMM result is returned as it is), the join scatters its cells. Costs are priced for this format; throws memory::OutOfBudget when the
// output tensor does not fit (einsum_auto still returns the sparse result).
NdVec einsum_auto_dense(std::string_view equation, const std::vector<Arg>& args, PlanInfo* info = nullptr, const AutoOptions& opt = {});
// The same result written into a buffer the caller owns (out_n floats, the output label order, row-major): no allocation, no first-touch of a fresh page. With `accumulate`
// the result is ADDED to what the buffer holds (gradient accumulation across consumers: MKL / GEMM beta = 1). The buffer may be a node's persistent value/gradient buffer or
// coo::scratch::acquire() for a transient. It must not overlap an input (std::invalid_argument); a wrong size throws std::invalid_argument.
// Compiled-equation overloads: no string is parsed, hashed or compared on the warm path (see equation.hpp); the string versions intern the text once and forward here.
NdVec einsum_auto_dense(const Equation& E, const std::vector<Arg>& args, PlanInfo* info = nullptr, const AutoOptions& opt = {});
// Like einsum_auto_dense, but the result lives in `scratch`, which the caller keeps between calls: when the previous result is gone (nobody else holds the buffer) and the size matches, the routes that overwrite every
// cell write into it in place - pages already faulted in (400 MB output: 73 -> 38 ms). The returned NdVec shares the buffer; while it is alive the next call allocates a new one (copy-on-write rules), so a result a tape
// still holds is never overwritten. FORWARD / INFERENCE ONLY: a backward einsum (phase 1) never reuses a buffer, and the tape does not call this.
NdVec einsum_auto_dense_reuse(const Equation& E, const std::vector<Arg>& args, FloatBuf& scratch, PlanInfo* info = nullptr, const AutoOptions& opt = {});
void einsum_auto_dense_into(const Equation& E, const std::vector<Arg>& args, float* out, std::size_t out_n, bool accumulate = false, PlanInfo* info = nullptr, const AutoOptions& opt = {});
void einsum_auto_dense_into(std::string_view equation, const std::vector<Arg>& args, float* out, std::size_t out_n, bool accumulate = false, PlanInfo* info = nullptr, const AutoOptions& opt = {});

// ---- streaming (pull-driven) results -----------------------------------------------------------------------------------------------------------------
// The same query as einsum_auto, delivered in bounded batches instead of one tensor: peak memory = operands + intermediates + ONE batch, whatever the size of the result
// (a rank-9 join with 1e8 result cells never holds them). The plan is chosen by the same cost model; the join streams (the last step of a pairwise plan streams, its earlier
// steps are materialised: they are the build sides), DenseTiled streams slab by slab, DenseFull yields its extracted result in chunks. A batch stays valid until the next call.
// Cells are unique. `sorted` says whether the keys ascend across batches (a join in non-output loop order, or slabs of a non-leading label, give unique but unordered cells).
// With StreamOptions::allow_partial_sums the planner may use the free loop order; Cursor::unique is then false.
struct Batch {
    const std::uint64_t* keys = nullptr;
    const float* vals = nullptr;
    std::size_t n = 0;
};
class Cursor {
public:
    virtual ~Cursor() = default;
    virtual bool next(Batch& b) = 0;   // false at the end; every returned batch is non-empty
    Dims dims;                         // extents of the output labels
    bool sorted = true;
    bool unique = true;                // false: a key may repeat (within and across batches) and the consumer adds the partial sums up (StreamOptions::allow_partial_sums)
    PlanInfo info;
    std::size_t cells = 0;             // cells delivered so far
    std::size_t peak_batch_cells = 0;  // largest batch delivered (the memory the stream needed for the result)
};
struct StreamOptions {
    std::size_t batch_cells = 65536;   // target cells per batch (a batch can exceed it by the output of one indivisible piece)
    bool allow_partial_sums = false;   // let the join use the free loop order (a contracted label first: orders of magnitude fewer visits on sparse x sparse joins with a late contracted label);
                                       // the stream then carries one (key, value) per term and the consumer sums repeated keys (drain() does)
};
std::unique_ptr<Cursor> einsum_auto_stream(const Equation& E, const std::vector<Arg>& args, const AutoOptions& opt = {}, const StreamOptions& sopt = {});
std::unique_ptr<Cursor> einsum_auto_stream(std::string_view equation, const std::vector<Arg>& args, const AutoOptions& opt = {}, const StreamOptions& sopt = {});
// Drains a cursor into one COO tensor. Throws memory::OutOfBudget when the cells actually delivered (measured, not estimated) would not fit in the free memory.
Coo drain(Cursor& c);

// Ingest statistics (prefix counts, distinct-value estimates of a COO operand) are consulted only for operands with at least this many non-zeros: the whole join takes microseconds below it.
// dispatch_constants().stats_min_nnz; LOGDS_STATS_MIN=<n> overrides (a huge value switches the statistics off).
std::size_t stats_min_nnz();

}  // namespace logds::AGREE::coo
