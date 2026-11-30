// support.hpp - declarations of the probes and run helpers shared by the algorithm kernels (definitions: src/backends/kernel_support.cpp).
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_fused.hpp"
namespace logds::AGREE::coo::routes::kernels {
std::string text_of(const Equation& E);
bool probe_batched(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_tspmm(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_dfstar(const Equation& E, const std::vector<Arg>& a, Feat& f);          // dense star contraction (forward or gradient of a star input): the fused kernels of dense_fused.hpp
bool run_dfstar(const Equation& E, const std::vector<Arg>& a, Output& o);
bool probe_dfstar_fwd(const Equation& E, const std::vector<Arg>& a, Feat& f);                      // the forward star only (StarFused / StarPresum): the gradient has its own kernel
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_dfstar_forced(AGREE::dense_fused::Kernel k);   // the forward star kernel `k`, forced
bool probe_dfchain(const Equation& E, const std::vector<Arg>& a, Feat& f);                          // dense chain3 "ab,bc,cd->ad" (dense_fused.hpp)
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_dfchain(AGREE::dense_fused::Kernel k);   // the chain3 kernel `k`, forced (the engine's own chain_enabled switch is the decision's business, not the route's)
bool probe_tape(const Equation& E, const std::vector<Arg>& a, Feat& f);           // the universal tape (tape.hpp): any dense-representable einsum without a repeated output label
bool run_tape(const Equation& E, const std::vector<Arg>& a, Output& o);
bool probe_chainsp(const Equation& E, const std::vector<Arg>& a, Feat& f);        // one sparse operand x >= 2 dense ones (chain / its gradients), never densified
bool run_chainsp(const Equation& E, const std::vector<Arg>& a, Output& o);
bool probe_sddmm(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool run_sddmm(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_coo(const Equation& E, const std::vector<Arg>& a, Output& o);          // compact (Coo) results of the pattern product, one per kernel
bool run_sddmm_blocked_coo(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_cellvec_coo(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_colsorted_coo(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_colsorted(const Equation& E, const std::vector<Arg>& a, Output& o);
bool probe_sddmm_fused(const Equation& E, const std::vector<Arg>& a, Feat& f);       // >= 3 operands only
bool run_sddmm_fused(const Equation& E, const std::vector<Arg>& a, Output& o);        // no dense intermediate: every stored cell walks all contracted labels
bool run_sddmm_fused_coo(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_strip(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_strip_coo(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_tilemask(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_tilemask_coo(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_sddmm_tiled(const Equation& E, const std::vector<Arg>& a, Output& o);     // row-panel GEMM + gather (separate route)
bool run_sddmm_cellvec(const Equation& E, const std::vector<Arg>& a, Output& o);   // cell-vectorised gather-FMA (separate route)
bool run_sddmm_blocked(const Equation& E, const std::vector<Arg>& a, Output& o);   // the same with the blocked dot kernel (separate route)
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_tspmm(tspmm::Kernel k);
bool probe_star(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_outer(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_rows(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_spgemm(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_ndvec(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_ndvec_twin(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool run_stream(const Equation& E, const std::vector<Arg>& a, Output& o);
bool run_ndvec(const Equation& E, const std::vector<Arg>& a, Output& o);
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_batched(bool mkl_kernel, bool dense);
std::function<bool(const Equation&, const std::vector<Arg>&, Output&)> run_batched_stream(bool mkl_kernel, bool dense);
bool run_star(const Equation& E, const std::vector<Arg>& a, Output& o, bool mirror, bool bitmap);
bool all_mirrors(const std::vector<Arg>& a);
}  // namespace logds::AGREE::coo::routes::kernels
