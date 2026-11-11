// support.hpp - declarations of the probes and run helpers shared by the algorithm kernels (definitions: src/backends/kernel_support.cpp).
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "logds/AGREE/backends/routes.hpp"
#include "logds/AGREE/backends/tspmm.hpp"
namespace logds::AGREE::coo::routes::kernels {
std::string text_of(const Equation& E);
bool probe_batched(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_tspmm(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool probe_sddmm(const Equation& E, const std::vector<Arg>& a, Feat& f);
bool run_sddmm(const Equation& E, const std::vector<Arg>& a, Output& o);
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
