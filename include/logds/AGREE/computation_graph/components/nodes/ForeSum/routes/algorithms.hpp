// algorithms.hpp - the algorithms of the route registry as types: every decision-relevant property (family, phase, native format, automatic / parallel / exploits_pattern, cost-model terms, cold-start
// coefficients, sources, complexity) is a constexpr member of one traits struct. The kernels (probe / run) are the only part left in src/backends/routes_builtin.cpp: `struct XAlg : XTraits<...> { probe; run; }`.
//
// Used by:
//   - the registry:  register_algorithm<XAlg>() builds the runtime Route from the traits (algorithm.hpp);
//   - this file:     family_id / strategy_id for the numeric route features (the algorithms themselves are NOT listed here: each kernel registers itself, algorithm.hpp);
//   - the tables:    route_traits(route) -> the numeric r.* columns of table.csv (family, native format, phase, parallel, exploits pattern, automatic, planner strategy): what a CART / gate can use to tell routes apart;
//   - the tests:     the registry is walked (algorithm_entries()): every registered algorithm must exist as a route, declare a witness and pass it.
#pragma once
#include <array>
#include <string_view>
#include <type_traits>
#include <utility>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/tspmm/tspmm.hpp"
namespace logds::AGREE::coo::routes::algo {

// ---- the algorithms as types (algorithm.hpp): metadata, cost-model terms, sources and complexity next to the kernel they describe --------------------------------------------------------------------
// Sources: kind Literature = a published algorithm, Library = the routine of a library that is called, Own = designed in this repository (related work named in the note). Citations are given from the
// authors' publications as remembered when this was written and are to be checked against the originals before they are quoted elsewhere.

constexpr Source kGustavson{SourceKind::Literature, "F. G. Gustavson, Two fast algorithms for sparse matrices: multiplication and permuted transposition, ACM Transactions on Mathematical Software, 1978, doi:10.1145/355791.355796", "", true};
constexpr Source kMklSpmm{SourceKind::Library, "Intel oneMKL Sparse BLAS: mkl_sparse_s_create_csr + mkl_sparse_s_mm (row-major)", "", true};   // checked against the calls in batched.cpp



// numeric identities for the table columns (the order is part of the data: new entries are appended)
inline constexpr std::array<std::string_view, 10> kFamilies = {"batched", "chain", "ndvec", "outer", "sddmm", "spgemm", "star", "stream", "tspmm", "other"};
// planner strategies in the order of the legacy planner's registration (plan.<family>.<strategy>.*); 0 in the table column = not a planner route, 1 = the legacy planner choosing by itself, 2.. = these, forced
inline constexpr std::array<std::string_view, 7> kStrategyNames = {"join", "dense_full", "dense_tiled", "mkl_spmm", "gemm", "pairwise", "chain_fused"};
constexpr int family_id(std::string_view f) { for (std::size_t i = 0; i + 1 < kFamilies.size(); ++i) if (kFamilies[i] == f) return static_cast<int>(i); return static_cast<int>(kFamilies.size()) - 1; }
constexpr int strategy_id(std::string_view route) {
    if (route.substr(0, 7) == "legacy.") return 1;
    if (route.substr(0, 5) != "plan.") return 0;
    for (std::size_t i = 0; i < kStrategyNames.size(); ++i) { const auto p = route.find(kStrategyNames[i]); if (p != std::string_view::npos && route[p - 1] == '.') return static_cast<int>(i) + 2; }
    return 0;
}
}  // namespace logds::AGREE::coo::routes::algo
