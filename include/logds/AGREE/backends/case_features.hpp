// case_features.hpp - the route-independent, EXACT description of a query that can be known BEFORE any route runs: the same numbers the table (tune_routes) writes as columns and the route tree reads at decision time.
//
// One definition for both: `tune_routes measure` calls case_features() to fill the columns, `choose` calls it to feed the tree, so a split learned on the table is evaluated on identical values.
// Every value carries its availability (the codes of tune::Row::avail): 3 = free at load (shapes, counts of sparse operands, the equation), 2 = needs a pass over the operands (counting the non-zeros
// of a dense operand, the live-row statistics of a sparse one), 6 = a prediction of a cost model (never an input of the tree). Values known only after the run (out_nnz ...) are not here.
// Names are the table's column names: nnz nA nB cA cB N nnzN out_cells out_far dflops anumel pat_nnz pat_work bwd nsp nde opat, q.* (the equation), and the exact X.real of the algorithm-dependent
// statistics (live.real liveN.real rowsNZ.real P4.real H2.real ws_cells.real k.real nsh.real tcells.real red.real); case.touch is the cost model's prediction (avail 6).
#pragma once
#include <map>
#include <string>
#include <vector>
#include "routes.hpp"
namespace logds::AGREE::coo::routes {

struct CaseFeat { double v = 0; int avail = 3; };
using CaseFeatures = std::map<std::string, CaseFeat>;

// `statistics` = false skips the data passes (avail 2: the live-row statistics and the scan of dense operands): only what is free at load is returned. The pattern / phase of the request in scope are read.
CaseFeatures case_features(const Equation& E, const std::vector<Arg>& args, bool statistics = true);

// (N and nnzN are left out: a route probe may write its own N in the plain column, so the table does not hold one value per case)
// the names a tree may split on, in a fixed order (everything of case_features() whose availability is 2 or 3, minus identifiers such as q.id): the input columns of the route tree
const std::vector<std::string>& tree_feature_names();

}  // namespace logds::AGREE::coo::routes
