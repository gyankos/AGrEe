// case_features.hpp - the route-independent, EXACT description of a query that can be known BEFORE any route runs: the same numbers the table (tune_routes) writes as columns and the route tree reads at decision time.
//
// One definition for both: `tune_routes measure` calls case_features() to fill the columns, `choose` calls it to feed the tree, so a split learned on the table is evaluated on identical values.
// Every value carries its availability (the codes of tune::Row::avail): 3 = free at load (shapes, counts of sparse operands, the equation), 2 = needs a pass over the operands (counting the non-zeros
// of a dense operand, the live-row statistics of a sparse one), 6 = a prediction of a cost model (never an input of the tree). Values known only after the run (out_nnz ...) are not here.
// Names are the table's column names: nnz nA nB cA cB N nnzN out_cells out_far dflops anumel pat_nnz pat_work bwd nsp nde opat, q.* (the equation), and the exact X.real of the algorithm-dependent
// statistics (live.real liveN.real rowsNZ.real P4.real H2.real ws_cells.real k.real nsh.real tcells.real red.real); case.touch is the cost model's prediction (avail 6).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
namespace logds::AGREE::coo::routes {

struct CaseFeat { double v = 0; int avail = 3; };
using CaseFeatures = std::map<std::string, CaseFeat>;

// The decision path uses the ARRAY form: one fixed slot per feature (a numeric id, no string, no map, no allocation), filled by case_features_fast(); the map form above is the complete (slow) reference and the
// table writer. Both give the same values (tests/test_coo.cpp, tune_routes `features-check`); case.touch (a cost-model prediction, avail 6) is only in the map.
enum CF : int { kNnz, kNA, kNB, kCA, kCB, kN, kNnzN, kOutCells, kOutFar, kDflops, kAnumel, kBwd, kNsp, kNde, kOpat, kPatNnz, kPatWorkReal, kQNops, kQNlabels, kQNcontr, kQOutRank, kQNbatch, kQNrep, kQId,
                kKReal, kNshReal, kTcellsReal, kRedReal, kWsCellsReal, kLiveReal, kLiveNReal, kRowsNZReal, kP4Real, kH2Real, kPatRatio, kPatRows,
                // the LAYOUT of the first three operands (free at load, from the equation and the shapes): q.s<k> stored sparse (1) or dense (0), q.z<k> stored entries (nnz of a sparse operand, cells of a dense one),
                // q.nc<k> contracted axes, q.cl<k> / q.ct<k> length of the leading / trailing run of contracted axes, q.in<k> cells of that trailing run (the contiguous inner block), q.ord<k> its kept labels are in the output's order;
                // q.c2 cells of the third operand (cA, cB describe the first two), q.big index of the operand with the most cells. An absent operand has zeros.
                kQS0, kQZ0, kQNc0, kQCl0, kQCt0, kQIn0, kQOrd0, kQS1, kQZ1, kQNc1, kQCl1, kQCt1, kQIn1, kQOrd1, kQS2, kQZ2, kQNc2, kQCl2, kQCt2, kQIn2, kQOrd2, kQC2, kQBig, kCFCount };
static_assert(kCFCount <= 64, "CaseFeatArr::present is one 64-bit mask");   // kPatRatio = pat_nnz / out_cells (fill of the output pattern), kPatRows = pat_nnz / first output extent (stored cells per output row); 0 without a pattern
struct CaseFeatArr { double v[kCFCount]; unsigned char avail[kCFCount]; std::uint64_t present = 0; bool has(int i) const noexcept { return (present >> i) & 1u; } };
const char* case_feature_name(int id) noexcept;      // the table's column name of a slot
int case_feature_id(const std::string& name) noexcept;   // slot of a column name, -1 if the name is not an array feature (done ONCE per model, at the edge)
// false = the equation is not valid (the caller takes the map form)
bool case_features_fast(const Equation& E, const std::vector<Arg>& args, bool statistics, CaseFeatArr& out);
CaseFeatures to_map(const CaseFeatArr& a);

// `statistics` = false skips the data passes (avail 2: the live-row statistics and the scan of dense operands): only what is free at load is returned. The pattern / phase of the request in scope are read.
CaseFeatures case_features(const Equation& E, const std::vector<Arg>& args, bool statistics = true);

// (N and nnzN are left out: a route probe may write its own N in the plain column, so the table does not hold one value per case)
// the names a tree may split on, in a fixed order (everything of case_features() whose availability is 2 or 3, minus identifiers such as q.id): the input columns of the route tree
const std::vector<std::string>& tree_feature_names();

}  // namespace logds::AGREE::coo::routes
