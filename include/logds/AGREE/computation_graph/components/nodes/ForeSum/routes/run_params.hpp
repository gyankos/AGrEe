// run_params.hpp - the parameters a measurement was taken under, as ordered key=value pairs. Every result table (tune_routes, bench_yaml, the Python bench) is accompanied by a "<table>.params" sidecar written
// from the same list of keys, so two tables are compared only where the shared keys agree. A key the other implementation cannot set is written with the library default and marked "(default)".
#pragma once
#include <string>
#include <utility>
#include <vector>
namespace logds::AGREE::coo {
using ParamList = std::vector<std::pair<std::string, std::string>>;
// tool: name of the program; backend: std | numcpp | torch | none. The caller appends what only it knows (engine, gate mode, prior file, cold) through add_param.
ParamList run_parameters(const std::string& tool, const std::string& backend);
void add_param(ParamList& p, const std::string& key, const std::string& value);
bool write_params_sidecar(const std::string& table_path, const ParamList& p);   // "<table_path>.params": one "key=value" per line
}  // namespace logds::AGREE::coo
