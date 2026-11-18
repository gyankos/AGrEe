// plan_hints.hpp - persistence of the PLAN HINTS: per plan key (equation, shapes, operand pattern hashes, options, memory bucket) the EMA of the warm run times measured for every strategy.
// A hint can only SWAP the cost model's choice, and only when the measured alternative was >10% faster (the same rule as in-process feedback); it never makes a plan valid, and a plan built
// without a hint is the cost model's, which must be nearly right at cold start by itself. The file is stamped with the machine fingerprint (hw/machine_profile.hpp), written atomically and
// validated on load (utilities/checked_file.hpp); every failure is reported through `why` and leaves the process on its in-process hints.
#pragma once
#include <cstddef>
#include <string>

namespace logds::AGREE::coo {

bool save_plan_hints(const std::string& path, std::string* why = nullptr);
// Returns the number of hints loaded (0 with `why` set on failure).
std::size_t load_plan_hints(const std::string& path, std::string* why = nullptr);

}  // namespace logds::AGREE::coo
