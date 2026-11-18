// profile.hpp - persistence of what the planner knows, so that it is reused across runs of the system.
//
//   * the MACHINE PROFILE: the fitted cost-model constants (einsum_cost_constants), the dispatcher constants and the join tuning (+ precision mode), stamped with a format version, a machine
//     fingerprint (CPU model, hardware threads) and a checksum. It replaces the defaults; the defaults are the cold-start values, so a missing, foreign, stale or corrupt file changes nothing.
//   * the PLAN HINTS: per plan key (equation, shapes, operand pattern hashes, options, memory bucket) the EMA of the warm run times measured for every strategy. A hint can only SWAP the
//     cost model's choice, and only when the measured alternative was >10% faster (the same rule as in-process feedback); it never makes a plan valid, and a plan built without a hint is
//     the cost model's, which must be nearly right at cold start by itself.
// Files are written atomically (temporary file + rename) and validated on load; every failure is reported through `why` and leaves the process on its defaults.
#pragma once
#include <string>

namespace logds::AGREE::coo {

bool save_profile(const std::string& path, std::string* why = nullptr);
bool load_profile(const std::string& path, std::string* why = nullptr, bool allow_foreign_machine = false);
bool save_plan_hints(const std::string& path, std::string* why = nullptr);
// Returns the number of hints loaded (0 with `why` set on failure).
std::size_t load_plan_hints(const std::string& path, std::string* why = nullptr);
std::string machine_fingerprint();
// Once per process, on the first einsum_auto* call: LOGDS_PROFILE=<path> loads the profile; with LOGDS_CALIBRATE=1 a failed load calibrates and writes it (calibrate.hpp).
void ensure_profile_loaded();

}  // namespace logds::AGREE::coo
