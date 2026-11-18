// machine_profile.hpp - persistence of the MACHINE PROFILE, so that it is reused across runs of the system.
//
//   the fitted cost-model constants (einsum_cost_constants), the dispatcher constants and the join tuning (+ precision mode), stamped with a format version, a machine
//     fingerprint (CPU model, hardware threads) and a checksum. It replaces the defaults; the defaults are the cold-start values, so a missing, foreign, stale or corrupt file changes nothing.
// (the plan hints have their own file: ForeSum/plan_hints.hpp)
// Files are written atomically (temporary file + rename) and validated on load; every failure is reported through `why` and leaves the process on its defaults.
#pragma once
#include <string>

namespace logds::AGREE::coo {

bool save_profile(const std::string& path, std::string* why = nullptr);
bool load_profile(const std::string& path, std::string* why = nullptr, bool allow_foreign_machine = false);
std::string machine_fingerprint();
// Once per process, on the first einsum_auto* call: LOGDS_PROFILE=<path> loads the profile; with LOGDS_CALIBRATE=1 a failed load calibrates and writes it (calibrate.hpp).
void ensure_profile_loaded();

}  // namespace logds::AGREE::coo
