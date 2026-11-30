// plan_coeffs_io.hpp - the cost coefficients of the plan (CostCoeffs) as a file: written by the fit (scripts/fit_plan_coeffs.sh), read once at initialisation (never in a decision).
// Text, one `name value` per line (names = CostCoeffs::kCoeffNames, so adding a coefficient needs no change of old files: a missing name keeps its default); stamped with the machine fingerprint
// (hw/machine_profile.hpp): a file of another machine is refused (CoeffsError::Machine) unless the caller allows it. The names are parsed HERE, at the edge, into the array; the decision never sees a string.
#pragma once
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/plan_program.hpp"
#include "logds/AGREE/hw/machine_profile.hpp"

namespace logds::AGREE::coo::routes::plan {

enum class CoeffsError : std::uint8_t { Ok, Open, Format, Machine, Value };

inline bool save_coeffs(const std::string& path, const CostCoeffs& k, const std::string& machine = machine_fingerprint(), const std::string& note = "") {
    std::ofstream f(path, std::ios::trunc); if (!f) return false;
    const auto v = k.values();
    f << "# plan cost coefficients (ns), fitted by scripts/fit_plan_coeffs.sh" << (note.empty() ? "" : " - " + note) << "\nformat 1\nmachine " << machine << "\n";
    f.precision(17); for (std::size_t i = 0; i < CostCoeffs::kCount; ++i) f << CostCoeffs::kCoeffNames[i] << ' ' << v[i] << '\n';
    return static_cast<bool>(f);
}

// Fills `out` (defaults for the names the file lacks). Nothing is changed on failure.
inline CoeffsError load_coeffs(const std::string& path, CostCoeffs& out, bool allow_foreign_machine = false, const std::string& machine = machine_fingerprint()) {
    std::ifstream f(path); if (!f) return CoeffsError::Open;
    double v[CostCoeffs::kCount]; { const auto dv = CostCoeffs{}.values(); for (std::size_t i = 0; i < CostCoeffs::kCount; ++i) v[i] = dv[i]; }
    bool have_format = false, have_machine = false; std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line); std::string key; is >> key;
        if (key == "format") { int fmt = 0; if (!(is >> fmt) || fmt != 1) return CoeffsError::Format; have_format = true; continue; }
        if (key == "machine") { std::string rest; std::getline(is >> std::ws, rest); if (!allow_foreign_machine && rest != machine) return CoeffsError::Machine; have_machine = true; continue; }
        double x; if (!(is >> x)) return CoeffsError::Format;
        for (std::size_t i = 0; i < CostCoeffs::kCount; ++i) if (key == CostCoeffs::kCoeffNames[i]) { if (!std::isfinite(x) || x < 0) return CoeffsError::Value; v[i] = x; }
    }
    if (!have_format || !have_machine) return CoeffsError::Format;
    out = CostCoeffs::from_array(v, CostCoeffs::kCount); return CoeffsError::Ok;
}

// Installs the coefficients in the program environment (before any query) and bumps its version so no cached plan priced with the old ones is reused.
inline CoeffsError install_coeffs(const std::string& path, bool allow_foreign_machine = false) {
    CostCoeffs k; const CoeffsError e = load_coeffs(path, k, allow_foreign_machine); if (e != CoeffsError::Ok) return e;
    CostEnv& env = ProgramEnv::get(); env.k = k; ++env.version; return CoeffsError::Ok;
}

}  // namespace logds::AGREE::coo::routes::plan
