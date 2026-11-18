#include "logds/AGREE/computation_graph/components/nodes/ForeSum/plan_hints.hpp"

#include <cstdlib>
#include <sstream>
#include <vector>

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/hw/machine_profile.hpp"
#include "logds/AGREE/utilities/checked_file.hpp"

namespace logds::AGREE::coo {
namespace {
constexpr const char* kMagicHints = "logds-plan-hints v1";
using checked_file::hex; using checked_file::num; using checked_file::write_atomic; using checked_file::read_checked;
}  // namespace

bool save_plan_hints(const std::string& path, std::string* why) {
    std::ostringstream o;
    o << kMagicHints << "\n" << "machine " << machine_fingerprint() << "\n";
    for (const PlanHint& h : export_plan_hints()) o << hex(h.k0) << ' ' << hex(h.k1) << ' ' << num(h.meas_ms[0]) << ' ' << num(h.meas_ms[1]) << ' ' << num(h.meas_ms[2]) << "\n";
    return write_atomic(path, o.str(), why);
}

std::size_t load_plan_hints(const std::string& path, std::string* why) {
    std::string body;
    if (!read_checked(path, body, why)) return 0;
    std::istringstream in(body);
    std::string line;
    if (!std::getline(in, line) || line != kMagicHints) { if (why) *why = "unknown format or version"; return 0; }
    if (!std::getline(in, line) || line != "machine " + machine_fingerprint()) { if (why) *why = "hints of another machine"; return 0; }
    std::vector<PlanHint> v;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string a, b;
        PlanHint h;
        if (!(ls >> a >> b >> h.meas_ms[0] >> h.meas_ms[1] >> h.meas_ms[2])) continue;
        h.k0 = std::strtoull(a.c_str(), nullptr, 16);
        h.k1 = std::strtoull(b.c_str(), nullptr, 16);
        v.push_back(h);
    }
    import_plan_hints(v);
    return v.size();
}

}  // namespace logds::AGREE::coo
