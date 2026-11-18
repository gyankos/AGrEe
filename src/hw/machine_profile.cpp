#include "logds/AGREE/hw/machine_profile.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"

namespace logds::AGREE::coo {
namespace {
constexpr const char* kMagicProfile = "logds-profile v1";
constexpr const char* kMagicHints = "logds-plan-hints v1";

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}
std::string hex(std::uint64_t v) { char b[32]; std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v)); return b; }
std::string num(double v) { char b[40]; std::snprintf(b, sizeof b, "%.17g", v); return b; }

bool write_atomic(const std::string& path, const std::string& body, std::string* why) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { if (why) *why = "cannot open " + tmp; return false; }
        f << body << "checksum " << hex(fnv1a(body)) << "\n";
        f.flush();
        if (!f) { if (why) *why = "write failed: " + tmp; return false; }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { if (why) *why = "rename failed: " + tmp; return false; }
    return true;
}
// Reads a file, verifies the trailing checksum and returns the body (all lines before it).
bool read_checked(const std::string& path, std::string& body, std::string* why) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (why) *why = "cannot open " + path; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string all = ss.str();
    const auto p = all.rfind("checksum ");
    if (p == std::string::npos || (p != 0 && all[p - 1] != '\n')) { if (why) *why = "no checksum"; return false; }
    body = all.substr(0, p);
    std::string tail = all.substr(p + 9);
    while (!tail.empty() && (tail.back() == '\n' || tail.back() == '\r')) tail.pop_back();
    if (tail != hex(fnv1a(body))) { if (why) *why = "checksum mismatch (corrupt or edited file)"; return false; }
    return true;
}
}  // namespace

std::string machine_fingerprint() {
    std::string cpu = "unknown-cpu";
    std::ifstream f("/proc/cpuinfo");
    for (std::string line; std::getline(f, line);)
        if (line.rfind("model name", 0) == 0) { const auto c = line.find(':'); if (c != std::string::npos) cpu = line.substr(c + 2); break; }
    return cpu + " | threads " + std::to_string(std::thread::hardware_concurrency());
}

bool save_profile(const std::string& path, std::string* why) {
    std::ostringstream o;
    o << kMagicProfile << "\n";
    o << "machine " << machine_fingerprint() << "\n";
    o << "model";
    for (double c : NdVec::einsum_cost_constants()) o << ' ' << num(c);
    o << "\n";
    const DispatchConstants& K = dispatch_constants();
    o << "dispatch " << num(K.zero) << ' ' << num(K.scatter) << ' ' << num(K.dense_target) << ' ' << num(K.out_cell) << ' ' << num(K.extract_scan) << ' ' << num(K.extract_nnz) << ' '
      << num(K.tile_overhead) << ' ' << num(K.reduce_dense_ns) << ' ' << num(K.reduce_sparse_ns) << ' ' << num(K.inner_visit_ns) << ' ' << num(K.dense_gate) << "\n";
    for (const NamedParam& np : dispatch_params()) o << "param " << np.name << ' ' << num(K.*(np.field)) << "\n";   // complete and by name: the line above is kept for older readers
    const csf::Tuning& t = csf::tuning();
    o << "tuning " << t.adaptive << ' ' << t.bitmaps << ' ' << t.ratio << ' ' << t.simd_min << ' ' << t.bm_div << ' ' << t.bm_min << ' ' << t.flush << ' ' << t.precision << "\n";
    return write_atomic(path, o.str(), why);
}

bool load_profile(const std::string& path, std::string* why, bool allow_foreign_machine) {
    std::string body;
    if (!read_checked(path, body, why)) return false;
    std::istringstream in(body);
    std::string line;
    if (!std::getline(in, line) || line != kMagicProfile) { if (why) *why = "unknown format or version: " + line; return false; }
    std::vector<double> model;
    DispatchConstants K = dispatch_constants();
    csf::Tuning t = csf::tuning();
    bool got_model = false, got_dispatch = false, got_tuning = false, bad = false;
    std::string ignored;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key == "machine") {
            std::string m;
            std::getline(ls, m);
            if (!m.empty() && m[0] == ' ') m.erase(0, 1);
            if (!allow_foreign_machine && m != machine_fingerprint()) { if (why) *why = "profile of another machine: " + m; return false; }
        } else if (key == "model") {
            double v;
            while (ls >> v) model.push_back(v);
            got_model = model.size() == NdVec::einsum_cost_constants().size();
        } else if (key == "dispatch") {
            double* f[] = {&K.zero, &K.scatter, &K.dense_target, &K.out_cell, &K.extract_scan, &K.extract_nnz, &K.tile_overhead, &K.reduce_dense_ns, &K.reduce_sparse_ns, &K.inner_visit_ns, &K.dense_gate};
            got_dispatch = true;
            for (double* p : f) if (!(ls >> *p)) got_dispatch = false;
        } else if (key == "param") {
            std::string name; double v;
            if (ls >> name >> v) {
                bool known = false;
                for (const NamedParam& np : dispatch_params()) if (name == np.name) { if (std::isfinite(v)) K.*(np.field) = v; else bad = true; known = true; }
                if (!known) ignored += (ignored.empty() ? "" : ", ") + name;
            }
        } else if (key == "tuning") {
            int a, b;
            got_tuning = static_cast<bool>(ls >> a >> b >> t.ratio >> t.simd_min >> t.bm_div >> t.bm_min >> t.flush >> t.precision);
            t.adaptive = a != 0; t.bitmaps = b != 0;
        }
    }
    if (!got_model || !got_dispatch || !got_tuning) { if (why) *why = "incomplete profile"; return false; }
    for (double c : model) if (!(c >= 0) || c > 1e12) { if (why) *why = "implausible constant"; return false; }
    for (const NamedParam& np : dispatch_params()) if (!(K.*(np.field) >= 0) || K.*(np.field) > 1e12) bad = true;
    if (bad) { if (why) *why = "implausible dispatch constant"; return false; }
    NdVec::set_einsum_cost_constants(model);   // applied only after the whole file validated
    dispatch_constants() = K;
    csf::set_tuning(t);
    if (why) *why = ignored.empty() ? std::string() : "ignored unknown parameters: " + ignored;   // not an error: a newer file read by an older build
    return true;
}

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
