#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/hw/machine_profile.hpp"
#include "logds/AGREE/utilities/checked_file.hpp"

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
using checked_file::num; using checked_file::write_atomic; using checked_file::read_checked;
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

}  // namespace logds::AGREE::coo
