#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/run_params.hpp"
#include <sched.h>
#include <cstdlib>
#include <ctime>
#include <cstdio>
#include <unistd.h>
#include <iterator>
#include <fstream>
#include <thread>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/learned_prior.hpp"
#include "logds/AGREE/hw/machine_profile.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
namespace logds::AGREE::coo {
namespace { const char* env_or(const char* k, const char* d) { const char* v = std::getenv(k); return v && *v ? v : d; }
std::string fnv_hex(const std::string& s) { std::uint64_t h = 1469598103934665603ull; for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; } char b[20]; std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(h)); return b; }
}
void add_param(ParamList& p, const std::string& key, const std::string& value) { for (auto& kv : p) if (kv.first == key) { kv.second = value; return; } p.emplace_back(key, value); }
ParamList run_parameters(const std::string& tool, const std::string& backend) {
    ParamList p;
    add_param(p, "tool", tool);
    add_param(p, "backend", backend);
    add_param(p, "language", "c++23");
    add_param(p, "dtype", "float32");
    add_param(p, "machine", machine_fingerprint());
    cpu_set_t set; CPU_ZERO(&set); int aff = 0; if (sched_getaffinity(0, sizeof set, &set) == 0) aff = CPU_COUNT(&set);
    add_param(p, "cpu_affinity", std::to_string(aff));
    add_param(p, "hw_threads", std::to_string(std::thread::hardware_concurrency()));
    add_param(p, "routes_threads_max", std::to_string(routes::max_threads()));
    add_param(p, "OMP_NUM_THREADS", env_or("OMP_NUM_THREADS", "(unset)"));
    add_param(p, "MKL_NUM_THREADS", env_or("MKL_NUM_THREADS", "(unset)"));
#ifdef LOGDS_BLAS_NAME
    add_param(p, "gemm", LOGDS_BLAS_NAME);
#else
    add_param(p, "gemm", "builtin");
#endif
#ifdef NDEBUG
    add_param(p, "build", "release");
#else
    add_param(p, "build", "debug");
#endif
    // the models in force: a hash of the serialised route models + parameters, whether a learned prior is loaded, and the gate switches
    std::string why; const std::string tmp = std::string("/tmp/.logds_models_") + std::to_string(::getpid()) + ".txt";
    if (routes::save_models(tmp, &why)) { std::ifstream f(tmp); std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); add_param(p, "route_models", fnv_hex(all)); std::remove(tmp.c_str()); }
    add_param(p, "learned_prior", prior::loaded() ? "loaded" : "none");
    add_param(p, "cold", routes::cold() ? "1" : "0");
    char d[32]; std::time_t t = std::time(nullptr); std::strftime(d, sizeof d, "%Y-%m-%dT%H:%M:%S", std::gmtime(&t)); add_param(p, "utc", d);
    return p;
}
bool write_params_sidecar(const std::string& table_path, const ParamList& p) {
    std::ofstream o(table_path + ".params"); if (!o) return false;
    for (const auto& kv : p) o << kv.first << "=" << kv.second << "\n";
    return static_cast<bool>(o);
}
}  // namespace logds::AGREE::coo
