#include "logds/AGREE/hw/fingerprint.hpp"
#include "logds/AGREE/hw/cache_probe.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_simd.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>
#include <vector>

#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace logds::AGREE::coo::machine {
namespace {
constexpr std::uint64_t kMask52 = (std::uint64_t(1) << 52) - 1;
std::uint64_t fnv(const std::string& s, std::uint64_t h = 1469598103934665603ull) { for (const unsigned char c : s) { h ^= c; h *= 1099511628211ull; } return h; }
std::string trim(const std::string& s) { const auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n"); return a == std::string::npos ? std::string() : s.substr(a, b - a + 1); }
std::string slurp(const std::string& p) { std::ifstream f(p); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }

// the CPU as the OS describes it (first logical CPU): identification and feature flags only, never anything that varies at run time (MHz, bogomips)
std::string cpu_text(std::string* desc) {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo"); std::string l, out; static const char* keys[] = {"vendor_id", "cpu family", "model", "model name", "stepping", "flags", "Features", "CPU implementer", "CPU architecture", "CPU variant", "CPU part", "CPU revision"};
    while (std::getline(f, l)) {
        if (l.empty()) { if (!out.empty()) break; continue; }
        const auto c = l.find(':'); if (c == std::string::npos) continue;
        const std::string k = trim(l.substr(0, c)), v = trim(l.substr(c + 1));
        for (const char* key : keys) if (k == key) { out += k + "=" + v + ";"; if (k == "model name" && desc) *desc = v; }
    }
    if (!out.empty()) return out;
#elif defined(__APPLE__)
    char buf[256]; std::size_t n = sizeof buf;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &n, nullptr, 0) == 0) { if (desc) *desc = buf; return std::string("brand=") + buf; }
#endif
    return "unknown";
}

long parse_size(const std::string& s) {      // "32K", "1280K", "260M", "2G" or plain bytes
    if (s.empty()) return 0; char* e = nullptr; const double v = std::strtod(s.c_str(), &e); long mul = 1;
    if (e && (*e == 'K' || *e == 'k')) mul = 1024; else if (e && (*e == 'M' || *e == 'm')) mul = 1024 * 1024; else if (e && (*e == 'G' || *e == 'g')) mul = 1024L * 1024 * 1024;
    return static_cast<long>(v * mul);
}
long sysfs_cache(int level, bool data) {     // data: the L1 data cache; otherwise the unified cache of `level`
    for (int i = 0; i < 8; ++i) {
        const std::string d = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(i) + "/";
        const std::string lv = trim(slurp(d + "level")); if (lv.empty()) break;
        if (std::atoi(lv.c_str()) != level) continue;
        const std::string ty = trim(slurp(d + "type"));
        if (data ? ty == "Data" : (ty == "Unified" || ty == "Data")) return parse_size(trim(slurp(d + "size")));
    }
    return 0;
}
int thp_mode() {
    const std::string s = slurp("/sys/kernel/mm/transparent_hugepage/enabled"); const auto a = s.find('['), b = s.find(']');
    if (a == std::string::npos || b == std::string::npos) return -1;
    const std::string m = s.substr(a + 1, b - a - 1); return m == "never" ? 0 : m == "madvise" ? 1 : m == "always" ? 2 : -1;
}
double median(std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
void nap(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
double clock_sample() { return logds::AGREE::csf::simd::op_ns(4, 2'000'000); }                                   // op 4 = VFmaTp: the profile's own FMA throughput measurement
double dram_sample() { return chase_parallel_ns(std::size_t(64) << 20, 200'000, 1, 1, false); }                    // one dependent hop, 64 MiB, ordinary pages
std::map<std::string, std::string> read_kv(const std::string& path) {
    std::map<std::string, std::string> m; std::ifstream f(path); std::string l;
    while (std::getline(f, l)) { if (l.empty() || l[0] == '#') continue; const auto sp = l.find(' '); if (sp == std::string::npos) continue; m[l.substr(0, sp)] = trim(l.substr(sp + 1)); }
    return m;
}
}  // namespace

Fingerprint hardware_fingerprint() {
    Fingerprint fp; const std::string cpu = cpu_text(&fp.cpu_desc); fp.cpu_hash = fnv(cpu) & kMask52;
    fp.page = sysconf(_SC_PAGESIZE);
    long line = 0, l1 = 0, l2 = 0, l3 = 0;
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
    line = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
#endif
#ifdef _SC_LEVEL1_DCACHE_SIZE
    l1 = sysconf(_SC_LEVEL1_DCACHE_SIZE);
#endif
#ifdef _SC_LEVEL2_CACHE_SIZE
    l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
#endif
#ifdef _SC_LEVEL3_CACHE_SIZE
    l3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
#endif
    if (line <= 0) line = parse_size(trim(slurp("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size")));
    if (l1 <= 0) l1 = sysfs_cache(1, true);
    if (l2 <= 0) l2 = sysfs_cache(2, false);
    if (l3 <= 0) l3 = sysfs_cache(3, false);
    fp.line = line; fp.l1d = l1; fp.l2 = l2; fp.l3 = l3; fp.ncpu = sysconf(_SC_NPROCESSORS_ONLN); fp.thp = thp_mode();
    std::ostringstream h; h << "cpu=" << fp.cpu_hash << ";page=" << fp.page << ";line=" << fp.line << ";l1d=" << fp.l1d << ";l2=" << fp.l2 << ";l3=" << fp.l3 << ";ncpu=" << fp.ncpu << ";thp=" << fp.thp;
    fp.hard = fnv(h.str()) & kMask52;
    return fp;
}

SoftState sample_soft_state(int samples) {
    std::vector<double> c, d; clock_sample();     // warm-up: the first call pays for page-ins and frequency ramp
    for (int i = 0; i < samples; ++i) { c.push_back(clock_sample()); if (i + 1 < samples) nap(20); }
    for (int i = 0; i < 3; ++i) d.push_back(dram_sample());
    return {median(c), median(d)};
}

SoftRange sample_soft_range(int samples) {
    SoftRange r; std::vector<double> c, d; clock_sample();
    for (int i = 0; i < samples; ++i) { c.push_back(clock_sample()); if (i % 4 == 0) d.push_back(dram_sample()); nap(40); }
    r.clock_lo = *std::min_element(c.begin(), c.end()); r.clock_hi = *std::max_element(c.begin(), c.end());
    r.dram_lo = *std::min_element(d.begin(), d.end()); r.dram_hi = *std::max_element(d.begin(), d.end());
    return r;
}

std::string fingerprint_path(const std::string& conf_path) { return (std::filesystem::path(conf_path).parent_path() / "machine.fingerprint").string(); }

bool write_fingerprint(const std::string& path, const Fingerprint& fp, const SoftRange& r, const std::string& pending) {
    std::error_code ec; std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    const std::string tmp = path + ".tmp";
    { std::ofstream f(tmp); if (!f) return false; const std::time_t t = std::time(nullptr);
      f << "# hardware fingerprint of the machine config/machine.conf was measured on (written by machine::ensure_machine / probe_kernel_cost fingerprint --write)\n# " << std::ctime(&t)
        << "# a hard difference (hash) = another machine: the profile and everything calibrated from it must be measured again; a soft reading outside its range = the conditions drifted\n"
        << "hard " << fp.hard << "\ncpu_hash " << fp.cpu_hash << "\npage " << fp.page << "\nline " << fp.line << "\nl1d " << fp.l1d << "\nl2 " << fp.l2 << "\nl3 " << fp.l3 << "\nncpu " << fp.ncpu << "\nthp " << fp.thp << "\n"
        << "clock_lo " << r.clock_lo << "\nclock_hi " << r.clock_hi << "\ndram_lo " << r.dram_lo << "\ndram_hi " << r.dram_hi << "\n"
        << "cpu_desc " << fp.cpu_desc << "\npending " << pending << "\n"; }
    std::filesystem::rename(tmp, path, ec); return !ec;
}

std::string pending_stages(const std::string& path) { const auto kv = read_kv(path); const auto it = kv.find("pending"); return it == kv.end() ? std::string() : it->second; }

MachineStatus check_fingerprint(const std::string& path, std::string* why, double clock_tol, double dram_tol) {
    const auto kv = read_kv(path);
    if (kv.empty() || !kv.count("hard")) { if (why) *why = "no fingerprint file " + path; return MachineStatus::NoFingerprint; }
    const Fingerprint now = hardware_fingerprint();
    auto num = [&](const char* k) { const auto it = kv.find(k); return it == kv.end() ? -1.0 : std::strtod(it->second.c_str(), nullptr); };
    if (std::strtoull(kv.at("hard").c_str(), nullptr, 10) != now.hard) {
        std::ostringstream o; o << "hardware differs from the profiled machine:";
        auto cmp = [&](const char* k, double v) { if (num(k) != v) o << " " << k << " " << num(k) << " -> " << v << ";"; };
        cmp("cpu_hash", static_cast<double>(now.cpu_hash)); cmp("page", now.page); cmp("line", now.line); cmp("l1d", now.l1d); cmp("l2", now.l2); cmp("l3", now.l3); cmp("ncpu", now.ncpu); cmp("thp", now.thp);
        if (why) *why = o.str() + " now: " + now.cpu_desc; return MachineStatus::HardMismatch;
    }
    const double clo = num("clock_lo"), chi = num("clock_hi"), dlo = num("dram_lo"), dhi = num("dram_hi");
    if (clo > 0 && chi > 0 && dlo > 0 && dhi > 0) {
        const SoftState s = sample_soft_state();
        std::ostringstream o; bool drift = false;
        if (s.clock_ns < clo / clock_tol || s.clock_ns > chi * clock_tol) { drift = true; o << "core speed " << s.clock_ns << " ns/FMA outside [" << clo / clock_tol << ", " << chi * clock_tol << "] seen at profiling;"; }
        if (s.dram_ns < dlo / dram_tol || s.dram_ns > dhi * dram_tol) { drift = true; o << " DRAM hop " << s.dram_ns << " ns outside [" << dlo / dram_tol << ", " << dhi * dram_tol << "] seen at profiling;"; }
        if (drift) { if (why) *why = o.str(); return MachineStatus::SoftDrift; }
    }
    const std::string pend = pending_stages(path);
    if (!pend.empty()) { if (why) *why = "profile stages pending: " + pend; return MachineStatus::Incomplete; }
    if (why) *why = "matches"; return MachineStatus::Match;
}

}  // namespace logds::AGREE::coo::machine
