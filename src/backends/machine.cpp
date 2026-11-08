#include "logds/AGREE/backends/machine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace logds::AGREE::coo::machine {
namespace {
std::string g_path_override;
std::mutex g_mu;
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; }
}  // namespace

std::string config_path() {
    { std::lock_guard<std::mutex> lk(g_mu); if (!g_path_override.empty()) return g_path_override; }
    if (const char* e = std::getenv("LOGDS_MACHINE"); e && *e) return e;
#ifdef LOGDS_PROJECT_DIR
    return std::string(LOGDS_PROJECT_DIR) + "/config/machine.conf";   // inside the project (set by CMake): the same file for every program built from this tree
#else
    return "config/machine.conf";
#endif
}
void set_config_path(const std::string& path) { std::lock_guard<std::mutex> lk(g_mu); g_path_override = path; }

bool is_machine_param(const std::string& n) { return n == "llc_cells" || n == "hp4_us" || n == "hp2_us"; }

bool parse_text(const std::string& text, Machine& m) {
    std::istringstream in(text); std::string line; bool any = false;
    while (std::getline(in, line)) {
        if (const auto c = line.find('#'); c != std::string::npos) line.resize(c);
        std::istringstream s(line); std::string kw, k; double v;
        if (!(s >> kw >> k >> v) || kw != "param") continue;
        if (k == "llc_cells") m.llc_cells = v; else if (k == "hp4_us") m.hp4_us = v; else if (k == "hp2_us") m.hp2_us = v; else continue;
        any = true;
    }
    return any;
}
bool load(const std::string& path, Machine& m) {
    std::ifstream f(path); if (!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    return parse_text(ss.str(), m);
}
Machine::Machine() { from_file = load(config_path(), *this); }

const Machine& current() { static const Machine m; return m; }

namespace {
// one byte per page of a fresh anonymous mapping: the time of the page faults, per page
double touch_us_per_page(std::size_t bytes, std::size_t stride, bool huge, bool* huge_used) {
    const std::size_t align = std::size_t(2) << 20, len = bytes + align;
    void* raw = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return 0.0;
    char* base = reinterpret_cast<char*>((reinterpret_cast<std::uintptr_t>(raw) + align - 1) & ~(align - 1));
#ifdef MADV_HUGEPAGE
    madvise(base, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#endif
    const double t0 = now_us(); std::size_t n = 0;
    for (std::size_t o = 0; o < bytes; o += stride, ++n) base[o] = 1;
    const double t1 = now_us();
    if (huge && huge_used) {   // did the kernel really give huge pages? AnonHugePages of this process grows by about the mapping
        std::ifstream sm("/proc/self/smaps_rollup"); std::string l; long kb = 0;
        while (std::getline(sm, l)) if (l.rfind("AnonHugePages:", 0) == 0) { std::sscanf(l.c_str(), "AnonHugePages: %ld", &kb); break; }
        *huge_used = kb * 1024 >= static_cast<long>(bytes / 2);
    }
    munmap(raw, len);
    return n ? (t1 - t0) / static_cast<double>(n) : 0.0;
}
}  // namespace

Machine calibrate_machine(const std::string& path, std::string* note) {
    Machine m; std::ostringstream acc;
    // 4 KiB pages: 64 MiB, one touch per page, median of 7 fresh mappings
    { std::vector<double> v; for (int i = 0; i < 7; ++i) { const double x = touch_us_per_page(std::size_t(64) << 20, 4096, false, nullptr); if (x > 0) v.push_back(x); }
      if (!v.empty()) { m.hp4_us = median(v); acc << "hp4_us measured (" << m.hp4_us << "); "; } else acc << "hp4_us default (mmap failed); "; }
    // 2 MiB pages: 128 MiB = 64 huge pages per mapping, one touch each, only if the kernel really gives huge pages
    { std::vector<double> v; bool used = true; for (int i = 0; i < 7; ++i) { bool u = false; const double x = touch_us_per_page(std::size_t(128) << 20, std::size_t(2) << 20, true, &u); used = used && u; if (x > 0) v.push_back(x); }
      if (!v.empty() && used) { m.hp2_us = median(v); acc << "hp2_us measured (" << m.hp2_us << "); "; }
      else { m.hp2_us = std::max(m.hp2_us, 512.0 * m.hp4_us * 0.25); acc << "hp2_us NOT measurable (no transparent huge pages here): estimated as a quarter of 512 small-page touches (" << m.hp2_us << "); "; } }
    // last-level cache
#ifdef _SC_LEVEL3_CACHE_SIZE
    { const long b = sysconf(_SC_LEVEL3_CACHE_SIZE); if (b > 0) { m.llc_cells = static_cast<double>(b) / 4.0; acc << "llc_cells from sysconf (" << b << " bytes); "; } else acc << "llc_cells default (sysconf has no L3 size); "; }
#else
    acc << "llc_cells default; ";
#endif
    std::error_code ec; std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    const std::string tmp = path + ".tmp";
    { std::ofstream f(tmp); const std::time_t t = std::time(nullptr);
      f << "# logds machine constants - written by tune_routes (calibrate_machine); read by machine::Machine() everywhere\n# " << std::ctime(&t)
        << "# " << acc.str() << "\n"
        << "param llc_cells " << m.llc_cells << "\nparam hp4_us " << m.hp4_us << "\nparam hp2_us " << m.hp2_us << "\n"; }
    std::filesystem::rename(tmp, path, ec);
    m.from_file = true; if (note) *note = acc.str();
    return m;
}

Machine ensure_machine(bool force, std::string* note) {
    const std::string path = config_path();
    if (!force) { Machine m; if (load(path, m)) { if (note) *note = "read " + path; m.from_file = true; return m; } }
    return calibrate_machine(path, note);
}

}  // namespace logds::AGREE::coo::machine
