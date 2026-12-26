#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/hw/machine.hpp"
#include "logds/AGREE/hw/fingerprint.hpp"

#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/csf_simd.hpp"
#include "logds/AGREE/hw/cache_probe.hpp"

#include <magic_enum/magic_enum.hpp>

#include <algorithm>
#include <utility>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <vector>

#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

namespace logds::AGREE::coo::machine {
namespace {
std::string g_path_override;
logds::sync::Mutex g_mu;
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; }
}  // namespace

std::string config_path() {
    { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); if (!g_path_override.empty()) return g_path_override; }
    if (const char* e = std::getenv("LOGDS_MACHINE"); e && *e) return e;
#ifdef LOGDS_PROJECT_DIR
    return std::string(LOGDS_PROJECT_DIR) + "/config/machine.conf";   // inside the project (set by CMake): the same file for every program built from this tree
#else
    return "config/machine.conf";
#endif
}
void set_config_path(const std::string& path) { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); g_path_override = path; }

namespace {
// every constant of the file: its name and the member it sets (one table for is_machine_param, parse_text and the writer)
struct Field { const char* name; double Machine::* member; };
constexpr Field kFields[] = {
    {"llc_cells", &Machine::llc_cells}, {"hp4_us", &Machine::hp4_us}, {"hp2_us", &Machine::hp2_us}, {"routes.min_dflops", &Machine::min_dflops},
    {"l1_bytes", &Machine::l1_bytes}, {"l2_bytes", &Machine::l2_bytes}, {"l3_bytes", &Machine::l3_bytes}, {"llc_eff_cells", &Machine::llc_eff_cells}, {"l3_knee_bytes", &Machine::l3_knee_bytes}, {"l3_sat_bytes", &Machine::l3_sat_bytes}, {"l1_ns", &Machine::l1_ns}, {"dram_ns", &Machine::dram_ns},
    {"simd_f32_lanes", &Machine::simd_f32_lanes}, {"simd_f64_lanes", &Machine::simd_f64_lanes}, {"plan.l3_bytes", &Machine::plan_l3_bytes}};
}  // namespace

// "lat_ns_<k>": the latency curve at 2^k bytes
bool lat_index(const std::string& n, int& i) {
    if (n.rfind("lat_ns_", 0) != 0) return false;
    const int k = std::atoi(n.c_str() + 7); i = k - Machine::kLatMinLog2;
    return i >= 0 && i < Machine::kLatN;
}
// "op_<OpKind>": the arithmetic op costs (enumerator text through magic_enum, parsed once here at the edge)
bool op_index(const std::string& n, int& i) {
    if (n.rfind("op_", 0) != 0) return false;
    const auto e = magic_enum::enum_cast<OpKind>(n.substr(3)); if (!e || *e == OpKind::Count) return false;
    i = static_cast<int>(*e); return true;
}
// "bw_rd_<k>" / "bw_rw_<k>": streaming bandwidth at 2^k bytes
bool bw_index(const std::string& n, bool& rw, int& i) {
    if (n.rfind("bw_rd_", 0) == 0) rw = false; else if (n.rfind("bw_rw_", 0) == 0) rw = true; else return false;
    i = std::atoi(n.c_str() + 6) - Machine::kBwMinLog2; return i >= 0 && i < Machine::kBwN;
}
// "latp_ns_<k>": the parallel-chase curve at 2^k bytes
bool latp_index(const std::string& n, int& i) {
    if (n.rfind("latp_ns_", 0) != 0) return false;
    i = std::atoi(n.c_str() + 8) - Machine::kLatMinLog2; return i >= 0 && i < Machine::kLatN;
}
bool latp4k_index(const std::string& n, int& i) {
    if (n.rfind("latp4k_ns_", 0) != 0) return false;
    i = std::atoi(n.c_str() + 10) - Machine::kLatMinLog2; return i >= 0 && i < Machine::kLatN;
}
bool bw2_index(const std::string& n, bool& rw, int& si, int& ri) {
    if (n.rfind("bw2_rd_", 0) != 0 && n.rfind("bw2_rw_", 0) != 0) return false;
    rw = n[4] == 'r' && n[5] == 'w'; const auto u = n.find('_', 7); if (u == std::string::npos) return false;
    si = std::atoi(n.c_str() + 7) - Machine::kSpanMinLog2; const int rl = std::atoi(n.c_str() + u + 1); ri = -1;
    for (int j = 0; j < Machine::kRunN; ++j) if (Machine::kRunLog2[j] == rl) ri = j;
    return si >= 0 && si < Machine::kSpanN && ri >= 0;
}
bool bw3_index(const std::string& n, int& ti, int& ri, int& ki) {
    if (n.rfind("bw3_", 0) != 0) return false;
    const auto u1 = n.find('_', 4); if (u1 == std::string::npos) return false; const auto u2 = n.find('_', u1 + 1); if (u2 == std::string::npos) return false;
    const int t = std::atoi(n.c_str() + 4), r = std::atoi(n.c_str() + u1 + 1), k = std::atoi(n.c_str() + u2 + 1);
    ti = (t - Machine::kTouchMinLog2) / 2; if (t < Machine::kTouchMinLog2 || (t - Machine::kTouchMinLog2) % 2 || ti >= Machine::kTouchN) return false;
    ri = -1; ki = -1; for (int j = 0; j < Machine::kRatioN; ++j) if (Machine::kRatioLog2[j] == r) ri = j; for (int j = 0; j < Machine::kRunN; ++j) if (Machine::kRunLog2[j] == k) ki = j;
    return ri >= 0 && ki >= 0;
}
bool is_machine_param(const std::string& n) { int i3, j3, k3; if (bw3_index(n, i3, j3, k3)) return true; int i2, j2; bool rw2; if (bw2_index(n, rw2, i2, j2)) return true; int i; bool rw; if (n == "overlap_p" || n == "mlp_chains" || n == "rob_uops" || latp4k_index(n, i) || latp_index(n, i) || lat_index(n, i) || op_index(n, i) || bw_index(n, rw, i)) return true; for (const Field& f : kFields) if (n == f.name) return true; return false; }

bool parse_text(const std::string& text, Machine& m) {
    std::istringstream in(text); std::string line; bool any = false;
    while (std::getline(in, line)) {
        if (const auto c = line.find('#'); c != std::string::npos) line.resize(c);
        std::istringstream s(line); std::string kw, k; double v;
        if (!(s >> kw >> k >> v) || kw != "param") continue;
        bool known = false;
        if (int li; lat_index(k, li)) { m.lat_ns[li] = v; any = true; continue; }
        if (int oi; op_index(k, oi)) { m.op_ns[oi] = v; any = true; continue; }
        if (k == "overlap_p") { m.overlap_p = v; any = true; continue; }
        { int si = 0, ri = 0; bool rw = false; if (bw2_index(k, rw, si, ri)) { (rw ? m.bw2_rw : m.bw2_rd)[si][ri] = v; any = true; continue; } }
        { int ti = 0, ri = 0, ki = 0; if (bw3_index(k, ti, ri, ki)) { m.bw3[ti][ri][ki] = v; any = true; continue; } }
        if (k == "mlp_chains") { m.mlp_chains = v; any = true; continue; }
        if (k == "rob_uops") { m.rob_uops = v; any = true; continue; }
        if (int pi; latp_index(k, pi)) { m.latp_ns[pi] = v; any = true; continue; }
        if (int pk; latp4k_index(k, pk)) { m.latp4k_ns[pk] = v; any = true; continue; }
        { int bi = 0; bool rw = false; if (bw_index(k, rw, bi)) { (rw ? m.bw_rw : m.bw_rd)[bi] = v; any = true; continue; } }
        for (const Field& f : kFields) if (k == f.name) { m.*(f.member) = v; known = true; break; }
        if (!known) continue;
        any = true;
    }
    return any;
}
bool load(const std::string& path, Machine& m) {
    std::ifstream f(path); if (!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    return parse_text(ss.str(), m);
}
bool store(const std::string& path, const std::string& name, double value) {
    std::vector<std::string> lines; { std::ifstream f(path); std::string l; while (std::getline(f, l)) lines.push_back(l); }
    std::ostringstream nv; nv.precision(10); nv << "param " << name << " " << value;
    bool done = false;
    for (std::string& l : lines) { std::istringstream s(l.substr(0, l.find('#'))); std::string kw, k; if ((s >> kw >> k) && kw == "param" && k == name) { l = nv.str(); done = true; } }
    if (!done) lines.push_back(nv.str());
    std::error_code ec; std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    const std::string tmp = path + ".tmp";
    { std::ofstream f(tmp); if (!f) return false; for (const auto& l : lines) f << l << "\n"; if (!f) return false; }
    std::filesystem::rename(tmp, path, ec); return !ec;
}
double Machine::llc_spill(double bytes) const {
    if (!(bytes > 0) || l3_sat_bytes <= l3_knee_bytes) return bytes > l3_knee_bytes ? 1.0 : 0.0;
    const double t = (std::log2(bytes) - std::log2(l3_knee_bytes)) / (std::log2(l3_sat_bytes) - std::log2(l3_knee_bytes));
    return std::clamp(t, 0.0, 1.0);
}
// Overlap exponent: T(k) = (T_core(k)^p + T_stream^p)^(1/p) with T_core(k) = max(k FMAs, 1 load, 1 store) per vector from the op costs and T_stream the measured k = 0 copy at the same working set;
// p minimises the squared LOG error over k in {1..64} and arrays of 1, 4 and 32 MiB each (1D grid 1..8). p -> infinity is full overlap (max), p = 1 none (sum).
double fit_overlap_exponent(const Machine& m) {
    const int ks[] = {1, 2, 4, 8, 16, 32, 64}; const std::size_t sizes[] = {std::size_t(1) << 20, std::size_t(4) << 20, std::size_t(32) << 20};   // k up to 64: T_core(64) = 10 ns exceeds a DRAM copy (5 ns), so both regimes are present
    struct Pt { double core, stream, meas; }; std::vector<Pt> pts;
    for (const std::size_t b : sizes) {
        const double t0 = csf::simd::stream_fma_ns(0, b); if (t0 <= 0) continue;
        for (const int k : ks) { const double meas = csf::simd::stream_fma_ns(k, b); if (meas <= 0) continue;
            pts.push_back({std::max({k * m.op(OpKind::VFmaTp), m.op(OpKind::VLoadTp), m.op(OpKind::VStoreTp)}), t0, meas}); }
    }
    double bp = 3.0, be = 1e300;
    for (double p = 1.0; p <= 8.0001; p += 0.1) { double e = 0; for (const Pt& q : pts) { const double d = std::log(std::pow(std::pow(q.core, p) + std::pow(q.stream, p), 1.0 / p) / q.meas); e += d * d; } if (!pts.empty() && e < be) { be = e; bp = p; } }
    return pts.empty() ? 0.0 : bp;
}
static double interp_par(const double* a, double bytes) {
    int first = -1, last = -1; for (int i = 0; i < Machine::kLatN; ++i) if (a[i] > 0) { if (first < 0) first = i; last = i; }
    if (first < 0) return 0.0; if (first == last) return a[first];
    const double x = std::clamp(std::log2(std::max(bytes, 1.0)) - Machine::kLatMinLog2, static_cast<double>(first), static_cast<double>(last));
    int i = std::min(static_cast<int>(x), last - 1); while (i < last - 1 && a[i + 1] <= 0) ++i;
    int j = i + 1; while (j < last && a[j] <= 0) ++j;
    if (a[i] <= 0) return a[j];
    const double t = std::clamp((x - i) / static_cast<double>(j - i), 0.0, 1.0);
    return std::exp(std::log(a[i]) + t * (std::log(a[j]) - std::log(a[i])));
}
double Machine::span_gbs(double touched_bytes, double span_bytes, double run_bytes) const {
    bool any = false; for (int i = 0; i < kTouchN; ++i) for (int j = 0; j < kRatioN; ++j) for (int k = 0; k < kRunN; ++k) any = any || bw3[i][j][k] > 0; if (!any) return 0.0;
    auto pos = [](double x, const double* ax, int n) { x = std::clamp(x, ax[0], ax[n - 1]); int i = 0; while (i < n - 2 && x > ax[i + 1]) ++i; return std::pair<int, double>(i, (x - ax[i]) / (ax[i + 1] - ax[i])); };
    double ta[kTouchN], ra[kRatioN], ka[kRunN]; for (int i = 0; i < kTouchN; ++i) ta[i] = kTouchMinLog2 + 2 * i; for (int j = 0; j < kRatioN; ++j) ra[j] = kRatioLog2[j]; for (int k = 0; k < kRunN; ++k) ka[k] = kRunLog2[k];
    const auto [i, ti] = pos(std::log2(std::max(touched_bytes, 1.0)), ta, kTouchN); const auto [j, tj] = pos(std::log2(std::max(span_bytes, touched_bytes) / std::max(touched_bytes, 1.0)), ra, kRatioN); const auto [k, tk] = pos(std::log2(std::max(run_bytes, 1.0)), ka, kRunN);
    double v = 0; for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) for (int c = 0; c < 2; ++c) v += (a ? ti : 1 - ti) * (b ? tj : 1 - tj) * (c ? tk : 1 - tk) * bw3[i + a][j + b][k + c]; return v;
}
double Machine::chunk_gbs(bool rw, double span_bytes, double run_bytes) const {
    const auto& g = rw ? bw2_rw : bw2_rd; bool any = false; for (int i = 0; i < kSpanN; ++i) for (int j = 0; j < kRunN; ++j) any = any || g[i][j] > 0; if (!any) return 0.0;
    const double ls = std::clamp(std::log2(std::max(span_bytes, 1.0)), double(kSpanMinLog2), double(kSpanMinLog2 + kSpanN - 1)), lr = std::clamp(std::log2(std::max(run_bytes, 1.0)), double(kRunLog2[0]), double(kRunLog2[kRunN - 1]));
    int s0 = std::min(kSpanN - 2, static_cast<int>(ls) - kSpanMinLog2); s0 = std::max(s0, 0); const double ts = ls - (kSpanMinLog2 + s0);
    int r0 = 0; while (r0 < kRunN - 2 && lr > kRunLog2[r0 + 1]) ++r0; const double tr = (lr - kRunLog2[r0]) / double(kRunLog2[r0 + 1] - kRunLog2[r0]);
    const double a = g[s0][r0] * (1 - tr) + g[s0][r0 + 1] * tr, b = g[s0 + 1][r0] * (1 - tr) + g[s0 + 1][r0 + 1] * tr; return a * (1 - ts) + b * ts;
}
double Machine::latency_par4k_ns(double bytes) const { return interp_par(latp4k_ns, bytes); }
double Machine::latency_par_ns(double bytes) const {
    int first = -1, last = -1; for (int i = 0; i < kLatN; ++i) if (latp_ns[i] > 0) { if (first < 0) first = i; last = i; }
    if (first < 0) return 0.0; if (first == last) return latp_ns[first];
    const double x = std::clamp(std::log2(std::max(bytes, 1.0)) - kLatMinLog2, static_cast<double>(first), static_cast<double>(last));
    int i = std::min(static_cast<int>(x), last - 1); while (i < last - 1 && latp_ns[i + 1] <= 0) ++i;
    int j = i + 1; while (j < last && latp_ns[j] <= 0) ++j;
    if (latp_ns[i] <= 0) return latp_ns[j];
    const double t = std::clamp((x - i) / static_cast<double>(j - i), 0.0, 1.0);
    return std::exp(std::log(latp_ns[i]) + t * (std::log(latp_ns[j]) - std::log(latp_ns[i])));
}
double Machine::latency_ns(double bytes) const {
    int first = -1, last = -1; for (int i = 0; i < kLatN; ++i) if (lat_ns[i] > 0) { if (first < 0) first = i; last = i; }
    if (first < 0) return l1_ns + (dram_ns - l1_ns) * llc_spill(bytes);                       // no curve measured: the two ends blended by the spill fraction
    const double x = std::clamp(std::log2(std::max(bytes, 1.0)) - kLatMinLog2, static_cast<double>(first), static_cast<double>(last));
    int i = std::min(static_cast<int>(x), last - 1 < first ? first : last - 1); if (last == first) return lat_ns[first];
    while (i < last - 1 && lat_ns[i + 1] <= 0) ++i;
    int j = i + 1; while (j < last && lat_ns[j] <= 0) ++j;                                    // unmeasured nodes are skipped
    if (lat_ns[i] <= 0) return lat_ns[j];
    const double t = std::clamp((x - i) / static_cast<double>(j - i), 0.0, 1.0);
    return std::exp(std::log(lat_ns[i]) + t * (std::log(lat_ns[j]) - std::log(lat_ns[i])));
}
double Machine::stream_gbs(bool rw, double bytes) const {
    const double* a = rw ? bw_rw : bw_rd; int first = -1, last = -1;
    for (int i = 0; i < kBwN; ++i) if (a[i] > 0) { if (first < 0) first = i; last = i; }
    if (first < 0) return 0.0;
    const double x = std::clamp(std::log2(std::max(bytes, 1.0)) - kBwMinLog2, static_cast<double>(first), static_cast<double>(last));
    int i = std::min(static_cast<int>(x), std::max(first, last - 1)); if (last == first) return a[first];
    while (i < last - 1 && a[i + 1] <= 0) ++i;
    int j = i + 1; while (j < last && a[j] <= 0) ++j;
    if (a[i] <= 0) return a[j];
    const double t = std::clamp((x - i) / static_cast<double>(j - i), 0.0, 1.0);
    return std::exp(std::log(a[i]) + t * (std::log(a[j]) - std::log(a[i])));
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

// A timing of page faults is noisy upwards (interrupts, a busy neighbour): the estimate is the lower quartile of a batch of fresh mappings, and batches are repeated, after a warm-up, until two consecutive batches
// agree within `tol` (at most `max_batches`); the agreement reached is written next to the value, so a file never holds a number that was not reproduced.
namespace {
struct Est { double v = 0, spread = 1; int batches = 0; bool ok = false; };
template <class F> Est stable(F&& one, int per_batch, int max_batches, double tol) {
    Est e; double prev = 0; one();   // warm-up: the first mapping pays the allocator and the page-table growth
    for (int b = 1; b <= max_batches; ++b) {
        std::vector<double> v; for (int i = 0; i < per_batch; ++i) { const double x = one(); if (x > 0) v.push_back(x); }
        if (v.empty()) return e;
        std::sort(v.begin(), v.end()); const double q = v[v.size() / 4]; e.batches = b;
        if (b > 1) { e.spread = std::abs(q - prev) / std::max(q, prev); if (e.spread <= tol) { e.v = std::min(q, prev); e.ok = true; return e; } }
        prev = q; e.v = q;
    }
    return e;   // not reproduced within tol: the last batch, flagged
}
}  // namespace

Machine calibrate_machine(const std::string& path, std::string* note) {
    Machine m; std::ostringstream acc;
    const double tol = 0.05; bool huge_all = true;
    // 4 KiB pages: 64 MiB, one touch per page
    { const Est e = stable([] { return touch_us_per_page(std::size_t(64) << 20, static_cast<std::size_t>(sysconf(_SC_PAGESIZE) > 0 ? sysconf(_SC_PAGESIZE) : 4096), false, nullptr); }, 9, 8, tol);
      if (e.v > 0) { m.hp4_us = e.v; acc << "hp4_us " << e.v << (e.ok ? " (reproduced to " : " (NOT reproduced: ") << e.spread * 100 << "% over " << e.batches << " batches); "; } else acc << "hp4_us default (mmap failed); "; }
    // 2 MiB pages: 128 MiB = 64 huge pages per mapping, one touch each, only if the kernel really gives huge pages
    { const Est e = stable([&] { bool u = false; const double x = touch_us_per_page(std::size_t(128) << 20, std::size_t(2) << 20, true, &u); huge_all = huge_all && u; return x; }, 9, 8, tol);
      if (e.v > 0 && huge_all) { m.hp2_us = e.v; acc << "hp2_us " << e.v << (e.ok ? " (reproduced to " : " (NOT reproduced: ") << e.spread * 100 << "% over " << e.batches << " batches); "; }
      else { m.hp2_us = std::max(m.hp2_us, 512.0 * m.hp4_us * 0.25); acc << "hp2_us NOT measurable (no transparent huge pages here): estimated as a quarter of 512 small-page touches (" << m.hp2_us << "); "; } }
    // vector width of the active Highway target
    m.simd_f32_lanes = static_cast<double>(csf::simd::lanes_f32()); m.simd_f64_lanes = static_cast<double>(csf::simd::lanes_f64());
    acc << "simd " << csf::simd::target_name() << " (" << m.simd_f32_lanes << " f32 lanes); ";
    // arithmetic op costs of the active target (Highway): latency chains and 8-chain throughput, pinned to the current CPU, min of 5 loops each
    { cpu_set_t old; const bool pinned = sched_getaffinity(0, sizeof old, &old) == 0;
      if (const int cpu = sched_getcpu(); pinned && cpu >= 0) { cpu_set_t one; CPU_ZERO(&one); CPU_SET(cpu, &one); sched_setaffinity(0, sizeof one, &one); }
      for (int i = 0; i < kOpN; ++i) m.op_ns[i] = csf::simd::op_ns(i, 4'000'000);
      if (pinned) sched_setaffinity(0, sizeof old, &old);
      acc << "ops (ns): vfma tp " << m.op(OpKind::VFmaTp) << " lat " << m.op(OpKind::VFmaLat) << ", vdiv tp " << m.op(OpKind::VDivTp) << ", scalar add lat " << m.op(OpKind::SAddLat) << "; "; }
    // streaming bandwidth curves (sequential Highway sweeps, pinned): the throughput counterpart of the latency curve
    { cpu_set_t old; const bool pinned = sched_getaffinity(0, sizeof old, &old) == 0;
      if (const int cpu = sched_getcpu(); pinned && cpu >= 0) { cpu_set_t one; CPU_ZERO(&one); CPU_SET(cpu, &one); sched_setaffinity(0, sizeof one, &one); }
      for (int i = 0; i < Machine::kBwN; ++i) { const std::size_t b = std::size_t(1) << (Machine::kBwMinLog2 + i); m.bw_rd[i] = csf::simd::stream_gbs(0, b); m.bw_rw[i] = csf::simd::stream_gbs(1, b); }
      for (int i = 0; i < Machine::kSpanN; ++i) for (int j = 0; j < Machine::kRunN; ++j) { const std::size_t sp = std::size_t(1) << (Machine::kSpanMinLog2 + i), rn = std::size_t(1) << Machine::kRunLog2[j]; m.bw2_rd[i][j] = csf::simd::chunk_gbs(0, sp, rn); m.bw2_rw[i][j] = csf::simd::chunk_gbs(1, sp, rn); }
      for (int i = 0; i < Machine::kTouchN; ++i) for (int j = 0; j < Machine::kRatioN; ++j) for (int k = 0; k < Machine::kRunN; ++k) { const std::size_t t = std::size_t(1) << (Machine::kTouchMinLog2 + 2 * i), sp = std::min<std::size_t>(t << Machine::kRatioLog2[j], std::size_t(1) << 28); m.bw3[i][j][k] = csf::simd::span_gbs(t, sp, std::size_t(1) << Machine::kRunLog2[k]); }
      if (pinned) sched_setaffinity(0, sizeof old, &old);
      acc << "stream GB/s read 4K/1M/128M: " << m.bw_rd[0] << "/" << m.bw_rd[8] << "/" << m.bw_rd[15] << "; "; }
    // memory-level parallelism: the same cycle walked by 12 chains; and the core-vs-stream overlap exponent from the FMA-per-load sweep. Pinned like the others.
    { cpu_set_t old; const bool pinned = sched_getaffinity(0, sizeof old, &old) == 0;
      if (const int cpu = sched_getcpu(); pinned && cpu >= 0) { cpu_set_t one; CPU_ZERO(&one); CPU_SET(cpu, &one); sched_setaffinity(0, sizeof one, &one); }
      { const MlpProfile mp = probe_mlp(); m.mlp_chains = mp.chains; const RobProfile rp = probe_rob(); m.rob_uops = rp.rob_uops; }       // saturation chain count and reorder-buffer size first: the latency curves below are walked with that many chains
      const int chains = m.mlp_chains >= 1 ? static_cast<int>(m.mlp_chains) : 12;
      for (int i = 0; i < Machine::kLatN; ++i) { const std::size_t b = std::size_t(1) << (Machine::kLatMinLog2 + i); m.latp_ns[i] = chase_parallel_ns(b, b > (std::size_t(8) << 20) ? 600000 : 3000000, chains, 3, true); m.latp4k_ns[i] = chase_parallel_ns(b, b > (std::size_t(8) << 20) ? 600000 : 3000000, chains, 3, false); }
      m.overlap_p = fit_overlap_exponent(m);
      if (pinned) sched_setaffinity(0, sizeof old, &old);
      acc << "MLP chase 32K/32M: " << m.latp_ns[3] << "/" << m.latp_ns[13] << " ns, overlap p " << m.overlap_p << "; "; }
    // effective cache capacities and latencies: a pointer-chase sweep (cache_probe.hpp)
    bool llc_measured = false;
    { const CacheProfile cp = profile_caches();
      m.l1_bytes = cp.l1_bytes; m.l2_bytes = cp.l2_bytes; m.l3_bytes = cp.l3_bytes; m.l3_knee_bytes = cp.l3_knee_bytes; m.l3_sat_bytes = cp.l3_sat_bytes; m.l1_ns = cp.l1_ns; m.dram_ns = cp.dram_ns;

      llc_measured = cp.cliffs_found >= 3;
      for (int i = 0; i < Machine::kLatN; ++i) {   // the curve at 2^k bytes: log-linear interpolation of the measured samples
          const double lx = Machine::kLatMinLog2 + i; const auto& c = cp.curve; double v = 0;
          if (c.size() >= 2) { std::size_t a = 0; while (a + 2 < c.size() && std::log2(static_cast<double>(c[a + 1].bytes)) < lx) ++a;
              const double x0 = std::log2(static_cast<double>(c[a].bytes)), x1 = std::log2(static_cast<double>(c[a + 1].bytes)), t = std::clamp((lx - x0) / (x1 - x0), 0.0, 1.0);
              v = std::exp(std::log(c[a].ns) + t * (std::log(c[a + 1].ns) - std::log(c[a].ns))); }
          m.lat_ns[i] = v; }
      acc << "caches: " << cp.cliffs_found << " of 3 cliffs measured (L1 " << cp.l1_bytes / 1024 << " KiB, L2 " << cp.l2_bytes / 1024 << " KiB, L3 " << cp.l3_bytes / 1024 / 1024 << " MiB (window " << cp.l3_knee_bytes / 1024 / 1024 << " - " << cp.l3_sat_bytes / 1024 / 1024 << " MiB); " << cp.l1_ns << " ns -> " << cp.dram_ns << " ns); "; }
    // llc_cells (sysconf: the whole host's L3, 260 MiB here) stays what the shipped models were fitted with; the measured window goes to llc_eff_cells
    {
#ifdef _SC_LEVEL3_CACHE_SIZE
    { const long b = sysconf(_SC_LEVEL3_CACHE_SIZE); if (b > 0) { m.llc_cells = static_cast<double>(b) / 4.0; acc << "llc_cells from sysconf (" << b << " bytes); "; } else acc << "llc_cells default (sysconf has no L3 size); "; }
#else
    acc << "llc_cells default; ";
#endif
    }
    if (llc_measured) { m.llc_eff_cells = m.l3_bytes / 4.0; acc << "llc_eff_cells from the measured L3 window (" << m.l3_bytes / 1048576 << " MiB); "; }
    std::error_code ec; std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    const std::string tmp = path + ".tmp";
    { std::ofstream f(tmp); const std::time_t t = std::time(nullptr);
      f << "# logds machine constants - written by tune_routes (calibrate_machine); read by machine::Machine() everywhere\n# " << std::ctime(&t)
        << "# " << acc.str() << "\n"
        << "param llc_cells " << m.llc_cells << "\nparam hp4_us " << m.hp4_us << "\nparam hp2_us " << m.hp2_us << "\n"
        << "param routes.min_dflops " << m.min_dflops << "\n";
      for (int i = 0; i < Machine::kLatN; ++i) if (m.lat_ns[i] > 0) f << "param lat_ns_" << Machine::kLatMinLog2 + i << " " << m.lat_ns[i] << "\n";
      for (int i = 0; i < Machine::kLatN; ++i) if (m.latp_ns[i] > 0) f << "param latp_ns_" << Machine::kLatMinLog2 + i << " " << m.latp_ns[i] << "\n";
      for (int i = 0; i < Machine::kLatN; ++i) if (m.latp4k_ns[i] > 0) f << "param latp4k_ns_" << Machine::kLatMinLog2 + i << " " << m.latp4k_ns[i] << "\n";
      if (m.overlap_p > 0) f << "param overlap_p " << m.overlap_p << "\n";
      for (int i = 0; i < Machine::kSpanN; ++i) for (int j = 0; j < Machine::kRunN; ++j) { if (m.bw2_rd[i][j] > 0) f << "param bw2_rd_" << Machine::kSpanMinLog2 + i << "_" << Machine::kRunLog2[j] << " " << m.bw2_rd[i][j] << "\n"; if (m.bw2_rw[i][j] > 0) f << "param bw2_rw_" << Machine::kSpanMinLog2 + i << "_" << Machine::kRunLog2[j] << " " << m.bw2_rw[i][j] << "\n"; }
      for (int i = 0; i < Machine::kTouchN; ++i) for (int j = 0; j < Machine::kRatioN; ++j) for (int k = 0; k < Machine::kRunN; ++k) if (m.bw3[i][j][k] > 0) f << "param bw3_" << Machine::kTouchMinLog2 + 2 * i << "_" << Machine::kRatioLog2[j] << "_" << Machine::kRunLog2[k] << " " << m.bw3[i][j][k] << "\n";
      if (m.mlp_chains > 0) f << "param mlp_chains " << m.mlp_chains << "\n";
      if (m.rob_uops > 0) f << "param rob_uops " << m.rob_uops << "\n";
      for (int i = 0; i < Machine::kBwN; ++i) { if (m.bw_rd[i] > 0) f << "param bw_rd_" << Machine::kBwMinLog2 + i << " " << m.bw_rd[i] << "\n"; if (m.bw_rw[i] > 0) f << "param bw_rw_" << Machine::kBwMinLog2 + i << " " << m.bw_rw[i] << "\n"; }
      for (int i = 0; i < kOpN; ++i) if (m.op_ns[i] > 0) f << "param op_" << magic_enum::enum_name(static_cast<OpKind>(i)) << " " << m.op_ns[i] << "\n";
      for (const Field& fl : kFields) { const std::string n = fl.name; if (n == "llc_cells" || n == "hp4_us" || n == "hp2_us" || n == "routes.min_dflops" || (n == "plan.l3_bytes" && m.plan_l3_bytes <= 0)) continue; f << "param " << n << " " << m.*(fl.member) << "\n"; } }
    std::filesystem::rename(tmp, path, ec);
    m.from_file = true; if (note) *note = acc.str();
    return m;
}

// The profile is trusted only on the machine (and in the conditions) it was measured in: config/machine.fingerprint holds the hardware identity and the speed-state ranges seen while profiling.
// A missing fingerprint, another CPU / cache / page geometry, or a core / DRAM speed outside the recorded range means the file describes something else: the old profile is kept as
// <file>.<time>.bak, the built-in calibration runs again, and the stages that scripts own (probe_kernel_cost profile, the Python calibrators) are recorded as pending in the fingerprint file for
// kernel_descriptors/reprofile.py to run. `force` re-measures regardless.
Machine ensure_machine(bool force, std::string* note) {
    const std::string path = config_path(), fpp = fingerprint_path(path); std::string why = "forced";
    if (!force) {
        const MachineStatus st = check_fingerprint(fpp, &why);
        Machine m;
        if ((st == MachineStatus::Match || st == MachineStatus::Incomplete) && load(path, m)) { if (note) *note = "read " + path + (st == MachineStatus::Incomplete ? " (" + why + ")" : std::string()); m.from_file = true; return m; }
    }
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) { std::filesystem::copy_file(path, path + "." + std::to_string(static_cast<long long>(std::time(nullptr))) + ".bak", ec); }
    Machine m = calibrate_machine(path, note);
    write_fingerprint(fpp, hardware_fingerprint(), sample_soft_range(), "probe_profile probe_extras window gustavson copy loopstart alloc");
    if (note) *note += "; re-measured because: " + why + " (old profile saved as .bak; script stages pending, see " + fpp + ")";
    return m;
}

}  // namespace logds::AGREE::coo::machine
