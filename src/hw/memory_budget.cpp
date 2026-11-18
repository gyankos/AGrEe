#include "logds/AGREE/hw/memory_budget.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#if defined(_WIN32) || defined(_WIN64)
#define NOMINMAX
#include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__) || defined(__CYGWIN__)
#include <sys/sysinfo.h>
#include <unistd.h>
#endif

namespace logds::AGREE::memory {
namespace {
constexpr unsigned long long kUnknown = 0;
constexpr unsigned long long kFallbackBudget = 1ull << 30;  // 1 GiB when the OS gives no answer
unsigned long long g_test_budget = 0;

#if defined(__linux__) || defined(__CYGWIN__)
unsigned long long read_ull(const char* path) {  // first integer of a file; "max" or a failure -> UINT64_MAX (no limit)
    std::ifstream f(path);
    std::string s;
    if (!(f >> s) || s == "max") return std::numeric_limits<unsigned long long>::max();
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    return end == s.c_str() ? std::numeric_limits<unsigned long long>::max() : v;
}
unsigned long long meminfo_available() {  // MemAvailable counts reclaimable page cache; sysinfo's freeram does not
    std::ifstream f("/proc/meminfo");
    std::string key;
    unsigned long long kb;
    std::string unit;
    while (f >> key >> kb) {
        std::getline(f, unit);
        if (key == "MemAvailable:") return kb * 1024ull;
    }
    return kUnknown;
}
unsigned long long cgroup_headroom() {  // container limit minus usage (cgroup v2, then v1); UINT64_MAX = unlimited / not in a cgroup
    constexpr auto inf = std::numeric_limits<unsigned long long>::max();
    unsigned long long limit = read_ull("/sys/fs/cgroup/memory.max"), used = read_ull("/sys/fs/cgroup/memory.current");
    if (limit == inf) {
        limit = read_ull("/sys/fs/cgroup/memory/memory.limit_in_bytes");
        used = read_ull("/sys/fs/cgroup/memory/memory.usage_in_bytes");
        if (limit > (1ull << 60)) return inf;  // v1 reports a huge number for "no limit"
    }
    if (limit == inf || used == inf) return inf;
    return limit > used ? limit - used : 0;
}
#endif
}  // namespace

static unsigned long long available_bytes_probe() {
#if defined(_WIN32) || defined(_WIN64)
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : kUnknown;
#elif defined(__APPLE__) && defined(__MACH__)
    mach_port_t host = mach_host_self();
    mach_msg_type_number_t cnt = HOST_VM_INFO_COUNT;
    vm_size_t page = 0;
    vm_statistics_data_t vm;
    if (host_page_size(host, &page) != KERN_SUCCESS) return kUnknown;
    if (host_statistics(host, HOST_VM_INFO, reinterpret_cast<host_info_t>(&vm), &cnt) != KERN_SUCCESS) return kUnknown;
    // free + inactive + speculative pages can be reclaimed without swapping
    return (static_cast<unsigned long long>(vm.free_count) + vm.inactive_count + vm.speculative_count) * page;
#elif defined(__linux__) || defined(__CYGWIN__)
    unsigned long long a = meminfo_available();
    if (a == kUnknown) {  // no /proc: sysinfo (free + buffers; page cache is not counted, so this is the conservative figure)
        struct sysinfo si;
        if (sysinfo(&si) == 0) a = (static_cast<unsigned long long>(si.freeram) + si.bufferram) * si.mem_unit;
    }
    const unsigned long long cg = cgroup_headroom();
    return a == kUnknown ? (cg == std::numeric_limits<unsigned long long>::max() ? kUnknown : cg) : std::min(a, cg);
#else
    return kUnknown;
#endif
}

// The probe reads /proc/meminfo and the cgroup files (~50k instructions): on the warm path of a planned query that was 30% of the whole call. The answer is reused for
// 20 ms (memory changes on a much slower scale than that; a query that allocates gigabytes takes far longer than the validity of the answer).
unsigned long long available_bytes() {
    using clock = std::chrono::steady_clock;
    static std::atomic<long long> stamp_ns{0};
    static std::atomic<unsigned long long> value{0};
    const long long now = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count();
    const long long t = stamp_ns.load(std::memory_order_acquire);
    if (t != 0 && now - t < 20'000'000) return value.load(std::memory_order_relaxed);
    const unsigned long long v = available_bytes_probe();
    value.store(v, std::memory_order_relaxed);
    stamp_ns.store(now, std::memory_order_release);
    return v;
}

unsigned long long budget_bytes() {
    if (g_test_budget) return g_test_budget;
    if (const char* e = std::getenv("LOGDS_MEM_BUDGET")) {
        char* end = nullptr;
        double v = std::strtod(e, &end);
        if (end != e && v > 0) {
            switch (*end) { case 'k': case 'K': v *= 1024.0; break; case 'm': case 'M': v *= 1048576.0; break; case 'g': case 'G': v *= 1073741824.0; break; default: break; }
            return static_cast<unsigned long long>(v);
        }
    }
    const unsigned long long a = available_bytes();
    return a == kUnknown ? kFallbackBudget : static_cast<unsigned long long>(static_cast<double>(a) * 0.7);
}

void set_budget_for_test(unsigned long long bytes) { g_test_budget = bytes; }

unsigned long long dense_bytes(unsigned long long numel, unsigned long long elem_bytes) {
    unsigned long long r;
    return __builtin_mul_overflow(numel, elem_bytes, &r) ? std::numeric_limits<unsigned long long>::max() : r;
}

bool fits(unsigned long long bytes, unsigned long long resident) {
    const unsigned long long b = budget_bytes();
    return resident <= b && bytes <= b - resident;
}

void require(unsigned long long bytes, unsigned long long resident, const std::string& what) {
    if (fits(bytes, resident)) return;
    std::ostringstream m;
    m << what << ": a dense tensor of " << bytes << " bytes does not fit next to " << resident << " resident bytes in the memory budget of "
      << budget_bytes() << " bytes (set LOGDS_MEM_BUDGET to change it); keep the operand sparse or densify in tiles";
    throw OutOfBudget(m.str());
}

}  // namespace logds::AGREE::memory
