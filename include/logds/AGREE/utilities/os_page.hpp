// os_page.hpp - the OS page size and the L1 data cache line size of THIS machine (sysconf), cached once. CLAUDE.md: never the literals 4096 / 64 where the machine value is meant.
// (kSimdAlign in aligned.hpp is the VECTOR width the SIMD kernels need - a compile-time alignas operand - and is not the cache line.)
#pragma once
#include <cstddef>
#include <unistd.h>
namespace logds::AGREE {
inline std::size_t os_page_size() { static const std::size_t p = sysconf(_SC_PAGESIZE) > 0 ? static_cast<std::size_t>(sysconf(_SC_PAGESIZE)) : std::size_t{4096}; return p; }   // 4096 only if the OS cannot say
inline std::size_t cache_line_size() {
    static const std::size_t l = [] {
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
        const long v = sysconf(_SC_LEVEL1_DCACHE_LINESIZE); if (v > 0) return static_cast<std::size_t>(v);
#endif
        return std::size_t{64};   // sysconf may report 0 (VMs): the x86 / ARM line
    }();
    return l;
}
}  // namespace logds::AGREE
