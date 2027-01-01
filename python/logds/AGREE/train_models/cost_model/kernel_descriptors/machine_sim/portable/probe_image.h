// A probe says where the program loader put it, so that the trace tools never assume an address (each version of valgrind chooses its own).
// With LOGDS_PROBE_IMAGE=1 the probe prints "probe_image <load bias> <lowest> <end>" (hex) and exits before doing anything else.
#pragma once
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#ifdef __linux__
#include <link.h>
#endif

inline bool logds_probe_image() {
    if (!std::getenv("LOGDS_PROBE_IMAGE")) return false;
#ifdef __linux__
    dl_iterate_phdr([](dl_phdr_info* info, size_t, void*) {      // the first object listed is the program itself
        std::uintptr_t low = UINTPTR_MAX, end = 0;
        for (int i = 0; i < info->dlpi_phnum; ++i)
            if (const auto& h = info->dlpi_phdr[i]; h.p_type == PT_LOAD) {
                const std::uintptr_t at = info->dlpi_addr + h.p_vaddr;
                low = at < low ? at : low; end = at + h.p_memsz > end ? at + h.p_memsz : end;
            }
        std::printf("probe_image %" PRIxPTR " %" PRIxPTR " %" PRIxPTR "\n", static_cast<std::uintptr_t>(info->dlpi_addr), low, end);
        return 1;
    }, nullptr);
#endif
    return true;
}
