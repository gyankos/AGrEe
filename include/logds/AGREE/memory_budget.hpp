// memory_budget.hpp - how much RAM may a dense materialisation take right now, and a guard that refuses instead of letting the OOM killer decide.
//
// Policy ("slow down rather than fail"): every place that turns a sparse tensor (or a sparse result) into a dense one asks fits() first. When the
// dense tensor does not fit next to what is already resident, the caller takes the slower path that stays within memory (sparse join, tiled
// partial densification) or, when there is none, gets an OutOfBudget exception with a message - never a SIGKILL.
//
// available_bytes(): cross-platform free memory (Windows GlobalMemoryStatusEx, macOS Mach vm_statistics, Linux /proc/meminfo MemAvailable bounded
// by the cgroup v2/v1 limit, then sysinfo as a fallback). budget_bytes(): the part of it a dense materialisation may use (safety fraction 0.7).
// LOGDS_MEM_BUDGET=<n>[K|M|G] overrides the budget (tests, shared machines).
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

namespace logds::AGREE::memory {

struct OutOfBudget : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Free physical memory in bytes that the process could still allocate without swapping (0 = unknown).
unsigned long long available_bytes();
// Bytes a dense materialisation may use in total at this moment (never more than available_bytes() * 0.7; conservative default when unknown).
unsigned long long budget_bytes();
// Tests: pin the budget (bytes); 0 restores the probe.
void set_budget_for_test(unsigned long long bytes);

// numel * elem_bytes, saturating at UINT64_MAX instead of wrapping.
unsigned long long dense_bytes(unsigned long long numel, unsigned long long elem_bytes = sizeof(float));
// True when `bytes` fits in the budget next to `resident` bytes that are already held (operands, intermediates, the output).
bool fits(unsigned long long bytes, unsigned long long resident = 0);
// Throws OutOfBudget (with sizes in the message) when it does not fit.
void require(unsigned long long bytes, unsigned long long resident, const std::string& what);

}  // namespace logds::AGREE::memory
