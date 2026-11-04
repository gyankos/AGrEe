#include "logds/AGREE/backends/scratch.hpp"
#include <cstdlib>
#include <cstring>
#include <new>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include "logds/AGREE/memory_budget.hpp"
namespace logds::AGREE::coo::scratch {
namespace {
struct Buf {
    float* p = nullptr; std::size_t n = 0;
    ~Buf() { std::free(p); }
};
thread_local Buf g;
}  // namespace
float* acquire(std::size_t n, unsigned long long resident) {
    if (n <= g.n) return g.p;
    memory::require(static_cast<unsigned long long>(n) * 4ull, resident + static_cast<unsigned long long>(g.n) * 4ull, "scratch buffer");   // the old buffer is still resident while the new one is made
    void* q = nullptr;
    const std::size_t bytes = n * sizeof(float), huge = std::size_t{2} << 20;
    const bool big = bytes >= (std::size_t{4} << 20) && std::getenv("LOGDS_HUGEPAGES") != nullptr && *std::getenv("LOGDS_HUGEPAGES") == '1';   // opt-in: see float_buf.hpp
    if (posix_memalign(&q, big ? huge : 64, big ? (bytes + huge - 1) / huge * huge : bytes) != 0) throw std::bad_alloc();
#if defined(__linux__)
    if (big) madvise(q, (bytes + huge - 1) / huge * huge, MADV_HUGEPAGE);   // 2 MB pages: the one-off first touch below costs half
#endif
    std::memset(q, 0, n * sizeof(float));   // first touch happens HERE, once, not in the timed call
    std::free(g.p);
    g.p = static_cast<float*>(q); g.n = n;
    return g.p;
}
std::size_t capacity() { return g.n; }
void release() { std::free(g.p); g.p = nullptr; g.n = 0; }
}  // namespace logds::AGREE::coo::scratch
