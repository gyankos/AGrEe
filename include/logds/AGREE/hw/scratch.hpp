#pragma once
// scratch.hpp - one grow-only, thread-local output buffer for results that are consumed at once (pairwise intermediates, the transient partial product of a
// backward step). Allocated and touched ONCE on growth, so a later call pays no first-touch page faults (~0.43 ns/byte on fresh memory, 100 of 144 ms for a 330 MB result).
// NOT for values that must outlive the next call (forward values saved for the backward pass, accumulated gradients): those belong to their node, which allocates once and reuses
// the buffer through einsum_auto_dense_into(..., accumulate). Growth obeys the memory budget (memory::require); release() gives the memory back.
#include <cstddef>
namespace logds::AGREE::coo::scratch {
// n floats, valid until the next acquire()/release() on this thread. Contents are unspecified (not zeroed). Throws memory::OutOfBudget when growing does not fit
// next to `resident` bytes; the caller then allocates a fresh buffer instead.
float* acquire(std::size_t n, unsigned long long resident = 0);
std::size_t capacity();   // floats currently held by this thread
void release();
}  // namespace logds::AGREE::coo::scratch
