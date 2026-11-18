// aligned.hpp - STL allocator that hands out 64-byte aligned storage (one cache line, one AVX-512 register) and the vector alias built on it.
// Every buffer that enters a SIMD kernel is allocated through it, so kernels may use LoadAligned / Store without a fallback path: data is copied into
// our own memory at the single entry points (npy loader, backend from_vector, COO construction), never viewed in place.
// The capacity is NOT padded by the allocator; kernels that want a full last vector use `padded(n)` for their allocation size.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

namespace logds::AGREE {

inline constexpr std::size_t kSimdAlign = 64;
constexpr std::size_t padded(std::size_t n, std::size_t lanes = kSimdAlign / sizeof(float)) { return (n + lanes - 1) / lanes * lanes; }

template <class T, std::size_t Align = kSimdAlign>
struct AlignedAllocator {
    using value_type = T;
    template <class U> struct rebind { using other = AlignedAllocator<U, Align>; };
    using is_always_equal = std::true_type;
    AlignedAllocator() noexcept = default;
    template <class U> AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        const std::size_t bytes = (n * sizeof(T) + Align - 1) / Align * Align;   // std::aligned_alloc wants a multiple of the alignment
        if (void* p = std::aligned_alloc(Align, bytes)) return static_cast<T*>(p);
        throw std::bad_alloc();
    }
    void deallocate(T* p, std::size_t) noexcept { std::free(p); }
    template <class U> bool operator==(const AlignedAllocator<U, Align>&) const noexcept { return true; }
    template <class U> bool operator!=(const AlignedAllocator<U, Align>&) const noexcept { return false; }
};

template <class T> using AlignedVec = std::vector<T, AlignedAllocator<T, kSimdAlign>>;

inline bool is_aligned(const void* p, std::size_t a = kSimdAlign) { return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0; }

}  // namespace logds::AGREE
