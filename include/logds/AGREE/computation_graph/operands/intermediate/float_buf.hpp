// float_buf.hpp - FloatBuf: a shared, copy-on-write handle to a contiguous float buffer.
//
// It gives the value-type tensors of the std (NdVec) and NumCpp (NcArray) backends the same sharing semantics as torch::Tensor:
//   * copying a tensor copies a HANDLE (one pointer + a reference count), never the data;
//   * the first MUTABLE access (non-const data() / operator[] / begin()) of a buffer that is shared with another handle - or that
//     views foreign memory - first makes the handle's own private copy (copy on write), so a write can never be seen through
//     another handle and an aliased input can never be corrupted;
//   * const access never copies.
// A buffer may also VIEW foreign memory (a NumPy array, a std::vector of the caller): `view()` keeps the owner alive through a
// type-erased shared_ptr and the data is not copied until somebody writes to it.
//
// Rule for code that writes: take the mutable pointer once (`float* p = x.data()`) and do not keep it across a copy of x - the
// pointer belongs to the buffer x had at that moment. Every kernel of the library does exactly that.
#pragma once
#include "logds/AGREE/utilities/os_page.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include <cstdlib>
#include <new>
#include "logds/AGREE/utilities/aligned.hpp"
#if defined(__linux__)
#include <sys/mman.h>
#include <new>
#endif

namespace logds::AGREE {

namespace detail {
// Large buffers (>= 4 MB) are 2 MB aligned and marked for transparent huge pages: on a host whose policy is `madvise` the kernel then faults a 2 MB page at a time instead of 4 KB,
// which more than halves the first-touch cost of a fresh output (330 MB: 154 ms -> 68 ms measured; NumPy does the same for its big arrays). OFF BY DEFAULT: on the Firecracker VM this
// was developed on, the same allocation stalled for 1.5-5 s in about one run in ten (guest memory never touched before is backed by the host page by page), so it is enabled only with
// LOGDS_HUGEPAGES=1. Elsewhere, and below the threshold, plain new[].
inline bool hugepages_enabled() { static const bool on = [] { const char* e = std::getenv("LOGDS_HUGEPAGES"); return e && *e == '1'; }(); return on; }
inline float* alloc_floats(std::size_t n, std::shared_ptr<float>& owner) {
#if defined(__linux__)
    constexpr std::size_t kHuge = std::size_t{2} << 20, kMin = std::size_t{4} << 20;
    const std::size_t bytes = n * sizeof(float);
    if (bytes >= kMin && hugepages_enabled()) {
        void* q = nullptr;
        const std::size_t rounded = (bytes + kHuge - 1) / kHuge * kHuge;
        if (posix_memalign(&q, kHuge, rounded) == 0) {
            madvise(q, rounded, MADV_HUGEPAGE);   // advisory: a refusal changes nothing but speed
            owner = std::shared_ptr<float>(static_cast<float*>(q), [](float* x) { std::free(x); });
            return owner.get();
        }
    }
#endif
    // 64-byte aligned (one cache line = one AVX-512 register) and padded to a whole number of cache lines: SIMD kernels may LoadAligned / Store full vectors
    // up to the padded end without a scalar tail. The padding is never part of the tensor (size() stays n) and its content is unspecified.
    const std::size_t bytes_a = (n * sizeof(float) + kSimdAlign - 1) / kSimdAlign * kSimdAlign;
    void* q = std::aligned_alloc(kSimdAlign, bytes_a);
    if (!q) throw std::bad_alloc();
    owner = std::shared_ptr<float>(static_cast<float*>(q), [](float* x) { std::free(x); });
    return owner.get();
}
// zero-filled, 64-byte aligned: big blocks come from mmap (zero pages, untouched until written, page aligned), small ones are cleared in place
inline float* alloc_zeroed_floats(std::size_t n, std::shared_ptr<float>& owner) {
#if defined(__linux__)
    const std::size_t bytes = n * sizeof(float);
    if (bytes >= (std::size_t{1} << 20)) {
        const std::size_t pg = logds::AGREE::os_page_size(), span = (bytes + pg - 1) / pg * pg;
        void* raw = mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) { owner = std::shared_ptr<float>(static_cast<float*>(raw), [span](float* x) { munmap(x, span); }); return owner.get(); }
    }
#endif
    float* p = alloc_floats(n, owner);
    std::memset(p, 0, (n * sizeof(float) + kSimdAlign - 1) / kSimdAlign * kSimdAlign);
    return p;
}
}  // namespace detail

class FloatBuf {
public:
    FloatBuf() = default;
    // owned, UNINITIALISED storage of n floats (the caller overwrites it)
    static FloatBuf uninitialised(std::size_t n) {
        FloatBuf b;
        b.n_ = n;
        if (n) {
            b.p_ = detail::alloc_floats(n, b.mem_);
        }
        return b;
    }
    // owned storage of n zeros from calloc: large blocks come straight from mmap, so the pages are zero WITHOUT being touched - only the pages a kernel writes are ever faulted in
    static FloatBuf zeroed(std::size_t n, bool huge = false) {
        FloatBuf b;
        b.n_ = n;
        if (n) {
#if defined(__linux__)
            constexpr std::size_t kHuge = std::size_t{2} << 20;
            const std::size_t bytes = n * sizeof(float);
            if (huge && bytes >= (std::size_t{4} << 20)) {   // like numpy: zero pages from mmap, advised to be huge (fewer faults per touched byte)
                const std::size_t rounded = (bytes + kHuge - 1) / kHuge * kHuge, span = rounded + kHuge;
                void* raw = mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);   // zero pages, none touched yet
                if (raw != MAP_FAILED) {
                    char* al = reinterpret_cast<char*>((reinterpret_cast<std::uintptr_t>(raw) + kHuge - 1) & ~(static_cast<std::uintptr_t>(kHuge) - 1));
                    madvise(al, rounded, MADV_HUGEPAGE);
                    b.p_ = reinterpret_cast<float*>(al);
                    b.mem_ = std::shared_ptr<float>(b.p_, [raw, span](float*) { munmap(raw, span); });
                    return b;
                }
            }
#endif
            b.p_ = detail::alloc_zeroed_floats(n, b.mem_); }
        return b;
    }
    static FloatBuf filled(std::size_t n, float v) {
        FloatBuf b = uninitialised(n);
        std::fill(b.p_, b.p_ + n, v);
        return b;
    }
    // takes over a vector without copying it
    // (a vector whose storage is not 64-byte aligned is copied into aligned storage instead: every FloatBuf the library allocates is aligned)
    static FloatBuf adopt(std::vector<float>&& v) {
        if (!v.empty() && !is_aligned(v.data())) return copy_of(v.data(), v.size());
        FloatBuf b;
        b.n_ = v.size();
        if (b.n_) {
            auto holder = std::make_shared<std::vector<float>>(std::move(v));
            b.p_ = holder->data();
            b.mem_ = std::shared_ptr<float>(holder, holder->data());
        }
        return b;
    }
    static FloatBuf copy_of(const float* p, std::size_t n) {
        FloatBuf b = uninitialised(n);
        if (n) std::memcpy(b.p_, p, n * sizeof(float));
        return b;
    }
    // a read-only view of foreign memory; `keepalive` owns whatever must stay alive while the view (or any copy of the handle) exists
    static FloatBuf view(const float* p, std::size_t n, std::shared_ptr<const void> keepalive) {
        FloatBuf b;
        b.n_ = n;
        b.foreign_ = true;
        if (n) {
            b.p_ = const_cast<float*>(p);  // never written through: every mutable access detaches first
            b.mem_ = std::shared_ptr<float>(std::move(keepalive), b.p_);
        }
        return b;
    }

    std::size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }

    // ---- const access: never copies ----
    const float* data() const { return p_; }
    const float* begin() const { return p_; }
    const float* end() const { return p_ + n_; }
    const float& operator[](std::size_t i) const { return p_[i]; }

    // ---- mutable access: private copy first when the storage is shared or foreign ----
    float* data() { detach(); return p_; }
    float* begin() { detach(); return p_; }
    float* end() { detach(); return p_ + n_; }
    float& operator[](std::size_t i) { detach(); return p_[i]; }

    // does writing require a copy right now?
    bool shared() const { return foreign_ || (mem_ && mem_.use_count() > 1); }
    bool is_view() const { return foreign_; }
    bool aligned() const { return !p_ || is_aligned(p_); }   // true for everything the library allocates; a view() of foreign memory may be unaligned
    // true if the two handles address the very same bytes
    bool same_storage(const FloatBuf& o) const { return p_ == o.p_ && n_ == o.n_ && n_ != 0; }

    // Make the handle exclusive WITHOUT keeping the old content: for kernels that overwrite every element (gemm with beta = 0, *_into).
    float* data_for_overwrite() {
        if (shared()) *this = uninitialised(n_);
        return p_;
    }
    void detach() {
        if (!shared()) return;
        *this = copy_of(p_, n_);
    }
    std::vector<float> to_vector() const { return std::vector<float>(p_, p_ + n_); }

private:
    std::shared_ptr<float> mem_;  // owner (or keep-alive of foreign memory); use_count() > 1 == shared
    float* p_ = nullptr;
    std::size_t n_ = 0;
    bool foreign_ = false;
};

}  // namespace logds::AGREE
