// slot.hpp - Slot<A>: a tensor value that may be absent, without std::optional's construct / destroy cycle.
// The value is PERSISTED: it is always constructed, and presence is a boolean. reset() only clears the flag (the buffer the handle owns stays allocated, so the next
// assignment or in-place kernel finds its memory warm; release() gives it back). The interface is the subset of std::optional the code base uses.
#pragma once
#include <optional>
#include <stdexcept>
#include <utility>

namespace logds::AGREE {

template <class A>
class Slot {
public:
    Slot() = default;
    Slot(std::nullopt_t) {}
    Slot(const A& a) : v_(a), has_(true) {}
    Slot(A&& a) : v_(std::move(a)), has_(true) {}
    Slot& operator=(std::nullopt_t) { has_ = false; return *this; }
    Slot& operator=(const A& a) { v_ = a; has_ = true; return *this; }
    Slot& operator=(A&& a) { v_ = std::move(a); has_ = true; return *this; }

    explicit operator bool() const { return has_; }
    bool has_value() const { return has_; }
    A& operator*() { return v_; }
    const A& operator*() const { return v_; }
    A* operator->() { return &v_; }
    const A* operator->() const { return &v_; }
    A& value() { check(); return v_; }
    const A& value() const { check(); return v_; }
    template <class... Args> A& emplace(Args&&... args) { v_ = A(std::forward<Args>(args)...); has_ = true; return v_; }
    void reset() { has_ = false; }          // the value stays allocated (see above)
    void release() { v_ = A(); has_ = false; }   // the value is dropped too (memory given back)
    A value_or(A d) const { return has_ ? v_ : std::move(d); }

private:
    void check() const { if (!has_) throw std::bad_optional_access(); }
    A v_{};
    bool has_ = false;
};

}  // namespace logds::AGREE
