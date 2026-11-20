#pragma once
// Single switch for every lock, once-flag and worker thread of the computation graph and its kernels.
//   LOGDS_CONCURRENCY=0 (default): the experiments are single threaded, so mutexes, lock guards, call_once, std::thread
//       workers and OpenMP loops are compiled out (no-op types / sequential loops, identical results, no lock traffic).
//   LOGDS_CONCURRENCY=1 (cmake -DLOGDS_CONCURRENCY=ON): the original std::mutex / std::thread / OpenMP behaviour.
// Atomics and thread_local state are kept as they are (relaxed loads / per-thread storage cost nothing without contention).
#include <mutex>
#include <utility>

#ifndef LOGDS_CONCURRENCY
#define LOGDS_CONCURRENCY 0
#endif

namespace logds::sync {

inline constexpr bool kConcurrent = LOGDS_CONCURRENCY != 0;

#if LOGDS_CONCURRENCY
using Mutex = std::mutex;
template <class M> using Guard = std::lock_guard<M>;
using OnceFlag = std::once_flag;
template <class F> void call_once(OnceFlag& f, F&& fn) { std::call_once(f, std::forward<F>(fn)); }
#else
struct Mutex { void lock() noexcept {} void unlock() noexcept {} bool try_lock() noexcept { return true; } };
template <class M> struct Guard { explicit Guard(M&) noexcept {} Guard(const Guard&) = delete; Guard& operator=(const Guard&) = delete; };
struct OnceFlag { bool done = false; };
template <class F> void call_once(OnceFlag& f, F&& fn) { if (!f.done) { f.done = true; std::forward<F>(fn)(); } }
#endif

}  // namespace logds::sync

// "#pragma omp parallel for ..." only when concurrency is on (LOGDS_OMP_FOR(schedule(static) if (n > 1000)) ).
#if LOGDS_CONCURRENCY
#define LOGDS_OMP_FOR(...) _Pragma(LOGDS_STR_(omp parallel for __VA_ARGS__))
#define LOGDS_STR_(x) #x
#else
#define LOGDS_OMP_FOR(...)
#endif
