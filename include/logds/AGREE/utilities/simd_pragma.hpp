#pragma once
// simd_pragma.hpp - LOGDS_OMP_SIMD(clauses): "#pragma omp simd" only when the compiler honours it (-fopenmp or -fopenmp-simd; CMake defines LOGDS_OMP_SIMD_OK with the latter).
// Without it GCC/Clang warn "ignoring #pragma omp simd" at every loop (-Wunknown-pragmas); the macro expands to nothing there.
#if defined(_OPENMP) || defined(LOGDS_OMP_SIMD_OK)
#define LOGDS_PRAGMA_STR_(x) _Pragma(#x)
#define LOGDS_OMP_SIMD(...) LOGDS_PRAGMA_STR_(omp simd __VA_ARGS__)
#else
#define LOGDS_OMP_SIMD(...)
#endif
