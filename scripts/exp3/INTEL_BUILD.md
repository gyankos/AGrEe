# Building with the Intel compiler (icx / icpx) and oneMKL

Symptom of a build that does NOT use MKL for the dense GEMM: `MKL_VERBOSE=1 bench_yaml ...` prints no `SGEMM` line, the configure output has no `[logds] GEMM provider: MKL (...)`, the `extra` column of
the timing CSV says `gemm=builtin-blocked`, and every GEMM-based route is 2-4x slower than on a build with MKL while the non-BLAS routes are faster.

The library calls `cblas_sgemm` only when the target `logds_deps` carries these compile definitions (they are set by the BLAS block of the stock `CMakeLists.txt`, `-DLOGDS_BLAS=MKL`). A CMakeLists that
drops that block (for instance a hand-edited copy for the Intel toolchain) has to set them itself, after `add_library(logds_deps INTERFACE)`:

```cmake
find_package(MKL CONFIG REQUIRED)                       # MKLConfig.cmake: MKL::MKL carries the include path, the libraries and, for ILP64, -DMKL_ILP64
target_link_libraries(logds_deps INTERFACE MKL::MKL)
target_compile_definitions(logds_deps INTERFACE LOGDS_HAVE_CBLAS LOGDS_CBLAS_HEADER="mkl_cblas.h"
    LOGDS_CBLAS_SGEMM=cblas_sgemm LOGDS_BLAS_NAME="MKL" LOGDS_CBLAS_SET_THREADS=mkl_set_num_threads LOGDS_BLAS_MKL)
message(STATUS "[logds] GEMM provider: MKL via MKL::MKL (${MKL_INTERFACE_FULL}, threading ${MKL_THREADING})")
```
and `-DLOGDS_MKL_ROOT=<mkl prefix>` on the command line (it also enables the sparse MKL routes: `LOGDS_WITH_MKL`).

* LP64 (`MKL_INTERFACE=lp64`) and ILP64 (`intel_ilp64`) both work: the code uses `MKL_INT` for MKL's integers (`batched.cpp` converts its 32-bit index arrays once per layout when `MKL_INT` is 64 bit). The interface must be the same
  for the header (`MKL_ILP64` defined or not) and for the libraries.
* `MKL_THREADING=sequential`: the timed kernels are single-threaded.
* Check: `ldd bench_yaml | grep mkl`, `MKL_VERBOSE=1 bench_yaml ... | grep MKL_VERBOSE` (SGEMM lines with `NThr:1`), `nm -D bench_yaml | grep cblas_sgemm`.
