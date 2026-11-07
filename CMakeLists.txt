cmake_minimum_required(VERSION 3.25)  # tested with 3.28; nanobind needs >= 3.15


# ---------------------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------------------
option(LOGDS_USE_SUBMODULES "Build lemon / NumCpp / yaml-cpp / indicators from submodules/ when they are checked out" ON)
option(LOGDS_WITH_TORCH     "Enable Backend<torch::Tensor> (needs libTorch: -DTorch_DIR=.../libtorch/share/cmake/Torch)" OFF)
option(LOGDS_BUILD_PYTHON   "Build the nanobind module logds.AGREE._core (C++ backends exposed to Python)" OFF)
option(LOGDS_BUILD_EXAMPLES "Build the drivers of src/examples (one add_executable per Python root script)" ON)
option(LOGDS_BUILD_TESTS    "Build the Catch2 unit tests of tests/ (ctest discovers every TEST_CASE)" ON)
set(LOGDS_CUDA_ROOT "/usr/local/cuda-13.2" CACHE PATH "Optional CUDA toolkit root used together with LOGDS_WITH_TORCH (e.g. /usr/local/cuda-13.2)")
set(Torch_DIR "/home/gyankos/Scaricati/libtorch-shared-with-deps-2.14.0+cu132/libtorch/share/cmake/Torch")
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # the static library is linked into the Python extension
#set(CMAKE_CUDA_STANDARD 23)
#set(CMAKE_CUDA_STANDARD_REQUIRED ON)
#set(CMAKE_CUDA_EXTENSIONS OFF) # IMPORTANTE: Risolve l'errore "requires the language dialect CUDA23"
#set(CMAKE_CUDA_ARCHITECTURES native)
# Forza i percorsi corretti prima della logica di ricerca di logds
set(LOGDS_BLAS_LIBRARY "/opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so" CACHE FILEPATH "Path to MKL library" FORCE)
include_directories(/opt/intel/oneapi/mkl/latest/include)
set(LOGDS_BLAS_INCLUDE_DIR "/opt/intel/oneapi/mkl/latest/include" CACHE PATH "Path to MKL headers" FORCE)
set(CMAKE_C_COMPILER /usr/bin/gcc-15)
set(CMAKE_CXX_COMPILER /usr/bin/g++-15)


if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
if(NOT MSVC)
  add_compile_options(-ffp-contract=off)   # no FMA contraction: fused loops must reproduce the un-fused chain bit for bit
  add_compile_options(-fno-math-errno)      # sqrt / log1p / ... without errno handling so that the loops vectorise (results unchanged, NaN for domain errors as before)
endif()
option(LOGDS_MARCH_NATIVE "Compile with -march=native (benchmarks; binaries are not portable)" OFF)
if(LOGDS_MARCH_NATIVE)
  add_compile_options(-march=native)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "13.0")
  message(FATAL_ERROR "logds_agree needs C++23 (std::format, std::span): GCC >= 13, Clang >= 17 or MSVC 19.37")
endif()

# Helper in the style of apply_maximum_cxx_standard(): one place to change the dialect / warnings of every target.
macro(logds_apply_cxx_standard TARGET_NAME)
  target_compile_features(${TARGET_NAME} PRIVATE cxx_std_23)
  if(NOT MSVC)
    target_compile_options(${TARGET_NAME} PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
  endif()
endmacro()

# ---------------------------------------------------------------------------------------------------------------------
# libTorch (optional). Same recipe as the MetaTensor project; machine specific paths are cache variables, not hard coded.
# ---------------------------------------------------------------------------------------------------------------------
if(LOGDS_WITH_TORCH)
# 1. Uniforma i percorsi di ricerca di CMake per CUDA 13.2 prima di trovare i pacchetti
set(CMAKE_CUDA_COMPILER "/usr/local/cuda-13.2/bin/nvcc")
set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda-13.2")
set(CUDAToolkit_ROOT "/usr/local/cuda-13.2")
#string(APPEND CMAKE_CUDA_FLAGS " -ccbin /usr/bin/g++-13")

# Configura i compilatori per il resto del progetto C++
#set(CMAKE_C_COMPILER "/usr/bin/gcc-13")
#set(CMAKE_CXX_COMPILER "/usr/bin/g++-13")

# Corrette le variabili d'ambiente per puntare coerentemente a CUDA 13.2
set(ENV{CUDA_HOME} "/usr/local/cuda-13.2")
set(ENV{PATH} "/usr/local/cuda-13.2/bin:$ENV{PATH}")
set(ENV{LD_LIBRARY_PATH} "/usr/local/cuda-13.2/lib64:$ENV{LD_LIBRARY_PATH}")

set(Torch_DIR "/home/gyankos/Scaricati/libtorch-shared-with-deps-2.14.0+cu132/libtorch/share/cmake/Torch")
endif()

project(logds_agree LANGUAGES CXX)
#C_INCLUDE_PATH
include_directories(/opt/intel/oneapi/dal/latest/etc/../include)
include_directories(/opt/intel/oneapi/latest/include)
include_directories("/opt/intel/oneapi/2025.2/include")
#CPLUS_INCLUDE_PATH
include_directories(/opt/intel/oneapi/dal/latest/etc/../include)
include_directories(/opt/intel/oneapi/latest/include)
include_directories(/opt/intel/oneapi/latest/include/dal)
include_directories(/opt/intel/oneapi/latest/include)
#CMAKE_PREFIX_PATH
list(APPEND CMAKE_PREFIX_PATH "/opt/intel/oneapi/dal/latest/etc/../lib/cmake/pti")
list(APPEND CMAKE_PREFIX_PATH "/opt/intel/oneapi/latest")
#PKG_CONFIG_PATH
set( ENV{PKG_CONFIG_PATH} "$ENV{PKG_CONFIG_PATH}:/opt/intel/oneapi/vtune/latest/include/pkgconfig/lib64:/opt/intel/oneapi/advisor/latest/include/pkgconfig/lib64:/opt/intel/oneapi/latest/lib/pkgconfig" )
#LIBRARY_PATH
link_directories(/opt/intel/oneapi/latest/lib)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
set(CMAKE_INSTALL_RPATH "/opt/intel/oneapi/latest/opt/mpi/libfabric/lib:/opt/intel/oneapi/latest/opt/compiler/lib:/opt/intel/oneapi/latest/lib")
add_definitions(-DMKL_ILP64)
SET(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -m64")
SET(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -m64")
SET(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -m64")

# ---------------------------------------------------------------------------------------------------------------------
# Dependencies: lemon (graph), NumCpp (header only), yaml-cpp, indicators (header only)
#   * submodules/ checked out (git submodule update --init --recursive)  -> add_subdirectory(...)
#   * otherwise                                                           -> scripts/bootstrap_deps.sh (third_party/)
# ---------------------------------------------------------------------------------------------------------------------
set(LOGDS_SUBMODULES "${CMAKE_CURRENT_SOURCE_DIR}/submodules")
set(LOGDS_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH "directory filled by scripts/bootstrap_deps.sh")
add_library(logds_deps INTERFACE)

  message(STATUS "[logds] dependencies from submodules/")
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  # lemon: only the library (no solvers, tools, docs)
  foreach(opt GLPK COIN ILOG SOPLEX)
    set(LEMON_ENABLE_${opt} NO CACHE STRING "" FORCE)
  endforeach()
  add_subdirectory("submodules/lemon" EXCLUDE_FROM_ALL)   # target: lemon (libemon.a)
  target_include_directories(lemon PUBLIC "submodules/lemon" "${CMAKE_CURRENT_BINARY_DIR}/submodules/lemon")  # <lemon/...> + generated config.h
  # yaml-cpp
  set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(YAML_CPP_INSTALL OFF CACHE BOOL "" FORCE)
  set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  add_subdirectory("submodules/yaml" EXCLUDE_FROM_ALL)
  target_link_libraries(logds_deps INTERFACE lemon yaml-cpp::yaml-cpp)
  # NumCpp / indicators are used header only (their own CMake projects are not needed; add_subdirectory(NumCpp) works too)
  target_include_directories(logds_deps INTERFACE "submodules/numcpp/include" "submodules/indicators/include")
  # magic_enum (header only): enum names for the meta-model (include/logds/AGREE/meta/cart.hpp)
  find_path(MAGIC_ENUM_INCLUDE_DIR magic_enum/magic_enum.hpp HINTS "submodules/magic_enum/include" "${LOGDS_THIRD_PARTY}/magic_enum/include" /usr/local/include /usr/include REQUIRED)
  target_include_directories(logds_deps INTERFACE "${MAGIC_ENUM_INCLUDE_DIR}")

# Highway: portable SIMD with RUN-TIME dispatch (SSE2/SSSE3/SSE4/AVX2/AVX-512 on x86, NEON/SVE on ARM). The kernels written with it (csf_simd.cpp) are
# compiled once per target and the best one the CPU supports is picked at start-up, so the default (non -march=native) build runs AVX2 code on a CPU
# without AVX-512 and never executes an instruction the CPU lacks.
set(_LOGDS_HWY "")
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(HWY_FORCE_STATIC_LIBS ON CACHE BOOL "" FORCE)
add_subdirectory("submodules/highway" "${CMAKE_CURRENT_BINARY_DIR}/highway" EXCLUDE_FROM_ALL)
target_link_libraries(logds_deps INTERFACE hwy)

# ---- Intel oneMKL: located through its official CMake config (MKLConfig.cmake), which both installs provide:
#        apt (oneAPI):   sudo apt install intel-oneapi-mkl-devel   (repo setup: Intel oneAPI apt guide), then  source /opt/intel/oneapi/setvars.sh   (sets MKLROOT)  or pass -DCMAKE_PREFIX_PATH=/opt/intel/oneapi/mkl/latest
#        pip (no root):  scripts/bootstrap_deps.sh --with-mkl   (wheels mkl + mkl-devel; pass -DCMAKE_PREFIX_PATH=<third_party/mkl_env>)
#      -DLOGDS_MKL=AUTO|ON|OFF (default AUTO: use it when found). The explicit variables below (LOGDS_MKL_ROOT, LOGDS_BLAS_LIBRARY, LOGDS_BLAS_INCLUDE_DIR) still win when given.
set(LOGDS_MKL "ON" CACHE STRING "Intel oneMKL discovery through MKLConfig.cmake: AUTO (use if found), ON (required), OFF")
set(ENV{MKLROOT} "/opt/intel/oneapi/mkl/latest")
set(MKLROOT "/opt/intel/oneapi/mkl/latest")
set(MKL_ROOT "/opt/intel/oneapi/mkl/latest")
set(_mkl_root "/opt/intel/oneapi/mkl/latest")
set(_mkl_rt "/opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so")
set(LOGDS_MKL_ROOT "/opt/intel/oneapi/mkl/latest")
if(NOT LOGDS_MKL STREQUAL "OFF" AND NOT _mkl_root)
  find_package(MKL CONFIG QUIET HINTS  "/opt/intel/oneapi/mkl/latest/lib/cmake/mkl")
  if(MKL_ROOT AND EXISTS "${MKL_ROOT}/include/mkl_spblas.h")   # MKLConfig.cmake sets MKL_ROOT to the install prefix (its target properties are generator expressions)
    set(_mkl_root "${MKL_ROOT}")
    find_library(LOGDS_MKL_RT_LIB NAMES mkl_rt libmkl_rt.so.2 libmkl_rt.so.3 libmkl_rt.so.4 HINTS "${_mkl_root}/lib" "${_mkl_root}/lib/intel64" NO_DEFAULT_PATH)
    set(_mkl_rt "${LOGDS_MKL_RT_LIB}")
    if(_mkl_rt)
      if(NOT LOGDS_BLAS_LIBRARY)
        set(LOGDS_BLAS_LIBRARY "${_mkl_rt}")
      endif()
      if(NOT LOGDS_BLAS_INCLUDE_DIR)
        set(LOGDS_BLAS_INCLUDE_DIR "${_mkl_root}/include")
      endif()
      message(STATUS "[logds] oneMKL found through MKLConfig.cmake: ${_mkl_root} (${_mkl_rt})")
    endif()
  endif()
  if(LOGDS_MKL STREQUAL "ON" AND NOT _mkl_rt)
    message(FATAL_ERROR "[logds] LOGDS_MKL=ON but oneMKL was not found: install intel-oneapi-mkl-devel (apt) or run scripts/bootstrap_deps.sh --with-mkl, then pass -DCMAKE_PREFIX_PATH=<prefix> or source setvars.sh")
  endif()
elseif(_mkl_root)
  find_library(LOGDS_MKL_RT_LIB NAMES mkl_rt libmkl_rt.so.2 libmkl_rt.so.3 libmkl_rt.so.4 HINTS "${_mkl_root}/lib" "${_mkl_root}/lib/intel64" NO_DEFAULT_PATH)
    set(_mkl_rt "${LOGDS_MKL_RT_LIB}")
endif()
set(_blas "${LOGDS_BLAS}")
if(_blas STREQUAL "AUTO")
  find_library(_auto_mkl NAMES mkl_rt)
  find_library(_auto_ob NAMES openblas scipy_openblas)
  if(_auto_mkl OR LOGDS_BLAS_LIBRARY MATCHES "mkl")
    set(_blas MKL)
  elseif(_auto_ob OR LOGDS_BLAS_LIBRARY)
    set(_blas OPENBLAS)
  else()
    set(_blas OFF)
  endif()
endif()
if(_blas STREQUAL "OPENBLAS" OR _blas STREQUAL "MKL")
  if(_blas STREQUAL "MKL")
    set(_names mkl_rt libmkl_rt.so.2 libmkl_rt.so.3 libmkl_rt.so.4)
    set(_hdr mkl_cblas.h)
  else()
    set(_names openblas scipy_openblas)
    set(_hdr cblas.h)
  endif()
  if(LOGDS_BLAS_LIBRARY)
    set(_blas_lib "${LOGDS_BLAS_LIBRARY}")
  else()
    find_library(_blas_lib NAMES ${_names})
  endif()
  if(LOGDS_BLAS_INCLUDE_DIR)
    set(_blas_inc "/opt/intel/oneapi/mkl/latest/include")
  else()
    find_path(_blas_inc NAMES ${_hdr} PATH_SUFFIXES openblas)
  endif()
  if(NOT _blas_lib OR NOT _blas_inc)
    message(FATAL_ERROR "[logds] LOGDS_BLAS=${LOGDS_BLAS}: library (${_blas_lib}) or header (${_blas_inc}) not found; set LOGDS_BLAS_LIBRARY / LOGDS_BLAS_INCLUDE_DIR")
  endif()
  target_include_directories(logds_deps INTERFACE "${_blas_inc}")
  target_link_libraries(logds_deps INTERFACE "${_blas_lib}")
  target_compile_definitions(logds_deps INTERFACE LOGDS_HAVE_CBLAS LOGDS_CBLAS_HEADER="${_hdr}"
                             LOGDS_CBLAS_SGEMM=${LOGDS_BLAS_SYMBOL_PREFIX}cblas_sgemm LOGDS_BLAS_NAME="${_blas}")
  if(_blas STREQUAL "OPENBLAS")
    target_compile_definitions(logds_deps INTERFACE LOGDS_CBLAS_SET_THREADS=${LOGDS_BLAS_SYMBOL_PREFIX}openblas_set_num_threads)
  else()
    target_compile_definitions(logds_deps INTERFACE LOGDS_CBLAS_SET_THREADS=mkl_set_num_threads LOGDS_BLAS_MKL)
  endif()
  message(STATUS "[logds] GEMM provider: ${_blas} (${_blas_lib})")
else()
  message(STATUS "[logds] GEMM provider: built-in blocked kernel (-DLOGDS_BLAS=OPENBLAS|MKL|AUTO for a vendor BLAS)")
endif()

target_compile_definitions(logds_deps INTERFACE NUMCPP_NO_USE_BOOST)   # NumCpp without Boost

# ---------------------------------------------------------------------------------------------------------------------
# Library: Java-style layout (include/logds/AGREE/... <-> namespace logds::AGREE). Every non-template translation unit lives
# under src/ and goes into one static library; operators / losses / optimisers / JIT kernels are header-only templates.
# ---------------------------------------------------------------------------------------------------------------------
file(GLOB_RECURSE LOGDS_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(FILTER LOGDS_SOURCES EXCLUDE REGEX "/src/(examples|python)/")
if(NOT LOGDS_WITH_TORCH)
  list(FILTER LOGDS_SOURCES EXCLUDE REGEX "torch_backend\\.cpp$")
endif()
add_library(logds_agree STATIC ${LOGDS_SOURCES})
# 512-bit vectors for the transcendental kernels (GCC's default for AVX-512 targets is 256-bit); harmless where AVX-512 is absent.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/backends/simd_kernels.cpp" PROPERTIES COMPILE_OPTIONS "-mprefer-vector-width=512")
endif()
target_include_directories(logds_agree PUBLIC include)
target_include_directories(logds_agree PRIVATE src)   # Highway re-includes csf_simd.cpp once per target (HWY_TARGET_INCLUDE is relative to src/)
target_link_libraries(logds_agree PUBLIC logds_deps)
# optional Intel MKL sparse BLAS route (cmake -DLOGDS_MKL_ROOT=<prefix containing include/mkl.h and lib/libmkl_rt.so.3>)
if(LOGDS_MKL_ROOT AND EXISTS "${LOGDS_MKL_ROOT}/include/mkl_spblas.h")
  target_compile_definitions(logds_agree PUBLIC LOGDS_WITH_MKL)
  target_include_directories(logds_agree PUBLIC "${LOGDS_MKL_ROOT}/include")
  target_link_libraries(logds_agree PUBLIC iomp5 m dl )
  set(CMAKE_BUILD_RPATH "${LOGDS_MKL_ROOT}/lib")
endif()
logds_apply_cxx_standard(logds_agree)
if(LOGDS_WITH_TORCH)
  target_compile_definitions(logds_agree PUBLIC MINI_WITH_TORCH)
  target_link_libraries(logds_agree PUBLIC "${TORCH_LIBRARIES}")
endif()

# ---------------------------------------------------------------------------------------------------------------------
# Drivers: each *.py file of the Python root folder is its own add_executable; tests are drivers too.
# ---------------------------------------------------------------------------------------------------------------------
if(LOGDS_BUILD_EXAMPLES)
  foreach(ex main multiclause integration_test err_arch benchmark_nesy gradcheck test_jit bench_scalability bench_einsum bench_coo bench_coo_sort bench_tune cost_probe bench_highdim bench_overhead bench_mirror bench_scale bench_workloads tune_routes bench_engine bench_yaml calibrate bench_stats probe_visits probe_ss probe_plan probe_outer probe_overhead probe_precision probe_plan_cost probe_decide_loop probe_warm_loop probe_order probe_dense_direct probe_dense_fit probe_mttkrp_plan probe_mkl_shape probe_mkl_batched probe_gemm_shape probe_fused_chain bench_dense_fused fit_gate)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/examples/${ex}.cpp")
      add_executable(${ex} src/examples/${ex}.cpp)
      target_link_libraries(${ex} PRIVATE logds_agree "${LOGDS_MKL_ROOT}/lib/libmkl_rt.so.3")
      logds_apply_cxx_standard(${ex})
    endif()
  endforeach()
  # optional Intel MKL sparse-BLAS comparison: cmake -DLOGDS_MKL_ROOT=<prefix containing include/mkl.h and lib/libmkl_rt.so>
  if(LOGDS_MKL_ROOT AND EXISTS "${LOGDS_MKL_ROOT}/include/mkl_spblas.h")
    add_executable(bench_mkl src/examples/bench_mkl.cpp)
    target_include_directories(bench_mkl PRIVATE "${LOGDS_MKL_ROOT}/include")
    target_link_libraries(bench_mkl PRIVATE logds_agree "${LOGDS_MKL_ROOT}/lib/libmkl_rt.so.3")
    set_target_properties(bench_mkl PROPERTIES BUILD_RPATH "${LOGDS_MKL_ROOT}/lib")
    logds_apply_cxx_standard(bench_mkl)
  endif()
  enable_testing()
  foreach(t gradcheck test_jit integration_test)   # ports of the Python root scripts: plain executables, exit code = verdict
    add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  endforeach()
endif()

# ---------------------------------------------------------------------------------------------------------------------
# Unit tests: Catch2 v3 (reproducible in CI: `ctest --output-on-failure`, or `./logds_tests "[merge]"` / `"[P6]"` to filter by tag).
#   submodules/Catch2 -> third_party/Catch2 (scripts/bootstrap_deps.sh) -> an installed Catch2 (find_package)
# ---------------------------------------------------------------------------------------------------------------------
if(LOGDS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(submodules/catch2)
  include(Catch)
  add_executable(logds_tests tests/test_merge.cpp tests/test_proposals.cpp tests/test_grad_clip.cpp tests/test_inplace.cpp tests/test_einsum.cpp tests/test_coo.cpp tests/test_equation.cpp tests/test_cart.cpp tests/test_dense_fused.cpp)
  target_link_libraries(logds_tests PRIVATE logds_agree Catch2::Catch2WithMain)
  if(LOGDS_WITH_TORCH)
    target_sources(logds_tests PRIVATE tests/test_torch_backend.cpp tests/test_coo_torch.cpp)   # Backend<torch::Tensor> against the std backend (+ JIT on torch tensors)
  endif()
  logds_apply_cxx_standard(logds_tests)
  catch_discover_tests(logds_tests WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# ---------------------------------------------------------------------------------------------------------------------
# Python module (nanobind): logds.AGREE._core. Build the wheel layout in <build>/python/logds/AGREE and use
#   PYTHONPATH=<build>/python python -c "from logds import AGREE"
# ---------------------------------------------------------------------------------------------------------------------
if(LOGDS_BUILD_PYTHON)
  if(CMAKE_VERSION VERSION_LESS 3.18)
    set(DEV_MODULE Development)
  else()
    set(DEV_MODULE Development.Module)
  endif()
  find_package(Python 3.9 COMPONENTS Interpreter ${DEV_MODULE} REQUIRED)
  if(EXISTS "${LOGDS_SUBMODULES}/nanobind/CMakeLists.txt")
    add_subdirectory("${LOGDS_SUBMODULES}/nanobind")
  elseif(EXISTS "${LOGDS_THIRD_PARTY}/nanobind/CMakeLists.txt")
    add_subdirectory("${LOGDS_THIRD_PARTY}/nanobind" nanobind)
  else()
    execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
    find_package(nanobind CONFIG REQUIRED)
  endif()
  # NOMINSIZE: nanobind defaults to -Os, but the whole tape / operators / JIT kernels are header templates instantiated in this TU -> keep -O3
  nanobind_add_module(logds_core NB_STATIC NOMINSIZE src/python/bindings.cpp)
  set_target_properties(logds_core PROPERTIES OUTPUT_NAME "_core" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python/logds/AGREE")
  target_link_libraries(logds_core PRIVATE logds_agree)
  target_compile_features(logds_core PRIVATE cxx_std_23)
  add_custom_command(TARGET logds_core POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/python/logds/AGREE/__init__.py" "${CMAKE_CURRENT_BINARY_DIR}/python/logds/AGREE/__init__.py"
    COMMAND ${CMAKE_COMMAND} -E touch "${CMAKE_CURRENT_BINARY_DIR}/python/logds/__init__.py")
  install(TARGETS logds_core LIBRARY DESTINATION logds/AGREE)
  install(FILES python/logds/AGREE/__init__.py DESTINATION logds/AGREE)
endif()
