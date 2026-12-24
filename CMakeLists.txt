cmake_minimum_required(VERSION 3.25)  # tested with 3.28; nanobind needs >= 3.15
project(logds_agree LANGUAGES CXX)

# ---------------------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------------------
option(LOGDS_USE_SUBMODULES "Build lemon / NumCpp / yaml-cpp / indicators from submodules/ when they are checked out" ON)
option(LOGDS_WITH_TORCH     "Enable Backend<torch::Tensor> (needs libTorch: -DTorch_DIR=.../libtorch/share/cmake/Torch)" OFF)
option(LOGDS_BUILD_PYTHON   "Build the nanobind module logds.AGREE.pipeline._core (C++ backends exposed to Python)" OFF)
option(LOGDS_BUILD_EXAMPLES "Build the drivers of src/examples (one add_executable per Python root script)" ON)
option(LOGDS_PLAN_FALLBACK "Replace the dense fallbacks of the einsum engine (fused star, NdVec::einsum without mask) by the generalised plan (plan.general); the old path remains behind it" OFF)
option(LOGDS_BUILD_TESTS    "Build the Catch2 unit tests of tests/ (ctest discovers every TEST_CASE)" ON)
set(LOGDS_CUDA_ROOT "" CACHE PATH "Optional CUDA toolkit root used together with LOGDS_WITH_TORCH (e.g. /usr/local/cuda-13.2)")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # the static library is linked into the Python extension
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
  if(LOGDS_CUDA_ROOT)
    set(CUDAToolkit_ROOT "${LOGDS_CUDA_ROOT}")
    set(CUDA_TOOLKIT_ROOT_DIR "${LOGDS_CUDA_ROOT}")
    set(ENV{CUDA_HOME} "${LOGDS_CUDA_ROOT}")
  endif()
  set(CMAKE_CXX_EXTENSIONS ON)               # gnu++ instead of c++: avoids the typeid.h conflicts of libTorch
  add_compile_definitions(AT_PER_OPERATOR_HEADERS CAFFE2_USE_GOOGLE_GLOG)
  set(BUILD_TEST OFF)
  find_package(Torch REQUIRED)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
  message(STATUS "[logds] libTorch enabled")
else()
  message(STATUS "[logds] libTorch disabled (-DLOGDS_WITH_TORCH=ON to enable)")
endif()

# ---------------------------------------------------------------------------------------------------------------------
# Dependencies: lemon (graph), NumCpp (header only), yaml-cpp, indicators (header only)
#   * submodules/ checked out (git submodule update --init --recursive)  -> add_subdirectory(...)
#   * otherwise                                                           -> scripts/bootstrap_deps.sh (third_party/)
# ---------------------------------------------------------------------------------------------------------------------
set(LOGDS_SUBMODULES "${CMAKE_CURRENT_SOURCE_DIR}/submodules")
set(LOGDS_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH "directory filled by scripts/bootstrap_deps.sh")
add_library(logds_deps INTERFACE)

if(LOGDS_USE_SUBMODULES AND EXISTS "${LOGDS_SUBMODULES}/lemon/CMakeLists.txt")
  message(STATUS "[logds] dependencies from submodules/")
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  # lemon: only the library (no solvers, tools, docs)
  foreach(opt GLPK COIN ILOG SOPLEX)
    set(LEMON_ENABLE_${opt} NO CACHE STRING "" FORCE)
  endforeach()
  add_subdirectory("${LOGDS_SUBMODULES}/lemon" EXCLUDE_FROM_ALL)   # target: lemon (libemon.a)
  target_include_directories(lemon PUBLIC "${LOGDS_SUBMODULES}/lemon" "${CMAKE_CURRENT_BINARY_DIR}/submodules/lemon")  # <lemon/...> + generated config.h
  # yaml-cpp
  set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(YAML_CPP_INSTALL OFF CACHE BOOL "" FORCE)
  set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  add_subdirectory("${LOGDS_SUBMODULES}/yaml-cpp" EXCLUDE_FROM_ALL)
  target_link_libraries(logds_deps INTERFACE lemon yaml-cpp::yaml-cpp)
  # NumCpp / indicators are used header only (their own CMake projects are not needed; add_subdirectory(NumCpp) works too)
  target_include_directories(logds_deps INTERFACE "${LOGDS_SUBMODULES}/NumCpp/include" "${LOGDS_SUBMODULES}/indicators/include")
  # magic_enum (header only): enum names for the meta-model (ForeSum/ai/experts/cart.hpp)
  find_path(MAGIC_ENUM_INCLUDE_DIR magic_enum/magic_enum.hpp HINTS "${LOGDS_SUBMODULES}/magic_enum/include" "${LOGDS_THIRD_PARTY}/magic_enum/include" /usr/local/include /usr/include REQUIRED)
  target_include_directories(logds_deps INTERFACE "${MAGIC_ENUM_INCLUDE_DIR}")
else()
  message(STATUS "[logds] dependencies from ${LOGDS_THIRD_PARTY} (run scripts/bootstrap_deps.sh, or check out the submodules)")
  list(APPEND CMAKE_PREFIX_PATH "${LOGDS_THIRD_PARTY}/install")
  find_package(yaml-cpp REQUIRED)
  find_path(LEMON_INCLUDE_DIR lemon/smart_graph.h HINTS "${LOGDS_THIRD_PARTY}/install/include" REQUIRED)
  find_library(LEMON_LIB NAMES emon lemon HINTS "${LOGDS_THIRD_PARTY}/install/lib" REQUIRED)
  find_path(NUMCPP_INCLUDE_DIR NumCpp.hpp HINTS "${LOGDS_THIRD_PARTY}/NumCpp/include" /usr/local/include /usr/include REQUIRED)
  find_path(INDICATORS_INCLUDE_DIR indicators/progress_bar.hpp HINTS "${LOGDS_THIRD_PARTY}/indicators/include" /usr/local/include /usr/include REQUIRED)
  find_path(MAGIC_ENUM_INCLUDE_DIR magic_enum/magic_enum.hpp HINTS "${LOGDS_THIRD_PARTY}/magic_enum/include" /usr/local/include /usr/include REQUIRED)   # header only: enum names for meta/cart.hpp
  target_include_directories(logds_deps INTERFACE "${LEMON_INCLUDE_DIR}" "${NUMCPP_INCLUDE_DIR}" "${INDICATORS_INCLUDE_DIR}" "${MAGIC_ENUM_INCLUDE_DIR}")
  target_link_libraries(logds_deps INTERFACE yaml-cpp::yaml-cpp "${LEMON_LIB}")
endif()

# nlohmann/json (single header, third_party/json/include or a system install): reads the LightGBM dump_model() files of the boosted experts (ForeSum/ai/experts/gbm.cpp), at load time only.
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp HINTS "${LOGDS_THIRD_PARTY}/json/include" /usr/local/include /usr/include REQUIRED)
target_include_directories(logds_deps INTERFACE "${NLOHMANN_JSON_INCLUDE_DIR}")

# Highway: portable SIMD with RUN-TIME dispatch (SSE2/SSSE3/SSE4/AVX2/AVX-512 on x86, NEON/SVE on ARM). The kernels written with it (csf_simd.cpp) are
# compiled once per target and the best one the CPU supports is picked at start-up, so the default (non -march=native) build runs AVX2 code on a CPU
# without AVX-512 and never executes an instruction the CPU lacks.
set(_LOGDS_HWY "")
foreach(cand "${LOGDS_SUBMODULES}/highway" "${LOGDS_THIRD_PARTY}/highway")
  if(NOT _LOGDS_HWY AND EXISTS "${cand}/CMakeLists.txt")
    set(_LOGDS_HWY "${cand}")
  endif()
endforeach()
if(NOT _LOGDS_HWY)
  message(FATAL_ERROR "[logds] Highway not found: run scripts/bootstrap_deps.sh (third_party/highway) or check out submodules/highway")
endif()
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(HWY_FORCE_STATIC_LIBS ON CACHE BOOL "" FORCE)
add_subdirectory("${_LOGDS_HWY}" "${CMAKE_CURRENT_BINARY_DIR}/highway" EXCLUDE_FROM_ALL)
target_link_libraries(logds_deps INTERFACE hwy)

# ---------------------------------------------------------------------------------------------------------------------
# Performance switches: GEMM provider and OpenMP (see nodes/maths/dense_kernels.hpp)
#   -DLOGDS_BLAS=AUTO|OFF|OPENBLAS|MKL     GEMM of the std / NumCpp backends. AUTO (default) = MKL if found, else OpenBLAS, else the built-in blocked kernel; OFF = built-in only.
#       LOGDS_BLAS_LIBRARY / LOGDS_BLAS_INCLUDE_DIR   explicit library file / header directory (e.g. pip's scipy-openblas32 or mkl-devel)
#       LOGDS_BLAS_SYMBOL_PREFIX                      "scipy_" for the scipy-openblas wheels
#   -DLOGDS_OPENMP=ON|OFF                   parallel element-wise loops (and the built-in GEMM); without it only `omp simd` is honoured
# ---------------------------------------------------------------------------------------------------------------------
set(LOGDS_BLAS "AUTO" CACHE STRING "GEMM provider: AUTO (MKL > OpenBLAS > built-in kernel, whichever is installed), OFF, OPENBLAS or MKL")
set(LOGDS_BLAS_LIBRARY "" CACHE FILEPATH "BLAS library file (optional, otherwise searched)")
set(LOGDS_BLAS_INCLUDE_DIR "" CACHE PATH "directory with cblas.h / mkl_cblas.h (optional)")
set(LOGDS_BLAS_SYMBOL_PREFIX "" CACHE STRING "prefix of the exported symbols (scipy-openblas wheels use scipy_)")
option(LOGDS_OPENMP "Parallelise element-wise loops with OpenMP" OFF)
option(LOGDS_CONCURRENCY "Keep mutexes, std::thread workers and OpenMP loops (include/logds/AGREE/sync.hpp); OFF = single threaded, all compiled out" OFF)
if(LOGDS_CONCURRENCY)
  target_compile_definitions(logds_deps INTERFACE LOGDS_CONCURRENCY=1)
endif()
if(LOGDS_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(logds_deps INTERFACE OpenMP::OpenMP_CXX)
  message(STATUS "[logds] OpenMP enabled")
elseif(NOT MSVC)
  target_compile_options(logds_deps INTERFACE -fopenmp-simd)
  target_compile_definitions(logds_deps INTERFACE LOGDS_OMP_SIMD_OK)   # simd_pragma.hpp: "#pragma omp simd" is honoured
endif()
# ---- Intel oneMKL: located through its official CMake config (MKLConfig.cmake), which both installs provide:
#        apt (oneAPI):   sudo apt install intel-oneapi-mkl-devel   (repo setup: Intel oneAPI apt guide), then  source /opt/intel/oneapi/setvars.sh   (sets MKLROOT)  or pass -DCMAKE_PREFIX_PATH=/opt/intel/oneapi/mkl/latest
#        pip (no root):  scripts/bootstrap_deps.sh --with-mkl   (wheels mkl + mkl-devel; pass -DCMAKE_PREFIX_PATH=<third_party/mkl_env>)
#      -DLOGDS_MKL=AUTO|ON|OFF (default AUTO: use it when found). The explicit variables below (LOGDS_MKL_ROOT, LOGDS_BLAS_LIBRARY, LOGDS_BLAS_INCLUDE_DIR) still win when given.
set(LOGDS_MKL "AUTO" CACHE STRING "Intel oneMKL discovery through MKLConfig.cmake: AUTO (use if found), ON (required), OFF")
set(_mkl_root "${LOGDS_MKL_ROOT}")
set(_mkl_rt "")
if(NOT LOGDS_MKL STREQUAL "OFF" AND NOT _mkl_root)
  find_package(MKL CONFIG QUIET HINTS "$ENV{MKLROOT}" "$ENV{MKLROOT}/lib/cmake/mkl")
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
    set(_blas_inc "${LOGDS_BLAS_INCLUDE_DIR}")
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
# The algorithms register themselves (algorithm.hpp: AutoRegisterAlgorithm): the header of each algorithm holds its traits and kernels, the .cpp of the same name under
# src/.../ForeSum/routes/algorithms/ holds the registration lines. Those .cpp files form the OBJECT library logds_routes, whose objects are added to the link line of every
# consumer of logds_agree (INTERFACE_SOURCES), so that no static-library link drops a registration. The configure step stops when a kernel is declared but never registered.
find_package(Python3 COMPONENTS Interpreter)
set(LOGDS_ROUTES_HDR "${CMAKE_CURRENT_SOURCE_DIR}/include/logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms")
set(LOGDS_ROUTES_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/computation_graph/components/nodes/ForeSum/routes/algorithms")
if(Python3_Interpreter_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/logds/AGREE/data_gen/check_algorithm_registration.py" "${LOGDS_ROUTES_HDR}" "${LOGDS_ROUTES_SRC}"
                  RESULT_VARIABLE _reg_rc ERROR_VARIABLE _reg_err)
  if(NOT _reg_rc EQUAL 0)
    message(FATAL_ERROR "route registration check failed:\n${_reg_err}")
  endif()
endif()
file(GLOB LOGDS_ROUTE_SOURCES CONFIGURE_DEPENDS "${LOGDS_ROUTES_SRC}/*.cpp")
list(REMOVE_ITEM LOGDS_SOURCES ${LOGDS_ROUTE_SOURCES})
add_library(logds_routes OBJECT ${LOGDS_ROUTE_SOURCES})
# the registration check is also a BUILD step that logds_routes depends on (every build, not only at configure time): an algorithm declared in a header and registered by no line stops the build, and a change of
# any algorithm header or registration file re-runs the CMake configure (so a new file is globbed). Covers every route: the kernels, the dense-fused ones, the legacy.* / plan.* planner routes (algorithms/planner.hpp).
if(Python3_Interpreter_FOUND)
  file(GLOB LOGDS_ROUTE_HEADERS CONFIGURE_DEPENDS "${LOGDS_ROUTES_HDR}/*.hpp")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${LOGDS_ROUTE_HEADERS} ${LOGDS_ROUTE_SOURCES})
  add_custom_target(logds_route_check
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/logds/AGREE/data_gen/check_algorithm_registration.py" "${LOGDS_ROUTES_HDR}" "${LOGDS_ROUTES_SRC}"
    DEPENDS ${LOGDS_ROUTE_HEADERS} ${LOGDS_ROUTE_SOURCES}
    COMMENT "checking that every algorithm is registered" VERBATIM)
  add_dependencies(logds_routes logds_route_check)
endif()
target_include_directories(logds_routes PUBLIC include PRIVATE src)
target_link_libraries(logds_routes PUBLIC logds_deps)
logds_apply_cxx_standard(logds_routes)
add_library(logds_agree STATIC ${LOGDS_SOURCES})
if(LOGDS_PLAN_FALLBACK)
  target_compile_definitions(logds_agree PUBLIC LOGDS_PLAN_FALLBACK)
endif()
target_compile_definitions(logds_agree PRIVATE LOGDS_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}")   # machine::config_path(): <project>/config/machine.conf
target_sources(logds_agree INTERFACE $<TARGET_OBJECTS:logds_routes>)   # the registrations travel with the library into every executable / module that links it
# 512-bit vectors for the transcendental kernels (GCC's default for AVX-512 targets is 256-bit); harmless where AVX-512 is absent.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/computation_graph/components/nodes/maths/simd_kernels.cpp" PROPERTIES COMPILE_OPTIONS "-mprefer-vector-width=512")
endif()
target_include_directories(logds_agree PUBLIC include)
target_include_directories(logds_agree PRIVATE src)   # Highway re-includes csf_simd.cpp once per target (HWY_TARGET_INCLUDE is relative to src/)
target_link_libraries(logds_agree PUBLIC logds_deps)
# optional Intel MKL sparse BLAS route (found through MKLConfig.cmake above, or cmake -DLOGDS_MKL_ROOT=<prefix containing include/mkl_spblas.h and lib/libmkl_rt.so*>)
if(_mkl_root AND _mkl_rt AND EXISTS "${_mkl_root}/include/mkl_spblas.h")
  target_compile_definitions(logds_agree PUBLIC LOGDS_WITH_MKL)
  target_include_directories(logds_agree PUBLIC "${_mkl_root}/include")
  target_link_libraries(logds_agree PUBLIC "${_mkl_rt}")
  set(CMAKE_BUILD_RPATH "${_mkl_root}/lib")
  message(STATUS "[logds] MKL sparse routes enabled (LOGDS_WITH_MKL)")
else()
  message(STATUS "[logds] MKL not found: plan.*.mkl_spmm and batched.mkl.* routes are compiled out (see scripts/bootstrap_deps.sh --with-mkl or apt install intel-oneapi-mkl-devel)")
endif()
logds_apply_cxx_standard(logds_agree)
if(LOGDS_WITH_TORCH)
  target_compile_definitions(logds_agree PUBLIC MINI_WITH_TORCH)
  target_link_libraries(logds_agree PUBLIC "${TORCH_LIBRARIES}")
endif()
# the registration objects are compiled with the library's own usage requirements (MKL / torch definitions and include directories)
target_compile_definitions(logds_routes PUBLIC $<TARGET_PROPERTY:logds_agree,INTERFACE_COMPILE_DEFINITIONS>)
target_include_directories(logds_routes PUBLIC $<TARGET_PROPERTY:logds_agree,INTERFACE_INCLUDE_DIRECTORIES>)

# ---------------------------------------------------------------------------------------------------------------------
# Drivers: each *.py file of the Python root folder is its own add_executable; tests are drivers too.
# ---------------------------------------------------------------------------------------------------------------------
if(LOGDS_BUILD_EXAMPLES)
  foreach(ex main multiclause integration_test err_arch benchmark_nesy gradcheck test_jit bench_scalability bench_einsum bench_coo bench_coo_sort bench_tune cost_probe bench_highdim bench_overhead bench_mirror bench_scale bench_workloads tune_routes bench_engine bench_layouts bench_yaml calibrate bench_stats probe_visits probe_ss probe_plan probe_outer probe_kernel_cost probe_spgemm probe_overhead probe_precision probe_plan_cost bench_equation_ab bench_equation_ab_eq probe_decide_loop fit_plan_coeffs dump_routes dump_applicability probe_warm_loop probe_order probe_dense_direct probe_dense_fit probe_mttkrp_plan probe_mkl_shape probe_mkl_batched probe_gemm_shape probe_fused_chain bench_dense_fused fit_gate probe_gated gbm_parity)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/examples/${ex}.cpp")
      add_executable(${ex} src/examples/${ex}.cpp)
      target_link_libraries(${ex} PRIVATE logds_agree)
      logds_apply_cxx_standard(${ex})
    endif()
  endforeach()
  # the Gustavson calibration probe: its source lives with the Python calibrator that takes the binary (calibrate_gustavson.py), built here so the re-profile script (reprofile.py) can run it
  set(_kd_results "${CMAKE_CURRENT_SOURCE_DIR}/python/logds/AGREE/train_models/cost_model/kernel_descriptors/results")
  if(EXISTS "${_kd_results}/probe_gustavson.cpp")
    add_executable(probe_gustavson "${_kd_results}/probe_gustavson.cpp")
    target_link_libraries(probe_gustavson PRIVATE logds_agree)
    logds_apply_cxx_standard(probe_gustavson)
  endif()
  # the machine-simulator probes (generic cache / TLB / prefetch / core-window micro-probes, SIMD through Highway with run-time dispatch): the source lives with the Python tooling that runs it
  # (machine_sim/portable/calibrate_machine.py, validate_machine.py), built here so it uses the SAME compiler and flags as the library (icx / icpx / gcc / clang, whatever CMAKE_CXX_COMPILER is)
  set(_ms_probes "${CMAKE_CURRENT_SOURCE_DIR}/python/logds/AGREE/train_models/cost_model/kernel_descriptors/machine_sim/portable/probes.cpp")
  if(EXISTS "${_ms_probes}")
    add_executable(probe_machine "${_ms_probes}")
    target_link_libraries(probe_machine PRIVATE hwy)
    get_filename_component(_ms_dir "${_ms_probes}" DIRECTORY)
    target_include_directories(probe_machine PRIVATE "${_ms_dir}")      # HWY_TARGET_INCLUDE "probes.cpp" (re-included once per SIMD target)
    logds_apply_cxx_standard(probe_machine)
  endif()
  # optional Intel MKL sparse-BLAS comparison: cmake -DLOGDS_MKL_ROOT=<prefix containing include/mkl.h and lib/libmkl_rt.so>
  if(_mkl_root AND EXISTS "${_mkl_root}/include/mkl_spblas.h")
    add_executable(bench_mkl src/examples/bench_mkl.cpp)
    target_include_directories(bench_mkl PRIVATE "${_mkl_root}/include")
    target_link_libraries(bench_mkl PRIVATE logds_agree "${_mkl_rt}")
    set_target_properties(bench_mkl PROPERTIES BUILD_RPATH "${_mkl_root}/lib")
    logds_apply_cxx_standard(bench_mkl)
  endif()
  add_executable(dump_catalog src/examples/dump_catalog.cpp)   # JSON catalog of operators / losses / optimizers for the language editor's suggestions
  target_link_libraries(dump_catalog PRIVATE logds_agree)
  logds_apply_cxx_standard(dump_catalog)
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
  if(EXISTS "${LOGDS_SUBMODULES}/Catch2/CMakeLists.txt")
    add_subdirectory("${LOGDS_SUBMODULES}/Catch2" "${CMAKE_CURRENT_BINARY_DIR}/submodules/Catch2" EXCLUDE_FROM_ALL)
    list(APPEND CMAKE_MODULE_PATH "${LOGDS_SUBMODULES}/Catch2/extras")
  elseif(EXISTS "${LOGDS_THIRD_PARTY}/Catch2/CMakeLists.txt")
    add_subdirectory("${LOGDS_THIRD_PARTY}/Catch2" "${CMAKE_CURRENT_BINARY_DIR}/third_party/Catch2" EXCLUDE_FROM_ALL)
    list(APPEND CMAKE_MODULE_PATH "${LOGDS_THIRD_PARTY}/Catch2/extras")
  else()
    find_package(Catch2 3 REQUIRED)
  endif()
  include(Catch)
  add_executable(logds_tests tests/test_merge.cpp tests/test_proposals.cpp tests/test_grad_clip.cpp tests/test_inplace.cpp tests/test_einsum.cpp tests/test_coo.cpp tests/test_equation.cpp tests/test_cart.cpp tests/test_dense_fused.cpp tests/test_tape.cpp tests/test_gbm.cpp tests/test_layouts.cpp tests/test_layout_ops.cpp tests/test_machine.cpp tests/test_index_sketch.cpp tests/test_experts_binary.cpp tests/test_plan.cpp tests/test_model_config.cpp tests/test_query_class.cpp tests/test_plan_phases.cpp tests/test_plan_mimic.cpp tests/test_equation_canon.cpp tests/test_route_index.cpp tests/test_cycles.cpp tests/test_language_prereqs.cpp)
  target_link_libraries(logds_tests PRIVATE logds_agree Catch2::Catch2WithMain)
  if(LOGDS_WITH_TORCH)
    target_sources(logds_tests PRIVATE tests/test_torch_backend.cpp tests/test_coo_torch.cpp)   # Backend<torch::Tensor> against the std backend (+ JIT on torch tensors)
  endif()
  target_compile_definitions(logds_tests PRIVATE LOGDS_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/python/logds/AGREE/parities")   # the parity fixtures live with the Python package that writes them
  logds_apply_cxx_standard(logds_tests)
  catch_discover_tests(logds_tests WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  # the whole suite again with the Auto einsum engine as the process default (the default is Legacy): the layout machinery (resident operands, native / stream deliveries) is the Auto engine's
  add_test(NAME logds_tests_einsum_auto COMMAND logds_tests WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(logds_tests_einsum_auto PROPERTIES ENVIRONMENT "LOGDS_EINSUM=auto")
endif()

# ---------------------------------------------------------------------------------------------------------------------
# Python module (nanobind): logds.AGREE.pipeline._core, the C++ front-end of the package in python/logds/AGREE.
#   pip install -e .   (pyproject.toml: scikit-build-core runs this file with -DLOGDS_BUILD_PYTHON=ON and installs the module to logds/AGREE/pipeline)
#   by hand:           cmake -S . -B build -DLOGDS_BUILD_PYTHON=ON && cmake --build build --target logds_core
#                      -> the module is built into <build>/python/logds/AGREE/pipeline and the package sources are copied next to it:
#                         PYTHONPATH=<build>/python python -c "from logds import AGREE"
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
  set_target_properties(logds_core PROPERTIES OUTPUT_NAME "_core" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python/logds/AGREE/pipeline")
  target_link_libraries(logds_core PRIVATE logds_agree)
  target_compile_features(logds_core PRIVATE cxx_std_23)
  add_custom_command(TARGET logds_core POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/python/logds" "${CMAKE_CURRENT_BINARY_DIR}/python/logds")   # the package next to the module (manual builds)
  install(TARGETS logds_core LIBRARY DESTINATION logds/AGREE/pipeline)
endif()
