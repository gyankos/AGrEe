cmake_minimum_required(VERSION 3.25)  # tested with 3.28; nanobind needs >= 3.15


# ---------------------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------------------
option(LOGDS_USE_SUBMODULES "Build lemon / NumCpp / yaml-cpp / indicators from submodules/ when they are checked out" ON)
option(LOGDS_WITH_TORCH     "Enable Backend<torch::Tensor> (needs libTorch: -DTorch_DIR=.../libtorch/share/cmake/Torch)" OFF)
option(LOGDS_BUILD_PYTHON   "Build the nanobind module logds.AGREE.pipeline._core (C++ backends exposed to Python)" OFF)
option(LOGDS_BUILD_EXAMPLES "Build the drivers of src/examples (one add_executable per Python root script)" ON)
option(LOGDS_PLAN_FALLBACK "Replace the dense fallbacks of the einsum engine (fused star, NdVec::einsum without mask) by the generalised plan (plan.general); the old path remains behind it" OFF)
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
set(CMAKE_C_COMPILER /opt/intel/oneapi/2026.2/bin/icx)
set(CMAKE_CXX_COMPILER /opt/intel/oneapi/2026.2/bin/icpx)
set(LOGDS_MKL_ROOT /opt/intel/oneapi/mkl/latest)


if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -xHost")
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
include_directories(submodules/magic_enum/include)
include_directories(submodules/json/include)
#CMAKE_PREFIX_PATH
list(APPEND CMAKE_PREFIX_PATH "/opt/intel/oneapi/dal/latest/etc/../lib/cmake/pti")
list(APPEND CMAKE_PREFIX_PATH "/opt/intel/oneapi/latest" "/opt/intel/oneapi/mkl/latest/lib/cmake/mkl")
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
#set(MKL_THREADING "intel_thread")
set(MKL_THREADING "sequential")
find_package(MKL CONFIG REQUIRED)
#find_package(OpenMP REQUIRED)
 #---------------------------------------------------------------------------------------------------------------------
# Dependencies: lemon (graph), NumCpp (header only), yaml-cpp, indicators (header only)
#   * submodules/ checked out (git submodule update --init --recursive)  -> add_subdirectory(...)
#   * otherwise                                                           -> scripts/bootstrap_deps.sh (third_party/)
# ---------------------------------------------------------------------------------------------------------------------
set(LOGDS_SUBMODULES "${CMAKE_CURRENT_SOURCE_DIR}/submodules")
set(LOGDS_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH "directory filled by scripts/bootstrap_deps.sh")
add_library(logds_deps INTERFACE)
target_link_libraries(logds_deps INTERFACE MKL::MKL)
target_compile_definitions(logds_deps INTERFACE LOGDS_HAVE_CBLAS LOGDS_CBLAS_HEADER="mkl_cblas.h"
    LOGDS_CBLAS_SGEMM=cblas_sgemm LOGDS_BLAS_NAME="MKL" LOGDS_CBLAS_SET_THREADS=mkl_set_num_threads LOGDS_BLAS_MKL)
message(STATUS "[logds] GEMM provider: MKL via MKL::MKL (${MKL_INTERFACE_FULL}, threading ${MKL_THREADING})")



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
  # magic_enum (header only): enum names for the meta-model (ForeSum/ai/experts/cart.hpp)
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
set(LOGDS_MKL "ON" CACHE STRING "Intel oneMKL discovery through MKLConfig.cmake: AUTO (use if found), ON (required), OFF")


target_compile_definitions(logds_deps INTERFACE NUMCPP_NO_USE_BOOST)   # NumCpp without Boost

# ---------------------------------------------------------------------------------------------------------------------
# Library: Java-style layout (include/logds/AGREE/... <-> namespace logds::AGREE). Every non-template translation unit lives
# under src/ and goes into one static library; operators / losses / optimisers / JIT kernels are header-only templates.
# ---------------------------------------------------------------------------------------------------------------------
file(GLOB_RECURSE LOGDS_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(FILTER LOGDS_SOURCES EXCLUDE REGEX "/src/(examples|python)/")
list(FILTER LOGDS_SOURCES EXCLUDE REGEX "/src/language/")   # the program language is its own library (logds_lang) below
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

# ---------------------------------------------------------------------------------------------------------------------
# The program language (gui/language/AGrEe.g4): ANTLR 4.13.2 C++ runtime (submodules/antlr4, else third_party/antlr4) + the parser generated from the grammar
# (src/language/gen, regenerate with scripts/gen_language.sh) + the lowering of expressions to a ModelConfig.
# ---------------------------------------------------------------------------------------------------------------------
set(_antlr_rt "${CMAKE_CURRENT_SOURCE_DIR}/submodules/antlr4/runtime/Cpp/runtime/src")
if(NOT EXISTS "${_antlr_rt}/antlr4-runtime.h")
  set(_antlr_rt "${LOGDS_THIRD_PARTY}/antlr4/runtime/Cpp/runtime/src")
endif()
if(EXISTS "${_antlr_rt}/antlr4-runtime.h")
  file(GLOB_RECURSE _antlr_src CONFIGURE_DEPENDS "${_antlr_rt}/*.cpp")
  add_library(antlr4_runtime STATIC ${_antlr_src})
  target_include_directories(antlr4_runtime SYSTEM PUBLIC "${_antlr_rt}")
  target_compile_definitions(antlr4_runtime PUBLIC ANTLR4CPP_STATIC)
  target_compile_options(antlr4_runtime PRIVATE -w)
  add_library(logds_lang STATIC src/language/lower.cpp src/language/emit.cpp src/language/gen/AGrEeLexer.cpp src/language/gen/AGrEeParser.cpp src/language/gen/AGrEeVisitor.cpp src/language/gen/AGrEeBaseVisitor.cpp
              src/language/gen/AGrEeListener.cpp src/language/gen/AGrEeBaseListener.cpp)
  target_link_libraries(logds_lang PUBLIC logds_agree antlr4_runtime)
  set_source_files_properties(src/language/gen/AGrEeLexer.cpp src/language/gen/AGrEeParser.cpp PROPERTIES COMPILE_OPTIONS "-w")
  logds_apply_cxx_standard(logds_lang)
  set(LOGDS_HAVE_LANG ON)
  target_compile_definitions(logds_lang PUBLIC LOGDS_LANG)   # pipeline::load() reads programs too
  target_compile_definitions(logds_agree PRIVATE LOGDS_GUI_DIR="${CMAKE_CURRENT_SOURCE_DIR}/python/logds/AGREE/gui" LOGDS_AGREE_SERVICE="${CMAKE_CURRENT_BINARY_DIR}/agree_service")   # pipeline::ide_on_browser
  add_executable(agree_service src/language/service.cpp)   # programs, YAML and graphs in one process: converts, checks, compiles and runs them for the GUI and from the command line
  target_link_libraries(agree_service PRIVATE logds_lang MKL::MKL)
  logds_apply_cxx_standard(agree_service)
else()
  message(STATUS "[logds] program language disabled: submodules/antlr4 not checked out (git submodule update --init submodules/antlr4)")
endif()
# optional Intel MKL sparse BLAS route (cmake -DLOGDS_MKL_ROOT=<prefix containing include/mkl.h and lib/libmkl_rt.so.3>)
if(LOGDS_MKL_ROOT AND EXISTS "${LOGDS_MKL_ROOT}/include/mkl_spblas.h")
  target_compile_definitions(logds_agree PUBLIC LOGDS_WITH_MKL)
  target_include_directories(logds_agree PUBLIC "${LOGDS_MKL_ROOT}/include")
  target_link_libraries(logds_agree PRIVATE MKL::MKL )
  set(CMAKE_BUILD_RPATH "${LOGDS_MKL_ROOT}/lib")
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
      target_link_libraries(${ex} PRIVATE logds_agree PRIVATE MKL::MKL)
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
  if(LOGDS_MKL_ROOT AND EXISTS "${LOGDS_MKL_ROOT}/include/mkl_spblas.h")
    add_executable(bench_mkl src/examples/bench_mkl.cpp)
    target_include_directories(bench_mkl PRIVATE "${LOGDS_MKL_ROOT}/include")
    target_link_libraries(bench_mkl PRIVATE logds_agree PRIVATE MKL::MKL)
    #set_target_properties(bench_mkl PROPERTIES BUILD_RPATH "${LOGDS_MKL_ROOT}/lib")
    logds_apply_cxx_standard(bench_mkl)
  endif()
  add_executable(dump_catalog src/examples/dump_catalog.cpp)   # JSON catalog of operators / losses / optimizers for the language editor's suggestions
  target_link_libraries(dump_catalog PRIVATE logds_agree)
  logds_apply_cxx_standard(dump_catalog)
  if(LOGDS_HAVE_LANG)   # main --config also takes a program (*.agree)
    target_link_libraries(main PRIVATE logds_lang)
    target_compile_definitions(main PRIVATE LOGDS_LANG)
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
  add_executable(logds_tests tests/test_merge.cpp tests/test_proposals.cpp tests/test_grad_clip.cpp tests/test_inplace.cpp tests/test_einsum.cpp tests/test_coo.cpp tests/test_equation.cpp tests/test_cart.cpp tests/test_dense_fused.cpp tests/test_tape.cpp tests/test_gbm.cpp tests/test_layouts.cpp tests/test_layout_ops.cpp tests/test_machine.cpp tests/test_index_sketch.cpp tests/test_experts_binary.cpp tests/test_plan.cpp tests/test_model_config.cpp tests/test_query_class.cpp tests/test_plan_phases.cpp tests/test_plan_mimic.cpp tests/test_equation_canon.cpp tests/test_route_index.cpp tests/test_cycles.cpp tests/test_language_prereqs.cpp)
  if(LOGDS_HAVE_LANG)
    target_sources(logds_tests PRIVATE tests/test_language.cpp)
    target_sources(logds_tests PRIVATE tests/test_pipeline_api.cpp)
    target_link_libraries(logds_tests PRIVATE logds_lang)
    target_compile_definitions(logds_tests PRIVATE LOGDS_LANG_EXAMPLES="${CMAKE_CURRENT_SOURCE_DIR}/python/logds/AGREE/gui/language/examples")
  endif()
  target_link_libraries(logds_tests PRIVATE logds_agree Catch2::Catch2WithMain MKL::MKL)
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
  if(LOGDS_HAVE_LANG)   # compile / run programs of the AGrEe language from Python (logds.AGREE.pipeline.model)
    target_link_libraries(logds_core PRIVATE logds_lang)
    target_compile_definitions(logds_core PRIVATE LOGDS_LANG)
  endif()
  add_custom_command(TARGET logds_core POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/python/logds" "${CMAKE_CURRENT_BINARY_DIR}/python/logds")   # the package next to the module (manual builds)
  install(TARGETS logds_core LIBRARY DESTINATION logds/AGREE/pipeline)
endif()
