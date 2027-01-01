# tune_routes_roi: tune_routes with DynamoRIO's memory tracer linked in, started and stopped around the one execution that logds_roi_begin / logds_roi_end bracket, so that a trace holds
# that call and nothing of the program's set-up. Its own directory on purpose: DynamoRIO's helpers change compile flags for the directory they are called in, and the library and the
# timed tune_routes must be built exactly as without it. The kernels are the same library objects in both programs.
# DynamoRIO's configuration accepts gcc and clang by name and stops at any other compiler; icx takes the same flags and links with the same GNU linker
set(CMAKE_COMPILER_IS_GNUCC TRUE)
find_package(DynamoRIO REQUIRED)        # -DDynamoRIO_DIR=<DynamoRIO build>/cmake
# a DynamoRIO used from its build tree maps "Release" to a configuration it never exported (DynamoRIOMap64.cmake), which leaves its libraries without a location
get_property(_imported DIRECTORY PROPERTY IMPORTED_TARGETS)
foreach(t IN LISTS _imported)
  set_property(TARGET ${t} PROPERTY MAP_IMPORTED_CONFIG_RELEASE Release)
endforeach()
add_executable(tune_routes_roi "${PROJECT_SOURCE_DIR}/src/examples/tune_routes.cpp")
logds_apply_cxx_standard(tune_routes_roi)
target_compile_definitions(tune_routes_roi PRIVATE LOGDS_TRACE_ROI)
configure_DynamoRIO_static(tune_routes_roi)
# DynamoRIO exports its extensions but not the tracer itself: it is declared here, with what it needs (clients/drcachesim/CMakeLists.txt, add_drmemtrace). The 'drstatic' builds
# are the ones made for a program that links DynamoRIO statically
if(NOT TARGET elftc)      # the symbol reader drsyms needs: a library that ships in DynamoRIO's sources
  add_library(elftc STATIC IMPORTED)
  set_target_properties(elftc PROPERTIES IMPORTED_LOCATION "${PROJECT_SOURCE_DIR}/submodules/dynamorio/ext/drsyms/libelftc/lib64/libelftc.a")
endif()
add_library(drmemtrace_static STATIC IMPORTED)
set(_needs "")
foreach(e drmgr drsyms drwrap drreg drutil drstatecmp drx drcovlib drbbdup drpttracer)
  if(TARGET ${e}_drstatic)
    list(APPEND _needs ${e}_drstatic)
  endif()
endforeach()
foreach(l drcontainers_drstatic)
  if(TARGET ${l})
    list(APPEND _needs ${l})
  endif()
endforeach()
find_library(_lz4 lz4)
find_library(_snappy snappy)
foreach(l ${_lz4} ${_snappy})
  if(l)
    list(APPEND _needs ${l})
  endif()
endforeach()
set_target_properties(drmemtrace_static PROPERTIES IMPORTED_LOCATION "${DynamoRIO_DIR}/../clients/lib64/release/libdrmemtrace_drstatic.a" INTERFACE_LINK_LIBRARIES "${_needs};z")
use_DynamoRIO_drmemtrace_tracer(tune_routes_roi)
use_DynamoRIO_static_client(tune_routes_roi drmemtrace_static)
target_link_libraries(tune_routes_roi logds_agree)      # the plain signature: DynamoRIO's helpers use it on the same target
set_target_properties(tune_routes_roi PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
