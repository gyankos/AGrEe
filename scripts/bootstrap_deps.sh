#!/usr/bin/env bash
# Fetches and builds the third-party dependencies into ./third_party (NumCpp is header-only).
# Intel oneMKL (strongly recommended: the sparse routes plan.*.mkl_spmm / batched.mkl.* and the MKL GEMM need it). CMake finds it through MKLConfig.cmake (find_package(MKL CONFIG)).
#   preferred, with root:   Intel oneAPI apt repository (https://www.intel.com/content/www/us/en/docs/oneapi-toolkit/installation-guide-linux/latest/install-oneapi-toolkit-with-apt.html)
#                           sudo apt install intel-oneapi-mkl-devel   (several GB);   then   source /opt/intel/oneapi/setvars.sh   or   cmake -DCMAKE_PREFIX_PATH=/opt/intel/oneapi/mkl/latest
#   without root / small:   bootstrap_deps.sh [dir] --with-mkl   installs the pip wheels `mkl` + `mkl-devel` (they ship MKLConfig.cmake too, ~650 MB) into <third_party>/mkl_env
# libTorch (optional) is NOT handled here: download it from pytorch.org and pass
#   -DCMAKE_PREFIX_PATH=/path/to/libtorch   to the CMake configure step.
set -euo pipefail
WITH_MKL=0; ARGS=()
for a in "$@"; do if [ "$a" = "--with-mkl" ]; then WITH_MKL=1; else ARGS+=("$a"); fi; done
TP="${ARGS[0]:-$(cd "$(dirname "$0")/.." && pwd)/third_party}"
mkdir -p "$TP/build" && cd "$TP"
[ -d NumCpp ]      || git clone --depth 1 https://github.com/dpilger26/NumCpp.git
[ -d lemon-graph ] || git clone --depth 1 https://github.com/The-OpenROAD-Project/lemon-graph.git
[ -d yaml-cpp ]    || git clone --depth 1 https://github.com/jbeder/yaml-cpp.git
[ -d indicators ]  || git clone --depth 1 https://github.com/p-ranav/indicators.git   # header only
[ -d magic_enum ] || git clone --depth 1 https://github.com/Neargye/magic_enum.git   # header only: enum reflection (meta-model)
[ -d highway ]     || git clone --depth 1 --branch 1.2.0 https://github.com/google/highway.git   # portable SIMD (run-time dispatch)
[ -f json/include/nlohmann/json.hpp ] || { mkdir -p json/include/nlohmann && curl -fsSL -o json/include/nlohmann/json.hpp https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp; }   # single header: JSON (boosted experts, include/logds/AGREE/backends/gbm.hpp)
[ -d Catch2 ]      || git clone --depth 1 --branch v3.8.1 https://github.com/catchorg/Catch2.git   # unit tests (tests/)
[ -d nanobind ]    || git clone --depth 1 --recursive https://github.com/wjakob/nanobind.git   # only for -DLOGDS_BUILD_PYTHON=ON
cmake -S lemon-graph -B build/lemon -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$TP/install" \
      -DLEMON_ENABLE_GLPK=NO -DLEMON_ENABLE_COIN=NO -DLEMON_ENABLE_ILOG=NO -DLEMON_ENABLE_SOPLEX=NO -DBUILD_TESTING=OFF
cmake --build build/lemon -j"$(nproc)" && cmake --install build/lemon
cmake -S yaml-cpp -B build/yaml -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$TP/install" \
      -DYAML_BUILD_SHARED_LIBS=OFF -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build build/yaml -j"$(nproc)" && cmake --install build/yaml
if [ "$WITH_MKL" = 1 ]; then
  [ -d "$TP/mkl_env" ] || python3 -m venv "$TP/mkl_env"
  "$TP/mkl_env/bin/pip" install --quiet mkl mkl-devel          # headers: mkl.h, mkl_spblas.h, mkl_cblas.h; libraries: libmkl_rt.so.3 (+ the threading layers)
  M="$TP/mkl_env"
  [ -f "$M/include/mkl_spblas.h" ] && [ -f "$M/lib/libmkl_rt.so.3" ] || { echo "MKL wheels installed but headers/libs not found under $M" >&2; exit 1; }
  echo "MKL ready in $M. Configure with (CMake finds it through MKLConfig.cmake, no other MKL flag needed):"
  echo "  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$M"
  echo "  and run with: export LD_LIBRARY_PATH=$M/lib:\$LD_LIBRARY_PATH MKL_THREADING_LAYER=GNU"
else
  echo "No MKL requested (apt: intel-oneapi-mkl-devel, or --with-mkl): the build falls back to OpenBLAS or the built-in kernel and the MKL sparse routes are compiled out (run with --with-mkl to install it)."
fi
echo "Dependencies ready in $TP"
