#!/usr/bin/env bash
# Fetches and builds the third-party dependencies into ./third_party (NumCpp is header-only).
# libTorch (optional) is NOT handled here: download it from pytorch.org and pass
#   -DCMAKE_PREFIX_PATH=/path/to/libtorch   to the CMake configure step.
set -euo pipefail
TP="${1:-$(cd "$(dirname "$0")/.." && pwd)/third_party}"
mkdir -p "$TP/build" && cd "$TP"
[ -d NumCpp ]      || git clone --depth 1 https://github.com/dpilger26/NumCpp.git
[ -d lemon-graph ] || git clone --depth 1 https://github.com/The-OpenROAD-Project/lemon-graph.git
[ -d yaml-cpp ]    || git clone --depth 1 https://github.com/jbeder/yaml-cpp.git
[ -d indicators ]  || git clone --depth 1 https://github.com/p-ranav/indicators.git   # header only
[ -d magic_enum ] || git clone --depth 1 https://github.com/Neargye/magic_enum.git   # header only: enum reflection (meta-model)
[ -d highway ]     || git clone --depth 1 --branch 1.2.0 https://github.com/google/highway.git   # portable SIMD (run-time dispatch)
[ -d Catch2 ]      || git clone --depth 1 --branch v3.8.1 https://github.com/catchorg/Catch2.git   # unit tests (tests/)
[ -d nanobind ]    || git clone --depth 1 --recursive https://github.com/wjakob/nanobind.git   # only for -DLOGDS_BUILD_PYTHON=ON
cmake -S lemon-graph -B build/lemon -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$TP/install" \
      -DLEMON_ENABLE_GLPK=NO -DLEMON_ENABLE_COIN=NO -DLEMON_ENABLE_ILOG=NO -DLEMON_ENABLE_SOPLEX=NO -DBUILD_TESTING=OFF
cmake --build build/lemon -j"$(nproc)" && cmake --install build/lemon
cmake -S yaml-cpp -B build/yaml -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$TP/install" \
      -DYAML_BUILD_SHARED_LIBS=OFF -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build build/yaml -j"$(nproc)" && cmake --install build/yaml
echo "Dependencies ready in $TP"
