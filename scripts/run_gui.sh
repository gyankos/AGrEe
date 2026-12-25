#!/usr/bin/env bash
# run_gui.sh <build_dir> [model.agree|model.yaml] [server options...]   - the AGrEe editor, timed the way the other scripts time: ONE core chosen by bench_cores, everything else off it
#   build_dir   CMake build with agree_service; probe_machine for the hardware probes, tune_routes (and fit_gate) to train the decision model
# Environment, as in run_pipeline.sh:   CPU=n  force the timing core    SHIELD=1  isolate it during every timed job (sudo)    GOVERNOR=1  performance governor on it meanwhile (sudo)
#   PYTHON   python with numpy pandas scikit-learn torch, for the training (default python3)    PORT=8765    LOGDS_MACHINE   another machine file for the runs
# python/logds/AGREE/gui/README.md explains what runs on which core.
set -euo pipefail
BUILD=${1:?build_dir (cmake build with agree_service)}; shift; HERE=$(cd "$(dirname "$0")" && pwd)
[ -x "$BUILD/agree_service" ] || { echo "no $BUILD/agree_service: cmake --build $BUILD --target agree_service probe_machine tune_routes" >&2; exit 2; }
PY=${PYTHON:-python3}; A=(--service "$BUILD/agree_service" --port "${PORT:-8765}" --python "$PY"); [ -n "${CPU:-}" ] && A+=(--core "$CPU")
if [ "${SHIELD:-0}" = 1 ] || [ "${GOVERNOR:-0}" = 1 ]; then [ "$(id -u)" = 0 ] || sudo -v; fi
exec "$PY" -I "$HERE/../python/logds/AGREE/gui/server.py" "${A[@]}" "$@"
