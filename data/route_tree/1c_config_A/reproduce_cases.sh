#!/usr/bin/env bash
# Regenerates the 507-case "thin" workload of configuration A and verifies it byte for byte.
#   reproduce_cases.sh <out_dir>      (run from a checkout of git tag foresum-1c-v2 / commit 35e58c9; the generator is seeded per case name)
set -euo pipefail; OUT=${1:?out_dir}; ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
python3 "$ROOT/scripts/gen_current_dataset.py" "$OUT" --workers 1
# = gen_workloads.py --max-nnz 2600 --seed 20261103 --R 16 --cases data/workloads/current_cases.txt
(cd "$OUT" && sha256sum -c --quiet "$ROOT/data/route_tree/1c_config_A/wl_thin.sha256" && echo "all $(wc -l < "$ROOT/data/route_tree/1c_config_A/wl_thin.sha256") operand/reference files identical to configuration A")
