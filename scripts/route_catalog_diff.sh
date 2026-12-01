#!/usr/bin/env bash
# route_catalog_diff.sh - regression check of any change to how routes are registered: dump the catalogue (name, family, flags, library, witness, equations, models) and diff it with an earlier dump.
#   route_catalog_diff.sh save <prefix> [build_dir=/tmp/cfg_new]       writes <prefix>.catalog and <prefix>.models
#   route_catalog_diff.sh diff <prefix_before> [build_dir=/tmp/cfg_new]   dumps the current registry and diffs it with <prefix_before>; exit 0 only if identical
set -euo pipefail
B=${3:-/tmp/cfg_new}; [ -x "$B/dump_routes" ] || { echo "build dump_routes first (cmake --build $B --target dump_routes)" >&2; exit 1; }
case "$1" in
  save) "$B/dump_routes" "$2"; wc -l "$2.catalog" "$2.models";;
  diff) T=$(mktemp -d); "$B/dump_routes" "$T/now"; diff "$2.catalog" "$T/now.catalog" && diff "$2.models" "$T/now.models" && echo "identical";;
  *) echo "usage: save|diff <prefix> [build_dir]" >&2; exit 2;;
esac
