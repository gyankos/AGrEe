#!/bin/sh
# build.sh [WORKDIR] - bundles app.mjs with CodeMirror 6 and Graphviz (viz-js, WebAssembly inlined) into dist/app.js (committed: running the editor needs no Node).
set -e
W=${1:-/tmp/agree_web}; HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$W"; cd "$W"
[ -d node_modules/esbuild ] || { npm init -y >/dev/null; npm i codemirror @codemirror/state @codemirror/view @codemirror/language @codemirror/autocomplete @codemirror/lint @codemirror/commands @viz-js/viz esbuild >/dev/null; }
NODE_PATH="$W/node_modules" npx esbuild "$HERE/app.mjs" --bundle --minify --format=esm --outfile="$HERE/dist/app.js" --log-level=warning
