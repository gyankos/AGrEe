#!/bin/sh
# build_ts.sh WORKDIR - generates the TypeScript parser of AGrEe.g4 (antlr-ng, no Java needed) and bundles the grammar test with esbuild; run `node WORKDIR/test_grammar.bundle.mjs`.
set -e
W=${1:?workdir}; HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$W"; cd "$W"
[ -d node_modules/antlr-ng ] || { npm init -y >/dev/null; npm i antlr-ng antlr4ng esbuild >/dev/null; }
cp "$HERE/AGrEe.g4" "$HERE/test_grammar.mjs" . ; rm -rf gen; npx antlr-ng -Dlanguage=TypeScript -o gen AGrEe.g4
sed -i 's#\./\(AGrEe[A-Za-z]*\)\.js#./\1.ts#' gen/*.ts        # the generated files import ./X.js; esbuild resolves the .ts sources
npx esbuild test_grammar.mjs --bundle --platform=node --format=esm --outfile=test_grammar.bundle.mjs --log-level=error
