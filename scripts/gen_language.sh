#!/bin/sh
# gen_language.sh - regenerates the C++ parser of the program language from python/logds/AGREE/gui/language/AGrEe.g4 into src/language/gen (committed, so a build needs no Node).
# Needs Node (npm i antlr-ng in a work directory, no Java). The TypeScript parser of the editor is built by gui/language/build_ts.sh from the same grammar.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); W=${1:-/tmp/agree_antlr}
mkdir -p "$W"; cd "$W"
[ -d node_modules/antlr-ng ] || { npm init -y >/dev/null; npm i antlr-ng >/dev/null; }
cp "$ROOT/python/logds/AGREE/gui/language/AGrEe.g4" .
rm -rf gen; npx antlr-ng AGrEe.g4 -o gen -Dlanguage=Cpp -p logds::AGREE::lang -v
mkdir -p "$ROOT/src/language/gen"; cp gen/AGrEe*.h gen/AGrEe*.cpp "$ROOT/src/language/gen/"
