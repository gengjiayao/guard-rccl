#!/usr/bin/env bash
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
build_dir=$(mktemp -d "${TMPDIR:-/tmp}/rxcc-check.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
compiler=${CXX:-c++}

"$compiler" -std=c++17 -O2 -Wall -Wextra -I"$repo_dir/src/include" \
  "$repo_dir/scripts/rxcc/budget_test.cc" -o "$build_dir/budget_test"
"$build_dir/budget_test"
"$compiler" -std=c++17 -O2 -Wall -Wextra -I"$repo_dir/src/include" \
  "$repo_dir/scripts/rxcc/semantic_test.cc" -o "$build_dir/semantic_test"
"$build_dir/semantic_test"
make -C "$repo_dir/ext-tuner/rxcc" BUILD_DIR="$build_dir/tuner" CXX="$compiler" check
