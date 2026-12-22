#!/usr/bin/env bash
# The shape errors of a program's tensor library calls, found before it
# runs (crates/shape-analyzer): just shapes prog.xtl. Exit 1 on an error.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: just shapes PROGRAM.xtl" >&2; exit 2; }
here="$(cd "$(dirname "$0")/.." && pwd)"
prog="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
exec cargo run -q --release --manifest-path "$here/crates/Cargo.toml" -p shape-analyzer --bin shapes -- "$prog"
