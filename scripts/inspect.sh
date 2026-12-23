#!/usr/bin/env bash
# Each top-level binding of a program: type, shape, rank, elements, bytes,
# strides and the operation that made it, known before the run where the
# analyzer knows them (crates/shape-analyzer): just inspect prog.xtl;
# just inspect prog.xtl --run fills in the rest from a run.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
args=()
for a in "$@"; do
    case "$a" in
        --run) args+=("$a") ;;
        *) args+=("$(cd "$(dirname "$a")" && pwd)/$(basename "$a")") ;;
    esac
done
[ ${#args[@]} -ge 1 ] || { echo "usage: just inspect PROGRAM.xtl [--run]" >&2; exit 2; }
exec cargo run -q --release --manifest-path "$here/crates/Cargo.toml" -p shape-analyzer --bin inspect -- "${args[@]}"
