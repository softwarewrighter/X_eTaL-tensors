#!/usr/bin/env bash
# Test the site's Rust crates (crates/, docs/plan.md T15): the engine's
# conformance test runs every demo through X_eTaL's own engine at the
# pinned commit, with the libraries embedded, and compares it with the
# output the demo's baseline recorded. The pinned clones come first
# (the crates use work/xetal and work/libraries by path).
#   scripts/web-test.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v cargo >/dev/null || { echo "web-test: cargo not found on PATH" >&2; exit 127; }
"$root/scripts/xetal.sh" >/dev/null
"$root/scripts/libraries.sh" >/dev/null
cd "$root/crates"
if ! out="$(cargo test -q 2>&1)"; then
  printf '%s\n' "$out" | tail -60
  echo "web-test: FAILED (cd crates && cargo test)"; exit 1
fi
echo "web-test: ok (every demo through the site's engine equals its baseline)"
