#!/usr/bin/env bash
# Build the live site (crates/tensors-web, Yew and WebAssembly) into
# pages/play/ with trunk, for GitHub Pages at /X_eTaL-tensors/play/
# (PUBLIC_URL overrides the base). Run by scripts/pages.py after the
# static pages.
#   scripts/web-build.sh [DIST]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dist="${1:-$root/pages/play}"
command -v trunk >/dev/null || { echo "web-build: trunk not found on PATH (cargo install trunk)" >&2; exit 127; }
"$root/scripts/xetal.sh" >/dev/null
"$root/scripts/libraries.sh" >/dev/null
cd "$root/crates/tensors-web"
trunk build --release --public-url "${PUBLIC_URL:-/X_eTaL-tensors/play/}" --dist "$dist" >/dev/null 2>&1 || {
  trunk build --release --public-url "${PUBLIC_URL:-/X_eTaL-tensors/play/}" --dist "$dist"; exit 1; }
rm -f "$dist/.trunk-lock"
echo "web-build: $(du -sh "$dist" | cut -f1) in ${dist#$root/}"
