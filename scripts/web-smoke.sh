#!/usr/bin/env bash
# Run every demo in the built live site (pages/play/) in headless Chrome:
# each page opened with ?run must say its output is the same as its
# test recorded. Serves pages/ locally under /X_eTaL-tensors/, the base
# it is built for. Needs Google Chrome; not in the gate (just publish
# runs it).
#   scripts/web-smoke.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
[ -x "$chrome" ] || command -v "$chrome" >/dev/null || { echo "web-smoke: no Chrome (set CHROME)" >&2; exit 127; }
[ -f "$root/pages/play/index.html" ] || { echo "web-smoke: no pages/play (just pages first)" >&2; exit 1; }
tmp="$(mktemp -d)"
ln -s "$root/pages" "$tmp/X_eTaL-tensors"
port=8765
(cd "$tmp" && exec uv run --no-project python3 -m http.server "$port" >/dev/null 2>&1) &
server=$!
trap 'kill $server 2>/dev/null; rm -rf "$tmp"' EXIT
sleep 1
fail=0; n=0
routes="$(ls "$root/demos" | grep -E '^[0-9][0-9]-.*\.xtl$' | sed 's/\.xtl$//; s/^/demo-/'
for d in "$root"/libs/*/demos/*.xtl; do l="$(basename "$(dirname "$(dirname "$d")")")"; echo "lib-$l-$(basename "$d" .xtl)"; done)"
while read -r r; do
  n=$((n + 1))
  got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
    --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/?run#$r" 2>/dev/null \
    | grep -o 'class="same"\|class="differs"' | head -1 || true)"
  [ "$got" = 'class="same"' ] || { echo "FAIL: $r: ${got:-no output}"; fail=1; }
done <<<"$routes"
echo "web-smoke: $([ $fail = 0 ] && echo ok || echo FAILED) ($n demos run in the browser)"
exit $fail
