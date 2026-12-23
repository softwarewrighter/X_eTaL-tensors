#!/usr/bin/env bash
# Run every demo in the built live site (pages/play/) in headless Chrome:
# each page opened with ?run must say its output is the same as its
# test recorded; an edited program in the link (#ROUTE&src=...) must run
# as edited; the interactive pages (playground, RGB images, operations,
# convolution, network, attention, LoRA, memory) must paint the state
# their links carry.
# Serves pages/ locally under /X_eTaL-tensors/, the base it is built
# for. Needs Google Chrome; not in the gate (just publish runs it).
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
# An edited program carried in the link (#ROUTE&src=...) runs as edited.
edit="$(uv run --no-project python3 -c 'import urllib.parse; print(urllib.parse.quote("\"tn:\" u_se< \"Tensor\"\ntn:d_escribe 2 3 r_eshape 0.0\n", safe="-_.~!*\x27()"))')"
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/?run#demo-01-scalar-to-tensor&src=$edit" 2>/dev/null || true)"
grep -q 'shape 2 3, rank 2, 6 elements' <<<"$got" && grep -q '(edited)' <<<"$got" \
  || { echo "FAIL: an edited program in the link"; fail=1; }
# ?check marks an edited program's error at its line.
edit="$(uv run --no-project python3 -c 'import urllib.parse; print(urllib.parse.quote("x := 1 2 3\ny := x + \"a\"\ny\n", safe="-_.~!*\x27()"))')"
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/?check#demo-01-scalar-to-tensor&src=$edit" 2>/dev/null || true)"
grep -q 'An error at line 2, column 6' <<<"$got" && grep -q 'class="line error"' <<<"$got" \
  || { echo "FAIL: an edited program's error, checked on opening"; fail=1; }
# ?check marks a shape error found before the run at its call, with
# the library's own message, as it marks a type error.
edit="$(uv run --no-project python3 -c 'import urllib.parse; print(urllib.parse.quote("\"ct:\" u_se< \"Contract\"\na := 2 3 r_eshape 1\nb := a ct:m_atmul 5 4 r_eshape 1\n", safe="-_.~!*\x27()"))')"
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/?check#demo-07-tensor-contraction&src=$edit" 2>/dev/null || true)"
grep -q 'An error at line 3, column 6' <<<"$got" && grep -q 'contracted lengths 3 and 5 differ: shapes 2 3 and 5 4' <<<"$got" \
  && grep -q 'class="line error"' <<<"$got" \
  || { echo "FAIL: an edited program's shape error, checked on opening"; fail=1; }
# ?notebook=1: demo 10 with its first statement run, kt's shape as the
# analyzer knows it before the run.
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=40000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/?notebook=1#demo-10-transformer-tensors" 2>/dev/null || true)"
grep -q '<tr class="before"><td><code>kt</code></td><td><code>Float</code></td><td>2 2 3 4</td><td>4</td><td>48</td><td>384</td>' <<<"$got" \
  && grep -q 'before the run' <<<"$got" \
  || { echo "FAIL: demo 10 as a notebook, before the run"; fail=1; }
# ?notebook: demo 10's bindings, kt (K transposed) of shape 2 2 3 4.
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=40000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/?notebook#demo-10-transformer-tensors" 2>/dev/null || true)"
grep -q '<td><code>kt</code></td><td><code>Float</code></td><td>2 2 3 4</td><td>4</td><td>48</td><td>384</td>' <<<"$got" \
  || { echo "FAIL: demo 10 as a notebook"; fail=1; }
# The playground: a state carried in the link, run; the element at index
# 2 1 3 (15, at address 14) marked, and the transpose's strides.
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/#playground&shape=2.3.4&at=2.1.3&slice=2.2.2&view=t" 2>/dev/null || true)"
grep -q 'shape 2 3 4, rank 3, 24 elements' <<<"$got" && grep -q 'title="address 14" class="cell at">15<sub>14</sub>' <<<"$got" \
  && grep -q 'The transpose: shape 4 3 2, strides 1 4 12' <<<"$got" \
  || { echo "FAIL: the playground"; fail=1; }
# RGB images: a state carried in the link, run; stored CHW, cropped to 6 by 6.
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/#rgb&gain=150.50.100&light=20.130&crop=2.2.6.6&gray&chw" 2>/dev/null || true)"
grep -q 'Shape \[3,6,6\], Rank 3, Elements 108' <<<"$got" && grep -q 'Gray, the contraction' <<<"$got" \
  || { echo "FAIL: RGB images"; fail=1; }
# The operations table: a mismatch in the link gives the library's error;
# the convolution explorer: a padded Sobel state, its window's sum.
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/#operations&op=matmul&a=2.3&b=4.3" 2>/dev/null || true)"
grep -q 'contracted lengths 3 and 4 differ: shapes 2 3 and 4 3' <<<"$got" && grep -q '<code>\[8,2,4\]</code>' <<<"$got" \
  || { echo "FAIL: the operations table"; fail=1; }
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/#convolution&size=6&kernel=1&stride=1&pad=1&c=1&o=1&b=1&at=7" 2>/dev/null || true)"
grep -q '9\*2 + 0\*-1 + 9\*0 + 9\*1 = 27' <<<"$got" && grep -q 'rounded down = 6' <<<"$got" \
  || { echo "FAIL: the convolution explorer"; fail=1; }
# The networks pages: each from its link, a number its run gives.
smoke() { # route, pattern, name
  got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
    --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-tensors/play/#$1" 2>/dev/null || true)"
  grep -q "$2" <<<"$got" || { echo "FAIL: $3"; fail=1; }
}
smoke 'network&b=32&in=784&h=64.32&c=10' '52,650' 'the network page'
smoke 'attention&b=2&h=2&t=6&d=3&at=1.2' '\[2,2,6,6\]' 'the transformer microscope'
smoke 'lora&size=4096.1024&r=64&bits=4' 'B and A are 7.81% of W' 'the LoRA page'
smoke 'memory&shape=2.32.1.32.4096.128&bits=16&gib=80' '2.50% of a 80 GiB device' 'the memory calculator'
echo "web-smoke: $([ $fail = 0 ] && echo ok || echo FAILED) ($n demos run in the browser, an edited one run, one checked for a type error and one for a shape error, a notebook run and one before the run, the playground, RGB images, the operations table, the convolution explorer, the network, the transformer microscope, LoRA, the memory calculator)"
exit $fail
