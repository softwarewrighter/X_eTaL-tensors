#!/usr/bin/env bash
# The gate (adapted from X_eTaL-libraries' scripts/gate.sh): the pinned
# X_eTaL (scripts/check-xetal.sh) and X_eTaL-libraries
# (scripts/libraries.sh), the library tooling checking itself
# (scripts/selftest-libs.sh), every library's baselines and pinned types
# (scripts/test-libs.sh, reg-rs), the numbered demos' baselines
# (scripts/test-demos.sh), every demo through the site's engine
# (scripts/web-test.sh, cargo), every example on a library page found
# in its baselines (scripts/check-examples.py), the static site built and
# its links checked (scripts/pages.py --check), American spellings and the CHANGES.md
# form (each checker with its self-test first), then ASCII-only markdown
# for the docs we own.
#   scripts/gate.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
"$root/scripts/check-xetal.sh"
"$root/scripts/libraries.sh" >/dev/null
echo "libraries: ok ($(cut -c1-7 "$root/LIBRARIES_COMMIT"))"
"$root/scripts/selftest-libs.sh"
"$root/scripts/test-libs.sh"
"$root/scripts/test-demos.sh"
"$root/scripts/web-test.sh"
"$root/scripts/check-examples.py"
"$root/scripts/pages.py" --check
"$root/scripts/check-spelling.py" --self-test
"$root/scripts/check-spelling.py"
"$root/scripts/check-changes.py" --self-test
"$root/scripts/check-changes.py"
md=(README.md CHANGES.md)
for f in docs/*.md crates/README.md libs/*/README.md libs/*/docs/*.md; do [ -e "$f" ] && md+=("$f"); done
for f in "${md[@]}"; do sw-markdown-checker -f "$f" >/dev/null || { sw-markdown-checker -f "$f"; exit 1; }; done
echo "markdown: ok (${#md[@]} files, ASCII only)"
echo "gate: ok"
