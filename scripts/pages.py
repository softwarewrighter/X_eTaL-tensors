#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown==3.7"]
# ///
"""Build the static site (pages/, untracked; scripts/publish-pages.sh puts it on gh-pages).

Every page comes from files tracked on main:
  index.html          README.md
  libraries.html      the library catalog, from scripts/libs.py
  lib-NAME.html       libs/NAME/docs/README.md, the library's reference page
  demos.html          every demo: the numbered ones (demos/), then each library's
  demo-NN-name.html   demos/NN-name.xtl beside its recorded output (demos/baselines/)
  lib-NAME-D.html     libs/NAME/demos/D.xtl beside its output (libs/NAME/tests/demo-D.out)
X_eTaL source is shown decorated, as `xetal render --html` draws it (the
pinned xetal, scripts/xt), with the ASCII as typed under it; session lines
on the library pages (six spaces in) are drawn the same way. Outputs are the
baselines the gate checks, so the site shows only what the tests produce.
Plain HTML and CSS, no JavaScript.

--check builds into a temporary directory and fails unless every demo has a
page and every link resolves (a page here, an image copied here, or a file
in the repository, tracked or about to be, for links to GitHub).
Then the live site (crates/tensors-web) is built into pages/play/ by
scripts/web-build.sh, unless --no-web; each static demo page links to
its live version ("Run it live": play/?run#ROUTE, ROUTE the page's name).
  scripts/pages.py [--out DIR] [--check] [--no-web]
"""
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/softwarewrighter/X_eTaL-tensors"
BLOB = REPO + "/blob/main/"
TREE = REPO + "/tree/main/"
XETAL = ROOT / "bin" / "xetal"   # rendering needs no libraries: the pinned binary itself

CSS = """
:root { --ink: #1f2937; --muted: #6b7280; --rule: #e5e7eb; --bg: #ffffff; --code: #f8fafc; --accent: #6d28d9; }
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: var(--bg); font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { border-bottom: 1px solid var(--rule); padding: 0.6rem 1.25rem; display: flex; gap: 1.25rem; align-items: center; flex-wrap: wrap; }
header a { color: var(--ink); text-decoration: none; font-weight: 600; }
header a.home { color: var(--accent); }
main { max-width: 72rem; margin: 0 auto; padding: 1rem 1.25rem 3rem; }
a { color: var(--accent); }
h1, h2, h3 { line-height: 1.25; }
table { border-collapse: collapse; margin: 1rem 0; display: block; overflow-x: auto; }
th, td { border: 1px solid var(--rule); padding: 0.3rem 0.6rem; text-align: left; vertical-align: top; }
th { background: var(--code); }
pre { background: var(--code); border: 1px solid var(--rule); border-radius: 6px; padding: 0.75rem 1rem; overflow-x: auto; }
pre, code { font-family: "JetBrains Mono", "DejaVu Sans Mono", Menlo, Consolas, monospace; font-size: 0.9rem; }
p code, td code, li code { background: var(--code); padding: 0.05rem 0.25rem; border-radius: 4px; }
.pair { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 1rem; }
@media (max-width: 60rem) { .pair { grid-template-columns: minmax(0, 1fr); } }
.pair h2 { font-size: 1rem; color: var(--muted); margin: 0.5rem 0; }
details { margin: 1rem 0; }
summary { cursor: pointer; color: var(--muted); }
footer { border-top: 1px solid var(--rule); color: var(--muted); font-size: 0.85rem; padding: 1rem 1.25rem; text-align: center; }
.c-comment, .c-doc { color: #6b7280; font-style: italic; }
.c-heading { color: #374151; font-weight: 700; }
.c-string, .c-quote { color: #047857; }
.c-number { color: #b45309; }
.c-builtin { color: #1d4ed8; }
.c-libfunc { color: #7c3aed; }
.c-macro { color: #be185d; font-weight: 600; }
.c-symbol { color: #0f766e; }
"""


def run_xetal(*args):
    r = subprocess.run([str(XETAL), *args], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"pages: xetal {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout


def render_file(path):
    """A source file decorated, as HTML spans."""
    return run_xetal("render", "--html", str(path))


_render_cache = {}


def render_expr(text):
    """One line of X_eTaL decorated, as HTML spans."""
    if text not in _render_cache:
        r = subprocess.run([str(XETAL), "render", "--html", "-e", text], capture_output=True, text=True)
        _render_cache[text] = r.stdout.rstrip("\n") if r.returncode == 0 else html.escape(text)
    return _render_cache[text]


def libraries():
    """(name, alias, summary) for each library, as scripts/libs.py lists them."""
    out = subprocess.run([str(ROOT / "scripts" / "libs.py"), "table"], capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[0] != "name" and (ROOT / "libs" / parts[0]).is_dir():
            rows.append((parts[0], parts[1], parts[2]))
    return rows


def demo_header(path):
    """The demo's title and description: its header comment, without the run line."""
    lines = []
    for line in path.read_text().splitlines()[1:]:
        if not line.startswith("#") or line.startswith("##"):
            break
        lines.append(line[1:].strip())
    text = " ".join(lines)
    text = re.sub(r"\s*Run with \"[^\"]*\"\.?", "", text).strip()
    m = re.match(r"(\d\d)\. ([^:.]*)[:.]\s*(.*)", text)
    if m:
        d = m.group(3)
        return f"{m.group(1)}. {m.group(2)}", d[:1].upper() + d[1:]
    return path.stem.replace("-", " "), text


def page_name(rel):
    """The page a repository path is shown on, or None."""
    p = rel.as_posix()
    if p == "README.md":
        return "index.html"
    m = re.fullmatch(r"libs/([A-Za-z0-9]+)/(docs/)?README\.md", p)
    if m:
        return f"lib-{m.group(1)}.html"
    m = re.fullmatch(r"libs/([A-Za-z0-9]+)/demos/([A-Za-z0-9-]+)\.xtl", p)
    if m:
        return f"lib-{m.group(1)}-{m.group(2)}.html"
    m = re.fullmatch(r"demos/(\d\d-[A-Za-z0-9-]+)\.xtl", p)
    if m:
        return f"demo-{m.group(1)}.html"
    return None


def rewrite_links(body, source, out):
    """Links in a page made from the repository file source: to a page here,
    to an image copied here, or to the file on GitHub."""
    base = (ROOT / source).parent

    def fix(m):
        attr, href = m.group(1), html.unescape(m.group(2))
        if re.match(r"[a-z]+:", href) or href.startswith("#"):
            return m.group(0)
        path, _, frag = href.partition("#")
        target = Path(os.path.normpath(base / path))
        try:
            rel = target.relative_to(ROOT)
        except ValueError:
            return m.group(0)
        page = page_name(rel)
        if page:
            new = page
        elif rel.parts and rel.parts[0] == "images":
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, out / rel)
            new = rel.as_posix()
        elif target.is_dir():
            new = TREE + rel.as_posix()
        else:
            new = BLOB + rel.as_posix()
        if frag:
            new += "#" + frag
        return f'{attr}="{html.escape(new)}"'

    return re.sub(r'\b(href|src)="([^"]*)"', fix, body)


def decorate_code(body):
    """Session lines (six spaces in) and import lines in code blocks drawn decorated."""

    def block(m):
        lines = html.unescape(m.group(2)).split("\n")
        out = []
        for line in lines:
            if line.startswith("      ") and line.strip():
                out.append("      " + render_expr(line.strip()))
            elif re.match(r'^"[a-z]+:" u_se< ', line):
                out.append(render_expr(line))
            else:
                out.append(html.escape(line))
        return m.group(1) + "\n".join(out) + "</code></pre>"

    return re.sub(r'(<pre><code>)(.*?)</code></pre>', block, body, flags=re.S)


def page(title, body):
    nav = "".join(
        f'<a href="{h}">{t}</a>'
        for h, t in [("play/", "Live"), ("demos.html", "Demos"), ("libraries.html", "Libraries"), (REPO, "Source")]
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} - X_eTaL tensors</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<header><a class="home" href="index.html">X_eTaL tensors</a>{nav}</header>
<main>
{body}
</main>
<footer>Built from the sources and the recorded test outputs of
<a href="{REPO}">X_eTaL-tensors</a>. Copyright (c) 2026 Michael A Wright. MIT license.</footer>
</body>
</html>
"""


def md(source, out):
    text = (ROOT / source).read_text()
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    return decorate_code(rewrite_links(body, source, out))


def demo_page(src, output, back, out):
    title, desc = demo_header(src)
    raw = src.read_text()
    body = f"""<p><a href="{back[0]}">{html.escape(back[1])}</a></p>
<h1>{html.escape(title)}</h1>
<p>{html.escape(desc)}</p>
<div class="pair">
<section><h2>Program</h2><pre><code>{render_file(src).rstrip()}</code></pre></section>
<section><h2>Output (recorded by the tests)</h2><pre><code>{html.escape(output.rstrip())}</code></pre></section>
</div>
<details><summary>The program as typed (ASCII)</summary><pre><code>{html.escape(raw.rstrip())}</code></pre></details>
<p><a href="play/?run#{page_name(src.relative_to(ROOT))[:-5]}">Run it live</a>, in your browser.
<a href="{BLOB}{src.relative_to(ROOT).as_posix()}">{html.escape(src.relative_to(ROOT).as_posix())}</a> on GitHub</p>
"""
    return page(title, body)


def build(out):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / ".nojekyll").write_text("")
    (out / "style.css").write_text(CSS.lstrip())
    (out / "index.html").write_text(page("Tensors for X_eTaL", md("README.md", out)))
    libs = libraries()
    rows = "".join(
        f'<tr><td><a href="lib-{n}.html">{n}</a></td><td><code>{html.escape(a)}</code></td><td>{html.escape(s)}</td></tr>'
        for n, a, s in libs
    )
    (out / "libraries.html").write_text(page("Libraries", f"""<h1>Libraries</h1>
<p>Tensor libraries written in X_eTaL, each with its tests, pinned types, reference page and demos.</p>
<table><tr><th>Library</th><th>Alias</th><th>What</th></tr>{rows}</table>"""))
    items = []
    numbered = sorted((ROOT / "demos").glob("[0-9][0-9]-*.xtl"))
    for src in numbered:
        output = (ROOT / "demos" / "baselines" / f"{src.stem}.out").read_text()
        name = page_name(src.relative_to(ROOT))
        (out / name).write_text(demo_page(src, output, ("demos.html", "All demos"), out))
        title, desc = demo_header(src)
        items.append(f'<li><a href="{name}">{html.escape(title)}</a>: {html.escape(desc)}</li>')
    lib_items = []
    for n, a, s in libs:
        (out / f"lib-{n}.html").write_text(page(n, md(f"libs/{n}/docs/README.md", out)))
        for src in sorted((ROOT / "libs" / n / "demos").glob("*.xtl")):
            output = (ROOT / "libs" / n / "tests" / f"demo-{src.stem}.out").read_text()
            name = page_name(src.relative_to(ROOT))
            (out / name).write_text(demo_page(src, output, (f"lib-{n}.html", f"The {n} library"), out))
            title, desc = demo_header(src)
            lib_items.append(f'<li><a href="{name}">{n}: {html.escape(src.stem)}</a>: {html.escape(desc)}</li>')
    (out / "demos.html").write_text(page("Demos", f"""<h1>Demos</h1>
<p>Each demo is an X_eTaL program shown beside the output its test recorded.
<a href="play/">Run them live</a>, in your browser, on X_eTaL's own engine.</p>
<h2>From scalars to transformers</h2><ol class="plain">{''.join(items)}</ol>
<h2>The libraries' demos</h2><ul>{''.join(lib_items)}</ul>"""))
    return numbered


def check(out):
    bad = []
    tracked = set(subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split())
    dirs = {str(Path(p).parent) for p in tracked} | {
        "/".join(Path(p).parts[:i]) for p in tracked for i in range(1, len(Path(p).parts))}
    demos = [p.relative_to(ROOT) for p in (ROOT / "demos").glob("[0-9][0-9]-*.xtl")] + [
        p.relative_to(ROOT) for p in (ROOT / "libs").glob("*/demos/*.xtl")]
    for d in demos:
        if not (out / page_name(d)).exists():
            bad.append(f"{d}: no page")
    pages = sorted(out.glob("*.html"))
    for p in pages:
        for full in re.findall(r'\b(?:href|src)="([^"]*)"', p.read_text()):
            href, _, frag = html.unescape(full).partition("#")
            if href.startswith(BLOB):
                if href[len(BLOB):] not in tracked:
                    bad.append(f"{p.name}: {href}: not a tracked file")
            elif href.startswith(TREE):
                if href[len(TREE):] not in dirs:
                    bad.append(f"{p.name}: {href}: not a tracked directory")
            elif re.match(r"[a-z]+:", href) or not href:
                continue
            elif href in ("play/", "play/?run"):
                # The live site (scripts/web-build.sh); its route is a demo's page here.
                if frag and not (out / f"{frag}.html").exists():
                    bad.append(f"{p.name}: {full}: no such demo")
            elif not (out / href).exists():
                bad.append(f"{p.name}: {href}: no such page")
    for b in bad:
        print(f"check-pages: {b}", file=sys.stderr)
    print(f"check-pages: {'ok' if not bad else 'FAILED'} ({len(pages)} pages, {len(demos)} demos)")
    return not bad


def main():
    args = sys.argv[1:]
    subprocess.run([str(ROOT / "scripts" / "xetal.sh")], check=True, stdout=subprocess.DEVNULL)
    if "--check" in args:
        with tempfile.TemporaryDirectory() as t:
            build(Path(t) / "pages")
            sys.exit(0 if check(Path(t) / "pages") else 1)
    out = Path(args[args.index("--out") + 1]) if "--out" in args else ROOT / "pages"
    build(out)
    ok = check(out)
    if ok and "--no-web" not in args:
        subprocess.run([str(ROOT / "scripts" / "web-build.sh"), str(out / "play")], check=True)
    print(f"pages: built {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
