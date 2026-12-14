//! The engine of X_eTaL-tensors' live site (docs/plan.md T15): X_eTaL's
//! own live-demo engine (`xetal-play`, at the pinned commit), with this
//! repository's tensor libraries and the X_eTaL-libraries libraries it
//! uses embedded, so `"tn:" u_se< "Tensor"` works in the browser as at a
//! terminal with `just path` on XETAL_PATH. Programs run as the tests run
//! them: seed 1, nested arrays drawn in ASCII. Everything here also runs
//! natively, so it is tested without a browser.

pub mod attention;
pub mod conv;
pub mod lora;
pub mod memory;
pub mod network;
pub mod ops;
pub mod playground;
pub mod rgb;

use std::sync::{Arc, OnceLock};

include!(concat!(env!("OUT_DIR"), "/collection.rs"));

/// The seed every run rolls from, as the tests' `xt run --seed 1`.
pub const SEED: u64 = 1;

/// What a run printed, and its error (empty when it ran to the end).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    pub out: String,
    pub err: String,
}

/// The library file `file` (`Tensor.xtl`, `Contract.xtlm`), if embedded.
pub fn library(file: &str) -> Option<&'static str> {
    LIBRARIES.iter().find(|(n, _)| *n == file).map(|(_, t)| *t)
}

/// A demo by name (`07-tensor-contraction`, `Conv/edge-detect`): its
/// program and the output its test recorded.
pub fn demo(name: &str) -> Option<(&'static str, &'static str)> {
    DEMOS.iter().find(|(n, _, _)| *n == name).map(|(_, s, o)| (*s, *o))
}

/// The demos' names, numbered first, then each library's.
pub fn demos() -> Vec<&'static str> {
    DEMOS.iter().map(|(n, _, _)| *n).collect()
}

/// Make the engine ready in this thread's program: an empty store for
/// files, the embedded libraries found after it and the standard ones,
/// and ASCII pictures. Safe to call again.
pub fn install() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        xetal_store::install(Arc::new(xetal_store::Memory::default()));
        xetal_macro::add_collection(library);
    });
    xetal_grid::set_ascii(true);
}

/// Whether a hash names the page at `route` (`#route`, or `#route&...`).
pub(crate) fn names(hash: &str, route: &str) -> bool {
    let h = hash.trim_start_matches('#');
    h == route || h.strip_prefix(route).is_some_and(|r| r.starts_with('&'))
}

/// A page's hash `#route&key=1.2.3&...` as (key, its numbers) pairs:
/// none for a bare `#route` or another page's hash. A number that does
/// not read leaves its key out.
pub(crate) fn fields(hash: &str, route: &str) -> Vec<(String, Vec<u64>)> {
    let h = hash.trim_start_matches('#');
    let Some(rest) = h.strip_prefix(route).and_then(|r| r.strip_prefix('&')) else { return Vec::new() };
    rest.split('&')
        .filter_map(|part| {
            let (k, v) = part.split_once('=').unwrap_or((part, ""));
            let n: Option<Vec<u64>> = v.split('.').filter(|x| !x.is_empty()).map(|x| x.parse().ok()).collect();
            Some((k.to_string(), n?))
        })
        .collect()
}

/// The numbers in a probe's text, in order (a word that is not one is
/// skipped).
pub(crate) fn numbers<T: std::str::FromStr>(text: &str) -> Vec<T> {
    text.split_whitespace().filter_map(|x| x.parse().ok()).collect()
}

/// A probe's value by its name, or "".
pub(crate) fn found<'a>(probes: &'a [(String, String)], name: &str) -> &'a str {
    probes.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str()).unwrap_or_default()
}

/// The text of a shape for a program's comments: `[2,3]`, `[]` for a scalar.
pub fn bracketed(z: &[u64]) -> String {
    format!("[{}]", z.iter().map(u64::to_string).collect::<Vec<_>>().join(","))
}

/// Random Floats of that shape, from -scale to scale (in thousandths), as
/// a program writes them: `SHAPE r_eshape SCALE * ((f_loat r_oll! N r_eshape 2001) - 1001.0) / 1000.0`
/// (the scale left out when it is 1).
pub(crate) fn uniform(shape: &[u64], scale: &str) -> String {
    let n: u64 = shape.iter().product();
    let z = shape.iter().map(u64::to_string).collect::<Vec<_>>().join(" ");
    let k = if scale.is_empty() { String::new() } else { format!("{scale} * ") };
    format!("{z} r_eshape {k}((f_loat r_oll! {n} r_eshape 2001) - 1001.0) / 1000.0")
}

/// A count with its thousands marked: 16,777,216.
pub fn grouped(n: u64) -> String {
    let d = n.to_string();
    let mut out = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Bytes in the largest binary unit they reach, to 2 decimals: 512
/// bytes, 256.00 KiB, 64.00 MiB, 26.08 GiB, 2.00 TiB.
pub fn in_units(bytes: u64) -> String {
    let units = ["KiB", "MiB", "GiB", "TiB"];
    let (mut v, mut unit) = (bytes as f64, None);
    for u in units {
        if v < 1024.0 {
            break;
        }
        v /= 1024.0;
        unit = Some(u);
    }
    match unit {
        None => format!("{bytes} bytes"),
        Some(u) => format!("{v:.2} {u}"),
    }
}

/// A fraction as a percentage to 2 decimals: 0.78%; "under 0.01%" for a
/// small one that is not 0.
pub fn percent(f: f64) -> String {
    match f {
        f if f > 0.0 && f < 0.0001 => "under 0.01%".to_string(),
        f => format!("{:.2}%", f * 100.0),
    }
}

/// Check and run a program, as `xt run` does: its output and its error.
pub fn run(src: &str) -> Output {
    install();
    let r = xetal_play::run(src, SEED);
    Output { out: r.out, err: r.err }
}

/// A run's output split at its probes: the lines a page's program printed
/// itself, up to the first line beginning `mark`, and each probe line
/// after it as (name, the rest), from `MARK NAME REST` lines.
pub(crate) fn probed(out: &str, mark: &str) -> (String, Vec<(String, String)>) {
    let mut own = String::new();
    let mut found = Vec::new();
    for l in out.split_inclusive('\n') {
        match l.strip_prefix(mark) {
            Some(rest) => {
                let rest = rest.trim_end();
                let (name, v) = rest.split_once(' ').unwrap_or((rest, ""));
                found.push((name.to_string(), v.to_string()));
            }
            None if found.is_empty() => own.push_str(l),
            None => {}
        }
    }
    (own, found)
}

/// Each top-level item's type, or the first error (as `xetal type`).
pub fn check(src: &str) -> Vec<String> {
    install();
    xetal_play::check(src)
}

/// The program decorated as X_eTaL draws it, as HTML spans for inside a
/// `<pre>` (classes `c-builtin`, `c-number`, ..., as `xetal render
/// --html` and the static site name them); text is escaped.
pub fn decorated_html(src: &str) -> String {
    xetal_view::html(&xetal_view::view(src))
}

/// A demo's title and description, from its header comment (the lines
/// after `#!`, up to the first that is not a comment), without its run
/// line: `07. Contraction` and what it shows; as the static site.
pub fn header(src: &str) -> (String, String) {
    let words: Vec<&str> = src
        .lines()
        .skip(1)
        .take_while(|l| l.starts_with('#') && !l.starts_with("##"))
        .map(|l| l[1..].trim())
        .collect();
    let mut text = words.join(" ");
    if let Some(i) = text.find("Run with \"") {
        text.truncate(i);
    }
    let text = text.trim().to_string();
    let b = text.as_bytes();
    let numbered = b.len() > 4 && b[0].is_ascii_digit() && b[1].is_ascii_digit() && &text[2..4] == ". ";
    if let Some(i) = numbered.then(|| text[4..].find([':', '.']).map(|i| i + 4)).flatten() {
        let rest = text[i + 1..].trim();
        let mut c = rest.chars();
        let desc = c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default();
        return (text[..i].to_string(), desc);
    }
    (String::new(), text)
}

/// The route (the URL's `#...`, without the `#`) of a demo, as the static
/// site names its page: `demo-07-tensor-contraction`, `lib-Conv-edge-detect`.
pub fn route(name: &str) -> String {
    match name.split_once('/') {
        Some((lib, d)) => format!("lib-{lib}-{d}"),
        None => format!("demo-{name}"),
    }
}

/// The demo a route names, if any (the inverse of [`route`]).
pub fn from_route(route: &str) -> Option<&'static str> {
    let route = route.trim_start_matches('#');
    demos().into_iter().find(|n| self::route(n) == route)
}

/// A demo's title for a list: the numbered demos' own titles, a
/// library's demo as `Library: name`.
pub fn title(name: &str) -> String {
    match name.split_once('/') {
        Some((lib, d)) => format!("{lib}: {}", d.replace('-', " ")),
        None => demo(name).map(|(s, _)| header(s).0).unwrap_or_default(),
    }
}

/// Whether the page's query (`location.search`, `?run`) asks to run the
/// demo as soon as it opens, as the static pages' "Run it live" links do.
pub fn runs_on_open(search: &str) -> bool {
    asks(search, "run")
}

/// Whether the page's query (`?check`) asks to check the program as soon
/// as it opens: a link that shows an edited program's types or error.
pub fn checks_on_open(search: &str) -> bool {
    asks(search, "check")
}

/// Whether the page's query (`?notebook`) asks to open the program as a
/// notebook, every statement shown.
pub fn notebook_on_open(search: &str) -> bool {
    asks(search, "notebook")
}

fn asks(search: &str, word: &str) -> bool {
    search.trim_start_matches('?').split('&').any(|p| p == word || p.strip_prefix(word).is_some_and(|r| r.starts_with('=')))
}

// --- The editor: edits in the URL, where an error is, the program by line.

/// `text` for a URL: UTF-8 bytes percent-encoded, all but letters,
/// digits and `-_.~!*'()`, so a link shares an edited program.
pub fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~!*'()".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The text [`encode`] made, or None when it is not percent-encoded UTF-8.
pub fn decode(text: &str) -> Option<String> {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// The URL hash for a demo's route, with its edited text when edited:
/// `#ROUTE`, or `#ROUTE&src=ENCODED`.
pub fn hash(route: &str, edit: Option<&str>) -> String {
    match edit {
        Some(text) => format!("#{route}&src={}", encode(text)),
        None => format!("#{route}"),
    }
}

/// A hash's route and edited text ([`hash`] inverted); text that does not
/// decode is dropped, so the demo opens as written.
pub fn parse_hash(hash: &str) -> (String, Option<String>) {
    let hash = hash.trim_start_matches('#');
    match hash.split_once("&src=") {
        Some((route, text)) => (route.to_string(), decode(text)),
        None => (hash.to_string(), None),
    }
}

/// Where Check found an error: its line and column (from 1, as X_eTaL
/// reports them) and how many characters it marks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorAt {
    pub line: usize,
    pub column: usize,
    pub width: usize,
}

impl ErrorAt {
    /// The error's first line (`error[code]: message`).
    pub fn message(&self, checked: &[String]) -> String {
        checked.iter().flat_map(|c| c.lines()).find(|l| l.starts_with("error")).unwrap_or_default().to_string()
    }
}

/// The error in [`check`]'s answer, placed: the ` --> NAME:LINE:COLUMN`
/// line of its report, and the width of the `^` run under the source.
pub fn error_at(checked: &[String]) -> Option<ErrorAt> {
    let text = checked.join("\n");
    if !text.lines().any(|l| l.starts_with("error")) {
        return None;
    }
    let mut lines = text.lines().skip_while(|l| !l.trim_start().starts_with("--> "));
    let place = lines.next()?;
    let mut parts = place.rsplitn(3, ':');
    let column = parts.next()?.trim().parse().ok()?;
    let line = parts.next()?.trim().parse().ok()?;
    let width = lines
        .find_map(|l| {
            let (_, marks) = l.split_once('|')?;
            let w = marks.trim_start().chars().take_while(|c| *c == '^').count();
            (w > 0).then_some(w)
        })
        .unwrap_or(1);
    Some(ErrorAt { line, column, width })
}

/// The offset in UTF-16 units (a textarea's selection) of a line and
/// column (from 1, columns in characters) of `src`; past the end, the end.
pub fn offset(src: &str, line: usize, column: usize) -> usize {
    let mut units = 0;
    for (n, l) in src.split_inclusive('\n').enumerate() {
        if n + 1 == line {
            return units + l.chars().take(column.saturating_sub(1)).map(char::len_utf16).sum::<usize>();
        }
        units += l.encode_utf16().count();
    }
    units
}

/// The libraries of this repository a program imports: (alias, library),
/// from its `"tn:" u_se< "Tensor"` lines, in order.
pub fn uses(src: &str) -> Vec<(String, String)> {
    src.lines()
        .filter_map(|l| {
            let rest = l.trim_start().strip_prefix('"')?;
            let (alias, rest) = rest.split_once(":\"")?;
            let target = rest.trim_start().strip_prefix("u_se<")?.trim().strip_prefix('"')?;
            let target = target.split('"').next()?;
            let lib = target.strip_suffix(".xtl").unwrap_or(target);
            HERE.contains(&lib).then(|| (alias.to_string(), lib.to_string()))
        })
        .collect()
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Where a library name (as typed, `tn:d_escribe`) is defined on the
/// static site, from the site's live app (`play/`): `../lib-Tensor-source.html#d_escribe`
/// (a macro's anchor is NAME-macro), if its alias is a library here.
fn source_link(name: &str, uses: &[(String, String)]) -> Option<String> {
    let (alias, name) = name.split_once(':')?;
    let (_, lib) = uses.iter().find(|(a, _)| a == alias)?;
    let anchor = match name.strip_suffix('<') {
        Some(m) => format!("{m}-macro"),
        None => name.to_string(),
    };
    Some(format!("../lib-{lib}-source.html#{anchor}"))
}

/// The program drawn as X_eTaL draws it ([`decorated_html`]), one HTML
/// string per line of `src`, each library name of this repository a link
/// to its definition on the static site's source page.
pub fn decorated_lines(src: &str) -> Vec<String> {
    decorated_lines_with(src, &uses(src))
}

/// [`decorated_lines`] for part of a program (a notebook's cell), its
/// library names linked by the whole program's imports, `uses`.
pub fn decorated_lines_with(src: &str, uses: &[(String, String)]) -> Vec<String> {
    use xetal_view::Class;
    let mut lines = vec![String::new()];
    for s in xetal_view::view(src) {
        let class = match s.class {
            Class::Variable | Class::Punct | Class::Unit | Class::Space => None,
            c => Some(format!("c-{c:?}").to_lowercase()),
        };
        let typed = src.get(s.raw.start..s.raw.end).unwrap_or_default();
        let link = matches!(s.class, Class::LibFunc | Class::Macro).then(|| source_link(typed, uses)).flatten();
        for (i, piece) in s.text.split('\n').enumerate() {
            if i > 0 {
                lines.push(String::new());
            }
            if piece.is_empty() {
                continue;
            }
            let mut h = match &class {
                Some(c) => format!("<span class=\"{c}\">{}</span>", escape(piece)),
                None => escape(piece),
            };
            if let Some(href) = &link {
                h = format!("<a class=\"xref\" href=\"{}\" target=\"_blank\">{h}</a>", escape(href));
            }
            lines.last_mut().unwrap().push_str(&h);
        }
    }
    lines
}

// --- The notebook: statement by statement, each binding's shape and bytes.

/// A statement of a notebook (with the comments above it) and what it printed.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Cell {
    pub src: String,
    pub out: String,
}

/// A top-level binding: its name and type (as Check gives them), and for
/// an array its shape and the bytes its elements take at their type's
/// width (Layout's b_ytes: Int and Float 64 bits, Char 32); `cell` is the
/// statement that binds it, from 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binding {
    pub name: String,
    pub ty: String,
    pub shape: Option<Vec<u64>>,
    pub bytes: Option<u64>,
    pub cell: usize,
}

impl Binding {
    pub fn rank(&self) -> Option<usize> {
        self.shape.as_ref().map(Vec::len)
    }

    pub fn elements(&self) -> Option<u64> {
        self.shape.as_ref().map(|s| s.iter().product())
    }

    /// The shape as X_eTaL formats it, `(scalar)` for none.
    pub fn shown_shape(&self) -> Option<String> {
        self.shape.as_ref().map(|s| match s.is_empty() {
            true => "(scalar)".to_string(),
            false => s.iter().map(u64::to_string).collect::<Vec<_>>().join(" "),
        })
    }
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.name, self.ty)?;
        if let (Some(s), Some(r), Some(n)) = (self.shown_shape(), self.rank(), self.elements()) {
            write!(f, " shape {s}, rank {r}, {n} element{}", if n == 1 { "" } else { "s" })?;
            if let Some(b) = self.bytes {
                write!(f, ", {b} bytes")?;
            }
        }
        write!(f, " (cell {})", self.cell)
    }
}

/// A program run as a notebook: its cells, its bindings, and its error
/// (Check's report when it does not check; the run's error otherwise).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Notebook {
    pub cells: Vec<Cell>,
    pub bindings: Vec<Binding>,
    pub err: String,
}

/// The top-level bindings Check names (`x : Int`), in order: (name, type).
pub fn bindings_of(checked: &[String]) -> Vec<(String, String)> {
    checked
        .iter()
        .flat_map(|c| c.lines())
        .filter_map(|l| {
            let (name, ty) = l.split_once(" : ")?;
            let plain = name.chars().next().is_some_and(|c| c.is_ascii_lowercase())
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            plain.then(|| (name.to_string(), ty.to_string()))
        })
        .collect()
}

/// The bits an element of this type takes, for an array type.
fn bits(ty: &str) -> Option<u32> {
    match ty {
        "Int" | "Float" => Some(64),
        "Char" => Some(32),
        "Bool" => Some(8),
        _ => None,
    }
}

const MARK: &str = "@@nb ";

/// Lines that print, for each array binding, `@@nb NAME SHAPE|BYTES`
/// (a box's shape, without bytes), importing Layout unless the program
/// already has (under its alias).
fn inspection(src: &str, names: &[(String, String)]) -> String {
    let alias = uses(src).into_iter().find(|(_, l)| l == "Layout").map(|(a, _)| a);
    let mut out = String::new();
    let ly = match alias {
        Some(a) => a,
        None => {
            out.push_str("\"nbly:\" u_se< \"Layout\"\n");
            "nbly".to_string()
        }
    };
    for (name, ty) in names {
        let shape = format!("\"{MARK}{name} \" c_at (f_ormat s_hape {name}) c_at \"|\"");
        match (bits(ty), ty.starts_with("Box ")) {
            (Some(b), _) => out.push_str(&format!("{shape} c_at f_ormat {b} {ly}:b_ytes s_hape {name}\n")),
            (None, true) => out.push_str(&format!("{shape}\n")),
            _ => {}
        }
    }
    out
}

/// Whether a cell's text binds `name` at the top level (`name :=`, or a
/// tuple `(a, name) :=`).
fn binds(cell: &str, name: &str) -> bool {
    cell.lines().any(|l| {
        let l = l.trim_start();
        let Some((lhs, _)) = l.split_once(":=") else { return false };
        let lhs = lhs.trim();
        lhs == name || (lhs.starts_with('(') && lhs.trim_matches(['(', ')']).split(',').any(|p| p.trim() == name))
    })
}

/// Run `src` (with `extra` appended) as a notebook: the cells, split at
/// the end of `src` (cells past it are `extra`'s), and the run's error.
fn run_cells(src: &str, extra: &str) -> (Vec<Cell>, Vec<Cell>, String) {
    use std::sync::{Arc, Mutex};
    struct Out(Arc<Mutex<Vec<Cell>>>);
    impl std::io::Write for Out {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            let mut cells = self.0.lock().unwrap();
            if cells.is_empty() {
                cells.push(Cell::default());
            }
            cells.last_mut().unwrap().out.push_str(&String::from_utf8_lossy(b));
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    install();
    let text = format!("{}\n{extra}", src.trim_end_matches('\n'));
    let cells = Arc::new(Mutex::new(Vec::new()));
    let shown = cells.clone();
    let mut cell = move |s: &str| shown.lock().unwrap().push(Cell { src: s.to_string(), out: String::new() });
    let mut out = Out(cells.clone());
    let r = xetal_play::notebook_to(&text, SEED, None, &mut cell, &mut out);
    let all = std::mem::take(&mut *cells.lock().unwrap());
    // Split at the line where `extra` begins.
    let end = src.trim_end_matches('\n').lines().count();
    let (mut mine, mut theirs, mut line) = (Vec::new(), Vec::new(), 0);
    for c in all {
        let n = c.src.lines().count().max(1);
        if line >= end {
            theirs.push(c);
        } else if line + n <= end {
            mine.push(c);
        } else {
            let lines: Vec<&str> = c.src.lines().collect();
            mine.push(Cell { src: lines[..end - line].join("\n"), out: String::new() });
            theirs.push(Cell { src: lines[end - line..].join("\n"), out: c.out });
        }
        line += n;
    }
    (mine, theirs, r.err)
}

/// The shapes and bytes `inspection`'s lines printed: NAME -> (shape, bytes).
fn inspected(cells: &[Cell]) -> std::collections::HashMap<String, (Vec<u64>, Option<u64>)> {
    cells
        .iter()
        .flat_map(|c| c.out.lines())
        .filter_map(|l| {
            let rest = l.strip_prefix(MARK)?;
            let (name, rest) = rest.split_once(' ')?;
            let (shape, bytes) = rest.split_once('|')?;
            let shape = shape.split_whitespace().map(|n| n.parse().ok()).collect::<Option<Vec<u64>>>()?;
            Some((name.to_string(), (shape, bytes.trim().parse().ok())))
        })
        .collect()
}

/// `src` as a notebook: each statement and its output, and each
/// top-level binding's type (Check), shape, rank, elements and bytes. The
/// shapes come from lines appended to the program, which print them
/// with Layout's b_ytes after it runs; when the run stops at an error,
/// the program up to the failing statement is inspected instead.
pub fn notebook(src: &str) -> Notebook {
    let checked = check(src);
    if error_at(&checked).is_some() || checked.iter().any(|c| c.starts_with("error")) {
        return Notebook { err: checked.join("\n"), ..Notebook::default() };
    }
    let names = bindings_of(&checked);
    let (cells, extra, err) = run_cells(src, &inspection(src, &names));
    let shapes = match err.is_empty() || cells.len() < 2 {
        true => inspected(&extra),
        false => {
            // Inspect what ran before the failure: the cells before the
            // last, or (as a binding's error can show only where it is
            // used) fewer, until they run cleanly; at most four tries.
            let mut found = Default::default();
            for k in (cells.len().saturating_sub(4)..cells.len()).rev() {
                let before: Vec<&str> = cells[..k].iter().map(|c| c.src.as_str()).collect();
                let before = before.join("\n");
                let bound: Vec<(String, String)> = names.iter().filter(|(n, _)| binds(&before, n)).cloned().collect();
                let (_, extra, e) = run_cells(&before, &inspection(&before, &bound));
                if e.is_empty() {
                    found = inspected(&extra);
                    break;
                }
            }
            found
        }
    };
    let bindings = names
        .into_iter()
        .map(|(name, ty)| {
            let cell = cells.iter().position(|c| binds(&c.src, &name)).map_or(0, |i| i + 1);
            let (shape, bytes) = match shapes.get(&name) {
                Some((s, b)) => (Some(s.clone()), *b),
                None => (None, None),
            };
            Binding { name, ty, shape, bytes, cell }
        })
        .collect();
    Notebook { cells, bindings, err }
}
