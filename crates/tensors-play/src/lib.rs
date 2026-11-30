//! The engine of X_eTaL-tensors' live site (docs/plan.md T15): X_eTaL's
//! own live-demo engine (`xetal-play`, at the pinned commit), with this
//! repository's tensor libraries and the X_eTaL-libraries libraries it
//! uses embedded, so `"tn:" u_se< "Tensor"` works in the browser as at a
//! terminal with `just path` on XETAL_PATH. Programs run as the tests run
//! them: seed 1, nested arrays drawn in ASCII. Everything here also runs
//! natively, so it is tested without a browser.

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

/// Check and run a program, as `xt run` does: its output and its error.
pub fn run(src: &str) -> Output {
    install();
    let r = xetal_play::run(src, SEED);
    Output { out: r.out, err: r.err }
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
    use xetal_view::Class;
    let uses = uses(src);
    let mut lines = vec![String::new()];
    for s in xetal_view::view(src) {
        let class = match s.class {
            Class::Variable | Class::Punct | Class::Unit | Class::Space => None,
            c => Some(format!("c-{c:?}").to_lowercase()),
        };
        let typed = src.get(s.raw.start..s.raw.end).unwrap_or_default();
        let link = matches!(s.class, Class::LibFunc | Class::Macro).then(|| source_link(typed, &uses)).flatten();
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
