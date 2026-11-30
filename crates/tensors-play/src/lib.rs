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
    search.trim_start_matches('?').split('&').any(|p| p == "run" || p.starts_with("run="))
}
