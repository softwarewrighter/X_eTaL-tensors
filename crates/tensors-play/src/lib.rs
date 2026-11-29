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
