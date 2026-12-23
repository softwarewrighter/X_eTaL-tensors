//! Reads a program through X_eTaL's own front end at the pinned commit,
//! as xetal-play's check does: macros expanded, libraries resolved, types
//! checked, giving Core with each node's span. In it, finds every call of
//! an export of this repository's tensor libraries, whatever form the
//! call takes: monadic or dyadic, in a train, a function passed as a
//! value (quoted for an operator) or bound to a name and called through it, specialized to axes, with a tuple operand; in the program and
//! in the libraries it uses. Nothing is run.

use std::collections::HashMap;

mod diagnose;
mod inspect;
mod known;

pub use diagnose::Finding;
pub use inspect::{Held, Row, Source, inspect, shown_rows};
pub use known::{Binding, Known, Refused};

use xetal_base::NodeId;
use xetal_core::{Expr, Item, Kind, Param};
use xetal_macro::StoreLibraries;
use xetal_program::{Loaded, in_program, load_with, name_for};


/// A program read: its Core with the libraries it uses, each node's type,
/// and the tensor libraries' exports in it.
pub struct Read {
    pub loaded: Loaded,
    /// Each node's type, as `xetal type` shows it (`Num a => a`).
    pub types: HashMap<NodeId, String>,
}

/// An export of one of this repository's libraries, as defined in the
/// program read.
#[derive(Debug, Clone)]
pub struct Export<'p> {
    /// `Contract`, and `m_atmul`.
    pub library: String,
    pub name: &'p str,
    /// Its name in the Core, as calls of it name it.
    pub full: &'p str,
    /// Its parameters as written, left to right.
    pub params: Vec<&'p str>,
    /// The body that runs when it has all its operands.
    pub body: &'p Expr,
}

/// How a call is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// `f x`.
    Monadic,
    /// `x f y`.
    Dyadic,
    /// Applied to fewer operands than it takes. X_eTaL's syntax does not
    /// write one (a dyadic function given one operand is an error), but
    /// the Core can hold it.
    Partial,
    /// Not applied: quoted and passed on (`'f r_/ x`), or bound to a name.
    Value,
}

/// Where something is written: the file (0 is the program), its name,
/// line and column from 1, and the byte offset there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct At {
    pub file: usize,
    pub name: String,
    pub line: usize,
    pub col: usize,
    pub offset: usize,
    /// Written by a macro: the place is the macro call's.
    pub expanded: bool,
}

/// A call of an export.
#[derive(Debug, Clone)]
pub struct Call<'p> {
    pub library: String,
    pub export: String,
    pub form: Form,
    /// The operands given, left to right: those a name was bound with
    /// first (`through`), then the call's own.
    pub operands: Vec<&'p Expr>,
    /// How many operands the export takes.
    pub arity: usize,
    /// The name the export was called through, when it was bound to one.
    pub through: Option<String>,
    /// The axes it was specialized to (`ct:m_atmul_1`).
    pub axes: Option<Vec<u8>>,
    /// The whole call, and where its function is written.
    pub expr: &'p Expr,
    pub at: At,
}

/// Read `src` as tensors-play's check does (the libraries embedded): the
/// error, as X_eTaL gives it, when it does not load or type-check.
pub fn read(src: &str) -> Result<Read, String> {
    read_as(name_for(src), src)
}

/// [`read`], the program's file named `name` in what is reported.
pub fn read_as(name: &str, src: &str) -> Result<Read, String> {
    let work = || {
        tensors_play::install();
        let loaded = load_with(name, src, &StoreLibraries).map_err(|d| d.to_string())?;
        // Checked on a copy: elaboration adds what the program's text
        // does not have (a generic function's dictionary operands).
        let mut checked = loaded.program.clone();
        xetal_types::check_program(&mut checked).map_err(|d| in_program(&loaded.sources, d).to_string())?;
        let types = xetal_types::node_types(&loaded.program).map_err(|d| in_program(&loaded.sources, d).to_string())?;
        Ok(Read { loaded, types })
    };
    deep(work).unwrap_or_else(|| Err("the type checker failed".to_string()))
}

/// `work` on a stack as deep as X_eTaL's runner gives (a thread of its
/// own); in the browser, which has no threads, on the page's own, as the
/// site runs every program. None when it panics.
pub(crate) fn deep<T: Send>(work: impl FnOnce() -> T + Send) -> Option<T> {
    #[cfg(target_arch = "wasm32")]
    {
        Some(work())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        /// The evaluator's stack, as X_eTaL's own runner sets it: type checking
        /// a program and its libraries recurses as deep.
        const STACK: usize = 256 << 20;
        std::thread::scope(|scope| {
            let worker = std::thread::Builder::new().stack_size(STACK).spawn_scoped(scope, work);
            worker.ok().and_then(|w| w.join().ok())
        })
    }
}

/// The site's Check: X_eTaL's check (each top-level item's type, or the
/// first error), and when the program checks, the shape errors found
/// before the run in its place, each as X_eTaL prints an error.
pub fn check(src: &str) -> Vec<String> {
    let checked = tensors_play::check(src);
    if tensors_play::error_at(&checked).is_some() || checked.iter().any(|c| c.starts_with("error")) {
        return checked;
    }
    let Ok(read) = read(src) else { return checked };
    let found: Vec<String> = read.findings().iter().map(|f| read.shown(f)).collect();
    if found.is_empty() { checked } else { found }
}

/// What a notebook run of `src` binds at the top level, in order (as
/// xetal-play's `Run::bindings` reports it): each name and its shape
/// (none for a tuple or a function). A run that stops at an error
/// reports the statements before it.
pub fn ran(src: &str) -> Vec<(String, Option<Vec<usize>>)> {
    let work = || {
        tensors_play::install();
        let mut cell = |_: &str| {};
        let run = xetal_play::notebook_to(src, tensors_play::SEED, None, &mut cell, &mut std::io::sink());
        run.bindings.into_iter().map(|b| (b.name, b.shape)).collect()
    };
    deep(work).unwrap_or_default()
}

/// Every export of this repository's libraries defined in `loaded`.
pub fn exports(loaded: &Loaded) -> Vec<Export<'_>> {
    let mut out = Vec::new();
    for item in &loaded.program.items {
        let Item::Def { name, value } = item else { continue };
        let at = loaded.sources.locate(value.span.start);
        let file = at.file.rsplit('/').next().unwrap_or_default();
        let library = file.strip_suffix(".xtl").unwrap_or(file);
        let local = name.rsplit(':').next().unwrap_or(name);
        let exported = loaded.sources.written_text(at.index).contains(&format!("\nl:{local} :="));
        if !tensors_play::HERE.contains(&library) || !exported {
            continue;
        }
        let (mut params, mut body) = (Vec::new(), value);
        while let Kind::Lam { param: Param::Name(p), body: inner, .. } = &body.kind {
            params.push(p.as_str());
            body = inner;
        }
        if !params.is_empty() {
            out.push(Export { library: library.to_string(), name: local, full: name, params, body });
        }
    }
    out
}

/// A name bound to an export with some of its operands (or none).
#[derive(Clone)]
struct Bound<'p> {
    export: usize,
    given: Vec<&'p Expr>,
    axes: Option<Vec<u8>>,
}

/// What the walk knows: the exports by name, the top-level functions
/// bound to one, and the local names in scope (`None` for any other value).
struct Walk<'p, 'r> {
    read: &'r Read,
    exports: &'r [Export<'p>],
    by_name: HashMap<&'p str, usize>,
    defs: HashMap<&'p str, Bound<'p>>,
    scope: Vec<(&'p str, Option<Bound<'p>>)>,
    out: Vec<Call<'p>>,
}

impl Read {
    /// Every call of an export, in the program and its libraries, in the
    /// order of the Core (the libraries first, then the program).
    pub fn calls(&self) -> Vec<Call<'_>> {
        let exports = exports(&self.loaded);
        let by_name = exports.iter().enumerate().map(|(i, e)| (e.full, i)).collect();
        let mut walk = Walk { read: self, exports: &exports, by_name, defs: HashMap::new(), scope: Vec::new(), out: Vec::new() };
        // Definitions are late-bound: one bound to an export is known
        // before any item is walked (a chain of them in turn).
        for _ in 0..4 {
            for item in &self.loaded.program.items {
                if let Item::Def { name, value } = item
                    && let Some(b) = walk.bound(value)
                {
                    walk.defs.insert(name, b);
                }
            }
        }
        for item in &self.loaded.program.items {
            match item {
                Item::Def { value, .. } => walk.expr(value),
                Item::Let { name, value, .. } => {
                    walk.expr(value);
                    let b = walk.bound(value);
                    walk.scope.push((name, b));
                }
                Item::Set { name, value } => {
                    walk.expr(value);
                    walk.scope.push((name, None));
                }
                Item::Eval(value) => walk.expr(value),
            }
        }
        walk.out
    }

    /// Where combined offset `at` was written.
    pub fn at(&self, offset: usize) -> At {
        let s = &self.loaded.sources;
        let l = s.locate(offset);
        // In a macro's expansion, or placed at the macro call it came from.
        let expanded = s.in_expansion(offset).is_some() || s.site(l.index, l.offset).is_some();
        At { file: l.index, name: l.file.to_string(), line: l.line, col: l.col, offset: l.offset, expanded }
    }

    /// `e` as written, when it is written in one file and no macro made it.
    pub fn written(&self, e: &Expr) -> &str {
        let s = &self.loaded.sources;
        let (from, to) = (s.locate(e.span.start), s.locate(e.span.end.max(e.span.start + 1) - 1));
        let text = s.written_text(from.index);
        match from.index == to.index && s.in_expansion(e.span.start).is_none() {
            true => text.get(from.offset..to.to).unwrap_or_default(),
            false => "",
        }
    }

    /// `e`'s type, as inference gives it.
    pub fn type_of(&self, e: &Expr) -> Option<String> {
        self.types.get(&e.id).cloned()
    }
}

/// The function an application applies and its operands, left to right.
pub(crate) fn spine(e: &Expr) -> (&Expr, Vec<&Expr>) {
    match &e.kind {
        Kind::App(f, x) => {
            let (head, mut args) = spine(f);
            args.push(x);
            (head, args)
        }
        Kind::App2 { f, left, right } => {
            let (head, mut args) = spine(f);
            args.extend([&**left, &**right]);
            (head, args)
        }
        _ => (e, Vec::new()),
    }
}

impl<'p> Walk<'p, '_> {
    /// The export `head` names, with what it was bound with, and the
    /// name it was called through.
    fn head(&self, head: &'p Expr) -> Option<(Bound<'p>, Option<String>)> {
        match &head.kind {
            Kind::Global(name) => match self.by_name.get(name.as_str()) {
                Some(&export) => Some((Bound { export, given: Vec::new(), axes: None }, None)),
                None => self.defs.get(name.as_str()).map(|b| (b.clone(), Some(self.read.written(head).to_string()))),
            },
            Kind::Var(name) => {
                let found = self.scope.iter().rev().find(|(n, _)| n == name)?;
                found.1.clone().map(|b| (b, Some(name.clone())))
            }
            Kind::Axes { axes, f, .. } => {
                let (mut b, through) = self.head(f)?;
                b.axes = Some(axes.clone());
                Some((b, through))
            }
            _ => None,
        }
    }

    /// What `value` binds a name to, when it is an export not given all
    /// its operands.
    fn bound(&self, value: &'p Expr) -> Option<Bound<'p>> {
        let (head, args) = spine(value);
        let (mut b, _) = self.head(head)?;
        b.given.extend(args);
        (b.given.len() < self.exports[b.export].params.len()).then_some(b)
    }

    fn record(&mut self, e: &'p Expr, head: &'p Expr, b: Bound<'p>, through: Option<String>, applied: bool) {
        let export = &self.exports[b.export];
        let arity = export.params.len();
        let form = match (b.given.len(), &e.kind) {
            (n, _) if !applied && n == 0 => Form::Value,
            (n, _) if n < arity => Form::Partial,
            (_, Kind::App2 { .. }) => Form::Dyadic,
            _ => Form::Monadic,
        };
        let form = if applied || through.is_none() { form } else { Form::Value };
        self.out.push(Call {
            library: export.library.clone(),
            export: export.name.to_string(),
            form,
            operands: b.given,
            arity,
            through,
            axes: b.axes,
            expr: e,
            at: self.read.at(head.span.start),
        });
    }

    fn expr(&mut self, e: &'p Expr) {
        match &e.kind {
            Kind::App(..) | Kind::App2 { .. } => {
                let (head, args) = spine(e);
                if let Some((mut b, through)) = self.head(head) {
                    b.given.extend(args.iter().copied());
                    self.record(e, head, b, through, true);
                } else {
                    self.expr(head);
                }
                args.into_iter().for_each(|a| self.expr(a));
            }
            Kind::Global(_) | Kind::Var(_) | Kind::Axes { .. } => {
                if let Some((b, through)) = self.head(e) {
                    self.record(e, e, b, through, false);
                }
            }
            Kind::Array(items) | Kind::Tuple(items) => items.iter().for_each(|i| self.expr(i)),
            Kind::Proj { tuple, .. } => self.expr(tuple),
            Kind::Lam { param, body, .. } => {
                let name = match param {
                    Param::Name(n) => n.as_str(),
                    Param::Unit => "",
                };
                self.scope.push((name, None));
                self.expr(body);
                self.scope.pop();
            }
            Kind::Let { name, value, body, .. } => {
                self.expr(value);
                let b = self.bound(value);
                self.scope.push((name, b));
                self.expr(body);
                self.scope.pop();
            }
            Kind::Set { name, value, body } => {
                self.expr(value);
                self.scope.push((name, None));
                self.expr(body);
                self.scope.pop();
            }
            Kind::If { cond, then, other } => [cond, then, other].into_iter().for_each(|x| self.expr(x)),
            Kind::Lit(_) | Kind::Str(_) | Kind::Unit | Kind::Prim(_) | Kind::NoMatch => {}
        }
    }
}
