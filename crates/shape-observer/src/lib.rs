//! Runs a program on X_eTaL's steppable machine, at the pinned commit,
//! and reports every call of a tensor library's export: its operands'
//! shapes (and the items of numbers and short vectors), and its result's,
//! or that it failed. The libraries run as they are: a call is seen when
//! the machine begins an export's body and when that body's value comes
//! back. It is how the shape rules (shape-rules) are checked.

use std::collections::HashMap;

use shape_rules::{Ext, Fact};
use xetal_arith::Rng;
use xetal_core::{Expr, Item, Kind, Param};
use xetal_frame::{Control, Kont, View};
use xetal_macro::StoreLibraries;
use xetal_program::{Loaded, in_program, load_with, name_for};
use xetal_step::{Machine, Status};
use xetal_value::{Slot, Value, lookup};

/// The most items of a vector that are reported.
const ITEMS: usize = 64;

/// The evaluator's stack, as X_eTaL's own runner sets it.
const STACK: usize = 256 << 20;

/// A call of a library's export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Call {
    /// `Contract` and `m_atmul`.
    pub library: String,
    pub export: String,
    /// The operands, left to right.
    pub operands: Vec<Fact>,
    /// What it gave; `None` when an error ended it.
    pub result: Option<Fact>,
    /// How many library calls it was made inside of: 0 for the program's own.
    pub inside: usize,
}

/// What a run did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Observed {
    /// The calls, in the order they began.
    pub calls: Vec<Call>,
    pub out: String,
    /// The error that ended the run; empty when it ran to the end.
    pub err: String,
}

/// Run `src` as tensors-play does (seed 1, the libraries embedded),
/// watching the calls of the libraries in `libs/`.
pub fn observe(src: &str) -> Observed {
    let failed = |d: &dyn std::fmt::Display| Observed { err: d.to_string(), ..Observed::default() };
    let work = || {
        tensors_play::install();
        let mut loaded = match load_with(name_for(src), src, &StoreLibraries) {
            Ok(l) => l,
            Err(d) => return failed(&d),
        };
        // The operands as written: the type checker puts a generic
        // function's zero before them.
        let written: HashMap<String, usize> =
            exports(&loaded).into_values().map(|e| (e.full.to_string(), e.params.len())).collect();
        if let Err(d) = xetal_types::check_program(&mut loaded.program) {
            return failed(&in_program(&loaded.sources, d));
        }
        run(&loaded, &written)
    };
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new().stack_size(STACK).spawn_scoped(scope, work);
        worker.map(|w| w.join()).map_or_else(|e| failed(&e), |r| r.unwrap_or_else(|_| failed(&"the evaluator failed")))
    })
}

/// An export's definition: its library, its name and its parameters.
struct Export<'a> {
    library: String,
    name: &'a str,
    /// Its name in the program, under its library's alias.
    full: &'a str,
    params: Vec<&'a str>,
}

/// A call whose body is running: its place in the report, and how many
/// frames were pending when it began.
struct Pending {
    call: usize,
    depth: usize,
}

fn run(loaded: &Loaded, written: &HashMap<String, usize>) -> Observed {
    let mut exports = exports(loaded);
    for e in exports.values_mut() {
        let added = e.params.len() - written.get(e.full).copied().unwrap_or(e.params.len());
        e.params.drain(..added);
    }
    let mut seen = Observed::default();
    let mut out = Vec::new();
    let mut machine = Machine::new(&loaded.program, &mut out, Rng::seeded(tensors_play::SEED));
    let (mut pending, mut handling): (Vec<Pending>, usize) = (Vec::new(), 0);
    loop {
        match machine.run(1) {
            Ok(Status::Running) => {}
            Ok(_) => break,
            Err(d) => {
                seen.err = in_program(&loaded.sources, d).to_string();
                break;
            }
        }
        let view = machine.view();
        // A trap that has caught an error: the calls above it have failed.
        let handlers = |k: &&Kont<'_>| matches!(k, Kont::Handling { .. });
        let now = view.stack.iter().filter(handlers).count();
        if now > handling {
            let at = view.stack.iter().rposition(|k| handlers(&k)).unwrap_or(0);
            pending.retain(|p| p.depth <= at);
        }
        handling = now;
        pending.retain(|p| p.depth <= view.stack.len());
        step(&view, &exports, &mut pending, &mut seen.calls);
    }
    drop(machine);
    seen.out = String::from_utf8_lossy(&out).into_owned();
    seen
}

fn step(view: &View<'_, '_>, exports: &HashMap<*const Expr, Export<'_>>, pending: &mut Vec<Pending>, calls: &mut Vec<Call>) {
    match view.control {
        Some(Control::Return(v)) => {
            // Several at once: an export whose body ends in a call of another.
            while let Some(p) = pending.pop_if(|p| p.depth == view.stack.len()) {
                calls[p.call].result = Some(fact(v));
            }
        }
        Some(Control::Eval(e, env)) => {
            let Some(export) = exports.get(&std::ptr::from_ref::<Expr>(e)) else { return };
            let operand = |name: &&str| match lookup(env, name).map(|s| s.borrow().clone()) {
                Some(Slot::Value(v)) => fact(&v),
                _ => Fact::Unknown,
            };
            pending.push(Pending { call: calls.len(), depth: view.stack.len() });
            calls.push(Call {
                library: export.library.clone(),
                export: export.name.to_string(),
                operands: export.params.iter().map(operand).collect(),
                result: None,
                inside: pending.len() - 1,
            });
        }
        None => {}
    }
}

/// Every export of this repository's libraries in the program, by the
/// body that runs when it has all its operands.
fn exports(loaded: &Loaded) -> HashMap<*const Expr, Export<'_>> {
    let mut out = HashMap::new();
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
            out.insert(std::ptr::from_ref(body), Export { library: library.to_string(), name: local, full: name, params });
        }
    }
    out
}

/// What a value is, as a rule speaks of it.
fn fact(v: &Value<'_>) -> Fact {
    let int = |v: &Value<'_>| match v {
        Value::Int(n) => Some(*n),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Char(c) => Some(i64::from(u32::from(*c))),
        _ => None,
    };
    match v {
        Value::Tuple(parts) => Fact::Tuple(parts.iter().map(fact).collect()),
        Value::Array(a) => {
            let shape: Vec<i64> = a.shape().iter().map(|&n| n as i64).collect();
            let short = a.rank() == 1 && a.data().len() <= ITEMS;
            let items = short.then(|| a.data().iter().map(int).collect::<Option<Vec<i64>>>()).flatten();
            items.map_or_else(|| Fact::shaped(&shape), |i| Fact::vector(&i))
        }
        Value::Range(p) => match p.items() {
            Ok(items) if items.len() <= ITEMS => Fact::vector(&items),
            _ => Fact::shaped(&[p.count() as i64]),
        },
        Value::View(_) => fact(&xetal_value::settled(v)),
        Value::Closure(_) | Value::Prim(_) | Value::Unit | Value::Error(_) | Value::Outcome(_) | Value::Event(_) => Fact::Unknown,
        scalar => match int(scalar) {
            Some(n) => Fact::number(n),
            None => Fact::Array { shape: Some(Vec::new()), value: None },
        },
    }
}

/// How an observed call reads: `[2, 3] Contract:m_atmul [3, 4] -> [2, 4]`.
impl std::fmt::Display for Call {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = format!("{}:{}", self.library, self.export);
        match &self.operands[..] {
            [l, r] => write!(f, "{l} {name} {r} -> ")?,
            rest => write!(f, "{name} {} -> ", rest.iter().map(Fact::to_string).collect::<Vec<_>>().join(" "))?,
        }
        match &self.result {
            Some(r) => write!(f, "{r}"),
            None => write!(f, "error"),
        }
    }
}

/// Forget the items and lengths of `fact` one at a time: every fact that
/// says one thing less. A rule must not refuse, nor say otherwise, for
/// knowing less.
pub fn weaker(fact: &Fact) -> Vec<Fact> {
    let mut out = Vec::new();
    match fact {
        Fact::Unknown => {}
        Fact::Array { shape, value } => {
            out.push(Fact::Unknown);
            if value.is_some() {
                out.push(Fact::Array { shape: shape.clone(), value: None });
            }
            for i in 0..shape.as_ref().map_or(0, Vec::len) {
                let mut s = shape.clone().unwrap_or_default();
                s[i] = Ext::Unknown;
                out.push(Fact::Array { shape: Some(s), value: value.clone() });
            }
            for i in 0..value.as_ref().map_or(0, Vec::len) {
                let mut v = value.clone().unwrap_or_default();
                v[i] = Ext::Unknown;
                out.push(Fact::Array { shape: shape.clone(), value: Some(v) });
            }
        }
        Fact::Tuple(parts) => {
            out.push(Fact::Unknown);
            for (i, part) in parts.iter().enumerate() {
                for less in weaker(part) {
                    let mut parts = parts.clone();
                    parts[i] = less;
                    out.push(Fact::Tuple(parts));
                }
            }
        }
    }
    out
}
