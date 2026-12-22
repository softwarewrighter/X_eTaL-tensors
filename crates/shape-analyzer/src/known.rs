//! Shapes known before the run: what each expression of a program is
//! known to be, bottom up, from literals, the built-ins' shape rules in
//! X_eTaL's catalog (`shape` beside each built-in's type in
//! builtins.toml, read through `xetal_catalog::find`, not copied) and
//! the calls of the tensor libraries' exports by their rules
//! (libs/<Name>/shapes.txt, crates/shape-rules), each call as the front
//! end finds it (through a name bound to an export too); carried through
//! top-level bindings, blocks, lambdas applied at once and tuple
//! bindings, so a call's result flows on to the calls after it. What is not known stays unknown: a fact here never says
//! more than the run shows.

use std::collections::HashMap;

use shape_rules::{Ext, Fact, List, Rule};
use xetal_base::{NodeId, Span};
use xetal_core::{Expr, Item, Kind, Param};
use xetal_lex::Number;

use crate::{At, Call, Form, Read};

/// A top-level binding of the program's own file, and what is known of it.
#[derive(Debug, Clone)]
pub struct Binding {
    pub name: String,
    pub fact: Fact,
}

/// What is known of a program.
#[derive(Debug, Default)]
pub struct Known {
    /// Each expression known to be more than `Fact::Unknown`.
    pub facts: HashMap<NodeId, Fact>,
    /// The program's top-level bindings, in order (a tuple binding's
    /// temporary left out).
    pub bindings: Vec<Binding>,
    /// The calls their rule refuses: each surely fails when it runs.
    pub refused: Vec<Refused>,
}

/// A call its export's rule refuses.
#[derive(Debug, Clone)]
pub struct Refused {
    /// The whole call.
    pub call: NodeId,
    pub span: Span,
    pub library: String,
    pub export: String,
    /// Each operand, left to right, and what is known of it.
    pub operands: Vec<(NodeId, Fact)>,
    /// Why, as the rule says.
    pub reason: String,
    /// Where the call's function is written.
    pub at: At,
}

impl Known {
    /// What is known of `e`.
    pub fn of(&self, e: &Expr) -> Fact {
        self.facts.get(&e.id).cloned().unwrap_or_default()
    }
}

/// A call of an export the front end found: its rule, and the operands
/// a name was bound with before the call's own.
struct Ruled<'p> {
    rule: &'p Rule,
    bound: Vec<&'p Expr>,
    call: Call<'p>,
}

struct Infer<'p> {
    /// The calls of exports with a rule, by the call's node.
    calls: HashMap<NodeId, Ruled<'p>>,
    /// The values of top-level definitions that are not functions.
    globals: HashMap<&'p str, Fact>,
    scope: Vec<(&'p str, Fact)>,
    facts: HashMap<NodeId, Fact>,
    refused: Vec<Refused>,
}

impl Read {
    /// What is known of every expression of the program and its libraries.
    pub fn known(&self) -> Known {
        let rules: Vec<(&str, Vec<Rule>)> = tensors_play::HERE.iter().map(|l| (*l, shape_rules::rules(l))).collect();
        let rule = |library: &str, export: &str| {
            let (_, rules) = rules.iter().find(|(l, _)| *l == library)?;
            rules.iter().find(|r| r.name == export)
        };
        let mut calls = HashMap::new();
        for call in self.calls() {
            // A call specialized to axes is not what the rule describes.
            let applied = matches!(call.form, Form::Monadic | Form::Dyadic) && call.axes.is_none();
            if let Some(rule) = rule(&call.library, &call.export).filter(|r| applied && r.arity() == call.operands.len()) {
                let (_, own) = spine(call.expr);
                let bound = call.operands[..call.operands.len() - own.len()].to_vec();
                calls.insert(call.expr.id, Ruled { rule, bound, call });
            }
        }
        let mut infer = Infer { calls, globals: HashMap::new(), scope: Vec::new(), facts: HashMap::new(), refused: Vec::new() };
        let mut bindings = Vec::new();
        for item in &self.loaded.program.items {
            match item {
                Item::Def { name, value } => {
                    let fact = infer.fresh(value);
                    if !matches!(value.kind, Kind::Lam { .. }) {
                        infer.globals.insert(name, fact);
                    }
                }
                Item::Let { name, value, .. } => {
                    let fact = infer.expr(value);
                    let fact = bindable(name, fact);
                    let mine = self.loaded.sources.locate(value.span.start).index == 0;
                    if mine && !name.starts_with('%') {
                        bindings.push(Binding { name: name.clone(), fact: fact.clone() });
                    }
                    infer.scope.push((name, fact));
                }
                Item::Set { name, value } => {
                    infer.expr(value);
                    infer.scope.push((name, Fact::Unknown));
                }
                Item::Eval(value) => {
                    infer.expr(value);
                }
            }
        }
        Known { facts: infer.facts, bindings, refused: infer.refused }
    }
}

/// What a name is bound to: nothing known for a mutable one (`X!`), which
/// may change.
fn bindable(name: &str, fact: Fact) -> Fact {
    if name.ends_with('!') { Fact::Unknown } else { fact }
}

/// The function an application applies and its operands, left to right.
fn spine(e: &Expr) -> (&Expr, Vec<&Expr>) {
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

/// Whether evaluating `e` never gives a value: no guard matched, or an
/// error raised (`[]S_IGNAL`).
fn never(e: &Expr) -> bool {
    match &e.kind {
        Kind::NoMatch => true,
        Kind::App(..) | Kind::App2 { .. } => matches!(&spine(e).0.kind, Kind::Prim(p) if p.ends_with("S_IGNAL")),
        _ => false,
    }
}

fn shape(f: &Fact) -> Option<&Vec<Ext>> {
    match f {
        Fact::Array { shape: Some(s), .. } => Some(s),
        _ => None,
    }
}

fn value(f: &Fact) -> List {
    match f {
        Fact::Array { value, .. } => value.clone(),
        _ => None,
    }
}

/// A fact's single known number (a count, an index).
fn single(f: &Fact) -> Option<i64> {
    match f {
        Fact::Array { shape: Some(s), value: Some(v) } if s.is_empty() && v.len() == 1 => v[0].num(),
        _ => None,
    }
}

fn array(shape: List) -> Fact {
    match shape {
        Some(_) => Fact::Array { shape, value: None },
        None => Fact::Unknown,
    }
}

/// A vector whose items are `items`.
fn vector(items: Vec<Ext>) -> Fact {
    Fact::Array { shape: Some(vec![Ext::Num(items.len() as i64)]), value: Some(items) }
}

/// The rule of built-in `f` when it takes `arity` operands, from the catalog.
fn prim(f: &Expr, arity: usize) -> Option<&'static str> {
    let Kind::Prim(name) = &f.kind else { return None };
    xetal_catalog::find(name).filter(|b| b.arity == arity && !b.shape.is_empty()).map(|b| b.shape)
}

/// A monadic built-in's result by its rule.
fn monadic(rule: &str, x: &Fact) -> Fact {
    match rule {
        "scalar" => array(shape(x).cloned()),
        "count" => array(Some(Vec::new())),
        "reduce" => array(shape(x).filter(|s| !s.is_empty()).map(|s| s[1..].to_vec())),
        "shape" => match shape(x) {
            Some(s) => vector(s.clone()),
            None => Fact::Unknown,
        },
        _ => Fact::Unknown,
    }
}

/// A dyadic built-in's result by its rule; unknown where it may fail.
fn dyadic(rule: &str, l: &Fact, r: &Fact) -> Fact {
    match rule {
        "scalar" => items(l, r),
        "reshape" => match value(l) {
            Some(v) => array(Some(v)),
            None => Fact::Unknown,
        },
        "cat" => cat(l, r),
        "check" => match value(l) {
            Some(v) => Fact::Array { shape: Some(v), value: value(r) },
            None => array(shape(r).cloned()),
        },
        "select" => {
            let cell = shape(r).filter(|s| !s.is_empty()).map(|s| s[1..].to_vec());
            array(shape(l).cloned().zip(cell).map(|(i, c)| [i, c].concat()))
        }
        "amend" => array(shape(l).cloned()),
        "take" | "drop" | "takeExact" | "dropExact" => cut(rule, l, r),
        _ => Fact::Unknown,
    }
}

/// Item by item: a scalar extends; two arrays have one shape, or it fails.
fn items(l: &Fact, r: &Fact) -> Fact {
    let nonscalar = |f: &Fact| shape(f).filter(|s| !s.is_empty()).cloned();
    match (shape(l), shape(r)) {
        (Some(a), Some(b)) if a.is_empty() => array(Some(b.clone())),
        (Some(a), Some(b)) if b.is_empty() => array(Some(a.clone())),
        (Some(a), Some(b)) => {
            let met: Option<Vec<Ext>> = (a.len() == b.len()).then(|| a.iter().zip(b).map(|(x, y)| x.meet(*y)).collect()).flatten();
            array(met)
        }
        _ => array(nonscalar(l).or_else(|| nonscalar(r))),
    }
}

/// `c_at`: along the leading axis; a scalar is one item.
fn cat(l: &Fact, r: &Fact) -> Fact {
    let (Some(a), Some(b)) = (shape(l), shape(r)) else { return Fact::Unknown };
    let joined = |v: List, w: List, a: &[Ext], b: &[Ext]| {
        let one = |v: List, s: &[Ext]| match s.is_empty() {
            true => v.filter(|v| v.len() == 1),
            false => v,
        };
        Some([one(v, a)?, one(w, b)?].concat())
    };
    match (a.len(), b.len()) {
        (0..=1, 0..=1) => {
            let len = |s: &[Ext]| s.first().copied().unwrap_or(Ext::Num(1));
            let n = match (len(a), len(b)) {
                (Ext::Num(m), Ext::Num(n)) => Ext::Num(m + n),
                _ => Ext::Unknown,
            };
            Fact::Array { shape: Some(vec![n]), value: joined(value(l), value(r), a, b) }
        }
        (m, n) if m == n => {
            let cells: Option<Vec<Ext>> = a[1..].iter().zip(&b[1..]).map(|(x, y)| x.meet(*y)).collect();
            let first = match (a[0], b[0]) {
                (Ext::Num(m), Ext::Num(n)) => Ext::Num(m + n),
                _ => Ext::Unknown,
            };
            array(cells.map(|c| [vec![first], c].concat()))
        }
        _ => Fact::Unknown,
    }
}

/// The inner product: A's last axis is paired with B's first, a scalar
/// extending on either side.
fn inner(l: &Fact, r: &Fact) -> Fact {
    let (Some(a), Some(b)) = (shape(l), shape(r)) else { return Fact::Unknown };
    match (a.split_last(), b.split_first()) {
        (Some((last, lead)), Some((first, trail))) if last.meet(*first).is_some() => array(Some([lead, trail].concat())),
        _ => Fact::Unknown,
    }
}

/// `n t_ake x`, `n d_rop x` and their checked forms, on the leading axis.
fn cut(rule: &str, l: &Fact, r: &Fact) -> Fact {
    let (Some(n), Some(s)) = (single(l), shape(r)) else { return Fact::Unknown };
    let Some((&first, rest)) = s.split_first() else { return Fact::Unknown };
    let k = n.unsigned_abs() as i64;
    let len = first.num();
    let take = rule.starts_with("take");
    if rule.ends_with("Exact") && len.is_none_or(|len| k > len) {
        return Fact::Unknown;
    }
    let kept = match take {
        true => Some(k),
        false => len.map(|len| (len - k).max(0)),
    };
    let Some(kept) = kept else { return Fact::Unknown };
    // A vector's items, when they are known and the cut stays inside.
    let items = value(r).filter(|v| rest.is_empty() && len.is_some_and(|len| k <= len) && v.len() as i64 == len.unwrap_or(0));
    let items = items.map(|v| {
        let len = v.len();
        let k = k as usize;
        match (take, n >= 0) {
            (true, true) => v[..k].to_vec(),
            (true, false) => v[len - k..].to_vec(),
            (false, true) => v[k..].to_vec(),
            (false, false) => v[..len - k].to_vec(),
        }
    });
    Fact::Array { shape: Some([vec![Ext::Num(kept)], rest.to_vec()].concat()), value: items }
}

impl<'p> Infer<'p> {
    fn lookup(&self, name: &str) -> Fact {
        self.scope.iter().rev().find(|(n, _)| *n == name).map(|(_, f)| f.clone()).unwrap_or_default()
    }

    /// `e` in a scope of its own (a definition's body: late-bound, so the
    /// bindings around it are not the ones it sees).
    fn fresh(&mut self, e: &'p Expr) -> Fact {
        let saved = std::mem::take(&mut self.scope);
        let fact = self.expr(e);
        self.scope = saved;
        fact
    }

    fn expr(&mut self, e: &'p Expr) -> Fact {
        let fact = self.infer(e);
        if fact != Fact::Unknown {
            self.facts.insert(e.id, fact.clone());
        }
        fact
    }

    /// `body` with `names` bound to `facts`.
    fn scoped(&mut self, names: &[&'p str], facts: Vec<Fact>, body: &'p Expr) -> Fact {
        let mark = self.scope.len();
        for (name, fact) in names.iter().zip(facts) {
            self.scope.push((name, bindable(name, fact)));
        }
        let fact = self.expr(body);
        self.scope.truncate(mark);
        fact
    }

    fn infer(&mut self, e: &'p Expr) -> Fact {
        match &e.kind {
            Kind::Lit(Number::Int(n)) => Fact::number(*n),
            Kind::Lit(_) => Fact::shaped(&[]),
            // A text is a vector of Chars, its items their codes.
            Kind::Str(s) => Fact::vector(&s.chars().map(|c| i64::from(u32::from(c))).collect::<Vec<_>>()),
            Kind::Array(items) => {
                let facts: Vec<Fact> = items.iter().map(|i| self.expr(i)).collect();
                let scalars = facts.iter().all(|f| shape(f).is_some_and(Vec::is_empty));
                match scalars {
                    true => vector(facts.iter().map(|f| value(f).map_or(Ext::Unknown, |v| v[0])).collect()),
                    false => Fact::Unknown,
                }
            }
            Kind::Tuple(items) => Fact::Tuple(items.iter().map(|i| self.expr(i)).collect()),
            Kind::Proj { index, size, tuple } => match self.expr(tuple) {
                Fact::Tuple(parts) if parts.len() == *size => parts[*index].clone(),
                _ => Fact::Unknown,
            },
            Kind::Var(name) => self.lookup(name),
            Kind::Global(name) => self.globals.get(name.as_str()).cloned().unwrap_or_default(),
            Kind::App(..) | Kind::App2 { .. } => self.applied(e),
            Kind::Lam { param, body, .. } => {
                let name = match param {
                    Param::Name(n) => n.as_str(),
                    Param::Unit => "",
                };
                self.scoped(&[name], vec![Fact::Unknown], body);
                Fact::Unknown
            }
            Kind::Let { name, value, body, .. } => {
                let fact = self.expr(value);
                self.scoped(&[name], vec![fact], body)
            }
            Kind::Set { name, value, body } => {
                self.expr(value);
                self.scoped(&[name], vec![Fact::Unknown], body)
            }
            Kind::If { cond, then, other } => {
                self.expr(cond);
                let (a, b) = (self.expr(then), self.expr(other));
                match (never(then), never(other)) {
                    (true, _) => b,
                    (_, true) => a,
                    _ => a.join(&b),
                }
            }
            Kind::Axes { f, .. } => {
                self.expr(f);
                Fact::Unknown
            }
            Kind::Unit | Kind::Prim(_) | Kind::NoMatch => Fact::Unknown,
        }
    }

    fn applied(&mut self, e: &'p Expr) -> Fact {
        let (head, args) = spine(e);
        let facts: Vec<Fact> = args.iter().map(|a| self.expr(a)).collect();
        // A lambda applied at once: its body, each parameter bound to its operand.
        if let Kind::Lam { .. } = head.kind {
            let (mut names, mut body) = (Vec::new(), head);
            while let Kind::Lam { param, body: inner, .. } = &body.kind {
                if names.len() == facts.len() {
                    break;
                }
                names.push(match param {
                    Param::Name(n) => n.as_str(),
                    Param::Unit => "",
                });
                body = inner;
            }
            let fact = self.scoped(&names, facts.clone(), body);
            return match names.len() == facts.len() {
                true => fact,
                false => Fact::Unknown,
            };
        }
        self.expr(head);
        if let Some(call) = self.calls.get(&e.id) {
            let bound = call.bound.iter().map(|b| self.facts.get(&b.id).cloned().unwrap_or_default());
            let operands: Vec<Fact> = bound.chain(facts).collect();
            // Refused: the run fails here, and nothing after it is reached.
            return match call.rule.apply(&operands) {
                Ok(fact) => fact,
                Err(refusal) => {
                    let c = &call.call;
                    self.refused.push(Refused {
                        call: e.id,
                        span: e.span,
                        library: c.library.clone(),
                        export: c.export.clone(),
                        operands: c.operands.iter().map(|o| o.id).zip(operands).collect(),
                        reason: refusal.message,
                        at: c.at.clone(),
                    });
                    Fact::Unknown
                }
            };
        }
        match (&facts[..], &e.kind) {
            // `'+ r_/ x`: a reduction given its function, then its data.
            ([_, x], Kind::App(..)) if prim(head, 2) == Some("reduce") => monadic("reduce", x),
            // `A '+ '* i_nner B`: A's leading axes, then B's trailing ones.
            ([_, _, l, r], _) if prim(head, 4) == Some("inner") => inner(l, r),
            ([x], _) => prim(head, 1).map_or(Fact::Unknown, |rule| monadic(rule, x)),
            ([l, r], Kind::App2 { .. }) => prim(head, 2).map_or(Fact::Unknown, |rule| dyadic(rule, l, r)),
            _ => Fact::Unknown,
        }
    }
}
