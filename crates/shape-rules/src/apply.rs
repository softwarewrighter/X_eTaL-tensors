//! A rule applied to what is known of a call's operands. It refuses only
//! what surely fails: a length that is not known agrees with any.

use std::collections::HashMap;

use crate::fact::{Ext, Fact, List, shown};
use crate::functions;
use crate::rule::{Axis, Cond, Expr, Form, Gives, Op, Order, Rule, Takes};

/// Why a call surely fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub message: String,
    /// How far the call fits its form: of several forms the one that fits
    /// furthest is the one meant, and gives the reason.
    fit: usize,
}

/// A value in a rule: one number, or a list of them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Val {
    One(Ext),
    Many(List),
}

impl Val {
    /// As a list: one number is a list of one.
    pub fn list(&self) -> List {
        match self {
            Val::One(e) => Some(vec![*e]),
            Val::Many(l) => l.clone(),
        }
    }

    /// As one number: a list of one, or unknown.
    pub fn one(&self) -> Ext {
        match self {
            Val::One(e) => *e,
            Val::Many(Some(l)) if l.len() == 1 => l[0],
            Val::Many(_) => Ext::Unknown,
        }
    }
}

#[derive(Default)]
struct Names {
    values: HashMap<String, Val>,
    wholes: HashMap<String, Fact>,
}

impl Rule {
    /// How many operands the export takes.
    pub fn arity(&self) -> usize {
        self.forms[0].takes.len()
    }

    /// What the call gives, or why it surely fails. With several forms, a
    /// call that may be any of some gives what they agree on.
    pub fn apply(&self, operands: &[Fact]) -> Result<Fact, Refusal> {
        let (mut given, mut refused): (Option<Fact>, Option<Refusal>) = (None, None);
        for form in &self.forms {
            match form.apply(operands) {
                Ok(f) => given = Some(given.map_or_else(|| f.clone(), |g| g.join(&f))),
                Err(r) if refused.as_ref().is_none_or(|best| r.fit > best.fit) => refused = Some(r),
                Err(_) => {}
            }
        }
        match (given, refused) {
            (Some(fact), _) => Ok(fact),
            (None, Some(refusal)) => Err(refusal),
            (None, None) => Ok(Fact::Unknown),
        }
    }
}

impl Form {
    fn apply(&self, operands: &[Fact]) -> Result<Fact, Refusal> {
        let mut names = Names::default();
        // Ranks first: which form is meant is told by the operands' ranks.
        let ranks = self.takes.iter().zip(operands).filter(|(t, f)| fits(t, f)).count();
        let at = |fit: usize| move |message: String| Refusal { message, fit };
        for (takes, fact) in self.takes.iter().zip(operands) {
            names.bind(takes, fact).map_err(at(ranks))?;
        }
        for cond in &self.conds {
            names.meets(cond).map_err(at(ranks + 1))?;
        }
        names.gives(&self.gives).map_err(at(ranks + 1))
    }
}

/// Whether an operand has the rank (and a tuple the parts) `takes` asks.
fn fits(takes: &Takes, fact: &Fact) -> bool {
    let list = |axes: &Option<Vec<Axis>>, list: &List| match (axes, list) {
        (Some(axes), Some(list)) => {
            let run = axes.iter().any(|a| matches!(a, Axis::Run(_)));
            if run { list.len() + 1 >= axes.len() } else { list.len() == axes.len() }
        }
        _ => true,
    };
    match (takes, fact) {
        (Takes::Array { shape, value }, Fact::Array { shape: s, value: v }) => list(shape, s) && list(value, v),
        (Takes::Tuple(t), Fact::Tuple(f)) => t.len() == f.len() && t.iter().zip(f).all(|(t, f)| fits(t, f)),
        (Takes::Tuple(_), Fact::Array { .. }) | (Takes::Array { .. }, Fact::Tuple(_)) => false,
        _ => true,
    }
}

/// The items of an operand: those known, else how many there are, which a
/// number's or a vector's shape tells.
fn items(shape: &List, value: &List) -> List {
    match (value, shape.as_deref()) {
        (Some(v), _) => Some(v.clone()),
        (None, Some([])) => Some(vec![Ext::Unknown]),
        (None, Some([Ext::Num(n)])) if (0..=64).contains(n) => Some(vec![Ext::Unknown; *n as usize]),
        _ => None,
    }
}

impl Names {
    fn bind(&mut self, takes: &Takes, fact: &Fact) -> Result<(), String> {
        match (takes, fact) {
            (Takes::Any, _) => Ok(()),
            (Takes::Whole(name), fact) => {
                self.wholes.insert(name.clone(), fact.clone());
                Ok(())
            }
            (Takes::Array { shape, value }, fact) => {
                let (s, v) = match fact {
                    Fact::Array { shape, value } => (shape.clone(), items(shape, value)),
                    Fact::Unknown => (None, None),
                    Fact::Tuple(_) => return Err("an array is expected, not a tuple".to_string()),
                };
                if let Some(axes) = shape {
                    self.axes(axes, &s, "shape")?;
                }
                value.as_ref().map_or(Ok(()), |axes| self.axes(axes, &v, "value"))
            }
            (Takes::Tuple(parts), Fact::Tuple(facts)) if parts.len() == facts.len() => {
                parts.iter().zip(facts).try_for_each(|(p, f)| self.bind(p, f))
            }
            (Takes::Tuple(parts), Fact::Unknown) => parts.iter().try_for_each(|p| self.bind(p, &Fact::Unknown)),
            (Takes::Tuple(parts), _) => Err(format!("a tuple of {} is expected", parts.len())),
        }
    }

    /// Match `axes` with the lengths (or items) `list`.
    fn axes(&mut self, axes: &[Axis], list: &List, what: &str) -> Result<(), String> {
        let run = axes.iter().position(|a| matches!(a, Axis::Run(_)));
        let Some(items) = list else {
            return axes.iter().try_for_each(|a| match a {
                Axis::Run(name) => self.many(name, &None),
                a => self.axis(a, Ext::Unknown),
            });
        };
        let ones = axes.len() - usize::from(run.is_some());
        if items.len() < ones || (run.is_none() && items.len() != ones) {
            let most = if run.is_some() { " or more" } else { "" };
            let kind = if what == "shape" { "axes" } else { "numbers" };
            return Err(format!("{ones}{most} {kind} are expected, got {what} {}", shown(list)));
        }
        let before = run.unwrap_or(axes.len());
        let after = axes.len() - before - usize::from(run.is_some());
        let rest = items.len() - after;
        for (a, e) in axes[..before].iter().zip(items) {
            self.axis(a, *e)?;
        }
        if let Some(Axis::Run(name)) = run.map(|i| &axes[i]) {
            self.many(name, &Some(items[before..rest].to_vec()))?;
        }
        axes[axes.len() - after..].iter().zip(&items[rest..]).try_for_each(|(a, e)| self.axis(a, *e))
    }

    fn axis(&mut self, axis: &Axis, e: Ext) -> Result<(), String> {
        match axis {
            Axis::Any | Axis::Run(_) => Ok(()),
            Axis::Num(n) => match e.meet(Ext::Num(*n)) {
                Some(_) => Ok(()),
                None => Err(format!("{n} is expected, got {}", shown(&Some(vec![e])))),
            },
            Axis::Name(name) => {
                let known = self.values.get(name).map_or(Ext::Unknown, Val::one);
                let met = known.meet(e).ok_or_else(|| {
                    format!("lengths {} and {} ({name}) differ", shown(&Some(vec![known])), shown(&Some(vec![e])))
                })?;
                self.values.insert(name.clone(), Val::One(met));
                Ok(())
            }
        }
    }

    fn many(&mut self, name: &str, list: &List) -> Result<(), String> {
        let known = self.values.get(name).and_then(Val::list);
        let met = functions::same(&known, list).map_err(|_| format!("shapes {} and {} ({name}) differ", shown(&known), shown(list)))?;
        self.values.insert(name.to_string(), Val::Many(met));
        Ok(())
    }

    fn meets(&self, cond: &Cond) -> Result<(), String> {
        match cond {
            Cond::Holds(e) => match self.value(e)?.one() {
                Ext::Num(0) => Err(format!("{} does not hold", written(e))),
                _ => Ok(()),
            },
            Cond::Compare(order, a, b) => {
                let (x, y) = (self.value(a)?, self.value(b)?);
                let fails = || {
                    let sign = match order {
                        Order::Equal => "=",
                        Order::AtMost => "<=",
                        Order::AtLeast => ">=",
                    };
                    let (x, y) = (shown(&x.list()), shown(&y.list()));
                    format!("{} {sign} {} is needed, got {x} and {y}", written(a), written(b))
                };
                for (x, y) in paired(&x, &y).map_err(|_| fails())?.unwrap_or_default() {
                    let ok = match (x.num(), y.num()) {
                        (Some(x), Some(y)) => match order {
                            Order::Equal => x == y,
                            Order::AtMost => x <= y,
                            Order::AtLeast => x >= y,
                        },
                        _ => true,
                    };
                    if !ok {
                        return Err(fails());
                    }
                }
                Ok(())
            }
        }
    }

    fn gives(&self, gives: &Gives) -> Result<Fact, String> {
        match gives {
            Gives::Any => Ok(Fact::Unknown),
            Gives::Whole(name) => Ok(self.wholes.get(name).cloned().unwrap_or_default()),
            Gives::Tuple(parts) => Ok(Fact::Tuple(parts.iter().map(|p| self.gives(p)).collect::<Result<_, _>>()?)),
            Gives::Array { shape, value } => {
                let shape = self.listed(shape)?;
                if shape.iter().flatten().any(|e| e.num().is_some_and(|n| n < 0)) {
                    return Err(format!("a length is 0 or more, got shape {}", shown(&shape)));
                }
                let value = value.as_ref().map_or(Ok(None), |v| self.listed(v))?;
                Ok(Fact::Array { shape, value })
            }
        }
    }

    /// The items of a result's shape or value, its runs in place.
    fn listed(&self, items: &[Expr]) -> Result<List, String> {
        let mut out = Some(Vec::new());
        for item in items {
            let more = match item {
                Expr::Run(e) => self.value(e)?.list(),
                e => Some(vec![self.value(e)?.one()]),
            };
            out = out.zip(more).map(|(mut out, more)| {
                out.extend(more);
                out
            });
        }
        Ok(out)
    }

    fn value(&self, e: &Expr) -> Result<Val, String> {
        match e {
            Expr::Any => Ok(Val::One(Ext::Unknown)),
            Expr::Num(n) => Ok(Val::One(Ext::Num(*n))),
            Expr::Name(name) => Ok(self.values.get(name).cloned().unwrap_or(Val::Many(None))),
            Expr::Run(e) => self.value(e),
            Expr::Op(op, a, b) => {
                let (a, b) = (self.value(a)?, self.value(b)?);
                let one = matches!((&a, &b), (Val::One(_), Val::One(_)));
                let pairs = paired(&a, &b)?;
                let all = pairs.map(|p| p.into_iter().map(|(a, b)| compute(*op, a, b)).collect::<Result<Vec<_>, _>>());
                let all = all.transpose()?;
                Ok(if one { Val::One(all.map_or(Ext::Unknown, |v| v[0])) } else { Val::Many(all) })
            }
            Expr::Call(name, args) => {
                let args: Vec<Val> = args.iter().map(|a| self.value(a)).collect::<Result<_, _>>()?;
                functions::call(name, &args)
            }
        }
    }
}

/// Two values item by item, one number extending over a list.
fn paired(a: &Val, b: &Val) -> Result<Option<Vec<(Ext, Ext)>>, String> {
    Ok(match (a, b) {
        (Val::One(a), Val::One(b)) => Some(vec![(*a, *b)]),
        (Val::One(a), Val::Many(b)) => b.as_ref().map(|b| b.iter().map(|b| (*a, *b)).collect()),
        (Val::Many(a), Val::One(b)) => a.as_ref().map(|a| a.iter().map(|a| (*a, *b)).collect()),
        (Val::Many(Some(a)), Val::Many(Some(b))) if a.len() != b.len() => {
            return Err(format!("{} and {} differ in length", shown(&Some(a.clone())), shown(&Some(b.clone()))));
        }
        (Val::Many(a), Val::Many(b)) => {
            a.as_ref().zip(b.as_ref()).map(|(a, b)| a.iter().copied().zip(b.iter().copied()).collect())
        }
    })
}

fn compute(op: Op, a: Ext, b: Ext) -> Result<Ext, String> {
    let (Some(a), Some(b)) = (a.num(), b.num()) else {
        return Ok(Ext::Unknown);
    };
    Ok(Ext::from(match op {
        Op::Add => a.checked_add(b),
        Op::Sub => a.checked_sub(b),
        Op::Mul => a.checked_mul(b),
        Op::Div if b == 0 => return Err("division by 0".to_string()),
        Op::Div => a.checked_div_euclid(b).map(|q| if b < 0 && a.rem_euclid(b) != 0 { q - 1 } else { q }),
    }))
}

/// An expression as the notation writes it.
fn written(e: &Expr) -> String {
    match e {
        Expr::Any => "_".to_string(),
        Expr::Num(n) => n.to_string(),
        Expr::Name(n) => n.clone(),
        Expr::Run(e) => format!("*{}", written(e)),
        Expr::Op(op, a, b) => {
            let sign = match op {
                Op::Add => "+",
                Op::Sub => "-",
                Op::Mul => "*",
                Op::Div => "/",
            };
            let part = |e: &Expr| match (op, e) {
                (Op::Mul | Op::Div, Expr::Op(Op::Add | Op::Sub, ..)) => format!("({})", written(e)),
                _ => written(e),
            };
            format!("{} {sign} {}", part(a), part(b))
        }
        Expr::Call(name, args) => format!("{name}({})", args.iter().map(written).collect::<Vec<_>>().join(", ")),
    }
}
