//! The shape rules checked against the libraries as they run
//! (docs/shape-rules.md): every export has a rule of its type's form; no
//! rule refuses a call that works, nor says another shape than it gave,
//! in any test or demo program nor in a sweep of generated calls; and a
//! call that fails for its shapes is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use shape_observer::{Call, Observed, observe, weaker};
use shape_rules::{Axis, Ext, Fact, Form, Gives, Rule, Takes, parse, rules};
use tensors_play::HERE;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Each library's rules by export.
fn all_rules() -> BTreeMap<String, BTreeMap<String, Rule>> {
    let named = |lib: &&str| rules(lib).into_iter().map(|r| (r.name.clone(), r)).collect();
    HERE.iter().map(|lib| (lib.to_string(), named(lib))).collect()
}

fn programs(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut v: Vec<PathBuf> =
        entries.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "xtl")).collect();
    v.sort();
    v
}

/// Every test and demo program: its name in the repository, and its text.
fn every_program() -> Vec<(String, String)> {
    let mut dirs = vec!["demos".to_string()];
    HERE.iter().for_each(|lib| dirs.extend([format!("libs/{lib}/tests"), format!("libs/{lib}/demos")]));
    let mut out = Vec::new();
    for dir in dirs {
        for p in programs(&root().join(&dir)) {
            out.push((format!("{dir}/{}", p.file_name().unwrap().to_string_lossy()), read(&p)));
        }
    }
    out
}

// --- The exports' types, as their baselines pin them.

#[derive(Debug, Clone, PartialEq)]
enum Type {
    One(String),
    Tuple(Vec<Type>),
}

/// The exports and their types: (name, operands and result).
fn types(lib: &str) -> Vec<(String, Vec<Type>)> {
    let text = read(&root().join(format!("libs/{lib}/tests/types.out")));
    let line = |l: &str| {
        let (name, ty) = l.strip_prefix("l:")?.split_once(" : ")?;
        let ty = ty.split_once(" => ").map_or(ty, |(_, t)| t);
        Some((name.to_string(), split(ty, "->").iter().map(|t| of(t)).collect()))
    };
    text.lines().filter_map(line).collect()
}

/// `text` at each `sep` outside parentheses.
fn split(text: &str, sep: &str) -> Vec<String> {
    let (mut out, mut depth, mut from) = (Vec::new(), 0, 0);
    for (i, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ if depth == 0 && i >= from && text[i..].starts_with(sep) => {
                out.push(text[from..i].trim().to_string());
                from = i + sep.len();
            }
            _ => {}
        }
    }
    out.push(text[from..].trim().to_string());
    out
}

fn of(text: &str) -> Type {
    match text.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
        Some(inner) => Type::Tuple(split(inner, ",").iter().map(|t| of(t)).collect()),
        None => Type::One(text.to_string()),
    }
}

fn takes_type(takes: &Takes, ty: &Type) -> bool {
    match (takes, ty) {
        (Takes::Tuple(a), Type::Tuple(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| takes_type(a, b)),
        (Takes::Tuple(_), Type::One(_)) | (Takes::Array { .. }, Type::Tuple(_)) => false,
        _ => true,
    }
}

fn gives_type(gives: &Gives, ty: &Type) -> bool {
    match (gives, ty) {
        (Gives::Tuple(a), Type::Tuple(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| gives_type(a, b)),
        (Gives::Tuple(_), Type::One(_)) | (Gives::Array { .. }, Type::Tuple(_)) => false,
        _ => true,
    }
}

#[test]
fn every_export_has_a_rule_of_its_types_form() {
    for lib in HERE {
        let file = root().join(format!("libs/{lib}/shapes.txt"));
        let rules = parse(&read(&file)).unwrap_or_else(|e| panic!("libs/{lib}/shapes.txt: {e}"));
        let types = types(lib);
        let (with_rule, exported): (BTreeSet<_>, BTreeSet<_>) =
            (rules.iter().map(|r| &r.name).collect(), types.iter().map(|(n, _)| n).collect());
        assert_eq!(with_rule, exported, "libs/{lib}/shapes.txt has a rule for each export, and only those");
        for (name, ty) in &types {
            let rule = rules.iter().find(|r| r.name == *name).unwrap();
            for Form { takes, gives, .. } in &rule.forms {
                let (result, operands) = ty.split_last().unwrap();
                let fits = takes.len() == operands.len()
                    && takes.iter().zip(operands).all(|(t, ty)| takes_type(t, ty))
                    && gives_type(gives, result);
                assert!(fits, "{lib}: the rule of {name} is not of its type's form, {ty:?}");
            }
        }
    }
}

#[test]
fn each_librarys_page_shows_its_rules() {
    for lib in HERE {
        let file = read(&root().join(format!("libs/{lib}/shapes.txt")));
        let body: String = file.split_once("\n\n").unwrap().1.to_string();
        let page = read(&root().join(format!("libs/{lib}/docs/README.md")));
        assert!(page.contains("## Shapes\n"), "libs/{lib}/docs/README.md has no section Shapes");
        assert!(page.contains(&format!("```text\n{body}```")), "libs/{lib}/docs/README.md does not show libs/{lib}/shapes.txt as it is");
    }
}

/// What is wrong with the rule of `call`: it refuses a call that works,
/// or says otherwise than the call gave, knowing all of its operands or
/// any one thing less.
fn wrong(rule: &Rule, call: &Call) -> Option<String> {
    let result = call.result.as_ref()?;
    let mut known = vec![call.operands.clone()];
    for (i, operand) in call.operands.iter().enumerate() {
        for less in weaker(operand) {
            let mut operands = call.operands.clone();
            operands[i] = less;
            known.push(operands);
        }
    }
    known.iter().find_map(|operands| {
        let shown = || operands.iter().map(Fact::to_string).collect::<Vec<_>>().join(" and ");
        match rule.apply(operands) {
            Ok(said) if said.holds(result) => None,
            Ok(said) => Some(format!("{call}: the rule, given {}, says {said}", shown())),
            Err(r) => Some(format!("{call}: the rule, given {}, refuses: {}", shown(), r.message)),
        }
    })
}

#[test]
fn no_rule_is_wrong_of_any_call_in_the_tests_and_demos() {
    let rules = all_rules();
    let (mut mistakes, mut seen, mut calls) = (Vec::new(), BTreeSet::new(), 0);
    for (name, src) in every_program() {
        let distinct: BTreeMap<String, Call> = observe(&src).calls.into_iter().map(|c| (c.to_string(), c)).collect();
        for call in distinct.values() {
            calls += 1;
            seen.insert((call.library.clone(), call.export.clone()));
            mistakes.extend(wrong(&rules[&call.library][&call.export], call).map(|m| format!("{name}: {m}")));
        }
    }
    assert!(mistakes.is_empty(), "{} mistakes:\n{}", mistakes.len(), mistakes.join("\n"));
    let all: BTreeSet<_> = rules.iter().flat_map(|(lib, r)| r.keys().map(|e| (lib.clone(), e.clone()))).collect();
    let unseen: Vec<_> = all.difference(&seen).collect();
    assert!(unseen.is_empty(), "no test or demo calls {unseen:?}");
    println!("{calls} distinct calls of {} exports", seen.len());
}

/// The panic programs whose failure is not one of shapes, and why.
const BY_DATA: [(&str, &str); 1] = [("Quantize/panic-quantize-scale", "a scale of 0.0: a Float's value is not a shape's")];

/// The panic programs that call no library function that fails.
const NO_CALL: &str = "panic-macro-";

#[test]
fn the_panic_programs_calls_are_refused() {
    let rules = all_rules();
    for lib in HERE {
        for p in programs(&root().join(format!("libs/{lib}/tests"))) {
            let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
            if !stem.starts_with("panic-") || stem.starts_with(NO_CALL) {
                continue;
            }
            let Observed { calls, err, .. } = observe(&read(&p));
            assert!(err.starts_with("error["), "{lib}/{stem}: {err}");
            let failed: Vec<&Call> = calls.iter().filter(|c| c.result.is_none()).collect();
            let refused = failed.iter().any(|c| rules[&c.library][&c.export].apply(&c.operands).is_err());
            let by_data = BY_DATA.iter().any(|(name, _)| *name == format!("{lib}/{stem}"));
            assert_eq!(refused, !by_data, "{lib}/{stem}: {err}{}", failed.iter().map(|c| format!("{c}\n")).collect::<String>());
        }
    }
}

// --- The sweep: calls made from the rules, right and nearly right.

/// A small generator of its own, so that a sweep is the same every time.
struct Roll(u64);

impl Roll {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }
}

const SPECS: [&str; 14] = [
    "ij,jk->ik", "ij,jk->ki", "i,i->", "i,j->ij", "ij,ij->j", "bij,bjk->bik", "ij->ji", "ii->i", "ii->", "ij->j", "i->i",
    "ij,jk", "ij,jk->il", "ij->ii",
];

/// The lengths and runs a call's names were given.
#[derive(Default)]
struct Given(BTreeMap<String, Vec<i64>>);

impl Given {
    fn list(&mut self, axes: &[Axis], shape: bool, roll: &mut Roll) -> Vec<i64> {
        let length = |roll: &mut Roll| match shape {
            true => roll.pick(&[0, 1, 1, 2, 2, 3, 3, 4, 5]),
            false => roll.pick(&[-1, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 6]),
        };
        let mut out = Vec::new();
        for axis in axes {
            match axis {
                Axis::Any => out.push(length(roll)),
                Axis::Num(n) => out.push(*n),
                Axis::Name(n) => {
                    let e = length(roll);
                    out.push(self.0.entry(n.clone()).or_insert_with(|| vec![e])[0]);
                }
                Axis::Run(n) => {
                    let run: Vec<i64> = (0..roll.below(4)).map(|_| length(roll)).collect();
                    out.extend(self.0.entry(n.clone()).or_insert(run).iter());
                }
            }
        }
        // Nearly right: one length other, one more, or one fewer.
        if roll.one_in(6) && !out.is_empty() {
            let i = roll.below(out.len() as u64) as usize;
            out[i] = length(roll);
        }
        if roll.one_in(12) {
            out.push(length(roll));
        }
        if roll.one_in(12) {
            out.pop();
        }
        if shape { out.into_iter().map(|n| n.max(0)).collect() } else { out }
    }

    /// An operand as `takes` asks, of type `ty`, written in X_eTaL;
    /// `None` for one the sweep does not make (a box).
    ///
    /// The parts of a view (`view`) are as documented: its shape and
    /// strides vectors, its offset one number, its data a vector.
    fn operand(&mut self, takes: &Takes, ty: &Type, view: bool, roll: &mut Roll) -> Option<String> {
        let ty = match ty {
            Type::Tuple(types) => {
                let any = vec![Takes::Any; types.len()];
                let parts = if let Takes::Tuple(parts) = takes { parts } else { &any };
                let each: Option<Vec<String>> = parts.iter().zip(types).map(|(p, t)| self.operand(p, t, types.len() == 4, roll)).collect();
                return Some(format!("({})", each?.join(", ")));
            }
            Type::One(ty) if ty.starts_with("Box") => return None,
            Type::One(ty) => ty.as_str(),
        };
        if ty == "Char" {
            return Some(format!("\"{}\"", roll.pick(&SPECS)));
        }
        let fill = if ty == "Float" { "1.0" } else { "1" };
        let text = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(" ");
        let shaped = |s: &[i64]| match s {
            [] => fill.to_string(),
            s => format!("({} r_eshape {fill})", text(s)),
        };
        let items = |v: &[i64]| match (ty, v) {
            ("Float", v) => shaped(&[v.len() as i64]),
            (_, []) => "(0 r_eshape 0)".to_string(),
            (_, [n]) => format!("(1 r_eshape {n})"),
            (_, v) => format!("({})", text(v)),
        };
        Some(match takes {
            Takes::Array { shape: Some(s), .. } if view && s.is_empty() => roll.pick(&[0, 0, 0, 1, 2, -1]).to_string(),
            Takes::Array { shape: Some(s), value: None } if view && s.len() == 1 => shaped(&[roll.below(20) as i64]),
            Takes::Any | Takes::Whole(_) | Takes::Tuple(_) => {
                let shape: Vec<i64> = (0..roll.below(4)).map(|_| roll.below(4) as i64).collect();
                shaped(&shape)
            }
            Takes::Array { shape: Some(s), value: None } => shaped(&self.list(s, true, roll)),
            Takes::Array { shape, value: Some(v) } => {
                let v = self.list(v, false, roll);
                // One number: a scalar as a rule, a vector of one sometimes.
                match (&v[..], shape) {
                    ([n], Some(s)) if s.is_empty() && !roll.one_in(10) => if ty == "Float" { fill.into() } else { n.to_string() },
                    ([n], None) if ty != "Float" && !view && roll.one_in(2) => n.to_string(),
                    (v, _) => items(v),
                }
            }
            Takes::Array { shape: None, value: None } => fill.to_string(),
        })
    }
}

/// Calls of one export, each a call made from one of its rule's forms.
fn generated(rule: &Rule, ty: &[Type], roll: &mut Roll, n: usize) -> Vec<String> {
    let mut out = Vec::new();
    for _ in 0..n {
        let form = &rule.forms[roll.below(rule.forms.len() as u64) as usize];
        let mut given = Given::default();
        let operands: Option<Vec<String>> = form.takes.iter().zip(ty).map(|(t, ty)| given.operand(t, ty, false, roll)).collect();
        match operands.as_deref() {
            Some([x]) => out.push(format!("x:{} {x}", rule.name)),
            Some([l, r]) => out.push(format!("{l} x:{} {r}", rule.name)),
            _ => return out,
        }
    }
    out
}

/// The exports that go wrong when an axis is empty (a length of 0),
/// where the rule says what they should give: X_eTaL's r_ank of no cells
/// cannot tell the shape its function would give (docs/xetal-asks.md T6),
/// and Conv's windows are picked from no elements. An export that no
/// longer goes wrong fails the sweep until its entry is gone.
const EMPTY: [(&str, &str); 9] = [
    ("Conv", "a_vgPool"),
    ("Conv", "c_onv"),
    ("Conv", "c_onv2d"),
    ("Conv", "f_lip"),
    ("Conv", "i_m2col"),
    ("Conv", "m_axPool"),
    ("Conv", "p_ad"),
    ("Neural", "l_ogSoftmax"),
    ("Neural", "s_oftmax"),
];

/// Whether an operand is a tensor with an empty axis.
fn empty(fact: &Fact) -> bool {
    match fact {
        Fact::Unknown => false,
        Fact::Array { shape, .. } => shape.iter().flatten().any(|e| *e == Ext::Num(0)),
        Fact::Tuple(parts) => parts.iter().any(empty),
    }
}

#[test]
fn a_generated_call_fails_just_when_its_rule_refuses() {
    let all = all_rules();
    let (mut mistakes, mut excused, mut worked, mut failed) = (BTreeMap::new(), BTreeSet::new(), 0, 0);
    for lib in HERE {
        let mut roll = Roll(0x5eed + lib.len() as u64);
        for (name, ty) in types(lib) {
            for calls in generated(&all[*lib][&name], &ty, &mut roll, 120).chunks(60) {
                let trapped = |c: &String| format!("'{{ @ ->\n  _ := {c}\n  0\n}} []T_RAP '{{ e -> []R_ECOVER 1 }}\n");
                let src = format!("\"x:\" u_se< \"{lib}\"\n{}", calls.iter().map(trapped).collect::<String>());
                let seen = observe(&src);
                assert_eq!(seen.err, "", "{lib}:{name}");
                for call in &seen.calls {
                    let rule = &all[&call.library][&call.export];
                    let mistake = match &call.result {
                        Some(_) => {
                            worked += 1;
                            wrong(rule, call)
                        }
                        None => {
                            failed += 1;
                            let refused = rule.apply(&call.operands).is_err();
                            (!refused).then(|| format!("{call}: fails, and the rule does not refuse it"))
                        }
                    };
                    let known = EMPTY.iter().find(|(l, e)| *l == call.library && *e == call.export);
                    if let (Some(known), Some(_), true) = (known, &mistake, call.operands.iter().any(empty)) {
                        excused.insert(*known);
                    } else if let Some(m) = mistake {
                        mistakes.entry(format!("{}:{}", call.library, call.export)).or_insert_with(Vec::new).push(m);
                    }
                }
            }
        }
    }
    let shown: Vec<String> = mistakes.iter().map(|(e, m)| format!("{e}: {}, as\n  {}", m.len(), m[..m.len().min(6)].join("\n  "))).collect();
    assert!(mistakes.is_empty(), "{}", shown.join("\n"));
    let stale: Vec<_> = EMPTY.iter().filter(|known| !excused.contains(*known)).collect();
    assert!(stale.is_empty(), "no longer wrong of empty axes: {stale:?}");
    assert!(worked > 2000 && failed > 500, "{worked} calls worked and {failed} failed: too few to tell");
    println!("{worked} calls worked, {failed} failed, every one as its rule says");
}

#[test]
fn knowing_nothing_a_rule_refuses_nothing() {
    for rule in all_rules().values().flat_map(BTreeMap::values) {
        let nothing = vec![Fact::Unknown; rule.arity()];
        assert!(rule.apply(&nothing).is_ok(), "{}", rule.name);
        let shapeless = vec![Fact::Array { shape: Some(vec![Ext::Unknown; 2]), value: None }; rule.arity()];
        let _ = rule.apply(&shapeless);
    }
}
