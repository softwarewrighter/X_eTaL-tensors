//! The inspector: each top-level binding of a program with its type,
//! shape, rank, elements, bytes and strides, and the operation that made
//! it. Known before the run where the analyzer knows them (`Read::known`)
//! and said to be unknown otherwise; a run (a notebook's, xetal-play's
//! `Run::bindings`) fills in the rest when asked.

use std::collections::HashMap;

use shape_rules::{Ext, Fact};
use xetal_core::{Expr, Item, Kind};

use crate::Read;

/// How a row's shape is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// By the analyzer, with nothing run.
    Before,
    /// From a run.
    Run,
    /// Not known.
    Unknown,
}

/// What a binding holds: an array (its shape, each length known or not,
/// or not even its rank), a tuple, or a function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Held {
    Array(Option<Vec<Option<u64>>>),
    Tuple,
    Function,
}

/// One top-level binding, as the inspector shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub name: String,
    /// Its type as inference gives it (`Float`, `(Int, Char)`).
    pub ty: String,
    pub held: Held,
    pub source: Source,
    /// The operation that made it (`ct:m_atmul`, `a literal`).
    pub made_by: String,
    /// The line it is bound on, from 1.
    pub line: usize,
}

/// The bits one element of this type takes, as Layout's b_ytes counts
/// them (Int and Float 64, Char 32, Bool and Byte 8).
fn bits(ty: &str) -> Option<u64> {
    match ty {
        "Int" | "Float" => Some(64),
        "Char" => Some(32),
        "Bool" | "Byte" => Some(8),
        _ => None,
    }
}

impl Row {
    /// The shape's lengths, when every one is known.
    pub fn shape(&self) -> Option<Vec<u64>> {
        match &self.held {
            Held::Array(Some(s)) => s.iter().copied().collect(),
            _ => None,
        }
    }

    pub fn rank(&self) -> Option<usize> {
        match &self.held {
            Held::Array(Some(s)) => Some(s.len()),
            _ => None,
        }
    }

    pub fn elements(&self) -> Option<u64> {
        self.shape().map(|s| s.iter().product())
    }

    pub fn bytes(&self) -> Option<u64> {
        Some(self.elements()? * bits(&self.ty)? / 8)
    }

    /// The row-major strides in elements, as Layout's s_trides gives them.
    pub fn strides(&self) -> Option<Vec<u64>> {
        let s = self.shape()?;
        let mut out = vec![1; s.len()];
        for i in (0..s.len().saturating_sub(1)).rev() {
            out[i] = out[i + 1] * s[i + 1];
        }
        Some(out)
    }
}

/// The program's top-level bindings, with what is known of each; with
/// `run`, `src` is run as a notebook and fills in what is not.
pub fn inspect(read: &Read, src: &str, run: bool) -> Vec<Row> {
    let known = read.known();
    let items = &read.loaded.program.items;
    // A tuple binding's temporaries, by name, and every value by its node.
    let mut temps: HashMap<&str, &Expr> = HashMap::new();
    let mut values = HashMap::new();
    for item in items {
        if let Item::Let { name, value, .. } = item {
            if name.starts_with('%') {
                temps.insert(name, value);
            }
            values.insert(value.id, value);
        }
    }
    let ran = if run { crate::ran(src) } else { Vec::new() };
    let mut seen: HashMap<&str, usize> = HashMap::new();
    let mut rows = Vec::new();
    for b in &known.bindings {
        let Some(value) = values.get(&b.value) else { continue };
        let ty = read.type_of(value).unwrap_or_default();
        let k = seen.entry(&b.name).or_default();
        *k += 1;
        let (mut held, mut source) = held(&b.fact, &ty);
        let complete = matches!(&held, Held::Array(Some(s)) if s.iter().all(Option::is_some));
        if run && matches!(held, Held::Array(_)) && !complete {
            let found = ran.iter().filter(|(n, _)| *n == b.name).nth(*k - 1);
            if let Some((_, Some(shape))) = found {
                held = Held::Array(Some(shape.iter().map(|&n| Some(n as u64)).collect()));
                source = Source::Run;
            }
        }
        let line = read.at(b.offset).line;
        rows.push(Row { name: b.name.clone(), ty, held, source, made_by: made_by(read, value, &temps), line });
    }
    rows
}

/// What a fact and a type say a binding holds.
fn held(fact: &Fact, ty: &str) -> (Held, Source) {
    if ty.contains("->") {
        return (Held::Function, Source::Unknown);
    }
    if ty.starts_with('(') {
        return (Held::Tuple, Source::Unknown);
    }
    match fact {
        Fact::Array { shape: Some(s), .. } => {
            let s: Vec<Option<u64>> = s.iter().map(|e: &Ext| e.num().and_then(|n| u64::try_from(n).ok())).collect();
            let source = if s.iter().all(Option::is_some) { Source::Before } else { Source::Unknown };
            (Held::Array(Some(s)), source)
        }
        _ => (Held::Array(None), Source::Unknown),
    }
}

/// The operation that made `e`, as written: the function it applies,
/// or what kind of value it is.
fn made_by(read: &Read, e: &Expr, temps: &HashMap<&str, &Expr>) -> String {
    match &e.kind {
        Kind::App(..) | Kind::App2 { .. } => {
            let (head, _) = crate::spine(e);
            match &head.kind {
                Kind::Lam { .. } => "a block".to_string(),
                _ => match word(read, head) {
                    "" => "a call".to_string(),
                    w => w.to_string(),
                },
            }
        }
        Kind::Proj { index, tuple, .. } => {
            let whole = match &tuple.kind {
                Kind::Var(n) => temps.get(n.as_str()).map(|t| made_by(read, t, temps)),
                _ => None,
            };
            format!("{}, part {}", whole.unwrap_or_else(|| "a tuple".to_string()), index + 1)
        }
        Kind::Lit(_) | Kind::Str(_) | Kind::Array(_) => "a literal".to_string(),
        Kind::Tuple(_) => "a tuple".to_string(),
        Kind::Lam { .. } => "a function".to_string(),
        Kind::Var(n) | Kind::Global(n) => match word(read, e) {
            "" => n.clone(),
            w => w.to_string(),
        },
        Kind::Let { body, .. } | Kind::Set { body, .. } => made_by(read, body, temps),
        Kind::If { .. } => "a guard".to_string(),
        _ => "-".to_string(),
    }
}

/// The name written where `e` starts (`ct:m_atmul`, `r_/`, `u:f_!`):
/// the Core's span of a name may cover less of it.
fn word<'r>(read: &'r Read, e: &Expr) -> &'r str {
    let s = &read.loaded.sources;
    if s.in_expansion(e.span.start).is_some() {
        return "";
    }
    let at = s.locate(e.span.start);
    let text = s.written_text(at.index).get(at.offset..).unwrap_or_default();
    let name = |c: char| c.is_alphanumeric() || "_:!?".contains(c);
    let len = match text.chars().next() {
        Some(c) if name(c) => text.find(|c: char| !name(c)).unwrap_or(text.len()),
        // A symbol (`+`, `r_/` starts with a letter): up to a space.
        _ => text.find(char::is_whitespace).unwrap_or(text.len()),
    };
    let w = &text[..len];
    // `r_/`, `o_\`: an operator's spelling goes on past its letters.
    match text[len..].chars().next() {
        Some(c) if !c.is_whitespace() && w.ends_with('_') => text.split_whitespace().next().unwrap_or(w),
        _ => w,
    }
}

/// The rows as a table, columns two spaces apart, then what `?` means.
pub fn shown_rows(rows: &[Row]) -> String {
    let joined = |v: Option<Vec<u64>>| v.map(|v| v.iter().map(u64::to_string).collect::<Vec<_>>().join(" "));
    let mut table = vec![["name", "type", "shape", "rank", "elements", "bytes", "strides", "made by", "line", "known"].map(String::from).to_vec()];
    let mut unknown = false;
    for r in rows {
        let array = matches!(r.held, Held::Array(_));
        let cell = |v: Option<String>| match (array, v) {
            (false, _) => "-".to_string(),
            (true, Some(v)) => v,
            (true, None) => "?".to_string(),
        };
        let shape = match &r.held {
            Held::Array(Some(s)) if s.is_empty() => Some("scalar".to_string()),
            Held::Array(Some(s)) => Some(s.iter().map(|n| n.map_or("_".to_string(), |n| n.to_string())).collect::<Vec<_>>().join(" ")),
            _ => None,
        };
        let strides = r.strides().map(|s| if s.is_empty() { "-".to_string() } else { joined(Some(s)).unwrap_or_default() });
        let known = match (array, r.source) {
            (false, _) => "-",
            (true, Source::Before) => "before the run",
            (true, Source::Run) => "from the run",
            (true, Source::Unknown) if r.name.ends_with('!') => "no (mutable)",
            (true, Source::Unknown) if r.rank().is_some() => "in part",
            (true, Source::Unknown) => "no",
        };
        unknown |= array && r.source == Source::Unknown;
        table.push(vec![
            r.name.clone(),
            r.ty.clone(),
            cell(shape),
            cell(r.rank().map(|n| n.to_string())),
            cell(r.elements().map(|n| n.to_string())),
            cell(r.bytes().map(|n| n.to_string())),
            cell(strides),
            r.made_by.clone(),
            r.line.to_string(),
            known.to_string(),
        ]);
    }
    let widths: Vec<usize> = (0..table[0].len()).map(|i| table.iter().map(|r| r[i].len()).max().unwrap_or(0)).collect();
    let mut out = String::new();
    for row in &table {
        let cells: Vec<String> = row.iter().zip(&widths).map(|(c, w)| format!("{c:w$}")).collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    if unknown {
        out.push_str("? not known before the run (just inspect --run fills it in)\n");
    }
    out
}
