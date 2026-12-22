//! Shape errors reported before the program runs: each call of a tensor
//! library's export that its rule proves fails, at the call, in X_eTaL's
//! error format, with the message the library itself gives there.
//!
//! The message is the library's own: the export is called on stand-ins,
//! operands of the shapes (and the items) known of the call's, filled
//! with zeros and again with ones, and the error it raises, the same for
//! both fills, is the one reported. The library's text is not repeated
//! here. Where no stand-in can be made (a shape not fully known, an
//! operand that is a function) or the fills disagree, the rule's own
//! reason is given instead. Only the program's own calls are reported,
//! never a built-in's (that is `xetal lint`'s).

use shape_rules::{Ext, Fact};
use xetal_base::{Diagnostic, NodeId};
use xetal_program::in_program;

use crate::known::Refused;
use crate::{At, Read};

/// A shape error found before the run.
#[derive(Debug, Clone)]
pub struct Finding {
    pub code: String,
    pub message: String,
    /// Where the call starts, as the run's error places it.
    pub at: At,
    /// The whole call.
    pub call: NodeId,
    pub span: xetal_base::Span,
    /// Whether the message is the library's own (else the rule's).
    pub own: bool,
}

impl Read {
    /// The program's calls that surely fail, in the order of the Core.
    pub fn findings(&self) -> Vec<Finding> {
        let known = self.known();
        known.refused.iter().filter(|r| r.at.file == 0).map(|r| self.finding(r)).collect()
    }

    /// `f` as X_eTaL prints an error: `error[code]: message`, the place,
    /// the line with the call underlined.
    pub fn shown(&self, f: &Finding) -> String {
        let d = Diagnostic::new(f.code.clone(), f.message.clone()).with_span(f.span);
        in_program(&self.loaded.sources, d).to_string()
    }

    fn finding(&self, r: &Refused) -> Finding {
        let (code, message, own) = match self.librarys(r) {
            Some((code, message)) => (code, message, true),
            None => ("shape-mismatch".to_string(), r.reason.clone(), false),
        };
        Finding { code, message, at: self.at(r.span.start), call: r.call, span: r.span, own }
    }

    /// The library's own error for the refused call: its code and message.
    fn librarys(&self, r: &Refused) -> Option<(String, String)> {
        let [zeros, ones] = [0, 1].map(|fill| self.stand_in(r, fill));
        let (zeros, ones) = (zeros?, ones?);
        let [a, b] = [zeros, ones].map(|src| raised(&run(&src)));
        a.filter(|a| Some(a) == b.as_ref())
    }

    /// A program calling the export on stand-ins for the operands.
    fn stand_in(&self, r: &Refused, fill: i64) -> Option<String> {
        let operand = |(id, fact): &(NodeId, Fact)| literal(fact, self.types.get(id)?, fill);
        let ops: Vec<String> = r.operands.iter().map(operand).collect::<Option<_>>()?;
        let call = match &ops[..] {
            [x] => format!("z:{} {x}", r.export),
            [l, x] => format!("{l} z:{} {x}", r.export),
            _ => return None,
        };
        Some(format!("\"z:\" u_se< \"{}\"\n{call}\n", r.library))
    }
}

/// Run `src` as the site does, the libraries embedded: what it printed as
/// its error.
fn run(src: &str) -> String {
    let work = || tensors_play::run(src).err;
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new().stack_size(crate::STACK).spawn_scoped(scope, work);
        worker.ok().and_then(|w| w.join().ok()).unwrap_or_default()
    })
}

/// The code and message of the error a library raised (`error[code]:
/// message`, called from the program); none for any other.
fn raised(err: &str) -> Option<(String, String)> {
    if !err.contains("called from the program here") {
        return None;
    }
    let first = err.lines().next()?.strip_prefix("error[")?;
    let (code, message) = first.split_once("]: ")?;
    Some((code.to_string(), message.to_string()))
}

/// The parts of a tuple type, `(Int, (Float, Int))` split at its top level.
fn parts(ty: &str) -> Option<Vec<&str>> {
    let inner = ty.strip_prefix('(')?.strip_suffix(')')?;
    let (mut out, mut depth, mut from) = (Vec::new(), 0, 0);
    for (i, c) in inner.char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(inner[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
    }
    out.push(inner[from..].trim());
    Some(out)
}

/// A literal of type `ty` with what `fact` says: its items where they are
/// known, else `fill`; none where the shape is not fully known.
fn literal(fact: &Fact, ty: &str, fill: i64) -> Option<String> {
    match fact {
        Fact::Tuple(fs) => {
            let tys = parts(ty).filter(|t| t.len() == fs.len())?;
            let items: Vec<String> = fs.iter().zip(tys).map(|(f, t)| literal(f, t, fill)).collect::<Option<_>>()?;
            Some(format!("({})", items.join(", ")))
        }
        Fact::Array { shape: Some(shape), value } => {
            let shape: Vec<i64> = shape.iter().map(|e| e.num()).collect::<Option<_>>()?;
            let count: i64 = shape.iter().product();
            let items: Option<Vec<i64>> = value.as_ref().and_then(|v| v.iter().map(|e: &Ext| e.num()).collect());
            let items = items.filter(|v| v.len() as i64 == count);
            let data = match (ty, items) {
                ("Char", Some(codes)) if shape.len() == 1 => {
                    let text: Option<String> = codes.iter().map(|&c| char::from_u32(u32::try_from(c).ok()?)).collect();
                    let text = text.filter(|t| !t.contains(['"', '\\']))?;
                    return Some(format!("\"{text}\""));
                }
                ("Int", Some(v)) if !v.is_empty() => v.iter().map(i64::to_string).collect::<Vec<_>>().join(" "),
                ("Int", _) => fill.to_string(),
                ("Float", _) => format!("{fill}.0"),
                _ => return None,
            };
            let lengths = shape.iter().map(i64::to_string).collect::<Vec<_>>().join(" ");
            Some(match shape.is_empty() {
                true => data,
                false => format!("({lengths} r_eshape {data})"),
            })
        }
        _ => None,
    }
}
