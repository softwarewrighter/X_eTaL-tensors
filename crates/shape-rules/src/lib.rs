//! The tensor libraries' shape rules: what each export takes and gives,
//! as data (`libs/<Name>/shapes.txt`, the notation in
//! docs/shape-rules.md), read here and applied to what is known of a
//! call's operands. `m_atmul : [n, k] [k, m] -> [n, m]` given shapes 2 3
//! and 3 4 says 2 4; given 2 3 and 5 4 it refuses the call; given a shape
//! it does not know, it says what it still can and never guesses.

mod apply;
mod fact;
mod functions;
mod parse;
mod rule;

pub use apply::Refusal;
pub use fact::{Ext, Fact, List};
pub use parse::parse;
pub use rule::{Axis, Cond, Expr, Form, Gives, Op, Order, Rule, Takes};

include!(concat!(env!("OUT_DIR"), "/rules.rs"));

/// The rules of the library `name`, in their order; none for a library
/// without any. The files are checked by this crate's tests.
pub fn rules(name: &str) -> Vec<Rule> {
    let text = TEXTS.iter().find(|(n, _)| *n == name).map_or("", |(_, t)| t);
    parse(text).unwrap_or_default()
}
