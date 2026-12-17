//! A rule as read: an export's forms, each what its operands are and what
//! it gives.

/// An export's rule: the forms it has, of which a call fits one at most.
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    pub name: String,
    pub forms: Vec<Form>,
}

/// `OPERANDS -> RESULT where CONDITIONS`.
#[derive(Debug, Clone, PartialEq)]
pub struct Form {
    pub takes: Vec<Takes>,
    pub gives: Gives,
    pub conds: Vec<Cond>,
}

/// An operand.
#[derive(Debug, Clone, PartialEq)]
pub enum Takes {
    /// `_`: anything.
    Any,
    /// `o`: anything, which the result may give back whole.
    Whole(String),
    /// `[n, k]`, `<a, n>` or `[*z] = <*n>`: an array by its shape, its
    /// items, or both.
    Array { shape: Option<Vec<Axis>>, value: Option<Vec<Axis>> },
    /// `(p, q)`.
    Tuple(Vec<Takes>),
}

/// A place in an operand's shape or items.
#[derive(Debug, Clone, PartialEq)]
pub enum Axis {
    /// `_`: any one.
    Any,
    /// `3`: that one.
    Num(i64),
    /// `n`: one, the same wherever the name stands.
    Name(String),
    /// `*s`: any number of them, the same wherever the name stands.
    Run(String),
}

/// A result.
#[derive(Debug, Clone, PartialEq)]
pub enum Gives {
    Any,
    Whole(String),
    Array { shape: Vec<Expr>, value: Option<Vec<Expr>> },
    Tuple(Vec<Gives>),
}

/// A number, or (a run, a function of one) a list of them.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// `_`: one that the operands do not settle.
    Any,
    Num(i64),
    Name(String),
    /// `*E`: the items of a list, in place.
    Run(Box<Expr>),
    Op(Op, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    /// Rounded down.
    Div,
}

/// A condition the call must meet: a comparison, or a function that is
/// true or false.
#[derive(Debug, Clone, PartialEq)]
pub enum Cond {
    Compare(Order, Expr, Expr),
    Holds(Expr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    Equal,
    AtMost,
    AtLeast,
}
