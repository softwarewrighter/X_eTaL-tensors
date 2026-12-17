//! What is known of a value: its shape and, for a number or a vector of
//! Ints, its items.

use std::fmt;

/// A length, or an item of an Int vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ext {
    Num(i64),
    Unknown,
}

impl Ext {
    pub fn num(self) -> Option<i64> {
        match self {
            Ext::Num(n) => Some(n),
            Ext::Unknown => None,
        }
    }

    /// What is known when both are said of one length; `None` when they differ.
    pub fn meet(self, other: Ext) -> Option<Ext> {
        match (self, other) {
            (Ext::Num(a), Ext::Num(b)) => (a == b).then_some(self),
            (Ext::Unknown, known) | (known, Ext::Unknown) => Some(known),
        }
    }
}

impl From<Option<i64>> for Ext {
    fn from(n: Option<i64>) -> Ext {
        n.map_or(Ext::Unknown, Ext::Num)
    }
}

/// A shape, or a vector's items; `None` when not even how many is known.
pub type List = Option<Vec<Ext>>;

/// What is known of an operand or a result.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Fact {
    #[default]
    Unknown,
    /// An array: its shape, and its items when it is a single Int or an
    /// Int vector (a Char's code for a text).
    Array { shape: List, value: List },
    Tuple(Vec<Fact>),
}

impl Fact {
    /// An array of this shape, its items not known.
    pub fn shaped(shape: &[i64]) -> Fact {
        Fact::Array { shape: Some(shape.iter().map(|&n| Ext::Num(n)).collect()), value: None }
    }

    /// The Int vector with these items.
    pub fn vector(items: &[i64]) -> Fact {
        let value = Some(items.iter().map(|&n| Ext::Num(n)).collect());
        Fact::Array { shape: Some(vec![Ext::Num(items.len() as i64)]), value }
    }

    /// One Int.
    pub fn number(n: i64) -> Fact {
        Fact::Array { shape: Some(Vec::new()), value: Some(vec![Ext::Num(n)]) }
    }

    /// What holds whichever of the two is true.
    pub fn join(&self, other: &Fact) -> Fact {
        match (self, other) {
            (Fact::Array { shape: s, value: v }, Fact::Array { shape: t, value: w }) => {
                Fact::Array { shape: join(s, t), value: join(v, w) }
            }
            (Fact::Tuple(a), Fact::Tuple(b)) if a.len() == b.len() => {
                Fact::Tuple(a.iter().zip(b).map(|(a, b)| a.join(b)).collect())
            }
            _ => Fact::Unknown,
        }
    }

    /// Whether everything this says is so of `actual`, which is fully known
    /// but for items it does not list.
    pub fn holds(&self, actual: &Fact) -> bool {
        let list = |said: &List, is: &List| match (said, is) {
            (Some(s), Some(i)) => s.len() == i.len() && s.iter().zip(i).all(|(s, i)| s.meet(*i).is_some()),
            _ => true,
        };
        match (self, actual) {
            (Fact::Unknown, _) => true,
            (Fact::Array { shape, value }, Fact::Array { shape: s, value: v }) => list(shape, s) && list(value, v),
            (Fact::Tuple(a), Fact::Tuple(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.holds(b)),
            _ => false,
        }
    }
}

fn join(a: &List, b: &List) -> List {
    let (a, b) = (a.as_ref()?, b.as_ref()?);
    let same = |(a, b): (&Ext, &Ext)| if a == b { *a } else { Ext::Unknown };
    (a.len() == b.len()).then(|| a.iter().zip(b).map(same).collect())
}

/// A list as a message shows it: `2 3`, `2 _`, `(scalar)` for none.
pub(crate) fn shown(list: &List) -> String {
    match list {
        None => "_".to_string(),
        Some(v) if v.is_empty() => "(scalar)".to_string(),
        Some(v) => {
            let one = |e: &Ext| e.num().map_or("_".to_string(), |n| n.to_string());
            v.iter().map(one).collect::<Vec<_>>().join(" ")
        }
    }
}

/// `[2, 3]`, `[2] = <4, 5>`, `([2], [])`, `_`.
impl fmt::Display for Fact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let items = |v: &[Ext]| {
            let one = |e: &Ext| e.num().map_or("_".to_string(), |n| n.to_string());
            v.iter().map(one).collect::<Vec<_>>().join(", ")
        };
        match self {
            Fact::Unknown => write!(f, "_"),
            Fact::Array { shape, value } => {
                match shape {
                    Some(s) => write!(f, "[{}]", items(s))?,
                    None => write!(f, "[*_]")?,
                }
                value.as_ref().map_or(Ok(()), |v| write!(f, " = <{}>", items(v)))
            }
            Fact::Tuple(parts) => {
                let parts: Vec<String> = parts.iter().map(Fact::to_string).collect();
                write!(f, "({})", parts.join(", "))
            }
        }
    }
}
