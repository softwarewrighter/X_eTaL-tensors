//! The notation's functions of shapes: each says what it can of lengths
//! that are not known, and refuses only what surely fails.

use std::ops::RangeInclusive;

use crate::apply::Val;
use crate::fact::{Ext, List, shown};

/// How many operands a function takes; `None` for a name that is none.
pub(crate) fn arity(name: &str) -> Option<RangeInclusive<usize>> {
    Some(match name {
        "prod" | "rank" | "count" | "tally" | "nonzero" | "axes" | "squeeze" | "reverse" | "strides" => 1..=1,
        "at" | "pick" | "drop" | "insert" | "permute" | "expand" | "broadcast" | "reshape" | "contiguous" | "extend" => 2..=2,
        "move" | "repeat" | "set" => 3..=3,
        "reaches" => 4..=4,
        "einsum" => 2..=3,
        _ => return None,
    })
}

/// `name` of `args`, as many as [`arity`] says (the parser checks).
pub(crate) fn call(name: &str, args: &[Val]) -> Result<Val, String> {
    let l = |i: usize| args[i].list();
    let one = |i: usize| args[i].one();
    Ok(match name {
        "prod" => Val::One(prod(&l(0))),
        "rank" | "count" => Val::One(l(0).map_or(Ext::Unknown, |v| Ext::Num(v.len() as i64))),
        "tally" => Val::One(l(0).map_or(Ext::Unknown, |v| v.first().copied().unwrap_or(Ext::Num(1)))),
        "nonzero" => Val::One(one(0).num().map(|n| i64::from(n != 0)).into()),
        "axes" => Val::Many(l(0).map(|v| (1..=v.len() as i64).map(Ext::Num).collect())),
        "squeeze" => Val::Many(squeeze(&l(0))),
        "reverse" => Val::Many(l(0).map(|v| v.into_iter().rev().collect())),
        "strides" => Val::Many(l(0).map(|v| strides(&v))),
        "at" => Val::One(pick(&Some(vec![one(0)]), &l(1))?.map_or(Ext::Unknown, |v| v[0])),
        "pick" => Val::Many(pick(&l(0), &l(1))?),
        "drop" => Val::Many(drop(&l(0), &l(1))?),
        "insert" => Val::Many(insert(one(0), &l(1))?),
        "permute" => Val::Many(permute(&l(0), &l(1))?),
        "move" => Val::Many(moved(one(0), one(1), &l(2))?),
        "repeat" => Val::Many(repeat(one(0), one(1), &l(2))?),
        "set" => Val::Many(set(one(0), one(1), &l(2))?),
        "expand" => Val::Many(expand(&l(0), &l(1))?),
        "broadcast" => Val::Many(broadcast(&l(0), &l(1))?),
        "extend" => Val::Many(extend(&l(0), &l(1))?),
        "reaches" => Val::One(reaches(&l(0), &l(1), one(2), one(3))),
        "reshape" => Val::Many(reshape(&l(0), &l(1))?),
        "contiguous" => Val::One(contiguous(&l(0), &l(1))),
        "einsum" => Val::Many(einsum(&l(0), &args[1..])?),
        _ => Val::Many(None),
    })
}

/// What is known when both are said of one list; `Err` when they differ.
pub(crate) fn same(a: &List, b: &List) -> Result<List, ()> {
    let (Some(x), Some(y)) = (a, b) else {
        return Ok(a.clone().or_else(|| b.clone()));
    };
    if x.len() != y.len() {
        return Err(());
    }
    x.iter().zip(y).map(|(x, y)| x.meet(*y).ok_or(())).collect::<Result<Vec<_>, _>>().map(Some)
}

/// The product: 0 as soon as a length is 0, whatever the others are.
fn prod(s: &List) -> Ext {
    let Some(s) = s else { return Ext::Unknown };
    if s.contains(&Ext::Num(0)) {
        return Ext::Num(0);
    }
    s.iter().try_fold(1i64, |n, e| n.checked_mul(e.num()?)).into()
}

/// The shape without its axes of length 1.
fn squeeze(s: &List) -> List {
    let known: Option<Vec<i64>> = s.as_ref()?.iter().map(|e| e.num()).collect();
    known.map(|v| v.into_iter().filter(|&n| n != 1).map(Ext::Num).collect())
}

/// Row-major strides in elements.
fn strides(s: &[Ext]) -> Vec<Ext> {
    (1..=s.len()).map(|i| prod(&Some(s[i..].to_vec()))).collect()
}

fn axis_error(a: i64, rank: usize) -> String {
    format!("axis {a} of a rank-{rank} tensor, whose axes are 1 to {rank}")
}

/// The place (from 0) of axis `a` of `rank`; `None` when not known.
fn place(a: Ext, rank: usize) -> Result<Option<usize>, String> {
    match a.num() {
        Some(a) if a < 1 || a > rank as i64 => Err(axis_error(a, rank)),
        a => Ok(a.map(|a| a as usize - 1)),
    }
}

/// The lengths of `s` at the axes `x`.
fn pick(x: &List, s: &List) -> Result<List, String> {
    let Some(x) = x else { return Ok(None) };
    let Some(s) = s else { return Ok(Some(vec![Ext::Unknown; x.len()])) };
    let each = x.iter().map(|a| Ok(place(*a, s.len())?.map_or(Ext::Unknown, |i| s[i])));
    each.collect::<Result<Vec<_>, String>>().map(Some)
}

/// `s` without the axes `x`, each given once.
fn drop(x: &List, s: &List) -> Result<List, String> {
    let (Some(x), Some(s)) = (x, s) else { return Ok(None) };
    let places = x.iter().map(|a| place(*a, s.len())).collect::<Result<Vec<_>, _>>()?;
    let known: Vec<usize> = places.iter().flatten().copied().collect();
    let twice = known.iter().enumerate().any(|(i, p)| known[..i].contains(p));
    if twice || x.len() > s.len() {
        return Err(format!("axes {} of a rank-{} tensor: each axis once", shown(&Some(x.clone())), s.len()));
    }
    if known.len() < places.len() {
        return Ok(Some(vec![Ext::Unknown; s.len() - x.len()]));
    }
    Ok(Some((0..s.len()).filter(|i| !known.contains(i)).map(|i| s[i]).collect()))
}

/// `s` with a new axis of length 1 at `a`.
fn insert(a: Ext, s: &List) -> Result<List, String> {
    let Some(s) = s else { return Ok(None) };
    Ok(Some(match place(a, s.len() + 1)? {
        Some(i) => [&s[..i], &[Ext::Num(1)], &s[i..]].concat(),
        None => vec![Ext::Unknown; s.len() + 1],
    }))
}

/// The lengths of `s` in the order `p`, which lists each axis once.
fn permute(p: &List, s: &List) -> Result<List, String> {
    let (Some(p), Some(s)) = (p, s) else {
        return Ok(p.as_ref().or(s.as_ref()).map(|v| vec![Ext::Unknown; v.len()]));
    };
    if p.len() != s.len() || drop(&Some(p.clone()), &Some(s.clone())).is_err() {
        let p = shown(&Some(p.clone()));
        return Err(format!("a permutation lists each of the axes 1 to {} once, got {p}", s.len()));
    }
    pick(&Some(p.clone()), &Some(s.clone()))
}

/// `s` with the axis `from` moved to the position `to`.
fn moved(from: Ext, to: Ext, s: &List) -> Result<List, String> {
    let Some(s) = s else { return Ok(None) };
    Ok(Some(match (place(from, s.len())?, place(to, s.len())?) {
        (Some(f), Some(t)) => {
            let mut s = s.clone();
            let e = s.remove(f);
            s.insert(t, e);
            s
        }
        _ => vec![Ext::Unknown; s.len()],
    }))
}

/// `s` with the length at `a` multiplied by the count `n`.
fn repeat(a: Ext, n: Ext, s: &List) -> Result<List, String> {
    if n.num().is_some_and(|n| n < 0) {
        return Err(format!("a count is 0 or more, got {}", shown(&Some(vec![n]))));
    }
    let at = pick(&Some(vec![a]), s)?.map_or(Ext::Unknown, |v| v[0]);
    set(a, prod(&Some(vec![at, n])), s)
}

/// `s` with the length at `a` replaced by `n`.
fn set(a: Ext, n: Ext, s: &List) -> Result<List, String> {
    let Some(s) = s else { return Ok(None) };
    Ok(Some(match place(a, s.len())? {
        Some(i) => s.iter().enumerate().map(|(j, e)| if i == j { n } else { *e }).collect(),
        None => vec![Ext::Unknown; s.len()],
    }))
}

/// `s` padded on the left with 1s to `rank`.
fn padded(s: &[Ext], rank: usize) -> Vec<Ext> {
    [vec![Ext::Num(1); rank - s.len()], s.to_vec()].concat()
}

/// The shape `z`, when a tensor of shape `s` broadcasts to it.
fn expand(z: &List, s: &List) -> Result<List, String> {
    let (Some(z), Some(s)) = (z, s) else { return Ok(z.clone()) };
    if s.len() > z.len() {
        let (s, z) = (shown(&Some(s.clone())), shown(&Some(z.clone())));
        return Err(format!("broadcasting never removes an axis: shape {s} to {z}"));
    }
    let each = z.iter().zip(padded(s, z.len())).map(|(z, p)| match p {
        // Not known, it may be the 1 that becomes any length.
        Ext::Num(1) | Ext::Unknown => Some(*z),
        p => z.meet(p),
    });
    match each.collect::<Option<Vec<_>>>() {
        Some(v) => Ok(Some(v)),
        None => {
            let (s, z) = (shown(&Some(s.clone())), shown(&Some(z.clone())));
            Err(format!("shape {s} cannot broadcast to {z}: each length must be 1 or the target's"))
        }
    }
}

/// The shape tensors of shapes `a` and `b` both broadcast to.
fn broadcast(a: &List, b: &List) -> Result<List, String> {
    let (Some(a), Some(b)) = (a, b) else { return Ok(None) };
    let rank = a.len().max(b.len());
    let one = Ext::Num(1);
    let each = padded(a, rank).into_iter().zip(padded(b, rank)).map(|(p, q)| match (p, q) {
        // No shape has such a length; what comes of it is not said.
        (Ext::Num(n), q) | (q, Ext::Num(n)) if n < 0 && (q == one || q.meet(Ext::Num(n)).is_some()) => Some(Ext::Unknown),
        (p, q) if p == one => Some(q),
        (p, q) if q == one => Some(p),
        (p, q) => p.meet(q),
    });
    match each.collect::<Option<Vec<_>>>() {
        Some(v) => Ok(Some(v)),
        None => Err(format!("shapes {} and {} do not broadcast", shown(&Some(a.clone())), shown(&Some(b.clone())))),
    }
}

/// The shape of an item-by-item operation: a single value extends over
/// the other, else the shapes are the same.
fn extend(a: &List, b: &List) -> Result<List, String> {
    match (a, b) {
        (Some(a), b) if a.is_empty() => Ok(b.clone()),
        (a, Some(b)) if b.is_empty() => Ok(a.clone()),
        // One that is not known may be single.
        (None, b) => Ok(b.clone()),
        (a, None) => Ok(a.clone()),
        (a, b) => same(a, b).map_err(|()| format!("shapes {} and {} differ", shown(a), shown(b))),
    }
}

/// 1 when a view of shape `s`, strides `t` and offset `o` (from 0) stays
/// inside its `n` elements of data, else 0.
fn reaches(s: &List, t: &List, o: Ext, n: Ext) -> Ext {
    let all = |l: &List| l.as_ref().and_then(|l| l.iter().map(|e| e.num()).collect::<Option<Vec<i64>>>());
    let (Some(s), Some(t), Some(o), Some(n)) = (all(s), all(t), o.num(), n.num()) else {
        return Ext::Unknown;
    };
    if s.contains(&0) {
        return Ext::Num(1);
    }
    let steps = s.iter().zip(&t).map(|(s, t)| s.checked_sub(1).and_then(|s| s.checked_mul(*t)));
    let Some(steps) = steps.collect::<Option<Vec<i64>>>() else { return Ext::Unknown };
    let low: i128 = steps.iter().filter(|d| **d < 0).map(|d| i128::from(*d)).sum();
    let high: i128 = steps.iter().filter(|d| **d > 0).map(|d| i128::from(*d)).sum();
    let o = i128::from(o);
    Ext::Num(i64::from(o + low >= 0 && o + high < i128::from(n)))
}

/// The shape `z` for the elements of a tensor of shape `s`, a -1 in it
/// the length that takes them all.
fn reshape(z: &List, s: &List) -> Result<List, String> {
    let Some(z) = z else { return Ok(None) };
    let free = z.iter().filter(|e| **e == Ext::Num(-1)).count();
    let shape = || shown(&Some(z.clone()));
    if free > 1 {
        return Err(format!("a shape has one -1 at most, got {}", shape()));
    }
    let n = prod(s);
    let others: Vec<Ext> = z.iter().copied().filter(|e| *e != Ext::Num(-1)).collect();
    if others.iter().any(|e| e.num().is_some_and(|n| n < 0)) {
        return Err(format!("a length is 0 or more, got shape {}", shape()));
    }
    // A length that is not known may be the -1 itself.
    if z.contains(&Ext::Unknown) {
        return Ok(Some(z.iter().map(|e| if *e == Ext::Num(-1) { Ext::Unknown } else { *e }).collect()));
    }
    let k = prod(&Some(others));
    let length = match (n.num(), k.num()) {
        (Some(n), Some(k)) if free == 0 && n != k => {
            return Err(format!("shape {} has {k} places for {n} elements", shape()));
        }
        (Some(n), Some(k)) if free == 1 && (k == 0 || n % k != 0) => {
            return Err(format!("no length for the -1 in shape {} makes {n} elements", shape()));
        }
        (None, Some(0)) if free == 1 => return Err(format!("no length for the -1 in shape {}", shape())),
        (Some(n), Some(k)) if free == 1 => Ext::Num(n / k),
        _ => Ext::Unknown,
    };
    Ok(Some(z.iter().map(|e| if *e == Ext::Num(-1) { length } else { *e }).collect()))
}

/// 1 when a view of shape `s` with strides `t` reads its data in order
/// with no gaps (an axis of length 1 is never stepped along), else 0.
fn contiguous(s: &List, t: &List) -> Ext {
    let (Some(s), Some(t)) = (s, t) else { return Ext::Unknown };
    if s.len() != t.len() {
        return Ext::Num(0);
    }
    let axis = |((s, t), w): ((&Ext, &Ext), Ext)| match (s.num(), t.num(), w.num()) {
        (Some(1), _, _) => Some(true),
        (Some(_), Some(t), Some(w)) => Some(t == w),
        _ => None,
    };
    let each: Vec<Option<bool>> = s.iter().zip(t).zip(strides(s)).map(axis).collect();
    match (each.contains(&Some(false)), each.contains(&None)) {
        (true, _) => Ext::Num(0),
        (false, true) => Ext::Unknown,
        (false, false) => Ext::Num(1),
    }
}

/// The output's shape of the einsum `spec` (its characters' codes) on
/// tensors of those shapes.
fn einsum(spec: &List, tensors: &[Val]) -> Result<List, String> {
    let codes = spec.as_ref().and_then(|s| s.iter().map(|e| e.num()).collect::<Option<Vec<_>>>());
    let Some(codes) = codes else { return Ok(None) };
    let spec: String = codes.iter().filter_map(|&c| char::from_u32(c as u32)).collect();
    let bad = |why: &str| Err(format!("{why}, got {spec}"));
    let parts: Vec<&str> = spec.split("->").collect();
    let [terms, output] = parts[..] else { return bad("a spec is its terms, one -> and its output") };
    let terms: Vec<&str> = terms.split(',').collect();
    let letters = |t: &str| t.chars().all(|c| c.is_ascii_lowercase());
    if !terms.iter().all(|t| letters(t)) || !letters(output) {
        return bad("only lowercase letters name axes");
    }
    if terms.len() != tensors.len() {
        return bad(&format!("a spec with {} term(s) is expected", tensors.len()));
    }
    let mut lengths: Vec<(char, Ext)> = Vec::new();
    for (term, tensor) in terms.iter().zip(tensors) {
        let shape = tensor.list();
        if shape.as_ref().is_some_and(|s| s.len() != term.len()) {
            return Err(format!("term {term} has {} letters for a tensor of shape {}", term.len(), shown(&shape)));
        }
        for (i, c) in term.chars().enumerate() {
            let e = shape.as_ref().map_or(Ext::Unknown, |s| s[i]);
            match lengths.iter_mut().find(|(d, _)| *d == c) {
                None => lengths.push((c, e)),
                Some((_, known)) => match known.meet(e) {
                    Some(met) => *known = met,
                    None => {
                        let (a, b) = (shown(&Some(vec![*known])), shown(&Some(vec![e])));
                        return Err(format!("letter {c} has lengths {a} and {b}"));
                    }
                },
            }
        }
    }
    if output.chars().enumerate().any(|(i, c)| output[..i].contains(c)) {
        return bad("an output letter is written twice");
    }
    let each = output.chars().map(|c| lengths.iter().find(|(d, _)| *d == c).map(|(_, e)| *e));
    match each.collect::<Option<Vec<_>>>() {
        Some(v) => Ok(Some(v)),
        None => bad("an output letter is in no term"),
    }
}
