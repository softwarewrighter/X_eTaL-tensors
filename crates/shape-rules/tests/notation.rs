//! The notation: what a rule says of operands known, partly known and
//! not known at all, and what is refused when it is read.

use shape_rules::{Ext, Fact, parse};

fn apply(rule: &str, operands: &[Fact]) -> String {
    let rules = parse(rule).unwrap();
    match rules[0].apply(operands) {
        Ok(f) => f.to_string(),
        Err(r) => format!("refused: {}", r.message),
    }
}

fn shape(s: &[i64]) -> Fact {
    Fact::shaped(s)
}

/// A shape with -9 for a length not known.
fn partly(s: &[i64]) -> Fact {
    let one = |&n: &i64| if n == -9 { Ext::Unknown } else { Ext::Num(n) };
    Fact::Array { shape: Some(s.iter().map(one).collect()), value: None }
}

const MATMUL: &str = "m_atmul : [n, k] [k, m] -> [n, m]";

#[test]
fn a_name_is_one_length_wherever_it_stands() {
    assert_eq!(apply(MATMUL, &[shape(&[2, 3]), shape(&[3, 4])]), "[2, 4]");
    assert_eq!(apply(MATMUL, &[shape(&[2, 3]), shape(&[5, 4])]), "refused: lengths 3 and 5 (k) differ");
    assert_eq!(apply(MATMUL, &[shape(&[3]), shape(&[3, 2])]), "refused: 2 axes are expected, got shape 3");
}

#[test]
fn what_is_not_known_is_never_refused() {
    assert_eq!(apply(MATMUL, &[Fact::Unknown, shape(&[3, 4])]), "[_, 4]");
    assert_eq!(apply(MATMUL, &[partly(&[2, -9]), shape(&[3, 4])]), "[2, 4]");
    assert_eq!(apply(MATMUL, &[Fact::Unknown, Fact::Unknown]), "[_, _]");
    assert_eq!(apply(MATMUL, &[Fact::Unknown, shape(&[3])]), "refused: 2 axes are expected, got shape 3");
}

#[test]
fn a_run_is_any_number_of_axes() {
    let batch = "b : [*t, n, k] [*t, k, m] -> [*t, n, m]";
    assert_eq!(apply(batch, &[shape(&[8, 2, 3]), shape(&[8, 3, 4])]), "[8, 2, 4]");
    assert_eq!(apply(batch, &[shape(&[2, 3]), shape(&[3, 4])]), "[2, 4]");
    assert_eq!(apply(batch, &[shape(&[8, 2, 3]), shape(&[7, 3, 4])]), "refused: shapes 8 and 7 (t) differ");
    assert_eq!(apply(batch, &[shape(&[3]), shape(&[3, 4])]), "refused: 2 or more axes are expected, got shape 3");
    assert_eq!(apply(batch, &[Fact::Unknown, shape(&[8, 3, 4])]), "[8, _, 4]");
}

#[test]
fn an_operands_value_can_be_a_shape_or_an_axis() {
    let to = "r : <*z> [*s] -> [*reshape(z, s)]";
    assert_eq!(apply(to, &[Fact::vector(&[3, 2]), shape(&[2, 3])]), "[3, 2]");
    assert_eq!(apply(to, &[Fact::vector(&[-1, 2]), shape(&[2, 3])]), "[3, 2]");
    assert_eq!(apply(to, &[Fact::number(6), shape(&[2, 3])]), "[6]");
    assert_eq!(apply(to, &[shape(&[2]), shape(&[2, 3])]), "[_, _]");
    assert_eq!(apply(to, &[Fact::vector(&[4, 2]), shape(&[2, 3])]), "refused: shape 4 2 has 8 places for 6 elements");
    let sum = "s : <*x> [*s] -> [*drop(x, s)]";
    assert_eq!(apply(sum, &[Fact::vector(&[1, 3]), shape(&[2, 3, 4])]), "[3]");
    assert_eq!(apply(sum, &[shape(&[]), shape(&[2, 3, 4])]), "[_, _]");
    assert_eq!(apply(sum, &[Fact::number(4), shape(&[2, 3])]), "refused: axis 4 of a rank-2 tensor, whose axes are 1 to 2");
}

#[test]
fn an_extent_is_computed_and_conditions_are_checked() {
    let conv = "c : <s, p> [h] [k] -> [(h + 2 * p - k) / s + 1] where s >= 1, k <= h + 2 * p";
    assert_eq!(apply(conv, &[Fact::vector(&[2, 1]), shape(&[7]), shape(&[3])]), "[4]");
    assert_eq!(
        apply(conv, &[Fact::vector(&[1, 0]), shape(&[2]), shape(&[3])]),
        "refused: k <= h + 2 * p is needed, got 3 and 2"
    );
    assert_eq!(apply(conv, &[Fact::Unknown, shape(&[2]), shape(&[3])]), "[_]");
}

#[test]
fn a_result_says_its_value_where_it_is_a_shape() {
    assert_eq!(apply("z : <*a> <*b> -> [rank(broadcast(a, b))] = <*broadcast(a, b)>", &[
        Fact::vector(&[2, 1]), Fact::number(3)
    ]), "[2] = <2, 3>");
    assert_eq!(apply("f : [*s] -> ([rank(s)] = <*s>, [prod(s)])", &[shape(&[2, 3])]), "([2] = <2, 3>, [6])");
    assert_eq!(apply("t : (o, _) -> (o, o)", &[Fact::Tuple(vec![shape(&[2]), Fact::Unknown])]), "([2], [2])");
}

#[test]
fn a_call_fits_one_form_and_the_nearest_gives_the_reason() {
    let two = "c : [h, w] [k, l] -> [h, w] | [c, h, w] [o, c, k, l] -> [o, h, w]";
    assert_eq!(apply(two, &[shape(&[5, 6]), shape(&[3, 3])]), "[5, 6]");
    assert_eq!(apply(two, &[shape(&[2, 5, 6]), shape(&[4, 2, 3, 3])]), "[4, 5, 6]");
    assert_eq!(apply(two, &[shape(&[2, 5, 6]), shape(&[4, 3, 3, 3])]), "refused: lengths 2 and 3 (c) differ");
    assert_eq!(apply(two, &[Fact::Unknown, Fact::Unknown]), "[*_]");
}

#[test]
fn a_length_below_zero_is_refused_and_one_too_large_is_not_known() {
    assert_eq!(apply("z : <*s> -> [*s]", &[Fact::vector(&[2, -1])]), "refused: a length is 0 or more, got shape 2 -1");
    let big = shape(&[i64::MAX, 2]);
    assert_eq!(apply("z : [*s] -> [] = <prod(s)>", &[big]), "[] = <_>");
}

#[test]
fn an_einsum_spec_gives_the_shape() {
    let e = "e : <*spec> ([*a], [*b]) -> [*einsum(spec, a, b)]";
    let text = |s: &str| Fact::vector(&s.chars().map(|c| c as i64).collect::<Vec<_>>());
    let pair = |a: &[i64], b: &[i64]| Fact::Tuple(vec![shape(a), shape(b)]);
    assert_eq!(apply(e, &[text("ij,jk->ki"), pair(&[2, 3], &[3, 4])]), "[4, 2]");
    assert_eq!(apply(e, &[text("ij,jk->ik"), pair(&[2, 3], &[4, 2])]), "refused: letter j has lengths 3 and 4");
    assert_eq!(apply(e, &[text("ij,jk->il"), pair(&[2, 3], &[3, 4])]), "refused: an output letter is in no term, got ij,jk->il");
    assert_eq!(apply(e, &[shape(&[9]), pair(&[2, 3], &[4, 2])]), "[*_]");
}

#[test]
fn the_reader_names_the_line_and_the_mistake() {
    let bad = |text: &str| parse(text).unwrap_err();
    assert_eq!(bad("a : [n] -> [m]"), "line 1: no operand gives m");
    assert_eq!(bad("# rules\na : [n] -> [size(n)]"), "line 2: there is no function size");
    assert_eq!(bad("a : [n] -> [n]\na : [n] -> [n]"), "line 2: a has a rule already");
    assert_eq!(bad("a : [*s, *t] -> [*s]"), "line 1: a shape has one * run at most");
    assert_eq!(bad("a : [n] -> [n] | [n] [n] -> [n]"), "line 1: every form takes as many operands");
    assert_eq!(bad("  [n] -> [n]"), "line 1: an entry begins at the left margin");
    assert_eq!(bad("a [n] -> [n]"), "line 1: an entry is NAME : OPERANDS -> RESULT");
    assert_eq!(bad("a : [n] -> [at(n)]"), "line 1: at does not take 1 operands");
}
