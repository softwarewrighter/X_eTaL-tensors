//! The site's Check: X_eTaL's check, then the shape errors found before
//! the run, in the same form, so the editor marks one as a type error.

use shape_analyzer::check;

#[test]
fn a_shape_error_is_reported_as_an_error_at_the_call() {
    let src = "\"ct:\" u_se< \"Contract\"\na := 2 3 r_eshape 1\nb := a ct:m_atmul 5 4 r_eshape 1\n";
    let lines = check(src);
    assert!(lines[0].starts_with("error[shape-mismatch]: contracted lengths 3 and 5 differ"), "{lines:?}");
    let at = tensors_play::error_at(&lines).expect("a place");
    assert_eq!((at.line, at.column), (3, 6));
}

#[test]
fn a_program_without_one_checks_as_before() {
    let src = "\"ct:\" u_se< \"Contract\"\na := 2 3 r_eshape 1\nb := a ct:m_atmul 3 4 r_eshape 1\n";
    assert_eq!(check(src), tensors_play::check(src));
}

#[test]
fn a_type_error_comes_first() {
    let src = "x := 1 2 3\ny := x + \"a\"\ny\n";
    assert_eq!(check(src), tensors_play::check(src));
}
