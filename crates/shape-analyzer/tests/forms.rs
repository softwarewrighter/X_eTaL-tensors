//! Each form a call of a library export takes, read from a program.

use shape_analyzer::{Call, read};

const PROGRAM: &str = r#""ct:" u_se< "Contract"
"cv:" u_se< "Conv"
a := 2 3 r_eshape 1
b := a ct:m_atmul 3 2 r_eshape 1
cv:f_lip 3 3 r_eshape 1
1 0 cv:c_onv (5 5 r_eshape 1, 3 3 r_eshape 1)
a [ct:h_adamard + ct:o_uter] 1 2
'ct:d_ot r_/ 3 3 r_eshape 1
u:g_ := 'ct:m_atmul
a u:g_ 3 2 r_eshape 1
f := { x -> 1 cv:p_ad x }
a ct:m_atmul_1 3 2 r_eshape 1
"#;

/// The calls in the program's own text, as `line:col NAME FORM given`.
fn shown(calls: &[Call<'_>]) -> Vec<String> {
    let own = calls.iter().filter(|c| c.at.file == 0);
    own.map(|c| {
        let through = c.through.as_ref().map(|t| format!(" through {t}")).unwrap_or_default();
        let axes = c.axes.as_ref().map(|a| format!(" axes {a:?}")).unwrap_or_default();
        format!("{}:{} {}:{} {:?} {}/{}{through}{axes}", c.at.line, c.at.col, c.library, c.export, c.form, c.operands.len(), c.arity)
    })
    .collect()
}

#[test]
fn every_form_of_call_is_found_where_it_is_written() {
    let read = read(PROGRAM).expect("the program reads");
    assert_eq!(
        shown(&read.calls()),
        [
            "4:8 Contract:m_atmul Dyadic 2/2",
            "5:1 Conv:f_lip Monadic 1/1",
            "6:5 Conv:c_onv Dyadic 2/2",
            "7:4 Contract:h_adamard Dyadic 2/2",
            "7:19 Contract:o_uter Dyadic 2/2",
            "8:2 Contract:d_ot Value 0/2",
            "9:10 Contract:m_atmul Value 0/2",
            "10:3 Contract:m_atmul Dyadic 2/2 through u:g_",
            "11:15 Conv:p_ad Dyadic 2/2",
            "12:3 Contract:m_atmul Dyadic 2/2 axes [1]",
        ]
    );
}

#[test]
fn operands_are_the_expressions_written_left_to_right() {
    let read = read(PROGRAM).expect("the program reads");
    let conv = read.calls().into_iter().find(|c| c.at.file == 0 && c.export == "c_onv").expect("c_onv is called");
    let text: Vec<&str> = conv.operands.iter().map(|o| read.written(o)).collect();
    assert_eq!(text, ["1 0", "(5 5 r_eshape 1, 3 3 r_eshape 1)"]);
    assert_eq!(read.type_of(conv.operands[1]).as_deref(), Some("(Int, Int)"));
    let through = read.calls().into_iter().find(|c| c.through.is_some()).expect("a call through a name");
    let text: Vec<&str> = through.operands.iter().map(|o| read.written(o)).collect();
    assert_eq!(text, ["a", "3 2 r_eshape 1"]);
}

#[test]
fn calls_inside_the_libraries_are_found_in_their_files() {
    let read = read(PROGRAM).expect("the program reads");
    let conv = read.calls().iter().filter(|c| c.at.name.ends_with("Conv.xtl")).count();
    assert!(conv > 5, "Conv's own calls of Contract and Tensor: {conv}");
    assert!(read.calls().iter().any(|c| c.at.name.ends_with("Conv.xtl") && c.library == "Contract" && c.export == "c_ontract"));
}

#[test]
fn a_program_that_does_not_type_check_is_an_error() {
    let err = read("\"ct:\" u_se< \"Contract\"\n(1 2 3) ct:d_ot \"abc\"\n").err().expect("an error");
    assert!(err.contains("error"), "{err}");
    assert!(read("1 +\n").is_err());
}
