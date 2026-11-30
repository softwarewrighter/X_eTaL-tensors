//! The editor's pure parts: edits kept in the URL's hash, where Check
//! puts an error (line, column, width; a textarea offset), the program
//! drawn line by line with library names linked to their source pages.

use tensors_play::{ErrorAt, check, decode, decorated_lines, encode, error_at, hash, offset, parse_hash, uses};

#[test]
fn a_link_can_ask_to_check_on_opening() {
    assert!(tensors_play::checks_on_open("?check"));
    assert!(tensors_play::checks_on_open("?run&check"));
    assert!(!tensors_play::checks_on_open("?checked"));
    assert!(!tensors_play::checks_on_open("?run"));
    assert!(!tensors_play::runs_on_open("?check"));
}

#[test]
fn text_survives_the_hash() {
    for text in [
        "",
        "x := 1 2 3\nx",
        "\"tn:\" u_se< \"Tensor\"\n  tn:d_escribe 2 3 r_eshape 0 # a comment & 100% ok?",
        "\u{2190} \u{00e9}t\u{00e9} \u{1f600}",
    ] {
        let e = encode(text);
        assert!(e.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.~!*'()%".contains(&b)), "{e}");
        assert_eq!(decode(&e).as_deref(), Some(text), "{e}");
    }
    assert_eq!(encode("a b\n"), "a%20b%0A");
    assert_eq!(decode("%zz"), None);
    assert_eq!(decode("%E2%82"), None, "not UTF-8");
}

#[test]
fn a_hash_names_a_demo_and_maybe_its_edited_text() {
    assert_eq!(hash("demo-07-tensor-contraction", None), "#demo-07-tensor-contraction");
    let h = hash("lib-Conv-edge-detect", Some("x := 1\nx"));
    assert_eq!(h, "#lib-Conv-edge-detect&src=x%20%3A%3D%201%0Ax");
    assert_eq!(parse_hash(&h), ("lib-Conv-edge-detect".to_string(), Some("x := 1\nx".to_string())));
    assert_eq!(parse_hash("#demo-01-scalar-to-tensor"), ("demo-01-scalar-to-tensor".to_string(), None));
    assert_eq!(parse_hash(""), (String::new(), None));
    assert_eq!(parse_hash("#demo-01-scalar-to-tensor&src=%zz"), ("demo-01-scalar-to-tensor".to_string(), None));
}

#[test]
fn a_type_error_is_placed_at_its_line_and_column() {
    let checked = check("x := 1 2 3\ny := x + \"a\"\ny\n");
    let at = error_at(&checked).unwrap_or_else(|| panic!("{checked:?}"));
    assert_eq!(at, ErrorAt { line: 2, column: 6, width: 7 }, "{checked:?}");
    assert!(at.message(&checked).starts_with("error[type-mismatch]"), "{}", at.message(&checked));
}

#[test]
fn a_syntax_error_and_an_unknown_export_are_placed() {
    let checked = check("x := 2\ny := (1 2 3\n");
    assert_eq!(error_at(&checked), Some(ErrorAt { line: 2, column: 6, width: 1 }), "{checked:?}");
    let checked = check("\"tn:\" u_se< \"Tensor\"\nx := tn:n_ope 3\nx\n");
    assert_eq!(error_at(&checked), Some(ErrorAt { line: 2, column: 6, width: 8 }), "{checked:?}");
}

#[test]
fn a_program_that_checks_has_no_error() {
    let (src, _) = tensors_play::demo("07-tensor-contraction").unwrap();
    let checked = check(src);
    assert_eq!(error_at(&checked), None, "{checked:?}");
    assert!(!checked.is_empty());
}

#[test]
fn an_offset_counts_utf16_units_to_a_line_and_column() {
    let src = "ab\ncd\u{1f600}e\nf";
    assert_eq!(offset(src, 1, 1), 0);
    assert_eq!(offset(src, 2, 1), 3);
    assert_eq!(offset(src, 2, 4), 7, "the emoji is two UTF-16 units");
    assert_eq!(offset(src, 3, 1), 9);
    assert_eq!(offset(src, 9, 9), src.encode_utf16().count(), "past the end: the end");
}

#[test]
fn a_program_is_drawn_one_line_at_a_time() {
    let src = "\"tn:\" u_se< \"Tensor\"\nx := tn:d_escribe 2 3 r_eshape 0\n\nx";
    let lines = decorated_lines(src);
    assert_eq!(lines.len(), 4, "{lines:?}");
    assert!(lines[1].contains("c-builtin"), "{}", lines[1]);
    assert_eq!(lines[2], "");
    assert!(!lines.iter().any(|l| l.contains('\n')));
}

#[test]
fn library_names_link_to_their_definitions() {
    let src = "\"tn:\" u_se< \"Tensor\"\n\"ct:\" u_se< \"Contract\"\n\"f:\" u_se< \"Format\"\nx := tn:s_calar? 1\ny := \"i,i->\" ct:e_insum< c\"(1 2, 3 4)\"\nf:f_ixed 2";
    assert_eq!(
        uses(src),
        vec![("tn".to_string(), "Tensor".to_string()), ("ct".to_string(), "Contract".to_string())],
        "Format is not a library here"
    );
    let html = decorated_lines(src).join("\n");
    assert!(html.contains("href=\"../lib-Tensor-source.html#s_calar?\""), "{html}");
    assert!(html.contains("href=\"../lib-Contract-source.html#e_insum-macro\""), "{html}");
    assert!(!html.contains("lib-Format"), "{html}");
}
