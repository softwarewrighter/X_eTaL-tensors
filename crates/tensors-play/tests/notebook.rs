//! The notebook: a program a statement at a time, each statement's
//! output under it, and each top-level binding's type, shape, rank,
//! elements and bytes (Layout's b_ytes at the element type's width).

use tensors_play::{bindings_of, check, demo, demos, notebook};

#[test]
fn a_link_can_ask_for_the_notebook() {
    assert!(tensors_play::notebook_on_open("?notebook"));
    assert!(!tensors_play::notebook_on_open("?run"));
    assert!(!tensors_play::runs_on_open("?notebook"));
}

#[test]
fn check_names_each_binding_and_its_type() {
    let src = "x := 2 3 r_eshape r_ange 6\n(p, q) := (1, 2.5)\nt := (1, 2.5)\nx\n";
    assert_eq!(
        bindings_of(&check(src)),
        vec![
            ("x".to_string(), "Int".to_string()),
            ("p".to_string(), "Int".to_string()),
            ("q".to_string(), "Float".to_string()),
            ("t".to_string(), "(Int, Float)".to_string()),
        ]
    );
}

#[test]
fn each_statement_has_its_output_and_each_binding_its_shape() {
    let src = "# a matrix\nx := 2 3 r_eshape r_ange 6\nx\ns := 7.0\nn := \"abc\"\nt := (1, 2.5)\n'+ r_/ x\n# the end\n";
    let nb = notebook(src);
    assert_eq!(nb.err, "");
    let cells: Vec<(&str, &str)> = nb.cells.iter().map(|c| (c.src.as_str(), c.out.as_str())).collect();
    assert_eq!(
        cells,
        vec![
            ("# a matrix\nx := 2 3 r_eshape r_ange 6", ""),
            ("x", "1 2 3\n4 5 6\n"),
            ("s := 7.0", ""),
            ("n := \"abc\"", ""),
            ("t := (1, 2.5)", ""),
            ("'+ r_/ x", "5 7 9\n"),
            ("# the end", ""),
        ]
    );
    let b: Vec<String> = nb.bindings.iter().map(|b| format!("{b}")).collect();
    assert_eq!(
        b,
        vec![
            "x Int shape 2 3, rank 2, 6 elements, 48 bytes (cell 1)",
            "s Float shape (scalar), rank 0, 1 element, 8 bytes (cell 3)",
            "n Char shape 3, rank 1, 3 elements, 12 bytes (cell 4)",
            "t (Int, Float) (cell 5)",
        ]
    );
}

#[test]
fn a_program_importing_layout_is_inspected_with_its_own_alias() {
    let src = "\"ly:\" u_se< \"Layout\"\nb := 4 ly:b_ytes 2 2\nb\n";
    let nb = notebook(src);
    assert_eq!(nb.err, "");
    assert_eq!(nb.cells.last().map(|c| c.out.as_str()), Some("2\n"));
    assert_eq!(format!("{}", nb.bindings[0]), "b Int shape (scalar), rank 0, 1 element, 8 bytes (cell 1)");
}

#[test]
fn a_run_that_fails_keeps_the_bindings_before_it() {
    let src = "x := 1 2 3\nx\ny := 2 2 r_eshape x\nz := x + 1 2\nz\n";
    let nb = notebook(src);
    assert!(nb.err.starts_with("error[shape-mismatch]"), "{}", nb.err);
    assert_eq!(nb.cells.len(), 5, "the failing statement is the last cell: {:?}", nb.cells);
    let b: Vec<String> = nb.bindings.iter().map(|b| format!("{b}")).collect();
    assert_eq!(
        b,
        vec![
            "x Int shape 3, rank 1, 3 elements, 24 bytes (cell 1)",
            "y Int shape 2 2, rank 2, 4 elements, 32 bytes (cell 3)",
            "z Int (cell 4)",
        ]
    );
}

#[test]
fn a_program_that_does_not_check_has_no_cells() {
    let nb = notebook("x := 1 2 3\ny := x + \"a\"\n");
    assert!(nb.err.starts_with("error[type-mismatch]"), "{}", nb.err);
    assert!(nb.cells.is_empty());
}

#[test]
fn every_demo_as_a_notebook_prints_its_recorded_output() {
    for name in demos() {
        let (src, recorded) = demo(name).unwrap();
        let nb = notebook(src);
        assert_eq!(nb.err, "", "{name}");
        let out: String = nb.cells.iter().map(|c| c.out.as_str()).collect();
        assert_eq!(out, recorded, "{name}");
        let text: Vec<&str> = nb.cells.iter().map(|c| c.src.as_str()).collect();
        assert_eq!(text.join("\n").trim_end(), src.trim_end(), "{name}: the cells are the program");
        for b in &nb.bindings {
            if ["Int", "Float", "Char"].contains(&b.ty.as_str()) {
                assert!(b.shape.is_some() && b.bytes.is_some(), "{name}: {b}");
            }
        }
    }
}
